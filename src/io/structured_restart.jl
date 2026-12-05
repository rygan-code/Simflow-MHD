include(joinpath(@__DIR__, "structured_restart_validation.jl"))
include(joinpath(@__DIR__, "structured_restart_contract.jl"))

function _restore_structured_sponge_target!(block, checkpoint_path)
    hasproperty(block, :sponge_U_target) && block.sponge_U_target !== nothing ||
        return nothing
    target = h5open(checkpoint_path, "r") do file
        haskey(file, "sponge_U_target") || error(
            "Checkpoint $checkpoint_path is missing the evolving sponge_U_target; " *
            "reinitializing it would change the restart trajectory",
        )
        file["sponge_U_target"][
            block.ox+1:block.ox+block.Nx, block.oy+1:block.oy+block.Ny,
            block.oz+1:block.oz+block.Nz, :,
        ]
    end
    interior = @view block.sponge_U_target[
        NG+1:NG+block.Nx, NG+1:NG+block.Ny, NG+1:NG+block.Nz, :,
    ]
    size(target) == size(interior) || error(
        "Checkpoint $checkpoint_path has an incompatible sponge_U_target shape",
    )
    copyto!(interior, GPUArray(FT.(target)))
    return nothing
end

function _restore_structured_q_avg!(block, checkpoint_path)
    hasproperty(block, :Q_avg) && block.Q_avg !== nothing || return nothing
    result = h5open(checkpoint_path, "r") do file
        has_q_avg = haskey(file, "Q_avg")
        has_count = haskey(file, "global_avg_count")
        has_q_avg == has_count || error(
            "Checkpoint $checkpoint_path has incomplete time-average state " *
            "(Q_avg=$(has_q_avg), global_avg_count=$(has_count))",
        )
        has_q_avg || return nothing
        count_dset = file["global_avg_count"]
        count_val = Int(try
            _read_h5_scalar(count_dset)
        finally
            close(count_dset)
        end)
        count_val >= 0 || error(
            "Checkpoint $checkpoint_path has negative global_avg_count=$count_val",
        )
        expected_dw = isdefined((@__MODULE__), :avg_density_weighted) &&
            Bool((@__MODULE__).avg_density_weighted)
        if !haskey(file, "avg_density_weighted")
            return (:legacy_untagged, count_val)
        end
        dw_dset = file["avg_density_weighted"]
        raw_dw = try
            val = read(dw_dset)
            val isa AbstractArray ? only(val) : val
        finally
            close(dw_dset)
        end
        stored_dw = if raw_dw isa Bool
            raw_dw
        elseif raw_dw isa Real && !(raw_dw isa Bool) && isinteger(raw_dw) && raw_dw in (0, 1)
            raw_dw != 0
        else
            error("Checkpoint $checkpoint_path has invalid avg_density_weighted=$raw_dw")
        end
        stored_dw == expected_dw || error(
            "Checkpoint $checkpoint_path time-average weighting avg_density_weighted=$stored_dw " *
            "does not match current configuration avg_density_weighted=$expected_dw",
        )
        data = file["Q_avg"][
            block.ox+1:block.ox+block.Nx,
            block.oy+1:block.oy+block.Ny,
            block.oz+1:block.oz+block.Nz, :,
        ]
        return (data, count_val)
    end
    if result === nothing
        fill!(block.Q_avg, zero(FT))
        return nothing
    end
    data, count_val = result
    if data === :legacy_untagged
        if !isdefined((@__MODULE__), :MPI) ||
           !(hasproperty(MPI, :Initialized) && MPI.Initialized()) ||
           MPI.Comm_rank(MPI.COMM_WORLD) == 0
            @warn "Checkpoint $checkpoint_path has Q_avg without avg_density_weighted metadata; resetting Q_avg and global_avg_count to 0 to avoid mixing Reynolds and Favre averages"
        end
        fill!(block.Q_avg, zero(FT))
        return 0
    end
    interior = @view block.Q_avg[
        NG+1:NG+block.Nx, NG+1:NG+block.Ny, NG+1:NG+block.Nz, :,
    ]
    size(data) == size(interior) || error(
        "Checkpoint $checkpoint_path has an incompatible Q_avg shape",
    )
    copyto!(interior, GPUArray(FT.(data)))
    return count_val
end

function initialize_structured_restart!(run_state::StructuredSolverState)
    run_state.global_avg_count = 0
    run_state.external_field_caches = build_structured_external_field_caches(
        (@__MODULE__), run_state.blocks, run_state.face_bc, run_state.bc_params, run_state.Block_Nprocs, run_state.world_rank,
    )

    # ── RPO initialization ──
    run_state.init_rpo_mode = isdefined((@__MODULE__), :rpo_mode) && (@__MODULE__).rpo_mode
    if run_state.init_rpo_mode && equation_type == :MHD && ct_mode &&
       ct_primitive_recovery == CT_PRIMITIVE_POINT6
        error(
            "POINT6 CT cannot initialize from the Q-only RPO format; " *
            "conservative U averages and staggered face fluxes are required",
        )
    end
    if run_state.init_rpo_mode
        cebl_active = Bool(_structured_config_value(:cebl_forcing, false))
        cebl_main_blocks = isdefined(@__MODULE__, :_cebl_main_block_count) ?
            _cebl_main_block_count(length(run_state.Block_Nprocs)) : 5
        input_protection_error=try
            paths=["$((@__MODULE__).init_rpo_path)-b$(b.id).h5" for b in values(run_state.blocks)
                if !(b.id>=cebl_main_blocks && cebl_active)]
            protect_checkpoint_paths!(_structured_checkpoint_manager(; run_state=run_state),paths)
            nothing
        catch error
            error
        end
        _checkpoint_collective_check(input_protection_error,"RPO input protection failed")
        if run_state.world_rank == 0
            println(">>> Initializing from RPO input file path prefix: $((@__MODULE__).init_rpo_path) ...")
        end
        rpo_read_error = try
            for (bid, b) in run_state.blocks
                if b.id >= cebl_main_blocks && cebl_active
                    continue
                end
                chkname = "$((@__MODULE__).init_rpo_path)-b$(b.id).h5"
                if !isfile(chkname)
                    error("RPO initialization file $chkname not found!")
                end
                Q_h = h5open(chkname, "r") do f
                    lox = b.ox + 1; hix = b.ox + b.Nx
                    loy = b.oy + 1; hiy = b.oy + b.Ny
                    loz = b.oz + 1; hiz = b.oz + b.Nz
                    Q_interior = f["Q"][lox:hix, loy:hiy, loz:hiz, :]
                    nprim_chk = size(Q_interior, 4)

                    Q_padded = zeros(FT, b.Nx+2*NG, b.Ny+2*NG, b.Nz+2*NG, nprim_chk)
                    Q_padded[NG+1:NG+b.Nx, NG+1:NG+b.Ny, NG+1:NG+b.Nz, :] = Q_interior
                    for n in 1:nprim_chk, g in 1:NG
                        Q_padded[g,:,:,n]       .= Q_padded[NG+1,:,:,n]
                        Q_padded[end-g+1,:,:,n] .= Q_padded[end-NG,:,:,n]
                        Q_padded[:,g,:,n]        .= Q_padded[:,NG+1,:,n]
                        Q_padded[:,end-g+1,:,n]  .= Q_padded[:,end-NG,:,n]
                        Q_padded[:,:,g,n]        .= Q_padded[:,:,NG+1,n]
                        Q_padded[:,:,end-g+1,n]  .= Q_padded[:,:,end-NG,n]
                    end
                    Q_padded
                end
                copyto!(b.Q, GPUArray(FT.(Q_h)))

                nb_init = (cld(b.Nx + 2*NG, nthreads[1]), cld(b.Ny + 2*NG, nthreads[2]), cld(b.Nz + 2*NG, nthreads[3]))
                @gpu_launch threads=nthreads blocks=nb_init prim2c(b.U, b.Q, b.Nx, b.Ny, b.Nz)
                copyto!(b.Un, b.U)
            end
            nothing
        catch err
            err
        end
        _checkpoint_collective_check(rpo_read_error, "RPO checkpoint initialization failed")
        run_state.couple_cebl!(run_state.blocks, run_state.world_rank)
        for (bid, b) in run_state.blocks
            Nprocs_b = run_state.Block_Nprocs[bid + 1]
            rx_b = run_state.multi_block_mode ? 0 : run_state.rankx
            ry_b = run_state.multi_block_mode ? 0 : run_state.ranky
            rz_b = run_state.multi_block_mode ? 0 : run_state.rankz
            fill_structured_ghost_cells!(b.Q, b.U, rx_b, ry_b, rz_b,
                      b.nxi, b.nyi, b.nzi, b.nxj, b.nyj, b.nzj, b.nxk, b.nyk, b.nzk,
                      b.Areai, b.Areaj, b.Areak, b.Vol, run_state.current_dt,
                      b.x, b.y, b.z, b.id, b.Nx, b.Ny, b.Nz, Nprocs_b, 1, run_state.face_bc, run_state.bc_params,
                      @isdefined(dsrfg_params) ? dsrfg_params : default_dsrfg_params,
                      get(run_state.external_field_caches, bid, nothing))
        end
        MPI.Barrier(MPI.COMM_WORLD)
    elseif restart != "none"
        restart_step = 0
        selection_error = try
            restart_step = parse(Int, restart)
            nothing
        catch exception
            exception
        end
        _checkpoint_collective_check(selection_error, "Checkpoint restart selection failed")
        protection_error=try
            manager=_structured_checkpoint_manager(; run_state=run_state)
            validate_checkpoint_restart_group!(manager,restart_step)
            nothing
        catch error
            error
        end
        prot_has_hint = protection_error !== nothing && occursin("migrate_checkpoint_v1_to_v2.jl", sprint(showerror, protection_error))
        any_prot_hint = MPI.Allreduce(prot_has_hint ? 1 : 0, max, MPI.COMM_WORLD) > 0
        prot_context = any_prot_hint ?
            "Checkpoint input protection failed: schema_version=2 checkpoint with chk-$restart_step-manifest.toml required; migrate v1 checkpoints offline using scripts/migrate_checkpoint_v1_to_v2.jl" :
            "Checkpoint input protection failed"
        _checkpoint_collective_check(protection_error, prot_context)
        recovery = _preflight_structured_restart!(run_state,restart_step)
        if run_state.world_rank == 0
            println(">>> Restarting from checkpoint step $restart_step ...")
        end

        controls_error = try
            for (bid, _) in run_state.blocks
                _apply_structured_control_checkpoint!(recovery.inspections[bid].controller,run_state.bc_params)
            end
            nothing
        catch exception
            exception
        end
        _checkpoint_collective_check(controls_error,"Checkpoint control restoration failed")

        restored_avg_counts = Int[]
        expected_avg_blocks = 0
        payload_error = try
            for (bid, b) in run_state.blocks
                block_rank_local = MPI.Comm_rank(run_state.block_comms[bid])
                chkname = joinpath(
                    structured_checkpoint_dir(),
                    "chk-$(restart_step)-b$(b.id).h5",
                )
                if hasproperty(b, :Q_avg) && b.Q_avg !== nothing
                    expected_avg_blocks += 1
                end
                _restore_structured_sponge_target!(b, chkname)
                avg_c = _restore_structured_q_avg!(b, chkname)
                avg_c === nothing || push!(restored_avg_counts, avg_c)

                # Load this rank's slice from global partition-independent Q(Nx_block, Ny_block, Nz_block, Nprim)
                Q_h = h5open(chkname, "r") do f
                    haskey(f, "Q") || error(
                        "Checkpoint $chkname is missing required global dataset Q; " *
                        "migrate legacy checkpoints offline with scripts/migrate_checkpoint_v1_to_v2.jl",
                    )
                    lox = b.ox + 1; hix = b.ox + b.Nx
                    loy = b.oy + 1; hiy = b.oy + b.Ny
                    loz = b.oz + 1; hiz = b.oz + b.Nz
                    Q_interior = f["Q"][lox:hix, loy:hiy, loz:hiz, :]
                    nprim_chk = size(Q_interior, 4)

                    # Pad with ghost cells (zero-gradient; overwritten by fillGhost later)
                    Q_padded = zeros(FT, b.Nx+2*NG, b.Ny+2*NG, b.Nz+2*NG, nprim_chk)
                    Q_padded[NG+1:NG+b.Nx, NG+1:NG+b.Ny, NG+1:NG+b.Nz, :] = Q_interior
                    for n in 1:nprim_chk, g in 1:NG
                        Q_padded[g,:,:,n]       .= Q_padded[NG+1,:,:,n]
                        Q_padded[end-g+1,:,:,n] .= Q_padded[end-NG,:,:,n]
                        Q_padded[:,g,:,n]        .= Q_padded[:,NG+1,:,n]
                        Q_padded[:,end-g+1,:,n]  .= Q_padded[:,end-NG,:,n]
                        Q_padded[:,:,g,n]        .= Q_padded[:,:,NG+1,n]
                        Q_padded[:,:,end-g+1,n]  .= Q_padded[:,:,end-NG,n]
                    end
                    Q_padded
                end
                copyto!(b.Q, GPUArray(FT.(Q_h)))

                # Recompute conservative variables from restored primitives
                nb_init = (cld(b.Nx + 2*NG, nthreads[1]),
                           cld(b.Ny + 2*NG, nthreads[2]),
                           cld(b.Nz + 2*NG, nthreads[3]))
                @gpu_launch threads=nthreads blocks=nb_init prim2c(b.U, b.Q, b.Nx, b.Ny, b.Nz)

                if dual_time && hasproperty(b, :Un) && b.Un !== nothing &&
                   hasproperty(b, :U_nm1) && b.U_nm1 !== nothing
                    history_payload = h5open(chkname, "r") do f
                        previous_dt = checkpoint_bdf2_previous_dt(f)
                        if previous_dt !== nothing
                            lox = b.ox + 1; hix = b.ox + b.Nx
                            loy = b.oy + 1; hiy = b.oy + b.Ny
                            loz = b.oz + 1; hiz = b.oz + b.Nz
                            (
                                previous_dt=previous_dt,
                                U=f["U"][lox:hix, loy: hiy, loz:hiz, :],
                                Un=f["Un"][lox:hix, loy:hiy, loz:hiz, :],
                                U_nm1=f["U_nm1"][lox:hix, loy:hiy, loz:hiz, :],
                            )
                        else
                            nothing
                        end
                    end
                    if history_payload !== nothing
                        copyto!(@view(b.U[
                            NG+1:NG+b.Nx, NG+1:NG+b.Ny,
                            NG+1:NG+b.Nz, :,
                        ]), GPUArray(FT.(history_payload.U)))
                        copyto!(@view(b.Un[
                            NG+1:NG+b.Nx, NG+1:NG+b.Ny,
                            NG+1:NG+b.Nz, :,
                        ]), GPUArray(FT.(history_payload.Un)))
                        copyto!(@view(b.U_nm1[
                            NG+1:NG+b.Nx, NG+1:NG+b.Ny,
                            NG+1:NG+b.Nz, :,
                        ]), GPUArray(FT.(history_payload.U_nm1)))
                        push!(run_state.restored_implicit_history, bid)
                        push!(run_state.restored_implicit_steps, history_payload.previous_dt)
                    end
                end

                if equation_type == :MHD && ct_mode && b.Bx_face !== nothing
                    checkpoint_background_split =
                        isdefined((@__MODULE__), :external_magnetic_background_splitting) &&
                        Bool((@__MODULE__).external_magnetic_background_splitting)
                    checkpoint_epert_active = checkpoint_background_split &&
                        CT_LOWBETA_CONDITIONING
                    checkpoint_rho_e_aux_active = CT_DUAL_INTERNAL_ENERGY &&
                        !(@isdefined(CT_DUAL_ENERGY_BOOTSTRAP_RESTART) &&
                          CT_DUAL_ENERGY_BOOTSTRAP_RESTART)
                    ct_payload = h5open(chkname, "r") do f
                        base_required = checkpoint_background_split ?
                            ("U", "Bx_face", "By_face", "Bz_face",
                             "B0x_face", "B0y_face", "B0z_face") :
                            ("U", "Bx_face", "By_face", "Bz_face")
                        required = (
                            base_required...,
                            (checkpoint_epert_active ? ("E_pert",) : ())...,
                            (checkpoint_rho_e_aux_active ? ("rho_e_aux",) : ())...,
                        )
                        missing_names = filter(name -> !haskey(f, name), required)
                        isempty(missing_names) || error(
                            "Checkpoint $chkname is missing required CT state " *
                            "($(join(missing_names, ", "))); CT restart requires " *
                            "conservative U averages and staggered face fluxes",
                        )
                        validate_ct_checkpoint_metadata!(f, chkname)
                        lox = b.ox + 1; hix = b.ox + b.Nx
                        loy = b.oy + 1; hiy = b.oy + b.Ny
                        loz = b.oz + 1; hiz = b.oz + b.Nz
                        return (
                            U=f["U"][lox:hix, loy:hiy, loz:hiz, :],
                            Bx=f["Bx_face"][lox:hix+1, loy:hiy, loz:hiz],
                            By=f["By_face"][lox:hix, loy:hiy+1, loz:hiz],
                            Bz=f["Bz_face"][lox:hix, loy:hiy, loz:hiz+1],
                            B0x=checkpoint_background_split ?
                                f["B0x_face"][lox:hix+1, loy:hiy, loz:hiz] : nothing,
                            B0y=checkpoint_background_split ?
                                f["B0y_face"][lox:hix, loy:hiy+1, loz:hiz] : nothing,
                            B0z=checkpoint_background_split ?
                                f["B0z_face"][lox:hix, loy:hiy, loz:hiz+1] : nothing,
                            E_pert=checkpoint_epert_active ?
                                f["E_pert"][lox:hix, loy:hiy, loz:hiz] : nothing,
                            rho_e_aux=checkpoint_rho_e_aux_active ?
                                f["rho_e_aux"][lox:hix, loy:hiy, loz:hiz] : nothing,
                        )
                    end
                    u_payload = ct_payload.U
                    nstored = size(u_payload, 4)
                    nstored == Ncell_cons || error(
                        "Checkpoint $chkname has $nstored conservative " *
                        "components; CT restart requires exact width $Ncell_cons",
                    )
                    copyto!(@view(b.U[
                        NG+1:NG+b.Nx, NG+1:NG+b.Ny, NG+1:NG+b.Nz, :,
                    ]), GPUArray(FT.(u_payload)))
                        copyto!(@view(b.Bx_face[
                            NG+1:NG+b.Nx+1, NG+1:NG+b.Ny, NG+1:NG+b.Nz,
                        ]), GPUArray(FT.(ct_payload.Bx)))
                        copyto!(@view(b.By_face[
                            NG+1:NG+b.Nx, NG+1:NG+b.Ny+1, NG+1:NG+b.Nz,
                        ]), GPUArray(FT.(ct_payload.By)))
                        copyto!(@view(b.Bz_face[
                            NG+1:NG+b.Nx, NG+1:NG+b.Ny, NG+1:NG+b.Nz+1,
                        ]), GPUArray(FT.(ct_payload.Bz)))
                        if b.B0x_face !== nothing
                            ct_payload.B0x === nothing && error(
                                "Checkpoint $chkname is missing B0 face fluxes " *
                                "for an enabled CT background split",
                            )
                            copyto!(@view(b.B0x_face[
                                NG+1:NG+b.Nx+1, NG+1:NG+b.Ny, NG+1:NG+b.Nz,
                            ]), GPUArray(FT.(ct_payload.B0x)))
                            copyto!(@view(b.B0y_face[
                                NG+1:NG+b.Nx, NG+1:NG+b.Ny+1, NG+1:NG+b.Nz,
                            ]), GPUArray(FT.(ct_payload.B0y)))
                            copyto!(@view(b.B0z_face[
                                NG+1:NG+b.Nx, NG+1:NG+b.Ny, NG+1:NG+b.Nz+1,
                            ]), GPUArray(FT.(ct_payload.B0z)))
                        end
                        if b.E_pert !== nothing
                            ct_payload.E_pert === nothing && error(
                                "Checkpoint $chkname is missing E_pert for an " *
                                "enabled low-beta restart",
                            )
                            copyto!(@view(b.E_pert[
                                NG+1:NG+b.Nx, NG+1:NG+b.Ny, NG+1:NG+b.Nz,
                            ]), GPUArray(FT.(ct_payload.E_pert)))
                            push!(run_state.restored_ct_epert, bid)
                        end
                        if b.rho_e_aux !== nothing &&
                           !(@isdefined(CT_DUAL_ENERGY_BOOTSTRAP_RESTART) &&
                             CT_DUAL_ENERGY_BOOTSTRAP_RESTART)
                            ct_payload.rho_e_aux === nothing && error(
                                "Checkpoint $chkname is missing rho_e_aux for an " *
                                "enabled dual-energy restart",
                            )
                            copyto!(@view(b.rho_e_aux[
                                NG+1:NG+b.Nx, NG+1:NG+b.Ny, NG+1:NG+b.Nz,
                            ]), GPUArray(FT.(ct_payload.rho_e_aux)))
                            push!(run_state.restored_ct_rho_e_aux, bid)
                        end
                        @static if ct_primitive_recovery == CT_PRIMITIVE_POINT6
                            point6_rank_state = recovery.inspections[bid].point6
                            copyto!(b.Q, GPUArray(FT.(
                                point6_rank_state.committed_q,
                            )))
                            copyto!(b.U, GPUArray(FT.(
                                point6_rank_state.committed_u,
                            )))
                            copyto!(b.Bx_face, GPUArray(FT.(
                                point6_rank_state.committed_bx_face,
                            )))
                            copyto!(b.By_face, GPUArray(FT.(
                                point6_rank_state.committed_by_face,
                            )))
                            copyto!(b.Bz_face, GPUArray(FT.(
                                point6_rank_state.committed_bz_face,
                            )))
                            if b.B0x_face !== nothing
                                background = point6_rank_state.committed_background
                                background === nothing && error(
                                    "POINT6 split-field restart is missing the " *
                                    "committed background-field cache",
                                )
                                copyto!(b.B0x_face, GPUArray(FT.(background.bx)))
                                copyto!(b.B0y_face, GPUArray(FT.(background.by)))
                                copyto!(b.B0z_face, GPUArray(FT.(background.bz)))
                                copyto!(b.B0_cell, GPUArray(FT.(background.cell)))
                            end
                            if b.E_pert !== nothing
                                copyto!(b.E_pert, GPUArray(FT.(
                                    point6_rank_state.committed_epert,
                                )))
                            end
                            if b.rho_e_aux !== nothing
                                copyto!(b.rho_e_aux, GPUArray(FT.(
                                    point6_rank_state.committed_rho_e_aux,
                                )))
                            end
                            run_state.restored_ct_point6_anchor_payloads[bid] =
                                point6_rank_state.point_anchor
                        end
                        push!(run_state.restored_ct_face_b, bid)
                end
            end
            nothing
        catch exception
            exception
        end
        _checkpoint_collective_check(payload_error, "Checkpoint payload restoration failed")
        total_avg_blocks = MPI.Allreduce(expected_avg_blocks, +, MPI.COMM_WORLD)
        restored_avg_blocks = MPI.Allreduce(length(restored_avg_counts), +, MPI.COMM_WORLD)
        min_avg_c = MPI.Allreduce(
            isempty(restored_avg_counts) ? typemax(Int) : minimum(restored_avg_counts),
            MPI.MIN, MPI.COMM_WORLD,
        )
        max_avg_c = MPI.Allreduce(
            isempty(restored_avg_counts) ? -1 : maximum(restored_avg_counts),
            MPI.MAX, MPI.COMM_WORLD,
        )
        if total_avg_blocks > 0
            if restored_avg_blocks == 0
                run_state.global_avg_count = 0
                run_state.world_rank == 0 && @info "Checkpoint lacks time-average state (Q_avg/global_avg_count); resetting time averages from step $(recovery.report.step)"
            elseif restored_avg_blocks == total_avg_blocks
                min_avg_c == max_avg_c || error("Inconsistent global_avg_count across checkpoint blocks")
                run_state.global_avg_count = max_avg_c
            else
                error("Incomplete time-average checkpoint state across blocks ($restored_avg_blocks of $total_avg_blocks restored)")
            end
        end

        # Restore step and physical time
        metadata_error = try
            run_state.tt = recovery.report.step
            run_state.activeTime = recovery.report.restore_time
            # Complete accepted-state restores retain the previous interval,
            # including a fixed dt clipped at an old final-time endpoint.
            # The original next-step estimator still selects the next interval.
            @static if ct_primitive_recovery == CT_PRIMITIVE_POINT6
                run_state.current_dt = FT(recovery.report.current_dt)
            end
            nothing
        catch exception
            exception
        end
        _checkpoint_collective_check(metadata_error, "Checkpoint metadata restoration failed")

        if dual_time
            restored_count = MPI.Allreduce(length(run_state.restored_implicit_history), +, MPI.COMM_WORLD)
            block_count = MPI.Allreduce(length(run_state.blocks), +, MPI.COMM_WORLD)
            if restored_count == block_count && restored_count > 0
                run_state.dt_min = MPI.Allreduce(minimum(run_state.restored_implicit_steps; init=FT(Inf)), MPI.MIN, MPI.COMM_WORLD)
                dt_max = MPI.Allreduce(maximum(run_state.restored_implicit_steps; init=zero(FT)), MPI.MAX, MPI.COMM_WORLD)
                run_state.dt_min == dt_max || error("Inconsistent accepted BDF2 dt across checkpoint blocks")
                run_state.bdf2_previous_dt = run_state.dt_min
            else
                empty!(run_state.restored_implicit_history)
                run_state.world_rank == 0 && @warn "Checkpoint lacks complete BDF2 step history; one backward-Euler step will establish it"
            end
        end

        run_state.checkpoint_recovery_report = merge(recovery.report,(;scope=:restored_input))
        if run_state.world_rank == 0
            println(">>> Restart complete: step=$(run_state.tt), time=$(run_state.activeTime), recovery=$(recovery.report.grade)")
            isempty(recovery.report.operations) || println("    recovery operations: ",join(recovery.report.operations,", "))
            isempty(recovery.report.unknown_provenance) || println("    unknown provenance: ",join(recovery.report.unknown_provenance,", "))
        end
        GC.gc()  # Free restart temporary buffers
    end

    MPI.Barrier(MPI.COMM_WORLD)
    return nothing
end
