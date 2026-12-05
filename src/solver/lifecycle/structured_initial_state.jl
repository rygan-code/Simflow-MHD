function ct_point6_anchor_restore_complete(
    local_anchor_count::Integer, global_ct_blocks::Integer,
    all_ct_faces_restored::Bool, comm,
)
    global_point6_anchor_blocks = MPI.Allreduce(
        Int64(local_anchor_count), MPI.SUM, comm,
    )
    (global_point6_anchor_blocks == 0 ||
     global_point6_anchor_blocks == global_ct_blocks) ||
        error("Incomplete POINT6 CT anchor restoration across owners")
    return global_point6_anchor_blocks > 0 &&
           global_point6_anchor_blocks == global_ct_blocks &&
           all_ct_faces_restored
end

function initialize_structured_committed_state!(run_state::StructuredSolverState)
    # Phase 2: Create compute stream for comm-compute overlap
    run_state.compute_stream = gpu_stream_create()

    local_ct_face_blocks = equation_type == :MHD && ct_mode ?
        [bid for (bid, b) in run_state.blocks if b.Bx_face !== nothing] : Int[]
    local_restored_ct_faces = count(
        bid -> bid in run_state.restored_ct_face_b, local_ct_face_blocks,
    )
    global_ct_face_blocks = MPI.Allreduce(
        Int64(length(local_ct_face_blocks)), MPI.SUM, MPI.COMM_WORLD,
    )
    global_restored_ct_faces = MPI.Allreduce(
        Int64(local_restored_ct_faces), MPI.SUM, MPI.COMM_WORLD,
    )
    ct_face_restore_mode = ct_checkpoint_face_restore_mode(
        global_restored_ct_faces, global_ct_face_blocks,
    )
    all_ct_faces_restored = ct_face_restore_mode == :complete
    any_ct_faces_restored = global_restored_ct_faces > 0
    complete_point6_state_restored = false
    @static if ct_primitive_recovery == CT_PRIMITIVE_POINT6
        local_point6_anchor_count = count(
            bid -> haskey(run_state.restored_ct_point6_anchor_payloads, bid),
            local_ct_face_blocks,
        )
        complete_point6_state_restored = ct_point6_anchor_restore_complete(
            local_point6_anchor_count, global_ct_face_blocks,
            all_ct_faces_restored, MPI.COMM_WORLD,
        )
    end
    complete_exact_ct_state_restored = complete_point6_state_restored
    if all_ct_faces_restored && run_state.ct_background_split_enabled
        # A split-field checkpoint already stores b_face and B0_face
        # separately. Boundary preparation must therefore preserve the
        # restored perturbation instead of treating b_face as the total field.
        run_state.ct_background_ready[] = true
    end

    # Fresh cell-centered magnetic initial data needs gas/U ghosts before the
    # first face construction. A modern CT restart skips this Q-based pass and
    # restores its cache only from checkpoint U plus staggered face fluxes.
    if !all_ct_faces_restored
        preserve_restored_q = @isdefined(restart) && restart != "none" &&
            !(equation_type == :MHD && ct_mode)
        saved_restored_q = preserve_restored_q ? Dict{Int,Array{FT,4}}() : nothing
        if saved_restored_q !== nothing
            for (bid, b) in run_state.blocks
                bid in run_state.restored_implicit_history && continue
                saved_restored_q[bid] = Array(@view b.Q[
                    NG+1:NG+b.Nx, NG+1:NG+b.Ny, NG+1:NG+b.Nz, :,
                ])
            end
        end
        run_state.sync_blocks!(run_state.activeTime; step=run_state.tt, rk_stage=0)
        if saved_restored_q !== nothing && !isempty(saved_restored_q)
            for (bid, q_interior) in saved_restored_q
                b = run_state.blocks[bid]
                copyto!(
                    @view(b.Q[NG+1:NG+b.Nx, NG+1:NG+b.Ny, NG+1:NG+b.Nz, :]),
                    GPUArray(q_interior),
                )
            end
            gpu_sync()
        end
    end

    # CT: Initialize face-centered B from cell-centered B for all blocks
    # Must run AFTER ghost sync (so boundary U is valid) and on ALL ranks.
    if equation_type == :MHD && ct_mode
        if !all_ct_faces_restored
            # Bootstrap exception: before face-B exists, cell-centered initial
            # B is input data rather than a derived cache.
            run_state.sync_ct_initial_q_ghosts!()
        end
        for (bid, b) in run_state.blocks
            if b.Bx_face !== nothing && !(bid in run_state.restored_ct_face_b)
                boundary_types, _ = _structured_face_boundary_data(
                    run_state.face_bc, run_state.bc_params, bid,
                )
                rank_coordinates = (Int(b.rx), Int(b.ry), Int(b.rz))
                rank_dimensions = Tuple(Int.(run_state.Block_Nprocs[bid + 1]))
                physical_face_mask = Int32(0)
                for face_id in 1:6
                    direction = fld(face_id + 1, 2)
                    owns_face = isodd(face_id) ?
                        rank_coordinates[direction] == 0 :
                        rank_coordinates[direction] == rank_dimensions[direction] - 1
                    if owns_face &&
                       _ct_is_physical_boundary_type(boundary_types[face_id])
                        physical_face_mask |= Int32(1) << (face_id - 1)
                    end
                end
                ct_init_face_b!(
                    b, b.Nx, b.Ny, b.Nz;
                    physical_face_mask=physical_face_mask,
                )
            end
        end
        used_initial_face_flux_hook = false
        used_initial_edge_integral_hook = false
        if !all_ct_faces_restored
            used_initial_edge_integral_hook =
                _run_configured_external_magnetic_field_process!(
                    (@__MODULE__), run_state.blocks;
                    junction_masks=run_state.ct_junction_plan.junction_masks,
                    metric_coordinates=run_state.initial_metric_coordinates_h,
                )
            if !used_initial_edge_integral_hook
                used_initial_edge_integral_hook =
                    _structured_case_hook_operation!(run_state, :in_situ_ct_initial_edge_integral_process) do
                        _run_initial_ct_edge_integral_process!(
                            (@__MODULE__), run_state.blocks, run_state.world_rank, run_state.Block_Nprocs, run_state.block_comms,
                            run_state.initial_metric_coordinates_h,
                        )
                    end
            end
            if !used_initial_edge_integral_hook
                used_initial_face_flux_hook =
                    _structured_case_hook_operation!(run_state, :in_situ_ct_initial_face_flux_process) do
                        _run_initial_ct_face_flux_process!(
                            (@__MODULE__), run_state.blocks, run_state.world_rank, run_state.Block_Nprocs, run_state.block_comms,
                        )
                    end
            end
            if !used_initial_edge_integral_hook &&
               !used_initial_face_flux_hook
                for (bid, b) in run_state.blocks
                    b.Bx_face === nothing && continue
                    used_initial_edge_integral_hook |=
                        structured_initialize_orszag_tang_edge_integrals!(
                            b;
                            junction_edge_mask=ct_junction_edge_mask(
                                run_state.ct_junction_plan, bid,
                            ),
                            coordinates=get(
                                run_state.initial_metric_coordinates_h, bid, nothing,
                            ),
                        )
                end
            end
            used_initial_edge_integral_hook = MPI.Allreduce(
                used_initial_edge_integral_hook ? Int32(1) : Int32(0),
                +, MPI.COMM_WORLD,
            ) > 0
            if used_initial_edge_integral_hook
                # Initial vector-potential integrals are one topological value
                # per physical edge. Select the same canonical pre-curl value
                # used by SCMM. Runtime edge EMFs keep the default mean merge.
                ct_sync_rank_sheets!(
                    run_state.blocks, run_state.block_comms, run_state.Block_Nprocs;
                    face_bc=run_state.face_bc,
                    sync_face_flux=false, sync_edges=true,
                    edge_merge=CT_EDGE_MERGE_CANONICAL,
                )
                ct_sync_interface_sheets!(
                    run_state.blocks, run_state.ct_sync_plan;
                    sync_face_flux=false, sync_edges=true,
                    edge_merge=CT_EDGE_MERGE_CANONICAL,
                )
                ct_sync_junction_edges!(
                    run_state.blocks, run_state.ct_junction_plan;
                    edge_merge=CT_EDGE_MERGE_CANONICAL,
                )
                for (_, b) in run_state.blocks
                    b.Bx_face === nothing && continue
                    ct_face_flux_from_edge_integrals!(b)
                end
                gpu_sync()
                used_initial_face_flux_hook = true
            end
            used_initial_face_flux_hook = MPI.Allreduce(
                used_initial_face_flux_hook ? Int32(1) : Int32(0),
                +, MPI.COMM_WORLD,
            ) > 0
        end
        if !complete_exact_ct_state_restored
            ct_sync_rank_sheets!(
                run_state.blocks, run_state.block_comms, run_state.Block_Nprocs;
                face_bc=run_state.face_bc,
                sync_face_flux=true, sync_edges=false,
            )
            ct_sync_interface_sheets!(
                run_state.blocks, run_state.ct_sync_plan; sync_face_flux=true, sync_edges=false,
            )
        end
        # Apply prescribed physical face fluxes before the initial divergence
        # gate.  The normal physical face is part of the discrete divergence,
        # so checking before this override would validate a different field.
        # A vector-potential initializer already owns the physical normal
        # face flux.  Preserve that discrete-Stokes value during the initial
        # divergence gate; the normal analytic replacement is used during
        # ordinary time advancement.
        initial_include_normal_face = !used_initial_face_flux_hook && !any_ct_faces_restored
        # Bootstrap exception: ct_init_face_b! averages adjacent cell values,
        # but runtime CT deliberately leaves physical Q[B] ghosts undefined.
        # Supply the insulating-wall normal face one-sided from the nearest
        # interior face before the initial divergence gate. Later CT stages
        # keep that physical normal face under the evolution operator's owner.
        if !complete_exact_ct_state_restored
            run_state.apply_insulating_ct_face_b_boundaries!(;
                include_normal_face=initial_include_normal_face,
            )
            run_state.apply_external_ct_face_b_boundaries!(;
                include_normal_face=initial_include_normal_face,
                background_splitting=run_state.ct_background_ready[],
            )
        end
        local_initial_divb = maximum(
            ct_initial_relative_face_divergence(b) for b in values(run_state.blocks)
            if b.Bx_face !== nothing
        ; init=zero(FT))
        global_initial_divb = MPI.Allreduce(
            FT(local_initial_divb), MPI.MAX, MPI.COMM_WORLD,
        )
        if global_initial_divb > ct_initial_divb_tolerance
            projection_allowed = ct_initial_projection &&
                run_state.Nblocks == 1 && length(run_state.Block_Nprocs) == 1 &&
                Tuple(run_state.Block_Nprocs[1]) == (1, 1, 1) &&
                !any_ct_faces_restored && !used_initial_face_flux_hook &&
                !run_state.external_ct_boundary_active()
            projection_allowed || error(
                "Initial CT face field violates the discrete divergence gate: " *
                "relative divB=$global_initial_divb, tolerance=" *
                "$ct_initial_divb_tolerance. Supply a vector-potential face " *
                "initializer or a divergence-free CT checkpoint.",
            )
            for (_, b) in run_state.blocks
                b.Bx_face === nothing && continue
                local_periodic = isdefined((@__MODULE__), :Iperiodic) ?
                    Tuple((@__MODULE__).Iperiodic) : (false, false, false)
                projection = ct_project_initial_face_b!(
                    b, local_periodic;
                    tolerance=ct_initial_divb_tolerance,
                )
                if run_state.world_rank == 0
                    @printf(
                        ">>> CT: projected initial face B in %d iterations (relative divB=%.6e).\n",
                        projection.iterations, projection.relative_divergence,
                    )
                end
            end
            ct_sync_rank_sheets!(
                run_state.blocks, run_state.block_comms, run_state.Block_Nprocs;
                face_bc=run_state.face_bc,
                sync_face_flux=true, sync_edges=false,
            )
            ct_sync_interface_sheets!(
                run_state.blocks, run_state.ct_sync_plan;
                sync_face_flux=true, sync_edges=false,
            )
            local_initial_divb = maximum(
                ct_initial_relative_face_divergence(b) for b in values(run_state.blocks)
                if b.Bx_face !== nothing
            ; init=zero(FT))
            global_initial_divb = MPI.Allreduce(
                FT(local_initial_divb), MPI.MAX, MPI.COMM_WORLD,
            )
        end
        global_initial_divb <= ct_initial_divb_tolerance || error(
            "Initial CT divergence projection failed: relative divB=" *
            "$global_initial_divb, tolerance=$ct_initial_divb_tolerance",
        )
        # Complete every face-B ghost route before recovering cell-centered B.
        if run_state.ct_background_split_enabled && any_ct_faces_restored &&
           !complete_point6_state_restored
            run_state.sync_ct_background_face_halos!()
            run_state.ct_background_ready[] = true
        end
        if !complete_exact_ct_state_restored
            run_state.sync_ct_face_b_halos!(;
                include_normal_face=initial_include_normal_face,
                metadata=structured_boundary_run_metadata(run_state; phase=:initialization),
            )
        end
        # The initial synchronized total face field defines the fixed
        # background.  From this point on Bx/By/Bz hold only the perturbation.
        if run_state.ct_background_split_enabled && !any_ct_faces_restored
            run_state.activate_ct_background_split!()
        elseif run_state.ct_background_split_enabled
            # The exact POINT6 sidecar owns the complete dynamic and frozen
            # face halos plus the derived B0 cell cache.  Reapplying startup
            # boundary/synchronization operators here is not idempotent on the
            # submitted low-beta state and changes the restart trajectory.
            run_state.ct_background_ready[] = true
        end
        # Face-B is now authoritative and cell-centered B has been recovered
        # from the complete synchronized face field.  At initialization only,
        # preserve the configured primitive pressure by closing adiabatic U[5]
        # against that recovered magnetic energy.  Later RK stages keep U[5]
        # conservative and must not take this path.  A complete modern CT
        # restart already owns a conservative U and staggered face-B, so it
        # must preserve both rather than reinterpret Q as a new carrier.
        if (!@isdefined(isothermal_mhd) || !isothermal_mhd) &&
           !structured_cell_average_initialization_active() &&
           !all_ct_faces_restored
            for (_, b) in run_state.blocks
                b.Bx_face === nothing && continue
                # The provisional physical-boundary pass consumes a pointwise
                # carrier.  The completed U halo is converted to the POINT6
                # finite-volume representation in u_interblock_full_copy.
                ct_recover_cell_b_production!(b,b.Nx,b.Ny,b.Nz)
                ct_bootstrap_initial_energy!(
                    b, b.Nx, b.Ny, b.Nz, FT(γ),
                )
            end
            gpu_sync()
            @static if ct_primitive_recovery == CT_PRIMITIVE_POINT6
                run_state.ct_point6_initial_energy_closure_pending[] = true
            end
        end
        @static if CT_LOWBETA_CONDITIONING
            # Initialize the conservative perturbation energy E_pert once,
            # AFTER the initial adiabatic U[5] reconcile (which may have closed
            # U[5] against the recovered magnetic energy).  B0 is frozen, so
            # E_pert and U5 share the same flux-divergence evolution thereafter.
            for (bid, b) in run_state.blocks
                b.E_pert === nothing && continue
                bid in run_state.restored_ct_epert && continue
                nb_e = (
                    cld(b.Nx, nthreads[1]),
                    cld(b.Ny, nthreads[2]),
                    cld(b.Nz, nthreads[3]),
                )
                @gpu_launch threads=nthreads blocks=nb_e init_ct_e_pert_kernel!(
                    b.E_pert, b.U, b.Q, b.B0_cell,
                    b.Bx_face, b.By_face, b.Bz_face,
                    b.Areai, b.nxi, b.nyi, b.nzi,
                    b.Areaj, b.nxj, b.nyj, b.nzj,
                    b.Areak, b.nxk, b.nyk, b.nzk,
                    FT(γ), Int32(b.Nx), Int32(b.Ny), Int32(b.Nz),
                )
            end
            gpu_sync()
        end
        @static if CT_DUAL_INTERNAL_ENERGY
            # Initialize the auxiliary internal energy from
            # the primitives (p/(gamma-1), no U5-M(B0+b) cancellation) AFTER the
            # adiabatic U[5] reconcile, then evolve it by the small increments.
            for (bid, b) in run_state.blocks
                b.rho_e_aux === nothing && continue
                bid in run_state.restored_ct_rho_e_aux && continue
                nb_r = (
                    cld(b.Nx, nthreads[1]),
                    cld(b.Ny, nthreads[2]),
                    cld(b.Nz, nthreads[3]),
                )
                @gpu_launch threads=nthreads blocks=nb_r init_ct_rho_e_aux_kernel!(
                    b.rho_e_aux, b.Q,
                    Int32(b.Nx), Int32(b.Ny), Int32(b.Nz),
                )
            end
            gpu_sync()
        end
        run_state.ct_face_state_ready[] = true
        run_state.initialize_structured_task_context!()
        if !complete_point6_state_restored
            run_state.sync_blocks!(run_state.activeTime; step=run_state.tt, rk_stage=0)
        else
            run_state.sync_ct_energy_carriers!()
        end
        if run_state.world_rank == 0
            @printf(
                ">>> CT: Face-centered B initialized; relative divB=%.6e.\n",
                global_initial_divb,
            )
        end
    end

    _structured_case_local!(run_state, :structured_initial_witness_resources) do
        if run_state._evolution_witness_enabled
            gpu_sync()
            for (bid, b) in run_state.blocks
                nx, ny, nz = Int(b.Nx), Int(b.Ny), Int(b.Nz)
                run_state._evolution_witness_base[bid] = Array(@view b.U[
                    NG+1:NG+nx, NG+1:NG+ny, NG+1:NG+nz, :,
                ])
            end
            if run_state.world_rank == 0
                witness_path = abspath(run_state._evolution_witness_path)
                mkpath(dirname(witness_path))
                run_state._evolution_witness_io[] = open(witness_path, "w")
                println(
                    run_state._evolution_witness_io[],
                    "# step dt u_delta_l2 mass momentum_x momentum_y momentum_z " *
                    "energy min_density min_pressure min_internal_energy " *
                    "max_relative_divb committed_time min_density_rank " *
                    "min_density_block min_density_i min_density_j min_density_k",
                )
            end
        end
        return nothing
    end

    empty!(run_state.initial_metric_coordinates_h)

    # HIT forcing state
    run_state.hit_u_mean = zero(FT)
    run_state.hit_v_mean = zero(FT)
    run_state.hit_w_mean = zero(FT)

    # Forcing state shared by the advancement callbacks.
    run_state.forcex = zero(FT)
    run_state.flowx = zero(FT)
    run_state.cmf_f1_val = zero(FT)
    run_state.deschamps_f1_val = zero(FT)
    run_state.deschamps_flowx_val = zero(FT)


    # ═══ BDF2 History Initialization ═══
    # U_nm1 must hold U^0 (initial condition) so that the first BDF2 step
    # (tt=2) computes the correct temporal source term.
    # Without this, U_nm1 = 0 → add_bdf2_source! creates O(1/dt) spurious forcing → NaN.
    if dual_time
        for (bid, b) in run_state.blocks
            bid in run_state.restored_implicit_history && continue
            copyto!(b.U_nm1, b.U)
            copyto!(b.Un, b.U)
        end
    end

    hasproperty(run_state, :global_avg_count) && run_state.global_avg_count === nothing && (run_state.global_avg_count = 0)
    run_state.max_time_limit = Time

    return nothing
end
