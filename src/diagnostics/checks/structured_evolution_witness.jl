function structured_local_mass(blocks)
    local_mass = 0.0
    for block in values(blocks)
        block.U === nothing && continue
        interior = (NG+1:NG+block.Nx, NG+1:NG+block.Ny, NG+1:NG+block.Nz)
        density = view(block.U, interior..., 1)
        inverse_volume = view(block.Vol, interior...)
        local_mass += mapreduce((rho, jacobian) -> Float64(rho) / Float64(jacobian),
            +, density, inverse_volume)
    end
    return local_mass
end

function initialize_structured_evolution_witness!(run_state::StructuredSolverState)
    # M5 DoD 8: env-gated global-mass conservation audit (default OFF, never
    # touches the production path).  Logs the conserved total mass Σρ·Vol over
    # all interior cells every step, so the failure window can show that the
    # global mass changes only by the boundary-face net flux (interior faces
    # telescope), while the (1,18,2) local drain is a single-cell budget
    # redistribution.
    _global_mass_prev = _structured_case_local!(run_state, :structured_global_mass_log_open) do
        explicit_mass_audit = isdefined(@__MODULE__, :global_mass_audit) ?
            getfield(@__MODULE__, :global_mass_audit) : nothing
        path = explicit_mass_audit === false ? "" :
            get(ENV, "OPENCFD_CT_GLOBAL_MASS_AUDIT_FILE", "")
        if path == "" && explicit_mass_audit === true
            path = isdefined(@__MODULE__, :plot_directory) ?
                joinpath((@__MODULE__).plot_directory, "ct_global_mass_audit.dat") :
                "ct_global_mass_audit.dat"
        end
        if path != "" && run_state.world_rank == 0
            abs_path = abspath(path)
            mkpath(dirname(abs_path))
            run_state.global_mass_audit_log = open(abs_path, "w")
        else
            run_state.global_mass_audit_log = nothing
        end
        return Ref{Float64}(0.0)
    end
    _global_mass_enabled = MPI.Allreduce(
        Int32(run_state.global_mass_audit_log !== nothing), MPI.MAX, MPI.COMM_WORLD,
    ) != 0
    if _global_mass_enabled
        local_mass = _structured_case_local!(run_state, :structured_global_mass_initial_sample) do
            structured_local_mass(run_state.blocks)
        end
        _global_mass_prev[] = MPI.Allreduce(
            local_mass, MPI.SUM, MPI.COMM_WORLD,
        )
    end
    local_witness_enabled, _evolution_witness_interval = _structured_case_local!(run_state, :structured_evolution_witness_config) do
        if run_state.global_mass_audit_log !== nothing
            println(run_state.global_mass_audit_log, "# step  sum_rho_vol  d_sum_rho_vol  dt")
        end

        # interface_trace evolution witness (default OFF).  The baseline is captured after
        # CT initialization, so each row measures the committed state against the
        # actual U^0 rather than against the first completed time step.
        explicit_witness = isdefined(@__MODULE__, :evolution_witness) ? getfield(@__MODULE__, :evolution_witness) : nothing
        run_state._evolution_witness_path = explicit_witness === false ? "" : get(ENV, "OPENCFD_CT_EVOLUTION_WITNESS_FILE", "")
        if run_state._evolution_witness_path == "" && explicit_witness === true
            run_state._evolution_witness_path = isdefined(@__MODULE__, :plot_directory) ?
                joinpath((@__MODULE__).plot_directory, "ct_evolution_witness.dat") :
                "ct_evolution_witness.dat"
        end
        local_enabled = run_state._evolution_witness_path != ""
        witness_interval = parse(Int, get(
            ENV, "OPENCFD_CT_EVOLUTION_WITNESS_INTERVAL", "1",
        ))
        witness_interval > 0 || error(
            "OPENCFD_CT_EVOLUTION_WITNESS_INTERVAL must be positive",
        )
        run_state._evolution_witness_io = Ref{Any}(nothing)
        run_state._evolution_witness_base = Dict{Int,Array{FT,4}}()
        return (local_enabled, witness_interval)
    end
    if MPI.Comm_size(MPI.COMM_WORLD) > 1
        run_state._evolution_witness_enabled = MPI.Allreduce(
            Int32(local_witness_enabled), MPI.MAX, MPI.COMM_WORLD,
        ) != 0
        _evolution_witness_interval = MPI.bcast(_evolution_witness_interval, 0, MPI.COMM_WORLD)
    else
        run_state._evolution_witness_enabled = local_witness_enabled
    end

    function _structured_evolution_witness_measure()
        gpu_sync()
        pointwise_thermodynamics = @static if equation_type == :MHD && ct_mode &&
            @isdefined(ct_primitive_recovery) && @isdefined(CT_PRIMITIVE_POINT6) &&
            ct_primitive_recovery == CT_PRIMITIVE_POINT6
            true
        else
            false
        end
        local_delta_sq = 0.0
        local_mass = 0.0
        local_momentum_x = 0.0
        local_momentum_y = 0.0
        local_momentum_z = 0.0
        local_energy = 0.0
        local_min_density = Inf
        local_min_pressure = Inf
        local_min_internal_energy = Inf
        local_max_relative_divb = 0.0
        local_min_density_location = (
            typemax(Int), typemax(Int), typemax(Int), typemax(Int),
        )
        for (bid, b) in run_state.blocks
            haskey(run_state._evolution_witness_base, bid) || continue
            nx, ny, nz = Int(b.Nx), Int(b.Ny), Int(b.Nz)
            u_h = Array(@view b.U[
                NG+1:NG+nx, NG+1:NG+ny, NG+1:NG+nz, :,
            ])
            u0_h = run_state._evolution_witness_base[bid]
            vol_h = Array(@view b.Vol[
                NG+1:NG+nx, NG+1:NG+ny, NG+1:NG+nz,
            ])
            q_h = Array(@view b.Q[
                NG+1:NG+nx, NG+1:NG+ny, NG+1:NG+nz, :,
            ])
            thermodynamics_h = if equation_type == :MHD && ct_mode &&
                !isothermal_mhd && !pointwise_thermodynamics &&
                hasproperty(b, :B0_cell) && b.B0_cell !== nothing
                ct_lowbeta_diagnostic_snapshot(b)
            else
                nothing
            end
            for index in eachindex(u_h)
                delta = Float64(u_h[index]) - Float64(u0_h[index])
                local_delta_sq += delta * delta
            end
            for kk in 1:nz, jj in 1:ny, ii in 1:nx
                # Structured divergence stores the inverse cell volume in
                # b.Vol; the witness reports physical volume integrals.
                inverse_volume = Float64(vol_h[ii, jj, kk])
                weight = inverse_volume > 0.0 ? inv(inverse_volume) : 0.0
                local_mass += Float64(u_h[ii, jj, kk, 1]) * weight
                local_momentum_x += Float64(u_h[ii, jj, kk, 2]) * weight
                local_momentum_y += Float64(u_h[ii, jj, kk, 3]) * weight
                local_momentum_z += Float64(u_h[ii, jj, kk, 4]) * weight
                local_energy += Float64(u_h[ii, jj, kk, 5]) * weight
                density = Float64(u_h[ii, jj, kk, 1])
                momentum_x = Float64(u_h[ii, jj, kk, 2])
                momentum_y = Float64(u_h[ii, jj, kk, 3])
                momentum_z = Float64(u_h[ii, jj, kk, 4])
                total_energy = Float64(u_h[ii, jj, kk, 5])
                if equation_type == :MHD && isothermal_mhd
                    thermal_density = pointwise_thermodynamics ?
                        Float64(q_h[ii, jj, kk, 1]) : density
                    raw_pressure = thermal_density * Float64(Rg) *
                        Float64(isothermal_temperature)
                    raw_internal_energy = raw_pressure
                elseif pointwise_thermodynamics
                    raw_pressure = Float64(q_h[ii, jj, kk, 5])
                    raw_internal_energy = raw_pressure / (Float64(γ) - 1.0)
                elseif thermodynamics_h !== nothing
                    _, _, pressure, _, _, _ = _structured_raw_thermodynamics(
                        thermodynamics_h.U, thermodynamics_h.Q,
                        ii + NG, jj + NG, kk + NG;
                        background_cell=thermodynamics_h.B0_cell,
                        ind_faces=(thermodynamics_h.Bx_face,
                            thermodynamics_h.By_face, thermodynamics_h.Bz_face),
                        metrics=(thermodynamics_h.Areai, thermodynamics_h.nxi,
                            thermodynamics_h.nyi, thermodynamics_h.nzi,
                            thermodynamics_h.Areaj, thermodynamics_h.nxj,
                            thermodynamics_h.nyj, thermodynamics_h.nzj,
                            thermodynamics_h.Areak, thermodynamics_h.nxk,
                            thermodynamics_h.nyk, thermodynamics_h.nzk),
                        E_pert=thermodynamics_h.E_pert,
                        rho_e_aux=thermodynamics_h.rho_e_aux,
                    )
                    raw_pressure = Float64(pressure)
                    raw_internal_energy = raw_pressure / (Float64(γ) - 1.0)
                elseif equation_type == :MHD
                    _, _, _, raw_internal_energy, raw_pressure =
                        mhd_raw_thermo_components(
                            density, momentum_x, momentum_y, momentum_z,
                            total_energy,
                            Float64(q_h[ii, jj, kk, QBX]),
                            Float64(q_h[ii, jj, kk, QBY]),
                            Float64(q_h[ii, jj, kk, QBZ]),
                            Float64(γ),
                        )
                elseif isfinite(density) && density > 0.0
                    kinetic = 0.5 * (
                        momentum_x^2 + momentum_y^2 + momentum_z^2
                    ) / density
                    raw_internal_energy = total_energy - kinetic
                    raw_pressure = (Float64(γ) - 1.0) * raw_internal_energy
                else
                    raw_internal_energy = NaN
                    raw_pressure = NaN
                end
                if isnan(density)
                    if !isnan(local_min_density)
                        local_min_density = NaN
                        local_min_density_location = (Int(bid), ii, jj, kk)
                    end
                elseif !isnan(local_min_density) && density < local_min_density
                    local_min_density = density
                    local_min_density_location = (Int(bid), ii, jj, kk)
                end
                local_min_internal_energy = min(
                    local_min_internal_energy, raw_internal_energy,
                )
                local_min_pressure = min(local_min_pressure, raw_pressure)
            end
            if equation_type == :MHD && ct_mode && b.Bx_face !== nothing
                local_max_relative_divb = max(
                    local_max_relative_divb,
                    Float64(ct_initial_relative_face_divergence(b)),
                )
            end
        end
        any_nan_density = MPI.Allreduce(
            Int32(isnan(local_min_density)), MPI.MAX, MPI.COMM_WORLD,
        ) != 0
        if any_nan_density
            global_min_density = NaN
            local_owner_rank = isnan(local_min_density) ?
                run_state.world_rank : typemax(Int)
        else
            global_min_density = MPI.Allreduce(
                local_min_density, MPI.MIN, MPI.COMM_WORLD,
            )
            local_owner_rank = local_min_density == global_min_density ?
                run_state.world_rank : typemax(Int)
        end
        min_density_rank = MPI.Allreduce(
            local_owner_rank, MPI.MIN, MPI.COMM_WORLD,
        )
        owns_global_min = run_state.world_rank == min_density_rank
        min_density_block, min_density_i, min_density_j, min_density_k =
            ntuple(Val(4)) do component
                candidate = owns_global_min ?
                    local_min_density_location[component] : typemax(Int)
                MPI.Allreduce(candidate, MPI.MIN, MPI.COMM_WORLD)
            end
        any_nan_pressure = MPI.Allreduce(
            Int32(isnan(local_min_pressure)), MPI.MAX, MPI.COMM_WORLD,
        ) != 0
        global_min_pressure = any_nan_pressure ? NaN : MPI.Allreduce(
            local_min_pressure, MPI.MIN, MPI.COMM_WORLD,
        )
        any_nan_internal_energy = MPI.Allreduce(
            Int32(isnan(local_min_internal_energy)), MPI.MAX, MPI.COMM_WORLD,
        ) != 0
        global_min_internal_energy = any_nan_internal_energy ? NaN : MPI.Allreduce(
            local_min_internal_energy, MPI.MIN, MPI.COMM_WORLD,
        )
        any_nan_divb = MPI.Allreduce(
            Int32(isnan(local_max_relative_divb)), MPI.MAX, MPI.COMM_WORLD,
        ) != 0
        global_max_relative_divb = any_nan_divb ? NaN : MPI.Allreduce(
            local_max_relative_divb, MPI.MAX, MPI.COMM_WORLD,
        )
        return (
            u_delta_l2=sqrt(max(
                MPI.Allreduce(local_delta_sq, MPI.SUM, MPI.COMM_WORLD),
                0.0,
            )),
            mass=MPI.Allreduce(local_mass, MPI.SUM, MPI.COMM_WORLD),
            momentum_x=MPI.Allreduce(
                local_momentum_x, MPI.SUM, MPI.COMM_WORLD,
            ),
            momentum_y=MPI.Allreduce(
                local_momentum_y, MPI.SUM, MPI.COMM_WORLD,
            ),
            momentum_z=MPI.Allreduce(
                local_momentum_z, MPI.SUM, MPI.COMM_WORLD,
            ),
            energy=MPI.Allreduce(local_energy, MPI.SUM, MPI.COMM_WORLD),
            min_density=global_min_density,
            min_pressure=global_min_pressure,
            min_internal_energy=global_min_internal_energy,
            max_relative_divb=global_max_relative_divb,
            min_density_rank=min_density_rank,
            min_density_block=min_density_block,
            min_density_i=min_density_i,
            min_density_j=min_density_j,
            min_density_k=min_density_k,
        )
    end

    run_state.structured_post_task_callbacks[:post_maintenance] =
        (ctx, rt, node) -> begin
            state = run_state.structured_post_task_state[]
            step = state[:tt]
            step % 10000 == 0 && GC.gc(true)
            step % 10000 != 0 && step % 2000 == 0 && GC.gc(false)
            if _global_mass_enabled
                srv = MPI.Allreduce(structured_local_mass(run_state.blocks), MPI.SUM, MPI.COMM_WORLD)
                prev = _global_mass_prev[]
                _global_mass_prev[] = srv
                if run_state.global_mass_audit_log !== nothing
                    @printf(run_state.global_mass_audit_log, "%d %.12e %.12e %.4e\n",
                        step, srv, srv - prev, state[:current_dt])
                    flush(run_state.global_mass_audit_log)
                end
            end
            if run_state._evolution_witness_enabled &&
               (step == 1 || step % _evolution_witness_interval == 0 ||
                step == maxStep)
                witness = _structured_evolution_witness_measure()
                if run_state._evolution_witness_io[] !== nothing
                    @printf(
                        run_state._evolution_witness_io[],
                        "%d %.16e %.16e %.16e %.16e %.16e %.16e %.16e %.16e %.16e %.16e %.16e %.16e %d %d %d %d %d\n",
                        step, state[:current_dt], witness.u_delta_l2,
                        witness.mass, witness.momentum_x, witness.momentum_y,
                        witness.momentum_z, witness.energy,
                        witness.min_density, witness.min_pressure,
                        witness.min_internal_energy,
                        witness.max_relative_divb,
                        state[:committed_time], witness.min_density_rank,
                        witness.min_density_block, witness.min_density_i,
                        witness.min_density_j, witness.min_density_k,
                    )
                    flush(run_state._evolution_witness_io[])
                end
            end
            if run_state.world_rank == 0 && (step % 100 == 0 || step <= 20)
                println(">>> taskgraph post-step complete: step=$step")
                if get(state, :fringe_residual, -1.0) >= 0.0
                    @printf(
                        "  Fringe inlet residual = %.4e\n",
                        state[:fringe_residual],
                    )
                end
                if haskey(state, :entropy)
                    @static if equation_type == :MHD && isothermal_mhd
                        @printf(
                            "  entropy = %.8e (isothermal free energy, J)\n",
                            state[:entropy],
                        )
                    else
                        @printf("  entropy = %.8e\n", state[:entropy])
                    end
                end
                flush(stdout)
            end
            StructuredTaskDone
        end
    return nothing
end
