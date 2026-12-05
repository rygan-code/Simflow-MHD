"""Synchronize block halos (with optional next-stage interior overlap) and validate NaNs."""
function recover_structured_rk_stage!(task, stage::Integer)
    state = task.step
    @static if @isdefined(positivity_abort_collective!) &&
               !(@isdefined(equation_type) && equation_type == :MHD &&
                 @isdefined(ct_mode) && ct_mode)
        comm = isdefined(@__MODULE__, :MPI) ? MPI.COMM_WORLD : nothing
        rank_id = isdefined(task, :mesh) && isdefined(task.mesh, :world_rank) ?
            task.mesh.world_rank : 0
        multi_rank_strict = comm !== nothing &&
            isdefined(MPI, :Initialized) && isdefined(MPI, :Comm_size) &&
            MPI.Initialized() && MPI.Comm_size(comm) > 1
        if get(state, :rk_positivity_deferred, false) && (multi_rank_strict || stage == 3)
            state[:rk_positivity_deferred] = false
            pos_report = positivity_report_or_throw!(
                task.workspace.shared_positivity_count;
                context="structured taskgraph rank=$rank_id step=$(state[:tt]) RK=$stage",
                defer_throw=true,
            )
            local_violation = pos_report.message
        else
            local_violation = haskey(state, :rk_positivity_violation) ?
                pop!(state, :rk_positivity_violation, nothing) : nothing
        end
        positivity_abort_collective!(
            local_violation;
            context="structured taskgraph rank=$rank_id step=$(state[:tt]) RK=$stage",
            comm=comm,
        )
    end
    task.communication.structured_interior_ready[] = false
    interior_compute = if stage < 3 && task.communication.structured_overlap_enabled
        slot -> begin
            ws = task.workspace
            pt_Fx = ws.shared_Fx
            pt_Fy = ws.shared_Fy
            pt_Fz = ws.shared_Fz
            pt_Fvx = ws.shared_Fvx
            pt_Fvy = ws.shared_Fvy
            pt_Fvz = ws.shared_Fvz
            for (_, b) in task.mesh.blocks
                local_periodic = isdefined(@__MODULE__, :ct_local_periodic_directions) ?
                    ct_local_periodic_directions(
                        b.id, task.mesh.face_bc, task.mesh.Block_Nprocs, BC_PERIODIC,
                    ) : ntuple(axis -> task.mesh.Block_Nprocs[b.id + 1][axis] == 1 &&
                        get(task.mesh.face_bc, (b.id, 2axis - 1), Int32(-1)) == BC_PERIODIC &&
                        get(task.mesh.face_bc, (b.id, 2axis), Int32(-1)) == BC_PERIODIC, Val(3))
                compute_structured_interior_face_fluxes!(
                    b, state[:current_dt], b.ϕ,
                    pt_Fx, pt_Fy, pt_Fz,
                    ws.shared_rho_sum_x, ws.shared_rho_sum_y, ws.shared_rho_sum_z,
                    pt_Fvx, pt_Fvy, pt_Fvz,
                    ws.threads_recon_i, ws.threads_recon_j, ws.threads_recon_k,
                    ws.threads_visc_i, ws.threads_visc_j, ws.threads_visc_k,
                    (hasproperty(task.communication, :execution_owner) &&
                        isdefined(@__MODULE__, :_structured_compute_stream) ?
                        _structured_compute_stream(task.communication) :
                        task.communication.compute_stream), Int32(stage + 1),
                    ws.shared_ct_pos_meta, ws.shared_ct_pos_values,
                    ws.shared_em_x, ws.shared_em_y, ws.shared_em_z,
                    ws.shared_producer_flux_x, ws.shared_producer_flux_y, ws.shared_producer_flux_z;
                    local_periodic=local_periodic,
                    ch_glm=(hasproperty(task, :control) && hasproperty(task.control, :ch_glm_current) &&
                        task.control.ch_glm_current !== nothing ? FT(task.control.ch_glm_current) : zero(FT)),
                    cache_i=ws.cache_i, cache_j=ws.cache_j, cache_k=ws.cache_k,
                    weno7_fail_meta=ws.weno7_fail_meta, weno7_fail_value=ws.weno7_fail_value,
                    run_shock_pass=get(state, :eigen_has_shock, true),
                )
            end
            task.communication.structured_interior_ready[] = true
        end
    else
        nothing
    end
    _dp_mh0 = isdefined(@__MODULE__, :_diag_prof_enter) ? _diag_prof_enter() : UInt64(0)
    try
        task.operations.sync_blocks!(
            LTS ? state[:active_time] : structured_rk_output_time(
                structured_rk_step_parameters(state), stage,
            ); step=state[:tt], rk_stage=stage,
            compute_fn=interior_compute,
        )
    finally
        _dp_mh0 != UInt64(0) && isdefined(@__MODULE__, :_diag_prof_exit!) && _diag_prof_exit!(:mpi_halo, _dp_mh0)
    end
    for (_, b) in task.mesh.blocks
        @check_nan(
            b.Q, "Q after task graph RK stage sync",
            b.id, task.mesh.world_rank, state[:tt], task.diagnostics,
        )
    end
    return nothing
end
