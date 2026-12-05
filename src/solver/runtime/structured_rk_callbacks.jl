if !@isdefined(CT_POSITIVITY_DIAGNOSTICS)
    Base.include(@__MODULE__, joinpath(@__DIR__, "..", "..", "core", "config", "reconstruction_config.jl"))
end

function initialize_structured_rk_node_accessors!(run_state::StructuredSolverState)
    # ------------------------------------------------------------------
    # Explicit RK3 task graph callbacks.  The callbacks intentionally call
    # the existing numerical kernels.  The graph owns only ordering,
    # communication barriers, and shared-workspace exclusivity.
    # ------------------------------------------------------------------
    run_state._structured_rk_stage_from_node = structured_task_stage
    run_state._structured_rk_block_from_node = structured_task_block

    run_state._structured_rk_a = function(stage::Integer)
        return structured_rk_weight(FT,stage)
    end

    run_state._structured_rk_fofc_iteration = node -> structured_task_iteration(node; required=false)
    run_state._structured_rk_is_fofc_auxiliary = structured_task_fofc_auxiliary
    step_ref = run_state.structured_rk_task_state
    run_state._structured_rk_fofc_task_active = node -> structured_task_fofc_active(node, step_ref[])
    run_state._structured_rk_junction_epoch = structured_task_junction_epoch

    # ── Phase 1D local-audit helpers (all no-ops unless enabled) ───────────────
    return nothing
end

function register_structured_rk_callbacks!(run_state::StructuredSolverState)
    run_state.structured_rk_task_callbacks = Dict{Symbol,Function}()
    run_state.structured_rk_task_callbacks[:rk_prepare] =
        (ctx, rt, node) -> begin
            _dp_t0 = isdefined(@__MODULE__, :_diag_prof_enter) ? _diag_prof_enter() : UInt64(0)
            try
                prepare_structured_rk_step!(structured_task_execution(ctx))
            finally
                _dp_t0 != UInt64(0) && isdefined(@__MODULE__, :_diag_prof_exit!) && _diag_prof_exit!(:prepare, _dp_t0)
            end
            StructuredTaskDone
        end
    run_state.structured_rk_task_callbacks[:rk_stage_prepare] =
        (ctx, rt, node) -> begin
            prepare_structured_rk_stage!(structured_task_execution(ctx), structured_task_stage(node))
            StructuredTaskDone
        end

    run_state.structured_rk_task_callbacks[:rk_fofc_iteration_begin] =
        (ctx,rt,node) -> begin
            task = structured_task_execution(ctx)
            structured_task_fofc_active(node, task.step) ||
                return StructuredTaskDone
            begin_structured_rk_fofc_iteration!(task)
            StructuredTaskDone
        end

    run_state.structured_rk_task_callbacks[:rk_fofc_iteration_finalize] =
        (ctx,rt,node) -> begin
            task = structured_task_execution(ctx)
            structured_task_fofc_active(node, task.step) ||
                return StructuredTaskDone
            stage = structured_task_stage(node)
            iteration = structured_task_iteration(node; required=false)
            finalize_structured_rk_fofc_iteration!(task, stage, iteration)
            StructuredTaskDone
        end

    run_state.structured_rk_task_callbacks[:rk_shock] =
        (ctx, rt, node) -> begin
            task = structured_task_execution(ctx)
            stage = structured_task_stage(node)
            state = task.step
            @static if !ct_troubled_mask_enabled
                stage == 1 || return StructuredTaskDone
            end
            _dp_t0 = isdefined(@__MODULE__, :_diag_prof_enter) ? _diag_prof_enter() : UInt64(0)
            try
                has_sflag = !ct_troubled_mask_enabled &&
                    hasproperty(task.workspace, :shared_shock_flag) &&
                    task.workspace.shared_shock_flag !== nothing
                has_sflag && fill!(task.workspace.shared_shock_flag, Int32(0))
                for (_, b) in task.mesh.blocks
                    nb_l = (
                        Int32(cld(b.Nx+2*NG, task.workspace.threads_light[1])),
                        Int32(cld(b.Ny+2*NG, task.workspace.threads_light[2])),
                        Int32(cld(b.Nz+2*NG, task.workspace.threads_light[3])),
                    )
                    @static if ct_troubled_mask_enabled
                        @gpu_launch threads=task.workspace.threads_light blocks=nb_l ct_troubled_cell_sensor_kernel!(
                            b.ϕ,b.Q,b.Vol,
                            b.Areai,b.nxi,b.nyi,b.nzi,
                            b.Areaj,b.nxj,b.nyj,b.nzj,
                            b.Areak,b.nxk,b.nyk,b.nzk,
                            Int32(b.Nx),Int32(b.Ny),Int32(b.Nz),
                        )
                    else
                        if has_sflag
                            @gpu_launch threads=task.workspace.threads_light blocks=nb_l shockSensor(
                                b.ϕ,b.Q,b.Nx,b.Ny,b.Nz,
                                task.workspace.shared_shock_flag,FT(hybrid_ϕ1),
                            )
                        else
                            @gpu_launch threads=task.workspace.threads_light blocks=nb_l shockSensor(
                                b.ϕ,b.Q,b.Nx,b.Ny,b.Nz,
                            )
                        end
                    end
                    @check_nan(
                        b.ϕ,"ϕ after task graph shock sensor",
                        b.id,task.mesh.world_rank,state[:tt],task.diagnostics,
                    )
                end
            finally
                _dp_t0 != UInt64(0) && isdefined(@__MODULE__, :_diag_prof_exit!) && _diag_prof_exit!(:shock, _dp_t0)
            end
            StructuredTaskDone
        end
    @static if ct_troubled_mask_enabled
        troubled_mask_task_context = CTTroubledMaskTaskContext(
            run_state.mesh.blocks, run_state.mesh.connectivity, run_state.mesh.Block_Nprocs, run_state.mesh.rank_offsets,
            run_state.mesh.Nx_b, run_state.mesh.Ny_b, run_state.mesh.Nz_b, run_state.communication.ghost_pool, run_state.communication.block_comms, run_state.mesh.face_bc,
        )
        run_state.structured_rk_task_callbacks[:rk_shock_halo] =
            let task_context = troubled_mask_task_context
                (ctx, rt, node) -> begin
                    status = _ct_troubled_mask_halo_task!(task_context)
                    @static if !ct_troubled_state_enabled
                        prepare_structured_rk_wlsq_gradients!(structured_task_execution(ctx))
                    end
                    return status
                end
            end
    else
        run_state.structured_rk_task_callbacks[:rk_shock_halo] =
            (ctx, rt, node) -> begin
                task = structured_task_execution(ctx)
                stage = structured_task_stage(node)
                if stage == 1
                    conn = hasproperty(task.mesh, :connectivity) ? task.mesh.connectivity : nothing
                    pool = hasproperty(task.communication, :ghost_pool) ? task.communication.ghost_pool : nothing
                    has_interblock = conn !== nothing && !isempty(conn) && pool !== nothing
                    ϕ_arrays = has_interblock ? Dict(
                        bid => reshape(b.ϕ, size(b.ϕ, 1), size(b.ϕ, 2), size(b.ϕ, 3), 1)
                        for (bid, b) in task.mesh.blocks
                    ) : nothing
                    if has_interblock
                        copy_ghost_face!(
                            task.mesh.blocks, conn, task.mesh.Block_Nprocs, task.mesh.rank_offsets,
                            task.mesh.Nx_b, task.mesh.Ny_b, task.mesh.Nz_b, :ϕ, 1, pool;
                            full_range=false, target_arrays=ϕ_arrays,
                        )
                    end
                    _run_shock_bid! = (bid, failure_domain) -> begin
                        b = task.mesh.blocks[bid]
                        ϕ_4d = ϕ_arrays === nothing ?
                            reshape(b.ϕ, size(b.ϕ, 1), size(b.ϕ, 2), size(b.ϕ, 3), 1) :
                            ϕ_arrays[bid]
                        exchange_ghost(
                            ϕ_4d,1,task.communication.block_comms[bid],b.Nx,b.Ny,b.Nz,
                            b.sbuf_hx,b.sbuf_dx,b.rbuf_hx,b.rbuf_dx,
                            b.sbuf_hy,b.sbuf_dy,b.rbuf_hy,b.rbuf_dy,
                            b.sbuf_hz,b.sbuf_dz,b.rbuf_hz,b.rbuf_dz;
                            sbuf_hx2=b.sbuf_hx2,sbuf_dx2=b.sbuf_dx2,
                            rbuf_hx2=b.rbuf_hx2,rbuf_dx2=b.rbuf_dx2,
                            sbuf_hy2=b.sbuf_hy2,sbuf_dy2=b.sbuf_dy2,
                            rbuf_hy2=b.rbuf_hy2,rbuf_dy2=b.rbuf_dy2,
                            sbuf_hz2=b.sbuf_hz2,sbuf_dz2=b.sbuf_dz2,
                            rbuf_hz2=b.rbuf_hz2,rbuf_dz2=b.rbuf_dz2,
                            failure_domain=failure_domain,
                            periodic_faces=task.mesh._structured_periodic_face_mask(bid),
                            rank_coords=(b.rx,b.ry,b.rz),
                            rank_dims=Tuple(task.mesh.Block_Nprocs[bid+1]),
                        )
                    end
                    if hasproperty(task.operations, :block_wave_slot!) && hasproperty(task.operations, :block_waves)
                        for wave in task.operations.block_waves()
                            task.operations.block_wave_slot!(wave;
                                context=(stage=stage, step=task.step[:tt])) do bid, failure_domain
                                _run_shock_bid!(bid, failure_domain)
                            end
                        end
                    else
                        for bid in 0:(length(task.mesh.Block_Nprocs)-1)
                            task.operations.block_slot!(bid;
                                context=(stage=stage, step=task.step[:tt])) do failure_domain
                                _run_shock_bid!(bid, failure_domain)
                            end
                        end
                    end
                    if has_interblock
                        copy_ghost_face!(
                            task.mesh.blocks, conn, task.mesh.Block_Nprocs, task.mesh.rank_offsets,
                            task.mesh.Nx_b, task.mesh.Ny_b, task.mesh.Nz_b, :ϕ, 1, pool;
                            full_range=true, delta_mode=true, target_arrays=ϕ_arrays,
                        )
                    end
                    has_sflag = !ct_troubled_state_enabled &&
                        hasproperty(task.workspace, :shared_shock_flag) &&
                        task.workspace.shared_shock_flag !== nothing &&
                        hasproperty(task.workspace, :shared_shock_flag_host) &&
                        task.workspace.shared_shock_flag_host !== nothing
                    if has_sflag || (isdefined(@__MODULE__, :MPI) && MPI.Initialized() &&
                        MPI.Comm_size(MPI.COMM_WORLD) > 1) || debug_nan
                        gpu_sync()
                    end
                    if has_sflag
                        copyto!(task.workspace.shared_shock_flag_host, task.workspace.shared_shock_flag)
                        local_shock = task.workspace.shared_shock_flag_host[1] != Int32(0)
                        global_shock = (isdefined(@__MODULE__, :MPI) && MPI.Initialized() &&
                            MPI.Comm_size(MPI.COMM_WORLD) > 1) ?
                            (MPI.Allreduce(local_shock ? Int32(1) : Int32(0), MPI.MAX, MPI.COMM_WORLD) != Int32(0)) :
                            local_shock
                        task.step[:eigen_has_shock] = global_shock
                    end
                end
                @static if !ct_troubled_state_enabled
                    prepare_structured_rk_wlsq_gradients!(task)
                end
                StructuredTaskDone
            end
    end

    run_state.structured_rk_task_callbacks[:rk_troubled_state]=
        (ctx,rt,node)->begin
            task = structured_task_execution(ctx)
            @static if ct_troubled_state_enabled
                task.communication.ct_derivation_halo_plan === nothing && error(
                    "CT troubled-state derivation halo was not initialized",
                )
                for (bid,b) in task.mesh.blocks
                    rank_coordinates=(Int(b.rx),Int(b.ry),Int(b.rz))
                    rank_dimensions=Tuple(Int.(task.mesh.Block_Nprocs[bid+1]))
                    physical_faces=ntuple(Val(6)) do face_id
                        direction=fld(face_id+1,2)
                        owns_face=isodd(face_id) ?
                            rank_coordinates[direction]==0 :
                            rank_coordinates[direction]==rank_dimensions[direction]-1
                        boundary_type=Int32(get(
                            task.mesh.face_bc,(bid,face_id),BC_INTERBLOCK,
                        ))
                        owns_face && _ct_is_physical_boundary_type(boundary_type)
                    end
                    comm_faces=ntuple(Val(6)) do face_id
                        direction=fld(face_id+1,2)
                        boundary_type=Int32(get(
                            task.mesh.face_bc,(bid,face_id),BC_INTERBLOCK,
                        ))
                        local_periodic=rank_dimensions[direction]==1 &&
                                       boundary_type==Int32(BC_PERIODIC)
                        !physical_faces[face_id] && !local_periodic
                    end
                    ct_apply_troubled_q!(
                        b,task.communication.ct_derivation_halo_plan.halos[bid],
                        b.Nx,b.Ny,b.Nz;
                        physical_faces=physical_faces,
                        positivity_meta=task.workspace.shared_ct_pos_meta,
                        comm_faces=comm_faces,
                    )
                    # The shell recovery above can overwrite a locally
                    # periodic Q ghost after the stage halo transaction has
                    # already selected its opposite-side physical owner.  In
                    # thin directions (Nz < NG is common for 2-D runs), that
                    # stale shell value is then visible to WENO/POINT6.  Make
                    # troubled-state recovery finish with the same periodic
                    # ownership contract as the regular Q/B0 derivation path.
                    local_periodic = ct_local_periodic_directions(
                        bid,task.mesh.face_bc,task.mesh.Block_Nprocs,BC_PERIODIC,
                    )
                    ct_fill_periodic_cell_state!(
                        b.Q,Nprim,b.Nx,b.Ny,b.Nz,local_periodic,
                    )
                    if b.B0_cell !== nothing
                        ct_fill_periodic_cell_state!(
                            b.B0_cell,3,b.Nx,b.Ny,b.Nz,local_periodic,
                        )
                    end
                end
                gpu_sync()
                prepare_structured_rk_wlsq_gradients!(task)
            end
            StructuredTaskDone
        end

    run_state.structured_rk_task_callbacks[:rk_resistive_pre] =
        (ctx, rt, node) -> begin
            task = structured_task_execution(ctx)
            bid = structured_task_block(node)
            haskey(task.mesh.blocks, bid) || return StructuredTaskDone
            b = task.mesh.blocks[bid]
            b.Bx_face === nothing && return StructuredTaskDone
            @static if @isdefined(CT_RESISTIVE_HODGE_COMPATIBLE) &&
                       CT_RESISTIVE_HODGE_COMPATIBLE
                task.operations.compute_resistive_ct_edge_emf!(
                    b; reset_edges=true, recompute_face_flux=true,
                    hodge_phase=:prepare_cells,
                )
            else
                task.operations.compute_resistive_ct_edge_emf!(
                    b; reset_edges=true, recompute_face_flux=true,
                )
                stage = structured_task_stage(node)
                state = task.step
                task.operations.finalize_local_ct_edge_emf!(bid, b;
                    metadata=(; step=state[:tt], stage, dt=state[:current_dt], phase=:rk,
                        time=LTS ? state[:active_time] : structured_rk_source_time(
                            structured_rk_step_parameters(state), stage)))
            end
            StructuredTaskDone
        end
    run_state.structured_rk_task_callbacks[:rk_resistive_pre_barrier] =
        (ctx, rt, node) -> begin
            task = structured_task_execution(ctx)
            @static if @isdefined(CT_RESISTIVE_HODGE_COMPATIBLE) &&
                       CT_RESISTIVE_HODGE_COMPATIBLE
                hodge_plan = resistive_hodge_halo_plan(task.communication)
                if hodge_plan !== nothing
                    sync_ct_resistive_hodge_cell_halo!(
                        task.workspace.resistive_hodge_buffers, hodge_plan,
                    )
                end
                sorted_hodge_bids = Int[]
                for bid in _cached_sorted_block_ids!(sorted_hodge_bids, task.mesh.blocks)
                    b = task.mesh.blocks[bid]
                    b.Bx_face === nothing && continue
                    task.operations.compute_resistive_ct_edge_emf!(
                        b; reset_edges=true, recompute_face_flux=true,
                        hodge_phase=:prepare_faces,
                    )
                end
                if hodge_plan !== nothing
                    sync_ct_resistive_hodge_face_halo!(
                        task.workspace.resistive_hodge_buffers, hodge_plan,
                    )
                end
                stage = structured_task_stage(node)
                state = task.step
                for bid in _cached_sorted_block_ids!(sorted_hodge_bids, task.mesh.blocks)
                    b = task.mesh.blocks[bid]
                    b.Bx_face === nothing && continue
                    task.operations.compute_resistive_ct_edge_emf!(
                        b; reset_edges=true, recompute_face_flux=true,
                        hodge_phase=:compute_edges,
                    )
                    task.operations.finalize_local_ct_edge_emf!(bid, b;
                        metadata=(; step=state[:tt], stage, dt=state[:current_dt], phase=:rk,
                            time=LTS ? state[:active_time] : structured_rk_source_time(
                                structured_rk_step_parameters(state), stage)))
                end
            end
            ct_sync_rank_sheets!(
                task.mesh.blocks, task.communication.block_comms, task.mesh.Block_Nprocs;
                face_bc=task.mesh.face_bc,
                sync_face_flux=false, sync_edges=true,
            )
            ct_sync_interface_sheets!(
                task.mesh.blocks, task.communication.ct_sync_plan;
                sync_face_flux=false, sync_edges=true,
            )
            ct_sync_junction_edges!(task.mesh.blocks, task.communication.ct_junction_plan)
            if isdefined(@__MODULE__, :snapshot_structured_resistive_edge_emf!)
                snapshot_structured_resistive_edge_emf!(task)
            end
            @static if @isdefined(CT_RESISTIVE_HODGE_COMPATIBLE) &&
                       CT_RESISTIVE_HODGE_COMPATIBLE
                prepare_structured_hodge_covectors!(task, :total)
            end
            StructuredTaskDone
        end

    run_state.structured_rk_task_callbacks[:rk_flux] =
        (ctx, rt, node) -> begin
            task = structured_task_execution(ctx)
            structured_task_fofc_active(node, task.step) ||
                return StructuredTaskDone
            stage = structured_task_stage(node)
            bid = structured_task_block(node)
            haskey(task.mesh.blocks, bid) || return StructuredTaskDone
            b = task.mesh.blocks[bid]
            compute_structured_rk_face_fluxes!(task, b, stage, bid, node)
            StructuredTaskDone
        end

    run_state.structured_rk_task_callbacks[:rk_face_average] =
        (ctx, rt, node) -> begin
            task = structured_task_execution(ctx)
            structured_task_fofc_active(node, task.step) ||
                return StructuredTaskDone
            bid = structured_task_block(node)
            haskey(task.mesh.blocks,bid) || return StructuredTaskDone
            b=task.mesh.blocks[bid]
            average_structured_rk_face_fluxes!(task, b, bid, node)
            StructuredTaskDone
        end

    run_state.structured_rk_task_callbacks[:rk_fofc_correct] =
        (ctx,rt,node) -> begin
            task = structured_task_execution(ctx)
            structured_task_fofc_active(node, task.step) ||
                return StructuredTaskDone
            bid = structured_task_block(node)
            haskey(task.mesh.blocks,bid) || return StructuredTaskDone
            b = task.mesh.blocks[bid]
            correct_structured_rk_fofc_fluxes!(task, b, bid, node)
            StructuredTaskDone
        end

    run_state.structured_rk_task_callbacks[:rk_fofc_scale] =
        (ctx,rt,node) -> begin
            task = structured_task_execution(ctx)
            structured_task_fofc_active(node, task.step) ||
                return StructuredTaskDone
            bid = structured_task_block(node)
            haskey(task.mesh.blocks,bid) || return StructuredTaskDone
            scale_structured_rk_fofc_transport!(task, bid, node)
            StructuredTaskDone
        end

    run_state.structured_rk_task_callbacks[:rk_diffusive_flux] =
        (ctx, rt, node) -> begin
            task = structured_task_execution(ctx)
            structured_task_fofc_active(node, task.step) ||
                return StructuredTaskDone
            stage=structured_task_stage(node)
            bid=structured_task_block(node)
            haskey(task.mesh.blocks,bid) || return StructuredTaskDone
            b=task.mesh.blocks[bid]
            compute_structured_rk_diffusive_fluxes!(task, b, stage, bid, node)
            StructuredTaskDone
        end

    run_state.structured_rk_task_callbacks[:rk_edge_emf] =
        (ctx, rt, node) -> begin
            task = structured_task_execution(ctx)
            structured_task_fofc_active(node, task.step) ||
                return StructuredTaskDone
            stage = structured_task_stage(node)
            bid = structured_task_block(node)
            haskey(task.mesh.blocks, bid) || return StructuredTaskDone
            b = task.mesh.blocks[bid]
            fofc_iteration = structured_task_iteration(node; required=false)
            b.Bx_face === nothing && return StructuredTaskDone
            build_structured_rk_edge_emf!(task, b, stage, bid, fofc_iteration, node)
            StructuredTaskDone
        end

    run_state.structured_rk_task_callbacks[:rk_fofc_detect] =
        (ctx,rt,node) -> begin
            task = structured_task_execution(ctx)
            structured_task_fofc_active(node, task.step) ||
                return StructuredTaskDone
            stage = structured_task_stage(node)
            bid = structured_task_block(node)
            haskey(task.mesh.blocks,bid) || return StructuredTaskDone
            b = task.mesh.blocks[bid]
            detect_structured_rk_fofc_candidate!(task, b, stage)
            StructuredTaskDone
        end

    run_state.structured_rk_task_callbacks[:rk_fofc_commit] =
        (ctx,rt,node) -> begin
            task = structured_task_execution(ctx)
            structured_task_fofc_active(node, task.step) ||
                return StructuredTaskDone
            bid = structured_task_block(node)
            haskey(task.mesh.blocks,bid) || return StructuredTaskDone
            commit_structured_rk_fofc_flags!(task, bid)
            StructuredTaskDone
        end

    run_state.structured_rk_task_callbacks[:rk_fofc_flag_sync] =
        (ctx,rt,node) -> begin
            task = structured_task_execution(ctx)
            structured_task_fofc_active(node, task.step) ||
                return StructuredTaskDone
            synchronize_structured_rk_fofc_flags!(task)
            StructuredTaskDone
        end

    run_state.structured_rk_task_callbacks[:rk_source] =
        (ctx, rt, node) -> begin
            task = structured_task_execution(ctx)
            bid = structured_task_block(node)
            haskey(task.mesh.blocks, bid) || return StructuredTaskDone
            b = task.mesh.blocks[bid]
            stage = structured_task_stage(node)
            _dp_t0 = isdefined(@__MODULE__, :_diag_prof_enter) ? _diag_prof_enter() : UInt64(0)
            try
                build_structured_rk_source_candidate!(task, b, stage, bid)
            finally
                _dp_t0 != UInt64(0) && isdefined(@__MODULE__, :_diag_prof_exit!) && _diag_prof_exit!(:source, _dp_t0)
            end
            StructuredTaskDone
        end

    run_state.structured_rk_task_callbacks[:rk_divergence] =
        (ctx, rt, node) -> begin
            task = structured_task_execution(ctx)
            stage = structured_task_stage(node)
            bid = structured_task_block(node)
            haskey(task.mesh.blocks, bid) || return StructuredTaskDone
            b = task.mesh.blocks[bid]
            _dp_t0 = isdefined(@__MODULE__, :_diag_prof_enter) ? _diag_prof_enter() : UInt64(0)
            try
                apply_structured_rk_cell_transport!(task, b, stage, bid, node)
            finally
                _dp_t0 != UInt64(0) && isdefined(@__MODULE__, :_diag_prof_exit!) && _diag_prof_exit!(:div, _dp_t0)
            end
            StructuredTaskDone
        end

    run_state.structured_rk_task_callbacks[:rk_edge_sync] =
        (ctx, rt, node) -> begin
            task = structured_task_execution(ctx)
            structured_task_fofc_active(node, task.step) ||
                return StructuredTaskDone
            if node.metadata.phase === :rk &&
               isdefined(@__MODULE__, :_ct_fofc_stage_cache_for) &&
               _ct_fofc_stage_edges_reusable(
                   _ct_fofc_stage_cache_for(task), task.step,
                   structured_task_stage(node),
               )
                return StructuredTaskDone
            end
            sync_structured_rk_ct_edges!(task)
            StructuredTaskDone
        end
    run_state.structured_rk_task_callbacks[:rk_junction_solve] =
        (ctx, rt, node) -> begin
            task = structured_task_execution(ctx)
            structured_task_fofc_active(node, task.step) ||
                return StructuredTaskDone
            if node.metadata.phase === :rk &&
               isdefined(@__MODULE__, :_ct_fofc_stage_cache_for) &&
               _ct_fofc_stage_edges_reusable(
                   _ct_fofc_stage_cache_for(task), task.step,
                   structured_task_stage(node),
               )
                jplan = task.communication.ct_junction_plan
                if jplan !== nothing && jplan.generalized && isempty(jplan.topologies)
                    jplan.solved_epoch = (Int(task.step[:tt]), Int(structured_task_stage(node)))
                end
                return StructuredTaskDone
            end
            stage = structured_task_stage(node)
            state = task.step
            solve_structured_rk_ct_junctions!(task, node)
            StructuredTaskDone
        end
    run_state.structured_rk_task_callbacks[:rk_face_b_update] =
        (ctx, rt, node) -> begin
            task = structured_task_execution(ctx)
            bid = structured_task_block(node)
            haskey(task.mesh.blocks, bid) || return StructuredTaskDone
            b = task.mesh.blocks[bid]
            b.Bx_face === nothing && return StructuredTaskDone
            stage = structured_task_stage(node)
            state = task.step
            update_structured_rk_ct_faces!(task, b, stage, bid, node)
            StructuredTaskDone
        end
    run_state.structured_rk_task_callbacks[:rk_face_barrier] =
        (ctx, rt, node) -> begin
            task = structured_task_execution(ctx)
            state = task.step
            stage = structured_task_stage(node)
            synchronize_structured_rk_ct_faces!(task, stage, node)
            StructuredTaskDone
        end
    run_state.structured_rk_task_callbacks[:rk_divergence_barrier] =
        StructuredTaskNoop("all block divergences already completed; non-CT join before stage sync")
    run_state.structured_rk_task_callbacks[:rk_stage_sync] =
        (ctx, rt, node) -> begin
            task = structured_task_execution(ctx)
            state = task.step
            stage = structured_task_stage(node)
            finalize_structured_rk_stage!(task, stage, node)
            StructuredTaskDone
        end
    run_state.structured_rk_task_callbacks[:rk_positivity] =
        (ctx, rt, node) -> begin
            task = structured_task_execution(ctx)
            state = task.step
            stage = structured_task_stage(node)
            report_structured_rk_positivity!(task, stage)
            StructuredTaskDone
        end
    run_state.structured_rk_task_callbacks[:rk_trailing_split_source] =
        (ctx, rt, node) -> begin
            task = structured_task_execution(ctx)
            state = task.step
            split_source_active = apply_structured_split_sources!(
                task.mesh.blocks, FT(0.5) * state[:current_dt], nthreads;
                workspace=task.workspace.structured_split_source_buffers,
                time=state[:active_time]+FT(0.5)*state[:current_dt],
                repair_count=hasproperty(task.workspace, :shared_positivity_count) ?
                    task.workspace.shared_positivity_count : nothing,
                comm=isdefined(@__MODULE__, :MPI) ? MPI.COMM_WORLD : nothing,
                ch_glm=(hasproperty(task, :control) && hasproperty(task.control, :ch_glm_current) &&
                    task.control.ch_glm_current !== nothing ? FT(task.control.ch_glm_current) : zero(FT)),
            )
            state[:split_source_active] = split_source_active
            if split_source_active
                task.operations.sync_blocks!(
                    state[:active_time] + state[:current_dt];
                    step=state[:tt], rk_stage=4,
                )
            end
            StructuredTaskDone
        end
    return nothing
end
