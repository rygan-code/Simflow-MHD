if !@isdefined(implicit_physical_history)
    include(joinpath(@__DIR__, "..", "..", "time", "implicit", "structured_implicit_state.jl"))
end
include(joinpath(@__DIR__, "..", "..", "time", "implicit", "structured_implicit_acceptance.jl"))

function initialize_structured_implicit_steps!(run_state::StructuredSolverState)
    function _structured_implicit_task_precompute_dt!(
        task, state::AbstractDict{Symbol,Any},
    )
        @static if !@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE
            if equation_type == :MHD && !ct_mode
                local_speed = zero(FT)
                for (_, block) in task.mesh.blocks
                    block_cf = glm_max_signal_speed(block.Q, block.Nx, block.Ny, block.Nz)
                    local_speed = (!isfinite(local_speed) || !isfinite(block_cf)) ?
                        FT(NaN) : max(local_speed, block_cf)
                end
                any_bad_ch = MPI.Allreduce(
                    (!isfinite(local_speed) || local_speed < zero(FT)) ? Int32(1) : Int32(0),
                    MPI.MAX, MPI.COMM_WORLD,
                )
                any_bad_ch != Int32(0) && error("Non-finite GLM signal speed detected")
                task.control.ch_glm_current = max(
                    MPI.Allreduce(local_speed, MPI.MAX, MPI.COMM_WORLD), FT(1.0e-10))
            end
        end
        if adaptive_dt || !isdefined(@__MODULE__, :dt)
            task.control.dt_min = FT(1e10)
            for (_, b) in task.mesh.blocks
                nb = (
                    cld(b.Nx + 2*NG, nthreads[1]),
                    cld(b.Ny + 2*NG, nthreads[2]),
                    cld(b.Nz + 2*NG, nthreads[3]),
                )
                @gpu_launch threads=nthreads blocks=nb compute_dt(
                    b.LTS_dt, b.Q, b.Vol, b.Areai, b.Areaj, b.Areak,
                    b.nxi, b.nyi, b.nzi, b.nxj, b.nyj, b.nzj,
                    b.nxk, b.nyk, b.nzk, b.Nx, b.Ny, b.Nz,
                    equation_type == :MHD && !ct_mode ?
                        (hasproperty(task, :control) && hasproperty(task.control, :ch_glm_current) &&
                         task.control.ch_glm_current !== nothing ? FT(task.control.ch_glm_current) : zero(FT)) :
                        zero(FT),
                )
                dt_local = FT(mapreduce(
                    value -> ifelse(isfinite(value), ifelse(value > zero(FT), value, FT(Inf)), FT(NaN)),
                    (a, b) -> ifelse(isnan(a) || isnan(b), FT(NaN), ifelse(a < b, a, b)),
                    b.LTS_dt; init=FT(Inf),
                ))
                task.control.dt_min = (isnan(task.control.dt_min) || isnan(dt_local)) ?
                    FT(NaN) : min(task.control.dt_min, dt_local)
            end
            any_nonfinite = MPI.Allreduce(
                !isfinite(task.control.dt_min) ? Int32(1) : Int32(0), MPI.MAX, MPI.COMM_WORLD,
            )
            any_nonfinite != Int32(0) && error("Non-finite adaptive dt detected in LTS_dt")
            local_implicit_CFL = implicit_CFL
            implicit_start = state[:implicit_start]
            if isdefined(@__MODULE__, :implicit_CFL_max) &&
               isdefined(@__MODULE__, :implicit_CFL_ramp_steps)
                step_offset = max(0, state[:tt] - implicit_start)
                ramp_factor = min(
                    one(FT), FT(step_offset) / FT(implicit_CFL_ramp_steps),
                )
                local_implicit_CFL = implicit_CFL + ramp_factor * (
                    implicit_CFL_max - implicit_CFL
                )
            end
            state[:current_dt] = MPI.Allreduce(
                task.control.dt_min, MPI.MIN, MPI.COMM_WORLD,
            ) * (local_implicit_CFL / CFL)
        else
            state[:current_dt] = FT(dt)
        end
        isfinite(state[:current_dt]) && state[:current_dt] > zero(FT) || error(
            "implicit task graph produced invalid dt at step $(state[:tt])",
        )
        if dual_time
            state[:current_dt] = bdf2_limit_step(state[:current_dt], task.control.bdf2_previous_dt;
                                               growth_limit=task.control.bdf2_growth_limit)
        end
        state[:current_dt] = min(state[:current_dt],FT(task.control.max_time_limit-state[:active_time]))
        # Time-dependent BCs and sources in the BDF residual are evaluated at
        # the physical state being solved for, not at the committed old state.
        state[:implicit_time] = state[:active_time] + state[:current_dt]
        return nothing
    end

    function _structured_implicit_task_precompute_forcing!(
        task, state::AbstractDict{Symbol,Any},
    )
        state[:forcex] = task.control.forcex
        state[:flowx] = task.control.flowx
        state[:cmf_f1_val] = task.control.cmf_f1_val
        state[:deschamps_f1_val] = task.control.deschamps_f1_val
        state[:deschamps_flowx_val] = task.control.deschamps_flowx_val
        @static if !@isdefined(ENABLE_FLOW_CONTROL_MODULE) || ENABLE_FLOW_CONTROL_MODULE
            if flow_forcing
                if forcing_mode == 1
                    state[:forcex], state[:flowx] = Update_bulk_force_params(
                        task.mesh.blocks, state[:tt], 1, MPI.COMM_WORLD, task.mesh.world_rank,
                    )
                elseif forcing_mode == 2
                    state[:cmf_f1_val] = Update_const_massflux_params(
                        task.mesh.blocks, state[:tt], 1, state[:current_dt],
                        MPI.COMM_WORLD, task.mesh.world_rank,
                    )
                elseif forcing_mode == 3 ||
                       (isdefined((@__MODULE__), :cebl_forcing) && (@__MODULE__).cebl_forcing)
                    cebl_main_blocks = isdefined(@__MODULE__, :_cebl_main_block_count) ?
                        _cebl_main_block_count(length(task.mesh.Block_Nprocs)) : 5
                    forcing_blocks = (
                        isdefined((@__MODULE__), :cebl_forcing) && (@__MODULE__).cebl_forcing
                    ) ? Dict{Int,Block}(
                        id => b for (id, b) in task.mesh.blocks if id >= cebl_main_blocks
                    ) : task.mesh.blocks
                    state[:deschamps_f1_val], state[:deschamps_flowx_val] =
                        Update_deschamps_pipe_params(
                            forcing_blocks, state[:tt], 1, state[:current_dt],
                            MPI.COMM_WORLD, task.mesh.world_rank,
                        )
                end
            end
            if test_case == "HIT" || test_case == "MHDHIT"
                hit_values = Update_HIT_forcing(
                    task.mesh.blocks, hit_forcing_A, MPI.COMM_WORLD, task.mesh.world_rank,
                    state[:tt], 1,
                )
                state[:hit_u_mean] = hit_values[1]
                state[:hit_v_mean] = hit_values[2]
                state[:hit_w_mean] = hit_values[3]
                state[:hit_Bx_mean] = hit_values[4]
                state[:hit_By_mean] = hit_values[5]
                state[:hit_Bz_mean] = hit_values[6]
            end
        end
        return nothing
    end

    function _structured_implicit_task_precompute_shock!(
        task, state::AbstractDict{Symbol,Any},
    )
        for bid in sort!(collect(keys(task.mesh.blocks)))
            b = task.mesh.blocks[bid]
            nb_l = (
                Int32(cld(b.Nx + 2*NG, task.workspace.threads_light[1])),
                Int32(cld(b.Ny + 2*NG, task.workspace.threads_light[2])),
                Int32(cld(b.Nz + 2*NG, task.workspace.threads_light[3])),
            )
            @gpu_launch threads=task.workspace.threads_light blocks=nb_l shockSensor(
                b.ϕ, b.Q, b.Nx, b.Ny, b.Nz,
            )
        end
        conn = hasproperty(task.mesh, :connectivity) ? task.mesh.connectivity : nothing
        pool = hasproperty(task.communication, :ghost_pool) ? task.communication.ghost_pool : nothing
        has_interblock = conn !== nothing && !isempty(conn) && pool !== nothing
        ϕ_arrays = Dict(
            bid => reshape(b.ϕ, size(b.ϕ, 1), size(b.ϕ, 2), size(b.ϕ, 3), 1)
            for (bid, b) in task.mesh.blocks
        )
        if has_interblock
            gpu_sync()
            copy_ghost_face!(
                task.mesh.blocks, conn, task.mesh.Block_Nprocs, task.mesh.rank_offsets,
                task.mesh.Nx_b, task.mesh.Ny_b, task.mesh.Nz_b, :ϕ, 1, pool;
                full_range=false, target_arrays=ϕ_arrays,
            )
        end
        for bid in sort!(collect(keys(task.mesh.blocks)))
            b = task.mesh.blocks[bid]
            exchange_ghost(
                ϕ_arrays[bid], 1, task.communication.block_comms[b.id], b.Nx, b.Ny, b.Nz,
                b.sbuf_hx, b.sbuf_dx, b.rbuf_hx, b.rbuf_dx,
                b.sbuf_hy, b.sbuf_dy, b.rbuf_hy, b.rbuf_dy,
                b.sbuf_hz, b.sbuf_dz, b.rbuf_hz, b.rbuf_dz;
                sbuf_hx2=b.sbuf_hx2, sbuf_dx2=b.sbuf_dx2,
                rbuf_hx2=b.rbuf_hx2, rbuf_dx2=b.rbuf_dx2,
                sbuf_hy2=b.sbuf_hy2, sbuf_dy2=b.sbuf_dy2,
                rbuf_hy2=b.rbuf_hy2, rbuf_dy2=b.rbuf_dy2,
                sbuf_hz2=b.sbuf_hz2, sbuf_dz2=b.sbuf_dz2,
                rbuf_hz2=b.rbuf_hz2, rbuf_dz2=b.rbuf_dz2,
                periodic_faces=task.mesh._structured_periodic_face_mask(b.id),
                rank_coords=(b.rx, b.ry, b.rz),
                rank_dims=Tuple(task.mesh.Block_Nprocs[b.id + 1]),
            )
        end
        if has_interblock
            copy_ghost_face!(
                task.mesh.blocks, conn, task.mesh.Block_Nprocs, task.mesh.rank_offsets,
                task.mesh.Nx_b, task.mesh.Ny_b, task.mesh.Nz_b, :ϕ, 1, pool;
                full_range=true, delta_mode=true, target_arrays=ϕ_arrays,
            )
            gpu_sync()
        end
        return nothing
    end

    function _structured_implicit_task_prepare!(task, state::AbstractDict{Symbol,Any})
        step = state[:tt]
        state[:bdf2_active] = dual_time
        use_history = step > (isdefined(@__MODULE__, :dual_time_start_step) ?
                              dual_time_start_step : 1)
        state[:bdf2_coefficients] = bdf2_coefficients(
            state[:current_dt], use_history ? task.control.bdf2_previous_dt : nothing,
        )
        state[:stop] = false
        state[:last_update] = false
        state[:residual] = FT(Inf)
        state[:previous_residual] = FT(Inf)
        state[:best_residual] = FT(Inf)
        if state[:bdf2_active]
            seed_implicit_physical_history!(
                task.mesh.blocks, implicit_step_parameters(state);
                ch_glm=(@isdefined(equation_type) && equation_type == :MHD && !(@isdefined(ct_mode) && ct_mode) ?
                    _structured_ch_glm(task.control) : nothing),
            )
        end
        # The first implicit residual consumes the same halo state as every
        # later residual consumes after implicit_halo.  Making this seed
        # exchange explicit prevents the first BDF2 iteration from observing
        # a stale Q ghost layer.
        task.operations.sync_blocks!(
            state[:implicit_time]; step=step, rk_stage=10,
        )
        state[:prepared] = true
        return nothing
    end

    function _structured_implicit_local_state!(task, b, state)
        bid = b.id
        rank_dims = task.mesh.Block_Nprocs[bid+1]
        boundary_types,_ = _structured_face_boundary_data(task.mesh.face_bc,task.mesh.bc_params,bid)
        local_periodic = ntuple(axis -> rank_dims[axis] == 1 &&
            boundary_types[2axis-1] == BC_PERIODIC &&
            boundary_types[2axis] == BC_PERIODIC, 3)
        ct_fill_periodic_cell_state!(b.U,Ncell_cons,b.Nx,b.Ny,b.Nz,local_periodic)
        ct_fill_periodic_cell_state!(b.Q,Nprim,b.Nx,b.Ny,b.Nz,local_periodic)
        fill_structured_ghost_cells!(
            b.Q,b.U,b.rx,b.ry,b.rz,
            b.nxi,b.nyi,b.nzi,b.nxj,b.nyj,b.nzj,b.nxk,b.nyk,b.nzk,
            b.Areai,b.Areaj,b.Areak,b.Vol,state[:current_dt],
            b.x,b.y,b.z,b.id,b.Nx,b.Ny,b.Nz,rank_dims,state[:implicit_time],
            task.mesh.face_bc,task.mesh.bc_params,
            @isdefined(dsrfg_params) ? dsrfg_params : default_dsrfg_params,
            get(task.workspace.external_field_caches,bid,nothing),
        )
        ct_fill_periodic_cell_state!(b.U,Ncell_cons,b.Nx,b.Ny,b.Nz,local_periodic)
        ct_fill_periodic_cell_state!(b.Q,Nprim,b.Nx,b.Ny,b.Nz,local_periodic)
        return nothing
    end

    function _structured_implicit_task_update!(
        task, state::AbstractDict{Symbol,Any}, iteration::Integer,
    )
        begin_implicit_inner_iteration!(state, iteration) || return nothing
        parameters = implicit_step_parameters(state)
        step = parameters.step
        forcex_use = get(state, :forcex, task.control.forcex)
        flowx_use = get(state, :flowx, task.control.flowx)
        cmf_f1_use = get(state, :cmf_f1_val, task.control.cmf_f1_val)
        hit_u_use = get(state, :hit_u_mean, task.control.hit_u_mean)
        hit_v_use = get(state, :hit_v_mean, task.control.hit_v_mean)
        hit_w_use = get(state, :hit_w_mean, task.control.hit_w_mean)
        deschamps_parameters = (
            get(state, :deschamps_f1_val, task.control.deschamps_f1_val),
            get(state, :deschamps_flowx_val, task.control.deschamps_flowx_val),
        )
        hit_magnetic_means = (
            get(state, :hit_Bx_mean, zero(FT)),
            get(state, :hit_By_mean, zero(FT)),
            get(state, :hit_Bz_mean, zero(FT)),
        )
        cebl_main_blocks = isdefined(@__MODULE__, :_cebl_main_block_count) ?
            _cebl_main_block_count(length(task.mesh.Block_Nprocs)) : 5
        if state[:bdf2_active]
            reset_positivity_diagnostics!(task.workspace.shared_positivity_count)
            local_max_res = zero(FT)
            for (_, b) in task.mesh.blocks
                wall_Tw = @isdefined(_structured_block_isothermal_wall_tw) ?
                    _structured_block_isothermal_wall_tw(
                        b.id, b, task.mesh.face_bc, task.mesh.bc_params, task.mesh.Block_Nprocs,
                    ) : ntuple(_ -> zero(FT), Val(6))
                rank_dims = task.mesh.Block_Nprocs[b.id + 1]
                boundary_types, _ = _structured_face_boundary_data(
                    task.mesh.face_bc, task.mesh.bc_params, b.id,
                )
                local_periodic = ntuple(axis -> rank_dims[axis] == 1 &&
                    boundary_types[2axis - 1] == BC_PERIODIC &&
                    boundary_types[2axis] == BC_PERIODIC, Val(3))
                result = bdf2_inner_iteration!(
                    b, parameters.dt,
                    task.workspace.shared_Fx, task.workspace.shared_Fy, task.workspace.shared_Fz,
                    task.workspace.shared_rho_sum_x, task.workspace.shared_rho_sum_y, task.workspace.shared_rho_sum_z,
                    task.workspace.shared_Fvx, task.workspace.shared_Fvy, task.workspace.shared_Fvz,
                    task.workspace.shared_dU_forced, task.workspace.shared_ct_pos_meta,
                    task.workspace.shared_ct_pos_values, task.mesh.world_rank, step,
                    task.workspace.threads_recon_i, task.workspace.threads_recon_j, task.workspace.threads_recon_k,
                    task.workspace.threads_visc_i, task.workspace.threads_visc_j, task.workspace.threads_visc_k,
                    task.workspace.threads_light, forcex_use, flowx_use, cmf_f1_use,
                    hit_u_use, hit_v_use, hit_w_use,
                    parameters.result_time;
                    deschamps_parameters, hit_magnetic_means,
                    coefficients=parameters.coefficients,
                    residual_reference=get(state[:nonlinear_references],b.id,nothing),
                    local_state_fn = block -> _structured_implicit_local_state!(task,block,state),
                    throw_on_nonfinite=false,
                    wall_Tw=wall_Tw,
                    repair_count=task.workspace.shared_positivity_count,
                    local_periodic=local_periodic,
                    ch_glm=_structured_ch_glm(task.control),
                    cache_i=task.workspace.cache_i, cache_j=task.workspace.cache_j, cache_k=task.workspace.cache_k,
                    weno7_fail_meta=task.workspace.weno7_fail_meta, weno7_fail_value=task.workspace.weno7_fail_value,
                    cebl_main_blocks=cebl_main_blocks,
                )
                state[:nonlinear_references][b.id] = result.reference
                local_max_res = (!isfinite(local_max_res) || !isfinite(result.residual)) ?
                    FT(Inf) : max(local_max_res, FT(result.residual))
                if result.linear !== nothing
                    state[:linear_results][b.id] = result.linear
                end
            end
            gpu_sync()
            pos_report = positivity_report_or_throw!(
                task.workspace.shared_positivity_count;
                context="taskgraph BDF2 inner iter", defer_throw=true,
            )
            positivity_abort_collective!(
                pos_report === nothing ? nothing : pos_report.message;
                context="taskgraph BDF2 inner iter", comm=MPI.COMM_WORLD,
            )
            for (_, b) in task.mesh.blocks
                @check_nan(
                    b.U, "U after taskgraph BDF2 inner iter",
                    b.id, task.mesh.world_rank, step, task.diagnostics,
                )
                @check_nan(
                    b.Q, "Q after taskgraph BDF2 inner iter",
                    b.id, task.mesh.world_rank, step, task.diagnostics,
                )
            end
            global_max_res = reduce_implicit_residual!(
                state, local_max_res, MPI.COMM_WORLD,
            )
            if task.mesh.world_rank == 0 && (step % 100 == 0 || step <= 20)
                @printf(
                    "    taskgraph BDF2 sub-iter %d/%d: max_res = %.4e\n",
                    iteration, state[:inner_iterations], global_max_res,
                )
            end
        else
            reset_positivity_diagnostics!(task.workspace.shared_positivity_count)
            for (_, b) in task.mesh.blocks
                wall_Tw = @isdefined(_structured_block_isothermal_wall_tw) ?
                    _structured_block_isothermal_wall_tw(
                        b.id, b, task.mesh.face_bc, task.mesh.bc_params, task.mesh.Block_Nprocs,
                    ) : ntuple(_ -> zero(FT), Val(6))
                rank_dims = task.mesh.Block_Nprocs[b.id + 1]
                boundary_types, _ = _structured_face_boundary_data(
                    task.mesh.face_bc, task.mesh.bc_params, b.id,
                )
                local_periodic = ntuple(axis -> rank_dims[axis] == 1 &&
                    boundary_types[2axis - 1] == BC_PERIODIC &&
                    boundary_types[2axis] == BC_PERIODIC, Val(3))
                implicit_step!(
                    b, parameters.dt,
                    task.workspace.shared_Fx, task.workspace.shared_Fy, task.workspace.shared_Fz,
                    task.workspace.shared_rho_sum_x, task.workspace.shared_rho_sum_y, task.workspace.shared_rho_sum_z,
                    task.workspace.shared_Fvx, task.workspace.shared_Fvy, task.workspace.shared_Fvz,
                    task.workspace.shared_dU_forced, task.workspace.shared_ct_pos_meta,
                    task.workspace.shared_ct_pos_values, task.mesh.world_rank, step,
                    task.workspace.threads_recon_i, task.workspace.threads_recon_j, task.workspace.threads_recon_k,
                    task.workspace.threads_visc_i, task.workspace.threads_visc_j, task.workspace.threads_visc_k,
                    task.workspace.threads_light, forcex_use, flowx_use, cmf_f1_use,
                    hit_u_use, hit_v_use, hit_w_use,
                    parameters.result_time;
                    deschamps_parameters, hit_magnetic_means,
                    wall_Tw=wall_Tw,
                    repair_count=task.workspace.shared_positivity_count,
                    local_periodic=local_periodic,
                    ch_glm=_structured_ch_glm(task.control),
                    cache_i=task.workspace.cache_i, cache_j=task.workspace.cache_j, cache_k=task.workspace.cache_k,
                    weno7_fail_meta=task.workspace.weno7_fail_meta, weno7_fail_value=task.workspace.weno7_fail_value,
                    cebl_main_blocks=cebl_main_blocks,
                )
            end
            gpu_sync()
            pos_report = positivity_report_or_throw!(
                task.workspace.shared_positivity_count;
                context="taskgraph implicit_step", defer_throw=true,
            )
            positivity_abort_collective!(
                pos_report === nothing ? nothing : pos_report.message;
                context="taskgraph implicit_step", comm=MPI.COMM_WORLD,
            )
            for (_, b) in task.mesh.blocks
                @check_nan(
                    b.U, "U after taskgraph implicit_step",
                    b.id, task.mesh.world_rank, step, task.diagnostics,
                )
                @check_nan(
                    b.Q, "Q after taskgraph implicit_step",
                    b.id, task.mesh.world_rank, step, task.diagnostics,
                )
            end
            state[:residual] = zero(FT)
            state[:stop] = true
        end
        state[:last_update] = true
        return nothing
    end

    structured_implicit_task_callbacks = Dict{Symbol,Function}()
    structured_implicit_task_callbacks[:implicit_dt] =
        (ctx, rt, node) -> begin
            task = structured_task_execution(ctx)
            _structured_implicit_task_precompute_dt!(
                task, task.step,
            )
            StructuredTaskDone
        end
    structured_implicit_task_callbacks[:implicit_forcing] =
        (ctx, rt, node) -> begin
            task = structured_task_execution(ctx)
            _structured_implicit_task_precompute_forcing!(
                task, task.step,
            )
            StructuredTaskDone
        end
    structured_implicit_task_callbacks[:implicit_shock] =
        (ctx, rt, node) -> begin
            task = structured_task_execution(ctx)
            _structured_implicit_task_precompute_shock!(
                task, task.step,
            )
            StructuredTaskDone
        end
    structured_implicit_task_callbacks[:implicit_prepare] =
        (ctx, rt, node) -> begin
            task = structured_task_execution(ctx)
            _structured_implicit_task_prepare!(
                task, task.step,
            )
            StructuredTaskDone
        end
    structured_implicit_task_callbacks[:implicit_residual] =
        implicit_residual_ordering_slot()
    structured_implicit_task_callbacks[:implicit_update] =
        (ctx, rt, node) -> begin
            task = structured_task_execution(ctx)
            _structured_implicit_task_update!(
                task, task.step, structured_task_iteration(node),
            )
            StructuredTaskDone
        end
    structured_implicit_task_callbacks[:implicit_halo] =
        (ctx, rt, node) -> begin
            task = structured_task_execution(ctx)
            state = task.step
            sync_implicit_inner_halo!(task, state, structured_task_iteration(node))
            StructuredTaskDone
        end
    structured_implicit_task_callbacks[:implicit_convergence] =
        (ctx, rt, node) -> begin
            task = structured_task_execution(ctx)
            check_inner_convergence!(task.step, structured_task_iteration(node))
            StructuredTaskDone
        end
    structured_implicit_task_callbacks[:implicit_commit] =
        (ctx, rt, node) -> begin
            task = structured_task_execution(ctx)
            state = task.step
            commit_implicit_step!(task, state)
            StructuredTaskDone
        end

    function initialize_structured_implicit_task_context!(inner_iterations::Integer)
        if run_state.structured_implicit_task_context !== nothing &&
           get(run_state.structured_implicit_task_context.runtime_options,
               :inner_iterations, 0) == inner_iterations
            return run_state.structured_implicit_task_context
        end
        context = _structured_case_local!(run_state, :structured_implicit_graph_build) do
            implicit_graph = build_structured_implicit_task_graph(
                inner_iterations=inner_iterations,
                callbacks=structured_implicit_task_callbacks,
            )
            StructuredTaskContext(
                implicit_graph;
                blocks=run_state.blocks,
                connectivity=run_state.connectivity,
                mpi_requests=run_state.block_comms,
                shared_scratch=(run_state.shared_Fx, run_state.shared_Fy, run_state.shared_Fz,
                                run_state.shared_Fvx, run_state.shared_Fvy, run_state.shared_Fvz,
                                run_state.shared_dU_forced),
                runtime_options=(equation_type=equation_type,
                                 ct_mode=run_state.structured_task_ct_active,
                                 inner_iterations=Int(inner_iterations)),
            )
        end
        run_state.structured_implicit_task_context = context
        implicit_graph = context.graph
        graph_min = MPI.Allreduce(
            implicit_graph.signature, MPI.MIN, MPI.COMM_WORLD,
        )
        graph_max = MPI.Allreduce(
            implicit_graph.signature, MPI.MAX, MPI.COMM_WORLD,
        )
        graph_min == graph_max || error(
            "structured implicit graph signature differs across MPI ranks: " *
            "min=$graph_min max=$graph_max",
        )
        run_state.world_rank == 0 && println(
            ">>> Structured implicit graph signature=$(implicit_graph.signature)",
        )
        return run_state.structured_implicit_task_context
    end

    run_state.run_structured_implicit_taskgraph_step! = function(
        tt_val::Integer, active_time_val, current_dt_val,
    )
        inner_iterations = dual_time ? max(1, dual_time_sub_iters) : 1
        initialize_structured_implicit_task_context!(inner_iterations)
        state = ImplicitStepState(
            :tt => Int(tt_val),
            :active_time => FT(active_time_val),
            :current_dt => FT(current_dt_val),
            :prepared => false,
            :converged => false,
            :inner_iterations => inner_iterations,
            :linear_results => Dict{Int,Any}(),
            :nonlinear_references => Dict{Int,Any}(),
            :implicit_start => isdefined(@__MODULE__, :implicit_start_step) ?
                Int(implicit_start_step) : 0,
            :forcex => run_state.forcex,
            :flowx => run_state.flowx,
            :cmf_f1_val => run_state.cmf_f1_val,
            :deschamps_f1_val => run_state.deschamps_f1_val,
            :deschamps_flowx_val => run_state.deschamps_flowx_val,
            :hit_u_mean => run_state.hit_u_mean,
            :hit_v_mean => run_state.hit_v_mean,
            :hit_w_mean => run_state.hit_w_mean,
            :hit_Bx_mean => zero(FT),
            :hit_By_mean => zero(FT),
            :hit_Bz_mean => zero(FT),
        )
        context = run_state.structured_implicit_task_context
        execution = structured_callback_execution(run_state, state, Val(:implicit))
        run_state.structured_implicit_task_state[] = state
        try
            with_structured_task_execution!(context, execution) do
                begin_structured_task_stage!(
                    context,
                    StructuredTaskEpoch(Int(tt_val), 10, 0);
                    seed_resources=[:IMPLICIT_STATE],
                )
                run_structured_task_graph!(context.runtime)
            end
        finally
            run_state.structured_implicit_task_state[] = nothing
        end
        return state
    end
    return nothing
end
