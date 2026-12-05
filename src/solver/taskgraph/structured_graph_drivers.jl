# Local observation cleanup supplements a step failure; it never replaces the
# original task/communication exception or enters another communication domain.
function _structured_rk_cleanup_failure!(run_state, runtime, error, backtrace, failures)
    envelope = run_state.case_failure
    if envelope === nothing
        record = runtime.failure
        epoch = runtime.epoch
        operation = record !== nothing && record.error === error ?
            record.task_id : :structured_rk_step
        primary_backtrace = record !== nothing && record.error === error ?
            record.backtrace : backtrace
        envelope = Simflow.FailureEnvelope(operation, run_state.world_rank,
            epoch.stage, nothing, epoch.step, error, primary_backtrace)
        run_state.case_failure = envelope
    end
    for failure in failures
        any(item -> item.resource === failure.resource && item.error === failure.error,
            envelope.cleanup_failures) || push!(envelope.cleanup_failures, failure)
    end
    return nothing
end

function _cleanup_structured_rk_step!(run_state, state, step_ok;
                                      primary=nothing, primary_backtrace=nothing)
    failures = nothing
    try
        # Keep the existing reverse-stage order and T5 choice. Each observer is
        # attempted independently, including the abort-only violation locator.
        pending = get(state, :_ct_local_audit, nothing)
        step_ok && (pending === nothing || isempty(pending)) && return nothing
        failures = Simflow.CleanupFailure[]
        if pending !== nothing && !isempty(pending)
            for stage in sort!(collect(keys(pending)); rev=true)
                _attempt_cleanup!(failures, Symbol("ct_local_audit_stage_", stage),
                    () -> run_state._ct_local_audit_stage_close!(state, stage, step_ok))
            end
        end
        if !step_ok
            _attempt_cleanup!(failures, :ct_first_violation,
                () -> run_state._ct_first_violation_locate!(state))
        end
    finally
        run_state.structured_rk_task_state[] = nothing
    end
    isempty(failures) && return nothing
    runtime = run_state.structured_rk_task_context.runtime
    if primary !== nothing
        _structured_rk_cleanup_failure!(run_state, runtime, primary, primary_backtrace, failures)
        return nothing
    end
    # A successful numerical step with failed observation cleanup is still a
    # failed operation. Preserve the actual exception thrown by the aggregator.
    try
        _throw_cleanup_failures(failures)
    catch error
        _structured_rk_cleanup_failure!(run_state, runtime, error, catch_backtrace(), failures)
        rethrow()
    end
end

function initialize_structured_graph_drivers!(run_state::StructuredSolverState)
    function initialize_structured_post_task_context!()
        run_state.structured_post_task_context === nothing ||
            return run_state.structured_post_task_context
        context = _structured_case_local!(run_state, :structured_post_graph_build) do
            post_graph = build_structured_post_step_task_graph(
                callbacks=run_state.structured_post_task_callbacks,
            )
            StructuredTaskContext(
                post_graph;
                blocks=run_state.blocks,
                connectivity=run_state.connectivity,
                mpi_requests=run_state.block_comms,
                shared_scratch=(run_state.shared_Fx, run_state.shared_Fy, run_state.shared_Fz),
                runtime_options=(equation_type=equation_type,
                                 ct_mode=run_state.structured_task_ct_active),
            )
        end
        run_state.structured_post_task_context = context
        post_graph = context.graph
        graph_min = MPI.Allreduce(post_graph.signature, MPI.MIN, MPI.COMM_WORLD)
        graph_max = MPI.Allreduce(post_graph.signature, MPI.MAX, MPI.COMM_WORLD)
        graph_min == graph_max || error(
            "structured post-step graph signature differs across MPI ranks: " *
            "min=$graph_min max=$graph_max",
        )
        run_state.world_rank == 0 && println(
            ">>> Structured post-step graph signature=$(post_graph.signature)",
        )
        return run_state.structured_post_task_context
    end

    run_state.run_structured_post_taskgraph_step! = function(
        tt_val::Integer, active_time_val, current_dt_val;
        force_plot::Bool=false,
    )
        initialize_structured_post_task_context!()
        run_state.structured_post_task_context === nothing && error(
            "post-step task graph requested before initialization",
        )
        state = PostStepState(
            :tt => Int(tt_val),
            :active_time => FT(active_time_val),
            :current_dt => FT(current_dt_val),
            :committed_time => FT(active_time_val) + FT(current_dt_val),
            :force_plot => force_plot,
        )
        execution = structured_callback_execution(run_state, state, Val(:post))
        run_state.structured_post_task_state[] = state
        try
            with_structured_task_execution!(run_state.structured_post_task_context, execution) do
                begin_structured_task_stage!(
                    run_state.structured_post_task_context,
                    StructuredTaskEpoch(Int(tt_val), 5, 0);
                    seed_resources=[STRUCTURED_TASK_POST_STATE],
                )
                run_structured_task_graph!(run_state.structured_post_task_context.runtime)
            end
        finally
            run_state.structured_post_task_state[] = nothing
        end
        return state
    end

    function initialize_structured_final_plot_task_context!()
        run_state.structured_final_plot_task_context === nothing ||
            return run_state.structured_final_plot_task_context
        context = _structured_case_local!(run_state, :structured_final_plot_graph_build) do
            plot_graph = build_structured_plot_output_task_graph(
                callbacks=run_state.structured_post_task_callbacks,
            )
            StructuredTaskContext(
                plot_graph;
                blocks=run_state.blocks,
                connectivity=run_state.connectivity,
                mpi_requests=run_state.block_comms,
                runtime_options=(equation_type=equation_type,
                                 ct_mode=run_state.structured_task_ct_active),
            )
        end
        run_state.structured_final_plot_task_context = context
        plot_graph = context.graph
        graph_min = MPI.Allreduce(plot_graph.signature, MPI.MIN, MPI.COMM_WORLD)
        graph_max = MPI.Allreduce(plot_graph.signature, MPI.MAX, MPI.COMM_WORLD)
        graph_min == graph_max || error(
            "structured final-plot graph signature differs across MPI ranks: " *
            "min=$graph_min max=$graph_max",
        )
        return run_state.structured_final_plot_task_context
    end

    run_state.run_structured_final_plot_taskgraph! = function(tt_val::Integer, final_time_val)
        initialize_structured_final_plot_task_context!()
        run_state.structured_final_plot_task_context === nothing && error(
            "final-plot task graph requested before initialization",
        )
        final_time = FT(final_time_val)
        state = PostStepState(
            :tt => Int(tt_val),
            :active_time => final_time,
            :current_dt => zero(FT),
            :committed_time => final_time,
            :force_plot => true,
        )
        execution = structured_callback_execution(run_state, state, Val(:post))
        run_state.structured_post_task_state[] = state
        try
            with_structured_task_execution!(run_state.structured_final_plot_task_context, execution) do
                begin_structured_task_stage!(
                    run_state.structured_final_plot_task_context,
                    StructuredTaskEpoch(Int(tt_val), 6, 0);
                    seed_resources=[STRUCTURED_TASK_POST_STATE],
                )
                run_structured_task_graph!(run_state.structured_final_plot_task_context.runtime)
            end
        finally
            run_state.structured_post_task_state[] = nothing
        end
        return state
    end

    function initialize_structured_rk_task_context!()
        run_state.structured_rk_task_context === nothing || return run_state.structured_rk_task_context
        context = _structured_case_local!(run_state, :structured_rk_graph_build) do
            task_graph = build_structured_explicit_rk3_task_graph(
                0:(length(run_state.Nx_b) - 1);
                ct_mode=run_state.structured_task_ct_active,
                troubled_mask=run_state.structured_task_ct_active &&
                               ct_troubled_mask_enabled,
                fofc=run_state.structured_task_ct_active &&
                     ct_first_order_flux_correction,
                fofc_iterations=Int(ct_fofc_max_iterations),
                resistive_pre=run_state.structured_task_ct_active && resistive &&
                              ct_resistive_main_explicit,
                defer_trailing_split=run_state.structured_task_ct_active &&
                                      ct_resistive_strang_active,
                callbacks=run_state.structured_rk_task_callbacks,
            )
            StructuredTaskContext(
                task_graph;
                blocks=run_state.blocks,
                connectivity=run_state.connectivity,
                mpi_requests=run_state.block_comms,
                shared_scratch=(run_state.shared_Fx, run_state.shared_Fy, run_state.shared_Fz,
                                run_state.shared_Fvx, run_state.shared_Fvy, run_state.shared_Fvz,
                                run_state.shared_dU_forced),
                runtime_options=(equation_type=equation_type,
                                 ct_mode=run_state.structured_task_ct_active,
                                 block_count=length(run_state.blocks)),
            )
        end
        run_state.structured_rk_task_context = context
        task_graph = context.graph
        graph_min = MPI.Allreduce(task_graph.signature, MPI.MIN, MPI.COMM_WORLD)
        graph_max = MPI.Allreduce(task_graph.signature, MPI.MAX, MPI.COMM_WORLD)
        graph_min == graph_max || error(
            "structured RK task graph signature differs across MPI ranks: " *
            "min=$graph_min max=$graph_max",
        )
        run_state.world_rank == 0 && println(
            ">>> Structured explicit RK3 task graph signature=" *
            "$(task_graph.signature)",
        )
        return run_state.structured_rk_task_context
    end

    rk_state_cache = Ref{Union{Nothing,RKStepState}}(nothing)

    function _reset_rk_step_state!(state::RKStepState, tt_val::Integer, active_time_val)
        obs = step_observations(state).data
        stage_start = get(obs, :ct_energy_budget_stage_start, nothing)
        prediv = get(obs, :ct_energy_budget_prediv, nothing)
        empty!(obs)
        if stage_start isa Dict{Int,Vector{Float64}}
            empty!(stage_start)
            obs[:ct_energy_budget_stage_start] = stage_start
        else
            obs[:ct_energy_budget_stage_start] = Dict{Int,Vector{Float64}}()
        end
        if prediv isa Dict{Int,Vector{Float64}}
            empty!(prediv)
            obs[:ct_energy_budget_prediv] = prediv
        else
            obs[:ct_energy_budget_prediv] = Dict{Int,Vector{Float64}}()
        end
        setfield!(state, :present, UInt64(0))
        state[:tt] = Int(tt_val)
        state[:active_time] = FT(active_time_val)
        state[:current_dt] = zero(FT)
        state[:forcex] = run_state.forcex
        state[:flowx] = run_state.flowx
        state[:cmf_f1_val] = run_state.cmf_f1_val
        state[:deschamps_f1_val] = run_state.deschamps_f1_val
        state[:deschamps_flowx_val] = run_state.deschamps_flowx_val
        state[:hit_u_mean] = run_state.hit_u_mean
        state[:hit_v_mean] = run_state.hit_v_mean
        state[:hit_w_mean] = run_state.hit_w_mean
        state[:hit_Bx_mean] = zero(FT)
        state[:hit_By_mean] = zero(FT)
        state[:hit_Bz_mean] = zero(FT)
        state[:split_source_active] = false
        fill!(state.fofc.fofc_next_iteration, 0)
        fill!(state.fofc.fofc_last_iteration, 0)
        present_mask = getfield(state, :present)
        idx_next = _step_key_index(state, :fofc_next_iteration)
        idx_last = _step_key_index(state, :fofc_last_iteration)
        idx_next === nothing || (present_mask |= UInt64(1) << (idx_next - 1))
        idx_last === nothing || (present_mask |= UInt64(1) << (idx_last - 1))
        setfield!(state, :present, present_mask)
        return state
    end

    run_state.run_structured_explicit_taskgraph_step! = function(
        tt_val::Integer, active_time_val,
    )
        run_state.case_failure === nothing || throw(run_state.case_failure.error)
        initialize_structured_rk_task_context!()
        run_state.structured_rk_task_context === nothing && error(
            "explicit task graph requested before initialization",
        )
        runtime = run_state.structured_rk_task_context.runtime
        runtime.failure === nothing || throw(runtime.failure.error)
        @static if CT_SPLIT_ENERGY_CLOSURE
            # A missing local closure input must be decided before another rank
            # enters the stage's transport or synchronization. No copy/fill here.
            _structured_case_local!(run_state, :structured_rk_required_inputs;
                                   context=(step=Int(tt_val),)) do
                validate_ct_stage_inputs(run_state.mesh.blocks, run_state.workspace;
                    split_closure=CT_SPLIT_ENERGY_CLOSURE,
                    producer=CT_PRODUCER_FLUX_CAPTURE)
            end
        end
        cached_state = rk_state_cache[]
        local state::RKStepState
        if cached_state !== nothing
            rk_state_cache[] = nothing
            state = _reset_rk_step_state!(cached_state, tt_val, active_time_val)
        else
            state = RKStepState(
                :tt => Int(tt_val),
                :active_time => FT(active_time_val),
                :current_dt => zero(FT),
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
                :split_source_active => false,
                :fofc_next_iteration => zeros(Int,3),
                :fofc_last_iteration => zeros(Int,3),
                :ct_energy_budget_stage_start => Dict{Int,Vector{Float64}}(),
                :ct_energy_budget_prediv => Dict{Int,Vector{Float64}}(),
            )
        end
        execution = structured_callback_execution(run_state, state, Val(:rk))
        run_state.structured_rk_task_state[] = state
        _step_ok = false
        try
            with_structured_task_execution!(run_state.structured_rk_task_context, execution) do
                seed_resources = Symbol[:RK_Q_HALO_0, :RK_U_ACTIVE_0]
                run_state.structured_task_ct_active && push!(seed_resources, :RK_FACE_B_0)
                _step_failure = nothing
                _step_backtrace = nothing
                try
                    begin_structured_task_stage!(
                        run_state.structured_rk_task_context,
                        StructuredTaskEpoch(Int(tt_val), 0, 0);
                        seed_resources=seed_resources,
                    )
                    run_structured_task_graph!(run_state.structured_rk_task_context.runtime)
                    _step_ok = true
                catch error
                    _step_failure = error
                    _step_backtrace = catch_backtrace()
                    rethrow()
                finally
                    # Default-OFF Phase 1E flush: close any per-stage local-audit record
                    # still pending (stage 3 normally; on an aborted step, whichever
                    # stage failed) so no T0..T4 window is lost. Read-only, no-op when
                    # the audit is disabled.
                    _cleanup_structured_rk_step!(run_state, state, _step_ok;
                        primary=_step_failure, primary_backtrace=_step_backtrace)
                end
            end
        finally
            run_state.structured_rk_task_state[] === nothing ||
                (run_state.structured_rk_task_state[] = nothing)
            _step_ok && (rk_state_cache[] = state)
        end
        return state
    end

    run_state.initialize_structured_task_context! = function()
        ct_ready = run_state.structured_task_ct_active && run_state.ct_face_state_ready[]
        if run_state.structured_task_context !== nothing &&
           get(run_state.structured_task_context.runtime_options, :ct_ready, false) ==
           ct_ready
            initialize_structured_rk_task_context!()
            return run_state.structured_task_context
        end
        context = _structured_case_local!(run_state, :structured_ghost_graph_build) do
            task_graph = build_structured_ghost_ct_task_graph(
                ct_mode=ct_ready,
                point6=ct_ready &&
                       ct_primitive_recovery == CT_PRIMITIVE_POINT6,
                interface_filter=run_state.interface_filter_active,
                callbacks=run_state.structured_task_callbacks,
            )
            StructuredTaskContext(
                task_graph;
                blocks=run_state.blocks,
                connectivity=run_state.connectivity,
                mpi_requests=run_state.block_comms,
                shared_scratch=(run_state.shared_Fx, run_state.shared_Fy, run_state.shared_Fz,
                                run_state.shared_Fvx, run_state.shared_Fvy, run_state.shared_Fvz),
                runtime_options=(equation_type=equation_type,
                                 ct_mode=ct_ready,
                                 ct_ready=ct_ready,
                                 point6=ct_ready &&
                                        ct_primitive_recovery == CT_PRIMITIVE_POINT6),
            )
        end
        run_state.structured_task_context = context
        task_graph = context.graph
        graph_min = MPI.Allreduce(task_graph.signature, MPI.MIN, MPI.COMM_WORLD)
        graph_max = MPI.Allreduce(task_graph.signature, MPI.MAX, MPI.COMM_WORLD)
        graph_min == graph_max || error(
            "structured task graph signature differs across MPI ranks: " *
            "min=$graph_min max=$graph_max",
        )
        run_state.world_rank == 0 && println(
            ">>> Structured ghost task graph ct_ready=$ct_ready " *
            "signature=$(task_graph.signature)",
        )
        initialize_structured_rk_task_context!()
        return run_state.structured_task_context
    end

    run_state.initialize_structured_task_context!()
    return nothing
end
