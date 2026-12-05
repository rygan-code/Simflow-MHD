# Numeric control for a single unstructured block. Defined in the case module,
# after the C1 block operations; arrays/workspace/communication remain on block.

"""
    UnstructuredRunState(block, final_time, max_steps, CFL, order, riemann_id; comm_cart, gpu_aware)

Own cumulative accepted-step metadata and a fixed total budget. The block and
communicator are borrowed by identity, never copied or finalized here. Options
are fixed for this instance. Mutable control is written only by the operations
below; this is an ownership contract, not protection against direct mutation.
"""
mutable struct UnstructuredRunState{B,C}
    const block::B
    const final_time::FT
    const max_steps::Int
    const cfl::FT
    const order::Int
    const riemann_id::Int32
    const comm::C
    const gpu_aware::Bool
    initialized::Bool
    accepted_time::FT
    accepted_steps::Int
    last_dt::FT
    ch_glm::FT
    last_observed_step::Int
    const lifecycle::CaseLifecycle
end

function UnstructuredRunState(block::UnstructBlock, final_time::FT, max_steps::Int,
                              CFL_::FT, order::Int, riemann_id::Int32;
                              comm_cart=nothing, gpu_aware::Bool=false,
                              lifecycle::CaseLifecycle=CaseLifecycle())
    # Retain the whole-run entry's low-level domain, including +Inf time and
    # max_steps=0. CaseConfig has its own, stricter public configuration domain.
    final_time >= zero(FT) || throw(ArgumentError("Time must be non-negative"))
    max_steps >= 0 || throw(ArgumentError("maxStep must be non-negative"))
    CFL_ > zero(FT) || throw(ArgumentError("CFL must be positive"))
    order in (1,2) || throw(ArgumentError("unstructured reconstruction order must be 1 or 2"))
    riemann_id in (Int32(0),Int32(1)) || throw(ArgumentError(
        "unstructured splitMethodID must be 0 (Rusanov) or 1 (HLLC)"))
    @static if equation_type == :MHD
        resistive && !(isfinite(η_mhd) && η_mhd > zero(FT)) && throw(ArgumentError(
            "unstructured resistive MHD requires finite η_mhd > 0"))
        riemann_id == Int32(0) || throw(ArgumentError(
            "unstructured GLM-MHD currently supports Rusanov flux only"))
    end
    return UnstructuredRunState(block,final_time,max_steps,CFL_,order,riemann_id,
        comm_cart,gpu_aware,false,zero(FT),0,zero(FT),zero(FT),0,lifecycle)
end

if !@isdefined(Simflow)
    import Simflow
end
Simflow.case_lifecycle(state::UnstructuredRunState) = state.lifecycle

# Configured runs bind a domain after the block/control resource is acquired.
# Preserve the documented low-level constructor path without a configured owner.
_unstructured_run_communicator(state::UnstructuredRunState) =
    state.lifecycle.execution_owner.domain===nothing ? state.comm :
        Simflow.execution_communicator(Simflow.execution_domain(state.lifecycle.execution_owner))

"""Initialize this numeric instance once, including the existing CT bootstrap."""
function initialize_unstructured_solver!(state::UnstructuredRunState,test_case::String;
                                        initialize_state::Bool=true)
    return _case_operation!(state,:initialize,(:created,),:initializing,:ready) do
        _initialize_unstructured_run_state!(state,test_case;initialize_state=initialize_state)
    end
end

# A configured backend already owns the prepared->initializing transaction;
# both callers share this numerical body without nesting phase transitions.
function _initialize_unstructured_run_state!(state::UnstructuredRunState,test_case::String;
                                            initialize_state::Bool=true, initialization=nothing)
    state.initialized && throw(ArgumentError("unstructured numeric state is already initialized"))
    Simflow.with_transport_scope!(state.lifecycle.execution_owner;epoch=(:unstructured_initialize,0)) do
        initialize_unstructured_solver!(state.block,test_case;
            comm_cart=_unstructured_run_communicator(state),gpu_aware=state.gpu_aware,initialize_state=initialize_state,initialization=initialization)
        # The original join precedes publication; default stream only.
        gpu_sync()
        Simflow.mark_transport_synchronized!(;stream=:default)
    end
    state.initialized=true
    return state
end
function _unstructured_call_budget(value)
    value isa Integer && !(value isa Bool) && 0 <= value <= typemax(Int) ||
        throw(ArgumentError("max_additional_steps must be a non-negative integer representable as Int"))
    return Int(value)
end

function _unstructured_time_limit(value,state)
    value isa Real && !(value isa Bool) && value >= 0 &&
        (isfinite(value) || value == Inf) || throw(ArgumentError(
            "until_time must be non-negative and finite or positive infinity"))
    adopted=try
        FT(value)
    catch
        throw(ArgumentError("until_time cannot be represented in solver precision"))
    end
    isfinite(value) && !isfinite(adopted) && throw(ArgumentError(
        "until_time cannot be represented in solver precision"))
    adopted >= state.accepted_time || throw(ArgumentError(
        "until_time precedes the last accepted time"))
    return min(adopted,state.final_time)
end

function _unstructured_run_result(state,time_limit)
    outcome=run_outcome(;accepted_time=state.accepted_time,
        accepted_steps=state.accepted_steps,last_dt=state.last_dt,
        final_time=state.final_time,max_steps=state.max_steps,time_limit=time_limit,yielded=true)
    return with_run_outcome((steps=state.accepted_steps,time=state.accepted_time,
        final_dt=state.last_dt,completed=state.accepted_time >= state.final_time),outcome)
end

"""Complete and publish accepted control after a successful numerical step.

All original dt/ch/time guards precede the four metadata writes. Arrays may
already be partially changed on failure; budget and observation remain outer
responsibilities, after this successful publication.
"""
function _accept_unstructured_step_metadata!(state::UnstructuredRunState,
                                             facts, remaining::FT, candidate_step::Int)
    gpu_sync()
    Simflow.mark_transport_synchronized!(;stream=:default)
    isfinite(facts.dt) && zero(FT) < facts.dt <= remaining ||
        error("Invalid accepted unstructured dt=$(facts.dt) at step $candidate_step")
    isfinite(facts.ch_glm) && facts.ch_glm >= zero(FT) ||
        error("Invalid accepted unstructured ch_glm=$(facts.ch_glm) at step $candidate_step")
    candidate_time=state.accepted_time+facts.dt
    isfinite(candidate_time) && candidate_time > state.accepted_time || error(
        "Invalid accepted unstructured time=$candidate_time at step $candidate_step")
    state.accepted_time=candidate_time
    state.accepted_steps=candidate_step
    state.last_dt=facts.dt
    state.ch_glm=facts.ch_glm
    return nothing
end

"""
    advance_unstructured_solver!(state; until_time=state.final_time,
                                max_additional_steps=typemax(Int), after_step=nothing,
                                after_observation=nothing)

Advance from the accepted state. Total max_steps never resets; the additional
budget limits only this call. A zero budget performs no numeric/sync/observer
operation and retains last_dt. A smaller physical time limit may shorten dt.
Commit time/steps/dt/ch only after the complete step and device synchronization.
Then, if supplied, call after_step(state) once at that accepted boundary. After
its successful observation ACK, call after_observation(state), if supplied, for
accepted-state publication. A publication error retains the accepted state and
ACK while failing the run; a zero budget invokes neither callback.
Numeric failure retains prior metadata; observer failure retains the new commit.
Both fail closed, without promising rollback of in-place arrays or external I/O.
This is numeric control; configured backend/segmented output wiring is separate.
"""
function advance_unstructured_solver!(state::UnstructuredRunState;
                                     until_time=state.final_time,
                                     max_additional_steps=typemax(Int),after_step=nothing,
                                     after_observation=nothing)
    _require_case_phase(state,:advance,(:ready,))
    budget=_unstructured_call_budget(max_additional_steps)
    time_limit=_unstructured_time_limit(until_time,state)
    after_step === nothing || applicable(after_step,state) || throw(ArgumentError(
        "after_step must be callable with the unstructured run state"))
    after_observation === nothing || applicable(after_observation,state) || throw(ArgumentError(
        "after_observation must be callable with the unstructured run state"))
    after_observation === nothing || after_step !== nothing || throw(ArgumentError(
        "after_observation requires an after_step observer to acknowledge the accepted state"))
    state.initialized || throw(ArgumentError("unstructured numeric state is not initialized"))
    state.lifecycle.phase=:advancing
    try
        additional_steps=0
        while state.accepted_time < time_limit && state.accepted_steps < state.max_steps &&
              additional_steps < budget
            remaining=time_limit-state.accepted_time
            candidate_step=state.accepted_steps+1
            Simflow.with_transport_scope!(state.lifecycle.execution_owner;epoch=(:unstructured_step,candidate_step)) do
                facts=advance_unstructured_step!(state.block,remaining,state.cfl,state.order,
                    state.riemann_id;step=candidate_step,comm_cart=_unstructured_run_communicator(state),gpu_aware=state.gpu_aware)
                _accept_unstructured_step_metadata!(state,facts,remaining,candidate_step)
            end
            additional_steps+=1
            if after_step !== nothing
                after_step(state)
                state.last_observed_step=state.accepted_steps
                after_observation===nothing || after_observation(state)
            end
        end
        result=_unstructured_run_result(state,time_limit)
        state.lifecycle.phase=result.stop_reason in (:final_time,:step_limit) ? :finished : :ready
        return result
    catch exception
        _mark_case_failed!(state,exception;operation=:advance,backtrace=catch_backtrace())
        rethrow()
    end
end
