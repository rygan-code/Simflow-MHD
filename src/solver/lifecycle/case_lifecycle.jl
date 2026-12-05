# Shared control lifecycle; physics initialization and numerical transactions stay
# in each backend. Define this contract once in Simflow and import in case modules.
const CASE_PHASES = (:created,:preparing,:prepared,:initializing,:ready,:advancing,
                     :finished,:writing,:failed,:finalizing,:finalized)

mutable struct CaseLifecycle
    phase::Symbol
    output_written::Bool
    primary_error::Any
    cleanup_error::Any
    failure::Union{Nothing,FailureEnvelope}
    resources::CaseResourceRegistry
    device_completion::Symbol
    execution_owner::ExecutionDomainOwner
    function CaseLifecycle(phase::Symbol=:created)
        phase in CASE_PHASES || throw(ArgumentError("unknown case phase: $phase"))
        new(phase,false,nothing,nothing,nothing,CaseResourceRegistry(),:unknown,ExecutionDomainOwner())
    end
end

case_lifecycle(state) = nothing
function execution_domain(state)
    control=_runtime_invoke(case_lifecycle,state)
    control===nothing && throw(ArgumentError("state does not expose a case execution domain"))
    return execution_domain(control.execution_owner)
end
# Package-owned dispatch boundary for configured states created in case modules.
# The accessor exists before runtime types are defined, so public phase queries
# do not depend on a newly created module's method-definition world.
abstract type AbstractConfiguredUnstructuredCaseState end
case_lifecycle(state::AbstractConfiguredUnstructuredCaseState) = state.lifecycle
function case_phase(state)
    control=case_lifecycle(state)
    control === nothing && throw(ArgumentError("state does not expose a case lifecycle"))
    return control.phase
end

function _require_case_phase(state,operation::Symbol,allowed)
    control=case_lifecycle(state)
    control === nothing && throw(ArgumentError("state does not expose a case lifecycle"))
    control.phase in allowed || throw(ArgumentError(
        "cannot $operation a case in phase $(control.phase); expected $(join(string.(allowed), ", "))"))
    return control
end

function _mark_case_failed!(state,error;operation::Symbol=:operation,backtrace=nothing)
    control=case_lifecycle(state)
    if control !== nothing && control.phase !== :finalized
        if control.primary_error === nothing
            control.primary_error=error
            control.failure=FailureEnvelope(operation,nothing,nothing,nothing,nothing,error,backtrace)
        end
        control.phase=:failed
    end
    return nothing
end

function _case_operation!(operation, state, name::Symbol, allowed, active::Symbol, committed::Symbol)
    control=_require_case_phase(state,name,allowed)
    control.phase=active
    try
        result=operation()
        control.phase=committed
        return result
    catch error
        _mark_case_failed!(state,error;operation=name,backtrace=catch_backtrace())
        rethrow()
    end
end

function _case_finalize!(operation,state)
    control=case_lifecycle(state)
    control === nothing && return operation()
    control.phase === :finalized && return nothing
    control.phase=:finalizing
    errors=CleanupFailure[]
    result=nothing
    try
        _attempt_cleanup!(errors,:case_finalize,() -> (result=operation()))
        try
            _cleanup_case_resources!(control.resources)
        catch error
            if isempty(control.resources.cleanup_failures)
                _append_cleanup_failure!(errors,:registered_resources,error,catch_backtrace())
            else
                append!(errors,control.resources.cleanup_failures)
            end
        end
    finally
        # Even a failed close cannot make this object safe to reuse.
        control.phase=:finalized
        # Revoke domain borrows even when cleanup failed; this is not proof of
        # device/request completion and never frees a process or case resource.
        _close_execution_domain!(control.execution_owner)
    end
    if !isempty(errors)
        control.cleanup_error=length(errors)==1 ? first(errors).error : CleanupFailures(errors)
        control.failure===nothing || append!(control.failure.cleanup_failures,errors)
        _throw_cleanup_failures(errors)
    end
    return result
end

function _finalize_after_failure!(finalize_operation,state,primary_error)
    _mark_case_failed!(state,primary_error;backtrace=catch_backtrace())
    try
        finalize_operation()
    catch cleanup_error
        control=case_lifecycle(state)
        if control !== nothing && control.cleanup_error===nothing
            control.cleanup_error=cleanup_error
            control.failure===nothing || _append_cleanup_failure!(
                control.failure.cleanup_failures,:case_finalize,cleanup_error,catch_backtrace())
        end
        # The caller rethrows the original error. Record the independent cleanup
        # failure without replacing its identity or claiming recovery succeeded.
        try
            @error "Case cleanup failed after the original operation failed" exception=(cleanup_error,catch_backtrace())
        catch
            # A failing logger must not replace the original operation error.
        end
    end
    return nothing
end

# Only for local work without communication. Never wrap an entire solver stage
# containing internal collectives in this boundary.
function _case_local_mpi_operation!(operation,mpi,comm,name::Symbol;state=nothing,step=nothing)
    comm===nothing && return operation()
    adapter=MPIFailureAdapter(mpi)
    adapter.size(comm)==1 && return operation()
    domain=MPIFailureDomain(comm;adapter,terminate_handler=(domain,envelope) ->
        _mpi_call(mpi,:Abort,domain.communicator,99))
    try
        return _mpi_local_agreement!(operation,domain;context=(operation=name,step=step))
    catch error
        control=state===nothing ? nothing : case_lifecycle(state)
        if control!==nothing && control.primary_error===nothing
            control.primary_error=error
            control.failure=domain.failure
        end
        rethrow()
    end
end

