# Failure records supplement the thrown exception; they do not replace its identity.
struct CleanupFailure
    resource::Symbol
    error::Any
    backtrace::Any
end

struct CleanupFailures <: Exception
    failures::Vector{CleanupFailure}
end
function Base.showerror(io::IO,error::CleanupFailures)
    print(io,"$(length(error.failures)) independent cleanup failures")
    for failure in error.failures
        print(io,"\n  ",failure.resource,": ")
        showerror(io,failure.error)
    end
end

mutable struct FailureEnvelope
    operation::Symbol
    rank::Union{Nothing,Int}
    stage::Any
    block::Any
    step::Any
    error::Any
    backtrace::Any
    communication::Symbol
    cleanup_failures::Vector{CleanupFailure}
end
FailureEnvelope(operation,rank,stage,block,step,error,backtrace) =
    FailureEnvelope(operation,rank,stage,block,step,error,backtrace,:not_applicable,CleanupFailure[])

function _append_cleanup_failure!(errors::AbstractVector,resource::Symbol,error,backtrace)
    if error isa CleanupFailures
        append!(errors,error.failures)
    else
        push!(errors,CleanupFailure(resource,error,backtrace))
    end
    return nothing
end

function _attempt_cleanup!(errors::AbstractVector,resource::Symbol,operation)
    try
        operation()
        return true
    catch error
        _append_cleanup_failure!(errors,resource,error,catch_backtrace())
        return false
    end
end
_attempt_cleanup!(operation,errors::AbstractVector,resource::Symbol) =
    _attempt_cleanup!(errors,resource,operation)

function _throw_cleanup_failures(errors::AbstractVector)
    isempty(errors) && return nothing
    length(errors)==1 && throw(first(errors).error)
    throw(CleanupFailures(CleanupFailure[errors...]))
end

# A per-case registry is deliberately limited to handles acquired by that case.
# Process MPI/device contexts and caller-owned input files are borrowed records.
mutable struct CaseResource
    name::Symbol
    handle::Any
    acquired_phase::Symbol
    ownership::Symbol
    cleanup::Any
    cleanup_attempted::Bool
    released::Bool
end
mutable struct CaseResourceRegistry
    entries::Vector{CaseResource}
    cleanup_failures::Vector{CleanupFailure}
    closed::Bool
end
CaseResourceRegistry() = CaseResourceRegistry(CaseResource[],CleanupFailure[],false)

# A failed completion/cleanup must outlive a factory's local scope and a caller
# dropping its case. Successful Julia-managed owners keep their ordinary lifetime.
const _retained_case_resource_owners = Any[]
function _retain_case_resource_owner!(owner)
    any(item -> item === owner, _retained_case_resource_owners) ||
        push!(_retained_case_resource_owners, owner)
    return nothing
end

function _register_case_resource!(registry::CaseResourceRegistry,name::Symbol,handle;
                                  phase::Symbol,ownership::Symbol=:owned,cleanup=nothing)
    registry.closed && throw(ArgumentError("cannot register a resource after cleanup"))
    ownership in (:owned,:borrowed) || throw(ArgumentError("unknown resource ownership $ownership"))
    any(entry -> entry.name===name,registry.entries) &&
        throw(ArgumentError("resource $name already registered"))
    ownership===:borrowed && cleanup!==nothing &&
        throw(ArgumentError("a borrowed resource cannot have a cleanup action"))
    resource=CaseResource(name,handle,phase,ownership,cleanup,false,false)
    push!(registry.entries,resource)
    return resource
end

function _cleanup_case_resources!(registry::CaseResourceRegistry)
    registry.closed && return nothing
    registry.closed=true # Freeze acquisitions before invoking any cleanup callback.
    try
        for resource in Iterators.reverse(registry.entries)
            resource.ownership===:owned && resource.cleanup!==nothing || continue
            resource.cleanup_attempted && continue
            resource.cleanup_attempted=true
            outcome=Ref{Any}(nothing)
            completed=_attempt_cleanup!(registry.cleanup_failures,resource.name,
                () -> (outcome[]=_runtime_invoke(resource.cleanup,resource.handle)))
            resource.released=completed && outcome[]!==false
        end
    finally
        registry.closed=true
        any(resource -> resource.ownership === :owned && resource.cleanup_attempted &&
            !resource.released, registry.entries) && _retain_case_resource_owner!(registry)
    end
    _throw_cleanup_failures(registry.cleanup_failures)
    return nothing
end

"""
    acquire_case_resource!(acquire, state_or_registry, name; cleanup, ...)

Reserve an owner before a purely local acquisition. The returned handle becomes
reachable before callers write headers or invoke further hooks. The caller must
provide cleanup; MPI/device contexts and input paths remain borrowed. This does
not coordinate arbitrary collective hooks or roll back their external effects.
"""
function acquire_case_resource!(acquire, registry::CaseResourceRegistry, name::Symbol;
                                cleanup, phase::Symbol=:preparing)
    resource=_register_case_resource!(registry,name,nothing;phase,cleanup)
    try
        resource.handle=acquire()
    catch
        # Nothing was returned, so there is no handle for this owner to release.
        filter!(entry -> entry !== resource, registry.entries)
        rethrow()
    end
    return resource.handle
end
function acquire_case_resource!(acquire, state, name::Symbol;cleanup)
    control=case_lifecycle(state)
    control===nothing && throw(ArgumentError("state does not expose a case lifecycle"))
    return acquire_case_resource!(acquire,control.resources,name;cleanup,phase=control.phase)
end
