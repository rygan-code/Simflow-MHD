# === Case-local execution domain =============================================
# A domain borrows the resources already managed by its backend. It neither
# selects a device nor acquires, completes, releases or finalizes any resource.

if !@isdefined(_runtime_invoke)
    Base.include(@__MODULE__, joinpath(@__DIR__, "..", "solver", "lifecycle", "runtime_bridge.jl"))
end

"""Captured backend and device identity; constructing this value has no device side effects."""
struct ExecutionDevice{I}
    backend::Symbol
    identity::I
    function ExecutionDevice(backend::Symbol,identity)
        backend in (:cpu,:cuda,:rocm) || throw(ArgumentError(
            "unsupported execution backend: $backend"))
        return new{typeof(identity)}(backend,identity)
    end
end

"""Backend adapter to live stream, communicator owner and owned-range resources."""
abstract type AbstractExecutionDomainBinding end

"""One case's binding lifetime, independent of process MPI/device ownership."""
mutable struct ExecutionDomainOwner
    domain::Any
    closed::Bool
    transport_ledger::Any
    execution_affinity::Any
    execution_lock::ReentrantLock
end
ExecutionDomainOwner()=ExecutionDomainOwner(nothing,false,nothing,nothing,ReentrantLock())
# Former positional construction remains a resource-neutral operation.
ExecutionDomainOwner(domain,closed::Bool,ledger=nothing)=
    ExecutionDomainOwner(domain,closed,ledger,nothing,ReentrantLock())

"""
Read-only binding of a case owner, captured device and backend resources.

Accessors borrow live resources from `binding`; they do not cache communicator
or range authority. Closing the owner revokes these accessors, including those
on a previously borrowed domain. It does not establish transport completion.
"""
struct ExecutionDomain{B<:AbstractExecutionDomainBinding}
    owner::ExecutionDomainOwner
    device::ExecutionDevice
    binding::B
end

function _bind_execution_domain!(owner::ExecutionDomainOwner,
                                 device::ExecutionDevice,
                                 binding::AbstractExecutionDomainBinding)
    owner.closed && throw(ArgumentError("execution domain owner is closed"))
    owner.domain===nothing || throw(ArgumentError("execution domain is already bound"))
    domain=ExecutionDomain(owner,device,binding)
    owner.domain=domain
    return domain
end

function _require_live_execution_domain(domain::ExecutionDomain)
    domain.owner.closed && throw(ArgumentError("execution domain owner is closed"))
    domain.owner.domain===domain || throw(ArgumentError("execution domain binding is stale"))
    return domain
end

function execution_domain(owner::ExecutionDomainOwner)
    owner.closed && throw(ArgumentError("execution domain owner is closed"))
    owner.domain isa ExecutionDomain || throw(ArgumentError("execution domain is not bound"))
    return _require_live_execution_domain(owner.domain)
end
execution_domain(domain::ExecutionDomain)=_require_live_execution_domain(domain)

# GPU adapters return stable device/context/native-stream identity, never the
# independent overlap compute stream. Binding a domain itself remains inert.
_execution_context_identity(::AbstractExecutionDomainBinding)=throw(ArgumentError(
    "GPU execution binding has no live execution identity adapter"))

"""
Fix a GPU owner's Task and actual default execution context on first use.
Later Task/device/context/default-stream changes are unsupported and rejected.
No stream activation, synchronization or transport completion is performed.
CPU and unbound owners retain their original synchronous/metadata behavior.
An already bound identity remains usable for same-context no-scope cleanup
after revocation; revocation cannot create a new completion authority.
"""
function assert_execution_context!(owner::ExecutionDomainOwner)
    domain=owner.domain
    domain isa ExecutionDomain || return nothing
    domain.device.backend===:cpu && return nothing
    return lock(owner.execution_lock) do
        affinity=owner.execution_affinity
        if affinity!==nothing
            affinity.task===current_task() || throw(ArgumentError("GPU execution owner Task changed"))
        else
            owner.closed && throw(ArgumentError("closed GPU execution owner has no execution identity"))
        end
        identity=_runtime_invoke(_execution_context_identity,domain.binding)
        isequal(identity.device,domain.device.identity) || throw(ArgumentError("GPU execution device changed"))
        if affinity===nothing
            owner.execution_affinity=(task=current_task(),identity=identity)
        else
            isequal(affinity.identity,identity) || throw(ArgumentError("GPU execution context or default stream changed"))
        end
        return identity
    end
end
assert_execution_context!(::Nothing)=nothing

# :default is a selection resolved at the execution boundary, never proof by
# Symbol equality. Explicit streams preserve the original object identity rule.
function _execution_transport_stream(owner::ExecutionDomainOwner,stream)
    identity=assert_execution_context!(owner)
    return stream===:default && identity!==nothing ?
        (backend=owner.domain.device.backend,identity=identity) : stream
end

# Revocation only: existing communicator/device owners retain all cleanup and
# completion duties. In particular, closing an unbound owner is safe as well.
function _close_execution_domain!(owner::ExecutionDomainOwner)
    # Revocation is not completion. Keep unresolved transport roots alive even
    # when this owner/domain cycle becomes unreachable from the caller.
    if owner.transport_ledger!==nothing && isdefined(@__MODULE__,:quarantine_transport!)
        _runtime_invoke(quarantine_transport!,owner.transport_ledger)
    end
    owner.closed=true
    return nothing
end

function execution_device(domain::ExecutionDomain)
    _require_live_execution_domain(domain)
    return domain.device
end

_execution_stream(::AbstractExecutionDomainBinding)=throw(ArgumentError(
    "execution stream is unavailable for this domain binding"))
_execution_communicator(::AbstractExecutionDomainBinding;role::Symbol=:case,block=nothing)=
    throw(ArgumentError("execution communicator role $role is unavailable for this domain binding"))
_execution_communicator_owner(::AbstractExecutionDomainBinding)=throw(ArgumentError(
    "execution communicator owner is unavailable for this domain binding"))
_execution_owned_ranges(::AbstractExecutionDomainBinding)=throw(ArgumentError(
    "execution owned ranges are unavailable for this domain binding"))

function execution_stream(domain::ExecutionDomain)
    _require_live_execution_domain(domain)
    return _runtime_invoke(_execution_stream,domain.binding)
end

function execution_communicator(domain::ExecutionDomain;role::Symbol=:case,block=nothing)
    _require_live_execution_domain(domain)
    return _runtime_invoke(_execution_communicator,domain.binding;role,block)
end

function execution_communicator_owner(domain::ExecutionDomain)
    _require_live_execution_domain(domain)
    return _runtime_invoke(_execution_communicator_owner,domain.binding)
end

function execution_owned_ranges(domain::ExecutionDomain)
    _require_live_execution_domain(domain)
    return _runtime_invoke(_execution_owned_ranges,domain.binding)
end
