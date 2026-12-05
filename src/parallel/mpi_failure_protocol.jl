# Explicit MPI failure boundaries. This file does not import/initialize MPI:
# callers pass the package module after choosing their communicator.
if !isdefined(@__MODULE__, :Simflow)
    import Simflow
end
for failure_binding in (:FailureEnvelope,:CleanupFailure,:CleanupFailures,
                        :_attempt_cleanup!,:_throw_cleanup_failures)
    if !isdefined(@__MODULE__,failure_binding)
        @eval import .Simflow: $failure_binding
    end
end

"""Injectable operations; `MPIFailureAdapter(mpi)` uses MPI.jl's public API."""
struct MPIFailureAdapter{R,S,N,X,B,W}
    rank::R
    size::S
    minimum::N
    maximum::X
    broadcast::B
    waitall::W
end

_mpi_failure_binding(mpi::Module,name::Symbol)=isdefined(mpi,name) ? Base.invokelatest(getfield,mpi,name) : getfield(mpi,name)
@inline _mpi_direct_call(fn,args...)=applicable(fn,args...) ? fn(args...) : _runtime_invoke(fn,args...)
function MPIFailureAdapter(mpi::Module)
    comm_rank=_mpi_failure_binding(mpi,:Comm_rank)
    comm_size=_mpi_failure_binding(mpi,:Comm_size)
    allreduce=_mpi_failure_binding(mpi,:Allreduce)
    min_op=_mpi_failure_binding(mpi,:MIN)
    max_op=_mpi_failure_binding(mpi,:MAX)
    bcast_fn=_mpi_failure_binding(mpi,:bcast)
    waitall_fn=_mpi_failure_binding(mpi,:Waitall)
    return MPIFailureAdapter(
        comm -> _mpi_direct_call(comm_rank,comm),
        comm -> _mpi_direct_call(comm_size,comm),
        (value,comm) -> _mpi_direct_call(allreduce,value,min_op,comm),
        (value,comm) -> _mpi_direct_call(allreduce,value,max_op,comm),
        (value,root,comm) -> _mpi_direct_call(bcast_fn,value,root,comm),
        requests -> _mpi_direct_call(waitall_fn,requests))
end

struct MPIBoundaryMismatch <: Exception
    operation::Symbol
    epoch::Int
    minimum_epoch::Int
    maximum_epoch::Int
end
function Base.showerror(io::IO,error::MPIBoundaryMismatch)
    print(io,"MPI local boundary mismatch for ",error.operation," at epoch ",error.epoch,
        "; participating epochs=",error.minimum_epoch,":",error.maximum_epoch)
end

struct PeerFailure <: Exception
    envelope::FailureEnvelope
    exception_type::String
    message::String
end
function Base.showerror(io::IO,error::PeerFailure)
    print(io,"MPI peer rank ",error.envelope.rank," failed during ",error.envelope.operation,
        " (",error.exception_type,"): ",error.message)
end

struct MPICommunicationUnavailable <: Exception
    operation::Symbol
    cause::Any
end

struct MPICoordinatedFailure <: Exception
    envelope::FailureEnvelope
end
function Base.showerror(io::IO,error::MPICoordinatedFailure)
    print(io,"MPI failure domain is closed after coordinated failure during ",
        error.envelope.operation,"; create a new case/domain to retry")
end
function Base.showerror(io::IO,error::MPICommunicationUnavailable)
    print(io,"MPI communicator unavailable during ",error.operation,
        "; pending requests and buffers cannot be reused")
    error.cause===nothing || (print(io,": ");showerror(io,error.cause))
end

"""Strong references retained when transport completion could not be established."""
struct PendingMPIReferences{R,B,S}
    requests::R
    buffers::B
    post_complete::Bool
    request_snapshot::S
end
PendingMPIReferences(requests,buffers,post_complete::Bool)=PendingMPIReferences(
    requests,buffers,post_complete,_transport_failure_request_snapshot(requests))

mutable struct MPIFailureDomain{C,A,T}
    communicator::C
    adapter::A
    terminate_handler::T
    rank::Int
    size::Int
    status::Symbol
    next_epoch::Int
    failure::Union{Nothing,FailureEnvelope}
    secondary_errors::Vector{CleanupFailure}
    pending::Vector{Any}
end

# In particular, callers using the convenience domain must not let a rethrown
# original callback exception drop the only live MPI buffer reference. Unknown
# completion is quarantined until process termination, never silently reclaimed.
const _quarantined_mpi_domains=MPIFailureDomain[]

"""
    MPIFailureDomain(comm; adapter, terminate_handler=nothing)

The communicator is borrowed, never freed/finalized by this object. A termination
handler is an explicit process-owner policy and receives `(domain, envelope)`.
Without one, an unusable transport raises locally; this does not promise peer
termination. Retained request/buffer references must outlive the MPI job.
"""
function MPIFailureDomain(comm;adapter,terminate_handler=nothing)
    return MPIFailureDomain(comm,adapter,terminate_handler,Int(adapter.rank(comm)),
        Int(adapter.size(comm)),:available,0,nothing,
        CleanupFailure[],Any[])
end

_mpi_context_value(context,name,default=nothing)=hasproperty(context,name) ? getproperty(context,name) : default
function _mpi_failure_envelope(domain,context,error,backtrace)
    envelope=FailureEnvelope(_mpi_context_value(context,:operation,:mpi_operation),
        domain.rank,_mpi_context_value(context,:stage),
        _mpi_context_value(context,:block),_mpi_context_value(context,:step),error,backtrace)
    envelope.communication=domain.status===:unusable ? :unusable : :available
    append!(envelope.cleanup_failures,domain.secondary_errors)
    return envelope
end

function _require_mpi_available(domain,context)
    domain.status===:available && return nothing
    domain.status===:failed && throw(MPICoordinatedFailure(domain.failure))
    throw(MPICommunicationUnavailable(_mpi_context_value(context,:operation,:mpi_operation),
        domain.failure===nothing ? nothing : domain.failure.error))
end

function _sync_mpi_cleanup_errors!(domain)
    domain.failure===nothing && return nothing
    for failure in domain.secondary_errors
        any(item -> item===failure,domain.failure.cleanup_failures) ||
            push!(domain.failure.cleanup_failures,failure)
    end
    return nothing
end

function _mark_mpi_unusable!(domain,error,backtrace;context,
                            requests=nothing,buffer_refs=(),post_complete=false)
    was_available=domain.status===:available
    domain.status=:unusable
    envelope=_mpi_failure_envelope(domain,context,error,backtrace)
    domain.failure===nothing && (domain.failure=envelope)
    domain.failure.communication=:unusable
    requests===nothing || push!(domain.pending,
        PendingMPIReferences(requests,buffer_refs,post_complete))
    # An unusable communicator also needs protection when no request object was
    # returned (for example an agreement or blocking transport failure).
    if !any(item -> item===domain,_quarantined_mpi_domains)
        push!(_quarantined_mpi_domains,domain)
    end
    # A failing policy/logger cannot replace the operation's primary exception.
    if was_available && domain.terminate_handler!==nothing
        _attempt_cleanup!(domain.secondary_errors,:mpi_termination_handler) do
            domain.terminate_handler(domain,domain.failure)
        end
    end
    _sync_mpi_cleanup_errors!(domain)
    return domain
end

function _mpi_error_summary(error)
    message=try
        sprint(showerror,error)
    catch
        "exception display failed"
    end
    return (exception_type=string(typeof(error)),message=message)
end

"""
    _mpi_local_agreement!(operation, domain; context, epoch=domain.next_epoch,
                          validate_boundary=true)

Run a *purely local* operation at an agreed boundary. Every communicator member
must enter in the same order and supply the same operation name/epoch. Stage,
block and step provide local context and may differ. There must be no outstanding
requests, hidden collectives, or communication in `operation`. This helper cannot
rescue a peer already blocked inside such an operation or a lost MPI process.

Each failing rank rethrows its own original exception. Healthy ranks throw a
PeerFailure with the lowest failing rank's summary. Lowest rank is deterministic
report selection, not a global chronological first error.

The `validate_boundary=false` adapter is only for an already proven common
boundary with the same operation/epoch on every rank. It skips the name/epoch
handshake and performs one reduction on normal execution, plus a broadcast on
failure. The caller then owns matching; this mode does not detect divergence.
"""
function _mpi_local_agreement!(operation,domain::MPIFailureDomain;
                              context=(operation=:local_operation,),epoch=domain.next_epoch,
                              validate_boundary::Bool=true)
    _require_mpi_available(domain,context)
    isempty(domain.pending) || throw(ArgumentError("MPI agreement requires no unresolved requests"))
    adapter=domain.adapter
    comm=domain.communicator
    rank=domain.rank
    size=domain.size
    local_epoch=Int(epoch)
    local_operation=Symbol(_mpi_context_value(context,:operation,:local_operation))
    minimum_epoch=maximum_epoch=local_epoch
    canonical_operation=string(local_operation)
    mismatch_rank=size
    if validate_boundary
        try
            minimum_epoch=adapter.minimum(local_epoch,comm)
            maximum_epoch=adapter.maximum(local_epoch,comm)
            canonical_operation=adapter.broadcast(rank==0 ? string(local_operation) : nothing,0,comm)
            mismatch=minimum_epoch!=maximum_epoch || local_epoch!=domain.next_epoch ||
                string(local_operation)!=canonical_operation
            mismatch_rank=adapter.minimum(mismatch ? rank : size,comm)
        catch error
            _mark_mpi_unusable!(domain,error,catch_backtrace();context)
            rethrow()
        end
    end
    if mismatch_rank<size
        error=MPIBoundaryMismatch(Symbol(canonical_operation),local_epoch,minimum_epoch,maximum_epoch)
        domain.failure===nothing && (domain.failure=_mpi_failure_envelope(domain,context,error,nothing))
        domain.status=:failed
        throw(error)
    end

    result=nothing
    local_error=nothing
    local_backtrace=nothing
    try
        result=operation()
    catch error
        local_error=error
        local_backtrace=catch_backtrace()
    end
    # A completion check inside local work may discover an unusable device or
    # transport. Preserve the local cause if the test termination policy returns.
    if domain.status !== :available && local_error !== nothing
        throw(local_error)
    end
    _require_mpi_available(domain,context)
    failed_rank=size
    summary=nothing
    try
        failed_rank=adapter.minimum(local_error===nothing ? size : rank,comm)
        if failed_rank<size
            payload=rank==failed_rank ? merge(_mpi_error_summary(local_error),
                (operation=local_operation,rank=rank,stage=_mpi_context_value(context,:stage),
                 block=_mpi_context_value(context,:block),step=_mpi_context_value(context,:step))) : nothing
            summary=adapter.broadcast(payload,failed_rank,comm)
        end
    catch error
        if local_error===nothing
            _mark_mpi_unusable!(domain,error,catch_backtrace();context)
            rethrow()
        end
        _attempt_cleanup!(domain.secondary_errors,:mpi_failure_agreement) do
            throw(error)
        end
        _mark_mpi_unusable!(domain,local_error,local_backtrace;context)
        throw(local_error)
    end
    domain.next_epoch+=1
    if local_error!==nothing
        domain.failure===nothing && (domain.failure=_mpi_failure_envelope(
            domain,context,local_error,local_backtrace))
        domain.status=:failed
        _sync_mpi_cleanup_errors!(domain)
        throw(local_error)
    elseif failed_rank<size
        remote_error=ErrorException(summary.message)
        envelope=FailureEnvelope(summary.operation,summary.rank,summary.stage,summary.block,
            summary.step,remote_error,nothing)
        envelope.communication=:available
        failure=PeerFailure(envelope,summary.exception_type,summary.message)
        domain.failure===nothing && (domain.failure=envelope)
        domain.status=:failed
        _sync_mpi_cleanup_errors!(domain)
        throw(failure)
    end
    return result
end

"""
    _complete_mpi_overlap!(operation, requests, comm; context, adapter,
                          domain=nothing, post_complete=true, post_error=nothing,
                          buffer_refs=(), on_finished=nothing)

Complete a *fully posted and matched* batch around a local overlap callback.
Normal execution performs only Waitall, no collective agreement. A callback or
trace failure still waits this batch, preserving its primary exception. The
caller must coordinate at its next common safe boundary before another exchange.

For partial-post or Waitall failure, do not retry/wait blindly: mark the domain
unusable and retain requests/buffers. No implicit MPI.Abort/Finalize/free occurs.
`post_complete=false` requires the caller's original `post_error` when available.
"""
function _complete_mpi_overlap!(operation,requests,comm;context=(operation=:mpi_overlap,),
        adapter,domain=nothing,post_complete=true,post_error=nothing,post_backtrace=nothing,
        buffer_refs=(),on_finished=nothing,transport=nothing)
    domain===nothing && (domain=MPIFailureDomain(comm;adapter))
    domain.communicator===comm || throw(ArgumentError("overlap communicator does not match failure domain"))
    _require_mpi_available(domain,context)
    if !post_complete
        error=post_error===nothing ? MPICommunicationUnavailable(
            _mpi_context_value(context,:operation,:mpi_overlap),nothing) : post_error
        mark_transport_failed!(transport,error;unknown=true)
        _mark_mpi_unusable!(domain,error,post_backtrace;context,requests,buffer_refs,post_complete=false)
        throw(error)
    end
    primary_error=nothing
    primary_backtrace=nothing
    result=nothing
    try
        result=operation()
    catch error
        primary_error=error
        primary_backtrace=catch_backtrace()
    end
    try
        isempty(requests) || adapter.waitall(requests)
    catch error
        if primary_error===nothing
            mark_transport_failed!(transport,error;unknown=true)
            _mark_mpi_unusable!(domain,error,catch_backtrace();context,requests,buffer_refs,post_complete=true)
            rethrow()
        end
        _attempt_cleanup!(domain.secondary_errors,:mpi_waitall) do
            throw(error)
        end
        mark_transport_failed!(transport,primary_error;unknown=true)
        _mark_mpi_unusable!(domain,primary_error,primary_backtrace;context,requests,
            buffer_refs,post_complete=true)
        throw(primary_error)
    end
    # Waitall proves MPI completion only. Receive copies/unpack and any
    # independent reader stream retain their original later proof points.
    mark_transport_mpi_complete!(transport)
    if on_finished!==nothing
        try
            on_finished()
        catch error
            if primary_error===nothing
                domain.failure===nothing && (domain.failure=_mpi_failure_envelope(
                    domain,context,error,catch_backtrace()))
                rethrow()
            end
            _attempt_cleanup!(domain.secondary_errors,:mpi_finished_trace) do
                throw(error)
            end
        end
    end
    if primary_error!==nothing
        domain.failure===nothing && (domain.failure=_mpi_failure_envelope(
            domain,context,primary_error,primary_backtrace))
        _sync_mpi_cleanup_errors!(domain)
        throw(primary_error)
    end
    return result
end
