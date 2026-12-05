# === Transport completion facts =============================================
# These records execute no MPI/device operation. Callers add facts only after
# an existing operation supplies the proof. Stream ordering is not completion.
if !@isdefined(_runtime_invoke)
    Base.include(@__MODULE__, joinpath(@__DIR__, "..", "solver", "lifecycle", "runtime_bridge.jl"))
end
const _live_transport_ledgers=WeakRef[]

"""
Case-local outstanding borrows and bounded, resource-free completion receipts.
`last_failure` is the latest metadata summary, not the run's first-cause authority;
each handle retains its first cause and the existing failure owner controls it.
"""
mutable struct TransportLedger
    owner::ExecutionDomainOwner
    active::Vector{Any}
    receipts::Vector{Any}
    receipt_limit::Int
    last_failure::Any
    function TransportLedger(owner::ExecutionDomainOwner;receipt_limit::Integer=32)
        owner.closed && throw(ArgumentError("execution domain owner is closed"))
        receipt_limit>=0 || throw(ArgumentError("transport receipt limit must be non-negative"))
        ledger=new(owner,Any[],Any[],Int(receipt_limit),nothing)
        push!(_live_transport_ledgers,WeakRef(ledger))
        return ledger
    end
end

# Failure/close roots are intentionally strong. A local exception or owner
# revocation cannot authorize collection of requests or asynchronous readers.
const _quarantined_transport_ledgers=TransportLedger[]
const _raw_failed_transports=Any[]

"""
    transport_ledger(owner)

Return the owner's persistent metadata ledger, creating it lazily. An existing
ledger remains inspectable after owner revocation; revocation never completes
its outstanding requests/device readers or releases their strong references.
"""
function transport_ledger(owner::ExecutionDomainOwner)
    ledger=owner.transport_ledger
    if ledger===nothing
        owner.closed && throw(ArgumentError("execution domain owner is closed"))
        ledger=TransportLedger(owner)
        owner.transport_ledger=ledger
    end
    ledger isa TransportLedger && ledger.owner===owner || throw(ArgumentError(
        "transport ledger belongs to another execution owner"))
    return ledger
end

"""
One actual batch. `mode` and `context` describe the caller; they select no
algorithm. `requests` becomes a shallow batch snapshot at the posted marker,
while `raw_requests` retains the original mutable container until release.
"""
mutable struct TransportHandle
    ledger::TransportLedger
    domain::Any
    owner::ExecutionDomainOwner
    epoch::Any
    communicator::Any
    mode::Symbol
    context::Any
    raw_requests::Any
    requests::Any
    buffer_refs::Any
    reuse_resources::Any
    request_count::Int
    buffer_count::Int
    device_required::Bool
    receive_required::Bool
    posted::Bool
    mpi_complete::Bool
    device_enqueued::Bool
    device_stream::Any
    receive_ready::Bool
    readers_complete::Bool
    unknown::Bool
    failure::Any
    released::Bool
end

mutable struct TransportScope
    ledger::TransportLedger
    epoch::Any
    consumer_stream::Any
    handles::Vector{Any}
    failure::Any
end
const _TRANSPORT_SCOPE_TLS_KEY=gensym(:simflow_transport_scope)

"""Return this task's current transport scope, or `nothing` for legacy callers."""
current_transport_scope()=get(task_local_storage(),_TRANSPORT_SCOPE_TLS_KEY,nothing)

# Ordinary markers belong to the active owner/epoch. Original synchronization
# may finish older batches of the same owner, and cleanup without a scope stays
# available after owner close; neither exception grants another owner's proof.
function _check_transport_marker_scope!(owner::ExecutionDomainOwner,epoch;require_epoch::Bool=true)
    assert_execution_context!(owner)
    scope=current_transport_scope()
    if scope!==nothing
        scope.ledger.owner===owner || throw(ArgumentError("transport marker owner mismatch"))
        !require_epoch || isequal(scope.epoch,epoch) || throw(ArgumentError("transport marker epoch mismatch"))
    end
    return nothing
end

_transport_reference_count(value)=value===nothing ? 0 :
    value isa Tuple || value isa AbstractVector ? length(value) : 1

# Some legacy exchanges keep separate send/receive vectors in one tuple. Copy
# every request container while borrowing each request object by identity.
_transport_request_snapshot(::Nothing)=nothing
_transport_request_snapshot(requests::NamedTuple)=map(_transport_request_snapshot,requests)
_transport_request_snapshot(requests::Tuple)=map(_transport_request_snapshot,requests)
_transport_request_snapshot(requests::AbstractVector)=map(_transport_request_snapshot,requests)
_transport_request_snapshot(request)=request
# Failure snapshots retain every request already returned, even if the caller
# later empties/reuses one of the original partial-post containers.
_transport_failure_request_snapshot(::Nothing)=nothing
_transport_failure_request_snapshot(requests::NamedTuple)=map(_transport_failure_request_snapshot,requests)
_transport_failure_request_snapshot(requests::Tuple)=map(_transport_failure_request_snapshot,requests)
_transport_failure_request_snapshot(requests::AbstractVector)=Tuple(_transport_failure_request_snapshot(r) for r in requests)
_transport_failure_request_snapshot(request)=request
_transport_request_count(::Nothing)=0
_transport_request_count(requests::NamedTuple)=sum(_transport_request_count,requests;init=0)
_transport_request_count(requests::Tuple)=sum(_transport_request_count,requests;init=0)
_transport_request_count(requests::AbstractVector)=sum(_transport_request_count,requests;init=0)
_transport_request_count(request)=1

function TransportHandle(ledger::TransportLedger,communicator;
                         epoch,requests=nothing,buffer_refs=(),mode::Symbol=:nonblocking,
                         device_required::Bool=false,receive_required::Bool=true,context=nothing)
    owner=ledger.owner
    owner.closed && throw(ArgumentError("execution domain owner is closed"))
    assert_transport_owner_reusable!(ledger;context)
    scope=current_transport_scope()
    if scope!==nothing
        scope.ledger===ledger && isequal(scope.epoch,epoch) || throw(ArgumentError(
            "transport handle does not match the active owner/epoch"))
    end
    domain=owner.domain
    domain===nothing || _require_live_execution_domain(domain)
    handle=TransportHandle(ledger,domain,owner,epoch,communicator,mode,context,
        requests,nothing,buffer_refs,nothing,0,_transport_reference_count(buffer_refs),
        device_required,receive_required,false,false,false,nothing,!receive_required,
        !device_required,false,nothing,false)
    push!(ledger.active,handle)
    scope===nothing || push!(scope.handles,handle)
    return handle
end

_transport_ref_tuple(::Nothing)=()
_transport_ref_tuple(refs::Tuple)=refs
_transport_ref_tuple(refs)=(refs,)

"""
Declare the actual reuse roles independently of broad lifetime retention.
Calls append claims while the borrow is live, including after MPI completion.
An already released batch has no borrow left to extend.
"""
function set_transport_reuse_resources!(handle::TransportHandle;
        mpi_refs=(),reader_refs=(),ordered_refs=())
    handle.released && return handle
    _check_transport_marker_scope!(handle.owner,handle.epoch)
    old=handle.reuse_resources
    old===nothing && (old=(mpi_refs=(),reader_refs=(),ordered_refs=()))
    handle.reuse_resources=(
        mpi_refs=(old.mpi_refs...,_transport_ref_tuple(mpi_refs)...),
        reader_refs=(old.reader_refs...,_transport_ref_tuple(reader_refs)...),
        ordered_refs=(old.ordered_refs...,_transport_ref_tuple(ordered_refs)...))
    # Role declarations are also lifetime claims, never weak references.
    retain_transport_buffers!(handle,(mpi_refs,reader_refs,ordered_refs))
    return handle
end
set_transport_reuse_resources!(::Nothing;kwargs...)=nothing

"""Retain scoped temporary inputs and append their precise reader/reuse roles."""
function retain_transport_resources!(refs;mpi_refs=(),reader_refs=(),ordered_refs=())
    scope=current_transport_scope()
    scope===nothing && return nothing
    for handle in scope.handles
        handle.released && continue
        # An unadapted batch still has conservative buffer claims. Adding a
        # temporary reader must not discard those claims as a side effect.
        previous=handle.reuse_resources===nothing ? handle.buffer_refs : ()
        retain_transport_buffers!(handle,refs)
        set_transport_reuse_resources!(handle;mpi_refs,
            reader_refs=(_transport_ref_tuple(previous)...,_transport_ref_tuple(reader_refs)...),ordered_refs)
    end
    return nothing
end

"""Begin recording a batch in the current scope; absent scope preserves legacy execution."""
function begin_transport!(communicator;requests=nothing,buffer_refs=(),
                          mode::Symbol=:nonblocking,device_required::Bool=false,
                          receive_required::Bool=true,context=nothing)
    scope=current_transport_scope()
    scope===nothing && return nothing
    return TransportHandle(scope.ledger,communicator;epoch=scope.epoch,requests,
        buffer_refs,mode,device_required,receive_required,context)
end

"""Keep temporary device/staging inputs reachable until this batch's readers finish."""
function retain_transport_buffers!(handle::TransportHandle,refs)
    _check_transport_marker_scope!(handle.owner,handle.epoch)
    handle.released && throw(ArgumentError("transport handle is released"))
    previous=handle.buffer_refs===nothing ? () :
        handle.buffer_refs isa Tuple ? handle.buffer_refs : (handle.buffer_refs,)
    additional=refs isa Tuple ? refs : (refs,)
    handle.buffer_refs=(previous...,additional...)
    handle.buffer_count=length(handle.buffer_refs)
    return handle
end
retain_transport_buffers!(::Nothing,refs)=nothing
function retain_transport_buffers!(refs)
    scope=current_transport_scope()
    scope===nothing && return nothing
    for handle in scope.handles
        handle.released || retain_transport_buffers!(handle,refs)
    end
    return nothing
end

# Identity keys include array parents, so a view cannot evade an outstanding
# borrow. Container vectors are traversed; numeric arrays remain one resource.
# No package/device reflection, MPI query or elementwise numeric scan occurs.
function _transport_resource_keys!(keys::Vector{Any},value)
    value===nothing && return keys
    value isa Union{Number,Symbol,AbstractString,Char} && return keys
    if value isa NamedTuple || value isa Tuple
        for item in value
            _transport_resource_keys!(keys,item)
        end
        return keys
    end
    any(item -> item===value,keys) && return keys
    push!(keys,value)
    if value isa AbstractArray
        parent_value=Base.parent(value)
        parent_value===value || _transport_resource_keys!(keys,parent_value)
        if value isa AbstractVector && !(eltype(value)<:Number)
            for item in value
                _transport_resource_keys!(keys,item)
            end
        end
    end
    return keys
end
_transport_resource_keys(value)=_transport_resource_keys!(Any[],value)
function _transport_resources_overlap(keys,refs)
    isempty(keys) && return false
    candidates=_transport_resource_keys(refs)
    return any(key -> any(candidate -> candidate===key,candidates),keys)
end

function _transport_scan_ledgers(;all_live::Bool=false)
    ledgers=TransportLedger[]
    scope=current_transport_scope()
    scope===nothing || push!(ledgers,scope.ledger)
    for ledger in _quarantined_transport_ledgers
        any(item -> item===ledger,ledgers) || push!(ledgers,ledger)
    end
    if all_live
        filter!(reference -> reference.value!==nothing,_live_transport_ledgers)
        for reference in _live_transport_ledgers
            ledger=reference.value
            ledger isa TransportLedger || continue
            any(item -> item===ledger,ledgers) || push!(ledgers,ledger)
        end
    end
    return ledgers
end

"""Strongly retain unresolved borrows; no cancellation, completion or retry."""
function quarantine_transport!(ledger::TransportLedger,error=nothing;unknown::Bool=true)
    if error!==nothing
        for handle in ledger.active
            mark_transport_failed!(handle,error;unknown)
        end
    end
    if !isempty(ledger.active) && !any(item -> item===ledger,_quarantined_transport_ledgers)
        push!(_quarantined_transport_ledgers,ledger)
    end
    return nothing
end
function quarantine_transport!(owner::ExecutionDomainOwner,error=nothing;unknown::Bool=true)
    owner.transport_ledger===nothing || quarantine_transport!(owner.transport_ledger,error;unknown)
    return nothing
end

struct TransportReuseUnconfirmed <: Exception
    access::Symbol
    context::Any
    summaries::Tuple
end
function Base.showerror(io::IO,error::TransportReuseUnconfirmed)
    print(io,"transport resource reuse is unconfirmed for ",error.access,
        " access (",length(error.summaries)," borrow(s))")
end

"""A new epoch cannot bypass a failed/unknown outstanding owner borrow."""
function assert_transport_owner_reusable!(ledger::TransportLedger;context=nothing)
    assert_execution_context!(ledger.owner)
    ledger.owner.closed && throw(ArgumentError("execution domain owner is closed"))
    failures=Tuple(transport_snapshot(handle) for handle in ledger.active if
        handle.unknown || handle.failure!==nothing)
    isempty(failures) || throw(TransportReuseUnconfirmed(:scope,_transport_metadata(context),failures))
    return nothing
end
function assert_transport_owner_reusable!(owner::ExecutionDomainOwner;context=nothing)
    assert_execution_context!(owner)
    owner.closed && throw(ArgumentError("execution domain owner is closed"))
    owner.transport_ledger===nothing || assert_transport_owner_reusable!(owner.transport_ledger;context)
    return nothing
end

"""
Reject reuse of the exact request/buffer or an array parent still borrowed by
the active scope or a quarantined failure. Host reuse requires actual reader
completion; ordered reuse is allowed only for explicitly declared same-stream
resources. Request containers and MPI-only resources need MPI completion.
Independent legacy resources remain inert; a scope boundary cannot make an
outstanding borrow of the same resource disappear.
"""
function assert_transport_reusable!(refs;access::Symbol=:host,stream=:default,context=nothing)
    access in (:host,:ordered,:requests) || throw(ArgumentError("invalid transport reuse access: $access"))
    keys=_transport_resource_keys(refs)
    incomplete=Any[]
    scope=current_transport_scope()
    scope===nothing || assert_execution_context!(scope.ledger.owner)
    for ledger in _transport_scan_ledgers(;all_live=true), handle in ledger.active
        handle.released && continue
        blocked=false
        requests=(handle.raw_requests,handle.requests)
        if _transport_resources_overlap(keys,requests)
            assert_execution_context!(handle.owner)
            blocked=handle.unknown || handle.failure!==nothing || !handle.posted || !handle.mpi_complete
        end
        if access!==:requests
            roles=handle.reuse_resources
            mpi_refs=roles===nothing ? () : roles.mpi_refs
            reader_refs=roles===nothing ? handle.buffer_refs : roles.reader_refs
            ordered_refs=roles===nothing ? () : roles.ordered_refs
            if _transport_resources_overlap(keys,mpi_refs)
                assert_execution_context!(handle.owner)
                blocked |= handle.unknown || handle.failure!==nothing || !handle.posted || !handle.mpi_complete
            end
            if _transport_resources_overlap(keys,reader_refs)
                assert_execution_context!(handle.owner)
                blocked |= !transport_releasable(handle) || handle.failure!==nothing
            end
            if _transport_resources_overlap(keys,ordered_refs)
                assert_execution_context!(handle.owner)
                if access===:ordered
                    same_owner=scope!==nothing && scope.ledger.owner===handle.owner
                    if same_owner
                        blocked |= !transport_consumer_ready(handle;stream)
                    else
                        blocked |= !transport_releasable(handle) || handle.failure!==nothing
                    end
                else
                    blocked |= !transport_releasable(handle) || handle.failure!==nothing
                end
            end
        end
        blocked && push!(incomplete,transport_snapshot(handle))
    end
    for record in _raw_failed_transports
        request_match=_transport_resources_overlap(keys,(record.requests,record.request_snapshot))
        buffer_match=access!==:requests && _transport_resources_overlap(keys,record.buffer_refs)
        (request_match || buffer_match) && push!(incomplete,
            (raw_failure=true,context=_transport_metadata(record.context),
             failure=_transport_failure_summary(record.error)))
    end
    isempty(incomplete) || throw(TransportReuseUnconfirmed(access,_transport_metadata(context),Tuple(incomplete)))
    return nothing
end

"""
Retain a raw transport failure without inventing posted/completion facts or
constructing a failure domain (which would query MPI). The original mutable
request container and an immutable failure-time snapshot are both retained.
"""
function retain_failed_transport!(communicator,requests,buffer_refs,error;context=nothing)
    record=(communicator=communicator,requests=requests,
        request_snapshot=_transport_failure_request_snapshot(requests),
        buffer_refs=buffer_refs,error=error,context=context)
    push!(_raw_failed_transports,record)
    scope=current_transport_scope()
    if scope!==nothing
        for handle in scope.ledger.active
            handle.communicator===communicator || continue
            mark_transport_failed!(handle,error;unknown=true)
        end
    end
    return record
end

function _transport_communicator_failures(communicator)
    incomplete=Any[]
    for ledger in _transport_scan_ledgers(;all_live=true), handle in ledger.active
        handle.communicator===communicator || continue
        (handle.unknown || handle.failure!==nothing) && push!(incomplete,transport_snapshot(handle))
    end
    for record in _raw_failed_transports
        record.communicator===communicator || continue
        push!(incomplete,(raw_failure=true,context=_transport_metadata(record.context),
            failure=_transport_failure_summary(record.error)))
    end
    if isdefined(@__MODULE__,:_quarantined_mpi_domains)
        for domain in _quarantined_mpi_domains
            domain.communicator===communicator || continue
            (domain.status===:unusable || !isempty(domain.pending)) || continue
            push!(incomplete,(mpi_failure_domain=true,status=domain.status))
        end
    end
    return incomplete
end

"""Reject a failed communicator before another post/query/collective can begin."""
function assert_transport_communicator_reusable!(communicator;context=nothing)
    failures=_transport_communicator_failures(communicator)
    isempty(failures) || throw(TransportReuseUnconfirmed(:communicator,_transport_metadata(context),Tuple(failures)))
    return nothing
end

"""Stronger teardown check: any unresolved MPI or device borrow is pending."""
function transport_communicator_pending(communicator)
    isempty(_transport_communicator_failures(communicator)) || return true
    return any(ledger -> any(handle -> !handle.released && handle.communicator===communicator,
        ledger.active),_transport_scan_ledgers(;all_live=true))
end

"""Validate an explicit operation identity without querying MPI or the device."""
function check_transport_identity!(handle::TransportHandle;owner=handle.owner,
                                    epoch=handle.epoch,communicator=handle.communicator)
    assert_execution_context!(handle.owner)
    handle.owner===owner || throw(ArgumentError("transport owner mismatch"))
    isequal(handle.epoch,epoch) || throw(ArgumentError("transport epoch mismatch"))
    handle.communicator===communicator || throw(ArgumentError("transport communicator mismatch"))
    return handle
end
check_transport_identity!(::Nothing;kwargs...)=nothing

function mark_transport_posted!(handle::TransportHandle)
    _check_transport_marker_scope!(handle.owner,handle.epoch)
    handle.released && throw(ArgumentError("transport handle is released"))
    handle.posted && throw(ArgumentError("transport batch is already posted"))
    handle.requests=_transport_request_snapshot(handle.raw_requests)
    handle.request_count=_transport_request_count(handle.requests)
    handle.posted=true
    return handle
end
mark_transport_posted!(::Nothing)=nothing

# CPU callbacks are synchronous in the current backend. This fact is consumed
# only at an explicit after-apply marker, never inferred at constructor/Waitall.
_transport_cpu(handle::TransportHandle)=!handle.device_required ||
    (handle.domain isa ExecutionDomain && handle.domain.device.backend===:cpu)

function transport_releasable(handle::TransportHandle)
    return handle.posted && handle.mpi_complete && handle.receive_ready &&
        handle.readers_complete && !handle.unknown
end
transport_releasable(::Nothing)=true

"""
Consumer ordering is weaker than completion: an enqueue to the exact consumer
stream permits its next ordered work but does not authorize buffer reuse/free.
"""
_transport_stream_matches(a,b)=a isa NamedTuple{(:backend,:identity)} &&
    b isa NamedTuple{(:backend,:identity)} ? isequal(a,b) : a===b

function transport_consumer_ready(handle::TransportHandle;stream=:default)
    resolved=_execution_transport_stream(handle.owner,stream)
    handle.unknown && return false
    handle.failure===nothing || return false
    handle.posted && handle.mpi_complete || return false
    ordered=handle.device_enqueued && _transport_stream_matches(handle.device_stream,resolved)
    return (handle.receive_ready || ordered) && (handle.readers_complete || ordered)
end
transport_consumer_ready(::Nothing;kwargs...)=true

# Receipts deliberately contain no resource, request, owner, domain or failure
# objects. Context/epoch values outside simple scalar/tuple metadata are named
# by type rather than retained through an arbitrary user object.
_transport_metadata(value::Union{Nothing,Symbol,Number,AbstractString,Bool})=value
_transport_metadata(value::Tuple)=map(_transport_metadata,value)
_transport_metadata(value::NamedTuple)=map(_transport_metadata,value)
_transport_metadata(value)=string(typeof(value))
function _transport_failure_summary(error)
    error===nothing && return nothing
    message=try
        sprint(showerror,error)
    catch
        "exception display failed"
    end
    return (exception_type=string(typeof(error)),message=message)
end

"""Read-only facts; this snapshot is metadata, not a numerical field-ready publication."""
function transport_snapshot(handle::TransportHandle)
    stream=handle.device_stream isa Symbol || handle.device_stream===nothing ?
        handle.device_stream : handle.device_stream isa NamedTuple{(:backend,:identity)} ?
        _transport_metadata(handle.device_stream) :
        (type=string(typeof(handle.device_stream)),identity=objectid(handle.device_stream))
    affinity=handle.owner.execution_affinity
    execution=affinity===nothing ? nothing : (task_id=objectid(affinity.task),
        device=string(affinity.identity.device),context=_transport_metadata(affinity.identity.context),
        default_stream=_transport_metadata(affinity.identity.stream))
    return (owner_id=objectid(handle.owner),epoch=_transport_metadata(handle.epoch),
        communicator_id=objectid(handle.communicator),mode=handle.mode,
        context=_transport_metadata(handle.context),request_count=handle.request_count,
        buffer_count=handle.buffer_count,device_required=handle.device_required,
        receive_required=handle.receive_required,posted=handle.posted,
        mpi_complete=handle.mpi_complete,device_enqueued=handle.device_enqueued,
        stream=stream,execution=execution,receive_ready=handle.receive_ready,readers_complete=handle.readers_complete,
        unknown=handle.unknown,failure=_transport_failure_summary(handle.failure),
        released=handle.released)
end
transport_snapshot(::Nothing)=nothing
transport_receipts(ledger::TransportLedger)=Tuple(ledger.receipts)

"""Drop only completed handle borrows. Never call free, wait, sync or MPI Finalize."""
function release_transport!(handle::TransportHandle)
    assert_execution_context!(handle.owner)
    handle.released && return nothing
    transport_releasable(handle) || throw(ArgumentError("transport completion is unconfirmed"))
    handle.released=true
    handle.raw_requests=nothing
    handle.requests=nothing
    handle.buffer_refs=nothing
    handle.reuse_resources=nothing
    filter!(item -> item!==handle,handle.ledger.active)
    isempty(handle.ledger.active) && filter!(item -> item!==handle.ledger,_quarantined_transport_ledgers)
    if handle.ledger.receipt_limit>0
        push!(handle.ledger.receipts,transport_snapshot(handle))
        length(handle.ledger.receipts)>handle.ledger.receipt_limit && popfirst!(handle.ledger.receipts)
    end
    return nothing
end
release_transport!(::Nothing)=nothing
function _retire_completed_transport!(handle::TransportHandle)
    transport_releasable(handle) && release_transport!(handle)
    return handle
end

"""Record successful original MPI completion, without claiming receive application."""
function mark_transport_mpi_complete!(handle::TransportHandle)
    _check_transport_marker_scope!(handle.owner,handle.epoch)
    handle.posted || throw(ArgumentError("transport batch has not been posted"))
    handle.mpi_complete=true
    return _retire_completed_transport!(handle)
end
mark_transport_mpi_complete!(::Nothing)=nothing

"""Retire a completed MPI batch whose deferred receive/apply was skipped on an agreed failure."""
function discard_transport_receive!(handle::TransportHandle)
    _check_transport_marker_scope!(handle.owner,handle.epoch)
    handle.released && return handle
    (handle.unknown || handle.failure!==nothing) && throw(ArgumentError(
        "failed or unknown transport batch cannot discard receive"))
    (handle.posted && handle.mpi_complete) || throw(ArgumentError(
        "transport MPI completion is unconfirmed"))
    handle.device_enqueued && throw(ArgumentError(
        "enqueued transport receive cannot be discarded"))
    handle.receive_ready=true
    handle.readers_complete=true
    return _retire_completed_transport!(handle)
end
discard_transport_receive!(::Nothing)=nothing

"""Record original receive/apply work enqueued to `stream`, or synchronous CPU application."""
function mark_transport_device_enqueued!(handle::TransportHandle;stream=:default)
    _check_transport_marker_scope!(handle.owner,handle.epoch)
    resolved=_execution_transport_stream(handle.owner,stream)
    handle.posted && handle.mpi_complete || throw(ArgumentError("transport MPI completion is unconfirmed"))
    handle.released && return handle
    if handle.device_enqueued && !_transport_stream_matches(handle.device_stream,resolved)
        throw(ArgumentError("transport consumer stream changed"))
    end
    handle.device_enqueued=true
    handle.device_stream=resolved
    if _transport_cpu(handle)
        handle.receive_ready=true
        handle.readers_complete=true
    end
    return _retire_completed_transport!(handle)
end
mark_transport_device_enqueued!(::Nothing;kwargs...)=nothing
mark_transport_default_stream!(handle)=mark_transport_device_enqueued!(handle;stream=:default)

"""
Record a synchronization that the caller already executed. A stream marker only
completes matching enqueued readers. `:all` requires an actual device-wide proof;
the existing `gpu_sync()` callers must use their actual/default stream instead.
An explicit CPU handle marker may record its synchronous post-MPI application.
An existing synchronization may complete older epochs of the same active owner;
it cannot supply proof for a different active owner. No-scope cleanup is allowed.
"""
function mark_transport_synchronized!(handle::TransportHandle;stream=:default)
    _check_transport_marker_scope!(handle.owner,handle.epoch;require_epoch=false)
    resolved=_execution_transport_stream(handle.owner,stream)
    handle.released && return handle
    handle.posted && handle.mpi_complete || return handle
    if !handle.device_enqueued && _transport_cpu(handle)
        handle.device_enqueued=true
        handle.device_stream=stream===:all ? :default : resolved
    end
    if handle.device_enqueued && (stream===:all || _transport_stream_matches(handle.device_stream,resolved))
        handle.receive_ready=true
        handle.readers_complete=true
    end
    return _retire_completed_transport!(handle)
end
mark_transport_synchronized!(::Nothing;kwargs...)=nothing
function mark_transport_synchronized!(ledger::TransportLedger;stream=:default)
    _check_transport_marker_scope!(ledger.owner,nothing;require_epoch=false)
    for handle in copy(ledger.active)
        # Ledger markers cannot infer that an unrecorded receive apply happened.
        handle.device_enqueued || continue
        mark_transport_synchronized!(handle;stream)
    end
    return nothing
end
function mark_transport_synchronized!(;stream=:default)
    scope=current_transport_scope()
    scope===nothing || mark_transport_synchronized!(scope.ledger;stream)
    return nothing
end

"""Retain unresolved borrows and the first local cause; existing failure owners clean up."""
function mark_transport_failed!(handle::TransportHandle,error;unknown::Bool=true)
    if handle.failure===nothing
        handle.failure=error
        if !handle.released
            requests=handle.requests===nothing ? handle.raw_requests : handle.requests
            handle.requests=_transport_failure_request_snapshot(requests)
            handle.request_count=_transport_request_count(handle.requests)
        end
    end
    handle.released || (handle.unknown |= unknown)
    handle.ledger.last_failure=_transport_failure_summary(handle.failure)
    quarantine_transport!(handle.ledger)
    return handle
end
mark_transport_failed!(::Nothing,error;kwargs...)=nothing

struct TransportCompletionUnconfirmed <: Exception
    summaries::Tuple
end
function Base.showerror(io::IO,error::TransportCompletionUnconfirmed)
    print(io,"transport consumer ordering is unconfirmed for ",length(error.summaries)," batch(es)")
end

"""Check outstanding batches for one epoch, including earlier asynchronous posts."""
function assert_transport_consumer_order!(ledger::TransportLedger;epoch,stream=:default)
    assert_execution_context!(ledger.owner)
    incomplete=Any[]
    for handle in ledger.active
        isequal(handle.epoch,epoch) || continue
        transport_consumer_ready(handle;stream) || push!(incomplete,transport_snapshot(handle))
    end
    isempty(incomplete) || throw(TransportCompletionUnconfirmed(Tuple(incomplete)))
    return nothing
end

function _run_transport_scope!(operation,scope::TransportScope,start_index::Int;require_ready::Bool=true)
    try
        result=applicable(operation) ? operation() : _runtime_invoke(operation)
        if require_ready
            incomplete=Any[]
            for index in (start_index+1):length(scope.handles)
                handle=scope.handles[index]
                transport_consumer_ready(handle;stream=scope.consumer_stream) || push!(incomplete,transport_snapshot(handle))
            end
            isempty(incomplete) || throw(TransportCompletionUnconfirmed(Tuple(incomplete)))
        end
        return result
    catch error
        scope.failure===nothing && (scope.failure=error)
        scope.ledger.last_failure=_transport_failure_summary(error)
        for handle in scope.ledger.active
            isequal(handle.epoch,scope.epoch) || continue
            mark_transport_failed!(handle,error;unknown=true)
        end
        rethrow()
    end
end

"""
    with_transport_scope!(operation, owner_or_ledger; epoch, consumer_stream=:default, require_ready=true)

Collect this callback's batches and verify their ordering on successful return.
Nested equal owner/epoch/consumer-stream scopes reuse the parent; other scopes
are isolated children. Exceptions preserve identity and restore the prior TLS.
An asynchronous callback may set `require_ready=false` to return Pending after
posting; its eventual Done path must explicitly assert consumer order for the
same epoch, including earlier active batches. A failure retains all outstanding
batches for that epoch, including posts from an earlier callback.
No scope performs wait, synchronization, cancellation, release or MPI agreement.
"""
function with_transport_scope!(operation,ledger::TransportLedger;epoch,consumer_stream=:default,
                               require_ready::Bool=true)
    ledger.owner.closed && throw(ArgumentError("execution domain owner is closed"))
    assert_transport_owner_reusable!(ledger;context=epoch)
    previous=current_transport_scope()
    if previous!==nothing && previous.ledger===ledger && isequal(previous.epoch,epoch) &&
       previous.consumer_stream===consumer_stream
        return _run_transport_scope!(operation,previous,length(previous.handles);require_ready)
    end
    scope=TransportScope(ledger,epoch,consumer_stream,Any[],nothing)
    task_local_storage(_TRANSPORT_SCOPE_TLS_KEY,scope)
    try
        return _run_transport_scope!(operation,scope,0;require_ready)
    finally
        if previous===nothing
            delete!(task_local_storage(),_TRANSPORT_SCOPE_TLS_KEY)
        else
            task_local_storage(_TRANSPORT_SCOPE_TLS_KEY,previous)
        end
    end
end
function with_transport_scope!(operation,owner::ExecutionDomainOwner;epoch,consumer_stream=:default,
                               require_ready::Bool=true)
    assert_execution_context!(owner)
    return with_transport_scope!(operation,transport_ledger(owner);epoch,consumer_stream,require_ready)
end
