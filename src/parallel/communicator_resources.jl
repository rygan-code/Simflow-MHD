# Communicators are process resources with case-local ownership. Free is only
# legal after all members have completed their consumers; a local catch is not
# that fact. MPI modules and operations are supplied, never initialized here.
mutable struct OwnedCommunicator
    name::Symbol
    handle::Any
    parent::Any
    size::Int
    cleanup_attempted::Bool
    released::Bool
end
mutable struct CommunicatorResources
    entries::Vector{OwnedCommunicator}
    completion::Symbol
    closed::Bool
    cleanup_failures::Vector{CleanupFailure}
end
CommunicatorResources() = CommunicatorResources(OwnedCommunicator[], :unconfirmed, false, CleanupFailure[])

# MPI.jl's GC finalizer would otherwise free a still-live collective resource.
# Unknown/failing resources remain reachable until the process owner terminates.
const _retained_communicator_resources = CommunicatorResources[]

function _reserve_owned_communicator!(owner::CommunicatorResources, name::Symbol; parent=nothing)
    owner.closed && throw(ArgumentError("communicator owner is closed"))
    any(item -> item.name === name, owner.entries) && throw(ArgumentError("duplicate communicator $name"))
    # Reserve the owner slot before allocation; after return only a field store
    # is needed to keep the handle, including a later Comm_size failure.
    item = OwnedCommunicator(name, nothing, parent, 0, false, false)
    push!(owner.entries, item)
    return item
end

function _acquire_reserved_communicator!(acquire, owner::CommunicatorResources, mpi,
                                       item::OwnedCommunicator)
    try
        item.handle = acquire()
    catch
        filter!(entry -> entry !== item, owner.entries)
        rethrow()
    end
    comm = item.handle
    if comm == mpi.COMM_NULL || comm == mpi.COMM_WORLD || comm == mpi.COMM_SELF ||
       any(entry -> entry !== item && entry.handle === comm, owner.entries)
        filter!(entry -> entry !== item, owner.entries)
        comm == mpi.COMM_NULL && return comm
        throw(ArgumentError("communicator is borrowed or already owned"))
    end
    item.size = mpi.Comm_size(comm)
    return comm
end

function _acquire_owned_communicator!(acquire, owner::CommunicatorResources, mpi, name::Symbol; parent=nothing)
    item = _reserve_owned_communicator!(owner, name; parent)
    return _acquire_reserved_communicator!(acquire, owner, mpi, item)
end

function _own_communicator!(owner::CommunicatorResources, mpi, name::Symbol, comm; parent=nothing)
    owner.closed && throw(ArgumentError("communicator owner is closed"))
    any(item -> item.name === name, owner.entries) && throw(ArgumentError("duplicate communicator $name"))
    comm == mpi.COMM_NULL && return comm
    (comm == mpi.COMM_WORLD || comm == mpi.COMM_SELF) &&
        throw(ArgumentError("process communicator must be borrowed"))
    any(item -> item.handle === comm, owner.entries) && throw(ArgumentError("communicator already owned"))
    # Keep the handle before any MPI query that can fail. Unknown size is unsafe.
    item = OwnedCommunicator(name, comm, parent, 0, false, false)
    push!(owner.entries, item)
    item.size = mpi.Comm_size(comm)
    return comm
end

function _communicators_in_use!(owner::CommunicatorResources)
    owner.closed && throw(ArgumentError("communicator owner is closed"))
    owner.completion = :unconfirmed
    return nothing
end
function _communicators_completed!(owner::CommunicatorResources)
    owner.closed && throw(ArgumentError("communicator owner is closed"))
    owner.completion = :common_complete
    return nothing
end

function _communicator_has_pending(comm)
    transport_communicator_pending(comm) && return true
    return any(domain -> domain.communicator === comm &&
        (domain.status === :unusable || !isempty(domain.pending)), _quarantined_mpi_domains)
end

function _communicator_chain_has_pending(owner::CommunicatorResources, handle;
                                         pending=_communicator_has_pending)
    seen=Any[]
    while handle!==nothing
        # A malformed ownership cycle cannot authorize release.
        any(item -> item===handle,seen) && return true
        push!(seen,handle)
        pending(handle) && return true
        index=findfirst(item -> item.handle===handle,owner.entries)
        index===nothing && return false # borrowed ancestor has already been checked
        handle=owner.entries[index].parent
    end
    return false
end

function _communicator_consumers_completed(owner::CommunicatorResources)
    return all(item -> (item.size == 1 || owner.completion === :common_complete) &&
        !_communicator_chain_has_pending(owner,item.handle), owner.entries)
end

function _close_communicators!(owner::CommunicatorResources, mpi;
                              pending=_communicator_has_pending)
    owner.closed && return nothing
    owner.closed = true
    try
        for item in Iterators.reverse(owner.entries)
            item.released && continue
            _attempt_cleanup!(owner.cleanup_failures, item.name) do
                child_pending = any(child -> child.parent === item.handle && !child.released, owner.entries)
                # Do not enter MPI (even a size query) when completion is unknown.
                can_release = (item.size == 1 || owner.completion === :common_complete) &&
                    !child_pending && !_communicator_chain_has_pending(owner,item.handle;pending) && !mpi.Finalized()
                can_release || return nothing
                item.cleanup_attempted = true
                mpi.free(item.handle)
                item.released = true
            end
        end
    finally
        if any(item -> !item.released, owner.entries) &&
           !any(item -> item === owner, _retained_communicator_resources)
            push!(_retained_communicator_resources, owner)
        end
    end
    _throw_cleanup_failures(owner.cleanup_failures)
    return nothing
end
