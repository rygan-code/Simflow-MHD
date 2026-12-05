"""
Gather read-only control/I/O metadata in communicator-rank order at `root`.

Keep MPI.jl's native object gather when available. Older supported MPI.jl
versions provide object bcast: all ranks broadcast once in the same rank order,
and only root retains the collected values. This fallback costs additional
metadata communication; it is not a numerical halo or device-buffer transport.
The communicator is borrowed, inputs are not mutated, and errors propagate
without retrying through another collective protocol.
"""
function _mpi_gather_objects(mpi,value,comm;root::Integer=0)
    isdefined(mpi,:gather) && return mpi.gather(value,comm;root)
    count=mpi.Comm_size(comm);rank=mpi.Comm_rank(comm)
    !(root isa Bool) && 0<=root<count && 0<=rank<count ||
        throw(ArgumentError("invalid object gather root or communicator rank"))
    count==1 && return Any[value]
    result=rank==root ? Any[] : nothing
    for source in 0:count-1
        received=mpi.bcast(rank==source ? value : nothing,source,comm)
        rank==root && push!(result,received)
    end
    return result
end
