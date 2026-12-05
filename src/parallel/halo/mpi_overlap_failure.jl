# Production policy for this MPI job: transport completion cannot be guessed.
# A matched-batch callback failure is coordinated; partial post/Waitall failure
# terminates the affected MPI job, without attempting another collective/free.
if !isdefined(@__MODULE__, :Simflow)
    import Simflow
end
for failure_binding in (:MPIFailureAdapter,:MPIFailureDomain,:_mpi_local_agreement!,
                        :_complete_mpi_overlap!,:_mark_mpi_unusable!)
    if !isdefined(@__MODULE__,failure_binding)
        @eval import .Simflow: $failure_binding
    end
end

function _halo_failure_domain(comm)
    Simflow.assert_transport_communicator_reusable!(comm;context=:halo_failure_domain)
    return MPIFailureDomain(comm;adapter=MPIFailureAdapter(MPI),
        terminate_handler=(domain,envelope) -> begin
            # With one rank there are no peers to release; return to throw the
            # original exception. A multi-rank transport fault terminates this job.
            domain.size==1 && return nothing
            try
                println(stderr,"MPI_TRANSPORT_FAILURE rank=$(domain.rank) operation=$(envelope.operation): ",
                    sprint(showerror,envelope.error))
                flush(stderr)
            catch
            end
            Simflow._mpi_call(MPI,:Abort,domain.communicator,99)
        end)
end

function _post_halo_batch!(post,requests,domain,context,buffers;transport=nothing)
    # Reject before the first post. Completion helpers check again, but that is
    # too late to prevent a new batch on a previously failed communicator.
    Simflow._require_mpi_available(domain,context)
    Simflow.assert_transport_communicator_reusable!(domain.communicator;context)
    try
        post()
        Simflow.mark_transport_posted!(transport)
    catch error
        Simflow.mark_transport_failed!(transport,error;unknown=true)
        # Some requests may be matched and others absent; waiting is unsafe.
        _complete_mpi_overlap!(() -> nothing,requests,domain.communicator;
            adapter=domain.adapter,domain,context,post_complete=false,post_error=error,
            post_backtrace=catch_backtrace(),buffer_refs=buffers,transport)
        rethrow()
    end
    return nothing
end

function _complete_halo_batch!(compute,requests,domain,context,buffers;on_finished=nothing,transport=nothing)
    try
        _complete_mpi_overlap!(compute,requests,domain.communicator;
            adapter=domain.adapter,domain,context,buffer_refs=buffers,on_finished,transport)
        return nothing
    catch error
        # When Waitall failed the process-owner policy has already been invoked;
        # a returning/injected policy must not authorize another collective.
        domain.status===:unusable && rethrow()
        return error
    end
end

function _agree_halo_callback!(domain,local_error,context)
    return _mpi_local_agreement!(domain;context,validate_boundary=false) do
        local_error===nothing || throw(local_error)
        nothing
    end
end
