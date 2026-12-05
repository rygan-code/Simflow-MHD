# Block and run retain the sole authoritative bindings. A domain does not own
# MPI process state, allocate a stream or claim exclusive ownership of faces.
struct UnstructuredExecutionBinding{R} <: Simflow.AbstractExecutionDomainBinding
    run::R
end
function Simflow._execution_context_identity(binding::UnstructuredExecutionBinding)
    runtime=parentmodule(typeof(binding.run))
    return Simflow._runtime_call(runtime,:gpu_execution_context_identity)
end
Simflow._execution_stream(::UnstructuredExecutionBinding) = nothing # existing default/synchronous path
Simflow._execution_communicator_owner(::UnstructuredExecutionBinding) = nothing # only borrowed comm
function Simflow._execution_communicator(binding::UnstructuredExecutionBinding;role=:case,block=nothing)
    role===:case && block===nothing && return binding.run.comm
    throw(ArgumentError("unavailable unstructured communicator role=$role block=$block"))
end
Simflow._execution_owned_ranges(binding::UnstructuredExecutionBinding) =
    unstructured_entity_ranges(binding.run.block)
