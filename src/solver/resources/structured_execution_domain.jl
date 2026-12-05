# Live resource borrow. Mesh/communication retain the sole mutable bindings;
# in particular the stream is still created at committed-state initialization.
struct StructuredExecutionBinding{M,C,W} <: Simflow.AbstractExecutionDomainBinding
    mesh::M
    communication::C
    case_communicator::W
    ghost_width::Int
end

Simflow._execution_stream(binding::StructuredExecutionBinding) = binding.communication.compute_stream
Simflow._execution_context_identity(::StructuredExecutionBinding) = gpu_execution_context_identity()
Simflow._execution_communicator_owner(binding::StructuredExecutionBinding) =
    binding.communication.communicator_resources
function Simflow._execution_communicator(binding::StructuredExecutionBinding;role=:case,block=nothing)
    role===:case && block===nothing && return binding.case_communicator
    role===:cart && block===nothing && return binding.communication.comm_cart
    if role===:block && block!==nothing
        comms=binding.communication.block_comms
        comms!==nothing && haskey(comms,block) && return comms[block]
    end
    throw(ArgumentError("unavailable structured communicator role=$role block=$block"))
end
function Simflow._execution_owned_ranges(binding::StructuredExecutionBinding)
    blocks=binding.mesh.blocks
    blocks===nothing && throw(ArgumentError("structured mesh has not been acquired"))
    ng=binding.ghost_width
    # Cell ranges are owned physical cells in the halo-bearing U/Q layout.
    # Face/edge entities include shared interfaces: no exclusive-rank claim.
    return Dict(bid => (cells=(ng+1:ng+b.Nx,ng+1:ng+b.Ny,ng+1:ng+b.Nz),
        local_cells=(1:b.Nx+2ng,1:b.Ny+2ng,1:b.Nz+2ng),ghost_width=ng,
        faces=:local_participating_shared,edges=:local_participating_shared)
        for (bid,b) in blocks)
end

function initialize_structured_execution_domain!(run)
    run.execution_owner===nothing && (run.execution_owner=Simflow.ExecutionDomainOwner())
    device=Simflow.ExecutionDevice(USE_CUDA ? :cuda : USE_ROCM ? :rocm : :cpu,gpu_device_id())
    binding=StructuredExecutionBinding(run.mesh,run.communication,MPI.COMM_WORLD,NG)
    domain=Simflow._bind_execution_domain!(run.execution_owner,device,binding)
    Simflow.assert_execution_context!(run.execution_owner)
    return domain
end

# Standalone resource/operation fixtures may intentionally omit a domain. The
# configured/whole-run initializer above always binds before any consumer.
_structured_case_communicator(run) = run.execution_owner===nothing ? MPI.COMM_WORLD :
    Simflow.execution_communicator(Simflow.execution_domain(run))
_structured_compute_stream(communication) = communication.execution_owner===nothing ?
    communication.compute_stream : Simflow.execution_stream(Simflow.execution_domain(communication.execution_owner))
