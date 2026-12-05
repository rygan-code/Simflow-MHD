if !isdefined(@__MODULE__, :Simflow)
    import Simflow
end

struct RMHDHaloLaneBuffers{T}
    sends::Vector{Simflow.RMHDHaloBatch}
    receives::Vector{Simflow.RMHDHaloBatch}
    local_copies::Vector{Simflow.RMHDHaloBatch}
    send_buffers::Vector{Vector{T}}
    receive_buffers::Vector{Vector{T}}
end

struct RMHDHaloExchange{T,P,M}
    plan::P
    owner::Simflow.ExecutionDomainOwner
    mpi::M
    tag_base::Int
    lanes::NTuple{3,RMHDHaloLaneBuffers{T}}
end

"""Bind CPU halo buffers to a borrowed Cartesian communicator and live case owner."""
function RMHDHaloExchange(plan::Simflow.RMHDHaloPlan,owner::Simflow.ExecutionDomainOwner,
    mpi,::Type{T};tag_base::Int=0) where {T<:AbstractFloat}
    domain=Simflow.execution_domain(owner)
    Simflow.execution_device(domain).backend===:cpu || throw(ArgumentError("RMHD halo application currently requires CPU arrays"))
    Simflow.execution_communicator(domain)===plan.communicator || throw(ArgumentError("RMHD halo communicator mismatch"))
    mpi.Comm_rank(plan.communicator)==plan.rank && mpi.Comm_size(plan.communicator)==Simflow._rmhd_partition_size(plan.partition) ||
        throw(ArgumentError("RMHD halo communicator rank or size disagrees with partition"))
    plan.ghost==NG && plan.tangential_halo==STRUCTURED_FLUX_TANGENTIAL_HALO && NG>=2 ||
        throw(ArgumentError("RMHD partition stencils require the runtime halo offsets and at least two ghosts"))
    0<=tag_base<=32764 || throw(ArgumentError("invalid RMHD halo tag base"))
    lanes=map(Simflow._RMHD_HALO_LANES) do lane
        sends=filter(b -> b.lane===lane,plan.sends)
        receives=filter(b -> b.lane===lane,plan.receives)
        local_copies=filter(b -> b.lane===lane,plan.local_copies)
        RMHDHaloLaneBuffers(sends,receives,local_copies,[Vector{T}(undef,b.scalar_count) for b in sends],
            [Vector{T}(undef,b.scalar_count) for b in receives])
    end
    return RMHDHaloExchange(plan,owner,mpi,tag_base,lanes)
end

@inline _rmhd_payload_get(array::Array{T,3},index,component) where {T} = array[index]
@inline _rmhd_payload_get(array::Array{T,4},index,component) where {T} = array[index,component]
@inline _rmhd_payload_set!(array::Array{T,3},value,index,component) where {T} = (array[index]=value)
@inline _rmhd_payload_set!(array::Array{T,4},value,index,component) where {T} = (array[index,component]=value)

function _exchange_rmhd_lane!(exchange,lane_id,fields;failure_domain=nothing,step=nothing,stage=nothing,
    validate_boundary::Bool=true)
    lane=Simflow._RMHD_HALO_LANES[lane_id]
    buffers=exchange.lanes[lane_id]
    mpi,comm=exchange.mpi,exchange.plan.communicator
    tag=exchange.tag_base+lane_id
    requests=mpi.Request[]
    send_buffers,receive_buffers=buffers.send_buffers,buffers.receive_buffers
    local_phase(f,suffix) = failure_domain===nothing ? f() : Simflow._mpi_local_agreement!(f,failure_domain;
        context=(operation=Symbol(:rmhd_,lane,suffix),step,stage),validate_boundary)
    local_phase(:_pack) do
        Simflow.assert_transport_reusable!((send_buffers,receive_buffers);access=:host,context=(family=:rmhd_halo,lane))
        for (batch,buffer) in zip(buffers.sends,send_buffers)
            offset=0
            for p in batch.points,c in 1:Simflow.RMHD_HALO_FIELDS[p.field].components
                offset+=1
                buffer[offset]=_rmhd_payload_get(fields[p.field],p.source,c)
            end
        end
    end
    context=(operation=Symbol(:rmhd_,lane,:_transfer),step,stage)
    handle=nothing
    try
        handle=Simflow.begin_rmhd_halo_transport!(exchange.plan,lane;requests,send_buffers,receive_buffers)
        for (batch,buffer) in zip(buffers.receives,receive_buffers)
            push!(requests,mpi.Irecv!(buffer,comm;source=batch.peer,tag))
        end
        for (batch,buffer) in zip(buffers.sends,send_buffers)
            push!(requests,mpi.Isend(buffer,comm;dest=batch.peer,tag))
        end
        Simflow.mark_transport_posted!(handle)
    catch error
        if failure_domain!==nothing
            Simflow._complete_mpi_overlap!(() -> nothing,requests,comm;context,
                adapter=failure_domain.adapter,domain=failure_domain,post_complete=false,
                post_error=error,post_backtrace=catch_backtrace(),buffer_refs=(send_buffers,receive_buffers),transport=handle)
        end
        rethrow()
    end
    if failure_domain===nothing
        isempty(requests) || mpi.Waitall(requests)
        Simflow.mark_transport_mpi_complete!(handle)
    else
        Simflow._complete_mpi_overlap!(() -> nothing,requests,comm;context,
            adapter=failure_domain.adapter,domain=failure_domain,buffer_refs=(send_buffers,receive_buffers),transport=handle)
    end
    local_phase(:_apply) do
        for (batch,buffer) in zip(buffers.receives,receive_buffers)
            offset=0
            for p in batch.points,c in 1:Simflow.RMHD_HALO_FIELDS[p.field].components
                offset+=1
                _rmhd_payload_set!(fields[p.field],buffer[offset],p.destination,c)
            end
        end
        for batch in buffers.local_copies,p in batch.points,c in 1:Simflow.RMHD_HALO_FIELDS[p.field].components
            array=fields[p.field]
            _rmhd_payload_set!(array,_rmhd_payload_get(array,p.source,c),p.destination,c)
        end
        Simflow.mark_transport_device_enqueued!(handle)
    end
    return nothing
end

"""Apply current U/Phi halo data before strict owned and ghost primitive recovery."""
function recover_rmhd_partition_stage!(exchange::RMHDHaloExchange{T},state::RMHDStructuredStageState{T},
    geometry,model,stage;epoch,rtol::T=T(32)*eps(T),max_iterations::Int=160) where {T}
    geometry.dimensions==map(length,exchange.plan.owned) ||
        throw(DimensionMismatch("RMHD authority layout disagrees with the rank plan"))
    _rmhd_validate_stage_storage(state,geometry)
    return Simflow.with_transport_scope!(exchange.owner;epoch) do
        _exchange_rmhd_lane!(exchange,1,(state.U,state.faces...))
        recovery_cells=CartesianIndices(map(n -> (1-NG):(n+NG),geometry.dimensions))
        _rmhd_recover_stage!(state,model,geometry,stage;rtol,max_iterations,recovery_cells)
    end
end

"""Publish canonical stage flux and EMF replicas before divergence and Stokes consumption."""
function synchronize_rmhd_partition_transport!(exchange::RMHDHaloExchange{T},
    transport::RMHDStageTransport{T},geometry;epoch) where {T}
    cells=map(length,exchange.plan.owned)
    cells==geometry.dimensions &&
        all(a -> size(transport.fluxes[a])==(_rmhd_stage_flux_dimensions(cells,a)...,9),1:3) &&
        all(e -> size(e)==cells .+ 1,transport.edges) || throw(DimensionMismatch("RMHD transport layout disagrees with the rank plan"))
    fields=(nothing,nothing,nothing,nothing,transport.fluxes...,transport.edges...)
    return Simflow.with_transport_scope!(exchange.owner;epoch) do
        _exchange_rmhd_lane!(exchange,2,fields)
        _exchange_rmhd_lane!(exchange,3,fields)
        _rmhd_validate_stage_transport(transport,geometry)
    end
end
