struct RMHDDeviceHaloBatch{R,B,H}
    peer::Int
    routes::R
    device::B
    host::H
end
const RMHDCUDAHaloBatch = RMHDDeviceHaloBatch
const RMHDROCmHaloBatch = RMHDDeviceHaloBatch

struct RMHDDeviceHaloExchange{P,L,E,LL,CS,DE}
    plan::P
    lease::LL
    owner::Simflow.ExecutionDomainOwner
    lanes::L
    event::E
    gpu_aware::Bool
    tag_base::Int
    comm_stream::CS
    dma_event::DE
end
RMHDDeviceHaloExchange(plan,lease,owner,lanes,event,gpu_aware,tag_base) =
    RMHDDeviceHaloExchange(plan,lease,owner,lanes,event,gpu_aware,tag_base,nothing,nothing)
const RMHDCUDAHaloExchange = RMHDDeviceHaloExchange
const RMHDROCmHaloExchange = RMHDDeviceHaloExchange

function _rmhd_device_halo_routes(batch,fields,first_field,operation)
    routes=Vector{Tuple{Int32,Int64,Int64}}(undef,batch.scalar_count)
    offset=0
    for point in batch.points
        field=point.field-first_field+1
        array=fields[field]
        for component in 1:Simflow.RMHD_HALO_FIELDS[point.field].components
            # Send and receive plans each contain one local side. Only the
            # side selected by the kernel may be indexed on this rank.
            component_offset=(component-1)*prod(size(array)[1:3])
            xyz=size(array)[1:3]
            function linear(index)
                all(d -> 1<=index[d]<=xyz[d],1:3) || throw(BoundsError(array,index))
                return Int64(index[1]+xyz[1]*(index[2]-1+xyz[2]*(index[3]-1))+component_offset)
            end
            offset+=1
            routes[offset]=(Int32(field),operation===:apply ? Int64(0) : linear(point.source),
                operation===:pack ? Int64(0) : linear(point.destination))
        end
    end
    return routes
end

function _rmhd_device_halo_batch!(lease,batch,fields,first_field,gpu_aware,operation,::Type{T}) where {T}
    routes=_rmhd_device_upload!(lease,_rmhd_device_halo_routes(batch,fields,first_field,operation))
    device=_rmhd_device_buffer!(lease,T,(batch.scalar_count,))
    gpu_aware && _rmhd_device_validate_mpi_buffer!(device)
    host = if gpu_aware
        nothing
    elseif isdefined(@__MODULE__, :gpu_pinned_alloc)
        gpu_pinned_alloc(T, batch.scalar_count)
    else
        Vector{T}(undef, batch.scalar_count)
    end
    return RMHDDeviceHaloBatch(batch.peer,routes,device,host)
end

function _rmhd_device_validate_mpi_buffer!(device)
    buffer=MPI.Buffer(device)
    converted=Base.cconvert(MPI.API.MPIPtr,buffer.data)
    GC.@preserve device buffer converted begin
        actual=Base.unsafe_convert(MPI.API.MPIPtr,converted)
        expected=reinterpret(MPI.API.MPIPtr,Base.unsafe_convert(Ptr{eltype(device)},device))
        isequal(actual,expected) || throw(ArgumentError("$_RMHD_DEV_LABEL MPI buffer conversion changed the device pointer"))
    end
    return nothing
end
const _rmhd_rocm_validate_mpi_buffer! = _rmhd_device_validate_mpi_buffer!

function allocate_rmhd_device_halo!(workspace,plan;gpu_aware=false,tag_base::Int=0)
    args=rmhd_device_kernel_parameters(workspace)
    owner=workspace.lease.owner
    domain=Simflow.execution_domain(owner)
    Simflow.execution_communicator(domain)===plan.communicator && MPI.Comm_rank(plan.communicator)==plan.rank &&
        MPI.Comm_size(plan.communicator)==Simflow._rmhd_partition_size(plan.partition) ||
        throw(ArgumentError("RMHD $_RMHD_DEV_LABEL halo communicator disagrees with the plan"))
    if gpu_aware
        Simflow.require_rmhd_native_device_transport!(_RMHD_DEV_MODE,MPI;environment=Base.ENV)
    end
    0<=tag_base<=32764 && plan.ghost==args.layout.ghost && plan.tangential_halo==args.layout.tangential_halo &&
        map(length,plan.owned)==Int.(args.layout.cells) || throw(ArgumentError("invalid RMHD $_RMHD_DEV_LABEL halo layout or tag"))
    lease=workspace.lease
    fields=((args.state.U,args.state.faces...),args.fluxes,args.edges)
    lanes=ntuple(3) do id
        lane=Simflow._RMHD_HALO_LANES[id]
        first_field=(1,5,8)[id]
        batches(items,operation)=[_rmhd_device_halo_batch!(lease,b,fields[id],first_field,gpu_aware,operation,eltype(args.state.U))
            for b in items if b.lane===lane]
        local_routes=map(filter(b -> b.lane===lane,plan.local_copies)) do batch
            _rmhd_device_upload!(lease,_rmhd_device_halo_routes(batch,fields[id],first_field,:copy))
        end
        return (sends=batches(plan.sends,:pack),receives=batches(plan.receives,:apply),copies=local_routes,
            shapes=map(size,fields[id]))
    end
    event=_rmhd_dev_event_create()
    push!(lease.events,event)
    comm_stream=(!gpu_aware && isdefined(@__MODULE__, :gpu_comm_stream)) ? gpu_comm_stream() : nothing
    dma_event=if comm_stream !== nothing
        ev=_rmhd_dev_event_create()
        push!(lease.events,ev)
        ev
    else
        nothing
    end
    return RMHDDeviceHaloExchange(plan,lease,owner,lanes,event,gpu_aware,tag_base,comm_stream,dma_event)
end
const allocate_rmhd_cuda_halo! = allocate_rmhd_device_halo!
const allocate_rmhd_rocm_halo! = allocate_rmhd_device_halo!

function free_rmhd_device_halo_host!(exchange::RMHDDeviceHaloExchange)
    exchange.gpu_aware && return nothing
    isdefined(@__MODULE__, :gpu_pinned_free!) || return nothing
    for lane in exchange.lanes
        for batch in lane.sends
            batch.host === nothing || gpu_pinned_free!(batch.host)
        end
        for batch in lane.receives
            batch.host === nothing || gpu_pinned_free!(batch.host)
        end
    end
    return nothing
end

@inline _rmhd_device_halo_get(fields::Tuple{A},field,index) where {A}=first(fields)[index]
@inline _rmhd_device_halo_get(fields,field,index)=field==1 ? first(fields)[index] :
    _rmhd_device_halo_get(Base.tail(fields),field-Int32(1),index)

@inline function _rmhd_device_halo_set!(fields::Tuple{A},field,index,value) where {A}
    first(fields)[index]=value
    return nothing
end
@inline function _rmhd_device_halo_set!(fields,field,index,value)
    if field==1
        first(fields)[index]=value
    else
        _rmhd_device_halo_set!(Base.tail(fields),field-Int32(1),index,value)
    end
    return nothing
end

function _rmhd_device_halo_kernel!(buffer,routes,fields,::Val{Op}) where {Op}
    i=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    i>length(routes) && return
    field,source,target=routes[i]
    if Op===:pack
        buffer[i]=_rmhd_device_halo_get(fields,field,source)
    else
        value=Op===:copy ? _rmhd_device_halo_get(fields,field,source) : buffer[i]
        _rmhd_device_halo_set!(fields,field,target,value)
    end
    return
end

function _rmhd_device_halo_launch!(buffer,routes,fields,operation)
    isempty(routes) && return nothing
    @gpu_launch threads=128 blocks=cld(length(routes),128) _rmhd_device_halo_kernel!(buffer,routes,fields,operation)
    return nothing
end

_rmhd_device_mpi_buffer(batch)=batch.host===nothing ? batch.device : batch.host

"""Apply the exact P7-D lane on its owning stream, through staged or device MPI buffers."""
function exchange_rmhd_device_lane!(exchange::RMHDDeviceHaloExchange,id::Int,fields,domain;step,stage,
    validate_boundary::Bool=true)
    1<=id<=3 || throw(ArgumentError("invalid RMHD $_RMHD_DEV_LABEL halo lane"))
    owner=exchange.lease.owner
    lane=exchange.lanes[id]
    name=Simflow._RMHD_HALO_LANES[id]
    comm=exchange.plan.communicator
    domain.communicator===comm || throw(ArgumentError("RMHD $_RMHD_DEV_LABEL halo failure-domain mismatch"))
    context(suffix)=(operation=_rmhd_dev_op(name,suffix),step,stage)
    phase(f,suffix)=Simflow._mpi_local_agreement!(f,domain;context=context(suffix),validate_boundary)
    check_preflight = () -> begin
        Simflow.assert_execution_context!(owner)
        arrtype=_rmhd_dev_array_base()
        dev=_rmhd_dev_device()
        exchange.lease.live && map(size,fields)==lane.shapes &&
            all(a -> a isa arrtype && _rmhd_dev_array_device(a)==dev,fields) ||
            throw(ArgumentError("RMHD $_RMHD_DEV_LABEL halo fields do not match the live lane"))
        Simflow.assert_transport_owner_reusable!(owner;context=context(:_preflight))
    end
    if validate_boundary
        phase(:_preflight) do
            check_preflight()
        end
    else
        Simflow._require_mpi_available(domain,context(:_preflight))
        check_preflight()
    end
    Simflow.with_transport_scope!(owner;epoch=(step,stage,name)) do
        requests=MPI.Request[]
        sends=map(_rmhd_device_mpi_buffer,lane.sends)
        receives=map(_rmhd_device_mpi_buffer,lane.receives)
        devices=(map(b -> b.device,lane.sends),map(b -> b.device,lane.receives))
        routes=(map(b -> b.routes,lane.sends),map(b -> b.routes,lane.receives),lane.copies)
        use_async_dma = !exchange.gpu_aware &&
            exchange.comm_stream !== nothing &&
            exchange.dma_event !== nothing &&
            isdefined(@__MODULE__, :gpu_copy_d2h_async!) &&
            isdefined(@__MODULE__, :gpu_copy_h2d_async!) &&
            isdefined(@__MODULE__, :gpu_event_record!) &&
            isdefined(@__MODULE__, :gpu_event_sync!) &&
            isdefined(@__MODULE__, :gpu_stream_wait_event!)
        refs=(fields,devices,routes,sends,receives,exchange.event,exchange.dma_event)
        phase(:_pack) do
            for batch in lane.sends
                _rmhd_device_halo_launch!(batch.device,batch.routes,fields,Val(:pack))
            end
            if use_async_dma && !isempty(lane.sends)
                gpu_event_record!(exchange.event, _rmhd_dev_stream())
                gpu_stream_wait_event!(exchange.comm_stream, exchange.event)
                for batch in lane.sends
                    gpu_copy_d2h_async!(batch.host, 1, batch.device, 1, length(batch.host);
                        stream=exchange.comm_stream)
                end
                gpu_event_record!(exchange.dma_event, exchange.comm_stream)
                gpu_event_sync!(exchange.dma_event)
            else
                _rmhd_dev_event_fence!(exchange.event)
                if !exchange.gpu_aware
                    for batch in lane.sends; copyto!(batch.host,batch.device); end
                end
            end
        end
        handle=Simflow.begin_transport!(comm;requests,buffer_refs=refs,
            mode=exchange.gpu_aware ? :gpu_aware : :host_staged,device_required=true,
            receive_required=!isempty(receives),context=context(:_transfer))
        Simflow.set_transport_reuse_resources!(handle;mpi_refs=(sends,receives),
            reader_refs=exchange.gpu_aware ? () : receives,ordered_refs=(fields,devices,routes))
        transfer=context(:_transfer)
        tag=exchange.tag_base+id
        try
            for (batch,buffer) in zip(lane.receives,receives)
                push!(requests,MPI.Irecv!(buffer,comm;source=batch.peer,tag))
            end
            for (batch,buffer) in zip(lane.sends,sends)
                push!(requests,MPI.Isend(buffer,comm;dest=batch.peer,tag))
            end
            Simflow.mark_transport_posted!(handle)
        catch error
            Simflow._complete_mpi_overlap!(() -> nothing,requests,comm;context=transfer,
                adapter=domain.adapter,domain,post_complete=false,post_error=error,
                post_backtrace=catch_backtrace(),buffer_refs=refs,transport=handle)
            rethrow()
        end
        Simflow._complete_mpi_overlap!(() -> nothing,requests,comm;context=transfer,
            adapter=domain.adapter,domain,buffer_refs=refs,transport=handle)
        phase(:_apply) do
            Simflow.assert_execution_context!(owner)
            if use_async_dma && !isempty(lane.receives)
                for batch in lane.receives
                    gpu_copy_h2d_async!(batch.device, 1, batch.host, 1, length(batch.host);
                        stream=exchange.comm_stream)
                end
                gpu_event_record!(exchange.dma_event, exchange.comm_stream)
                gpu_stream_wait_event!(_rmhd_dev_stream(), exchange.dma_event)
                for batch in lane.receives
                    _rmhd_device_halo_launch!(batch.device,batch.routes,fields,Val(:apply))
                end
            else
                for batch in lane.receives
                    exchange.gpu_aware || copyto!(batch.device,batch.host)
                    _rmhd_device_halo_launch!(batch.device,batch.routes,fields,Val(:apply))
                end
            end
            for routes in lane.copies
                _rmhd_device_halo_launch!(nothing,routes,fields,Val(:copy))
            end
            Simflow.mark_transport_device_enqueued!(handle;stream=:default)
            _rmhd_dev_event_fence!(exchange.event)
            Simflow.mark_transport_synchronized!(handle;stream=:default)
        end
    end
    return nothing
end
const exchange_rmhd_cuda_lane! = exchange_rmhd_device_lane!
const exchange_rmhd_rocm_lane! = exchange_rmhd_device_lane!
