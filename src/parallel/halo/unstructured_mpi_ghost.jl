# ═════════════════════════════════════════════════════════════
# Partition connectivity builder
# ═════════════════════════════════════════════════════════════
# For single-block single-rank: no-op (empty lists)
# For multi-rank: needs to identify cells on partition boundaries
# and their corresponding ghost cells on the neighbor rank.
#
# This is called during mesh loading. For gen_cartesian_unstruct
# with a single rank, the lists are empty.

"""
    setup_mpi_buffers!(block, comm_cart)

Allocate MPI send/recv buffers based on mpi_send_list / mpi_recv_list.
Called once after mesh loading. If lists are empty (single-rank), this is a no-op.
"""
function setup_mpi_buffers!(block::UnstructBlock, gpu_aware::Bool)
    ns = length(block.mpi_send_list)
    nr = length(block.mpi_recv_list)
    if ns == 0 && nr == 0
        return  # single-rank, no exchange needed
    end

    Simflow.assert_transport_reusable!(_unstruct_halo_buffers(block);access=:host,
        context=(operation=:setup_unstructured_mpi_buffers,))

    # Allocate for the largest payload: all three primitive gradients.
    buffer_width = Nprim * 3
    block.sbuf_h = zeros(FT, ns * buffer_width)
    block.rbuf_h = zeros(FT, nr * buffer_width)
    block.sbuf_d = gpu_zeros(FT, ns * buffer_width)
    block.rbuf_d = gpu_zeros(FT, nr * buffer_width)
    return
end

function unstruct_pack_gradient_kernel!(sbuf, grad, send_list, nsend::Int)
    idx = (blockIdx().x - Int32(1))*blockDim().x + threadIdx().x
    idx > nsend && return
    @inbounds cell = send_list[idx]
    @inbounds for direction in 1:3, variable in 1:Nprim
        offset = ((variable - 1)*3 + (direction - 1))*nsend + Int(idx)
        sbuf[offset] = grad[cell,variable,direction]
    end
    return
end

function unstruct_pack_gradient_kernel!(sbuf, grad, send_list,
                                        buf_offset::Int, list_offset::Int, nseg::Int)
    idx = (blockIdx().x - Int32(1))*blockDim().x + threadIdx().x
    idx > nseg && return
    @inbounds cell = send_list[list_offset + idx]
    @inbounds for direction in 1:3, variable in 1:Nprim
        offset = buf_offset + ((variable - 1)*3 + (direction - 1))*nseg + Int(idx)
        sbuf[offset] = grad[cell,variable,direction]
    end
    return
end

function unstruct_unpack_gradient_kernel!(grad, rbuf, recv_list, nrecv::Int)
    idx = (blockIdx().x - Int32(1))*blockDim().x + threadIdx().x
    idx > nrecv && return
    @inbounds cell = recv_list[idx]
    @inbounds for direction in 1:3, variable in 1:Nprim
        offset = ((variable - 1)*3 + (direction - 1))*nrecv + Int(idx)
        grad[cell,variable,direction] = rbuf[offset]
    end
    return
end

function unstruct_unpack_gradient_kernel!(grad, rbuf, recv_list,
                                          buf_offset::Int, list_offset::Int, nseg::Int)
    idx = (blockIdx().x - Int32(1))*blockDim().x + threadIdx().x
    idx > nseg && return
    @inbounds cell = recv_list[list_offset + idx]
    @inbounds for direction in 1:3, variable in 1:Nprim
        offset = buf_offset + ((variable - 1)*3 + (direction - 1))*nseg + Int(idx)
        grad[cell,variable,direction] = rbuf[offset]
    end
    return
end

function exchange_unstruct_gradient(block::UnstructBlock, comm_cart;
                                    gpu_aware::Bool=false)
    ns = length(block.mpi_send_list)
    nr = length(block.mpi_recv_list)
    (ns == 0 && nr == 0) && return

    Simflow.assert_transport_communicator_reusable!(comm_cart;
        context=(operation=:exchange_unstruct_gradient,))
    Simflow.assert_transport_reusable!((block.sbuf_d,block.grad);access=:ordered,stream=:default,
        context=(operation=:exchange_unstruct_gradient,))

    requests = MPI.Request[]
    refs=(_unstruct_halo_buffers(block),block.grad)
    _unstructured_raw_transport!(comm_cart,requests,refs,
            (operation=:exchange_unstruct_gradient,)) do
    width = Nprim*3
    nthreads = 256
    if ns > 0
        if length(block.mpi_neighbors) <= 1
            @gpu_launch threads=nthreads blocks=cld(ns,nthreads) unstruct_pack_gradient_kernel!(
                block.sbuf_d, block.grad, block.mpi_send_list_d, ns,
            )
        else
            for neighbor_index in eachindex(block.mpi_neighbors)
                s0 = block.mpi_send_offsets[neighbor_index]
                nseg = block.mpi_send_offsets[neighbor_index + 1] - s0
                nseg > 0 || continue
                @gpu_launch threads=nthreads blocks=cld(nseg,nthreads) unstruct_pack_gradient_kernel!(
                    block.sbuf_d, block.grad, block.mpi_send_list_d,
                    (s0 - 1)*width, s0 - 1, nseg,
                )
            end
        end
    end
    gpu_sync()
    Simflow.mark_transport_synchronized!(;stream=:default)
    Simflow.assert_transport_reusable!(_unstruct_halo_buffers(block);access=:host,
        context=(operation=:exchange_unstruct_gradient,))
    if !gpu_aware && ns > 0
        copyto!(block.sbuf_h, block.sbuf_d)
    end

    send_buffer = gpu_aware ? block.sbuf_d : block.sbuf_h
    recv_buffer = gpu_aware ? block.rbuf_d : block.rbuf_h
    transport=Simflow.begin_transport!(comm_cart;requests,buffer_refs=refs,
        mode=gpu_aware ? :gpu_aware : :host_staging,device_required=true,
        context=(operation=:exchange_unstruct_gradient,))
    Simflow.set_transport_reuse_resources!(transport;
        mpi_refs=(send_buffer,recv_buffer),reader_refs=gpu_aware ? () : (block.rbuf_h,),
        ordered_refs=(block.sbuf_d,block.rbuf_d,block.grad))
    for neighbor_index in eachindex(block.mpi_neighbors)
        neighbor = block.mpi_neighbors[neighbor_index]
        send_first = (block.mpi_send_offsets[neighbor_index] - 1)*width + 1
        send_last = (block.mpi_send_offsets[neighbor_index + 1] - 1)*width
        recv_first = (block.mpi_recv_offsets[neighbor_index] - 1)*width + 1
        recv_last = (block.mpi_recv_offsets[neighbor_index + 1] - 1)*width
        push!(requests, MPI.Irecv!(view(recv_buffer,recv_first:recv_last), comm_cart;
            source=neighbor, tag=9902))
        push!(requests, MPI.Isend(view(send_buffer,send_first:send_last), comm_cart;
            dest=neighbor, tag=9902))
    end
    Simflow.mark_transport_posted!(transport)
    isempty(requests) || MPI.Waitall(requests)
    Simflow.mark_transport_mpi_complete!(transport)

    if nr > 0
        if !gpu_aware
            copyto!(block.rbuf_d, block.rbuf_h)
        end
        if length(block.mpi_neighbors) <= 1
            @gpu_launch threads=nthreads blocks=cld(nr,nthreads) unstruct_unpack_gradient_kernel!(
                block.grad, block.rbuf_d, block.mpi_recv_list_d, nr,
            )
        else
            for neighbor_index in eachindex(block.mpi_neighbors)
                r0 = block.mpi_recv_offsets[neighbor_index]
                nseg = block.mpi_recv_offsets[neighbor_index + 1] - r0
                nseg > 0 || continue
                @gpu_launch threads=nthreads blocks=cld(nseg,nthreads) unstruct_unpack_gradient_kernel!(
                    block.grad, block.rbuf_d, block.mpi_recv_list_d,
                    (r0 - 1)*width, r0 - 1, nseg,
                )
            end
        end
    end
    Simflow.mark_transport_device_enqueued!(transport;stream=:default)
    end
    return
end

function unstruct_pack_limiter_kernel!(sbuf,limiter,send_list,nsend::Int)
    index=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    index>nsend && return
    @inbounds cell=send_list[index]
    @inbounds for variable in 1:Nprim
        sbuf[Int(index)+(variable-1)*nsend]=limiter[cell,variable]
    end
    return
end

function unstruct_pack_limiter_kernel!(sbuf,limiter,send_list,
                                      buf_offset::Int,list_offset::Int,nseg::Int)
    index=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    index>nseg && return
    @inbounds cell=send_list[list_offset+index]
    @inbounds for variable in 1:Nprim
        sbuf[buf_offset+(variable-1)*nseg+Int(index)]=limiter[cell,variable]
    end
    return
end

function unstruct_unpack_limiter_kernel!(limiter,rbuf,recv_list,nrecv::Int)
    index=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    index>nrecv && return
    @inbounds cell=recv_list[index]
    @inbounds for variable in 1:Nprim
        limiter[cell,variable]=rbuf[Int(index)+(variable-1)*nrecv]
    end
    return
end

function unstruct_unpack_limiter_kernel!(limiter,rbuf,recv_list,
                                        buf_offset::Int,list_offset::Int,nseg::Int)
    index=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    index>nseg && return
    @inbounds cell=recv_list[list_offset+index]
    @inbounds for variable in 1:Nprim
        limiter[cell,variable]=rbuf[buf_offset+(variable-1)*nseg+Int(index)]
    end
    return
end

function exchange_unstruct_limiter(block::UnstructBlock,comm_cart;
                                   gpu_aware::Bool=false)
    nsend=length(block.mpi_send_list)
    nrecv=length(block.mpi_recv_list)
    (nsend==0 && nrecv==0) && return
    Simflow.assert_transport_communicator_reusable!(comm_cart;
        context=(operation=:exchange_unstruct_limiter,))
    Simflow.assert_transport_reusable!((block.sbuf_d,block.reconstruction_limiter);
        access=:ordered,stream=:default,
        context=(operation=:exchange_unstruct_limiter,))
    requests=MPI.Request[]
    refs=(_unstruct_halo_buffers(block),block.reconstruction_limiter)
    _unstructured_raw_transport!(comm_cart,requests,refs,
            (operation=:exchange_unstruct_limiter,)) do
    threads=256
    if nsend>0
        if length(block.mpi_neighbors)<=1
            @gpu_launch threads=threads blocks=cld(nsend,threads) unstruct_pack_limiter_kernel!(
                block.sbuf_d,block.reconstruction_limiter,block.mpi_send_list_d,nsend)
        else
            for neighbor_index in eachindex(block.mpi_neighbors)
                s0=block.mpi_send_offsets[neighbor_index]
                nseg=block.mpi_send_offsets[neighbor_index+1]-s0
                nseg>0 || continue
                @gpu_launch threads=threads blocks=cld(nseg,threads) unstruct_pack_limiter_kernel!(
                    block.sbuf_d,block.reconstruction_limiter,block.mpi_send_list_d,
                    (s0-1)*Nprim,s0-1,nseg)
            end
        end
    end
    gpu_sync()
    Simflow.mark_transport_synchronized!(;stream=:default)
    Simflow.assert_transport_reusable!(_unstruct_halo_buffers(block);access=:host,
        context=(operation=:exchange_unstruct_limiter,))
    if !gpu_aware && nsend>0
        send_len=nsend*Nprim
        copyto!(view(block.sbuf_h,1:send_len),view(block.sbuf_d,1:send_len))
    end
    send_buffer=gpu_aware ? block.sbuf_d : block.sbuf_h
    recv_buffer=gpu_aware ? block.rbuf_d : block.rbuf_h
    transport=Simflow.begin_transport!(comm_cart;requests=requests,buffer_refs=refs,
        mode=gpu_aware ? :gpu_aware : :host_staging,device_required=true,
        context=(operation=:exchange_unstruct_limiter,))
    Simflow.set_transport_reuse_resources!(transport;
        mpi_refs=(send_buffer,recv_buffer),reader_refs=gpu_aware ? () : (block.rbuf_h,),
        ordered_refs=(block.sbuf_d,block.rbuf_d,block.reconstruction_limiter))
    for neighbor_index in eachindex(block.mpi_neighbors)
        neighbor=block.mpi_neighbors[neighbor_index]
        send_first=(block.mpi_send_offsets[neighbor_index]-1)*Nprim+1
        send_last=(block.mpi_send_offsets[neighbor_index+1]-1)*Nprim
        recv_first=(block.mpi_recv_offsets[neighbor_index]-1)*Nprim+1
        recv_last=(block.mpi_recv_offsets[neighbor_index+1]-1)*Nprim
        push!(requests,MPI.Irecv!(view(recv_buffer,recv_first:recv_last),comm_cart;
            source=neighbor,tag=9903))
        push!(requests,MPI.Isend(view(send_buffer,send_first:send_last),comm_cart;
            dest=neighbor,tag=9903))
    end
    Simflow.mark_transport_posted!(transport)
    isempty(requests) || MPI.Waitall(requests)
    Simflow.mark_transport_mpi_complete!(transport)
    if nrecv>0
        if !gpu_aware
            recv_len=nrecv*Nprim
            copyto!(view(block.rbuf_d,1:recv_len),view(block.rbuf_h,1:recv_len))
        end
        if length(block.mpi_neighbors)<=1
            @gpu_launch threads=threads blocks=cld(nrecv,threads) unstruct_unpack_limiter_kernel!(
                block.reconstruction_limiter,block.rbuf_d,block.mpi_recv_list_d,nrecv)
        else
            for neighbor_index in eachindex(block.mpi_neighbors)
                r0=block.mpi_recv_offsets[neighbor_index]
                nseg=block.mpi_recv_offsets[neighbor_index+1]-r0
                nseg>0 || continue
                @gpu_launch threads=threads blocks=cld(nseg,threads) unstruct_unpack_limiter_kernel!(
                    block.reconstruction_limiter,block.rbuf_d,block.mpi_recv_list_d,
                    (r0-1)*Nprim,r0-1,nseg)
            end
        end
    end
    Simflow.mark_transport_device_enqueued!(transport;stream=:default)
    end
    return
end

# ═════════════════════════════════════════════════════════════
# Pack kernel: extract Q[send_cells] → sbuf_d
# ═════════════════════════════════════════════════════════════

function unstruct_pack_kernel!(sbuf, Q, send_list, nsend::Int)
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    if idx > nsend
        return
    end
    @inbounds c = send_list[idx]
    @inbounds for v in 1:Nprim
        sbuf[(v - 1) * nsend + Int(idx)] = Q[c, v]
    end
    return
end

function unstruct_pack_kernel!(sbuf, Q, send_list,
                               buf_offset::Int, list_offset::Int, nseg::Int)
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    if idx > nseg
        return
    end
    @inbounds c = send_list[list_offset + idx]
    @inbounds for v in 1:Nprim
        sbuf[buf_offset + (v - 1) * nseg + Int(idx)] = Q[c, v]
    end
    return
end

# ═════════════════════════════════════════════════════════════
# Unpack kernel: rbuf_d → Q[recv_cells]
# ═════════════════════════════════════════════════════════════

function unstruct_unpack_kernel!(Q, rbuf, recv_list, nrecv::Int)
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    if idx > nrecv
        return
    end
    @inbounds c = recv_list[idx]
    @inbounds for v in 1:Nprim
        Q[c, v] = rbuf[(v - 1) * nrecv + Int(idx)]
    end
    return
end

function unstruct_unpack_kernel!(Q, rbuf, recv_list,
                                 buf_offset::Int, list_offset::Int, nseg::Int)
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    if idx > nseg
        return
    end
    @inbounds c = recv_list[list_offset + idx]
    @inbounds for v in 1:Nprim
        Q[c, v] = rbuf[buf_offset + (v - 1) * nseg + Int(idx)]
    end
    return
end

# ═════════════════════════════════════════════════════════════
# Ghost exchange (main entry point)
# ═════════════════════════════════════════════════════════════
# Mirrors structured_mpi.jl's exchange_ghost pattern:
#   1. Pack Q[send_cells] → sbuf_d (GPU kernel)
#   2. gpu_sync
#   3. D2H: sbuf_d → sbuf_h (unless GPU-aware)
#   4. MPI Isend/Irecv
#   5. MPI Waitall
#   6. H2D: rbuf_h → rbuf_d (unless GPU-aware)
#   7. Unpack rbuf_d → Q[recv_cells] (GPU kernel)
#
# After this, physical BC ghosts are filled by fill_unstruct_ghost! (separate call).

function exchange_unstruct_ghost(block::UnstructBlock, comm_cart;
                                  gpu_aware::Bool=false, compute_fn=nothing)
    domain=_halo_failure_domain(comm_cart)
    context=(operation=:unstructured_halo,)
    ns=length(block.mpi_send_list)
    nr=length(block.mpi_recv_list)
    nthreads=256
    nbs=cld(ns,nthreads)
    nbr=cld(nr,nthreads)
    active=ns>0 || nr>0
    reqs=MPI.Request[]
    buffer_refs=(_unstruct_halo_buffers(block),block.Q)
    agreed_callback_failure=Ref(false)
    _unstructured_raw_transport!(comm_cart,reqs,buffer_refs,context;agreed_callback_failure) do
    # Preflight is purely local and finishes before any rank posts MPI requests.
    _mpi_local_agreement!(domain;context=(operation=:unstructured_halo_pack,),
                          validate_boundary=false) do
        Simflow.assert_transport_communicator_reusable!(comm_cart;context)
        if active
            Simflow.assert_transport_reusable!((block.sbuf_d,block.Q);access=:ordered,
                stream=:default,context)
            nneighbor=length(block.mpi_neighbors)
            nneighbor>0 || error("unstructured halo cells require MPI neighbors")
            length(block.mpi_send_offsets)==nneighbor+1 || error("invalid unstructured MPI send offsets")
            length(block.mpi_recv_offsets)==nneighbor+1 || error("invalid unstructured MPI receive offsets")
            for index in eachindex(block.mpi_neighbors)
                block.mpi_send_offsets[index+1]>block.mpi_send_offsets[index] ||
                    error("empty unstructured MPI send segment")
                block.mpi_recv_offsets[index+1]>block.mpi_recv_offsets[index] ||
                    error("empty unstructured MPI receive segment")
            end
            if ns>0
                if nneighbor<=1
                    @gpu_launch threads=nthreads blocks=nbs unstruct_pack_kernel!(
                        block.sbuf_d,block.Q,block.mpi_send_list_d,ns)
                else
                    for neighbor_index in eachindex(block.mpi_neighbors)
                        s0=block.mpi_send_offsets[neighbor_index]
                        nseg=block.mpi_send_offsets[neighbor_index+1]-s0
                        @gpu_launch threads=nthreads blocks=cld(nseg,nthreads) unstruct_pack_kernel!(
                            block.sbuf_d,block.Q,block.mpi_send_list_d,
                            (s0-1)*Nprim,s0-1,nseg)
                    end
                end
            end
            gpu_sync()
            Simflow.mark_transport_synchronized!(;stream=:default)
            Simflow.assert_transport_reusable!(_unstruct_halo_buffers(block);
                access=:host,context)
            if !gpu_aware && ns>0
                send_len=ns*Nprim
                copyto!(view(block.sbuf_h,1:send_len),view(block.sbuf_d,1:send_len))
            end
        end
        nothing
    end
    send_buffer=gpu_aware ? block.sbuf_d : block.sbuf_h
    recv_buffer=gpu_aware ? block.rbuf_d : block.rbuf_h
    transport=Simflow.begin_transport!(comm_cart;requests=reqs,buffer_refs,
        mode=gpu_aware ? :gpu_aware : :host_staging,device_required=true,
        context=context)
    Simflow.set_transport_reuse_resources!(transport;
        mpi_refs=(send_buffer,recv_buffer),reader_refs=gpu_aware ? () : (block.rbuf_h,),
        ordered_refs=(block.sbuf_d,block.rbuf_d,block.Q))
    _post_halo_batch!(reqs,domain,context,buffer_refs;transport) do
        for neighbor_index in eachindex(block.mpi_neighbors)
            neighbor=block.mpi_neighbors[neighbor_index]
            send_first=(block.mpi_send_offsets[neighbor_index]-1)*Nprim+1
            send_last=(block.mpi_send_offsets[neighbor_index+1]-1)*Nprim
            recv_first=(block.mpi_recv_offsets[neighbor_index]-1)*Nprim+1
            recv_last=(block.mpi_recv_offsets[neighbor_index+1]-1)*Nprim
            push!(reqs,MPI.Irecv!(view(recv_buffer,recv_first:recv_last),comm_cart;source=neighbor,tag=9901))
            push!(reqs,MPI.Isend(view(send_buffer,send_first:send_last),comm_cart;dest=neighbor,tag=9901))
        end
    end
    local_error=_complete_halo_batch!(reqs,domain,context,buffer_refs;transport) do
        active && compute_fn!==nothing && compute_fn(1)
        nothing
    end
    try
        _agree_halo_callback!(domain,local_error,context)
    catch
        if domain.status===:failed && isempty(domain.pending)
            agreed_callback_failure[]=true
            if transport!==nothing && !transport.released &&
               transport.posted && transport.mpi_complete &&
               !transport.device_enqueued && !transport.unknown &&
               transport.failure===nothing
                Simflow.discard_transport_receive!(transport)
            end
        end
        rethrow()
    end
    if nr>0
        if !gpu_aware
            recv_len=nr*Nprim
            copyto!(view(block.rbuf_d,1:recv_len),view(block.rbuf_h,1:recv_len))
        end
        if length(block.mpi_neighbors)<=1
            @gpu_launch threads=nthreads blocks=nbr unstruct_unpack_kernel!(
                block.Q,block.rbuf_d,block.mpi_recv_list_d,nr)
        else
            for neighbor_index in eachindex(block.mpi_neighbors)
                r0=block.mpi_recv_offsets[neighbor_index]
                nseg=block.mpi_recv_offsets[neighbor_index+1]-r0
                nseg>0 || continue
                @gpu_launch threads=nthreads blocks=cld(nseg,nthreads) unstruct_unpack_kernel!(
                    block.Q,block.rbuf_d,block.mpi_recv_list_d,
                    (r0-1)*Nprim,r0-1,nseg)
            end
        end
    end
    Simflow.mark_transport_device_enqueued!(transport;stream=:default)
    end
    return nothing
end

# ═════════════════════════════════════════════════════════════
# Unified ghost sync: MPI exchange + physical BC fill
# ═════════════════════════════════════════════════════════════

"""
    sync_unstruct_ghost!(block, comm_cart; gpu_aware=false, compute_fn=nothing)

Complete ghost cell synchronization:
  1. Exchange MPI partition ghost cells
  2. Fill physical boundary ghost cells (wall, inflow, etc.)
"""
function sync_unstruct_ghost!(block::UnstructBlock, comm_cart;
                              gpu_aware::Bool=false, compute_fn=nothing)
    # Step 1: MPI exchange (inter-rank ghosts)
    exchange_unstruct_ghost(block, comm_cart; gpu_aware=gpu_aware, compute_fn=compute_fn)
    # Step 1b: Keep MPI ghost conservative state U consistent with updated Q
    sync_unstruct_mpi_ghost_conservative!(block)
    # Step 2: Physical BC fill & local periodic state (boundary ghosts)
    fill_unstruct_ghost!(block)
    return
end

# Local periodic ownership copies, shared by serial and MPI decompositions.

@inline function _unstruct_prim_to_cons_cell(Q, cell::Integer)
    @static if @isdefined(equation_type) && equation_type == :MHD && @isdefined(mhd_primitive_to_conservative)
        @inbounds primitive = SVector{10,FT}(
            Q[cell,1], Q[cell,2], Q[cell,3], Q[cell,4], Q[cell,5],
            Q[cell,6], Q[cell,7], Q[cell,8], Q[cell,9], Q[cell,10],
        )
        return mhd_primitive_to_conservative(primitive, FT(γ))
    elseif @isdefined(euler_primitive_to_conservative) && @isdefined(γ)
        @inbounds primitive = SVector{5,FT}(
            Q[cell,1], Q[cell,2], Q[cell,3], Q[cell,4], Q[cell,5],
        )
        return euler_primitive_to_conservative(primitive, FT(γ))
    elseif @isdefined(equation_type) && equation_type == :MHD && @isdefined(γ) && @isdefined(INV_MU0_SI)
        @inbounds rho, u, v, w, p, bx, by, bz, psi =
            Q[cell,1], Q[cell,2], Q[cell,3], Q[cell,4], Q[cell,5],
            Q[cell,7], Q[cell,8], Q[cell,9], Q[cell,10]
        energy = p / (FT(γ) - one(FT)) +
            FT(0.5) * rho * (u*u + v*v + w*w) +
            FT(0.5) * FT(INV_MU0_SI) * (bx*bx + by*by + bz*bz)
        return SVector{9,FT}(rho, rho*u, rho*v, rho*w, energy, bx, by, bz, psi)
    elseif @isdefined(γ)
        @inbounds rho, u, v, w, p = Q[cell,1], Q[cell,2], Q[cell,3], Q[cell,4], Q[cell,5]
        energy = p / (FT(γ) - one(FT)) + FT(0.5) * rho * (u*u + v*v + w*w)
        return SVector{5,FT}(rho, rho*u, rho*v, rho*w, energy)
    else
        error("cannot rebuild unstructured ghost conservative state without equation constants")
    end
end

function unstruct_sync_ghost_conservative_kernel!(U, Q, cell_list, ncell_list::Int)
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    idx > ncell_list && return
    @inbounds c = cell_list[idx]
    conservative = _unstruct_prim_to_cons_cell(Q, c)
    @inbounds for variable in 1:Ncons
        U[c, variable] = conservative[variable]
    end
    return
end

function sync_unstruct_mpi_ghost_conservative!(block::UnstructBlock)
    nr = length(block.mpi_recv_list)
    nr == 0 && return nothing
    nthreads = 256
    @gpu_launch threads=nthreads blocks=cld(nr, nthreads) unstruct_sync_ghost_conservative_kernel!(
        block.U, block.Q, block.mpi_recv_list_d, nr,
    )
    return nothing
end

function fill_unstruct_periodic_state_kernel!(
    Q, U, ghost_cells, source_cells, ncell::Int, nperiodic::Int,
)
    entry = (blockIdx().x - Int32(1))*blockDim().x + threadIdx().x
    entry > nperiodic && return
    @inbounds ghost = ghost_cells[entry]
    @inbounds source = source_cells[entry]
    @inbounds for variable in 1:Nprim
        Q[ghost,variable] = Q[source,variable]
    end
    if source <= ncell
        @inbounds for variable in 1:Ncons
            U[ghost,variable] = U[source,variable]
        end
    else
        conservative = _unstruct_prim_to_cons_cell(Q, source)
        @inbounds for variable in 1:Ncons
            U[ghost,variable] = conservative[variable]
        end
    end
    return
end

function fill_unstruct_periodic_state_kernel!(
    Q, U, ghost_cells, source_cells, nperiodic::Int,
)
    return fill_unstruct_periodic_state_kernel!(
        Q, U, ghost_cells, source_cells, typemax(Int), nperiodic,
    )
end

function fill_unstruct_periodic_gradient_kernel!(
    grad, ghost_cells, source_cells, nperiodic::Int,
)
    entry = (blockIdx().x - Int32(1))*blockDim().x + threadIdx().x
    entry > nperiodic && return
    @inbounds ghost = ghost_cells[entry]
    @inbounds source = source_cells[entry]
    @inbounds for direction in 1:3, variable in 1:Nprim
        grad[ghost,variable,direction] = grad[source,variable,direction]
    end
    return
end

function fill_unstruct_periodic_limiter_kernel!(
    limiter, ghost_cells, source_cells, nperiodic::Int,
)
    entry = (blockIdx().x - Int32(1))*blockDim().x + threadIdx().x
    entry > nperiodic && return
    @inbounds ghost = ghost_cells[entry]
    @inbounds source = source_cells[entry]
    @inbounds for variable in 1:Nprim
        limiter[ghost,variable] = limiter[source,variable]
    end
    return
end

function fill_unstruct_periodic_state!(block::UnstructBlock)
    nperiodic = length(block.periodic_ghost_cells)
    if nperiodic > 0
        blocks = cld(nperiodic, block.nthreads_cell)
        @gpu_launch threads=block.nthreads_cell blocks=blocks fill_unstruct_periodic_state_kernel!(
            block.Q, block.U,
            block.periodic_ghost_cells, block.periodic_source_cells,
            block.ncell, nperiodic,
        )
    end
    return
end

function fill_unstruct_periodic_gradient!(block::UnstructBlock)
    nperiodic = length(block.periodic_ghost_cells)
    nperiodic == 0 && return
    blocks = cld(nperiodic, block.nthreads_cell)
    @gpu_launch threads=block.nthreads_cell blocks=blocks fill_unstruct_periodic_gradient_kernel!(
        block.grad, block.periodic_ghost_cells, block.periodic_source_cells,
        nperiodic,
    )
    return
end

function fill_unstruct_periodic_limiter!(block::UnstructBlock)
    nperiodic = length(block.periodic_ghost_cells)
    nperiodic == 0 && return
    blocks = cld(nperiodic, block.nthreads_cell)
    @gpu_launch threads=block.nthreads_cell blocks=blocks fill_unstruct_periodic_limiter_kernel!(
        block.reconstruction_limiter,
        block.periodic_ghost_cells, block.periodic_source_cells,
        nperiodic,
    )
    return
end
