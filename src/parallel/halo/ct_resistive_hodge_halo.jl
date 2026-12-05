# 1-layer padded halo exchange for edge-Hodge resistive covectors (qx, qy, qz),
# cross-interface cell volumes (cell_vol), and tangential face covector ghosts (gx, gy, gz).

if !isdefined(@__MODULE__, :ct_resolve_cell_source)
    include(joinpath(@__DIR__, "ct_derivation_halo.jl"))
end

const CT_RESISTIVE_HODGE_REQUEST_CELL_COUNT_TAG = 29001
const CT_RESISTIVE_HODGE_REQUEST_CELL_DATA_TAG = 29002
const CT_RESISTIVE_HODGE_REQUEST_FACE_COUNT_TAG = 29003
const CT_RESISTIVE_HODGE_REQUEST_FACE_DATA_TAG = 29004
const CT_RESISTIVE_HODGE_CELL_HALO_TAG = 29101
const CT_RESISTIVE_HODGE_FACE_HALO_TAG = 29102

struct CTHodgeLocalCellJob{I<:AbstractMatrix{Int32}}
    destination_bid::Int
    source_bid::Int
    destination_indices::I
    source_indices::I
    count::Int32
end

struct CTHodgeLocalFaceJob{I<:AbstractMatrix{Int32},S<:AbstractVector{Int8}}
    destination_bid::Int
    destination_axis::Int8
    source_bid::Int
    source_axis::Int8
    destination_indices::I
    source_indices::I
    orientations::S
    count::Int32
end

struct CTHodgeRemoteCellSendSubjob{P<:AbstractVector{Int32},I<:AbstractMatrix{Int32}}
    source_bid::Int
    positions::P
    source_indices::I
    count::Int32
end

struct CTHodgeRemoteCellSendJob{D<:AbstractMatrix{FT}}
    peer_rank::Int
    subjobs::Vector{CTHodgeRemoteCellSendSubjob}
    device_buffer::D
    host_buffer::Matrix{FT}
end

struct CTHodgeRemoteCellRecvSubjob{P<:AbstractVector{Int32},I<:AbstractMatrix{Int32}}
    destination_bid::Int
    positions::P
    destination_indices::I
    count::Int32
end

struct CTHodgeRemoteCellRecvJob{D<:AbstractMatrix{FT}}
    peer_rank::Int
    subjobs::Vector{CTHodgeRemoteCellRecvSubjob}
    device_buffer::D
    host_buffer::Matrix{FT}
end

struct CTHodgeRemoteFaceSendSubjob{P<:AbstractVector{Int32},I<:AbstractMatrix{Int32}}
    source_bid::Int
    source_axis::Int8
    positions::P
    source_indices::I
    count::Int32
end

struct CTHodgeRemoteFaceSendJob{D<:AbstractVector{FT}}
    peer_rank::Int
    subjobs::Vector{CTHodgeRemoteFaceSendSubjob}
    device_buffer::D
    host_buffer::Vector{FT}
end

struct CTHodgeRemoteFaceRecvSubjob{
    P<:AbstractVector{Int32},I<:AbstractMatrix{Int32},S<:AbstractVector{Int8},
}
    destination_bid::Int
    destination_axis::Int8
    positions::P
    destination_indices::I
    orientations::S
    count::Int32
end

struct CTHodgeRemoteFaceRecvJob{D<:AbstractVector{FT}}
    peer_rank::Int
    subjobs::Vector{CTHodgeRemoteFaceRecvSubjob}
    device_buffer::D
    host_buffer::Vector{FT}
end

struct CTResistiveHodgeHaloPlan
    local_cell_jobs::Vector{CTHodgeLocalCellJob}
    local_face_jobs::Vector{CTHodgeLocalFaceJob}
    remote_cell_send_jobs::Vector{CTHodgeRemoteCellSendJob}
    remote_cell_recv_jobs::Vector{CTHodgeRemoteCellRecvJob}
    remote_face_send_jobs::Vector{CTHodgeRemoteFaceSendJob}
    remote_face_recv_jobs::Vector{CTHodgeRemoteFaceRecvJob}
    communicator::Any
end

function _hodge_device_index_matrix(rows::Vector{NTuple{3,Int32}})
    host = Matrix{Int32}(undef, length(rows), 3)
    for (idx, row) in enumerate(rows)
        host[idx, 1] = row[1]
        host[idx, 2] = row[2]
        host[idx, 3] = row[3]
    end
    return GPUArray(host)
end

@inline function _hodge_has_transport_ledger()
    return isdefined(@__MODULE__, :Simflow) &&
           isdefined(getfield(@__MODULE__, :Simflow), :begin_transport!)
end

function _hodge_exchange_request_rows(
    outgoing::Dict{Int,Vector{NTuple{N,Int32}}},
    communicator,
    count_tag::Integer,
    data_tag::Integer,
) where {N}
    use_ledger = _hodge_has_transport_ledger()
    use_ledger && Simflow.assert_transport_communicator_reusable!(communicator;
        context=(operation=:ct_resistive_hodge_request_rows,))
    world_rank = MPI.Comm_rank(communicator)
    world_size = MPI.Comm_size(communicator)
    incoming = Dict{Int,Vector{NTuple{N,Int32}}}()
    for peer in 0:(world_size - 1)
        peer == world_rank && continue
        send_rows = get(outgoing, peer, NTuple{N,Int32}[])
        send_count = Int32[length(send_rows)]
        recv_count = zeros(Int32, 1)
        try
            MPI.Sendrecv!(
                send_count, recv_count, communicator;
                dest=peer, source=peer, sendtag=count_tag, recvtag=count_tag,
            )
        catch error
            use_ledger && Simflow.retain_failed_transport!(
                communicator, nothing, (send_count, recv_count), error;
                context=(operation=:ct_resistive_hodge_request_count, peer=peer, tag=count_tag),
            )
            rethrow()
        end
        send_flat = Vector{Int32}(undef, N * length(send_rows))
        for row in eachindex(send_rows), c in 1:N
            send_flat[(row - 1) * N + c] = send_rows[row][c]
        end
        recv_flat = Vector{Int32}(undef, N * Int(recv_count[1]))
        try
            MPI.Sendrecv!(
                send_flat, recv_flat, communicator;
                dest=peer, source=peer, sendtag=data_tag, recvtag=data_tag,
            )
        catch error
            use_ledger && Simflow.retain_failed_transport!(
                communicator, nothing, (send_flat, recv_flat), error;
                context=(operation=:ct_resistive_hodge_request_data, peer=peer, tag=data_tag),
            )
            rethrow()
        end
        recv_rows = Vector{NTuple{N,Int32}}(undef, Int(recv_count[1]))
        for row in eachindex(recv_rows)
            recv_rows[row] = ntuple(c -> recv_flat[(row - 1) * N + c], Val(N))
        end
        isempty(recv_rows) || (incoming[peer] = recv_rows)
    end
    return incoming
end

@inline _hodge_padded_face_index(idx::NTuple{3,<:Integer}, axis::Integer) = (
    Int32(idx[1] + (axis == 1 ? 0 : 1)),
    Int32(idx[2] + (axis == 2 ? 0 : 1)),
    Int32(idx[3] + (axis == 3 ? 0 : 1)),
)

function build_ct_resistive_hodge_halo_plan(
    blocks,
    block_dims,
    face_bc,
    connectivity,
    block_nprocs,
    rank_offsets;
    world_rank::Integer=0,
    communicator=nothing,
)
    local_cell_groups = Dict{Tuple{Int,Int},Tuple{
        Vector{NTuple{3,Int32}},Vector{NTuple{3,Int32}},
    }}()
    local_face_groups = Dict{NTuple{4,Int},Tuple{
        Vector{NTuple{3,Int32}},Vector{NTuple{3,Int32}},Vector{Int8},
    }}()
    remote_cell_reqs = Dict{Int,Vector{Tuple{Int,NTuple{3,Int32},Int,NTuple{3,Int32}}}}()
    remote_face_reqs = Dict{Int,Vector{Tuple{Int,Int8,NTuple{3,Int32},Int,Int8,NTuple{3,Int32},Int8}}}()

    for bid in sort(collect(keys(blocks)))
        b = blocks[bid]
        hasproperty(b, :Bx_face) && b.Bx_face === nothing && continue
        nx, ny, nz = Int(b.Nx), Int(b.Ny), Int(b.Nz)
        ox, oy, oz = Int(b.ox), Int(b.oy), Int(b.oz)

        # 1-layer cell halo shell: (0..nx+1, 0..ny+1, 0..nz+1) \ (1..nx, 1..ny, 1..nz)
        for k in 0:(nz + 1), j in 0:(ny + 1), i in 0:(nx + 1)
            (1 <= i <= nx && 1 <= j <= ny && 1 <= k <= nz) && continue
            src = ct_resolve_cell_source(
                bid, (ox + i, oy + j, oz + k), block_dims, face_bc, connectivity,
            )
            src === nothing && continue
            owned = ct_owned_cell_source(
                src, block_dims, block_nprocs, rank_offsets; ng=1,
            )
            dst_idx = (Int32(i + 1), Int32(j + 1), Int32(k + 1))
            src_idx = owned.local_index
            src_bid = Int(owned.bid)
            if Int(owned.rank) == Int(world_rank)
                dsts, srcs = get!(local_cell_groups, (bid, src_bid)) do
                    (NTuple{3,Int32}[], NTuple{3,Int32}[])
                end
                push!(dsts, dst_idx)
                push!(srcs, src_idx)
            else
                reqs = get!(remote_cell_reqs, Int(owned.rank)) do
                    Tuple{Int,NTuple{3,Int32},Int,NTuple{3,Int32}}[]
                end
                push!(reqs, (bid, dst_idx, src_bid, src_idx))
            end
        end

        # 1-layer tangential face halo shell for gx (axis=1), gy (axis=2), gz (axis=3).
        for dst_axis in 1:3
            ni = nx + (dst_axis == 1 ? 1 : 0)
            nj = ny + (dst_axis == 2 ? 1 : 0)
            nk = nz + (dst_axis == 3 ? 1 : 0)
            krange = dst_axis == 3 ? (1:nk) : (0:(nk + 1))
            jrange = dst_axis == 2 ? (1:nj) : (0:(nj + 1))
            irange = dst_axis == 1 ? (1:ni) : (0:(ni + 1))
            for k in krange, j in jrange, i in irange
                (1 <= i <= ni && 1 <= j <= nj && 1 <= k <= nk) && continue
                # Only single-axis tangential strips are read by edge_emf_kernel!
                out_count = (dst_axis != 1 && (i < 1 || i > ni) ? 1 : 0) +
                            (dst_axis != 2 && (j < 1 || j > nj) ? 1 : 0) +
                            (dst_axis != 3 && (k < 1 || k > nk) ? 1 : 0)
                out_count == 1 || continue
                src = ct_resolve_face_source(
                    bid, dst_axis, (ox + i, oy + j, oz + k), block_dims,
                    face_bc, connectivity,
                )
                src === nothing && continue
                owned = ct_owned_face_source(
                    src, block_dims, block_nprocs, rank_offsets; ng=0,
                )
                dst_idx = _hodge_padded_face_index((i, j, k), dst_axis)
                src_axis = Int(owned.axis)
                src_idx = _hodge_padded_face_index(owned.local_index, src_axis)
                src_bid = Int(owned.bid)
                if Int(owned.rank) == Int(world_rank)
                    dsts, srcs, oris = get!(
                        local_face_groups, (bid, dst_axis, src_bid, src_axis),
                    ) do
                        (NTuple{3,Int32}[], NTuple{3,Int32}[], Int8[])
                    end
                    push!(dsts, dst_idx)
                    push!(srcs, src_idx)
                    push!(oris, owned.orientation)
                else
                    reqs = get!(remote_face_reqs, Int(owned.rank)) do
                        Tuple{Int,Int8,NTuple{3,Int32},Int,Int8,NTuple{3,Int32},Int8}[]
                    end
                    push!(reqs, (
                        bid, Int8(dst_axis), dst_idx,
                        src_bid, Int8(src_axis), src_idx, owned.orientation,
                    ))
                end
            end
        end
    end

    local_cell_jobs = CTHodgeLocalCellJob[]
    for ((dst_bid, src_bid), (dsts, srcs)) in sort(collect(local_cell_groups); by=first)
        push!(local_cell_jobs, CTHodgeLocalCellJob(
            dst_bid, src_bid,
            _hodge_device_index_matrix(dsts),
            _hodge_device_index_matrix(srcs),
            Int32(length(dsts)),
        ))
    end

    local_face_jobs = CTHodgeLocalFaceJob[]
    for ((dst_bid, dst_axis, src_bid, src_axis), (dsts, srcs, oris)) in
        sort(collect(local_face_groups); by=first)
        push!(local_face_jobs, CTHodgeLocalFaceJob(
            dst_bid, Int8(dst_axis), src_bid, Int8(src_axis),
            _hodge_device_index_matrix(dsts),
            _hodge_device_index_matrix(srcs),
            GPUArray(oris),
            Int32(length(dsts)),
        ))
    end

    needs_remote = !isempty(remote_cell_reqs) || !isempty(remote_face_reqs)
    needs_remote && communicator === nothing && throw(ArgumentError(
        "CT resistive Hodge halo has remote sources but no MPI communicator",
    ))

    remote_cell_send_jobs = CTHodgeRemoteCellSendJob[]
    remote_cell_recv_jobs = CTHodgeRemoteCellRecvJob[]
    remote_face_send_jobs = CTHodgeRemoteFaceSendJob[]
    remote_face_recv_jobs = CTHodgeRemoteFaceRecvJob[]

    if communicator !== nothing && MPI.Comm_size(communicator) > 1
        # Build remote cell jobs
        cell_outgoing = Dict{Int,Vector{NTuple{4,Int32}}}()
        cell_pos_map = Dict{Int,Dict{NTuple{4,Int32},Int32}}()
        for (peer, reqs) in remote_cell_reqs
            sort!(reqs, by=r -> (r[3], r[4]..., r[1], r[2]...))
            rows = NTuple{4,Int32}[]
            pos = Dict{NTuple{4,Int32},Int32}()
            for r in reqs
                row = (Int32(r[3]), r[4]...)
                if !haskey(pos, row)
                    push!(rows, row)
                    pos[row] = Int32(length(rows))
                end
            end
            cell_outgoing[peer] = rows
            cell_pos_map[peer] = pos
        end
        cell_incoming = _hodge_exchange_request_rows(
            cell_outgoing, communicator,
            CT_RESISTIVE_HODGE_REQUEST_CELL_COUNT_TAG,
            CT_RESISTIVE_HODGE_REQUEST_CELL_DATA_TAG,
        )
        for (peer, rows) in sort(collect(cell_incoming); by=first)
            groups = Dict{Int,Tuple{Vector{Int32},Vector{NTuple{3,Int32}}}}()
            for (p, row) in enumerate(rows)
                ps, idxs = get!(groups, Int(row[1])) do
                    (Int32[], NTuple{3,Int32}[])
                end
                push!(ps, Int32(p))
                push!(idxs, (row[2], row[3], row[4]))
            end
            subjobs = CTHodgeRemoteCellSendSubjob[]
            for (src_bid, (ps, idxs)) in sort(collect(groups); by=first)
                push!(subjobs, CTHodgeRemoteCellSendSubjob(
                    src_bid, GPUArray(ps), _hodge_device_index_matrix(idxs),
                    Int32(length(ps)),
                ))
            end
            hbuf = zeros(FT, length(rows), 4)
            push!(remote_cell_send_jobs, CTHodgeRemoteCellSendJob(
                peer, subjobs, GPUArray(hbuf), hbuf,
            ))
        end
        for (peer, reqs) in sort(collect(remote_cell_reqs); by=first)
            groups = Dict{Int,Tuple{Vector{Int32},Vector{NTuple{3,Int32}}}}()
            pmap = cell_pos_map[peer]
            for r in reqs
                ps, idxs = get!(groups, r[1]) do
                    (Int32[], NTuple{3,Int32}[])
                end
                push!(ps, pmap[(Int32(r[3]), r[4]...)])
                push!(idxs, r[2])
            end
            subjobs = CTHodgeRemoteCellRecvSubjob[]
            for (dst_bid, (ps, idxs)) in sort(collect(groups); by=first)
                push!(subjobs, CTHodgeRemoteCellRecvSubjob(
                    dst_bid, GPUArray(ps), _hodge_device_index_matrix(idxs),
                    Int32(length(ps)),
                ))
            end
            hbuf = zeros(FT, length(pmap), 4)
            push!(remote_cell_recv_jobs, CTHodgeRemoteCellRecvJob(
                peer, subjobs, GPUArray(hbuf), hbuf,
            ))
        end

        # Build remote face jobs
        face_outgoing = Dict{Int,Vector{NTuple{5,Int32}}}()
        face_pos_map = Dict{Int,Dict{NTuple{5,Int32},Int32}}()
        for (peer, reqs) in remote_face_reqs
            sort!(reqs, by=r -> (r[4], r[5], r[6]..., r[1], r[2], r[3]...))
            rows = NTuple{5,Int32}[]
            pos = Dict{NTuple{5,Int32},Int32}()
            for r in reqs
                row = (Int32(r[4]), Int32(r[5]), r[6]...)
                if !haskey(pos, row)
                    push!(rows, row)
                    pos[row] = Int32(length(rows))
                end
            end
            face_outgoing[peer] = rows
            face_pos_map[peer] = pos
        end
        face_incoming = _hodge_exchange_request_rows(
            face_outgoing, communicator,
            CT_RESISTIVE_HODGE_REQUEST_FACE_COUNT_TAG,
            CT_RESISTIVE_HODGE_REQUEST_FACE_DATA_TAG,
        )
        for (peer, rows) in sort(collect(face_incoming); by=first)
            groups = Dict{Tuple{Int,Int},Tuple{Vector{Int32},Vector{NTuple{3,Int32}}}}()
            for (p, row) in enumerate(rows)
                ps, idxs = get!(groups, (Int(row[1]), Int(row[2]))) do
                    (Int32[], NTuple{3,Int32}[])
                end
                push!(ps, Int32(p))
                push!(idxs, (row[3], row[4], row[5]))
            end
            subjobs = CTHodgeRemoteFaceSendSubjob[]
            for ((src_bid, src_axis), (ps, idxs)) in sort(collect(groups); by=first)
                push!(subjobs, CTHodgeRemoteFaceSendSubjob(
                    src_bid, Int8(src_axis), GPUArray(ps),
                    _hodge_device_index_matrix(idxs), Int32(length(ps)),
                ))
            end
            hbuf = zeros(FT, length(rows))
            push!(remote_face_send_jobs, CTHodgeRemoteFaceSendJob(
                peer, subjobs, GPUArray(hbuf), hbuf,
            ))
        end
        for (peer, reqs) in sort(collect(remote_face_reqs); by=first)
            groups = Dict{Tuple{Int,Int},Tuple{
                Vector{Int32},Vector{NTuple{3,Int32}},Vector{Int8},
            }}()
            pmap = face_pos_map[peer]
            for r in reqs
                ps, idxs, oris = get!(groups, (r[1], Int(r[2]))) do
                    (Int32[], NTuple{3,Int32}[], Int8[])
                end
                push!(ps, pmap[(Int32(r[4]), Int32(r[5]), r[6]...)])
                push!(idxs, r[3])
                push!(oris, r[7])
            end
            subjobs = CTHodgeRemoteFaceRecvSubjob[]
            for ((dst_bid, dst_axis), (ps, idxs, oris)) in sort(collect(groups); by=first)
                push!(subjobs, CTHodgeRemoteFaceRecvSubjob(
                    dst_bid, Int8(dst_axis), GPUArray(ps),
                    _hodge_device_index_matrix(idxs), GPUArray(oris),
                    Int32(length(ps)),
                ))
            end
            hbuf = zeros(FT, length(pmap))
            push!(remote_face_recv_jobs, CTHodgeRemoteFaceRecvJob(
                peer, subjobs, GPUArray(hbuf), hbuf,
            ))
        end
    end

    return CTResistiveHodgeHaloPlan(
        local_cell_jobs, local_face_jobs,
        remote_cell_send_jobs, remote_cell_recv_jobs,
        remote_face_send_jobs, remote_face_recv_jobs,
        communicator,
    )
end

function ct_hodge_local_cell_copy_kernel!(
    dst_qx, dst_qy, dst_qz, dst_vol, dst_idx,
    src_qx, src_qy, src_qz, src_vol, src_idx,
    count,
)
    entry = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    entry <= count || return
    @inbounds begin
        si, sj, sk = src_idx[entry, 1], src_idx[entry, 2], src_idx[entry, 3]
        di, dj, dk = dst_idx[entry, 1], dst_idx[entry, 2], dst_idx[entry, 3]
        dst_qx[di, dj, dk] = src_qx[si, sj, sk]
        dst_qy[di, dj, dk] = src_qy[si, sj, sk]
        dst_qz[di, dj, dk] = src_qz[si, sj, sk]
        dst_vol[di, dj, dk] = src_vol[si, sj, sk]
    end
    return
end

function ct_hodge_pack_cell_halo_kernel!(
    buf, positions, qx, qy, qz, vol, src_idx, count,
)
    entry = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    entry <= count || return
    @inbounds begin
        p = positions[entry]
        si, sj, sk = src_idx[entry, 1], src_idx[entry, 2], src_idx[entry, 3]
        buf[p, 1] = qx[si, sj, sk]
        buf[p, 2] = qy[si, sj, sk]
        buf[p, 3] = qz[si, sj, sk]
        buf[p, 4] = vol[si, sj, sk]
    end
    return
end

function ct_hodge_scatter_cell_halo_kernel!(
    qx, qy, qz, vol, dst_idx, buf, positions, count,
)
    entry = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    entry <= count || return
    @inbounds begin
        p = positions[entry]
        di, dj, dk = dst_idx[entry, 1], dst_idx[entry, 2], dst_idx[entry, 3]
        qx[di, dj, dk] = buf[p, 1]
        qy[di, dj, dk] = buf[p, 2]
        qz[di, dj, dk] = buf[p, 3]
        vol[di, dj, dk] = buf[p, 4]
    end
    return
end

function ct_hodge_local_face_copy_kernel!(
    dst_g, dst_idx, src_g, src_idx, orientations, count,
)
    entry = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    entry <= count || return
    @inbounds begin
        si, sj, sk = src_idx[entry, 1], src_idx[entry, 2], src_idx[entry, 3]
        di, dj, dk = dst_idx[entry, 1], dst_idx[entry, 2], dst_idx[entry, 3]
        dst_g[di, dj, dk] = FT(orientations[entry]) * src_g[si, sj, sk]
    end
    return
end

function ct_hodge_pack_face_halo_kernel!(
    buf, positions, src_g, src_idx, count,
)
    entry = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    entry <= count || return
    @inbounds begin
        si, sj, sk = src_idx[entry, 1], src_idx[entry, 2], src_idx[entry, 3]
        buf[positions[entry]] = src_g[si, sj, sk]
    end
    return
end

function ct_hodge_scatter_face_halo_kernel!(
    dst_g, dst_idx, buf, positions, orientations, count,
)
    entry = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    entry <= count || return
    @inbounds begin
        di, dj, dk = dst_idx[entry, 1], dst_idx[entry, 2], dst_idx[entry, 3]
        dst_g[di, dj, dk] = FT(orientations[entry]) * buf[positions[entry]]
    end
    return
end

function sync_ct_resistive_hodge_cell_halo!(hodge_buffers, plan::CTResistiveHodgeHaloPlan)
    threads = 256
    use_ledger = _hodge_has_transport_ledger()
    has_remote = !isempty(plan.remote_cell_send_jobs) || !isempty(plan.remote_cell_recv_jobs)
    transport = nothing
    if has_remote
        comm = plan.communicator
        comm === nothing && error("missing communicator for remote CT Hodge cell halo")
        send_devices = Tuple(job.device_buffer for job in plan.remote_cell_send_jobs)
        recv_devices = Tuple(job.device_buffer for job in plan.remote_cell_recv_jobs)
        send_hosts = Tuple(job.host_buffer for job in plan.remote_cell_send_jobs)
        recv_hosts = Tuple(job.host_buffer for job in plan.remote_cell_recv_jobs)
        if use_ledger
            Simflow.assert_transport_communicator_reusable!(comm;
                context=(operation=:ct_resistive_hodge_cell_halo,))
            Simflow.assert_transport_reusable!((send_devices, recv_devices); access=:ordered,
                context=(operation=:ct_resistive_hodge_cell_halo_staging,))
        end
        requests = MPI.Request[]
        transport = use_ledger ? Simflow.begin_transport!(comm; requests=requests,
            buffer_refs=(plan, hodge_buffers, send_devices, recv_devices, send_hosts, recv_hosts),
            mode=:host_staged_ct_resistive_hodge_cell_halo, device_required=true,
            receive_required=!isempty(plan.remote_cell_recv_jobs),
            context=(operation=:ct_resistive_hodge_cell_halo,)) : nothing
        use_ledger && Simflow.set_transport_reuse_resources!(transport;
            ordered_refs=(send_devices, recv_devices))
        try
            for job in plan.remote_cell_send_jobs
                for sub in job.subjobs
                    sbuf = hodge_buffers[sub.source_bid]
                    @gpu_launch threads=threads blocks=cld(sub.count, threads) ct_hodge_pack_cell_halo_kernel!(
                        job.device_buffer, sub.positions,
                        sbuf.qx, sbuf.qy, sbuf.qz, sbuf.cell_vol,
                        sub.source_indices, sub.count,
                    )
                end
            end
            gpu_sync()
            if use_ledger
                Simflow.mark_transport_synchronized!(;stream=:default)
                Simflow.assert_transport_reusable!((send_hosts, recv_hosts); access=:host,
                    context=(operation=:ct_resistive_hodge_cell_halo_host,))
                Simflow.set_transport_reuse_resources!(transport;
                    mpi_refs=(send_hosts, recv_hosts), reader_refs=recv_hosts)
            end
            for job in plan.remote_cell_send_jobs
                copyto!(job.host_buffer, job.device_buffer)
            end
            for job in plan.remote_cell_recv_jobs
                push!(requests, MPI.Irecv!(
                    job.host_buffer, comm;
                    source=job.peer_rank, tag=CT_RESISTIVE_HODGE_CELL_HALO_TAG,
                ))
            end
            for job in plan.remote_cell_send_jobs
                push!(requests, MPI.Isend(
                    job.host_buffer, comm;
                    dest=job.peer_rank, tag=CT_RESISTIVE_HODGE_CELL_HALO_TAG,
                ))
            end
            use_ledger && Simflow.mark_transport_posted!(transport)
            isempty(requests) || MPI.Waitall(requests)
            use_ledger && Simflow.mark_transport_mpi_complete!(transport)
            for job in plan.remote_cell_recv_jobs
                copyto!(job.device_buffer, job.host_buffer)
                for sub in job.subjobs
                    dbuf = hodge_buffers[sub.destination_bid]
                    @gpu_launch threads=threads blocks=cld(sub.count, threads) ct_hodge_scatter_cell_halo_kernel!(
                        dbuf.qx, dbuf.qy, dbuf.qz, dbuf.cell_vol,
                        sub.destination_indices, job.device_buffer, sub.positions, sub.count,
                    )
                end
            end
            use_ledger && Simflow.mark_transport_device_enqueued!(transport; stream=:default)
        catch error
            use_ledger && Simflow.retain_failed_transport!(comm, requests,
                (plan, hodge_buffers, send_devices, recv_devices, send_hosts, recv_hosts), error;
                context=(operation=:ct_resistive_hodge_cell_halo,))
            rethrow()
        end
    end

    # Local same-rank copies: snapshot or copy from source interiors (disjoint from dst ghost shells).
    for job in plan.local_cell_jobs
        dbuf = hodge_buffers[job.destination_bid]
        sbuf = hodge_buffers[job.source_bid]
        @gpu_launch threads=threads blocks=cld(job.count, threads) ct_hodge_local_cell_copy_kernel!(
            dbuf.qx, dbuf.qy, dbuf.qz, dbuf.cell_vol, job.destination_indices,
            sbuf.qx, sbuf.qy, sbuf.qz, sbuf.cell_vol, job.source_indices,
            job.count,
        )
    end
    gpu_sync()
    if use_ledger
        Simflow.mark_transport_synchronized!(transport; stream=:default)
        Simflow.mark_transport_synchronized!(;stream=:default)
    end
    return nothing
end

function sync_ct_resistive_hodge_face_halo!(hodge_buffers, plan::CTResistiveHodgeHaloPlan)
    threads = 256
    use_ledger = _hodge_has_transport_ledger()
    has_remote = !isempty(plan.remote_face_send_jobs) || !isempty(plan.remote_face_recv_jobs)
    transport = nothing
    if has_remote
        comm = plan.communicator
        comm === nothing && error("missing communicator for remote CT Hodge face halo")
        send_devices = Tuple(job.device_buffer for job in plan.remote_face_send_jobs)
        recv_devices = Tuple(job.device_buffer for job in plan.remote_face_recv_jobs)
        send_hosts = Tuple(job.host_buffer for job in plan.remote_face_send_jobs)
        recv_hosts = Tuple(job.host_buffer for job in plan.remote_face_recv_jobs)
        if use_ledger
            Simflow.assert_transport_communicator_reusable!(comm;
                context=(operation=:ct_resistive_hodge_face_halo,))
            Simflow.assert_transport_reusable!((send_devices, recv_devices); access=:ordered,
                context=(operation=:ct_resistive_hodge_face_halo_staging,))
        end
        requests = MPI.Request[]
        transport = use_ledger ? Simflow.begin_transport!(comm; requests=requests,
            buffer_refs=(plan, hodge_buffers, send_devices, recv_devices, send_hosts, recv_hosts),
            mode=:host_staged_ct_resistive_hodge_face_halo, device_required=true,
            receive_required=!isempty(plan.remote_face_recv_jobs),
            context=(operation=:ct_resistive_hodge_face_halo,)) : nothing
        use_ledger && Simflow.set_transport_reuse_resources!(transport;
            ordered_refs=(send_devices, recv_devices))
        try
            for job in plan.remote_face_send_jobs
                for sub in job.subjobs
                    sbuf = hodge_buffers[sub.source_bid]
                    src_g = (sbuf.gx, sbuf.gy, sbuf.gz)[Int(sub.source_axis)]
                    @gpu_launch threads=threads blocks=cld(sub.count, threads) ct_hodge_pack_face_halo_kernel!(
                        job.device_buffer, sub.positions, src_g, sub.source_indices, sub.count,
                    )
                end
            end
            gpu_sync()
            if use_ledger
                Simflow.mark_transport_synchronized!(;stream=:default)
                Simflow.assert_transport_reusable!((send_hosts, recv_hosts); access=:host,
                    context=(operation=:ct_resistive_hodge_face_halo_host,))
                Simflow.set_transport_reuse_resources!(transport;
                    mpi_refs=(send_hosts, recv_hosts), reader_refs=recv_hosts)
            end
            for job in plan.remote_face_send_jobs
                copyto!(job.host_buffer, job.device_buffer)
            end
            for job in plan.remote_face_recv_jobs
                push!(requests, MPI.Irecv!(
                    job.host_buffer, comm;
                    source=job.peer_rank, tag=CT_RESISTIVE_HODGE_FACE_HALO_TAG,
                ))
            end
            for job in plan.remote_face_send_jobs
                push!(requests, MPI.Isend(
                    job.host_buffer, comm;
                    dest=job.peer_rank, tag=CT_RESISTIVE_HODGE_FACE_HALO_TAG,
                ))
            end
            use_ledger && Simflow.mark_transport_posted!(transport)
            isempty(requests) || MPI.Waitall(requests)
            use_ledger && Simflow.mark_transport_mpi_complete!(transport)
            for job in plan.remote_face_recv_jobs
                copyto!(job.device_buffer, job.host_buffer)
                for sub in job.subjobs
                    dbuf = hodge_buffers[sub.destination_bid]
                    dst_g = (dbuf.gx, dbuf.gy, dbuf.gz)[Int(sub.destination_axis)]
                    @gpu_launch threads=threads blocks=cld(sub.count, threads) ct_hodge_scatter_face_halo_kernel!(
                        dst_g, sub.destination_indices, job.device_buffer,
                        sub.positions, sub.orientations, sub.count,
                    )
                end
            end
            use_ledger && Simflow.mark_transport_device_enqueued!(transport; stream=:default)
        catch error
            use_ledger && Simflow.retain_failed_transport!(comm, requests,
                (plan, hodge_buffers, send_devices, recv_devices, send_hosts, recv_hosts), error;
                context=(operation=:ct_resistive_hodge_face_halo,))
            rethrow()
        end
    end

    for job in plan.local_face_jobs
        dbuf = hodge_buffers[job.destination_bid]
        sbuf = hodge_buffers[job.source_bid]
        dst_g = (dbuf.gx, dbuf.gy, dbuf.gz)[Int(job.destination_axis)]
        src_g = (sbuf.gx, sbuf.gy, sbuf.gz)[Int(job.source_axis)]
        @gpu_launch threads=threads blocks=cld(job.count, threads) ct_hodge_local_face_copy_kernel!(
            dst_g, job.destination_indices,
            src_g, job.source_indices, job.orientations, job.count,
        )
    end
    gpu_sync()
    if use_ledger
        Simflow.mark_transport_synchronized!(transport; stream=:default)
        Simflow.mark_transport_synchronized!(;stream=:default)
    end
    return nothing
end
