# =============================================================================
# Direct-Copy Inter-Block Ghost Exchange (Conformal Grids)
#
# Direct MPI copy for conformal grids: ghost cell = exact copy of neighbor's interior boundary.
#
# full_range=false: pack only real range in perpendicular direction → fills face ghost
# full_range=true:  pack full range (incl. ghost) in perpendicular dir → fills j-k edge ghost
# =============================================================================

# ─── GPU pack kernel: boundary slab → contiguous buffer ───
function ghost_face_pack!(dst, Q, fid, nyp, nzp, NV,
                          u_start, u_len, v_start, v_len)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    ng = Int32(NG)
    nxp = Int32(size(Q, 1)) - Int32(2) * ng
    if i > u_len || j > ng || k > v_len; return; end
    source = _ghost_face_pack_source_index(
        fid, nxp, nyp, nzp, ng,
        i + u_start - Int32(1), j, k + v_start - Int32(1),
    )
    for n = Int32(1):NV
        @inbounds dst[i, j, k, n] = Q[source[1], source[2], source[3], n]
    end
    return
end

# ─── GPU unpack kernel: contiguous buffer → ghost cells ───
function ghost_face_unpack!(Q, src, dst_fid, src_fid, nyp, nzp, NV,
                            is_cross, transform_code, u_start, u_len, v_start, v_len)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    ng = Int32(NG)
    nxp = Int32(size(Q, 1)) - Int32(2) * ng

    if i > u_len || j > ng || k > v_len; return; end
    target = _ghost_face_unpack_target_index(
        dst_fid, nxp, nyp, nzp, ng,
        i + u_start - Int32(1), j, k + v_start - Int32(1),
    )
    # Keep the transform arithmetic in the kernel body.  AMDGPU's compiler
    # does not reliably inline helper methods that return index tuples.
    # The packed buffer is always ordered from the source face inward.  The
    # destination ghost layer order depends only on the destination side:
    # low-face ghosts are stored outside-in, while high-face ghosts are
    # stored inside-out.  Do not infer this from the source face parity;
    # reverse exchange (high -> low) must reverse the normal layer.
    source_layer::Int32 = isodd(dst_fid) ?
        ng + Int32(1) - j : j
    code::Int32 = Int32(transform_code)
    swap = (code & Int32(1)) != Int32(0)
    reverse_u = (code & Int32(2)) != Int32(0)
    reverse_v = (code & Int32(4)) != Int32(0)
    source_u::Int32 = swap ?
        (reverse_v ? v_len + Int32(1) - k : k) :
        (reverse_u ? u_len + Int32(1) - i : i)
    source_v::Int32 = swap ?
        (reverse_u ? u_len + Int32(1) - i : i) :
        (reverse_v ? v_len + Int32(1) - k : k)
    for n = Int32(1):NV
        @inbounds Q[target[1], target[2], target[3], n] =
            src[source_u, source_layer, source_v, n]
    end
    return
end

# ─── Pre-allocated buffer pool ───
struct GhostBufferPool
    sorted_keys::Vector{Tuple{Int,Int}}
    cpu_send::Vector{Vector{FT}}       # one flat pinned host buf per exchange slot
    cpu_recv::Vector{Vector{FT}}
    # Phase C: per-slot GPU buffers for batch pack/unpack
    gpu_pack_slots::Vector{GPUArray{FT, 1}}   # per-slot GPU pack buffers
    gpu_unpack_slots::Vector{GPUArray{FT, 1}} # per-slot GPU unpack buffers
    max_buf_elems::Int
    n_slots::Int
    plan_cache::Dict{Tuple{Bool, Bool, Int, Int}, Any}
    comm_stream::Any
    pack_event::Any
    dma_event::Any
    h2d_event::Any
end
GhostBufferPool(sorted_keys, cpu_send, cpu_recv, gpu_pack_slots, gpu_unpack_slots,
                max_buf_elems, n_slots, plan_cache) =
    GhostBufferPool(sorted_keys, cpu_send, cpu_recv, gpu_pack_slots, gpu_unpack_slots,
                    max_buf_elems, n_slots, plan_cache, nothing, nothing, nothing, nothing)
GhostBufferPool(sorted_keys, cpu_send, cpu_recv, gpu_pack_slots, gpu_unpack_slots,
                max_buf_elems, n_slots, plan_cache, comm_stream, pack_event, dma_event) =
    GhostBufferPool(sorted_keys, cpu_send, cpu_recv, gpu_pack_slots, gpu_unpack_slots,
                    max_buf_elems, n_slots, plan_cache, comm_stream, pack_event, dma_event, dma_event)

@inline function _ghost_face_launch_threads(u_len::Integer, ng::Integer, v_len::Integer)
    tx = min(Int(u_len), 32)
    ty = min(Int(ng), 4)
    tz = min(Int(v_len), max(1, fld(256, max(tx * ty, 1))))
    return (tx, ty, tz)
end

@inline function _ghost_face_mpi_buf(buf, ne::Integer)
    n = Int(ne)
    if buf isa Array || !(isdefined(@__MODULE__, :MPI) && isdefined(MPI, :Buffer))
        return n == length(buf) ? buf : @view buf[1:n]
    end
    if isdefined(@__MODULE__, :_structured_mpi_buffer)
        return _structured_mpi_buffer(buf, n)
    end
    return MPI.Buffer(buf, Cint(n), MPI.Datatype(eltype(buf)))
end

function free_ghost_buffer_pool!(pool::GhostBufferPool)
    if isdefined(@__MODULE__, :gpu_pinned_free!)
        for buf in pool.cpu_send
            gpu_pinned_free!(buf)
        end
        for buf in pool.cpu_recv
            gpu_pinned_free!(buf)
        end
    end
    empty!(pool.cpu_send)
    empty!(pool.cpu_recv)
    return nothing
end

function _ghost_face_pack_ranges(
    full_range, transform_code, local_u_dst_s, local_u_dst_e,
    local_v_dst_s, local_v_dst_e, v_int_s, v_int_e, V_tot_d,
)
    if full_range
        u_pack_start = local_u_dst_s
        u_pack_end = local_u_dst_e + 2NG
    else
        u_pack_start = local_u_dst_s + NG
        u_pack_end = local_u_dst_e + NG
    end
    swap_orientation = (transform_code & 1) != 0
    extend_v_ghosts = full_range &&
        (swap_orientation || v_int_s == 1 || v_int_e == V_tot_d)
    v_pack_start = extend_v_ghosts ? local_v_dst_s : local_v_dst_s + NG
    v_pack_end = extend_v_ghosts ? local_v_dst_e + 2NG : local_v_dst_e + NG
    return u_pack_start, u_pack_end, u_pack_end-u_pack_start+1,
        v_pack_start, v_pack_end-v_pack_start+1
end

function init_ghost_buffer_pool(blocks, connectivity, Block_Nprocs, rank_offsets, Nx_b, Ny_b, Nz_b, NV_max)
    comm = MPI.COMM_WORLD
    world_rank = MPI.Comm_rank(comm)
    world_size = MPI.Comm_size(comm)

    sorted_keys = sort(collect(keys(connectivity)))

    # Dry run with full_range=true to count exchanges and find max buffer size
    n_exchanges = 0
    max_buf_elems = 0
    for conn_key in sorted_keys
        dst_b_id, dst_fid = conn_key
        if !haskey(blocks, dst_b_id); continue; end
        conn = connectivity[conn_key]
        src_b_id = conn.src_b
        dst_b = blocks[dst_b_id]
        nxp = dst_b.Nx; nyp = dst_b.Ny; nzp = dst_b.Nz
        my_local_rank = world_rank - rank_offsets[dst_b_id + 1]
        px_d, py_d, pz_d = Block_Nprocs[dst_b_id + 1]
        rx_d = my_local_rank ÷ (py_d * pz_d)
        ry_d = (my_local_rank ÷ pz_d) % py_d
        rz_d = my_local_rank % pz_d
        if dst_fid == 1 && rx_d != 0; continue; end
        if dst_fid == 2 && rx_d != px_d - 1; continue; end
        if dst_fid == 3 && ry_d != 0; continue; end
        if dst_fid == 4 && ry_d != py_d - 1; continue; end
        if dst_fid == 5 && rz_d != 0; continue; end
        if dst_fid == 6 && rz_d != pz_d - 1; continue; end
        u_d_s, u_d_e, v_d_s, v_d_e, V_tot_d = _get_face_uv_extents(
            dst_fid, rx_d, ry_d, rz_d, px_d, py_d, pz_d, Nx_b[dst_b_id+1], Ny_b[dst_b_id+1], Nz_b[dst_b_id+1])
        px_s, py_s, pz_s = Block_Nprocs[src_b_id + 1]
        for rank_s in 0:(px_s * py_s * pz_s - 1)
            sx = rank_s ÷ (py_s * pz_s); sy = (rank_s ÷ pz_s) % py_s; sz = rank_s % pz_s
            src_fid = conn.src_f
            if src_fid == 1 && sx != 0; continue; end
            if src_fid == 2 && sx != px_s - 1; continue; end
            if src_fid == 3 && sy != 0; continue; end
            if src_fid == 4 && sy != py_s - 1; continue; end
            if src_fid == 5 && sz != 0; continue; end
            if src_fid == 6 && sz != pz_s - 1; continue; end
            u_s_s, u_s_e, v_s_s, v_s_e, V_tot_s = _get_face_uv_extents(
                src_fid, sx, sy, sz, px_s, py_s, pz_s, Nx_b[src_b_id+1], Ny_b[src_b_id+1], Nz_b[src_b_id+1])
            mapped_u_s, mapped_u_e, mapped_v_s, mapped_v_e = begin
                source_ranges = (
                    _nonuniform_extent(sx, px_s, Nx_b[src_b_id+1]),
                    _nonuniform_extent(sy, py_s, Ny_b[src_b_id+1]),
                    _nonuniform_extent(sz, pz_s, Nz_b[src_b_id+1]),
                )
                mapped = structured_map_face_extent(
                    structured_inverse_face_transform(conn.transform), source_ranges,
                    (Nx_b[src_b_id+1], Ny_b[src_b_id+1], Nz_b[src_b_id+1]),
                )
                (mapped[1][1], mapped[1][2], mapped[2][1], mapped[2][2])
            end
            u_int_s = max(u_d_s, mapped_u_s); u_int_e = min(u_d_e, mapped_u_e)
            v_int_s = max(v_d_s, mapped_v_s); v_int_e = min(v_d_e, mapped_v_e)
            if u_int_s <= u_int_e && v_int_s <= v_int_e
                n_exchanges += 1
                lu = u_int_s - u_d_s + 1; hu = u_int_e - u_d_s + 1
                lv = v_int_s - v_d_s + 1; hv = v_int_e - v_d_s + 1
                _, _, u_len, _, v_len = _ghost_face_pack_ranges(
                    true, structured_face_transform_code(conn.transform),
                    lu, hu, lv, hv, v_int_s, v_int_e, V_tot_d,
                )
                buf_elems = u_len * v_len * NG * NV_max
                max_buf_elems = max(max_buf_elems, buf_elems)
            end
        end
    end

    n_slots = max(1, n_exchanges)
    max_buf_elems = max(1, max_buf_elems)
    use_pinned = !(isdefined(@__MODULE__, :USE_CPU) && getfield(@__MODULE__, :USE_CPU)) &&
        isdefined(@__MODULE__, :gpu_pinned_alloc)
    cpu_send = use_pinned ?
        [gpu_pinned_alloc(FT, max_buf_elems) for _ in 1:n_slots] :
        [Vector{FT}(undef, max_buf_elems) for _ in 1:n_slots]
    cpu_recv = use_pinned ?
        [gpu_pinned_alloc(FT, max_buf_elems) for _ in 1:n_slots] :
        [Vector{FT}(undef, max_buf_elems) for _ in 1:n_slots]
    # Phase C: per-slot GPU buffers for batch pack/unpack
    gpu_pack_slots   = [gpu_zeros(FT, max_buf_elems) for _ in 1:n_slots]
    gpu_unpack_slots = [gpu_zeros(FT, max_buf_elems) for _ in 1:n_slots]
    comm_stream = (!(isdefined(@__MODULE__, :USE_CPU) && getfield(@__MODULE__, :USE_CPU)) &&
        isdefined(@__MODULE__, :gpu_comm_stream)) ?
        gpu_comm_stream() : nothing
    pack_event = (comm_stream !== nothing && isdefined(@__MODULE__, :gpu_event_create)) ?
        gpu_event_create() : nothing
    dma_event = (comm_stream !== nothing && isdefined(@__MODULE__, :gpu_event_create)) ?
        gpu_event_create() : nothing
    h2d_event = (comm_stream !== nothing && isdefined(@__MODULE__, :gpu_event_create)) ?
        gpu_event_create() : nothing

    if world_rank == 0
        max_buffer_kb = _structured_buffer_bytes(max_buf_elems, FT) / 1024
        staging_mode = (@isdefined(gpu_aware_mpi) && gpu_aware_mpi && !(isdefined(@__MODULE__, :USE_CPU) && getfield(@__MODULE__, :USE_CPU))) ?
            "gpu-aware" : (use_pinned ? "pinned+async" : "batch")
        @printf "  > GhostBufferPool: %d exchanges/call, max buf %.1f KB, GPU staging %d×%.1f KB (%s)\n" n_exchanges max_buffer_kb 2*n_slots max_buffer_kb staging_mode
    end
    return GhostBufferPool(sorted_keys, cpu_send, cpu_recv,
                           gpu_pack_slots, gpu_unpack_slots, max_buf_elems, n_slots,
                           Dict{Tuple{Bool, Bool, Int, Int}, Any}(),
                           comm_stream, pack_event, dma_event, h2d_event)
end

# ─── Phase D: Optimized ghost exchange ───
# Method A: Local exchanges skip CPU staging (GPU-direct pack→unpack)
# Method C: Delta mode — full_range only packs border sub-regions (v-ghost strips + u-ghost columns)
#           reducing data volume by ~87% while keeping same MPI message count.
function _structured_mpi_tag_ub(comm)
    if isdefined(MPI, :tag_ub)
        try
            ub = Int(MPI.tag_ub())
            ub >= 32767 && return ub
        catch
        end
    end
    return 32767
end

@inline function _checked_ghost_face_tag(bid::Integer, fid::Integer, tag_ub::Integer)
    tag = Int(bid) * 100 + Int(fid)
    (0 <= tag <= tag_ub) || throw(ArgumentError(
        "MPI ghost-face tag $tag for block=$bid face=$fid exceeds MPI_TAG_UB ($tag_ub)",
    ))
    return tag
end

@inline function _ghost_batch_udiv_coords(idx0::Int32, u_len::Int32, ng::Int32)
    u0 = idx0 % UInt32
    uu = u_len % UInt32
    ung = ng % UInt32
    t = Base.udiv_int(u0, uu)
    i = ((u0 - t * uu) % Int32) + Int32(1)
    k_u = Base.udiv_int(t, ung)
    j = ((t - k_u * ung) % Int32) + Int32(1)
    k = (k_u % Int32) + Int32(1)
    return i, j, k
end

@inline function _ghost_batch_read(arrs::NTuple{N, A}, arr_idx::Int32, i::Int32, j::Int32, k::Int32, n::Int32) where {N, A}
    @inbounds begin
        arr_idx == Int32(1) && return arrs[1][i, j, k, n]
        N >= 2 && arr_idx == Int32(2) && return arrs[2][i, j, k, n]
        N >= 3 && arr_idx == Int32(3) && return arrs[3][i, j, k, n]
        N >= 4 && arr_idx == Int32(4) && return arrs[4][i, j, k, n]
        N >= 5 && arr_idx == Int32(5) && return arrs[5][i, j, k, n]
        N >= 6 && arr_idx == Int32(6) && return arrs[6][i, j, k, n]
        N >= 7 && arr_idx == Int32(7) && return arrs[7][i, j, k, n]
        N >= 8 && arr_idx == Int32(8) && return arrs[8][i, j, k, n]
        N >= 9 && arr_idx == Int32(9) && return arrs[9][i, j, k, n]
        N >= 10 && arr_idx == Int32(10) && return arrs[10][i, j, k, n]
        N >= 11 && arr_idx == Int32(11) && return arrs[11][i, j, k, n]
        N >= 12 && arr_idx == Int32(12) && return arrs[12][i, j, k, n]
        N >= 13 && arr_idx == Int32(13) && return arrs[13][i, j, k, n]
        N >= 14 && arr_idx == Int32(14) && return arrs[14][i, j, k, n]
        N >= 15 && arr_idx == Int32(15) && return arrs[15][i, j, k, n]
        N >= 16 && arr_idx == Int32(16) && return arrs[16][i, j, k, n]
    end
    return zero(FT)
end

@inline function _ghost_batch_write!(arrs::NTuple{N, A}, arr_idx::Int32, i::Int32, j::Int32, k::Int32, n::Int32, val::FT) where {N, A}
    @inbounds begin
        if arr_idx == Int32(1); arrs[1][i, j, k, n] = val
        elseif N >= 2 && arr_idx == Int32(2); arrs[2][i, j, k, n] = val
        elseif N >= 3 && arr_idx == Int32(3); arrs[3][i, j, k, n] = val
        elseif N >= 4 && arr_idx == Int32(4); arrs[4][i, j, k, n] = val
        elseif N >= 5 && arr_idx == Int32(5); arrs[5][i, j, k, n] = val
        elseif N >= 6 && arr_idx == Int32(6); arrs[6][i, j, k, n] = val
        elseif N >= 7 && arr_idx == Int32(7); arrs[7][i, j, k, n] = val
        elseif N >= 8 && arr_idx == Int32(8); arrs[8][i, j, k, n] = val
        elseif N >= 9 && arr_idx == Int32(9); arrs[9][i, j, k, n] = val
        elseif N >= 10 && arr_idx == Int32(10); arrs[10][i, j, k, n] = val
        elseif N >= 11 && arr_idx == Int32(11); arrs[11][i, j, k, n] = val
        elseif N >= 12 && arr_idx == Int32(12); arrs[12][i, j, k, n] = val
        elseif N >= 13 && arr_idx == Int32(13); arrs[13][i, j, k, n] = val
        elseif N >= 14 && arr_idx == Int32(14); arrs[14][i, j, k, n] = val
        elseif N >= 15 && arr_idx == Int32(15); arrs[15][i, j, k, n] = val
        elseif N >= 16 && arr_idx == Int32(16); arrs[16][i, j, k, n] = val
        end
    end
    return nothing
end

function ghost_face_direct_batch!(arrs, meta, NV::Int32)
    e = blockIdx().y
    base = (e - Int32(1)) * Int32(17)
    @inbounds begin
        u_len = meta[base + Int32(7)]
        v_len = meta[base + Int32(9)]
    end
    ng = Int32(NG)
    idx0 = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x - Int32(1)
    idx0 >= u_len * ng * v_len && return
    i, j, k = _ghost_batch_udiv_coords(idx0, u_len, ng)
    @inbounds begin
        dst_arr_idx = meta[base + Int32(1)]
        dst_fid = meta[base + Int32(2)]
        dst_nxp = meta[base + Int32(3)]
        dst_nyp = meta[base + Int32(4)]
        dst_nzp = meta[base + Int32(5)]
        dst_u_start = meta[base + Int32(6)]
        dst_v_start = meta[base + Int32(8)]
        src_arr_idx = meta[base + Int32(10)]
        src_fid = meta[base + Int32(11)]
        src_nxp = meta[base + Int32(12)]
        src_nyp = meta[base + Int32(13)]
        src_nzp = meta[base + Int32(14)]
        src_u_start = meta[base + Int32(15)]
        src_v_start = meta[base + Int32(16)]
        code = meta[base + Int32(17)]
    end
    target = _ghost_face_unpack_target_index(
        dst_fid, dst_nxp, dst_nyp, dst_nzp, ng,
        i + dst_u_start - Int32(1), j, k + dst_v_start - Int32(1),
    )
    source_layer::Int32 = isodd(dst_fid) ? ng + Int32(1) - j : j
    swap = (code & Int32(1)) != Int32(0)
    reverse_u = (code & Int32(2)) != Int32(0)
    reverse_v = (code & Int32(4)) != Int32(0)
    source_u::Int32 = swap ?
        (reverse_v ? v_len + Int32(1) - k : k) :
        (reverse_u ? u_len + Int32(1) - i : i)
    source_v::Int32 = swap ?
        (reverse_u ? u_len + Int32(1) - i : i) :
        (reverse_v ? v_len + Int32(1) - k : k)
    source = _ghost_face_pack_source_index(
        src_fid, src_nxp, src_nyp, src_nzp, ng,
        source_u + src_u_start - Int32(1), source_layer, source_v + src_v_start - Int32(1),
    )
    for n = Int32(1):NV
        val = _ghost_batch_read(arrs, src_arr_idx, source[1], source[2], source[3], n)
        _ghost_batch_write!(arrs, dst_arr_idx, target[1], target[2], target[3], n, val)
    end
    return
end

function ghost_face_pack_batch!(buf_flat, arrs, pack_meta, NV::Int32)
    e = blockIdx().y
    base = (e - Int32(1)) * Int32(10)
    @inbounds begin
        u_len = pack_meta[base + Int32(7)]
        v_len = pack_meta[base + Int32(9)]
    end
    ng = Int32(NG)
    n_slot_cells = u_len * ng * v_len
    idx0 = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x - Int32(1)
    idx0 >= n_slot_cells && return
    i, j, k = _ghost_batch_udiv_coords(idx0, u_len, ng)
    @inbounds begin
        dst_arr_idx = pack_meta[base + Int32(1)]
        dst_fid = pack_meta[base + Int32(2)]
        dst_nxp = pack_meta[base + Int32(3)]
        dst_nyp = pack_meta[base + Int32(4)]
        dst_nzp = pack_meta[base + Int32(5)]
        u_start = pack_meta[base + Int32(6)]
        v_start = pack_meta[base + Int32(8)]
        cell_off = pack_meta[base + Int32(10)]
    end
    source = _ghost_face_pack_source_index(
        dst_fid, dst_nxp, dst_nyp, dst_nzp, ng,
        i + u_start - Int32(1), j, k + v_start - Int32(1),
    )
    out_base = cell_off * NV + idx0 + Int32(1)
    for n = Int32(1):NV
        val = _ghost_batch_read(arrs, dst_arr_idx, source[1], source[2], source[3], n)
        @inbounds buf_flat[out_base + (n - Int32(1)) * n_slot_cells] = val
    end
    return
end

function ghost_face_unpack_batch!(arrs, buf_flat, unpack_meta, wave_offset::Int32, NV::Int32)
    w_idx = wave_offset + blockIdx().y
    base = (w_idx - Int32(1)) * Int32(12)
    @inbounds begin
        u_len = unpack_meta[base + Int32(7)]
        v_len = unpack_meta[base + Int32(9)]
    end
    ng = Int32(NG)
    n_slot_cells = u_len * ng * v_len
    idx0 = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x - Int32(1)
    idx0 >= n_slot_cells && return
    i, j, k = _ghost_batch_udiv_coords(idx0, u_len, ng)
    @inbounds begin
        dst_arr_idx = unpack_meta[base + Int32(1)]
        dst_fid = unpack_meta[base + Int32(2)]
        dst_nxp = unpack_meta[base + Int32(3)]
        dst_nyp = unpack_meta[base + Int32(4)]
        dst_nzp = unpack_meta[base + Int32(5)]
        u_start = unpack_meta[base + Int32(6)]
        v_start = unpack_meta[base + Int32(8)]
        code = unpack_meta[base + Int32(10)]
        src_cell_off = unpack_meta[base + Int32(11)]
        u_src = unpack_meta[base + Int32(12)]
    end
    target = _ghost_face_unpack_target_index(
        dst_fid, dst_nxp, dst_nyp, dst_nzp, ng,
        i + u_start - Int32(1), j, k + v_start - Int32(1),
    )
    source_layer::Int32 = isodd(dst_fid) ? ng + Int32(1) - j : j
    swap = (code & Int32(1)) != Int32(0)
    reverse_u = (code & Int32(2)) != Int32(0)
    reverse_v = (code & Int32(4)) != Int32(0)
    source_u::Int32 = swap ?
        (reverse_v ? v_len + Int32(1) - k : k) :
        (reverse_u ? u_len + Int32(1) - i : i)
    source_v::Int32 = swap ?
        (reverse_u ? u_len + Int32(1) - i : i) :
        (reverse_v ? v_len + Int32(1) - k : k)
    src_idx0 = (source_u - Int32(1)) + u_src * ((source_layer - Int32(1)) + ng * (source_v - Int32(1)))
    in_base = src_cell_off * NV + src_idx0 + Int32(1)
    for n = Int32(1):NV
        @inbounds val = buf_flat[in_base + (n - Int32(1)) * n_slot_cells]
        _ghost_batch_write!(arrs, dst_arr_idx, target[1], target[2], target[3], n, val)
    end
    return
end

function _build_local_ghost_batch_plan(blocks, plan_entries, full_range::Bool)
    is_cpu = @isdefined(USE_CPU) && USE_CPU
    is_cpu && return nothing
    isempty(plan_entries) && return nothing
    all(e -> e.src_is_local && !e.use_delta, plan_entries) || return nothing

    bid_set = Dict{Int, Int32}()
    block_ids = Int[]
    for e in plan_entries
        for bid in (e.dst_b_id, e.src_b_id)
            haskey(blocks, bid) || return nothing
            if !haskey(bid_set, bid)
                push!(block_ids, bid)
                bid_set[bid] = Int32(length(block_ids))
            end
        end
    end
    length(block_ids) <= 16 || return nothing

    for e in plan_entries
        (1 <= e.src_slot <= length(plan_entries)) || return nothing
        se = plan_entries[e.src_slot]
        (se.slot == e.src_slot && se.dst_b_id == e.src_b_id && se.dst_fid == e.src_fid) || return nothing
        swap = (e.transform_code & 1) != 0
        u_src = swap ? e.v_pack_len : e.u_pack_len
        v_src = swap ? e.u_pack_len : e.v_pack_len
        (u_src == se.u_pack_len && v_src == se.v_pack_len) || return nothing
    end

    if !full_range
        direct_host = Int32[]
        sizehint!(direct_host, 17 * length(plan_entries))
        max_cells = 0
        for e in plan_entries
            db = blocks[e.dst_b_id]
            sb = blocks[e.src_b_id]
            se = plan_entries[e.src_slot]
            cells = e.u_pack_len * Int(NG) * e.v_pack_len
            max_cells = max(max_cells, cells)
            append!(direct_host, Int32[
                bid_set[e.dst_b_id], Int32(e.dst_fid), Int32(db.Nx), Int32(db.Ny), Int32(db.Nz),
                Int32(e.u_pack_start), Int32(e.u_pack_len), Int32(e.v_pack_start), Int32(e.v_pack_len),
                bid_set[e.src_b_id], Int32(e.src_fid), Int32(sb.Nx), Int32(sb.Ny), Int32(sb.Nz),
                Int32(se.u_pack_start), Int32(se.v_pack_start), Int32(e.transform_code),
            ])
        end
        return (
            full_range=false,
            block_ids=block_ids,
            n_entries=Int32(length(plan_entries)),
            direct_max_blocks=Int32(cld(max_cells, 128)),
            direct_meta=GPUArray(direct_host),
        )
    end

    pack_host = Int32[]
    sizehint!(pack_host, 10 * length(plan_entries))
    cell_offsets = Vector{Int32}(undef, length(plan_entries))
    total_pack_cells = 0
    max_pack_cells = 0
    for (k, e) in enumerate(plan_entries)
        db = blocks[e.dst_b_id]
        cells = e.u_pack_len * Int(NG) * e.v_pack_len
        cell_offsets[k] = Int32(total_pack_cells)
        total_pack_cells += cells
        max_pack_cells = max(max_pack_cells, cells)
        append!(pack_host, Int32[
            bid_set[e.dst_b_id], Int32(e.dst_fid), Int32(db.Nx), Int32(db.Ny), Int32(db.Nz),
            Int32(e.u_pack_start), Int32(e.u_pack_len), Int32(e.v_pack_start), Int32(e.v_pack_len),
            cell_offsets[k],
        ])
    end

    waves = Vector{Vector{eltype(plan_entries)}}()
    last_wave = Dict{Int, Int}()
    for e in plan_entries
        w = get(last_wave, e.dst_b_id, 0) + 1
        last_wave[e.dst_b_id] = w
        while length(waves) < w
            push!(waves, eltype(plan_entries)[])
        end
        push!(waves[w], e)
    end

    unpack_host = Int32[]
    sizehint!(unpack_host, 12 * length(plan_entries))
    wave_specs = Tuple{Int32, Int32, Int32}[]
    w_off = 0
    for w_entries in waves
        w_max = 0
        for e in w_entries
            db = blocks[e.dst_b_id]
            swap = (e.transform_code & 1) != 0
            u_src = swap ? e.v_pack_len : e.u_pack_len
            cells = e.u_pack_len * Int(NG) * e.v_pack_len
            w_max = max(w_max, cells)
            append!(unpack_host, Int32[
                bid_set[e.dst_b_id], Int32(e.dst_fid), Int32(db.Nx), Int32(db.Ny), Int32(db.Nz),
                Int32(e.u_pack_start), Int32(e.u_pack_len), Int32(e.v_pack_start), Int32(e.v_pack_len),
                Int32(e.transform_code), cell_offsets[e.src_slot], Int32(u_src),
            ])
        end
        push!(wave_specs, (Int32(w_off), Int32(length(w_entries)), Int32(cld(w_max, 128))))
        w_off += length(w_entries)
    end

    return (
        full_range=true,
        block_ids=block_ids,
        n_entries=Int32(length(plan_entries)),
        total_pack_cells=total_pack_cells,
        pack_max_blocks=Int32(cld(max_pack_cells, 128)),
        pack_meta=GPUArray(pack_host),
        unpack_meta=GPUArray(unpack_host),
        wave_specs=wave_specs,
        buf_box=Any[nothing],
    )
end

function _launch_local_ghost_batch!(
    batch_plan, blocks, target_field_name::Symbol, NV::Int, target_arrays, transport,
)
    batch_plan === nothing && return false
    arr_list = [target_arrays === nothing ?
        getproperty(blocks[bid], target_field_name) : target_arrays[bid]
        for bid in batch_plan.block_ids]
    first_arr = arr_list[1]
    first_arr isa GPUArray && ndims(first_arr) == 4 && eltype(first_arr) === FT || return false
    first_type = typeof(first_arr)
    for (idx, arr) in enumerate(arr_list)
        typeof(arr) === first_type || return false
        b = blocks[batch_plan.block_ids[idx]]
        size(arr, 1) == b.Nx + 2 * NG && size(arr, 2) == b.Ny + 2 * NG &&
            size(arr, 3) == b.Nz + 2 * NG && size(arr, 4) >= NV || return false
    end
    arrs_tuple = Tuple(arr_list)
    nv32 = Int32(NV)
    th = (Int32(128), Int32(1), Int32(1))
    if !batch_plan.full_range
        nb = (batch_plan.direct_max_blocks, batch_plan.n_entries, Int32(1))
        @gpu_launch threads=th blocks=nb ghost_face_direct_batch!(arrs_tuple, batch_plan.direct_meta, nv32)
        return true
    end
    need_elems = batch_plan.total_pack_cells * NV
    box = batch_plan.buf_box
    if box[1] === nothing || length(box[1]) < need_elems
        box[1] = gpu_zeros(FT, max(need_elems, 1))
    end
    buf_flat = box[1]
    Simflow.assert_transport_reusable!(buf_flat; access=:ordered,
        context=(operation=:structured_interblock_staging, field=target_field_name))
    Simflow.set_transport_reuse_resources!(transport; ordered_refs=buf_flat)
    nb_pack = (batch_plan.pack_max_blocks, batch_plan.n_entries, Int32(1))
    @gpu_launch threads=th blocks=nb_pack ghost_face_pack_batch!(buf_flat, arrs_tuple, batch_plan.pack_meta, nv32)
    for (w_off, w_len, w_blocks) in batch_plan.wave_specs
        nb_unp = (w_blocks, w_len, Int32(1))
        @gpu_launch threads=th blocks=nb_unp ghost_face_unpack_batch!(arrs_tuple, buf_flat, batch_plan.unpack_meta, w_off, nv32)
    end
    return true
end

function copy_ghost_face!(blocks, connectivity, Block_Nprocs, rank_offsets, Nx_b, Ny_b, Nz_b, 
                          target_field_name::Symbol, NV::Int, pool::GhostBufferPool;
                          full_range::Bool=false, delta_mode::Bool=false,
                          target_arrays=nothing)
    comm = MPI.COMM_WORLD
    tag_ub = _structured_mpi_tag_ub(comm)
    Simflow.assert_transport_communicator_reusable!(comm;
        context=(operation=:structured_interblock,field=target_field_name))
    Simflow.assert_transport_reusable!((pool.gpu_pack_slots,pool.gpu_unpack_slots);access=:ordered,
        context=(operation=:structured_interblock_staging,field=target_field_name))
    world_rank = MPI.Comm_rank(comm)
    world_size = MPI.Comm_size(comm)

    use_gpu_aware = (@isdefined(gpu_aware_mpi) && gpu_aware_mpi) &&
        !(isdefined(@__MODULE__, :USE_CPU) && getfield(@__MODULE__, :USE_CPU))
    reqs_send = MPI.Request[]
    reqs_recv = MPI.Request[]
    local_entry_idxs = Int[]
    remote_pack_jobs = Tuple{Int, Int}[]
    remote_entry_idxs = Int[]
    remote_n_elems = Int[]
    transport = Simflow.begin_transport!(comm; requests=(reqs_send,reqs_recv),
        buffer_refs=(blocks,pool,local_entry_idxs,remote_pack_jobs,remote_entry_idxs,target_arrays),
        mode=use_gpu_aware ? :gpu_aware_interblock : :host_staged_interblock, device_required=true,
        context=(operation=:structured_interblock,field=target_field_name,full_range=full_range,delta_mode=delta_mode))
    Simflow.set_transport_reuse_resources!(transport;
        ordered_refs=(pool.gpu_pack_slots,pool.gpu_unpack_slots))
    
    try
    function _build_slot_plan()
        slot_map = Dict{Tuple{Int,Int,Int}, Int}()
        _temp_slot = 0
        for conn_key in pool.sorted_keys
            _d_b, _d_f = conn_key
            if !haskey(blocks, _d_b); continue; end
            _conn = connectivity[conn_key]
            _s_b = _conn.src_b
            _px_d, _py_d, _pz_d = Block_Nprocs[_d_b + 1]
            _my_rank_local = world_rank - rank_offsets[_d_b + 1]
            _rx_d = _my_rank_local ÷ (_py_d * _pz_d)
            _ry_d = (_my_rank_local ÷ _pz_d) % _py_d
            _rz_d = _my_rank_local % _pz_d
            if _d_f == 1 && _rx_d != 0; continue; end
            if _d_f == 2 && _rx_d != _px_d - 1; continue; end
            if _d_f == 3 && _ry_d != 0; continue; end
            if _d_f == 4 && _ry_d != _py_d - 1; continue; end
            if _d_f == 5 && _rz_d != 0; continue; end
            if _d_f == 6 && _rz_d != _pz_d - 1; continue; end

            _u_d_s, _u_d_e, _v_d_s, _v_d_e, _V_d = _get_face_uv_extents(
                _d_f, _rx_d, _ry_d, _rz_d, _px_d, _py_d, _pz_d, Nx_b[_d_b+1], Ny_b[_d_b+1], Nz_b[_d_b+1])
            _px_s, _py_s, _pz_s = Block_Nprocs[_s_b + 1]

            for _r_s in 0:(_px_s * _py_s * _pz_s - 1)
                _sx = _r_s ÷ (_py_s * _pz_s); _sy = (_r_s ÷ _pz_s) % _py_s; _sz = _r_s % _pz_s
                _s_f = _conn.src_f
                if _s_f == 1 && _sx != 0; continue; end
                if _s_f == 2 && _sx != _px_s - 1; continue; end
                if _s_f == 3 && _sy != 0; continue; end
                if _s_f == 4 && _sy != _py_s - 1; continue; end
                if _s_f == 5 && _sz != 0; continue; end
                if _s_f == 6 && _sz != _pz_s - 1; continue; end

                _source_ranges = (
                    _nonuniform_extent(_sx, _px_s, Nx_b[_s_b+1]),
                    _nonuniform_extent(_sy, _py_s, Ny_b[_s_b+1]),
                    _nonuniform_extent(_sz, _pz_s, Nz_b[_s_b+1]),
                )
                _mapped = structured_map_face_extent(
                    structured_inverse_face_transform(_conn.transform), _source_ranges,
                    (Nx_b[_s_b+1], Ny_b[_s_b+1], Nz_b[_s_b+1]),
                )
                _u_i_s = max(_u_d_s, _mapped[1][1]); _u_i_e = min(_u_d_e, _mapped[1][2])
                _v_i_s = max(_v_d_s, _mapped[2][1]); _v_i_e = min(_v_d_e, _mapped[2][2])
                if _u_i_s <= _u_i_e && _v_i_s <= _v_i_e
                    _temp_slot += 1
                    _src_rank_g = rank_offsets[_s_b + 1] + _r_s
                    slot_map[(_d_b, _d_f, _src_rank_g)] = _temp_slot
                end
            end
        end

        plan_entries = @NamedTuple{
            slot::Int, dst_b_id::Int, dst_fid::Int, src_b_id::Int, src_fid::Int,
            nyp::Int, nzp::Int, is_cross_type::Bool, transform_code::Int,
            src_is_local::Bool, src_slot::Int, src_rank_global::Int,
            tag_send::Int, tag_recv::Int, use_delta::Bool,
            u_pack_start::Int, u_pack_len::Int, v_pack_start::Int, v_pack_len::Int,
            sub_regions::Vector{Tuple{Int,Int,Int,Int}},
        }[]

        slot = 0
        for conn_key in pool.sorted_keys
            dst_b_id, dst_fid = conn_key
            if !haskey(blocks, dst_b_id); continue; end
            conn = connectivity[conn_key]
            src_b_id, src_fid = conn.src_b, conn.src_f
            transform_code = Int(structured_face_transform_code(structured_inverse_face_transform(conn.transform)))
            dst_b = blocks[dst_b_id]
            nyp = Int(dst_b.Ny); nzp = Int(dst_b.Nz)

            my_local_rank = world_rank - rank_offsets[dst_b_id + 1]
            px_d, py_d, pz_d = Block_Nprocs[dst_b_id + 1]
            rx_d = my_local_rank ÷ (py_d * pz_d)
            ry_d = (my_local_rank ÷ pz_d) % py_d
            rz_d = my_local_rank % pz_d
            if dst_fid == 1 && rx_d != 0; continue; end
            if dst_fid == 2 && rx_d != px_d - 1; continue; end
            if dst_fid == 3 && ry_d != 0; continue; end
            if dst_fid == 4 && ry_d != py_d - 1; continue; end
            if dst_fid == 5 && rz_d != 0; continue; end
            if dst_fid == 6 && rz_d != pz_d - 1; continue; end

            u_d_s, u_d_e, v_d_s, v_d_e, V_tot_d = _get_face_uv_extents(
                dst_fid, rx_d, ry_d, rz_d, px_d, py_d, pz_d, Nx_b[dst_b_id+1], Ny_b[dst_b_id+1], Nz_b[dst_b_id+1])
            px_s, py_s, pz_s = Block_Nprocs[src_b_id + 1]
            is_cross_type = _validate_face_transform(
                src_fid, dst_fid, conn.transform,
            )

            for rank_s in 0:(px_s * py_s * pz_s - 1)
                sx = rank_s ÷ (py_s * pz_s)
                sy = (rank_s ÷ pz_s) % py_s
                sz = rank_s % pz_s
                if src_fid == 1 && sx != 0; continue; end
                if src_fid == 2 && sx != px_s - 1; continue; end
                if src_fid == 3 && sy != 0; continue; end
                if src_fid == 4 && sy != py_s - 1; continue; end
                if src_fid == 5 && sz != 0; continue; end
                if src_fid == 6 && sz != pz_s - 1; continue; end
                source_ranges = (
                    _nonuniform_extent(sx, px_s, Nx_b[src_b_id+1]),
                    _nonuniform_extent(sy, py_s, Ny_b[src_b_id+1]),
                    _nonuniform_extent(sz, pz_s, Nz_b[src_b_id+1]),
                )
                mapped = structured_map_face_extent(
                    structured_inverse_face_transform(conn.transform), source_ranges,
                    (Nx_b[src_b_id+1], Ny_b[src_b_id+1], Nz_b[src_b_id+1]),
                )
                u_int_s = max(u_d_s, mapped[1][1]); u_int_e = min(u_d_e, mapped[1][2])
                v_int_s = max(v_d_s, mapped[2][1]); v_int_e = min(v_d_e, mapped[2][2])

                if u_int_s <= u_int_e && v_int_s <= v_int_e
                    slot += 1
                    src_rank_global = Int(rank_offsets[src_b_id + 1] + rank_s)
                    tag_send = Int(_checked_ghost_face_tag(dst_b_id, dst_fid, tag_ub))
                    tag_recv = Int(_checked_ghost_face_tag(src_b_id, src_fid, tag_ub))
                    local_u_dst_s = u_int_s - u_d_s + 1
                    local_u_dst_e = u_int_e - u_d_s + 1
                    local_v_dst_s = v_int_s - v_d_s + 1
                    local_v_dst_e = v_int_e - v_d_s + 1
                    u_pack_start, u_pack_end, u_pack_len, v_pack_start, v_pack_len =
                        _ghost_face_pack_ranges(
                            full_range, transform_code, local_u_dst_s, local_u_dst_e,
                            local_v_dst_s, local_v_dst_e, v_int_s, v_int_e, V_tot_d,
                        )

                    # Check if src block is local (on the same rank).  In standard
                    # rank-split mode `Block_to_rank[src]` is only the first rank of
                    # the block, not an ownership predicate for every subrank.  Only
                    # use that fallback for unsplit/multi-block-per-rank blocks.
                    src_is_local = (haskey(blocks, src_b_id) && world_rank == src_rank_global)
                    if !src_is_local && @isdefined(Block_to_rank) && prod(Block_Nprocs[src_b_id + 1]) == 1
                        src_is_local = (Block_to_rank[src_b_id + 1] == world_rank && haskey(blocks, src_b_id))
                    end
                    src_slot = src_is_local ? slot_map[(src_b_id, src_fid, world_rank)] : 0

                    use_delta = (!src_is_local || (@isdefined(USE_CPU) && USE_CPU)) &&
                                delta_mode && full_range && !is_cross_type && transform_code == 0
                    sub_regions = Tuple{Int,Int,Int,Int}[]
                    if use_delta
                        has_v_bottom = (v_int_s == 1)
                        has_v_top    = (v_int_e == V_tot_d)
                        v_real_start = local_v_dst_s + NG
                        v_real_len   = local_v_dst_e - local_v_dst_s + 1
                        ng = NG
                        if has_v_bottom
                            push!(sub_regions, (Int(u_pack_start), Int(u_pack_len), Int(local_v_dst_s), Int(ng)))
                        end
                        if has_v_top
                            push!(sub_regions, (Int(u_pack_start), Int(u_pack_len), Int(local_v_dst_e + ng + 1), Int(ng)))
                        end
                        push!(sub_regions, (Int(u_pack_start), Int(ng), Int(v_real_start), Int(v_real_len)))
                        push!(sub_regions, (Int(u_pack_end - ng + 1), Int(ng), Int(v_real_start), Int(v_real_len)))
                    end
                    push!(plan_entries, (;
                        slot=Int(slot), dst_b_id=Int(dst_b_id), dst_fid=Int(dst_fid),
                        src_b_id=Int(src_b_id), src_fid=Int(src_fid),
                        nyp, nzp, is_cross_type=Bool(is_cross_type), transform_code,
                        src_is_local, src_slot=Int(src_slot), src_rank_global,
                        tag_send, tag_recv, use_delta,
                        u_pack_start=Int(u_pack_start), u_pack_len=Int(u_pack_len),
                        v_pack_start=Int(v_pack_start), v_pack_len=Int(v_pack_len),
                        sub_regions,
                    ))
                end
            end
        end
        return (entries=plan_entries, batch=_build_local_ghost_batch_plan(blocks, plan_entries, full_range))
    end

    has_cache = hasproperty(pool, :plan_cache)
    cached_plan = has_cache ?
        get!(pool.plan_cache, (full_range, delta_mode, Int(world_rank), Int(tag_ub))) do
            _build_slot_plan()
        end : _build_slot_plan()
    slot_plan = cached_plan isa NamedTuple ? cached_plan.entries : cached_plan
    batch_plan = cached_plan isa NamedTuple ? cached_plan.batch : nothing

    if !(@isdefined(USE_CPU) && USE_CPU) && batch_plan !== nothing &&
       _launch_local_ghost_batch!(batch_plan, blocks, target_field_name, NV, target_arrays, transport)
        Simflow.assert_transport_reusable!((pool.cpu_send, pool.cpu_recv); access=:host,
            context=(operation=:structured_interblock_host_staging, field=target_field_name))
        Simflow.set_transport_reuse_resources!(transport; mpi_refs=(), reader_refs=())
        Simflow.mark_transport_posted!(transport)
        Simflow.mark_transport_mpi_complete!(transport)
        return Simflow.mark_transport_device_enqueued!(transport; stream=:default)
    end

    entry_arrays = Vector{Any}(undef, length(slot_plan))
    for (idx, entry) in enumerate(slot_plan)
        dst_array = target_arrays === nothing ?
            getproperty(blocks[entry.dst_b_id], target_field_name) : target_arrays[entry.dst_b_id]
        entry_arrays[idx] = dst_array
        slot = entry.slot
        if entry.use_delta
            compact_offset = 0
            for (us, ul, vs, vl) in entry.sub_regions
                shape = (ul, Int(NG), vl, NV)
                n = prod(shape)
                gpu_buf = reshape(@view(pool.gpu_pack_slots[slot][compact_offset+1:compact_offset+n]), shape)
                th = _ghost_face_launch_threads(ul, shape[2], shape[3])
                nb_k = (cld(ul, th[1]), cld(shape[2], th[2]), cld(shape[3], th[3]))
                @gpu_launch threads=th blocks=nb_k ghost_face_pack!(gpu_buf, dst_array,
                    Int32(entry.dst_fid), Int32(entry.nyp), Int32(entry.nzp), Int32(NV),
                    Int32(us), Int32(ul), Int32(vs), Int32(vl))
                compact_offset += n
            end
            n_elems = compact_offset
        else
            pack_shape = (entry.u_pack_len, Int(NG), entry.v_pack_len, NV)
            n_elems = prod(pack_shape)
            gpu_buf = reshape(@view(pool.gpu_pack_slots[slot][1:n_elems]), pack_shape)
            th = _ghost_face_launch_threads(entry.u_pack_len, pack_shape[2], pack_shape[3])
            nb_k = (cld(entry.u_pack_len, th[1]), cld(pack_shape[2], th[2]), cld(pack_shape[3], th[3]))
            @gpu_launch threads=th blocks=nb_k ghost_face_pack!(gpu_buf, dst_array,
                Int32(entry.dst_fid), Int32(entry.nyp), Int32(entry.nzp), Int32(NV),
                Int32(entry.u_pack_start), Int32(entry.u_pack_len),
                Int32(entry.v_pack_start), Int32(entry.v_pack_len))
        end

        if entry.src_is_local
            push!(local_entry_idxs, idx)
        else
            push!(remote_pack_jobs, (slot, n_elems))
            push!(remote_entry_idxs, idx)
            push!(remote_n_elems, n_elems)
        end
    end

    function _launch_unpack_entry!(slot_bufs, entry, dst_arr, is_local::Bool)
        uslot = is_local ? entry.src_slot : entry.slot
        if entry.use_delta
            offset = 0
            for (us_r, ul_r, vs_r, vl_r) in entry.sub_regions
                shape = (ul_r, Int(NG), vl_r, NV)
                n = prod(shape)
                source_shape = (entry.transform_code & 1) != 0 ?
                    (shape[3], shape[2], shape[1], shape[4]) : shape
                gpu_buf = reshape(@view(slot_bufs[uslot][offset+1:offset+n]), source_shape)
                th = _ghost_face_launch_threads(ul_r, Int(NG), vl_r)
                nb_k = (cld(ul_r, th[1]), cld(Int(NG), th[2]), cld(vl_r, th[3]))
                @gpu_launch threads=th blocks=nb_k ghost_face_unpack!(dst_arr, gpu_buf,
                    Int32(entry.dst_fid), Int32(entry.src_fid), Int32(entry.nyp), Int32(entry.nzp), Int32(NV),
                    entry.is_cross_type, entry.transform_code,
                    Int32(us_r), Int32(ul_r), Int32(vs_r), Int32(vl_r))
                offset += n
            end
        else
            recv_shape = (entry.u_pack_len, Int(NG), entry.v_pack_len, NV)
            n = prod(recv_shape)
            source_shape = (entry.transform_code & 1) != 0 ?
                (recv_shape[3], recv_shape[2], recv_shape[1], recv_shape[4]) : recv_shape
            gpu_buf = reshape(@view(slot_bufs[uslot][1:n]), source_shape)
            th = _ghost_face_launch_threads(entry.u_pack_len, Int(NG), entry.v_pack_len)
            nb_k = (cld(entry.u_pack_len, th[1]), cld(Int(NG), th[2]), cld(entry.v_pack_len, th[3]))
            @gpu_launch threads=th blocks=nb_k ghost_face_unpack!(dst_arr, gpu_buf,
                Int32(entry.dst_fid), Int32(entry.src_fid), Int32(entry.nyp), Int32(entry.nzp), Int32(NV),
                entry.is_cross_type, entry.transform_code,
                Int32(entry.u_pack_start), Int32(entry.u_pack_len),
                Int32(entry.v_pack_start), Int32(entry.v_pack_len))
        end
    end

    # When full_range=true mixes local and remote exchanges on a shared block,
    # diagonal j-k corner ghosts depend on deterministic ascending slot order
    # so rank-partitioned execution matches single-rank overlap precedence.
    defer_local_unpack = full_range && !isempty(local_entry_idxs) && !isempty(remote_entry_idxs)

    cstream = hasproperty(pool, :comm_stream) ? pool.comm_stream : nothing
    pack_ev = hasproperty(pool, :pack_event) ? pool.pack_event : nothing
    dma_ev = hasproperty(pool, :dma_event) ? pool.dma_event : nothing
    h2d_ev = (hasproperty(pool, :h2d_event) && pool.h2d_event !== nothing) ? pool.h2d_event : dma_ev
    use_async_dma = !use_gpu_aware &&
        !(isdefined(@__MODULE__, :USE_CPU) && getfield(@__MODULE__, :USE_CPU)) &&
        cstream !== nothing && pack_ev !== nothing && dma_ev !== nothing &&
        isdefined(@__MODULE__, :gpu_copy_d2h_async!) &&
        isdefined(@__MODULE__, :gpu_copy_h2d_async!) &&
        isdefined(@__MODULE__, :gpu_event_record!) &&
        isdefined(@__MODULE__, :gpu_event_sync!) &&
        isdefined(@__MODULE__, :gpu_stream_wait_event!) &&
        isdefined(@__MODULE__, :gpu_stream)
    use_default_stream_async = !use_gpu_aware && !use_async_dma &&
        !(isdefined(@__MODULE__, :USE_CPU) && getfield(@__MODULE__, :USE_CPU)) &&
        isdefined(@__MODULE__, :gpu_copy_d2h_async!) &&
        isdefined(@__MODULE__, :gpu_copy_h2d_async!)

    # ── Synchronize packs & stage D2H for remote slots ──
    local_unpacked_early = false
    if length(remote_pack_jobs) > 0
        if use_gpu_aware
            gpu_sync()
            Simflow.mark_transport_synchronized!(; stream=:default)
        elseif use_async_dma
            gpu_event_record!(pack_ev)
            gpu_stream_wait_event!(cstream, pack_ev)
            if !defer_local_unpack && !isempty(local_entry_idxs)
                for idx in local_entry_idxs
                    _launch_unpack_entry!(pool.gpu_pack_slots, slot_plan[idx], entry_arrays[idx], true)
                end
                local_unpacked_early = true
            end
            Simflow.assert_transport_reusable!(pool.cpu_send; access=:host,
                context=(operation=:structured_interblock_host_staging, field=target_field_name))
            for (s, ne) in remote_pack_jobs
                gpu_copy_d2h_async!(pool.cpu_send[s], 1, pool.gpu_pack_slots[s], 1, ne; stream=cstream)
            end
            gpu_event_record!(dma_ev, cstream)
            gpu_event_sync!(dma_ev)
            # Waiting on `dma_ev` proves `pack_ev` (all prior default-stream work
            # up to the pack boundary, including any prior batch's H2D+unpack) completed.
            Simflow.mark_transport_synchronized!(; stream=:default)
        elseif use_default_stream_async
            Simflow.assert_transport_reusable!(pool.cpu_send; access=:host,
                context=(operation=:structured_interblock_host_staging, field=target_field_name))
            for (s, ne) in remote_pack_jobs
                gpu_copy_d2h_async!(pool.cpu_send[s], 1, pool.gpu_pack_slots[s], 1, ne; stream=nothing)
            end
            gpu_sync()
            Simflow.mark_transport_synchronized!(; stream=:default)
        else
            gpu_sync()
            Simflow.mark_transport_synchronized!(; stream=:default)
        end
    end
    if !use_gpu_aware
        Simflow.assert_transport_reusable!((pool.cpu_send,pool.cpu_recv);access=:host,
            context=(operation=:structured_interblock_host_staging,field=target_field_name))
    end
    # Only remote jobs hand staging buffers to MPI/H2D. Local and zero-job calls
    # still keep the ordered device staging borrow and both reuse guards, but
    # must not invent a host reader that an unexecuted H2D would need to finish.
    Simflow.set_transport_reuse_resources!(transport;
        mpi_refs=isempty(remote_entry_idxs) ? () :
            (use_gpu_aware ? (pool.gpu_pack_slots, pool.gpu_unpack_slots) : (pool.cpu_send, pool.cpu_recv)),
        reader_refs=(use_gpu_aware || isempty(remote_entry_idxs)) ? () : (pool.cpu_recv,))

    # ── Method A: Launch local unpack kernels directly from gpu_pack_slots ──
    if !local_unpacked_early && !defer_local_unpack
        for idx in local_entry_idxs
            _launch_unpack_entry!(pool.gpu_pack_slots, slot_plan[idx], entry_arrays[idx], true)
        end
    end

    # ── Per-slot D2H for remote slots (sync fallback when async DMA inactive) ──
    if !use_gpu_aware && !use_async_dma && !use_default_stream_async && length(remote_pack_jobs) > 0
        for (s, ne) in remote_pack_jobs
            copyto!(pool.cpu_send[s], 1, pool.gpu_pack_slots[s], 1, ne)
        end
    end

    # ── Issue MPI sends/receives ──
    for (rpos, idx) in enumerate(remote_entry_idxs)
        entry = slot_plan[idx]
        ne = remote_n_elems[rpos]
        if use_gpu_aware
            send_buf = _ghost_face_mpi_buf(pool.gpu_pack_slots[entry.slot], ne)
            recv_buf = _ghost_face_mpi_buf(pool.gpu_unpack_slots[entry.slot], ne)
            push!(reqs_send, MPI.Isend(send_buf, comm; dest=entry.src_rank_global, tag=entry.tag_send))
            push!(reqs_recv, MPI.Irecv!(recv_buf, comm; source=entry.src_rank_global, tag=entry.tag_recv))
        else
            cpu_send_flat = @view pool.cpu_send[entry.slot][1:ne]
            cpu_recv_flat = @view pool.cpu_recv[entry.slot][1:ne]
            push!(reqs_send, MPI.Isend(cpu_send_flat, comm; dest=entry.src_rank_global, tag=entry.tag_send))
            push!(reqs_recv, MPI.Irecv!(cpu_recv_flat, comm; source=entry.src_rank_global, tag=entry.tag_recv))
        end
    end

    Simflow.mark_transport_posted!(transport)
    isempty(reqs_send) && Simflow.mark_transport_mpi_complete!(transport)
    if length(reqs_send) > 0 || length(local_entry_idxs) > 0
        if length(reqs_send) > 0
            MPI.Waitall(reqs_send)
            MPI.Waitall(reqs_recv)
            Simflow.mark_transport_mpi_complete!(transport)
        end

        # ── Per-slot H2D + unpack for remote (and any deferred local) slots ──
        if length(remote_entry_idxs) > 0
            if use_gpu_aware
                # Data landed directly in pool.gpu_unpack_slots via GPU-aware MPI.
            elseif use_async_dma
                for (rpos, idx) in enumerate(remote_entry_idxs)
                    entry = slot_plan[idx]
                    nr = remote_n_elems[rpos]
                    gpu_copy_h2d_async!(pool.gpu_unpack_slots[entry.slot], 1, pool.cpu_recv[entry.slot], 1, nr; stream=cstream)
                end
                gpu_event_record!(h2d_ev, cstream)
                gpu_stream_wait_event!(gpu_stream(), h2d_ev)
            elseif use_default_stream_async
                for (rpos, idx) in enumerate(remote_entry_idxs)
                    entry = slot_plan[idx]
                    nr = remote_n_elems[rpos]
                    gpu_copy_h2d_async!(pool.gpu_unpack_slots[entry.slot], 1, pool.cpu_recv[entry.slot], 1, nr; stream=nothing)
                end
            else
                for (rpos, idx) in enumerate(remote_entry_idxs)
                    entry = slot_plan[idx]
                    nr = remote_n_elems[rpos]
                    copyto!(pool.gpu_unpack_slots[entry.slot], 1, pool.cpu_recv[entry.slot], 1, nr)
                end
            end

            if defer_local_unpack
                li = 1; n_loc = length(local_entry_idxs)
                ri = 1; n_rem = length(remote_entry_idxs)
                while li <= n_loc || ri <= n_rem
                    if ri > n_rem || (li <= n_loc && slot_plan[local_entry_idxs[li]].slot < slot_plan[remote_entry_idxs[ri]].slot)
                        idx = local_entry_idxs[li]
                        _launch_unpack_entry!(pool.gpu_pack_slots, slot_plan[idx], entry_arrays[idx], true)
                        li += 1
                    else
                        idx = remote_entry_idxs[ri]
                        _launch_unpack_entry!(pool.gpu_unpack_slots, slot_plan[idx], entry_arrays[idx], false)
                        ri += 1
                    end
                end
            else
                for idx in remote_entry_idxs
                    _launch_unpack_entry!(pool.gpu_unpack_slots, slot_plan[idx], entry_arrays[idx], false)
                end
            end
        end
    end
    Simflow.mark_transport_device_enqueued!(transport;stream=:default)
    catch error
        Simflow.retain_failed_transport!(comm,(reqs_send,reqs_recv),
            (blocks,pool,local_entry_idxs,remote_pack_jobs,remote_entry_idxs,target_arrays,
             pool.cpu_send,pool.cpu_recv,pool.gpu_pack_slots,pool.gpu_unpack_slots),error;
            context=(operation=:structured_interblock,field=target_field_name))
        rethrow()
    end
end


