# Sparse physical-space 2nd-order WLSQ patch topology, geometry precomputation,
# and zero-allocation-per-step interblock / MPI exchange planning.

const WLSQ_MPI_TAG_BASE = 28000
const WLSQ_VENKAT_K = 5.0

"""
Device buffers and precomputed 3x3 inverse WLSQ stencils for a single local block.
Only allocated when the block owns at least one active patch cell or face.
"""
struct StructuredWLSQBlockPatch
    bid::Int
    n_vars::Int
    n_cells::Int
    n_ghost_slots::Int
    n_faces::Int
    cell_i::GPUArray{Int32, 1}
    cell_j::GPUArray{Int32, 1}
    cell_k::GPUArray{Int32, 1}
    cell_wx::GPUArray{FT, 2}
    cell_wy::GPUArray{FT, 2}
    cell_wz::GPUArray{FT, 2}
    cell_fx::GPUArray{FT, 2}
    cell_fy::GPUArray{FT, 2}
    cell_fz::GPUArray{FT, 2}
    cell_eps2_geom::GPUArray{FT, 1}
    grad::GPUArray{FT, 3}
    lim::GPUArray{FT, 2}
    face_axis::GPUArray{Int8, 1}
    face_i::GPUArray{Int32, 1}
    face_j::GPUArray{Int32, 1}
    face_k::GPUArray{Int32, 1}
    face_L_slot::GPUArray{Int32, 1}
    face_R_slot::GPUArray{Int32, 1}
    face_rLx::GPUArray{FT, 1}
    face_rLy::GPUArray{FT, 1}
    face_rLz::GPUArray{FT, 1}
    face_rRx::GPUArray{FT, 1}
    face_rRy::GPUArray{FT, 1}
    face_rRz::GPUArray{FT, 1}
    face_dLRx::GPUArray{FT, 1}
    face_dLRy::GPUArray{FT, 1}
    face_dLRz::GPUArray{FT, 1}
    face_wL::GPUArray{FT, 1}
    face_is_seam::GPUArray{Bool, 1}
end

"""Same-rank slot gather-scatter copy for local multi-block or periodic wraps."""
struct StructuredWLSQExchangeLocalCopy
    src_bid::Int
    dst_bid::Int
    src_slots::GPUArray{Int32, 1}
    dst_slots::GPUArray{Int32, 1}
end

"""Mapping between one local block's slots and positions inside an MPI flat buffer."""
struct StructuredWLSQChannelGroup
    bid::Int
    slots::GPUArray{Int32, 1}
    msg_indices::GPUArray{Int32, 1}
end

"""Pre-grouped peer MPI send/recv channel for sparse `(grad, lim)` exchange."""
struct StructuredWLSQMPIChannel
    peer_rank::Int
    is_precursor::Bool
    n_send_items::Int
    send_groups::Vector{StructuredWLSQChannelGroup}
    send_buf_d::GPUArray{FT, 1}
    send_buf_h::Vector{FT}
    n_recv_items::Int
    recv_groups::Vector{StructuredWLSQChannelGroup}
    recv_buf_d::GPUArray{FT, 1}
    recv_buf_h::Vector{FT}
end

"""Solver-wide sparse WLSQ patch plan stored on StructuredCommunicationResources."""
struct StructuredWLSQPatchPlan
    active::Bool
    n_vars::Int
    blocks::Dict{Int, StructuredWLSQBlockPatch}
    local_copies::Vector{StructuredWLSQExchangeLocalCopy}
    mpi_channels::Vector{StructuredWLSQMPIChannel}
    wlsq_cell_masks_h::Dict{Int, BitArray{3}}
end

function _wlsq_partition_owner(index::Int, ncell::Int, nprocs::Int)
    base = fld(ncell, nprocs)
    rem_n = mod(ncell, nprocs)
    long_ext = base + 1
    long_cells = rem_n * long_ext
    if index <= long_cells
        coord = fld(index - 1, long_ext)
        local_idx = mod(index - 1, long_ext) + 1
    else
        shifted = index - long_cells - 1
        coord = rem_n + fld(shifted, base)
        local_idx = mod(shifted, base) + 1
    end
    return coord, local_idx
end

function _wlsq_resolve_ghost_cell(
    bid::Int,
    gi::Int, gj::Int, gk::Int,
    Nx_b, Ny_b, Nz_b,
    Block_Nprocs, rank_offsets,
    face_bc, connectivity, NG_val::Int,
)
    State = Tuple{Int, NTuple{3, Int}, Int}
    queue = State[(bid, (gi, gj, gk), 0)]
    visited = Set{Tuple{Int, NTuple{3, Int}}}()

    while !isempty(queue)
        cur_b, cur_idx, depth = popfirst!(queue)
        key = (cur_b, cur_idx)
        key in visited && continue
        push!(visited, key)
        depth <= 8 || continue

        dims = (Int(Nx_b[cur_b + 1]), Int(Ny_b[cur_b + 1]), Int(Nz_b[cur_b + 1]))
        if 1 <= cur_idx[1] <= dims[1] && 1 <= cur_idx[2] <= dims[2] && 1 <= cur_idx[3] <= dims[3]
            layout = Block_Nprocs[cur_b + 1]
            rx, li = _wlsq_partition_owner(cur_idx[1], dims[1], Int(layout[1]))
            ry, lj = _wlsq_partition_owner(cur_idx[2], dims[2], Int(layout[2]))
            rz, lk = _wlsq_partition_owner(cur_idx[3], dims[3], Int(layout[3]))
            rank = Int(rank_offsets[cur_b + 1]) + rx * (Int(layout[2]) * Int(layout[3])) + ry * Int(layout[3]) + rz
            return (rank, cur_b, li + NG_val, lj + NG_val, lk + NG_val)
        end

        for axis in 1:3
            val = cur_idx[axis]
            side = val < 1 ? -1 : val > dims[axis] ? 1 : 0
            side == 0 && continue
            fid = side < 0 ? (2 * axis - 1) : (2 * axis)
            bc = Int32(get(face_bc, (cur_b, fid), Int32(-1)))
            if bc == Int32(BC_PERIODIC)
                wrapped = collect(cur_idx)
                wrapped[axis] = mod1(val, dims[axis])
                push!(queue, (cur_b, (wrapped[1], wrapped[2], wrapped[3]), depth + 1))
                break
            elseif bc == Int32(0) && haskey(connectivity, (cur_b, fid))
                conn = connectivity[(cur_b, fid)]
                nb_b = Int(conn.src_b)
                nb_f = Int(conn.src_f)
                nb_dims = (Int(Nx_b[nb_b + 1]), Int(Ny_b[nb_b + 1]), Int(Nz_b[nb_b + 1]))
                tf = structured_inverse_face_transform(conn.transform)
                dest_frame = structured_face_frame(fid)
                src_frame = structured_face_frame(nb_f)
                src_normal_axis = Int(src_frame.normal_axis)
                ghost_layer = side < 0 ? (1 - val) : (val - dims[axis])
                src_idx = zeros(Int, 3)
                for dest_axis in 1:3
                    sv = Int(tf.source_for_destination[dest_axis])
                    sa = abs(sv)
                    if dest_axis == Int(dest_frame.normal_axis)
                        src_idx[sa] = isodd(nb_f) ? ghost_layer : (nb_dims[sa] - ghost_layer + 1)
                    else
                        tval = cur_idx[dest_axis]
                        src_idx[sa] = sv < 0 ? (nb_dims[sa] - tval + 1) : tval
                    end
                end
                push!(queue, (nb_b, (src_idx[1], src_idx[2], src_idx[3]), depth + 1))
                break
            else
                return nothing
            end
        end
    end
    return nothing
end

@inline function _wlsq_cell_centroid(xh, yh, zh, i::Int, j::Int, k::Int)
    xc = 0.0; yc = 0.0; zc = 0.0
    @inbounds for dk in 0:1, dj in 0:1, di in 0:1
        xc += Float64(xh[i + di, j + dj, k + dk])
        yc += Float64(yh[i + di, j + dj, k + dk])
        zc += Float64(zh[i + di, j + dj, k + dk])
    end
    return 0.125 * xc, 0.125 * yc, 0.125 * zc
end

@inline function _wlsq_face_center(xh, yh, zh, axis::Int, i::Int, j::Int, k::Int)
    xf = 0.0; yf = 0.0; zf = 0.0
    if axis == 1
        @inbounds for dk in 0:1, dj in 0:1
            xf += Float64(xh[i + 1, j + dj, k + dk])
            yf += Float64(yh[i + 1, j + dj, k + dk])
            zf += Float64(zh[i + 1, j + dj, k + dk])
        end
    elseif axis == 2
        @inbounds for dk in 0:1, di in 0:1
            xf += Float64(xh[i + di, j + 1, k + dk])
            yf += Float64(yh[i + di, j + 1, k + dk])
            zf += Float64(zh[i + di, j + 1, k + dk])
        end
    else
        @inbounds for dj in 0:1, di in 0:1
            xf += Float64(xh[i + di, j + dj, k + 1])
            yf += Float64(yh[i + di, j + dj, k + 1])
            zf += Float64(zh[i + di, j + dj, k + 1])
        end
    end
    return 0.25 * xf, 0.25 * yf, 0.25 * zf
end

function _compute_wlsq_cell_weights(xh, yh, zh, i::Int, j::Int, k::Int)
    xc, yc, zc = _wlsq_cell_centroid(xh, yh, zh, i, j, k)
    nbr_offsets = ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1))
    face_specs = ((1, i - 1, j, k), (1, i, j, k),
                  (2, i, j - 1, k), (2, i, j, k),
                  (3, i, j, k - 1), (3, i, j, k))

    wx = zeros(Float64, 6)
    wy = zeros(Float64, 6)
    wz = zeros(Float64, 6)
    fx = zeros(Float64, 6)
    fy = zeros(Float64, 6)
    fz = zeros(Float64, 6)

    for m in 1:6
        axis, fi, fj, fk = face_specs[m]
        xf, yf, zf = _wlsq_face_center(xh, yh, zh, axis, fi, fj, fk)
        fx[m] = xf - xc
        fy[m] = yf - yc
        fz[m] = zf - zc
    end

    dx = zeros(Float64, 6)
    dy = zeros(Float64, 6)
    dz = zeros(Float64, 6)
    wt = zeros(Float64, 6)
    h_min = Inf
    g11 = 0.0; g12 = 0.0; g13 = 0.0
    g22 = 0.0; g23 = 0.0; g33 = 0.0

    for m in 1:6
        di, dj, dk = nbr_offsets[m]
        xn, yn, zn = _wlsq_cell_centroid(xh, yh, zh, i + di, j + dj, k + dk)
        vx = xn - xc; vy = yn - yc; vz = zn - zc
        d2 = vx * vx + vy * vy + vz * vz
        if !(isfinite(d2) && d2 > 1e-30 && isfinite(fx[m]) && isfinite(fy[m]) && isfinite(fz[m]))
            return wx, wy, wz, fx, fy, fz, 1.0
        end
        d = sqrt(d2)
        d < h_min && (h_min = d)
        w = 1.0 / d2
        dx[m] = vx; dy[m] = vy; dz[m] = vz; wt[m] = w
        g11 += w * vx * vx; g12 += w * vx * vy; g13 += w * vx * vz
        g22 += w * vy * vy; g23 += w * vy * vz; g33 += w * vz * vz
    end

    eps2_geom = (WLSQ_VENKAT_K * h_min)^3
    if !(isfinite(g11) && isfinite(g22) && isfinite(g33) && g11 > 0.0 && g22 > 0.0 && g33 > 0.0)
        return wx, wy, wz, fx, fy, fz, eps2_geom
    end

    s1 = sqrt(g11); s2 = sqrt(g22); s3 = sqrt(g33)
    inv_s1 = 1.0 / s1; inv_s2 = 1.0 / s2; inv_s3 = 1.0 / s3
    a11 = 1.0; a12 = g12 * inv_s1 * inv_s2; a13 = g13 * inv_s1 * inv_s3
    a22 = 1.0; a23 = g23 * inv_s2 * inv_s3; a33 = 1.0

    c11 = a22 * a33 - a23 * a23
    c12 = -(a12 * a33 - a23 * a13)
    c13 = a12 * a23 - a22 * a13
    c22 = a11 * a33 - a13 * a13
    c23 = -(a11 * a23 - a12 * a13)
    c33 = a11 * a22 - a12 * a12
    detA = a11 * c11 + a12 * c12 + a13 * c13
    if !(isfinite(detA) && detA > 1e-10)
        return wx, wy, wz, fx, fy, fz, eps2_geom
    end
    inv_det = 1.0 / detA

    m11 = c11 * inv_det * inv_s1 * inv_s1
    m12 = c12 * inv_det * inv_s1 * inv_s2
    m13 = c13 * inv_det * inv_s1 * inv_s3
    m22 = c22 * inv_det * inv_s2 * inv_s2
    m23 = c23 * inv_det * inv_s2 * inv_s3
    m33 = c33 * inv_det * inv_s3 * inv_s3

    for m in 1:6
        vx = wt[m] * dx[m]; vy = wt[m] * dy[m]; vz = wt[m] * dz[m]
        wx[m] = m11 * vx + m12 * vy + m13 * vz
        wy[m] = m12 * vx + m22 * vy + m23 * vz
        wz[m] = m13 * vx + m23 * vy + m33 * vz
    end
    return wx, wy, wz, fx, fy, fz, eps2_geom
end

@inline function _wlsq_face_is_internal_or_periodic(bc::Int32, r_coord::Int, p_count::Int, is_hi::Bool)
    in_interior_rank = is_hi ? (r_coord < p_count - 1) : (r_coord > 0)
    in_interior_rank && return true
    return bc == Int32(0) || bc == Int32(BC_PERIODIC)
end

function build_structured_wlsq_patch_plan(
    run_state,
    block_ids::Vector{Int},
    face_tiers_by_block::Dict{Int, Dict{Int, Matrix{Int8}}},
    face_bc_map,
    rank_offsets_vec,
    layout_list,
    Nx_vec, Ny_vec, Nz_vec;
    is_precursor::Bool=false,
)
    comm = MPI.COMM_WORLD
    world_rank = MPI.Comm_rank(comm)
    world_size = MPI.Comm_size(comm)
    n_vars = Int(Nprim)
    n_main = Int(run_state.Nblocks)
    sing = run_state.singularity_info

    # Step 1: Flag 1-ring singular cells and candidate patch faces per local block.
    wlsq_cell_masks_h = Dict{Int, BitArray{3}}()
    face_lists = Dict{Int, Vector{Tuple{Int8, Int, Int, Int, Bool}}}()
    local_cells = Dict{Int, Vector{NTuple{3, Int}}}()
    local_cell_slots = Dict{Int, Dict{NTuple{3, Int}, Int32}}()
    ghost_keys = Dict{Int, Vector{Tuple{Int, Int, Int, Int, Int}}}()
    ghost_slots = Dict{Int, Dict{Tuple{Int, Int, Int, Int, Int}, Int32}}()
    ghost_local_coords = Dict{Int, Dict{Tuple{Int, Int, Int, Int, Int}, NTuple{3, Int}}}()
    # Needed peer requests: peer_rank => Vector{(peer_bid, pi, pj, pk)}
    peer_reqs = Dict{Int, Vector{NTuple{4, Int}}}()
    peer_req_seen = Set{Tuple{Int, Int, Int, Int, Int}}()

    @inline function ensure_local_cell!(bid::Int, i::Int, j::Int, k::Int)::Int32
        cmap = get!(local_cell_slots, bid) do
            Dict{NTuple{3, Int}, Int32}()
        end
        key = (i, j, k)
        haskey(cmap, key) && return cmap[key]
        clist = get!(local_cells, bid) do
            NTuple{3, Int}[]
        end
        push!(clist, key)
        slot = Int32(length(clist))
        cmap[key] = slot
        return slot
    end

    @inline function ensure_ghost_slot!(bid::Int, target::Tuple{Int, Int, Int, Int, Int}, gi::Int, gj::Int, gk::Int)::Int32
        gmap = get!(ghost_slots, bid) do
            Dict{Tuple{Int, Int, Int, Int, Int}, Int32}()
        end
        haskey(gmap, target) && return gmap[target]
        glist = get!(ghost_keys, bid) do
            Tuple{Int, Int, Int, Int, Int}[]
        end
        push!(glist, target)
        g_idx = Int32(length(glist))
        gmap[target] = g_idx
        gloc = get!(ghost_local_coords, bid) do
            Dict{Tuple{Int, Int, Int, Int, Int}, NTuple{3, Int}}()
        end
        gloc[target] = (gi, gj, gk)
        prank, pbid, pi, pj, pk = target
        if prank != world_rank
            rk = (prank, pbid, pi, pj, pk)
            if !(rk in peer_req_seen)
                push!(peer_req_seen, rk)
                plist = get!(peer_reqs, prank) do
                    NTuple{4, Int}[]
                end
                push!(plist, (pbid, pi, pj, pk))
            end
        else
            ensure_local_cell!(pbid, pi, pj, pk)
        end
        return g_idx
    end

    for bid in block_ids
        b = run_state.blocks[bid]
        nxp, nyp, nzp = Int(b.Nx), Int(b.Ny), Int(b.Nz)
        ox, oy, oz = Int(b.ox), Int(b.oy), Int(b.oz)
        nx_g = Int(Nx_vec[bid + 1]); ny_g = Int(Ny_vec[bid + 1]); nz_g = Int(Nz_vec[bid + 1])
        layout = layout_list[bid + 1]
        px, py, pz = Int(layout[1]), Int(layout[2]), Int(layout[3])
        rx, ry, rz = Int(b.rx), Int(b.ry), Int(b.rz)

        mask = falses(nxp, nyp, nzp)
        sing_bid = is_precursor ? (bid - n_main + 1) : (bid + 1)
        if sing !== nothing && 1 <= sing_bid <= sing.n_blocks
            for kk in 1:nzp, jj in 1:nyp, ii in 1:nxp
                gi = ox + ii; gj = oy + jj; gk = oz + kk
                near_e = is_near_singularity_edge(sing_bid, gi, gj, gk, 0, nx_g, ny_g, nz_g, sing, 1)
                near_v = is_near_singularity_vertex(sing_bid, gi, gj, gk, 0, nx_g, ny_g, nz_g, sing, 1)
                if near_e || near_v
                    @inbounds mask[ii, jj, kk] = true
                end
            end
        end

        tiers = get(face_tiers_by_block, bid, Dict{Int, Matrix{Int8}}())
        flist = Tuple{Int8, Int, Int, Int, Bool}[]

        # Axis 1 faces: i in NG:(nxp+NG), j in NG+1:nyp+NG, k in NG+1:nzp+NG
        bc_i_lo = Int32(get(face_bc_map, (bid, 1), Int32(-1)))
        bc_i_hi = Int32(get(face_bc_map, (bid, 2), Int32(-1)))
        allow_i_lo = _wlsq_face_is_internal_or_periodic(bc_i_lo, rx, px, false)
        allow_i_hi = _wlsq_face_is_internal_or_periodic(bc_i_hi, rx, px, true)
        mat_i_lo = get(tiers, 1, nothing)
        mat_i_hi = get(tiers, 2, nothing)
        for k_loc in 1:nzp, j_loc in 1:nyp, fi_loc in 0:nxp
            is_lo = fi_loc == 0
            is_hi = fi_loc == nxp
            (is_lo && !allow_i_lo) && continue
            (is_hi && !allow_i_hi) && continue
            ring_hit = (fi_loc >= 1 && @inbounds(mask[fi_loc, j_loc, k_loc])) ||
                       (fi_loc < nxp && @inbounds(mask[fi_loc + 1, j_loc, k_loc]))
            seam_t2 = (is_lo && bc_i_lo == Int32(0) && rx == 0 && mat_i_lo !== nothing && @inbounds(mat_i_lo[j_loc, k_loc]) == Int8(2)) ||
                      (is_hi && bc_i_hi == Int32(0) && rx == px - 1 && mat_i_hi !== nothing && @inbounds(mat_i_hi[j_loc, k_loc]) == Int8(2))
            if ring_hit || seam_t2
                is_seam = (is_lo && bc_i_lo == Int32(0) && rx == 0) || (is_hi && bc_i_hi == Int32(0) && rx == px - 1)
                push!(flist, (Int8(1), fi_loc + NG, j_loc + NG, k_loc + NG, is_seam))
            end
        end

        # Axis 2 faces: i in NG+1:nxp+NG, j in NG:(nyp+NG), k in NG+1:nzp+NG
        bc_j_lo = Int32(get(face_bc_map, (bid, 3), Int32(-1)))
        bc_j_hi = Int32(get(face_bc_map, (bid, 4), Int32(-1)))
        allow_j_lo = _wlsq_face_is_internal_or_periodic(bc_j_lo, ry, py, false)
        allow_j_hi = _wlsq_face_is_internal_or_periodic(bc_j_hi, ry, py, true)
        mat_j_lo = get(tiers, 3, nothing)
        mat_j_hi = get(tiers, 4, nothing)
        for k_loc in 1:nzp, fj_loc in 0:nyp, i_loc in 1:nxp
            is_lo = fj_loc == 0
            is_hi = fj_loc == nyp
            (is_lo && !allow_j_lo) && continue
            (is_hi && !allow_j_hi) && continue
            ring_hit = (fj_loc >= 1 && @inbounds(mask[i_loc, fj_loc, k_loc])) ||
                       (fj_loc < nyp && @inbounds(mask[i_loc, fj_loc + 1, k_loc]))
            seam_t2 = (is_lo && bc_j_lo == Int32(0) && ry == 0 && mat_j_lo !== nothing && @inbounds(mat_j_lo[i_loc, k_loc]) == Int8(2)) ||
                      (is_hi && bc_j_hi == Int32(0) && ry == py - 1 && mat_j_hi !== nothing && @inbounds(mat_j_hi[i_loc, k_loc]) == Int8(2))
            if ring_hit || seam_t2
                is_seam = (is_lo && bc_j_lo == Int32(0) && ry == 0) || (is_hi && bc_j_hi == Int32(0) && ry == py - 1)
                push!(flist, (Int8(2), i_loc + NG, fj_loc + NG, k_loc + NG, is_seam))
            end
        end

        # Axis 3 faces: i in NG+1:nxp+NG, j in NG+1:nyp+NG, k in NG:(nzp+NG)
        bc_k_lo = Int32(get(face_bc_map, (bid, 5), Int32(-1)))
        bc_k_hi = Int32(get(face_bc_map, (bid, 6), Int32(-1)))
        allow_k_lo = _wlsq_face_is_internal_or_periodic(bc_k_lo, rz, pz, false)
        allow_k_hi = _wlsq_face_is_internal_or_periodic(bc_k_hi, rz, pz, true)
        mat_k_lo = get(tiers, 5, nothing)
        mat_k_hi = get(tiers, 6, nothing)
        for fk_loc in 0:nzp, j_loc in 1:nyp, i_loc in 1:nxp
            is_lo = fk_loc == 0
            is_hi = fk_loc == nzp
            (is_lo && !allow_k_lo) && continue
            (is_hi && !allow_k_hi) && continue
            ring_hit = (fk_loc >= 1 && @inbounds(mask[i_loc, j_loc, fk_loc])) ||
                       (fk_loc < nzp && @inbounds(mask[i_loc, j_loc, fk_loc + 1]))
            seam_t2 = (is_lo && bc_k_lo == Int32(0) && rz == 0 && mat_k_lo !== nothing && @inbounds(mat_k_lo[i_loc, j_loc]) == Int8(2)) ||
                      (is_hi && bc_k_hi == Int32(0) && rz == pz - 1 && mat_k_hi !== nothing && @inbounds(mat_k_hi[i_loc, j_loc]) == Int8(2))
            if ring_hit || seam_t2
                is_seam = (is_lo && bc_k_lo == Int32(0) && rz == 0) || (is_hi && bc_k_hi == Int32(0) && rz == pz - 1)
                push!(flist, (Int8(3), i_loc + NG, j_loc + NG, fk_loc + NG, is_seam))
            end
        end

        wlsq_cell_masks_h[bid] = mask
        face_lists[bid] = flist

        # Register referenced interior & ghost cells + update wlsq_cell_masks_h for tier-2 seam neighbors.
        filtered_flist = Tuple{Int8, Int, Int, Int, Bool}[]
        for (axis, fi, fj, fk, is_seam) in flist
            iL, jL, kL = fi, fj, fk
            iR, jR, kR = axis == 1 ? (fi + 1, fj, fk) :
                         axis == 2 ? (fi, fj + 1, fk) :
                                     (fi, fj, fk + 1)
            ok = true
            for (ci, cj, ck) in ((iL, jL, kL), (iR, jR, kR))
                ii = ci - NG; jj = cj - NG; kk = ck - NG
                if 1 <= ii <= nxp && 1 <= jj <= nyp && 1 <= kk <= nzp
                    @inbounds mask[ii, jj, kk] = true
                    ensure_local_cell!(bid, ci, cj, ck)
                else
                    res = _wlsq_resolve_ghost_cell(
                        bid, ox + ii, oy + jj, oz + kk,
                        Nx_vec, Ny_vec, Nz_vec, layout_list, rank_offsets_vec,
                        face_bc_map, run_state.connectivity, NG,
                    )
                    if res === nothing
                        ok = false
                    else
                        ensure_ghost_slot!(bid, res, ci, cj, ck)
                    end
                end
            end
            ok && push!(filtered_flist, (axis, fi, fj, fk, is_seam))
        end
        face_lists[bid] = filtered_flist
    end

    # Check global activity across MPI.COMM_WORLD.
    local_faces_total = sum(length(v) for v in values(face_lists); init=0)
    has_active = MPI.Allreduce(local_faces_total > 0 ? Int32(1) : Int32(0), MPI.MAX, comm) != Int32(0)
    if !has_active
        return StructuredWLSQPatchPlan(
            false, n_vars,
            Dict{Int, StructuredWLSQBlockPatch}(),
            StructuredWLSQExchangeLocalCopy[],
            StructuredWLSQMPIChannel[],
            wlsq_cell_masks_h,
        )
    end

    # Collective deterministic handshake so every rank knows which local cells remote ranks request.
    # Sort requests deterministically per peer_rank so recv order on rank A == send order on rank B.
    send_req_counts = zeros(Int32, world_size)
    sorted_peer_reqs = Dict{Int, Vector{NTuple{4, Int}}}()
    send_req_vecs = Dict{Int, Vector{Int32}}()
    for (prank, rlist) in peer_reqs
        slist = sort(rlist)
        sorted_peer_reqs[prank] = slist
        send_req_counts[prank + 1] = Int32(4 * length(slist))
        vec = Vector{Int32}(undef, 4 * length(slist))
        for (idx, (pbid, pi, pj, pk)) in enumerate(slist)
            base = 4 * (idx - 1)
            vec[base + 1] = Int32(pbid)
            vec[base + 2] = Int32(pi)
            vec[base + 3] = Int32(pj)
            vec[base + 4] = Int32(pk)
        end
        send_req_vecs[prank] = vec
    end
    recv_req_counts = MPI.Alltoall(MPI.UBuffer(send_req_counts, 1), comm)
    recv_req_vecs = Dict{Int, Vector{Int32}}()
    hs_reqs = MPI.Request[]
    for peer_r in 0:(world_size - 1)
        cnt = Int(recv_req_counts[peer_r + 1])
        if cnt > 0
            rb = Vector{Int32}(undef, cnt)
            recv_req_vecs[peer_r] = rb
            push!(hs_reqs, MPI.Irecv!(rb, comm; source=peer_r, tag=WLSQ_MPI_TAG_BASE + 900))
        end
    end
    for peer_r in 0:(world_size - 1)
        if haskey(send_req_vecs, peer_r) && !isempty(send_req_vecs[peer_r])
            push!(hs_reqs, MPI.Isend(send_req_vecs[peer_r], comm; dest=peer_r, tag=WLSQ_MPI_TAG_BASE + 900))
        end
    end
    isempty(hs_reqs) || MPI.Waitall(hs_reqs)

    # Register cells requested by remote peers on our local blocks and record send slot lists.
    remote_send_specs = Dict{Int, Vector{NTuple{4, Int}}}()
    for peer_r in 0:(world_size - 1)
        haskey(recv_req_vecs, peer_r) || continue
        rb = recv_req_vecs[peer_r]
        n_items = length(rb) ÷ 4
        specs = Vector{NTuple{4, Int}}(undef, n_items)
        for m in 1:n_items
            base = 4 * (m - 1)
            pbid = Int(rb[base + 1])
            pi   = Int(rb[base + 2])
            pj   = Int(rb[base + 3])
            pk   = Int(rb[base + 4])
            ensure_local_cell!(pbid, pi, pj, pk)
            specs[m] = (pbid, pi, pj, pk)
        end
        remote_send_specs[peer_r] = specs
    end

    # Sort local and ghost cell slots deterministically by logical cell identity
    # in (k, j, i) order so adjacent GPU threads coalesce along unit-stride `i` in Q,
    # while remaining invariant to MPI rank partitioning.
    for (bid, clist) in local_cells
        sort!(clist; by = c -> (c[3], c[2], c[1]))
        cmap = local_cell_slots[bid]
        empty!(cmap)
        for (idx, key) in enumerate(clist)
            cmap[key] = Int32(idx)
        end
    end
    for (bid, glist) in ghost_keys
        sort!(glist; by = t -> (t[2], t[3], t[4], t[5]))
        gmap = ghost_slots[bid]
        empty!(gmap)
        for (idx, target) in enumerate(glist)
            gmap[target] = Int32(idx)
        end
    end

    # Precompute WLSQ geometry and allocate GPU arrays per active block.
    patch_blocks = Dict{Int, StructuredWLSQBlockPatch}()
    for bid in sort(collect(block_ids))
        clist = get(local_cells, bid, NTuple{3, Int}[])
        glist = get(ghost_keys, bid, Tuple{Int, Int, Int, Int, Int}[])
        flist = get(face_lists, bid, Tuple{Int8, Int, Int, Int, Bool}[])
        (isempty(clist) && isempty(flist)) && continue

        b = run_state.blocks[bid]
        xh = Float64.(Array(b.x))
        yh = Float64.(Array(b.y))
        zh = Float64.(Array(b.z))

        nc = length(clist)
        ng_s = length(glist)
        nf = length(flist)

        ci_h = Vector{Int32}(undef, nc)
        cj_h = Vector{Int32}(undef, nc)
        ck_h = Vector{Int32}(undef, nc)
        wx_h = zeros(FT, nc, 6)
        wy_h = zeros(FT, nc, 6)
        wz_h = zeros(FT, nc, 6)
        fx_h = zeros(FT, nc, 6)
        fy_h = zeros(FT, nc, 6)
        fz_h = zeros(FT, nc, 6)
        e2_h = ones(FT, nc)

        for idx in 1:nc
            i, j, k = clist[idx]
            ci_h[idx] = Int32(i); cj_h[idx] = Int32(j); ck_h[idx] = Int32(k)
            wx, wy, wz, fx, fy, fz, e2 = _compute_wlsq_cell_weights(xh, yh, zh, i, j, k)
            for m in 1:6
                wx_h[idx, m] = FT(wx[m]); wy_h[idx, m] = FT(wy[m]); wz_h[idx, m] = FT(wz[m])
                fx_h[idx, m] = FT(fx[m]); fy_h[idx, m] = FT(fy[m]); fz_h[idx, m] = FT(fz[m])
            end
            e2_h[idx] = FT(e2)
        end

        faxis_h = Vector{Int8}(undef, nf)
        fi_h = Vector{Int32}(undef, nf)
        fj_h = Vector{Int32}(undef, nf)
        fk_h = Vector{Int32}(undef, nf)
        fLslot_h = Vector{Int32}(undef, nf)
        fRslot_h = Vector{Int32}(undef, nf)
        frLx_h = Vector{FT}(undef, nf); frLy_h = Vector{FT}(undef, nf); frLz_h = Vector{FT}(undef, nf)
        frRx_h = Vector{FT}(undef, nf); frRy_h = Vector{FT}(undef, nf); frRz_h = Vector{FT}(undef, nf)
        fdLRx_h = Vector{FT}(undef, nf); fdLRy_h = Vector{FT}(undef, nf); fdLRz_h = Vector{FT}(undef, nf)
        fwL_h = Vector{FT}(undef, nf)
        fseam_h = Vector{Bool}(undef, nf)

        cmap = get(local_cell_slots, bid, Dict{NTuple{3, Int}, Int32}())
        gmap = get(ghost_slots, bid, Dict{Tuple{Int, Int, Int, Int, Int}, Int32}())
        nxp, nyp, nzp = Int(b.Nx), Int(b.Ny), Int(b.Nz)
        ox, oy, oz = Int(b.ox), Int(b.oy), Int(b.oz)

        @inline function cell_slot(ci::Int, cj::Int, ck::Int)::Int32
            ii = ci - NG; jj = cj - NG; kk = ck - NG
            if 1 <= ii <= nxp && 1 <= jj <= nyp && 1 <= kk <= nzp
                return cmap[(ci, cj, ck)]
            end
            res = _wlsq_resolve_ghost_cell(
                bid, ox + ii, oy + jj, oz + kk,
                Nx_vec, Ny_vec, Nz_vec, layout_list, rank_offsets_vec,
                face_bc_map, run_state.connectivity, NG,
            )
            return Int32(nc) + gmap[res]
        end

        for f in 1:nf
            axis, i, j, k, is_seam = flist[f]
            faxis_h[f] = axis
            fi_h[f] = Int32(i); fj_h[f] = Int32(j); fk_h[f] = Int32(k)
            fseam_h[f] = is_seam
            iR, jR, kR = axis == 1 ? (i + 1, j, k) :
                         axis == 2 ? (i, j + 1, k) :
                                     (i, j, k + 1)
            fLslot_h[f] = cell_slot(i, j, k)
            fRslot_h[f] = cell_slot(iR, jR, kR)

            xf, yf, zf = _wlsq_face_center(xh, yh, zh, Int(axis), i, j, k)
            xL, yL, zL = _wlsq_cell_centroid(xh, yh, zh, i, j, k)
            xR, yR, zR = _wlsq_cell_centroid(xh, yh, zh, iR, jR, kR)

            rLx = xf - xL; rLy = yf - yL; rLz = zf - zL
            rRx = xf - xR; rRy = yf - yR; rRz = zf - zR
            dLRx = xR - xL; dLRy = yR - yL; dLRz = zR - zL
            dL = sqrt(rLx * rLx + rLy * rLy + rLz * rLz)
            dR = sqrt(rRx * rRx + rRy * rRy + rRz * rRz)
            dsum = dL + dR
            wL = (isfinite(dsum) && dsum > 1e-30) ? (dR / dsum) : 0.5

            frLx_h[f] = FT(rLx); frLy_h[f] = FT(rLy); frLz_h[f] = FT(rLz)
            frRx_h[f] = FT(rRx); frRy_h[f] = FT(rRy); frRz_h[f] = FT(rRz)
            fdLRx_h[f] = FT(dLRx); fdLRy_h[f] = FT(dLRy); fdLRz_h[f] = FT(dLRz)
            fwL_h[f] = FT(wL)
        end

        tot_slots = nc + ng_s
        patch_blocks[bid] = StructuredWLSQBlockPatch(
            bid, n_vars, nc, ng_s, nf,
            GPUArray(ci_h), GPUArray(cj_h), GPUArray(ck_h),
            GPUArray(wx_h), GPUArray(wy_h), GPUArray(wz_h),
            GPUArray(fx_h), GPUArray(fy_h), GPUArray(fz_h),
            GPUArray(e2_h),
            gpu_zeros(FT, 3, n_vars, max(1, tot_slots)),
            gpu_zeros(FT, n_vars, max(1, tot_slots)),
            GPUArray(faxis_h), GPUArray(fi_h), GPUArray(fj_h), GPUArray(fk_h),
            GPUArray(fLslot_h), GPUArray(fRslot_h),
            GPUArray(frLx_h), GPUArray(frLy_h), GPUArray(frLz_h),
            GPUArray(frRx_h), GPUArray(frRy_h), GPUArray(frRz_h),
            GPUArray(fdLRx_h), GPUArray(fdLRy_h), GPUArray(fdLRz_h),
            GPUArray(fwL_h), GPUArray(fseam_h),
        )
    end

    # Build same-rank direct GPU copy mappings and cross-rank MPI channels.
    local_copy_groups = Dict{Tuple{Int, Int}, Tuple{Vector{Int32}, Vector{Int32}}}()
    for (dst_bid, glist) in ghost_keys
        nc_dst = patch_blocks[dst_bid].n_cells
        for (g_idx, target) in enumerate(glist)
            prank, src_bid, si, sj, sk = target
            prank == world_rank || continue
            src_slot = local_cell_slots[src_bid][(si, sj, sk)]
            dst_slot = Int32(nc_dst + g_idx)
            s_vec, d_vec = get!(local_copy_groups, (src_bid, dst_bid)) do
                (Int32[], Int32[])
            end
            push!(s_vec, src_slot)
            push!(d_vec, dst_slot)
        end
    end
    local_copies = StructuredWLSQExchangeLocalCopy[
        StructuredWLSQExchangeLocalCopy(sbid, dbid, GPUArray(sv), GPUArray(dv))
        for ((sbid, dbid), (sv, dv)) in sort!(collect(local_copy_groups); by=x -> x[1])
    ]

    all_peers = sort(collect(union(keys(sorted_peer_reqs), keys(remote_send_specs))))
    mpi_channels = StructuredWLSQMPIChannel[]
    stride = 4 * n_vars
    for prank in all_peers
        s_specs = get(remote_send_specs, prank, NTuple{4, Int}[])
        send_groups_dict = Dict{Int, Tuple{Vector{Int32}, Vector{Int32}}}()
        for (m, (pbid, pi, pj, pk)) in enumerate(s_specs)
            s_slot = local_cell_slots[pbid][(pi, pj, pk)]
            slots_v, m_v = get!(send_groups_dict, pbid) do
                (Int32[], Int32[])
            end
            push!(slots_v, s_slot)
            push!(m_v, Int32(m - 1))
        end
        send_groups = StructuredWLSQChannelGroup[
            StructuredWLSQChannelGroup(sbid, GPUArray(sv), GPUArray(mv))
            for (sbid, (sv, mv)) in sort!(collect(send_groups_dict); by=x -> x[1])
        ]
        s_len = max(1, length(s_specs) * stride)

        r_specs = get(sorted_peer_reqs, prank, NTuple{4, Int}[])
        r_len = max(1, length(r_specs) * stride)
        recv_groups_dict = Dict{Int, Tuple{Vector{Int32}, Vector{Int32}}}()
        req_to_dst = Dict{NTuple{4, Int}, Vector{Tuple{Int, Int32}}}()
        for (dst_bid, glist) in ghost_keys
            nc_dst = patch_blocks[dst_bid].n_cells
            for (g_idx, target) in enumerate(glist)
                target[1] == prank || continue
                key = (target[2], target[3], target[4], target[5])
                v = get!(req_to_dst, key) do
                    Tuple{Int, Int32}[]
                end
                push!(v, (dst_bid, Int32(nc_dst + g_idx)))
            end
        end
        for (m, key) in enumerate(r_specs)
            for (dst_bid, d_slot) in req_to_dst[key]
                slots_v, m_v = get!(recv_groups_dict, dst_bid) do
                    (Int32[], Int32[])
                end
                push!(slots_v, d_slot)
                push!(m_v, Int32(m - 1))
            end
        end
        recv_groups = StructuredWLSQChannelGroup[
            StructuredWLSQChannelGroup(dbid, GPUArray(sv), GPUArray(mv))
            for (dbid, (sv, mv)) in sort!(collect(recv_groups_dict); by=x -> x[1])
        ]

        use_pinned = !(isdefined(@__MODULE__, :USE_CPU) && getfield(@__MODULE__, :USE_CPU)) &&
            isdefined(@__MODULE__, :gpu_pinned_alloc)
        send_buf_h = use_pinned ? fill!(gpu_pinned_alloc(FT, s_len), zero(FT)) : zeros(FT, s_len)
        recv_buf_h = use_pinned ? fill!(gpu_pinned_alloc(FT, r_len), zero(FT)) : zeros(FT, r_len)
        push!(mpi_channels, StructuredWLSQMPIChannel(
            prank, is_precursor,
            length(s_specs), send_groups, gpu_zeros(FT, s_len), send_buf_h,
            length(r_specs), recv_groups, gpu_zeros(FT, r_len), recv_buf_h,
        ))
    end

    return StructuredWLSQPatchPlan(
        true, n_vars, patch_blocks, local_copies, mpi_channels, wlsq_cell_masks_h,
    )
end

function free_structured_wlsq_patch_plan!(plan::StructuredWLSQPatchPlan)
    if isdefined(@__MODULE__, :gpu_pinned_free!)
        for ch in plan.mpi_channels
            gpu_pinned_free!(ch.send_buf_h)
            gpu_pinned_free!(ch.recv_buf_h)
        end
    end
    empty!(plan.mpi_channels)
    return nothing
end

function merge_structured_wlsq_patch_plans(
    plan_a::StructuredWLSQPatchPlan,
    plan_b::StructuredWLSQPatchPlan,
)
    merged_blocks = merge(plan_a.blocks, plan_b.blocks)
    merged_copies = vcat(plan_a.local_copies, plan_b.local_copies)
    merged_channels = vcat(plan_a.mpi_channels, plan_b.mpi_channels)
    merged_masks = merge(plan_a.wlsq_cell_masks_h, plan_b.wlsq_cell_masks_h)
    return StructuredWLSQPatchPlan(
        plan_a.active || plan_b.active,
        plan_a.n_vars,
        merged_blocks,
        merged_copies,
        merged_channels,
        merged_masks,
    )
end
