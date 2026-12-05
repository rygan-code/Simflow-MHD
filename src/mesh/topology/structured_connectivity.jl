# Structured connectivity records, topology validation and HDF5 loading.

if !@isdefined(detect_topology_singularities)
    include(joinpath(@__DIR__, "structured_multiblock_topology.jl"))
end

struct Connectivity
    src_b::Int
    src_f::Int
    # Maps this endpoint's block axes to the neighboring block axes.
    transform::StructuredFaceTransform
    # Translation added to neighbor coordinates in this endpoint's physical image.
    image_translation::NTuple{3,Float64}
    function Connectivity(src_b::Int, src_f::Int, transform::StructuredFaceTransform,
                          image_translation::NTuple{3,Float64}=(0.0, 0.0, 0.0))
        structured_validate_face_transform(transform)
        transform.destination_face == src_f || throw(ArgumentError(
            "connectivity transform destination must equal neighbor face"))
        all(isfinite, image_translation) || throw(ArgumentError(
            "connectivity image translation must be finite"))
        new(src_b, src_f, transform, image_translation)
    end
end

@inline function _connectivity_transform(local_face::Integer, conn::Connectivity)
    conn.transform.source_face == local_face || throw(ArgumentError(
        "connectivity transform source must equal local face"))
    return conn.transform
end

@inline function _connectivity_row_is_placeholder(
    block, local_face, neighbor_block, neighbor_face,
    reverse_tan, flip_normal,
)
    return block == 0 && local_face == 0 &&
           neighbor_block == 0 && neighbor_face == 0 &&
           !reverse_tan && !flip_normal
end

function _validate_connectivity_topology(connectivity, face_bc)
    for ((block, face), conn) in connectivity
        block != conn.src_b || error(
            "Connectivity cannot join block $block to itself: " *
            "($block,$face) -> ($(conn.src_b),$(conn.src_f))",
        )
        peer_key = (conn.src_b, conn.src_f)
        haskey(connectivity, peer_key) || error(
            "Missing reciprocal connectivity for " *
            "($block,$face) -> ($(conn.src_b),$(conn.src_f))",
        )
        peer = connectivity[peer_key]
        transform = _connectivity_transform(face, conn)
        peer_transform = _connectivity_transform(conn.src_f, peer)
        inverse = structured_inverse_face_transform(transform)
        transform_ok = peer_transform == inverse
        translation_ok = all(isapprox(conn.image_translation[d], -peer.image_translation[d];
                                      atol=64eps(Float64), rtol=64eps(Float64)) for d in 1:3)
        if peer.src_b != block || peer.src_f != face || !transform_ok || !translation_ok
            error(
                "Inconsistent reciprocal connectivity for " *
                "($block,$face) -> ($(conn.src_b),$(conn.src_f))",
            )
        end
    end

    if face_bc !== nothing
        for endpoint in keys(connectivity)
            get(face_bc, endpoint, nothing) == 0 || error(
                "Connectivity endpoint $endpoint must use interblock BC 0",
            )
        end
        for (endpoint, bc) in face_bc
            bc == 0 && !haskey(connectivity, endpoint) && error(
                "Interblock BC 0 at $endpoint has no connectivity entry",
            )
        end
    end
    return nothing
end

function compute_connectivity_singularity_info(
    Nblocks::Integer, connectivity, face_bc; world_rank::Int=0,
)::EdgeSingularityInfo
    nb = Int(Nblocks)
    if nb > 1 && !isempty(connectivity)
        sing_info = detect_topology_singularities(nb, connectivity, face_bc)
        n_sing_edges = count(sing_info.is_singularity_edge)
        n_sing_verts = count(sing_info.is_singularity_corner)
        n_reg_v4 = count(idx -> !sing_info.is_singularity_edge[idx] &&
                                sing_info.edge_is_closed[idx] &&
                                sing_info.edge_valence[idx] == 4,
                         CartesianIndices(sing_info.is_singularity_edge))
        sing_valences = sort!(unique([
            sing_info.edge_valence[idx]
            for idx in CartesianIndices(sing_info.is_singularity_edge)
            if sing_info.is_singularity_edge[idx] && sing_info.edge_valence[idx] > 0
        ]))
        if world_rank == 0
            println(
                ">>> Topology singularity detection: $n_sing_edges singular edge entries " *
                "(valences=$(sing_valences)), $n_reg_v4 regular v=4 entries preserved, " *
                "$n_sing_verts 3D vertex entries across $nb blocks",
            )
        end
        return sing_info
    else
        # Single-block or disconnected blocks: empty singularity table sized for all blocks
        n_alloc = max(nb, 1)
        return EdgeSingularityInfo(falses(n_alloc, 12), falses(n_alloc, 8, 1), n_alloc)
    end
end

function load_multiblock_connectivity(
    path; world_rank::Int=0, singularity_out::Union{Nothing,Base.RefValue}=nothing,
)
    if !isfile(path)
        sing_info = EdgeSingularityInfo(falses(1, 12), falses(1, 8, 1), 1)
        singularity_out === nothing || (singularity_out[] = sing_info)
        return 1, Dict{Tuple{Int, Int}, Connectivity}(), Dict{Tuple{Int, Int}, Int}(), 
               Dict{Tuple{Int, Int}, NTuple{N_BC_PARAMS, FT}}(), Int[], Int[], Int[]
    end
    return h5open(path, "r") do fid
        Nblocks = Int(read(fid["Nblocks"]))
    connect_raw = read(fid["connectivity"])
    
    # Load reverse_tan if available (new format), else default to false
    rev_raw = haskey(fid, "reverse_tan") ? read(fid["reverse_tan"]) : zeros(Int64, size(connect_raw, 1))
    
    # Load flip_normal if available, else default to false
    flip_raw = haskey(fid, "flip_normal") ? read(fid["flip_normal"]) : zeros(Int64, size(connect_raw, 1))

    # Optional physical image translation for periodic connectivity records.
    # Legacy topology files do not contain it and retain a zero shift.
    image_translation_raw = haskey(fid, "image_translation") ?
        read(fid["image_translation"]) : nothing
    if image_translation_raw !== nothing &&
       (ndims(image_translation_raw) != 2 ||
        size(image_translation_raw, 1) != size(connect_raw, 1) ||
        size(image_translation_raw, 2) != 3)
        error("Malformed image_translation: expected $(size(connect_raw, 1)) x 3 rows")
    end

    # New format: signed source-axis map for each destination axis (N x 3).
    # Legacy flags are decoded once here; every internal record is canonical.
    axis_raw = haskey(fid, "axis_map") ? read(fid["axis_map"]) : nothing
    if axis_raw !== nothing &&
       (ndims(axis_raw) != 2 || size(axis_raw, 1) != size(connect_raw, 1) || size(axis_raw, 2) != 3)
        error("Malformed axis_map: expected $(size(connect_raw, 1)) x 3 signed-axis rows")
    end
    
    # Load face_bc if available: (Nblocks, 6) array →BC type IDs from boundary_types.jl
    face_bc_raw = haskey(fid, "face_bc") ? read(fid["face_bc"]) : nothing

    # Load bc_params if available: (Nblocks, 6, N_BC_PARAMS) →per-face BC parameters
    bc_params_raw = haskey(fid, "bc_params") ? read(fid["bc_params"]) : nothing
    
    connectivity = Dict{Tuple{Int, Int}, Connectivity}()
    for i in 1:size(connect_raw, 1)
        b1, f1, b2, f2 = Int(connect_raw[i, 1]), Int(connect_raw[i, 2]), Int(connect_raw[i, 3]), Int(connect_raw[i, 4])
        rev = rev_raw[i] != 0
        flip = flip_raw[i] != 0
        if _connectivity_row_is_placeholder(b1, f1, b2, f2, rev, flip)
            continue
        end
        if !(0 <= b1 < Nblocks && 0 <= b2 < Nblocks &&
             1 <= f1 <= 6 && 1 <= f2 <= 6)
            error(
                "Malformed connectivity row $i: " *
                "($b1,$f1) -> ($b2,$f2), Nblocks=$Nblocks",
            )
        end
        haskey(connectivity, (b1, f1)) && error(
            "Duplicate connectivity endpoint at row $i: block=$b1 face=$f1",
        )
        transform = if axis_raw === nothing
            structured_face_transform(f1, f2; reverse_v=rev, reverse_normal=flip)
        else
            candidate = StructuredFaceTransform(
                Int8(f1), Int8(f2),
                Tuple(Int8.(axis_raw[i, :])),
            )
            structured_validate_face_transform(candidate)
            candidate
        end
        image_translation = image_translation_raw === nothing ?
            (0.0, 0.0, 0.0) :
            (Float64(image_translation_raw[i, 1]),
             Float64(image_translation_raw[i, 2]),
             Float64(image_translation_raw[i, 3]))
        connectivity[(b1, f1)] = Connectivity(
            b2, f2, transform, image_translation,
        )
    end
    
    # Build face_bc dict: (block_id, face_id) -> bc_type
    face_bc = Dict{Tuple{Int, Int}, Int}()
    if face_bc_raw !== nothing
        for bid in 1:Nblocks, fid_idx in 1:6
            face_bc[(bid-1, fid_idx)] = Int(face_bc_raw[bid, fid_idx])
        end
    end
    _validate_connectivity_topology(
        connectivity, face_bc_raw === nothing ? nothing : face_bc,
    )

    # Pre-compute topology singularity info (mesh-agnostic multi-block edge
    # junction detection). Used by apply_topology_smoothness_protection! in
    # the per-block init to boost ϕ near ≥3-block junction edges, suppressing
    # topology-induced reconstruction artifacts that the geometric criterion
    # (face-normal angle, area stretch) misses. See
    # docs/superpowers/specs/2026-06-20-topology-singularity-protection.md.
    sing_info = compute_connectivity_singularity_info(
        Nblocks, connectivity, face_bc; world_rank=world_rank,
    )
    singularity_out === nothing || (singularity_out[] = sing_info)
    
    # Build bc_params dict: (block_id, face_id) -> NTuple{N_BC_PARAMS, FT}
    bc_params = Dict{Tuple{Int, Int}, NTuple{N_BC_PARAMS, FT}}()
    if bc_params_raw !== nothing
        n_stored = size(bc_params_raw, 3)  # actual params in file (may be < N_BC_PARAMS)
        for bid in 1:Nblocks, fid_idx in 1:6
            params = ntuple(p -> p <= n_stored ? FT(bc_params_raw[bid, fid_idx, p]) : zero(FT), Val(N_BC_PARAMS))
            bc_params[(bid-1, fid_idx)] = params
        end
    end
    
    # Load global dimensions
    Nx_b = haskey(fid, "Nx_b") ? read(fid["Nx_b"]) : Int[]
    Ny_b = haskey(fid, "Ny_b") ? read(fid["Ny_b"]) : Int[]
    Nz_b = haskey(fid, "Nz_b") ? read(fid["Nz_b"]) : Int[]
    
        return Nblocks, connectivity, face_bc, bc_params, Nx_b, Ny_b, Nz_b
    end
end

@inline function _interface_corner_global_index(
    fid::Integer, dims::NTuple{3,Int}, cu::Int, cv::Int,
)
    frame = structured_face_frame(fid)
    idx = zeros(Int, 3)
    idx[frame.normal_axis] = frame.side_sign < 0 ? 1 : dims[frame.normal_axis] + 1
    idx[frame.u_axis] = cu == 0 ? 1 : dims[frame.u_axis] + 1
    idx[frame.v_axis] = cv == 0 ? 1 : dims[frame.v_axis] + 1
    return (idx[1], idx[2], idx[3])
end

@inline function _interface_map_corner_uv(transform::StructuredFaceTransform, cu::Int, cv::Int)
    src = structured_face_frame(transform.source_face)
    dst = structured_face_frame(transform.destination_face)
    su = transform.source_for_destination[dst.u_axis]
    sv = transform.source_for_destination[dst.v_axis]
    du_raw = abs(su) == src.u_axis ? cu : cv
    dv_raw = abs(sv) == src.u_axis ? cu : cv
    du = su < 0 ? 1 - du_raw : du_raw
    dv = sv < 0 ? 1 - dv_raw : dv_raw
    return du, dv
end

function _suggest_right_handed_face_transform(f1::Integer, f2::Integer, c1, c2, shift, tol)
    for swap_tangents in (false, true), reverse_u in (false, true), reverse_v in (false, true)
        cand = structured_face_transform(f1, f2; swap_tangents, reverse_u, reverse_v)
        det_ok = try
            structured_physical_axis_map(f1, f2, cand; require_right_handed=true)
            true
        catch
            false
        end
        det_ok || continue
        max_dist = 0.0
        for cv in 0:1, cu in 0:1
            du, dv = _interface_map_corner_uv(cand, cu, cv)
            p1 = c1[1 + cu + 2 * cv]
            p2 = c2[1 + du + 2 * dv]
            d = hypot(
                p1[1] - (p2[1] + shift[1]),
                p1[2] - (p2[2] + shift[2]),
                p1[3] - (p2[3] + shift[3]),
            )
            max_dist = max(max_dist, d)
        end
        if max_dist <= tol
            return (
                transform=cand,
                swap_tangents=swap_tangents,
                reverse_u=reverse_u,
                reverse_v=reverse_v,
                max_dist=max_dist,
            )
        end
    end
    return nothing
end

"""
    validate_multiblock_interface_corners(connectivity, endpoint_corners;
                                          tol_rel=1e-6, tol_abs=1e-10)

Verify every multi-block interface pair `(b1,f1) <-> (b2,f2)` is right-handed
(`det(M_phys) == +1`) and its four mapped face corners agree physically modulo
`conn.image_translation`. Throws an informative error naming corrective tangent
flags when a mismatch is detected.
"""
function validate_multiblock_interface_corners(
    connectivity,
    endpoint_corners;
    tol_rel::Float64=1e-6,
    tol_abs::Float64=1e-10,
)
    seen = Set{NTuple{4,Int}}()
    for ((b1, f1), conn) in sort!(collect(connectivity); by=first)
        b2, f2 = Int(conn.src_b), Int(conn.src_f)
        k1, k2 = (Int(b1), Int(f1)), (b2, f2)
        pair = k1 < k2 ? (k1[1], k1[2], k2[1], k2[2]) : (k2[1], k2[2], k1[1], k1[2])
        pair in seen && continue
        push!(seen, pair)

        try
            structured_physical_axis_map(f1, f2, conn.transform; require_right_handed=true)
        catch err
            error(
                "Invalid left-handed multi-block CT interface ($b1,$f1) -> ($b2,$f2): " *
                sprint(showerror, err),
            )
        end

        c1 = endpoint_corners[k1]
        c2 = endpoint_corners[k2]
        face_diag = max(
            hypot(c1[4][1] - c1[1][1], c1[4][2] - c1[1][2], c1[4][3] - c1[1][3]),
            hypot(c1[3][1] - c1[2][1], c1[3][2] - c1[2][2], c1[3][3] - c1[2][3]),
        )
        tol = max(tol_abs, tol_rel * face_diag)
        shift = conn.image_translation
        max_dist = 0.0
        for cv in 0:1, cu in 0:1
            du, dv = _interface_map_corner_uv(conn.transform, cu, cv)
            p1 = c1[1 + cu + 2 * cv]
            p2 = c2[1 + du + 2 * dv]
            d = hypot(
                p1[1] - (p2[1] + shift[1]),
                p1[2] - (p2[2] + shift[2]),
                p1[3] - (p2[3] + shift[3]),
            )
            max_dist = max(max_dist, d)
        end
        if !(isfinite(max_dist) && max_dist <= tol)
            suggestion = _suggest_right_handed_face_transform(f1, f2, c1, c2, shift, tol)
            hint = suggestion === nothing ?
                "no right-handed tangent permutation matched corners within tol=$tol" :
                "suggested right-handed transform: axis_map=$(suggestion.transform.source_for_destination) " *
                "(swap_tangents=$(suggestion.swap_tangents), reverse_u=$(suggestion.reverse_u), " *
                "reverse_v=$(suggestion.reverse_v))"
            error(
                "Multi-block interface physical corner mismatch on ($b1,$f1) -> ($b2,$f2): " *
                "max corner distance=$max_dist > tol=$tol; current axis_map=" *
                "$(conn.transform.source_for_destination); $hint",
            )
        end
    end
    return nothing
end

"""
    validate_multiblock_interface_coordinates!(blocks, connectivity, block_dims, ng;
                                               comm=MPI.COMM_WORLD,
                                               tol_rel=1e-6, tol_abs=1e-10)

Collect the four corner coordinates of every connectivity face across ranks and
verify physical corner coincidence and right-handed orientation at startup.
"""
function validate_multiblock_interface_coordinates!(
    blocks,
    connectivity,
    block_dims,
    ng::Integer;
    comm=(@isdefined(MPI) ? MPI.COMM_WORLD : nothing),
    tol_rel::Float64=1e-6,
    tol_abs::Float64=1e-10,
)
    isempty(connectivity) && return nothing
    max_bid = length(block_dims) - 1
    filtered_conn = Dict(
        (b1, f1) => conn for ((b1, f1), conn) in connectivity
        if 0 <= b1 <= max_bid && 0 <= conn.src_b <= max_bid
    )
    isempty(filtered_conn) && return nothing

    endpoints = Tuple{Int,Int}[]
    for ((b1, f1), conn) in filtered_conn
        push!(endpoints, (Int(b1), Int(f1)))
        push!(endpoints, (Int(conn.src_b), Int(conn.src_f)))
    end
    sort!(unique!(endpoints))

    local_buf = zeros(Float64, 4, 4, length(endpoints))
    for (idx, (bid, fid)) in enumerate(endpoints)
        haskey(blocks, bid) || continue
        b = blocks[bid]
        dims = Int.(Tuple(block_dims[bid + 1]))
        xh = b.x isa Array ? b.x : Array(b.x)
        yh = b.y isa Array ? b.y : Array(b.y)
        zh = b.z isa Array ? b.z : Array(b.z)
        ox, oy, oz = Int(b.ox), Int(b.oy), Int(b.oz)
        nx, ny, nz = Int(b.Nx), Int(b.Ny), Int(b.Nz)
        for cv in 0:1, cu in 0:1
            gi, gj, gk = _interface_corner_global_index(fid, dims, cu, cv)
            li = gi - ox
            lj = gj - oy
            lk = gk - oz
            if 1 <= li <= nx + 1 && 1 <= lj <= ny + 1 && 1 <= lk <= nz + 1
                ii, jj, kk = li + Int(ng), lj + Int(ng), lk + Int(ng)
                slot = 1 + cu + 2 * cv
                local_buf[1, slot, idx] = 1.0
                local_buf[2, slot, idx] = Float64(xh[ii, jj, kk])
                local_buf[3, slot, idx] = Float64(yh[ii, jj, kk])
                local_buf[4, slot, idx] = Float64(zh[ii, jj, kk])
            end
        end
    end

    global_buf = comm === nothing ? local_buf : MPI.Allreduce(local_buf, +, comm)
    endpoint_corners = Dict{Tuple{Int,Int},NTuple{4,NTuple{3,Float64}}}()
    for (idx, ep) in enumerate(endpoints)
        corners = ntuple(4) do slot
            cnt = global_buf[1, slot, idx]
            cnt >= 1.0 || error(
                "Missing nodal corner $slot for connectivity endpoint $ep during startup validation",
            )
            inv_cnt = 1.0 / cnt
            (
                global_buf[2, slot, idx] * inv_cnt,
                global_buf[3, slot, idx] * inv_cnt,
                global_buf[4, slot, idx] * inv_cnt,
            )
        end
        endpoint_corners[ep] = corners
    end

    return validate_multiblock_interface_corners(
        filtered_conn, endpoint_corners; tol_rel=tol_rel, tol_abs=tol_abs,
    )
end
