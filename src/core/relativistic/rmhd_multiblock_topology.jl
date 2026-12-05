# Valence-agnostic multi-block connectivity, topology analysis, and HDF5 mesh loading for RMHD.
# Reuses Simflow's exact StructuredFaceTransform and HDF5 multi-block mesh format
# (`mesh_b<bid>.h5` + `block_connectivity.h5`).

import HDF5: h5open
import SHA

if !isdefined(@__MODULE__, :StructuredFaceTransform)
    Base.include(@__MODULE__, joinpath(@__DIR__, "..", "..", "mesh", "topology", "structured_interface_transform.jl"))
end

const RMHD_BC_INTERBLOCK = Int32(-1)

"""Convert Simflow classic integer BC ID (`face_bc` in `block_connectivity.h5`) to RMHD BC code."""
@inline function rmhd_bc_code_from_simflow_id(bc_id::Integer)::Int32
    id = Int(bc_id)
    id == 0 && return RMHD_BC_INTERBLOCK
    id == 2 && return RMHD_BC_PERIODIC
    id in (4, 8, 9, 10, 11, 13, 32, 48) && return RMHD_BC_OUTFLOW
    id in (5, 12) && return RMHD_BC_REFLECTING
    id in (1, 6, 30, 33, 42, 45, 47, 49) && return RMHD_BC_CONDUCTING_WALL
    id in (3, 7, 31, 40, 41, 43, 44, 46) && return RMHD_BC_INFLOW
    throw(ArgumentError("unsupported Simflow face_bc id $id for RMHD"))
end

"""One directional interblock connectivity record on `(bid, fid) -> (src_b, src_f)`."""
struct RMHDBlockConnectivity
    src_b::Int
    src_f::Int
    transform::StructuredFaceTransform
    image_translation::NTuple{3,Float64}
    function RMHDBlockConnectivity(
        src_b::Integer,
        src_f::Integer,
        transform::StructuredFaceTransform,
        image_translation::NTuple{3,Float64}=(0.0, 0.0, 0.0),
    )
        structured_validate_face_transform(transform)
        Int(transform.destination_face) == Int(src_f) ||
            throw(ArgumentError("connectivity transform destination must equal neighbor face"))
        all(isfinite, image_translation) ||
            throw(ArgumentError("connectivity image_translation must be finite"))
        return new(Int(src_b), Int(src_f), transform, image_translation)
    end
end

"""Canonical 0-indexed block edge defined by two non-opposite block faces `1 <= fa < fb <= 6`."""
struct RMHDBlockEdge
    bid::Int
    fa::Int8
    fb::Int8
    function RMHDBlockEdge(bid::Integer, f1::Integer, f2::Integer)
        a = Int8(min(f1, f2))
        b = Int8(max(f1, f2))
        1 <= a < b <= 6 || throw(ArgumentError("invalid RMHD block edge face pair ($f1,$f2)"))
        ((Int(a) + 1) ÷ 2) != ((Int(b) + 1) ÷ 2) ||
            throw(ArgumentError("opposite faces ($f1,$f2) do not share an edge"))
        return new(Int(bid), a, b)
    end
end

@inline rmhd_block_edge_key(e::RMHDBlockEdge) = (e.bid, Int(e.fa), Int(e.fb))
@inline rmhd_block_edge_axis(e::RMHDBlockEdge)::Int = 6 - ((Int(e.fa) + 1) ÷ 2) - ((Int(e.fb) + 1) ÷ 2)

"""One unique undirected interblock interface pair `(b1, f1) <-> (b2, f2)` with canonical ordering."""
struct RMHDInterfacePair
    id::Int
    b1::Int
    f1::Int8
    b2::Int
    f2::Int8
    transform_1to2::StructuredFaceTransform
    transform_2to1::StructuredFaceTransform
    phys_map_1to2::NTuple{3,Int8}
    normal_sign::Int8
    image_translation_1to2::NTuple{3,Float64}
end

"""One shared physical face around a closed multi-block edge cycle."""
struct RMHDEdgeGroupFace
    first_sector::Int
    first_face::Int8
    second_sector::Int
    second_face::Int8
    negative_sector::Int
    positive_sector::Int
    normal_sign::Int8
end

"""
    RMHDEdgeGroup

Equivalence class of block edges sharing one physical 1D edge line across one or more blocks.
Handles arbitrary valence (`M = 2, 3, 4, 5, ...`):
- `is_closed == true`: interior cyclic fan (3-way butterfly junctions, 4-way regular junctions,
  periodic-interblock seams) solved with generalized angle-weighted SG07.
- `is_closed == false`: open fan touching a physical boundary (e.g. 2 blocks meeting outer wall),
  solved by canonical oriented averaging with conducting-wall zero enforcement.
"""
struct RMHDEdgeGroup
    id::Int
    edges::Vector{RMHDBlockEdge}
    orientations::Vector{Int8}
    faces::Vector{RMHDEdgeGroupFace}
    sector_faces::Vector{Tuple{Int,Int}}
    is_closed::Bool
    has_interblock::Bool
    length::Int
    owner_rank::Int
end

"""Complete validated multi-block RMHD topology and rank partition."""
struct RMHDMultiblockTopology
    nblocks::Int
    block_dims::Vector{NTuple{3,Int}}
    connectivity::Dict{Tuple{Int,Int},RMHDBlockConnectivity}
    face_bc::Dict{Tuple{Int,Int},Int32}
    rank_of_block::Vector{Int}
    local_blocks::Vector{Int}
    interfaces::Vector{RMHDInterfacePair}
    edge_groups::Vector{RMHDEdgeGroup}
    active_dimension::Int
    topology_sha256::String
end

@inline function _rmhd_face_is_interblock(face_bc, connectivity, bid::Int, fid::Int)::Bool
    return haskey(connectivity, (bid, fid))
end

function _rmhd_validate_multiblock_connectivity(
    nblocks::Int,
    block_dims::Vector{NTuple{3,Int}},
    connectivity::Dict{Tuple{Int,Int},RMHDBlockConnectivity},
    face_bc::Dict{Tuple{Int,Int},Int32},
)
    nblocks >= 1 || throw(ArgumentError("RMHD multi-block topology requires at least one block"))
    length(block_dims) == nblocks || throw(DimensionMismatch("block_dims length must equal nblocks"))
    for (bid, dims) in enumerate(block_dims)
        all(>=(1), dims) || throw(ArgumentError("block $(bid - 1) has non-positive dimensions $dims"))
    end
    for ((b1, f1), conn) in connectivity
        0 <= b1 < nblocks && 0 <= conn.src_b < nblocks && 1 <= f1 <= 6 && 1 <= conn.src_f <= 6 ||
            throw(ArgumentError("invalid connectivity endpoint ($b1,$f1) -> ($(conn.src_b),$(conn.src_f))"))
        b1 != conn.src_b || throw(ArgumentError("self-block connectivity ($b1,$f1) must use BC_PERIODIC"))
        haskey(connectivity, (conn.src_b, conn.src_f)) ||
            throw(ArgumentError("missing reciprocal connectivity for ($b1,$f1) -> ($(conn.src_b),$(conn.src_f))"))
        peer = connectivity[(conn.src_b, conn.src_f)]
        inv_t = structured_inverse_face_transform(conn.transform)
        (peer.src_b == b1 && peer.src_f == f1 && peer.transform == inv_t) ||
            throw(ArgumentError("inconsistent reciprocal connectivity for ($b1,$f1) -> ($(conn.src_b),$(conn.src_f))"))
        all(d -> isapprox(conn.image_translation[d], -peer.image_translation[d];
            atol=64 * eps(Float64), rtol=64 * eps(Float64)), 1:3) ||
            throw(ArgumentError("inconsistent reciprocal image_translation on ($b1,$f1)"))
        structured_physical_axis_map(f1, conn.src_f, conn.transform; require_right_handed=true)
        # Validate conformal face dimensions across interface.
        d1 = block_dims[b1 + 1]
        d2 = block_dims[conn.src_b + 1]
        f2_frame = structured_face_frame(conn.src_f)
        for dst_ax in (Int(f2_frame.u_axis), Int(f2_frame.v_axis))
            src_ax = abs(Int(conn.transform.source_for_destination[dst_ax]))
            d2[dst_ax] == d1[src_ax] || throw(DimensionMismatch(
                "nonconformal RMHD interface ($b1,$f1) dims=$d1 -> ($(conn.src_b),$(conn.src_f)) dims=$d2"))
        end
        get(face_bc, (b1, f1), RMHD_BC_INTERBLOCK) == RMHD_BC_INTERBLOCK ||
            throw(ArgumentError("connectivity endpoint ($b1,$f1) must have RMHD_BC_INTERBLOCK"))
    end
    for bid in 0:(nblocks - 1), fid in 1:6
        bc = get(face_bc, (bid, fid), RMHD_BC_OUTFLOW)
        if bc == RMHD_BC_INTERBLOCK && !haskey(connectivity, (bid, fid))
            throw(ArgumentError("RMHD_BC_INTERBLOCK at ($bid,$fid) has no connectivity record"))
        end
        if bc == RMHD_BC_PERIODIC
            opp = isodd(fid) ? fid + 1 : fid - 1
            get(face_bc, (bid, opp), RMHD_BC_OUTFLOW) == RMHD_BC_PERIODIC ||
                throw(ArgumentError("periodic face ($bid,$fid) must be paired with ($bid,$opp)"))
        end
    end
    return nothing
end

"""Cross one face `fid` incident to block edge `e`, returning `(next_edge, next_face, edge_ori, normal_sign, is_interblock)` or `nothing`."""
function _rmhd_step_across_edge_face(
    e::RMHDBlockEdge,
    fid::Int,
    connectivity::Dict{Tuple{Int,Int},RMHDBlockConnectivity},
    face_bc::Dict{Tuple{Int,Int},Int32},
)
    other = fid == Int(e.fa) ? Int(e.fb) : Int(e.fa)
    bid = e.bid
    if haskey(connectivity, (bid, fid))
        conn = connectivity[(bid, fid)]
        nb_bid = conn.src_b
        nb_fid = conn.src_f
        phys_map = structured_physical_axis_map(fid, nb_fid, conn.transform; require_right_handed=true)
        other_axis = (other + 1) ÷ 2
        other_end = iseven(other) ? 2 : 1
        d_other = 0
        for d in 1:3
            if abs(Int(phys_map[d])) == other_axis
                d_other = d
                break
            end
        end
        d_other != 0 || error("transform failed to map transverse axis $other_axis across ($bid,$fid)")
        nb_end = phys_map[d_other] < 0 ? (3 - other_end) : other_end
        nb_other = 2 * d_other - (nb_end == 1 ? 1 : 0)
        nb_edge = RMHDBlockEdge(nb_bid, nb_fid, nb_other)
        nb_edge_axis = rmhd_block_edge_axis(nb_edge)
        edge_ori = Int8(phys_map[nb_edge_axis] < 0 ? -1 : 1)
        f1_frame = structured_face_frame(fid)
        f2_frame = structured_face_frame(nb_fid)
        normal_sign = Int8(-(Int(f1_frame.side_sign) * Int(f2_frame.side_sign)))
        return (nb_edge, Int8(nb_fid), edge_ori, normal_sign, true)
    elseif get(face_bc, (bid, fid), RMHD_BC_OUTFLOW) == RMHD_BC_PERIODIC
        opp = isodd(fid) ? fid + 1 : fid - 1
        nb_edge = RMHDBlockEdge(bid, opp, other)
        return (nb_edge, Int8(opp), Int8(1), Int8(1), false)
    end
    return nothing
end

"""Discover all multi-block (and periodic-coupled) block edge equivalence groups with cyclic sector/face ordering."""
function _rmhd_build_edge_groups(
    nblocks::Int,
    block_dims::Vector{NTuple{3,Int}},
    connectivity::Dict{Tuple{Int,Int},RMHDBlockConnectivity},
    face_bc::Dict{Tuple{Int,Int},Int32},
    rank_of_block::Vector{Int},
)
    all_edges = RMHDBlockEdge[]
    for bid in 0:(nblocks - 1)
        for (fa, fb) in ((3, 5), (3, 6), (4, 5), (4, 6), (1, 5), (1, 6), (2, 5), (2, 6), (1, 3), (1, 4), (2, 3), (2, 4))
            push!(all_edges, RMHDBlockEdge(bid, fa, fb))
        end
    end
    sort!(all_edges; by=rmhd_block_edge_key)

    visited = Set{RMHDBlockEdge}()
    groups = RMHDEdgeGroup[]
    gid = 0
    for seed in all_edges
        seed in visited && continue
        # Check if seed has at least one neighbor transition (interblock or periodic).
        step_a = _rmhd_step_across_edge_face(seed, Int(seed.fa), connectivity, face_bc)
        step_b = _rmhd_step_across_edge_face(seed, Int(seed.fb), connectivity, face_bc)
        if step_a === nothing && step_b === nothing
            push!(visited, seed)
            continue
        end
        # Walk in one direction (starting from fa if available, else fb) to trace the chain or cycle.
        # First walk backward from seed.fb to find the open chain start if this is an open fan.
        start_edge = seed
        start_entry_face = Int8(0)
        if step_b !== nothing
            cur = seed
            prev_exit = Int(seed.fb)
            seen_walk = Set{RMHDBlockEdge}([seed])
            while true
                tr = _rmhd_step_across_edge_face(cur, prev_exit, connectivity, face_bc)
                tr === nothing && break
                nxt, entry_f, _, _, _ = tr
                nxt == seed && break # closed cycle!
                nxt in seen_walk && break
                push!(seen_walk, nxt)
                other_f = Int(entry_f) == Int(nxt.fa) ? Int(nxt.fb) : Int(nxt.fa)
                cur = nxt
                prev_exit = other_f
            end
            # If open end reached, cur is one endpoint of the open fan.
            if _rmhd_step_across_edge_face(cur, prev_exit, connectivity, face_bc) === nothing
                start_edge = cur
                start_entry_face = Int8(prev_exit) # the blocked boundary face
            end
        end

        # Now walk forward cleanly from start_edge, recording cyclic sector/face order and orientations.
        ordered_edges = RMHDBlockEdge[start_edge]
        ordered_oris = Int8[Int8(1)]
        face_steps = Tuple{Int,Int8,Int,Int8,Int8}[]
        has_interblock = false
        is_closed = false

        cur = start_edge
        cur_ori = Int8(1)
        exit_face = start_entry_face == Int8(0) ? Int(start_edge.fa) :
            (Int(start_entry_face) == Int(start_edge.fa) ? Int(start_edge.fb) : Int(start_edge.fa))
        while true
            tr = _rmhd_step_across_edge_face(cur, exit_face, connectivity, face_bc)
            tr === nothing && break
            nxt, entry_f, rel_ori, nsign, is_ib = tr
            has_interblock |= is_ib
            nxt_ori = Int8(cur_ori * rel_ori)
            if nxt == start_edge
                nxt_ori == Int8(1) || error("inconsistent RMHD edge orientation cycle at $start_edge")
                push!(face_steps, (length(ordered_edges), Int8(exit_face), 1, entry_f, nsign))
                is_closed = true
                break
            end
            push!(ordered_edges, nxt)
            push!(ordered_oris, nxt_ori)
            push!(face_steps, (length(ordered_edges) - 1, Int8(exit_face), length(ordered_edges), entry_f, nsign))
            cur = nxt
            cur_ori = nxt_ori
            exit_face = Int(entry_f) == Int(nxt.fa) ? Int(nxt.fb) : Int(nxt.fa)
        end

        for e in ordered_edges
            push!(visited, e)
        end
        # Only register multi-block groups (interblock edges); pure single-block periodic edges
        # are handled locally by block periodic boundary sync.
        has_interblock || continue

        # Canonicalize seed to smallest rmhd_block_edge_key while preserving cyclic order and orientation.
        min_idx = argmin([rmhd_block_edge_key(e) for e in ordered_edges])
        if is_closed && min_idx != 1
            n = length(ordered_edges)
            perm = [mod1(min_idx + k - 1, n) for k in 1:n]
            inv_perm = zeros(Int, n)
            for (new_i, old_i) in enumerate(perm); inv_perm[old_i] = new_i; end
            base_ori = ordered_oris[min_idx]
            ordered_edges = [ordered_edges[p] for p in perm]
            ordered_oris = [Int8(ordered_oris[p] * base_ori) for p in perm]
            face_steps = [(inv_perm[s1], f1, inv_perm[s2], f2, ns) for (s1, f1, s2, f2, ns) in face_steps]
            sort!(face_steps; by=first)
        elseif !is_closed
            # For an open chain, orient so first endpoint has smaller key than last endpoint.
            if rmhd_block_edge_key(ordered_edges[end]) < rmhd_block_edge_key(ordered_edges[1])
                n = length(ordered_edges)
                base_ori = ordered_oris[end]
                ordered_edges = reverse(ordered_edges)
                ordered_oris = [Int8(o * base_ori) for o in reverse(ordered_oris)]
                face_steps = [(n + 1 - s2, f2, n + 1 - s1, f1, ns) for (s1, f1, s2, f2, ns) in reverse(face_steps)]
            end
        end

        len = block_dims[ordered_edges[1].bid + 1][rmhd_block_edge_axis(ordered_edges[1])]
        for e in ordered_edges
            elen = block_dims[e.bid + 1][rmhd_block_edge_axis(e)]
            elen == len || throw(DimensionMismatch("inconsistent edge length $elen vs $len in RMHD edge group"))
        end

        group_faces = RMHDEdgeGroupFace[]
        for (s1, f1, s2, f2, nsign) in face_steps
            ss1 = structured_face_frame(Int(f1)).side_sign
            neg_s, pos_s = ss1 > 0 ? (s1, s2) : (s2, s1)
            push!(group_faces, RMHDEdgeGroupFace(s1, f1, s2, f2, neg_s, pos_s, nsign))
        end

        nsect = length(ordered_edges)
        sector_faces = Vector{Tuple{Int,Int}}(undef, nsect)
        if is_closed
            for s in 1:nsect
                inc = Int[]
                for (fi, gf) in enumerate(group_faces)
                    if gf.first_sector == s || gf.second_sector == s
                        push!(inc, fi)
                    end
                end
                length(inc) == 2 || error("closed RMHD edge group sector $s has $(length(inc)) incident faces")
                sector_faces[s] = (inc[1], inc[2])
            end
        else
            for s in 1:nsect
                inc = Int[]
                for (fi, gf) in enumerate(group_faces)
                    if gf.first_sector == s || gf.second_sector == s
                        push!(inc, fi)
                    end
                end
                sector_faces[s] = length(inc) == 2 ? (inc[1], inc[2]) :
                    length(inc) == 1 ? (inc[1], 0) : (0, 0)
            end
        end

        gid += 1
        owner_rank = rank_of_block[ordered_edges[1].bid + 1]
        push!(groups, RMHDEdgeGroup(
            gid, ordered_edges, ordered_oris, group_faces, sector_faces,
            is_closed, has_interblock, len, owner_rank,
        ))
    end
    return groups
end

function _rmhd_topology_digest(
    nblocks::Int,
    block_dims::Vector{NTuple{3,Int}},
    connectivity::Dict{Tuple{Int,Int},RMHDBlockConnectivity},
    face_bc::Dict{Tuple{Int,Int},Int32},
)
    io = IOBuffer()
    write(io, "RMHD_TOPOLOGY_V1\n", Int64(nblocks), "\n")
    for d in block_dims
        write(io, Int64(d[1]), Int64(d[2]), Int64(d[3]))
    end
    for k in sort!(collect(keys(connectivity)))
        c = connectivity[k]
        write(io, Int64(k[1]), Int64(k[2]), Int64(c.src_b), Int64(c.src_f))
        for a in c.transform.source_for_destination
            write(io, Int8(a))
        end
        for t in c.image_translation
            write(io, Float64(t))
        end
    end
    for k in sort!(collect(keys(face_bc)))
        write(io, Int64(k[1]), Int64(k[2]), Int32(face_bc[k]))
    end
    return bytes2hex(SHA.sha256(take!(io)))
end

"""
    build_rmhd_multiblock_topology(block_dims, connectivity, face_bc; rank_of_block=nothing, rank=0, nprocs=1)

Construct and validate an `RMHDMultiblockTopology` from block dimensions, connectivity records,
and face BCs. Assigns blocks across MPI ranks cleanly (contiguous balanced distribution by default).
"""
function build_rmhd_multiblock_topology(
    block_dims::Vector{NTuple{3,Int}},
    connectivity::Dict{Tuple{Int,Int},RMHDBlockConnectivity},
    face_bc::Dict{Tuple{Int,Int},Int32};
    rank_of_block::Union{Nothing,Vector{Int}}=nothing,
    rank::Int=0,
    nprocs::Int=1,
    active_dimension::Union{Nothing,Int}=nothing,
)
    nblocks = length(block_dims)
    _rmhd_validate_multiblock_connectivity(nblocks, block_dims, connectivity, face_bc)
    rob = if rank_of_block === nothing
        nprocs <= nblocks || throw(ArgumentError(
            "RMHD multi-block rank count ($nprocs) cannot exceed block count ($nblocks)"))
        # Balanced contiguous block-to-rank assignment.
        out = Vector{Int}(undef, nblocks)
        for bid in 0:(nblocks - 1)
            out[bid + 1] = min(nprocs - 1, (bid * nprocs) ÷ nblocks)
        end
        out
    else
        length(rank_of_block) == nblocks || throw(DimensionMismatch("rank_of_block length must equal nblocks"))
        all(r -> 0 <= r < nprocs, rank_of_block) || throw(ArgumentError("rank_of_block entry out of range"))
        copy(rank_of_block)
    end
    local_blocks = [bid for bid in 0:(nblocks - 1) if rob[bid + 1] == rank]

    # Build unique undirected interface pairs.
    interfaces = RMHDInterfacePair[]
    seen_pairs = Set{NTuple{4,Int}}()
    pid = 0
    for (k1, conn) in sort!(collect(connectivity); by=first)
        b1, f1 = k1
        b2, f2 = conn.src_b, conn.src_f
        canon = (b1, f1) < (b2, f2) ? (b1, f1, b2, f2) : (b2, f2, b1, f1)
        canon in seen_pairs && continue
        push!(seen_pairs, canon)
        pid += 1
        t12 = conn.transform
        t21 = structured_inverse_face_transform(t12)
        pmap = structured_physical_axis_map(f1, f2, t12; require_right_handed=true)
        s1 = structured_face_frame(f1).side_sign
        s2 = structured_face_frame(f2).side_sign
        nsign = Int8(-(Int(s1) * Int(s2)))
        push!(interfaces, RMHDInterfacePair(
            pid, b1, Int8(f1), b2, Int8(f2), t12, t21, pmap, nsign, conn.image_translation,
        ))
    end

    edge_groups = _rmhd_build_edge_groups(nblocks, block_dims, connectivity, face_bc, rob)
    act_dim = active_dimension === nothing ?
        (any(d -> d[3] > 1, block_dims) ? 3 : any(d -> d[2] > 1, block_dims) ? 2 : 1) : active_dimension
    digest = _rmhd_topology_digest(nblocks, block_dims, connectivity, face_bc)
    return RMHDMultiblockTopology(
        nblocks, copy(block_dims), copy(connectivity), copy(face_bc),
        rob, local_blocks, interfaces, edge_groups, act_dim, digest,
    )
end

"""Read one Simflow HDF5 mesh block (`mesh_b<bid>.h5`) returning `(Nx, Ny, Nz, x, y, z)` in `Float64`."""
function read_rmhd_hdf5_block_mesh(path::AbstractString)
    isfile(path) || throw(ArgumentError("RMHD HDF5 mesh file not found: $path"))
    return h5open(path, "r") do fid
        if haskey(fid, "coords")
            raw = Float64.(read(fid["coords"]))
            ndims(raw) == 4 && size(raw, 1) == 3 ||
                throw(ArgumentError("malformed coords dataset in $path"))
            x = copy(@view raw[1, :, :, :])
            y = copy(@view raw[2, :, :, :])
            z = copy(@view raw[3, :, :, :])
        elseif haskey(fid, "x") && haskey(fid, "y") && haskey(fid, "z")
            x = Float64.(read(fid["x"]))
            y = Float64.(read(fid["y"]))
            z = Float64.(read(fid["z"]))
        else
            throw(ArgumentError("HDF5 mesh $path must provide coords or (x,y,z) datasets"))
        end
        nx = haskey(fid, "Nx") ? Int(read(fid["Nx"])) : size(x, 1) - 1
        ny = haskey(fid, "Ny") ? Int(read(fid["Ny"])) : size(x, 2) - 1
        nz = haskey(fid, "Nz") ? Int(read(fid["Nz"])) : size(x, 3) - 1
        size(x) == (nx + 1, ny + 1, nz + 1) && size(y) == size(x) && size(z) == size(x) ||
            throw(DimensionMismatch("node array shape in $path disagrees with (Nx,Ny,Nz)=($nx,$ny,$nz)"))
        return nx, ny, nz, x, y, z
    end
end

"""Expand nodal coordinates for every block using real neighbor coordinates across interblock interfaces."""
function rmhd_build_multiblock_geometries(
    raw_coords::Dict{Int,NTuple{3,Array{Float64,3}}},
    topology::RMHDMultiblockTopology;
    ghost::Int=NG,
    local_only::Bool=true,
)
    # Build padded nodes for requested blocks, filling interblock face ghosts directly from neighbor real nodes.
    target_bids = local_only ? topology.local_blocks : collect(0:(topology.nblocks - 1))
    geometries = Dict{Int,RMHDCurvilinearGeometry{Float64}}()
    for bid in target_bids
        x_real, y_real, z_real = raw_coords[bid]
        dims = topology.block_dims[bid + 1]
        per = ntuple(a -> get(topology.face_bc, (bid, 2 * a - 1), RMHD_BC_OUTFLOW) == RMHD_BC_PERIODIC &&
                          get(topology.face_bc, (bid, 2 * a), RMHD_BC_OUTFLOW) == RMHD_BC_PERIODIC, 3)
        x, y, z = rmhd_expand_single_block_nodes(x_real, y_real, z_real; ghost, periodic=per, precision=Float64)
        # Overwrite interblock face ghost node layers with exact neighbor block nodes (+ image_translation).
        for fid in 1:6
            haskey(topology.connectivity, (bid, fid)) || continue
            conn = topology.connectivity[(bid, fid)]
            haskey(raw_coords, conn.src_b) || continue
            nx2, ny2, nz2 = raw_coords[conn.src_b]
            d2 = topology.block_dims[conn.src_b + 1]
            f1 = structured_face_frame(fid)
            f2 = structured_face_frame(conn.src_f)
            t12 = conn.transform
            shift = conn.image_translation
            u1_ax, v1_ax, n1_ax = Int(f1.u_axis), Int(f1.v_axis), Int(f1.normal_axis)
            u2_ax, v2_ax, n2_ax = Int(f2.u_axis), Int(f2.v_axis), Int(f2.normal_axis)
            nu = dims[u1_ax]; nv = dims[v1_ax]
            for g in 1:ghost
                g <= d2[n2_ax] || continue
                n1_node = f1.side_sign < 0 ? (ghost + 1 - g) : (ghost + dims[n1_ax] + 1 + g)
                n2_node = f2.side_sign < 0 ? (1 + g) : (d2[n2_ax] + 1 - g)
                for iv in 1:(nv + 1), iu in 1:(nu + 1)
                    # Map node (iu, iv) on f1 to node on f2 via t12.
                    dst_u = let s = Int(t12.source_for_destination[u2_ax])
                        sa = abs(s)
                        val = sa == u1_ax ? iu : iv
                        s < 0 ? (dims[sa] + 2 - val) : val
                    end
                    dst_v = let s = Int(t12.source_for_destination[v2_ax])
                        sa = abs(s)
                        val = sa == u1_ax ? iu : iv
                        s < 0 ? (dims[sa] + 2 - val) : val
                    end
                    idx1 = structured_face_array_index(fid, n1_node, ghost + iu, ghost + iv)
                    idx2 = structured_face_array_index(conn.src_f, n2_node, dst_u, dst_v)
                    @inbounds begin
                        x[idx1...] = nx2[idx2...] + shift[1]
                        y[idx1...] = ny2[idx2...] + shift[2]
                        z[idx1...] = nz2[idx2...] + shift[3]
                    end
                end
            end
        end
        geometries[bid] = rmhd_build_curvilinear_geometry_from_padded_nodes(
            x, y, z; ghost, active_dimension=topology.active_dimension,
        )
    end
    return geometries
end

"""Validate physical nodal coincidence across every interblock interface modulo `image_translation`."""
function validate_rmhd_multiblock_interface_nodes(
    raw_coords::Dict{Int,NTuple{3,Array{Float64,3}}},
    topology::RMHDMultiblockTopology;
    tol_rel::Float64=1e-6,
    tol_abs::Float64=1e-10,
)
    for iface in topology.interfaces
        (haskey(raw_coords, iface.b1) && haskey(raw_coords, iface.b2)) || continue
        c1 = raw_coords[iface.b1]; c2 = raw_coords[iface.b2]
        d1 = topology.block_dims[iface.b1 + 1]; d2 = topology.block_dims[iface.b2 + 1]
        f1 = structured_face_frame(Int(iface.f1))
        f2 = structured_face_frame(Int(iface.f2))
        n1_idx = f1.side_sign < 0 ? 1 : d1[Int(f1.normal_axis)] + 1
        n2_idx = f2.side_sign < 0 ? 1 : d2[Int(f2.normal_axis)] + 1
        u1_ax, v1_ax = Int(f1.u_axis), Int(f1.v_axis)
        u2_ax, v2_ax = Int(f2.u_axis), Int(f2.v_axis)
        nu, nv = d1[u1_ax], d1[v1_ax]
        t12 = iface.transform_1to2
        shift = iface.image_translation_1to2
        max_err = 0.0
        scale = 1.0
        for iv in 1:(nv + 1), iu in 1:(nu + 1)
            dst_u = let s = Int(t12.source_for_destination[u2_ax])
                sa = abs(s); val = sa == u1_ax ? iu : iv
                s < 0 ? (d1[sa] + 2 - val) : val
            end
            dst_v = let s = Int(t12.source_for_destination[v2_ax])
                sa = abs(s); val = sa == u1_ax ? iu : iv
                s < 0 ? (d1[sa] + 2 - val) : val
            end
            i1 = structured_face_array_index(Int(iface.f1), n1_idx, iu, iv)
            i2 = structured_face_array_index(Int(iface.f2), n2_idx, dst_u, dst_v)
            p1 = (c1[1][i1...], c1[2][i1...], c1[3][i1...])
            p2 = (c2[1][i2...] + shift[1], c2[2][i2...] + shift[2], c2[3][i2...] + shift[3])
            err = hypot(p1[1] - p2[1], p1[2] - p2[2], p1[3] - p2[3])
            max_err = max(max_err, err)
            scale = max(scale, abs(p1[1]), abs(p1[2]), abs(p1[3]))
        end
        tol = max(tol_abs, tol_rel * scale)
        max_err <= tol || throw(ArgumentError(
            "nonconformal RMHD interface ($(iface.b1),$(iface.f1)) <-> ($(iface.b2),$(iface.f2)): " *
            "max node mismatch=$max_err > tol=$tol"))
    end
    return nothing
end

"""
    load_rmhd_multiblock_mesh(mesh_path; ghost=NG, rank=0, nprocs=1, rank_of_block=nothing, fallback_boundaries=nothing)

Load either a single HDF5 mesh file (`*.h5`) or a Simflow multi-block HDF5 directory
containing `mesh_b0.h5..mesh_b{N-1}.h5` and `block_connectivity.h5`.
Returns `(topology, geometries, raw_coords)`.
"""
function load_rmhd_multiblock_mesh(
    mesh_path::AbstractString;
    ghost::Int=NG,
    rank::Int=0,
    nprocs::Int=1,
    rank_of_block::Union{Nothing,Vector{Int}}=nothing,
    fallback_boundaries::Union{Nothing,NTuple{6,Int32}}=nothing,
)
    if isfile(mesh_path)
        nx, ny, nz, x, y, z = read_rmhd_hdf5_block_mesh(mesh_path)
        bcs = fallback_boundaries === nothing ? ntuple(_ -> RMHD_BC_PERIODIC, 6) : fallback_boundaries
        face_bc = Dict{Tuple{Int,Int},Int32}((0, f) => bcs[f] for f in 1:6)
        conn = Dict{Tuple{Int,Int},RMHDBlockConnectivity}()
        topology = build_rmhd_multiblock_topology([(nx, ny, nz)], conn, face_bc; rank_of_block, rank, nprocs)
        raw_coords = Dict{Int,NTuple{3,Array{Float64,3}}}(0 => (x, y, z))
        geometries = rmhd_build_multiblock_geometries(raw_coords, topology; ghost)
        return topology, geometries, raw_coords
    end
    isdir(mesh_path) || throw(ArgumentError("RMHD HDF5 mesh path does not exist: $mesh_path"))
    conn_path = joinpath(mesh_path, "block_connectivity.h5")
    if !isfile(conn_path)
        single = joinpath(mesh_path, "mesh_b0.h5")
        return load_rmhd_multiblock_mesh(single; ghost, rank, nprocs, rank_of_block, fallback_boundaries)
    end
    nblocks, conn, face_bc = h5open(conn_path, "r") do fid
        nb = Int(read(fid["Nblocks"]))
        c_raw = read(fid["connectivity"])
        rev_raw = haskey(fid, "reverse_tan") ? read(fid["reverse_tan"]) : zeros(Int64, size(c_raw, 1))
        flip_raw = haskey(fid, "flip_normal") ? read(fid["flip_normal"]) : zeros(Int64, size(c_raw, 1))
        axis_raw = haskey(fid, "axis_map") ? read(fid["axis_map"]) : nothing
        shift_raw = haskey(fid, "image_translation") ? read(fid["image_translation"]) : nothing
        fbc_raw = haskey(fid, "face_bc") ? read(fid["face_bc"]) : nothing
        cdict = Dict{Tuple{Int,Int},RMHDBlockConnectivity}()
        for row in 1:size(c_raw, 1)
            b1, f1, b2, f2 = Int(c_raw[row, 1]), Int(c_raw[row, 2]), Int(c_raw[row, 3]), Int(c_raw[row, 4])
            rev = rev_raw[row] != 0
            flip = flip_raw[row] != 0
            (b1 == 0 && f1 == 0 && b2 == 0 && f2 == 0 && !rev && !flip) && continue
            tr = if axis_raw === nothing
                structured_face_transform(f1, f2; reverse_v=rev, reverse_normal=flip)
            else
                StructuredFaceTransform(Int8(f1), Int8(f2), Tuple(Int8.(axis_raw[row, :])))
            end
            sh = shift_raw === nothing ? (0.0, 0.0, 0.0) :
                (Float64(shift_raw[row, 1]), Float64(shift_raw[row, 2]), Float64(shift_raw[row, 3]))
            cdict[(b1, f1)] = RMHDBlockConnectivity(b2, f2, tr, sh)
        end
        fdict = Dict{Tuple{Int,Int},Int32}()
        if fbc_raw !== nothing
            for bid in 0:(nb - 1), fid_i in 1:6
                fdict[(bid, fid_i)] = rmhd_bc_code_from_simflow_id(fbc_raw[bid + 1, fid_i])
            end
        else
            for bid in 0:(nb - 1), fid_i in 1:6
                fdict[(bid, fid_i)] = haskey(cdict, (bid, fid_i)) ? RMHD_BC_INTERBLOCK : RMHD_BC_OUTFLOW
            end
        end
        return nb, cdict, fdict
    end
    block_dims = Vector{NTuple{3,Int}}(undef, nblocks)
    raw_coords = Dict{Int,NTuple{3,Array{Float64,3}}}()
    for bid in 0:(nblocks - 1)
        nx, ny, nz, x, y, z = read_rmhd_hdf5_block_mesh(joinpath(mesh_path, "mesh_b$bid.h5"))
        block_dims[bid + 1] = (nx, ny, nz)
        raw_coords[bid] = (x, y, z)
    end
    topology = build_rmhd_multiblock_topology(block_dims, conn, face_bc; rank_of_block, rank, nprocs)
    validate_rmhd_multiblock_interface_nodes(raw_coords, topology)
    geometries = rmhd_build_multiblock_geometries(raw_coords, topology; ghost)
    return topology, geometries, raw_coords
end

"""Write a multi-block curvilinear mesh in Simflow's exact HDF5 format (`mesh_b*.h5` + `block_connectivity.h5`)."""
function write_rmhd_multiblock_hdf5_mesh(
    out_dir::AbstractString,
    raw_coords::Dict{Int,NTuple{3,Array{Float64,3}}},
    connectivity::Dict{Tuple{Int,Int},RMHDBlockConnectivity},
    face_bc_simflow::Dict{Tuple{Int,Int},Int},
)
    mkpath(out_dir)
    nblocks = length(raw_coords)
    nx_b = zeros(Int64, nblocks)
    ny_b = zeros(Int64, nblocks)
    nz_b = zeros(Int64, nblocks)
    for bid in 0:(nblocks - 1)
        x, y, z = raw_coords[bid]
        nx, ny, nz = size(x) .- 1
        nx_b[bid + 1] = nx; ny_b[bid + 1] = ny; nz_b[bid + 1] = nz
        h5open(joinpath(out_dir, "mesh_b$bid.h5"), "w") do f
            f["Nx"] = Int64(nx); f["Ny"] = Int64(ny); f["Nz"] = Int64(nz)
            f["coords"] = cat(reshape(x, 1, size(x)...), reshape(y, 1, size(y)...), reshape(z, 1, size(z)...); dims=1)
            f["x"] = x; f["y"] = y; f["z"] = z
        end
    end
    keys_sorted = sort!(collect(keys(connectivity)))
    nrows = length(keys_sorted)
    c_mat = zeros(Int64, max(nrows, 1), 4)
    a_mat = zeros(Int64, max(nrows, 1), 3)
    s_mat = zeros(Float64, max(nrows, 1), 3)
    if nrows == 0
        a_mat[1, :] .= (1, 2, 3)
    else
        for (row, (b1, f1)) in enumerate(keys_sorted)
            c = connectivity[(b1, f1)]
            c_mat[row, :] .= (b1, f1, c.src_b, c.src_f)
            a_mat[row, :] .= Int64.(c.transform.source_for_destination)
            s_mat[row, :] .= c.image_translation
        end
    end
    fbc_mat = zeros(Int64, nblocks, 6)
    for bid in 0:(nblocks - 1), fid in 1:6
        fbc_mat[bid + 1, fid] = Int64(get(face_bc_simflow, (bid, fid), 0))
    end
    h5open(joinpath(out_dir, "block_connectivity.h5"), "w") do f
        f["Nblocks"] = Int64(nblocks)
        f["Nx_b"] = nx_b; f["Ny_b"] = ny_b; f["Nz_b"] = nz_b
        f["connectivity"] = c_mat
        f["axis_map"] = a_mat
        f["image_translation"] = s_mat
        f["face_bc"] = fbc_mat
    end
    return out_dir
end
