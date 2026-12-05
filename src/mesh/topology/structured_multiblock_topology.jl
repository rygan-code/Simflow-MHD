# General valence-agnostic multi-block graph topology analysis.
#
# Classifies block-edge equivalence classes (arbitrary valence v = 1, 2, 3, 4, 5, ...)
# and 3D block-vertex equivalence classes without hardcoding specific valences or
# hand-picking junction types.

if !isdefined(@__MODULE__, :StructuredFaceFrame)
    include(joinpath(@__DIR__, "structured_interface_transform.jl"))
end
if !isdefined(@__MODULE__, :EdgeSingularityInfo)
    include(joinpath(@__DIR__, "..", "..", "numerics", "stabilization", "structured_topology_protection.jl"))
end

const _MULTIBLOCK_EDGE_FACE_PAIRS = (
    (3, 5), (3, 6), (4, 5), (4, 6),
    (1, 5), (1, 6), (2, 5), (2, 6),
    (1, 3), (1, 4), (2, 3), (2, 4),
)

"""
    StructuredBlockEdge(bid::Int, face_a::Int8, face_b::Int8)

Canonical 0-indexed block edge defined by the intersection of two non-opposite
local faces (`1 <= face_a < face_b <= 6`, `cld(face_a, 2) != cld(face_b, 2)`).
"""
struct StructuredBlockEdge
    bid::Int
    face_a::Int8
    face_b::Int8
    function StructuredBlockEdge(bid::Integer, fa::Integer, fb::Integer)
        f1 = Int8(min(fa, fb))
        f2 = Int8(max(fa, fb))
        1 <= f1 < f2 <= 6 || throw(ArgumentError("invalid edge face pair ($fa, $fb)"))
        cld(Int(f1), 2) != cld(Int(f2), 2) ||
            throw(ArgumentError("opposite faces ($fa, $fb) do not share an edge"))
        return new(Int(bid), f1, f2)
    end
end

"""
    StructuredBlockVertex(bid::Int, xi_hi::Bool, eta_hi::Bool, zeta_hi::Bool)

Canonical 0-indexed block vertex matching 1-based corner index
`1 + (xi_hi ? 4 : 0) + (eta_hi ? 2 : 0) + (zeta_hi ? 1 : 0)`.
"""
struct StructuredBlockVertex
    bid::Int
    xi_hi::Bool
    eta_hi::Bool
    zeta_hi::Bool
end

@inline structured_edge_key(e::StructuredBlockEdge) = (e.bid, e.face_a, e.face_b)
@inline structured_vertex_key(v::StructuredBlockVertex) = (v.bid, v.xi_hi, v.eta_hi, v.zeta_hi)

@inline function structured_vertex_index_1based(v::StructuredBlockVertex)::Int
    return 1 + (v.xi_hi ? 4 : 0) + (v.eta_hi ? 2 : 0) + (v.zeta_hi ? 1 : 0)
end

@inline function structured_vertex_from_index(bid::Integer, c::Integer)::StructuredBlockVertex
    1 <= c <= 8 || throw(ArgumentError("vertex index must be in 1:8, got $c"))
    xi_hi = ((c - 1) ÷ 4) != 0
    eta_hi = (((c - 1) % 4) ÷ 2) != 0
    zeta_hi = (((c - 1) % 4) % 2) != 0
    return StructuredBlockVertex(Int(bid), xi_hi, eta_hi, zeta_hi)
end

@inline function structured_edge_index_from_faces(fa::Integer, fb::Integer)::Int
    f1 = min(Int(fa), Int(fb))
    f2 = max(Int(fa), Int(fb))
    for (idx, pair) in pairs(_MULTIBLOCK_EDGE_FACE_PAIRS)
        pair == (f1, f2) && return idx
    end
    throw(ArgumentError("face pair ($fa, $fb) does not define a valid block edge"))
end

@inline function _topology_face_bc_value(bid::Int, fid::Int, connectivity, face_bc)::Int
    if face_bc !== nothing && haskey(face_bc, (bid, fid))
        return Int(face_bc[(bid, fid)])
    end
    return haskey(connectivity, (bid, fid)) ? 0 : 42
end

@inline function _face_transition_across_edge(
    edge::StructuredBlockEdge,
    fid::Int,
    connectivity,
    face_bc,
)
    other = fid == Int(edge.face_a) ? Int(edge.face_b) : Int(edge.face_a)
    bid = edge.bid
    bc = _topology_face_bc_value(bid, fid, connectivity, face_bc)
    if haskey(connectivity, (bid, fid))
        conn = connectivity[(bid, fid)]
        peer_bid = Int(conn.src_b)
        peer_fid = Int(conn.src_f)
        T = conn.transform
        other_axis = (other + 1) ÷ 2
        other_end = iseven(other) ? 2 : 1
        free_axis = 6 - ((fid + 1) ÷ 2) - other_axis
        peer_frame = structured_face_frame(peer_fid)
        dst_other_ax = 0
        dst_free_ax = 0
        for dst_ax in (Int(peer_frame.u_axis), Int(peer_frame.v_axis))
            s_val = Int(T.source_for_destination[dst_ax])
            if abs(s_val) == other_axis
                dst_other_ax = dst_ax
            elseif abs(s_val) == free_axis
                dst_free_ax = dst_ax
            end
        end
        if dst_other_ax == 0 || dst_free_ax == 0
            return (status=:broken, bc=bc)
        end
        s_other = Int(T.source_for_destination[dst_other_ax])
        peer_end = s_other < 0 ? (3 - other_end) : other_end
        peer_other = 2 * dst_other_ax - (peer_end == 1 ? 1 : 0)
        s_free = Int(T.source_for_destination[dst_free_ax])
        edge_ori = s_free < 0 ? Int8(-1) : Int8(1)
        peer_edge = StructuredBlockEdge(peer_bid, peer_fid, peer_other)
        cur_side = (structured_edge_key(edge), fid)
        peer_side = (structured_edge_key(peer_edge), peer_fid)
        phys_face_key = cur_side <= peer_side ? (cur_side, peer_side) : (peer_side, cur_side)
        return (
            status=:connected,
            kind=:interblock,
            peer_edge=peer_edge,
            peer_face=peer_fid,
            edge_orientation=edge_ori,
            phys_face_key=phys_face_key,
            bc=0,
        )
    elseif bc == 0
        return (status=:broken, bc=0)
    elseif bc == 2
        opp_fid = isodd(fid) ? fid + 1 : fid - 1
        opp_bc = _topology_face_bc_value(bid, opp_fid, connectivity, face_bc)
        if opp_bc != 2 || haskey(connectivity, (bid, opp_fid))
            return (status=:broken, bc=2)
        end
        peer_edge = StructuredBlockEdge(bid, opp_fid, other)
        cur_side = (structured_edge_key(edge), fid)
        peer_side = (structured_edge_key(peer_edge), opp_fid)
        phys_face_key = cur_side <= peer_side ? (cur_side, peer_side) : (peer_side, cur_side)
        return (
            status=:connected,
            kind=:periodic,
            peer_edge=peer_edge,
            peer_face=opp_fid,
            edge_orientation=Int8(1),
            phys_face_key=phys_face_key,
            bc=2,
        )
    else
        return (status=:boundary, bc=bc)
    end
end

function _two_hop_diagonal_commutative_v4(
    start_edge::StructuredBlockEdge,
    connectivity,
    face_bc,
)::Bool
    tr_a1 = _face_transition_across_edge(start_edge, Int(start_edge.face_a), connectivity, face_bc)
    tr_b1 = _face_transition_across_edge(start_edge, Int(start_edge.face_b), connectivity, face_bc)
    tr_a1.status === :connected && tr_b1.status === :connected || return false
    edge_a = tr_a1.peer_edge
    edge_b = tr_b1.peer_edge
    edge_a != edge_b || return false
    edge_a != start_edge && edge_b != start_edge || return false

    next_face_a = tr_a1.peer_face == Int(edge_a.face_a) ? Int(edge_a.face_b) : Int(edge_a.face_a)
    next_face_b = tr_b1.peer_face == Int(edge_b.face_a) ? Int(edge_b.face_b) : Int(edge_b.face_a)
    tr_a2 = _face_transition_across_edge(edge_a, next_face_a, connectivity, face_bc)
    tr_b2 = _face_transition_across_edge(edge_b, next_face_b, connectivity, face_bc)
    tr_a2.status === :connected && tr_b2.status === :connected || return false

    diag_ab = tr_a2.peer_edge
    diag_ba = tr_b2.peer_edge
    ori_ab = Int8(tr_a1.edge_orientation * tr_a2.edge_orientation)
    ori_ba = Int8(tr_b1.edge_orientation * tr_b2.edge_orientation)

    diag_ab == diag_ba || return false
    diag_ab != start_edge || return false
    ori_ab == ori_ba || return false
    return true
end

"""
    build_multiblock_edge_equivalence_groups(Nblocks::Int, connectivity, face_bc)

Partition all `12 * Nblocks` block edges into connected equivalence classes across
interblock and periodic interfaces, classifying each group in a completely
valence-agnostic manner (only closed `v == 4` commutative 4-cycles and compatible
`v <= 2` open boundary seams are regular; all `v != 4` closed interior/periodic
cycles and open `v >= 3` or conflicting-BC chains are singular).
"""
function build_multiblock_edge_equivalence_groups(
    Nblocks::Int,
    connectivity,
    face_bc,
)
    visited = Set{StructuredBlockEdge}()
    groups = NamedTuple[]

    for bid in 0:(Nblocks - 1), e_idx in 1:12
        fa, fb = _MULTIBLOCK_EDGE_FACE_PAIRS[e_idx]
        seed = StructuredBlockEdge(bid, fa, fb)
        seed in visited && continue

        orientations = Dict{StructuredBlockEdge,Int8}(seed => Int8(1))
        pending = StructuredBlockEdge[seed]
        edges = StructuredBlockEdge[]
        phys_faces = Set{Any}()
        boundary_bcs = Int[]
        has_broken = false
        orientation_conflict = false
        has_self_loop = false
        non_simple_degree = false

        while !isempty(pending)
            cur = pop!(pending)
            cur in visited && continue
            push!(visited, cur)
            push!(edges, cur)

            deg = 0
            for fid in (Int(cur.face_a), Int(cur.face_b))
                tr = _face_transition_across_edge(cur, fid, connectivity, face_bc)
                if tr.status === :connected
                    nb = tr.peer_edge
                    nb == cur && (has_self_loop = true)
                    deg += 1
                    push!(phys_faces, tr.phys_face_key)
                    expected = Int8(orientations[cur] * tr.edge_orientation)
                    if haskey(orientations, nb)
                        orientations[nb] == expected || (orientation_conflict = true)
                    else
                        orientations[nb] = expected
                    end
                    nb in visited || push!(pending, nb)
                elseif tr.status === :boundary
                    push!(boundary_bcs, tr.bc)
                else
                    has_broken = true
                end
            end
            deg > 2 && (non_simple_degree = true)
        end

        sort!(edges, by=structured_edge_key)
        valence = length(edges)
        face_count = length(phys_faces)
        is_closed = !has_broken && isempty(boundary_bcs) && !has_self_loop &&
                    !non_simple_degree && face_count == valence

        is_singular = if has_broken || orientation_conflict || has_self_loop || non_simple_degree
            true
        elseif is_closed
            !(valence == 4 && _two_hop_diagonal_commutative_v4(edges[1], connectivity, face_bc))
        else
            # Open boundary-touching edge chain
            if valence == 1
                false
            elseif valence == 2
                length(boundary_bcs) == 2 && boundary_bcs[1] != boundary_bcs[2]
            else
                true
            end
        end

        push!(groups, (
            edges=edges,
            valence=valence,
            face_count=face_count,
            is_closed=is_closed,
            is_singular=is_singular,
            boundary_bcs=boundary_bcs,
        ))
    end
    return groups
end

@inline function _vertex_lies_on_face(v::StructuredBlockVertex, fid::Int)::Bool
    n_ax = (fid + 1) ÷ 2
    is_hi = iseven(fid)
    v_hi = n_ax == 1 ? v.xi_hi : (n_ax == 2 ? v.eta_hi : v.zeta_hi)
    return v_hi == is_hi
end

@inline function _vertex_cross_face(
    v::StructuredBlockVertex,
    fid::Int,
    connectivity,
    face_bc,
)
    bid = v.bid
    bc = _topology_face_bc_value(bid, fid, connectivity, face_bc)
    if haskey(connectivity, (bid, fid))
        conn = connectivity[(bid, fid)]
        peer_bid = Int(conn.src_b)
        peer_fid = Int(conn.src_f)
        T = conn.transform
        peer_n_ax = (peer_fid + 1) ÷ 2
        s_in = (v.xi_hi, v.eta_hi, v.zeta_hi)
        peer_s = ntuple(3) do dst_ax
            if dst_ax == peer_n_ax
                return iseven(peer_fid)
            else
                s_val = Int(T.source_for_destination[dst_ax])
                src_ax = abs(s_val)
                return s_val < 0 ? !s_in[src_ax] : s_in[src_ax]
            end
        end
        return (
            status=:connected,
            peer_vertex=StructuredBlockVertex(peer_bid, peer_s[1], peer_s[2], peer_s[3]),
            bc=0,
        )
    elseif bc == 0
        return (status=:broken, bc=0)
    elseif bc == 2
        opp_fid = isodd(fid) ? fid + 1 : fid - 1
        opp_bc = _topology_face_bc_value(bid, opp_fid, connectivity, face_bc)
        if opp_bc != 2 || haskey(connectivity, (bid, opp_fid))
            return (status=:broken, bc=2)
        end
        n_ax = (fid + 1) ÷ 2
        s_in = (v.xi_hi, v.eta_hi, v.zeta_hi)
        peer_s = ntuple(d -> d == n_ax ? !s_in[d] : s_in[d], 3)
        return (
            status=:connected,
            peer_vertex=StructuredBlockVertex(bid, peer_s[1], peer_s[2], peer_s[3]),
            bc=2,
        )
    else
        return (status=:boundary, bc=bc)
    end
end

@inline function _vertex_incident_edge_indices(v::StructuredBlockVertex)::NTuple{3,Int}
    zs = v.xi_hi ? 1 : 0
    ys = v.eta_hi ? 1 : 0
    xs = v.zeta_hi ? 1 : 0
    return (
        1 + ys * 2 + xs,
        5 + zs * 2 + xs,
        9 + zs * 2 + ys,
    )
end

@inline function _vertex_incident_faces(v::StructuredBlockVertex)::NTuple{3,Int}
    return (v.xi_hi ? 2 : 1, v.eta_hi ? 4 : 3, v.zeta_hi ? 6 : 5)
end

"""
    build_multiblock_vertex_equivalence_groups(Nblocks::Int, connectivity, face_bc, is_edge_singular, edge_valence)

Partition all `8 * Nblocks` 3D block vertices into connected equivalence classes
and flag genuine 3D topological vertex singularities while avoiding false positives
on pure 2D extruded edge singularities (where `incident_singular_edges == 1` and
the 3D vertex valence matches `(edge_valence) * 2^(1 - m_free)`).
"""
function build_multiblock_vertex_equivalence_groups(
    Nblocks::Int,
    connectivity,
    face_bc,
    is_edge_singular::BitArray{2},
    edge_valence::Matrix{Int},
)
    visited = Set{StructuredBlockVertex}()
    groups = NamedTuple[]

    for bid in 0:(Nblocks - 1), c in 1:8
        seed = structured_vertex_from_index(bid, c)
        seed in visited && continue

        pending = StructuredBlockVertex[seed]
        vertices = StructuredBlockVertex[]
        has_broken = false
        phys_boundary_counts = Int[]
        incident_sing_counts = Int[]

        while !isempty(pending)
            cur = pop!(pending)
            cur in visited && continue
            push!(visited, cur)
            push!(vertices, cur)

            f1, f2, f3 = _vertex_incident_faces(cur)
            m_phys = 0
            for fid in (f1, f2, f3)
                tr = _vertex_cross_face(cur, fid, connectivity, face_bc)
                if tr.status === :connected
                    nb = tr.peer_vertex
                    nb in visited || push!(pending, nb)
                elseif tr.status === :boundary
                    m_phys += 1
                else
                    has_broken = true
                end
            end
            push!(phys_boundary_counts, m_phys)

            inc_edges = _vertex_incident_edge_indices(cur)
            n_sing_e = count(e -> is_edge_singular[cur.bid + 1, e], inc_edges)
            push!(incident_sing_counts, n_sing_e)
        end

        sort!(vertices, by=structured_vertex_key)
        v_val = length(vertices)
        mixed_m = length(unique(phys_boundary_counts)) != 1
        max_sing_edges = maximum(incident_sing_counts)
        m_common = phys_boundary_counts[1]

        is_singular_3d = if has_broken || mixed_m
            true
        elseif max_sing_edges >= 2
            # Multiple singular edges converge at a true 3D junction vertex
            true
        elseif max_sing_edges == 0
            # Regular Cartesian corner of m physical boundary planes always has 2^(3 - m) blocks
            v_val != (1 << (3 - m_common))
        else
            # Exactly 1 singular edge incident (e.g., 2D extruded v=3 edge hitting an axial boundary/periodic wrap):
            # regular iff vertex valence matches (single singular edge's valence) * (1 or 2 along free axis)
            # AND every member shares consistent boundary layout along the singular edge's free axis.
            matches_extruded = all(vertices) do vtx
                e1, e2, e3 = _vertex_incident_edge_indices(vtx)
                sing_e = is_edge_singular[vtx.bid + 1, e1] ? e1 :
                         (is_edge_singular[vtx.bid + 1, e2] ? e2 : e3)
                eval_v = edge_valence[vtx.bid + 1, sing_e]
                free_ax = 6 - ((_MULTIBLOCK_EDGE_FACE_PAIRS[sing_e][1] + 1) ÷ 2) -
                          ((_MULTIBLOCK_EDGE_FACE_PAIRS[sing_e][2] + 1) ÷ 2)
                free_fid = _vertex_incident_faces(vtx)[free_ax]
                free_bc = _topology_face_bc_value(vtx.bid, free_fid, connectivity, face_bc)
                free_is_open_phys = (free_bc != 0 && free_bc != 2)
                expected_3d = eval_v * (free_is_open_phys ? 1 : 2)
                return v_val == expected_3d
            end
            !matches_extruded
        end

        push!(groups, (
            vertices=vertices,
            vertex_valence=v_val,
            physical_boundary_count=m_common,
            max_singular_edges=max_sing_edges,
            is_singular_3d=is_singular_3d,
        ))
    end
    return groups
end

"""
    detect_topology_singularities(Nblocks::Int, connectivity, face_bc) -> EdgeSingularityInfo

Compute the full valence-agnostic `EdgeSingularityInfo` table from mesh `connectivity`
and `face_bc` maps. Closed interior edges are regular iff `valence == 4` and 2-hop
diagonal exchanges commute; all other closed interior valences (`v = 3, 5, 6, ...`),
non-manifold open chains (`v >= 3` or conflicting boundary types), and true 3D
vertex singularities are flagged automatically.
"""
function detect_topology_singularities(
    Nblocks::Int,
    connectivity,
    face_bc,
)::EdgeSingularityInfo
    n_alloc = max(Nblocks, 1)
    is_edge = falses(n_alloc, 12)
    is_corner = falses(n_alloc, 8, 1)
    edge_valence = zeros(Int, n_alloc, 12)
    edge_is_closed = falses(n_alloc, 12)
    vertex_valence = zeros(Int, n_alloc, 8)
    Nblocks >= 1 || return EdgeSingularityInfo(is_edge, is_corner, 1, edge_valence, edge_is_closed, vertex_valence)

    edge_groups = build_multiblock_edge_equivalence_groups(Nblocks, connectivity, face_bc)
    for g in edge_groups
        for e in g.edges
            b1 = e.bid + 1
            e_idx = structured_edge_index_from_faces(e.face_a, e.face_b)
            is_edge[b1, e_idx] = g.is_singular
            edge_valence[b1, e_idx] = g.valence
            edge_is_closed[b1, e_idx] = g.is_closed
        end
    end

    vertex_groups = build_multiblock_vertex_equivalence_groups(
        Nblocks, connectivity, face_bc, is_edge, edge_valence,
    )
    for vg in vertex_groups
        for v in vg.vertices
            b1 = v.bid + 1
            c_idx = structured_vertex_index_1based(v)
            vertex_valence[b1, c_idx] = vg.vertex_valence
            is_corner[b1, c_idx, 1] = vg.is_singular_3d
        end
    end

    return EdgeSingularityInfo(
        is_edge, is_corner, Nblocks, edge_valence, edge_is_closed, vertex_valence,
    )
end
