# Mesh-topology singularity detection and reconstruction smoothness protection.

# =============================================================================
# Topology Singularity Smoothness Protection
#
# =============================================================================
# structured_topology_protection.jl
#
# General (mesh-agnostic) detection of multi-block edge singularities and
# adaptive WENO5 upwind-parameter (ϕ) boost to suppress topology-induced
# reconstruction artifacts.
#
# Design spec: docs/superpowers/specs/2026-06-20-topology-singularity-protection.md
#
# Core idea: a block edge (the line where two of the block's six faces meet)
# is a "singularity edge" iff BOTH faces are interblock AND they connect to
# DIFFERENT neighbor blocks. This captures any ≥3-block junction along a
# line, regardless of whether the interface geometry is smooth. The existing
# `apply_geometric_smoothness_protection!` in structured_interface_protection.jl catches geometrically
# non-smooth interfaces (face-normal angle jump, area-ratio stretch) but
# misses topologically singular but geometrically smooth interfaces — exactly
# the butterfly O-grid case where 5 blocks meet at continuous-metric edges.
#
# This module provides:
#   - EdgeSingularityInfo: per-block, per-edge singularity table
#   - detect_edge_singularities(face_bc, neighbors, n_blocks): build the table
#   - is_near_singularity_edge(bid, i, j, k, ...): per-cell query
#   - apply_topology_smoothness_protection!(...): boost ϕ near singularity edges
#
# Face convention (1-indexed throughout, matching structured_interface_transform.jl):
#   face 1 = ξ- (i low),   face 2 = ξ+ (i high)
#   face 3 = η- (j low),   face 4 = η+ (j high)
#   face 5 = ζ- (k low),   face 6 = ζ+ (k high)
#
# BC convention (matching block_connectivity.h5 `face_bc`):
#   0  = interblock
#   2  = periodic (self-loop)
#   11 = symmetry
#   42 = wall (diffrot_wall, etc.)
#   other positive = other non-interblock

# ─────────────────────────────────────────────────────────────────────────
# Configuration constants (Q1-Q4 all = "A" per user approval 2026-06-20)
# ─────────────────────────────────────────────────────────────────────────

# Number of cell layers from a singularity edge within which ϕ is boosted.
# Q2 = A: same as existing `_CROSSTYPE_N_PROTECT = 4`.
const _TOPO_N_PROTECT::Int = 4

# ϕ boost profile for layers 1..n_protect (layer 1 = closest to the edge).
# Q1 = A: same as existing `_CROSSTYPE_PHI = [1.0, 1.0, 0.8, 0.6]`.
#   ϕ = 1.0  → pure first-order Godunov upwind (full WENO5 → 1st-order degrade)
#   ϕ = 0.6  → 60% upwind + 40% central (mild degrade)
const _TOPO_PHI_PROFILE::Vector{Float64} = [1.0, 1.0, 0.8, 0.6]

# Q4 = A: corners (3-face, 4+-block junctions) use the same profile as edges.
# No extra layer, no stronger profile. The corner-detection logic below still
# runs and is exposed in EdgeSingularityInfo for future tuning, but by default
# `apply_topology_smoothness_protection!` treats corners and edges identically.

# ─────────────────────────────────────────────────────────────────────────
# Block-edge topology
# ─────────────────────────────────────────────────────────────────────────
#
# Each block has 12 edges. We index them 1..12 in a fixed order so that the
# singularity table is a (n_blocks, 12) bit array. The 12 edges are grouped
# by the axis they run along:
#
#   Edges  1..4  run along ξ (i direction), at the 4 (η, ζ) corner pairs:
#       1: (η-, ζ-)    2: (η-, ζ+)    3: (η+, ζ-)    4: (η+, ζ+)
#   Edges  5..8  run along η (j direction), at the 4 (ξ, ζ) corner pairs:
#       5: (ξ-, ζ-)    6: (ξ-, ζ+)    7: (ξ+, ζ-)    8: (ξ+, ζ+)
#   Edges  9..12 run along ζ (k direction), at the 4 (ξ, η) corner pairs:
#       9: (ξ-, η-)   10: (ξ-, η+)   11: (ξ+, η-)   12: (ξ+, η+)
#
# For each edge we record the two faces that meet at it (face_a, face_b).
# An edge is a singularity iff:
#   (a) both face_a and face_b are interblock (face_bc == 0), AND
#   (b) neighbors[block, face_a] != neighbors[block, face_b].
# Periodic faces (face_bc == 2) are treated as self-loops: they count as
# interblock with neighbor == block itself, so an edge between a periodic
# face and an interblock face has neighbor_a == block != neighbor_b → NOT a
# singularity (only 2 physical blocks involved: self + 1 other). This matches
# the spec's "periodic counts as self-neighbor" rule (§8.1).

# Static table: edge index → (face_a, face_b) pair
const _EDGE_FACE_PAIRS::Tuple{Tuple{Int,Int},Tuple{Int,Int},Tuple{Int,Int},Tuple{Int,Int},
                              Tuple{Int,Int},Tuple{Int,Int},Tuple{Int,Int},Tuple{Int,Int},
                              Tuple{Int,Int},Tuple{Int,Int},Tuple{Int,Int},Tuple{Int,Int}} = (
    # Edges along ξ (i): (η, ζ) corner pairs
    (3, 5), (3, 6), (4, 5), (4, 6),
    # Edges along η (j): (ξ, ζ) corner pairs
    (1, 5), (1, 6), (2, 5), (2, 6),
    # Edges along ζ (k): (ξ, η) corner pairs
    (1, 3), (1, 4), (2, 3), (2, 4),
)

# For each edge, the axis it runs along: 1=ξ(i), 2=η(j), 3=ζ(k).
# Used by is_near_singularity_edge to know which index varies freely along
# the edge and which two indices are pinned near a corner.
const _EDGE_AXIS::NTuple{12,Int} = (
    1, 1, 1, 1,   # edges 1-4 run along ξ (i)
    2, 2, 2, 2,   # edges 5-8 run along η (j)
    3, 3, 3, 3,   # edges 9-12 run along ζ (k)
)

# For each edge, the two "pinned" face indices and their sign (low/high).
# face_sign = -1 for low face (face 1,3,5), +1 for high face (face 2,4,6).
# This lets is_near_singularity_edge compute layer distance in index space.
# Layout: (axis_idx_a, is_high_a, axis_idx_b, is_high_b) where axis_idx is
# 1=i, 2=j, 3=k corresponding to face 1/2, 3/4, 5/6.
const _EDGE_PINS::NTuple{12, NTuple{4, Int}} = (
    # edges 1-4 along ξ: pin (η, ζ)
    (2, 0, 3, 0), (2, 0, 3, 1), (2, 1, 3, 0), (2, 1, 3, 1),
    # edges 5-8 along η: pin (ξ, ζ)
    (1, 0, 3, 0), (1, 0, 3, 1), (1, 1, 3, 0), (1, 1, 3, 1),
    # edges 9-12 along ζ: pin (ξ, η)
    (1, 0, 2, 0), (1, 0, 2, 1), (1, 1, 2, 0), (1, 1, 2, 1),
)

# ─────────────────────────────────────────────────────────────────────────
# EdgeSingularityInfo
# ─────────────────────────────────────────────────────────────────────────

"""
    EdgeSingularityInfo

Per-block, per-edge, and per-vertex topology table produced by
`detect_topology_singularities` (or legacy `detect_edge_singularities`).

Fields:
- `is_singularity_edge::BitArray{2}`: shape `(n_blocks, 12)`, `true` if the
  edge is a topological multi-block junction singularity.
- `is_singularity_corner::BitArray{3}`: shape `(n_blocks, 8, 1)` — `true` if
  corner vertex `1..8` is a 3D topological vertex singularity (`>=2` singular
  incident edges, non-Cartesian vertex valence `!= 2^(3-m)`, or mismatched
  boundary vertex counts). Corner index `1..8` maps to `(ξ±, η±, ζ±)` in
  lexicographic order `(---, --+, -+-, -++, +--, +-+, ++-, +++)`.
- `n_blocks::Int`: number of blocks.
- `edge_valence::Matrix{Int}`: shape `(n_blocks, 12)`, number of local block
  edges in each edge's equivalence class (`0` when unpopulated by legacy path).
- `edge_is_closed::BitMatrix`: shape `(n_blocks, 12)`, `true` if the edge
  equivalence class forms a closed interior/periodic cycle.
- `vertex_valence::Matrix{Int}`: shape `(n_blocks, 8)`, number of block
  vertices in each 3D vertex equivalence class (`0` when unpopulated).
"""
struct EdgeSingularityInfo
    is_singularity_edge::BitArray{2}
    is_singularity_corner::BitArray{3}
    n_blocks::Int
    edge_valence::Matrix{Int}
    edge_is_closed::BitMatrix
    vertex_valence::Matrix{Int}
end

EdgeSingularityInfo(
    is_singularity_edge::BitArray{2},
    is_singularity_corner::BitArray{3},
    n_blocks::Int,
) = EdgeSingularityInfo(
    is_singularity_edge,
    is_singularity_corner,
    n_blocks,
    zeros(Int, n_blocks, 12),
    falses(n_blocks, 12),
    zeros(Int, n_blocks, 8),
)

"""
    detect_edge_singularities(face_bc, neighbors, n_blocks) -> EdgeSingularityInfo

Build the per-block edge singularity table from the mesh connectivity data.

Arguments:
- `face_bc::AbstractArray{Int,2}`: shape `(n_blocks, 6)`, BC type per block
  per face. `0` = interblock, `2` = periodic (self-loop), other = wall/sym.
- `neighbors::AbstractArray{Int,2}`: shape `(n_blocks, 6)`, neighbor block
  id (1-indexed) for each face. For periodic faces, `neighbors[b,f] = b`
  (self-loop). For non-interblock faces, value is ignored.
- `n_blocks::Int`: number of blocks.

Returns an `EdgeSingularityInfo` with the singularity flags populated.
"""
function detect_edge_singularities(face_bc::AbstractArray{Int,2},
                                    neighbors::AbstractArray{Int,2},
                                    n_blocks::Int)::EdgeSingularityInfo
    is_edge = falses(n_blocks, 12)
    is_corner = falses(n_blocks, 8, 1)

    for b in 1:n_blocks
        for e in 1:12
            fa, fb = _EDGE_FACE_PAIRS[e]
            bc_a = face_bc[b, fa]
            bc_b = face_bc[b, fb]
            # Only interblock (0) faces count toward a multi-block junction.
            # Periodic (2) is a self-loop — it does not introduce a distinct
            # neighbor block, so an edge between a periodic face and an
            # interblock face is NOT a singularity (only 2 physical blocks:
            # self + 1 other). Walls/sym have no neighbor at all.
            if bc_a != 0
                continue
            end
            if bc_b != 0
                continue
            end
            n_a = neighbors[b, fa]
            n_b = neighbors[b, fb]
            # Singularity iff the two neighbors differ. This catches any
            # ≥3-block junction (self + 2 distinct others).
            if n_a != n_b
                is_edge[b, e] = true
            end
        end

        # Corner detection: 8 corners, each is the meeting of 3 mutually
        # adjacent faces. A corner is a "triple singularity" iff all 3 of
        # its edge pairs are singularity edges. Corner → edge mapping:
        #   corner 1 (ξ-,η-,ζ-): edges 1(η-ζ), 5(ξ-ζ), 9(ξ-η)  -- all 3 share this corner
        #   corner 2 (ξ-,η-,ζ+): edges 2, 6, 10
        #   corner 3 (ξ-,η+,ζ-): edges 3, 7, 11
        #   corner 4 (ξ-,η+,ζ+): edges 4, 8, 12
        #   corner 5 (ξ+,η-,ζ-): edges 1, 5, 9   -- ξ+ also touches these? No.
        # Actually each edge spans the FULL ξ range (for ξ-edges), so edge 1
        # touches BOTH ξ- and ξ+ corners. The corner→edge mapping is:
        #   corner (ξs, ηs, ζs) where s∈{-,+}:
        #     ξ-edge  = the (η, ζ) edge: index based on (ηs, ζs)
        #     η-edge  = the (ξ, ζ) edge: index 4 + based on (ξs, ζs)
        #     ζ-edge  = the (ξ, η) edge: index 8 + based on (ξs, ηs)
        # We compute corner singularity as: all three of its edges are singular.
        for c in 1:8
            # Decode corner c into (ξs, ηs, ζs) with s ∈ {0=low, 1=high}
            zs = (c - 1) ÷ 4       # 0 or 1  (ξ sign: 0=-, 1=+)
            ys = ((c - 1) % 4) ÷ 2 # 0 or 1  (η sign)
            xs = ((c - 1) % 4) % 2 # 0 or 1  (ζ sign)
            # ξ-edge index: 1..4, based on (ηs, ζs) = (ys, xs)
            #   (η-,ζ-)=1, (η-,ζ+)=2, (η+,ζ-)=3, (η+,ζ+)=4
            e_xi = 1 + ys*2 + xs
            # η-edge index: 5..8, based on (ξs, ζs) = (zs, xs)
            e_eta = 5 + zs*2 + xs
            # ζ-edge index: 9..12, based on (ξs, ηs) = (zs, ys)
            e_zeta = 9 + zs*2 + ys
            if is_edge[b, e_xi] && is_edge[b, e_eta] && is_edge[b, e_zeta]
                is_corner[b, c, 1] = true
            end
        end
    end

    return EdgeSingularityInfo(is_edge, is_corner, n_blocks)
end

# ─────────────────────────────────────────────────────────────────────────
# Per-cell query
# ─────────────────────────────────────────────────────────────────────────

"""
    is_near_singularity_edge(bid, i, j, k, NG, nxp, nyp, nzp, sing, n_protect) -> Bool

Return `true` if cell `(i, j, k)` of block `bid` is within `n_protect` index
layers of any singularity edge of that block.

`bid` is 1-indexed (matching the `face_bc`/`neighbors` convention). `i, j, k`
are 1-indexed cell indices in the full padded array (ghosts at 1..NG and
Nx+NG+1..Nx+2*NG). `nxp, nyp, nzp` are the INTERIOR extents (without ghosts).

Layer distance is computed in index space: for an edge along ξ pinned at
(j_pin, k_pin), the distance of cell (i, j, k) is `max(|j - j_pin|, |k - k_pin|)`
(in interior-index space, i.e. relative to NG+1). The cell is "near" if this
distance is ≤ n_protect - 1 (layer 1 = on the edge, distance 0).
"""
function is_near_singularity_edge(bid::Int, i::Int, j::Int, k::Int,
                                   NG::Int, nxp::Int, nyp::Int, nzp::Int,
                                   sing::EdgeSingularityInfo,
                                   n_protect::Int)::Bool
    # Convert to interior-relative indices (1 = first interior cell)
    ii = i - NG
    jj = j - NG
    kk = k - NG
    # Quick reject: must be in or near the padded interior
    if ii < 1 - n_protect || ii > nxp + n_protect
        return false
    end
    if jj < 1 - n_protect || jj > nyp + n_protect
        return false
    end
    if kk < 1 - n_protect || kk > nzp + n_protect
        return false
    end

    for e in 1:12
        if !sing.is_singularity_edge[bid, e]
            continue
        end
        # Decode the two pinned axes for this edge
        axis_a, high_a, axis_b, high_b = _EDGE_PINS[e]
        # Compute the pinned interior index for each axis.
        # For a "low" face (high=0), the edge is at interior index 1.
        # For a "high" face (high=1), the edge is at interior index N (extent).
        # axis: 1=i, 2=j, 3=k
        pin_a = if axis_a == 1
            high_a == 0 ? 1 : nxp
        elseif axis_a == 2
            high_a == 0 ? 1 : nyp
        else
            high_a == 0 ? 1 : nzp
        end
        pin_b = if axis_b == 1
            high_b == 0 ? 1 : nxp
        elseif axis_b == 2
            high_b == 0 ? 1 : nyp
        else
            high_b == 0 ? 1 : nzp
        end
        # Distance from the cell to the edge in the pinned plane.
        # The free axis (the one not in {axis_a, axis_b}) doesn't matter —
        # the edge runs along it.
        coord_a = axis_a == 1 ? ii : (axis_a == 2 ? jj : kk)
        coord_b = axis_b == 1 ? ii : (axis_b == 2 ? jj : kk)
        dist = max(abs(coord_a - pin_a), abs(coord_b - pin_b))
        if dist <= n_protect - 1
            return true
        end
    end
    return false
end

"""
    is_near_singularity_vertex(bid, i, j, k, NG, nxp, nyp, nzp, sing, n_protect) -> Bool

Return `true` if cell `(i, j, k)` (padded 1-based) of 1-based block `bid` is within
`n_protect` index layers (Chebyshev distance `<= n_protect - 1`) of any 3D vertex
singularity flagged in `sing.is_singularity_corner[bid, :, 1]`.
"""
function is_near_singularity_vertex(bid::Int, i::Int, j::Int, k::Int,
                                     NG::Int, nxp::Int, nyp::Int, nzp::Int,
                                     sing::EdgeSingularityInfo,
                                     n_protect::Int)::Bool
    1 <= bid <= sing.n_blocks || return false
    ii = i - NG
    jj = j - NG
    kk = k - NG
    (ii >= 1 - n_protect && ii <= nxp + n_protect) || return false
    (jj >= 1 - n_protect && jj <= nyp + n_protect) || return false
    (kk >= 1 - n_protect && kk <= nzp + n_protect) || return false

    for c in 1:8
        sing.is_singularity_corner[bid, c, 1] || continue
        xi_hi = ((c - 1) ÷ 4) != 0
        eta_hi = (((c - 1) % 4) ÷ 2) != 0
        zeta_hi = (((c - 1) % 4) % 2) != 0
        pin_i = xi_hi ? nxp : 1
        pin_j = eta_hi ? nyp : 1
        pin_k = zeta_hi ? nzp : 1
        dist = max(abs(ii - pin_i), abs(jj - pin_j), abs(kk - pin_k))
        dist <= n_protect - 1 && return true
    end
    return false
end

# ─────────────────────────────────────────────────────────────────────────
# ϕ boost (host-side, mirrors apply_geometric_smoothness_protection!)
# ─────────────────────────────────────────────────────────────────────────

"""
    apply_topology_smoothness_protection!(
        Lin_j, ΔLin_j, phi_j,
        Lin_k, ΔLin_k, phi_k,
        bid, nxp, nyp, nzp, NG, sing;
        n_protect = _TOPO_N_PROTECT,
        phi_profile = _TOPO_PHI_PROFILE,
        verbose = false,
        offsets = (0, 0, 0),
        global_dims = (nxp, nyp, nzp)
    )

Boost the WENO5 upwind parameter ϕ for cells near any singularity edge of
block `bid`. This is the topological complement to
`apply_geometric_smoothness_protection!`: it catches multi-block junction
singularities that the geometric criterion (face-normal angle, area stretch)
misses.

The boost profile and layer count default to Q1=A and Q2=A (matching the
existing geometric protection): `[1.0, 1.0, 0.8, 0.6]` over 4 layers.

This function modifies `phi_j` and `phi_k` in place. If a cell is already
boosted by the geometric protection (ϕ already high), the topological
boost only raises it further if its profile value is larger (Q3=A: take max).
"""
function apply_topology_smoothness_protection!(
    Lin_j, ΔLin_j, phi_j,
    Lin_k, ΔLin_k, phi_k,
    bid::Int, nxp::Int, nyp::Int, nzp::Int, NG::Int,
    sing::EdgeSingularityInfo;
    n_protect::Int = _TOPO_N_PROTECT,
    phi_profile::Vector{Float64} = _TOPO_PHI_PROFILE,
    verbose::Bool = false,
    offsets::NTuple{3,Int} = (0, 0, 0),
    global_dims::NTuple{3,Int} = (nxp, nyp, nzp),
    Lin_i = nothing,
    ΔLin_i = nothing,
    phi_i = nothing,
    face_bc = nothing,
    face_bc_bid::Int = bid - 1,
    enforce_tier2_taper::Bool = false,
    intf_filter_i = nothing,
    intf_filter_j = nothing,
    intf_filter_k = nothing,
    wlsq_narrow_mode::Bool = false,
    Lin_R_i = nothing,
    ΔLin_R_i = nothing,
    Lin_R_j = nothing,
    ΔLin_R_j = nothing,
    Lin_R_k = nothing,
    ΔLin_R_k = nothing,
)
    1 <= bid <= sing.n_blocks || return 0
    FTl = eltype(phi_j)
    n_eff = min(n_protect, length(phi_profile))
    n_boosted = 0
    bid_zero = face_bc_bid
    tier2_central = (_CD2_C, _CD4_C, _CD6_C)
    tier2_delta   = (_Δ_CD2, _Δ_CD4, _Δ_CD6)

    @inline function cross_seam_distance(pos_global::Int, n_glob::Int, lo_face::Int, hi_face::Int)
        face_bc === nothing && return 999
        dmin = 999
        if Int32(get(face_bc, (bid_zero, lo_face), Int32(-1))) == Int32(0)
            dmin = min(dmin, abs(pos_global))
        end
        if Int32(get(face_bc, (bid_zero, hi_face), Int32(-1))) == Int32(0)
            dmin = min(dmin, abs(n_glob - pos_global))
        end
        return dmin
    end

    if Lin_i !== nothing && ΔLin_i !== nothing && phi_i !== nothing
        nx_g = global_dims[1]
        ox = offsets[1]
        @inbounds for i in NG:(nxp + NG)
            ii = ox + (i - NG)
            min_layer = n_eff + 1
            for e in 1:12
                sing.is_singularity_edge[bid, e] || continue
                axis_a, high_a, axis_b, high_b = _EDGE_PINS[e]
                (axis_a == 1 || axis_b == 1) || continue
                if axis_a == 1
                    pin_a = high_a == 0 ? 0 : nx_g
                    dist = abs(ii - pin_a)
                else
                    pin_b = high_b == 0 ? 0 : nx_g
                    dist = abs(ii - pin_b)
                end
                layer = dist + 1
                layer < min_layer && (min_layer = layer)
            end
            min_layer > n_eff && continue
            if wlsq_narrow_mode
                min_layer <= 2 && continue
                if min_layer == 3
                    phi_eff = max(FTl(0.30), phi_i[i])
                    for s in 1:7
                        cw = FTl(_CD6_C[s]); dw = FTl(_Δ_CD6[s])
                        Lin_i[i, s] = cw + phi_eff * dw
                        ΔLin_i[i, s] = dw
                        if Lin_R_i !== nothing && ΔLin_R_i !== nothing
                            Lin_R_i[i, s] = cw + phi_eff * dw
                            ΔLin_R_i[i, s] = dw
                        end
                    end
                    phi_i[i] = phi_eff
                    n_boosted += 1
                elseif min_layer == 4
                    boost_val = FTl(0.15)
                    if boost_val > phi_i[i]
                        Δϕ = boost_val - phi_i[i]
                        for s in 1:7
                            Lin_i[i, s] += Δϕ * ΔLin_i[i, s]
                            if Lin_R_i !== nothing && ΔLin_R_i !== nothing
                                Lin_R_i[i, s] += Δϕ * ΔLin_R_i[i, s]
                            end
                        end
                        phi_i[i] = boost_val
                        n_boosted += 1
                    end
                end
                continue
            end
            boost_val = FTl(phi_profile[min_layer])
            d_inter = enforce_tier2_taper ? cross_seam_distance(ii, nx_g, 1, 2) : 999
            if intf_filter_i !== nothing && i >= NG + 1 && i <= nxp + NG
                intf_filter_i[i] = max(intf_filter_i[i], FTl(phi_profile[min_layer]))
            end
            if d_inter <= 2
                phi_eff = max(boost_val, phi_i[i])
                c_w = FTl.(tier2_central[d_inter + 1])
                d_w = FTl.(tier2_delta[d_inter + 1])
                for s in 1:7
                    Lin_i[i, s] = c_w[s] + phi_eff * d_w[s]
                    ΔLin_i[i, s] = d_w[s]
                end
                phi_i[i] = phi_eff
                n_boosted += 1
            elseif boost_val > phi_i[i]
                Δϕ = boost_val - phi_i[i]
                for s in 1:7
                    Lin_i[i, s] += Δϕ * ΔLin_i[i, s]
                end
                phi_i[i] = boost_val
                n_boosted += 1
            end
        end
    end

    for direction in (2,3)
        normal_j = direction == 2
        phi = normal_j ? phi_j : phi_k
        linear = normal_j ? Lin_j : Lin_k
        delta_linear = normal_j ? ΔLin_j : ΔLin_k
        linear_R = normal_j ? Lin_R_j : Lin_R_k
        delta_linear_R = normal_j ? ΔLin_R_j : ΔLin_R_k
        @inbounds for k in (normal_j ? NG+1 : NG):(nzp+NG),
                      j in (normal_j ? NG : NG+1):(nyp+NG)
            # Find the minimum layer distance to any singularity edge.
            # Layer 1 = on the edge (dist 0), layer L = dist L-1.
            min_layer = n_eff + 1   # sentinel: "not near"
            jj = offsets[2] + (j - NG)
            kk = offsets[3] + (k - NG)
            for e in 1:12
                if !sing.is_singularity_edge[bid, e]
                    continue
                end
                axis_a, high_a, axis_b, high_b = _EDGE_PINS[e]
                pin_a = if axis_a == 1
                    0
                elseif axis_a == 2
                    high_a == 0 ? (direction == 2 ? 0 : 1) : global_dims[2]
                else
                    high_a == 0 ? (direction == 3 ? 0 : 1) : global_dims[3]
                end
                pin_b = if axis_b == 1
                    0
                elseif axis_b == 2
                    high_b == 0 ? (direction == 2 ? 0 : 1) : global_dims[2]
                else
                    high_b == 0 ? (direction == 3 ? 0 : 1) : global_dims[3]
                end
                dist_a = if axis_a == 1
                    high_a == 0 ? offsets[1] : max(0, global_dims[1] - (offsets[1] + nxp))
                elseif axis_a == 2
                    abs(jj - pin_a)
                else
                    abs(kk - pin_a)
                end
                dist_b = if axis_b == 1
                    high_b == 0 ? offsets[1] : max(0, global_dims[1] - (offsets[1] + nxp))
                elseif axis_b == 2
                    abs(jj - pin_b)
                else
                    abs(kk - pin_b)
                end
                dist = max(dist_a, dist_b)
                layer = dist + 1
                if layer < min_layer
                    min_layer = layer
                end
            end

            if min_layer > n_eff
                continue
            end

            if wlsq_narrow_mode
                min_layer <= 2 && continue
                if min_layer == 3
                    phi_eff = max(FTl(0.30), phi[j, k])
                    for s in 1:7
                        cw = FTl(_CD6_C[s]); dw = FTl(_Δ_CD6[s])
                        linear[j, k, s] = cw + phi_eff * dw
                        delta_linear[j, k, s] = dw
                        if linear_R !== nothing && delta_linear_R !== nothing
                            linear_R[j, k, s] = cw + phi_eff * dw
                            delta_linear_R[j, k, s] = dw
                        end
                    end
                    phi[j, k] = phi_eff
                    n_boosted += 1
                elseif min_layer == 4
                    boost_val = FTl(0.15)
                    if boost_val > phi[j, k]
                        Δϕ = boost_val - phi[j, k]
                        for s in 1:7
                            linear[j, k, s] += FTl(Δϕ) * delta_linear[j, k, s]
                            if linear_R !== nothing && delta_linear_R !== nothing
                                linear_R[j, k, s] += FTl(Δϕ) * delta_linear_R[j, k, s]
                            end
                        end
                        phi[j, k] = boost_val
                        n_boosted += 1
                    end
                end
                continue
            end

            boost_val = FTl(phi_profile[min_layer])
            d_inter = enforce_tier2_taper ?
                (normal_j ? cross_seam_distance(jj, global_dims[2], 3, 4) :
                            cross_seam_distance(kk, global_dims[3], 5, 6)) : 999
            intf_flt = normal_j ? intf_filter_j : intf_filter_k
            if intf_flt !== nothing
                if normal_j && j >= NG + 1 && j <= nyp + NG
                    intf_flt[j, k] = max(intf_flt[j, k], boost_val)
                elseif !normal_j && k >= NG + 1 && k <= nzp + NG
                    intf_flt[j, k] = max(intf_flt[j, k], boost_val)
                end
            end
            # Cross-seam normal layers 0..2 at a singularity edge receive Tier-2 tapered
            # stencils; tangential directions parallel to the edge keep full stencil order
            # and boost only phi.
            if d_inter <= 2
                phi_eff = max(boost_val, phi[j, k])
                c_w = tier2_central[d_inter + 1]
                d_w = tier2_delta[d_inter + 1]
                for s in 1:7
                    linear[j, k, s] = FTl(c_w[s]) + phi_eff * FTl(d_w[s])
                    delta_linear[j, k, s] = FTl(d_w[s])
                end
                phi[j, k] = phi_eff
                n_boosted += 1
            elseif boost_val > phi[j, k]
                Δϕ = boost_val - phi[j, k]
                for s in 1:7
                    linear[j, k, s] += FTl(Δϕ) * delta_linear[j, k, s]
                end
                phi[j, k] = boost_val
                n_boosted += 1
            end
        end
    end

    if verbose && n_boosted > 0
        println("      > Block $(bid-1) topological singularity protection: boosted $n_boosted ϕ entries (n_protect=$n_eff).")
    end
    return n_boosted
end
