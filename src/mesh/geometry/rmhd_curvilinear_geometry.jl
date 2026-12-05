# Flat-spacetime curvilinear structured mesh metrics for c=1 ideal RMHD.
# Keeps 3D Euclidean spatial geometry strictly decoupled from future ADM 3+1 spacetime metrics.

"""
    RMHDCurvilinearGeometry{T}

Flat-spacetime structured curvilinear mesh geometry for one RMHD block.
Wraps `stage::RMHDStructuredStageGeometry{T}` (exact GCL-closed face area vectors
and exact trilinear hexahedral volumes) alongside nodal coordinates, cell centroids,
oriented edge displacement vectors for CT Stokes induction, and precomputed
per-cell 3x6 pivoted-QR magnetic recovery pseudoinverses.
"""
struct RMHDCurvilinearGeometry{T<:AbstractFloat}
    stage::RMHDStructuredStageGeometry{T}
    nodes::NTuple{3,Array{T,3}}
    cell_centers::NTuple{3,Array{T,3}}
    edge_vectors::NTuple{3,NTuple{3,Array{T,3}}}
    edge_lengths::NTuple{3,Array{T,3}}
    cell_b_pinv::Array{T,4}
    active_dimension::Int
    axis_aligned::Bool
    uniform::Bool
    spacing::NTuple{3,T}
end

# Forward stage-geometry fields cleanly for seamless interop with RMHDStructuredStageGeometry consumers.
@inline rmhd_stage_geometry(g::RMHDStructuredStageGeometry) = g
@inline rmhd_stage_geometry(g::RMHDCurvilinearGeometry) = g.stage
@inline rmhd_is_curvilinear(::RMHDStructuredStageGeometry) = false
@inline rmhd_is_curvilinear(g::RMHDCurvilinearGeometry) = !(g.axis_aligned && g.uniform)

"""
    rmhd_face_orthonormal_frame(normal::SVector{3,T}) -> (n_hat, t1_hat, t2_hat)

Construct a deterministic, singularity-free right-handed orthonormal basis on S^2
with `det([n_hat t1_hat t2_hat]) == +1`. Axis-aligned normals return exact canonical
cyclic frames with zero floating-point noise.
"""
@inline function rmhd_face_orthonormal_frame(normal::SVector{3,T}) where {T<:AbstractFloat}
    z = zero(T)
    u = one(T)
    nx, ny, nz = normal[1], normal[2], normal[3]
    if ny == z && nz == z
        return nx >= z ?
            (SVector{3,T}(u, z, z), SVector{3,T}(z, u, z), SVector{3,T}(z, z, u)) :
            (SVector{3,T}(-u, z, z), SVector{3,T}(z, -u, z), SVector{3,T}(z, z, u))
    elseif nx == z && nz == z
        return ny >= z ?
            (SVector{3,T}(z, u, z), SVector{3,T}(z, z, u), SVector{3,T}(u, z, z)) :
            (SVector{3,T}(z, -u, z), SVector{3,T}(z, z, -u), SVector{3,T}(u, z, z))
    elseif nx == z && ny == z
        return nz >= z ?
            (SVector{3,T}(z, z, u), SVector{3,T}(u, z, z), SVector{3,T}(z, u, z)) :
            (SVector{3,T}(z, z, -u), SVector{3,T}(-u, z, z), SVector{3,T}(z, u, z))
    end
    ref = abs(nx) <= T(0.9) ? SVector{3,T}(u, z, z) : SVector{3,T}(z, u, z)
    rn = dot(ref, normal)
    t1_raw = ref - rn * normal
    t1 = t1_raw / sqrt(sum(abs2, t1_raw))
    t2 = SVector{3,T}(
        normal[2] * t1[3] - normal[3] * t1[2],
        normal[3] * t1[1] - normal[1] * t1[3],
        normal[1] * t1[2] - normal[2] * t1[1],
    )
    return normal, t1, t2
end

"""Project Cartesian lab primitive state into local face frame `(n_hat, t1_hat, t2_hat)` enforcing exact `Bn`."""
@inline function rmhd_rotate_to_face_frame(
    q::SVector{8,T},
    bn::T,
    n::SVector{3,T},
    t1::SVector{3,T},
    t2::SVector{3,T},
) where {T<:AbstractFloat}
    v = SVector{3,T}(q[2], q[3], q[4])
    b = SVector{3,T}(q[6], q[7], q[8])
    return SVector{8,T}(
        q[1],
        dot(v, n), dot(v, t1), dot(v, t2),
        q[5],
        bn, dot(b, t1), dot(b, t2),
    )
end

"""Rotate local normal-frame RMHD flux back into Cartesian lab coordinates."""
@inline function rmhd_rotate_flux_from_face_frame(
    flux_loc::SVector{8,T},
    n::SVector{3,T},
    t1::SVector{3,T},
    t2::SVector{3,T},
) where {T<:AbstractFloat}
    fm = flux_loc[2] * n + flux_loc[3] * t1 + flux_loc[4] * t2
    fb = flux_loc[6] * n + flux_loc[7] * t1 + flux_loc[8] * t2
    return SVector{8,T}(flux_loc[1], fm[1], fm[2], fm[3], flux_loc[5], fb[1], fb[2], fb[3])
end

@inline function _rmhd_hex_face_area_vector(
    r00::SVector{3,T}, r10::SVector{3,T}, r11::SVector{3,T}, r01::SVector{3,T},
) where {T<:AbstractFloat}
    # Exact bilinear surface area vector = 1/2 (r11 - r00) x (r01 - r10).
    # Translation-invariant, cyclically invariant, and satisfies exact discrete GCL closure.
    d1 = r11 - r00
    d2 = r01 - r10
    return T(0.5) * SVector{3,T}(
        d1[2] * d2[3] - d1[3] * d2[2],
        d1[3] * d2[1] - d1[1] * d2[3],
        d1[1] * d2[2] - d1[2] * d2[1],
    )
end

@inline function _rmhd_hex_volume(
    r000::SVector{3,T}, r100::SVector{3,T}, r010::SVector{3,T}, r110::SVector{3,T},
    r001::SVector{3,T}, r101::SVector{3,T}, r011::SVector{3,T}, r111::SVector{3,T},
) where {T<:AbstractFloat}
    # Exact 2x2x2 Gauss-Legendre volume integral of a trilinear hexahedron (origin-shifted).
    p100 = r100 - r000; p010 = r010 - r000; p110 = r110 - r000
    p001 = r001 - r000; p101 = r101 - r000; p011 = r011 - r000; p111 = r111 - r000
    p000 = zero(SVector{3,T})
    g0 = T(0.5) - inv(T(2) * sqrt(T(3)))
    g1 = T(0.5) + inv(T(2) * sqrt(T(3)))
    vol = zero(T)
    for kq in 1:2
        zeta = kq == 1 ? g0 : g1
        omz = one(T) - zeta
        for jq in 1:2
            eta = jq == 1 ? g0 : g1
            ome = one(T) - eta
            for iq in 1:2
                xi = iq == 1 ? g0 : g1
                omx = one(T) - xi
                dxi = (ome * omz) * (p100 - p000) + (eta * omz) * (p110 - p010) +
                      (ome * zeta) * (p101 - p001) + (eta * zeta) * (p111 - p011)
                deta = (omx * omz) * (p010 - p000) + (xi * omz) * (p110 - p100) +
                       (omx * zeta) * (p011 - p001) + (xi * zeta) * (p111 - p101)
                dzeta = (omx * ome) * (p001 - p000) + (xi * ome) * (p101 - p100) +
                        (omx * eta) * (p011 - p010) + (xi * eta) * (p111 - p110)
                c = SVector{3,T}(
                    dxi[2] * deta[3] - dxi[3] * deta[2],
                    dxi[3] * deta[1] - dxi[1] * deta[3],
                    dxi[1] * deta[2] - dxi[2] * deta[1],
                )
                vol += dot(c, dzeta)
            end
        end
    end
    return vol / T(8)
end

@inline function _rmhd_node_vec(x::Array{T,3}, y::Array{T,3}, z::Array{T,3}, i::Int, j::Int, k::Int) where {T}
    @inbounds return SVector{3,T}(x[i, j, k], y[i, j, k], z[i, j, k])
end

"""
    rmhd_expand_single_block_nodes(x_real, y_real, z_real; ghost=NG, periodic=(false,false,false))

Expand real nodal coordinates `(nx+1, ny+1, nz+1)` to padded `(nx+2ghost+1, ny+2ghost+1, nz+2ghost+1)`
using periodic coordinate translation on periodic axes and linear reflection/extrapolation on non-periodic axes.
"""
function rmhd_expand_single_block_nodes(
    x_real::AbstractArray{<:Real,3},
    y_real::AbstractArray{<:Real,3},
    z_real::AbstractArray{<:Real,3};
    ghost::Int=NG,
    periodic::NTuple{3,Bool}=(false, false, false),
    precision::Type{T}=Float64,
) where {T<:AbstractFloat}
    size(x_real) == size(y_real) == size(z_real) ||
        throw(DimensionMismatch("node coordinate arrays must have identical shape"))
    nx, ny, nz = size(x_real) .- 1
    nx >= 1 && ny >= 1 && nz >= 1 || throw(ArgumentError("mesh must have positive cell dimensions"))
    pnx, pny, pnz = nx + 2 * ghost + 1, ny + 2 * ghost + 1, nz + 2 * ghost + 1
    x = Array{T,3}(undef, pnx, pny, pnz)
    y = Array{T,3}(undef, pnx, pny, pnz)
    z = Array{T,3}(undef, pnx, pny, pnz)
    @inbounds for k in 1:nz+1, j in 1:ny+1, i in 1:nx+1
        x[i + ghost, j + ghost, k + ghost] = T(x_real[i, j, k])
        y[i + ghost, j + ghost, k + ghost] = T(y_real[i, j, k])
        z[i + ghost, j + ghost, k + ghost] = T(z_real[i, j, k])
    end
    dims = (nx, ny, nz)
    coords = (x, y, z)
    lo1, hi1 = ghost + 1, ghost + nx + 1
    lo2, hi2 = ghost + 1, ghost + ny + 1
    lo3, hi3 = ghost + 1, ghost + nz + 1
    # Expand axis-by-axis so corners are populated consistently without uninitialized reads.
    for axis in 1:3
        n = dims[axis]
        lo_in = ghost + 1
        hi_in = ghost + n + 1
        r1 = axis > 1 ? (1:pnx) : (lo1:hi1)
        r2 = axis > 2 ? (1:pny) : (lo2:hi2)
        r3 = lo3:hi3
        if axis == 1
            for k in r3, j in r2
                for g in 1:ghost
                    if periodic[1]
                        wraps = (g - 1) ÷ n + 1
                        g_rem = mod(g - 1, n) + 1
                        src_lo = hi_in - g_rem
                        src_hi = lo_in + g_rem
                        for c in 1:3
                            arr = coords[c]
                            shift = arr[hi_in, j, k] - arr[lo_in, j, k]
                            arr[lo_in - g, j, k] = arr[src_lo, j, k] - T(wraps) * shift
                            arr[hi_in + g, j, k] = arr[src_hi, j, k] + T(wraps) * shift
                        end
                    elseif g <= n
                        for c in 1:3
                            arr = coords[c]
                            arr[lo_in - g, j, k] = T(2) * arr[lo_in, j, k] - arr[lo_in + g, j, k]
                            arr[hi_in + g, j, k] = T(2) * arr[hi_in, j, k] - arr[hi_in - g, j, k]
                        end
                    else
                        for c in 1:3
                            arr = coords[c]
                            step_lo = arr[lo_in + 1, j, k] - arr[lo_in, j, k]
                            step_hi = arr[hi_in, j, k] - arr[hi_in - 1, j, k]
                            arr[lo_in - g, j, k] = arr[lo_in, j, k] - T(g) * step_lo
                            arr[hi_in + g, j, k] = arr[hi_in, j, k] + T(g) * step_hi
                        end
                    end
                end
            end
        elseif axis == 2
            for k in r3, i in r1
                for g in 1:ghost
                    if periodic[2]
                        wraps = (g - 1) ÷ n + 1
                        g_rem = mod(g - 1, n) + 1
                        src_lo = hi_in - g_rem
                        src_hi = lo_in + g_rem
                        for c in 1:3
                            arr = coords[c]
                            shift = arr[i, hi_in, k] - arr[i, lo_in, k]
                            arr[i, lo_in - g, k] = arr[i, src_lo, k] - T(wraps) * shift
                            arr[i, hi_in + g, k] = arr[i, src_hi, k] + T(wraps) * shift
                        end
                    elseif g <= n
                        for c in 1:3
                            arr = coords[c]
                            arr[i, lo_in - g, k] = T(2) * arr[i, lo_in, k] - arr[i, lo_in + g, k]
                            arr[i, hi_in + g, k] = T(2) * arr[i, hi_in, k] - arr[i, hi_in - g, k]
                        end
                    else
                        for c in 1:3
                            arr = coords[c]
                            step_lo = arr[i, lo_in + 1, k] - arr[i, lo_in, k]
                            step_hi = arr[i, hi_in, k] - arr[i, hi_in - 1, k]
                            arr[i, lo_in - g, k] = arr[i, lo_in, k] - T(g) * step_lo
                            arr[i, hi_in + g, k] = arr[i, hi_in, k] + T(g) * step_hi
                        end
                    end
                end
            end
        else
            for j in r2, i in r1
                for g in 1:ghost
                    if periodic[3]
                        wraps = (g - 1) ÷ n + 1
                        g_rem = mod(g - 1, n) + 1
                        src_lo = hi_in - g_rem
                        src_hi = lo_in + g_rem
                        for c in 1:3
                            arr = coords[c]
                            shift = arr[i, j, hi_in] - arr[i, j, lo_in]
                            arr[i, j, lo_in - g] = arr[i, j, src_lo] - T(wraps) * shift
                            arr[i, j, hi_in + g] = arr[i, j, src_hi] + T(wraps) * shift
                        end
                    elseif g <= n
                        for c in 1:3
                            arr = coords[c]
                            arr[i, j, lo_in - g] = T(2) * arr[i, j, lo_in] - arr[i, j, lo_in + g]
                            arr[i, j, hi_in + g] = T(2) * arr[i, j, hi_in] - arr[i, j, hi_in - g]
                        end
                    else
                        for c in 1:3
                            arr = coords[c]
                            step_lo = arr[i, j, lo_in + 1] - arr[i, j, lo_in]
                            step_hi = arr[i, j, hi_in] - arr[i, j, hi_in - 1]
                            arr[i, j, lo_in - g] = arr[i, j, lo_in] - T(g) * step_lo
                            arr[i, j, hi_in + g] = arr[i, j, hi_in] + T(g) * step_hi
                        end
                    end
                end
            end
        end
    end
    return x, y, z
end

"""
    rmhd_build_curvilinear_geometry_from_padded_nodes(x, y, z; ghost=NG, active_dimension=nothing)

Build exact GCL-closed flat-spacetime curvilinear RMHD metrics from padded nodal coordinates
`x, y, z` of shape `(nx + 2ghost + 1, ny + 2ghost + 1, nz + 2ghost + 1)`.
"""
function rmhd_build_curvilinear_geometry_from_padded_nodes(
    x::Array{T,3},
    y::Array{T,3},
    z::Array{T,3};
    ghost::Int=NG,
    active_dimension::Union{Nothing,Int}=nothing,
) where {T<:AbstractFloat}
    size(x) == size(y) == size(z) || throw(DimensionMismatch("padded node arrays must share shape"))
    pnx, pny, pnz = size(x)
    nx = pnx - 2 * ghost - 1
    ny = pny - 2 * ghost - 1
    nz = pnz - 2 * ghost - 1
    nx >= 1 && ny >= 1 && nz >= 1 || throw(ArgumentError("padded node grid too small for ghost=$ghost"))
    dims = (nx, ny, nz)
    pcells = (nx + 2 * ghost, ny + 2 * ghost, nz + 2 * ghost)
    pfaces = pcells .+ 1
    act_dim = active_dimension === nothing ? (nz > 1 ? 3 : ny > 1 ? 2 : 1) : active_dimension

    # Face metrics: (A_i, nx_i, ny_i, nz_i, A_j, nx_j, ny_j, nz_j, A_k, nx_k, ny_k, nz_k)
    metrics = ntuple(_ -> zeros(T, pfaces...), 12)
    # Default safe unit normals on unused last-slice entries of face metric arrays.
    fill!(metrics[2], one(T)); fill!(metrics[7], one(T)); fill!(metrics[12], one(T))
    fill!(metrics[1], one(T)); fill!(metrics[5], one(T)); fill!(metrics[9], one(T))

    # i-faces: valid for i in 1:pcells[1]+1, j in 1:pcells[2], k in 1:pcells[3]
    @inbounds for k in 1:pcells[3], j in 1:pcells[2], i in 1:pcells[1]+1
        r00 = _rmhd_node_vec(x, y, z, i, j, k)
        r10 = _rmhd_node_vec(x, y, z, i, j + 1, k)
        r11 = _rmhd_node_vec(x, y, z, i, j + 1, k + 1)
        r01 = _rmhd_node_vec(x, y, z, i, j, k + 1)
        s = _rmhd_hex_face_area_vector(r00, r10, r11, r01)
        area = sqrt(sum(abs2, s))
        if isfinite(area) && area > zero(T)
            metrics[1][i, j, k] = area
            metrics[2][i, j, k] = s[1] / area
            metrics[3][i, j, k] = s[2] / area
            metrics[4][i, j, k] = s[3] / area
        else
            metrics[1][i, j, k] = zero(T)
        end
    end

    # j-faces: valid for i in 1:pcells[1], j in 1:pcells[2]+1, k in 1:pcells[3]
    @inbounds for k in 1:pcells[3], j in 1:pcells[2]+1, i in 1:pcells[1]
        r00 = _rmhd_node_vec(x, y, z, i, j, k)
        r10 = _rmhd_node_vec(x, y, z, i, j, k + 1)
        r11 = _rmhd_node_vec(x, y, z, i + 1, j, k + 1)
        r01 = _rmhd_node_vec(x, y, z, i + 1, j, k)
        s = _rmhd_hex_face_area_vector(r00, r10, r11, r01)
        area = sqrt(sum(abs2, s))
        if isfinite(area) && area > zero(T)
            metrics[5][i, j, k] = area
            metrics[6][i, j, k] = s[1] / area
            metrics[7][i, j, k] = s[2] / area
            metrics[8][i, j, k] = s[3] / area
        else
            metrics[5][i, j, k] = zero(T)
        end
    end

    # k-faces: valid for i in 1:pcells[1], j in 1:pcells[2], k in 1:pcells[3]+1
    @inbounds for k in 1:pcells[3]+1, j in 1:pcells[2], i in 1:pcells[1]
        r00 = _rmhd_node_vec(x, y, z, i, j, k)
        r10 = _rmhd_node_vec(x, y, z, i + 1, j, k)
        r11 = _rmhd_node_vec(x, y, z, i + 1, j + 1, k)
        r01 = _rmhd_node_vec(x, y, z, i, j + 1, k)
        s = _rmhd_hex_face_area_vector(r00, r10, r11, r01)
        area = sqrt(sum(abs2, s))
        if isfinite(area) && area > zero(T)
            metrics[9][i, j, k] = area
            metrics[10][i, j, k] = s[1] / area
            metrics[11][i, j, k] = s[2] / area
            metrics[12][i, j, k] = s[3] / area
        else
            metrics[9][i, j, k] = zero(T)
        end
    end

    # Cell volumes, centroids, and exact 3x6 pivoted-QR cell-B pseudoinverse.
    inv_vol = zeros(T, pcells...)
    xc = zeros(T, pcells...)
    yc = zeros(T, pcells...)
    zc = zeros(T, pcells...)
    cell_b_pinv = zeros(T, pcells..., 18)

    min_spacing = [T(Inf), T(Inf), T(Inf)]
    @inbounds for k in 1:pcells[3], j in 1:pcells[2], i in 1:pcells[1]
        r000 = _rmhd_node_vec(x, y, z, i, j, k)
        r100 = _rmhd_node_vec(x, y, z, i + 1, j, k)
        r010 = _rmhd_node_vec(x, y, z, i, j + 1, k)
        r110 = _rmhd_node_vec(x, y, z, i + 1, j + 1, k)
        r001 = _rmhd_node_vec(x, y, z, i, j, k + 1)
        r101 = _rmhd_node_vec(x, y, z, i + 1, j, k + 1)
        r011 = _rmhd_node_vec(x, y, z, i, j + 1, k + 1)
        r111 = _rmhd_node_vec(x, y, z, i + 1, j + 1, k + 1)
        c = T(0.125) * (r000 + r100 + r010 + r110 + r001 + r101 + r011 + r111)
        xc[i, j, k] = c[1]; yc[i, j, k] = c[2]; zc[i, j, k] = c[3]
        vol = _rmhd_hex_volume(r000, r100, r010, r110, r001, r101, r011, r111)
        interior = (ghost < i <= ghost + nx) && (ghost < j <= ghost + ny) && (ghost < k <= ghost + nz)
        if interior
            (isfinite(vol) && vol > zero(T)) ||
                throw(ArgumentError("non-positive or non-finite cell volume $vol at interior cell ($(i-ghost),$(j-ghost),$(k-ghost))"))
            inv_vol[i, j, k] = inv(vol)
            a1 = T(0.5) * (metrics[1][i, j, k] + metrics[1][i + 1, j, k])
            a2 = T(0.5) * (metrics[5][i, j, k] + metrics[5][i, j + 1, k])
            a3 = T(0.5) * (metrics[9][i, j, k] + metrics[9][i, j, k + 1])
            a1 > zero(T) && (min_spacing[1] = min(min_spacing[1], vol / a1))
            a2 > zero(T) && (min_spacing[2] = min(min_spacing[2], vol / a2))
            a3 > zero(T) && (min_spacing[3] = min(min_spacing[3], vol / a3))
        else
            inv_vol[i, j, k] = (isfinite(vol) && vol > zero(T)) ? inv(vol) : zero(T)
        end
        s1_lo = metrics[1][i, j, k] * SVector{3,T}(metrics[2][i, j, k], metrics[3][i, j, k], metrics[4][i, j, k])
        s1_hi = metrics[1][i + 1, j, k] * SVector{3,T}(metrics[2][i + 1, j, k], metrics[3][i + 1, j, k], metrics[4][i + 1, j, k])
        s2_lo = metrics[5][i, j, k] * SVector{3,T}(metrics[6][i, j, k], metrics[7][i, j, k], metrics[8][i, j, k])
        s2_hi = metrics[5][i, j + 1, k] * SVector{3,T}(metrics[6][i, j + 1, k], metrics[7][i, j + 1, k], metrics[8][i, j + 1, k])
        s3_lo = metrics[9][i, j, k] * SVector{3,T}(metrics[10][i, j, k], metrics[11][i, j, k], metrics[12][i, j, k])
        s3_hi = metrics[9][i, j, k + 1] * SVector{3,T}(metrics[10][i, j, k + 1], metrics[11][i, j, k + 1], metrics[12][i, j, k + 1])
        factor = _ct_cell_lsq_factorization(s1_lo, s1_hi, s2_lo, s2_hi, s3_lo, s3_hi)
        if factor === nothing
            interior && throw(ArgumentError("rank-deficient face area geometry at interior cell ($(i-ghost),$(j-ghost),$(k-ghost))"))
        else
            for f in 1:6
                ef = SVector{6,T}(ntuple(m -> m == f ? one(T) : zero(T), Val(6)))
                col = _ct_cell_lsq_recover(factor, ef)
                base_c = 3 * (f - 1)
                cell_b_pinv[i, j, k, base_c + 1] = col[1]
                cell_b_pinv[i, j, k, base_c + 2] = col[2]
                cell_b_pinv[i, j, k, base_c + 3] = col[3]
            end
        end
    end

    # Oriented edge vectors dl_a on active edge shape (nx+1, ny+1, nz+1).
    e_shape = (nx + 1, ny + 1, nz + 1)
    edge_vectors = ntuple(_ -> ntuple(_ -> zeros(T, e_shape...), 3), 3)
    edge_lengths = ntuple(_ -> zeros(T, e_shape...), 3)
    @inbounds begin
        for k in 1:nz+1, j in 1:ny+1, i in 1:nx
            dx = x[i + ghost + 1, j + ghost, k + ghost] - x[i + ghost, j + ghost, k + ghost]
            dy = y[i + ghost + 1, j + ghost, k + ghost] - y[i + ghost, j + ghost, k + ghost]
            dz = z[i + ghost + 1, j + ghost, k + ghost] - z[i + ghost, j + ghost, k + ghost]
            dl = sqrt(dx * dx + dy * dy + dz * dz)
            (isfinite(dl) && dl > zero(T)) || throw(ArgumentError("degenerate x-edge at ($i,$j,$k)"))
            edge_vectors[1][1][i, j, k] = dx
            edge_vectors[1][2][i, j, k] = dy
            edge_vectors[1][3][i, j, k] = dz
            edge_lengths[1][i, j, k] = dl
        end
        for k in 1:nz+1, j in 1:ny, i in 1:nx+1
            dx = x[i + ghost, j + ghost + 1, k + ghost] - x[i + ghost, j + ghost, k + ghost]
            dy = y[i + ghost, j + ghost + 1, k + ghost] - y[i + ghost, j + ghost, k + ghost]
            dz = z[i + ghost, j + ghost + 1, k + ghost] - z[i + ghost, j + ghost, k + ghost]
            dl = sqrt(dx * dx + dy * dy + dz * dz)
            (isfinite(dl) && dl > zero(T)) || throw(ArgumentError("degenerate y-edge at ($i,$j,$k)"))
            edge_vectors[2][1][i, j, k] = dx
            edge_vectors[2][2][i, j, k] = dy
            edge_vectors[2][3][i, j, k] = dz
            edge_lengths[2][i, j, k] = dl
        end
        for k in 1:nz, j in 1:ny+1, i in 1:nx+1
            dx = x[i + ghost, j + ghost, k + ghost + 1] - x[i + ghost, j + ghost, k + ghost]
            dy = y[i + ghost, j + ghost, k + ghost + 1] - y[i + ghost, j + ghost, k + ghost]
            dz = z[i + ghost, j + ghost, k + ghost + 1] - z[i + ghost, j + ghost, k + ghost]
            dl = sqrt(dx * dx + dy * dy + dz * dz)
            (isfinite(dl) && dl > zero(T)) || throw(ArgumentError("degenerate z-edge at ($i,$j,$k)"))
            edge_vectors[3][1][i, j, k] = dx
            edge_vectors[3][2][i, j, k] = dy
            edge_vectors[3][3][i, j, k] = dz
            edge_lengths[3][i, j, k] = dl
        end
    end

    # Detect axis-aligned and uniform Cartesian meshes for exact fast-path preservation.
    tol_n = T(64) * eps(T)
    axis_aligned = true
    uniform = true
    ref_v = inv_vol[ghost + 1, ghost + 1, ghost + 1]
    ref_a = (metrics[1][ghost + 1, ghost + 1, ghost + 1],
             metrics[5][ghost + 1, ghost + 1, ghost + 1],
             metrics[9][ghost + 1, ghost + 1, ghost + 1])
    @inbounds for k in 1:nz, j in 1:ny, i in 1:nx
        gi, gj, gk = i + ghost, j + ghost, k + ghost
        if abs(inv_vol[gi, gj, gk] - ref_v) > tol_n * ref_v
            uniform = false
        end
    end
    for axis in 1:3
        off = 4 * (axis - 1)
        fdims = _rmhd_stage_face_dimensions(dims, axis)
        @inbounds for idx in CartesianIndices(fdims)
            gi, gj, gk = idx[1] + ghost, idx[2] + ghost, idx[3] + ghost
            area = metrics[off + 1][gi, gj, gk]
            (isfinite(area) && area > zero(T)) ||
                throw(ArgumentError("non-positive face area on axis $axis at $(Tuple(idx))"))
            if abs(area - ref_a[axis]) > tol_n * ref_a[axis]
                uniform = false
            end
            n1 = metrics[off + 2][gi, gj, gk]
            n2 = metrics[off + 3][gi, gj, gk]
            n3 = metrics[off + 4][gi, gj, gk]
            if abs(n1 - T(axis == 1)) > tol_n || abs(n2 - T(axis == 2)) > tol_n || abs(n3 - T(axis == 3)) > tol_n
                axis_aligned = false
                uniform = false
            end
        end
    end
    spacing = if uniform
        vol0 = inv(ref_v)
        (vol0 / ref_a[1], vol0 / ref_a[2], vol0 / ref_a[3])
    else
        (min_spacing[1], min_spacing[2], min_spacing[3])
    end

    stage_geom = RMHDStructuredStageGeometry(dims, inv_vol, metrics)
    geom = RMHDCurvilinearGeometry(
        stage_geom, (x, y, z), (xc, yc, zc), edge_vectors, edge_lengths,
        cell_b_pinv, act_dim, axis_aligned, uniform, spacing,
    )
    gcl_res = rmhd_curvilinear_gcl_residual(geom)
    gcl_res <= T(1e-12) || throw(ArgumentError("curvilinear RMHD geometry failed discrete GCL closure: $gcl_res"))
    return geom
end

function rmhd_build_curvilinear_geometry(
    x_real::AbstractArray{<:Real,3},
    y_real::AbstractArray{<:Real,3},
    z_real::AbstractArray{<:Real,3};
    ghost::Int=NG,
    periodic::NTuple{3,Bool}=(false, false, false),
    active_dimension::Union{Nothing,Int}=nothing,
    precision::Type{T}=Float64,
) where {T<:AbstractFloat}
    x, y, z = rmhd_expand_single_block_nodes(x_real, y_real, z_real; ghost, periodic, precision)
    return rmhd_build_curvilinear_geometry_from_padded_nodes(x, y, z; ghost, active_dimension)
end

"""Compute maximum relative discrete GCL metric-closure residual across all owned cells."""
function rmhd_curvilinear_gcl_residual(geom::RMHDCurvilinearGeometry{T}) where {T}
    g = geom.stage
    m = g.metrics
    nx, ny, nz = g.dimensions
    max_rel = zero(T)
    @inbounds for k in 1:nz, j in 1:ny, i in 1:nx
        gi, gj, gk = i + NG, j + NG, k + NG
        sx = m[1][gi + 1, gj, gk] * m[2][gi + 1, gj, gk] - m[1][gi, gj, gk] * m[2][gi, gj, gk] +
             m[5][gi, gj + 1, gk] * m[6][gi, gj + 1, gk] - m[5][gi, gj, gk] * m[6][gi, gj, gk] +
             m[9][gi, gj, gk + 1] * m[10][gi, gj, gk + 1] - m[9][gi, gj, gk] * m[10][gi, gj, gk]
        sy = m[1][gi + 1, gj, gk] * m[3][gi + 1, gj, gk] - m[1][gi, gj, gk] * m[3][gi, gj, gk] +
             m[5][gi, gj + 1, gk] * m[7][gi, gj + 1, gk] - m[5][gi, gj, gk] * m[7][gi, gj, gk] +
             m[9][gi, gj, gk + 1] * m[11][gi, gj, gk + 1] - m[9][gi, gj, gk] * m[11][gi, gj, gk]
        sz = m[1][gi + 1, gj, gk] * m[4][gi + 1, gj, gk] - m[1][gi, gj, gk] * m[4][gi, gj, gk] +
             m[5][gi, gj + 1, gk] * m[8][gi, gj + 1, gk] - m[5][gi, gj, gk] * m[8][gi, gj, gk] +
             m[9][gi, gj, gk + 1] * m[12][gi, gj, gk + 1] - m[9][gi, gj, gk] * m[12][gi, gj, gk]
        res = sqrt(sx * sx + sy * sy + sz * sz)
        scale = m[1][gi + 1, gj, gk] + m[1][gi, gj, gk] +
                m[5][gi, gj + 1, gk] + m[5][gi, gj, gk] +
                m[9][gi, gj, gk + 1] + m[9][gi, gj, gk]
        max_rel = max(max_rel, res / max(scale, eps(T)))
    end
    return max_rel
end

"""Fast exact curvilinear cell magnetic recovery via precomputed 3x6 QR pseudoinverse."""
@inline function rmhd_curvilinear_cell_magnetic(
    phi1, phi2, phi3,
    cell_b_pinv,
    index::CartesianIndex{3},
)
    T = eltype(phi1)
    ip1 = index + CartesianIndex(1, 0, 0)
    jp1 = index + CartesianIndex(0, 1, 0)
    kp1 = index + CartesianIndex(0, 0, 1)
    @inbounds begin
        f1 = phi1[index]; f2 = phi1[ip1]
        f3 = phi2[index]; f4 = phi2[jp1]
        f5 = phi3[index]; f6 = phi3[kp1]
        bx = cell_b_pinv[index, 1] * f1 + cell_b_pinv[index, 4] * f2 +
             cell_b_pinv[index, 7] * f3 + cell_b_pinv[index, 10] * f4 +
             cell_b_pinv[index, 13] * f5 + cell_b_pinv[index, 16] * f6
        by = cell_b_pinv[index, 2] * f1 + cell_b_pinv[index, 5] * f2 +
             cell_b_pinv[index, 8] * f3 + cell_b_pinv[index, 11] * f4 +
             cell_b_pinv[index, 14] * f5 + cell_b_pinv[index, 17] * f6
        bz = cell_b_pinv[index, 3] * f1 + cell_b_pinv[index, 6] * f2 +
             cell_b_pinv[index, 9] * f3 + cell_b_pinv[index, 12] * f4 +
             cell_b_pinv[index, 15] * f5 + cell_b_pinv[index, 18] * f6
        return SVector{3,T}(bx, by, bz)
    end
end

@inline function rmhd_curvilinear_cell_magnetic(state::RMHDStructuredStageState, geom::RMHDCurvilinearGeometry, index::CartesianIndex{3})
    return rmhd_curvilinear_cell_magnetic(state.faces[1], state.faces[2], state.faces[3], geom.cell_b_pinv, index)
end

"""Compute maximum discrete `|div B| = (1/V) * |sum_f signed(Phi_f)|` over owned cells."""
function rmhd_curvilinear_max_div_b(state::RMHDStructuredStageState{T}, geom::RMHDCurvilinearGeometry{T}) where {T}
    g = geom.stage
    nx, ny, nz = g.dimensions
    f1, f2, f3 = state.faces
    inv_v = g.inverse_volume
    max_div = zero(T)
    @inbounds for k in 1:nz, j in 1:ny, i in 1:nx
        gi, gj, gk = i + NG, j + NG, k + NG
        divb = ((f1[gi + 1, gj, gk] - f1[gi, gj, gk]) +
                (f2[gi, gj + 1, gk] - f2[gi, gj, gk]) +
                (f3[gi, gj, gk + 1] - f3[gi, gj, gk])) * inv_v[gi, gj, gk]
        max_div = max(max_div, abs(divb))
    end
    return max_div
end

"""Initialize (or add if `accumulate=true`) exact uniform face magnetic fluxes `Phi_f = B0 . S_f` on owned faces."""
function rmhd_face_flux_from_uniform_b!(
    state::RMHDStructuredStageState{T},
    geom::RMHDCurvilinearGeometry{T},
    B0::SVector{3,T};
    accumulate::Bool=false,
) where {T}
    g = geom.stage
    m = g.metrics
    for axis in 1:3
        off = 4 * (axis - 1)
        fdims = _rmhd_stage_face_dimensions(g.dimensions, axis)
        @inbounds for idx in CartesianIndices(fdims)
            gi, gj, gk = idx[1] + NG, idx[2] + NG, idx[3] + NG
            area = m[off + 1][gi, gj, gk]
            bn = m[off + 2][gi, gj, gk] * B0[1] +
                 m[off + 3][gi, gj, gk] * B0[2] +
                 m[off + 4][gi, gj, gk] * B0[3]
            if accumulate
                state.faces[axis][gi, gj, gk] += area * bn
            else
                state.faces[axis][gi, gj, gk] = area * bn
            end
        end
    end
    return state
end

# 4-point symmetric Gauss-Legendre rule on [0, 1] (exact for polynomials up to degree 7).
const _RMHD_GL4_NODES = (
    0.069431844202973712388026755553595,
    0.330009478207571867598667120448378,
    0.669990521792428132401332879551622,
    0.930568155797026287611973244446405,
)
const _RMHD_GL4_WEIGHTS = (
    0.173927422568726928686531974610999,
    0.326072577431273071313468025389001,
    0.326072577431273071313468025389001,
    0.173927422568726928686531974610999,
)

@inline function _rmhd_edge_line_integral(A_fn, r0::SVector{3,T}, r1::SVector{3,T}) where {T}
    dr = r1 - r0
    acc = zero(T)
    for q in 1:4
        tq = T(_RMHD_GL4_NODES[q])
        wq = T(_RMHD_GL4_WEIGHTS[q])
        rq = r0 + tq * dr
        Aq = A_fn(rq)
        acc += wq * (Aq[1] * dr[1] + Aq[2] * dr[2] + Aq[3] * dr[3])
    end
    return acc
end

"""
    rmhd_face_flux_from_vector_potential!(state, geom, A_fn)

Initialize face magnetic fluxes via discrete Stokes curl of edge line integrals
`Phi_f = oint_{df} A(r) . dr` (4-point symmetric Gauss-Legendre per edge).
Guarantees exact discrete `div B == 0` to machine precision on arbitrarily curved
and multi-block meshes, and exact shared-face sign consistency across conformal seams.
"""
function rmhd_face_flux_from_vector_potential!(
    state::RMHDStructuredStageState{T},
    geom::RMHDCurvilinearGeometry{T},
    A_fn,
) where {T}
    nx, ny, nz = geom.stage.dimensions
    x, y, z = geom.nodes
    I1 = zeros(T, nx, ny + 1, nz + 1)
    I2 = zeros(T, nx + 1, ny, nz + 1)
    I3 = zeros(T, nx + 1, ny + 1, nz)
    @inbounds begin
        for k in 1:nz+1, j in 1:ny+1, i in 1:nx
            r0 = _rmhd_node_vec(x, y, z, i + NG, j + NG, k + NG)
            r1 = _rmhd_node_vec(x, y, z, i + NG + 1, j + NG, k + NG)
            I1[i, j, k] = _rmhd_edge_line_integral(A_fn, r0, r1)
        end
        for k in 1:nz+1, j in 1:ny, i in 1:nx+1
            r0 = _rmhd_node_vec(x, y, z, i + NG, j + NG, k + NG)
            r1 = _rmhd_node_vec(x, y, z, i + NG, j + NG + 1, k + NG)
            I2[i, j, k] = _rmhd_edge_line_integral(A_fn, r0, r1)
        end
        for k in 1:nz, j in 1:ny+1, i in 1:nx+1
            r0 = _rmhd_node_vec(x, y, z, i + NG, j + NG, k + NG)
            r1 = _rmhd_node_vec(x, y, z, i + NG, j + NG, k + NG + 1)
            I3[i, j, k] = _rmhd_edge_line_integral(A_fn, r0, r1)
        end
        for k in 1:nz, j in 1:ny, i in 1:nx+1
            state.faces[1][i + NG, j + NG, k + NG] =
                (I2[i, j, k] - I2[i, j, k + 1]) + (I3[i, j + 1, k] - I3[i, j, k])
        end
        for k in 1:nz, j in 1:ny+1, i in 1:nx
            state.faces[2][i + NG, j + NG, k + NG] =
                (I3[i, j, k] - I3[i + 1, j, k]) + (I1[i, j, k + 1] - I1[i, j, k])
        end
        for k in 1:nz+1, j in 1:ny, i in 1:nx
            state.faces[3][i + NG, j + NG, k + NG] =
                (I1[i, j, k] - I1[i, j + 1, k]) + (I2[i + 1, j, k] - I2[i, j, k])
        end
    end
    return state
end
