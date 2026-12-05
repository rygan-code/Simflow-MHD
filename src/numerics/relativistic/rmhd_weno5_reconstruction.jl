# Scalar, GPU-safe WENO5-Z reconstruction, 6th-order average/point
# deconvolution/convolution, and convex positivity-preserving limiting for
# strict c=1 RMHD.

@inline function _rmhd_weno5z_eps(::Type{T}) where {T<:AbstractFloat}
    return T === Float64 ? T(1e-40) : T(1e-12)
end

"""
    _rmhd_weno5z_pt_right(v1, v2, v3, v4, v5)

Fifth-order point-value WENO5-Z interpolation at `x_{i+1/2}` from cell-center
point values `(v_{i-2}, v_{i-1}, v_i, v_{i+1}, v_{i+2})`. Uses `q=2`
(Castro-Costa-Don) for full 5th-order accuracy at smooth critical points.
"""
@inline function _rmhd_weno5z_pt_right(v1::T, v2::T, v3::T, v4::T, v5::T) where {T<:AbstractFloat}
    c13_12 = T(13) / T(12)
    c1_4 = T(0.25)
    a0 = v1 - T(2) * v2 + v3
    b0 = v1 - T(4) * v2 + T(3) * v3
    beta0 = c13_12 * a0 * a0 + c1_4 * b0 * b0

    a1 = v2 - T(2) * v3 + v4
    b1 = v2 - v4
    beta1 = c13_12 * a1 * a1 + c1_4 * b1 * b1

    a2 = v3 - T(2) * v4 + v5
    b2 = T(3) * v3 - T(4) * v4 + v5
    beta2 = c13_12 * a2 * a2 + c1_4 * b2 * b2

    tau5 = abs(beta0 - beta2)
    eps_z = _rmhd_weno5z_eps(T)
    r0 = tau5 / (beta0 + eps_z)
    r1 = tau5 / (beta1 + eps_z)
    r2 = tau5 / (beta2 + eps_z)

    # Ideal weights for point-value interpolation at +1/2: (1/16, 10/16, 5/16)
    alpha0 = T(0.0625) * (one(T) + r0 * r0)
    alpha1 = T(0.625) * (one(T) + r1 * r1)
    alpha2 = T(0.3125) * (one(T) + r2 * r2)
    inv_sum = inv(alpha0 + alpha1 + alpha2)

    p0 = T(0.125) * (T(3) * v1 - T(10) * v2 + T(15) * v3)
    p1 = T(0.125) * (-v2 + T(6) * v3 + T(3) * v4)
    p2 = T(0.125) * (T(3) * v3 + T(6) * v4 - v5)
    return (alpha0 * p0 + alpha1 * p1 + alpha2 * p2) * inv_sum
end

@inline _rmhd_weno5z_pt_left(v1::T, v2::T, v3::T, v4::T, v5::T) where {T<:AbstractFloat} =
    _rmhd_weno5z_pt_right(v5, v4, v3, v2, v1)

"""
    _rmhd_weno5z_avg_right(v1, v2, v3, v4, v5)

Standard fifth-order finite-volume WENO5-Z reconstruction at `x_{i+1/2}` from
1D cell averages `(v_{i-2}, v_{i-1}, v_i, v_{i+1}, v_{i+2})`.
"""
@inline function _rmhd_weno5z_avg_right(v1::T, v2::T, v3::T, v4::T, v5::T) where {T<:AbstractFloat}
    c13_12 = T(13) / T(12)
    c1_4 = T(0.25)
    a0 = v1 - T(2) * v2 + v3
    b0 = v1 - T(4) * v2 + T(3) * v3
    beta0 = c13_12 * a0 * a0 + c1_4 * b0 * b0

    a1 = v2 - T(2) * v3 + v4
    b1 = v2 - v4
    beta1 = c13_12 * a1 * a1 + c1_4 * b1 * b1

    a2 = v3 - T(2) * v4 + v5
    b2 = T(3) * v3 - T(4) * v4 + v5
    beta2 = c13_12 * a2 * a2 + c1_4 * b2 * b2

    tau5 = abs(beta0 - beta2)
    eps_z = _rmhd_weno5z_eps(T)
    r0 = tau5 / (beta0 + eps_z)
    r1 = tau5 / (beta1 + eps_z)
    r2 = tau5 / (beta2 + eps_z)

    alpha0 = T(0.1) * (one(T) + r0 * r0)
    alpha1 = T(0.6) * (one(T) + r1 * r1)
    alpha2 = T(0.3) * (one(T) + r2 * r2)
    inv_sum = inv(alpha0 + alpha1 + alpha2)

    inv6 = inv(T(6))
    p0 = (T(2) * v1 - T(7) * v2 + T(11) * v3) * inv6
    p1 = (-v2 + T(5) * v3 + T(2) * v4) * inv6
    p2 = (T(2) * v3 + T(5) * v4 - v5) * inv6
    return (alpha0 * p0 + alpha1 * p1 + alpha2 * p2) * inv_sum
end

@inline _rmhd_weno5z_avg_left(v1::T, v2::T, v3::T, v4::T, v5::T) where {T<:AbstractFloat} =
    _rmhd_weno5z_avg_right(v5, v4, v3, v2, v1)

@inline function _rmhd_deconv6_1d(vm2::T, vm1::T, v0::T, vp1::T, vp2::T) where {T}
    return (T(3) / T(640)) * (vm2 + vp2) - (T(29) / T(480)) * (vm1 + vp1) + (T(1067) / T(960)) * v0
end

@inline function _rmhd_deconv4_1d(vm1::T, v0::T, vp1::T) where {T}
    return (-vm1 + T(26) * v0 - vp1) / T(24)
end

@inline function _rmhd_conv6_1d(vm2::T, vm1::T, v0::T, vp1::T, vp2::T) where {T}
    return -(T(17) / T(5760)) * (vm2 + vp2) + (T(77) / T(1440)) * (vm1 + vp1) + (T(863) / T(960)) * v0
end

@inline function _rmhd_face_to_center6(fm2::T, fm1::T, f0::T, f1::T, f2::T, f3::T) where {T}
    return (T(3) * (fm2 + f3) - T(25) * (fm1 + f2) + T(150) * (f0 + f1)) / T(256)
end

@inline function _rmhd_face_to_center4(fm1::T, f0::T, f1::T, f2::T) where {T}
    return (-(fm1 + f2) + T(9) * (f0 + f1)) / T(16)
end

# Scalar 8-component WENO5-Z point reconstruction helpers (velocity or four-velocity).
@inline function _rmhd_weno5z_vec_right(
    s1::SVector{8,T}, s2::SVector{8,T}, s3::SVector{8,T}, s4::SVector{8,T}, s5::SVector{8,T},
) where {T}
    return SVector{8,T}(
        _rmhd_weno5z_pt_right(s1[1], s2[1], s3[1], s4[1], s5[1]),
        _rmhd_weno5z_pt_right(s1[2], s2[2], s3[2], s4[2], s5[2]),
        _rmhd_weno5z_pt_right(s1[3], s2[3], s3[3], s4[3], s5[3]),
        _rmhd_weno5z_pt_right(s1[4], s2[4], s3[4], s4[4], s5[4]),
        _rmhd_weno5z_pt_right(s1[5], s2[5], s3[5], s4[5], s5[5]),
        _rmhd_weno5z_pt_right(s1[6], s2[6], s3[6], s4[6], s5[6]),
        _rmhd_weno5z_pt_right(s1[7], s2[7], s3[7], s4[7], s5[7]),
        _rmhd_weno5z_pt_right(s1[8], s2[8], s3[8], s4[8], s5[8]),
    )
end

@inline function _rmhd_weno5z_vec_left(
    s1::SVector{8,T}, s2::SVector{8,T}, s3::SVector{8,T}, s4::SVector{8,T}, s5::SVector{8,T},
) where {T}
    return _rmhd_weno5z_vec_right(s5, s4, s3, s2, s1)
end

@inline function _rmhd_weno5z_state_right_nothrow(
    s1::SVector{8,T}, s2::SVector{8,T}, s3::SVector{8,T}, s4::SVector{8,T}, s5::SVector{8,T},
    ::Val{M}=Val(:velocity),
) where {T,M}
    if M === :four_velocity
        u1 = _rmhd_primitive_to_four_velocity(s1)
        u2 = _rmhd_primitive_to_four_velocity(s2)
        u3 = _rmhd_primitive_to_four_velocity(s3)
        u4 = _rmhd_primitive_to_four_velocity(s4)
        u5 = _rmhd_primitive_to_four_velocity(s5)
        return _rmhd_four_velocity_to_primitive(_rmhd_weno5z_vec_right(u1, u2, u3, u4, u5))
    end
    return _rmhd_weno5z_vec_right(s1, s2, s3, s4, s5)
end

@inline function _rmhd_weno5z_state_left_nothrow(
    s1::SVector{8,T}, s2::SVector{8,T}, s3::SVector{8,T}, s4::SVector{8,T}, s5::SVector{8,T},
    ::Val{M}=Val(:velocity),
) where {T,M}
    return _rmhd_weno5z_state_right_nothrow(s5, s4, s3, s2, s1, Val(M))
end

@inline function _rmhd_weno5z_state_pair_nothrow(
    s1::SVector{8,T}, s2::SVector{8,T}, s3::SVector{8,T},
    s4::SVector{8,T}, s5::SVector{8,T}, s6::SVector{8,T},
    ::Val{M}=Val(:velocity),
) where {T,M}
    if M === :four_velocity
        u1 = _rmhd_primitive_to_four_velocity(s1)
        u2 = _rmhd_primitive_to_four_velocity(s2)
        u3 = _rmhd_primitive_to_four_velocity(s3)
        u4 = _rmhd_primitive_to_four_velocity(s4)
        u5 = _rmhd_primitive_to_four_velocity(s5)
        u6 = _rmhd_primitive_to_four_velocity(s6)
        qL = _rmhd_four_velocity_to_primitive(_rmhd_weno5z_vec_right(u1, u2, u3, u4, u5))
        qR = _rmhd_four_velocity_to_primitive(_rmhd_weno5z_vec_left(u2, u3, u4, u5, u6))
        return qL, qR
    end
    return _rmhd_weno5z_vec_right(s1, s2, s3, s4, s5), _rmhd_weno5z_vec_left(s2, s3, s4, s5, s6)
end

"""
    _rmhd_weno5z_limit_state_nothrow(model, center, candidate, mode) -> (limited, theta)

Strictly convex positivity-preserving limiter for WENO5-Z reconstructed states.
Never applies ad-hoc pressure/density floors or energy resets: whenever
`candidate` violates strict c=1 admissibility (`rho > 0`, `p > 0`, `|v|^2 < 1`)
or drops below a relative positivity safety margin of `center`, shrinks the
perturbation `candidate - center` by `theta in [0, 1]` toward the known
admissible cell state `center`.
"""
@inline function _rmhd_weno5z_limit_state_nothrow(
    model::GammaLawRMHD{T},
    center::SVector{8,T},
    candidate::SVector{8,T},
    ::Val{M}=Val(:velocity),
) where {T,M}
    primitive_is_admissible(model, center) || return _rmhd_nan_svector(SVector{8,T}), T(NaN)
    all(isfinite, candidate) || return center, zero(T)

    # Relative positivity safety margin: untouched on all smooth waves, prevents
    # catastrophic near-zero pressure/density/1-v^2 undershoots across strong shocks.
    alpha = T(1e-2)
    rho_c = center[1]
    p_c = center[5]
    v2_c = center[2] * center[2] + center[3] * center[3] + center[4] * center[4]
    margin_c = one(T) - v2_c
    v2_h = candidate[2] * candidate[2] + candidate[3] * candidate[3] + candidate[4] * candidate[4]

    # Fast path for smooth states: bit-exact unmodified WENO5-Z candidate.
    if candidate[1] >= alpha * rho_c &&
       candidate[5] >= alpha * p_c &&
       (one(T) - v2_h) >= alpha * margin_c &&
       primitive_is_admissible(model, candidate)
        return candidate, one(T)
    end

    theta = one(T)
    rho_min = alpha * rho_c
    if candidate[1] < rho_min
        denom = rho_c - candidate[1]
        t_rho = denom > zero(T) ? (rho_c - rho_min) / denom : zero(T)
        theta = min(theta, max(zero(T), t_rho))
    end
    p_min = alpha * p_c
    if candidate[5] < p_min
        denom = p_c - candidate[5]
        t_p = denom > zero(T) ? (p_c - p_min) / denom : zero(T)
        theta = min(theta, max(zero(T), t_p))
    end
    v2_max = one(T) - alpha * margin_c
    if v2_h > v2_max
        dvx = candidate[2] - center[2]
        dvy = candidate[3] - center[3]
        dvz = candidate[4] - center[4]
        qa = dvx * dvx + dvy * dvy + dvz * dvz
        qb = center[2] * dvx + center[3] * dvy + center[4] * dvz
        qc = v2_c - v2_max # strictly negative since v2_c < v2_max
        if qa > zero(T)
            disc = sqrt(max(zero(T), qb * qb - qa * qc))
            t_v = qb >= zero(T) ? (-qc / (qb + disc)) : ((-qb + disc) / qa)
            theta = min(theta, max(zero(T), t_v))
        else
            theta = zero(T)
        end
    end
    theta = min(one(T), max(zero(T), theta))

    # Convex blend strictly between center and candidate.
    if M === :four_velocity
        uc = _rmhd_velocity_to_four_velocity(SVector{3,T}(center[2], center[3], center[4]))
        uh = _rmhd_velocity_to_four_velocity(SVector{3,T}(candidate[2], candidate[3], candidate[4]))
        use_u4 = all(isfinite, uc) && all(isfinite, uh)
        for _ in 1:9
            om = one(T) - theta
            q_lim = if use_u4
                v_lim = _rmhd_four_velocity_to_velocity(om * uc + theta * uh)
                SVector{8,T}(
                    om * center[1] + theta * candidate[1],
                    v_lim[1], v_lim[2], v_lim[3],
                    om * center[5] + theta * candidate[5],
                    om * center[6] + theta * candidate[6],
                    om * center[7] + theta * candidate[7],
                    om * center[8] + theta * candidate[8],
                )
            else
                om * center + theta * candidate
            end
            primitive_is_admissible(model, q_lim) && return q_lim, theta
            theta *= T(0.5)
        end
        return center, zero(T)
    end

    for _ in 1:9
        om = one(T) - theta
        q_lim = om * center + theta * candidate
        primitive_is_admissible(model, q_lim) && return q_lim, theta
        theta *= T(0.5)
    end
    return center, zero(T)
end

"""
    _rmhd_deconv_cell_nothrow(model, q_avg, u_pt, b_pt, rho_lo, rho_hi, p_lo, p_hi) -> (q_pt, smooth)

Smoothness- and admissibility-gated 6th-order cell-average-to-point primitive
deconvolution. Returns `(q_pt, Int8(1))` on smooth regions and safely falls
back to `(q_avg, Int8(0))` near discontinuities or failed/extreme recoveries.
"""
@inline function _rmhd_deconv_cell_nothrow(
    model::GammaLawRMHD{T},
    q_avg::SVector{8,T},
    u_pt::SVector{5,T},
    b_pt::SVector{3,T},
    rho_lo::T,
    rho_hi::T,
    p_lo::T,
    p_hi::T,
) where {T}
    primitive_is_admissible(model, q_avg) || return _rmhd_nan_svector(SVector{8,T}), Int8(0)
    (isfinite(rho_lo) && isfinite(rho_hi) && isfinite(p_lo) && isfinite(p_hi) &&
     rho_lo > zero(T) && p_lo > zero(T) &&
     rho_hi <= T(2) * rho_lo && p_hi <= T(2) * p_lo) || return q_avg, Int8(0)
    (all(isfinite, u_pt) && all(isfinite, b_pt) && u_pt[1] > zero(T) && u_pt[5] > zero(T)) ||
        return q_avg, Int8(0)

    cons_pt = SVector{8,T}(u_pt[1], u_pt[2], u_pt[3], u_pt[4], u_pt[5], b_pt[1], b_pt[2], b_pt[3])
    rec = _recover_rmhd_primitive(model, cons_pt, T(32) * eps(T), 96)
    rec.status == RecoverySuccess || return q_avg, Int8(0)
    q_pt = rec.primitive
    primitive_is_admissible(model, q_pt) || return q_avg, Int8(0)

    rho_avg = q_avg[1]
    p_avg = q_avg[5]
    inv_w2_avg = one(T) - (q_avg[2] * q_avg[2] + q_avg[3] * q_avg[3] + q_avg[4] * q_avg[4])
    inv_w2_pt = one(T) - (q_pt[2] * q_pt[2] + q_pt[3] * q_pt[3] + q_pt[4] * q_pt[4])
    if q_pt[1] > T(0.5) * rho_avg && q_pt[1] < T(2) * rho_avg &&
       q_pt[5] > T(0.5) * p_avg && q_pt[5] < T(2) * p_avg &&
       inv_w2_pt > T(0.5) * inv_w2_avg
        return q_pt, Int8(1)
    end
    return q_avg, Int8(0)
end

@inline function _rmhd_weno5_idx_1d(i::Int, n::Int, periodic::Bool)
    return periodic ? mod1(i, n) : clamp(i, 1, n)
end

"""
    reconstruct_weno5(model, primitive; conservative=nothing, boundary=:outflow, velocity_reconstruction=:velocity)

One-dimensional WENO5-Z reconstruction with convex positivity-preserving
limiting. When `conservative` cell averages are supplied, applies 6th-order
smoothness-gated deconvolution before point-value WENO5-Z to achieve full
5th-order finite-volume accuracy on nonlinear smooth waves.
"""
function reconstruct_weno5(
    model::GammaLawRMHD{T},
    primitive::Vector{SVector{8,T}};
    conservative::Union{Nothing,Vector{SVector{8,T}}}=nothing,
    boundary::Symbol=:outflow,
    velocity_reconstruction::Symbol=:velocity,
) where {T}
    n = length(primitive)
    n >= 4 || throw(ArgumentError("WENO5-Z requires at least four cells"))
    boundary in (:periodic, :outflow) || throw(ArgumentError("unsupported RMHD WENO5-Z boundary"))
    _rmhd_validate_velocity_reconstruction(velocity_reconstruction)
    all(state -> state[6] == primitive[1][6], primitive) ||
        throw(ArgumentError("one-dimensional RMHD requires a spatially constant Bx"))
    periodic = boundary === :periodic
    mode = velocity_reconstruction === :four_velocity ? Val(:four_velocity) : Val(:velocity)

    q_pt = similar(primitive)
    if conservative === nothing
        copyto!(q_pt, primitive)
    else
        length(conservative) == n || throw(DimensionMismatch("conservative and primitive lengths must match"))
        for i in 1:n
            im2 = _rmhd_weno5_idx_1d(i - 2, n, periodic)
            im1 = _rmhd_weno5_idx_1d(i - 1, n, periodic)
            ip1 = _rmhd_weno5_idx_1d(i + 1, n, periodic)
            ip2 = _rmhd_weno5_idx_1d(i + 2, n, periodic)
            use6 = periodic || (i >= 3 && i <= n - 2)
            use4 = !use6 && (i >= 2 && i <= n - 1)
            u_pt = if use6
                SVector{5,T}(ntuple(c -> _rmhd_deconv6_1d(
                    conservative[im2][c], conservative[im1][c], conservative[i][c],
                    conservative[ip1][c], conservative[ip2][c]), Val(5)))
            elseif use4
                SVector{5,T}(ntuple(c -> _rmhd_deconv4_1d(
                    conservative[im1][c], conservative[i][c], conservative[ip1][c]), Val(5)))
            else
                SVector{5,T}(ntuple(c -> conservative[i][c], Val(5)))
            end
            b_pt = if use6
                SVector{3,T}(
                    conservative[i][6],
                    _rmhd_deconv6_1d(conservative[im2][7], conservative[im1][7], conservative[i][7],
                        conservative[ip1][7], conservative[ip2][7]),
                    _rmhd_deconv6_1d(conservative[im2][8], conservative[im1][8], conservative[i][8],
                        conservative[ip1][8], conservative[ip2][8]),
                )
            elseif use4
                SVector{3,T}(
                    conservative[i][6],
                    _rmhd_deconv4_1d(conservative[im1][7], conservative[i][7], conservative[ip1][7]),
                    _rmhd_deconv4_1d(conservative[im1][8], conservative[i][8], conservative[ip1][8]),
                )
            else
                SVector{3,T}(conservative[i][6], conservative[i][7], conservative[i][8])
            end
            rho_lo = min(primitive[im2][1], primitive[im1][1], primitive[i][1], primitive[ip1][1], primitive[ip2][1])
            rho_hi = max(primitive[im2][1], primitive[im1][1], primitive[i][1], primitive[ip1][1], primitive[ip2][1])
            p_lo = min(primitive[im2][5], primitive[im1][5], primitive[i][5], primitive[ip1][5], primitive[ip2][5])
            p_hi = max(primitive[im2][5], primitive[im1][5], primitive[i][5], primitive[ip1][5], primitive[ip2][5])
            q_pt[i], _ = _rmhd_deconv_cell_nothrow(model, primitive[i], u_pt, b_pt, rho_lo, rho_hi, p_lo, p_hi)
        end
    end

    lower_faces, upper_faces = similar(primitive), similar(primitive)
    theta = ones(T, n)
    bx_const = primitive[1][6]
    for i in 1:n
        im2 = _rmhd_weno5_idx_1d(i - 2, n, periodic)
        im1 = _rmhd_weno5_idx_1d(i - 1, n, periodic)
        ip1 = _rmhd_weno5_idx_1d(i + 1, n, periodic)
        ip2 = _rmhd_weno5_idx_1d(i + 2, n, periodic)
        s1, s2, s3, s4, s5 = q_pt[im2], q_pt[im1], q_pt[i], q_pt[ip1], q_pt[ip2]
        raw_lo = setindex(_rmhd_weno5z_state_left_nothrow(s1, s2, s3, s4, s5, mode), bx_const, 6)
        raw_hi = setindex(_rmhd_weno5z_state_right_nothrow(s1, s2, s3, s4, s5, mode), bx_const, 6)
        lim_lo, th_lo = _rmhd_weno5z_limit_state_nothrow(model, s3, raw_lo, mode)
        lim_hi, th_hi = _rmhd_weno5z_limit_state_nothrow(model, s3, raw_hi, mode)
        lower_faces[i] = setindex(lim_lo, bx_const, 6)
        upper_faces[i] = setindex(lim_hi, bx_const, 6)
        theta[i] = min(th_lo, th_hi)
    end
    return (; lower_faces, upper_faces, theta)
end
