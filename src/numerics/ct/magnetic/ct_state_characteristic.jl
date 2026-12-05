# Q stores temperature at slot 6, while the nine reconstructed MHD variables
# use slot 6 for Bx. Skip temperature when reading a primitive stencil.
@inline ct_primitive_reconstruction_slot(n::Integer) = n <= 5 ? n : n + 1

@inline function ct_vanleer_slope(qm, qc, qp)
    delta_left = qc - qm
    delta_right = qp - qc
    product = delta_left * delta_right
    if product <= zero(product)
        return zero(product)
    end
    return 2 * product / (delta_left + delta_right)
end

@inline ct_plm_plus(qm, qc, qp) =
    qc + ct_vanleer_slope(qm, qc, qp) / 2

@inline ct_plm_minus(qm, qc, qp) =
    qc - ct_vanleer_slope(qm, qc, qp) / 2

@inline function ct_primitive_state(Q, i, j, k)
    @inbounds return SVector{9,FT}(
        Q[i,j,k,1], Q[i,j,k,2], Q[i,j,k,3], Q[i,j,k,4],
        Q[i,j,k,5], Q[i,j,k,7], Q[i,j,k,8], Q[i,j,k,9],
        Q[i,j,k,10],
    )
end

# The characteristic CT path stores reconstructed left/right states in the
# inviscid/viscous face-flux work arrays before HLLD consumes them.  CT does
# not evolve the GLM psi component, so component 9 of those *temporary* face
# states is available as an exact pressure sidecar.  This avoids recovering a
# tiny positive thermal pressure by subtracting O(kinetic + magnetic) terms
# from total energy.  No cell state, face field, or flux component is clipped.
@inline function ct_hlld_pack_pressure_carrier(
    state::SVector{9,T}, pressure::T,
) where {T}
    return SVector{9,T}(
        state[1],state[2],state[3],state[4],state[5],
        state[6],state[7],state[8],pressure,
    )
end

@inline function ct_hlld_unpack_pressure_carrier(
    carrier::SVector{9,T},
) where {T}
    state = SVector{9,T}(
        carrier[1],carrier[2],carrier[3],carrier[4],carrier[5],
        carrier[6],carrier[7],carrier[8],zero(T),
    )
    return state,carrier[9]
end

@inline function _ct_mhd_nan_basis(::Type{T}) where {T}
    nan = T(NaN)
    return (
        rho=nan, sqrtd=nan, isqrtd=nan, asq=nan, sound=nan,
        cf=nan, cs=nan, beta2=nan, beta3=nan,
        alpha_f=nan, alpha_s=nan, bsign=nan,
    )
end

# Seven-wave primitive-variable eigensystem from Athena (2008), Appendix A.
# The primitive order is (rho, vn, vt1, vt2, p, Bt1, Bt2); Bn is supplied
# separately by CT and is not reconstructed.
@inline function ct_mhd_characteristic_basis(W::SVector{7,T}, bn::T, gamma::T) where {T}
    rho = W[1]
    pressure = W[5]
    if !(isfinite(rho) && rho > zero(T) &&
         isfinite(pressure) && pressure > zero(T) && isfinite(bn))
        return _ct_mhd_nan_basis(T)
    end

    # Athena's primitive eigensystem is written for the normalized field
    # b_hat = B/sqrt(mu0). Keep the public CT state in Tesla and convert only
    # inside the characteristic algebra.
    bt1 = W[6] * INV_SQRT_MU0_SI
    bt2 = W[7] * INV_SQRT_MU0_SI
    bn_hat = bn * INV_SQRT_MU0_SI
    btsq = bt1*bt1 + bt2*bt2
    bnsq = bn_hat*bn_hat
    gamma_pressure = gamma*pressure
    tdif = bnsq + btsq - gamma_pressure
    separation = sqrt(tdif*tdif + T(4)*gamma_pressure*btsq)
    cf_numerator = T(0.5)*(bnsq + btsq + gamma_pressure + separation)
    if !(isfinite(cf_numerator) && cf_numerator > zero(T))
        return _ct_mhd_nan_basis(T)
    end

    invrho = one(T)/rho
    cfsq = cf_numerator*invrho
    cssq = gamma_pressure*bnsq*invrho/cf_numerator
    asq = gamma_pressure*invrho
    if !(isfinite(cfsq) && cfsq >= zero(T) &&
         isfinite(cssq) && cssq >= zero(T) &&
         isfinite(asq) && asq > zero(T))
        return _ct_mhd_nan_basis(T)
    end

    cf = sqrt(cfsq)
    cs = sqrt(cssq)
    sound = sqrt(asq)
    bt = sqrt(btsq)
    if bt > zero(T)
        beta2 = bt1/bt
        beta3 = bt2/bt
    else
        beta2 = one(T)
        beta3 = zero(T)
    end

    if cfsq - cssq <= zero(T)
        alpha_f = one(T)
        alpha_s = zero(T)
    elseif asq - cssq <= zero(T)
        alpha_f = zero(T)
        alpha_s = one(T)
    elseif cfsq - asq <= zero(T)
        alpha_f = one(T)
        alpha_s = zero(T)
    else
        inv_separation = one(T)/(cfsq - cssq)
        alpha_f = sqrt((asq - cssq)*inv_separation)
        alpha_s = sqrt((cfsq - asq)*inv_separation)
    end

    sqrtd = sqrt(rho)
    return (
        rho=rho, sqrtd=sqrtd, isqrtd=one(T)/sqrtd,
        asq=asq, sound=sound, cf=cf, cs=cs,
        beta2=beta2, beta3=beta3,
        alpha_f=alpha_f, alpha_s=alpha_s,
        bsign=bn >= zero(T) ? one(T) : -one(T),
    )
end

@inline function ct_mhd_primitive_to_characteristic(basis, delta::SVector{7,T}) where {T}
    nf = T(0.5)/basis.asq
    qf = nf*basis.cf*basis.alpha_f*basis.bsign
    qs = nf*basis.cs*basis.alpha_s*basis.bsign
    af_prime = T(0.5)*basis.alpha_f/(basis.sound*basis.sqrtd)
    as_prime = T(0.5)*basis.alpha_s/(basis.sound*basis.sqrtd)
    velocity_beta = basis.beta2*delta[3] + basis.beta3*delta[4]
    magnetic_beta = INV_SQRT_MU0_SI * (
        basis.beta2*delta[6] + basis.beta3*delta[7]
    )
    pressure_over_rho = delta[5]/basis.rho

    return SVector{7,T}(
        nf*basis.alpha_f*(pressure_over_rho - basis.cf*delta[2]) +
            qs*velocity_beta + as_prime*magnetic_beta,
        T(0.5)*(
            basis.beta2*(delta[7]*INV_SQRT_MU0_SI*basis.bsign*basis.isqrtd + delta[4]) -
            basis.beta3*(delta[6]*INV_SQRT_MU0_SI*basis.bsign*basis.isqrtd + delta[3])
        ),
        nf*basis.alpha_s*(pressure_over_rho - basis.cs*delta[2]) -
            qf*velocity_beta - af_prime*magnetic_beta,
        delta[1] - delta[5]/basis.asq,
        nf*basis.alpha_s*(pressure_over_rho + basis.cs*delta[2]) +
            qf*velocity_beta - af_prime*magnetic_beta,
        T(0.5)*(
            basis.beta2*(delta[7]*INV_SQRT_MU0_SI*basis.bsign*basis.isqrtd - delta[4]) -
            basis.beta3*(delta[6]*INV_SQRT_MU0_SI*basis.bsign*basis.isqrtd - delta[3])
        ),
        nf*basis.alpha_f*(pressure_over_rho + basis.cf*delta[2]) -
            qs*velocity_beta + as_prime*magnetic_beta,
    )
end

@inline function ct_mhd_characteristic_to_primitive(basis, characteristic::SVector{7,T}) where {T}
    fast_sum = characteristic[1] + characteristic[7]
    slow_sum = characteristic[3] + characteristic[5]
    qf = basis.cf*basis.alpha_f*basis.bsign
    qs = basis.cs*basis.alpha_s*basis.bsign
    af = basis.sound*basis.alpha_f*basis.sqrtd
    as = basis.sound*basis.alpha_s*basis.sqrtd
    velocity_beta = qs*(characteristic[1] - characteristic[7]) +
        qf*(characteristic[5] - characteristic[3])
    magnetic_beta = as*fast_sum - af*slow_sum

    return SVector{7,T}(
        basis.rho*(basis.alpha_f*fast_sum + basis.alpha_s*slow_sum) +
            characteristic[4],
        basis.cf*basis.alpha_f*(characteristic[7] - characteristic[1]) +
            basis.cs*basis.alpha_s*(characteristic[5] - characteristic[3]),
        basis.beta2*velocity_beta +
            basis.beta3*(characteristic[6] - characteristic[2]),
        basis.beta3*velocity_beta +
            basis.beta2*(characteristic[2] - characteristic[6]),
        basis.rho*basis.asq*(
            basis.alpha_f*fast_sum + basis.alpha_s*slow_sum
        ),
        SQRT_MU0_SI * (
            basis.beta2*magnetic_beta - basis.beta3*basis.bsign*basis.sqrtd*(
                characteristic[6] + characteristic[2]
            )
        ),
        SQRT_MU0_SI * (
            basis.beta3*magnetic_beta + basis.beta2*basis.bsign*basis.sqrtd*(
                characteristic[6] + characteristic[2]
            )
        ),
    )
end

@inline function ct_mhd_local_frame(nx::T, ny::T, nz::T) where {T}
    normal_norm = sqrt(nx*nx + ny*ny + nz*nz)
    if !(isfinite(normal_norm) && normal_norm > zero(T))
        nan = T(NaN)
        return SVector{9,T}(ntuple(_ -> nan, Val(9)))
    end
    normal_x = nx/normal_norm
    normal_y = ny/normal_norm
    normal_z = nz/normal_norm
    if abs(normal_x) > abs(normal_z)
        tangent_norm = sqrt(normal_x*normal_x + normal_y*normal_y)
        tangent1_x = -normal_y/tangent_norm
        tangent1_y = normal_x/tangent_norm
        tangent1_z = zero(T)
    else
        tangent_norm = sqrt(normal_y*normal_y + normal_z*normal_z)
        tangent1_x = zero(T)
        tangent1_y = -normal_z/tangent_norm
        tangent1_z = normal_y/tangent_norm
    end
    tangent2_x = normal_y*tangent1_z - normal_z*tangent1_y
    tangent2_y = normal_z*tangent1_x - normal_x*tangent1_z
    tangent2_z = normal_x*tangent1_y - normal_y*tangent1_x
    return SVector{9,T}(
        normal_x, normal_y, normal_z,
        tangent1_x, tangent1_y, tangent1_z,
        tangent2_x, tangent2_y, tangent2_z,
    )
end

@inline function ct_mhd_global_to_local(W::SVector{9,T}, frame::SVector{9,T}) where {T}
    return SVector{7,T}(
        W[1],
        W[2]*frame[1] + W[3]*frame[2] + W[4]*frame[3],
        W[2]*frame[4] + W[3]*frame[5] + W[4]*frame[6],
        W[2]*frame[7] + W[3]*frame[8] + W[4]*frame[9],
        W[5],
        W[6]*frame[4] + W[7]*frame[5] + W[8]*frame[6],
        W[6]*frame[7] + W[7]*frame[8] + W[8]*frame[9],
    )
end

@inline function ct_mhd_local_to_global(
    W::SVector{7,T}, psi::T, bn::T, frame::SVector{9,T},
) where {T}
    velocity_x = W[2]*frame[1] + W[3]*frame[4] + W[4]*frame[7]
    velocity_y = W[2]*frame[2] + W[3]*frame[5] + W[4]*frame[8]
    velocity_z = W[2]*frame[3] + W[3]*frame[6] + W[4]*frame[9]
    magnetic_x = bn*frame[1] + W[6]*frame[4] + W[7]*frame[7]
    magnetic_y = bn*frame[2] + W[6]*frame[5] + W[7]*frame[8]
    magnetic_z = bn*frame[3] + W[6]*frame[6] + W[7]*frame[9]
    return SVector{9,T}(
        W[1], velocity_x, velocity_y, velocity_z, W[5],
        magnetic_x, magnetic_y, magnetic_z, psi,
    )
end

@inline function ct_vanleer_limited_delta(delta_left, delta_right)
    product = delta_left*delta_right
    if product <= zero(product)
        return zero(product)
    end
    return 2*product/(delta_left + delta_right)
end

@inline function ct_mhd_characteristic_plm(
    Wm::SVector{9,T}, Wc::SVector{9,T}, Wp::SVector{9,T},
    nx::T, ny::T, nz::T, bn::T, gamma::T, side::T,
) where {T}
    frame = ct_mhd_local_frame(nx, ny, nz)
    local_m = ct_mhd_global_to_local(Wm, frame)
    local_c = ct_mhd_global_to_local(Wc, frame)
    local_p = ct_mhd_global_to_local(Wp, frame)
    basis = ct_mhd_characteristic_basis(local_c, bn, gamma)
    characteristic_left = ct_mhd_primitive_to_characteristic(
        basis, local_c - local_m,
    )
    characteristic_right = ct_mhd_primitive_to_characteristic(
        basis, local_p - local_c,
    )
    limited = SVector{7,T}(ntuple(Val(7)) do n
        ct_vanleer_limited_delta(
            characteristic_left[n], characteristic_right[n],
        )
    end)
    primitive_slope = ct_mhd_characteristic_to_primitive(basis, limited)
    local_face = local_c + side*T(0.5)*primitive_slope
    psi_slope = ct_vanleer_slope(Wm[9], Wc[9], Wp[9])
    return ct_mhd_local_to_global(
        local_face, Wc[9] + side*T(0.5)*psi_slope, bn, frame,
    )
end

@inline ct_mhd_characteristic_plm_plus(
    Wm::SVector{9,T}, Wc::SVector{9,T}, Wp::SVector{9,T},
    nx::T, ny::T, nz::T, bn::T, gamma::T,
) where {T} = ct_mhd_characteristic_plm(
    Wm, Wc, Wp, nx, ny, nz, bn, gamma, one(T),
)

@inline ct_mhd_characteristic_plm_minus(
    Wm::SVector{9,T}, Wc::SVector{9,T}, Wp::SVector{9,T},
    nx::T, ny::T, nz::T, bn::T, gamma::T,
) where {T} = ct_mhd_characteristic_plm(
    Wm, Wc, Wp, nx, ny, nz, bn, gamma, -one(T),
)

# Point-value WENO-AO(5,3) at x_{i+1/2}. These coefficients interpolate
# cell-center point values; they are intentionally distinct from the P2A/A2P
# coefficients used by face quadrature and primitive recovery.
@inline function _ct_weno_ao53_point_beta_high(v::SVector{5,T}) where {T}
    a1 = (v[1]-T(8)*v[2]+T(8)*v[4]-v[5])/T(12)
    a2 = (-v[1]+T(16)*v[2]-T(30)*v[3]+T(16)*v[4]-v[5])/T(24)
    a3 = (-v[1]+T(2)*v[2]-T(2)*v[4]+v[5])/T(12)
    a4 = (v[1]-T(4)*v[2]+T(6)*v[3]-T(4)*v[4]+v[5])/T(24)
    return max(
        zero(T),
        a1*a1+T(0.5)*a1*a3+T(13)/T(3)*a2*a2+
        T(21)/T(5)*a2*a4+T(3129)/T(80)*a3*a3+
        T(87617)/T(140)*a4*a4,
    )
end

@inline function _ct_weno_ao53_point_beta_low(v::SVector{5,T}) where {T}
    left = T(13)/T(12)*(v[1]-T(2)*v[2]+v[3])^2+
           T(0.25)*(v[1]-T(4)*v[2]+T(3)*v[3])^2
    center = T(13)/T(12)*(v[2]-T(2)*v[3]+v[4])^2+
             T(0.25)*(v[2]-v[4])^2
    right = T(13)/T(12)*(v[3]-T(2)*v[4]+v[5])^2+
            T(0.25)*(T(3)*v[3]-T(4)*v[4]+v[5])^2
    return SVector{3,T}(left,center,right)
end

@inline function _ct_characteristic_ao_high_weight(::Type{T}) where {T}
    @static if @isdefined(ct_characteristic_ao_high_weight)
        return T(ct_characteristic_ao_high_weight)
    else
        return T(0.85)
    end
end

@inline function ct_weno_ao53_point_left(v::SVector{5,T}) where {T}
    v1 = v[1]; v2 = v[2]; v3 = v[3]; v4 = v[4]; v5 = v[5]
    finite_stencil = isfinite(v1) & isfinite(v2) & isfinite(v3) & isfinite(v4) & isfinite(v5)
    finite_stencil || return T(NaN)
    scale = max(abs(v1), abs(v2), abs(v3), abs(v4), abs(v5))
    iszero(scale) && return v3
    if v1 == v2 && v2 == v3 && v3 == v4 && v4 == v5
        return v3
    end

    normalized = v/scale
    beta_high = _ct_weno_ao53_point_beta_high(normalized)
    beta_low = _ct_weno_ao53_point_beta_low(normalized)
    tau = (
        abs(beta_high-beta_low[1])+abs(beta_high-beta_low[2])+
        abs(beta_high-beta_low[3])
    )/T(3)
    epsilon_beta = T(64)*eps(T)
    gamma_high = _ct_characteristic_ao_high_weight(T)
    gamma_low = (one(T)-gamma_high)/T(3)
    alpha_high = gamma_high*(
        one(T)+(tau/(beta_high+epsilon_beta))^2
    )
    alpha_left = gamma_low*(
        one(T)+(tau/(beta_low[1]+epsilon_beta))^2
    )
    alpha_center = gamma_low*(
        one(T)+(tau/(beta_low[2]+epsilon_beta))^2
    )
    alpha_right = gamma_low*(
        one(T)+(tau/(beta_low[3]+epsilon_beta))^2
    )
    alpha_sum = alpha_high+alpha_left+alpha_center+alpha_right
    high = T(3)/T(128)*normalized[1]-T(5)/T(32)*normalized[2]+
           T(45)/T(64)*normalized[3]+T(15)/T(32)*normalized[4]-
           T(5)/T(128)*normalized[5]
    if !(isfinite(alpha_sum) && alpha_sum > zero(T))
        return scale*high
    end
    low1 = T(3)/T(8)*normalized[1]-T(5)/T(4)*normalized[2]+T(15)/T(8)*normalized[3]
    low2 = -T(1)/T(8)*normalized[2]+T(3)/T(4)*normalized[3]+T(3)/T(8)*normalized[4]
    low3 = T(3)/T(8)*normalized[3]+T(3)/T(4)*normalized[4]-T(1)/T(8)*normalized[5]
    corrected_high = (
        high-gamma_low*(low1+low2+low3)
    )/gamma_high
    candidate = (
        alpha_high*corrected_high+alpha_left*low1+
        alpha_center*low2+alpha_right*low3
    )/alpha_sum
    return scale*(isfinite(candidate) ? candidate : high)
end

@inline ct_weno_ao53_point_right(v::SVector{5,T}) where {T} =
    ct_weno_ao53_point_left(reverse(v))

@inline function _ct_mhd_characteristic_weno_ao53(
    stencil::NTuple{7,SVector{9,T}},
    reference_left::SVector{9,T}, reference_right::SVector{9,T},
    nx::T, ny::T, nz::T, bn::T, gamma::T, ::Val{SIDE},
) where {T,SIDE}
    frame = ct_mhd_local_frame(nx,ny,nz)
    local_reference = T(0.5)*(
        ct_mhd_global_to_local(reference_left,frame)+
        ct_mhd_global_to_local(reference_right,frame)
    )
    basis = ct_mhd_characteristic_basis(local_reference,bn,gamma)
    characteristic_stencil = ntuple(Val(5)) do sample
        local_state = ct_mhd_global_to_local(stencil[sample+1],frame)
        ct_mhd_primitive_to_characteristic(
            basis,local_state-local_reference,
        )
    end
    characteristic_face = SVector{7,T}(ntuple(Val(7)) do wave
        values = SVector{5,T}(ntuple(
            sample -> characteristic_stencil[sample][wave],Val(5),
        ))
        SIDE == 1 ? ct_weno_ao53_point_left(values) :
                    ct_weno_ao53_point_right(values)
    end)
    psi_values = SVector{5,T}(ntuple(
        sample -> stencil[sample+1][9],Val(5),
    ))
    psi_face = SIDE == 1 ? ct_weno_ao53_point_left(psi_values) :
                           ct_weno_ao53_point_right(psi_values)
    local_face = local_reference+
        ct_mhd_characteristic_to_primitive(basis,characteristic_face)
    return ct_mhd_local_to_global(local_face,psi_face,bn,frame)
end

@inline function ct_mhd_characteristic_weno_ao53_left(
    W1::SVector{9,T}, W2::SVector{9,T}, W3::SVector{9,T},
    W4::SVector{9,T}, W5::SVector{9,T}, W6::SVector{9,T},
    W7::SVector{9,T}, nx::T, ny::T, nz::T, bn::T, gamma::T,
) where {T}
    return _ct_mhd_characteristic_weno_ao53(
        (W1,W2,W3,W4,W5,W6,W7),W4,W5,
        nx,ny,nz,bn,gamma,Val(1),
    )
end

@inline function ct_mhd_characteristic_weno_ao53_right(
    W1::SVector{9,T}, W2::SVector{9,T}, W3::SVector{9,T},
    W4::SVector{9,T}, W5::SVector{9,T}, W6::SVector{9,T},
    W7::SVector{9,T}, nx::T, ny::T, nz::T, bn::T, gamma::T,
) where {T}
    return _ct_mhd_characteristic_weno_ao53(
        (W1,W2,W3,W4,W5,W6,W7),W3,W4,
        nx,ny,nz,bn,gamma,Val(2),
    )
end

@inline function _ct_primitive_is_physical(state)
    T=eltype(state)
    return isfinite(state[1]) && state[1] > zero(T) &&
           isfinite(state[5]) && state[5] > zero(T) &&
           all(isfinite,state)
end

"""Choose a physical first-order primitive anchor without altering cell state.

POINT6 face reconstruction also runs on tangential ghost traces.  A limited
PLM state can therefore be inadmissible at the same time as its nominal owner
point value, even though an adjacent point value is admissible.  Prefer the
owner, then the state across the face, then the outer stencil value.  If none
is physical, preserve the original candidate so the strict tripwire retains
the first unrecoverable evidence.
"""
@inline function ct_select_physical_primitive_anchor(
    candidate, owner, across_face, outer,
)
    _ct_primitive_is_physical(candidate) && return candidate
    _ct_primitive_is_physical(owner) && return owner
    _ct_primitive_is_physical(across_face) && return across_face
    _ct_primitive_is_physical(outer) && return outer
    return candidate
end

@inline function _ct_characteristic_density_floor(::Type{T}) where {T}
    @static if @isdefined(density_floor)
        return T(density_floor)
    else
        return T(1.0e-12)
    end
end

@inline function _ct_characteristic_pressure_floor(::Type{T}) where {T}
    @static if @isdefined(pressure_floor)
        return T(pressure_floor)
    else
        return T(1.0e-12)
    end
end

@inline function _ct_characteristic_limit_iterations()
    @static if @isdefined(ct_characteristic_limiter_iterations)
        return Int(ct_characteristic_limiter_iterations)
    else
        return 16
    end
end

@inline function _ct_characteristic_state_is_admissible(state)
    T=eltype(state)
    return _ct_primitive_is_physical(state) &&
           state[1] >= _ct_characteristic_density_floor(T) &&
           state[5] >= _ct_characteristic_pressure_floor(T)
end

@inline function _ct_characteristic_convex_limit(
    high::SVector{9,T}, anchor::SVector{9,T},
) where {T}
    _ct_characteristic_state_is_admissible(anchor) ||
        return anchor,zero(T),false
    _ct_characteristic_state_is_admissible(high) &&
        return high,one(T),false
    all(isfinite,high) || return anchor,zero(T),false

    theta_max=one(T)
    density_floor_value=_ct_characteristic_density_floor(T)
    pressure_floor_value=_ct_characteristic_pressure_floor(T)
    if high[1] < density_floor_value
        denominator=anchor[1]-high[1]
        if !(isfinite(denominator) && denominator > zero(T))
            return anchor,zero(T),true
        end
        theta_max=min(
            theta_max,
            clamp((anchor[1]-density_floor_value)/denominator,zero(T),one(T)),
        )
    end
    if high[5] < pressure_floor_value
        denominator=anchor[5]-high[5]
        if !(isfinite(denominator) && denominator > zero(T))
            return anchor,zero(T),true
        end
        theta_max=min(
            theta_max,
            clamp((anchor[5]-pressure_floor_value)/denominator,zero(T),one(T)),
        )
    end
    limited=anchor+theta_max*(high-anchor)
    if _ct_characteristic_state_is_admissible(limited)
        return limited,theta_max,true
    end

    lower=zero(T)
    upper=theta_max
    for _ in 1:_ct_characteristic_limit_iterations()
        middle=T(0.5)*(lower+upper)
        trial=anchor+middle*(high-anchor)
        if _ct_characteristic_state_is_admissible(trial)
            lower=middle
        else
            upper=middle
        end
    end
    return anchor+lower*(high-anchor),lower,true
end

@inline function _ct_characteristic_convex_or_plm_recovery_side(
    primitive_state::SVector{9,T},
    Wm::SVector{9,T}, anchor::SVector{9,T}, Wp::SVector{9,T},
    nx::T, ny::T, nz::T, face_bn::T, gamma::T, is_right::Bool,
) where {T}
    limited,_,recoverable=_ct_characteristic_convex_limit(
        primitive_state,anchor,
    )
    recoverable && return limited,Int32(2)

    plm_state = is_right ?
        ct_mhd_characteristic_plm_minus(
            Wm,anchor,Wp,nx,ny,nz,face_bn,gamma,
        ) :
        ct_mhd_characteristic_plm_plus(
            Wm,anchor,Wp,nx,ny,nz,face_bn,gamma,
        )
    _ct_characteristic_state_is_admissible(plm_state) &&
        return plm_state,Int32(3)
    return anchor,Int32(4)
end

@inline function _ct_characteristic_convex_or_plm_recovery(
    primitive_state::SVector{9,T},
    Wm::SVector{9,T}, anchor::SVector{9,T}, Wp::SVector{9,T},
    nx::T, ny::T, nz::T, face_bn::T, gamma::T, ::Val{SIDE},
) where {T,SIDE}
    return _ct_characteristic_convex_or_plm_recovery_side(
        primitive_state,Wm,anchor,Wp,nx,ny,nz,face_bn,gamma,SIDE != 1,
    )
end

@inline function _ct_characteristic_candidate_admissible(
    stencil::NTuple{7,SVector{9,T}},
    nx::T, ny::T, nz::T, face_bn::T, gamma::T,
    ::Val{SIDE}, use_ao::Bool=false,
) where {T,SIDE}
    anchor=stencil[4]
    primitive_state = if use_ao && SIDE == 1
        ct_mhd_characteristic_weno_ao53_left(
            stencil...,nx,ny,nz,face_bn,gamma,
        )
    elseif use_ao
        ct_mhd_characteristic_weno_ao53_right(
            stencil...,nx,ny,nz,face_bn,gamma,
        )
    elseif SIDE == 1
        ct_mhd_characteristic_weno7_left(
            stencil...,nx,ny,nz,face_bn,gamma,
        )
    else
        ct_mhd_characteristic_weno7_right(
            stencil...,nx,ny,nz,face_bn,gamma,
        )
    end
    if _ct_characteristic_state_is_admissible(primitive_state)
        return primitive_state,(use_ao ? Int32(1) : Int32(0))
    end
    return _ct_characteristic_convex_or_plm_recovery(
        primitive_state,stencil[3],anchor,stencil[5],
        nx,ny,nz,face_bn,gamma,Val(SIDE),
    )
end

@inline function _ct_characteristic_candidate_admissible(
    stencil::NTuple{7,SVector{9,T}},
    nx::T, ny::T, nz::T, face_bn::T, gamma::T,
    side::Val{SIDE}, troubled_level::Int32,
) where {T,SIDE}
    if troubled_level >= Int32(3)
        # Level 3 represents a grid-scale magnetic discontinuity/current
        # sheet.  Use
        # the physically owned adjacent cell as a piecewise-constant face
        # state; the face-normal field remains supplied by CT downstream.
        return stencil[4],Int32(4)
    end
    return _ct_characteristic_candidate_admissible(
        stencil,nx,ny,nz,face_bn,gamma,side,
        troubled_level >= Int32(1),
    )
end

@inline _ct_characteristic_weno7_admissible(
    stencil,nx,ny,nz,face_bn,gamma,side,
) = _ct_characteristic_candidate_admissible(
    stencil,nx,ny,nz,face_bn,gamma,side,false,
)

@inline function _ct_mhd_characteristic_weno7(
    stencil::NTuple{7,SVector{9,T}},
    reference_left::SVector{9,T}, reference_right::SVector{9,T},
    nx::T, ny::T, nz::T, bn::T, gamma::T, ::Val{SIDE},
) where {T,SIDE}
    frame = ct_mhd_local_frame(nx, ny, nz)
    local_reference = T(0.5) * (
        ct_mhd_global_to_local(reference_left, frame) +
        ct_mhd_global_to_local(reference_right, frame)
    )
    basis = ct_mhd_characteristic_basis(local_reference, bn, gamma)
    characteristic_stencil = ntuple(Val(7)) do s
        local_state = ct_mhd_global_to_local(stencil[s], frame)
        ct_mhd_primitive_to_characteristic(
            basis, local_state - local_reference,
        )
    end
    characteristic_face = SVector{7,T}(ntuple(Val(7)) do wave
        values = SVector{7,T}(ntuple(Val(7)) do s
            characteristic_stencil[s][wave]
        end)
        SIDE == 1 ? weno7_point_face_left(values, one(T)) :
                    weno7_point_face_right(values, one(T))
    end)
    psi_values = SVector{7,T}(ntuple(s -> stencil[s][9], Val(7)))
    psi_face = SIDE == 1 ? weno7_point_face_left(psi_values, one(T)) :
                           weno7_point_face_right(psi_values, one(T))
    local_face = local_reference +
                 ct_mhd_characteristic_to_primitive(
                     basis, characteristic_face,
                 )
    return ct_mhd_local_to_global(local_face, psi_face, bn, frame)
end

@inline function ct_mhd_characteristic_weno7_left(
    W1::SVector{9,T}, W2::SVector{9,T}, W3::SVector{9,T},
    W4::SVector{9,T}, W5::SVector{9,T}, W6::SVector{9,T},
    W7::SVector{9,T}, nx::T, ny::T, nz::T, bn::T, gamma::T,
) where {T}
    return _ct_mhd_characteristic_weno7(
        (W1, W2, W3, W4, W5, W6, W7), W4, W5,
        nx, ny, nz, bn, gamma, Val(1),
    )
end

@inline function ct_mhd_characteristic_weno7_right(
    W1::SVector{9,T}, W2::SVector{9,T}, W3::SVector{9,T},
    W4::SVector{9,T}, W5::SVector{9,T}, W6::SVector{9,T},
    W7::SVector{9,T}, nx::T, ny::T, nz::T, bn::T, gamma::T,
) where {T}
    return _ct_mhd_characteristic_weno7(
        (W1, W2, W3, W4, W5, W6, W7), W3, W4,
        nx, ny, nz, bn, gamma, Val(2),
    )
end

@inline function ct_mhd_characteristic_weno7_interface_primitives(
    Wim3::SVector{9,T}, Wim2::SVector{9,T}, Wim1::SVector{9,T},
    Wi::SVector{9,T}, Wip1::SVector{9,T}, Wip2::SVector{9,T},
    Wip3::SVector{9,T}, Wip4::SVector{9,T},
    nx::T, ny::T, nz::T, bn::T, gamma::T,
) where {T}
    left = ct_mhd_characteristic_weno7_left(
        Wim3, Wim2, Wim1, Wi, Wip1, Wip2, Wip3,
        nx, ny, nz, bn, gamma,
    )
    right = ct_mhd_characteristic_weno7_right(
        Wim2, Wim1, Wi, Wip1, Wip2, Wip3, Wip4,
        nx, ny, nz, bn, gamma,
    )
    return left, right
end

@inline function ct_mhd_characteristic_weno7_interface_states(
    Wim3::SVector{9,T}, Wim2::SVector{9,T}, Wim1::SVector{9,T},
    Wi::SVector{9,T}, Wip1::SVector{9,T}, Wip2::SVector{9,T},
    Wip3::SVector{9,T}, Wip4::SVector{9,T},
    nx::T, ny::T, nz::T, bn::T, gamma::T,
) where {T}
    left, right = ct_mhd_characteristic_weno7_interface_primitives(
        Wim3, Wim2, Wim1, Wi, Wip1, Wip2, Wip3, Wip4,
        nx, ny, nz, bn, gamma,
    )
    return (
        ct_primitive_to_conservative(left, nx, ny, nz, bn, gamma),
        ct_primitive_to_conservative(right, nx, ny, nz, bn, gamma),
    )
end

@inline function ct_primitive_to_conservative(
    W::SVector{9,T}, ::Val{BI}, bface::T, gamma::T,
) where {T,BI}
    rho = W[1]
    velocity_x = W[2]
    velocity_y = W[3]
    velocity_z = W[4]
    pressure = W[5]
    magnetic_x = BI == 6 ? bface : W[6]
    magnetic_y = BI == 7 ? bface : W[7]
    magnetic_z = BI == 8 ? bface : W[8]
    kinetic = T(0.5) * rho * (
        velocity_x^2 + velocity_y^2 + velocity_z^2
    )
    magnetic = T(0.5) * INV_MU0_SI * (
        magnetic_x^2 + magnetic_y^2 + magnetic_z^2
    )
    energy = isothermal_mhd ? kinetic + magnetic + pressure :
        pressure / (gamma - one(T)) + kinetic + magnetic
    return SVector{9,T}(
        rho,
        rho * velocity_x,
        rho * velocity_y,
        rho * velocity_z,
        energy,
        magnetic_x,
        magnetic_y,
        magnetic_z,
        W[9],
    )
end

@inline function ct_mhd_characteristic_interface_states(
    Wm::SVector{9,T}, Wc::SVector{9,T},
    Wp::SVector{9,T}, Wpp::SVector{9,T},
    normal_x::T, normal_y::T, normal_z::T,
    face_bn::T, gamma::T,
) where {T}
    left_primitive = ct_mhd_characteristic_plm_plus(
        Wm, Wc, Wp, normal_x, normal_y, normal_z, face_bn, gamma,
    )
    right_primitive = ct_mhd_characteristic_plm_minus(
        Wc, Wp, Wpp, normal_x, normal_y, normal_z, face_bn, gamma,
    )
    return (
        ct_primitive_to_conservative(
            left_primitive, normal_x, normal_y, normal_z, face_bn, gamma,
        ),
        ct_primitive_to_conservative(
            right_primitive, normal_x, normal_y, normal_z, face_bn, gamma,
        ),
    )
end

@inline function ct_primitive_to_conservative(
    W::SVector{9,T}, normal_x::T, normal_y::T, normal_z::T,
    face_bn::T, gamma::T,
) where {T}
    rho = W[1]
    velocity_x = W[2]
    velocity_y = W[3]
    velocity_z = W[4]
    pressure = W[5]
    magnetic_x, magnetic_y, magnetic_z = ct_replace_normal_component(
        W[6], W[7], W[8], normal_x, normal_y, normal_z, face_bn,
    )
    kinetic = T(0.5) * rho * (
        velocity_x^2 + velocity_y^2 + velocity_z^2
    )
    magnetic = T(0.5) * INV_MU0_SI * (
        magnetic_x^2 + magnetic_y^2 + magnetic_z^2
    )
    energy = isothermal_mhd ? kinetic + magnetic + pressure :
        pressure / (gamma - one(T)) + kinetic + magnetic
    return SVector{9,T}(
        rho,
        rho * velocity_x,
        rho * velocity_y,
        rho * velocity_z,
        energy,
        magnetic_x,
        magnetic_y,
        magnetic_z,
        W[9],
    )
end

"""Assemble a CT face state from primitive thermodynamics and the final B.

The split-field reconstruction obtains the thermodynamic variables and the
perturbation magnetic field with different nonlinear reconstructions.  Build
the conservative state only after both are known, so the carrier energy is
formed directly as ``p/(gamma-1) + K + M(B_face)``.  This is algebraically the
same physical state as applying a magnetic-energy delta to an already formed
conservative state, but avoids losing the reconstructed pressure in a low-beta
subtraction.  The CT normal component remains authoritative.
"""
@inline function ct_primitive_to_conservative_with_magnetic(
    W::SVector{9,T}, magnetic::SVector{3,T},
    normal_x::T, normal_y::T, normal_z::T, face_bn::T, gamma::T,
) where {T}
    final_primitive = SVector{9,T}(
        W[1], W[2], W[3], W[4], W[5],
        magnetic[1], magnetic[2], magnetic[3], W[9],
    )
    return ct_primitive_to_conservative(
        final_primitive, normal_x, normal_y, normal_z, face_bn, gamma,
    )
end
