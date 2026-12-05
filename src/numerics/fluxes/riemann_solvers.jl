if !@isdefined(MHD_SI_UNITS_LOADED)
    include(joinpath(@__DIR__, "..", "..", "core", "state", "mhd_units.jl"))
end

if !@isdefined(MHDFluxResult)
    include(joinpath(@__DIR__, "mhd_flux_contract.jl"))
end

if !@isdefined(POSITIVITY_POLICY_LOADED)
    include(joinpath(@__DIR__, "..", "..", "core", "config", "positivity_policy.jl"))
end

@inline _hydro_flux_density_valid(rho) =
    isfinite(rho) && rho > zero(FT) && rho >= density_floor
@inline _hydro_nan_flux() =
    SVector{5, FT}(FT(NaN), FT(NaN), FT(NaN), FT(NaN), FT(NaN))
@inline _hydro_invalid_flux(UL, UR) = _hydro_nan_flux()
@inline _hydro_flux_inputs_valid(UL, UR) =
    @inbounds(
        isfinite(UL[1]) && isfinite(UL[2]) && isfinite(UL[3]) && isfinite(UL[4]) && isfinite(UL[5]) &&
        isfinite(UR[1]) && isfinite(UR[2]) && isfinite(UR[3]) && isfinite(UR[4]) && isfinite(UR[5])
    ) &&
    _hydro_flux_density_valid(UL[1]) && _hydro_flux_density_valid(UR[1])
@inline _hydro_raw_pressure_invalid(ρL, raw_pL, ρR, raw_pR) =
    positivity_is_invalid(ρL, raw_pL) || positivity_is_invalid(ρR, raw_pR)
@inline _mhd_invalid_flux(UL, UR) = _mhd_nan_flux()
@inline _mhd_flux_inputs_valid(UL, UR) =
    all(isfinite, UL) && all(isfinite, UR) &&
    _hydro_flux_density_valid(UL[1]) && _hydro_flux_density_valid(UR[1])

@inline function _riemann_sqrt(x::Float64)
    @static if @isdefined(USE_ROCM) && USE_ROCM
        return sqrt(x)
    else
        return Core.Intrinsics.sqrt_llvm(x)
    end
end
@inline function _riemann_sqrt(x::Float32)
    @static if @isdefined(USE_ROCM) && USE_ROCM
        return sqrt(x)
    else
        return Core.Intrinsics.sqrt_llvm(x)
    end
end
@inline _riemann_sqrt(x) = sqrt(x)

@inline MHD_Rusanov_Flux(UL, UR, nx, ny, nz, ch_glm::FT, audit_result::Val) =
    MHD_Rusanov_Flux(UL, UR, nx, ny, nz, ch_glm, nothing, audit_result)
@inline MHD_HLLE_Flux(UL, UR, nx, ny, nz, ch_glm::FT, audit_result::Val) =
    MHD_HLLE_Flux(UL, UR, nx, ny, nz, ch_glm, nothing, audit_result)

@inline function _hydro_euler_flux(ρ, u, v, w, p, E, q, nx, ny, nz)
    return SVector{5, FT}(
        ρ * q,
        ρ * u * q + p * nx,
        ρ * v * q + p * ny,
        ρ * w * q + p * nz,
        (E + p) * q,
    )
end

@inline function _hydro_inv2(a::FT, b::FT)
    ab = a * b
    if isfinite(ab) && ab > floatmin(FT) * FT(1.0e6) && ab < floatmax(FT) * FT(1.0e-6)
        inv_ab = one(FT) / ab
        ia = b * inv_ab
        ib = a * inv_ab
        ia = fma(ia, fma(-a, ia, one(FT)), ia)
        ib = fma(ib, fma(-b, ib, one(FT)), ib)
        return ia, ib
    end
    return one(FT) / a, one(FT) / b
end

@inline function _hydro_inv3(a::FT, b::FT, c::FT)
    ab = a * b
    abc = ab * c
    if isfinite(abc) && abc > floatmin(FT) * FT(1.0e6) && abc < floatmax(FT) * FT(1.0e-6)
        inv_abc = one(FT) / abc
        inv_c = ab * inv_abc
        inv_ab = c * inv_abc
        ia = b * inv_ab
        ib = a * inv_ab
        ia = fma(ia, fma(-a, ia, one(FT)), ia)
        ib = fma(ib, fma(-b, ib, one(FT)), ib)
        inv_c = fma(inv_c, fma(-c, inv_c, one(FT)), inv_c)
        return ia, ib, inv_c
    end
    return one(FT) / a, one(FT) / b, one(FT) / c
end

@inline function _hydro_hllc_star_pair(N::FT, D::FT, S_edge::FT)
    M = S_edge * D - N
    if isfinite(D) && isfinite(M) && !iszero(D) && !iszero(M)
        dm = D * M
        if isfinite(dm) && abs(dm) > floatmin(FT) * FT(1.0e6) && abs(dm) < floatmax(FT) * FT(1.0e-6)
            inv_dm = one(FT) / dm
            inv_D = M * inv_dm
            inv_M = D * inv_dm
            return N * inv_D, D * inv_M
        end
    end
    S_star = N / D
    return S_star, one(FT) / (S_edge - S_star)
end

@inline function _hydro_hllc_rusanov_fallback(
    UL, UR, nx, ny, nz,
    ρL, uL, vL, wL, pL, EL, qL, cL,
    ρR, uR, vR, wR, pR, ER, qR, cR,
)
    flux_left = _hydro_euler_flux(ρL, uL, vL, wL, pL, EL, qL, nx, ny, nz)
    flux_right = _hydro_euler_flux(ρR, uR, vR, wR, pR, ER, qR, nx, ny, nz)
    max_signal_speed = max(abs(qL) + cL, abs(qR) + cR)
    return _hydro_hllc_rusanov_flux(UL, UR, flux_left, flux_right, max_signal_speed)
end

@inline function _hydro_hllc_from_prims(
    UL, UR, nx, ny, nz,
    ρL, inv_ρL, uL, vL, wL, pL, EL, sqρL,
    ρR, inv_ρR, uR, vR, wR, pR, ER, sqρR, inv_sqρ,
)
    cL = _riemann_sqrt(γ * pL * inv_ρL)
    qL = uL * nx + vL * ny + wL * nz
    cR = _riemann_sqrt(γ * pR * inv_ρR)
    qR = uR * nx + vR * ny + wR * nz

    # 2. Roe-average wave speeds
    u_roe = (sqρL * uL + sqρR * uR) * inv_sqρ
    v_roe = (sqρL * vL + sqρR * vR) * inv_sqρ
    w_roe = (sqρL * wL + sqρR * wR) * inv_sqρ
    q_roe = u_roe * nx + v_roe * ny + w_roe * nz

    HL = (EL + pL) * inv_ρL
    HR = (ER + pR) * inv_ρR
    H_roe = (sqρL * HL + sqρR * HR) * inv_sqρ

    v2_roe = u_roe^2 + v_roe^2 + w_roe^2
    c_roe = _riemann_sqrt(max(zero(FT), (γ - one(FT)) * (H_roe - FT(0.5) * v2_roe)))

    SL = min(qL - cL, q_roe - c_roe)
    SR = max(qR + cR, q_roe + c_roe)

    if SL >= 0 || (UL[1] == UR[1] && UL[2] == UR[2] && UL[3] == UR[3] && UL[4] == UR[4] && EL == ER)
        return _hydro_euler_flux(ρL, uL, vL, wL, pL, EL, qL, nx, ny, nz)
    elseif SR <= 0
        return _hydro_euler_flux(ρR, uR, vR, wR, pR, ER, qR, nx, ny, nz)
    end

    if ρL >= ρR
        inv_dscale = inv_ρL
        left_weight = one(FT)
        right_weight = ρR * inv_ρL
    else
        inv_dscale = inv_ρR
        left_weight = ρL * inv_ρR
        right_weight = one(FT)
    end
    left_wave_offset = SL - qL
    right_wave_offset = SR - qR
    contact_denominator = left_weight * left_wave_offset - right_weight * right_wave_offset
    star_numerator = (pR - pL) * inv_dscale +
        left_weight * qL * left_wave_offset - right_weight * qR * right_wave_offset
    if !isfinite(contact_denominator) || iszero(contact_denominator) || !isfinite(star_numerator)
        return _hydro_hllc_rusanov_fallback(
            UL, UR, nx, ny, nz,
            ρL, uL, vL, wL, pL, EL, qL, cL,
            ρR, uR, vR, wR, pR, ER, qR, cR,
        )
    end
    star_left = (star_numerator >= zero(FT) && contact_denominator > zero(FT)) ||
        (star_numerator <= zero(FT) && contact_denominator < zero(FT))
    if star_left
        if !isfinite(left_wave_offset) || iszero(left_wave_offset)
            return _hydro_hllc_rusanov_fallback(
                UL, UR, nx, ny, nz,
                ρL, uL, vL, wL, pL, EL, qL, cL,
                ρR, uR, vR, wR, pR, ER, qR, cR,
            )
        end
        S_star, inv_star_den = _hydro_hllc_star_pair(star_numerator, contact_denominator, SL)
        if !isfinite(S_star) || !isfinite(inv_star_den)
            return _hydro_hllc_rusanov_fallback(
                UL, UR, nx, ny, nz,
                ρL, uL, vL, wL, pL, EL, qL, cL,
                ρR, uR, vR, wR, pR, ER, qR, cR,
            )
        end
        factor = ρL * (left_wave_offset * inv_star_den)
        dS = S_star - qL
        Us1 = factor
        Us2 = factor * (uL + dS * nx)
        Us3 = factor * (vL + dS * ny)
        Us4 = factor * (wL + dS * nz)
        Us5 = factor * (EL * inv_ρL + dS * S_star) + (pL * dS) * inv_star_den
        flux_left = _hydro_euler_flux(ρL, uL, vL, wL, pL, EL, qL, nx, ny, nz)
        star_flux = flux_left + SL * SVector{5, FT}(
            Us1 - UL[1], Us2 - UL[2], Us3 - UL[3], Us4 - UL[4], Us5 - EL,
        )
    else
        if !isfinite(right_wave_offset) || iszero(right_wave_offset)
            return _hydro_hllc_rusanov_fallback(
                UL, UR, nx, ny, nz,
                ρL, uL, vL, wL, pL, EL, qL, cL,
                ρR, uR, vR, wR, pR, ER, qR, cR,
            )
        end
        S_star, inv_star_den = _hydro_hllc_star_pair(star_numerator, contact_denominator, SR)
        if !isfinite(S_star) || !isfinite(inv_star_den)
            return _hydro_hllc_rusanov_fallback(
                UL, UR, nx, ny, nz,
                ρL, uL, vL, wL, pL, EL, qL, cL,
                ρR, uR, vR, wR, pR, ER, qR, cR,
            )
        end
        factor = ρR * (right_wave_offset * inv_star_den)
        dS = S_star - qR
        Us1 = factor
        Us2 = factor * (uR + dS * nx)
        Us3 = factor * (vR + dS * ny)
        Us4 = factor * (wR + dS * nz)
        Us5 = factor * (ER * inv_ρR + dS * S_star) + (pR * dS) * inv_star_den
        flux_right = _hydro_euler_flux(ρR, uR, vR, wR, pR, ER, qR, nx, ny, nz)
        star_flux = flux_right + SR * SVector{5, FT}(
            Us1 - UR[1], Us2 - UR[2], Us3 - UR[3], Us4 - UR[4], Us5 - ER,
        )
    end
    return (isfinite(star_flux[1]) && isfinite(star_flux[2]) && isfinite(star_flux[3]) &&
            isfinite(star_flux[4]) && isfinite(star_flux[5])) ? star_flux :
        _hydro_hllc_rusanov_fallback(
            UL, UR, nx, ny, nz,
            ρL, uL, vL, wL, pL, EL, qL, cL,
            ρR, uR, vR, wR, pR, ER, qR, cR,
        )
end

@inline function HLLC_Flux(UL, UR, nx, ny, nz)
    # 0. Safety Check for uninitialized/vacuum/NaN states
    if !_hydro_flux_inputs_valid(UL, UR)
        return _hydro_invalid_flux(UL, UR)
    end

    # 1. Primitive Variables
    ρL = UL[1]
    ρR = UR[1]
    sqρL = _riemann_sqrt(ρL)
    sqρR = _riemann_sqrt(ρR)
    inv_ρL, inv_ρR, inv_sqρ = _hydro_inv3(ρL, ρR, sqρL + sqρR)

    uL = UL[2] * inv_ρL
    vL = UL[3] * inv_ρL
    wL = UL[4] * inv_ρL
    EL = UL[5]
    raw_pL = (γ - one(FT)) * (EL - FT(0.5) * ρL * (uL^2 + vL^2 + wL^2))

    uR = UR[2] * inv_ρR
    vR = UR[3] * inv_ρR
    wR = UR[4] * inv_ρR
    ER = UR[5]
    raw_pR = (γ - one(FT)) * (ER - FT(0.5) * ρR * (uR^2 + vR^2 + wR^2))
    if _hydro_raw_pressure_invalid(ρL, raw_pL, ρR, raw_pR)
        return _hydro_nan_flux()
    end

    return _hydro_hllc_from_prims(
        UL, UR, nx, ny, nz,
        ρL, inv_ρL, uL, vL, wL, raw_pL, EL, sqρL,
        ρR, inv_ρR, uR, vR, wR, raw_pR, ER, sqρR, inv_sqρ,
    )
end

@inline function _hydro_hllc_rusanov_flux(UL, UR, flux_left, flux_right, max_signal_speed)
    return FT(0.5) * flux_left + FT(0.5) * flux_right -
        (FT(0.5) * max_signal_speed) * SVector{5, FT}(
            UR[1] - UL[1], UR[2] - UL[2], UR[3] - UL[3], UR[4] - UL[4], UR[5] - UL[5],
        )
end

@inline function VL_Flux(UL, UR, nx, ny, nz)
    if !_hydro_flux_inputs_valid(UL, UR)
        return _hydro_invalid_flux(UL, UR)
    end
    ρL = UL[1]
    inv_ρL = one(FT) / ρL
    uL, vL, wL = UL[2]*inv_ρL, UL[3]*inv_ρL, UL[4]*inv_ρL
    raw_pL = (γ - one(FT)) * (UL[5] - FT(0.5) * ρL * (uL^2 + vL^2 + wL^2))
    ρR = UR[1]
    inv_ρR = one(FT) / ρR
    uR, vR, wR = UR[2]*inv_ρR, UR[3]*inv_ρR, UR[4]*inv_ρR
    raw_pR = (γ - one(FT)) * (UR[5] - FT(0.5) * ρR * (uR^2 + vR^2 + wR^2))
    if _hydro_raw_pressure_invalid(ρL, raw_pL, ρR, raw_pR)
        return _hydro_nan_flux()
    end

    pL = raw_pL
    cL = _riemann_sqrt(γ * pL * inv_ρL)
    qL = uL * nx + vL * ny + wL * nz 

    fp1, fp2, fp3, fp4, fp5 = zero(FT), zero(FT), zero(FT), zero(FT), zero(FT)
    if cL <= zero(FT)
        if qL >= zero(FT)
            fp1 = ρL * qL
            fp2 = ρL * uL * qL + pL * nx
            fp3 = ρL * vL * qL + pL * ny
            fp4 = ρL * wL * qL + pL * nz
            fp5 = (UL[5] + pL) * qL
        end
    else
        ML = qL / cL
        if ML >= one(FT)
            fp1 = ρL * qL
            fp2 = ρL * uL * qL + pL * nx
            fp3 = ρL * vL * qL + pL * ny
            fp4 = ρL * wL * qL + pL * nz
            fp5 = (UL[5] + pL) * qL
        elseif ML > -one(FT)
            f_mass = FT(0.25) * ρL * cL * (ML + one(FT))^2
            mom_fix = (-qL + FT(2.0) * cL) / γ
            fp1 = f_mass
            fp2 = f_mass * (uL + nx * mom_fix)
            fp3 = f_mass * (vL + ny * mom_fix)
            fp4 = f_mass * (wL + nz * mom_fix)
            h_term = ((γ - one(FT)) * qL + FT(2.0) * cL)^2 / (FT(2.0) * (γ^2 - one(FT)))
            fp5 = f_mass * (h_term + FT(0.5) * (uL^2 + vL^2 + wL^2 - qL^2))
        end
    end

    pR = raw_pR
    cR = _riemann_sqrt(γ * pR * inv_ρR)
    qR = uR * nx + vR * ny + wR * nz

    fm1, fm2, fm3, fm4, fm5 = zero(FT), zero(FT), zero(FT), zero(FT), zero(FT)
    if cR <= zero(FT)
        if qR <= zero(FT)
            fm1 = ρR * qR
            fm2 = ρR * uR * qR + pR * nx
            fm3 = ρR * vR * qR + pR * ny
            fm4 = ρR * wR * qR + pR * nz
            fm5 = (UR[5] + pR) * qR
        end
    else
        MR = qR / cR
        if MR <= -one(FT)
            fm1 = ρR * qR
            fm2 = ρR * uR * qR + pR * nx
            fm3 = ρR * vR * qR + pR * ny
            fm4 = ρR * wR * qR + pR * nz
            fm5 = (UR[5] + pR) * qR
        elseif MR < one(FT)
            f_mass = -FT(0.25) * ρR * cR * (MR - one(FT))^2
            mom_fix = (-qR - FT(2.0) * cR) / γ
            fm1 = f_mass
            fm2 = f_mass * (uR + nx * mom_fix)
            fm3 = f_mass * (vR + ny * mom_fix)
            fm4 = f_mass * (wR + nz * mom_fix)
            h_term = ((γ - one(FT)) * qR - FT(2.0) * cR)^2 / (FT(2.0) * (γ^2 - one(FT)))
            fm5 = f_mass * (h_term + FT(0.5) * (uR^2 + vR^2 + wR^2 - qR^2))
        end
    end

    return SVector{5, FT}(fp1 + fm1, fp2 + fm2, fp3 + fm3, fp4 + fm4, fp5 + fm5)
end

@inline function SW_Flux(UL, UR, nx, ny, nz)
    if !_hydro_flux_inputs_valid(UL, UR)
        return _hydro_invalid_flux(UL, UR)
    end
    tmp1 = FT(2.0) * (γ - one(FT))
    tmp3 = (FT(3.0) - γ) / (FT(2.0) * (γ - one(FT)))

    ρL = UL[1]
    inv_ρL = one(FT) / ρL
    uL, vL, wL = UL[2]*inv_ρL, UL[3]*inv_ρL, UL[4]*inv_ρL
    raw_pL = (γ - one(FT)) * (UL[5] - FT(0.5) * ρL * (uL^2 + vL^2 + wL^2))
    ρR = UR[1]
    inv_ρR = one(FT) / ρR
    uR, vR, wR = UR[2]*inv_ρR, UR[3]*inv_ρR, UR[4]*inv_ρR
    raw_pR = (γ - one(FT)) * (UR[5] - FT(0.5) * ρR * (uR^2 + vR^2 + wR^2))
    if _hydro_raw_pressure_invalid(ρL, raw_pL, ρR, raw_pR)
        return _hydro_nan_flux()
    end

    pL = raw_pL
    cL = _riemann_sqrt(γ * pL * inv_ρL)
    qL = uL * nx + vL * ny + wL * nz  # 法向速度
    
    E1P = FT(0.5) * (qL + abs(qL))
    E2P = FT(0.5) * (qL - cL + abs(qL - cL))
    E3P = FT(0.5) * (qL + cL + abs(qL + cL))
    tmp0_L = ρL / (FT(2.0) * γ)
    
    fp1 = tmp0_L * (tmp1 * E1P + E2P + E3P)
    fp2 = tmp0_L * (tmp1 * E1P * uL + E2P * (uL - cL * nx) + E3P * (uL + cL * nx))
    fp3 = tmp0_L * (tmp1 * E1P * vL + E2P * (vL - cL * ny) + E3P * (vL + cL * ny))
    fp4 = tmp0_L * (tmp1 * E1P * wL + E2P * (wL - cL * nz) + E3P * (wL + cL * nz))
    V2_L = uL^2 + vL^2 + wL^2
    fp5 = tmp0_L * (E1P * (γ - one(FT)) * V2_L + 
                    FT(0.5) * E2P * ((uL - cL * nx)^2 + (vL - cL * ny)^2 + (wL - cL * nz)^2) + 
                    FT(0.5) * E3P * ((uL + cL * nx)^2 + (vL + cL * ny)^2 + (wL + cL * nz)^2) + 
                    tmp3 * cL^2 * (E2P + E3P))

    pR = raw_pR
    cR = _riemann_sqrt(γ * pR * inv_ρR)
    qR = uR * nx + vR * ny + wR * nz
    
    E1M = FT(0.5) * (qR - abs(qR))
    E2M = FT(0.5) * (qR - cR - abs(qR - cR))
    E3M = FT(0.5) * (qR + cR - abs(qR + cR))
    tmp0_R = ρR / (FT(2.0) * γ)
    
    fm1 = tmp0_R * (tmp1 * E1M + E2M + E3M)
    fm2 = tmp0_R * (tmp1 * E1M * uR + E2M * (uR - cR * nx) + E3M * (uR + cR * nx))
    fm3 = tmp0_R * (tmp1 * E1M * vR + E2M * (vR - cR * ny) + E3M * (vR + cR * ny))
    fm4 = tmp0_R * (tmp1 * E1M * wR + E2M * (wR - cR * nz) + E3M * (wR + cR * nz))
    V2_R = uR^2 + vR^2 + wR^2
    fm5 = tmp0_R * (E1M * (γ - one(FT)) * V2_R + 
                    FT(0.5) * E2M * ((uR - cR * nx)^2 + (vR - cR * ny)^2 + (wR - cR * nz)^2) + 
                    FT(0.5) * E3M * ((uR + cR * nx)^2 + (vR + cR * ny)^2 + (wR + cR * nz)^2) + 
                    tmp3 * cR^2 * (E2M + E3M))
 
    return SVector{5, FT}(fp1 + fm1, fp2 + fm2, fp3 + fm3, fp4 + fm4, fp5 + fm5)
end

@inline function _hydro_roe_from_prims(
    UL, UR, nx, ny, nz,
    ρL, inv_ρL, uL, vL, wL, pL, EL_eff, sqρL,
    ρR, inv_ρR, uR, vR, wR, pR, ER_eff, sqρR, inv_sqρ,
)
    qL = uL * nx + vL * ny + wL * nz
    HL = (EL_eff + pL) * inv_ρL

    qR = uR * nx + vR * ny + wR * nz
    HR = (ER_eff + pR) * inv_ρR

    # 2. Roe averages
    ρ_roe = sqρL * sqρR

    u_roe = (sqρL * uL + sqρR * uR) * inv_sqρ
    v_roe = (sqρL * vL + sqρR * vR) * inv_sqρ
    w_roe = (sqρL * wL + sqρR * wR) * inv_sqρ
    H_roe = (sqρL * HL + sqρR * HR) * inv_sqρ
    q_roe = u_roe * nx + v_roe * ny + w_roe * nz
    v2_roe = u_roe^2 + v_roe^2 + w_roe^2
    c2_roe = (γ - one(FT)) * (H_roe - FT(0.5) * v2_roe)

    # 3. Left and right physical fluxes
    FL1 = ρL * qL
    FL2 = ρL * uL * qL + pL * nx
    FL3 = ρL * vL * qL + pL * ny
    FL4 = ρL * wL * qL + pL * nz
    FL5 = (EL_eff + pL) * qL

    FR1 = ρR * qR
    FR2 = ρR * uR * qR + pR * nx
    FR3 = ρR * vR * qR + pR * ny
    FR4 = ρR * wR * qR + pR * nz
    FR5 = (ER_eff + pR) * qR

    if !(isfinite(c2_roe) && c2_roe > eps(FT))
        cL = _riemann_sqrt(γ * pL * inv_ρL)
        cR = _riemann_sqrt(γ * pR * inv_ρR)
        FL = SVector{5, FT}(FL1, FL2, FL3, FL4, FL5)
        FR = SVector{5, FT}(FR1, FR2, FR3, FR4, FR5)
        UL_eff = SVector{5, FT}(UL[1], UL[2], UL[3], UL[4], EL_eff)
        UR_eff = SVector{5, FT}(UR[1], UR[2], UR[3], UR[4], ER_eff)
        return _hydro_hllc_rusanov_flux(UL_eff, UR_eff, FL, FR, max(abs(qL) + cL, abs(qR) + cR))
    end
    c_roe = _riemann_sqrt(c2_roe)

    # 4. Eigenvalues with Harten's entropy fix
    ε = FT(0.1) * c_roe

    λ1 = q_roe - c_roe  # left acoustic
    λ2 = q_roe           # entropy / shear
    λ5 = q_roe + c_roe  # right acoustic

    abs_λ1 = abs(λ1) < ε ? (λ1^2 + ε^2) / (FT(2.0) * ε) : abs(λ1)
    abs_λ2 = abs(λ2) < ε ? (λ2^2 + ε^2) / (FT(2.0) * ε) : abs(λ2)
    abs_λ5 = abs(λ5) < ε ? (λ5^2 + ε^2) / (FT(2.0) * ε) : abs(λ5)

    # 5. Wave strengths (Roe decomposition)
    dp = pR - pL
    dq = qR - qL
    du = uR - uL; dv = vR - vL; dw = wR - wL
    inv_c2 = one(FT) / c2_roe

    # α₁ = (Δp - ρ̃c̃ Δq) / (2c̃²)   — left acoustic
    # α₅ = (Δp + ρ̃c̃ Δq) / (2c̃²)   — right acoustic
    # α₂ = Δρ - Δp/c̃²              — entropy
    α1 = FT(0.5) * (dp - ρ_roe * c_roe * dq) * inv_c2
    α5 = FT(0.5) * (dp + ρ_roe * c_roe * dq) * inv_c2
    α2 = (UR[1] - UL[1]) - dp * inv_c2

    # Tangential velocity jump
    du_t_x = du - dq * nx
    du_t_y = dv - dq * ny
    du_t_z = dw - dq * nz

    # 6. Dissipation: |A|ΔU = Σ |λᵢ| αᵢ rᵢ
    # Wave 1 (left acoustic): r₁ = [1, u-cn_x, v-cn_y, w-cn_z, H-qc]
    d1 = abs_λ1 * α1
    diss1 = d1
    diss2 = d1 * (u_roe - c_roe * nx)
    diss3 = d1 * (v_roe - c_roe * ny)
    diss4 = d1 * (w_roe - c_roe * nz)
    diss5 = d1 * (H_roe - q_roe * c_roe)

    # Wave 2 (entropy): r₂ = [1, u, v, w, v²/2]
    d2 = abs_λ2 * α2
    diss1 += d2
    diss2 += d2 * u_roe
    diss3 += d2 * v_roe
    diss4 += d2 * w_roe
    diss5 += d2 * FT(0.5) * v2_roe

    # Waves 3,4 (shear): r₃₄ = [0, Δu_t, ū·Δu_t]
    d34 = abs_λ2 * ρ_roe
    diss2 += d34 * du_t_x
    diss3 += d34 * du_t_y
    diss4 += d34 * du_t_z
    diss5 += d34 * (u_roe * du_t_x + v_roe * du_t_y + w_roe * du_t_z)

    # Wave 5 (right acoustic): r₅ = [1, u+cn_x, v+cn_y, w+cn_z, H+qc]
    d5 = abs_λ5 * α5
    diss1 += d5
    diss2 += d5 * (u_roe + c_roe * nx)
    diss3 += d5 * (v_roe + c_roe * ny)
    diss4 += d5 * (w_roe + c_roe * nz)
    diss5 += d5 * (H_roe + q_roe * c_roe)

    # 7. Roe flux = 0.5(FL + FR) - 0.5|A|ΔU
    return SVector{5, FT}(
        FT(0.5) * (FL1 + FR1) - FT(0.5) * diss1,
        FT(0.5) * (FL2 + FR2) - FT(0.5) * diss2,
        FT(0.5) * (FL3 + FR3) - FT(0.5) * diss3,
        FT(0.5) * (FL4 + FR4) - FT(0.5) * diss4,
        FT(0.5) * (FL5 + FR5) - FT(0.5) * diss5
    )
end

@inline function Roe_Flux(UL, UR, nx, ny, nz)
    # 0. Safety check
    if !_hydro_flux_inputs_valid(UL, UR)
        return _hydro_invalid_flux(UL, UR)
    end

    # 1. Primitive variables
    ρL = UL[1]; ρR = UR[1]
    sqρL = _riemann_sqrt(ρL); sqρR = _riemann_sqrt(ρR)
    inv_ρL, inv_ρR, inv_sqρ = _hydro_inv3(ρL, ρR, sqρL + sqρR)
    uL = UL[2] * inv_ρL; vL = UL[3] * inv_ρL; wL = UL[4] * inv_ρL
    EL = UL[5]
    E_kinL = FT(0.5) * ρL * (uL^2 + vL^2 + wL^2)
    raw_pL = (γ - one(FT)) * (EL - E_kinL)

    uR = UR[2] * inv_ρR; vR = UR[3] * inv_ρR; wR = UR[4] * inv_ρR
    ER = UR[5]
    E_kinR = FT(0.5) * ρR * (uR^2 + vR^2 + wR^2)
    raw_pR = (γ - one(FT)) * (ER - E_kinR)
    if _hydro_raw_pressure_invalid(ρL, raw_pL, ρR, raw_pR)
        return _hydro_nan_flux()
    end

    return _hydro_roe_from_prims(
        UL, UR, nx, ny, nz,
        ρL, inv_ρL, uL, vL, wL, raw_pL, EL, sqρL,
        ρR, inv_ρR, uR, vR, wR, raw_pR, ER, sqρR, inv_sqρ,
    )
end

@inline function _hydro_kep_from_prims(
    ρL, inv_ρL, uL, vL, wL, pL,
    ρR, inv_ρR, uR, vR, wR, pR,
    nx, ny, nz,
)
    ρ_avg = FT(0.5) * (ρL + ρR)
    u_avg = FT(0.5) * (uL + uR)
    v_avg = FT(0.5) * (vL + vR)
    w_avg = FT(0.5) * (wL + wR)
    p_avg = FT(0.5) * (pL + pR)

    inv_gm1 = one(FT) / (γ - one(FT))
    eL = (pL * inv_ρL) * inv_gm1
    eR = (pR * inv_ρR) * inv_gm1
    e_avg = FT(0.5) * (eL + eR)

    q_avg = u_avg * nx + v_avg * ny + w_avg * nz

    fp1 = ρ_avg * q_avg
    fp2 = fp1 * u_avg + p_avg * nx
    fp3 = fp1 * v_avg + p_avg * ny
    fp4 = fp1 * w_avg + p_avg * nz
    fp5 = fp1 * (FT(0.5) * (uL * uR + vL * vR + wL * wR) + e_avg) + p_avg * q_avg
    return SVector{5, FT}(fp1, fp2, fp3, fp4, fp5)
end

@inline function KEP_Flux(UL, UR, nx, ny, nz)
    # Kinetic Energy Preserving (KEP) Central Flux for DNS (e.g., Pirozzoli 2010 style)
    # 0. Safety check
    if !_hydro_flux_inputs_valid(UL, UR)
        return _hydro_invalid_flux(UL, UR)
    end

    # 1. Primitive variables
    ρL = UL[1]
    ρR = UR[1]
    inv_ρL, inv_ρR = _hydro_inv2(ρL, ρR)
    uL = UL[2] * inv_ρL; vL = UL[3] * inv_ρL; wL = UL[4] * inv_ρL
    raw_pL = (γ - one(FT)) * (UL[5] - FT(0.5) * ρL * (uL^2 + vL^2 + wL^2))

    uR = UR[2] * inv_ρR; vR = UR[3] * inv_ρR; wR = UR[4] * inv_ρR
    raw_pR = (γ - one(FT)) * (UR[5] - FT(0.5) * ρR * (uR^2 + vR^2 + wR^2))
    if _hydro_raw_pressure_invalid(ρL, raw_pL, ρR, raw_pR)
        return _hydro_nan_flux()
    end

    return _hydro_kep_from_prims(
        ρL, inv_ρL, uL, vL, wL, raw_pL,
        ρR, inv_ρR, uR, vR, wR, raw_pR,
        nx, ny, nz,
    )
end

@inline function _hydro_blend_kep_impl(UL, UR, nx, ny, nz, lin_ϕ::FT, ::Val{UPW}) where {UPW}
    if lin_ϕ <= zero(FT)
        return KEP_Flux(UL, UR, nx, ny, nz)
    end
    if !_hydro_flux_inputs_valid(UL, UR)
        return _hydro_invalid_flux(UL, UR)
    end
    ρL = UL[1]; ρR = UR[1]
    sqρL = _riemann_sqrt(ρL); sqρR = _riemann_sqrt(ρR)
    inv_ρL, inv_ρR, inv_sqρ = _hydro_inv3(ρL, ρR, sqρL + sqρR)
    uL = UL[2] * inv_ρL; vL = UL[3] * inv_ρL; wL = UL[4] * inv_ρL; EL = UL[5]
    raw_pL = (γ - one(FT)) * (EL - FT(0.5) * ρL * (uL^2 + vL^2 + wL^2))
    uR = UR[2] * inv_ρR; vR = UR[3] * inv_ρR; wR = UR[4] * inv_ρR; ER = UR[5]
    raw_pR = (γ - one(FT)) * (ER - FT(0.5) * ρR * (uR^2 + vR^2 + wR^2))
    if _hydro_raw_pressure_invalid(ρL, raw_pL, ρR, raw_pR)
        return _hydro_nan_flux()
    end
    f_upw = if UPW === :HLLC
        _hydro_hllc_from_prims(
            UL, UR, nx, ny, nz,
            ρL, inv_ρL, uL, vL, wL, raw_pL, EL, sqρL,
            ρR, inv_ρR, uR, vR, wR, raw_pR, ER, sqρR, inv_sqρ,
        )
    else
        _hydro_roe_from_prims(
            UL, UR, nx, ny, nz,
            ρL, inv_ρL, uL, vL, wL, raw_pL, EL, sqρL,
            ρR, inv_ρR, uR, vR, wR, raw_pR, ER, sqρR, inv_sqρ,
        )
    end
    if lin_ϕ >= one(FT)
        return f_upw
    end
    f_kep = _hydro_kep_from_prims(
        ρL, inv_ρL, uL, vL, wL, raw_pL,
        ρR, inv_ρR, uR, vR, wR, raw_pR,
        nx, ny, nz,
    )
    a = one(FT) - lin_ϕ
    b = lin_ϕ
    return SVector{5, FT}((
        a * f_kep[1] + b * f_upw[1],
        a * f_kep[2] + b * f_upw[2],
        a * f_kep[3] + b * f_upw[3],
        a * f_kep[4] + b * f_upw[4],
        a * f_kep[5] + b * f_upw[5],
    ))
end

@inline _hydro_blend_hllc_kep(UL, UR, nx, ny, nz, lin_ϕ::FT) =
    _hydro_blend_kep_impl(UL, UR, nx, ny, nz, lin_ϕ, Val(:HLLC))

@inline _hydro_blend_roe_kep(UL, UR, nx, ny, nz, lin_ϕ::FT) =
    _hydro_blend_kep_impl(UL, UR, nx, ny, nz, lin_ϕ, Val(:ROE))


# ═══════════════════════════════════════════════════════════════════════
# riemann_solvers.jl — MHD flux functions with GLM divergence cleaning
# ═══════════════════════════════════════════════════════════════════════
# Conservative variables: U = (ρ, ρu, ρv, ρw, ρE, Bx, By, Bz, ψ)
# GLM-MHD (Dedner et al. 2002): adds ψ to normal B-flux, ch²·Bn to ψ-flux
#
# All fluxes return SVector{9, FT}
# ═══════════════════════════════════════════════════════════════════════

# ─── Helper: MHD physical flux in normal direction ───
# Given primitives and conservative state, compute F·n
@inline function _mhd_flux_normal(ρ, u, v, w, p, Bx, By, Bz, ψ, E_total, nx, ny, nz, ch::FT)
    # Normal velocity and normal B-field
    qn = u*nx + v*ny + w*nz
    Bn = Bx*nx + By*ny + Bz*nz

    # Total pressure: p_total = p + B²/(2*mu0)
    B2 = Bx*Bx + By*By + Bz*Bz
    pt = p + FT(0.5) * B2 * INV_MU0_SI

    # MHD flux (+ GLM corrections)
    f1 = ρ * qn                                           # mass
    f2 = ρ*u*qn + pt*nx - Bx*Bn*INV_MU0_SI                # x-momentum
    f3 = ρ*v*qn + pt*ny - By*Bn*INV_MU0_SI                # y-momentum
    f4 = ρ*w*qn + pt*nz - Bz*Bn*INV_MU0_SI                # z-momentum
    f5 = isothermal_mhd ? zero(FT) :
         (E_total + pt)*qn -
         Bn*(u*Bx + v*By + w*Bz)*INV_MU0_SI              # energy/carrier
    f6 = Bx*qn - u*Bn + ψ*nx                              # Bx (+ GLM: ψ·nx)
    f7 = By*qn - v*Bn + ψ*ny                              # By (+ GLM: ψ·ny)
    f8 = Bz*qn - w*Bn + ψ*nz                              # Bz (+ GLM: ψ·nz)
    f9 = ch*ch*Bn                                          # ψ (GLM: ch²·Bn)

    return SVector{9, FT}(f1, f2, f3, f4, f5, f6, f7, f8, f9)
end

# ═══════════════════════════════════════════════════════════════════════
# MHD Rusanov (Lax-Friedrichs) Flux
# ═══════════════════════════════════════════════════════════════════════
# Simple, robust, highly diffusive. Good for debugging.
@inline function MHD_Rusanov_Flux(
    UL, UR, nx, ny, nz, ch_glm::FT, backgroundB0=nothing,
    audit_result::Val{AUDIT}=Val(false),
    prescribed_pressures=nothing,
) where {AUDIT}
    # Safety check
    if !_mhd_flux_inputs_valid(UL, UR)
        total = _mhd_invalid_flux(UL, UR)
        if AUDIT
            metadata = mhd_flux_metadata(FT, MHD_FLUX_SOLVER_RUSANOV)
            return mhd_flux_result(total, mhd_zero_em_flux(FT), metadata)
        end
        return total
    end

    ch = ch_glm

    # Left state primitives
    ρL = UL[1]; inv_ρL = one(FT) / ρL
    uL = UL[2]*inv_ρL; vL = UL[3]*inv_ρL; wL = UL[4]*inv_ρL
    BxL = UL[6]; ByL = UL[7]; BzL = UL[8]; ψL = UL[9]
    B2L = BxL*BxL + ByL*ByL + BzL*BzL
    raw_pL = (prescribed_pressures !== nothing && !isothermal_mhd) ? prescribed_pressures[1] :
        (isothermal_mhd ? ρL * Rg * isothermal_temperature :
        (backgroundB0 === nothing ?
            (γ - one(FT)) * (
                UL[5] - FT(0.5)*ρL*(uL*uL+vL*vL+wL*wL) -
                FT(0.5)*B2L*INV_MU0_SI) :
            mhd_raw_thermo_components_split(
                ρL, UL[2], UL[3], UL[4], UL[5],
                BxL, ByL, BzL,
                backgroundB0[1], backgroundB0[2], backgroundB0[3], γ,
            )[5]))
    qnL = uL*nx + vL*ny + wL*nz

    # Right state primitives
    ρR = UR[1]; inv_ρR = one(FT) / ρR
    uR = UR[2]*inv_ρR; vR = UR[3]*inv_ρR; wR = UR[4]*inv_ρR
    BxR = UR[6]; ByR = UR[7]; BzR = UR[8]; ψR = UR[9]
    B2R = BxR*BxR + ByR*ByR + BzR*BzR
    raw_pR = (prescribed_pressures !== nothing && !isothermal_mhd) ? prescribed_pressures[2] :
        (isothermal_mhd ? ρR * Rg * isothermal_temperature :
        (backgroundB0 === nothing ?
            (γ - one(FT)) * (
                UR[5] - FT(0.5)*ρR*(uR*uR+vR*vR+wR*wR) -
                FT(0.5)*B2R*INV_MU0_SI) :
            mhd_raw_thermo_components_split(
                ρR, UR[2], UR[3], UR[4], UR[5],
                BxR, ByR, BzR,
                backgroundB0[1], backgroundB0[2], backgroundB0[3], γ,
            )[5]))
    qnR = uR*nx + vR*ny + wR*nz

    if positivity_is_invalid(ρL, raw_pL) || positivity_is_invalid(ρR, raw_pR)
        total = _mhd_nan_flux()
        if AUDIT
            metadata = mhd_flux_metadata(FT, MHD_FLUX_SOLVER_RUSANOV)
            return mhd_flux_result(total, mhd_zero_em_flux(FT), metadata)
        end
        return total
    end
    pL = raw_pL
    pR = raw_pR

    # Fast magnetosonic speeds (same angle-dependent expression as
    # Athena++::FastMagnetosonicSpeed; the face normal is shared by L/R).
    cfL = sqrt(mhd_fast_magnetosonic_speed_squared(
        ρL, pL, BxL, ByL, BzL, nx, ny, nz, γ,
    ))
    cfR = sqrt(mhd_fast_magnetosonic_speed_squared(
        ρR, pR, BxR, ByR, BzR, nx, ny, nz, γ,
    ))

    # Maximum wave speed (including GLM speed ch)
    λ_max = max(abs(qnL) + cfL, abs(qnR) + cfR, ch)

    # Physical fluxes
    FL = _mhd_flux_normal(ρL, uL, vL, wL, pL, BxL, ByL, BzL, ψL, UL[5], nx, ny, nz, ch)
    FR = _mhd_flux_normal(ρR, uR, vR, wR, pR, BxR, ByR, BzR, ψR, UR[5], nx, ny, nz, ch)

    # The isothermal closure has no evolved energy equation. U[5] is only a
    # CT compatibility carrier and is rebuilt after each finalized stage.
    state_jump = isothermal_mhd ?
        SVector{9,FT}(
            UR[1] - UL[1], UR[2] - UL[2], UR[3] - UL[3],
            UR[4] - UL[4], zero(FT), UR[6] - UL[6],
            UR[7] - UL[7], UR[8] - UL[8], UR[9] - UL[9],
        ) : UR - UL

    total = SVector{9, FT}(
        FT(0.5)*(FL[1]+FR[1]) - FT(0.5)*λ_max*state_jump[1],
        FT(0.5)*(FL[2]+FR[2]) - FT(0.5)*λ_max*state_jump[2],
        FT(0.5)*(FL[3]+FR[3]) - FT(0.5)*λ_max*state_jump[3],
        FT(0.5)*(FL[4]+FR[4]) - FT(0.5)*λ_max*state_jump[4],
        FT(0.5)*(FL[5]+FR[5]) - FT(0.5)*λ_max*state_jump[5],
        FT(0.5)*(FL[6]+FR[6]) - FT(0.5)*λ_max*state_jump[6],
        FT(0.5)*(FL[7]+FR[7]) - FT(0.5)*λ_max*state_jump[7],
        FT(0.5)*(FL[8]+FR[8]) - FT(0.5)*λ_max*state_jump[8],
        FT(0.5)*(FL[9]+FR[9]) - FT(0.5)*λ_max*state_jump[9]
    )
    if AUDIT
        emL = mhd_physical_em_flux(
            uL, vL, wL, BxL, ByL, BzL, nx, ny, nz, INV_MU0_SI,
        )
        emR = mhd_physical_em_flux(
            uR, vR, wR, BxR, ByR, BzR, nx, ny, nz, INV_MU0_SI,
        )
        magnetic_jump = FT(0.5)*INV_MU0_SI*(B2R - B2L)
        induction_diss = -FT(0.5)*λ_max*SVector{3,FT}(
            state_jump[6], state_jump[7], state_jump[8],
        )
        em = mhd_combine_em_flux(
            FT(0.5), emL, FT(0.5), emR;
            energy_diss=-FT(0.5)*λ_max*magnetic_jump,
            induction_diss=induction_diss,
        )
        metadata = mhd_flux_metadata(
            FT, MHD_FLUX_SOLVER_RUSANOV;
            wave_left=-λ_max, wave_right=λ_max,
        )
        return mhd_flux_result(total, em, metadata)
    end
    return total
end

# Robust two-wave fallback for MHD.  CT supplies a single face-normal B to
# both inputs before this function is called, so HLLE cannot introduce a jump
# in the normal magnetic field.
@inline function _mhd_state_is_physical(
    U, backgroundB0=nothing, prescribed_pressure=nothing,
)
    rho = U[1]
    if !(isfinite(rho) && rho > zero(FT))
        return false
    end
    inv_rho = one(FT) / rho
    kinetic = FT(0.5) * (
        U[2]*U[2] + U[3]*U[3] + U[4]*U[4]
    ) * inv_rho
    pressure = if prescribed_pressure !== nothing
        prescribed_pressure
    elseif backgroundB0 === nothing
        magnetic = FT(0.5) * INV_MU0_SI * (
            U[6]*U[6] + U[7]*U[7] + U[8]*U[8]
        )
        mhd_thermodynamic_pressure(
            rho, U[5] - kinetic - magnetic, γ,
        )
    else
        mhd_raw_thermo_components_split(
            rho, U[2], U[3], U[4], U[5],
            U[6], U[7], U[8], backgroundB0[1], backgroundB0[2], backgroundB0[3], γ,
        )[5]
    end
    return !positivity_is_invalid(rho, pressure) && all(isfinite, U)
end

@inline function MHD_HLLE_Flux(
    UL, UR, nx, ny, nz, ch_glm::FT, backgroundB0=nothing,
    audit_result::Val{AUDIT}=Val(false), prescribed_pressures=nothing,
) where {AUDIT}
    prescribed_pL = prescribed_pressures === nothing ? nothing :
        prescribed_pressures[1]
    prescribed_pR = prescribed_pressures === nothing ? nothing :
        prescribed_pressures[2]
    if !(_mhd_state_is_physical(UL, backgroundB0, prescribed_pL) &&
         _mhd_state_is_physical(UR, backgroundB0, prescribed_pR))
        total = _mhd_nan_flux()
        if AUDIT
            metadata = mhd_flux_metadata(FT, MHD_FLUX_SOLVER_HLLE)
            return mhd_flux_result(total, mhd_zero_em_flux(FT), metadata)
        end
        return total
    end

    rhoL = UL[1]; inv_rhoL = one(FT) / rhoL
    uL = UL[2]*inv_rhoL; vL = UL[3]*inv_rhoL; wL = UL[4]*inv_rhoL
    BxL = UL[6]; ByL = UL[7]; BzL = UL[8]; psiL = UL[9]
    B2L = BxL*BxL + ByL*ByL + BzL*BzL
    pL = prescribed_pL !== nothing ? prescribed_pL :
        (isothermal_mhd ? rhoL * Rg * isothermal_temperature :
        (backgroundB0 === nothing ?
         (γ-one(FT)) * (
            UL[5] - FT(0.5)*rhoL*(uL*uL+vL*vL+wL*wL) -
            FT(0.5)*B2L*INV_MU0_SI
         ) :
         mhd_raw_thermo_components_split(
            rhoL, UL[2], UL[3], UL[4], UL[5],
            BxL, ByL, BzL, backgroundB0[1], backgroundB0[2], backgroundB0[3], γ,
         )[5]))
    qnL = uL*nx + vL*ny + wL*nz

    rhoR = UR[1]; inv_rhoR = one(FT) / rhoR
    uR = UR[2]*inv_rhoR; vR = UR[3]*inv_rhoR; wR = UR[4]*inv_rhoR
    BxR = UR[6]; ByR = UR[7]; BzR = UR[8]; psiR = UR[9]
    B2R = BxR*BxR + ByR*ByR + BzR*BzR
    pR = prescribed_pR !== nothing ? prescribed_pR :
        (isothermal_mhd ? rhoR * Rg * isothermal_temperature :
        (backgroundB0 === nothing ?
         (γ-one(FT)) * (
            UR[5] - FT(0.5)*rhoR*(uR*uR+vR*vR+wR*wR) -
            FT(0.5)*B2R*INV_MU0_SI
         ) :
         mhd_raw_thermo_components_split(
            rhoR, UR[2], UR[3], UR[4], UR[5],
            BxR, ByR, BzR, backgroundB0[1], backgroundB0[2], backgroundB0[3], γ,
         )[5]))
    qnR = uR*nx + vR*ny + wR*nz

    cfL = sqrt(mhd_fast_magnetosonic_speed_squared(
        rhoL, pL, BxL, ByL, BzL, nx, ny, nz, γ,
    ))
    cfR = sqrt(mhd_fast_magnetosonic_speed_squared(
        rhoR, pR, BxR, ByR, BzR, nx, ny, nz, γ,
    ))
    ch = ch_glm
    SL = min(qnL-cfL, qnR-cfR, -ch)
    SR = max(qnL+cfL, qnR+cfR, ch)
    FL = _mhd_flux_normal(
        rhoL, uL, vL, wL, pL, BxL, ByL, BzL, psiL, UL[5],
        nx, ny, nz, ch,
    )
    FR = _mhd_flux_normal(
        rhoR, uR, vR, wR, pR, BxR, ByR, BzR, psiR, UR[5],
        nx, ny, nz, ch,
    )
    if SL >= zero(FT)
        if AUDIT
            em = mhd_physical_em_flux(
                uL, vL, wL, BxL, ByL, BzL, nx, ny, nz, INV_MU0_SI,
            )
            metadata = mhd_flux_metadata(
                FT, MHD_FLUX_SOLVER_HLLE;
                branch=MHD_FLUX_BRANCH_LEFT, wave_left=SL, wave_right=SR,
            )
            return mhd_flux_result(FL, em, metadata)
        end
        return FL
    elseif SR <= zero(FT)
        if AUDIT
            em = mhd_physical_em_flux(
                uR, vR, wR, BxR, ByR, BzR, nx, ny, nz, INV_MU0_SI,
            )
            metadata = mhd_flux_metadata(
                FT, MHD_FLUX_SOLVER_HLLE;
                branch=MHD_FLUX_BRANCH_RIGHT, wave_left=SL, wave_right=SR,
            )
            return mhd_flux_result(FR, em, metadata)
        end
        return FR
    end
    inv_span = one(FT) / (SR - SL)
    state_jump = isothermal_mhd ?
        SVector{9,FT}(
            UR[1] - UL[1], UR[2] - UL[2], UR[3] - UL[3],
            UR[4] - UL[4], zero(FT), UR[6] - UL[6],
            UR[7] - UL[7], UR[8] - UL[8], UR[9] - UL[9],
        ) : UR - UL
    total = SVector{9,FT}(ntuple(Val(9)) do n
        (SR*FL[n] - SL*FR[n] + SL*SR*state_jump[n]) * inv_span
    end)
    if AUDIT
        emL = mhd_physical_em_flux(
            uL, vL, wL, BxL, ByL, BzL, nx, ny, nz, INV_MU0_SI,
        )
        emR = mhd_physical_em_flux(
            uR, vR, wR, BxR, ByR, BzR, nx, ny, nz, INV_MU0_SI,
        )
        jump_scale = SL*SR*inv_span
        magnetic_jump = FT(0.5)*INV_MU0_SI*(B2R - B2L)
        em = mhd_combine_em_flux(
            SR*inv_span, emL, -SL*inv_span, emR;
            energy_diss=jump_scale*magnetic_jump,
            induction_diss=jump_scale*SVector{3,FT}(
                state_jump[6], state_jump[7], state_jump[8],
            ),
        )
        metadata = mhd_flux_metadata(
            FT, MHD_FLUX_SOLVER_HLLE;
            branch=MHD_FLUX_BRANCH_MIDDLE, wave_left=SL, wave_right=SR,
        )
        return mhd_flux_result(total, em, metadata)
    end
    return total
end

# ═══════════════════════════════════════════════════════════════════════
# HLLD Flux — Miyoshi & Kusano (2005)
# ═══════════════════════════════════════════════════════════════════════
# 5-wave approximate Riemann solver for ideal MHD.
# Captures fast magnetosonic, Alfvén, and contact discontinuities.
# Extended with GLM for the ψ-equation.
@inline _mhd_nan_flux() =
    SVector{9,FT}(ntuple(_ -> FT(NaN), Val(9)))

@inline function HLLD_Flux(
    UL, UR, nx, ny, nz, ch_glm::FT, fallback_meta=nothing,
    backgroundB0=nothing, audit_result::Val{AUDIT}=Val(false),
    prescribed_pressures=nothing,
) where {AUDIT}
    @static if isothermal_mhd
        return MHD_Rusanov_Flux(
            UL, UR, nx, ny, nz, ch_glm, backgroundB0, audit_result,
        )
    end
    # Safety check
    if !(all(isfinite, UL) && all(isfinite, UR) &&
         UL[1] > zero(FT) && UR[1] > zero(FT) &&
         UL[1] >= density_floor && UR[1] >= density_floor)
        total = _mhd_nan_flux()
        if AUDIT
            metadata = mhd_flux_metadata(FT, MHD_FLUX_SOLVER_HLLD)
            return mhd_flux_result(total, mhd_zero_em_flux(FT), metadata)
        end
        return total
    end

    ch = ch_glm

    # ── Left state ──
    ρL = UL[1]; inv_ρL = one(FT) / ρL
    uL = UL[2]*inv_ρL; vL = UL[3]*inv_ρL; wL = UL[4]*inv_ρL
    BxL = UL[6]; ByL = UL[7]; BzL = UL[8]; ψL = UL[9]
    B2L = BxL*BxL + ByL*ByL + BzL*BzL
    raw_pL = if prescribed_pressures !== nothing
        prescribed_pressures[1]
    elseif backgroundB0 === nothing
        (γ-one(FT)) *
        (UL[5] - FT(0.5)*ρL*(uL*uL+vL*vL+wL*wL) -
         FT(0.5)*B2L*INV_MU0_SI)
    else
        # Split-field adiabatic: subtract the frozen background magnetic energy
        # analytically so the pressure is not an O(|B0|^2) difference.
        mhd_raw_thermo_components_split(
            ρL, UL[2], UL[3], UL[4], UL[5],
            BxL, ByL, BzL, backgroundB0[1], backgroundB0[2], backgroundB0[3], γ,
        )[5]
    end
    if positivity_is_invalid(ρL, raw_pL)
        total = _mhd_nan_flux()
        if AUDIT
            metadata = mhd_flux_metadata(FT, MHD_FLUX_SOLVER_HLLD)
            return mhd_flux_result(total, mhd_zero_em_flux(FT), metadata)
        end
        return total
    end
    pL = raw_pL
    ptL = pL + FT(0.5)*B2L*INV_MU0_SI  # total pressure
    qnL = uL*nx + vL*ny + wL*nz
    BnL = BxL*nx + ByL*ny + BzL*nz

    # ── Right state ──
    ρR = UR[1]; inv_ρR = one(FT) / ρR
    uR = UR[2]*inv_ρR; vR = UR[3]*inv_ρR; wR = UR[4]*inv_ρR
    BxR = UR[6]; ByR = UR[7]; BzR = UR[8]; ψR = UR[9]
    B2R = BxR*BxR + ByR*ByR + BzR*BzR
    raw_pR = if prescribed_pressures !== nothing
        prescribed_pressures[2]
    elseif backgroundB0 === nothing
        (γ-one(FT)) *
        (UR[5] - FT(0.5)*ρR*(uR*uR+vR*vR+wR*wR) -
         FT(0.5)*B2R*INV_MU0_SI)
    else
        mhd_raw_thermo_components_split(
            ρR, UR[2], UR[3], UR[4], UR[5],
            BxR, ByR, BzR, backgroundB0[1], backgroundB0[2], backgroundB0[3], γ,
        )[5]
    end
    if positivity_is_invalid(ρR, raw_pR)
        total = _mhd_nan_flux()
        if AUDIT
            metadata = mhd_flux_metadata(FT, MHD_FLUX_SOLVER_HLLD)
            return mhd_flux_result(total, mhd_zero_em_flux(FT), metadata)
        end
        return total
    end
    pR = raw_pR
    EL = UL[5]
    ER = UR[5]
    UL_fb = UL
    UR_fb = UR
    fb_pressures = prescribed_pressures
    ptR = pR + FT(0.5)*B2R*INV_MU0_SI
    qnR = uR*nx + vR*ny + wR*nz
    BnR = BxR*nx + ByR*ny + BzR*nz

    # ── Fast magnetosonic speeds ──
    cfL = sqrt(mhd_fast_magnetosonic_speed_squared(
        ρL, pL, BxL, ByL, BzL, nx, ny, nz, γ,
    ))
    cfR = sqrt(mhd_fast_magnetosonic_speed_squared(
        ρR, pR, BxR, ByR, BzR, nx, ny, nz, γ,
    ))

    # ── Wave speed estimates (Davis estimate) ──
    SL = min(qnL - cfL, qnR - cfR)
    SR = max(qnL + cfL, qnR + cfR)

    # ── HLL contact speed ──
    denom_SM = ρR*(SR-qnR) - ρL*(SL-qnL)
    SM = denom_SM > zero(FT) ?
        (ρR*qnR*(SR-qnR) - ρL*qnL*(SL-qnL) + ptL - ptR) / denom_SM :
        FT(NaN)

    # ── Total pressure in star region (Athena: average of left and right) ──
    ptS_L = ptL + ρL*(SL-qnL)*(SM-qnL)
    ptS_R = ptR + ρR*(SR-qnR)*(SM-qnR)
    ptS = FT(0.5)*(ptS_L + ptS_R)

    # ── HLL average Bn (single Bn* for consistent formulations) ──
    # In ideal MHD, Bn is continuous across all waves (∇·B=0 constraint).
    # Use arithmetic mean; when |Bn*| is small, Alfvén sub-states collapse to SM.
    Bn_hll = FT(0.5)*(BnL + BnR)

    # ── Left star state (* region, between SL and S*L) ──
    # Miyoshi & Kusano (2005), eq. (12)-(18).
    denom_SL_SM = SL - SM
    inv_SL_SM = denom_SL_SM < zero(FT) ? one(FT) / denom_SL_SM : FT(NaN)
    raw_ρsL = ρL * (SL - qnL) * inv_SL_SM
    invalid_star_L = !(isfinite(raw_ρsL) && raw_ρsL > zero(FT))
    ρsL = invalid_star_L ? one(FT) : raw_ρsL
    inv_ρsL = one(FT) / ρsL

    # Star B-field tangential components (Miyoshi eq. 14):
    #   B*_t = B_t * (ρL*(SL-qnL)² - Bn*²) / (ρL*(SL-qnL)*(SL-SM) - Bn*²)
    # and B*_n = Bn* (= Bn_hll, single-valued)
    Bn2_over_mu0 = Bn_hll*Bn_hll*INV_MU0_SI
    denom_B_L = ρL*(SL-qnL)*(SL-SM) - Bn2_over_mu0
    # Fast/Alfven degeneracy: keep the input tangential state when the
    # star denominator is small relative to total pressure (Athena HLLD).
    # A dimensional absolute cutoff changes the solver under rho,p,B scaling.
    star_denom_tolerance = FT(1.0e-4)*abs(ptS)
    factor_B_L = abs(denom_B_L) > star_denom_tolerance ?
        (ρL*(SL-qnL)*(SL-qnL) - Bn2_over_mu0) /
        denom_B_L : one(FT)
    BxL_t = BxL - BnL*nx
    ByL_t = ByL - BnL*ny
    BzL_t = BzL - BnL*nz
    BxsL_t = BxL_t * factor_B_L
    BysL_t = ByL_t * factor_B_L
    BzsL_t = BzL_t * factor_B_L
    BxsL = BxsL_t + Bn_hll*nx
    BysL = BysL_t + Bn_hll*ny
    BzsL = BzsL_t + Bn_hll*nz

    # Star velocity (Miyoshi eq. 12-13):
    #   v*_n = SM  (contact discontinuity moves at SM)
    #   v*_t = v_t - Bn*·(B*_t - B_t) / (ρL·(SL-qnL))
    # The normal component must be set explicitly to SM.
    denom_v_L = ρL * (SL - qnL)
    coeff_v_L = denom_v_L < zero(FT) ? Bn_hll*INV_MU0_SI / denom_v_L : zero(FT)
    usL = SM*nx + (uL - qnL*nx) - coeff_v_L*(BxsL_t - BxL_t)
    vsL = SM*ny + (vL - qnL*ny) - coeff_v_L*(BysL_t - ByL_t)
    wsL = SM*nz + (wL - qnL*nz) - coeff_v_L*(BzsL_t - BzL_t)

    vBsL = usL*BxsL + vsL*BysL + wsL*BzsL
    # Star total energy (Miyoshi eq. 17):
    EsL = ((SL-qnL)*EL - ptL*qnL + ptS*SM +
           Bn_hll*INV_MU0_SI*(uL*BxL+vL*ByL+wL*BzL - vBsL)) * inv_SL_SM

    # ── Right star state (* region, between S*R and SR) ──
    denom_SR_SM = SR - SM
    inv_SR_SM = denom_SR_SM > zero(FT) ? one(FT) / denom_SR_SM : FT(NaN)
    raw_ρsR = ρR * (SR - qnR) * inv_SR_SM
    invalid_star_R = !(isfinite(raw_ρsR) && raw_ρsR > zero(FT))
    ρsR = invalid_star_R ? one(FT) : raw_ρsR
    inv_ρsR = one(FT) / ρsR

    denom_B_R = ρR*(SR-qnR)*(SR-SM) - Bn2_over_mu0
    factor_B_R = abs(denom_B_R) > star_denom_tolerance ?
        (ρR*(SR-qnR)*(SR-qnR) - Bn2_over_mu0) /
        denom_B_R : one(FT)
    BxR_t = BxR - BnR*nx
    ByR_t = ByR - BnR*ny
    BzR_t = BzR - BnR*nz
    BxsR_t = BxR_t * factor_B_R
    BysR_t = ByR_t * factor_B_R
    BzsR_t = BzR_t * factor_B_R
    BxsR = BxsR_t + Bn_hll*nx
    BysR = BysR_t + Bn_hll*ny
    BzsR = BzsR_t + Bn_hll*nz

    denom_v_R = ρR * (SR - qnR)
    coeff_v_R = denom_v_R > zero(FT) ? Bn_hll*INV_MU0_SI / denom_v_R : zero(FT)
    usR = SM*nx + (uR - qnR*nx) - coeff_v_R*(BxsR_t - BxR_t)
    vsR = SM*ny + (vR - qnR*ny) - coeff_v_R*(BysR_t - ByR_t)
    wsR = SM*nz + (wR - qnR*nz) - coeff_v_R*(BzsR_t - BzR_t)

    vBsR = usR*BxsR + vsR*BysR + wsR*BzsR
    EsR = ((SR-qnR)*ER - ptR*qnR + ptS*SM +
           Bn_hll*INV_MU0_SI*(uR*BxR+vR*ByR+wR*BzR - vBsR)) * inv_SR_SM

    # ── Alfvén sub-states (** region, between S*L and S*R) ──
    # Following Athena++ (Miyoshi & Kusano 2005, eqns 51-63).
    # The ** state has SHARED tangential v and B on both sides.
    sqrt_ρsL = sqrt(ρsL); sqrt_ρsR = sqrt(ρsR)
    abs_Bn = abs(Bn_hll) * INV_SQRT_MU0_SI
    # A small star denominator means fast/Alfven waves can coincide, NOT
    # that Bn vanishes. Retain Alfven transport even in that case; only
    # Bn=0 naturally collapses both inner speeds to the contact speed.
    # Alfvén wave speeds (M&K eqn 51): S*L = SM - |Bn*|/√ρsL, S*R = SM + |Bn*|/√ρsR
    SstL = SM - abs_Bn/sqrt_ρsL
    SstR = SM + abs_Bn/sqrt_ρsR

    sign_Bn = Bn_hll >= zero(FT) ? one(FT) : -one(FT)
    inv_sqrt_sum = one(FT) / (sqrt_ρsL + sqrt_ρsR)

    # Tangential v* and B* (normal components subtracted)
    # v*_t = v* - SM·n̂,  B*_t = B* - Bn*·n̂
    usL_t = usL - SM*nx; vsL_t = vsL - SM*ny; wsL_t = wsL - SM*nz
    usR_t = usR - SM*nx; vsR_t = vsR - SM*ny; wsR_t = wsR - SM*nz
    BxsL_t = BxsL - Bn_hll*nx; BysL_t = BysL - Bn_hll*ny; BzsL_t = BzsL - Bn_hll*nz
    BxsR_t = BxsR - Bn_hll*nx; BysR_t = BysR - Bn_hll*ny; BzsR_t = BzsR - Bn_hll*nz

    # ** state tangential velocity (M&K eqn 59-60, SHARED left and right):
    #   v**_t = (sqrt(ρsL)*v*L_t + sqrt(ρsR)*v*R_t + sign(Bn)*(B*R_t - B*L_t)) / (sqrt(ρsL)+sqrt(ρsR))
    uss_t = inv_sqrt_sum * (sqrt_ρsL*usL_t + sqrt_ρsR*usR_t +
        sign_Bn*INV_SQRT_MU0_SI*(BxsR_t - BxsL_t))
    vss_t = inv_sqrt_sum * (sqrt_ρsL*vsL_t + sqrt_ρsR*vsR_t +
        sign_Bn*INV_SQRT_MU0_SI*(BysR_t - BysL_t))
    wss_t = inv_sqrt_sum * (sqrt_ρsL*wsL_t + sqrt_ρsR*wsR_t +
        sign_Bn*INV_SQRT_MU0_SI*(BzsR_t - BzsL_t))

    # ** state tangential B (M&K eqn 61-62, SHARED left and right):
    #   B**_t = (sqrt(ρsL)*B*R_t + sqrt(ρsR)*B*L_t + sign(Bn)*sqrt(ρsL)*sqrt(ρsR)*(v*R_t - v*L_t)) / (sqrt(ρsL)+sqrt(ρsR))
    Bxss_t = inv_sqrt_sum * (sqrt_ρsL*BxsR_t + sqrt_ρsR*BxsL_t +
        sign_Bn*sqrt_ρsL*sqrt_ρsR*SQRT_MU0_SI*(usR_t - usL_t))
    Byss_t = inv_sqrt_sum * (sqrt_ρsL*BysR_t + sqrt_ρsR*BysL_t +
        sign_Bn*sqrt_ρsL*sqrt_ρsR*SQRT_MU0_SI*(vsR_t - vsL_t))
    Bzss_t = inv_sqrt_sum * (sqrt_ρsL*BzsR_t + sqrt_ρsR*BzsL_t +
        sign_Bn*sqrt_ρsL*sqrt_ρsR*SQRT_MU0_SI*(wsR_t - wsL_t))

    # Full ** state (add back normal components: v**_n = SM, B**_n = Bn*)
    # SHARED between left and right
    ussL = SM*nx + uss_t; vssL = SM*ny + vss_t; wssL = SM*nz + wss_t
    ussR = ussL; vssR = vssL; wssR = wssL
    BxssL = Bn_hll*nx + Bxss_t; ByssL = Bn_hll*ny + Byss_t; BzssL = Bn_hll*nz + Bzss_t
    BxssR = BxssL; ByssR = ByssL; BzssR = BzssL

    # ** state energy (M&K eqn 63):
    #   vB_common = SM*Bn* + v**_t · B**_t
    #   E**L = E*L - sqrt(ρsL)*sign(Bn)*(v*L·B*L - vB_common)
    #   E**R = E*R + sqrt(ρsR)*sign(Bn)*(v*R·B*R - vB_common)
    vBss = SM*Bn_hll + uss_t*Bxss_t + vss_t*Byss_t + wss_t*Bzss_t
    EssL = EsL - sqrt_ρsL*sign_Bn*INV_SQRT_MU0_SI*(vBsL - vBss)
    EssR = EsR + sqrt_ρsR*sign_Bn*INV_SQRT_MU0_SI*(vBsR - vBss)

    # ── GLM: ψ star state (Dedner) ──
    # GLM ψ: NOT propagated through HLLD star states (set to 0 in Us).
    # The ψ flux is handled separately at the end via GLM upwind, to prevent
    # ch²·Bn blow-up in low-density cells where ch→∞. This decouples the
    # GLM cleaning from the HLLD star state machinery.
    ψs = zero(FT)

    # ── Safety fallback: invalid HLLD star state reverts to HLLE ──
    # Checks: finite energies, non-negative star internal energies (within O(eps)
    # cancellation tolerance), wave ordering, finite star velocities/B-fields,
    # bounded factor_B, and star energies not wildly larger than input (×100).
    e_int_sL = EsL - FT(0.5)*ρsL*(usL*usL + vsL*vsL + wsL*wsL) -
               FT(0.5)*(BxsL*BxsL + BysL*BysL + BzsL*BzsL)*INV_MU0_SI
    e_int_sR = EsR - FT(0.5)*ρsR*(usR*usR + vsR*vsR + wsR*wsR) -
               FT(0.5)*(BxsR*BxsR + BysR*BysR + BzsR*BzsR)*INV_MU0_SI
    e_int_ssL = EssL - FT(0.5)*ρsL*(ussL*ussL + vssL*vssL + wssL*wssL) -
                FT(0.5)*(BxssL*BxssL + ByssL*ByssL + BzssL*BzssL)*INV_MU0_SI
    e_int_ssR = EssR - FT(0.5)*ρsR*(ussR*ussR + vssR*vssR + wssR*wssR) -
                FT(0.5)*(BxssR*BxssR + ByssR*ByssR + BzssR*BzssR)*INV_MU0_SI
    E_scale_star = max(
        abs(EL), abs(ER),
        isfinite(EsL) ? abs(EsL) : zero(FT),
        isfinite(EsR) ? abs(EsR) : zero(FT),
    )
    star_eint_tol = FT(128) * eps(FT) * E_scale_star
    E_ref = max(abs(EL), abs(ER)) * FT(100.0)
    tol_S = FT(16) * eps(FT) * max(abs(SL), abs(SR), abs(SM), one(FT))
    if invalid_star_L || invalid_star_R ||
       !(EsL > zero(FT)) || !(EsR > zero(FT)) || !(EssL > zero(FT)) || !(EssR > zero(FT)) ||
       !(e_int_sL >= -star_eint_tol) || !(e_int_sR >= -star_eint_tol) ||
       !(e_int_ssL >= -star_eint_tol) || !(e_int_ssR >= -star_eint_tol) ||
       isnan(EsL) || isnan(EsR) || isnan(EssL) || isnan(EssR) ||
       !(SM > SL) || !(SR > SM) || !(SstL >= SL - tol_S) || !(SstL <= SM + tol_S) ||
       !(SstR >= SM - tol_S) || !(SstR <= SR + tol_S) ||
       isnan(usL) || isnan(usR) || isnan(ussL) || isnan(ussR) ||
       isnan(BxsL) || isnan(BxsR) || isnan(BxssL) || isnan(BxssR) ||
       abs(factor_B_L) > FT(1.0e6) || abs(factor_B_R) > FT(1.0e6) ||
       EsL > E_ref || EsR > E_ref || EssL > E_ref || EssR > E_ref
        if fallback_meta !== nothing
            ct_record_fallback!(fallback_meta, CT_POS_HLLD_TO_HLLE_COUNT)
        end
        if AUDIT
            fallback = MHD_HLLE_Flux(
                UL_fb, UR_fb, nx, ny, nz, ch_glm, backgroundB0, Val(true),
                fb_pressures,
            )
            metadata = mhd_flux_metadata(
                FT, MHD_FLUX_SOLVER_HLLD;
                fallback=MHD_FLUX_FALLBACK_HLLE,
                fallback_reason=MHD_FLUX_FALLBACK_REASON_INVALID_STAR,
                wave_left=SL, wave_left_alfven=SstL, wave_contact=SM,
                wave_right_alfven=SstR, wave_right=SR,
            )
            return MHDFluxResult(
                fallback.total, fallback.hydro, fallback.em, metadata,
            )
        end
        return MHD_HLLE_Flux(
            UL_fb, UR_fb, nx, ny, nz, ch_glm, backgroundB0, Val(false),
            fb_pressures,
        )
    end
    SstL = clamp(SstL, SL, SM)
    SstR = clamp(SstR, SM, SR)

    # ── Select flux based on 7-region wave pattern ──
    # Wave structure: SL — [L*] — S*L — [L**] — SM — [R**] — S*R — [R*] — SR
    # When Bn*≈0, S*L→SM and S*R→SM, so ** regions vanish and we get 3-wave HLLC.
    if SL >= zero(FT)
        # Region L (supersonic left)
        F = _mhd_flux_normal(ρL, uL, vL, wL, pL, BxL, ByL, BzL, ψL, EL, nx, ny, nz, ch)
        selected_branch = MHD_FLUX_BRANCH_LEFT
        selected_velocity = SVector{3,FT}(uL, vL, wL)
        selected_magnetic = SVector{3,FT}(BxL, ByL, BzL)
    elseif SstL >= zero(FT)
        # Region L* (left star, between SL and S*L)
        FL = _mhd_flux_normal(ρL, uL, vL, wL, pL, BxL, ByL, BzL, ψL, EL, nx, ny, nz, ch)
        Us = SVector{9, FT}(ρsL, ρsL*usL, ρsL*vsL, ρsL*wsL, EsL, BxsL, BysL, BzsL, ψs)
        F = SVector{9, FT}(
            FL[1] + SL*(Us[1] - UL_fb[1]), FL[2] + SL*(Us[2] - UL_fb[2]),
            FL[3] + SL*(Us[3] - UL_fb[3]), FL[4] + SL*(Us[4] - UL_fb[4]),
            FL[5] + SL*(Us[5] - UL_fb[5]), FL[6] + SL*(Us[6] - UL_fb[6]),
            FL[7] + SL*(Us[7] - UL_fb[7]), FL[8] + SL*(Us[8] - UL_fb[8]),
            FL[9] + SL*(Us[9] - UL_fb[9]))
        selected_branch = MHD_FLUX_BRANCH_LEFT_STAR
        selected_velocity = SVector{3,FT}(usL, vsL, wsL)
        selected_magnetic = SVector{3,FT}(BxsL, BysL, BzsL)
    elseif SM >= zero(FT)
        # Region L** (left Alfvén sub-state, between S*L and SM)
        # When Bn*≈0: SstL≈SM, this branch is skipped naturally
        FL = _mhd_flux_normal(ρL, uL, vL, wL, pL, BxL, ByL, BzL, ψL, EL, nx, ny, nz, ch)
        Us_star = SVector{9, FT}(ρsL, ρsL*usL, ρsL*vsL, ρsL*wsL, EsL, BxsL, BysL, BzsL, ψs)
        Us_dbl = SVector{9, FT}(ρsL, ρsL*ussL, ρsL*vssL, ρsL*wssL, EssL, BxssL, ByssL, BzssL, ψs)
        F = SVector{9, FT}(
            FL[1] + SL*(Us_star[1]-UL_fb[1]) + SstL*(Us_dbl[1]-Us_star[1]),
            FL[2] + SL*(Us_star[2]-UL_fb[2]) + SstL*(Us_dbl[2]-Us_star[2]),
            FL[3] + SL*(Us_star[3]-UL_fb[3]) + SstL*(Us_dbl[3]-Us_star[3]),
            FL[4] + SL*(Us_star[4]-UL_fb[4]) + SstL*(Us_dbl[4]-Us_star[4]),
            FL[5] + SL*(Us_star[5]-UL_fb[5]) + SstL*(Us_dbl[5]-Us_star[5]),
            FL[6] + SL*(Us_star[6]-UL_fb[6]) + SstL*(Us_dbl[6]-Us_star[6]),
            FL[7] + SL*(Us_star[7]-UL_fb[7]) + SstL*(Us_dbl[7]-Us_star[7]),
            FL[8] + SL*(Us_star[8]-UL_fb[8]) + SstL*(Us_dbl[8]-Us_star[8]),
            FL[9] + SL*(Us_star[9]-UL_fb[9]) + SstL*(Us_dbl[9]-Us_star[9]))
        selected_branch = MHD_FLUX_BRANCH_LEFT_DBLSTAR
        selected_velocity = SVector{3,FT}(ussL, vssL, wssL)
        selected_magnetic = SVector{3,FT}(BxssL, ByssL, BzssL)
    elseif SstR >= zero(FT)
        # Region R** (right Alfvén sub-state, between SM and S*R)
        FR = _mhd_flux_normal(ρR, uR, vR, wR, pR, BxR, ByR, BzR, ψR, ER, nx, ny, nz, ch)
        Us_star = SVector{9, FT}(ρsR, ρsR*usR, ρsR*vsR, ρsR*wsR, EsR, BxsR, BysR, BzsR, ψs)
        Us_dbl = SVector{9, FT}(ρsR, ρsR*ussR, ρsR*vssR, ρsR*wssR, EssR, BxssR, ByssR, BzssR, ψs)
        F = SVector{9, FT}(
            FR[1] + SR*(Us_star[1]-UR_fb[1]) + SstR*(Us_dbl[1]-Us_star[1]),
            FR[2] + SR*(Us_star[2]-UR_fb[2]) + SstR*(Us_dbl[2]-Us_star[2]),
            FR[3] + SR*(Us_star[3]-UR_fb[3]) + SstR*(Us_dbl[3]-Us_star[3]),
            FR[4] + SR*(Us_star[4]-UR_fb[4]) + SstR*(Us_dbl[4]-Us_star[4]),
            FR[5] + SR*(Us_star[5]-UR_fb[5]) + SstR*(Us_dbl[5]-Us_star[5]),
            FR[6] + SR*(Us_star[6]-UR_fb[6]) + SstR*(Us_dbl[6]-Us_star[6]),
            FR[7] + SR*(Us_star[7]-UR_fb[7]) + SstR*(Us_dbl[7]-Us_star[7]),
            FR[8] + SR*(Us_star[8]-UR_fb[8]) + SstR*(Us_dbl[8]-Us_star[8]),
            FR[9] + SR*(Us_star[9]-UR_fb[9]) + SstR*(Us_dbl[9]-Us_star[9]))
        selected_branch = MHD_FLUX_BRANCH_RIGHT_DBLSTAR
        selected_velocity = SVector{3,FT}(ussR, vssR, wssR)
        selected_magnetic = SVector{3,FT}(BxssR, ByssR, BzssR)
    elseif SR > zero(FT)
        # Region R* (right star, between S*R and SR)
        FR = _mhd_flux_normal(ρR, uR, vR, wR, pR, BxR, ByR, BzR, ψR, ER, nx, ny, nz, ch)
        Us = SVector{9, FT}(ρsR, ρsR*usR, ρsR*vsR, ρsR*wsR, EsR, BxsR, BysR, BzsR, ψs)
        F = SVector{9, FT}(
            FR[1] + SR*(Us[1]-UR_fb[1]), FR[2] + SR*(Us[2]-UR_fb[2]),
            FR[3] + SR*(Us[3]-UR_fb[3]), FR[4] + SR*(Us[4]-UR_fb[4]),
            FR[5] + SR*(Us[5]-UR_fb[5]), FR[6] + SR*(Us[6]-UR_fb[6]),
            FR[7] + SR*(Us[7]-UR_fb[7]), FR[8] + SR*(Us[8]-UR_fb[8]),
            FR[9] + SR*(Us[9]-UR_fb[9]))
        selected_branch = MHD_FLUX_BRANCH_RIGHT_STAR
        selected_velocity = SVector{3,FT}(usR, vsR, wsR)
        selected_magnetic = SVector{3,FT}(BxsR, BysR, BzsR)
    else
        # Region R (supersonic right)
        F = _mhd_flux_normal(ρR, uR, vR, wR, pR, BxR, ByR, BzR, ψR, ER, nx, ny, nz, ch)
        selected_branch = MHD_FLUX_BRANCH_RIGHT
        selected_velocity = SVector{3,FT}(uR, vR, wR)
        selected_magnetic = SVector{3,FT}(BxR, ByR, BzR)
    end

    # ── GLM ψ/Bn flux: decoupled from HLLD star states ──
    # Override the ψ flux (f9) and the ψ·n̂ part of B fluxes (f6,f7,f8) with
    # upwind GLM values. This prevents ch²·Bn blow-up in low-density cells.
    # GLM upwind: ψ* = 0.5(ψL+ψR) - 0.5·ch·(BnR-BnL)
    #             Bn* = 0.5(BnL+BnR) - 0.5·(ψR-ψL)/ch
    # ψ flux: F_ψ = ch²·Bn*
    # B flux ψ contribution: ψ*·n̂ (replaces whatever ψ the star state used)
    ψ_up = FT(0.5)*(ψL + ψR) - FT(0.5)*ch*(BnR - BnL)
    Bn_up = FT(0.5)*(BnL + BnR) - FT(0.5)*(ψR - ψL)/(ch + FT(1.0e-20))
    F_psi = ch*ch*Bn_up
    normal_correction = ψ_up - (F[6]*nx + F[7]*ny + F[8]*nz)
    F = SVector{9, FT}(
        F[1], F[2], F[3], F[4], F[5],
        F[6] + normal_correction*nx, F[7] + normal_correction*ny,
        F[8] + normal_correction*nz, F_psi,
    )

    # ── Final flux sanity check: non-finite or dimensionally extreme values → revert to HLLE ──
    S_ref = max(abs(SL), abs(SR), abs(qnL), abs(qnR), ch, one(FT))
    vL_mag = sqrt(uL*uL + vL*vL + wL*wL)
    vR_mag = sqrt(uR*uR + vR*vR + wR*wR)
    BL_mag = sqrt(B2L)
    BR_mag = sqrt(B2R)
    ψ_max = max(abs(ψL), abs(ψR))
    bound_mass = FT(1.0e4) * S_ref * max(ρL, ρR) + FT(1.0e-10)
    bound_mom  = FT(1.0e4) * (S_ref * max(ρL * vL_mag, ρR * vR_mag) + max(ptL, ptR)) + FT(1.0e-10)
    bound_eng  = FT(1.0e4) * S_ref * max(abs(EL) + ptL, abs(ER) + ptR) + FT(1.0e-10)
    bound_ind  = FT(1.0e4) * (S_ref * max(BL_mag, BR_mag) + ψ_max) + FT(1.0e-10)
    bound_glm  = FT(1.0e4) * (ch * ch * max(BL_mag, BR_mag) + ch * ψ_max) + FT(1.0e-10)
    flux_valid = all(isfinite, F) &&
        abs(F[1]) <= bound_mass &&
        max(abs(F[2]), abs(F[3]), abs(F[4])) <= bound_mom &&
        abs(F[5]) <= bound_eng &&
        max(abs(F[6]), abs(F[7]), abs(F[8])) <= bound_ind &&
        abs(F[9]) <= bound_glm
    if !flux_valid
        if fallback_meta !== nothing
            ct_record_fallback!(fallback_meta, CT_POS_HLLD_TO_HLLE_COUNT)
        end
        if AUDIT
            fallback = MHD_HLLE_Flux(
                UL_fb, UR_fb, nx, ny, nz, ch_glm, backgroundB0, Val(true),
                fb_pressures,
            )
            metadata = mhd_flux_metadata(
                FT, MHD_FLUX_SOLVER_HLLD;
                fallback=MHD_FLUX_FALLBACK_HLLE,
                fallback_reason=MHD_FLUX_FALLBACK_REASON_EXTREME_FLUX,
                wave_left=SL, wave_left_alfven=SstL, wave_contact=SM,
                wave_right_alfven=SstR, wave_right=SR,
            )
            return MHDFluxResult(
                fallback.total, fallback.hydro, fallback.em, metadata,
            )
        end
        return MHD_HLLE_Flux(
            UL_fb, UR_fb, nx, ny, nz, ch_glm, backgroundB0, Val(false),
            fb_pressures,
        )
    end

    if AUDIT
        emL = mhd_physical_em_flux(
            uL, vL, wL, BxL, ByL, BzL, nx, ny, nz, INV_MU0_SI,
        )
        emR = mhd_physical_em_flux(
            uR, vR, wR, BxR, ByR, BzR, nx, ny, nz, INV_MU0_SI,
        )
        em_selected = mhd_physical_em_flux(
            selected_velocity[1], selected_velocity[2], selected_velocity[3],
            selected_magnetic[1], selected_magnetic[2], selected_magnetic[3],
            nx, ny, nz, INV_MU0_SI,
        )
        em = mhd_split_selected_em_flux(em_selected, emL, emR)
        metadata = mhd_flux_metadata(
            FT, MHD_FLUX_SOLVER_HLLD;
            branch=selected_branch,
            wave_left=SL, wave_left_alfven=SstL, wave_contact=SM,
            wave_right_alfven=SstR, wave_right=SR,
        )
        return mhd_flux_result(F, em, metadata)
    end
    return F
end

# ═══════════════════════════════════════════════════════════════════════
# MHD KEP (Kinetic Energy Preserving) Central Flux
# ═══════════════════════════════════════════════════════════════════════
# Zero numerical dissipation. For DNS/turbulence with explicit filtering.
@inline function MHD_KEP_Flux(
    UL, UR, nx, ny, nz, ch_glm::FT,
    audit_result::Val{AUDIT}=Val(false),
    backgroundB0=nothing,
    prescribed_pressures=nothing,
) where {AUDIT}
    @static if isothermal_mhd
        return MHD_Rusanov_Flux(
            UL, UR, nx, ny, nz, ch_glm, backgroundB0, audit_result,
        )
    end
    if !(all(isfinite, UL) && all(isfinite, UR) &&
         UL[1] > zero(FT) && UR[1] > zero(FT) &&
         UL[1] >= density_floor && UR[1] >= density_floor)
        total = _mhd_nan_flux()
        if AUDIT
            metadata = mhd_flux_metadata(FT, MHD_FLUX_SOLVER_KEP)
            return mhd_flux_result(total, mhd_zero_em_flux(FT), metadata)
        end
        return total
    end

    ch = ch_glm

    # Left primitives
    ρL = UL[1]; inv_ρL = one(FT) / ρL
    uL = UL[2]*inv_ρL; vL = UL[3]*inv_ρL; wL = UL[4]*inv_ρL
    BxL = UL[6]; ByL = UL[7]; BzL = UL[8]; ψL = UL[9]
    B2L = BxL*BxL + ByL*ByL + BzL*BzL
    raw_pL = if prescribed_pressures !== nothing
        prescribed_pressures[1]
    elseif backgroundB0 === nothing
        (γ-one(FT))*(
            UL[5] - FT(0.5)*ρL*(uL*uL+vL*vL+wL*wL) -
            FT(0.5)*B2L*INV_MU0_SI)
    else
        mhd_raw_thermo_components_split(
            ρL, UL[2], UL[3], UL[4], UL[5],
            BxL, ByL, BzL, backgroundB0[1], backgroundB0[2], backgroundB0[3], γ,
        )[5]
    end
    if positivity_is_invalid(ρL, raw_pL)
        total = _mhd_nan_flux()
        if AUDIT
            metadata = mhd_flux_metadata(FT, MHD_FLUX_SOLVER_KEP)
            return mhd_flux_result(total, mhd_zero_em_flux(FT), metadata)
        end
        return total
    end
    pL = raw_pL

    # Right primitives
    ρR = UR[1]; inv_ρR = one(FT) / ρR
    uR = UR[2]*inv_ρR; vR = UR[3]*inv_ρR; wR = UR[4]*inv_ρR
    BxR = UR[6]; ByR = UR[7]; BzR = UR[8]; ψR = UR[9]
    B2R = BxR*BxR + ByR*ByR + BzR*BzR
    raw_pR = if prescribed_pressures !== nothing
        prescribed_pressures[2]
    elseif backgroundB0 === nothing
        (γ-one(FT))*(
            UR[5] - FT(0.5)*ρR*(uR*uR+vR*vR+wR*wR) -
            FT(0.5)*B2R*INV_MU0_SI)
    else
        mhd_raw_thermo_components_split(
            ρR, UR[2], UR[3], UR[4], UR[5],
            BxR, ByR, BzR, backgroundB0[1], backgroundB0[2], backgroundB0[3], γ,
        )[5]
    end
    if positivity_is_invalid(ρR, raw_pR)
        total = _mhd_nan_flux()
        if AUDIT
            metadata = mhd_flux_metadata(FT, MHD_FLUX_SOLVER_KEP)
            return mhd_flux_result(total, mhd_zero_em_flux(FT), metadata)
        end
        return total
    end
    pR = raw_pR

    # Arithmetic averages
    ρ_avg = FT(0.5)*(ρL + ρR)
    u_avg = FT(0.5)*(uL + uR); v_avg = FT(0.5)*(vL + vR); w_avg = FT(0.5)*(wL + wR)
    p_avg = FT(0.5)*(pL + pR)
    Bx_avg = FT(0.5)*(BxL + BxR); By_avg = FT(0.5)*(ByL + ByR); Bz_avg = FT(0.5)*(BzL + BzR)
    ψ_avg = FT(0.5)*(ψL + ψR)

    # Specific internal energy e = p/(ρ*(γ-1)) (= Cv*T), arithmetic average.
    # KEP-consistent internal energy; EC upgrade (log mean) out of scope for MHD.
    eL = pL / (ρL * (γ - one(FT)))
    eR = pR / (ρR * (γ - one(FT)))
    e_avg = FT(0.5)*(eL + eR)

    q_avg = u_avg*nx + v_avg*ny + w_avg*nz
    Bn_avg = Bx_avg*nx + By_avg*ny + Bz_avg*nz
    B2_avg = Bx_avg*Bx_avg + By_avg*By_avg + Bz_avg*Bz_avg
    pt_avg = p_avg + FT(0.5)*B2_avg*INV_MU0_SI
    vB_avg = u_avg*Bx_avg + v_avg*By_avg + w_avg*Bz_avg

    f1 = ρ_avg * q_avg
    f2 = f1 * u_avg + pt_avg * nx - Bx_avg * Bn_avg*INV_MU0_SI
    f3 = f1 * v_avg + pt_avg * ny - By_avg * Bn_avg*INV_MU0_SI
    f4 = f1 * w_avg + pt_avg * nz - Bz_avg * Bn_avg*INV_MU0_SI
    # Kinetic/internal specific energy travels with the mass flux. Magnetic
    # energy is a density (J/m^3), so it travels with normal velocity q_avg.
    # Multiplying that term by f1 would introduce an extra factor of rho_avg.
    # Reduces to (E+pt)q - Bn·vB for UL=UR.
    f5 = f1 * (FT(0.5)*(uL*uR + vL*vR + wL*wR) + e_avg) +
         FT(0.5)*B2_avg*INV_MU0_SI*q_avg +
         pt_avg * q_avg - Bn_avg * vB_avg*INV_MU0_SI
    f6 = Bx_avg*q_avg - u_avg*Bn_avg + ψ_avg*nx
    f7 = By_avg*q_avg - v_avg*Bn_avg + ψ_avg*ny
    f8 = Bz_avg*q_avg - w_avg*Bn_avg + ψ_avg*nz
    f9 = ch*ch*Bn_avg

    total = SVector{9, FT}(f1, f2, f3, f4, f5, f6, f7, f8, f9)
    if AUDIT
        half_B2 = FT(0.5)*B2_avg
        momentum = SVector{3,FT}(
            (half_B2*nx - Bx_avg*Bn_avg)*INV_MU0_SI,
            (half_B2*ny - By_avg*Bn_avg)*INV_MU0_SI,
            (half_B2*nz - Bz_avg*Bn_avg)*INV_MU0_SI,
        )
        induction = SVector{3,FT}(
            Bx_avg*q_avg - u_avg*Bn_avg,
            By_avg*q_avg - v_avg*Bn_avg,
            Bz_avg*q_avg - w_avg*Bn_avg,
        )
        energy = (
            B2_avg*q_avg - Bn_avg*vB_avg
        )*INV_MU0_SI
        z3 = SVector{3,FT}(zero(FT), zero(FT), zero(FT))
        em = MHDElectromagneticFlux{FT}(
            momentum, z3, energy, zero(FT), induction, z3,
        )
        metadata = mhd_flux_metadata(FT, MHD_FLUX_SOLVER_KEP)
        return mhd_flux_result(total, em, metadata)
    end
    return total
end
