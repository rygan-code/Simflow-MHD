# GPU device-safe, zero-allocation special-relativistic 5-wave HLLD Riemann solver
# following Mignone, Ugliano & Bodo (2009), MNRAS 393, 1141-1156, with smooth
# Bn -> 0 (2-state HLLC quadratic) and B -> 0 (SRHD HLLC) reductions and safe
# fallback to _rmhd_hll_face_nothrow when a bracket/root/star state is inadmissible.

# Pure scalar SVector{8,T} equality avoiding throwing Base.==(::AbstractArray, ::AbstractArray)
# under Julia 1.10 / AMDGPU v0.9.3 GPUCompiler IR validation.
@inline function _hlld_sv8_equal(a::SVector{8,T}, b::SVector{8,T}) where {T}
    @inbounds return (
        a[1] == b[1] && a[2] == b[2] && a[3] == b[3] && a[4] == b[4] &&
        a[5] == b[5] && a[6] == b[6] && a[7] == b[7] && a[8] == b[8]
    )
end

@inline function _hlld_total_pressure(state::SVector{8,T}) where {T}
    v2 = state[2] * state[2] + state[3] * state[3] + state[4] * state[4]
    b2 = state[6] * state[6] + state[7] * state[7] + state[8] * state[8]
    vb = state[2] * state[6] + state[3] * state[7] + state[4] * state[8]
    return state[5] + T(0.5) * (b2 * (one(T) - v2) + vb * vb)
end

@inline function _hlld_hll_fallback(
    UL::SVector{8,T},
    FL::SVector{8,T},
    UR::SVector{8,T},
    FR::SVector{8,T},
    lower_speed::T,
    upper_speed::T,
) where {T}
    span = upper_speed - lower_speed
    (isfinite(span) && span > zero(T)) ||
        return (; flux=_rmhd_nan_svector(SVector{8,T}), lower_speed=T(NaN), upper_speed=T(NaN))
    flux = (upper_speed * FL - lower_speed * FR + lower_speed * upper_speed * (UR - UL)) / span
    all(isfinite, flux) ||
        return (; flux=_rmhd_nan_svector(SVector{8,T}), lower_speed=T(NaN), upper_speed=T(NaN))
    return (; flux, lower_speed, upper_speed)
end

Base.@noinline function _hllc_degenerate_bx0_nothrow(
    UL::SVector{8,T},
    FL::SVector{8,T},
    SL::T,
    UR::SVector{8,T},
    FR::SVector{8,T},
    SR::T,
    normal::SVector{3,T},
    Bx::T,
) where {T}
    lower_speed = min(zero(T), SL)
    upper_speed = max(zero(T), SR)
    EL = UL[5] + UL[1]
    FEL = FL[5] + FL[1]
    ER = UR[5] + UR[1]
    FER = FR[5] + FR[1]

    mL = SVector{3,T}(UL[2], UL[3], UL[4])
    mnL = dot(mL, normal)
    mtL = mL - mnL * normal
    FmL = SVector{3,T}(FL[2], FL[3], FL[4])
    FmnL = dot(FmL, normal)
    FmtL = FmL - FmnL * normal
    BL = SVector{3,T}(UL[6], UL[7], UL[8])
    BtL = BL - dot(BL, normal) * normal
    FBL = SVector{3,T}(FL[6], FL[7], FL[8])
    FBtL = FBL - dot(FBL, normal) * normal

    mR = SVector{3,T}(UR[2], UR[3], UR[4])
    mnR = dot(mR, normal)
    mtR = mR - mnR * normal
    FmR = SVector{3,T}(FR[2], FR[3], FR[4])
    FmnR = dot(FmR, normal)
    FmtR = FmR - FmnR * normal
    BR = SVector{3,T}(UR[6], UR[7], UR[8])
    BtR = BR - dot(BR, normal) * normal
    FBR = SVector{3,T}(FR[6], FR[7], FR[8])
    FBtR = FBR - dot(FBR, normal) * normal

    RDL = SL * UL[1] - FL[1]
    REL = SL * EL - FEL
    RmnL = SL * mnL - FmnL
    RmtL = SL * mtL - FmtL
    RBtL = SL * BtL - FBtL

    RDR = SR * UR[1] - FR[1]
    RER = SR * ER - FER
    RmnR = SR * mnR - FmnR
    RmtR = SR * mtR - FmtR
    RBtR = SR * BtR - FBtR

    # Solve (RmnL + pt)/(REL + SL*pt) == (RmnR + pt)/(RER + SR*pt) for total pressure pt.
    a2 = SR - SL
    a1 = (RER - REL) + (SR * RmnL - SL * RmnR)
    a0 = RmnL * RER - RmnR * REL
    disc = a1 * a1 - T(4) * a2 * a0
    (isfinite(disc) && disc >= zero(T) && a2 > zero(T)) ||
        return _hlld_hll_fallback(UL, FL, UR, FR, lower_speed, upper_speed)

    sdisc = sqrt(max(zero(T), disc))
    denom2a = T(2) * a2
    r1 = (-a1 - sdisc) / denom2a
    r2 = (-a1 + sdisc) / denom2a
    if a1 >= zero(T)
        r2 = r1 != zero(T) ? (a0 / (a2 * r1)) : r2
    else
        r1 = r2 != zero(T) ? (a0 / (a2 * r2)) : r1
    end

    pt = T(NaN)
    Sc = T(NaN)
    neg_tol = -T(100) * eps(T) * max(abs(a1 / a2), sqrt(max(abs(a0 / a2), zero(T))), floatmin(T))
    for cand in (r2, r1)
        (isfinite(cand) && cand >= neg_tol) || continue
        cand_pos = max(zero(T), cand)
        aL = REL + SL * cand_pos
        aR = RER + SR * cand_pos
        (aL < zero(T) && aR > zero(T)) || continue
        vxL = (RmnL + cand_pos) / aL
        vxR = (RmnR + cand_pos) / aR
        sc_try = T(0.5) * (vxL + vxR)
        if isfinite(sc_try) && SL < sc_try && sc_try < SR
            pt = cand_pos
            Sc = sc_try
            break
        end
    end
    isfinite(pt) || return _hlld_hll_fallback(UL, FL, UR, FR, lower_speed, upper_speed)

    if Sc >= zero(T)
        S, U, F, RD, alpha, beta, Rmt, RBt = SL, UL, FL, RDL, REL + SL * pt, RmnL + pt, RmtL, RBtL
    else
        S, U, F, RD, alpha, beta, Rmt, RBt = SR, UR, FR, RDR, RER + SR * pt, RmnR + pt, RmtR, RBtR
    end

    kappa = S * alpha - beta
    RBB = sum(abs2, RBt)
    RBm = dot(RBt, Rmt)
    denom_kb = kappa - RBB
    e_scale = max(abs(alpha), abs(beta), floatmin(T))
    eps2 = eps(T) * eps(T)

    if RBB <= T(100) * eps2 * e_scale && sum(abs2, Rmt) <= T(100) * eps2 * e_scale * e_scale
        Bt_star = zero(RBt)
        vt_star = zero(Rmt)
    else
        (abs(kappa) > eps(T) * abs(alpha) && abs(denom_kb) > eps(T) * max(abs(kappa), RBB, e_scale, floatmin(T))) ||
            return _hlld_hll_fallback(UL, FL, UR, FR, lower_speed, upper_speed)
        Bt_star = (alpha / kappa) * RBt
        vt_star = (Rmt + (RBm / denom_kb) * RBt) / alpha
    end

    denom_Sv = S - Sc
    abs(denom_Sv) > eps(T) || return _hlld_hll_fallback(UL, FL, UR, FR, lower_speed, upper_speed)
    D_star = RD / denom_Sv
    e_star = alpha / denom_Sv
    v2 = Sc * Sc + sum(abs2, vt_star)
    (isfinite(e_star) && isfinite(D_star) && e_star > zero(T) && D_star > zero(T) && v2 < one(T)) ||
        return _hlld_hll_fallback(UL, FL, UR, FR, lower_speed, upper_speed)

    vB = dot(vt_star, Bt_star)
    mn_star = e_star * Sc
    mt_star = e_star * vt_star - vB * Bt_star
    B_star = Bx * normal + Bt_star
    m_star = mn_star * normal + mt_star
    tau_star = e_star - pt - D_star
    U_star = SVector{8,T}(D_star, m_star[1], m_star[2], m_star[3], tau_star, B_star[1], B_star[2], B_star[3])
    flux = F + S * (U_star - U)
    all(isfinite, flux) || return _hlld_hll_fallback(UL, FL, UR, FR, lower_speed, upper_speed)
    return (; flux, lower_speed, upper_speed)
end

@inline function _rmhd_state_flux_speeds_nothrow(
    model::GammaLawRMHD{T},
    state::SVector{8,T},
    normal::SVector{3,T},
) where {T}
    nan8 = _rmhd_nan_svector(SVector{8,T})
    if !(all(isfinite, normal) && abs(sum(abs2, normal) - one(T)) <= T(32) * eps(T) &&
         primitive_is_admissible(model, state))
        return (; ok=false, U=nan8, F=nan8, lo_speed=T(NaN), hi_speed=T(NaN))
    end
    hydro_model = _hydro_model(model)
    hydro_state = _hydro_part(state)
    lorentz = _srhd_lorentz(hydro_model, hydro_state)
    hydro_cons = _srhd_conservative(hydro_model, hydro_state, lorentz)
    electromagnetic = _rmhd_electromagnetic(state, lorentz)
    fluid_enthalpy = enthalpy_density(model.eos, state[1], state[5])
    if !(all(isfinite, hydro_cons) && _rmhd_electromagnetic_isfinite(electromagnetic) && isfinite(fluid_enthalpy))
        return (; ok=false, U=nan8, F=nan8, lo_speed=T(NaN), hi_speed=T(NaN))
    end
    U = _rmhd_conservative(state, hydro_cons, electromagnetic)
    F = _rmhd_physical_flux_raw(model, state, normal, hydro_cons, electromagnetic)
    lo_speed, hi_speed = _signal_speed_bounds_raw(model, state, normal, electromagnetic, fluid_enthalpy)
    ok = all(isfinite, U) && all(isfinite, F) && isfinite(lo_speed) && isfinite(hi_speed)
    ok || return (; ok=false, U=nan8, F=nan8, lo_speed=T(NaN), hi_speed=T(NaN))
    return (; ok=true, U, F, lo_speed, hi_speed)
end

@inline function _rmhd_state_flux_only_nothrow(
    model::GammaLawRMHD{T},
    state::SVector{8,T},
    normal::SVector{3,T},
) where {T}
    nan8 = _rmhd_nan_svector(SVector{8,T})
    if !(all(isfinite, normal) && abs(sum(abs2, normal) - one(T)) <= T(32) * eps(T) &&
         primitive_is_admissible(model, state))
        return (; ok=false, U=nan8, F=nan8)
    end
    hydro_model = _hydro_model(model)
    hydro_state = _hydro_part(state)
    lorentz = _srhd_lorentz(hydro_model, hydro_state)
    hydro_cons = _srhd_conservative(hydro_model, hydro_state, lorentz)
    electromagnetic = _rmhd_electromagnetic(state, lorentz)
    if !(all(isfinite, hydro_cons) && _rmhd_electromagnetic_isfinite(electromagnetic))
        return (; ok=false, U=nan8, F=nan8)
    end
    U = _rmhd_conservative(state, hydro_cons, electromagnetic)
    F = _rmhd_physical_flux_raw(model, state, normal, hydro_cons, electromagnetic)
    ok = all(isfinite, U) && all(isfinite, F)
    ok || return (; ok=false, U=nan8, F=nan8)
    return (; ok=true, U, F)
end

@inline function _hlld_side_jumps(S::T, U::SVector{8,T}, F::SVector{8,T}, normal::SVector{3,T}) where {T}
    E = U[5] + U[1]
    FE = F[5] + F[1]
    m = SVector{3,T}(U[2], U[3], U[4])
    mn = dot(m, normal)
    mt = m - mn * normal
    Fm = SVector{3,T}(F[2], F[3], F[4])
    Fmn = dot(Fm, normal)
    Fmt = Fm - Fmn * normal
    B = SVector{3,T}(U[6], U[7], U[8])
    Bt = B - dot(B, normal) * normal
    FB = SVector{3,T}(F[6], F[7], F[8])
    FBt = FB - dot(FB, normal) * normal
    RD = S * U[1] - F[1]
    RE = S * E - FE
    Rmn = S * mn - Fmn
    Rmt = S * mt - Fmt
    RBt = S * Bt - FBt
    RBB = sum(abs2, RBt)
    RBm = dot(RBt, Rmt)
    Rmm = sum(abs2, Rmt)
    return (; RD, RE, Rmn, Rmt, RBt, RBB, RBm, Rmm)
end

@inline function _hlld_star_side_from_jumps(S::T, j, Bx::T, Bx2::T, pt::T) where {T}
    alpha = j.RE + S * pt
    beta = j.Rmn + pt
    kappa = S * alpha - beta
    z3 = zero(SVector{3,T})
    e_scale = max(abs(alpha), abs(beta), Bx2, j.RBB, floatmin(T))
    eps2 = eps(T) * eps(T)
    if j.RBB <= eps2 * e_scale && j.Rmm <= eps2 * e_scale * e_scale
        denom = alpha - S * Bx2
        abs(denom) > zero(T) ||
            return (; ok=false, vx=T(NaN), vt_star=z3, Bt_star=z3, e_star=T(NaN), D_star=T(NaN), wt=T(NaN), v2=T(NaN), vB=T(NaN))
        vx = (beta - Bx2) / denom
        Bt_star = z3
        vt_star = z3
    else
        CS = kappa * (alpha - S * Bx2) - alpha * j.RBB + Bx * j.RBm
        NS = kappa * (beta - Bx2) - beta * j.RBB + S * Bx * j.RBm
        (abs(kappa) > zero(T) && abs(CS) > zero(T)) ||
            return (; ok=false, vx=T(NaN), vt_star=z3, Bt_star=z3, e_star=T(NaN), D_star=T(NaN), wt=T(NaN), v2=T(NaN), vB=T(NaN))
        vx = NS / CS
        Bt_star = (alpha * j.RBt - Bx * j.Rmt) / kappa
        vt_star = ((j.RBm - Bx * (alpha - S * beta)) * j.RBt + (kappa - j.RBB + Bx2 * (one(T) - S * S)) * j.Rmt) / CS
    end
    dSv = S - vx
    abs(dSv) > zero(T) ||
        return (; ok=false, vx=T(NaN), vt_star=z3, Bt_star=z3, e_star=T(NaN), D_star=T(NaN), wt=T(NaN), v2=T(NaN), vB=T(NaN))
    vtB = dot(vt_star, Bt_star)
    e_star = (alpha - vx * Bx2 - Bx * vtB) / dSv
    D_star = j.RD / dSv
    v2 = vx * vx + sum(abs2, vt_star)
    vB = vx * Bx + vtB
    wt = e_star * (one(T) - v2) + vB * vB
    ok = isfinite(vx) && isfinite(e_star) && isfinite(D_star) && isfinite(wt) &&
         all(isfinite, vt_star) && all(isfinite, Bt_star) &&
         e_star > zero(T) && D_star > zero(T) && wt > zero(T) && v2 < one(T) &&
         (S < zero(T) ? (S <= vx) : (vx <= S))
    return (; ok, vx, vt_star, Bt_star, e_star, D_star, wt, v2, vB)
end

@inline function _hlld_star_side_nothrow(
    S::T,
    U::SVector{8,T},
    F::SVector{8,T},
    normal::SVector{3,T},
    Bx::T,
    pt::T,
) where {T}
    j = _hlld_side_jumps(S, U, F, normal)
    return _hlld_star_side_from_jumps(S, j, Bx, Bx * Bx, pt)
end

@inline function _hlld_residual_from_jumps(
    SL::T,
    SR::T,
    jL,
    jR,
    Bx::T,
    pt::T,
) where {T}
    Bx2 = Bx * Bx
    sL = _hlld_star_side_from_jumps(SL, jL, Bx, Bx2, pt)
    sR = _hlld_star_side_from_jumps(SR, jR, Bx, Bx2, pt)
    (sL.ok && sR.ok) || return false, T(NaN)
    sgn = Bx >= zero(T) ? one(T) : -one(T)
    swL = sqrt(max(zero(T), sL.wt))
    swR = sqrt(max(zero(T), sR.wt))
    dL = sgn * sL.vB
    dR = -sgn * sR.vB
    tdL = dL <= zero(T) ? (one(T) - sL.v2) / (swL - dL) : (swL + dL) / sL.e_star
    tdR = dR <= zero(T) ? (one(T) - sR.v2) / (swR - dR) : (swR + dR) / sR.e_star
    abx = abs(Bx)
    SaL = sL.vx - abx * tdL
    SaR = sR.vx + abx * tdR
    span_a = SaR - SaL
    tolS = T(32) * eps(T) * (one(T) + abs(SL) + abs(SR))
    (SL - tolS <= SaL && SaR <= SR + tolS && span_a > zero(T)) || return false, T(NaN)
    SaL = max(SL, SaL)
    SaR = min(SR, SaR)
    span_a = SaR - SaL
    span_a > zero(T) || return false, T(NaN)
    tKL = -sgn * tdL * sL.Bt_star + sL.vt_star
    tKR = sgn * tdR * sR.Bt_star + sR.vt_star
    dK = tKR - tKL
    Btc = (Bx * dK) / span_a
    tAL = -sgn * swL
    tAR = sgn * swR
    den_Sc = (tAR - tAL) - span_a * Bx - dot(dK, Btc)
    num_Sc = SaR * tAR - SaL * tAL + dot(SaR * tKL - SaL * tKR, Btc)
    abs(den_Sc) > zero(T) || return false, T(NaN)
    Sc = num_Sc / den_Sc
    vtc = ((SaR - Sc) * tKL + (Sc - SaL) * tKR) / span_a
    vc2 = Sc * Sc + sum(abs2, vtc)
    tola = T(32) * eps(T) * (one(T) + abs(SaL) + abs(SaR))
    (isfinite(Sc) && SaL - tola <= Sc <= SaR + tola && vc2 < one(T)) || return false, T(NaN)
    Sc = clamp(Sc, SaL, SaR)
    vBc = Sc * Bx + dot(vtc, Btc)
    rt = Bx * (one(T) - vc2) - (SaL - Sc) * (vBc + tAL)
    return isfinite(rt), rt
end

@inline function _hlld_eval_center_from_jumps(
    SL::T,
    SR::T,
    jL,
    jR,
    Bx::T,
    pt::T,
) where {T}
    Bx2 = Bx * Bx
    sL = _hlld_star_side_from_jumps(SL, jL, Bx, Bx2, pt)
    sR = _hlld_star_side_from_jumps(SR, jR, Bx, Bx2, pt)
    z3 = zero(SVector{3,T})
    if !(sL.ok && sR.ok)
        return (; ok=false, rt=T(NaN), SaL=T(NaN), Sc=T(NaN), SaR=T(NaN),
                  tAL=T(NaN), tAR=T(NaN), Btc=z3, vtc=z3, sL, sR)
    end
    sgn = Bx >= zero(T) ? one(T) : -one(T)
    swL = sqrt(max(zero(T), sL.wt))
    swR = sqrt(max(zero(T), sR.wt))
    dL = sgn * sL.vB
    dR = -sgn * sR.vB
    tdL = dL <= zero(T) ? (one(T) - sL.v2) / (swL - dL) : (swL + dL) / sL.e_star
    tdR = dR <= zero(T) ? (one(T) - sR.v2) / (swR - dR) : (swR + dR) / sR.e_star
    abx = abs(Bx)
    SaL = sL.vx - abx * tdL
    SaR = sR.vx + abx * tdR
    span_a = SaR - SaL
    tolS = T(32) * eps(T) * (one(T) + abs(SL) + abs(SR))
    if !(SL - tolS <= SaL && SaR <= SR + tolS && span_a > zero(T))
        return (; ok=false, rt=T(NaN), SaL, Sc=T(NaN), SaR,
                  tAL=T(NaN), tAR=T(NaN), Btc=z3, vtc=z3, sL, sR)
    end
    SaL = max(SL, SaL)
    SaR = min(SR, SaR)
    span_a = SaR - SaL
    span_a > zero(T) || return (; ok=false, rt=T(NaN), SaL, Sc=T(NaN), SaR,
                                  tAL=T(NaN), tAR=T(NaN), Btc=z3, vtc=z3, sL, sR)
    tKL = -sgn * tdL * sL.Bt_star + sL.vt_star
    tKR = sgn * tdR * sR.Bt_star + sR.vt_star
    dK = tKR - tKL
    Btc = (Bx * dK) / span_a
    tAL = -sgn * swL
    tAR = sgn * swR
    den_Sc = (tAR - tAL) - span_a * Bx - dot(dK, Btc)
    num_Sc = SaR * tAR - SaL * tAL + dot(SaR * tKL - SaL * tKR, Btc)
    abs(den_Sc) > zero(T) || return (; ok=false, rt=T(NaN), SaL, Sc=T(NaN), SaR, tAL, tAR, Btc, vtc=z3, sL, sR)
    Sc = num_Sc / den_Sc
    vtc = ((SaR - Sc) * tKL + (Sc - SaL) * tKR) / span_a
    vc2 = Sc * Sc + sum(abs2, vtc)
    tola = T(32) * eps(T) * (one(T) + abs(SaL) + abs(SaR))
    if !(isfinite(Sc) && SaL - tola <= Sc <= SaR + tola && vc2 < one(T))
        return (; ok=false, rt=T(NaN), SaL, Sc, SaR, tAL, tAR, Btc, vtc, sL, sR)
    end
    Sc = clamp(Sc, SaL, SaR)
    vBc = Sc * Bx + dot(vtc, Btc)
    rt = Bx * (one(T) - vc2) - (SaL - Sc) * (vBc + tAL)
    return (; ok=isfinite(rt), rt, SaL, Sc, SaR, tAL, tAR, Btc, vtc, sL, sR)
end

@inline function _hlld_eval_center_nothrow(
    SL::T,
    SR::T,
    UL::SVector{8,T},
    FL::SVector{8,T},
    UR::SVector{8,T},
    FR::SVector{8,T},
    normal::SVector{3,T},
    Bx::T,
    pt::T,
) where {T}
    jL = _hlld_side_jumps(SL, UL, FL, normal)
    jR = _hlld_side_jumps(SR, UR, FR, normal)
    return _hlld_eval_center_from_jumps(SL, SR, jL, jR, Bx, pt)
end

# Scalarized Cartesian-axis HLLD kernels (ZERO 3-vectors inside the root-finding loop)
@inline function _hlld_axis_side_jumps(S::T, U::SVector{8,T}, F::SVector{8,T}, ::Val{A}) where {T,A}
    t1 = mod1(A + 1, 3)
    t2 = mod1(A + 2, 3)
    E = U[5] + U[1]
    FE = F[5] + F[1]
    RD = S * U[1] - F[1]
    RE = S * E - FE
    Rmn = S * U[1 + A] - F[1 + A]
    Rmt1 = S * U[1 + t1] - F[1 + t1]
    Rmt2 = S * U[1 + t2] - F[1 + t2]
    RBt1 = S * U[5 + t1] - F[5 + t1]
    RBt2 = S * U[5 + t2] - F[5 + t2]
    return (; RD, RE, Rmn, Rmt1, Rmt2, RBt1, RBt2)
end

@inline function _hlld_axis_star_side(S::T, j, Bx::T, Bx2::T, pt::T) where {T}
    alpha = j.RE + S * pt
    beta = j.Rmn + pt
    kappa = S * alpha - beta
    z = zero(T)
    n = T(NaN)
    RBB = j.RBt1 * j.RBt1 + j.RBt2 * j.RBt2
    RBm = j.RBt1 * j.Rmt1 + j.RBt2 * j.Rmt2
    Rmm = j.Rmt1 * j.Rmt1 + j.Rmt2 * j.Rmt2
    e_scale = max(abs(alpha), abs(beta), Bx2, RBB, floatmin(T))
    eps2 = eps(T) * eps(T)
    if RBB <= eps2 * e_scale && Rmm <= eps2 * e_scale * e_scale
        denom = alpha - S * Bx2
        abs(denom) > z || return (; ok=false, vx=n, vt1=z, vt2=z, Bt1=z, Bt2=z, e_star=n, D_star=n, wt=n, v2=n, vB=n)
        vx = (beta - Bx2) / denom
        vt1 = z; vt2 = z; Bt1 = z; Bt2 = z
    else
        CS = kappa * (alpha - S * Bx2) - alpha * RBB + Bx * RBm
        NS = kappa * (beta - Bx2) - beta * RBB + S * Bx * RBm
        (abs(kappa) > z && abs(CS) > z) ||
            return (; ok=false, vx=n, vt1=z, vt2=z, Bt1=z, Bt2=z, e_star=n, D_star=n, wt=n, v2=n, vB=n)
        vx = NS / CS
        Bt1 = (alpha * j.RBt1 - Bx * j.Rmt1) / kappa
        Bt2 = (alpha * j.RBt2 - Bx * j.Rmt2) / kappa
        cB = RBm - Bx * (alpha - S * beta)
        cm = kappa - RBB + Bx2 * (one(T) - S * S)
        vt1 = (cB * j.RBt1 + cm * j.Rmt1) / CS
        vt2 = (cB * j.RBt2 + cm * j.Rmt2) / CS
    end
    dSv = S - vx
    abs(dSv) > z || return (; ok=false, vx=n, vt1=z, vt2=z, Bt1=z, Bt2=z, e_star=n, D_star=n, wt=n, v2=n, vB=n)
    vtB = vt1 * Bt1 + vt2 * Bt2
    e_star = (alpha - vx * Bx2 - Bx * vtB) / dSv
    D_star = j.RD / dSv
    v2 = vx * vx + (vt1 * vt1 + vt2 * vt2)
    vB = vx * Bx + vtB
    wt = e_star * (one(T) - v2) + vB * vB
    ok = isfinite(vx) && isfinite(e_star) && isfinite(D_star) && isfinite(wt) &&
         isfinite(vt1) && isfinite(vt2) && isfinite(Bt1) && isfinite(Bt2) &&
         e_star > z && D_star > z && wt > z && v2 < one(T) &&
         (S < z ? (S <= vx) : (vx <= S))
    return (; ok, vx, vt1, vt2, Bt1, Bt2, e_star, D_star, wt, v2, vB)
end

@inline function _hlld_axis_residual_only(SL::T, SR::T, jL, jR, Bx::T, pt::T) where {T}
    Bx2 = Bx * Bx
    sL = _hlld_axis_star_side(SL, jL, Bx, Bx2, pt)
    sR = _hlld_axis_star_side(SR, jR, Bx, Bx2, pt)
    (sL.ok && sR.ok) || return false, T(NaN)
    sgn = Bx >= zero(T) ? one(T) : -one(T)
    swL = sqrt(max(zero(T), sL.wt))
    swR = sqrt(max(zero(T), sR.wt))
    dL = sgn * sL.vB
    dR = -sgn * sR.vB
    tdL = dL <= zero(T) ? (one(T) - sL.v2) / (swL - dL) : (swL + dL) / sL.e_star
    tdR = dR <= zero(T) ? (one(T) - sR.v2) / (swR - dR) : (swR + dR) / sR.e_star
    abx = abs(Bx)
    SaL = sL.vx - abx * tdL
    SaR = sR.vx + abx * tdR
    span_a = SaR - SaL
    tolS = T(32) * eps(T) * (one(T) + abs(SL) + abs(SR))
    (SL - tolS <= SaL && SaR <= SR + tolS && span_a > zero(T)) || return false, T(NaN)
    SaL = max(SL, SaL)
    SaR = min(SR, SaR)
    span_a = SaR - SaL
    span_a > zero(T) || return false, T(NaN)
    tKL1 = -sgn * tdL * sL.Bt1 + sL.vt1
    tKL2 = -sgn * tdL * sL.Bt2 + sL.vt2
    tKR1 = sgn * tdR * sR.Bt1 + sR.vt1
    tKR2 = sgn * tdR * sR.Bt2 + sR.vt2
    dK1 = tKR1 - tKL1
    dK2 = tKR2 - tKL2
    Btc1 = (Bx * dK1) / span_a
    Btc2 = (Bx * dK2) / span_a
    tAL = -sgn * swL
    tAR = sgn * swR
    den_Sc = (tAR - tAL) - span_a * Bx - (dK1 * Btc1 + dK2 * Btc2)
    num_Sc = SaR * tAR - SaL * tAL + ((SaR * tKL1 - SaL * tKR1) * Btc1 + (SaR * tKL2 - SaL * tKR2) * Btc2)
    abs(den_Sc) > zero(T) || return false, T(NaN)
    Sc = num_Sc / den_Sc
    vtc1 = ((SaR - Sc) * tKL1 + (Sc - SaL) * tKR1) / span_a
    vtc2 = ((SaR - Sc) * tKL2 + (Sc - SaL) * tKR2) / span_a
    vc2 = Sc * Sc + (vtc1 * vtc1 + vtc2 * vtc2)
    tola = T(32) * eps(T) * (one(T) + abs(SaL) + abs(SaR))
    (isfinite(Sc) && SaL - tola <= Sc <= SaR + tola && vc2 < one(T)) || return false, T(NaN)
    Sc = clamp(Sc, SaL, SaR)
    vBc = Sc * Bx + (vtc1 * Btc1 + vtc2 * Btc2)
    rt = Bx * (one(T) - vc2) - (SaL - Sc) * (vBc + tAL)
    return isfinite(rt), rt
end

@inline function _hlld_axis_eval_center(SL::T, SR::T, jL, jR, Bx::T, pt::T) where {T}
    Bx2 = Bx * Bx
    sL = _hlld_axis_star_side(SL, jL, Bx, Bx2, pt)
    sR = _hlld_axis_star_side(SR, jR, Bx, Bx2, pt)
    z = zero(T)
    n = T(NaN)
    if !(sL.ok && sR.ok)
        return (; ok=false, rt=n, SaL=n, Sc=n, SaR=n, tAL=n, tAR=n, Btc1=z, Btc2=z, vtc1=z, vtc2=z, sL, sR)
    end
    sgn = Bx >= zero(T) ? one(T) : -one(T)
    swL = sqrt(max(zero(T), sL.wt))
    swR = sqrt(max(zero(T), sR.wt))
    dL = sgn * sL.vB
    dR = -sgn * sR.vB
    tdL = dL <= zero(T) ? (one(T) - sL.v2) / (swL - dL) : (swL + dL) / sL.e_star
    tdR = dR <= zero(T) ? (one(T) - sR.v2) / (swR - dR) : (swR + dR) / sR.e_star
    abx = abs(Bx)
    SaL = sL.vx - abx * tdL
    SaR = sR.vx + abx * tdR
    span_a = SaR - SaL
    tolS = T(32) * eps(T) * (one(T) + abs(SL) + abs(SR))
    if !(SL - tolS <= SaL && SaR <= SR + tolS && span_a > zero(T))
        return (; ok=false, rt=n, SaL, Sc=n, SaR, tAL=n, tAR=n, Btc1=z, Btc2=z, vtc1=z, vtc2=z, sL, sR)
    end
    SaL = max(SL, SaL)
    SaR = min(SR, SaR)
    span_a = SaR - SaL
    span_a > zero(T) || return (; ok=false, rt=n, SaL, Sc=n, SaR, tAL=n, tAR=n, Btc1=z, Btc2=z, vtc1=z, vtc2=z, sL, sR)
    tKL1 = -sgn * tdL * sL.Bt1 + sL.vt1
    tKL2 = -sgn * tdL * sL.Bt2 + sL.vt2
    tKR1 = sgn * tdR * sR.Bt1 + sR.vt1
    tKR2 = sgn * tdR * sR.Bt2 + sR.vt2
    dK1 = tKR1 - tKL1
    dK2 = tKR2 - tKL2
    Btc1 = (Bx * dK1) / span_a
    Btc2 = (Bx * dK2) / span_a
    tAL = -sgn * swL
    tAR = sgn * swR
    den_Sc = (tAR - tAL) - span_a * Bx - (dK1 * Btc1 + dK2 * Btc2)
    num_Sc = SaR * tAR - SaL * tAL + ((SaR * tKL1 - SaL * tKR1) * Btc1 + (SaR * tKL2 - SaL * tKR2) * Btc2)
    abs(den_Sc) > zero(T) || return (; ok=false, rt=n, SaL, Sc=n, SaR, tAL, tAR, Btc1, Btc2, vtc1=z, vtc2=z, sL, sR)
    Sc = num_Sc / den_Sc
    vtc1 = ((SaR - Sc) * tKL1 + (Sc - SaL) * tKR1) / span_a
    vtc2 = ((SaR - Sc) * tKL2 + (Sc - SaL) * tKR2) / span_a
    vc2 = Sc * Sc + (vtc1 * vtc1 + vtc2 * vtc2)
    tola = T(32) * eps(T) * (one(T) + abs(SaL) + abs(SaR))
    if !(isfinite(Sc) && SaL - tola <= Sc <= SaR + tola && vc2 < one(T))
        return (; ok=false, rt=n, SaL, Sc, SaR, tAL, tAR, Btc1, Btc2, vtc1, vtc2, sL, sR)
    end
    Sc = clamp(Sc, SaL, SaR)
    vBc = Sc * Bx + (vtc1 * Btc1 + vtc2 * Btc2)
    rt = Bx * (one(T) - vc2) - (SaL - Sc) * (vBc + tAL)
    return (; ok=isfinite(rt), rt, SaL, Sc, SaR, tAL, tAR, Btc1, Btc2, vtc1, vtc2, sL, sR)
end

@inline function _hlld_scatter_axis_vec(vn::T, vt1::T, vt2::T, ::Val{1}) where {T}
    return vn, vt1, vt2
end
@inline function _hlld_scatter_axis_vec(vn::T, vt1::T, vt2::T, ::Val{2}) where {T}
    return vt2, vn, vt1
end
@inline function _hlld_scatter_axis_vec(vn::T, vt1::T, vt2::T, ::Val{3}) where {T}
    return vt1, vt2, vn
end

@inline function _hlld_axis_star_state_flux(
    S::T,
    U::SVector{8,T},
    F::SVector{8,T},
    Bx::T,
    pt::T,
    star,
    axis::Val{A},
) where {T,A}
    vtB = star.vt1 * star.Bt1 + star.vt2 * star.Bt2
    mn1 = (star.e_star - Bx * Bx) * star.vx - Bx * vtB
    mt1 = star.e_star * star.vt1 - star.vB * star.Bt1
    mt2 = star.e_star * star.vt2 - star.vB * star.Bt2
    m1, m2, m3 = _hlld_scatter_axis_vec(mn1, mt1, mt2, axis)
    b1, b2, b3 = _hlld_scatter_axis_vec(Bx, star.Bt1, star.Bt2, axis)
    tau1 = star.e_star - pt - star.D_star
    U1 = SVector{8,T}(star.D_star, m1, m2, m3, tau1, b1, b2, b3)
    F1 = F + S * (U1 - U)
    return U1, F1
end

@inline function _hlld_solve_pt_dispatch(
    SL::T,
    SR::T,
    jL,
    jR,
    Bx::T,
    sgn::T,
    p_lo0::T,
    p_hi0::T,
    p_mid0::T,
    p_ref::T,
    p_scale::T,
    ::Val{IsAxis},
) where {T,IsAxis}
    tol_p = T(8) * eps(T)
    tol_r = T(16) * eps(T) * abs(Bx)
    p_pos = T(NaN)
    r_pos = T(NaN)
    p_neg = T(NaN)
    r_neg = T(NaN)
    best_p = T(NaN)
    best_r = T(Inf)
    best_signed_r = T(NaN)

    phase = (p_mid0 > zero(T) && isfinite(p_mid0)) ? Int32(0) : Int32(1)
    sec_iter = Int32(0)
    p_prev = p_mid0
    r_prev = zero(T)

    scan_idx = Int32(0)
    g_step = T(1.5)
    inv_g_step = one(T) / g_step
    p_dn = p_ref * inv_g_step
    p_up = p_ref * g_step

    walk_iter = Int32(0)
    cur_p = p_mid0
    cur_r = zero(T)
    dir_up = true
    walk_step = zero(T)

    ill_iter = Int32(0)
    prev_side = Int32(0)
    ill_mid_retry = false

    pt_try = phase == Int32(0) ? p_mid0 : max(p_ref, floatmin(T))
    if phase == Int32(1)
        # Ensure initial p_lo0/p_hi0 scan runs if p_mid0 wasn't positive
        while scan_idx <= Int32(50)
            k = scan_idx
            scan_idx += Int32(1)
            cand = if k == Int32(0)
                p_lo0
            elseif k == Int32(1)
                p_hi0
            elseif k == Int32(2)
                T(0.5) * (p_lo0 + p_mid0)
            elseif k == Int32(3)
                T(0.5) * (p_mid0 + p_hi0)
            elseif k == Int32(4)
                p_ref
            elseif isodd(k)
                p_dn
            else
                val_up = p_up
                p_dn *= inv_g_step
                p_up *= g_step
                val_up
            end
            if cand > zero(T) && isfinite(cand)
                pt_try = cand
                break
            end
        end
    end

    for _ in 1:200
        ok, rt = IsAxis ?
            _hlld_axis_residual_only(SL, SR, jL, jR, Bx, pt_try) :
            _hlld_residual_from_jumps(SL, SR, jL, jR, Bx, pt_try)
        r_val = sgn * rt
        was_ill = phase == Int32(3)

        if ok
            abs_r = abs(r_val)
            if abs_r < best_r
                best_p = pt_try
                best_r = abs_r
                best_signed_r = r_val
            end
            r_val == zero(T) && return true, pt_try
            if !was_ill
                if r_val > zero(T)
                    if !isfinite(p_pos) || r_val < r_pos
                        p_pos = pt_try
                        r_pos = r_val
                    end
                else
                    if !isfinite(p_neg) || r_val > r_neg
                        p_neg = pt_try
                        r_neg = r_val
                    end
                end
            else
                abs_r <= tol_r && return true, best_p
                if r_val > zero(T)
                    p_pos = pt_try
                    r_pos = r_val
                    if prev_side == Int32(-1)
                        r_neg *= T(0.5)
                    end
                    prev_side = Int32(-1)
                else
                    p_neg = pt_try
                    r_neg = r_val
                    if prev_side == Int32(1)
                        r_pos *= T(0.5)
                    end
                    prev_side = Int32(1)
                end
                ill_iter += Int32(1)
                ill_mid_retry = false
            end
        elseif was_ill
            if !ill_mid_retry
                ill_mid_retry = true
                pt_try = T(0.5) * (p_pos + p_neg)
                continue
            else
                return true, best_p
            end
        end

        if phase == Int32(0)
            if sec_iter == Int32(0)
                if ok
                    abs(r_val) <= tol_r && return true, pt_try
                    p_prev = pt_try
                    r_prev = r_val
                    sec_iter = Int32(1)
                    p1 = (p_hi0 > p_lo0 && (p_hi0 - p_lo0) > T(1e-6) * p_scale) ?
                        (r_val > zero(T) ? p_hi0 : p_lo0) :
                        pt_try * (r_val > zero(T) ? T(1.001) : T(0.999))
                    if !(p1 > zero(T) && isfinite(p1) && p1 != pt_try)
                        p1 = pt_try * (r_val > zero(T) ? T(1.001) : T(0.999))
                    end
                    if p1 > zero(T) && isfinite(p1) && p1 != pt_try
                        pt_try = p1
                        continue
                    end
                end
                phase = Int32(1)
                scan_idx = Int32(0)
            else
                if ok
                    abs(r_val) <= tol_r && return true, pt_try
                    if abs(pt_try - p_prev) <= tol_p * max(abs(pt_try) + abs(p_prev), p_scale) &&
                       abs(r_val) <= T(1024) * eps(T) * max(abs(Bx), p_scale, one(T))
                        return true, pt_try
                    end
                    if sec_iter < Int32(11)
                        dr = r_val - r_prev
                        p_next = abs(dr) > zero(T) ? (pt_try - r_val * (pt_try - p_prev) / dr) : T(NaN)
                        lo_s = min(pt_try, p_prev)
                        hi_s = max(pt_try, p_prev)
                        if isfinite(p_next) && p_next > zero(T) &&
                           p_next >= T(0.1) * lo_s && p_next <= T(10) * hi_s
                            p_prev = pt_try
                            r_prev = r_val
                            pt_try = p_next
                            sec_iter += Int32(1)
                            continue
                        end
                    end
                end
                if isfinite(p_pos) && isfinite(p_neg)
                    phase = Int32(3)
                else
                    phase = Int32(1)
                    scan_idx = Int32(0)
                end
            end
        elseif phase == Int32(1)
            if isfinite(p_pos) && isfinite(p_neg)
                phase = Int32(3)
            end
        elseif phase == Int32(2)
            if ok
                if (dir_up && r_val <= zero(T)) || (!dir_up && r_val >= zero(T))
                    if dir_up
                        p_pos, r_pos = cur_p, cur_r
                        p_neg, r_neg = pt_try, r_val
                    else
                        p_pos, r_pos = pt_try, r_val
                        p_neg, r_neg = cur_p, cur_r
                    end
                    phase = Int32(3)
                else
                    cur_p = pt_try
                    cur_r = r_val
                    walk_step *= T(1.5)
                end
            else
                walk_step *= T(0.5)
            end
            if phase == Int32(2)
                walk_iter += Int32(1)
                (walk_iter < Int32(48) && walk_step > eps(T) * cur_p) || return false, T(NaN)
                pt_try = dir_up ? (cur_p + walk_step) : max(T(0.5) * cur_p, cur_p - walk_step)
                continue
            end
        end

        if phase == Int32(1)
            found_scan = false
            while scan_idx <= Int32(50)
                k = scan_idx
                scan_idx += Int32(1)
                cand = if k == Int32(0)
                    p_lo0
                elseif k == Int32(1)
                    p_hi0
                elseif k == Int32(2)
                    T(0.5) * (p_lo0 + p_mid0)
                elseif k == Int32(3)
                    T(0.5) * (p_mid0 + p_hi0)
                elseif k == Int32(4)
                    p_ref
                elseif isodd(k)
                    p_dn
                else
                    val_up = p_up
                    p_dn *= inv_g_step
                    p_up *= g_step
                    val_up
                end
                if cand > zero(T) && isfinite(cand)
                    pt_try = cand
                    found_scan = true
                    break
                end
            end
            if found_scan
                continue
            elseif isfinite(best_p)
                phase = Int32(2)
                walk_iter = Int32(0)
                cur_p = best_p
                cur_r = best_signed_r
                dir_up = cur_r > zero(T)
                walk_step = T(0.25) * cur_p
                walk_step > eps(T) * cur_p || return false, T(NaN)
                pt_try = dir_up ? (cur_p + walk_step) : max(T(0.5) * cur_p, cur_p - walk_step)
                continue
            else
                return false, T(NaN)
            end
        end

        if phase == Int32(3)
            if r_pos == zero(T) || r_neg == zero(T) || ill_iter >= Int32(48) ||
               abs(p_neg - p_pos) <= tol_p * max(abs(p_pos) + abs(p_neg), p_scale)
                return true, best_p
            end
            p_mid = T(0.5) * (p_pos + p_neg)
            denom = r_neg - r_pos
            p_sec = abs(denom) > zero(T) ? (p_neg - r_neg * (p_neg - p_pos) / denom) : p_mid
            lo = min(p_pos, p_neg)
            hi = max(p_pos, p_neg)
            pt_try = (lo + T(0.05) * (hi - lo) <= p_sec <= hi - T(0.05) * (hi - lo)) ? p_sec : p_mid
        end
    end

    return (phase == Int32(3) && isfinite(best_p)), (phase == Int32(3) ? best_p : T(NaN))
end

@inline _hlld_axis_solve_pt(
    SL::T, SR::T, jL, jR, Bx::T, sgn::T,
    p_lo0::T, p_hi0::T, p_mid0::T, p_ref::T, p_scale::T,
) where {T} = _hlld_solve_pt_dispatch(SL, SR, jL, jR, Bx, sgn, p_lo0, p_hi0, p_mid0, p_ref, p_scale, Val(true))

@inline _hlld_general_solve_pt(
    SL::T, SR::T, jL, jR, Bx::T, sgn::T,
    p_lo0::T, p_hi0::T, p_mid0::T, p_ref::T, p_scale::T,
) where {T} = _hlld_solve_pt_dispatch(SL, SR, jL, jR, Bx, sgn, p_lo0, p_hi0, p_mid0, p_ref, p_scale, Val(false))

@inline function _hlld_star_state_flux_nothrow(
    S::T,
    U::SVector{8,T},
    F::SVector{8,T},
    normal::SVector{3,T},
    Bx::T,
    pt::T,
    star,
) where {T}
    mn1 = (star.e_star - Bx * Bx) * star.vx - Bx * dot(star.vt_star, star.Bt_star)
    mt1 = star.e_star * star.vt_star - star.vB * star.Bt_star
    m1 = mn1 * normal + mt1
    B1 = Bx * normal + star.Bt_star
    tau1 = star.e_star - pt - star.D_star
    U1 = SVector{8,T}(star.D_star, m1[1], m1[2], m1[3], tau1, B1[1], B1[2], B1[3])
    F1 = F + S * (U1 - U)
    return U1, F1
end

@inline function _hlld_flux_from_ev_general(
    SL::T,
    SR::T,
    UL::SVector{8,T},
    FL::SVector{8,T},
    UR::SVector{8,T},
    FR::SVector{8,T},
    normal::SVector{3,T},
    Bx::T,
    pt_sol::T,
    lower_speed::T,
    upper_speed::T,
    ev_sol,
) where {T}
    ev_sol.ok || return _hlld_hll_fallback(UL, FL, UR, FR, lower_speed, upper_speed)

    SaL, Sc, SaR = ev_sol.SaL, ev_sol.Sc, ev_sol.SaR
    if zero(T) <= SaL
        _, flux = _hlld_star_state_flux_nothrow(SL, UL, FL, normal, Bx, pt_sol, ev_sol.sL)
    elseif zero(T) >= SaR
        _, flux = _hlld_star_state_flux_nothrow(SR, UR, FR, normal, Bx, pt_sol, ev_sol.sR)
    elseif zero(T) <= Sc
        UL1, FL1 = _hlld_star_state_flux_nothrow(SL, UL, FL, normal, Bx, pt_sol, ev_sol.sL)
        dL = SaL - Sc
        if abs(dL) <= T(16) * eps(T) * (one(T) + abs(SaL) + abs(Sc))
            flux = FL1
        else
            vtBc = dot(ev_sol.vtc, ev_sol.Btc)
            vBc = Sc * Bx + vtBc
            eL2 = (Bx * ev_sol.tAL - Bx * vBc) / dL
            DL2 = ev_sol.sL.D_star * (SaL - ev_sol.sL.vx) / dL
            (isfinite(eL2) && isfinite(DL2) && eL2 > zero(T) && DL2 > zero(T)) ||
                return _hlld_hll_fallback(UL, FL, UR, FR, lower_speed, upper_speed)
            mn2 = (eL2 - Bx * Bx) * Sc - Bx * vtBc
            mt2 = eL2 * ev_sol.vtc - vBc * ev_sol.Btc
            m2 = mn2 * normal + mt2
            B2 = Bx * normal + ev_sol.Btc
            UL2 = SVector{8,T}(DL2, m2[1], m2[2], m2[3], eL2 - pt_sol - DL2, B2[1], B2[2], B2[3])
            flux = FL1 + SaL * (UL2 - UL1)
        end
    else
        UR1, FR1 = _hlld_star_state_flux_nothrow(SR, UR, FR, normal, Bx, pt_sol, ev_sol.sR)
        dR = SaR - Sc
        if abs(dR) <= T(16) * eps(T) * (one(T) + abs(SaR) + abs(Sc))
            flux = FR1
        else
            vtBc = dot(ev_sol.vtc, ev_sol.Btc)
            vBc = Sc * Bx + vtBc
            eR2 = (Bx * ev_sol.tAR - Bx * vBc) / dR
            DR2 = ev_sol.sR.D_star * (SaR - ev_sol.sR.vx) / dR
            (isfinite(eR2) && isfinite(DR2) && eR2 > zero(T) && DR2 > zero(T)) ||
                return _hlld_hll_fallback(UL, FL, UR, FR, lower_speed, upper_speed)
            mn2 = (eR2 - Bx * Bx) * Sc - Bx * vtBc
            mt2 = eR2 * ev_sol.vtc - vBc * ev_sol.Btc
            m2 = mn2 * normal + mt2
            B2 = Bx * normal + ev_sol.Btc
            UR2 = SVector{8,T}(DR2, m2[1], m2[2], m2[3], eR2 - pt_sol - DR2, B2[1], B2[2], B2[3])
            flux = FR1 + SaR * (UR2 - UR1)
        end
    end

    all(isfinite, flux) || return _hlld_hll_fallback(UL, FL, UR, FR, lower_speed, upper_speed)
    return (; flux, lower_speed, upper_speed)
end

@inline function _hlld_flux_from_ev_axis(
    SL::T,
    SR::T,
    UL::SVector{8,T},
    FL::SVector{8,T},
    UR::SVector{8,T},
    FR::SVector{8,T},
    Bx::T,
    pt_sol::T,
    lower_speed::T,
    upper_speed::T,
    ev_sol,
    axis::Val{A},
) where {T,A}
    ev_sol.ok || return _hlld_hll_fallback(UL, FL, UR, FR, lower_speed, upper_speed)

    SaL, Sc, SaR = ev_sol.SaL, ev_sol.Sc, ev_sol.SaR
    if zero(T) <= SaL
        _, flux = _hlld_axis_star_state_flux(SL, UL, FL, Bx, pt_sol, ev_sol.sL, axis)
    elseif zero(T) >= SaR
        _, flux = _hlld_axis_star_state_flux(SR, UR, FR, Bx, pt_sol, ev_sol.sR, axis)
    elseif zero(T) <= Sc
        UL1, FL1 = _hlld_axis_star_state_flux(SL, UL, FL, Bx, pt_sol, ev_sol.sL, axis)
        dL = SaL - Sc
        if abs(dL) <= T(16) * eps(T) * (one(T) + abs(SaL) + abs(Sc))
            flux = FL1
        else
            vtBc = ev_sol.vtc1 * ev_sol.Btc1 + ev_sol.vtc2 * ev_sol.Btc2
            vBc = Sc * Bx + vtBc
            eL2 = (Bx * ev_sol.tAL - Bx * vBc) / dL
            DL2 = ev_sol.sL.D_star * (SaL - ev_sol.sL.vx) / dL
            (isfinite(eL2) && isfinite(DL2) && eL2 > zero(T) && DL2 > zero(T)) ||
                return _hlld_hll_fallback(UL, FL, UR, FR, lower_speed, upper_speed)
            mn2 = (eL2 - Bx * Bx) * Sc - Bx * vtBc
            mt1 = eL2 * ev_sol.vtc1 - vBc * ev_sol.Btc1
            mt2 = eL2 * ev_sol.vtc2 - vBc * ev_sol.Btc2
            m1, m2, m3 = _hlld_scatter_axis_vec(mn2, mt1, mt2, axis)
            b1, b2, b3 = _hlld_scatter_axis_vec(Bx, ev_sol.Btc1, ev_sol.Btc2, axis)
            UL2 = SVector{8,T}(DL2, m1, m2, m3, eL2 - pt_sol - DL2, b1, b2, b3)
            flux = FL1 + SaL * (UL2 - UL1)
        end
    else
        UR1, FR1 = _hlld_axis_star_state_flux(SR, UR, FR, Bx, pt_sol, ev_sol.sR, axis)
        dR = SaR - Sc
        if abs(dR) <= T(16) * eps(T) * (one(T) + abs(SaR) + abs(Sc))
            flux = FR1
        else
            vtBc = ev_sol.vtc1 * ev_sol.Btc1 + ev_sol.vtc2 * ev_sol.Btc2
            vBc = Sc * Bx + vtBc
            eR2 = (Bx * ev_sol.tAR - Bx * vBc) / dR
            DR2 = ev_sol.sR.D_star * (SaR - ev_sol.sR.vx) / dR
            (isfinite(eR2) && isfinite(DR2) && eR2 > zero(T) && DR2 > zero(T)) ||
                return _hlld_hll_fallback(UL, FL, UR, FR, lower_speed, upper_speed)
            mn2 = (eR2 - Bx * Bx) * Sc - Bx * vtBc
            mt1 = eR2 * ev_sol.vtc1 - vBc * ev_sol.Btc1
            mt2 = eR2 * ev_sol.vtc2 - vBc * ev_sol.Btc2
            m1, m2, m3 = _hlld_scatter_axis_vec(mn2, mt1, mt2, axis)
            b1, b2, b3 = _hlld_scatter_axis_vec(Bx, ev_sol.Btc1, ev_sol.Btc2, axis)
            UR2 = SVector{8,T}(DR2, m1, m2, m3, eR2 - pt_sol - DR2, b1, b2, b3)
            flux = FR1 + SaR * (UR2 - UR1)
        end
    end

    all(isfinite, flux) || return _hlld_hll_fallback(UL, FL, UR, FR, lower_speed, upper_speed)
    return (; flux, lower_speed, upper_speed)
end

"""
    _rmhd_hlld_face_nothrow(model::GammaLawRMHD{T}, left, right, normal) -> (; flux, lower_speed, upper_speed)

GPU device-safe, zero-allocation special-relativistic 5-wave HLLD Riemann solver
(Mignone, Ugliano & Bodo 2009). Smoothly reduces to the 2-state HLLC quadratic solver as
`Bn -> 0` and `B -> 0`, and safely falls back to `_rmhd_hll_face_nothrow` if no admissible
bracket, root, or intermediate state is found. Invalid primitive states or non-unit normals
propagate `NaN` fields matching `_rmhd_hll_face_nothrow`.
"""
function _rmhd_hlld_face_nothrow(
    model::GammaLawRMHD{T},
    left::SVector{8,T},
    right::SVector{8,T},
    normal::SVector{3,T},
) where {T}
    if !(all(isfinite, normal) && abs(sum(abs2, normal) - one(T)) <= T(16) * sqrt(eps(T)))
        nan_flux = _rmhd_nan_svector(SVector{8,T})
        return (; flux=nan_flux, lower_speed=T(NaN), upper_speed=T(NaN))
    end

    sL_init = _rmhd_state_flux_speeds_nothrow(model, left, normal)
    sR_init = _rmhd_state_flux_speeds_nothrow(model, right, normal)
    if !(sL_init.ok && sR_init.ok)
        nan_flux = _rmhd_nan_svector(SVector{8,T})
        return (; flux=nan_flux, lower_speed=T(NaN), upper_speed=T(NaN))
    end
    UL, FL = sL_init.U, sL_init.F
    UR, FR = sR_init.U, sR_init.F

    magnetic_left, magnetic_right = _magnetic_part(left), _magnetic_part(right)
    magnetic_scale = max(norm(magnetic_left), norm(magnetic_right))
    if !(abs(dot(magnetic_left - magnetic_right, normal)) <= T(64) * eps(T) * magnetic_scale)
        nan_flux = _rmhd_nan_svector(SVector{8,T})
        return (; flux=nan_flux, lower_speed=T(NaN), upper_speed=T(NaN))
    end

    SL = min(sL_init.lo_speed, sR_init.lo_speed)
    SR = max(sL_init.hi_speed, sR_init.hi_speed)
    lower_speed = min(zero(T), SL)
    upper_speed = max(zero(T), SR)

    if SL >= zero(T)
        return (; flux=FL, lower_speed, upper_speed)
    elseif SR <= zero(T)
        return (; flux=FR, lower_speed, upper_speed)
    elseif _hlld_sv8_equal(left, right)
        return (; flux=FL, lower_speed, upper_speed)
    end

    BnL = dot(magnetic_left, normal)
    BnR = dot(magnetic_right, normal)
    Bx = T(0.5) * (BnL + BnR)
    ptL = _hlld_total_pressure(left)
    ptR = _hlld_total_pressure(right)
    p_scale = max(ptL, ptR, floatmin(T))

    eps_cb = cbrt(eps(T))
    bx_tol = T(4) * eps_cb * eps_cb * sqrt(p_scale)
    if abs(Bx) <= bx_tol
        return _hllc_degenerate_bx0_nothrow(UL, FL, SL, UR, FR, SR, normal, Bx)
    end

    sgn = Bx >= zero(T) ? one(T) : -one(T)
    p_lo0 = min(ptL, ptR)
    p_hi0 = max(ptL, ptR)
    p_mid0 = T(0.5) * (p_lo0 + p_hi0)
    p_ref = max(p_mid0, p_scale, floatmin(T))
    jL = _hlld_side_jumps(SL, UL, FL, normal)
    jR = _hlld_side_jumps(SR, UR, FR, normal)

    ok_sol, pt_sol = _hlld_general_solve_pt(
        SL, SR, jL, jR, Bx, sgn, p_lo0, p_hi0, p_mid0, p_ref, p_scale,
    )
    ok_sol || return _hlld_hll_fallback(UL, FL, UR, FR, lower_speed, upper_speed)
    ev_sol = _hlld_eval_center_from_jumps(SL, SR, jL, jR, Bx, pt_sol)
    return _hlld_flux_from_ev_general(SL, SR, UL, FL, UR, FR, normal, Bx, pt_sol, lower_speed, upper_speed, ev_sol)
end

@inline function _hlld_scalar_hll_fallback(
    UL_b::T,
    FL_b::T,
    UR_b::T,
    FR_b::T,
    lower_speed::T,
    upper_speed::T,
) where {T}
    span = upper_speed - lower_speed
    (isfinite(span) && span > zero(T)) || return T(NaN)
    fb = (upper_speed * FL_b - lower_speed * FR_b + lower_speed * upper_speed * (UR_b - UL_b)) / span
    return isfinite(fb) ? fb : T(NaN)
end

@inline function _hllc_axis_bx0_core(SL::T, SR::T, jL, jR) where {T}
    z = zero(T)
    n = T(NaN)
    fail = (; ok=false, use_left=true, pt=n, Sc=n, D_star=n, e_star=n, Bt1=z, Bt2=z, vt1=z, vt2=z)
    a2 = SR - SL
    a1 = (jR.RE - jL.RE) + (SR * jL.Rmn - SL * jR.Rmn)
    a0 = jL.Rmn * jR.RE - jR.Rmn * jL.RE
    disc = a1 * a1 - T(4) * a2 * a0
    (isfinite(disc) && disc >= z && a2 > z) || return fail

    sdisc = sqrt(max(z, disc))
    denom2a = T(2) * a2
    r1 = (-a1 - sdisc) / denom2a
    r2 = (-a1 + sdisc) / denom2a
    if a1 >= z
        r2 = r1 != z ? (a0 / (a2 * r1)) : r2
    else
        r1 = r2 != z ? (a0 / (a2 * r2)) : r1
    end

    pt = n
    Sc = n
    neg_tol = -T(100) * eps(T) * max(abs(a1 / a2), sqrt(max(abs(a0 / a2), z)), floatmin(T))
    for cand in (r2, r1)
        (isfinite(cand) && cand >= neg_tol) || continue
        cand_pos = max(z, cand)
        aL = jL.RE + SL * cand_pos
        aR = jR.RE + SR * cand_pos
        (aL < z && aR > z) || continue
        vxL = (jL.Rmn + cand_pos) / aL
        vxR = (jR.Rmn + cand_pos) / aR
        sc_try = T(0.5) * (vxL + vxR)
        if isfinite(sc_try) && SL < sc_try && sc_try < SR
            pt = cand_pos
            Sc = sc_try
            break
        end
    end
    isfinite(pt) || return fail

    use_left = Sc >= z
    S, RD, RE, Rmn, Rmt1, Rmt2, RBt1, RBt2 = use_left ?
        (SL, jL.RD, jL.RE, jL.Rmn, jL.Rmt1, jL.Rmt2, jL.RBt1, jL.RBt2) :
        (SR, jR.RD, jR.RE, jR.Rmn, jR.Rmt1, jR.Rmt2, jR.RBt1, jR.RBt2)
    alpha = RE + S * pt
    beta = Rmn + pt
    kappa = S * alpha - beta
    RBB = RBt1 * RBt1 + RBt2 * RBt2
    RBm = RBt1 * Rmt1 + RBt2 * Rmt2
    Rmm = Rmt1 * Rmt1 + Rmt2 * Rmt2
    denom_kb = kappa - RBB
    e_scale = max(abs(alpha), abs(beta), floatmin(T))
    eps2 = eps(T) * eps(T)

    if RBB <= T(100) * eps2 * e_scale && Rmm <= T(100) * eps2 * e_scale * e_scale
        Bt1 = z; Bt2 = z; vt1 = z; vt2 = z
    else
        (abs(kappa) > eps(T) * abs(alpha) && abs(denom_kb) > eps(T) * max(abs(kappa), RBB, e_scale, floatmin(T))) ||
            return fail
        inv_k = alpha / kappa
        Bt1 = inv_k * RBt1
        Bt2 = inv_k * RBt2
        cB = RBm / denom_kb
        inv_a = one(T) / alpha
        vt1 = (Rmt1 + cB * RBt1) * inv_a
        vt2 = (Rmt2 + cB * RBt2) * inv_a
    end

    denom_Sv = S - Sc
    abs(denom_Sv) > eps(T) || return fail
    D_star = RD / denom_Sv
    e_star = alpha / denom_Sv
    v2 = Sc * Sc + (vt1 * vt1 + vt2 * vt2)
    (isfinite(e_star) && isfinite(D_star) && e_star > z && D_star > z && v2 < one(T)) || return fail
    return (; ok=true, use_left, pt, Sc, D_star, e_star, Bt1, Bt2, vt1, vt2)
end

@inline function _hllc_axis_bx0_induction(
    SL::T, SR::T, jL, jR,
    UL_b::T, FL_b::T, UR_b::T, FR_b::T,
    lower_speed::T, upper_speed::T,
    ::Val{BIdx},
) where {T,BIdx}
    c = _hllc_axis_bx0_core(SL, SR, jL, jR)
    c.ok || return _hlld_scalar_hll_fallback(UL_b, FL_b, UR_b, FR_b, lower_speed, upper_speed)
    Bt_b = BIdx == 1 ? c.Bt1 : c.Bt2
    fb = c.use_left ? (FL_b + SL * (Bt_b - UL_b)) : (FR_b + SR * (Bt_b - UR_b))
    return isfinite(fb) ? fb : _hlld_scalar_hll_fallback(UL_b, FL_b, UR_b, FR_b, lower_speed, upper_speed)
end

@inline function _hllc_axis_bx0_face(
    model::GammaLawRMHD{T},
    left::SVector{8,T},
    right::SVector{8,T},
    normal::SVector{3,T},
    SL::T, SR::T, jL, jR, Bx::T,
    lower_speed::T, upper_speed::T,
    axis::Val{A},
) where {T,A}
    c = _hllc_axis_bx0_core(SL, SR, jL, jR)
    if !c.ok
        sL2 = _rmhd_state_flux_only_nothrow(model, left, normal)
        sR2 = _rmhd_state_flux_only_nothrow(model, right, normal)
        return _hlld_hll_fallback(sL2.U, sL2.F, sR2.U, sR2.F, lower_speed, upper_speed)
    end
    side = c.use_left ? _rmhd_state_flux_only_nothrow(model, left, normal) : _rmhd_state_flux_only_nothrow(model, right, normal)
    S = c.use_left ? SL : SR
    vB = c.vt1 * c.Bt1 + c.vt2 * c.Bt2
    mn_star = c.e_star * c.Sc
    mt1_star = c.e_star * c.vt1 - vB * c.Bt1
    mt2_star = c.e_star * c.vt2 - vB * c.Bt2
    m1, m2, m3 = _hlld_scatter_axis_vec(mn_star, mt1_star, mt2_star, axis)
    b1, b2, b3 = _hlld_scatter_axis_vec(Bx, c.Bt1, c.Bt2, axis)
    tau_star = c.e_star - c.pt - c.D_star
    U_star = SVector{8,T}(c.D_star, m1, m2, m3, tau_star, b1, b2, b3)
    flux = side.F + S * (U_star - side.U)
    if !all(isfinite, flux)
        sL2 = _rmhd_state_flux_only_nothrow(model, left, normal)
        sR2 = _rmhd_state_flux_only_nothrow(model, right, normal)
        return _hlld_hll_fallback(sL2.U, sL2.F, sR2.U, sR2.F, lower_speed, upper_speed)
    end
    return (; flux, lower_speed, upper_speed)
end

@inline function _hlld_flux_from_ev_axis_side(
    S::T,
    U::SVector{8,T},
    F::SVector{8,T},
    Bx::T,
    pt_sol::T,
    ev_sol,
    axis::Val{A},
    ::Val{UseLeft},
) where {T,A,UseLeft}
    SaL, Sc, SaR = ev_sol.SaL, ev_sol.Sc, ev_sol.SaR
    if UseLeft
        UL1, FL1 = _hlld_axis_star_state_flux(S, U, F, Bx, pt_sol, ev_sol.sL, axis)
        if zero(T) <= SaL
            flux = FL1
        else
            dL = SaL - Sc
            if abs(dL) <= T(16) * eps(T) * (one(T) + abs(SaL) + abs(Sc))
                flux = FL1
            else
                vtBc = ev_sol.vtc1 * ev_sol.Btc1 + ev_sol.vtc2 * ev_sol.Btc2
                vBc = Sc * Bx + vtBc
                eL2 = (Bx * ev_sol.tAL - Bx * vBc) / dL
                DL2 = ev_sol.sL.D_star * (SaL - ev_sol.sL.vx) / dL
                (isfinite(eL2) && isfinite(DL2) && eL2 > zero(T) && DL2 > zero(T)) ||
                    return false, _rmhd_nan_svector(SVector{8,T})
                mn2 = (eL2 - Bx * Bx) * Sc - Bx * vtBc
                mt1 = eL2 * ev_sol.vtc1 - vBc * ev_sol.Btc1
                mt2 = eL2 * ev_sol.vtc2 - vBc * ev_sol.Btc2
                m1, m2, m3 = _hlld_scatter_axis_vec(mn2, mt1, mt2, axis)
                b1, b2, b3 = _hlld_scatter_axis_vec(Bx, ev_sol.Btc1, ev_sol.Btc2, axis)
                UL2 = SVector{8,T}(DL2, m1, m2, m3, eL2 - pt_sol - DL2, b1, b2, b3)
                flux = FL1 + SaL * (UL2 - UL1)
            end
        end
    else
        UR1, FR1 = _hlld_axis_star_state_flux(S, U, F, Bx, pt_sol, ev_sol.sR, axis)
        if zero(T) >= SaR
            flux = FR1
        else
            dR = SaR - Sc
            if abs(dR) <= T(16) * eps(T) * (one(T) + abs(SaR) + abs(Sc))
                flux = FR1
            else
                vtBc = ev_sol.vtc1 * ev_sol.Btc1 + ev_sol.vtc2 * ev_sol.Btc2
                vBc = Sc * Bx + vtBc
                eR2 = (Bx * ev_sol.tAR - Bx * vBc) / dR
                DR2 = ev_sol.sR.D_star * (SaR - ev_sol.sR.vx) / dR
                (isfinite(eR2) && isfinite(DR2) && eR2 > zero(T) && DR2 > zero(T)) ||
                    return false, _rmhd_nan_svector(SVector{8,T})
                mn2 = (eR2 - Bx * Bx) * Sc - Bx * vtBc
                mt1 = eR2 * ev_sol.vtc1 - vBc * ev_sol.Btc1
                mt2 = eR2 * ev_sol.vtc2 - vBc * ev_sol.Btc2
                m1, m2, m3 = _hlld_scatter_axis_vec(mn2, mt1, mt2, axis)
                b1, b2, b3 = _hlld_scatter_axis_vec(Bx, ev_sol.Btc1, ev_sol.Btc2, axis)
                UR2 = SVector{8,T}(DR2, m1, m2, m3, eR2 - pt_sol - DR2, b1, b2, b3)
                flux = FR1 + SaR * (UR2 - UR1)
            end
        end
    end
    return all(isfinite, flux), flux
end

@inline function _rmhd_hlld_axis_face_nothrow(
    model::GammaLawRMHD{T},
    left::SVector{8,T},
    right::SVector{8,T},
    axis::Val{A},
) where {T,A}
    normal = SVector{3,T}(ntuple(d -> T(d == A), Val(3)))
    sL_init = _rmhd_state_flux_speeds_nothrow(model, left, normal)
    sR_init = _rmhd_state_flux_speeds_nothrow(model, right, normal)
    if !(sL_init.ok && sR_init.ok)
        nan_flux = _rmhd_nan_svector(SVector{8,T})
        return (; flux=nan_flux, lower_speed=T(NaN), upper_speed=T(NaN))
    end

    magnetic_left, magnetic_right = _magnetic_part(left), _magnetic_part(right)
    magnetic_scale = max(norm(magnetic_left), norm(magnetic_right))
    if !(abs(left[5 + A] - right[5 + A]) <= T(64) * eps(T) * magnetic_scale)
        nan_flux = _rmhd_nan_svector(SVector{8,T})
        return (; flux=nan_flux, lower_speed=T(NaN), upper_speed=T(NaN))
    end

    SL = min(sL_init.lo_speed, sR_init.lo_speed)
    SR = max(sL_init.hi_speed, sR_init.hi_speed)
    lower_speed = min(zero(T), SL)
    upper_speed = max(zero(T), SR)

    if SL >= zero(T)
        return (; flux=sL_init.F, lower_speed, upper_speed)
    elseif SR <= zero(T)
        return (; flux=sR_init.F, lower_speed, upper_speed)
    elseif _hlld_sv8_equal(left, right)
        return (; flux=sL_init.F, lower_speed, upper_speed)
    end

    Bx = T(0.5) * (left[5 + A] + right[5 + A])
    ptL = _hlld_total_pressure(left)
    ptR = _hlld_total_pressure(right)
    p_scale = max(ptL, ptR, floatmin(T))
    jL = _hlld_axis_side_jumps(SL, sL_init.U, sL_init.F, axis)
    jR = _hlld_axis_side_jumps(SR, sR_init.U, sR_init.F, axis)

    eps_cb = cbrt(eps(T))
    bx_tol = T(4) * eps_cb * eps_cb * sqrt(p_scale)
    if abs(Bx) <= bx_tol
        return _hllc_axis_bx0_face(model, left, right, normal, SL, SR, jL, jR, Bx, lower_speed, upper_speed, axis)
    end

    sgn = Bx >= zero(T) ? one(T) : -one(T)
    p_lo0 = min(ptL, ptR)
    p_hi0 = max(ptL, ptR)
    p_mid0 = T(0.5) * (p_lo0 + p_hi0)
    p_ref = max(p_mid0, p_scale, floatmin(T))

    ok_sol, pt_sol = _hlld_axis_solve_pt(
        SL, SR, jL, jR, Bx, sgn, p_lo0, p_hi0, p_mid0, p_ref, p_scale,
    )
    if ok_sol
        ev_sol = _hlld_axis_eval_center(SL, SR, jL, jR, Bx, pt_sol)
        if ev_sol.ok
            use_left = (zero(T) <= ev_sol.SaL) || (zero(T) < ev_sol.SaR && zero(T) <= ev_sol.Sc)
            if use_left
                side = _rmhd_state_flux_only_nothrow(model, left, normal)
                ok_f, flux = _hlld_flux_from_ev_axis_side(SL, side.U, side.F, Bx, pt_sol, ev_sol, axis, Val(true))
                ok_f && return (; flux, lower_speed, upper_speed)
            else
                side = _rmhd_state_flux_only_nothrow(model, right, normal)
                ok_f, flux = _hlld_flux_from_ev_axis_side(SR, side.U, side.F, Bx, pt_sol, ev_sol, axis, Val(false))
                ok_f && return (; flux, lower_speed, upper_speed)
            end
        end
    end
    sL2 = _rmhd_state_flux_only_nothrow(model, left, normal)
    sR2 = _rmhd_state_flux_only_nothrow(model, right, normal)
    return _hlld_hll_fallback(sL2.U, sL2.F, sR2.U, sR2.F, lower_speed, upper_speed)
end

@inline function _rmhd_hlld_axis_induction_nothrow(
    model::GammaLawRMHD{T},
    left::SVector{8,T},
    right::SVector{8,T},
    axis::Val{A},
    ::Val{B},
) where {T,A,B}
    if B == A
        return _rmhd_hlld_axis_face_nothrow(model, left, right, axis).flux[5 + B]
    end
    normal = SVector{3,T}(ntuple(d -> T(d == A), Val(3)))
    sL_init = _rmhd_state_flux_speeds_nothrow(model, left, normal)
    sR_init = _rmhd_state_flux_speeds_nothrow(model, right, normal)
    (sL_init.ok && sR_init.ok) || return T(NaN)

    magnetic_left, magnetic_right = _magnetic_part(left), _magnetic_part(right)
    magnetic_scale = max(norm(magnetic_left), norm(magnetic_right))
    abs(left[5 + A] - right[5 + A]) <= T(64) * eps(T) * magnetic_scale || return T(NaN)

    SL = min(sL_init.lo_speed, sR_init.lo_speed)
    SR = max(sL_init.hi_speed, sR_init.hi_speed)
    lower_speed = min(zero(T), SL)
    upper_speed = max(zero(T), SR)
    UL_b = sL_init.U[5 + B]
    FL_b = sL_init.F[5 + B]
    UR_b = sR_init.U[5 + B]
    FR_b = sR_init.F[5 + B]

    SL >= zero(T) && return FL_b
    SR <= zero(T) && return FR_b
    _hlld_sv8_equal(left, right) && return FL_b

    Bx = T(0.5) * (left[5 + A] + right[5 + A])
    ptL = _hlld_total_pressure(left)
    ptR = _hlld_total_pressure(right)
    p_scale = max(ptL, ptR, floatmin(T))
    jL = _hlld_axis_side_jumps(SL, sL_init.U, sL_init.F, axis)
    jR = _hlld_axis_side_jumps(SR, sR_init.U, sR_init.F, axis)

    t1 = mod1(A + 1, 3)
    bidx = B == t1 ? Val(1) : Val(2)

    eps_cb = cbrt(eps(T))
    bx_tol = T(4) * eps_cb * eps_cb * sqrt(p_scale)
    if abs(Bx) <= bx_tol
        return _hllc_axis_bx0_induction(SL, SR, jL, jR, UL_b, FL_b, UR_b, FR_b, lower_speed, upper_speed, bidx)
    end

    sgn = Bx >= zero(T) ? one(T) : -one(T)
    p_lo0 = min(ptL, ptR)
    p_hi0 = max(ptL, ptR)
    p_mid0 = T(0.5) * (p_lo0 + p_hi0)
    p_ref = max(p_mid0, p_scale, floatmin(T))

    ok_sol, pt_sol = _hlld_axis_solve_pt(
        SL, SR, jL, jR, Bx, sgn, p_lo0, p_hi0, p_mid0, p_ref, p_scale,
    )
    ok_sol || return _hlld_scalar_hll_fallback(UL_b, FL_b, UR_b, FR_b, lower_speed, upper_speed)

    ev_sol = _hlld_axis_eval_center(SL, SR, jL, jR, Bx, pt_sol)
    ev_sol.ok || return _hlld_scalar_hll_fallback(UL_b, FL_b, UR_b, FR_b, lower_speed, upper_speed)

    SaL, Sc, SaR = ev_sol.SaL, ev_sol.Sc, ev_sol.SaR
    is_t1 = B == t1
    BtL_b = is_t1 ? ev_sol.sL.Bt1 : ev_sol.sL.Bt2
    BtR_b = is_t1 ? ev_sol.sR.Bt1 : ev_sol.sR.Bt2
    Btc_b = is_t1 ? ev_sol.Btc1 : ev_sol.Btc2

    fb = if zero(T) <= SaL
        FL_b + SL * (BtL_b - UL_b)
    elseif zero(T) >= SaR
        FR_b + SR * (BtR_b - UR_b)
    elseif zero(T) <= Sc
        FL1_b = FL_b + SL * (BtL_b - UL_b)
        dL = SaL - Sc
        if abs(dL) <= T(16) * eps(T) * (one(T) + abs(SaL) + abs(Sc))
            FL1_b
        else
            vtBc = ev_sol.vtc1 * ev_sol.Btc1 + ev_sol.vtc2 * ev_sol.Btc2
            vBc = Sc * Bx + vtBc
            eL2 = (Bx * ev_sol.tAL - Bx * vBc) / dL
            DL2 = ev_sol.sL.D_star * (SaL - ev_sol.sL.vx) / dL
            (isfinite(eL2) && isfinite(DL2) && eL2 > zero(T) && DL2 > zero(T)) ||
                return _hlld_scalar_hll_fallback(UL_b, FL_b, UR_b, FR_b, lower_speed, upper_speed)
            FL1_b + SaL * (Btc_b - BtL_b)
        end
    else
        FR1_b = FR_b + SR * (BtR_b - UR_b)
        dR = SaR - Sc
        if abs(dR) <= T(16) * eps(T) * (one(T) + abs(SaR) + abs(Sc))
            FR1_b
        else
            vtBc = ev_sol.vtc1 * ev_sol.Btc1 + ev_sol.vtc2 * ev_sol.Btc2
            vBc = Sc * Bx + vtBc
            eR2 = (Bx * ev_sol.tAR - Bx * vBc) / dR
            DR2 = ev_sol.sR.D_star * (SaR - ev_sol.sR.vx) / dR
            (isfinite(eR2) && isfinite(DR2) && eR2 > zero(T) && DR2 > zero(T)) ||
                return _hlld_scalar_hll_fallback(UL_b, FL_b, UR_b, FR_b, lower_speed, upper_speed)
            FR1_b + SaR * (Btc_b - BtR_b)
        end
    end
    return isfinite(fb) ? fb : _hlld_scalar_hll_fallback(UL_b, FL_b, UR_b, FR_b, lower_speed, upper_speed)
end

@inline function _rmhd_hlld_face(
    model::GammaLawRMHD{T},
    left::SVector{8,T},
    right::SVector{8,T},
    normal::SVector{3,T},
) where {T}
    _check_unit_normal(normal)
    primitive_is_admissible(model, left) || throw(DomainError(left, "invalid left RMHD primitive state"))
    primitive_is_admissible(model, right) || throw(DomainError(right, "invalid right RMHD primitive state"))
    magnetic_left, magnetic_right = _magnetic_part(left), _magnetic_part(right)
    magnetic_scale = max(norm(magnetic_left), norm(magnetic_right))
    abs(dot(magnetic_left - magnetic_right, normal)) <= T(64) * eps(T) * magnetic_scale ||
        throw(ArgumentError("RMHD Riemann states must share the face-normal magnetic field"))
    result = _rmhd_hlld_face_nothrow(model, left, right, normal)
    all(isfinite, result.flux) && isfinite(result.lower_speed) && isfinite(result.upper_speed) ||
        throw(DomainError((left, right), "non-finite RMHD HLLD flux"))
    return result
end

"""
    hlld_flux(model::GammaLawRMHD{T}, left::SVector{8,T}, right::SVector{8,T}, normal::SVector{3,T}) -> SVector{8,T}

Special-relativistic 5-wave HLLD numerical interface flux for ideal RMHD (`c = 1`).
"""
@inline hlld_flux(
    model::GammaLawRMHD{T},
    left::SVector{8,T},
    right::SVector{8,T},
    normal::SVector{3,T},
) where {T} = _rmhd_hlld_face(model, left, right, normal).flux
