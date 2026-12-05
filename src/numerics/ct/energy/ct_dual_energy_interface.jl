# Dual-energy pressure selection at reconstructed CT interfaces.

# ─── Dual-energy interface-state helper (default OFF; standalone guard) ───
# §8.24: the flux reconstruction computes the interface pressure from the RAW
# eint = U5-K-M(B0+b) while the dual recovery uses the directly-evolved
# rho_e_aux.  When CT_DUAL_ENERGY_INTERFACE_STATE is on, the directional
# conservative and primitive reconstruction kernels rebuild
# the degenerate interface total energy so the flux sees the SAME eint
# representation as the recovery.  Production defines the const first; the
# standalone guard keeps direct test includes working.
if !@isdefined(CT_DUAL_ENERGY_INTERFACE_STATE)
    const CT_DUAL_ENERGY_INTERFACE_STATE::Bool = false
end
if !@isdefined(CT_DUAL_E_CONDITION_ENTER)
    const CT_DUAL_E_CONDITION_ENTER::FT = FT(0.05)
end

@inline function _ct_dual_energy_interface_terms(
    st::SVector{N,FT}, bg::SVector{3,FT},
) where {N,FT}
    half = one(FT) / FT(2)
    inv_rho = one(FT) / st[1]
    u = st[2] * inv_rho
    v = st[3] * inv_rho
    w = st[4] * inv_rho
    kinetic = half * st[1] * (u * u + v * v + w * w)
    bx = st[6] - bg[1]
    by = st[7] - bg[2]
    bz = st[8] - bg[3]
    b2 = bx * bx + by * by + bz * bz
    bg2 = bg[1] * bg[1] + bg[2] * bg[2] + bg[3] * bg[3]
    bg_dot_b = bg[1] * bx + bg[2] * by + bg[3] * bz
    m_total = (half * bg2 + bg_dot_b + half * b2) * INV_MU0_SI
    eint_raw = st[5] - kinetic - m_total
    return kinetic, m_total, eint_raw
end

# Rebuild `st`'s total energy from the auxiliary internal energy when the raw
# interface eint falls below the recovery's low-beta criterion.  `st` is the
# post-split conservative interface state (B components = TOTAL B0+b, exactly
# what ct_background_split_interface_states returns), `bg` = face background
# B0 (zero when the split is inactive, making this the plain non-split case).
# The criterion and the recovered energy mirror
# `_structured_raw_thermodynamics` (structured_divergence.jl) under
# CT_DUAL_INTERNAL_ENERGY:  eint_raw < CT_DUAL_E_CONDITION_ENTER*(K+M_total).
@inline function _ct_dual_energy_interface_state(
    st::SVector{N,FT}, bg::SVector{3,FT}, rho_e_aux_cell::FT, rho_cell::FT,
) where {N,FT}
    kinetic, m_total, eint_raw = _ct_dual_energy_interface_terms(st, bg)
    if isfinite(st[5]) && isfinite(eint_raw) &&
       eint_raw < CT_DUAL_E_CONDITION_ENTER * max(kinetic + m_total, eps(FT))
        return setindex(
            st,
            kinetic + m_total +
            ct_carrier_pressure_candidate(rho_e_aux_cell, rho_cell, γ, eint_raw),
            5,
        )
    end
    return st
end

"""
    _ct_dual_energy_interface_state_and_pressure(st, bg, rho_e_aux_cell, rho_cell, prescribed_p)

Rebuild both conservative total energy `st[5]` and the matching Riemann solver
`prescribed_p` from `rho_e_aux_cell` when the interface state falls in the
low-beta regime, keeping HLLD/HLL pressures synchronized with `st[5]`.
"""
@inline function _ct_dual_energy_interface_state_and_pressure(
    st::SVector{N,FT}, bg::SVector{3,FT}, rho_e_aux_cell::FT, rho_cell::FT,
    prescribed_p::FT,
) where {N,FT}
    kinetic, m_total, eint_raw = _ct_dual_energy_interface_terms(st, bg)
    gamma_m1 = FT(γ) - one(FT)
    primary_eint = prescribed_p / gamma_m1
    if isfinite(st[5]) && isfinite(eint_raw) && isfinite(primary_eint) &&
       min(eint_raw, primary_eint) <
       CT_DUAL_E_CONDITION_ENTER * max(kinetic + m_total, eps(FT))
        eint_used = ct_carrier_pressure_candidate(
            rho_e_aux_cell, rho_cell, γ, primary_eint,
        )
        return (
            setindex(st, kinetic + m_total + eint_used, 5),
            gamma_m1 * eint_used,
        )
    end
    return (st, prescribed_p)
end
