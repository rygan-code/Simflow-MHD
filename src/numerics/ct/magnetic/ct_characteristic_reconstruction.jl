# Characteristic CT face states, HLLD fluxes and WENO7 caches.

if !isdefined(@__MODULE__, Symbol("@_rocm_nounroll"))
    macro _rocm_nounroll(ex)
        if isdefined(__module__, :USE_ROCM) && getfield(__module__, :USE_ROCM) === true
            if Meta.isexpr(ex, (:for, :while)) && Meta.isexpr(ex.args[2], :block)
                body = Expr(:block, ex.args[2].args..., Expr(:loopinfo, (Symbol("llvm.loop.unroll.disable"),)))
                return esc(Expr(ex.head, ex.args[1], body))
            end
        end
        return esc(ex)
    end
end

@inline function _ct_record_characteristic_recovery!(
    pos_meta, recovery_mode::Int32,
)
    pos_meta === nothing && return nothing
    if recovery_mode == Int32(2)
        ct_record_fallback!(pos_meta,CT_POS_CHARACTERISTIC_LIMIT_COUNT)
    elseif recovery_mode == Int32(3)
        ct_record_fallback!(pos_meta, CT_POS_WENO_TO_PLM_COUNT)
    elseif recovery_mode >= Int32(4)
        ct_record_fallback!(pos_meta, CT_POS_PLM_TO_FIRST_COUNT)
    end
    return nothing
end

@inline function _ct_finalize_characteristic_state!(
    states, fi, fj, fk, primitive_state, nx, ny, nz, face_bn,
    direction::Int32, side::Int32, i, j, k, pos_meta, pos_values,
    magnetic=nothing,
)
    state = magnetic === nothing ?
        ct_primitive_to_conservative(
            primitive_state, nx, ny, nz, face_bn, FT(γ),
        ) :
        ct_primitive_to_conservative_with_magnetic(
            primitive_state, magnetic, nx, ny, nz, face_bn, FT(γ),
        )
    reconstructed_pressure = primitive_state[5]
    ct_record_state_with_pressure_if_invalid!(
        pos_meta, pos_values, CT_POS_SITE_RECONSTRUCTED,
        direction, side, i, j, k, state, face_bn,
        reconstructed_pressure,
        SVector{7,FT}(
            FT(1), primitive_state[1], primitive_state[5],
            primitive_state[6], primitive_state[7], primitive_state[8],
            primitive_state[9],
        ),
    )
    # Both primitive-to-conservative constructors above already impose the
    # authoritative CT face-normal field.  Record HLLD admissibility against
    # the independently reconstructed pressure, then carry that pressure in
    # the unused temporary CT psi slot until the flux kernel consumes it.
    ct_record_state_with_pressure_if_invalid!(
        pos_meta, pos_values, CT_POS_SITE_HLLD_INPUT,
        direction, side, i, j, k, state, face_bn,
        reconstructed_pressure,
    )
    carrier = ct_hlld_pack_pressure_carrier(state,reconstructed_pressure)
    @inbounds for n = 1:9
        states[fi, fj, fk, n] = carrier[n]
    end
    return
end

"""
EM energy density carried by the applied HLLD face flux.

HLLD exposes no EM decomposition, so the eigen production path used to leave
the capture untouched and FOFC's single replace became the only writer for the
rest of the run.  This helper restores coverage.

SCOPE -- this is a CONVENTION, not a property of HLLD.  HLLD does not publish
an internal EM/hydro split, so nothing here reproduces one.  What is defined is
the EM scalar triple the capture contract consumes (see `ct_em_flux_capture.jl`:
the production term is read from the `total` slot).  The induction split is
deliberately left at zero because the capture carries no induction channel, so
`induction_diss` is not computed here.

PROVENANCE -- the two primitives and the assembly order are shared with the
Rusanov AUDIT branch (`MHD_Rusanov_Flux` in `riemann_solvers.jl`):
`mhd_physical_em_flux` per side, combined by `mhd_combine_em_flux` with the
same magnetic-jump dissipation weight.  Two couplings keep that shared origin
honest rather than merely nominal:

  * `lambda_max` uses the authoritative fast-magnetosonic estimate
    (`mhd_fast_magnetosonic_speed_squared`) -- the SAME expression
    `MHD_Rusanov_Flux` / `MHD_HLLE_Flux` use -- so the dissipation weight is
    calibrated to the solver's own wave speed.  The previous
    `sqrt(abs(pt/rho))` stand-in omitted the adiabatic index gamma, carried only
    half the Alfven term, and dropped the angle-dependent anisotropy term
    entirely; in the magnetically dominated limit it under-estimated `lambda_max`
    by about sqrt(2).  It was algebraically Rusanov-shaped but NOT numerically
    the Rusanov weight, and is gone.

The background split-flux correction itself is applied by the caller, to the EM
channel, using the same public helper it applies to the transported flux.  See
`_ct_hlld_flux_from_interface_states!`.
"""
@inline function ct_hlld_em_capture_energy(
    left_state, right_state, pL, pR, nx, ny, nz, ch_glm, background,
    gamma=FT(γ),
)
    ρL = left_state[1]; inv_ρL = one(ρL) / ρL
    uL = left_state[2]*inv_ρL; vL = left_state[3]*inv_ρL; wL = left_state[4]*inv_ρL
    BxL = left_state[6]; ByL = left_state[7]; BzL = left_state[8]
    B2L = BxL*BxL + ByL*ByL + BzL*BzL
    ρR = right_state[1]; inv_ρR = one(ρR) / ρR
    uR = right_state[2]*inv_ρR; vR = right_state[3]*inv_ρR; wR = right_state[4]*inv_ρR
    BxR = right_state[6]; ByR = right_state[7]; BzR = right_state[8]
    B2R = BxR*BxR + ByR*ByR + BzR*BzR
    qnL = uL*nx + vL*ny + wL*nz
    qnR = uR*nx + vR*ny + wR*nz
    # Authoritative fast magnetosonic speed, identical to the Rusanov / HLLE
    # branches.  Do not reintroduce a local approximation here: the dissipation
    # weight is only meaningful if it shares the solver's wave speed.
    cfL = sqrt(mhd_fast_magnetosonic_speed_squared(
        ρL, pL, BxL, ByL, BzL, nx, ny, nz, gamma,
    ))
    cfR = sqrt(mhd_fast_magnetosonic_speed_squared(
        ρR, pR, BxR, ByR, BzR, nx, ny, nz, gamma,
    ))
    λ_max = max(abs(qnL) + cfL, abs(qnR) + cfR, ch_glm)
    emL = mhd_physical_em_flux(
        uL, vL, wL, BxL, ByL, BzL, nx, ny, nz, INV_MU0_SI,
    )
    emR = mhd_physical_em_flux(
        uR, vR, wR, BxR, ByR, BzR, nx, ny, nz, INV_MU0_SI,
    )
    magnetic_jump = FT(0.5)*INV_MU0_SI*(B2R - B2L)
    # Real central/dissipative semantics, matching the Rusanov AUDIT branch.
    # `energy_central + energy_diss` reproduces the previous single return value
    # bit for bit under the same λ_max; only the λ_max change above moves it.
    return mhd_combine_em_flux(
        FT(0.5), emL, FT(0.5), emR,
        energy_diss=-FT(0.5)*λ_max*magnetic_jump,
    )
end

"""
Area-scaled `(total, central, dissipative)` EM triple for the capture buffer.

`total` is the EM energy that is actually transported across this face.  When a
split background is active, the applied flux carries the background
Maxwell-stress correction, so the capture must carry the same correction on its
EM channel -- otherwise it would keep reporting the pre-correction estimate
while a different EM energy is transported.  Both sides go through the SAME
public `apply_background_split_flux_correction!` helper, so the agreement is
structural rather than a duplicated formula that could drift.  The correction
is a closed form, so evaluating it twice costs a few flops; that is deliberate.

`dissipative` is the residual `total - central`.  With no background it is
exactly the Rusanov magnetic-jump dissipation.  On a background face it also
carries the frozen-field Maxwell-stress one-way term, because the capture
contract has no separate slot for it.

`total == central + dissipative` holds exactly by construction, which is the
invariant the capture contract relies on (see `ct_em_flux_capture.jl`).
"""
@inline function _ct_hlld_em_capture_channels(
    left_state, right_state, pL, pR, nx, ny, nz, ch_glm, background, area,
)
    em = ct_hlld_em_capture_energy(
        left_state, right_state, pL, pR, nx, ny, nz, ch_glm, background,
    )
    em_vector = mhd_em_flux_vector(em, Val(9))
    if background !== nothing
        em_vector = apply_background_split_flux_correction!(
            em_vector, background, nx, ny, nz,
            _ct_face_velocity(left_state,right_state),
        )
    end
    em_total = em_vector[5]
    em_central = em.energy_central
    return em_total*area, em_central*area, (em_total - em_central)*area
end

@inline function _ct_hlld_flux_from_interface_states!(
    left_states, right_states, flux, rho_sum,
    fi, fj, fk, nx, ny, nz, area, ch_glm, pos_meta,
    background=nothing, em_capture=nothing,
)
    left_carrier = SVector{9,FT}(
        ntuple(n -> @inbounds(left_states[fi, fj, fk, n]), Val(9)),
    )
    right_carrier = SVector{9,FT}(
        ntuple(n -> @inbounds(right_states[fi, fj, fk, n]), Val(9)),
    )
    left_state,left_pressure =
        ct_hlld_unpack_pressure_carrier(left_carrier)
    right_state,right_pressure =
        ct_hlld_unpack_pressure_carrier(right_carrier)
    flux_value=HLLD_Flux(
        left_state,right_state,nx,ny,nz,ch_glm,pos_meta,
        background,Val(false),(left_pressure,right_pressure),
    )
    if background !== nothing
        flux_value = apply_background_split_flux_correction!(
            flux_value,background,nx,ny,nz,
            _ct_face_velocity(left_state,right_state),
        )
    end
    @inbounds rho_sum[fi, fj, fk] = left_state[1] + right_state[1]
    @inbounds for n = 1:9
        flux[fi, fj, fk, n] = flux_value[n] * area
    end
    # A-alpha: restore EM capture coverage on the eigen production path.  The
    # write is the LAST thing this kernel does, and FOFC replace/scale run later
    # in the task graph, so a flagged face is still owned by FOFC.  With
    # `em_capture === nothing` (capture off) the block is skipped entirely and
    # the emitted code is unchanged.
    if em_capture !== nothing
        em_total, em_central, em_diss = _ct_hlld_em_capture_channels(
            left_state, right_state, left_pressure, right_pressure,
            nx, ny, nz, ch_glm, background, area,
        )
        @inbounds _ct_em_capture_write!(
            em_capture, fi, fj, fk, em_total, em_central, em_diss,
        )
    end
    return flux_value, left_state[1] + right_state[1]
end

@inline function _ct_mask_level(value)
    if !isfinite(value) ||
       value >= typeof(value)(CT_TROUBLED_MAGNETIC_STRONG)
        return CT_TROUBLED_MAGNETIC_STRONG
    elseif value >= typeof(value)(CT_TROUBLED_STRONG)
        return CT_TROUBLED_STRONG
    elseif value >= typeof(value)(CT_TROUBLED_RECOVERABLE)
        return CT_TROUBLED_RECOVERABLE
    end
    return CT_TROUBLED_SMOOTH
end

@inline function ct_face_troubled_level(
    ::Nothing,i,j,k,::Val{DIRECTION},
) where {DIRECTION}
    return CT_TROUBLED_SMOOTH
end

@inline function ct_face_troubled_level(
    sensor,i,j,k,::Val{DIRECTION},
) where {DIRECTION}
    di=DIRECTION == 1 ? Int32(1) : Int32(0)
    dj=DIRECTION == 2 ? Int32(1) : Int32(0)
    dk=DIRECTION == 3 ? Int32(1) : Int32(0)
    @inbounds left=sensor[i,j,k]
    @inbounds right=sensor[i+di,j+dj,k+dk]
    (!isfinite(left) || !isfinite(right)) &&
        return CT_TROUBLED_MAGNETIC_STRONG
    adjacent_level=_ct_mask_level(max(left,right))
    adjacent_level >= CT_TROUBLED_MAGNETIC_STRONG &&
        return CT_TROUBLED_MAGNETIC_STRONG
    adjacent_level >= CT_TROUBLED_STRONG && return CT_TROUBLED_STRONG
    support_is_troubled=adjacent_level >= CT_TROUBLED_RECOVERABLE
    # Union of the left and right WENO7 supports at this face. Keeping this
    # dilation normal to the face prevents a shock from affecting unrelated
    # tangential rows. Either troubled category selects characteristic AO;
    # only an actually inadmissible candidate may trigger further recovery.
    n1 = size(sensor, 1) % Int32
    n2 = size(sensor, 2) % Int32
    n3 = size(sensor, 3) % Int32
    for offset in Int32(-3):Int32(4)
        ii_s = i + offset*di
        jj_s = j + offset*dj
        kk_s = k + offset*dk
        (Int32(1) <= ii_s <= n1 && Int32(1) <= jj_s <= n2 && Int32(1) <= kk_s <= n3) || continue
        @inbounds sample = sensor[ii_s, jj_s, kk_s]
        if !isfinite(sample) ||
           _ct_mask_level(sample) >= CT_TROUBLED_RECOVERABLE
            support_is_troubled=true
        end
    end
    return support_is_troubled ?
        CT_TROUBLED_RECOVERABLE : CT_TROUBLED_SMOOTH
end

@inline function _ct_reconstruction_owner_index(index, extent, periodic::Bool)
    lower = Int32(NG) + Int32(1)
    upper = Int32(extent) + Int32(NG)
    lower <= index <= upper && return index
    if periodic
        return lower + mod(index-lower, Int32(extent))
    end
    return clamp(index, lower, upper)
end

@inline function _ct_char_is_interior_trace(
    i, j, k, nxp, nyp, nzp, ::Val{DIRECTION}, ::Val{SIDE},
    compact_periodic_normal::Bool=false,
) where {DIRECTION,SIDE}
    oi = DIRECTION == 1 && SIDE == 2 ? i + Int32(1) : i
    oj = DIRECTION == 2 && SIDE == 2 ? j + Int32(1) : j
    ok = DIRECTION == 3 && SIDE == 2 ? k + Int32(1) : k
    in_i = (compact_periodic_normal && DIRECTION == 1) ||
           (oi >= Int32(NG) + Int32(1) && oi <= nxp + Int32(NG))
    in_j = (compact_periodic_normal && DIRECTION == 2) ||
           (oj >= Int32(NG) + Int32(1) && oj <= nyp + Int32(NG))
    in_k = (compact_periodic_normal && DIRECTION == 3) ||
           (ok >= Int32(NG) + Int32(1) && ok <= nzp + Int32(NG))
    return in_i && in_j && in_k
end

@inline function _ct_enforce_isothermal_primitive(w::SVector{9,T}) where {T}
    @static if @isdefined(isothermal_mhd) && isothermal_mhd
        return setindex(w, w[1] * T(Rg) * T(isothermal_temperature), 5)
    else
        return w
    end
end

@inline function _ct_reconstruction_owner_primitive(
    Q,i,j,k,nxp,nyp,nzp,::Val{DIRECTION},::Val{SIDE},
    local_periodic::NTuple{3,Bool}=(false,false,false),
) where {DIRECTION,SIDE}
    di = DIRECTION == 1 && SIDE == 2 ? Int32(1) : Int32(0)
    dj = DIRECTION == 2 && SIDE == 2 ? Int32(1) : Int32(0)
    dk = DIRECTION == 3 && SIDE == 2 ? Int32(1) : Int32(0)
    periodic_i,periodic_j,periodic_k = local_periodic
    owner_i = _ct_reconstruction_owner_index(i+di,nxp,periodic_i)
    owner_j = _ct_reconstruction_owner_index(j+dj,nyp,periodic_j)
    owner_k = _ct_reconstruction_owner_index(k+dk,nzp,periodic_k)
    owner = ct_primitive_state(Q,owner_i,owner_j,owner_k)
    _ct_characteristic_state_is_admissible(owner) && return owner

    # POINT6 is a derived point representation.  At an extreme low-beta
    # boundary corner its nominal owner can be inadmissible even while the
    # adjacent committed conservative cells remain valid.  Search the six
    # nearest real point owners in a fixed order and use the first admissible
    # trace.  If none exists, return the original invalid owner so the strict
    # tripwire still aborts rather than fabricating a thermodynamic state.
    offsets = (
        (Int32(1),Int32(0),Int32(0)),
        (Int32(-1),Int32(0),Int32(0)),
        (Int32(0),Int32(1),Int32(0)),
        (Int32(0),Int32(-1),Int32(0)),
        (Int32(0),Int32(0),Int32(1)),
        (Int32(0),Int32(0),Int32(-1)),
    )
    for offset in offsets
        candidate_i = _ct_reconstruction_owner_index(
            owner_i+offset[1],nxp,periodic_i,
        )
        candidate_j = _ct_reconstruction_owner_index(
            owner_j+offset[2],nyp,periodic_j,
        )
        candidate_k = _ct_reconstruction_owner_index(
            owner_k+offset[3],nzp,periodic_k,
        )
        candidate = ct_primitive_state(
            Q,candidate_i,candidate_j,candidate_k,
        )
        _ct_characteristic_state_is_admissible(candidate) && return candidate
    end
    return owner
end

@inline function _ct_char_in_interior_overlap(
    i, j, k, nxp, nyp, nzp, ::Val{DIRECTION},
) where {DIRECTION}
    if DIRECTION == 1
        return (i >= NG + Int32(4) && i <= nxp + NG - Int32(4)) &&
               (j >= NG + Int32(1) && j <= nyp + NG) &&
               (k >= NG + Int32(1) && k <= nzp + NG)
    elseif DIRECTION == 2
        return (i >= NG + Int32(1) && i <= nxp + NG) &&
               (j >= NG + Int32(4) && j <= nyp + NG - Int32(4)) &&
               (k >= NG + Int32(1) && k <= nzp + NG)
    else
        return (i >= NG + Int32(1) && i <= nxp + NG) &&
               (j >= NG + Int32(1) && j <= nyp + NG) &&
               (k >= NG + Int32(4) && k <= nzp + NG - Int32(4))
    end
end

@inline function _ct_char_global_wave_weights(
    frame::SVector{9,FT}, basis, wave::Int32,
)
    w1 = zero(FT); w2 = zero(FT); w3 = zero(FT); w4 = zero(FT)
    w5 = zero(FT); w6 = zero(FT); w7 = zero(FT)
    if wave == Int32(4)
        w1 = one(FT)
        w5 = -one(FT) / basis.asq
    elseif wave == Int32(2) || wave == Int32(6)
        inv_mu_factor = INV_SQRT_MU0_SI * basis.bsign * basis.isqrtd
        s_v = wave == Int32(2) ? FT(0.5) : -FT(0.5)
        w3 = -s_v * basis.beta3
        w4 = s_v * basis.beta2
        w6 = -FT(0.5) * basis.beta3 * inv_mu_factor
        w7 = FT(0.5) * basis.beta2 * inv_mu_factor
    else
        nf = FT(0.5) / basis.asq
        inv_rho = one(FT) / basis.rho
        if wave == Int32(1) || wave == Int32(7)
            sgn = wave == Int32(1) ? -one(FT) : one(FT)
            nf_af = nf * basis.alpha_f
            qs = nf * basis.cs * basis.alpha_s * basis.bsign
            as_b = (FT(0.5) * basis.alpha_s / (basis.sound * basis.sqrtd)) * INV_SQRT_MU0_SI
            w2 = sgn * nf_af * basis.cf
            w3 = -sgn * qs * basis.beta2
            w4 = -sgn * qs * basis.beta3
            w5 = nf_af * inv_rho
            w6 = as_b * basis.beta2
            w7 = as_b * basis.beta3
        else
            sgn = wave == Int32(3) ? -one(FT) : one(FT)
            nf_as = nf * basis.alpha_s
            qf = nf * basis.cf * basis.alpha_f * basis.bsign
            af_b = (FT(0.5) * basis.alpha_f / (basis.sound * basis.sqrtd)) * INV_SQRT_MU0_SI
            w2 = sgn * nf_as * basis.cs
            w3 = sgn * qf * basis.beta2
            w4 = sgn * qf * basis.beta3
            w5 = nf_as * inv_rho
            w6 = -af_b * basis.beta2
            w7 = -af_b * basis.beta3
        end
    end
    wu = w2 * frame[1] + w3 * frame[4] + w4 * frame[7]
    wv = w2 * frame[2] + w3 * frame[5] + w4 * frame[8]
    ww = w2 * frame[3] + w3 * frame[6] + w4 * frame[9]
    wbx = w6 * frame[4] + w7 * frame[7]
    wby = w6 * frame[5] + w7 * frame[8]
    wbz = w6 * frame[6] + w7 * frame[9]
    return w1, wu, wv, ww, w5, wbx, wby, wbz
end

@inline function _ct_char_dot_q(
    Q, ii::Int32, jj::Int32, kk::Int32,
    g_rho::FT, g_u::FT, g_v::FT, g_w::FT, g_p::FT, g_bx::FT, g_by::FT, g_bz::FT,
    w_rho::FT, w_u::FT, w_v::FT, w_w::FT, w_p::FT, w_bx::FT, w_by::FT, w_bz::FT,
)::FT
    @inbounds return w_rho * (Q[ii, jj, kk, 1] - g_rho) +
                     w_u * (Q[ii, jj, kk, 2] - g_u) +
                     w_v * (Q[ii, jj, kk, 3] - g_v) +
                     w_w * (Q[ii, jj, kk, 4] - g_w) +
                     w_p * (Q[ii, jj, kk, 5] - g_p) +
                     w_bx * (Q[ii, jj, kk, 7] - g_bx) +
                     w_by * (Q[ii, jj, kk, 8] - g_by) +
                     w_bz * (Q[ii, jj, kk, 9] - g_bz)
end

@inline function _ct_mhd_char_stream_q_side(
    Q, i::Int32, j::Int32, k::Int32,
    di::Int32, dj::Int32, dk::Int32,
    nx::FT, ny::FT, nz::FT, face_bn::FT, gamma::FT,
    use_ao53::Bool, is_right::Bool,
)
    iR = i + di; jR = j + dj; kR = k + dk
    @inbounds begin
        g_rho = FT(0.5) * (Q[i, j, k, 1] + Q[iR, jR, kR, 1])
        g_u   = FT(0.5) * (Q[i, j, k, 2] + Q[iR, jR, kR, 2])
        g_v   = FT(0.5) * (Q[i, j, k, 3] + Q[iR, jR, kR, 3])
        g_w   = FT(0.5) * (Q[i, j, k, 4] + Q[iR, jR, kR, 4])
        g_p   = FT(0.5) * (Q[i, j, k, 5] + Q[iR, jR, kR, 5])
        g_bx  = FT(0.5) * (Q[i, j, k, 7] + Q[iR, jR, kR, 7])
        g_by  = FT(0.5) * (Q[i, j, k, 8] + Q[iR, jR, kR, 8])
        g_bz  = FT(0.5) * (Q[i, j, k, 9] + Q[iR, jR, kR, 9])
    end
    frame = ct_mhd_local_frame(nx, ny, nz)
    local_ref0 = SVector{7,FT}(
        g_rho,
        g_u * frame[1] + g_v * frame[2] + g_w * frame[3],
        g_u * frame[4] + g_v * frame[5] + g_w * frame[6],
        g_u * frame[7] + g_v * frame[8] + g_w * frame[9],
        g_p,
        g_bx * frame[4] + g_by * frame[5] + g_bz * frame[6],
        g_bx * frame[7] + g_by * frame[8] + g_bz * frame[9],
    )
    basis = ct_mhd_characteristic_basis(local_ref0, face_bn, gamma)
    first_offset = if use_ao53
        is_right ? Int32(-1) : Int32(-2)
    else
        is_right ? Int32(-2) : Int32(-3)
    end
    c1 = zero(FT); c2 = zero(FT); c3 = zero(FT); c4 = zero(FT)
    c5 = zero(FT); c6 = zero(FT); c7 = zero(FT); psi_face = zero(FT)
    npts = use_ao53 ? Int32(5) : Int32(7)
    @_rocm_nounroll for wave in Int32(1):Int32(8)
        v1 = zero(FT); v2 = zero(FT); v3 = zero(FT); v4 = zero(FT)
        v5 = zero(FT); v6 = zero(FT); v7 = zero(FT)
        skip_wave = false
        if wave == Int32(8)
            all_zero = true
            for s in Int32(0):(npts - Int32(1))
                off = first_offset + s
                @inbounds val_s = Q[i + off*di, j + off*dj, k + off*dk, 10]
                all_zero &= iszero(val_s)
                s == Int32(0) && (v1 = val_s)
                s == Int32(1) && (v2 = val_s)
                s == Int32(2) && (v3 = val_s)
                s == Int32(3) && (v4 = val_s)
                s == Int32(4) && (v5 = val_s)
                s == Int32(5) && (v6 = val_s)
                s == Int32(6) && (v7 = val_s)
            end
            skip_wave = all_zero
        else
            w_rho, w_u, w_v, w_w, w_p, w_bx, w_by, w_bz = _ct_char_global_wave_weights(frame, basis, wave)
            for s in Int32(0):(npts - Int32(1))
                off = first_offset + s
                val_s = _ct_char_dot_q(
                    Q, i + off*di, j + off*dj, k + off*dk,
                    g_rho, g_u, g_v, g_w, g_p, g_bx, g_by, g_bz,
                    w_rho, w_u, w_v, w_w, w_p, w_bx, w_by, w_bz,
                )
                s == Int32(0) && (v1 = val_s)
                s == Int32(1) && (v2 = val_s)
                s == Int32(2) && (v3 = val_s)
                s == Int32(3) && (v4 = val_s)
                s == Int32(4) && (v5 = val_s)
                s == Int32(5) && (v6 = val_s)
                s == Int32(6) && (v7 = val_s)
            end
        end
        if !skip_wave
            cw = if use_ao53
                a1 = is_right ? v5 : v1
                a2 = is_right ? v4 : v2
                a3 = v3
                a4 = is_right ? v2 : v4
                a5 = is_right ? v1 : v5
                ct_weno_ao53_point_left(SVector{5,FT}(a1, a2, a3, a4, a5))
            else
                a1 = is_right ? v7 : v1
                a2 = is_right ? v6 : v2
                a3 = is_right ? v5 : v3
                a4 = v4
                a5 = is_right ? v3 : v5
                a6 = is_right ? v2 : v6
                a7 = is_right ? v1 : v7
                @static if @isdefined(_weno7_point_face_left_device)
                    _weno7_point_face_left_device(a1, a2, a3, a4, a5, a6, a7)
                else
                    weno7_point_face_left(SVector{7,FT}(a1, a2, a3, a4, a5, a6, a7), one(FT))
                end
            end
            wave == Int32(1) && (c1 = cw)
            wave == Int32(2) && (c2 = cw)
            wave == Int32(3) && (c3 = cw)
            wave == Int32(4) && (c4 = cw)
            wave == Int32(5) && (c5 = cw)
            wave == Int32(6) && (c6 = cw)
            wave == Int32(7) && (c7 = cw)
            wave == Int32(8) && (psi_face = cw)
        end
    end
    local_ref = SVector{7,FT}(
        g_rho,
        g_u * frame[1] + g_v * frame[2] + g_w * frame[3],
        g_u * frame[4] + g_v * frame[5] + g_w * frame[6],
        g_u * frame[7] + g_v * frame[8] + g_w * frame[9],
        g_p,
        g_bx * frame[4] + g_by * frame[5] + g_bz * frame[6],
        g_bx * frame[7] + g_by * frame[8] + g_bz * frame[9],
    )
    char_face = SVector{7,FT}(c1, c2, c3, c4, c5, c6, c7)
    local_face = local_ref + ct_mhd_characteristic_to_primitive(basis, char_face)
    return ct_mhd_local_to_global(local_face, psi_face, face_bn, frame)
end

@inline function _ct_mhd_char_stream_q(
    Q, i::Int32, j::Int32, k::Int32,
    di::Int32, dj::Int32, dk::Int32,
    nx::FT, ny::FT, nz::FT, face_bn::FT, gamma::FT,
    use_ao53::Bool, ::Val{SIDE},
) where {SIDE}
    return _ct_mhd_char_stream_q_side(
        Q, i, j, k, di, dj, dk, nx, ny, nz, face_bn, gamma, use_ao53, SIDE != 1,
    )
end

@inline function _ct_mhd_char_weno7_stream_q(
    Q, i::Int32, j::Int32, k::Int32,
    di::Int32, dj::Int32, dk::Int32,
    nx::FT, ny::FT, nz::FT, face_bn::FT, gamma::FT,
    ::Val{SIDE},
) where {SIDE}
    return _ct_mhd_char_stream_q(
        Q, i, j, k, di, dj, dk, nx, ny, nz, face_bn, gamma, false, Val(SIDE),
    )
end

@inline function _ct_mhd_char_weno_ao53_stream_q(
    Q, i::Int32, j::Int32, k::Int32,
    di::Int32, dj::Int32, dk::Int32,
    nx::FT, ny::FT, nz::FT, face_bn::FT, gamma::FT,
    ::Val{SIDE},
) where {SIDE}
    return _ct_mhd_char_stream_q(
        Q, i, j, k, di, dj, dk, nx, ny, nz, face_bn, gamma, true, Val(SIDE),
    )
end

@inline function _ct_mhd_char_stream_admissible_side(
    Q, i::Int32, j::Int32, k::Int32,
    di::Int32, dj::Int32, dk::Int32,
    nx::FT, ny::FT, nz::FT, face_bn::FT, gamma::FT,
    troubled_level::Int32, is_right::Bool,
)
    aoff = is_right ? Int32(1) : Int32(0)
    if troubled_level >= Int32(3)
        return ct_primitive_state(Q, i + aoff*di, j + aoff*dj, k + aoff*dk), Int32(4)
    end
    cand = _ct_mhd_char_stream_q_side(
        Q, i, j, k, di, dj, dk,
        nx, ny, nz, face_bn, gamma,
        troubled_level != Int32(0), is_right,
    )
    if _ct_characteristic_state_is_admissible(cand)
        return cand, (troubled_level == Int32(0) ? Int32(0) : Int32(1))
    end
    Wm = ct_primitive_state(Q, i + (aoff - Int32(1))*di, j + (aoff - Int32(1))*dj, k + (aoff - Int32(1))*dk)
    Wc = ct_primitive_state(Q, i + aoff*di, j + aoff*dj, k + aoff*dk)
    Wp = ct_primitive_state(Q, i + (aoff + Int32(1))*di, j + (aoff + Int32(1))*dj, k + (aoff + Int32(1))*dk)
    return _ct_characteristic_convex_or_plm_recovery_side(
        cand, Wm, Wc, Wp, nx, ny, nz, face_bn, gamma, is_right,
    )
end

@inline function _ct_mhd_char_stream_admissible(
    Q, i::Int32, j::Int32, k::Int32,
    di::Int32, dj::Int32, dk::Int32,
    nx::FT, ny::FT, nz::FT, face_bn::FT, gamma::FT,
    troubled_level::Int32, ::Val{SIDE},
) where {SIDE}
    return _ct_mhd_char_stream_admissible_side(
        Q, i, j, k, di, dj, dk, nx, ny, nz, face_bn, gamma, troubled_level, SIDE != 1,
    )
end

@inline function _ct_face_compact_bounds(
    nxp::Int32, nyp::Int32, nzp::Int32,
    local_periodic::NTuple{3,Bool}, ::Val{DIRECTION}, compact_launch::Bool,
) where {DIRECTION}
    h = Int32(STRUCTURED_FLUX_TANGENTIAL_HALO)
    ng = Int32(NG)
    if !compact_launch
        i_lo = DIRECTION == 1 ? ng : ng + Int32(1) - h
        j_lo = DIRECTION == 2 ? ng : ng + Int32(1) - h
        k_lo = DIRECTION == 3 ? ng : ng + Int32(1) - h
        i_hi = DIRECTION == 1 ? nxp + ng : nxp + ng + h
        j_hi = DIRECTION == 2 ? nyp + ng : nyp + ng + h
        k_hi = DIRECTION == 3 ? nzp + ng : nzp + ng + h
        return (i_lo, i_hi, j_lo, j_hi, k_lo, k_hi)
    end
    i_lo = DIRECTION == 1 ? ng : (local_periodic[1] ? ng + Int32(1) : ng + Int32(1) - h)
    j_lo = DIRECTION == 2 ? ng : (local_periodic[2] ? ng + Int32(1) : ng + Int32(1) - h)
    k_lo = DIRECTION == 3 ? ng : (local_periodic[3] ? ng + Int32(1) : ng + Int32(1) - h)
    i_hi = DIRECTION == 1 ? (local_periodic[1] ? nxp + ng - Int32(1) : nxp + ng) :
                            (local_periodic[1] ? nxp + ng : nxp + ng + h)
    j_hi = DIRECTION == 2 ? (local_periodic[2] ? nyp + ng - Int32(1) : nyp + ng) :
                            (local_periodic[2] ? nyp + ng : nyp + ng + h)
    k_hi = DIRECTION == 3 ? (local_periodic[3] ? nzp + ng - Int32(1) : nzp + ng) :
                            (local_periodic[3] ? nzp + ng : nzp + ng + h)
    return (i_lo, i_hi, j_lo, j_hi, k_lo, k_hi)
end

@inline function _ct_compact_face_ijk(
    nxp::Int32, nyp::Int32, nzp::Int32,
    local_periodic::NTuple{3,Bool}, ::Val{DIRECTION}, compact_launch::Bool,
) where {DIRECTION}
    i_lo, i_hi, j_lo, j_hi, k_lo, k_hi = _ct_face_compact_bounds(
        nxp, nyp, nzp, local_periodic, Val(DIRECTION), compact_launch,
    )
    ti = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    tj = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    tk = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if compact_launch
        i = i_lo + ti - Int32(1)
        j = j_lo + tj - Int32(1)
        k = k_lo + tk - Int32(1)
        return (i <= i_hi && j <= j_hi && k <= k_hi), i, j, k
    else
        return (ti >= i_lo && ti <= i_hi && tj >= j_lo && tj <= j_hi && tk >= k_lo && tk <= k_hi), ti, tj, tk
    end
end

@inline function _ct_mhd_face_geometry_bn_kernel!(
    Q, face_geom, area_array, nx_array, ny_array, nz_array, face_b,
    nxp, nyp, nzp, mode::Int32, ::Val{DIRECTION},
    local_periodic::NTuple{3,Bool}=(false,false,false),
    compact_launch::Bool=false,
) where {DIRECTION}
    valid, i, j, k = _ct_compact_face_ijk(
        Int32(nxp), Int32(nyp), Int32(nzp), local_periodic, Val(DIRECTION), compact_launch,
    )
    valid || return

    in_interior = _ct_char_in_interior_overlap(i, j, k, nxp, nyp, nzp, Val(DIRECTION))
    if mode == Int32(1) && !in_interior
        return
    end
    if mode == Int32(2) && in_interior
        return
    end

    tangential_halo = STRUCTURED_FLUX_TANGENTIAL_HALO
    di = DIRECTION == 1 ? Int32(1) : Int32(0)
    dj = DIRECTION == 2 ? Int32(1) : Int32(0)
    dk = DIRECTION == 3 ? Int32(1) : Int32(0)
    face_i, face_j, face_k = i+di, j+dj, k+dk
    _, nx, ny, nz, face_bn = structured_ct_face_geometry_bn(
        face_b, nothing, area_array, nx_array, ny_array, nz_array,
        face_i, face_j, face_k, Val(DIRECTION), Q,
    )
    fi = DIRECTION == 1 ? i-Int32(NG)+Int32(1) : i-Int32(NG)+tangential_halo
    fj = DIRECTION == 2 ? j-Int32(NG)+Int32(1) : j-Int32(NG)+tangential_halo
    fk = DIRECTION == 3 ? k-Int32(NG)+Int32(1) : k-Int32(NG)+tangential_halo
    @inbounds begin
        face_geom[fi, fj, fk, 1] = nx
        face_geom[fi, fj, fk, 2] = ny
        face_geom[fi, fj, fk, 3] = nz
        face_geom[fi, fj, fk, 4] = face_bn
    end
    return
end

function ct_mhd_face_geometry_bn_i_kernel!(
    Q, face_geom, area, nx, ny, nz, face_b,
    nxp, nyp, nzp, mode::Int32,
    local_periodic::NTuple{3,Bool}=(false,false,false),
    compact_launch::Bool=false,
)
    _ct_mhd_face_geometry_bn_kernel!(
        Q, face_geom, area, nx, ny, nz, face_b, nxp, nyp, nzp, mode, Val(1),
        local_periodic, compact_launch,
    )
end

function ct_mhd_face_geometry_bn_j_kernel!(
    Q, face_geom, area, nx, ny, nz, face_b,
    nxp, nyp, nzp, mode::Int32,
    local_periodic::NTuple{3,Bool}=(false,false,false),
    compact_launch::Bool=false,
)
    _ct_mhd_face_geometry_bn_kernel!(
        Q, face_geom, area, nx, ny, nz, face_b, nxp, nyp, nzp, mode, Val(2),
        local_periodic, compact_launch,
    )
end

function ct_mhd_face_geometry_bn_k_kernel!(
    Q, face_geom, area, nx, ny, nz, face_b,
    nxp, nyp, nzp, mode::Int32,
    local_periodic::NTuple{3,Bool}=(false,false,false),
    compact_launch::Bool=false,
)
    _ct_mhd_face_geometry_bn_kernel!(
        Q, face_geom, area, nx, ny, nz, face_b, nxp, nyp, nzp, mode, Val(3),
        local_periodic, compact_launch,
    )
end

@inline function _ct_mhd_characteristic_reconstruct_kernel!(
    Q, states, area_array, nx_array, ny_array, nz_array, face_b,
    background_face, background_cell,
    nxp, nyp, nzp, mode::Int32, pos_meta, pos_values, sensor,
    ::Val{DIRECTION}, ::Val{SIDE},
    local_periodic::NTuple{3,Bool}=(false,false,false),
    face_geom=nothing,
    compact_launch::Bool=false,
) where {DIRECTION,SIDE}
    valid, i, j, k = _ct_compact_face_ijk(
        Int32(nxp), Int32(nyp), Int32(nzp), local_periodic, Val(DIRECTION), compact_launch,
    )
    valid || return

    in_interior = _ct_char_in_interior_overlap(i, j, k, nxp, nyp, nzp, Val(DIRECTION))
    if mode == Int32(1) && !in_interior
        return
    end
    if mode == Int32(2) && in_interior
        return
    end

    compact_periodic_normal = compact_launch && local_periodic[DIRECTION]
    interior_trace = _ct_char_is_interior_trace(
        i, j, k, nxp, nyp, nzp, Val(DIRECTION), Val(SIDE), compact_periodic_normal,
    )
    both_interior = _ct_char_is_interior_trace(
        i, j, k, nxp, nyp, nzp, Val(DIRECTION), Val(1), compact_periodic_normal,
    ) && _ct_char_is_interior_trace(
        i, j, k, nxp, nyp, nzp, Val(DIRECTION), Val(2), compact_periodic_normal,
    )

    tangential_halo = STRUCTURED_FLUX_TANGENTIAL_HALO
    di = DIRECTION == 1 ? Int32(1) : Int32(0)
    dj = DIRECTION == 2 ? Int32(1) : Int32(0)
    dk = DIRECTION == 3 ? Int32(1) : Int32(0)
    face_i, face_j, face_k = i+di, j+dj, k+dk
    fi = DIRECTION == 1 ? i-Int32(NG)+Int32(1) :
         i-Int32(NG)+tangential_halo
    fj = DIRECTION == 2 ? j-Int32(NG)+Int32(1) :
         j-Int32(NG)+tangential_halo
    fk = DIRECTION == 3 ? k-Int32(NG)+Int32(1) :
         k-Int32(NG)+tangential_halo
    nx, ny, nz, face_bn, background_bn, characteristic_background =
        if face_geom !== nothing && background_cell === nothing && background_face === nothing
            @inbounds (
                face_geom[fi, fj, fk, 1],
                face_geom[fi, fj, fk, 2],
                face_geom[fi, fj, fk, 3],
                face_geom[fi, fj, fk, 4],
                zero(FT),
                SVector{3,FT}(zero(FT), zero(FT), zero(FT)),
            )
        else
            _, nx_f, ny_f, nz_f, face_bn_f = structured_ct_face_geometry_bn(
                face_b,background_face,area_array,nx_array,ny_array,nz_array,
                face_i,face_j,face_k,Val(DIRECTION),Q,
            )
            bg_bn_f, char_bg_f = _ct_face_characteristic_background(
                background_cell,background_face,
                area_array,nx_array,ny_array,nz_array,
                i,j,k,di,dj,dk,nx_f,ny_f,nz_f,Val(DIRECTION),!both_interior,
            )
            (nx_f, ny_f, nz_f, face_bn_f, bg_bn_f, char_bg_f)
        end

    troubled_level=ct_face_troubled_level(
        ct_troubled_consumer_sensor(
            sensor,Val(ct_troubled_face_reconstruction_enabled),
        ),
        i,j,k,Val(DIRECTION),
    )

    if ct_characteristic_reconstruction == CT_CHARACTERISTIC_WENO7
        if background_cell === nothing
            primitive_state, recovery_mode = _ct_mhd_char_stream_admissible(
                Q, Int32(i), Int32(j), Int32(k), di, dj, dk,
                nx, ny, nz, face_bn, FT(γ), troubled_level, Val(SIDE),
            )
            _ct_record_characteristic_recovery!(pos_meta, recovery_mode)
            primitive_state = _ct_enforce_isothermal_primitive(primitive_state)
            if !_ct_characteristic_state_is_admissible(primitive_state) && !interior_trace
                owner_primitive = _ct_reconstruction_owner_primitive(
                    Q,i,j,k,nxp,nyp,nzp,Val(DIRECTION),Val(SIDE),local_periodic,
                )
                if _ct_characteristic_state_is_admissible(owner_primitive)
                    primitive_state = _ct_enforce_isothermal_primitive(owner_primitive)
                end
            end
        else
            first_offset = SIDE == 1 ? Int32(-3) : Int32(-2)
            stencil = ntuple(Val(7)) do s
                offset = first_offset + Int32(s-1)
                _ct_characteristic_primitive_sample(
                    Q,background_cell,characteristic_background,
                    i+offset*di,j+offset*dj,k+offset*dk,
                )
            end
            primitive_state, recovery_mode =
                _ct_characteristic_candidate_admissible(
                    stencil,nx,ny,nz,face_bn,FT(γ),Val(SIDE),
                    troubled_level,
                )
            _ct_record_characteristic_recovery!(pos_meta, recovery_mode)
            primitive_state = _ct_enforce_isothermal_primitive(primitive_state)
            if !_ct_characteristic_state_is_admissible(primitive_state) && !interior_trace
                owner_primitive = _ct_reconstruction_owner_primitive(
                    Q,i,j,k,nxp,nyp,nzp,Val(DIRECTION),Val(SIDE),local_periodic,
                )
                if _ct_characteristic_state_is_admissible(owner_primitive)
                    primitive_state = _ct_enforce_isothermal_primitive(owner_primitive)
                end
            end
        end
    else
        if SIDE == 1
            Wm = _ct_characteristic_primitive_sample(
                Q,background_cell,characteristic_background,i-di,j-dj,k-dk,
            )
            Wc = _ct_characteristic_primitive_sample(
                Q,background_cell,characteristic_background,i,j,k,
            )
            Wp = _ct_characteristic_primitive_sample(
                Q,background_cell,characteristic_background,i+di,j+dj,k+dk,
            )
            primitive_state = ct_mhd_characteristic_plm_plus(
                Wm, Wc, Wp, nx, ny, nz, face_bn, FT(γ),
            )
            if !_ct_primitive_is_physical(primitive_state)
                ct_record_fallback!(pos_meta, CT_POS_PLM_TO_FIRST_COUNT)
                primitive_state = Wc
            end
            primitive_state = _ct_enforce_isothermal_primitive(primitive_state)
            if !_ct_characteristic_state_is_admissible(primitive_state) && !interior_trace
                owner_primitive = _ct_reconstruction_owner_primitive(
                    Q,i,j,k,nxp,nyp,nzp,Val(DIRECTION),Val(SIDE),local_periodic,
                )
                if _ct_characteristic_state_is_admissible(owner_primitive)
                    primitive_state = _ct_enforce_isothermal_primitive(owner_primitive)
                end
            end
        else
            Wc = _ct_characteristic_primitive_sample(
                Q,background_cell,characteristic_background,i,j,k,
            )
            Wp = _ct_characteristic_primitive_sample(
                Q,background_cell,characteristic_background,i+di,j+dj,k+dk,
            )
            Wpp = _ct_characteristic_primitive_sample(
                Q,background_cell,characteristic_background,
                i+2di,j+2dj,k+2dk,
            )
            primitive_state = ct_mhd_characteristic_plm_minus(
                Wc, Wp, Wpp, nx, ny, nz, face_bn, FT(γ),
            )
            if !_ct_primitive_is_physical(primitive_state)
                ct_record_fallback!(pos_meta, CT_POS_PLM_TO_FIRST_COUNT)
                primitive_state = Wp
            end
            primitive_state = _ct_enforce_isothermal_primitive(primitive_state)
            if !_ct_characteristic_state_is_admissible(primitive_state) && !interior_trace
                owner_primitive = _ct_reconstruction_owner_primitive(
                    Q,i,j,k,nxp,nyp,nzp,Val(DIRECTION),Val(SIDE),local_periodic,
                )
                if _ct_characteristic_state_is_admissible(owner_primitive)
                    primitive_state = _ct_enforce_isothermal_primitive(owner_primitive)
                end
            end
        end
    end

    if background_cell === nothing
        _ct_finalize_characteristic_state!(
            states, fi, fj, fk, primitive_state, nx, ny, nz, face_bn,
            Int32(DIRECTION), Int32(SIDE), i, j, k, pos_meta, pos_values,
        )
    else
        @inbounds split_ss = FT(2)/(
            area_array[i+di,j+dj,k+dk]+area_array[i,j,k]
        )
        magnetic_left,magnetic_right,_ =
            ct_background_split_interface_magnetic(
                Q,background_cell,i,j,k,split_ss,
                nx,ny,nz,background_bn,Val(DIRECTION),troubled_level,
                !both_interior,
            )
        magnetic = SIDE == 1 ? magnetic_left : magnetic_right
        # The characteristic trace may already have fallen back to a valid
        # mapped real-cell owner while the independently reconstructed split-B
        # stencil still reaches an unowned deep POINT6 ghost.  Close that one
        # non-finite boundary trace with the same admissible primitive owner
        # and retain the authoritative CT face-normal field.  This changes
        # reconstruction order only; Q, U and the face fluxes are untouched.
        if !all(isfinite,magnetic) && !interior_trace
            magnetic = SVector{3,FT}(ct_replace_normal_component(
                primitive_state[6],primitive_state[7],primitive_state[8],
                nx,ny,nz,face_bn,
            ))
        end
        _ct_finalize_characteristic_state!(
            states, fi, fj, fk, primitive_state, nx, ny, nz, face_bn,
            Int32(DIRECTION), Int32(SIDE), i, j, k, pos_meta, pos_values,
            magnetic,
        )
    end
    return
end

function ct_mhd_characteristic_reconstruct_left_i_kernel!(
    Q, states, area, nx, ny, nz, face_b,
    nxp, nyp, nzp, mode::Int32, pos_meta, pos_values,
    background_face=nothing, background_cell=nothing, sensor=nothing,
    local_periodic::NTuple{3,Bool}=(false,false,false),
    face_geom=nothing,
    compact_launch::Bool=false,
)
    _ct_mhd_characteristic_reconstruct_kernel!(
        Q, states, area, nx, ny, nz, face_b, background_face, background_cell,
        nxp,nyp,nzp,mode,pos_meta,pos_values,sensor,Val(1),Val(1),local_periodic,
        face_geom, compact_launch,
    )
end

function ct_mhd_characteristic_reconstruct_right_i_kernel!(
    Q, states, area, nx, ny, nz, face_b,
    nxp, nyp, nzp, mode::Int32, pos_meta, pos_values,
    background_face=nothing, background_cell=nothing, sensor=nothing,
    local_periodic::NTuple{3,Bool}=(false,false,false),
    face_geom=nothing,
    compact_launch::Bool=false,
)
    _ct_mhd_characteristic_reconstruct_kernel!(
        Q, states, area, nx, ny, nz, face_b, background_face, background_cell,
        nxp,nyp,nzp,mode,pos_meta,pos_values,sensor,Val(1),Val(2),local_periodic,
        face_geom, compact_launch,
    )
end

function ct_mhd_characteristic_reconstruct_left_j_kernel!(
    Q, states, area, nx, ny, nz, face_b,
    nxp, nyp, nzp, mode::Int32, pos_meta, pos_values,
    background_face=nothing, background_cell=nothing, sensor=nothing,
    local_periodic::NTuple{3,Bool}=(false,false,false),
    face_geom=nothing,
    compact_launch::Bool=false,
)
    _ct_mhd_characteristic_reconstruct_kernel!(
        Q, states, area, nx, ny, nz, face_b, background_face, background_cell,
        nxp,nyp,nzp,mode,pos_meta,pos_values,sensor,Val(2),Val(1),local_periodic,
        face_geom, compact_launch,
    )
end

function ct_mhd_characteristic_reconstruct_right_j_kernel!(
    Q, states, area, nx, ny, nz, face_b,
    nxp, nyp, nzp, mode::Int32, pos_meta, pos_values,
    background_face=nothing, background_cell=nothing, sensor=nothing,
    local_periodic::NTuple{3,Bool}=(false,false,false),
    face_geom=nothing,
    compact_launch::Bool=false,
)
    _ct_mhd_characteristic_reconstruct_kernel!(
        Q, states, area, nx, ny, nz, face_b, background_face, background_cell,
        nxp,nyp,nzp,mode,pos_meta,pos_values,sensor,Val(2),Val(2),local_periodic,
        face_geom, compact_launch,
    )
end

function ct_mhd_characteristic_reconstruct_left_k_kernel!(
    Q, states, area, nx, ny, nz, face_b,
    nxp, nyp, nzp, mode::Int32, pos_meta, pos_values,
    background_face=nothing, background_cell=nothing, sensor=nothing,
    local_periodic::NTuple{3,Bool}=(false,false,false),
    face_geom=nothing,
    compact_launch::Bool=false,
)
    _ct_mhd_characteristic_reconstruct_kernel!(
        Q, states, area, nx, ny, nz, face_b, background_face, background_cell,
        nxp,nyp,nzp,mode,pos_meta,pos_values,sensor,Val(3),Val(1),local_periodic,
        face_geom, compact_launch,
    )
end

function ct_mhd_characteristic_reconstruct_right_k_kernel!(
    Q, states, area, nx, ny, nz, face_b,
    nxp, nyp, nzp, mode::Int32, pos_meta, pos_values,
    background_face=nothing, background_cell=nothing, sensor=nothing,
    local_periodic::NTuple{3,Bool}=(false,false,false),
    face_geom=nothing,
    compact_launch::Bool=false,
)
    _ct_mhd_characteristic_reconstruct_kernel!(
        Q, states, area, nx, ny, nz, face_b, background_face, background_cell,
        nxp,nyp,nzp,mode,pos_meta,pos_values,sensor,Val(3),Val(2),local_periodic,
        face_geom, compact_launch,
    )
end

@inline function _ct_mhd_hlld_flux_kernel!(
    left_states, right_states, flux, rho_sum,
    area_array, nx_array, ny_array, nz_array,
    nxp, nyp, nzp, ch_glm::FT, mode::Int32, pos_meta,
    background_face, background_cell, sensor,
    ::Val{DIRECTION}, cache=nothing, Vol=nothing, dt_stage::FT=zero(FT),
    local_periodic::NTuple{3,Bool}=(false,false,false),
    compact_launch::Bool=false,
    em_capture=nothing,
    precomputed_geom::Val{PG}=Val(false),
) where {DIRECTION, PG}
    valid, i, j, k = _ct_compact_face_ijk(
        Int32(nxp), Int32(nyp), Int32(nzp), local_periodic, Val(DIRECTION), compact_launch,
    )
    valid || return

    in_interior = _ct_char_in_interior_overlap(i, j, k, nxp, nyp, nzp, Val(DIRECTION))
    if mode == Int32(1) && !in_interior
        return
    end
    if mode == Int32(2) && in_interior
        return
    end

    tangential_halo = STRUCTURED_FLUX_TANGENTIAL_HALO
    di = DIRECTION == 1 ? Int32(1) : Int32(0)
    dj = DIRECTION == 2 ? Int32(1) : Int32(0)
    dk = DIRECTION == 3 ? Int32(1) : Int32(0)
    face_i, face_j, face_k = i+di, j+dj, k+dk
    area, nx, ny, nz = if PG && background_cell === nothing
        @inbounds (
            area_array[face_i, face_j, face_k],
            nx_array[face_i, face_j, face_k],
            ny_array[face_i, face_j, face_k],
            nz_array[face_i, face_j, face_k],
        )
    else
        structured_ct_face_geometry(
            area_array,nx_array,ny_array,nz_array,
            face_i,face_j,face_k,Val(DIRECTION),
        )
    end
    background = nothing
    if background_cell !== nothing
        both_interior = _ct_char_is_interior_trace(
            i, j, k, nxp, nyp, nzp, Val(DIRECTION), Val(1),
        ) && _ct_char_is_interior_trace(
            i, j, k, nxp, nyp, nzp, Val(DIRECTION), Val(2),
        )
        _,_,_,_,background_bn = structured_ct_face_geometry_bn(
            background_face,nothing,
            area_array,nx_array,ny_array,nz_array,
            face_i,face_j,face_k,Val(DIRECTION),nothing,
        )
        @inbounds split_ss = FT(2)/(
            area_array[i+di,j+dj,k+dk]+area_array[i,j,k]
        )
        background = ct_background_interface_field_admissible(
            background_cell,i,j,k,split_ss,
            nx,ny,nz,background_bn,Val(DIRECTION);
            allow_fallback=!both_interior,
        )
    end
    fi = DIRECTION == 1 ? i-Int32(NG)+Int32(1) :
         i-Int32(NG)+tangential_halo
    fj = DIRECTION == 2 ? j-Int32(NG)+Int32(1) :
         j-Int32(NG)+tangential_halo
    fk = DIRECTION == 3 ? k-Int32(NG)+Int32(1) :
         k-Int32(NG)+tangential_halo
    flux_value, density_sum = _ct_hlld_flux_from_interface_states!(
        left_states, right_states, flux, rho_sum,
        fi, fj, fk, nx, ny, nz, area, ch_glm, pos_meta,
        background, em_capture,
    )
    if cache !== nothing && Vol !== nothing
        ci = DIRECTION == 1 ? i - Int32(NG) + Int32(1) : i
        cj = DIRECTION == 2 ? j - Int32(NG) + Int32(1) : j
        ck = DIRECTION == 3 ? k - Int32(NG) + Int32(1) : k
        _ct_write_hlld_weno7_cache!(
            cache, Vol, i, j, k, di, dj, dk, ci, cj, ck,
            nx, ny, nz, area, flux_value[UBX], flux_value[UBY], flux_value[UBZ],
            flux_value[1], density_sum, dt_stage,
        )
    end
    return
end

function ct_mhd_hlld_flux_i_kernel!(
    left_states, right_states, flux, rho_sum,
    area, nx, ny, nz, nxp, nyp, nzp, ch_glm::FT, mode::Int32,
    pos_meta,background_face=nothing,background_cell=nothing,sensor=nothing,
    cache=nothing, Vol=nothing, dt_stage::FT=zero(FT),
    local_periodic::NTuple{3,Bool}=(false,false,false),
    compact_launch::Bool=false,
    precomputed_geom::Val{PG}=Val(false),
    em_capture=nothing,
) where {PG}
    _ct_mhd_hlld_flux_kernel!(
        left_states, right_states, flux, rho_sum,
        area, nx, ny, nz, nxp, nyp, nzp, ch_glm, mode, pos_meta,
        background_face,background_cell,sensor,Val(1),
        cache, Vol, dt_stage, local_periodic, compact_launch, em_capture, Val(PG),
    )
end

function ct_mhd_hlld_flux_j_kernel!(
    left_states, right_states, flux, rho_sum,
    area, nx, ny, nz, nxp, nyp, nzp, ch_glm::FT, mode::Int32,
    pos_meta,background_face=nothing,background_cell=nothing,sensor=nothing,
    cache=nothing, Vol=nothing, dt_stage::FT=zero(FT),
    local_periodic::NTuple{3,Bool}=(false,false,false),
    compact_launch::Bool=false,
    precomputed_geom::Val{PG}=Val(false),
    em_capture=nothing,
) where {PG}
    _ct_mhd_hlld_flux_kernel!(
        left_states, right_states, flux, rho_sum,
        area, nx, ny, nz, nxp, nyp, nzp, ch_glm, mode, pos_meta,
        background_face,background_cell,sensor,Val(2),
        cache, Vol, dt_stage, local_periodic, compact_launch, em_capture, Val(PG),
    )
end

function ct_mhd_hlld_flux_k_kernel!(
    left_states, right_states, flux, rho_sum,
    area, nx, ny, nz, nxp, nyp, nzp, ch_glm::FT, mode::Int32,
    pos_meta,background_face=nothing,background_cell=nothing,sensor=nothing,
    cache=nothing, Vol=nothing, dt_stage::FT=zero(FT),
    local_periodic::NTuple{3,Bool}=(false,false,false),
    compact_launch::Bool=false,
    precomputed_geom::Val{PG}=Val(false),
    em_capture=nothing,
) where {PG}
    _ct_mhd_hlld_flux_kernel!(
        left_states, right_states, flux, rho_sum,
        area, nx, ny, nz, nxp, nyp, nzp, ch_glm, mode, pos_meta,
        background_face,background_cell,sensor,Val(3),
        cache, Vol, dt_stage, local_periodic, compact_launch, em_capture, Val(PG),
    )
end

function ct_mhd_fill_periodic_face_normal_kernel!(
    flux, rho_sum, cache, ::Val{DIR},
    nxp::Int32, nyp::Int32, nzp::Int32,
    local_periodic::NTuple{3,Bool},
) where {DIR}
    t1 = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    t2 = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    t3 = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    t3 > Int32(1) && return
    h = Int32(STRUCTURED_FLUX_TANGENTIAL_HALO)
    shift = Int32(NG) - h
    lo1 = (DIR != 1 && local_periodic[1]) ? h + Int32(1) : Int32(1)
    hi1 = (DIR != 1 && local_periodic[1]) ? nxp + h : nxp + Int32(2) * h
    lo2 = (DIR != 2 && local_periodic[2]) ? h + Int32(1) : Int32(1)
    hi2 = (DIR != 2 && local_periodic[2]) ? nyp + h : nyp + Int32(2) * h
    lo3 = (DIR != 3 && local_periodic[3]) ? h + Int32(1) : Int32(1)
    hi3 = (DIR != 3 && local_periodic[3]) ? nzp + h : nzp + Int32(2) * h
    ncons = size(flux, 4) % Int32
    if DIR == 1
        fj = lo2 + t1 - Int32(1)
        fk = lo3 + t2 - Int32(1)
        (fj > hi2 || fk > hi3) && return
        @inbounds begin
            for n in Int32(1):ncons
                flux[nxp + Int32(1), fj, fk, n] = flux[Int32(1), fj, fk, n]
            end
            rho_sum[nxp + Int32(1), fj, fk] = rho_sum[Int32(1), fj, fk]
            if cache !== nothing
                cj = fj + shift
                ck = fk + shift
                for c in Int32(1):Int32(4)
                    cache[nxp + Int32(1), cj, ck, c] = cache[Int32(1), cj, ck, c]
                end
            end
        end
    elseif DIR == 2
        fi = lo1 + t1 - Int32(1)
        fk = lo3 + t2 - Int32(1)
        (fi > hi1 || fk > hi3) && return
        @inbounds begin
            for n in Int32(1):ncons
                flux[fi, nyp + Int32(1), fk, n] = flux[fi, Int32(1), fk, n]
            end
            rho_sum[fi, nyp + Int32(1), fk] = rho_sum[fi, Int32(1), fk]
            if cache !== nothing
                ci = fi + shift
                ck = fk + shift
                for c in Int32(1):Int32(4)
                    cache[ci, nyp + Int32(1), ck, c] = cache[ci, Int32(1), ck, c]
                end
            end
        end
    else
        fi = lo1 + t1 - Int32(1)
        fj = lo2 + t2 - Int32(1)
        (fi > hi1 || fj > hi2) && return
        @inbounds begin
            for n in Int32(1):ncons
                flux[fi, fj, nzp + Int32(1), n] = flux[fi, fj, Int32(1), n]
            end
            rho_sum[fi, fj, nzp + Int32(1)] = rho_sum[fi, fj, Int32(1)]
            if cache !== nothing
                ci = fi + shift
                cj = fj + shift
                for c in Int32(1):Int32(4)
                    cache[ci, cj, nzp + Int32(1), c] = cache[ci, cj, Int32(1), c]
                end
            end
        end
    end
    return
end

function ct_mhd_fill_periodic_face_transverse_kernel!(
    flux, rho_sum, ::Val{DIR}, ::Val{AXIS},
    nxp::Int32, nyp::Int32, nzp::Int32,
) where {DIR,AXIS}
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    h = Int32(STRUCTURED_FLUX_TANGENTIAL_HALO)
    n1 = DIR == 1 ? nxp + Int32(1) : nxp + Int32(2) * h
    n2 = DIR == 2 ? nyp + Int32(1) : nyp + Int32(2) * h
    n3 = DIR == 3 ? nzp + Int32(1) : nzp + Int32(2) * h
    ncons = size(flux, 4) % Int32
    if AXIS == 1
        (i > h || j > n2 || k > n3) && return
        src_lo = h + (mod1(Int(nxp) + 1 - Int(i), Int(nxp)) % Int32)
        src_hi = h + (mod1(Int(i), Int(nxp)) % Int32)
        dst_lo = h + Int32(1) - i
        dst_hi = h + nxp + i
        @inbounds begin
            for n in Int32(1):ncons
                flux[dst_lo, j, k, n] = flux[src_lo, j, k, n]
                flux[dst_hi, j, k, n] = flux[src_hi, j, k, n]
            end
            rho_sum[dst_lo, j, k] = rho_sum[src_lo, j, k]
            rho_sum[dst_hi, j, k] = rho_sum[src_hi, j, k]
        end
    elseif AXIS == 2
        (i > n1 || j > h || k > n3) && return
        src_lo = h + (mod1(Int(nyp) + 1 - Int(j), Int(nyp)) % Int32)
        src_hi = h + (mod1(Int(j), Int(nyp)) % Int32)
        dst_lo = h + Int32(1) - j
        dst_hi = h + nyp + j
        @inbounds begin
            for n in Int32(1):ncons
                flux[i, dst_lo, k, n] = flux[i, src_lo, k, n]
                flux[i, dst_hi, k, n] = flux[i, src_hi, k, n]
            end
            rho_sum[i, dst_lo, k] = rho_sum[i, src_lo, k]
            rho_sum[i, dst_hi, k] = rho_sum[i, src_hi, k]
        end
    else
        (i > n1 || j > n2 || k > h) && return
        src_lo = h + (mod1(Int(nzp) + 1 - Int(k), Int(nzp)) % Int32)
        src_hi = h + (mod1(Int(k), Int(nzp)) % Int32)
        dst_lo = h + Int32(1) - k
        dst_hi = h + nzp + k
        @inbounds begin
            for n in Int32(1):ncons
                flux[i, j, dst_lo, n] = flux[i, j, src_lo, n]
                flux[i, j, dst_hi, n] = flux[i, j, src_hi, n]
            end
            rho_sum[i, j, dst_lo] = rho_sum[i, j, src_lo]
            rho_sum[i, j, dst_hi] = rho_sum[i, j, src_hi]
        end
    end
    return
end


@inline function ct_weno7_finite_face_sample_or_production(
    mass_flux::T, density_sum::T, flux_b::SVector{3,T},
    production_flux, production_rho_sum,
    fi::Int32, fj::Int32, fk::Int32, area::T,
    area_array=nothing, face_i::Int32=Int32(0), face_j::Int32=Int32(0), face_k::Int32=Int32(0),
) where {T}
    raw_finite = isfinite(mass_flux) && isfinite(density_sum) &&
                 all(isfinite, flux_b)
    raw_finite && return mass_flux,density_sum,flux_b,false
    (production_flux === nothing || production_rho_sum === nothing) &&
        return mass_flux,density_sum,flux_b,false
    # CT7 owns four transverse halo layers whereas the accepted production
    # POINT6 flux owns two.  A deep auxiliary sample can therefore sit one or
    # two slots outside the production array even though its nearest boundary
    # face is finite.  Clamp only for this local order fallback; the raw CT7
    # sample remains authoritative whenever it is finite.
    accepted_i = clamp(fi, Int32(1), size(production_flux, 1) % Int32)
    accepted_j = clamp(fj, Int32(1), size(production_flux, 2) % Int32)
    accepted_k = clamp(fk, Int32(1), size(production_flux, 3) % Int32)
    sample_area = area
    if area_array !== nothing && (accepted_i != fi || accepted_j != fj || accepted_k != fk)
        ai = face_i + (accepted_i - fi)
        aj = face_j + (accepted_j - fj)
        ak = face_k + (accepted_k - fk)
        if checkbounds(Bool, area_array, ai, aj, ak)
            @inbounds sample_area = area_array[ai, aj, ak]
        end
    end
    inv_area = inv(sample_area)
    @inbounds begin
        accepted_mass = production_flux[
            accepted_i,accepted_j,accepted_k,1,
        ]*inv_area
        accepted_density = production_rho_sum[
            accepted_i,accepted_j,accepted_k,
        ]
        accepted_b = SVector{3,T}(
            production_flux[accepted_i,accepted_j,accepted_k,UBX]*inv_area,
            production_flux[accepted_i,accepted_j,accepted_k,UBY]*inv_area,
            production_flux[accepted_i,accepted_j,accepted_k,UBZ]*inv_area,
        )
    end
    accepted_finite = isfinite(accepted_mass) && isfinite(accepted_density) &&
                      all(isfinite,accepted_b)
    return accepted_finite ?
        (accepted_mass,accepted_density,accepted_b,true) :
        (mass_flux,density_sum,flux_b,false)
end

@inline function _ct_mhd_characteristic_weno7_cache_kernel!(
    Q, cache, area_array, nx_array, ny_array, nz_array,
    face_b, background_face, background_cell, Vol,
    nxp,nyp,nzp,ch_glm::FT,dt_stage::FT,mode::Int32,pos_meta,sensor,
    production_flux,production_rho_sum,
    ::Val{DIRECTION},
    local_periodic::NTuple{3,Bool}=(false,false,false),
    skip_inner::Bool=false,
    skip_periodic_transverse::Bool=false,
) where {DIRECTION}
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    t_lo = max(Int32(1), NG-Int32(3))
    in_i = DIRECTION == 1 ?
        (i >= NG && i <= nxp+NG) :
        (i >= t_lo && i <= min(nxp+Int32(2)*NG, nxp+NG+Int32(4)))
    in_j = DIRECTION == 2 ?
        (j >= NG && j <= nyp+NG) :
        (j >= t_lo && j <= min(nyp+Int32(2)*NG, nyp+NG+Int32(4)))
    in_k = DIRECTION == 3 ?
        (k >= NG && k <= nzp+NG) :
        (k >= t_lo && k <= min(nzp+Int32(2)*NG, nzp+NG+Int32(4)))
    if !(in_i && in_j && in_k)
        return
    end
    in_interior = _ct_char_in_interior_overlap(i, j, k, nxp, nyp, nzp, Val(DIRECTION))
    if mode == Int32(1) && !in_interior
        return
    end
    if mode == Int32(2) && in_interior
        return
    end
    if skip_inner
        th = Int32(STRUCTURED_FLUX_TANGENTIAL_HALO)
        inner_i = DIRECTION == 1 ? true : (i >= Int32(NG) + Int32(1) - th && i <= nxp + Int32(NG) + th)
        inner_j = DIRECTION == 2 ? true : (j >= Int32(NG) + Int32(1) - th && j <= nyp + Int32(NG) + th)
        inner_k = DIRECTION == 3 ? true : (k >= Int32(NG) + Int32(1) - th && k <= nzp + Int32(NG) + th)
        (inner_i && inner_j && inner_k) && return
    end
    if skip_periodic_transverse
        if DIRECTION != 1 && local_periodic[1] && (i < Int32(NG) + Int32(1) || i > nxp + Int32(NG))
            return
        end
        if DIRECTION != 2 && local_periodic[2] && (j < Int32(NG) + Int32(1) || j > nyp + Int32(NG))
            return
        end
        if DIRECTION != 3 && local_periodic[3] && (k < Int32(NG) + Int32(1) || k > nzp + Int32(NG))
            return
        end
    end

    interior_left = _ct_char_is_interior_trace(
        i, j, k, nxp, nyp, nzp, Val(DIRECTION), Val(1),
    )
    interior_right = _ct_char_is_interior_trace(
        i, j, k, nxp, nyp, nzp, Val(DIRECTION), Val(2),
    )
    both_interior = interior_left && interior_right

    di = DIRECTION == 1 ? Int32(1) : Int32(0)
    dj = DIRECTION == 2 ? Int32(1) : Int32(0)
    dk = DIRECTION == 3 ? Int32(1) : Int32(0)
    face_i, face_j, face_k = i+di, j+dj, k+dk
    area,nx,ny,nz,face_bn = structured_ct_face_geometry_bn(
        face_b,background_face,area_array,nx_array,ny_array,nz_array,
        face_i,face_j,face_k,Val(DIRECTION),Q,
    )
    background_bn,characteristic_background =
        _ct_face_characteristic_background(
            background_cell,background_face,
            area_array,nx_array,ny_array,nz_array,
            i,j,k,di,dj,dk,nx,ny,nz,Val(DIRECTION),!both_interior,
        )

    troubled_level=ct_face_troubled_level(
        ct_troubled_consumer_sensor(
            sensor,Val(ct_troubled_face_reconstruction_enabled),
        ),
        i,j,k,Val(DIRECTION),
    )
    if ct_characteristic_reconstruction == CT_CHARACTERISTIC_WENO7
        if background_cell === nothing
            ref_w = SVector{9,FT}(
                zero(FT), zero(FT), zero(FT), zero(FT), zero(FT),
                zero(FT), zero(FT), zero(FT), zero(FT),
            )
            left_primitive = ref_w
            right_primitive = ref_w
            left_recovery = Int32(0)
            right_recovery = Int32(0)
            @_rocm_nounroll for side_idx in Int32(0):Int32(1)
                prim_s, rec_s = _ct_mhd_char_stream_admissible_side(
                    Q, Int32(i), Int32(j), Int32(k), di, dj, dk,
                    nx, ny, nz, face_bn, FT(γ), troubled_level, side_idx != Int32(0),
                )
                if side_idx == Int32(0)
                    left_primitive = prim_s
                    left_recovery = rec_s
                else
                    right_primitive = prim_s
                    right_recovery = rec_s
                end
            end
        else
            stencil = ntuple(Val(8)) do s
                offset = Int32(s-4)
                _ct_characteristic_primitive_sample(
                    Q,background_cell,characteristic_background,
                    i+offset*di,j+offset*dj,k+offset*dk,
                )
            end
            left_primitive, left_recovery =
                _ct_characteristic_candidate_admissible(
                    ntuple(index -> stencil[index], Val(7)),
                    nx,ny,nz,face_bn,FT(γ),Val(1),
                    troubled_level,
                )
            right_primitive, right_recovery =
                _ct_characteristic_candidate_admissible(
                    ntuple(index -> stencil[index+1], Val(7)),
                    nx,ny,nz,face_bn,FT(γ),Val(2),
                    troubled_level,
                )
        end
        _ct_record_characteristic_recovery!(pos_meta, left_recovery)
        _ct_record_characteristic_recovery!(pos_meta, right_recovery)
    else
        Wm = _ct_characteristic_primitive_sample(
            Q,background_cell,characteristic_background,i-di,j-dj,k-dk,
        )
        Wc = _ct_characteristic_primitive_sample(
            Q,background_cell,characteristic_background,i,j,k,
        )
        Wp = _ct_characteristic_primitive_sample(
            Q,background_cell,characteristic_background,i+di,j+dj,k+dk,
        )
        Wpp = _ct_characteristic_primitive_sample(
            Q,background_cell,characteristic_background,
            i+Int32(2)*di,j+Int32(2)*dj,k+Int32(2)*dk,
        )
        left_primitive = ct_mhd_characteristic_plm_plus(
            Wm, Wc, Wp, nx, ny, nz, face_bn, FT(γ),
        )
        if !_ct_primitive_is_physical(left_primitive)
            left_primitive = Wc
            if pos_meta !== nothing
                ct_record_fallback!(
                    pos_meta, CT_POS_PLM_TO_FIRST_COUNT,
                )
            end
        end
        right_primitive = ct_mhd_characteristic_plm_minus(
            Wc, Wp, Wpp, nx, ny, nz, face_bn, FT(γ),
        )
        if !_ct_primitive_is_physical(right_primitive)
            right_primitive = Wp
            if pos_meta !== nothing
                ct_record_fallback!(
                    pos_meta, CT_POS_PLM_TO_FIRST_COUNT,
                )
            end
        end
    end
    left_primitive = _ct_enforce_isothermal_primitive(left_primitive)
    right_primitive = _ct_enforce_isothermal_primitive(right_primitive)
    if !_ct_characteristic_state_is_admissible(left_primitive) && !interior_left
        owner_left = _ct_reconstruction_owner_primitive(
            Q,i,j,k,nxp,nyp,nzp,Val(DIRECTION),Val(1),local_periodic,
        )
        _ct_characteristic_state_is_admissible(owner_left) &&
            (left_primitive = _ct_enforce_isothermal_primitive(owner_left))
    end
    if !_ct_characteristic_state_is_admissible(right_primitive) && !interior_right
        owner_right = _ct_reconstruction_owner_primitive(
            Q,i,j,k,nxp,nyp,nzp,Val(DIRECTION),Val(2),local_periodic,
        )
        _ct_characteristic_state_is_admissible(owner_right) &&
            (right_primitive = _ct_enforce_isothermal_primitive(owner_right))
    end
    background = nothing
    if background_cell !== nothing
        @inbounds split_ss = FT(2)/(
            area_array[i+di,j+dj,k+dk]+area_array[i,j,k]
        )
        magnetic_left,magnetic_right,background =
            ct_background_split_interface_magnetic(
                Q,background_cell,i,j,k,split_ss,
                nx,ny,nz,background_bn,Val(DIRECTION),troubled_level,
                !both_interior,
            )
        # The CT7 transverse cache spans four tangential ghost layers.  At a
        # physical/periodic corner those deep ghosts may not own a POINT6 B
        # value even though the mapped real-cell primitive above is valid.
        # Close only that non-finite boundary trace with the valid owner's
        # total magnetic field and retain the authoritative face-normal B.
        # This is a local order fallback and does not write Q or face-B.
        if !all(isfinite,magnetic_left) && !interior_left
            magnetic_left = SVector{3,FT}(ct_replace_normal_component(
                left_primitive[6],left_primitive[7],left_primitive[8],
                nx,ny,nz,face_bn,
            ))
        end
        if !all(isfinite,magnetic_right) && !interior_right
            magnetic_right = SVector{3,FT}(ct_replace_normal_component(
                right_primitive[6],right_primitive[7],right_primitive[8],
                nx,ny,nz,face_bn,
            ))
        end
        left_state = ct_primitive_to_conservative_with_magnetic(
            left_primitive,magnetic_left,nx,ny,nz,face_bn,FT(γ),
        )
        right_state = ct_primitive_to_conservative_with_magnetic(
            right_primitive,magnetic_right,nx,ny,nz,face_bn,FT(γ),
        )
    else
        left_state = ct_primitive_to_conservative(
            left_primitive, nx, ny, nz, face_bn, FT(γ),
        )
        right_state = ct_primitive_to_conservative(
            right_primitive, nx, ny, nz, face_bn, FT(γ),
        )
    end
    left_state = ct_impose_face_bn_preserve_p(
        left_state, nx, ny, nz, face_bn,
    )
    right_state = ct_impose_face_bn_preserve_p(
        right_state, nx, ny, nz, face_bn,
    )
    flux_temp=HLLD_Flux(
        left_state,right_state,nx,ny,nz,ch_glm,pos_meta,
        background,Val(false),(left_primitive[5],right_primitive[5]),
    )
    if background !== nothing
        flux_temp = apply_background_split_flux_correction!(
            flux_temp,background,nx,ny,nz,
            _ct_face_velocity(left_state,right_state),
        )
    end
    mass_flux = flux_temp[1]
    density_sum = left_state[1] + right_state[1]
    flux_b = SVector{3,FT}(
        flux_temp[UBX], flux_temp[UBY], flux_temp[UBZ],
    )
    # The independent CT7 face reconstruction spans four tangential halo
    # layers, while the production POINT6 face flux owns only two.  A physical
    # boundary can therefore leave a deep transverse primitive trace invalid
    # even though the actual production face flux at the same location is
    # finite.  Do not let that auxiliary CT7 reconstruction inject NaN into an
    # edge stencil: locally reuse the already accepted characteristic
    # HLLD/HLLE face flux.  This changes neither U nor face-B and only lowers
    # the CT electric sample at the affected boundary trace.
    tangential_halo = Int32(STRUCTURED_FLUX_TANGENTIAL_HALO)
    fi = DIRECTION == 1 ? i-Int32(NG)+Int32(1) :
         i-Int32(NG)+tangential_halo
    fj = DIRECTION == 2 ? j-Int32(NG)+Int32(1) :
         j-Int32(NG)+tangential_halo
    fk = DIRECTION == 3 ? k-Int32(NG)+Int32(1) :
         k-Int32(NG)+tangential_halo
    if !both_interior
        mass_flux,density_sum,flux_b,_ =
            ct_weno7_finite_face_sample_or_production(
                mass_flux,density_sum,flux_b,
                production_flux,production_rho_sum,fi,fj,fk,area,
                area_array,face_i,face_j,face_k,
            )
    end
    etan = ct_face_tangential_electric(
        flux_b, SVector{3,FT}(nx, ny, nz),
    )
    @inbounds spacing = ct_face_normal_spacing(
        Vol[i, j, k], Vol[i+di, j+dj, k+dk], area,
    )
    weight = ct_emf_weight_from_density_sum(
        mass_flux, density_sum, spacing, dt_stage,
    )

    ci = DIRECTION == 1 ? i-NG+1 : i
    cj = DIRECTION == 2 ? j-NG+1 : j
    ck = DIRECTION == 3 ? k-NG+1 : k
    @inbounds begin
        cache[ci, cj, ck, 1] = etan[1]
        cache[ci, cj, ck, 2] = etan[2]
        cache[ci, cj, ck, 3] = etan[3]
        cache[ci, cj, ck, 4] = weight
    end
    return
end

function ct_mhd_characteristic_weno7_cache_i_kernel!(
    Q, cache, area, nx, ny, nz, face_b, Vol,
    nxp, nyp, nzp, ch_glm::FT, dt_stage::FT, mode::Int32,
    background_face=nothing,background_cell=nothing,pos_meta=nothing,
    sensor=nothing,production_flux=nothing,production_rho_sum=nothing,
    local_periodic::NTuple{3,Bool}=(false,false,false),
    skip_inner::Bool=false,
    skip_periodic_transverse::Bool=false,
)
    _ct_mhd_characteristic_weno7_cache_kernel!(
        Q, cache, area, nx, ny, nz,
        face_b, background_face, background_cell, Vol,
        nxp,nyp,nzp,ch_glm,dt_stage,mode,pos_meta,sensor,
        production_flux,production_rho_sum,Val(1),local_periodic,skip_inner,
        skip_periodic_transverse,
    )
end


function ct_mhd_characteristic_weno7_cache_j_kernel!(
    Q, cache, area, nx, ny, nz, face_b, Vol,
    nxp, nyp, nzp, ch_glm::FT, dt_stage::FT, mode::Int32,
    background_face=nothing,background_cell=nothing,pos_meta=nothing,
    sensor=nothing,production_flux=nothing,production_rho_sum=nothing,
    local_periodic::NTuple{3,Bool}=(false,false,false),
    skip_inner::Bool=false,
    skip_periodic_transverse::Bool=false,
)
    _ct_mhd_characteristic_weno7_cache_kernel!(
        Q, cache, area, nx, ny, nz,
        face_b, background_face, background_cell, Vol,
        nxp,nyp,nzp,ch_glm,dt_stage,mode,pos_meta,sensor,
        production_flux,production_rho_sum,Val(2),local_periodic,skip_inner,
        skip_periodic_transverse,
    )
end


function ct_mhd_characteristic_weno7_cache_k_kernel!(
    Q, cache, area, nx, ny, nz, face_b, Vol,
    nxp, nyp, nzp, ch_glm::FT, dt_stage::FT, mode::Int32,
    background_face=nothing,background_cell=nothing,pos_meta=nothing,
    sensor=nothing,production_flux=nothing,production_rho_sum=nothing,
    local_periodic::NTuple{3,Bool}=(false,false,false),
    skip_inner::Bool=false,
    skip_periodic_transverse::Bool=false,
)
    _ct_mhd_characteristic_weno7_cache_kernel!(
        Q, cache, area, nx, ny, nz,
        face_b, background_face, background_cell, Vol,
        nxp,nyp,nzp,ch_glm,dt_stage,mode,pos_meta,sensor,
        production_flux,production_rho_sum,Val(3),local_periodic,skip_inner,
        skip_periodic_transverse,
    )
end
