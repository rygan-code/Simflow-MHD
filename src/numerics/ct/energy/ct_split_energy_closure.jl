# Default background-split CT energy closure.
#
# The active staggered field stores b, while the thermodynamic state and the
# Riemann solver use the total field B = B0 + b.  This adapter keeps those two
# representations paired at the SSP-RK stage boundary.  It is intentionally
# independent of the experimental COMPATIBLE/STOKES_ADJOINT/M3/M5 switches.

if !@isdefined(CT_SPLIT_ENERGY_CLOSURE)
    const CT_SPLIT_ENERGY_CLOSURE::Bool = false
end

@inline function _ct_split_magnetic_energy_delta_nothrow(
    before, after, background; inv_mu0=INV_MU0_SI,
)
    bx0, by0, bz0 = background
    bx_b, by_b, bz_b = before
    bx_a, by_a, bz_a = after
    before2 = (bx0 + bx_b)^2 + (by0 + by_b)^2 + (bz0 + bz_b)^2
    after2 = (bx0 + bx_a)^2 + (by0 + by_a)^2 + (bz0 + bz_a)^2
    return FT(0.5) * inv_mu0 * (after2 - before2)
end

@inline function ct_split_magnetic_energy_delta(
    before, after, background; inv_mu0=INV_MU0_SI,
)
    length(before) == 3 && length(after) == 3 && length(background) == 3 ||
        throw(DimensionMismatch("split magnetic states must contain three components"))
    all(isfinite, before) && all(isfinite, after) && all(isfinite, background) ||
        throw(ArgumentError("split magnetic states must be finite"))
    return _ct_split_magnetic_energy_delta_nothrow(
        before, after, background; inv_mu0=inv_mu0,
    )
end

@inline function _ct_split_applied_magnetic_energy_delta_nothrow(
    before, after, base, background, rk_a; inv_mu0=INV_MU0_SI,
)
    return _ct_split_magnetic_energy_delta_nothrow(
        base, after, background; inv_mu0=inv_mu0,
    ) - rk_a * _ct_split_magnetic_energy_delta_nothrow(
        base, before, background; inv_mu0=inv_mu0,
    )
end

@inline function ct_split_applied_magnetic_energy_delta(
    before, after, base, background, rk_a; inv_mu0=INV_MU0_SI,
)
    isfinite(rk_a) && rk_a >= zero(rk_a) || throw(ArgumentError(
        "SSP-RK stage coefficient must be finite and non-negative",
    ))
    length(before) == 3 && length(after) == 3 && length(base) == 3 &&
        length(background) == 3 || throw(DimensionMismatch(
            "split SSP-RK magnetic states must contain three components",
        ))
    all(isfinite, before) && all(isfinite, after) && all(isfinite, base) &&
        all(isfinite, background) || throw(ArgumentError(
            "split SSP-RK magnetic states must be finite",
        ))

    # `after` is the SSP-RK affine output and `before` is the stage input.
    # The production EM flux increment is supplied separately by
    # `ct_split_production_magnetic_energy_delta`; using an Euler candidate in
    # this carry term would count that same increment twice (once here and once
    # in the explicit `-production` leg of the stage correction).
    return _ct_split_applied_magnetic_energy_delta_nothrow(
        before, after, base, background, rk_a; inv_mu0=inv_mu0,
    )
end

@inline function ct_split_production_magnetic_energy_delta(
    em_div, inverse_volume, dt, rk_a,
)
    all(isfinite, (em_div, inverse_volume, dt, rk_a)) || throw(ArgumentError(
        "split production EM closure inputs must be finite",
    ))
    inverse_volume > zero(inverse_volume) || throw(ArgumentError(
        "split production EM closure requires positive inverse volume",
    ))
    dt > zero(dt) || throw(ArgumentError(
        "split production EM closure requires positive dt",
    ))
    rk_a >= zero(rk_a) || throw(ArgumentError(
        "split production EM closure requires non-negative rk_a",
    ))
    return rk_a * dt * inverse_volume * em_div
end

@inline function _ct_split_electromagnetic_kinetic_delta_nothrow(
    rho, momentum_x, momentum_y, momentum_z,
    impulse_x, impulse_y, impulse_z,
)
    hydro_x = momentum_x - impulse_x
    hydro_y = momentum_y - impulse_y
    hydro_z = momentum_z - impulse_z
    return FT(0.5) / rho * (
        momentum_x^2 + momentum_y^2 + momentum_z^2 -
        hydro_x^2 - hydro_y^2 - hydro_z^2
    )
end

@inline function ct_split_electromagnetic_kinetic_delta(
    rho, momentum_x, momentum_y, momentum_z,
    impulse_x, impulse_y, impulse_z,
)
    all(isfinite, (
        rho, momentum_x, momentum_y, momentum_z,
        impulse_x, impulse_y, impulse_z,
    )) || throw(ArgumentError(
        "split electromagnetic kinetic pairing inputs must be finite",
    ))
    rho > zero(rho) || throw(ArgumentError(
        "split electromagnetic kinetic pairing requires positive density",
    ))
    return _ct_split_electromagnetic_kinetic_delta_nothrow(
        rho, momentum_x, momentum_y, momentum_z,
        impulse_x, impulse_y, impulse_z,
    )
end

@inline function _ct_split_fofc_candidate_corrections_nothrow(
    before_b, candidate_b, anchor_b, base_b,
    candidate_hydro, anchor_hydro,
    em_div, em_momentum_div, volume_dt, rk_a,
)
    zero_background = SVector{3,FT}(zero(FT), zero(FT), zero(FT))
    candidate_applied = _ct_split_applied_magnetic_energy_delta_nothrow(
        before_b, candidate_b, base_b, zero_background, rk_a,
    )
    anchor_applied = _ct_split_applied_magnetic_energy_delta_nothrow(
        before_b, anchor_b, base_b, zero_background, rk_a,
    )
    stage_scale = rk_a * volume_dt
    impulse = stage_scale .* em_momentum_div
    candidate_kinetic = _ct_split_electromagnetic_kinetic_delta_nothrow(
        candidate_hydro[1], candidate_hydro[2], candidate_hydro[3],
        candidate_hydro[4], impulse[1], impulse[2], impulse[3],
    )
    candidate = candidate_applied + candidate_kinetic - stage_scale * em_div
    anchor = anchor_applied
    return SVector{2,FT}(candidate, anchor)
end

"""
    ct_split_fofc_candidate_corrections(...)

Return the signed split-energy corrections for the transported FOFC candidate
and its zero-transport SSP-RK anchor.  The FOFC detector runs before the
production split-energy commit, so it must include these two corrections when
testing admissibility; otherwise a stage can pass FOFC and become
non-admissible only when the delayed energy closure is committed.

All magnetic vectors are the recovered *total* field.  `volume_dt` is
`dt/volume` in the solver's inverse-volume convention (stored as `Vol*dt`).
"""
@inline function ct_split_fofc_candidate_corrections(
    before_b, candidate_b, anchor_b, base_b,
    candidate_hydro, anchor_hydro,
    em_div, em_momentum_div, volume_dt, rk_a,
)
    zero_background = SVector{3,FT}(zero(FT), zero(FT), zero(FT))
    candidate_applied = ct_split_applied_magnetic_energy_delta(
        before_b, candidate_b, base_b, zero_background, rk_a,
    )
    anchor_applied = ct_split_applied_magnetic_energy_delta(
        before_b, anchor_b, base_b, zero_background, rk_a,
    )
    stage_scale = rk_a * volume_dt
    impulse = stage_scale .* em_momentum_div
    candidate_kinetic = ct_split_electromagnetic_kinetic_delta(
        candidate_hydro[1], candidate_hydro[2], candidate_hydro[3],
        candidate_hydro[4], impulse[1], impulse[2], impulse[3],
    )
    candidate = candidate_applied + candidate_kinetic - stage_scale * em_div
    # With every transport contribution scaled to zero, the SSP carry can
    # still have a nonlinear magnetic-energy increment at stages 2/3.  That
    # increment is part of the actual delayed closure and therefore part of
    # the admissible convex anchor as well.
    anchor = anchor_applied
    return SVector{2,FT}(candidate, anchor)
end

@inline function ct_split_stage_energy_correction(
    before, after, base, background,
    em_div, inverse_volume, dt, rk_a;
    electromagnetic_kinetic_delta=zero(FT), inv_mu0=INV_MU0_SI,
)
    return ct_split_applied_magnetic_energy_delta(
        before, after, base, background, rk_a; inv_mu0=inv_mu0,
    ) + electromagnetic_kinetic_delta - ct_split_production_magnetic_energy_delta(
        em_div, inverse_volume, dt, rk_a,
    )
end

function ct_split_copy_face_b!(destination, b, nxp, nyp, nzp;
                               threads=(8, 4, 4))
    destination isa Tuple && length(destination) == 3 ||
        throw(ArgumentError("split face-B destination must be a 3-tuple"))
    n1x, n2x, n3x = nxp + 1 + 2*NG, nyp + 2*NG + 1, nzp + 2*NG + 1
    n1y, n2y, n3y = nxp + 2*NG + 1, nyp + 1 + 2*NG, nzp + 2*NG + 1
    n1z, n2z, n3z = nxp + 2*NG + 1, nyp + 2*NG + 1, nzp + 1 + 2*NG
    @gpu_launch threads=threads blocks=(cld(n1x, threads[1]),
                                         cld(n2x, threads[2]),
                                         cld(n3x, threads[3])) ct_backup_face_b_kernel!(
        destination[1], b.Bx_face, Int32(n1x), Int32(n2x), Int32(n3x),
    )
    @gpu_launch threads=threads blocks=(cld(n1y, threads[1]),
                                         cld(n2y, threads[2]),
                                         cld(n3y, threads[3])) ct_backup_face_b_kernel!(
        destination[2], b.By_face, Int32(n1y), Int32(n2y), Int32(n3y),
    )
    @gpu_launch threads=threads blocks=(cld(n1z, threads[1]),
                                         cld(n2z, threads[2]),
                                         cld(n3z, threads[3])) ct_backup_face_b_kernel!(
        destination[3], b.Bz_face, Int32(n1z), Int32(n2z), Int32(n3z),
    )
    return destination
end

@inline function _ct_split_energy_recover_b(
    Bx_face, By_face, Bz_face,
    B0x_face, B0y_face, B0z_face,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    recovery_mode, ii, jj, kk,
)
    recovered = _ct_recover_cell_b_from_face_fluxes(
        Bx_face, By_face, Bz_face,
        Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj,
        Areak, nxk, nyk, nzk, recovery_mode, ii, jj, kk,
        B0x_face, B0y_face, B0z_face,
    )
    if recovery_mode == CT_CELL_B_POINT6 && !all(isfinite, recovered)
        # POINT6 needs a wide transverse face stencil.  At a physical corner
        # or a two-cell periodic slab that stencil can extend beyond the
        # topologically owned face shell even though the six authoritative
        # faces of this real cell are valid.  Recover this one energy trace
        # with the compact LSQ2 operator.  This is a local order fallback only:
        # no face flux or conservative state is modified.
        recovered = _ct_recover_cell_b_from_face_fluxes(
            Bx_face, By_face, Bz_face,
            Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj,
            Areak, nxk, nyk, nzk, CT_CELL_B_LSQ2, ii, jj, kk,
            B0x_face, B0y_face, B0z_face,
        )
    end
    return recovered
end

function ct_split_stage_energy_rhs_kernel!(
    rhs5, U, before_x, before_y, before_z,
    after_x, after_y, after_z,
    base_x, base_y, base_z,
    B0x_face, B0y_face, B0z_face,
    em_x, em_y, em_z,
    emc_x, emd_x, emc_y, emd_y, emc_z, emd_z,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    inverse_volume, dt, rk_a, recovery_mode, nxp, nyp, nzp, cell_offset,
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    (i > nxp || j > nyp || k > nzp) && return
    ii, jj, kk = i + cell_offset, j + cell_offset, k + cell_offset
    before_b = _ct_split_energy_recover_b(
        before_x, before_y, before_z,
        B0x_face, B0y_face, B0z_face,
        Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj,
        Areak, nxk, nyk, nzk, recovery_mode, ii, jj, kk,
    )
    after_b = _ct_split_energy_recover_b(
        after_x, after_y, after_z,
        B0x_face, B0y_face, B0z_face,
        Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj,
        Areak, nxk, nyk, nzk, recovery_mode, ii, jj, kk,
    )
    base_b = _ct_split_energy_recover_b(
        base_x, base_y, base_z,
        B0x_face, B0y_face, B0z_face,
        Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj,
        Areak, nxk, nyk, nzk, recovery_mode, ii, jj, kk,
    )
    recovery_finite = all(isfinite, before_b) && all(isfinite, after_b) &&
                      all(isfinite, base_b)
    # The recovery above returns total B when B0 faces are supplied.  The
    # energy helper therefore uses a zero background and the recovered total
    # vectors directly.  Keeping this explicit avoids a second interpretation
    # of the metric reconstruction in the stage closure.
    zero_background = SVector{3,FT}(zero(FT), zero(FT), zero(FT))
    # `before_b` is the stage input and `after_b` is the RK-combined face
    # state.  The production EM Euler increment is paired separately below,
    # so this carry term intentionally uses the stage input.
    scalar_ok = recovery_finite && isfinite(rk_a) && rk_a >= zero(FT) &&
                isfinite(dt) && dt > zero(FT)
    applied = scalar_ok ? _ct_split_applied_magnetic_energy_delta_nothrow(
        before_b, after_b, base_b, zero_background, rk_a,
    ) : FT(NaN)
    g = Int(STRUCTURED_FLUX_TANGENTIAL_HALO)
    em_div = (
        em_x[i, j + g, k + g] - em_x[i + Int32(1), j + g, k + g] +
        em_y[i + g, j, k + g] - em_y[i + g, j + Int32(1), k + g] +
        em_z[i + g, j + g, k] - em_z[i + g, j + g, k + Int32(1)]
    )
    em_momentum_div = ntuple(Val(3)) do component
        n = component + 1
        (emc_x[i, j + g, k + g, n] + emd_x[i, j + g, k + g, n]) -
        (emc_x[i + Int32(1), j + g, k + g, n] +
         emd_x[i + Int32(1), j + g, k + g, n]) +
        (emc_y[i + g, j, k + g, n] + emd_y[i + g, j, k + g, n]) -
        (emc_y[i + g, j + Int32(1), k + g, n] +
         emd_y[i + g, j + Int32(1), k + g, n]) +
        (emc_z[i + g, j + g, k, n] + emd_z[i + g, j + g, k, n]) -
        (emc_z[i + g, j + g, k + Int32(1), n] +
         emd_z[i + g, j + g, k + Int32(1), n])
    end
    @inbounds if scalar_ok && isfinite(applied) && isfinite(em_div) &&
               all(isfinite, em_momentum_div) &&
               isfinite(inverse_volume[ii, jj, kk]) &&
               inverse_volume[ii, jj, kk] > zero(FT) &&
               isfinite(U[ii, jj, kk, 1]) && U[ii, jj, kk, 1] > zero(FT) &&
               isfinite(U[ii, jj, kk, 2]) && isfinite(U[ii, jj, kk, 3]) &&
               isfinite(U[ii, jj, kk, 4])
        stage_scale = rk_a * dt * inverse_volume[ii, jj, kk]
        impulse_x = stage_scale * em_momentum_div[1]
        impulse_y = stage_scale * em_momentum_div[2]
        impulse_z = stage_scale * em_momentum_div[3]
        if isfinite(stage_scale) && isfinite(impulse_x) &&
           isfinite(impulse_y) && isfinite(impulse_z)
            production = stage_scale * em_div
            electromagnetic_kinetic_delta =
                _ct_split_electromagnetic_kinetic_delta_nothrow(
                    U[ii, jj, kk, 1],
                    U[ii, jj, kk, 2], U[ii, jj, kk, 3], U[ii, jj, kk, 4],
                    impulse_x, impulse_y, impulse_z,
                )
            # Signed residual: this is an algebraic pairing of two stage operators,
            # not an admissibility limiter.  Negative and positive residuals are
            # both committed so no floor or one-sided energy injection is hidden in
            # the default split-field path.  The Maxwell impulse changes kinetic
            # energy, so that work must remain paired with the magnetic increment;
            # otherwise the U5-only correction silently takes it from internal
            # energy while leaving the momentum update intact.
            correction = applied + electromagnetic_kinetic_delta - production
            rate = correction / dt
            rhs5[ii, jj, kk] = isfinite(rate) ? rate : FT(NaN)
        else
            rhs5[ii, jj, kk] = FT(NaN)
        end
    else
        rhs5[ii, jj, kk] = FT(NaN)
    end
    return nothing
end

function ct_split_stage_energy_rhs!(
    rhs5, before, b, dt; threads=(8, 4, 4),
    recovery_mode=ct_cell_b_recovery, rk_a=one(FT),
    em_capture_x=nothing, em_capture_y=nothing, em_capture_z=nothing,
    producer_flux_capture_x=nothing, producer_flux_capture_y=nothing, producer_flux_capture_z=nothing,
)
    CT_SPLIT_ENERGY_CLOSURE || return rhs5
    isfinite(dt) && dt > zero(dt) || throw(ArgumentError(
        "split energy closure requires finite positive dt",
    ))
    isfinite(rk_a) && rk_a >= zero(rk_a) || throw(ArgumentError(
        "split energy closure requires finite non-negative rk_a",
    ))
    em_capture_x === nothing && throw(ArgumentError(
        "split energy closure requires production x-face EM capture",
    ))
    em_capture_y === nothing && throw(ArgumentError(
        "split energy closure requires production y-face EM capture",
    ))
    em_capture_z === nothing && throw(ArgumentError(
        "split energy closure requires production z-face EM capture",
    ))
    for (direction, capture) in (
        (:x, producer_flux_capture_x), (:y, producer_flux_capture_y), (:z, producer_flux_capture_z),
    )
        capture isa Tuple && length(capture) >= 4 || throw(ArgumentError(
            "split energy closure requires production $direction-face " *
            "electromagnetic momentum capture",
        ))
    end
    em_x = ct_capture_total(em_capture_x)
    em_y = ct_capture_total(em_capture_y)
    em_z = ct_capture_total(em_capture_z)
    fill!(rhs5, zero(FT))
    nx, ny, nz = Int(b.Nx), Int(b.Ny), Int(b.Nz)
    nb = (cld(nx, threads[1]), cld(ny, threads[2]), cld(nz, threads[3]))
    @gpu_launch threads=threads blocks=nb ct_split_stage_energy_rhs_kernel!(
        rhs5, b.U, before[1], before[2], before[3],
        b.Bx_face, b.By_face, b.Bz_face,
        b.Bx_face_n, b.By_face_n, b.Bz_face_n,
        b.B0x_face, b.B0y_face, b.B0z_face,
        em_x, em_y, em_z,
        producer_flux_capture_x[3], producer_flux_capture_x[4],
        producer_flux_capture_y[3], producer_flux_capture_y[4],
        producer_flux_capture_z[3], producer_flux_capture_z[4],
        b.Areai, b.nxi, b.nyi, b.nzi,
        b.Areaj, b.nxj, b.nyj, b.nzj,
        b.Areak, b.nxk, b.nyk, b.nzk,
        b.Vol, FT(dt), FT(rk_a), recovery_mode,
        Int32(nx), Int32(ny), Int32(nz), Int32(NG),
    )
    return rhs5
end

function ct_split_stage_energy_budget(
    rhs5, inverse_volume, dt, nxp, nyp, nzp; cell_offset=NG,
)
    isfinite(dt) && dt > zero(dt) || throw(ArgumentError(
        "split energy budget requires finite positive dt",
    ))
    size(rhs5) == size(inverse_volume) || throw(DimensionMismatch(
        "split energy RHS and inverse-volume arrays must have equal size",
    ))
    rhs_h = rhs5 isa Array ? rhs5 : Array(rhs5)
    inverse_volume_h = inverse_volume isa Array ? inverse_volume :
        Array(inverse_volume)
    signed_integral = 0.0
    absolute_integral = 0.0
    positive_integral = 0.0
    negative_integral = 0.0
    correction_density_linf = 0.0
    for k in 1:Int(nzp), j in 1:Int(nyp), i in 1:Int(nxp)
        ii, jj, kk = i + cell_offset, j + cell_offset, k + cell_offset
        inv_volume = Float64(inverse_volume_h[ii, jj, kk])
        rhs = Float64(rhs_h[ii, jj, kk])
        isfinite(inv_volume) && inv_volume > 0.0 || throw(ArgumentError(
            "split energy budget requires finite positive inverse volume",
        ))
        isfinite(rhs) || throw(ArgumentError(
            "split energy budget requires finite correction RHS",
        ))
        delta_density = Float64(dt) * rhs
        contribution = delta_density / inv_volume
        signed_integral += contribution
        absolute_integral += abs(contribution)
        if contribution >= 0.0
            positive_integral += contribution
        else
            negative_integral += contribution
        end
        if abs(delta_density) > correction_density_linf
            correction_density_linf = abs(delta_density)
        end
    end
    return (;
        signed_integral, absolute_integral,
        positive_integral, negative_integral,
        correction_density_linf,
    )
end

function ct_split_stage_energy_commit_kernel!(
    U, E_pert, rhs5, dt, nxp, nyp, nzp,
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    (i > nxp || j > nyp || k > nzp) && return
    ii, jj, kk = i + NG, j + NG, k + NG
    @inbounds begin
        increment = dt * rhs5[ii, jj, kk]
        U[ii, jj, kk, 5] += increment
        if E_pert !== nothing
            # The frozen background energy M(B0) has zero time increment, so
            # E_pert = U5 - M(B0) must receive every signed split-closure
            # correction applied to U5.  Updating only U5 makes the
            # conditioned pressure and the conservative state drift apart.
            E_pert[ii, jj, kk] += increment
        end
    end
    return nothing
end

function ct_split_stage_energy_commit!(b, rhs5, dt; threads=(8, 4, 4))
    CT_SPLIT_ENERGY_CLOSURE || return nothing
    nx, ny, nz = Int(b.Nx), Int(b.Ny), Int(b.Nz)
    @gpu_launch threads=threads blocks=(cld(nx, threads[1]),
                                         cld(ny, threads[2]),
                                         cld(nz, threads[3])) ct_split_stage_energy_commit_kernel!(
        b.U, b.E_pert, rhs5, FT(dt), Int32(nx), Int32(ny), Int32(nz),
    )
    return nothing
end
