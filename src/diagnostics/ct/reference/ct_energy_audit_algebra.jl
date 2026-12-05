# Pure CPU helpers for the read-only CT/split energy audit.
#
# These are free of any GPU/MPI dependency so that the ownership mapping, the
# cell-config parsing, the RK3 U5 closure algebra and the perturbation-b
# mismatch formulas can be unit-tested on the CPU without a device. They are
# shared verbatim by the runtime kernels (src/diagnostics/ct/audits/ct_energy_budget.jl) and
# by the solver hook (src/solver/lifecycle/structured_solver.jl).

if !@isdefined(CT_DIAGNOSTIC_OPTIONS_LOADED)
    include(joinpath(@__DIR__, "..", "..", "..", "core", "config", "ct_diagnostic_options.jl"))
end

# ─── Block-global → local ownership mapping ───────────────────────────────────
# `cell` is a 1-based BLOCK-GLOBAL real-cell coordinate (i,j,k). A rank owns the
# cell iff its local sub-domain (first real local index = block-global ox+1,
# running Nx/Ny/Nz real cells) contains it. Local coordinate = global - ox.
# Returns (owned::Bool, li, lj, lk) with (0,0,0) when not owned.
# This is the single-owner selector for the MPI domain decomposition. For a
# whole-block-per-rank (multi-block) rank ox=oy=oz=0 so global == local and the
# same code path holds.
function ct_audit_global_to_local(
    cell, ox::Integer, oy::Integer, oz::Integer,
    Nx::Integer, Ny::Integer, Nz::Integer,
)
    i, j, k = cell[1]::Int, cell[2]::Int, cell[3]::Int
    lo_i, hi_i = Int(ox) + 1, Int(ox) + Int(Nx)
    lo_j, hi_j = Int(oy) + 1, Int(oy) + Int(Ny)
    lo_k, hi_k = Int(oz) + 1, Int(oz) + Int(Nz)
    if lo_i <= i <= hi_i && lo_j <= j <= hi_j && lo_k <= k <= hi_k
        return (true, i - Int(ox), j - Int(oy), k - Int(oz))
    end
    return (false, 0, 0, 0)
end

# ─── Perturbation-b mismatch formulas ─────────────────────────────────────────
# Given the two coexisting perturbation-b estimators of a background-split CT run
#   b_flux     = Q[B] - B0_cell   (cell-centered, used by the flux path)
#   b_pressure = LSQ/P6 recovery from the evolved perturbation face flux
# and the frozen background B0, return
#   b0dot   = B0 . (b_flux - b_pressure) / mu0   (linear leakage)
#   deficit = |b_flux|^2/(2 mu0) - |b_pressure|^2/(2 mu0)  (quadratic leakage)
# Both vanish when the estimators agree (b_flux == b_pressure). They do NOT
# characterize agreement on their own: they can both be zero for distinct
# equal-norm vectors whose difference is orthogonal to B0. They jointly expose
# the energy-relevant B0-projected and |b|^2-norm mismatch between the two
# estimates, not a converse "zero implies equal" test.
@inline function ct_audit_b_mismatch(
    b_flux, b_pressure, B0, inv_mu0::T,
) where {T}
    dx = b_flux[1] - b_pressure[1]
    dy = b_flux[2] - b_pressure[2]
    dz = b_flux[3] - b_pressure[3]
    b0dot = inv_mu0 * (B0[1]*dx + B0[2]*dy + B0[3]*dz)
    f2 = b_flux[1]^2 + b_flux[2]^2 + b_flux[3]^2
    p2 = b_pressure[1]^2 + b_pressure[2]^2 + b_pressure[3]^2
    deficit = T(0.5) * inv_mu0 * (f2 - p2)
    return (b0dot, deficit)
end

# ─── SSP-RK3 U5 closure algebra ───────────────────────────────────────────────
"""Same-window physical diffusion and net replacement from existing four slots.

The legacy FOFC-named field is a net change between the two sampler windows,
not a trigger/count. A diffusive contribution present in both windows is not
a replacement. Actual FOFC actions must be recorded from their own controller.
"""
@inline function ct_energy_budget_flux_attribution(values)
    length(values)>=4 || throw(ArgumentError("energy flux attribution requires four sampler slots"))
    pre_ideal=Float64(values[1]);pre_nonideal=Float64(values[2])
    applied_total=Float64(values[3]);applied_nonideal=Float64(values[4])
    pre_total=pre_ideal+pre_nonideal
    return (;pre_ideal,pre_nonideal,pre_total,applied_total,
        applied_ideal=applied_total-applied_nonideal,applied_nonideal,
        replacement=applied_total-pre_total)
end

# Mirrors ct_energy_budget_record_stage! (src/diagnostics/ct/audits/ct_energy_budget.jl) for
# the full-block energy budget. All inputs are block-global totals:
#   base  = energy at Un (stage-start base)
#   start = energy at the public state at stage entry
#   before= energy just before the RK combine of this stage
#   post  = energy after this stage's RK combine
#   rk_a  = SSP-RK3 carry coefficient (stage1=1, stage2=1/4, stage3=2/3)
#   ideal_flux_delta, total_flux_delta = accumulated flux contributions
# The SSP-RK3 update combines U = Un + rk_a*(updated - Un), so the energy the
# fluxes are responsible for is rk_a*(before - base) + total_flux_delta, and
# the residual (== 0 for a perfectly closed stage) is
#   post - base - rk_a*(before - base) - total_flux_delta
# which is exactly the energy_flux_closure_residual logged by the budget.
@inline function ct_energy_budget_closure(
    base, start, before, post,
    rk_a, ideal_flux_delta, total_flux_delta,
)
    b = Float64(base)
    st = Float64(start)
    be = Float64(before)
    po = Float64(post)
    rk = Float64(rk_a)
    idl = Float64(ideal_flux_delta)
    tot = Float64(total_flux_delta)
    forcing_energy_delta = be - st
    actual_dU5 = po - be
    base_energy_delta = po - b
    rk_carry_delta = rk * (be - b)
    energy_flux_closure_residual =
        base_energy_delta - rk_carry_delta - tot
    return (
        energy_flux_closure_residual,
        forcing_energy_delta, actual_dU5,
        base_energy_delta, rk_carry_delta,
    )
end

# Unpack the 14-entry vector assembled by ct_energy_budget_record_stage!:
# [1:4] flux deltas, [5:14] base/start/pre/post state totals.
@inline function ct_energy_budget_closure_from_packed(values, rk_a)
    length(values) >= 14 || error(
        "CT energy-budget packed values must contain at least 14 entries",
    )
    return ct_energy_budget_closure(
        values[5], values[6], values[7], values[11],
        rk_a, values[1], values[3],
    )
end

# SSP-RK3 carry coefficients for stages 1/2/3 (matches _structured_rk_a in
# src/solver/lifecycle/structured_solver.jl).
@inline ct_audit_rk_a(stage::Integer) =
    stage == 2 ? Float64(0.25) :
    (stage == 3 ? Float64(2) / Float64(3) : Float64(1))

# Affine "applied" same-stage increment under the SSP-RK3 update
#   U_after = U_base + a*(U_before + dt*L - U_base):
#   A(X) = (X_after - X_base) - a*(X_before - X_base)
# is the part of the observed change NOT carried from earlier stages — the
# exact per-stage flux responsibility, equal to a*dt*L for a closed stage
# (and to the raw X_after - X_before for stage 1, a == 1).  Pure CPU helper
# shared verbatim by the solver hook and the unit suite.
@inline ct_audit_applied_increment(x_base, x_before, x_after, rk_a) =
    (Float64(x_after) - Float64(x_base)) -
    Float64(rk_a) * (Float64(x_before) - Float64(x_base))

# ─── Phase 1D: local per-cell CT energy-compatibility audit algebra ───────────
# Pure CPU helpers shared verbatim by the device kernels and host driver in
# ct_local_energy_audit.jl and by the solver hooks. All of them are free of any
# GPU/MPI dependency so the closure identities and staging arithmetic can be
# unit-tested on the CPU without a device.
# ──────────────────────────────────────────────────────────────────────────────

# Exact finite-increment magnetic-energy center for a finite field update:
#   (|B_after|^2 - |B_before|^2) / 2 === B_mid . (B_after - B_before)
# with B_mid = (B_after + B_before) / 2. Returns
#   (mid_x, mid_y, mid_z, energy_increment, dot_product, identity_residual)
# where energy_increment = (|B_hi|^2-|B_lo|^2)/2, dot_product = B_mid . dB, and
# identity_residual = energy_increment - dot_product must be ~roundoff (0) for
# every pair; this is the identity the audit relies on, and it is tested
# independently in the unit suite.
@inline function ct_audit_magnetic_finite_increment(
    bx_lo, by_lo, bz_lo, bx_hi, by_hi, bz_hi,
)
    mid = SVector{3,Float64}(
        (Float64(bx_lo) + Float64(bx_hi)) / 2,
        (Float64(by_lo) + Float64(by_hi)) / 2,
        (Float64(bz_lo) + Float64(bz_hi)) / 2,
    )
    delta = SVector{3,Float64}(
        Float64(bx_hi) - Float64(bx_lo),
        Float64(by_hi) - Float64(by_lo),
        Float64(bz_hi) - Float64(bz_lo),
    )
    energy_increment =
        0.5 * ((bx_hi^2 + by_hi^2 + bz_hi^2) -
               (bx_lo^2 + by_lo^2 + bz_lo^2))
    dot_product = mid[1] * delta[1] + mid[2] * delta[2] + mid[3] * delta[3]
    return (
        mid[1], mid[2], mid[3],
        energy_increment, dot_product,
        energy_increment - dot_product,
    )
end

# Cell-level SSP-RK3 U5 conservative closure residual, mirroring the exact
# update used by `_structured_flux_rk_update!`:
#   U_after = U_base + a*(U_before + dt*L5_cell - U_base)
# so the residual (roundoff for a correctly sampled stage) is
#   (U_after - U_base) - a*(U_before - U_base) - a*dt*L5_cell
# All five arguments are per-cell U5 densities (same units as U[.,5]).
@inline function ct_local_u5_closure(
    u5_base, u5_before, u5_after,
    rk_a, dt_stage, l5_cell,
)
    b = Float64(u5_base)
    be = Float64(u5_before)
    po = Float64(u5_after)
    rk = Float64(rk_a)
    dt = Float64(dt_stage)
    l5 = Float64(l5_cell)
    residual = (po - b) - rk * (be - b) - rk * dt * l5
    return (residual, po - b, rk * (be - b), rk * dt * l5)
end

# CT face-flux discrete Stokes increment used by ct_stokes_update_i/j/k. Given a
# face flux `phi` and the four line-integrated edge EMFs (hi/lo across the two
# tangential directions), returns (new_phi, curl_flux) where
#   new_phi  = phi - dt*curl_flux
#   curl_flux= (e_hi - e_lo)_k - (e_hi - e_lo)_j   (oriented loop integral)
# A zero EMF (all four === 0) must return new_phi == phi and curl_flux == 0.
@inline function ct_audit_stokes_i(phi, ej_lo, ej_hi, ek_lo, ek_hi, dt)
    curl_flux = (Float64(ek_hi) - Float64(ek_lo)) -
                (Float64(ej_hi) - Float64(ej_lo))
    new_phi = Float64(phi) - Float64(dt) * curl_flux
    return (new_phi, curl_flux)
end

# CT face-flux discrete Stokes increment for the By face, strictly corresponding
# to the production `ct_stokes_update_j(phi, ei_lo, ei_hi, ek_lo, ek_hi, dt) =
# phi - dt*((ei_hi - ei_lo) - (ek_hi - ek_lo))` in src/numerics/ct/magnetic/ct_state.jl.
# The oriented loop integral of the edge EMFs around the By face is
#   curl_flux = (ei_hi - ei_lo) - (ek_hi - ek_lo)
# and Faraday gives new_phi = phi - dt*curl_flux.  A zero EMF (all four === 0)
# must return new_phi == phi and curl_flux == 0.
@inline function ct_audit_stokes_j(phi, ei_lo, ei_hi, ek_lo, ek_hi, dt)
    curl_flux = (Float64(ei_hi) - Float64(ei_lo)) -
                (Float64(ek_hi) - Float64(ek_lo))
    new_phi = Float64(phi) - Float64(dt) * curl_flux
    return (new_phi, curl_flux)
end

# CT face-flux discrete Stokes increment for the Bz face, strictly corresponding
# to the production `ct_stokes_update_k(phi, ei_lo, ei_hi, ej_lo, ej_hi, dt) =
# phi - dt*((ej_hi - ej_lo) - (ei_hi - ei_lo))` in src/numerics/ct/magnetic/ct_state.jl.
# The oriented loop integral of the edge EMFs around the Bz face is
#   curl_flux = (ej_hi - ej_lo) - (ei_hi - ei_lo)
# and Faraday gives new_phi = phi - dt*curl_flux.  A zero EMF (all four === 0)
# must return new_phi == phi and curl_flux == 0.
@inline function ct_audit_stokes_k(phi, ei_lo, ei_hi, ej_lo, ej_hi, dt)
    curl_flux = (Float64(ej_hi) - Float64(ej_lo)) -
                (Float64(ei_hi) - Float64(ei_lo))
    new_phi = Float64(phi) - Float64(dt) * curl_flux
    return (new_phi, curl_flux)
end

# Six-face oriented U5 divergence of the actual shared inviscid/viscous face
# fluxes used by `_structured_flux_rk_update!` (variable=5), including the
# emissive (sign-convention) faces exactly as the update reads them:
#   div5 = (Fx_lo-Fx_hi) + (Fy_lo-Fy_hi) + (Fz_lo-Fz_hi)
#        - ((Fvx_lo-Fvx_hi) + (Fvy_lo-Fvy_hi) + (Fvz_lo-Fvz_hi))
# Returns (inviscid_div, viscous_div, total_div) as EXTENSIVE flux differences
# (before the *Vol*dt scaling), so dt*L5_cell = dt*(inviscid_div-viscous_div).
@inline function ct_audit_six_face_u5_div(
    fx_lo, fx_hi, fy_lo, fy_hi, fz_lo, fz_hi,
    fvx_lo, fvx_hi, fvy_lo, fvy_hi, fvz_lo, fvz_hi,
    viscous_active::Bool,
)
    inviscid = (Float64(fx_lo) - Float64(fx_hi)) +
               (Float64(fy_lo) - Float64(fy_hi)) +
               (Float64(fz_lo) - Float64(fz_hi))
    if viscous_active
        viscous = (Float64(fvx_lo) - Float64(fvx_hi)) +
                  (Float64(fvy_lo) - Float64(fvy_hi)) +
                  (Float64(fvz_lo) - Float64(fvz_hi))
    else
        viscous = 0.0
    end
    return (inviscid, viscous, inviscid - viscous)
end

# RK-stage CT magnetic-energy increment, in "density" units consistent with the
# code's magnetic_energy = |B|^2/(2 mu0):
#   ME_after - ME_before = B_mid . (B_after - B_before) / mu0
# Where `B` here is the recovered cell field used by the audit. This is exactly
# the finite-increment identity scaled by 1/mu0. `inv_mu0` is INV_MU0_SI.
@inline function ct_audit_magnetic_stage_delta(
    bx_before, by_before, bz_before,
    bx_after, by_after, bz_after, inv_mu0,
)
    mid = SVector{3,Float64}(
        (Float64(bx_before) + Float64(bx_after)) / 2,
        (Float64(by_before) + Float64(by_after)) / 2,
        (Float64(bz_before) + Float64(bz_after)) / 2,
    )
    delta = SVector{3,Float64}(
        Float64(bx_after) - Float64(bx_before),
        Float64(by_after) - Float64(by_before),
        Float64(bz_after) - Float64(bz_before),
    )
    return Float64(inv_mu0) * (mid[1] * delta[1] + mid[2] * delta[2] +
                               mid[3] * delta[3])
end

# ─── Phase 1E: per-face Poynting flux closure (Work Package A5) ───────────────
# Closes the Phase-1D audit gap: the curvilinear, CT-consistent Poynting flux
# through each of the six faces of the target cell was NOT emitted before
# (the audit report called this Work Package A5). Here are the pure-CPU
# definitions used both by the unit suite and (verbatim mirrored on the device
# / host) by the default-OFF runtime sampler. All are free of GPU/MPI so the
# algebra, the residual R_compat and the stage ledger identity are unit-tested
# on the CPU alone.
#
# Definitions (per face f of the target cell):
#   * F_em^CT[f]  = ((E_edge × B_face^{n+1/2}) / mu0) · n  (per unit area).
#       E_edge is the actual CT line-integrated edge EMF (the same arrays that
#       drive ct_update_face_b_from_emf); B_face^{n+1/2} is the unique
#       time-centered CT face field B_face^{n+1/2} = (B_before + B_after)/2
#       across THIS stage's face-B Stokes update. On a curvilinear face the
#       face-averaged tangential E is recovered from the two enclosing edge
#       line EMFs in the face tangent plane (exactly the construction of
#       ct_resistive_edge_poynting_flux in ct_state.jl): solve for the tangent
#       coefficients of  A_vec × B_face  and contract with the edge EMFs.
#   * F_em^Riemann[f] = the ideal-MHD Poynting density carried by the production
#       U5 face flux, i.e. the magnetic part of f5 (both total-field and
#       split-field U5 retain B0·b/mu0, so energy flux subtraction is zero):
#         S·n / mu0 = [ |B|^2 (u·n) - (u·B)(B·n) ] / mu0
#       evaluated from the sampled cell state (u from U/Q, B = recovered total
#       cell field) projected on the face normal. In a
#       formally-consistent background-split scheme B_face^{n+1/2} == b_cell
#       and E_edge == E_cell so F_em^Riemann == F_em^CT per face.
#   * R_compat = -(dt/V) * sum_f (F_em^Riemann - F_em^CT)_f * A_f
#       the signed net electromagnetic-energy rate difference between what the
#       U5 flux transports and what the CT face-B update transports into the
#       cell.  R_compat == 0 (to roundoff) is the compatibility criterion;
#       cleanly nonzero R_compat is the incompatibility evidence.
#   * Stage ledger:  dU5_total = dKE + dME_total + d_eint must close to
#       roundoff (the exhausting pressure identity), and the CT magnetic-energy
#       finite increment dME_CT must equal -(dt/V) sum_f F_em^CT A_f in a
#       CT-consistent scheme (Faraday / Poynting).
# ──────────────────────────────────────────────────────────────────────────────

# Replicate ct_resistive_edge_poynting_flux (ct_state.jl) as generic CPU
# arithmetic. It computes  (E·w)/mu0  with  w = area_vec × B_face, which by the
# scalar triple product equals  -(E×B)·area_vec /mu0  — i.e. the through-face
# Poynting power with the production code's INWARD-positive sign (the scalar
# triple product (E×B)·area = E·(B×area) = -E·(area×B) = -E·w).  We keep it
# verbatim so the audit's CT flux matches the code's own residual helper.
#   line_a/line_b : the two face-averaged line-integrated edge EMFs (V·m)
#   tangent_*     : the two face-averaged edge tangent VECTORS (m)
#   area_x..z     : the face area vector n̂ * A (m^2)
#   magnetic_*    : B_face^{n+1/2} (T)
@inline function ct_poynting_ct_inward(
    line_a::T, line_b::T,
    tangent_ax::T, tangent_ay::T, tangent_az::T,
    tangent_bx::T, tangent_by::T, tangent_bz::T,
    area_x::T, area_y::T, area_z::T,
    magnetic_x::T, magnetic_y::T, magnetic_z::T,
    inv_mu0::T, gram_eps::T,
) where {T<:AbstractFloat}
    gram_aa = tangent_ax*tangent_ax + tangent_ay*tangent_ay +
              tangent_az*tangent_az
    gram_ab = tangent_ax*tangent_bx + tangent_ay*tangent_by +
              tangent_az*tangent_bz
    gram_bb = tangent_bx*tangent_bx + tangent_by*tangent_by +
              tangent_bz*tangent_bz
    determinant = gram_aa*gram_bb - gram_ab*gram_ab
    determinant > gram_eps*gram_aa*gram_bb || return T(NaN)
    # w = area_vec × magnetic lies in the face tangent plane.
    wx = area_y*magnetic_z - area_z*magnetic_y
    wy = area_z*magnetic_x - area_x*magnetic_z
    wz = area_x*magnetic_y - area_y*magnetic_x
    rhs_a = tangent_ax*wx + tangent_ay*wy + tangent_az*wz
    rhs_b = tangent_bx*wx + tangent_by*wy + tangent_bz*wz
    coefficient_a = (rhs_a*gram_bb - rhs_b*gram_ab)/determinant
    coefficient_b = (rhs_b*gram_aa - rhs_a*gram_ab)/determinant
    return inv_mu0 * (coefficient_a*line_a + coefficient_b*line_b)
end

# The audit's CT-compatible Poynting, with the OUTWARD-positive sign matching
# both the production Fx/Fy/Fz flux convention and the task formula
#   F_em^CT = ((E_edge × B_face^{n+1/2}) / mu0) · n  (per unit area).
# Through-face outward power = (E×B)·(A n̂)/mu0 = - (E·w)/mu0.
@inline function ct_poynting_ct(
    line_a::T, line_b::T,
    tangent_ax::T, tangent_ay::T, tangent_az::T,
    tangent_bx::T, tangent_by::T, tangent_bz::T,
    area_x::T, area_y::T, area_z::T,
    magnetic_x::T, magnetic_y::T, magnetic_z::T,
    inv_mu0::T, gram_eps::T,
) where {T<:AbstractFloat}
    return -ct_poynting_ct_inward(
        line_a, line_b,
        tangent_ax, tangent_ay, tangent_az,
        tangent_bx, tangent_by, tangent_bz,
        area_x, area_y, area_z,
        magnetic_x, magnetic_y, magnetic_z,
        inv_mu0, gram_eps,
    )
end

# Through-face power per unit area (so the task formula
#   R_compat = -(dt/V) sum_f (F_em^Riemann - F_em^CT)_f A_f
# is dimensionally a power/volume; both F_* are densities). Divide the
# through-face power (which carries A via area_vec) by the face area.
@inline function ct_poynting_ct_density(
    line_a::T, line_b::T,
    tangent_ax::T, tangent_ay::T, tangent_az::T,
    tangent_bx::T, tangent_by::T, tangent_bz::T,
    area_x::T, area_y::T, area_z::T,
    magnetic_x::T, magnetic_y::T, magnetic_z::T,
    inv_mu0::T, gram_eps::T,
    area::T,
) where {T<:AbstractFloat}
    area > zero(T) || return T(NaN)
    power = ct_poynting_ct(
        line_a, line_b,
        tangent_ax, tangent_ay, tangent_az,
        tangent_bx, tangent_by, tangent_bz,
        area_x, area_y, area_z,
        magnetic_x, magnetic_y, magnetic_z,
        inv_mu0, gram_eps,
    )
    return power/area
end

# Riemann (background-corrected ideal-MHD) electromagnetic energy flux density
# per unit area through a face with outward normal n, from a sampled cell state:
#   F_em^Riemann = [ |B|^2 (u·n) - (u·B)(B·n)
#                  - |B0|^2 (u·n) + (u·B0)(B0·n) ] / mu0     (split active)
#   or, when split is inactive, the full total-B Poynting density
#   F_em^Riemann = [ |B|^2 (u·n) - (u·B)(B·n) ] / mu0.
# This is exactly the magnetic (Poynting) part of the production f5_corrected
# (compare apply_background_split_flux_correction! in ct_state.jl); the pure
# hydrodynamic (rho e + 1/2 rho|u|^2 + p)(u·n) part is what is removed here.
@inline function ct_riemann_em_flux_density(
    ux::T, uy::T, uz::T,
    bx::T, by::T, bz::T,
    nx::T, ny::T, nz::T,
    b0x::T, b0y::T, b0z::T,
    inv_mu0::T, split_active::Bool,
) where {T<:AbstractFloat}
    un = ux*nx + uy*ny + uz*nz
    b2 = bx*bx + by*by + bz*bz
    ub = ux*bx + uy*by + uz*bz
    bn = bx*nx + by*ny + bz*nz
    return inv_mu0*(b2*un - ub*bn)
end

# Numerical electromagnetic share of the production MHD Rusanov U5 flux.
# Unlike `ct_riemann_em_flux_density`, this includes the magnetic-energy share
# of the Lax-Friedrichs jump term. `left` and `right` are the exact conservative
# interface states after CT has imposed the shared normal field. Because split U5
# retains B0·b/mu0 without subtracting a background energy flux, the physical EM
# share is the unsplit symmetric average regardless of `split_active`.
@inline function ct_rusanov_em_flux_density(
    left, right,
    nx::T, ny::T, nz::T,
    b0x::T, b0y::T, b0z::T,
    lambda_max::T, inv_mu0::T, split_active::Bool,
) where {T<:AbstractFloat}
    _ = (b0x, b0y, b0z, split_active)
    rho_l = T(left[1])
    rho_r = T(right[1])
    ux_l, uy_l, uz_l = T(left[2])/rho_l, T(left[3])/rho_l, T(left[4])/rho_l
    ux_r, uy_r, uz_r = T(right[2])/rho_r, T(right[3])/rho_r, T(right[4])/rho_r
    bx_l, by_l, bz_l = T(left[6]), T(left[7]), T(left[8])
    bx_r, by_r, bz_r = T(right[6]), T(right[7]), T(right[8])

    physical_l = ct_riemann_em_flux_density(
        ux_l, uy_l, uz_l, bx_l, by_l, bz_l,
        nx, ny, nz, zero(T), zero(T), zero(T), inv_mu0, false,
    )
    physical_r = ct_riemann_em_flux_density(
        ux_r, uy_r, uz_r, bx_r, by_r, bz_r,
        nx, ny, nz, zero(T), zero(T), zero(T), inv_mu0, false,
    )
    me_l = T(0.5)*inv_mu0*(bx_l*bx_l + by_l*by_l + bz_l*bz_l)
    me_r = T(0.5)*inv_mu0*(bx_r*bx_r + by_r*by_r + bz_r*bz_r)
    dissipation = -T(0.5)*lambda_max*(me_r-me_l)

    physical = T(0.5)*(physical_l+physical_r)
    return (
        flux=physical+dissipation,
        physical=physical,
        dissipation=dissipation,
        magnetic_left=me_l,
        magnetic_right=me_r,
    )
end

# Recompute the exact lambda_max expression used by MHD_Rusanov_Flux from a
# sampled pair of production interface states. This stays in the read-only
# audit layer; it does not participate in the production flux evaluation.
@inline function ct_rusanov_lambda_max(
    left, right,
    nx::T, ny::T, nz::T,
    b0x::T, b0y::T, b0z::T,
    gamma::T, ch::T, inv_mu0::T, pressure_floor::T,
    split_active::Bool,
) where {T<:AbstractFloat}
    function side_speed(state)
        rho = T(state[1])
        ux, uy, uz = T(state[2])/rho, T(state[3])/rho, T(state[4])/rho
        bx, by, bz = T(state[6]), T(state[7]), T(state[8])
        kinetic = T(0.5)*rho*(ux*ux+uy*uy+uz*uz)
        magnetic = T(0.5)*inv_mu0*(bx*bx+by*by+bz*bz)
        internal = T(state[5])-kinetic-magnetic
        pressure = (gamma-one(T))*internal
        !(isfinite(rho) && rho > zero(T) && isfinite(pressure) && pressure > zero(T) && pressure >= pressure_floor) && return T(NaN)
        qn = ux*nx+uy*ny+uz*nz
        b2 = bx*bx+by*by+bz*bz
        return abs(qn)+sqrt(gamma*pressure/rho+b2*inv_mu0/rho)
    end
    # The split pressure formula is algebraically the same total-B subtraction
    # for the already reconstructed total-energy state; B0 is retained in the
    # signature to make the sampled production contract explicit.
    _ = (b0x, b0y, b0z, split_active)
    return max(side_speed(left), side_speed(right), ch)
end

# Per-face closure record for one of the six faces of the target cell.
mutable struct CTPoyntingFace
    face::Int                    # 1=x_lo 2=x_hi 3=y_lo 4=y_hi 5=z_lo 6=z_hi
    area::Float64                # |area_vec| (m^2)
    fem_ct::Float64              # CT Poynting density (W/m^2)
    fem_riemann::Float64         # Riemann EM flux density (W/m^2)
    fem_ct_total::Float64        # through-face CT power = fem_ct*area (W)
    fem_riemann_total::Float64   # through-face Riemann power = fem_riemann*area (W)
end

# Convenience builder: from the raw per-face CT edge/tangent/area/B inputs and
# the sampled cell state (u, B, B0, normal, area), compute a filled
# CTPoyntingFace with both densities and totals using the OUTWARD-positive
# convention (F_em^CT and F_em^Riemann both outward). `area` is the face area
# (|area_vec|) and `area_x/y/z` the area vector; `normal_x/y/z` the face normal
# (which for the Riemann density must be the cell-outward normal, consistent
# with the production Fx outward convention).
function ct_poynting_build_face(
    face::Int,
    line_a::Float64, line_b::Float64,
    tangent_ax::Float64, tangent_ay::Float64, tangent_az::Float64,
    tangent_bx::Float64, tangent_by::Float64, tangent_bz::Float64,
    area_x::Float64, area_y::Float64, area_z::Float64,
    magnetic_x::Float64, magnetic_y::Float64, magnetic_z::Float64,
    ux::Float64, uy::Float64, uz::Float64,
    bx::Float64, by::Float64, bz::Float64,
    b0x::Float64, b0y::Float64, b0z::Float64,
    normal_x::Float64, normal_y::Float64, normal_z::Float64,
    inv_mu0::Float64, gram_eps::Float64, split_active::Bool,
)
    area = sqrt(area_x*area_x + area_y*area_y + area_z*area_z)
    fem_ct = ct_poynting_ct_density(
        line_a, line_b,
        tangent_ax, tangent_ay, tangent_az,
        tangent_bx, tangent_by, tangent_bz,
        area_x, area_y, area_z,
        magnetic_x, magnetic_y, magnetic_z,
        inv_mu0, gram_eps, area,
    )
    fem_riemann = ct_riemann_em_flux_density(
        ux, uy, uz, bx, by, bz,
        normal_x, normal_y, normal_z,
        b0x, b0y, b0z, inv_mu0, split_active,
    )
    return CTPoyntingFace(
        face, area, fem_ct, fem_riemann,
        fem_ct*area, fem_riemann*area,
    )
end

# Assemble the full six-face Poynting closure record.  Each of the six entries
# carries the CT-compatible Poynting density and total and the Riemann EM flux
# density and total for that face. Returns the per-face records plus the
# through-cell residual
#   R_compat = -(dt/V) * sum_f (F_em^Riemann_total - F_em^CT_total)_f
# (== -(dt/V) sum_f (fem_riemann - fem_ct)_f A_f), the same-dt stage electromagnetic
# energy-rate mismatch per unit volume that must be balanced in the ledger.
function ct_poynting_closure(
    rk_dt::T, inv_vol::T,
    faces::Vector{CTPoyntingFace},
) where {T<:AbstractFloat}
    sum_riemann = zero(Float64)
    sum_ct = zero(Float64)
    for f in faces
        sum_riemann += f.fem_riemann_total
        sum_ct += f.fem_ct_total
    end
    r_compat = -Float64(rk_dt)*Float64(inv_vol)*(sum_riemann - sum_ct)
    return (faces, r_compat, sum_riemann, sum_ct)
end

# Stage electromagnetic-energy ledger closure.  The exhausting pressure
# identity must close:
#   dU5 = dKE + dME_total + d_eint        (residual ~ roundoff)
# and, in a CT-consistent scheme, the CT magnetic-energy finite increment must
# equal the negative CT Poynting sum minus the electromagnetic work:
#   dME_CT = -(dt/V) sum_f F_em^CT_total_f - em_work
# Returns both residuals plus the differential components.  dME_CT is the
# perturbation-b centre finite increment (ct_audit_magnetic_stage_delta-style).
"""Audit total and magnetic energy. `em_work` is the same-stage integral of
J dot E per cell volume, positive for energy transferred to matter. Omitting
it selects the zero-work case; it must not be inferred from the residual."""
@inline function ct_poynting_ledger_closure(
    du5::Float64, dke::Float64, dme::Float64, deint::Float64,
    rk_dt::Float64, inv_vol::Float64, sum_fem_ct::Float64;
    em_work::Float64=0.0,
)
    isfinite(em_work) || throw(ArgumentError("electromagnetic work must be finite"))
    res1 = du5 - (dke + dme + deint)
    dme_ct_via_poynting = -(rk_dt*inv_vol*sum_fem_ct) - em_work
    res2 = dme - dme_ct_via_poynting
    return (res1, res2, dme_ct_via_poynting)
end

const CT_ENERGY_AUDIT_ALGEBRA_LOADED = true
