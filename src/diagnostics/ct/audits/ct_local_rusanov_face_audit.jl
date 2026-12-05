# ─────────────────────────────────────────────────────────────────────────────—
# Phase 1F: default-OFF per-face Rusanov/CT electromagnetic-energy compatibility
# sampler (Host-only, Work Package A5 completion).
#
# Scope (approved): READ-ONLY diagnostic instrumentation + tests + docs. It NEVER
# changes U, Q, face-B, fluxes, RK coefficients, CT operators, reconstruction,
# positivity, BC, MPI or split-field production algorithms. When disabled it
# allocates no scratch, runs no reconstruction and writes no file, so the default
# path is bit-identical.
#
# Why host-only: the one target cell's six faces are replayed by calling the
# EXACT production helper functions (weno7_face_left/right, minmod,
# _structured_state_component, ct_background_split_interface_states,
# ct_impose_face_bn_preserve_p, the CT_FACE_GEOMETRY_MIDPOINT face formula,
# MHD_Rusanov_Flux pressure/lambda logic, apply_background_split_flux_correction!)
# on the CPU arrays of the owning rank. The audit target backend is the CPU path
# (see report). The owner arrays must be CPU `Array`s (GPUArray==Array on the CPU
# backend); on a device backend this path is guarded to a no-op.
#
# For each of the six faces of the target cell at one SSP-RK3 stage (captured at
# the divergence/div audit site):
#   * UL_vec, UR_vec : the production conservative interface states AFTER CT
#     imposes the shared normal field and the background split is applied (the
#     exact states the production Riemann solver consumes);
#   * A_f, outward normal (nx,ny,nz), lambda_max, ch, frozen background face B0;
#   * actual production U5 flux density prodF5 = shared Fx/Fy/Fz[.,5]/A;
#   * the corrected full numerical electromagnetic flux density
#         F_em,num = (S_L+S_R)/2 - S_B0(ubar) - lambda_max/2*(M_R-M_L)
#     (complete Rusanov EM flux INCLUDING the magnetic-energy jump dissipation
#     the earlier Poynting audit omitted), decomposed into (physical, dissipation);
# and the scalar closures
#   ΔME_Riemann = -(dt/V) Σ_f F_em,num_f A_f
#   ΔME_CT      = (|B0+b|²/2μ0)_T2 - (|B0+b|²/2μ0)_T0  (authoritative CT face-B
#                  update increment, split-aware, from the T0/T2 LSQ2 recovery)
#   R           = ΔME_Riemann - ΔME_CT
# plus the six-face production U5 divergence for the closure cross-check.
# ─────────────────────────────────────────────────────────────────────────────—

# Per-face record slot layout (one row of RC_NFACE x RC_PER_REC).
# Columns 1..36 are the legacy Phase-1F scalar layout; 37..81 are the PRODUCER_FLUX
# full applied-decomposition extension (canonical owner, orientation,
# two-sided signs, and the complete total/hydro/em_central/em_diss of the
# ACTUAL production applied face flux).  The consumer side keeps the same
# numeric positions in ct_production_power_audit.jl (PRODUCER_FLUX_RC_*).
const RC_NFACE    = 6            # 1=x_lo 2=x_hi 3=y_lo 4=y_hi 5=z_lo 6=z_hi
const RC_PER_REC  = 81
const RC_FACE      = 1
const RC_AREA      = 2
const RC_NX        = 3
const RC_NY        = 4
const RC_NZ        = 5
const RC_LAMBDA    = 6
const RC_CH        = 7
const RC_B0X       = 8
const RC_B0Y       = 9
const RC_B0Z       = 10
const RC_FEM_D     = 11   # F_em,num per unit area (W/m^2, outward-positive)
const RC_PHYS_D    = 12   # physical (Poynting) share per unit area
const RC_DISS_D    = 13   # dissipation share per unit area
const RC_FEM_TOTAL = 14   # F_em,num * A_f (W)
const RC_PRODF5_D  = 15   # actual production U5 flux density per unit area
const RC_PRODF5_T  = 16   # actual production U5 flux * A_f
const RC_UL        = 17   # 17..25  UL_vec (conservative 9)
const RC_UR        = 26   # 26..34  UR_vec (conservative 9)
const RC_ME_L      = 35   # |B_L|²/2μ0 (full-B magnetic energy per unit volume)
const RC_ME_R      = 36
# PRODUCER_FLUX full-schema extension (37..81).
const RC_OWNER_RANK  = 37  # canonical owner rank
const RC_OWNER_BLOCK = 38  # canonical owner block id
const RC_OWNER_LI    = 39  # canonical owner local cell (real index space)
const RC_OWNER_LJ    = 40
const RC_OWNER_LK    = 41
const RC_ORIENT      = 42  # owner-side: is the captured normal owner-outward? ±1
const RC_ORIENT_OPP  = 43  # opposite side orientation (NaN at block/boundary)
const RC_SIGN_OWNER  = 44  # owner divergence-accumulation sign (+1 lo, -1 hi)
const RC_SIGN_OPP    = 45  # opposite-side sign (NaN when neighbour not a real
                           # cell of this block)
const RC_FLUX_TOTAL_1 = 46 # 46..54 actual production total flux*A (9 comps)
const RC_FLUX_HYDRO_1 = 55 # 55..63 replayed production hydro part *A
const RC_FLUX_EMC_1   = 64 # 64..72 replayed production em_central part *A
const RC_FLUX_EMD_1   = 73 # 73..81 replayed production em_diss part *A
@inline _ct_producer_flux_direction_index(::Val{D}) where {D} = D

# ─── Direction-generic state/component access ─────────────────────────────────
# Component `n` of the cell at normal offset `off` from the reconstruction-thread
# coordinate (c_i,c_j,c_k), for direction `dir`.
@inline function _ctr_state_at(U, Q, dir::Int, c_i, c_j, c_k, off::Int, n::Int)
    if dir == 1
        return _structured_state_component(U, Q, c_i + off, c_j, c_k, n)
    elseif dir == 2
        return _structured_state_component(U, Q, c_i, c_j + off, c_k, n)
    else
        return _structured_state_component(U, Q, c_i, c_j, c_k + off, n)
    end
end

# Shock sensor window ϕ_dir = max(ϕ[c-2 .. c+3]) in the normal direction.
@inline function _ctr_sensor(ϕ, dir::Int, c_i, c_j, c_k)
    m = -typemax(FT)
    for o in -2:3
        v = if dir == 1
            ϕ[c_i + o, c_j, c_k]
        elseif dir == 2
            ϕ[c_i, c_j + o, c_k]
        else
            ϕ[c_i, c_j, c_k + o]
        end
        m = max(m, v)
    end
    return m
end

# Component-wise WENO7 / WENO5-Z / minmod / adaptive-linear reconstruction of one
# face, replicating Conser_reconstruct_i/j/k for this case
# (reconstruction=:conservative).
@inline function _ctr_reconstruct!(
    UL, UR,
    U, Q, ϕ, dir::Int, c_i, c_j, c_k,
    stencil_arr, Δstencil_arr, lin_phi, stencil_R, Δstencil_R,
    S,
)
    ϕ_dir = _ctr_sensor(ϕ, dir, c_i, c_j, c_k)
    local_lin_ϕ = (dir == 1) ? lin_phi[c_i] : lin_phi[c_j, c_k]
    ss = if dir == 1
        FT(2.0) / (S[c_i + Int32(1), c_j, c_k] + S[c_i, c_j, c_k])
    elseif dir == 2
        FT(2.0) / (S[c_i, c_j + Int32(1), c_k] + S[c_i, c_j, c_k])
    else
        FT(2.0) / (S[c_i, c_j, c_k + Int32(1)] + S[c_i, c_j, c_k])
    end

    if ϕ_dir < hybrid_ϕ1
        # Branch A: adaptive linear blend.
        α_adapt = min(ϕ_dir / hybrid_ϕ1, one(FT)) * (one(FT) - local_lin_ϕ)
        for n = 1:Ncons
            accL = zero(FT)
            for s = 1:7
                w = (dir == 1 ? stencil_arr[c_i, s] : stencil_arr[c_j, c_k, s]) +
                    α_adapt * (dir == 1 ? Δstencil_arr[c_i, s] : Δstencil_arr[c_j, c_k, s])
                accL += w * _ctr_state_at(U, Q, dir, c_i, c_j, c_k, s - 4, n)
            end
            UL[n] = accL
            accR = zero(FT)
            for s = 1:7
                w = (dir == 1 ? stencil_R[c_i, s] : stencil_R[c_j, c_k, s]) +
                    α_adapt * (dir == 1 ? Δstencil_R[c_i, s] : Δstencil_R[c_j, c_k, s])
                accR += w * _ctr_state_at(U, Q, dir, c_i, c_j, c_k, 5 - s, n)
            end
            UR[n] = accR
        end
    else
        # Branch B: component-wise WENO.
        for n = 1:Ncons
            VL = SVector{7,FT}(
                ntuple(o -> _ctr_state_at(U, Q, dir, c_i, c_j, c_k, o - 4, n), Val(7)),
            )
            VR = SVector{7,FT}(
                ntuple(o -> _ctr_state_at(U, Q, dir, c_i, c_j, c_k, 5 - o, n), Val(7)),
            )
            valL = zero(FT)
            valR = zero(FT)
            if ϕ_dir < hybrid_ϕ2
                valL = weno7_face_left(VL, ss)
                valR = weno7_face_right(
                    SVector{7,FT}(VR[7], VR[6], VR[5], VR[4], VR[3], VR[2], VR[1]),
                    ss,
                )
            elseif ϕ_dir < hybrid_ϕ3
                WENOϵ2 = FT(1.0e-8)
                # WENO5-Z on slots 2..6 of VL / VR.
                t1 = VL[2] - FT(2)*VL[3] + VL[4]; t2 = VL[2] - FT(4)*VL[3] + FT(3)*VL[4]
                s1L = FT(13)*t1*t1 + FT(3)*t2*t2
                t1 = VL[3] - FT(2)*VL[4] + VL[5]; t2 = VL[3] - VL[5]
                s2L = FT(13)*t1*t1 + FT(3)*t2*t2
                t1 = VL[4] - FT(2)*VL[5] + VL[6]; t2 = FT(3)*VL[4] - FT(4)*VL[5] + VL[6]
                s3L = FT(13)*t1*t1 + FT(3)*t2*t2
                t_d1L = WENOϵ2 + s1L*ss; t_resourceL = WENOϵ2 + s2L*ss; t_d3L = WENOϵ2 + s3L*ss
                if weno_z
                    τ5L = abs(s1L - s3L)*ss
                    α1L = one(FT)*(one(FT)+τ5L/t_d1L)
                    α2L = FT(6.0)*(one(FT)+τ5L/t_resourceL)
                    α3L = FT(3.0)*(one(FT)+τ5L/t_d3L)
                else
                    α1L = one(FT)/(t_d1L*t_d1L); α2L = FT(6.0)/(t_resourceL*t_resourceL); α3L = FT(3.0)/(t_d3L*t_d3L)
                end
                invsumL = one(FT)/(α1L+α2L+α3L)
                v1 = FT(2)*VL[2] - FT(7)*VL[3] + FT(11)*VL[4]
                v2 = -one(FT)*VL[3] + FT(5)*VL[4] + FT(2)*VL[5]
                v3 = FT(2)*VL[4] + FT(5)*VL[5] - one(FT)*VL[6]
                valL = invsumL*(α1L*v1 + α2L*v2 + α3L*v3)*FT(1.0/6.0)

                t1 = VR[2] - FT(2)*VR[3] + VR[4]; t2 = VR[2] - FT(4)*VR[3] + FT(3)*VR[4]
                s1R = FT(13)*t1*t1 + FT(3)*t2*t2
                t1 = VR[3] - FT(2)*VR[4] + VR[5]; t2 = VR[3] - VR[5]
                s2R = FT(13)*t1*t1 + FT(3)*t2*t2
                t1 = VR[4] - FT(2)*VR[5] + VR[6]; t2 = FT(3)*VR[4] - FT(4)*VR[5] + VR[6]
                s3R = FT(13)*t1*t1 + FT(3)*t2*t2
                t_d1R = WENOϵ2 + s1R*ss; t_resourceR = WENOϵ2 + s2R*ss; t_d3R = WENOϵ2 + s3R*ss
                if weno_z
                    τ5R = abs(s1R - s3R)*ss
                    α1R = one(FT)*(one(FT)+τ5R/t_d1R)
                    α2R = FT(6.0)*(one(FT)+τ5R/t_resourceR)
                    α3R = FT(3.0)*(one(FT)+τ5R/t_d3R)
                else
                    α1R = one(FT)/(t_d1R*t_d1R); α2R = FT(6.0)/(t_resourceR*t_resourceR); α3R = FT(3.0)/(t_d3R*t_d3R)
                end
                invsumR = one(FT)/(α1R+α2R+α3R)
                v1 = FT(2)*VR[2] - FT(7)*VR[3] + FT(11)*VR[4]
                v2 = -one(FT)*VR[3] + FT(5)*VR[4] + FT(2)*VR[5]
                v3 = FT(2)*VR[4] + FT(5)*VR[5] - one(FT)*VR[6]
                valR = invsumR*(α1R*v1 + α2R*v2 + α3R*v3)*FT(1.0/6.0)
            else
                valL = VL[4] + FT(0.5)*minmod(VL[4] - VL[3], VL[5] - VL[4])
                valR = VR[4] - FT(0.5)*minmod(VR[3] - VR[4], VR[4] - VR[5])
            end
            UL[n] = valL
            UR[n] = valR
        end
    end

    # First-order fallback (non-strict path), mirrors Conser_reconstruct_i 2229-2250.
    _ρL = UL[1]; _ρR = UR[1]
    _ρuL2 = UL[2]^2 + UL[3]^2 + UL[4]^2
    _ρuR2 = UR[2]^2 + UR[3]^2 + UR[4]^2
    if equation_type == :MHD
        _B2L = UL[6]^2 + UL[7]^2 + UL[8]^2
        _B2R = UR[6]^2 + UR[7]^2 + UR[8]^2
        _eiL = UL[5] - FT(0.5)*_ρuL2/max(_ρL, eps(FT)) - FT(0.5)*_B2L*INV_MU0_SI
        _eiR = UR[5] - FT(0.5)*_ρuR2/max(_ρR, eps(FT)) - FT(0.5)*_B2R*INV_MU0_SI
    else
        _eiL = UL[5] - FT(0.5)*_ρuL2/max(_ρL, eps(FT))
        _eiR = UR[5] - FT(0.5)*_ρuR2/max(_ρR, eps(FT))
    end
    if !(_ρL >= eps(FT)) || !(_eiL >= eps(FT)) || !isfinite(_ρL) || !isfinite(_eiL)
        for n = 1:Ncons
            UL[n] = _ctr_state_at(U, Q, dir, c_i, c_j, c_k, 0, n)
        end
    end
    if !(_ρR >= eps(FT)) || !(_eiR >= eps(FT)) || !isfinite(_ρR) || !isfinite(_eiR)
        for n = 1:Ncons
            UR[n] = _ctr_state_at(U, Q, dir, c_i, c_j, c_k, 1, n)
        end
    end
    return nothing
end

# ─── Midpoint face geometry (CT_FACE_GEOMETRY_MIDPOINT branch) ────────────────
@inline function _ctr_face_geometry(
    bface, b0face, aread, nxd, nyd, nzd, fi, fj, fk,
)
    Area = aread[fi, fj, fk]
    nx = nxd[fi, fj, fk]; ny = nyd[fi, fj, fk]; nz = nzd[fi, fj, fk]
    bg = (b0face === nothing) ? zero(FT) : b0face[fi, fj, fk]
    bn = (bface[fi, fj, fk] + bg) / Area
    b0n = (b0face === nothing) ? zero(FT) : b0face[fi, fj, fk] / Area
    return (Area, nx, ny, nz, bn, b0n)
end

# ─── Production lambda_max (exact MHD_Rusanov_Flux λ on the split states) ─────
# Mirrors riemann_solvers.jl:476-520 for the POST-split / POST-face-Bn interface
# states P_L/P_R (the exact states the production Blend_Flux consumes), with the
# split-aware pressure recovery (mhd_raw_thermo_components_split[5]). `b0_f` is
# the production `_background_face`. This is the authoritative "production λ".
@inline function _ctr_prod_lambda(P_L, P_R, nx, ny, nz, b0_f, ch)
    function side_speed(state)
        ρ = state[1]
        ux = state[2] / ρ; uy = state[3] / ρ; uz = state[4] / ρ
        p = mhd_raw_thermo_components_split(
            ρ, state[2], state[3], state[4], state[5],
            state[6], state[7], state[8],
            b0_f[1], b0_f[2], b0_f[3], FT(γ),
        )[5]
        !(isfinite(ρ) && ρ > zero(FT) && ρ >= density_floor &&
          isfinite(p) && p > zero(FT) && p >= pressure_floor) && return FT(NaN)
        B2 = state[6]^2 + state[7]^2 + state[8]^2
        qn = ux*nx + uy*ny + uz*nz
        return abs(qn) + sqrt(FT(γ)*p/ρ + B2*INV_MU0_SI/ρ)
    end
    return max(side_speed(P_L), side_speed(P_R), ch)
end

# Reproduce the final inviscid face result after FOFC.  The production shared
# flux is read after low-order replacement and transport scaling, so replaying
# only Blend_Flux is not an apples-to-apples decomposition on active faces.
@inline function _ctr_applied_flux_replay(
    flags, fi, fj, fk, ::Val{D}, U,
    Bx_face, By_face, Bz_face, B0x_face, B0y_face, B0z_face, B0_cell,
    Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk,
    area, nx, ny, nz, face_bn,
    P_L, P_R, b0_f, ϕ_dir, hybrid_ϕ1, local_lin_ϕ, splitMethodID, ch,
) where {D}
    if flags !== nothing
        left, right, geometry = _ct_fofc_face_cell_indices(fi, fj, fk, Val(D))
        active, scale = _ct_fofc_face_activity(flags, left, right)
        if active
            left_magnetic = _ct_fofc_cell_magnetic(
                Bx_face, By_face, Bz_face, B0x_face, B0y_face, B0z_face,
                Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj,
                Areak, nxk, nyk, nzk, left,
            )
            right_magnetic = _ct_fofc_cell_magnetic(
                Bx_face, By_face, Bz_face, B0x_face, B0y_face, B0z_face,
                Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj,
                Areak, nxk, nyk, nzk, right,
            )
            left_state = _ct_fofc_cell_state(U, left_magnetic, left)
            right_state = _ct_fofc_cell_state(U, right_magnetic, right)
            area_array = D == 1 ? Areai : (D == 2 ? Areaj : Areak)
            nx_array = D == 1 ? nxi : (D == 2 ? nxj : nxk)
            ny_array = D == 1 ? nyi : (D == 2 ? nyj : nyk)
            nz_array = D == 1 ? nzi : (D == 2 ? nzj : nzk)
            background, left_background, right_background = _ct_fofc_background_interface(
                B0x_face, B0y_face, B0z_face,
                Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj,
                Areak, nxk, nyk, nzk,
                area_array, nx_array, ny_array, nz_array,
                left, right, geometry,
            )
            if background !== nothing
                left_state = ct_impose_magnetic_preserve_p(
                    left_state, background + (left_magnetic - left_background),
                )
                right_state = ct_impose_magnetic_preserve_p(
                    right_state, background + (right_magnetic - right_background),
                )
            end
            left_state = ct_impose_face_bn_preserve_p(left_state, nx, ny, nz, face_bn)
            right_state = ct_impose_face_bn_preserve_p(right_state, nx, ny, nz, face_bn)
            low_order = MHD_HLLE_Flux(
                left_state, right_state, nx, ny, nz, FT(ch), Val(true),
            )
            if background !== nothing
                low_order = apply_background_split_flux_correction!(
                    low_order, background, nx, ny, nz,
                    _ct_face_velocity(left_state, right_state),
                )
            end
            return mhd_scale_flux_result(low_order, scale)
        end
    end
    high_order = Blend_Flux(
        P_L, P_R, nx, ny, nz, ϕ_dir, hybrid_ϕ1, local_lin_ϕ,
        splitMethodID, FT(ch), b0_f, Val(true),
    )
    if b0_f != SVector{3,FT}(zero(FT), zero(FT), zero(FT))
        high_order = apply_background_split_flux_correction!(
            high_order, b0_f, nx, ny, nz, _ct_face_velocity(P_L, P_R),
        )
    end
    return high_order
end

# ─── One-face replay ───────────────────────────────────────────────────────────
# dir 1/2/3 = i/j/k.  (c_i,c_j,c_k) = production reconstruction-thread coords in
# +NG space.  (fi,fj,fk) = geometry face index (its `aread[fi,fj,fk]` is the face
# area).  `total_flux` is the ACTUAL production applied flux * A (the shared
# Fx/Fy/Fz[·,1..9] value at this face, all conservative components); the U5
# density is divided by the face area here so it is consistent with the
# geometry used by the flux kernel.  `owner_meta` = (rank, block, li, lj, lk,
# owner-orientation, owner-sign, is_internal) — the canonical owner, the
# owner-side orientation, and the two-sided signs.  Returns a
# length-RC_PER_REC (81-column, full PRODUCER_FLUX schema) row.
function _ctr_face_record(
    face_label::Int, ::Val{D}, c_i, c_j, c_k, fi, fj, fk,
    U, Q, ϕ, S,
    stencil_arr, Δstencil_arr, lin_phi, stencil_R, Δstencil_R,
    aread, nxd, nyd, nzd, bface, b0face, B0_cell,
    Bx_face, By_face, Bz_face, B0x_face, B0y_face, B0z_face,
    Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk,
    total_flux, ch::Float64, fofc_flags,
    owner_meta,
) where {D}
    dir = Int(D)
    owner_rank, owner_block, o_li, o_lj, o_lk, orient, sign_owner, is_internal = owner_meta
    UL = MVector{Ncons,FT}(ntuple(_ -> zero(FT), Val(Ncons)))
    UR = MVector{Ncons,FT}(ntuple(_ -> zero(FT), Val(Ncons)))
    _ctr_reconstruct!(
        UL, UR, U, Q, ϕ, dir, c_i, c_j, c_k,
        stencil_arr, Δstencil_arr, lin_phi, stencil_R, Δstencil_R, S,
    )
    Area, nx, ny, nz, _Bn_geometry, _B0n_geometry =
        _ctr_face_geometry(bface, b0face, aread, nxd, nyd, nzd, fi, fj, fk)

    # Raw reconstructed states (total B in [6..8] from Q).
    UL_vec = SVector{Ncons,FT}(ntuple(n -> UL[n], Val(Ncons)))
    UR_vec = SVector{Ncons,FT}(ntuple(n -> UR[n], Val(Ncons)))

    b0_f = SVector{3,FT}(zero(FT), zero(FT), zero(FT))
    split_active = B0_cell !== nothing
    P_L = UL_vec
    P_R = UR_vec
    # M6 (diagnostic, default OFF): per-face U5 adjustment applied by
    # ct_impose_magnetic_preserve_p on each side of the face (in J/m³ of the
    # interface state), i.e. the keep-p projection "before -> after" U5 change.
    # The owner-side attribution uses the canonical face orientation (+1 ->
    # owner is the left/UL side, -1 -> owner is the right/UR side).
    pp_du5_L = NaN
    pp_du5_R = NaN
    if split_active
        ss = if dir == 1
            FT(2.0) / (S[c_i + Int32(1), c_j, c_k] + S[c_i, c_j, c_k])
        elseif dir == 2
            FT(2.0) / (S[c_i, c_j + Int32(1), c_k] + S[c_i, c_j, c_k])
        else
            FT(2.0) / (S[c_i, c_j, c_k + Int32(1)] + S[c_i, c_j, c_k])
        end
        # Production split states (perturbation b) -> P_L/P_R + background face.
        sUL, sUR, b0_f = ct_background_split_interface_states(
            UL_vec, UR_vec, Q, B0_cell, c_i, c_j, c_k, ss,
            nx, ny, nz, _B0n_geometry, Val(D),
        )
        P_L = ct_impose_face_bn_preserve_p(sUL, nx, ny, nz, _Bn_geometry)
        P_R = ct_impose_face_bn_preserve_p(sUR, nx, ny, nz, _Bn_geometry)
    end

    # TOTAL-B interface states (post shared-normal imposition): these are what
    # the audit's F_em,num = (S_L+S_R)/2 - S_B0(ubar) - λ/2(M_R-M_L) consumes
    # (S_L/S_R/M use the total recovered field; S_B0 uses the face background).
    T_L = ct_impose_face_bn_preserve_p(UL_vec, nx, ny, nz, _Bn_geometry)
    T_R = ct_impose_face_bn_preserve_p(UR_vec, nx, ny, nz, _Bn_geometry)

    # ── Full applied-decomposition replay (including FOFC) ───────────────────
    # The shared flux was sampled after FOFC replacement/scaling.  Replay the
    # same post-processing before extracting hydro/em_central/em_diss so active
    # faces are compared against the actual applied result.
    ϕ_dir = _ctr_sensor(ϕ, dir, c_i, c_j, c_k)
    local_lin_ϕ = (dir == 1) ? lin_phi[c_i] : lin_phi[c_j, c_k]
    _fL = split_active ? P_L : T_L
    _fR = split_active ? P_R : T_R
    aud = _ctr_applied_flux_replay(
        fofc_flags, fi, fj, fk, Val(D), U,
        Bx_face, By_face, Bz_face, B0x_face, B0y_face, B0z_face, B0_cell,
        Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj,
        Areak, nxk, nyk, nzk,
        Area, nx, ny, nz, _Bn_geometry,
        _fL, _fR, b0_f, ϕ_dir, hybrid_ϕ1, local_lin_ϕ, splitMethodID, ch,
    )
    _replay_total, _replay_hydro, _replay_emc, _replay_emd =
        _ct_producer_flux_flux_parts(aud)

    # Production lambda_max (split states) — the user-specified "生产 lambda_max".
    lam = Float64(_ctr_prod_lambda(P_L, P_R, nx, ny, nz, b0_f, FT(ch)))
    fem = ct_rusanov_em_flux_density(
        T_L, T_R, nx, ny, nz,
        b0_f[1], b0_f[2], b0_f[3],
        FT(lam), INV_MU0_SI, split_active,
    )
    inv_mu0_half = FT(0.5) * INV_MU0_SI
    me_l = inv_mu0_half * (T_L[6]^2 + T_L[7]^2 + T_L[8]^2)
    me_r = inv_mu0_half * (T_R[6]^2 + T_R[7]^2 + T_R[8]^2)

    UL_vec = T_L
    UR_vec = T_R

    row = zeros(Float64, RC_PER_REC)
    row[RC_FACE] = Float64(face_label)
    row[RC_AREA] = Float64(Area)
    row[RC_NX] = Float64(nx); row[RC_NY] = Float64(ny); row[RC_NZ] = Float64(nz)
    row[RC_LAMBDA] = Float64(lam)
    row[RC_CH] = Float64(ch)
    row[RC_B0X] = Float64(b0_f[1]); row[RC_B0Y] = Float64(b0_f[2]); row[RC_B0Z] = Float64(b0_f[3])
    row[RC_FEM_D] = Float64(fem.flux)
    row[RC_PHYS_D] = Float64(fem.physical)
    row[RC_DISS_D] = Float64(fem.dissipation)
    row[RC_FEM_TOTAL] = Float64(fem.flux) * Float64(Area)
    row[RC_PRODF5_D] = Float64(total_flux[5]) / Float64(Area)
    row[RC_PRODF5_T] = Float64(total_flux[5])
    for n = 1:Ncons
        row[RC_UL + n - 1] = Float64(UL_vec[n])
        row[RC_UR + n - 1] = Float64(UR_vec[n])
    end
    row[RC_ME_L] = me_l
    row[RC_ME_R] = me_r
    # PRODUCER_FLUX full-schema extension: canonical owner, orientation, two-sided signs.
    row[RC_OWNER_RANK] = Float64(owner_rank)
    row[RC_OWNER_BLOCK] = Float64(owner_block)
    row[RC_OWNER_LI] = Float64(o_li)
    row[RC_OWNER_LJ] = Float64(o_lj)
    row[RC_OWNER_LK] = Float64(o_lk)
    row[RC_ORIENT] = Float64(orient)
    row[RC_ORIENT_OPP] = is_internal ? Float64(-orient) : Float64(NaN)
    row[RC_SIGN_OWNER] = Float64(sign_owner)
    row[RC_SIGN_OPP] = is_internal ? Float64(-sign_owner) : Float64(NaN)
    # Complete applied decomposition of the actual production flux: the total
    # columns hold the REAL shared-buffer flux*A (all components); the
    # hydro/em_central/em_diss columns hold the replayed production split*A.
    for n = 1:9
        row[RC_FLUX_TOTAL_1 + n - 1] =
            n <= Ncons ? Float64(total_flux[n]) : 0.0
        row[RC_FLUX_HYDRO_1 + n - 1] =
            n <= Ncons ? Float64(_replay_hydro[n]) * Float64(Area) : 0.0
        row[RC_FLUX_EMC_1 + n - 1] =
            n <= Ncons ? Float64(_replay_emc[n]) * Float64(Area) : 0.0
        row[RC_FLUX_EMD_1 + n - 1] =
            n <= Ncons ? Float64(_replay_emd[n]) * Float64(Area) : 0.0
    end
    return row
end

# ─── Per-direction stencil selection (by Val type) ─────────────────────────────
@inline _ctr_stencil(b, ::Val{1}) =
    (b.stencil_i, b.Δstencil_i, b.lin_phi_i, b.stencil_R_i, b.Δstencil_R_i)
@inline _ctr_stencil(b, ::Val{2}) =
    (b.stencil_j, b.Δstencil_j, b.lin_phi_j, b.stencil_R_j, b.Δstencil_R_j)
@inline _ctr_stencil(b, ::Val{3}) =
    (b.stencil_k, b.Δstencil_k, b.lin_phi_k, b.stencil_R_k, b.Δstencil_R_k)

# Producer-native capture lifecycle invariant.  The 4xNcons decomposition at a
# face is written by the SAME kernels (Conser_reconstruct_* -> POINT6 p2a ->
# FOFC replace/scale) that write the final shared Fx/Fy/Fz at the same flux
# index, so a correct chain yields BIT-EXACT equality with the applied flux
# read in ct_rusanov_face_build.  Any difference means the capture at that
# stage/face is stale (uncovered by the p2a/FOFC lifecycle or torn), and the
# audit must refuse to report it as decomposition evidence.
@inline function _ct_producer_flux_capture_matches_flux(total, fluxall)
    matched = true
    @inbounds for n in 1:Ncons
        matched &= (total[n] == fluxall[n])
    end
    return matched
end

# ─── Stale-capture diagnostics (env-gated, default OFF) ───────────────────────
# When the capture-vs-final-flux invariant fails, dump the target face and the
# 5x5 tangential neighborhood of BOTH the capture decomposition and the final
# shared flux (component 5) so an index shift / lifecycle gap is identifiable.
const _CTR_STALE_DUMP_ON = lowercase(get(
    ENV, "OPENCFD_CT_LOCAL_ENERGY_AUDIT_STALE_DUMP", "false",
)) in ("1", "true", "yes", "on")

function _ctr_stale_dump(
    d, qfi, qfj, qfk, fluxall, capture, shared_flux,
)
    _CTR_STALE_DUMP_ON || return nothing
    stale_path = abspath(get(
        ENV,
        "OPENCFD_CT_LOCAL_ENERGY_AUDIT_STALE_DUMP_FILE",
        "ct_local_stale_capture_dump.txt",
    ))
    mkpath(dirname(stale_path))
    part = _ct_producer_flux_direction_index(d)
    cap_total = capture[1]
    open(stale_path, "a") do io
        println(io, "STALE dir=$part qf=($qfi,$qfj,$qfk) fluxall5=",
                Float64(fluxall[5]))
        for p in 1:4
            println(io, "  capture[$p][qf,5]=",
                    Float64(capture[p][qfi, qfj, qfk, 5]))
        end
        for da in -2:2, db in -2:2
            qfi_n = part == 1 ? qfi : qfi + da
            qfj_n = part == 1 ? qfj + da : (part == 2 ? qfj : qfj + db)
            qfk_n = part == 3 ? qfk : qfk + db
            # Neighbor probe may leave the local capture/flux extent at block
            # faces along any axis; skip out-of-range probes instead of faulting.
            if 1 <= qfi_n <= size(cap_total, 1) &&
               1 <= qfj_n <= size(cap_total, 2) &&
               1 <= qfk_n <= size(cap_total, 3) &&
               1 <= qfi_n <= size(shared_flux, 1) &&
               1 <= qfj_n <= size(shared_flux, 2) &&
               1 <= qfk_n <= size(shared_flux, 3)
                println(
                    io,
                    "  nbr d=($da,$db) qf=($qfi_n,$qfj_n,$qfk_n)",
                    " capture=$(Float64(cap_total[qfi_n, qfj_n, qfk_n, 5]))",
                    " shared=$(Float64(shared_flux[qfi_n, qfj_n, qfk_n, 5]))",
                )
            end
        end
    end
    return nothing
end

# ─── Six-face build for the target cell ───────────────────────────────────────
# Reads the production reconstruction inputs directly from `b` (CPU arrays).
# `shared_Fx/Fy/Fz` are the production shared flux buffers used by the div hook.
# `off` is STRUCTURED_FLUX_TANGENTIAL_HALO (==1 here) used to index Fy/Fz.
# `rank`/`block_id` are the canonical owner identity written into every row
# (defaults keep the legacy call shape usable for tests).
function ct_rusanov_face_build(
    b, lcell, shared_Fx, shared_Fy, shared_Fz, off::Int, ch::Float64;
    producer_producer_flux=nothing,
    rank::Integer=0, block_id::Integer=0,
)
    U = b.U; Q = b.Q; ϕ = b.ϕ
    li, lj, lk = lcell
    ii, jj, kk = li + Int32(NG), lj + Int32(NG), lk + Int32(NG)
    ri, rj, rk = li, lj, lk                      # real (face-vertex) index space
    B0_cell = b.B0_cell

    # ACTUAL production applied flux (flux*A, all conservative components) at
    # each face, in real index space.  Component 5 is the legacy U5 scalar;
    # the full 9-vector feeds the PRODUCER_FLUX applied-decomposition columns.
    flux_xl = SVector{Ncons,FT}(ntuple(
        n -> shared_Fx[ri,     rj + off, rk + off, n], Val(Ncons)))
    flux_xh = SVector{Ncons,FT}(ntuple(
        n -> shared_Fx[ri + 1, rj + off, rk + off, n], Val(Ncons)))
    flux_yl = SVector{Ncons,FT}(ntuple(
        n -> shared_Fy[ri + off, rj,     rk + off, n], Val(Ncons)))
    flux_yh = SVector{Ncons,FT}(ntuple(
        n -> shared_Fy[ri + off, rj + 1, rk + off, n], Val(Ncons)))
    flux_zl = SVector{Ncons,FT}(ntuple(
        n -> shared_Fz[ri + off, rj + off, rk,     n], Val(Ncons)))
    flux_zh = SVector{Ncons,FT}(ntuple(
        n -> shared_Fz[ri + off, rj + off, rk + 1, n], Val(Ncons)))

    # Canonical owner + orientation + two-sided signs per face.  Owner sign is
    # the production divergence-accumulation sign (+1 for the lo face, -1 for
    # the hi face, matching the structured update); orientation is whether the
    # captured normal points owner-outward.  `internal` is true when the
    # opposite cell is a real cell of this same block, so the opposite sign is
    # recorded; at block/boundary faces it stays NaN (not invented).
    nx_b = Int(b.Nx); ny_b = Int(b.Ny); nz_b = Int(b.Nz)
    rk_i = Int(rank); bk_i = Int(block_id)
    owner_meta = (
        (rk_i, bk_i, li, lj, lk, -1.0,  1.0, li > 1),
        (rk_i, bk_i, li, lj, lk, +1.0, -1.0, li < nx_b),
        (rk_i, bk_i, li, lj, lk, -1.0,  1.0, lj > 1),
        (rk_i, bk_i, li, lj, lk, +1.0, -1.0, lj < ny_b),
        (rk_i, bk_i, li, lj, lk, -1.0,  1.0, lk > 1),
        (rk_i, bk_i, li, lj, lk, +1.0, -1.0, lk < nz_b),
    )

    # (idx, dir::Val, thread coords, geometry face index, FLUX-space index,
    #  geometry arrays, axial face-B, background face-B, production applied
    #  flux*A, owner meta)
    #
    # The producer capture buffers (shared_producer_flux_* / shared_em_*) live in the
    # FLUX space written by Conser_reconstruct_* and consumed by the POINT6
    # p2a and FOFC replace/scale kernels: the normal index is the real face
    # index (x: 1..Nx+1) and each tangential index carries the
    # STRUCTURED_FLUX_TANGENTIAL_HALO offset (x/y/z: +th on the off-normal
    # axes).  The GEOMETRY arrays (Areai/Bx_face/...) are indexed in +NG
    # space, so the two index triples differ and must be tracked separately.
    # `off` (== STRUCTURED_FLUX_TANGENTIAL_HALO from the only production
    # caller) is the same offset used for the shared_Fx/Fy/Fz reads above, so
    # the capture read hits the exact same face location as the scalar U5.
    faces = (
        (1, Val(1), (ii - 1, jj, kk),     (ii, jj, kk),     (li, lj + off, lk + off), (b.Areai, b.nxi, b.nyi, b.nzi), b.Bx_face, b.B0x_face, flux_xl, owner_meta[1]),
        (2, Val(1), (ii,     jj, kk),     (ii + 1, jj, kk), (li + 1, lj + off, lk + off), (b.Areai, b.nxi, b.nyi, b.nzi), b.Bx_face, b.B0x_face, flux_xh, owner_meta[2]),
        (3, Val(2), (ii, jj - 1, kk),     (ii, jj, kk),     (li + off, lj, lk + off), (b.Areaj, b.nxj, b.nyj, b.nzj), b.By_face, b.B0y_face, flux_yl, owner_meta[3]),
        (4, Val(2), (ii, jj,     kk),     (ii, jj + 1, kk), (li + off, lj + 1, lk + off), (b.Areaj, b.nxj, b.nyj, b.nzj), b.By_face, b.B0y_face, flux_yh, owner_meta[4]),
        (5, Val(3), (ii, jj, kk - 1),     (ii, jj, kk),     (li + off, lj + off, lk), (b.Areak, b.nxk, b.nyk, b.nzk), b.Bz_face, b.B0z_face, flux_zl, owner_meta[5]),
        (6, Val(3), (ii, jj, kk),         (ii, jj, kk + 1), (li + off, lj + off, lk + 1), (b.Areak, b.nxk, b.nyk, b.nzk), b.Bz_face, b.B0z_face, flux_zh, owner_meta[6]),
    )

    rows = Matrix{Float64}(undef, RC_NFACE, RC_PER_REC)
    for (idx, f) in enumerate(faces)
        face_label, d, th_coords, gf, fidx, geo, bface, b0face, fluxall, om = f
        aread, nxd, nyd, nzd = geo
        fi, fj, fk = gf
        qfi, qfj, qfk = fidx          # FLUX-space capture index (not +NG)
        c_i, c_j, c_k = th_coords
        S = aread                       # WENO-scale array == face area array
        stencil_arr, Δstencil_arr, lin_phi, stencil_R, Δstencil_R = _ctr_stencil(b, d)
        row = _ctr_face_record(
            face_label, d, c_i, c_j, c_k, fi, fj, fk,
            U, Q, ϕ, S,
            stencil_arr, Δstencil_arr, lin_phi, stencil_R, Δstencil_R,
            aread, nxd, nyd, nzd, bface, b0face, B0_cell,
            b.Bx_face, b.By_face, b.Bz_face,
            b.B0x_face, b.B0y_face, b.B0z_face,
            b.Areai, b.nxi, b.nyi, b.nzi,
            b.Areaj, b.nxj, b.nyj, b.nzj,
            b.Areak, b.nxk, b.nyk, b.nzk,
            fluxall, ch,
            b.fofc_flag isa Array ? b.fofc_flag : nothing,
            om,
        )
        rows[idx, :] = row
        if producer_producer_flux !== nothing
            capture = producer_producer_flux[_ct_producer_flux_direction_index(d)]
            # The capture-off fallback is a 1x1x1xNcons inert tuple; only a
            # real full-size producer capture may overwrite the decomposition
            # evidence (never read out of bounds, never report replay as
            # producer-native).
            if size(capture[1], 1) > 1
                total_cap = SVector{Ncons,FT}(ntuple(
                    n -> capture[1][qfi, qfj, qfk, n], Val(Ncons)))
                stale = !_ct_producer_flux_capture_matches_flux(total_cap, fluxall)
                if stale
                    _shared = d === Val(1) ? shared_Fx :
                        (d === Val(2) ? shared_Fy : shared_Fz)
                    _ctr_stale_dump(d, qfi, qfj, qfk, fluxall, capture, _shared)
                    for n in 1:9
                        row[RC_FLUX_TOTAL_1+n-1] = NaN
                        row[RC_FLUX_HYDRO_1+n-1] = NaN
                        row[RC_FLUX_EMC_1+n-1] = NaN
                        row[RC_FLUX_EMD_1+n-1] = NaN
                    end
                    rows[idx, :] = row
                else
                    @inbounds for n in 1:9
                        row[RC_FLUX_TOTAL_1+n-1] = Float64(capture[1][qfi,qfj,qfk,n])
                        row[RC_FLUX_HYDRO_1+n-1] = Float64(capture[2][qfi,qfj,qfk,n])
                        row[RC_FLUX_EMC_1+n-1] = Float64(capture[3][qfi,qfj,qfk,n])
                        row[RC_FLUX_EMD_1+n-1] = Float64(capture[4][qfi,qfj,qfk,n])
                    end
                    rows[idx, :] = row
                end
            end
        end
    end
    return rows
end

# Total magnetic energy per unit volume (split-aware) from the recovered
# perturbation field b (== B - B0) plus frozen B0:
#   ME_total = |B0 + b|² / (2 μ0)
# Used for the authoritative CT face-B update increment ΔME_CT.
@inline function ct_audit_me_total(bx, by, bz, b0x, b0y, b0z, inv_mu0)
    tx = Float64(bx) + Float64(b0x)
    ty = Float64(by) + Float64(b0y)
    tz = Float64(bz) + Float64(b0z)
    return Float64(0.5) * Float64(inv_mu0) * (tx*tx + ty*ty + tz*tz)
end

# Magnetic energy per unit volume computed with EXACTLY the same operation
# order as the energy snapshot's `_ct_local_audit_internal_pressure`:
#   ME = inv_mu0 * (0.5*|b0|² + b0·b + 0.5*|b|²)
# so the complete power ledger ΔU5_obs = ΔKE + ΔME + Δeint holds to the
# snapshot's own rounding (the two-different-formula float mismatch is removed
# and power_gap collapses onto u5_closure_residual).
@inline function ct_audit_me_total_snapshot(bx, by, bz, b0x, b0y, b0z, inv_mu0)
    b0 = (Float64(b0x), Float64(b0y), Float64(b0z))
    b = (Float64(bx), Float64(by), Float64(bz))
    b02 = b0[1]*b0[1] + b0[2]*b0[2] + b0[3]*b0[3]
    b2 = b[1]*b[1] + b[2]*b[2] + b[3]*b[3]
    b0db = b0[1]*b[1] + b0[2]*b[2] + b0[3]*b[3]
    return Float64(inv_mu0) * (Float64(0.5)*b02 + b0db + Float64(0.5)*b2)
end

# ─── Pure-CPU closure (unit-testable, no arrays/GPU/MPI) ──────────────────────
# rows: RC_NFACE x RC_PER_REC.  Returns:
#   (dme_riemann, dme_ct, R, sum_fem_total, sum_prodf5_total, dme_riemann_no_visc)
# with
#   ΔME_Riemann = -(dt/V) Σ_f F_em,num_f A_f
#   ΔME_CT      = me_total_t2 - me_total_t0          (authoritative CT increment)
#   R           = ΔME_Riemann - ΔME_CT
# RK1 implies the caller omits any SSP-RK carry (rk_a=1, carry=0).
"""Integrate full-schema logical fluxes using their recorded outward signs.
Legacy 36-column rows must already contain outward-oriented face powers."""
function ct_rusanov_face_closure(
    rows::AbstractMatrix, inv_vol::Float64, dt::Float64,
    me_total_t0::Float64, me_total_t2::Float64,
)
    sum_fem = 0.0
    sum_prod = 0.0
    for f = 1:RC_NFACE
        outward = size(rows, 2) >= RC_ORIENT ? rows[f, RC_ORIENT] : 1.0
        outward in (-1.0, 1.0) || throw(ArgumentError("face orientation must be +1 or -1"))
        sum_fem += outward * rows[f, RC_FEM_TOTAL]
        sum_prod += outward * rows[f, RC_PRODF5_T]
    end
    dme_riemann = -Float64(dt) * inv_vol * sum_fem
    dme_ct = me_total_t2 - me_total_t0
    return (dme_riemann, dme_ct, dme_riemann - dme_ct, sum_fem, sum_prod)
end
