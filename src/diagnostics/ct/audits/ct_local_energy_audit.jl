# ─────────────────────────────────────────────────────────────────────────────—
# Phase 1D: default-OFF per-cell CT local energy-compatibility audit.
#
# Scope (approved): read-only diagnostic instrumentation + tests + docs. It
# NEVER changes U, face-B, fluxes, RK coefficients, CT operators, positivity
# behaviour, boundary conditions, MPI semantics, mesh generator or split-field
# production algorithms. When disabled it allocates no scratch, launches no
# kernels, performs no MPI collective and writes no file, so the default path
# is bit-identical.
#
# What it samples at ONE target cell of ONE target block across the SSP-RK3
# stage, at the outline's six sites:
#   T0  stage input state (before shared-face-flux construction)
#   T1  after the U5 divergence update (face-B not yet CT-updated this stage)
#   T2  after the CT face-B update, before cell-B recovery (Q[B] may be stale)
#   T3  after cell-B recovery + stage sync, before the rk_positivity node
#   T4  after the rk_positivity node (post positivity / fallback)
#   T5  at the next-stage seed, before next-stage reconstruction/flux
# plus the six-face U5 flux divergence (from the actual shared Fx/Fy/Fz[.,5]
# with the enabled viscous/nonideal flux) and the exact CT magnetic-energy
# finite increment (B_mid centre). See PHASE1D_TEST_OUTLINE.md for the
# derivations and the audit-gap note on why a strict curvilinear Poynting
# closure is NOT emitted (Work Package A5).
# ─────────────────────────────────────────────────────────────────────────────—

if !@isdefined(MHD_SI_UNITS_LOADED)
    include(joinpath(@__DIR__, "..", "..", "..", "core", "state", "mhd_units.jl"))
end
if !@isdefined(CT_ENERGY_AUDIT_ALGEBRA_LOADED)
    include(joinpath(@__DIR__, "..", "reference", "ct_energy_audit_algebra.jl"))
end
include(joinpath(@__DIR__, "ct_local_rusanov_face_audit.jl"))
include(joinpath(@__DIR__, "ct_production_power_audit.jl"))

# ─── Per-cell energy/state snapshot layout (single-thread kernel output) ──────
const CT_LOCAL_SNAP_LEN = 30
const CT_LOCAL_SNAP_U5       = 1
const CT_LOCAL_SNAP_RHO      = 2
const CT_LOCAL_SNAP_MX       = 3
const CT_LOCAL_SNAP_MY       = 4
const CT_LOCAL_SNAP_MZ       = 5
const CT_LOCAL_SNAP_KINETIC  = 6
const CT_LOCAL_SNAP_BQ       = 7    # 7..9   cell-centered B from Q
const CT_LOCAL_SNAP_BLS      = 10   # 10..12 authoritative LSQ2 face-B recovery
const CT_LOCAL_SNAP_BP6      = 13   # 13..15 point6 face-B recovery (if defined)
const CT_LOCAL_SNAP_ME_BQ    = 16   # |B_Q|^2/(2mu0)
const CT_LOCAL_SNAP_INT_BQ   = 17   # U5 - kinetic - ME_BQ (split-aware)
const CT_LOCAL_SNAP_P_BQ     = 18   # pressure from B_Q
const CT_LOCAL_SNAP_ME_LS    = 19   # |B_lsq2|^2/(2mu0)
const CT_LOCAL_SNAP_INT_LS   = 20
const CT_LOCAL_SNAP_P_LS     = 21
const CT_LOCAL_SNAP_ME_P6    = 22   # |B_point6|^2/(2mu0)
const CT_LOCAL_SNAP_INT_P6   = 23
const CT_LOCAL_SNAP_P_P6     = 24
const CT_LOCAL_SNAP_SPLIT    = 25   # 1 if background-split active, else 0
const CT_LOCAL_SNAP_B0       = 26   # 26..28 frozen background B0_cell
const CT_LOCAL_SNAP_P6_DEF   = 29   # 1 if point6 recovery defined on this path
const CT_LOCAL_SNAP_FACE_OK  = 30   # 1 if CT face-B data available

# ─── Face-B layout (before/base/after + per-face loop-curl) ───────────────────
# All indices are in +NG cell coordinate (the cell is (ii,jj,kk)); the six
# faces are read exactly as ct_recover_cell_b_lsq2_at reads them, and the
# per-face discrete curl uses exactly the edge-EMF index expressions of
# ct_update_face_b_from_emf_kernel!.
const CT_LOCAL_FACEB_LEN = 24
const CT_LOCAL_FACE_GEOM_LEN = 24
# Six applied production faces, each carrying
#   total=(rho,mx,my,mz,U5), EM=(mx,my,mz,U5).
# The face order is x-low, x-high, y-low, y-high, z-low, z-high.
const CT_LOCAL_FACE_TRANSPORT_FIELDS = 9
const CT_LOCAL_FACE_TRANSPORT_LEN = 6 * CT_LOCAL_FACE_TRANSPORT_FIELDS
const CT_RESISTIVE_LOCAL_TRANSPORT_LEN = 11
# 1..6  before: phi_x_lo, phi_x_hi, phi_y_lo, phi_y_hi, phi_z_lo, phi_z_hi
# 7..12 base   : same order (Bx_face_n backup at rk_prepare)
# 13..18 loop-curl (oriented ∮E·dl around each face, same order)
# 19..24 after  : same order (post CT face-B update)

# ─── GPU: one-cell base state (U_base.U5 and J = 1/Vol) ───────────────────────
function ct_local_audit_base_kernel!(acc, Un, Vol, ii, jj, kk)
    if blockIdx().x != Int32(1) || blockIdx().y != Int32(1) ||
       blockIdx().z != Int32(1) || threadIdx().x != Int32(1) ||
       threadIdx().y != Int32(1) || threadIdx().z != Int32(1)
        return
    end
    @inbounds begin
        acc[1] = Un[ii, jj, kk, 5]
        acc[2] = Vol[ii, jj, kk]
    end
    return
end

function ct_local_audit_base!(acc, b, cell_local)
    fill!(acc, zero(FT))
    li, lj, lk = cell_local
    ii, jj, kk = li + Int32(NG), lj + Int32(NG), lk + Int32(NG)
    @gpu_launch threads=(1, 1, 1) blocks=(1, 1, 1) ct_local_audit_base_kernel!(
        acc, b.Un, b.Vol, Int32(ii), Int32(jj), Int32(kk),
    )
    gpu_sync()
    return Float64.(Array(acc))
end

# ─── GPU: one-cell oriented face geometry + frozen background face flux ───────
# Slots 1..18 are six (area-vector x,y,z) rows in the same face order as the
# face-B tuple. Slots 19..24 are the optional split-field background face
# fluxes; they are zero for an unsplit run. This is read-only audit data.
function ct_local_audit_face_geometry_kernel!(
    acc, Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk, B0x_face, B0y_face, B0z_face, ii, jj, kk,
)
    if blockIdx().x != Int32(1) || blockIdx().y != Int32(1) ||
       blockIdx().z != Int32(1) || threadIdx().x != Int32(1) ||
       threadIdx().y != Int32(1) || threadIdx().z != Int32(1)
        return
    end
    @inbounds begin
        # x-low, x-high
        acc[1] = Areai[ii,jj,kk] * nxi[ii,jj,kk]
        acc[2] = Areai[ii,jj,kk] * nyi[ii,jj,kk]
        acc[3] = Areai[ii,jj,kk] * nzi[ii,jj,kk]
        acc[4] = Areai[ii+Int32(1),jj,kk] * nxi[ii+Int32(1),jj,kk]
        acc[5] = Areai[ii+Int32(1),jj,kk] * nyi[ii+Int32(1),jj,kk]
        acc[6] = Areai[ii+Int32(1),jj,kk] * nzi[ii+Int32(1),jj,kk]
        # y-low, y-high
        acc[7] = Areaj[ii,jj,kk] * nxj[ii,jj,kk]
        acc[8] = Areaj[ii,jj,kk] * nyj[ii,jj,kk]
        acc[9] = Areaj[ii,jj,kk] * nzj[ii,jj,kk]
        acc[10] = Areaj[ii,jj+Int32(1),kk] * nxj[ii,jj+Int32(1),kk]
        acc[11] = Areaj[ii,jj+Int32(1),kk] * nyj[ii,jj+Int32(1),kk]
        acc[12] = Areaj[ii,jj+Int32(1),kk] * nzj[ii,jj+Int32(1),kk]
        # z-low, z-high
        acc[13] = Areak[ii,jj,kk] * nxk[ii,jj,kk]
        acc[14] = Areak[ii,jj,kk] * nyk[ii,jj,kk]
        acc[15] = Areak[ii,jj,kk] * nzk[ii,jj,kk]
        acc[16] = Areak[ii,jj,kk+Int32(1)] * nxk[ii,jj,kk+Int32(1)]
        acc[17] = Areak[ii,jj,kk+Int32(1)] * nyk[ii,jj,kk+Int32(1)]
        acc[18] = Areak[ii,jj,kk+Int32(1)] * nzk[ii,jj,kk+Int32(1)]
        if B0x_face !== nothing
            acc[19] = B0x_face[ii,jj,kk]
            acc[20] = B0x_face[ii+Int32(1),jj,kk]
            acc[21] = B0y_face[ii,jj,kk]
            acc[22] = B0y_face[ii,jj+Int32(1),kk]
            acc[23] = B0z_face[ii,jj,kk]
            acc[24] = B0z_face[ii,jj,kk+Int32(1)]
        else
            acc[19] = zero(FT); acc[20] = zero(FT)
            acc[21] = zero(FT); acc[22] = zero(FT)
            acc[23] = zero(FT); acc[24] = zero(FT)
        end
    end
    return
end

function ct_local_audit_face_geometry!(acc, b, cell_local)
    fill!(acc, zero(FT))
    li, lj, lk = cell_local
    ii, jj, kk = li + Int32(NG), lj + Int32(NG), lk + Int32(NG)
    @gpu_launch threads=(1,1,1) blocks=(1,1,1) ct_local_audit_face_geometry_kernel!(
        acc, b.Areai, b.nxi, b.nyi, b.nzi,
        b.Areaj, b.nxj, b.nyj, b.nzj,
        b.Areak, b.nxk, b.nyk, b.nzk,
        b.B0x_face, b.B0y_face, b.B0z_face,
        Int32(ii), Int32(jj), Int32(kk),
    )
    gpu_sync()
    return Float64.(Array(acc))
end

# ─── GPU: one-cell energy/state snapshot ──────────────────────────────────────
# Split-aware internal energy and pressure for a given magnetic-field estimator
# `bvec` plus frozen background `b0`; matches _structured_raw_thermodynamics
# (retains |B0|^2, B0.b and |b|^2 analytically). Module-level so it is legal in
# the device snapshot kernel.
@inline function _ct_local_audit_internal_pressure(
    U, ii, jj, kk, rho, kinetic, bvec, b0, inv_mu0, gamma,
)
    b2 = sum(abs2, bvec)
    b02 = sum(abs2, b0)
    b0db = b0[1]*bvec[1] + b0[2]*bvec[2] + b0[3]*bvec[3]
    @inbounds eint = U[ii, jj, kk, 5] - kinetic - inv_mu0 *
        (FT(0.5)*b02 + b0db + FT(0.5)*b2)
    return (eint, mhd_thermodynamic_pressure(rho, eint, gamma))
end

function ct_local_audit_snapshot_kernel!(
    acc, U, Q,
    Bx_face, By_face, Bz_face,
    B0_cell,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    ii, jj, kk,
    background_split_active::Int32,
)
    # Single thread, single sample. Read-only.
    if blockIdx().x != Int32(1) || blockIdx().y != Int32(1) ||
       blockIdx().z != Int32(1) || threadIdx().x != Int32(1) ||
       threadIdx().y != Int32(1) || threadIdx().z != Int32(1)
        return
    end
    @inbounds begin
        rho = U[ii, jj, kk, 1]
        rho_inv = rho > zero(FT) ? inv(rho) : zero(FT)
        u = U[ii, jj, kk, 2] * rho_inv
        v = U[ii, jj, kk, 3] * rho_inv
        w = U[ii, jj, kk, 4] * rho_inv
        kinetic = FT(0.5) * rho * (u*u + v*v + w*w)

        btotal = ct_cell_magnetic(U, Q, ii, jj, kk)

        if background_split_active == Int32(1) && B0_cell !== nothing
            b0 = SVector{3,FT}(
                B0_cell[ii, jj, kk, 1],
                B0_cell[ii, jj, kk, 2],
                B0_cell[ii, jj, kk, 3],
            )
        else
            b0 = SVector{3,FT}(zero(FT), zero(FT), zero(FT))
        end
        b_flux = SVector{3,FT}(
            btotal[1] - b0[1], btotal[2] - b0[2], btotal[3] - b0[3],
        )

        face_ok = Int32(0)
        b_lsq = SVector{3,FT}(b_flux[1], b_flux[2], b_flux[3])
        b_p6  = SVector{3,FT}(b_flux[1], b_flux[2], b_flux[3])
        if Bx_face !== nothing
            face_ok = Int32(1)
            @static if @isdefined(ct_canonical_recover_cell_b_lsq2) &&
                       @isdefined(ct_canonical_recover_cell_b_point6)
                # CANONICAL_RECOVERY canonical: the audit's two probes route through the
                # canonical API (explicit LSQ2 vs explicit POINT6) so the
                # reported representation residual is measured on the R_p
                # operator family the production path now uses.
                bl = ct_canonical_recover_cell_b_lsq2(
                    Bx_face, By_face, Bz_face,
                    Areai, nxi, nyi, nzi,
                    Areaj, nxj, nyj, nzj,
                    Areak, nxk, nyk, nzk,
                    ii, jj, kk,
                )
                b_lsq = SVector{3,FT}(bl[1], bl[2], bl[3])
                bp = ct_canonical_recover_cell_b_point6(
                    Bx_face, By_face, Bz_face,
                    Areai, nxi, nyi, nzi,
                    Areaj, nxj, nyj, nzj,
                    Areak, nxk, nyk, nzk,
                    ii, jj, kk,
                )
            else
                bl = ct_recover_cell_b_lsq2_at(
                    Bx_face, By_face, Bz_face,
                    Areai, nxi, nyi, nzi,
                    Areaj, nxj, nyj, nzj,
                    Areak, nxk, nyk, nzk,
                    ii, jj, kk,
                )
                b_lsq = SVector{3,FT}(bl[1], bl[2], bl[3])
                bp = ct_recover_cell_b_point6(
                    Bx_face, By_face, Bz_face,
                    Areai, nxi, nyi, nzi,
                    Areaj, nxj, nyj, nzj,
                    Areak, nxk, nyk, nzk,
                    ii, jj, kk,
                )
            end
            b_p6 = SVector{3,FT}(bp[1], bp[2], bp[3])
        end
        p6_def = Int32(1)

        bq_magnetic = FT(0.5) * INV_MU0_SI * sum(abs2, b_flux)
        ls_magnetic = FT(0.5) * INV_MU0_SI * sum(abs2, b_lsq)
        p6_magnetic = FT(0.5) * INV_MU0_SI * sum(abs2, b_p6)

        inv_mu0 = INV_MU0_SI
        # split-aware internal/pressure (matches _structured_raw_thermodynamics)
        int_bq, p_bq = _ct_local_audit_internal_pressure(
            U, ii, jj, kk, rho, kinetic, b_flux, b0, inv_mu0, γ)
        int_ls, p_ls = _ct_local_audit_internal_pressure(
            U, ii, jj, kk, rho, kinetic, b_lsq, b0, inv_mu0, γ)
        int_p6, p_p6 = _ct_local_audit_internal_pressure(
            U, ii, jj, kk, rho, kinetic, b_p6, b0, inv_mu0, γ)

        acc[CT_LOCAL_SNAP_U5]      = U[ii, jj, kk, 5]
        acc[CT_LOCAL_SNAP_RHO]     = rho
        acc[CT_LOCAL_SNAP_MX]      = U[ii, jj, kk, 2]
        acc[CT_LOCAL_SNAP_MY]      = U[ii, jj, kk, 3]
        acc[CT_LOCAL_SNAP_MZ]      = U[ii, jj, kk, 4]
        acc[CT_LOCAL_SNAP_KINETIC] = kinetic
        acc[CT_LOCAL_SNAP_BQ]      = b_flux[1]
        acc[CT_LOCAL_SNAP_BQ + 1]  = b_flux[2]
        acc[CT_LOCAL_SNAP_BQ + 2]  = b_flux[3]
        acc[CT_LOCAL_SNAP_BLS]     = b_lsq[1]
        acc[CT_LOCAL_SNAP_BLS + 1] = b_lsq[2]
        acc[CT_LOCAL_SNAP_BLS + 2] = b_lsq[3]
        acc[CT_LOCAL_SNAP_BP6]     = b_p6[1]
        acc[CT_LOCAL_SNAP_BP6 + 1] = b_p6[2]
        acc[CT_LOCAL_SNAP_BP6 + 2] = b_p6[3]
        acc[CT_LOCAL_SNAP_ME_BQ]   = bq_magnetic
        acc[CT_LOCAL_SNAP_INT_BQ]  = int_bq
        acc[CT_LOCAL_SNAP_P_BQ]    = p_bq
        acc[CT_LOCAL_SNAP_ME_LS]   = ls_magnetic
        acc[CT_LOCAL_SNAP_INT_LS]  = int_ls
        acc[CT_LOCAL_SNAP_P_LS]    = p_ls
        acc[CT_LOCAL_SNAP_ME_P6]   = p6_magnetic
        acc[CT_LOCAL_SNAP_INT_P6]  = int_p6
        acc[CT_LOCAL_SNAP_P_P6]    = p_p6
        acc[CT_LOCAL_SNAP_SPLIT]   = FT(background_split_active)
        acc[CT_LOCAL_SNAP_B0]      = b0[1]
        acc[CT_LOCAL_SNAP_B0 + 1]  = b0[2]
        acc[CT_LOCAL_SNAP_B0 + 2]  = b0[3]
        acc[CT_LOCAL_SNAP_P6_DEF]  = FT(p6_def)
        acc[CT_LOCAL_SNAP_FACE_OK] = FT(face_ok)
    end
    return
end

function ct_local_audit_snapshot!(
    acc, b, cell_local, background_split_active,
)
    fill!(acc, zero(FT))
    li, lj, lk = cell_local
    ii, jj, kk = li + Int32(NG), lj + Int32(NG), lk + Int32(NG)
    @gpu_launch threads=(1, 1, 1) blocks=(1, 1, 1) ct_local_audit_snapshot_kernel!(
        acc, b.U, b.Q,
        b.Bx_face, b.By_face, b.Bz_face,
        b.B0_cell,
        b.Areai, b.nxi, b.nyi, b.nzi,
        b.Areaj, b.nxj, b.nyj, b.nzj,
        b.Areak, b.nxk, b.nyk, b.nzk,
        Int32(ii), Int32(jj), Int32(kk),
        Int32(background_split_active ? 1 : 0),
    )
    gpu_sync()
    return Float64.(Array(acc))
end

# ─── GPU: one-cell six-face U5 flux divergence ────────────────────────────────
# Reads the exact shared inviscid/viscous U5 fluxes used by
# _structured_flux_rk_update! (variable 5), including the viscous/nonideal flux
# when enabled. Returns (extensive) face differences (before *Vol*dt scaling):
#   [1] inviscid_div  = (Fx_lo-Fx_hi)+(Fy_lo-Fy_hi)+(Fz_lo-Fz_hi)
#   [2] viscous_div   = sane difference of Fv fluxes (0 when viscous off)
#   [3] total_div     = inviscid - viscous
function ct_local_audit_fluxdiv_kernel!(
    acc, Fx, Fy, Fz, Fv_x, Fv_y, Fv_z,
    li, lj, lk, viscous_active::Int32,
)
    if blockIdx().x != Int32(1) || blockIdx().y != Int32(1) ||
       blockIdx().z != Int32(1) || threadIdx().x != Int32(1) ||
       threadIdx().y != Int32(1) || threadIdx().z != Int32(1)
        return
    end
    offset = STRUCTURED_FLUX_TANGENTIAL_HALO
    i, j, k = li, lj, lk   # i,j,k are the real-cell face-vertex indices (1-based)
    @inbounds begin
        inviscid =
            Fx[i, j + offset, k + offset, 5] -
            Fx[i + Int32(1), j + offset, k + offset, 5] +
            Fy[i + offset, j, k + offset, 5] -
            Fy[i + offset, j + Int32(1), k + offset, 5] +
            Fz[i + offset, j + offset, k, 5] -
            Fz[i + offset, j + offset, k + Int32(1), 5]
        if viscous_active == Int32(1)
            viscous =
                Fv_x[i, j + offset, k + offset, 5] -
                Fv_x[i + Int32(1), j + offset, k + offset, 5] +
                Fv_y[i + offset, j, k + offset, 5] -
                Fv_y[i + offset, j + Int32(1), k + offset, 5] +
                Fv_z[i + offset, j + offset, k, 5] -
                Fv_z[i + offset, j + offset, k + Int32(1), 5]
        else
            viscous = zero(FT)
        end
        acc[1] = inviscid
        acc[2] = viscous
        acc[3] = inviscid - viscous
    end
    return
end

function ct_local_audit_fluxdiv!(
    acc, b, cell_local, Fx, Fy, Fz, Fv_x, Fv_y, Fv_z,
)
    fill!(acc, zero(FT))
    # The shared flux buffers use the real-cell face-vertex index space (no +NG)
    # exactly like _structured_flux_rk_update! / ct_energy_budget_flux_kernel!.
    li, lj, lk = cell_local
    viscous_active = (viscous || (equation_type == :MHD && resistive)) ? 1 : 0
    @gpu_launch threads=(1, 1, 1) blocks=(1, 1, 1) ct_local_audit_fluxdiv_kernel!(
        acc, Fx, Fy, Fz, Fv_x, Fv_y, Fv_z,
        Int32(li), Int32(lj), Int32(lk), Int32(viscous_active),
    )
    gpu_sync()
    return Float64.(Array(acc))
end

function ct_resistive_local_transport_kernel!(
    acc, Fv_x, Fv_y, Fv_z, emf_x, emf_y, emf_z, inverse_volume,
    hodge_joule_rate, li, lj, lk,
)
    if blockIdx().x != Int32(1) || blockIdx().y != Int32(1) ||
       blockIdx().z != Int32(1) || threadIdx().x != Int32(1) ||
       threadIdx().y != Int32(1) || threadIdx().z != Int32(1)
        return
    end
    offset = STRUCTURED_FLUX_TANGENTIAL_HALO
    ii, jj, kk = li + Int32(NG), lj + Int32(NG), lk + Int32(NG)
    @inbounds begin
        acc[1] = Fv_x[li,            lj+offset, lk+offset, 5]
        acc[2] = Fv_x[li+Int32(1),   lj+offset, lk+offset, 5]
        acc[3] = Fv_y[li+offset,     lj,        lk+offset, 5]
        acc[4] = Fv_y[li+offset,     lj+Int32(1), lk+offset, 5]
        acc[5] = Fv_z[li+offset,     lj+offset, lk, 5]
        acc[6] = Fv_z[li+offset,     lj+offset, lk+Int32(1), 5]
        if hodge_joule_rate === nothing
            acc[7] = emf_x[ii,jj,kk]
            acc[8] = emf_y[ii,jj,kk]
            acc[9] = emf_z[ii,jj,kk]
            acc[11] = INV_MU0_SI * (
                acc[7]^2 + acc[8]^2 + acc[9]^2
            ) / FT(η_mhd)
        else
            acc[7] = zero(FT)
            acc[8] = zero(FT)
            acc[9] = zero(FT)
            acc[11] = hodge_joule_rate[li,lj,lk]
        end
        acc[10] = inverse_volume[ii,jj,kk]
    end
    return
end

function ct_resistive_local_transport!(
    acc, b, cell_local, Fv_x, Fv_y, Fv_z, emf_x, emf_y, emf_z,
    hodge_joule_rate=nothing,
)
    fill!(acc, zero(FT))
    li, lj, lk = cell_local
    @gpu_launch threads=(1,1,1) blocks=(1,1,1) ct_resistive_local_transport_kernel!(
        acc, Fv_x, Fv_y, Fv_z, emf_x, emf_y, emf_z, b.Vol,
        hodge_joule_rate, Int32(li), Int32(lj), Int32(lk),
    )
    gpu_sync()
    return Float64.(Array(acc))
end

function ct_resistive_local_lsq2_rate(
    faceb, face_geom, inverse_volume, split_active::Bool;
    inv_mu0=INV_MU0_SI,
)
    length(faceb) == CT_LOCAL_FACEB_LEN || throw(DimensionMismatch(
        "resistive LSQ2 audit requires the 24-field face-B record",
    ))
    length(face_geom) == CT_LOCAL_FACE_GEOM_LEN || throw(DimensionMismatch(
        "resistive LSQ2 audit requires the 24-field face-geometry record",
    ))
    isfinite(inverse_volume) && inverse_volume > 0 || throw(ArgumentError(
        "resistive LSQ2 audit requires a positive inverse volume",
    ))
    area_vectors = Matrix{Float64}(undef, 6, 3)
    for q in 1:6
        base = 3*(q - 1)
        area_vectors[q,1] = face_geom[base + 1]
        area_vectors[q,2] = face_geom[base + 2]
        area_vectors[q,3] = face_geom[base + 3]
    end
    volume = inv(Float64(inverse_volume))
    op = CTLocalFaceHodgeEnergy(
        area_vectors, volume, Float64(inv_mu0);
        representation=split_active ? :perturbation : :total,
    )
    evolved = ntuple(q -> Float64(faceb[q]), 6)
    # The face-B sampler stores C*E, while Faraday advances dPhi/dt=-C*E.
    face_rate = ntuple(q -> -Float64(faceb[12 + q]), 6)
    background = split_active ?
        ntuple(q -> Float64(face_geom[18 + q]), 6) : nothing
    total = _ct_local_face_total(op, evolved, background)
    magnetic = _ct_local_face_recover_total(op, total)
    magnetic_rate = _ct_local_face_recover_total(op, face_rate)
    integrated_rate = ct_local_face_energy_rate(
        op, evolved, face_rate; background,
    )
    return (
        density_rate=integrated_rate / volume,
        magnetic=magnetic,
        magnetic_rate=magnetic_rate,
    )
end

function ct_resistive_global_energy_rates_kernel!(
    magnetic_rate, joule_rate, energy_rate,
    Bx_face, By_face, Bz_face, B0x_face, B0y_face, B0z_face,
    Ex_edge, Ey_edge, Ez_edge, emf_x, emf_y, emf_z,
    hodge_joule_rate,
    Fv_x, Fv_y, Fv_z,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    inverse_volume, nxp, nyp, nzp,
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    (i > nxp || j > nyp || k > nzp) && return
    ii, jj, kk = i + Int32(NG), j + Int32(NG), k + Int32(NG)
    @inbounds begin
        area_i_lo = SVector(
            Areai[ii,jj,kk]*nxi[ii,jj,kk],
            Areai[ii,jj,kk]*nyi[ii,jj,kk],
            Areai[ii,jj,kk]*nzi[ii,jj,kk],
        )
        area_i_hi = SVector(
            Areai[ii+Int32(1),jj,kk]*nxi[ii+Int32(1),jj,kk],
            Areai[ii+Int32(1),jj,kk]*nyi[ii+Int32(1),jj,kk],
            Areai[ii+Int32(1),jj,kk]*nzi[ii+Int32(1),jj,kk],
        )
        area_j_lo = SVector(
            Areaj[ii,jj,kk]*nxj[ii,jj,kk],
            Areaj[ii,jj,kk]*nyj[ii,jj,kk],
            Areaj[ii,jj,kk]*nzj[ii,jj,kk],
        )
        area_j_hi = SVector(
            Areaj[ii,jj+Int32(1),kk]*nxj[ii,jj+Int32(1),kk],
            Areaj[ii,jj+Int32(1),kk]*nyj[ii,jj+Int32(1),kk],
            Areaj[ii,jj+Int32(1),kk]*nzj[ii,jj+Int32(1),kk],
        )
        area_k_lo = SVector(
            Areak[ii,jj,kk]*nxk[ii,jj,kk],
            Areak[ii,jj,kk]*nyk[ii,jj,kk],
            Areak[ii,jj,kk]*nzk[ii,jj,kk],
        )
        area_k_hi = SVector(
            Areak[ii,jj,kk+Int32(1)]*nxk[ii,jj,kk+Int32(1)],
            Areak[ii,jj,kk+Int32(1)]*nyk[ii,jj,kk+Int32(1)],
            Areak[ii,jj,kk+Int32(1)]*nzk[ii,jj,kk+Int32(1)],
        )
        magnetic = ct_recover_cell_b_lsq2_at(
            Bx_face, By_face, Bz_face,
            Areai, nxi, nyi, nzi,
            Areaj, nxj, nyj, nzj,
            Areak, nxk, nyk, nzk,
            ii, jj, kk, B0x_face, B0y_face, B0z_face,
        )
        rate_i_lo = -(
            (Ez_edge[i,j+Int32(1),k] - Ez_edge[i,j,k]) -
            (Ey_edge[i,j,k+Int32(1)] - Ey_edge[i,j,k])
        )
        rate_i_hi = -(
            (Ez_edge[i+Int32(1),j+Int32(1),k] -
             Ez_edge[i+Int32(1),j,k]) -
            (Ey_edge[i+Int32(1),j,k+Int32(1)] -
             Ey_edge[i+Int32(1),j,k])
        )
        rate_j_lo = -(
            (Ex_edge[i,j,k+Int32(1)] - Ex_edge[i,j,k]) -
            (Ez_edge[i+Int32(1),j,k] - Ez_edge[i,j,k])
        )
        rate_j_hi = -(
            (Ex_edge[i,j+Int32(1),k+Int32(1)] -
             Ex_edge[i,j+Int32(1),k]) -
            (Ez_edge[i+Int32(1),j+Int32(1),k] -
             Ez_edge[i,j+Int32(1),k])
        )
        rate_k_lo = -(
            (Ey_edge[i+Int32(1),j,k] - Ey_edge[i,j,k]) -
            (Ex_edge[i,j+Int32(1),k] - Ex_edge[i,j,k])
        )
        rate_k_hi = -(
            (Ey_edge[i+Int32(1),j,k+Int32(1)] -
             Ey_edge[i,j,k+Int32(1)]) -
            (Ex_edge[i,j+Int32(1),k+Int32(1)] -
             Ex_edge[i,j,k+Int32(1)])
        )
        magnetic_t = ct_recover_cell_b(
            area_i_lo, area_i_hi, area_j_lo, area_j_hi,
            area_k_lo, area_k_hi,
            rate_i_lo, rate_i_hi, rate_j_lo, rate_j_hi,
            rate_k_lo, rate_k_hi,
        )
        volume = inv(inverse_volume[ii,jj,kk])
        magnetic_rate[ii,jj,kk] = volume * INV_MU0_SI * (
            magnetic[1]*magnetic_t[1] + magnetic[2]*magnetic_t[2] +
            magnetic[3]*magnetic_t[3]
        )
        joule_density_rate = hodge_joule_rate === nothing ?
            INV_MU0_SI * (
                emf_x[ii,jj,kk]^2 + emf_y[ii,jj,kk]^2 +
                emf_z[ii,jj,kk]^2
            ) / FT(η_mhd) : hodge_joule_rate[i,j,k]
        joule_rate[ii,jj,kk] = volume * joule_density_rate
        energy_rate[ii,jj,kk] = volume * ct_resistive_energy_rate(
            Fv_x, Fv_y, Fv_z, inverse_volume,
            i, j, k, ii, jj, kk,
        )
    end
    return
end

function ct_resistive_global_energy_rates!(
    scratch, b, Fv_x, Fv_y, Fv_z, emf_x, emf_y, emf_z, nthreads;
    hodge_joule_rate=nothing,
)
    fill!(scratch.magnetic, zero(FT))
    fill!(scratch.joule, zero(FT))
    fill!(scratch.energy, zero(FT))
    blocks = (
        cld(b.Nx, nthreads[1]), cld(b.Ny, nthreads[2]),
        cld(b.Nz, nthreads[3]),
    )
    @gpu_launch threads=nthreads blocks=blocks ct_resistive_global_energy_rates_kernel!(
        scratch.magnetic, scratch.joule, scratch.energy,
        b.Bx_face, b.By_face, b.Bz_face,
        b.B0x_face, b.B0y_face, b.B0z_face,
        b.Ex_edge, b.Ey_edge, b.Ez_edge, emf_x, emf_y, emf_z,
        hodge_joule_rate,
        Fv_x, Fv_y, Fv_z,
        b.Areai, b.nxi, b.nyi, b.nzi,
        b.Areaj, b.nxj, b.nyj, b.nzj,
        b.Areak, b.nxk, b.nyk, b.nzk,
        b.Vol, Int32(b.Nx), Int32(b.Ny), Int32(b.Nz),
    )
    gpu_sync()
    return (
        magnetic=sum(Float64, Array(scratch.magnetic)),
        joule=sum(Float64, Array(scratch.joule)),
        energy=sum(Float64, Array(scratch.energy)),
    )
end

# ─── GPU: exact applied six-face conservative/EM transport ───────────────────
@inline function _ct_local_audit_store_face_transport!(
    acc, base, total, em_central, em_diss, em_energy, fi, fj, fk,
)
    @inbounds begin
        acc[base] = total[fi, fj, fk, 1]
        acc[base + 1] = total[fi, fj, fk, 2]
        acc[base + 2] = total[fi, fj, fk, 3]
        acc[base + 3] = total[fi, fj, fk, 4]
        acc[base + 4] = total[fi, fj, fk, 5]
        acc[base + 5] = em_central[fi, fj, fk, 2] + em_diss[fi, fj, fk, 2]
        acc[base + 6] = em_central[fi, fj, fk, 3] + em_diss[fi, fj, fk, 3]
        acc[base + 7] = em_central[fi, fj, fk, 4] + em_diss[fi, fj, fk, 4]
        acc[base + 8] = em_energy[fi, fj, fk]
    end
    return nothing
end

function ct_local_audit_face_transport_kernel!(
    acc, Fx, Fy, Fz,
    em_x, em_y, em_z,
    emc_x, emd_x, emc_y, emd_y, emc_z, emd_z,
    li, lj, lk,
)
    if blockIdx().x != Int32(1) || blockIdx().y != Int32(1) ||
       blockIdx().z != Int32(1) || threadIdx().x != Int32(1) ||
       threadIdx().y != Int32(1) || threadIdx().z != Int32(1)
        return
    end
    g = Int32(STRUCTURED_FLUX_TANGENTIAL_HALO)
    stride = CT_LOCAL_FACE_TRANSPORT_FIELDS
    _ct_local_audit_store_face_transport!(
        acc, 1, Fx, emc_x, emd_x, em_x, li, lj + g, lk + g,
    )
    _ct_local_audit_store_face_transport!(
        acc, 1 + stride, Fx, emc_x, emd_x, em_x,
        li + Int32(1), lj + g, lk + g,
    )
    _ct_local_audit_store_face_transport!(
        acc, 1 + 2*stride, Fy, emc_y, emd_y, em_y, li + g, lj, lk + g,
    )
    _ct_local_audit_store_face_transport!(
        acc, 1 + 3*stride, Fy, emc_y, emd_y, em_y,
        li + g, lj + Int32(1), lk + g,
    )
    _ct_local_audit_store_face_transport!(
        acc, 1 + 4*stride, Fz, emc_z, emd_z, em_z, li + g, lj + g, lk,
    )
    _ct_local_audit_store_face_transport!(
        acc, 1 + 5*stride, Fz, emc_z, emd_z, em_z,
        li + g, lj + g, lk + Int32(1),
    )
    return
end

function ct_local_audit_face_transport!(
    acc, cell_local,
    Fx, Fy, Fz,
    em_capture_x, em_capture_y, em_capture_z,
    producer_flux_capture_x, producer_flux_capture_y, producer_flux_capture_z,
)
    fill!(acc, zero(FT))
    li, lj, lk = cell_local
    em_x = ct_capture_total(em_capture_x)
    em_y = ct_capture_total(em_capture_y)
    em_z = ct_capture_total(em_capture_z)
    @gpu_launch threads=(1, 1, 1) blocks=(1, 1, 1) ct_local_audit_face_transport_kernel!(
        acc, Fx, Fy, Fz,
        em_x, em_y, em_z,
        producer_flux_capture_x[3], producer_flux_capture_x[4],
        producer_flux_capture_y[3], producer_flux_capture_y[4],
        producer_flux_capture_z[3], producer_flux_capture_z[4],
        Int32(li), Int32(lj), Int32(lk),
    )
    gpu_sync()
    return Float64.(Array(acc))
end

function ct_local_audit_split_correction_kernel!(acc, rhs5, ii, jj, kk, dt)
    if blockIdx().x == Int32(1) && blockIdx().y == Int32(1) &&
       blockIdx().z == Int32(1) && threadIdx().x == Int32(1) &&
       threadIdx().y == Int32(1) && threadIdx().z == Int32(1)
        @inbounds acc[1] = dt * rhs5[ii, jj, kk]
    end
    return
end

function ct_local_audit_split_correction!(acc, rhs5, cell_local, dt)
    fill!(acc, zero(FT))
    li, lj, lk = cell_local
    @gpu_launch threads=(1, 1, 1) blocks=(1, 1, 1) ct_local_audit_split_correction_kernel!(
        acc, rhs5,
        Int32(li + NG), Int32(lj + NG), Int32(lk + NG), FT(dt),
    )
    gpu_sync()
    return Float64(Array(acc)[1])
end

# ─── GPU: one-cell face-B before/base/loop-curl (+ after) ─────────────────────
function ct_local_audit_faceb_kernel!(
    acc, Bx_face, By_face, Bz_face,
    Bx_face_n, By_face_n, Bz_face_n,
    Ex_edge, Ey_edge, Ez_edge,
    ii, jj, kk, mode::Int32,
)
    # mode 1 (pre-update): fill 1..18 (before, base, loop-curl).
    # mode 2 (post-update): fill 19..24 (after).
    if blockIdx().x != Int32(1) || blockIdx().y != Int32(1) ||
       blockIdx().z != Int32(1) || threadIdx().x != Int32(1) ||
       threadIdx().y != Int32(1) || threadIdx().z != Int32(1)
        return
    end
    i = ii - Int32(NG)
    j = jj - Int32(NG)
    k = kk - Int32(NG)
    @inbounds begin
        if mode == Int32(1)
            # Bx faces
            acc[1]  = Bx_face[ii, jj, kk]
            acc[2]  = Bx_face[ii + Int32(1), jj, kk]
            # By faces
            acc[3]  = By_face[ii, jj, kk]
            acc[4]  = By_face[ii, jj + Int32(1), kk]
            # Bz faces
            acc[5]  = Bz_face[ii, jj, kk]
            acc[6]  = Bz_face[ii, jj, kk + Int32(1)]
            # base backups
            acc[7]  = Bx_face_n[ii, jj, kk]
            acc[8]  = Bx_face_n[ii + Int32(1), jj, kk]
            acc[9]  = By_face_n[ii, jj, kk]
            acc[10] = By_face_n[ii, jj + Int32(1), kk]
            acc[11] = Bz_face_n[ii, jj, kk]
            acc[12] = Bz_face_n[ii, jj, kk + Int32(1)]
            # per-face loop curl (oriented ∮E·dl), same index expressions as
            # ct_update_face_b_from_emf_kernel!.
            acc[13] = (Ez_edge[i, j + Int32(1), k] - Ez_edge[i, j, k]) -
                      (Ey_edge[i, j, k + Int32(1)] - Ey_edge[i, j, k])      # Bx lo
            acc[14] = (Ez_edge[i + Int32(1), j + Int32(1), k] -
                       Ez_edge[i + Int32(1), j, k]) -
                      (Ey_edge[i + Int32(1), j, k + Int32(1)] -
                       Ey_edge[i + Int32(1), j, k])                          # Bx hi
            acc[15] = (Ex_edge[i, j, k + Int32(1)] - Ex_edge[i, j, k]) -
                      (Ez_edge[i + Int32(1), j, k] - Ez_edge[i, j, k])      # By lo
            acc[16] = (Ex_edge[i, j + Int32(1), k + Int32(1)] -
                       Ex_edge[i, j + Int32(1), k]) -
                      (Ez_edge[i + Int32(1), j + Int32(1), k] -
                       Ez_edge[i, j + Int32(1), k])                          # By hi
            acc[17] = (Ey_edge[i + Int32(1), j, k] - Ey_edge[i, j, k]) -
                      (Ex_edge[i, j + Int32(1), k] - Ex_edge[i, j, k])      # Bz lo
            acc[18] = (Ey_edge[i + Int32(1), j, k + Int32(1)] -
                       Ey_edge[i, j, k + Int32(1)]) -
                      (Ex_edge[i, j + Int32(1), k + Int32(1)] -
                       Ex_edge[i, j, k + Int32(1)])                          # Bz hi
        else
            acc[19] = Bx_face[ii, jj, kk]
            acc[20] = Bx_face[ii + Int32(1), jj, kk]
            acc[21] = By_face[ii, jj, kk]
            acc[22] = By_face[ii, jj + Int32(1), kk]
            acc[23] = Bz_face[ii, jj, kk]
            acc[24] = Bz_face[ii, jj, kk + Int32(1)]
        end
    end
    return
end

function ct_local_audit_faceb!(
    acc, b, cell_local, mode::Int32,
)
    fill!(acc, zero(FT))
    li, lj, lk = cell_local
    ii, jj, kk = li + Int32(NG), lj + Int32(NG), lk + Int32(NG)
    @gpu_launch threads=(1, 1, 1) blocks=(1, 1, 1) ct_local_audit_faceb_kernel!(
        acc, b.Bx_face, b.By_face, b.Bz_face,
        b.Bx_face_n, b.By_face_n, b.Bz_face_n,
        b.Ex_edge, b.Ey_edge, b.Ez_edge,
        Int32(ii), Int32(jj), Int32(kk), Int32(mode),
    )
    gpu_sync()
    return Float64.(Array(acc))
end

# ─── Pure CPU per-stage record composition (unit-testable, no GPU/MPI) ────────
# One mutable accumulator per RK stage, filled across the T0/T1/T2/T3 callbacks
# and emitted once at T3. All numeric fields are plain host Float64 vectors so
# the disabled path never allocates, formats or flushes.
mutable struct CTLocalEnergyAuditBuffer
    step::Int
    stage::Int
    rank::Int
    block::Int
    gcell::NTuple{3,Int}
    lcell::NTuple{3,Int}
    jac::Float64                     # J = 1/Vol at the target cell
    u5base::Float64                  # U_base.U5 (rk_prepare snapshot)
    t0::Vector{Float64}              # stage input state
    l5::Vector{Float64}              # length 3: inviscid,viscous,total (extensive)
    face_transport::Vector{Float64}  # six applied total/EM face transports
    split_correction::Float64        # committed signed split U5 correction
    t1::Vector{Float64}              # after U5 divergence, before CT
    fb_before::Vector{Float64}       # length CT_LOCAL_FACEB_LEN (before/base/curl)
    fb_after::Vector{Float64}        # length CT_LOCAL_FACEB_LEN (after in 19..24)
    face_geom::Vector{Float64}        # length CT_LOCAL_FACE_GEOM_LEN
    t2::Vector{Float64}              # after CT face-B update, before recovery
    t3::Vector{Float64}              # after recovery + stage sync
    t4::Vector{Float64}              # after rk_positivity (post positivity/fallback)
    t5::Vector{Float64}              # at next-stage seed, before reconstruction/flux
    posmode::String
    first_neg::String                # cached production/LSQ2 first-negative label
end

function allocate_ct_local_energy_audit_buffer(
    step::Integer, stage::Integer, rank::Integer,
    block::Integer, gcell, lcell,
)
    return CTLocalEnergyAuditBuffer(
        Int(step), Int(stage), Int(rank), Int(block),
        (Int(gcell[1]), Int(gcell[2]), Int(gcell[3])),
        (Int(lcell[1]), Int(lcell[2]), Int(lcell[3])),
        NaN, NaN,
        fill(NaN, CT_LOCAL_SNAP_LEN), fill(NaN, 3),
        fill(NaN, CT_LOCAL_FACE_TRANSPORT_LEN), NaN,
        fill(NaN, CT_LOCAL_SNAP_LEN),
        fill(NaN, CT_LOCAL_FACEB_LEN), fill(NaN, CT_LOCAL_FACEB_LEN),
        fill(NaN, CT_LOCAL_FACE_GEOM_LEN),
        fill(NaN, CT_LOCAL_SNAP_LEN), fill(NaN, CT_LOCAL_SNAP_LEN),
        fill(NaN, CT_LOCAL_SNAP_LEN), fill(NaN, CT_LOCAL_SNAP_LEN),
        "", "",
    )
end

function ct_local_audit_transport_derived(buf, rk_a, dt)
    stride = CT_LOCAL_FACE_TRANSPORT_FIELDS
    length(buf.face_transport) == CT_LOCAL_FACE_TRANSPORT_LEN || return nothing
    all(isfinite, buf.face_transport) || return nothing
    all(isfinite, (buf.jac, rk_a, dt)) || return nothing
    scale = Float64(rk_a) * Float64(dt) * buf.jac
    signed_div(field) =
        buf.face_transport[field] - buf.face_transport[stride + field] +
        buf.face_transport[2*stride + field] -
        buf.face_transport[3*stride + field] +
        buf.face_transport[4*stride + field] -
        buf.face_transport[5*stride + field]
    applied_total = ntuple(field -> scale * signed_div(field), 4)
    em_impulse = ntuple(field -> scale * signed_div(5 + field), 3)
    em_energy = scale * signed_div(9)
    rho = buf.t3[CT_LOCAL_SNAP_RHO]
    mx = buf.t3[CT_LOCAL_SNAP_MX]
    my = buf.t3[CT_LOCAL_SNAP_MY]
    mz = buf.t3[CT_LOCAL_SNAP_MZ]
    delta_ke_em = if all(isfinite, (rho, mx, my, mz, em_impulse...)) && rho > 0
        ct_split_electromagnetic_kinetic_delta(
            rho, mx, my, mz, em_impulse[1], em_impulse[2], em_impulse[3],
        )
    else
        NaN
    end
    applied_magnetic = isfinite(buf.split_correction) && isfinite(delta_ke_em) ?
        buf.split_correction - delta_ke_em + em_energy : NaN
    return (; applied_total, em_impulse, em_energy, delta_ke_em,
            applied_magnetic, split_correction=buf.split_correction)
end

# Store a snapshot into the requested site slot.
function ct_local_audit_snap!(buf::CTLocalEnergyAuditBuffer, site::Symbol, v)
    if site === :t0
        buf.t0 = v
    elseif site === :t1
        buf.t1 = v
    elseif site === :t2
        buf.t2 = v
    elseif site === :t3
        buf.t3 = v
    elseif site === :t4
        buf.t4 = v
    elseif site === :t5
        buf.t5 = v
    else
        error("unknown CT local audit site $site")
    end
    return nothing
end

# Core staged quantities derived from the buffer; all CPU-pure.
function ct_local_audit_stage_derived(buf, rk_a, dt; inv_mu0=INV_MU0_SI)
    jac = buf.jac
    u5c = ct_local_u5_closure(
        buf.u5base, buf.t0[CT_LOCAL_SNAP_U5], buf.t1[CT_LOCAL_SNAP_U5],
        rk_a, dt, jac * buf.l5[3],
    )
    # CT magnetic-energy finite increment via the authoritative LSQ2 recovery:
    # B(T1) == before-this-stage CT, B(T2) == after-this-stage CT.
    me_inc = ct_audit_magnetic_stage_delta(
        buf.t1[CT_LOCAL_SNAP_BLS], buf.t1[CT_LOCAL_SNAP_BLS + 1],
        buf.t1[CT_LOCAL_SNAP_BLS + 2],
        buf.t2[CT_LOCAL_SNAP_BLS], buf.t2[CT_LOCAL_SNAP_BLS + 1],
        buf.t2[CT_LOCAL_SNAP_BLS + 2], inv_mu0,
    )
    mi = ct_audit_magnetic_finite_increment(
        buf.t1[CT_LOCAL_SNAP_BLS], buf.t1[CT_LOCAL_SNAP_BLS + 1],
        buf.t1[CT_LOCAL_SNAP_BLS + 2],
        buf.t2[CT_LOCAL_SNAP_BLS], buf.t2[CT_LOCAL_SNAP_BLS + 1],
        buf.t2[CT_LOCAL_SNAP_BLS + 2],
    )
    return (u5c, me_inc, mi[6], jac * buf.l5[3])
end

# MAGNETIC_ENERGY.2 owner-cell comparison. Rebuild the local six-face geometry operator
# from the sampled metric vectors and evaluate the same raw face-B tuple that
# CT updated. In split mode `face-B` is perturbation flux and the captured
# background face tuple is added componentwise by CTLocalFaceHodgeEnergy.
function ct_local_audit_hodge_derived(buf; inv_mu0=INV_MU0_SI)
    length(buf.face_geom) == CT_LOCAL_FACE_GEOM_LEN ||
        return (NaN, NaN, NaN, NaN)
    all(isfinite, buf.face_geom) || return (NaN, NaN, NaN, NaN)
    all(isfinite, buf.fb_before) && all(isfinite, buf.fb_after) ||
        return (NaN, NaN, NaN, NaN)
    isfinite(buf.jac) && buf.jac > 0 || return (NaN, NaN, NaN, NaN)
    area_vectors = Matrix{Float64}(undef, 6, 3)
    for q in 1:6
        base = 3*(q - 1)
        area_vectors[q,1] = buf.face_geom[base + 1]
        area_vectors[q,2] = buf.face_geom[base + 2]
        area_vectors[q,3] = buf.face_geom[base + 3]
    end
    split = isfinite(buf.t1[CT_LOCAL_SNAP_SPLIT]) &&
            buf.t1[CT_LOCAL_SNAP_SPLIT] > 0.5
    representation = split ? :perturbation : :total
    op = try
        CTLocalFaceHodgeEnergy(
            area_vectors, inv(buf.jac), inv_mu0;
            representation=representation,
        )
    catch
        return (NaN, NaN, NaN, NaN)
    end
    before = ntuple(q -> buf.fb_before[q], 6)
    after = ntuple(q -> buf.fb_after[18 + q], 6)
    background = split ? ntuple(q -> buf.face_geom[18 + q], 6) : nothing
    volume = inv(buf.jac)
    before_energy = ct_local_face_energy(op, before; background) / volume
    after_energy = ct_local_face_energy(op, after; background) / volume
    increment = ct_local_face_energy_increment(
        op, before, after; background,
    ) / volume
    return (before_energy, after_energy, increment,
            increment - (after_energy - before_energy))
end

# First site (T0..T3) where the PRODUCTION pressure (from the cell-centered
# Q[B] used by _structured_raw_thermodynamics) goes negative, then the LSQ2
# recovery estimate as a fallback signal. p_P6 is a separate high-order
# estimator and is intentionally not part of this trigger (it can be negative at
# low-beta cells even when the production path is positive).
function ct_local_audit_first_neg(buf)
    for (site, v) in ((:T0, buf.t0), (:T1, buf.t1), (:T2, buf.t2), (:T3, buf.t3),
                      (:T4, buf.t4), (:T5, buf.t5))
        if v[CT_LOCAL_SNAP_P_BQ] < 0
            return string(site)
        end
    end
    for (site, v) in ((:T0, buf.t0), (:T1, buf.t1), (:T2, buf.t2), (:T3, buf.t3),
                      (:T4, buf.t4), (:T5, buf.t5))
        if v[CT_LOCAL_SNAP_P_LS] < 0
            return string(site) * "(lsq2)"
        end
    end
    return "none"
end

function ct_local_audit_emit(io, buf::CTLocalEnergyAuditBuffer, rk_a, dt)
    u5c, me_inc, me_resid, l5_scaled = ct_local_audit_stage_derived(
        buf, rk_a, dt,
    )
    hodge_before, hodge_after, hodge_inc, hodge_resid =
        ct_local_audit_hodge_derived(buf)
    transport = ct_local_audit_transport_derived(buf, rk_a, dt)
    first_neg = ct_local_audit_first_neg(buf)
    @printf(
        io,
        "# CT_LOCAL_AUDIT step=%d stage=%d rank=%d block=%d gcell=(%d,%d,%d) lcell=(%d,%d,%d) first_neg=%s posmode=%s\n",
        buf.step, buf.stage, buf.rank, buf.block,
        buf.gcell[1], buf.gcell[2], buf.gcell[3],
        buf.lcell[1], buf.lcell[2], buf.lcell[3],
        first_neg, buf.posmode,
    )
    @printf(io, "#   site    U5            rho           mx            my            mz            kinetic      p_BQ       p_LSQ2     p_P6\n")
    for (sname, v) in (("T0", buf.t0), ("T1", buf.t1),
                       ("T2", buf.t2), ("T3", buf.t3),
                       ("T4", buf.t4), ("T5", buf.t5))
        @printf(
            io,
            "#   %s  %.12e %.12e %.12e %.12e %.12e %.12e %.12e %.12e %.12e\n",
            sname,
            v[CT_LOCAL_SNAP_U5], v[CT_LOCAL_SNAP_RHO],
            v[CT_LOCAL_SNAP_MX], v[CT_LOCAL_SNAP_MY], v[CT_LOCAL_SNAP_MZ],
            v[CT_LOCAL_SNAP_KINETIC],
            v[CT_LOCAL_SNAP_P_BQ], v[CT_LOCAL_SNAP_P_LS],
            v[CT_LOCAL_SNAP_P_P6],
        )
    end
    if transport !== nothing
        @printf(
            io,
            "#   face transport: face F_rho F_mx F_my F_mz F_U5 F_EMmx F_EMmy F_EMmz F_EMU5\n",
        )
        labels = ("xlo", "xhi", "ylo", "yhi", "zlo", "zhi")
        stride = CT_LOCAL_FACE_TRANSPORT_FIELDS
        for face in 1:6
            base = 1 + (face - 1)*stride
            @printf(
                io,
                "#     %s %.12e %.12e %.12e %.12e %.12e %.12e %.12e %.12e %.12e\n",
                labels[face], (buf.face_transport[base + q] for q in 0:8)...,
            )
        end
        @printf(
            io,
            "#   applied transport: d_rho=%+.12e d_m=(%+.12e,%+.12e,%+.12e) EM_impulse=(%+.12e,%+.12e,%+.12e) dK_EM=%+.12e dE_EM=%+.12e dM_applied=%+.12e split_correction=%+.12e\n",
            transport.applied_total[1], transport.applied_total[2],
            transport.applied_total[3], transport.applied_total[4],
            transport.em_impulse[1], transport.em_impulse[2],
            transport.em_impulse[3], transport.delta_ke_em,
            transport.em_energy, transport.applied_magnetic,
            transport.split_correction,
        )
    end
    @printf(
        io,
        "#   B_Q    =(%.8e,%.8e,%.8e) ME=%.8e int=%.8e\n",
        buf.t3[CT_LOCAL_SNAP_BQ], buf.t3[CT_LOCAL_SNAP_BQ + 1],
        buf.t3[CT_LOCAL_SNAP_BQ + 2],
        buf.t3[CT_LOCAL_SNAP_ME_BQ], buf.t3[CT_LOCAL_SNAP_INT_BQ],
    )
    @printf(
        io,
        "#   B_LSQ2 =(%.8e,%.8e,%.8e) ME=%.8e int=%.8e\n",
        buf.t3[CT_LOCAL_SNAP_BLS], buf.t3[CT_LOCAL_SNAP_BLS + 1],
        buf.t3[CT_LOCAL_SNAP_BLS + 2],
        buf.t3[CT_LOCAL_SNAP_ME_LS], buf.t3[CT_LOCAL_SNAP_INT_LS],
    )
    @printf(
        io,
        "#   B_POINT6=(%.8e,%.8e,%.8e) ME=%.8e int=%.8e\n",
        buf.t3[CT_LOCAL_SNAP_BP6], buf.t3[CT_LOCAL_SNAP_BP6 + 1],
        buf.t3[CT_LOCAL_SNAP_BP6 + 2],
        buf.t3[CT_LOCAL_SNAP_ME_P6], buf.t3[CT_LOCAL_SNAP_INT_P6],
    )
    @printf(
        io,
        "#   L5 six-face div (extensive): inviscid=%.8e viscous=%.8e total=%.8e ; scaled (J*total)=%.8e\n",
        buf.l5[1], buf.l5[2], buf.l5[3], l5_scaled,
    )
    @printf(
        io,
        "#   U5 closure: residual=%.8e actual=%.8e rk_carry=%.8e flux=%.8e\n",
        u5c[1], u5c[2], u5c[3], u5c[4],
    )
    @printf(
        io,
        "#   face-B before=(%.8e,%.8e,%.8e|%.8e,%.8e,%.8e)\n",
        buf.fb_before[1], buf.fb_before[2], buf.fb_before[3],
        buf.fb_before[4], buf.fb_before[5], buf.fb_before[6],
    )
    @printf(
        io,
        "#   face-B base  =(%.8e,%.8e,%.8e|%.8e,%.8e,%.8e)\n",
        buf.fb_before[7], buf.fb_before[8], buf.fb_before[9],
        buf.fb_before[10], buf.fb_before[11], buf.fb_before[12],
    )
    @printf(
        io,
        "#   face-B after =(%.8e,%.8e,%.8e|%.8e,%.8e,%.8e)\n",
        buf.fb_after[19], buf.fb_after[20], buf.fb_after[21],
        buf.fb_after[22], buf.fb_after[23], buf.fb_after[24],
    )
    @printf(
        io,
        "#   face loop-curl(∮E·dl)=(%.8e,%.8e,%.8e|%.8e,%.8e,%.8e)\n",
        buf.fb_before[13], buf.fb_before[14], buf.fb_before[15],
        buf.fb_before[16], buf.fb_before[17], buf.fb_before[18],
    )
    @printf(
        io,
        "#   CT magnetic finite-increment ΔME=%.8e identity_resid=%.8e\n",
        me_inc, me_resid,
    )
    @printf(
        io,
        "#   Hodge magnetic density ME_before=%.8e ME_after=%.8e ΔME=%.8e quadratic_resid=%.8e\n",
        hodge_before, hodge_after, hodge_inc, hodge_resid,
    )
    flush(io)
    return nothing
end

# ─── Phase 1F: per-face Rusanov/CT Poynting closure emission ─────────────────
# `rows` is RC_NFACE x RC_PER_REC from ct_rusanov_face_build; `inv_vol` = J=1/Vol;
# `dt` = stage dt. `me_total_t0/t2` are the authoritative split-aware total
# magnetic energies at stage entry / after CT face-B (from the T0/T2 LSQ2
# recovery). `delta_ke`/`delta_eint` are the REAL same-stage increments over the
# same T0..T2 window as ΔME_CT (kinetic is unchanged by the CT face-B update,
# so KE(T2)-KE(T0) == KE(T1)-KE(T0); internal energy is the split-aware LSQ2
# value U5 - KE - ME).  They must be supplied by the production caller — the
# complete U5 = kinetic + magnetic + internal power ledger is never silently
# approximated with zeros.  Prints the six-face table, the scalar closures, the
# complete power ledger, the full-schema decomposition reassembly, and (when
# the 81-column schema is present) a machine-readable PRODUCER_FLUX_FULL/ProducerFluxROW block for
# the offline audit.
function ct_local_audit_rusanov_emit(
    io, rows, inv_vol, dt,
    me_total_t0, me_total_t2,
    delta_ke, delta_eint;
    observed_delta_u5=nothing,
    rk_carry=nothing,
    rk_coeff::Real=1.0,
    delta_me_applied=nothing,
)
    closure = ct_rusanov_face_closure(
        rows, Float64(inv_vol), Float64(dt), me_total_t0, me_total_t2,
    )
    dme_riemann, dme_ct, r_compat, sum_fem, sum_prod = closure
    ledger_me = delta_me_applied === nothing ? Float64(dme_ct) : Float64(delta_me_applied)
    producer_flux = ct_producer_flux_rusanov_rows_audit(
        rows, inv_vol, dt, me_total_t0, me_total_t2;
        delta_ke=delta_ke, delta_eint=delta_eint,
        rk_coeff=rk_coeff, delta_me=ledger_me,
        fem_total_col=RC_FEM_TOTAL, prod_u5_col=RC_PRODF5_T,
    )
    # Signed production U5 six-face divergence from the captured F5 (flux*A):
    div_signed =
        (rows[1, RC_PRODF5_T] - rows[2, RC_PRODF5_T]) +
        (rows[3, RC_PRODF5_T] - rows[4, RC_PRODF5_T]) +
        (rows[5, RC_PRODF5_T] - rows[6, RC_PRODF5_T])
    # Production update convention (matches _structured_flux_rk_update! and the
    # audit's own flux = rk*dt*J*total_div): ΔU5 = rk_coeff*(+dt*J*div_signed),
    # with the SSP-RK3 carry coefficient (stage1=1, stage2=1/4, stage3=2/3).
    dU5_prod_from_faces = Float64(rk_coeff) * (+Float64(dt) * inv_vol * div_signed)

    @printf(
        io,
        "#   RUSANOV/CT six-face Poynting closure (dt=%.6e J=%.6e):\n",
        Float64(dt), Float64(inv_vol),
    )
    @printf(
        io,
        "#     face  Area      lambda_max  ch    fem_dens    diss_dens   prodF5_dens  fem_total    prodF5_total\n",
    )
    for f = 1:RC_NFACE
        @printf(
            io,
            "#     %d     %.6e %.6e  %.4f %.6e  %.6e   %.6e    %.6e    %.6e\n",
            Int(round(rows[f, RC_FACE])),
            rows[f, RC_AREA], rows[f, RC_LAMBDA], rows[f, RC_CH],
            rows[f, RC_FEM_D], rows[f, RC_DISS_D], rows[f, RC_PRODF5_D],
            rows[f, RC_FEM_TOTAL], rows[f, RC_PRODF5_T],
        )
    end
    @printf(
        io,
        "#   ΔME_Riemann = -(dt/V)Σ F_em,num A = %.8e\n",
        dme_riemann,
    )
    @printf(
        io,
        "#   ΔME_CT  (T0->T2 authoritative total) = %+.8e   (me_total t0=%.8e t2=%.8e)\n",
        dme_ct, me_total_t0, me_total_t2,
    )
    @printf(
        io,
        "#   R = ΔME_Riemann - ΔME_CT = %+.8e\n",
        r_compat,
    )
    @printf(
        io,
        "#   production U5 six-face closure: sum_signed(F*A)=%.6e -> ΔU5_from_faces=%+.8e\n",
        div_signed, dU5_prod_from_faces,
    )
    @printf(io, "#   sum_fem_total=%.8e  sum_prodF5_total=%.8e\n", sum_fem, sum_prod)
    # Complete U5 = kinetic + magnetic + internal power ledger (real stage
    # increments over the same window as ΔME_CT).
    @printf(
        io,
        "#   full U5 power ledger: ΔKE=%+.8e ΔME_CT=%+.8e Δeint=%+.8e Σ=%+.8e\n",
        producer_flux.delta_ke, producer_flux.delta_m_ct, producer_flux.delta_eint,
        producer_flux.delta_ke + producer_flux.delta_m_ct + producer_flux.delta_eint,
    )
    @printf(
        io,
        "#   ΔU5_flux=%+.8e ΔU5_obs=%s power_gap=%+.8e u5_closure_residual=%s rk_carry=%s\n",
        producer_flux.delta_u5_flux,
        observed_delta_u5 === nothing ? "NA" : @sprintf("%+.8e", Float64(observed_delta_u5)),
        producer_flux.power_gap,
        observed_delta_u5 === nothing ? "NA" :
            @sprintf("%+.8e", Float64(producer_flux.delta_u5_flux) - Float64(observed_delta_u5)),
        rk_carry === nothing ? "NA" : @sprintf("%+.8e", Float64(rk_carry)),
    )
    @printf(
        io,
        "#   PRODUCER_FLUX captured gaps: magnetic=%+.8e power=%+.8e dU5_flux=%+.8e\n",
        producer_flux.magnetic_gap, producer_flux.power_gap, producer_flux.delta_u5_flux,
    )
    # Full-schema decomposition evidence (81-column rows produced by the
    # extended ct_rusanov_face_build).  Refuse to pretend it exists otherwise.
    _full_ok = size(rows, 2) >= PRODUCER_FLUX_RC_PER_REC_FULL &&
        isfinite(me_total_t0) && isfinite(me_total_t2) &&
        isfinite(delta_ke) && isfinite(delta_eint)
    if !_full_ok
        @printf(
            io,
            "#   PRODUCER_FLUX full decomposition: NOT AVAILABLE (rows=%d cols; incomplete schema or nonfinite ΔKE/Δeint/ME) — G2/full-ledger evidence missing, no reassembly claim is made\n",
            size(rows, 2),
        )
    else
        # Lifecycle invariant: every stage/face must be captured co-written with
        # the final shared Fx/Fy/Fz.  A stale capture is NaN'd by
        # ct_rusanov_face_build -> cols 46..81; the full-ledger computation is
        # then refused (it would throw "missing evidence") and the block is
        # emitted with an explicit # PRODUCER_FLUX_CAPTURE_STALE marker so the offline
        # audit can fail it loudly while preserving the raw rows as evidence.
        _decomp_stale = any(
            any(isnan, rows[f, PRODUCER_FLUX_RC_FLUX_TOTAL_1:PRODUCER_FLUX_RC_FLUX_EMD_1+8])
            for f in 1:RC_NFACE
        )
        if _decomp_stale
            @printf(
                io,
                "#   PRODUCER_FLUX full decomposition: STALE (capture != final shared Fx/Fy/Fz; cols 46..81 NaN) — full-ledger computation SKIPPED, offline gate will FAIL for this block\n",
            )
            for f in 1:RC_NFACE
                if any(isnan, rows[f, PRODUCER_FLUX_RC_FLUX_TOTAL_1:PRODUCER_FLUX_RC_FLUX_EMD_1+8])
                    @printf(
                        io,
                        "# PRODUCER_FLUX_CAPTURE_STALE face=%d step block: capture decomposition != final shared Fx/Fy/Fz at the same flux index; cols 46..81 NaN --- decomposition evidence invalid for this stage/face\n",
                        Int(round(rows[f, RC_FACE])),
                    )
                end
            end
        else
            full = ct_producer_flux_rusanov_rows_audit_full(
                rows, Float64(inv_vol), Float64(dt),
                me_total_t0, me_total_t2,
                delta_ke, delta_eint,
                observed_delta_u5 === nothing ? nothing : Float64(observed_delta_u5);
                rk_coeff=rk_coeff,
                delta_me_applied=ledger_me,
            )
            @printf(
                io,
                "#   PRODUCER_FLUX full decomposition: max per-face |total-(hydro+emc+emd)|=%.3e signs_consistent=%d total_u5_col_consistent=%d\n",
                full.max_reassembly_residual, Int(full.signs_consistent),
                Int(full.total_u5_col_consistent),
            )
            _gate_ok = try
                ct_producer_flux_full_rows_require_roundoff(full; atol=1.0e-12, rtol=1.0e-12)
                true
            catch err
                err isa AssertionError || rethrow()
                false
            end
            @printf(
                io,
                "#   PRODUCER_FLUX full gate (atol=rtol=1e-12): %s\n",
                _gate_ok ? "PASS" : "FAIL",
            )
            for f in 1:RC_NFACE
                face = full.faces[f]
                # Opposite-side orientation/sign are correctly NaN at
                # block/boundary faces (no opposite real cell exists in this
                # block): print "NA", never invent a value.
                _oi = isnan(face.orientation_opposite) ? "NA" :
                    string(Int(round(face.orientation_opposite)))
                _si = isnan(face.sign_opposite) ? "NA" :
                    string(Int(round(face.sign_opposite)))
                @printf(
                    io,
                    "#     face %d owner=(rank=%d block=%d lcell=(%d,%d,%d)) orient=%d/%s sign=%d/%s reassembly_resid=%.3e u5_flux_face=%+.8e em_u5_face=%+.8e dm_face=%+.8e\n",
                    face.face, Int(round(rows[f, PRODUCER_FLUX_RC_OWNER_RANK])),
                    Int(round(rows[f, PRODUCER_FLUX_RC_OWNER_BLOCK])),
                    Int(round(rows[f, PRODUCER_FLUX_RC_OWNER_X])),
                    Int(round(rows[f, PRODUCER_FLUX_RC_OWNER_Y])),
                    Int(round(rows[f, PRODUCER_FLUX_RC_OWNER_Z])),
                    Int(round(face.orientation)), _oi,
                    Int(round(face.sign_owner)), _si,
                    face.reassembly_residual[5],
                    face.u5_flux_face, face.em_u5_face, face.delta_m_face,
                )
            end
        end
        # Machine-readable block for the offline audit (self-contained with the
        # surrounding CT_LOCAL_AUDIT step/stage/cell header line).  Provenance:
        # the 46..81 decomposition columns of these rows were overwritten by
        # the REAL producer-native 4xNcons capture (same MHDFluxResult{9} that
        # produced the final shared Fx/Fy/Fz, after POINT6 p2a and FOFC
        # replace/scale) when the capture is enabled; the CPU replay columns
        # remain only for unit-test compatibility and are never used as
        # production decomposition evidence.
        println(
            io,
            "# PRODUCER_FLUX_PROVENANCE producer_native=1 source=shared_producer_flux_{x,y,z} " *
            "chain=Conser_reconstruct->point6_p2a->fofc_replace->fofc_scale " *
            "decomposition=MHDFluxResult{9} parts=total,hydro,em_central,em_diss " *
            "replay=unit_test_only",
        )
        @printf(
            io,
            "# PRODUCER_FLUX_FULL_META dt=%.12e J=%.12e me_t0=%.12e me_t2=%.12e dke=%.12e deint=%.12e dme=%.12e du5_obs=%s rk_carry=%s rk_a=%.17g\n",
            Float64(dt), Float64(inv_vol), Float64(me_total_t0),
            Float64(me_total_t2), Float64(delta_ke), Float64(delta_eint),
            ledger_me,
            observed_delta_u5 === nothing ? "NA" : @sprintf("%.12e", Float64(observed_delta_u5)),
            rk_carry === nothing ? "NA" : @sprintf("%.12e", Float64(rk_carry)),
            Float64(rk_coeff),
        )
        @printf(io, "# PRODUCER_FLUX_FULL_FACES %d\n", RC_NFACE)
        for f in 1:RC_NFACE
            @printf(io, "ProducerFluxROW")
            for c in 1:size(rows, 2)
                @printf(io, " %.12e", Float64(rows[f, c]))
            end
            @printf(io, "\n")
        end
    end
    flush(io)
    return nothing
end
