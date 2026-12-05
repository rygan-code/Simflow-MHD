# ═══════════════════════════════════════════════════════════════════════
# ct_canonical_rp.jl — CANONICAL_RECOVERY canonical R_p(Phi) magnetic recovery operator
# ═══════════════════════════════════════════════════════════════════════
#
# Single authoritative face-flux → cell-B recovery.  Every wired consumer
# (pressure, positivity, FOFC/filter, diagnostics) calls this module's entry
# point unconditionally, so all of them derive cell-B from the SAME operator
# R_p(Phi) with the SAME recovery mode (ct_cell_b_recovery).
#
# Contract (plan §4.2/§4.3, CANONICAL_RECOVERY):
#   Phi_total = Phi_evolved + Phi0      (split runs; _ct_total_face_flux)
#   B_q  = R_p(Phi_total)               total cell field (Q[B] cache)
#   b_q  = R_p(phi)                     perturbation from evolved faces
#   B0_q = R_p(Phi0)                    background from background faces
#   B_q  == B0_q + b_q  to roundoff     (R_p is linear in the face fluxes)
#
# The analytic B0_cell cache is not an independent energy definition; when
# the flag is on it is filled by the same operator (ct_recover_background_cell_b!,
# wrapper ct_canonical_fill_background_cell!), so `Q[B] - B0_cell` is
# R_p(phi) to roundoff and is not an independent perturbation recovery.
#
# Entry points (all @inline, scalar/SVector only ⇒ GPU-kernel safe; they
# wrap the existing primitives already launched from CT kernels):
#   ct_canonical_recover_cell_b               R_p(Phi_total), mode dispatch
#   ct_canonical_recover_perturbation_b       R_p(phi),     mode dispatch
#   ct_canonical_split_perturbation_b         R_p(Phi_total) - R_p(Phi0)
#   ct_canonical_recover_cell_b_lsq2          explicit LSQ2  (boundary path)
#   ct_canonical_recover_cell_b_point6        explicit POINT6
#   ct_canonical_fill_cell_b!                 Q[B]   cache fill (R_p total)
#   ct_canonical_fill_background_cell!        B0_cell cache fill (R_p Phi0)
# ═══════════════════════════════════════════════════════════════════════

# Canonical R_p(Phi) recovery is unconditionally enabled.

# ─── Canonical mode selector ───
# Consumers pass the same mode the Q[B] cache uses (ct_cell_b_recovery) so
# every R_p evaluation in the production path selects the same stencil.
@inline _ct_canonical_recovery_mode() =
    (isdefined(@__MODULE__, :ct_cell_b_recovery) ?
     ct_cell_b_recovery : CT_CELL_B_LSQ2)

"""
    ct_canonical_recover_cell_b(Bx_face, By_face, Bz_face,
                                Areai, nxi, nyi, nzi,
                                Areaj, nxj, nyj, nzj,
                                Areak, nxk, nyk, nzk,
                                recovery_mode, i, j, k;
                                B0x_face=nothing, B0y_face=nothing,
                                B0z_face=nothing)

Total cell-B recovery `B_q = R_p(Phi_total)`.  Dispatches to LSQ2 or POINT6
by `recovery_mode`.  When background faces are supplied they are folded into
the total face flux (`Phi_evolved + Phi0`); otherwise the evolved faces are
taken as the total.  This is the object cached in `Q[QBX:QBZ]`.
"""
@inline function ct_canonical_recover_cell_b(
    Bx_face, By_face, Bz_face,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    recovery_mode::Int32, i, j, k;
    B0x_face=nothing, B0y_face=nothing, B0z_face=nothing,
)
    return _ct_recover_cell_b_from_face_fluxes(
        Bx_face, By_face, Bz_face,
        Areai, nxi, nyi, nzi,
        Areaj, nxj, nyj, nzj,
        Areak, nxk, nyk, nzk,
        recovery_mode, i, j, k,
        B0x_face, B0y_face, B0z_face,
    )
end

"""
    ct_canonical_recover_perturbation_b(Bx_face, By_face, Bz_face,
                                        <metrics>, recovery_mode, i, j, k)

Perturbation recovery `b_q = R_p(phi)` from the evolved perturbation face
flux (in split runs the evolved arrays carry `Phi_b`; pass NO background
faces so the primitive recovers the perturbation directly).  Callers must
respect the split-field data contract already used by the pressure path.
"""
@inline function ct_canonical_recover_perturbation_b(
    Bx_face, By_face, Bz_face,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    recovery_mode::Int32, i, j, k,
)
    return _ct_recover_cell_b_from_face_fluxes(
        Bx_face, By_face, Bz_face,
        Areai, nxi, nyi, nzi,
        Areaj, nxj, nyj, nzj,
        Areak, nxk, nyk, nzk,
        recovery_mode, i, j, k,
        nothing, nothing, nothing,
    )
end

"""
    ct_canonical_split_perturbation_b(Bx_face, By_face, Bz_face,
                                      <metrics>, recovery_mode, i, j, k;
                                      B0x_face, B0y_face, B0z_face)

Split decomposition with ONE operator and geometry for both parts:

    btotal = R_p(Phi_evolved + Phi0)
    b0     = R_p(Phi0)
    b      = btotal - b0                     # == R_p(phi) to roundoff

Returns `(b, b0, btotal)` as `SVector{3,FT}` triple.  Background faces must
be supplied (split runs only); the two recoveries share the same
`recovery_mode`.
"""
@inline function ct_canonical_split_perturbation_b(
    Bx_face, By_face, Bz_face,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    recovery_mode::Int32, i, j, k;
    B0x_face=nothing, B0y_face=nothing, B0z_face=nothing,
)
    btotal = ct_canonical_recover_cell_b(
        Bx_face, By_face, Bz_face,
        Areai, nxi, nyi, nzi,
        Areaj, nxj, nyj, nzj,
        Areak, nxk, nyk, nzk,
        recovery_mode, i, j, k;
        B0x_face=B0x_face, B0y_face=B0y_face, B0z_face=B0z_face,
    )
    b0 = ct_canonical_recover_cell_b(
        B0x_face, B0y_face, B0z_face,
        Areai, nxi, nyi, nzi,
        Areaj, nxj, nyj, nzj,
        Areak, nxk, nyk, nzk,
        recovery_mode, i, j, k,
    )
    return btotal - b0, b0, btotal
end

"""
    ct_canonical_recover_cell_b_lsq2(Bx_face, By_face, Bz_face,
                                     <metrics>, i, j, k;
                                     B0x_face=nothing, B0y_face=nothing,
                                     B0z_face=nothing)

Explicit LSQ2 recovery — always the six-face least-squares stencil,
regardless of the global recovery mode.  Reference path for ghost cells and
boundary-adjacent recovery.
"""
@inline function ct_canonical_recover_cell_b_lsq2(
    Bx_face, By_face, Bz_face,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    i, j, k;
    B0x_face=nothing, B0y_face=nothing, B0z_face=nothing,
)
    return ct_recover_cell_b_lsq2_at(
        Bx_face, By_face, Bz_face,
        Areai, nxi, nyi, nzi,
        Areaj, nxj, nyj, nzj,
        Areak, nxk, nyk, nzk,
        i, j, k,
        B0x_face, B0y_face, B0z_face,
    )
end

"""
    ct_canonical_recover_cell_b_point6(Bx_face, By_face, Bz_face,
                                       <metrics>, i, j, k;
                                       B0x_face=nothing, B0y_face=nothing,
                                       B0z_face=nothing)

Explicit POINT6 recovery — sixth-order face-to-center interpolation then the
same six-face least-squares closure.  Requires the WENO7-grade ghost/face
padding; interior cells only.
"""
@inline function ct_canonical_recover_cell_b_point6(
    Bx_face, By_face, Bz_face,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    i, j, k;
    B0x_face=nothing, B0y_face=nothing, B0z_face=nothing,
)
    return ct_recover_cell_b_point6(
        Bx_face, By_face, Bz_face,
        B0x_face, B0y_face, B0z_face,
        Areai, nxi, nyi, nzi,
        Areaj, nxj, nyj, nzj,
        Areak, nxk, nyk, nzk,
        i, j, k,
    )
end

"""
    ct_canonical_fill_cell_b!(b, nxp, nyp, nzp;
                              recovery_mode=ct_cell_b_recovery,
                              include_ghosts=false)

Canonical `Q[B]` cache fill: `Q[QBX:QBZ] = R_p(Phi_total)` for every cell
with the selected mode (POINT6 uses the LSQ2 ghost fallback policy).  This
is the single cache every read-only consumer (output, diagnostics,
reconstruction samples) sees.
"""
function ct_canonical_fill_cell_b!(
    b, nxp, nyp, nzp;
    recovery_mode::Int32=_ct_canonical_recovery_mode(),
    include_ghosts::Bool=false,
)
    return ct_recover_cell_b!(
        b, nxp, nyp, nzp;
        recovery_mode=recovery_mode, include_ghosts=include_ghosts,
    )
end

"""
    ct_canonical_fill_background_cell!(b, nxp, nyp, nzp;
                                       recovery_mode=ct_cell_b_recovery,
                                       include_ghosts=true)

Canonical `B0_cell` cache fill: `B0_cell = R_p(Phi0)` from the background
faces with the SAME operator/mode used for the total.  Makes
`Q[B] - B0_cell = R_p(phi)` to roundoff (plan §4.3).
"""
function ct_canonical_fill_background_cell!(
    b, nxp, nyp, nzp;
    recovery_mode::Int32=_ct_canonical_recovery_mode(),
    include_ghosts::Bool=true,
)
    return ct_recover_background_cell_b!(
        b, nxp, nyp, nzp;
        recovery_mode=recovery_mode, include_ghosts=include_ghosts,
    )
end

# Production cache entry points.
function ct_recover_cell_b_production!(b, nxp, nyp, nzp;
                                       include_ghosts::Bool=false)
    return ct_canonical_fill_cell_b!(b, nxp, nyp, nzp;
                                     include_ghosts=include_ghosts)
end

function ct_recover_background_cell_b_production!(b, nxp, nyp, nzp;
                                                  include_ghosts::Bool=true)
    return ct_canonical_fill_background_cell!(b, nxp, nyp, nzp;
                                                include_ghosts=include_ghosts)
end

# Cache-only boundary/ghost path.  This is intentionally named so callers do
# not mistake the difference of two canonical caches for a second magnetic
# recovery operator: when both caches were filled by R_p, this is exactly
# R_p(Phi_total)-R_p(Phi0)=R_p(phi) by linearity.
@inline function ct_canonical_cached_perturbation_b(
    magnetic, background_cell, i, j, k,
)
    @inbounds return SVector{3,FT}(
        magnetic[1] - background_cell[i,j,k,1],
        magnetic[2] - background_cell[i,j,k,2],
        magnetic[3] - background_cell[i,j,k,3],
    )
end
