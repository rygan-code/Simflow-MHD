# ============================================================================
# Auxiliary thermal carrier.
#
# legacy (:internal_energy)
#   ∂t(ρe) + ∇·(ρe u) = -p∇·u + S_internal, with u interpreted through the
#   arithmetic face average.  The work sink is explicit and unbounded.
#
# entropy (:entropy, default)
#   q ≡ p·ρ^(1-γ) is advected conservatively with the APPLIED face mass flux:
#       ∂t q + ∇·(ṁ (q/ρ)_upwind) = heating
#   so the work sink is gone, positivity is structural, and the carrier rides
#   the same characteristics (and the same CFL) as the mass update.
#
# Both representations share the storage array `rho_e_aux`; every read site
# must go through `ct_carrier_internal_energy` / `ct_carrier_from_internal`.
# Face normals point in the positive logical direction; Vol is inverse volume.
# Inputs are immutable during this launch. The caller publishes `candidate`
# only after every cell has evaluated the same stage state.

# --- Standalone-include defaults --------------------------------------------
# The four switches below are declared in src/core/config/structured_solver_config.jl
# and consumed here by `@static if`, i.e. at macro-expansion time. A file that
# includes this one WITHOUT the config chain therefore failed with UndefVarError
# rather than running on the defaults -- which is not a test failure, it is the
# file never loading, so the path under test silently loses coverage. That trap
# already bit once; tests/ct_carrier_switch_stubs.jl exists only to paper over it.
# Declaring the DOCUMENTED DEFAULTS here removes the need for that stub: a caller
# that defines the const first still wins, because of the @isdefined guard.
#
# CT_DUAL_ENERGY_CARRIER_ENTROPY is deliberately NOT given a fallback: its value
# is chosen per test (true and false are both used) and a wrong default here
# would silently change what a standalone include exercises.
if !@isdefined(CT_CARRIER_ENTROPY_SOURCE)
    const CT_CARRIER_ENTROPY_SOURCE::String = "off"
end
CT_CARRIER_ENTROPY_SOURCE in ("off", "ratio") || throw(ArgumentError(
    "CT_CARRIER_ENTROPY_SOURCE=$(repr(CT_CARRIER_ENTROPY_SOURCE)) is invalid; expected \"off\" or \"ratio\""))
if !@isdefined(CT_CARRIER_ENTROPY_SOURCE_ON)
    const CT_CARRIER_ENTROPY_SOURCE_ON::Bool =
        CT_CARRIER_ENTROPY_SOURCE != "off"
end
if !@isdefined(CT_CARRIER_RATIO_FLOOR)
    const CT_CARRIER_RATIO_FLOOR::Float64 = 0.0
end
if !@isdefined(CT_CARRIER_RATIO_FLOOR_ON)
    const CT_CARRIER_RATIO_FLOOR_ON::Bool = CT_CARRIER_RATIO_FLOOR > 0.0
end
if !@isdefined(CT_CARRIER_POSITIVITY_PROBE)
    const CT_CARRIER_POSITIVITY_PROBE::Bool = false
end

@inline function ct_carrier_internal_energy(q, rho, gamma)
    @static if CT_DUAL_ENERGY_CARRIER_ENTROPY
        (isfinite(rho) && rho > zero(rho)) || return oftype(q, NaN)
        return q * rho^(gamma - one(gamma)) / (gamma - one(gamma))
    else
        return q
    end
end

@inline function ct_carrier_from_internal(internal, rho, gamma)
    @static if CT_DUAL_ENERGY_CARRIER_ENTROPY
        (isfinite(rho) && rho > zero(rho)) || return oftype(internal, NaN)
        return internal * (gamma - one(gamma)) * rho^(one(gamma) - gamma)
    else
        return internal
    end
end

# Heating increment on the stored carrier from a pressure increment dp.
#
# NOTE ON WHAT THIS IS NOT: with the entropy carrier this equals
#
#     dp*rho^(1-g)  ==  (dp/p) * q_eq,     q_eq = p*rho^(1-g)
#
# i.e. it scales the EQUILIBRIUM carrier, so it preserves the absolute offset
# q - q_eq.  It is not a restoring force, and at q/q_eq = 1e-4 it is over-driven
# by ~1e4.  See ct_carrier_entropy_cooling_increment for the source that scales
# the carrier itself.
@inline function ct_carrier_heat_density(dp, rho, gamma)
    @static if CT_DUAL_ENERGY_CARRIER_ENTROPY
        (isfinite(rho) && rho > zero(rho)) || return oftype(dp, NaN)
        return dp * rho^(one(gamma) - gamma)
    else
        return dp / (gamma - one(gamma))
    end
end

# Entropy cooling source: dq = q*dp/p, selected by CT_CARRIER_ENTROPY_SOURCE.
#
# Why this replaces ct_carrier_heat_density on the carrier:
#   The carrier is q = p*rho^(1-g), so at fixed rho an entropy source is exactly
#   d(ln q) = dp/p.  Integrating in p,
#
#       q_new = q * p_new / p          <-- EXACT, no truncation
#
#   The INCREMENT is therefore q*(dp/p), NOT q*(p_new/p) - q.  The two are
#   algebraically identical, but the subtraction form cancels: p_new/p and 1 are
#   nearly equal for small |dp/p|, so the difference loses significant digits
#   while the increment is precisely the thing being added to q.  The
#   multiplication form divides two quantities the caller already has and never
#   forms the near-cancelling pair.  See the increment-relative-error testsets in
#   tests/test_ct_carrier_entropy_source.jl.
#
#   This is the form that preserves the RATIO q/q_eq, so an existing drift is
#   carried forward at constant relative magnitude instead of being amplified by
#   q_eq/q.
#
#   p_new <= 0 is deliberately NOT rescued.  If the cooling step drives the
#   primary pressure non-positive, the exact entropy source q*p_new/p is
#   non-positive too, and that is the honest answer: the strict recovery running
#   immediately after this kernel is the component responsible for rejecting the
#   state, and the carrier must not be laundered into a positive value that
#   contradicts it.  The "exp" branch would map the same state to a small
#   positive number (exp of a large negative argument) and mask the failure,
#   which is exactly why it must not be used here.
#
#   With CT_CARRIER_ENTROPY_SOURCE == "ratio" (exact integration at fixed rho):
#       dq = q * (dp / p)
#
#   At p <= 0 the result is NaN so ct_carrier_usable rejects it rather than
#   inventing a positive carrier when primary recovery has already failed.
#
# Only the carrier is touched.  b.U, b.Q and p are unaffected either way.
@inline function ct_carrier_entropy_cooling_increment(q_pre, dp, p, p_new, rho, gamma)
    @static if !CT_CARRIER_ENTROPY_SOURCE_ON
        # Production expression, verbatim and with the real rho. This branch is
        # what a default run takes, so it must be the unchanged formula and not
        # a reconstruction of it.
        return ct_carrier_heat_density(dp, rho, gamma)
    else # "ratio"
        # EXACT. Reuses the p_new the caller has already committed to b.Q, so
        # the carrier cannot disagree with the pressure it is supposed to track.
        # Written as q*(dp/p), NOT q*(p_new/p) - q: algebraically the same, but
        # the subtraction cancels for small |dp/p| and the increment is the
        # quantity whose accuracy matters. p_new is deliberately unused here --
        # it stays in the signature because the off branch needs p and rho and
        # because it documents the p_new <= 0 contract the caller relies on.
        #
        # p itself must be strictly positive. At p == 0 the quotient overflows,
        # and at p < 0 it flips sign, turning a broken pressure into a HUGE
        # POSITIVE carrier (q_new = 1e+20 measured at p = -1e-30) -- exactly the
        # laundering the contract above forbids. NaN is the only safe sentinel:
        # it makes ct_carrier_usable reject the carrier so the pressure candidate
        # falls back to the primary, AND `NaN < 0` is false so the caller's
        # positivity limiter cannot convert it into beta*q > 0 either. A finite
        # non-positive sentinel such as -q_pre would be laundered by that limiter
        # whenever p_new > 0.
        p > zero(p) || return oftype(q_pre, NaN)
        return q_pre * (dp / p)
    end
end

@inline ct_carrier_usable(q) = isfinite(q) && q > zero(q)

# Trust floor on q/q_eq.  Necessary-but-not-sufficient guard: `ct_carrier_usable`
# admits a carrier that is positive and physically meaningless, which is exactly
# the state that must not be presented as a working dual-energy scheme.
#
# With the entropy carrier the ratio has a cheap exact form,
#
#     q/q_eq = [q*rho^(g-1)/(g-1)] / primary_internal
#            = ct_carrier_internal_energy(q,rho,g) / primary_internal
#
# so no second evaluation of p or of rho^(1-g) is needed.  A primary that is
# itself degenerate makes the test vacuously permissive, which is right: the
# carrier is then the only admissible state.  The test can only ever withdraw
# trust from a drained carrier, never grant it, and never rejects a healthy one.
@inline function ct_carrier_trusted(q, rho, gamma, primary_internal)
    code = ct_carrier_trust_provenance(q, rho, gamma, primary_internal)
    return code == CT_CARRIER_TRUST_TRUSTED ||
           code == CT_CARRIER_TRUST_AUTOPASS
end

# Why the carrier was or was not trusted, as a small integer so diagnostics can
# print and grep it without formatting:
#
#   0  carrier unusable (non-finite or non-positive) -- nothing to judge
#   1  trusted
#   2  REJECTED by the q/q_eq floor: carrier is positive but drained
#   3  AUTO-PASS: the primary is itself non-positive, so the floor is vacuous
#
# Code 3 deserves attention. It is the dual-energy escape hatch -- when the
# primary is already non-positive the carrier is the only admissible state, so
# rejecting it would turn a recoverable cell into a hard failure. But it also
# means a drained carrier gets waved through exactly where the pressure decision
# is hardest, so it is a DIAGNOSTIC state to be counted, not a production
# default. Anything that logs carrier selection should record this code together
# with the (carrier, primary) pair it was computed from.
const CT_CARRIER_TRUST_UNUSABLE = 0
const CT_CARRIER_TRUST_TRUSTED = 1
const CT_CARRIER_TRUST_FLOORED = 2
const CT_CARRIER_TRUST_AUTOPASS = 3

# Single decision point for the trust floor, on an ALREADY-EVALUATED carrier
# internal energy.  Every caller goes through here so the predicate, the
# provenance code and the pressure candidate cannot disagree, and so the
# expensive rho^(gamma-1) is computed exactly once per cell instead of once in
# the predicate and again in the value path.
#
# The finiteness test lives INSIDE the floor branch on purpose: with the floor
# off this returns TRUSTED for any usable q, which is the historical behaviour
# and keeps a default run bit-for-bit.
@inline function _ct_carrier_trust_code(ci, primary_internal)
    @static if CT_CARRIER_RATIO_FLOOR_ON
        # A non-finite ci means rho is not a usable density (rho <= 0 gives NaN
        # on the GPU and a DomainError on the CPU). q itself may be perfectly
        # fine, so this is reported as a floor rejection rather than UNUSABLE,
        # and the carrier is never admitted. Without this test the predicate
        # (`>=` is false for NaN, so reject) and the provenance code (`<` is also
        # false for NaN, so it reported TRUSTED) disagreed about the same cell.
        isfinite(ci) || return CT_CARRIER_TRUST_FLOORED
        primary_internal > zero(primary_internal) ||
            return CT_CARRIER_TRUST_AUTOPASS
        ci >= oftype(primary_internal, CT_CARRIER_RATIO_FLOOR) * primary_internal ||
            return CT_CARRIER_TRUST_FLOORED
    end
    return CT_CARRIER_TRUST_TRUSTED
end

@inline function ct_carrier_trust_provenance(q, rho, gamma, primary_internal)
    isfinite(primary_internal) || return CT_CARRIER_TRUST_UNUSABLE
    ct_carrier_usable(q) || return CT_CARRIER_TRUST_UNUSABLE
    ci = ct_carrier_internal_energy(q, rho, gamma)
    isfinite(ci) || return CT_CARRIER_TRUST_UNUSABLE
    return _ct_carrier_trust_code(ci, primary_internal)
end

# Never let an unusable auxiliary carrier veto an admissible conservative
# state: fall back to the primary recovery instead of trusting it.
@inline function ct_carrier_pressure_candidate(q, rho, gamma, primary_internal)
    isfinite(primary_internal) || return primary_internal
    ct_carrier_usable(q) || return primary_internal
    ci = ct_carrier_internal_energy(q, rho, gamma)
    isfinite(ci) || return primary_internal
    code = _ct_carrier_trust_code(ci, primary_internal)
    return (code == CT_CARRIER_TRUST_TRUSTED ||
            code == CT_CARRIER_TRUST_AUTOPASS) ? ci : primary_internal
end

# Applied area-integrated mass flux at the six faces of cell (i,j,k); the
# padded face-array convention matches _structured_face_flux_difference.
@inline function ct_carrier_face_mass_fluxes(Fx, Fy, Fz, i, j, k)
    o = STRUCTURED_FLUX_TANGENTIAL_HALO
    return (
        Fx[i, j+o, k+o, 1], Fx[i+Int32(1), j+o, k+o, 1],
        Fy[i+o, j, k+o, 1], Fy[i+o, j+Int32(1), k+o, 1],
        Fz[i+o, j+o, k, 1], Fz[i+o, j+o, k+Int32(1), 1],
    )
end

# Applied mass flux is positive in the +logical direction, so a positive face
# flux is inflow through the lo face and outflow through the hi face; the
# upwind side of the lo face is the lo neighbour and of the hi face is the cell.
@inline function ct_carrier_upwind_specific(q, Q, mdot, lo_i, lo_j, lo_k,
                                            hi_i, hi_j, hi_k)
    if mdot >= zero(mdot)
        return q[lo_i, lo_j, lo_k] / Q[lo_i, lo_j, lo_k, 1]
    end
    return q[hi_i, hi_j, hi_k] / Q[hi_i, hi_j, hi_k, 1]
end

@inline function ct_carrier_entropy_rhs(q, Q, Fx, Fy, Fz, inverse_volume,
                                        i, j, k, ii, jj, kk)
    mx_l, mx_h, my_l, my_h, mz_l, mz_h = ct_carrier_face_mass_fluxes(Fx, Fy, Fz, i, j, k)
    # lo face: upwind = lo neighbour (mdot>0) else the cell;
    # hi face: upwind = the cell (mdot>0) else the hi neighbour.
    net = (
        mx_l * ct_carrier_upwind_specific(q, Q, mx_l, ii-Int32(1), jj, kk, ii, jj, kk) -
        mx_h * ct_carrier_upwind_specific(q, Q, mx_h, ii, jj, kk, ii+Int32(1), jj, kk) +
        my_l * ct_carrier_upwind_specific(q, Q, my_l, ii, jj-Int32(1), kk, ii, jj, kk) -
        my_h * ct_carrier_upwind_specific(q, Q, my_h, ii, jj, kk, ii, jj+Int32(1), kk) +
        mz_l * ct_carrier_upwind_specific(q, Q, mz_l, ii, jj, kk-Int32(1), ii, jj, kk) -
        mz_h * ct_carrier_upwind_specific(q, Q, mz_h, ii, jj, kk, ii, jj, kk+Int32(1))
    )
    return inverse_volume[ii, jj, kk] * net
end
@inline function ct_internal_energy_face_flux(
    internal, Q, area, nx, ny, nz, left, right, face,
)
    il, jl, kl = left
    ir, jr, kr = right
    fi, fj, fk = face
    @inbounds volume_flux = FT(0.5) * area[fi,fj,fk] * (
        (Q[il,jl,kl,2] + Q[ir,jr,kr,2]) * nx[fi,fj,fk] +
        (Q[il,jl,kl,3] + Q[ir,jr,kr,3]) * ny[fi,fj,fk] +
        (Q[il,jl,kl,4] + Q[ir,jr,kr,4]) * nz[fi,fj,fk])
    @inbounds upwind_internal = volume_flux >= zero(FT) ?
        internal[il,jl,kl] : internal[ir,jr,kr]
    return upwind_internal * volume_flux, volume_flux
end

@inline function ct_internal_energy_rk_value(
    internal, internal_base, Q, inverse_volume,
    Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk,
    source_increment, dt, rk_weight, ii, jj, kk,
    Fx=nothing, Fy=nothing, Fz=nothing, i=Int32(0), j=Int32(0), k=Int32(0),
    probe=nothing, bid::Int32=Int32(0), origin=(0, 0, 0), U=nothing,
    worker=nothing,
)
    base = internal_base[ii,jj,kk]
    source = source_increment === nothing ? zero(FT) : source_increment[ii,jj,kk]
    @static if CT_DUAL_ENERGY_CARRIER_ENTROPY
        # Pure advection with the applied mass flux: no work sink, hence no
        # source-term CFL restriction and no path to a negative carrier.
        # Callers without an applied-flux context (e.g. the FOFC anchor
        # prediction) keep the stage value instead of inventing a flux.
        if Fx === nothing || Fy === nothing || Fz === nothing
            return internal[ii,jj,kk]
        end
        rhs = ct_carrier_entropy_rhs(internal, Q, Fx, Fy, Fz, inverse_volume,
                                     i, j, k, ii, jj, kk)
        q_stage = internal[ii,jj,kk]
        q_new = base + rk_weight * (q_stage - base + dt * rhs + source)
        @static if CT_CARRIER_POSITIVITY_PROBE
            if probe !== nothing && Fx !== nothing
                md = ct_carrier_face_mass_fluxes(Fx, Fy, Fz, i, j, k)
                # q, rho and the source offsets must come from ONE selection:
                # ct_carrier_upwind_specific picks lo when mdot >= 0, hi otherwise.
                f1 = ct_carrier_probe_upwind(internal,Q,md[1],ii,jj,kk,Int32(1),Int32(-1))
                f2 = ct_carrier_probe_upwind(internal,Q,md[2],ii,jj,kk,Int32(1),Int32(1))
                f3 = ct_carrier_probe_upwind(internal,Q,md[3],ii,jj,kk,Int32(2),Int32(-1))
                f4 = ct_carrier_probe_upwind(internal,Q,md[4],ii,jj,kk,Int32(2),Int32(1))
                f5 = ct_carrier_probe_upwind(internal,Q,md[5],ii,jj,kk,Int32(3),Int32(-1))
                f6 = ct_carrier_probe_upwind(internal,Q,md[6],ii,jj,kk,Int32(3),Int32(1))
                fs = (f1, f2, f3, f4, f5, f6)
                uq = SVector{6,FT}(ntuple(n -> fs[n][1], Val(6)))
                ur = SVector{6,FT}(ntuple(n -> fs[n][2], Val(6)))
                usrc = SVector{18,FT}(ntuple(
                    n -> fs[cld(n, 3)][2 + ((n - 1) % 3) + 1], Val(18)))
                # signed per-face contribution, same signs as ct_carrier_entropy_rhs
                sgn = SVector{6,FT}(1, -1, 1, -1, 1, -1)
                contrib = sgn .* md .* uq
                worst = argmin(contrib)
                rho_i = Q[ii,jj,kk,1]
                vol = inv(inverse_volume[ii,jj,kk])
                # label says dt*|F_out|/(Vol*rho_i), so the dt must be here
                ratio = dt * abs(md[worst]) / (vol * rho_i)
                # q's negative coefficient is the SUM over OUTFLOW faces, so the
                # single-face maximum can be < 1 while the total already exceeds
                # it. `sgn` is the CONTRIBUTION sign used by
                # ct_carrier_entropy_rhs (+1 on a lo face, -1 on a hi face).
                # Mass leaves the cell when mdot>0 on a hi face or mdot<0 on a
                # lo face, which is exactly sgn*mdot < 0.
                out_mask = (sgn .* md) .< FT(0)
                # explicit accumulation: a cell with no outflow face at all
                # would make a filtered `sum` reduce over an empty collection
                sum_out = FT(0)
                for f in 1:6
                    out_mask[f] && (sum_out += abs(md[f]))
                end
                sum_out_ratio = dt * sum_out / (vol * rho_i)
                ct_carrier_probe_maybe_record!(
                    probe, bid,
                    worker === nothing ? ct_carrier_probe_worker_id() :
                        Int32(worker),
                    origin, ii, jj, kk,
                    q_new, base, q_stage, source, dt, rk_weight, rhs,
                    md, uq, ur, usrc, ratio, sum_out_ratio,
                    Q[ii,jj,kk,1], U === nothing ? FT(0) : U[ii,jj,kk,1],
                )
            end
        end
        return q_new
    end
    cell = (ii,jj,kk)
    xp, xm = (ii+1,jj,kk), (ii-1,jj,kk)
    yp, ym = (ii,jj+1,kk), (ii,jj-1,kk)
    zp, zm = (ii,jj,kk+1), (ii,jj,kk-1)
    fxp, vxp = ct_internal_energy_face_flux(internal,Q,Areai,nxi,nyi,nzi,cell,xp,xp)
    fxm, vxm = ct_internal_energy_face_flux(internal,Q,Areai,nxi,nyi,nzi,xm,cell,cell)
    fyp, vyp = ct_internal_energy_face_flux(internal,Q,Areaj,nxj,nyj,nzj,cell,yp,yp)
    fym, vym = ct_internal_energy_face_flux(internal,Q,Areaj,nxj,nyj,nzj,ym,cell,cell)
    fzp, vzp = ct_internal_energy_face_flux(internal,Q,Areak,nxk,nyk,nzk,cell,zp,zp)
    fzm, vzm = ct_internal_energy_face_flux(internal,Q,Areak,nxk,nyk,nzk,zm,cell,cell)
    @inbounds begin
        flux_difference = (fxp-fxm) + (fyp-fym) + (fzp-fzm)
        volume_difference = (vxp-vxm) + (vyp-vym) + (vzp-vzm)
        rhs = -inverse_volume[ii,jj,kk] *
            (flux_difference + Q[ii,jj,kk,5] * volume_difference)
        return base + rk_weight *
            (internal[ii,jj,kk] - base + dt * rhs + source)
    end
end

function ct_internal_energy_rk_kernel!(
    candidate, internal, internal_base, Q, inverse_volume,
    Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk,
    source_increment, dt, rk_weight, nxp, nyp, nzp,
    Fx=nothing, Fy=nothing, Fz=nothing,
    U=nothing, probe=nothing, bid::Int32=Int32(0), origin=(0, 0, 0),
)
    i = (blockIdx().x - Int32(1))*blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1))*blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1))*blockDim().z + threadIdx().z
    (i > nxp || j > nyp || k > nzp) && return nothing
    ii,jj,kk = i+NG,j+NG,k+NG
    @inbounds candidate[ii,jj,kk] = ct_internal_energy_rk_value(
        internal,internal_base,Q,inverse_volume,
        Areai,nxi,nyi,nzi,Areaj,nxj,nyj,nzj,Areak,nxk,nyk,nzk,
        source_increment,dt,rk_weight,ii,jj,kk,
        Fx,Fy,Fz,i,j,k,probe,bid,origin,U)
    return nothing
end

function publish_ct_internal_energy!(block)
    block.rho_e_aux === nothing && return nothing
    cells = (NG+1:NG+block.Nx, NG+1:NG+block.Ny, NG+1:NG+block.Nz)
    copyto!(view(block.rho_e_aux,cells...), view(block.rho_e_aux_stage,cells...))
    return nothing
end

function advance_ct_internal_energy!(
    block, source_increment, dt, rk_weight;
    Fx=nothing, Fy=nothing, Fz=nothing,
    U=nothing, probe=nothing, bid::Int32=Int32(0), origin=(0, 0, 0),
    publish::Bool=true,
)
    block.rho_e_aux === nothing && return nothing
    nb = (cld(block.Nx,nthreads[1]),cld(block.Ny,nthreads[2]),cld(block.Nz,nthreads[3]))
    @gpu_launch threads=nthreads blocks=nb ct_internal_energy_rk_kernel!(
        block.rho_e_aux_stage, block.rho_e_aux, block.rho_e_aux_n,
        block.Q, block.Vol,
        block.Areai,block.nxi,block.nyi,block.nzi,
        block.Areaj,block.nxj,block.nyj,block.nzj,
        block.Areak,block.nxk,block.nyk,block.nzk,
        source_increment,dt,rk_weight,block.Nx,block.Ny,block.Nz,
        Fx,Fy,Fz,U,probe,bid,origin)
    # Publish physical cells only; retain the old halo until the next exchange.
    publish && publish_ct_internal_energy!(block)
    return nothing
end

# Magnetic recovery shared by conditioned internal-energy checks.
# Face arrays hold the perturbation flux; no old-stage Q cache is consulted.
@inline function ct_energy_perturbation_b(faces, metrics, ii, jj, kk)
    return @static if @isdefined(ct_canonical_recover_perturbation_b)
        ct_canonical_recover_perturbation_b(
            faces[1],faces[2],faces[3],
            metrics[1],metrics[2],metrics[3],metrics[4],
            metrics[5],metrics[6],metrics[7],metrics[8],
            metrics[9],metrics[10],metrics[11],metrics[12],
            ct_cell_b_recovery,ii,jj,kk)
    else
        ct_recover_cell_b_lsq2_at(
            faces[1],faces[2],faces[3],
            metrics[1],metrics[2],metrics[3],metrics[4],
            metrics[5],metrics[6],metrics[7],metrics[8],
            metrics[9],metrics[10],metrics[11],metrics[12],ii,jj,kk)
    end
end

const CT_INTERNAL_ENERGY_LOADED = true
