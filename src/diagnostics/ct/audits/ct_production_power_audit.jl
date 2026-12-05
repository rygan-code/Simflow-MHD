# PRODUCER_FLUX CPU-only production power audit.
#
# This module consumes the actual structured face-flux contracts after face
# averaging, orientation, low-order replacement, and transport scaling.  It
# is diagnostic only: it does not mutate U, Phi, CT state, or any production
# task-graph resource.

struct CTProductionFaceLedger{T,F}
    face::F
    area::T
    outward_sign::T
    integrated_total::SVector{9,T}
    integrated_hydro::SVector{9,T}
    integrated_em_central::SVector{9,T}
    integrated_em_diss::SVector{9,T}
end

@inline function _ct_producer_flux_validate_area_sign(area::T, outward_sign::T) where {T<:AbstractFloat}
    isfinite(area) && area > zero(T) || throw(ArgumentError("face area must be finite and positive"))
    outward_sign in (one(T), -one(T)) || throw(ArgumentError("outward sign must be exactly +1 or -1"))
    return nothing
end

if !@isdefined(CT_PRODUCER_FLUX_PARTS_LOADED)
    include(joinpath(@__DIR__, "..", "..", "..", "numerics", "ct", "ct_flux_parts.jl"))
end

function ct_producer_flux_face_ledger(face, area::Real, outward_sign::Real)
    T = eltype(face isa MHDFluxResult ? face.total : face.inviscid.total)
    a = T(area)
    s = T(outward_sign)
    _ct_producer_flux_validate_area_sign(a, s)
    total, hydro, em_central, em_diss = _ct_producer_flux_flux_parts(face)
    factor = a*s
    return CTProductionFaceLedger{T,typeof(face)}(
        face, a, s, factor*total, factor*hydro,
        factor*em_central, factor*em_diss,
    )
end

@inline function _ct_producer_flux_validate_ledger(ledger)
    ledger isa CTProductionFaceLedger || throw(ArgumentError("expected CTProductionFaceLedger entries"))
    return nothing
end

"""Audit the actual six-face conservative update and its power terms.

`observed_delta_u` is the independently captured conservative stage increment.
`delta_ke`, `delta_me`, and `delta_eint` are the corresponding exact discrete
increments for the same stage.  No residual is used to construct any input.
"""
function ct_producer_flux_six_face_power_audit(
    ledgers,
    effective_dt::Real,
    inv_volume::Real,
    observed_delta_u::SVector{9,T},
    delta_ke::T,
    delta_me::T,
    delta_eint::T,
) where {T<:AbstractFloat}
    length(ledgers) == 6 || throw(ArgumentError("PRODUCER_FLUX requires exactly six face ledgers"))
    isfinite(effective_dt) && effective_dt > zero(effective_dt) ||
        throw(ArgumentError("effective_dt must be finite and positive"))
    isfinite(inv_volume) && inv_volume > zero(inv_volume) ||
        throw(ArgumentError("inv_volume must be finite and positive"))
    all(isfinite, observed_delta_u) || throw(ArgumentError("observed conservative increment must be finite"))
    all(isfinite, (delta_ke, delta_me, delta_eint)) ||
        throw(ArgumentError("power increments must be finite"))
    foreach(_ct_producer_flux_validate_ledger, ledgers)
    face_sum_total = sum((l.integrated_total for l in ledgers), init=zero(observed_delta_u))
    face_sum_hydro = sum((l.integrated_hydro for l in ledgers), init=zero(observed_delta_u))
    face_sum_em_central = sum((l.integrated_em_central for l in ledgers), init=zero(observed_delta_u))
    face_sum_em_diss = sum((l.integrated_em_diss for l in ledgers), init=zero(observed_delta_u))
    scale = -T(effective_dt)*T(inv_volume)
    predicted_delta_u = scale*face_sum_total
    predicted_delta_u_hydro = scale*face_sum_hydro
    predicted_delta_u_em_central = scale*face_sum_em_central
    predicted_delta_u_em_diss = scale*face_sum_em_diss
    six_face_residual = observed_delta_u - predicted_delta_u
    u5_flux_increment = predicted_delta_u[5]
    power_residual = u5_flux_increment - (delta_ke + delta_me + delta_eint)
    per_face_u5 = map(l -> scale*l.integrated_total[5], ledgers)
    per_face_u5 = collect(per_face_u5)
    per_face_em_u5 = map(l -> scale*(l.integrated_em_central[5] + l.integrated_em_diss[5]), ledgers)
    per_face_em_u5 = collect(per_face_em_u5)
    return (
        face_sum_total=face_sum_total,
        face_sum_hydro=face_sum_hydro,
        face_sum_em_central=face_sum_em_central,
        face_sum_em_diss=face_sum_em_diss,
        predicted_delta_u=predicted_delta_u,
        predicted_delta_u_hydro=predicted_delta_u_hydro,
        predicted_delta_u_em_central=predicted_delta_u_em_central,
        predicted_delta_u_em_diss=predicted_delta_u_em_diss,
        observed_delta_u=observed_delta_u,
        six_face_residual=six_face_residual,
        u5_flux_increment=u5_flux_increment,
        delta_ke=delta_ke,
        delta_me=delta_me,
        delta_eint=delta_eint,
        power_residual=power_residual,
        per_face_u5=per_face_u5,
        per_face_em_u5=per_face_em_u5,
    )
end

function ct_producer_flux_require_roundoff(audit; atol::Real, rtol::Real)
    isfinite(atol) && atol >= 0 || throw(ArgumentError("atol must be finite and nonnegative"))
    isfinite(rtol) && rtol >= 0 || throw(ArgumentError("rtol must be finite and nonnegative"))
    scale = max(maximum(abs, collect(audit.observed_delta_u)), 1.0)
    maximum(abs, collect(audit.six_face_residual)) <= atol + rtol*scale ||
        throw(AssertionError("actual six-face conservative update does not close"))
    pscale = max(abs(audit.u5_flux_increment), abs(audit.delta_ke) +
                 abs(audit.delta_me) + abs(audit.delta_eint), 1.0)
    abs(audit.power_residual) <= atol + rtol*pscale ||
        throw(AssertionError("U5 = kinetic + magnetic + internal power ledger does not close"))
    return true
end

"""Normalize the existing Phase-1F six-face capture into the PRODUCER_FLUX ledger.

`rows` is the real production capture emitted by `ct_rusanov_face_build`:
`RC_FEM_TOTAL` is the replayed electromagnetic face power after the exact
production-state reconstruction, while `RC_PRODF5_T` is the actual shared
production `U5` face flux (area already included).  The alternating signs are
the structured divergence convention used by the production RK update.

This function is CPU-only and diagnostic.  It does not infer a flux from a
residual and does not alter any production buffer.
"""
function ct_producer_flux_rusanov_rows_audit(
    rows::AbstractMatrix,
    inv_volume::Real,
    effective_dt::Real,
    me_total_t0::Real,
    me_total_t2::Real;
    delta_ke::Real=0.0,
    delta_eint::Real=0.0,
    rk_coeff::Real=1.0,
    delta_me::Union{Real,Nothing}=nothing,
    fem_total_col::Integer=14,
    prod_u5_col::Integer=16,
)
    size(rows, 1) == 6 || throw(ArgumentError("PRODUCER_FLUX rows must contain six faces"))
    isfinite(inv_volume) && inv_volume > 0 || throw(ArgumentError("inv_volume must be positive"))
    isfinite(effective_dt) && effective_dt > 0 || throw(ArgumentError("effective_dt must be positive"))
    isfinite(me_total_t0) && isfinite(me_total_t2) || throw(ArgumentError("magnetic energies must be finite"))
    isfinite(rk_coeff) && rk_coeff > 0 || throw(ArgumentError("rk_coeff (SSP-RK3 carry) must be finite and positive"))
    1 <= fem_total_col <= size(rows, 2) || throw(BoundsError(rows, (:, fem_total_col)))
    1 <= prod_u5_col <= size(rows, 2) || throw(BoundsError(rows, (:, prod_u5_col)))
    all(isfinite, rows[:, fem_total_col]) && all(isfinite, rows[:, prod_u5_col]) ||
        throw(ArgumentError("captured face powers must be finite"))
    signs = (1.0, -1.0, 1.0, -1.0, 1.0, -1.0)
    fem_faces = Float64.(rows[:, fem_total_col])
    prod_u5_faces = Float64.(rows[:, prod_u5_col])
    signed_prod_u5_faces = signs .* prod_u5_faces
    orientations = size(rows, 2) >= PRODUCER_FLUX_RC_ORIENT ?
        rows[:, PRODUCER_FLUX_RC_ORIENT] : ones(6)
    all(value -> value in (-1.0, 1.0), orientations) ||
        throw(ArgumentError("face orientation must be +1 or -1"))
    sum_fem = sum(orientations .* fem_faces)
    sum_prod_u5 = sum(signed_prod_u5_faces)
    delta_m_riemann = -Float64(effective_dt)*Float64(inv_volume)*sum_fem
    delta_m_ct = Float64(me_total_t2) - Float64(me_total_t0)
    # SSP-RK3 carry: the stage's applied U5 divergence is rk_coeff × the raw
    # six-face flux divergence (stage1=1, stage2=1/4, stage3=2/3), matching
    # `_structured_rk_a` and the observed same-stage ΔU5 (U = Un + a*(...)).
    delta_u5_flux = Float64(rk_coeff)*Float64(effective_dt)*
        Float64(inv_volume)*sum_prod_u5
    delta_ke = Float64(delta_ke)
    delta_eint = Float64(delta_eint)
    # Power-ledger magnetic term: defaults to the raw CT increment ΔME_CT
    # (stage-1 / legacy callers); the production hook passes the affine
    # applied A(ME) so the ledger aligns with the rk-scaled flux divergence.
    ledger_me = delta_me === nothing ? delta_m_ct : Float64(delta_me)
    return (
        fem_faces=fem_faces,
        prod_u5_faces=prod_u5_faces,
        signed_prod_u5_faces=signed_prod_u5_faces,
        sum_fem=sum_fem,
        sum_prod_u5=sum_prod_u5,
        delta_m_riemann=delta_m_riemann,
        delta_m_ct=delta_m_ct,
        magnetic_gap=delta_m_riemann - delta_m_ct,
        delta_u5_flux=delta_u5_flux,
        delta_ke=delta_ke,
        delta_eint=delta_eint,
        delta_me_applied=ledger_me,
        power_gap=delta_u5_flux - (delta_ke + ledger_me + delta_eint),
    )
end

# ─── Full production capture schema (PRODUCER_FLUX applied-decomposition extension) ────
#
# Producer layout: ct_local_rusanov_face_audit.jl writes 81-column rows
# (RC_PER_REC = 81).  Columns 1..36 are the legacy Phase-1F scalar layout
# (face label / area / normal / lambda / ch / background B0, the F_em,num
# scalar replay, the actual production U5 scalar, the two interface states and
# their magnetic energies).  Columns 37..45 add the canonical owner (rank /
# block / local cell), the owner-side orientation, and the two-sided
# divergence signs; columns 46..81 hold the COMPLETE applied decomposition of
# the actual production MHD applied face flux:
#
#   total (46..54)    = actual production shared Fx/Fy/Fz[.., n] * Area
#                       (all nine conservative components, area-integrated)
#   hydro (55..63)    = replayed production Blend_Flux(...,Val(true)) hydro*A
#   em_central (64..72)= ... em_central * A
#   em_diss   (73..81) = ... em_diss * A
#
# so the G2 evidence `total == hydro + em_central + em_diss` is checked
# against the REAL captured production flux, never a residual-derived one.
# The consumer keeps its own numeric layout so this module stays
# standalone-loadable; the unit test pins the positions to the producer
# constants in ct_local_rusanov_face_audit.jl.
const PRODUCER_FLUX_RC_PER_REC_FULL = 81
const PRODUCER_FLUX_RC_OWNER_RANK   = 37
const PRODUCER_FLUX_RC_OWNER_BLOCK  = 38
const PRODUCER_FLUX_RC_OWNER_X      = 39
const PRODUCER_FLUX_RC_OWNER_Y      = 40
const PRODUCER_FLUX_RC_OWNER_Z      = 41
const PRODUCER_FLUX_RC_ORIENT       = 42   # owner-side: captured normal == owner-outward
const PRODUCER_FLUX_RC_ORIENT_OPP   = 43   # opposite side (NaN at block/boundary faces)
const PRODUCER_FLUX_RC_SIGN_OWNER   = 44   # owner divergence-accumulation sign (+1 lo, -1 hi)
const PRODUCER_FLUX_RC_SIGN_OPP     = 45   # opposite-side sign (NaN when the neighbour is
                                 # not a real cell of this block)
const PRODUCER_FLUX_RC_FLUX_TOTAL_1 = 46   # 46..54
const PRODUCER_FLUX_RC_FLUX_HYDRO_1 = 55   # 55..63
const PRODUCER_FLUX_RC_FLUX_EMC_1   = 64   # 64..72
const PRODUCER_FLUX_RC_FLUX_EMD_1   = 73   # 73..81

@inline function _ct_producer_flux_full_face(
    rows::AbstractMatrix, f::Integer,
    inv_vol::Float64, dt::Float64,
    fem_total_col::Integer, prod_u5_col::Integer,
    flux_total_1::Integer, hydro_1::Integer, emc_1::Integer, emd_1::Integer,
    rk_coeff::Float64=1.0,
)
    total = SVector{9,Float64}(
        ntuple(n -> Float64(rows[f, flux_total_1 + n - 1]), Val(9)),
    )
    hydro = SVector{9,Float64}(
        ntuple(n -> Float64(rows[f, hydro_1 + n - 1]), Val(9)),
    )
    emc = SVector{9,Float64}(
        ntuple(n -> Float64(rows[f, emc_1 + n - 1]), Val(9)),
    )
    emd = SVector{9,Float64}(
        ntuple(n -> Float64(rows[f, emd_1 + n - 1]), Val(9)),
    )
    reassembly_residual = total - (hydro + emc + emd)
    sign_owner = Float64(rows[f, PRODUCER_FLUX_RC_SIGN_OWNER])
    return (
        face=Int(round(rows[f, 1])),
        area=Float64(rows[f, 2]),
        orientation=Float64(rows[f, PRODUCER_FLUX_RC_ORIENT]),
        orientation_opposite=Float64(rows[f, PRODUCER_FLUX_RC_ORIENT_OPP]),
        sign_owner=sign_owner,
        sign_opposite=Float64(rows[f, PRODUCER_FLUX_RC_SIGN_OPP]),
        fem_total=Float64(rows[f, fem_total_col]),
        prod_u5_total=Float64(rows[f, prod_u5_col]),
        total=total,
        hydro=hydro,
        em_central=emc,
        em_diss=emd,
        reassembly_residual=reassembly_residual,
        u5_flux_face=rk_coeff*Float64(dt)*inv_vol*sign_owner*Float64(rows[f, prod_u5_col]),
        em_u5_face=rk_coeff*Float64(dt)*inv_vol*sign_owner*(emc[5] + emd[5]),
        delta_m_face=-Float64(dt)*inv_vol*Float64(rows[f, PRODUCER_FLUX_RC_ORIENT])*Float64(rows[f, fem_total_col]),
    )
end

"""Full-schema PRODUCER_FLUX audit of the real production six-face capture.

Consumes the 81-column production rows emitted by `ct_rusanov_face_build`
(total/hydro/em_central/em_diss applied decomposition + canonical owner +
orientation + two-sided signs), the scalar U5 / F_em,num columns, and the REAL
same-stage increments `delta_ke` / `delta_eint` (plus the observed stage U5
change when available).  Unlike the legacy `ct_producer_flux_rusanov_rows_audit`, this
function REFUSES incomplete rows: the decomposition evidence (and therefore
the G2 and complete-power-ledger gates) cannot be silently derived from the
scalar columns.
"""
function ct_producer_flux_rusanov_rows_audit_full(
    rows::AbstractMatrix,
    inv_volume::Real,
    effective_dt::Real,
    me_total_t0::Real,
    me_total_t2::Real,
    delta_ke::Real,
    delta_eint::Real,
    observed_delta_u5::Union{Real,Nothing}=nothing;
    fem_total_col::Integer=14,
    prod_u5_col::Integer=16,
    flux_total_1::Integer=PRODUCER_FLUX_RC_FLUX_TOTAL_1,
    hydro_1::Integer=PRODUCER_FLUX_RC_FLUX_HYDRO_1,
    em_central_1::Integer=PRODUCER_FLUX_RC_FLUX_EMC_1,
    em_diss_1::Integer=PRODUCER_FLUX_RC_FLUX_EMD_1,
    rk_coeff::Real=1.0,
    delta_me_applied::Union{Real,Nothing}=nothing,
)
    size(rows, 1) == 6 || throw(ArgumentError("PRODUCER_FLUX full rows must contain six faces"))
    size(rows, 2) >= PRODUCER_FLUX_RC_PER_REC_FULL || throw(ArgumentError(
        "PRODUCER_FLUX full rows require the $PRODUCER_FLUX_RC_PER_REC_FULL-column production " *
        "schema; got $(size(rows, 2)) columns. An incomplete capture cannot " *
        "support the applied-decomposition evidence (G2 / full power ledger).",
    ))
    isfinite(inv_volume) && inv_volume > 0 || throw(ArgumentError("inv_volume must be positive"))
    isfinite(effective_dt) && effective_dt > 0 || throw(ArgumentError("effective_dt must be positive"))
    isfinite(rk_coeff) && rk_coeff > 0 || throw(ArgumentError("rk_coeff (SSP-RK3 carry) must be finite and positive"))
    isfinite(me_total_t0) && isfinite(me_total_t2) || throw(ArgumentError("magnetic energies must be finite"))
    isfinite(delta_ke) && isfinite(delta_eint) || throw(ArgumentError(
        "complete U5 = kinetic + magnetic + internal power ledger requires " *
        "real same-stage delta_ke and delta_eint",
    ))
    for (name, base) in ((:fem_total_col, fem_total_col), (:prod_u5_col, prod_u5_col),
                         (:flux_total_1, flux_total_1), (:hydro_1, hydro_1),
                         (:em_central_1, em_central_1), (:em_diss_1, em_diss_1))
        1 <= base <= size(rows, 2) || throw(BoundsError(rows, (:, base)))
    end
    flux_total_1 + 8 <= size(rows, 2) || throw(BoundsError(rows, (:, flux_total_1 + 8)))
    hydro_1 + 8 <= size(rows, 2) || throw(BoundsError(rows, (:, hydro_1 + 8)))
    em_central_1 + 8 <= size(rows, 2) || throw(BoundsError(rows, (:, em_central_1 + 8)))
    em_diss_1 + 8 <= size(rows, 2) || throw(BoundsError(rows, (:, em_diss_1 + 8)))
    all(isfinite, rows[:, fem_total_col]) && all(isfinite, rows[:, prod_u5_col]) ||
        throw(ArgumentError("captured face powers must be finite"))
    for f in 1:6
        for (name, base) in ((:total, flux_total_1), (:hydro, hydro_1),
                             (:em_central, em_central_1), (:em_diss, em_diss_1))
            all(isfinite, rows[f, base:base+8]) || throw(ArgumentError(
                "face $f $name decomposition must be finite (missing evidence)",
            ))
        end
        s = Float64(rows[f, PRODUCER_FLUX_RC_SIGN_OWNER])
        s in (1.0, -1.0) || throw(ArgumentError("face $f owner sign must be ±1"))
        o = Float64(rows[f, PRODUCER_FLUX_RC_ORIENT])
        o in (1.0, -1.0) || throw(ArgumentError("face $f orientation must be ±1"))
        all(isfinite, (rows[f, PRODUCER_FLUX_RC_OWNER_RANK], rows[f, PRODUCER_FLUX_RC_OWNER_BLOCK],
                       rows[f, PRODUCER_FLUX_RC_OWNER_X], rows[f, PRODUCER_FLUX_RC_OWNER_Y],
                       rows[f, PRODUCER_FLUX_RC_OWNER_Z])) || throw(ArgumentError(
            "face $f canonical owner metadata must be finite",
        ))
    end

    inv_vol_f = Float64(inv_volume)
    dt_f = Float64(effective_dt)
    faces = [
        _ct_producer_flux_full_face(rows, f, inv_vol_f, dt_f, fem_total_col, prod_u5_col,
                          flux_total_1, hydro_1, em_central_1, em_diss_1, Float64(rk_coeff))
        for f in 1:6
    ]
    fem_faces = Float64.(rows[:, fem_total_col])
    prod_u5_faces = Float64.(rows[:, prod_u5_col])
    signed_prod_u5_faces = [faces[f].sign_owner*prod_u5_faces[f] for f in 1:6]
    sum_fem = sum(faces[index].orientation*fem_faces[index] for index in 1:6)
    sum_prod_u5 = sum(signed_prod_u5_faces)
    delta_m_riemann = -dt_f*inv_vol_f*sum_fem
    delta_m_ct = Float64(me_total_t2) - Float64(me_total_t0)
    # SSP-RK3 carry: the stage's applied U5 divergence is rk_coeff × the raw
    # six-face flux divergence (stage1=1, stage2=1/4, stage3=2/3), matching
    # `_structured_rk_a` and the observed same-stage ΔU5
    # (U = Un + a*(updated - Un)).  The decomposition reassembly (total,
    # hydro, em_central, em_diss) and the magnetic ledgers are carry-free.
    delta_u5_flux = Float64(rk_coeff)*dt_f*inv_vol_f*sum_prod_u5
    delta_ke_f = Float64(delta_ke)
    delta_eint_f = Float64(delta_eint)
    # Power-ledger magnetic term: defaults to the raw CT increment ΔME_CT;
    # the production hook passes the affine applied A(ME) so the ledger term
    # pairs with the rk-scaled applied flux divergence.  The magnetic_gap
    # (Poynting vs CT) always uses the raw CT increment delta_m_ct.
    ledger_me = delta_me_applied === nothing ? delta_m_ct : Float64(delta_me_applied)
    ke_me_eint_sum = delta_ke_f + ledger_me + delta_eint_f
    power_gap = delta_u5_flux - ke_me_eint_sum
    observed = observed_delta_u5 === nothing ? NaN :
        Float64(observed_delta_u5)
    u5_closure_residual = observed_delta_u5 === nothing ? NaN :
        delta_u5_flux - Float64(observed_delta_u5)
    zero9 = zero(SVector{9,Float64})
    face_sum_total = sum((f.sign_owner*f.total for f in faces), init=zero9)
    face_sum_hydro = sum((f.sign_owner*f.hydro for f in faces), init=zero9)
    face_sum_em_central = sum((f.sign_owner*f.em_central for f in faces), init=zero9)
    face_sum_em_diss = sum((f.sign_owner*f.em_diss for f in faces), init=zero9)
    applied_scale = Float64(rk_coeff)*dt_f*inv_vol_f
    predicted_delta_u = applied_scale*face_sum_total
    predicted_delta_u_hydro = applied_scale*face_sum_hydro
    predicted_delta_u_em_central = applied_scale*face_sum_em_central
    predicted_delta_u_em_diss = applied_scale*face_sum_em_diss
    max_reassembly_residual = maximum(
        (maximum(abs, f.reassembly_residual) for f in faces),
    )
    signs_consistent = all(faces) do f
        (isfinite(f.sign_opposite) ? (f.sign_opposite == -f.sign_owner) : true) &&
        (isfinite(f.orientation_opposite) ? (f.orientation_opposite == -f.orientation) : true)
    end
    total_u5_col_consistent = all(f -> f.total[5] == f.prod_u5_total, faces)
    return (
        schema_complete=true,
        schema_width=size(rows, 2),
        faces=faces,
        fem_faces=fem_faces,
        prod_u5_faces=prod_u5_faces,
        signed_prod_u5_faces=signed_prod_u5_faces,
        sum_fem=sum_fem,
        sum_prod_u5=sum_prod_u5,
        delta_m_riemann=delta_m_riemann,
        delta_m_ct=delta_m_ct,
        magnetic_gap=delta_m_riemann - delta_m_ct,
        delta_u5_flux=delta_u5_flux,
        delta_ke=delta_ke_f,
        delta_eint=delta_eint_f,
        delta_me_applied=ledger_me,
        ke_me_eint_sum=ke_me_eint_sum,
        power_gap=power_gap,
        observed_delta_u5=observed,
        u5_closure_residual=u5_closure_residual,
        face_sum_total=face_sum_total,
        face_sum_hydro=face_sum_hydro,
        face_sum_em_central=face_sum_em_central,
        face_sum_em_diss=face_sum_em_diss,
        predicted_delta_u=predicted_delta_u,
        predicted_delta_u_hydro=predicted_delta_u_hydro,
        predicted_delta_u_em_central=predicted_delta_u_em_central,
        predicted_delta_u_em_diss=predicted_delta_u_em_diss,
        max_reassembly_residual=max_reassembly_residual,
        signs_consistent=signs_consistent,
        total_u5_col_consistent=total_u5_col_consistent,
    )
end

"""Roundoff gate for the full-schema production audit.

Checks, under an explicit (atol, rtol) contract:
  1. schema completeness + evidence consistency (rows width, owner/signs,
     total[5] vs the scalar U5 column, two-sided sign antisymmetry);
  2. the six-face U5 closure against the observed same-stage ΔU5
     (requires `observed_delta_u5` — missing evidence is rejected, it cannot
     silently pass);
  3. the complete power ledger ΔU5_flux = ΔKE + ΔME_CT + Δeint (the three
     terms are the REAL same-stage increments, none residual-derived);
  4. the applied-decomposition reassembly total == hydro + em_central +
     em_diss to roundoff on every face.
"""
function ct_producer_flux_full_rows_require_roundoff(full; atol::Real, rtol::Real)
    full.schema_complete || throw(ArgumentError("PRODUCER_FLUX full audit requires the complete schema"))
    isfinite(atol) && atol >= 0 || throw(ArgumentError("atol must be finite and nonnegative"))
    isfinite(rtol) && rtol >= 0 || throw(ArgumentError("rtol must be finite and nonnegative"))
    full.total_u5_col_consistent || throw(AssertionError(
        "captured decomposition total[5] disagrees with the scalar U5 column",
    ))
    full.signs_consistent || throw(AssertionError(
        "two-sided signs / orientation are not antisymmetric",
    ))
    isfinite(full.observed_delta_u5) || throw(ArgumentError(
        "U5 closure gate requires an observed same-stage ΔU5 (missing evidence)",
    ))
    # The six-face divergence can be a small residual of much larger
    # opposing face contributions.  Scaling only by the final net increment
    # (and an arbitrary floor of one) makes ordinary summation roundoff look
    # like a physical closure error.  Budget the floating-point error against
    # the actual terms that were summed instead.
    face_u5_scale = sum(abs(f.u5_flux_face) for f in full.faces)
    scale = abs(full.delta_u5_flux) + abs(full.observed_delta_u5) + face_u5_scale
    abs(full.u5_closure_residual) <= atol + rtol*scale ||
        throw(AssertionError("production six-face U5 closure does not round off"))
    # Use the magnetic increment actually present in the applied power
    # ledger.  `delta_m_ct` is retained for the independent magnetic-gap
    # diagnostic and need not be the same RK-scaled quantity.
    pscale = face_u5_scale + abs(full.delta_u5_flux) + abs(full.delta_ke) +
             abs(full.delta_me_applied) + abs(full.delta_eint)
    abs(full.power_gap) <= atol + rtol*pscale ||
        throw(AssertionError(
            "production U5 = kinetic + magnetic + internal power ledger does not round off",
        ))
    rscale = max(maximum((maximum(abs, f.total) for f in full.faces)), 1.0)
    full.max_reassembly_residual <= atol + rtol*rscale ||
        throw(AssertionError(
            "production decomposition total != hydro + em_central + em_diss (roundoff)",
        ))
    return true
end
