# EM - Riemann electromagnetic decomposition: scalar EM energy face capture.
#
# This module is the CPU/reference capture of the *actual applied* scalar
# electromagnetic U5 face value, and measures its difference against the CT
# Hodge shared-face power (S_Hodge) built by CTUnifiedGreen / CTSharedPowerFace.
#
#   delta_F5_face = S_Hodge_face - orientation*area*(energy_central+energy_diss)
#
# The production term energy_central+energy_diss is read from the **final
# applied decomposition** of an MHDAppliedFaceFlux - after face averaging,
# background split, orientation, low-order replacement, and transport scaling
# (the FOFC replace -> transport scale chain).  It is NEVER reconstructed from
# total[5], never recomputed from a fresh Rusanov/HLLD solve, and never inferred
# from a cell residual.
#
# Scope: the CPU/reference ledger is observational and applies no energy
# correction.  The production path has a compile-time-off scalar GPU capture
# buffer that is filled only when CT_EM_FLUX_CAPTURE=true; it does not alter
# U5, pressure, CT, positivity, or the default task-graph path.  The S_Hodge
# side lives in the pure CPU reference CTUnifiedGreen / CTSharedFaceEnergyFlux
# ledger.

if !@isdefined(MHDFluxResult)
    include(joinpath(@__DIR__, "..", "..", "..", "numerics", "fluxes", "mhd_flux_contract.jl"))
end
if !@isdefined(CTSharedFaceEnergyFlux)
    include(joinpath(@__DIR__, "..", "reference", "ct_shared_face_energy_flux.jl"))
end
if !@isdefined(CTUnifiedGreenOperator)
    include(joinpath(@__DIR__, "..", "reference", "ct_unified_green_operator.jl"))
end
if !@isdefined(CTSharedPowerFace)
    include(joinpath(@__DIR__, "..", "reference", "ct_shared_face_power_contract.jl"))
end

# ===========================================================================
# One captured EM energy face.  `riemann_power` is orientation*area*(ec+ed)
# from the real final applied decomposition; `delta_f5` is the gap to the
# CT Hodge shared power.  Opposite-cell reads flip orientation only, keeping
# the SAME scalar (never recomputed from the neighbouring cell).
# ===========================================================================
struct CTEMFaceCapture{T}
    face_id::Int
    owner::Int
    area::T
    orientation::Int8
    energy_central::T
    energy_diss::T
    riemann_power::T        # orientation*area*(energy_central+energy_diss)
    ct_hodge_power::T       # S_Hodge on this side (orientation-aware)
    delta_f5::T             # ct_hodge_power - riemann_power

    function CTEMFaceCapture(
        face_id::Integer, owner::Integer, area::T, orientation::Integer,
        energy_central::T, energy_diss::T, ct_hodge_power::T,
    ) where {T<:AbstractFloat}
        isfinite(area) && area > zero(T) || throw(ArgumentError(
            "EM EM-capture face area must be finite and positive",
        ))
        orientation in (-1, 1) || throw(ArgumentError(
            "EM EM-capture face orientation must be -1 or +1",
        ))
        all(isfinite, (energy_central, energy_diss, ct_hodge_power)) ||
            throw(ArgumentError("EM EM-capture face values must be finite"))
        riemann = T(orientation)*area*(energy_central + energy_diss)
        new{T}(
            Int(face_id), Int(owner), area, Int8(orientation),
            energy_central, energy_diss, riemann,
            ct_hodge_power, ct_hodge_power - riemann,
        )
    end
end

"""Read the same physical face from the opposite cell.

Only the orientation flips; the scalar (energy_central+energy_diss) is the same
canonical value, never recomputed from the neighbouring decomposition.  The
riemann and hodge powers both reverse sign (they carry the outward
orientation), so delta_f5 is antisymmetric and cancels on the two sides of
one internal physical face.
"""
function ct_em_face_opposite(face::CTEMFaceCapture{T}) where {T}
    return CTEMFaceCapture(
        face.face_id, face.owner, face.area, -Int(face.orientation),
        face.energy_central, face.energy_diss, -face.ct_hodge_power,
    )
end

# ===========================================================================
# Production-term extraction from the FINAL applied decomposition.  This is the
# only admissible path: an MHDAppliedFaceFlux (already carrying the
# replace+scale mutations) whose inviscid .em carries the exact central/diss
# split of Blend_Flux(...,Val(true)) through background split and face
# averaging.  No fallback to total[5] is allowed.
# ===========================================================================
@inline _ct_em_applied_em_energy(applied::MHDAppliedFaceFlux) =
    applied.inviscid.em.energy_central + applied.inviscid.em.energy_diss

"""Build one captured EM-energy face from the final applied decomposition.

`applied` is the actual applied MHDAppliedFaceFlux after background split and
the FOFC replace -> transport scale chain (and, if it was face-averaged, after
the point-to-area average).  `ct_hodge_power` is the owner-oriented,
area-integrated CT Hodge shared-face power for this same physical face.
"""
function ct_em_capture_face(
    face_id::Integer, owner::Integer, applied,
    area::Real, orientation::Integer=1,
    ct_hodge_power::Real=zero(area),
)
    applied isa MHDAppliedFaceFlux || throw(ArgumentError(
        "EM EM capture requires MHDAppliedFaceFlux (the final applied " *
        "decomposition); refusing a bare MHDFluxResult or a raw flux vector",
    ))
    T = typeof(_ct_em_applied_em_energy(applied))
    ec = T(applied.inviscid.em.energy_central)
    ed = T(applied.inviscid.em.energy_diss)
    ct = T(ct_hodge_power)
    return CTEMFaceCapture(
        Int(face_id), Int(owner), T(area), Int(orientation), ec, ed, ct,
    )
end

"""Delta ledger over faces: S_Hodge vs the final applied Riemann EM power.

Internal faces are validated by owner/opposite agreement: the SAME scalar is
consumed by both cells, so their deltas are sign-antisymmetric and cancel.
"""
function ct_em_face_delta_audit(faces)
    facelist = collect(faces)
    isempty(facelist) && throw(ArgumentError("EM EM-capture audit needs faces"))
    seen = Dict{Int,typeof(first(facelist))}()
    sum_delta = zero(first(facelist).delta_f5)
    for f in facelist
        haskey(seen, f.face_id) && throw(ArgumentError(
            "duplicate physical face id " * string(f.face_id) * " in EM EM capture",
        ))
        seen[f.face_id] = f
        sum_delta += f.delta_f5
    end
    return (faces=facelist, seen=seen, sum_delta=sum_delta)
end

"""Internal-face telescoping: owner and opposite views cancel to zero.

For each face its opposite view is built from the SAME canonical scalar, so
delta(opposite) == -delta(owner) algebraically; the pair sums to exactly zero.
"""
function ct_em_internal_face_telescoping(faces)
    for f in faces
        opp = ct_em_face_opposite(f)
        (opp.delta_f5 + f.delta_f5 == zero(f.delta_f5)) || return false
    end
    return true
end
