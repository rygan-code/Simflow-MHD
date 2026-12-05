# CPU/reference contract for one canonical shared-face electromagnetic-energy
# flux.  The CT side supplies a forward-constructed Hodge/Green face power;
# the Riemann side supplies the *actual applied* U5 electromagnetic energy
# flux.  Their difference is a face correction, never a cell residual.
#
# This file is intentionally observational.  It does not alter the default
# production task graph or inject a local pressure/U5 patch.  Once the
# Cartesian/metric gates are enabled, the stored `shared_power` is the one
# scalar both adjacent cells must use.

if !@isdefined(MHDFluxResult)
    include(joinpath(@__DIR__, "..", "..", "..", "numerics", "fluxes", "mhd_flux_contract.jl"))
end

struct CTSharedFaceEnergyFlux{T}
    face_id::Int
    owner::Int
    area::T
    owner_orientation::Int8
    ct_power::T
    riemann_energy_density::T
    riemann_power::T
    correction::T
    shared_power::T

    function CTSharedFaceEnergyFlux(
        face_id::Integer, owner::Integer, area::T,
        owner_orientation::Integer, ct_power::T,
        riemann_energy_density::T,
        riemann_power::T, correction::T, shared_power::T,
    ) where {T<:AbstractFloat}
        isfinite(area) && area > zero(T) || throw(ArgumentError(
            "shared energy-face area must be finite and positive",
        ))
        owner_orientation in (-1, 1) || throw(ArgumentError(
            "shared energy-face orientation must be -1 or +1",
        ))
        all(isfinite, (ct_power, riemann_energy_density, riemann_power,
                       correction, shared_power)) || throw(ArgumentError(
            "shared energy-face powers must be finite",
        ))
        new{T}(Int(face_id), Int(owner), area, Int8(owner_orientation),
               ct_power, riemann_energy_density, riemann_power,
               correction, shared_power)
    end
end

@inline _ct_shared_face_em_energy(result::MHDFluxResult) =
    result.em.energy_central + result.em.energy_diss

@inline _ct_shared_face_em_energy(applied::MHDAppliedFaceFlux) =
    _ct_shared_face_em_energy(applied.inviscid)

function _ct_shared_face_em_energy(input)
    throw(ArgumentError(
        "shared energy-face ledger requires MHDFluxResult or " *
        "MHDAppliedFaceFlux; no fallback to total[5] is allowed",
    ))
end

"""Build the owner-side integrated shared energy flux.

`ct_power` is the already oriented, integrated CT/Hodge face power.  The
Riemann contribution is obtained from the actual applied electromagnetic U5
flux and multiplied by the physical face area.  The returned correction is
`shared_power - riemann_power`, so applying it once replaces only the
electromagnetic energy component while preserving the hydro flux.
"""
function ct_shared_face_energy_flux(
    face_id::Integer, owner::Integer, ct_power::Real,
    applied, area::Real; owner_orientation::Integer=1,
)
    T = typeof(_ct_shared_face_em_energy(applied))
    A = T(area)
    orient = T(owner_orientation)
    ct = T(ct_power)
    em_density = T(_ct_shared_face_em_energy(applied))
    isfinite(ct) || throw(ArgumentError("CT shared face power must be finite"))
    riemann = orient*A*em_density
    correction = ct - riemann
    return CTSharedFaceEnergyFlux(
        face_id, owner, A, owner_orientation, ct, em_density,
        riemann, correction, ct,
    )
end

"""Read the same physical face from the opposite cell.

Only the orientation changes; the canonical shared scalar is not recomputed
from the neighboring cell.
"""
function ct_shared_face_energy_flux_opposite(face::CTSharedFaceEnergyFlux{T}) where {T}
    return CTSharedFaceEnergyFlux(
        face.face_id, face.owner, face.area, -Int(face.owner_orientation),
        -face.ct_power, face.riemann_energy_density, -face.riemann_power,
        -face.correction, -face.shared_power,
    )
end

"""Return the corrected U5 electromagnetic flux density for one side."""
@inline function ct_shared_face_corrected_energy_density(
    face::CTSharedFaceEnergyFlux{T}, side_orientation::Integer=face.owner_orientation,
) where {T}
    side_orientation in (-1, 1) || throw(ArgumentError(
        "shared energy-face side orientation must be -1 or +1",
    ))
    return T(side_orientation)*face.shared_power/face.area
end
