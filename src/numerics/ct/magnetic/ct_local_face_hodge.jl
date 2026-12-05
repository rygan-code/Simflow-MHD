# Local six-face LSQ Hodge geometry shared by production and audits.
# O(1) six-face geometry adapter shared by compatible face power and audits. It
# stores only the inverse 3x3 Gram matrix, never a dense 6x6 Hodge matrix:
#   R = (AᵀA)⁻¹Aᵀ,   M = 1/2 V/mu0 |R Phi|².
# The six oriented face-area vectors are the same representation consumed by
# the production LSQ2 recovery. Construction and evaluation do not mutate state.
struct CTLocalFaceHodgeEnergy{T}
    area_vectors::NTuple{6,NTuple{3,T}}
    inv_gram::NTuple{9,T}
    area_scale::T
    volume::T
    inv_mu0::T
    representation::Symbol
end

@inline function _ct_me_det3(g11,g12,g13,g22,g23,g33)
    return g11*(g22*g33-g23*g23) -
           g12*(g12*g33-g23*g13) +
           g13*(g12*g23-g22*g13)
end

function CTLocalFaceHodgeEnergy(
    area_vectors::AbstractMatrix{T}, volume::T, inv_mu0::T;
    representation::Symbol=:total,
) where {T<:AbstractFloat}
    size(area_vectors) == (6,3) || throw(DimensionMismatch(
        "six oriented face-area vectors must have shape (6,3)",
    ))
    all(x -> isfinite(x), area_vectors) ||
        throw(ArgumentError("face-area vectors must be finite"))
    isfinite(volume) && volume > zero(T) ||
        throw(ArgumentError("cell volume must be finite and positive"))
    isfinite(inv_mu0) && inv_mu0 > zero(T) ||
        throw(ArgumentError("inverse permeability must be finite and positive"))
    representation in (:total, :perturbation) || throw(ArgumentError(
        "representation must be :total or :perturbation",
    ))
    area_scale = maximum(abs, area_vectors)
    isfinite(area_scale) && area_scale > zero(T) || throw(ArgumentError(
        "face-area vectors do not span three dimensions",
    ))
    normalized_area_vectors = area_vectors ./ area_scale
    g11 = sum(normalized_area_vectors[q,1]^2 for q in 1:6)
    g12 = sum(normalized_area_vectors[q,1]*normalized_area_vectors[q,2] for q in 1:6)
    g13 = sum(normalized_area_vectors[q,1]*normalized_area_vectors[q,3] for q in 1:6)
    g22 = sum(normalized_area_vectors[q,2]^2 for q in 1:6)
    g23 = sum(normalized_area_vectors[q,2]*normalized_area_vectors[q,3] for q in 1:6)
    g33 = sum(normalized_area_vectors[q,3]^2 for q in 1:6)
    det = _ct_me_det3(g11,g12,g13,g22,g23,g33)
    # Use the geometry's own Gram scale.  Adding `one(T)` would make the
    # rank test depend on the unit system and incorrectly reject perfectly
    # valid SI cells whose areas/volumes are much smaller than one.
    scale = max(abs(g11), abs(g22), abs(g33))
    isfinite(det) && abs(det) > T(64)*eps(T)*scale^3 ||
        throw(ArgumentError("face-area vectors do not span three dimensions"))
    invg = (
        (g22*g33-g23*g23)/det, (g13*g23-g12*g33)/det,
        (g12*g23-g13*g22)/det, (g13*g23-g12*g33)/det,
        (g11*g33-g13*g13)/det, (g12*g13-g11*g23)/det,
        (g12*g23-g13*g22)/det, (g12*g13-g11*g23)/det,
        (g11*g22-g12*g12)/det,
    )
    faces = ntuple(q -> (
        normalized_area_vectors[q,1],
        normalized_area_vectors[q,2],
        normalized_area_vectors[q,3],
    ), 6)
    return CTLocalFaceHodgeEnergy{T}(
        faces, invg, area_scale, volume, inv_mu0, representation,
    )
end

@inline function _ct_local_face_total(
    op::CTLocalFaceHodgeEnergy, evolved, background,
)
    length(evolved) == 6 || throw(DimensionMismatch("six face fluxes required"))
    if op.representation === :total
        background === nothing || throw(ArgumentError(
            ":total representation must not receive background flux",
        ))
        return evolved
    end
    background === nothing && throw(ArgumentError(
        ":perturbation representation requires background flux",
    ))
    length(background) == 6 || throw(DimensionMismatch("six background fluxes required"))
    return ntuple(q -> evolved[q] + background[q], 6)
end

@inline function ct_local_face_recover(
    op::CTLocalFaceHodgeEnergy, evolved; background=nothing,
)
    phi = _ct_local_face_total(op, evolved, background)
    return _ct_local_face_recover_total(op, phi)
end

@inline function _ct_local_face_recover_total(
    op::CTLocalFaceHodgeEnergy, phi,
)
    r = ntuple(d -> sum(op.area_vectors[q][d] * phi[q] for q in 1:6), 3)
    return ntuple(
        d -> sum(op.inv_gram[3*(d-1)+s] * r[s] for s in 1:3) / op.area_scale,
        3,
    )
end

@inline function ct_local_face_energy(
    op::CTLocalFaceHodgeEnergy, evolved; background=nothing,
)
    b = ct_local_face_recover(op, evolved; background)
    return op.volume * op.inv_mu0 * sum(abs2, b) / 2
end

@inline function ct_local_face_energy_increment(
    op::CTLocalFaceHodgeEnergy, before, after; background=nothing,
)
    b0 = ct_local_face_recover(op, before; background)
    b1 = ct_local_face_recover(op, after; background)
    bm = ntuple(d -> (b0[d] + b1[d]) / 2, 3)
    return op.volume * op.inv_mu0 * sum(bm[d] * (b1[d]-b0[d]) for d in 1:3)
end

"""Exact instantaneous magnetic-energy rate for the local LSQ2 Hodge.

`face_flux_rate` is the time derivative of the evolved face flux. A frozen
background contributes to the magnetic state but never to its derivative.
"""
@inline function ct_local_face_energy_rate(
    op::CTLocalFaceHodgeEnergy, evolved, face_flux_rate;
    background=nothing,
)
    length(face_flux_rate) == 6 || throw(DimensionMismatch(
        "six face-flux rates required",
    ))
    total = _ct_local_face_total(op, evolved, background)
    b = _ct_local_face_recover_total(op, total)
    dbdt = _ct_local_face_recover_total(op, face_flux_rate)
    return op.volume * op.inv_mu0 *
        sum(b[d] * dbdt[d] for d in 1:3)
end

