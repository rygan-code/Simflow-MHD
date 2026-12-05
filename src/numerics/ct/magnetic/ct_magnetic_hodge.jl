# CPU reference for the canonical face-flux -> cell-B representation and its
# induced magnetic-energy quadratic form.  Production kernels are introduced
# only after the reference identities and high-order extension are proven.

using LinearAlgebra

abstract type CTMagneticFluxRepresentation end
struct CTTotalFaceFlux <: CTMagneticFluxRepresentation end
struct CTPerturbationFaceFlux <: CTMagneticFluxRepresentation end

struct CTMagneticCellOperator{
    T,RM<:AbstractMatrix{T},HM<:AbstractMatrix{T},
    R<:CTMagneticFluxRepresentation,
}
    recovery::RM
    hodge::HM
    volume::T
    inv_mu0::T
    representation::R
end

struct CTMagneticQuadratureOperator{
    T,RM<:AbstractMatrix{T},HM<:AbstractMatrix{T},
    R<:CTMagneticFluxRepresentation,
}
    recoveries::Vector{RM}
    weights::Vector{T}
    hodge::HM
    inv_mu0::T
    representation::R
end

function ct_build_magnetic_cell_operator(
    area_vectors::AbstractMatrix{T}, volume::T, inv_mu0::T;
    relative_tolerance::T=T(64)*eps(T),
    representation::R=CTTotalFaceFlux(),
) where {T<:AbstractFloat,R<:CTMagneticFluxRepresentation}
    size(area_vectors) == (6, 3) || throw(DimensionMismatch(
        "six oriented face-area vectors must have shape (6,3)",
    ))
    isfinite(volume) && volume > zero(T) || throw(ArgumentError(
        "cell volume must be finite and positive",
    ))
    isfinite(inv_mu0) && inv_mu0 > zero(T) || throw(ArgumentError(
        "inverse permeability must be finite and positive",
    ))

    gram = transpose(area_vectors) * area_vectors
    singular_values = svdvals(gram)
    scale = maximum(singular_values)
    minimum(singular_values) > relative_tolerance*scale ||
        throw(ArgumentError("face-area vectors do not span three dimensions"))

    recovery = gram \ transpose(area_vectors)
    hodge = (volume*inv_mu0) * transpose(recovery) * recovery
    return CTMagneticCellOperator{T,typeof(recovery),typeof(hodge),R}(
        recovery, hodge, volume, inv_mu0, representation,
    )
end

function _ct_authoritative_total_face_flux(
    ::CTTotalFaceFlux, evolved_flux, background_flux,
)
    background_flux === nothing || throw(ArgumentError(
        "total-face-flux representation must not receive background flux",
    ))
    return evolved_flux
end

function _ct_authoritative_total_face_flux(
    ::CTPerturbationFaceFlux, evolved_flux, background_flux,
)
    background_flux === nothing && throw(ArgumentError(
        "perturbation-face-flux representation requires background flux",
    ))
    length(evolved_flux) == length(background_flux) || throw(DimensionMismatch(
        "perturbation and background face-flux vectors must have equal length",
    ))
    return evolved_flux + background_flux
end

function ct_recover_cell_b(
    operator::CTMagneticCellOperator, face_flux;
    background_flux=nothing,
)
    length(face_flux) == 6 || throw(DimensionMismatch(
        "cell face-flux vector must contain six oriented values",
    ))
    total_flux = _ct_authoritative_total_face_flux(
        operator.representation, face_flux, background_flux,
    )
    return operator.recovery * total_flux
end

function ct_magnetic_representation_residual(
    operator::CTMagneticCellOperator, area_vectors, face_flux;
    background_flux=nothing,
)
    total_flux = _ct_authoritative_total_face_flux(
        operator.representation, face_flux, background_flux,
    )
    return area_vectors * ct_recover_cell_b(
        operator, face_flux; background_flux,
    ) - total_flux
end

function ct_integrated_magnetic_energy(
    operator::CTMagneticCellOperator, face_flux;
    background_flux=nothing,
)
    length(face_flux) == 6 || throw(DimensionMismatch(
        "cell face-flux vector must contain six oriented values",
    ))
    total_flux = _ct_authoritative_total_face_flux(
        operator.representation, face_flux, background_flux,
    )
    return dot(total_flux, operator.hodge*total_flux) / 2
end

function ct_integrated_magnetic_energy_from_b(
    operator::CTMagneticCellOperator, magnetic,
)
    length(magnetic) == 3 || throw(DimensionMismatch(
        "cell magnetic field must contain three components",
    ))
    return operator.volume*operator.inv_mu0*dot(magnetic, magnetic) / 2
end

function ct_magnetic_energy_increment(
    operator::CTMagneticCellOperator, before, after;
    background_flux=nothing,
)
    length(before) == 6 && length(after) == 6 || throw(DimensionMismatch(
        "before/after face-flux vectors must contain six values",
    ))
    total_before = _ct_authoritative_total_face_flux(
        operator.representation, before, background_flux,
    )
    total_after = _ct_authoritative_total_face_flux(
        operator.representation, after, background_flux,
    )
    midpoint = (total_before + total_after) / 2
    return dot(midpoint, operator.hodge*(total_after-total_before))
end

ct_magnetic_hodge_symmetry_error(operator::CTMagneticCellOperator) =
    opnorm(operator.hodge - transpose(operator.hodge), Inf)

ct_magnetic_hodge_eigenvalues(operator::CTMagneticCellOperator) =
    eigvals(Symmetric(operator.hodge))

function ct_build_magnetic_quadrature_operator(
    recoveries::AbstractVector{RM}, weights::AbstractVector{T}, inv_mu0::T,
    representation::R=CTTotalFaceFlux(),
) where {
    T<:AbstractFloat,RM<:AbstractMatrix{T},R<:CTMagneticFluxRepresentation,
}
    isempty(recoveries) && throw(ArgumentError(
        "at least one magnetic quadrature recovery is required",
    ))
    length(recoveries) == length(weights) || throw(DimensionMismatch(
        "magnetic recoveries and quadrature weights must have equal length",
    ))
    ndof = size(first(recoveries), 2)
    ndof > 0 || throw(ArgumentError("magnetic stencil must contain face dofs"))
    for recovery in recoveries
        size(recovery) == (3, ndof) || throw(DimensionMismatch(
            "every quadrature recovery must have shape (3,ndof)",
        ))
        all(isfinite, recovery) || throw(ArgumentError(
            "magnetic quadrature recovery contains non-finite entries",
        ))
    end
    all(weight -> isfinite(weight) && weight > zero(T), weights) ||
        throw(ArgumentError("magnetic quadrature weights must be positive"))
    isfinite(inv_mu0) && inv_mu0 > zero(T) || throw(ArgumentError(
        "inverse permeability must be finite and positive",
    ))

    hodge = zeros(T, ndof, ndof)
    for (recovery, weight) in zip(recoveries, weights)
        hodge .+= (inv_mu0*weight) .* (transpose(recovery)*recovery)
    end
    return CTMagneticQuadratureOperator{T,RM,typeof(hodge),R}(
        collect(recoveries), collect(weights), hodge, inv_mu0, representation,
    )
end

function ct_recover_magnetic_quadrature(
    operator::CTMagneticQuadratureOperator, face_flux;
    background_flux=nothing,
)
    length(face_flux) == size(operator.hodge, 1) || throw(DimensionMismatch(
        "face-flux stencil size does not match the quadrature operator",
    ))
    total_flux = _ct_authoritative_total_face_flux(
        operator.representation, face_flux, background_flux,
    )
    return [recovery*total_flux for recovery in operator.recoveries]
end

function ct_integrated_magnetic_energy(
    operator::CTMagneticQuadratureOperator, face_flux;
    background_flux=nothing,
)
    length(face_flux) == size(operator.hodge, 1) || throw(DimensionMismatch(
        "face-flux stencil size does not match the quadrature operator",
    ))
    total_flux = _ct_authoritative_total_face_flux(
        operator.representation, face_flux, background_flux,
    )
    return dot(total_flux, operator.hodge*total_flux) / 2
end

function ct_magnetic_energy_increment(
    operator::CTMagneticQuadratureOperator, before, after;
    background_flux=nothing,
)
    length(before) == size(operator.hodge, 1) &&
        length(after) == size(operator.hodge, 1) || throw(DimensionMismatch(
            "before/after stencil sizes must match the quadrature operator",
        ))
    total_before = _ct_authoritative_total_face_flux(
        operator.representation, before, background_flux,
    )
    total_after = _ct_authoritative_total_face_flux(
        operator.representation, after, background_flux,
    )
    return dot(
        (total_before+total_after)/2,
        operator.hodge*(total_after-total_before),
    )
end

function ct_magnetic_energy_gradient(
    operator::CTMagneticQuadratureOperator, face_flux;
    background_flux=nothing,
)
    length(face_flux) == size(operator.hodge, 1) || throw(DimensionMismatch(
        "face-flux stencil size does not match the quadrature operator",
    ))
    total_flux = _ct_authoritative_total_face_flux(
        operator.representation, face_flux, background_flux,
    )
    return operator.hodge*total_flux
end

function ct_constant_reproduction_error(
    operator::CTMagneticQuadratureOperator,
    constant_field_to_flux::AbstractMatrix,
)
    size(constant_field_to_flux) == (size(operator.hodge, 1), 3) ||
        throw(DimensionMismatch(
            "constant-field map must have shape (ndof,3)",
        ))
    identity3 = Matrix{eltype(operator.hodge)}(I, 3, 3)
    return maximum(
        opnorm(recovery*constant_field_to_flux - identity3, Inf)
        for recovery in operator.recoveries
    )
end
