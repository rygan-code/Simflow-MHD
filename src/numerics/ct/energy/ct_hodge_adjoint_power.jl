using LinearAlgebra
if !@isdefined(CTMagneticFluxRepresentation)
    include(joinpath(@__DIR__, "..", "magnetic", "ct_magnetic_hodge.jl"))
end

struct CTHodgeAdjointPowerOperator{
    T,CM<:AbstractMatrix{T},HM<:AbstractMatrix{T},
    R<:CTMagneticFluxRepresentation,
}
    curl::CM
    hodge::HM
    representation::R
end

function ct_build_hodge_adjoint_power_operator(
    curl::AbstractMatrix{T}, hodge::AbstractMatrix{T};
    representation::R=CTTotalFaceFlux(),
) where {T<:AbstractFloat,R<:CTMagneticFluxRepresentation}
    size(hodge, 1) == size(hodge, 2) || throw(DimensionMismatch(
        "magnetic Hodge must be square",
    ))
    size(curl, 1) == size(hodge, 1) || throw(DimensionMismatch(
        "CT curl rows must match magnetic face-flux dofs",
    ))
    symmetry_scale = max(opnorm(hodge, Inf), one(T))
    opnorm(hodge-transpose(hodge), Inf) <= T(256)*eps(T)*symmetry_scale ||
        throw(ArgumentError("magnetic Hodge must be symmetric"))
    return CTHodgeAdjointPowerOperator{
        T,typeof(curl),typeof(hodge),R,
    }(
        curl, hodge, representation,
    )
end

function ct_faraday_candidate(
    operator::CTHodgeAdjointPowerOperator,
    face_flux_before, edge_emf, dt,
)
    length(face_flux_before) == size(operator.curl, 1) ||
        throw(DimensionMismatch("face-flux size does not match CT curl"))
    length(edge_emf) == size(operator.curl, 2) ||
        throw(DimensionMismatch("edge-EMF size does not match CT curl"))
    return face_flux_before - dt*(operator.curl*edge_emf)
end

function ct_hodge_magnetic_energy(hodge, face_flux)
    return dot(face_flux, hodge*face_flux)/2
end

function ct_hodge_adjoint_power_budget(
    operator::CTHodgeAdjointPowerOperator,
    face_flux_before, face_flux_after, edge_emf, dt;
    background_flux=nothing,
)
    total_before = _ct_authoritative_total_face_flux(
        operator.representation, face_flux_before, background_flux,
    )
    total_after = _ct_authoritative_total_face_flux(
        operator.representation, face_flux_after, background_flux,
    )
    midpoint = (total_before + total_after)/2
    delta_face_flux = face_flux_after - face_flux_before
    energy_increment = dot(midpoint, operator.hodge*delta_face_flux)
    edge_effort = transpose(operator.curl)*(operator.hodge*midpoint)
    adjoint_increment = -dt*dot(edge_emf, edge_effort)
    faraday_residual = delta_face_flux + dt*(operator.curl*edge_emf)
    return (
        energy_increment=energy_increment,
        adjoint_increment=adjoint_increment,
        compatibility_residual=energy_increment-adjoint_increment,
        faraday_residual=faraday_residual,
        edge_effort=edge_effort,
    )
end

function ct_kinetic_energy(state)
    length(state) == 4 || throw(DimensionMismatch(
        "kinetic state must be [rho,mx,my,mz]",
    ))
    rho = state[1]
    isfinite(rho) && rho > zero(rho) || throw(ArgumentError(
        "density must be finite and positive",
    ))
    return dot(view(state, 2:4), view(state, 2:4))/(2rho)
end

function ct_kinetic_discrete_gradient(before, after)
    length(before) == 4 && length(after) == 4 || throw(DimensionMismatch(
        "kinetic states must be [rho,mx,my,mz]",
    ))
    midpoint = (before + after)/2
    rho_mid = midpoint[1]
    isfinite(rho_mid) && rho_mid > zero(rho_mid) || throw(ArgumentError(
        "midpoint density must be finite and positive",
    ))
    momentum_mid = view(midpoint, 2:4)
    gradient = similar(midpoint)
    gradient[1] = -dot(momentum_mid, momentum_mid)/(2rho_mid^2)
    gradient[2:4] .= momentum_mid/rho_mid

    delta = after-before
    norm2 = dot(delta, delta)
    norm2 == zero(norm2) && return gradient
    exact_increment = ct_kinetic_energy(after) - ct_kinetic_energy(before)
    correction = (exact_increment-dot(gradient, delta))/norm2
    return gradient + correction*delta
end

function ct_maxwell_kinetic_work(before, after, electromagnetic_increment)
    length(electromagnetic_increment) == 4 || throw(DimensionMismatch(
        "electromagnetic conservative increment must have four components",
    ))
    gradient = ct_kinetic_discrete_gradient(before, after)
    return dot(gradient, electromagnetic_increment)
end
