@inline function _check_unit_normal(normal::SVector{3,T}) where {T<:AbstractFloat}
    all(isfinite, normal) && abs(sum(abs2, normal) - one(T)) <= T(32)*eps(T) ||
        throw(ArgumentError("flux normal must be a unit Cartesian normal; apply face area separately"))
    return nothing
end

@inline function physical_flux(model::GammaLawSRHD{T}, primitive::SVector{5,T},
    normal::SVector{3,T}) where {T}
    _check_unit_normal(normal)
    conservative = primitive_to_conservative(model, primitive)
    normal_velocity = dot(_velocity(primitive), normal)
    mass_flux = conservative[1] * normal_velocity
    momentum = _velocity(conservative)
    momentum_flux = momentum * normal_velocity + primitive[5] * normal
    energy_flux = (conservative[5] + primitive[5]) * normal_velocity
    return SVector{5,T}(mass_flux, momentum_flux[1], momentum_flux[2], momentum_flux[3], energy_flux)
end

@inline function characteristic_speeds(model::GammaLawSRHD{T}, primitive::SVector{5,T},
    normal::SVector{3,T}) where {T}
    _check_unit_normal(normal)
    primitive_is_admissible(model, primitive) || throw(DomainError(primitive, "invalid SRHD primitive state"))
    velocity = _velocity(primitive)
    speed_squared = spatial_norm_squared(model.spacetime, velocity)
    one_minus_v2 = max(zero(T), one(T) - speed_squared)
    normal_velocity = dot(velocity, normal)
    v_perp = velocity - normal_velocity * normal
    vt2 = sum(abs2, v_perp)
    eos_scale = max(primitive[1], primitive[5])
    rho_scaled = primitive[1] / eos_scale
    p_scaled = primitive[5] / eos_scale
    gamma = model.eos.gamma
    enthalpy_scaled = enthalpy_density(model.eos, rho_scaled, p_scaled)
    acoustic_squared = clamp(gamma * p_scaled / enthalpy_scaled, zero(T), one(T))
    one_minus_acoustic_squared = clamp(
        (rho_scaled + gamma * (T(2) - gamma) / (gamma - one(T)) * p_scaled) / enthalpy_scaled,
        zero(T),
        one(T),
    )
    denominator = one_minus_v2 + speed_squared * one_minus_acoustic_squared
    denominator <= zero(T) && return (-one(T), normal_velocity, one(T))
    center = normal_velocity * one_minus_acoustic_squared
    radicand = one_minus_v2 * (one_minus_v2 + vt2 * one_minus_acoustic_squared)
    radius = sqrt(acoustic_squared * max(zero(T), radicand))
    return (
        max(-one(T), (center - radius) / denominator),
        normal_velocity,
        min(one(T), (center + radius) / denominator),
    )
end
