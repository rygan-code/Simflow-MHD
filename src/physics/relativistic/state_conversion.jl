@inline function primitive_is_admissible(model::GammaLawSRHD{T}, state::SVector{5,T}) where {T}
    return all(isfinite, state) && state[1] > zero(T) && state[5] > zero(T) &&
        spatial_norm_squared(model.spacetime, _velocity(state)) < one(T)
end

@inline function lorentz_factor(model::GammaLawSRHD{T}, state::SVector{5,T}) where {T}
    primitive_is_admissible(model, state) || throw(DomainError(state, "invalid SRHD primitive state"))
    return _srhd_lorentz(model,state)
end

@inline _srhd_lorentz(model::GammaLawSRHD{T},state::SVector{5,T}) where {T} =
    inv(sqrt(one(T)-spatial_norm_squared(model.spacetime,_velocity(state))))

@inline function _srhd_conservative(model::GammaLawSRHD{T},state::SVector{5,T},lorentz::T) where {T}
    density, pressure = state[1], state[5]
    velocity = _velocity(state)
    speed_squared = spatial_norm_squared(model.spacetime, velocity)
    mass = density * lorentz
    inertia = enthalpy_density(model.eos, density, pressure) * lorentz^2
    momentum = inertia * velocity
    lorentz_minus_one = lorentz^2 * speed_squared / (lorentz + one(T))
    thermal_factor = model.eos.gamma / (model.eos.gamma - one(T))
    energy = mass * lorentz_minus_one + pressure * (thermal_factor * lorentz^2 - one(T))
    return SVector{5,T}(mass, momentum[1], momentum[2], momentum[3], energy)
end

@inline function primitive_to_conservative(model::GammaLawSRHD{T}, state::SVector{5,T}) where {T}
    result = _srhd_conservative(model,state,lorentz_factor(model,state))
    all(isfinite, result) || throw(DomainError(state, "SRHD conservative state overflow"))
    return result
end

@inline function conservative_is_admissible(::GammaLawSRHD{T}, state::SVector{5,T}) where {T}
    all(isfinite, state) && state[1] > zero(T) && state[5] > zero(T) || return false
    scaled = state / maximum(abs, state)
    momentum = hypot(scaled[2], scaled[3], scaled[4])
    minimum_energy = momentum * (momentum / (hypot(scaled[1], momentum) + scaled[1]))
    return scaled[5] > minimum_energy
end
