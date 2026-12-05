@inline function _rmhd_recovery_data(conservative::SVector{8,T}) where {T}
    scale = maximum(abs,_hydro_part(conservative))
    scaled = _hydro_part(conservative)/scale
    magnetic = _magnetic_part(conservative)/sqrt(max(zero(T),scale))
    magnetic_squared = sum(abs2,magnetic)
    momentum = SVector{3,T}(scaled[2],scaled[3],scaled[4])
    if iszero(magnetic_squared)
        parallel = zero(momentum)
    else
        direction = magnetic/sqrt(max(zero(T),magnetic_squared))
        parallel = dot(momentum,direction)*direction
    end
    perpendicular = momentum-parallel
    parallel_sq = sum(abs2,parallel)
    perp_sq = sum(abs2,perpendicular)
    available_energy = scaled[5]-magnetic_squared/T(2)
    return (; scale, mass=scaled[1], energy=scaled[5], magnetic, magnetic_squared,
        parallel, perpendicular, parallel_sq, perp_sq, available_energy)
end

@inline function _rmhd_trial_scalar_5(eos_factor::T, mass::T, available_energy::T, b2::T,
    par_sq::T, perp_sq::T, excess::T) where {T}
    inertia = mass+excess
    inv_i = one(T)/inertia
    inv_ib = one(T)/(inertia+b2)
    v2_perp = perp_sq*(inv_ib*inv_ib)
    speed_squared = par_sq*(inv_i*inv_i)+v2_perp
    isfinite(speed_squared) && speed_squared < one(T) || return false, T(NaN), T(NaN), T(NaN)
    inverse_lorentz = sqrt(max(zero(T),one(T)-speed_squared))
    kinetic_excess = mass*speed_squared/(inverse_lorentz*(one(T)+inverse_lorentz))
    pressure = eos_factor*(excess-kinetic_excess)*inverse_lorentz^2
    electric_energy = T(0.5)*v2_perp*b2
    residual = (excess-pressure)-(available_energy-electric_energy)
    return true, pressure, inverse_lorentz, residual
end

@inline function _rmhd_trial_scalar(model::GammaLawRMHD{T}, data, excess::T) where {T}
    eos_factor = (model.eos.gamma-one(T))/model.eos.gamma
    return _rmhd_trial_scalar_5(eos_factor,data.mass,data.available_energy,data.magnetic_squared,
        data.parallel_sq,data.perp_sq,excess)
end

@inline function _rmhd_trial(model::GammaLawRMHD{T}, data, excess::T) where {T}
    inertia = data.mass+excess
    parallel_velocity = data.parallel/inertia
    perpendicular_velocity = data.perpendicular/(inertia+data.magnetic_squared)
    velocity = parallel_velocity+perpendicular_velocity
    speed_squared = sum(abs2,velocity)
    isfinite(speed_squared) && speed_squared < one(T) || return nothing
    inverse_lorentz = sqrt(max(zero(T),one(T)-speed_squared))
    kinetic_excess = data.mass*speed_squared/(inverse_lorentz*(one(T)+inverse_lorentz))
    eos_factor = (model.eos.gamma-one(T))/model.eos.gamma
    pressure = eos_factor*(excess-kinetic_excess)*inverse_lorentz^2
    electric = -cross(velocity,data.magnetic)
    electric_energy = sum(abs2,electric)/T(2)
    residual = (excess-pressure)-(data.available_energy-electric_energy)
    return (; velocity, inverse_lorentz, pressure, residual, electric, electric_energy, kinetic_excess)
end

@inline function _rmhd_pressure_roundoff(model::GammaLawRMHD{T}, data, excess::T, trial) where {T}
    inertia = data.mass+excess
    derivative_velocity = -data.parallel/inertia^2-
        data.perpendicular/(inertia+data.magnetic_squared)^2
    velocity_product = dot(trial.velocity,derivative_velocity)
    eos_factor = (model.eos.gamma-one(T))/model.eos.gamma
    derivative_pressure = eos_factor*(trial.inverse_lorentz^2-
        (T(2)*inertia-data.mass/trial.inverse_lorentz)*velocity_product)
    derivative_electric = -cross(derivative_velocity,data.magnetic)
    derivative_residual = one(T)-derivative_pressure+dot(trial.electric,derivative_electric)
    derivative_residual > zero(T) || return T(Inf)
    energy_magnitude = abs(data.energy)+data.magnetic_squared/T(2)+
        trial.electric_energy+abs(excess)+abs(trial.pressure)
    thermal_magnitude = eos_factor*(abs(excess)+trial.kinetic_excess)*trial.inverse_lorentz^2
    return T(32)*eps(T)*(energy_magnitude*abs(derivative_pressure/derivative_residual)+thermal_magnitude)
end
