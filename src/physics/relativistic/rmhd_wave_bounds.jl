@inline function _signal_speed_bounds_raw(model::GammaLawRMHD{T}, primitive::SVector{8,T},
    normal::SVector{3,T}, electromagnetic, fluid_enthalpy::T) where {T}
    magnetic_squared = electromagnetic.comoving_squared
    scale = max(fluid_enthalpy, magnetic_squared)
    hf_scaled = fluid_enthalpy / scale
    b2_scaled = magnetic_squared / scale
    alfven_denom = hf_scaled + b2_scaled
    alfven_squared = b2_scaled / alfven_denom
    one_minus_alfven_squared = hf_scaled / alfven_denom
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
    one_minus_fast_squared = one_minus_acoustic_squared * one_minus_alfven_squared
    fast_squared = clamp(
        acoustic_squared + one_minus_acoustic_squared * alfven_squared,
        zero(T),
        one(T),
    )
    velocity = SVector{3,T}(primitive[2],primitive[3],primitive[4])
    speed_squared = sum(abs2,velocity)
    one_minus_v2 = max(zero(T),one(T)-speed_squared)
    normal_velocity = dot(velocity,normal)
    v_perp = velocity-normal_velocity*normal
    vt2 = sum(abs2,v_perp)
    denominator = one_minus_v2+speed_squared*one_minus_fast_squared
    denominator <= zero(T) && return (-one(T),one(T))
    center = normal_velocity*one_minus_fast_squared
    radicand = one_minus_v2*(one_minus_v2+vt2*one_minus_fast_squared)
    radius = sqrt(fast_squared*max(zero(T),radicand))
    padding = T(32)*eps(T)
    return (max(-one(T),(center-radius)/denominator-padding),
        min(one(T),(center+radius)/denominator+padding))
end

@inline function signal_speed_bounds(model::GammaLawRMHD{T}, primitive::SVector{8,T},
    normal::SVector{3,T}) where {T}
    _check_unit_normal(normal)
    electromagnetic = electromagnetic_state(model,primitive)
    fluid_enthalpy = enthalpy_density(model.eos,primitive[1],primitive[5])
    isfinite(fluid_enthalpy) || throw(DomainError(primitive,"RMHD enthalpy overflow"))
    return _signal_speed_bounds_raw(model,primitive,normal,electromagnetic,fluid_enthalpy)
end

@inline function _signal_speed_bounds_nothrow(model::GammaLawRMHD{T}, primitive::SVector{8,T},
    normal::SVector{3,T}) where {T}
    all(isfinite, normal) && abs(sum(abs2, normal) - one(T)) <= T(32)*eps(T) &&
        primitive_is_admissible(model,primitive) || return (T(NaN), T(NaN))
    lorentz = _srhd_lorentz(_hydro_model(model), _hydro_part(primitive))
    electromagnetic = _rmhd_electromagnetic(primitive, lorentz)
    fluid_enthalpy = enthalpy_density(model.eos, primitive[1], primitive[5])
    _rmhd_electromagnetic_isfinite(electromagnetic) && isfinite(fluid_enthalpy) ||
        return (T(NaN), T(NaN))
    return _signal_speed_bounds_raw(model, primitive, normal, electromagnetic, fluid_enthalpy)
end
