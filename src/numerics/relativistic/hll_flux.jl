@inline function hll_flux(model::GammaLawSRHD{T}, left::SVector{5,T},
    right::SVector{5,T}, normal::SVector{3,T}) where {T}
    left_speeds = characteristic_speeds(model, left, normal)
    right_speeds = characteristic_speeds(model, right, normal)
    lower_speed = min(zero(T), left_speeds[1], right_speeds[1])
    upper_speed = max(zero(T), left_speeds[3], right_speeds[3])
    left_flux = physical_flux(model, left, normal)
    right_flux = physical_flux(model, right, normal)
    lower_speed >= zero(T) && return left_flux
    upper_speed <= zero(T) && return right_flux
    jump = primitive_to_conservative(model, right) - primitive_to_conservative(model, left)
    return (upper_speed * left_flux - lower_speed * right_flux +
        lower_speed * upper_speed * jump) / (upper_speed - lower_speed)
end
