@inline function _rmhd_hll_face(model::GammaLawRMHD{T}, left::SVector{8,T},
    right::SVector{8,T}, normal::SVector{3,T}) where {T}
    left_speeds = signal_speed_bounds(model,left,normal)
    right_speeds = signal_speed_bounds(model,right,normal)
    magnetic_left,magnetic_right = _magnetic_part(left),_magnetic_part(right)
    magnetic_scale = max(norm(magnetic_left),norm(magnetic_right))
    abs(dot(magnetic_left-magnetic_right,normal)) <= T(64)*eps(T)*magnetic_scale ||
        throw(ArgumentError("RMHD Riemann states must share the face-normal magnetic field"))
    lower_speed = min(zero(T),left_speeds[1],right_speeds[1])
    upper_speed = max(zero(T),left_speeds[2],right_speeds[2])
    left_flux,right_flux = physical_flux(model,left,normal),physical_flux(model,right,normal)
    lower_speed >= zero(T) && return (; flux=left_flux,lower_speed,upper_speed)
    upper_speed <= zero(T) && return (; flux=right_flux,lower_speed,upper_speed)
    jump = primitive_to_conservative(model,right)-primitive_to_conservative(model,left)
    flux = (upper_speed*left_flux-lower_speed*right_flux+lower_speed*upper_speed*jump)/
        (upper_speed-lower_speed)
    return (; flux,lower_speed,upper_speed)
end

@inline function _rmhd_hll_face_nothrow(model::GammaLawRMHD{T}, left::SVector{8,T},
    right::SVector{8,T}, normal::SVector{3,T}) where {T}
    nan_flux = _rmhd_nan_svector(SVector{8,T})
    left_speeds = _signal_speed_bounds_nothrow(model, left, normal)
    right_speeds = _signal_speed_bounds_nothrow(model, right, normal)
    isfinite(left_speeds[1]) && isfinite(left_speeds[2]) &&
        isfinite(right_speeds[1]) && isfinite(right_speeds[2]) ||
        return (; flux=nan_flux, lower_speed=T(NaN), upper_speed=T(NaN))
    magnetic_left, magnetic_right = _magnetic_part(left), _magnetic_part(right)
    magnetic_scale = max(norm(magnetic_left), norm(magnetic_right))
    abs(dot(magnetic_left - magnetic_right, normal)) <= T(64)*eps(T)*magnetic_scale ||
        return (; flux=nan_flux, lower_speed=T(NaN), upper_speed=T(NaN))
    lower_speed = min(zero(T), left_speeds[1], right_speeds[1])
    upper_speed = max(zero(T), left_speeds[2], right_speeds[2])
    left_flux = _rmhd_physical_flux_nothrow(model, left, normal)
    right_flux = _rmhd_physical_flux_nothrow(model, right, normal)
    all(isfinite, left_flux) && all(isfinite, right_flux) ||
        return (; flux=nan_flux, lower_speed=T(NaN), upper_speed=T(NaN))
    lower_speed >= zero(T) && return (; flux=left_flux, lower_speed, upper_speed)
    upper_speed <= zero(T) && return (; flux=right_flux, lower_speed, upper_speed)
    u_right = _rmhd_primitive_to_conservative_nothrow(model, right)
    u_left = _rmhd_primitive_to_conservative_nothrow(model, left)
    jump = u_right - u_left
    span = upper_speed - lower_speed
    (all(isfinite, jump) && isfinite(span) && span > zero(T)) ||
        return (; flux=nan_flux, lower_speed=T(NaN), upper_speed=T(NaN))
    flux = (upper_speed*left_flux - lower_speed*right_flux + lower_speed*upper_speed*jump) / span
    return (; flux, lower_speed, upper_speed)
end

@inline hll_flux(model::GammaLawRMHD{T}, left::SVector{8,T}, right::SVector{8,T},
    normal::SVector{3,T}) where {T} = _rmhd_hll_face(model,left,right,normal).flux
