struct RelativisticUnits{T<:AbstractFloat}
    density_si::T
    light_speed_si::T
    pressure_si::T
    magnetic_si::T

    function RelativisticUnits(density_si::T;
        light_speed_si::T=T(299792458),
        permeability_si::T=T(4e-7*pi)) where {T<:AbstractFloat}
        all(value -> isfinite(value) && value > zero(T),
            (density_si,light_speed_si,permeability_si)) ||
            throw(ArgumentError("reference density, light speed and permeability must be finite and positive"))
        pressure_si = (density_si*light_speed_si)*light_speed_si
        magnetic_si = light_speed_si*sqrt(permeability_si)*sqrt(density_si)
        isfinite(pressure_si) && pressure_si > zero(T) &&
            isfinite(magnetic_si) && magnetic_si > zero(T) ||
            throw(ArgumentError("relativistic unit scales are not representable"))
        return new{T}(density_si,light_speed_si,pressure_si,magnetic_si)
    end
end

@inline function rmhd_primitive_from_si(units::RelativisticUnits{T}, state::SVector{8,T}) where {T}
    converted = SVector{8,T}(state[1]/units.density_si,
        state[2]/units.light_speed_si,state[3]/units.light_speed_si,state[4]/units.light_speed_si,
        state[5]/units.pressure_si,state[6]/units.magnetic_si,
        state[7]/units.magnetic_si,state[8]/units.magnetic_si)
    all(isfinite,converted) || throw(DomainError(state,"nonfinite SI primitive conversion"))
    return converted
end

@inline function rmhd_primitive_to_si(units::RelativisticUnits{T}, state::SVector{8,T}) where {T}
    converted = SVector{8,T}(state[1]*units.density_si,
        state[2]*units.light_speed_si,state[3]*units.light_speed_si,state[4]*units.light_speed_si,
        state[5]*units.pressure_si,state[6]*units.magnetic_si,
        state[7]*units.magnetic_si,state[8]*units.magnetic_si)
    all(isfinite,converted) || throw(DomainError(state,"nonfinite dimensional primitive conversion"))
    return converted
end
