struct RMHDPeriodicWave{T<:AbstractFloat}
    density::T
    pressure::T
    longitudinal_field::T
    amplitude::T
    speed::T
    lower::T
    length::T
    kind::Symbol
    left::SVector{8,T}
    right::SVector{8,T}
end

# Preserve the original constructor and first-order wave arithmetic.
RMHDPeriodicWave(density::T,pressure::T,bx::T,amplitude::T,speed::T,lower::T,length::T) where {T<:AbstractFloat} =
    RMHDPeriodicWave{T}(density,pressure,bx,amplitude,speed,lower,length,:alfven,zero(SVector{8,T}),zero(SVector{8,T}))

function rmhd_periodic_wave(config,model::RelativisticHydro.GammaLawRMHD{T}) where {T}
    parameters=Simflow.rmhd_case_parameter_values(config)
    density=T(parameters[:rmhd_density])
    pressure=T(parameters[:rmhd_pressure])
    longitudinal_field=T(parameters[:rmhd_bx])
    amplitude=T(parameters[:rmhd_wave_amplitude])
    lower=T(config.mesh.lower[1]);length=T(config.mesh.upper[1]-config.mesh.lower[1])
    if config.initializer=="RMHDContact"
        return RMHDPeriodicWave{T}(density,pressure,longitudinal_field,
            T(parameters[:rmhd_contact_amplitude]),T(parameters[:rmhd_contact_speed]),lower,length,
            :contact,zero(SVector{8,T}),zero(SVector{8,T}))
    elseif config.initializer=="RMHDRiemann"
        left=SVector{8,T}(parameters[:rmhd_riemann_left]);right=SVector{8,T}(parameters[:rmhd_riemann_right])
        return RMHDPeriodicWave{T}(left[1],left[5],longitudinal_field,zero(T),zero(T),lower,length,:riemann,left,right)
    elseif config.initializer=="RMHDCustom"
        return RMHDPeriodicWave{T}(density,pressure,longitudinal_field,zero(T),zero(T),lower,length,
            :custom,zero(SVector{8,T}),zero(SVector{8,T}))
    elseif config.initializer=="RMHDUniform"
        return RMHDPeriodicWave{T}(density,pressure,longitudinal_field,zero(T),zero(T),lower,length,
            :uniform,zero(SVector{8,T}),zero(SVector{8,T}))
    end
    enthalpy=RelativisticHydro.enthalpy_density(model.eos,density,pressure)
    field_squared=longitudinal_field^2
    fraction=field_squared/(enthalpy+field_squared*(one(T)+amplitude^2))
    speed_squared=T(2)*fraction/(one(T)+sqrt(one(T)-(T(2)*amplitude*fraction)^2))
    all(isfinite,(density,pressure,longitudinal_field,enthalpy,fraction,speed_squared)) &&
        density>0 && pressure>0 && longitudinal_field>0 && zero(T)<speed_squared<one(T) &&
        amplitude^2*speed_squared<one(T) || throw(ArgumentError("RMHD wave is not representable in the selected precision"))
    return RMHDPeriodicWave(density,pressure,longitudinal_field,amplitude,sqrt(speed_squared),
        T(config.mesh.lower[1]),T(config.mesh.upper[1]-config.mesh.lower[1]))
end

function rmhd_wave_primitive(wave::RMHDPeriodicWave{T},coordinate::T,time::T) where {T}
    if wave.kind===:contact
        density=wave.density*(one(T)+wave.amplitude*sinpi(T(2)*
            ((coordinate-wave.lower-wave.speed*time)/wave.length)))
        return SVector{8,T}(density,wave.speed,zero(T),zero(T),wave.pressure,wave.longitudinal_field,zero(T),zero(T))
    elseif wave.kind===:riemann
        # Initial data only, never an analytic evolved Riemann solution.
        return coordinate<wave.lower+wave.length/T(2) ? wave.left : wave.right
    elseif wave.kind in (:custom,:uniform,:blast,:rotor,:orszag_tang)
        # For :custom or multi-D initializers, line sample returns the ambient baseline state.
        return SVector{8,T}(wave.density,zero(T),zero(T),zero(T),wave.pressure,wave.longitudinal_field,zero(T),zero(T))
    end
    phase=T(2)*((coordinate-wave.lower)/wave.length-wave.speed*time/wave.length)
    transverse_cosine=wave.amplitude*cospi(phase)
    transverse_sine=wave.amplitude*sinpi(phase)
    return SVector{8,T}(wave.density,zero(T),-wave.speed*transverse_cosine,
        -wave.speed*transverse_sine,wave.pressure,wave.longitudinal_field,
        wave.longitudinal_field*transverse_cosine,wave.longitudinal_field*transverse_sine)
end

_rmhd_base_wave(wave::RMHDPeriodicWave) = wave
_rmhd_wave_dimension(::RMHDPeriodicWave) = 1
