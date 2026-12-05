struct MagneticPrimitiveRecovery{T<:AbstractFloat}
    primitive::SVector{8,T}
    status::RecoveryStatus
    iterations::Int
    residual::T
    roundtrip_error::T
    pressure_roundoff::T
end

@inline function _rmhd_recovery_failure(::Type{T}, status, iterations=0;
    residual=T(NaN), roundtrip_error=T(NaN), pressure_roundoff=T(NaN)) where {T}
    return MagneticPrimitiveRecovery(SVector{8,T}(ntuple(_ -> T(NaN),8)),status,
        iterations,residual,roundtrip_error,pressure_roundoff)
end

@inline function _finish_rmhd_recovery(model::GammaLawRMHD{T}, conservative::SVector{8,T},
    data, excess::T, trial, iterations::Int, rtol::T) where {T}
    pressure_roundoff = _rmhd_pressure_roundoff(model,data,excess,trial)
    primitive = SVector{8,T}(conservative[1]*trial.inverse_lorentz,trial.velocity...,
        trial.pressure*data.scale,conservative[6],conservative[7],conservative[8])
    if !isfinite(pressure_roundoff) || trial.pressure <= pressure_roundoff ||
        !primitive_is_admissible(model,primitive)
        return _rmhd_recovery_failure(T,RecoveryPrecisionLoss,iterations;
            residual=trial.residual,pressure_roundoff=pressure_roundoff*data.scale)
    end
    reconstructed = _rmhd_recovery_projection(model,primitive)
    reconstructed === nothing && return _rmhd_recovery_failure(T,RecoveryPrecisionLoss,iterations;
        residual=trial.residual,pressure_roundoff=pressure_roundoff*data.scale)
    roundtrip_error = maximum(abs,(_hydro_part(reconstructed)-_hydro_part(conservative))/data.scale)
    if !isfinite(roundtrip_error) || roundtrip_error > T(8)*rtol
        return _rmhd_recovery_failure(T,RecoveryNoConvergence,iterations;
            residual=trial.residual,roundtrip_error,pressure_roundoff=pressure_roundoff*data.scale)
    end
    return MagneticPrimitiveRecovery(primitive,RecoverySuccess,iterations,trial.residual,
        roundtrip_error,pressure_roundoff*data.scale)
end

function recover_primitive(model::GammaLawRMHD{T}, conservative::SVector{8,T};
    rtol::T=T(32)*eps(T), max_iterations::Int=160) where {T}
    isfinite(rtol) && zero(T) < rtol < one(T) ||
        throw(ArgumentError("recovery rtol must be finite and between zero and one"))
    max_iterations > 0 || throw(ArgumentError("max_iterations must be positive"))
    return _recover_rmhd_primitive(model,conservative,rtol,max_iterations)
end

@inline function _recover_rmhd_primitive(model::GammaLawRMHD{T},conservative::SVector{8,T},rtol::T,max_iterations::Int) where {T}
    all(isfinite,conservative) && conservative[1] > zero(T) && conservative[5] > zero(T) ||
        return _rmhd_recovery_failure(T,RecoveryInvalidState)
    data = _rmhd_recovery_data(conservative)
    isfinite(data.magnetic_squared) || return _rmhd_recovery_failure(T,RecoveryInvalidState)
    data.mass > zero(T) || return _rmhd_recovery_failure(T,RecoveryPrecisionLoss)
    energy_noise = T(32)*eps(T)*(abs(data.energy)+data.magnetic_squared/T(2))
    data.available_energy < -energy_noise && return _rmhd_recovery_failure(T,RecoveryInvalidState)
    data.available_energy > energy_noise || return _rmhd_recovery_failure(T,RecoveryPrecisionLoss)
    eos_factor = (model.eos.gamma-one(T))/model.eos.gamma
    mass = data.mass
    available_energy = data.available_energy
    b2 = data.magnetic_squared
    par_sq = data.parallel_sq
    perp_sq = data.perp_sq
    lower = zero(T)
    upper = model.eos.gamma*available_energy
    upper_ok, upper_pressure, _, upper_residual = _rmhd_trial_scalar_5(eos_factor,mass,available_energy,b2,par_sq,perp_sq,upper)
    if !upper_ok || upper_pressure <= zero(T)
        return _rmhd_recovery_failure(T,RecoveryInvalidState)
    end
    negative_seen = false
    last_residual = T(NaN)
    for iteration in 1:max_iterations
        excess = lower+(upper-lower)/T(2)
        ok, pressure, inv_lorentz, residual = _rmhd_trial_scalar_5(eos_factor,mass,available_energy,b2,par_sq,perp_sq,excess)
        if !ok || pressure <= zero(T)
            if excess == lower || excess == upper
                if !negative_seen && upper_residual > T(8)*rtol
                    return _rmhd_recovery_failure(T,RecoveryInvalidState,iteration;residual=upper_residual)
                end
                return _rmhd_recovery_failure(T,RecoveryPrecisionLoss,iteration)
            end
            lower = excess
            continue
        end
        last_residual = residual
        interval_target = rtol*min(excess*inv_lorentz^2,pressure)
        if upper-lower <= interval_target || excess == lower || excess == upper
            if !negative_seen && residual > T(8)*rtol
                return _rmhd_recovery_failure(T,RecoveryInvalidState,iteration;residual=residual)
            end
            trial = _rmhd_trial(model,data,excess)
            trial === nothing && return _rmhd_recovery_failure(T,RecoveryPrecisionLoss,iteration;residual=residual)
            return _finish_rmhd_recovery(model,conservative,data,excess,trial,iteration,rtol)
        end
        if residual > zero(T)
            upper = excess
            upper_residual = residual
        else
            lower = excess
            negative_seen = true
        end
    end
    return _rmhd_recovery_failure(T,RecoveryNoConvergence,max_iterations;residual=last_residual)
end

function conservative_to_primitive(model::GammaLawRMHD{T}, conservative::SVector{8,T}; kwargs...) where {T}
    result = recover_primitive(model,conservative;kwargs...)
    result.status == RecoverySuccess ||
        throw(DomainError(conservative,"RMHD primitive recovery failed: $(result.status)"))
    return result.primitive
end
