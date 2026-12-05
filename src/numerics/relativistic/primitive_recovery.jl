@enum RecoveryStatus RecoverySuccess RecoveryInvalidState RecoveryNoConvergence RecoveryPrecisionLoss

struct PrimitiveRecovery{T<:AbstractFloat}
    primitive::SVector{5,T}
    status::RecoveryStatus
    iterations::Int
    residual::T
end

function _recovery_failure(::Type{T}, status, iterations=0, residual=T(NaN)) where {T}
    return PrimitiveRecovery(SVector{5,T}(ntuple(_ -> T(NaN), 5)), status, iterations, residual)
end

@inline function _pressure_residual(
    model::GammaLawSRHD{T}, scaled::SVector{5,T}, pressure::T,
    momentum_norm::T, rest_momentum::T, tau_excess::T, r_minus_s::T,
) where {T}
    inertia = scaled[1] + scaled[5] + pressure
    momentum = _velocity(scaled)
    velocity = momentum / inertia
    z_minus_r = tau_excess + pressure
    z_minus_s = z_minus_r + r_minus_s
    (isfinite(inertia) && inertia > zero(T) && z_minus_r > zero(T) && z_minus_s > zero(T)) ||
        return T(NaN), T(NaN), velocity
    z2_minus_s2 = z_minus_s * (inertia + momentum_norm)
    (isfinite(z2_minus_s2) && z2_minus_s2 > zero(T)) || return T(NaN), T(NaN), velocity
    sqrt_z2_minus_s2 = sqrt(z2_minus_s2)
    inverse_lorentz = sqrt_z2_minus_s2 / inertia
    thermal_enthalpy = inverse_lorentz *
        (z_minus_r * (inertia + rest_momentum) / (sqrt_z2_minus_s2 + scaled[1]))
    eos_pressure = (model.eos.gamma - one(T)) / model.eos.gamma * thermal_enthalpy
    return pressure - eos_pressure, inverse_lorentz, velocity
end

@inline function _pressure_residual(model::GammaLawSRHD{T}, scaled::SVector{5,T}, pressure::T) where {T}
    mass = scaled[1]
    energy = scaled[5]
    momentum = _velocity(scaled)
    momentum_norm = hypot(momentum[1], momentum[2], momentum[3])
    rest_momentum = hypot(mass, momentum_norm)
    tau_excess = energy - momentum_norm * (momentum_norm / (rest_momentum + mass))
    r_minus_s = mass * (mass / (rest_momentum + momentum_norm))
    return _pressure_residual(model, scaled, pressure, momentum_norm, rest_momentum, tau_excess, r_minus_s)
end

function recover_primitive(model::GammaLawSRHD{T}, conservative::SVector{5,T};
    rtol::T=T(32)*eps(T), max_iterations::Int=160) where {T}
    isfinite(rtol) && zero(T) < rtol < one(T) ||
        throw(ArgumentError("recovery rtol must be finite and between zero and one"))
    max_iterations > 0 || throw(ArgumentError("max_iterations must be positive"))
    all(isfinite, conservative) && conservative[1] > zero(T) && conservative[5] > zero(T) ||
        return _recovery_failure(T, RecoveryInvalidState)
    scale = maximum(abs, conservative)
    scaled = conservative / scale
    lower = zero(T)
    upper = (model.eos.gamma - one(T)) * scaled[5]
    momentum = _velocity(scaled)
    momentum_norm = hypot(momentum[1], momentum[2], momentum[3])
    if iszero(momentum_norm)
        primitive = SVector{5,T}(conservative[1], zero(T), zero(T), zero(T), upper * scale)
        primitive_is_admissible(model, primitive) ||
            return _recovery_failure(T, RecoveryPrecisionLoss, 0, zero(T))
        lorentz = _srhd_lorentz(model, primitive)
        reconstructed = _srhd_conservative(model, primitive, lorentz)
        all(isfinite, reconstructed) ||
            return _recovery_failure(T, RecoveryPrecisionLoss, 0, zero(T))
        roundtrip_error = maximum(abs, (reconstructed - conservative) / scale)
        if !isfinite(roundtrip_error) || roundtrip_error > T(8) * rtol
            return _recovery_failure(T, RecoveryNoConvergence, 0, zero(T))
        end
        return PrimitiveRecovery(primitive, RecoverySuccess, 0, zero(T))
    end
    mass = scaled[1]
    energy = scaled[5]
    rest_momentum = hypot(mass, momentum_norm)
    tau_excess = energy - momentum_norm * (momentum_norm / (rest_momentum + mass))
    energy_noise = T(32) * eps(T) * (abs(energy) + momentum_norm)
    tau_excess < -energy_noise && return _recovery_failure(T, RecoveryInvalidState)
    tau_excess > zero(T) || return _recovery_failure(T, RecoveryPrecisionLoss, 0, T(NaN))
    r_minus_s = mass * (mass / (rest_momentum + momentum_norm))
    residual = T(NaN)
    for iteration in 1:max_iterations
        pressure = lower + (upper - lower) / T(2)
        residual, inverse_lorentz, velocity = _pressure_residual(
            model, scaled, pressure, momentum_norm, rest_momentum, tau_excess, r_minus_s,
        )
        isfinite(residual) || return _recovery_failure(T, RecoveryNoConvergence, iteration, residual)
        if upper - lower <= rtol * pressure ||
           pressure == lower || pressure == upper
            primitive = SVector{5,T}(conservative[1] * inverse_lorentz,
                velocity[1], velocity[2], velocity[3], pressure * scale)
            (isfinite(inverse_lorentz) && inverse_lorentz > zero(T) &&
             primitive_is_admissible(model, primitive)) ||
                return _recovery_failure(T, RecoveryPrecisionLoss, iteration, residual)
            lorentz_root = inv(inverse_lorentz)
            reconstructed_root = _srhd_conservative(model, primitive, lorentz_root)
            all(isfinite, reconstructed_root) ||
                return _recovery_failure(T, RecoveryPrecisionLoss, iteration, residual)
            root_error = maximum(abs, (reconstructed_root - conservative) / scale)
            if !isfinite(root_error) || root_error > T(8) * rtol
                return _recovery_failure(T, RecoveryNoConvergence, iteration, residual)
            end
            lorentz_fwd = _srhd_lorentz(model, primitive)
            reconstructed_fwd = _srhd_conservative(model, primitive, lorentz_fwd)
            all(isfinite, reconstructed_fwd) ||
                return _recovery_failure(T, RecoveryPrecisionLoss, iteration, residual)
            fwd_error = maximum(abs, (reconstructed_fwd - conservative) / scale)
            fwd_tol = max(T(8) * rtol, T(64) * eps(T) * lorentz_root^2)
            if !isfinite(fwd_error) || fwd_error > fwd_tol
                return _recovery_failure(T, RecoveryNoConvergence, iteration, residual)
            end
            return PrimitiveRecovery(primitive, RecoverySuccess, iteration, residual)
        end
        if residual > zero(T)
            upper = pressure
        else
            lower = pressure
        end
    end
    return _recovery_failure(T, RecoveryNoConvergence, max_iterations, residual)
end

function conservative_to_primitive(model::GammaLawSRHD{T}, conservative::SVector{5,T}; kwargs...) where {T}
    result = recover_primitive(model, conservative; kwargs...)
    result.status == RecoverySuccess ||
        throw(DomainError(conservative, "SRHD primitive recovery failed: $(result.status)"))
    return result.primitive
end
