abstract type AbstractRelativisticEOS end

struct GammaLawEOS{T<:AbstractFloat} <: AbstractRelativisticEOS
    gamma::T
    function GammaLawEOS(gamma::T) where {T<:AbstractFloat}
        isfinite(gamma) && one(T) < gamma <= T(2) ||
            throw(ArgumentError("causal gamma-law SRHD requires 1 < gamma <= 2"))
        return new{T}(gamma)
    end
end

@inline function enthalpy_density(eos::GammaLawEOS{T}, density::T, pressure::T) where {T}
    return density + eos.gamma / (eos.gamma - one(T)) * pressure
end

@inline function sound_speed_squared(eos::GammaLawEOS{T}, density::T, pressure::T) where {T}
    scale = max(density, pressure)
    return eos.gamma * (pressure / scale) /
        enthalpy_density(eos, density / scale, pressure / scale)
end
