@inline function _ct_producer_flux_flux_parts(result::MHDFluxResult{T,9}) where {T}
    electromagnetic = result.em
    central = SVector{9,T}(
        zero(T), electromagnetic.momentum_central[1], electromagnetic.momentum_central[2],
        electromagnetic.momentum_central[3], electromagnetic.energy_central,
        electromagnetic.induction_central[1], electromagnetic.induction_central[2],
        electromagnetic.induction_central[3], zero(T),
    )
    dissipative = SVector{9,T}(
        zero(T), electromagnetic.momentum_diss[1], electromagnetic.momentum_diss[2],
        electromagnetic.momentum_diss[3], electromagnetic.energy_diss,
        electromagnetic.induction_diss[1], electromagnetic.induction_diss[2],
        electromagnetic.induction_diss[3], zero(T),
    )
    return result.total, result.hydro, central, dissipative
end

@inline function _ct_producer_flux_flux_parts(applied::MHDAppliedFaceFlux)
    total, hydro, central, dissipative = _ct_producer_flux_flux_parts(applied.inviscid)
    return total - applied.diffusive, hydro - applied.diffusive, central, dissipative
end

const CT_PRODUCER_FLUX_PARTS_LOADED = true
