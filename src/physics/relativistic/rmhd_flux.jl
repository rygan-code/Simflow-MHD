@inline function _rmhd_physical_flux_raw(model::GammaLawRMHD{T}, state::SVector{8,T},
    normal::SVector{3,T}, hydro_cons::SVector{5,T}, electromagnetic) where {T}
    hydro_state = _hydro_part(state)
    normal_velocity = dot(_velocity(hydro_state), normal)
    mass_flux = hydro_cons[1] * normal_velocity
    hmomentum = _velocity(hydro_cons)
    hydro_mom_flux = hmomentum * normal_velocity + hydro_state[5] * normal
    hydro_e_flux = (hydro_cons[5] + hydro_state[5]) * normal_velocity
    magnetic = _magnetic_part(state)
    velocity = SVector{3,T}(state[2],state[3],state[4])
    magnetic_normal = dot(magnetic,normal)
    electric_normal = dot(electromagnetic.electric,normal)
    stress = electromagnetic.energy*normal-magnetic_normal*magnetic-
        electric_normal*electromagnetic.electric
    momentum_flux = hydro_mom_flux+stress
    energy_flux = hydro_e_flux+dot(electromagnetic.poynting,normal)
    induction_flux = dot(velocity,normal)*magnetic-magnetic_normal*velocity
    return SVector{8,T}(mass_flux,momentum_flux[1],momentum_flux[2],momentum_flux[3],
        energy_flux,induction_flux[1],induction_flux[2],induction_flux[3])
end

@inline function physical_flux(model::GammaLawRMHD{T}, state::SVector{8,T},
    normal::SVector{3,T}) where {T}
    _check_unit_normal(normal)
    hydro_cons = primitive_to_conservative(_hydro_model(model),_hydro_part(state))
    electromagnetic = electromagnetic_state(model,state)
    result = _rmhd_physical_flux_raw(model,state,normal,hydro_cons,electromagnetic)
    all(isfinite,result) || throw(DomainError(state,"RMHD physical flux overflow"))
    return result
end

@inline function _rmhd_physical_flux_nothrow(model::GammaLawRMHD{T}, state::SVector{8,T},
    normal::SVector{3,T}) where {T}
    all(isfinite, normal) && abs(sum(abs2, normal) - one(T)) <= T(32)*eps(T) &&
        primitive_is_admissible(model, state) || return _rmhd_nan_svector(SVector{8,T})
    hydro_model = _hydro_model(model)
    hydro_state = _hydro_part(state)
    lorentz = _srhd_lorentz(hydro_model, hydro_state)
    hydro_cons = _srhd_conservative(hydro_model, hydro_state, lorentz)
    electromagnetic = _rmhd_electromagnetic(state, lorentz)
    all(isfinite, hydro_cons) && _rmhd_electromagnetic_isfinite(electromagnetic) ||
        return _rmhd_nan_svector(SVector{8,T})
    result = _rmhd_physical_flux_raw(model, state, normal, hydro_cons, electromagnetic)
    return all(isfinite, result) ? result : _rmhd_nan_svector(SVector{8,T})
end
