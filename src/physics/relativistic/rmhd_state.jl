@inline function primitive_is_admissible(model::GammaLawRMHD{T}, state::SVector{8,T}) where {T}
    return all(isfinite,state) && primitive_is_admissible(_hydro_model(model),_hydro_part(state))
end

@inline function lorentz_factor(model::GammaLawRMHD{T}, state::SVector{8,T}) where {T}
    primitive_is_admissible(model,state) || throw(DomainError(state,"invalid RMHD primitive state"))
    return lorentz_factor(_hydro_model(model),_hydro_part(state))
end

@inline function _rmhd_electromagnetic(state::SVector{8,T},lorentz::T) where {T}
    velocity = SVector{3,T}(state[2],state[3],state[4])
    magnetic = _magnetic_part(state)
    electric = -cross(velocity,magnetic)
    poynting = cross(electric,magnetic)
    energy = (sum(abs2,magnetic)+sum(abs2,electric))/T(2)
    magnetic_time = lorentz*dot(velocity,magnetic)
    magnetic_space = magnetic/lorentz+magnetic_time*velocity
    comoving_squared = sum(abs2,magnetic)/lorentz^2+dot(velocity,magnetic)^2
    return (; electric,poynting,energy,magnetic_time,magnetic_space,comoving_squared)
end

@inline _rmhd_electromagnetic_isfinite(em) = all(isfinite,em.electric) && all(isfinite,em.poynting) &&
    isfinite(em.energy) && isfinite(em.magnetic_time) && all(isfinite,em.magnetic_space) && isfinite(em.comoving_squared)

@inline function electromagnetic_state(model::GammaLawRMHD{T}, state::SVector{8,T}) where {T}
    electromagnetic=_rmhd_electromagnetic(state,lorentz_factor(model,state))
    _rmhd_electromagnetic_isfinite(electromagnetic) || throw(DomainError(state,"RMHD electromagnetic state overflow"))
    return electromagnetic
end

@inline function _rmhd_nan_svector(::Type{SVector{N,T}}) where {N,T}
    return SVector{N,T}(ntuple(_ -> T(NaN), Val(N)))
end

@inline function _rmhd_nan_electromagnetic(::Type{T}) where {T}
    z3 = _rmhd_nan_svector(SVector{3,T})
    return (; electric=z3,poynting=z3,energy=T(NaN),magnetic_time=T(NaN),
        magnetic_space=z3,comoving_squared=T(NaN))
end

@inline function _rmhd_electromagnetic_nothrow(model::GammaLawRMHD{T}, state::SVector{8,T}) where {T}
    primitive_is_admissible(model,state) || return _rmhd_nan_electromagnetic(T)
    lorentz = _srhd_lorentz(_hydro_model(model),_hydro_part(state))
    electromagnetic = _rmhd_electromagnetic(state,lorentz)
    _rmhd_electromagnetic_isfinite(electromagnetic) || return _rmhd_nan_electromagnetic(T)
    return electromagnetic
end

@inline function _rmhd_conservative(state::SVector{8,T},hydro,electromagnetic) where {T}
    momentum=SVector{3,T}(hydro[2],hydro[3],hydro[4])+electromagnetic.poynting
    energy=hydro[5]+electromagnetic.energy
    return SVector{8,T}(hydro[1],momentum[1],momentum[2],momentum[3],energy,state[6],state[7],state[8])
end

@inline function primitive_to_conservative(model::GammaLawRMHD{T}, state::SVector{8,T}) where {T}
    hydro = primitive_to_conservative(_hydro_model(model),_hydro_part(state))
    electromagnetic = electromagnetic_state(model,state)
    result = _rmhd_conservative(state,hydro,electromagnetic)
    all(isfinite,result) || throw(DomainError(state,"RMHD conservative state overflow"))
    return result
end

@inline function _rmhd_primitive_to_conservative_nothrow(model::GammaLawRMHD{T}, state::SVector{8,T}) where {T}
    result = _rmhd_recovery_projection(model,state)
    return result === nothing ? _rmhd_nan_svector(SVector{8,T}) : result
end

# Called only after primitive_is_admissible. Keep overflow classification in
# the status path used by the bounded CPU and CUDA recovery loops.
@inline function _rmhd_recovery_projection(model::GammaLawRMHD{T},state::SVector{8,T}) where {T}
    primitive_is_admissible(model,state) || return nothing
    hydro_model=_hydro_model(model)
    hydro_state=_hydro_part(state)
    lorentz=_srhd_lorentz(hydro_model,hydro_state)
    hydro=_srhd_conservative(hydro_model,hydro_state,lorentz)
    electromagnetic=_rmhd_electromagnetic(state,lorentz)
    all(isfinite,hydro) && _rmhd_electromagnetic_isfinite(electromagnetic) || return nothing
    result=_rmhd_conservative(state,hydro,electromagnetic)
    return all(isfinite,result) ? result : nothing
end
