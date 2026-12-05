@inline function _rmhd_physical_em_flux(model::RelativisticHydro.GammaLawRMHD{T},
    state::SVector{8,T},normal::SVector{3,T}) where {T}
    electromagnetic = RelativisticHydro.electromagnetic_state(model,state)
    magnetic = SVector{3,T}(state[6],state[7],state[8])
    velocity = SVector{3,T}(state[2],state[3],state[4])
    momentum = electromagnetic.energy*normal-dot(magnetic,normal)*magnetic-
        dot(electromagnetic.electric,normal)*electromagnetic.electric
    induction = dot(velocity,normal)*magnetic-dot(magnetic,normal)*velocity
    return MHDElectromagneticFlux{T}(momentum,zero(momentum),
        dot(electromagnetic.poynting,normal),zero(T),induction,zero(induction))
end

@inline function rmhd_hll_flux_result(model::RelativisticHydro.GammaLawRMHD{T},
    left::SVector{8,T},right::SVector{8,T},normal::SVector{3,T}) where {T}
    face = RelativisticHydro._rmhd_hll_face(model,left,right,normal)
    left_em,right_em = _rmhd_physical_em_flux(model,left,normal),_rmhd_physical_em_flux(model,right,normal)
    if face.lower_speed >= zero(T)
        electromagnetic,branch = left_em,MHD_FLUX_BRANCH_LEFT
    elseif face.upper_speed <= zero(T)
        electromagnetic,branch = right_em,MHD_FLUX_BRANCH_RIGHT
    else
        inverse_span = inv(face.upper_speed-face.lower_speed)
        jump_weight = face.lower_speed*face.upper_speed*inverse_span
        left_state = RelativisticHydro.electromagnetic_state(model,left)
        right_state = RelativisticHydro.electromagnetic_state(model,right)
        electromagnetic = mhd_combine_em_flux(face.upper_speed*inverse_span,left_em,
            -face.lower_speed*inverse_span,right_em;
            momentum_diss=jump_weight*(right_state.poynting-left_state.poynting),
            energy_diss=jump_weight*(right_state.energy-left_state.energy),
            induction_diss=jump_weight*SVector{3,T}(right[6]-left[6],right[7]-left[7],right[8]-left[8]))
        branch = MHD_FLUX_BRANCH_MIDDLE
    end
    metadata = mhd_flux_metadata(T,MHD_FLUX_SOLVER_HLLE;
        branch,wave_left=face.lower_speed,wave_right=face.upper_speed)
    return mhd_flux_result(face.flux,electromagnetic,metadata)
end
