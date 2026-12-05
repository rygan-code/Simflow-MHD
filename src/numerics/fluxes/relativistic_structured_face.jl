@inline function _rmhd_face_primitive(model::RelativisticHydro.GammaLawRMHD{T},
    state::SVector{8,T},normal::SVector{3,T},area::T,magnetic_flux::T) where {T}
    RelativisticHydro.primitive_is_admissible(model,state) ||
        throw(DomainError(state,"invalid reconstructed RMHD primitive"))
    normal_field = magnetic_flux/area
    isfinite(normal_field) || throw(DomainError(normal_field,"unrepresentable face-normal field"))
    magnetic = ct_constrain_face_flux(state[6],state[7],state[8],
        one(T),normal[1],normal[2],normal[3],normal_field)
    return SVector{8,T}(state[1],state[2],state[3],state[4],state[5],magnetic...)
end

function rmhd_store_face_flux!(buffer::AbstractArray{T,4},density_sum::AbstractArray{T,3},
    index::CartesianIndex{3},result::MHDFluxResult{T,8},mass_sum::T) where {T}
    size(buffer)[1:3] == size(density_sum) && size(buffer,4) == 9 ||
        throw(DimensionMismatch("structured RMHD flux storage requires matching face arrays and nine slots"))
    checkbounds(buffer,index,9)
    checkbounds(density_sum,index)
    slots = rmhd_structured_flux_slots(result)
    all(isfinite,slots) && isfinite(mass_sum) && mass_sum > zero(T) ||
        throw(ArgumentError("invalid RMHD face transport or density sum"))
    for component in 1:9
        buffer[index,component] = slots[component]
    end
    density_sum[index] = mass_sum
    return nothing
end

function rmhd_structured_face_flux(model::RelativisticHydro.GammaLawRMHD{T},
    left::SVector{8,T},right::SVector{8,T},normal::SVector{3,T},area::T,magnetic_flux::T) where {T}
    RelativisticHydro._check_unit_normal(normal)
    isfinite(area) && area > zero(T) && isfinite(magnetic_flux) ||
        throw(ArgumentError("RMHD face area must be positive and face magnetic flux finite"))
    left_face = _rmhd_face_primitive(model,left,normal,area,magnetic_flux)
    right_face = _rmhd_face_primitive(model,right,normal,area,magnetic_flux)
    flux = mhd_scale_flux_result(rmhd_hll_flux_result(model,left_face,right_face,normal),area)
    all(isfinite,flux.total) || throw(DomainError(area,"integrated RMHD face flux overflow"))
    left_electric = RelativisticHydro.electromagnetic_state(model,left_face).electric
    right_electric = RelativisticHydro.electromagnetic_state(model,right_face).electric
    mass_sum = left_face[1]*RelativisticHydro.lorentz_factor(model,left_face)+
        right_face[1]*RelativisticHydro.lorentz_factor(model,right_face)
    isfinite(mass_sum) || throw(DomainError(mass_sum,"RMHD face density sum overflow"))
    return (; flux,normal,area,mass_sum,normal_emf=dot((left_electric+right_electric)/T(2),normal))
end

@inline function rmhd_structured_flux_slots(result::MHDFluxResult{T,8}) where {T}
    return SVector{9,T}(result.total...,zero(T))
end

@inline function rmhd_face_edge_emf(result::MHDFluxResult{T,8},
    normal::SVector{3,T},area::T,tangent::SVector{3,T},normal_emf::T) where {T}
    RelativisticHydro._check_unit_normal(normal)
    RelativisticHydro._check_unit_normal(tangent)
    isfinite(area) && area > zero(T) && isfinite(normal_emf) && all(isfinite,result.total) ||
        throw(ArgumentError("nonfinite face data or invalid area in RMHD edge projection"))
    return ct_project_face_flux_to_edge_emf(result.total[6],result.total[7],result.total[8],
        normal[1],normal[2],normal[3],tangent[1],tangent[2],tangent[3],area,normal_emf)
end
