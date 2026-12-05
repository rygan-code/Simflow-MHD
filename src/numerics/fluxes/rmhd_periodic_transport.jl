@inline function _rmhd_face_flux_dispatch(model::RelativisticHydro.GammaLawRMHD{T},
    left::SVector{8,T},right::SVector{8,T},normal::SVector{3,T},area::T,magnetic_flux::T,::Val{R}) where {T,R}
    @static if isdefined(RelativisticHydro,:_rmhd_hlld_face)
        if R===:hlld
            RelativisticHydro._check_unit_normal(normal)
            isfinite(area) && area>zero(T) && isfinite(magnetic_flux) ||
                throw(ArgumentError("RMHD face area must be positive and face magnetic flux finite"))
            left_face=_rmhd_face_primitive(model,left,normal,area,magnetic_flux)
            right_face=_rmhd_face_primitive(model,right,normal,area,magnetic_flux)
            face=RelativisticHydro._rmhd_hlld_face(model,left_face,right_face,normal)
            total=face.flux*area
            all(isfinite,total) || throw(DomainError(area,"integrated RMHD face flux overflow"))
            left_electric=RelativisticHydro.electromagnetic_state(model,left_face).electric
            right_electric=RelativisticHydro.electromagnetic_state(model,right_face).electric
            normal_emf=dot((left_electric+right_electric)/T(2),normal)
            return (;total,slots=SVector{9,T}(total...,zero(T)),normal_emf,
                wave_left=face.lower_speed,wave_right=face.upper_speed)
        end
    end
    res=rmhd_structured_face_flux(model,left,right,normal,area,magnetic_flux)
    slots=rmhd_structured_flux_slots(res.flux)
    speeds=res.flux.production_metadata
    return (;total=res.flux.total,slots,normal_emf=res.normal_emf,
        wave_left=speeds.wave_left,wave_right=speeds.wave_right)
end

@inline function _rmhd_muscl_dispatch(model::RelativisticHydro.GammaLawRMHD{T},primitive,boundary::Symbol,::Val{M}) where {T,M}
    @static if isdefined(RelativisticHydro,:_rmhd_reconstruct_primitive_nothrow)
        if M===:four_velocity
            return RelativisticHydro.reconstruct_muscl(model,primitive;boundary,velocity_reconstruction=:four_velocity)
        end
    end
    return RelativisticHydro.reconstruct_muscl(model,primitive;boundary)
end

function rmhd_periodic_transport!(transport,state::RMHDStructuredStageState{T},model,geometry,spacing;
                                  spatial_order::Int=1,boundary=nothing,riemann::Symbol=:hll,
                                  velocity_reconstruction::Symbol=:velocity,stats=nothing) where {T}
    if riemann===:hlld
        if velocity_reconstruction===:four_velocity
            return _rmhd_periodic_transport_impl!(transport,state,model,geometry,spacing,spatial_order,boundary,stats,Val(:hlld),Val(:four_velocity))
        else
            return _rmhd_periodic_transport_impl!(transport,state,model,geometry,spacing,spatial_order,boundary,stats,Val(:hlld),Val(:velocity))
        end
    elseif velocity_reconstruction===:four_velocity
        return _rmhd_periodic_transport_impl!(transport,state,model,geometry,spacing,spatial_order,boundary,stats,Val(:hll),Val(:four_velocity))
    else
        return _rmhd_periodic_transport_impl!(transport,state,model,geometry,spacing,spatial_order,boundary,stats,Val(:hll),Val(:velocity))
    end
end

function _rmhd_periodic_transport_impl!(transport,state::RMHDStructuredStageState{T},model,geometry,spacing,
                                        spatial_order::Int,boundary,stats,::Val{R},::Val{M}) where {T,R,M}
    geometry.dimensions[2:3]==(1,1) || throw(ArgumentError("RMHD periodic transport currently supports x-only variation"))
    if spatial_order == 5
        w5_stats = (minimum=Ref(one(T)), limited=Ref(0), max_rate=Ref(zero(T)))
        rates = _rmhd_weno5_transport_rates_impl!(
            transport, state, model, geometry, spacing, Val(1),
            boundary, w5_stats, false, Val(R), Val(M))
        rate = only(rates)
        if stats !== nothing
            hasproperty(stats, :max_rate) && (stats.max_rate[] = rate)
        end
        return (; minimum_theta=w5_stats.minimum[], limited_cells=w5_stats.limited[], max_rate=rate)
    end
    spatial_order in (1,2) || throw(ArgumentError("unknown RMHD spatial method"))
    foreach(buffer -> fill!(buffer,zero(T)),(transport.fluxes...,transport.edges...))
    cells_x=geometry.dimensions[1]
    periodic_x = boundary===nothing ? true : boundary.periodic[1]
    apply_hi_x = boundary===nothing ? false : boundary.apply_hi[1]
    use_padded = !periodic_x || NG>=2
    reconstructed=if spatial_order==2
        if use_padded
            primitive=[SVector{8,T}(ntuple(component->state.primitive[i,1+NG,1+NG,component],8))
                for i in axes(state.U,1)]
            _rmhd_muscl_dispatch(model,primitive,:outflow,Val(M))
        else
            primitive=[SVector{8,T}(ntuple(component->state.primitive[cell+NG,1+NG,1+NG,component],8))
                for cell in 1:cells_x]
            _rmhd_muscl_dispatch(model,primitive,:periodic,Val(M))
        end
    else
        nothing
    end
    max_rate=zero(T)
    for axis in 1:3
        normal=SVector{3,T}(ntuple(direction -> T(direction==axis),3))
        offset=CartesianIndex(ntuple(direction -> direction==axis ? 1 : 0,3))
        flux_offset=CartesianIndex(ntuple(direction -> direction==axis ? 0 : STRUCTURED_FLUX_TANGENTIAL_HALO,3))
        face_count = (axis==1 && apply_hi_x) ? cells_x+1 : geometry.dimensions[axis]
        face_box = axis==1 ? CartesianIndices((1:face_count,1:1,1:1)) : CartesianIndices(_rmhd_stage_face_dimensions(geometry.dimensions,axis))
        for face_index in face_box
            padded=face_index+CartesianIndex(NG,NG,NG)
            left_index=padded-offset
            right_index=padded
            left,right = if axis==1 && reconstructed!==nothing
                if use_padded
                    p=face_index[1]+NG
                    (reconstructed.upper_faces[p-1],reconstructed.lower_faces[p])
                else
                    (reconstructed.upper_faces[mod1(face_index[1]-1,cells_x)],reconstructed.lower_faces[mod1(face_index[1],cells_x)])
                end
            else
                (SVector{8,T}(ntuple(component -> state.primitive[left_index,component],8)),
                 SVector{8,T}(ntuple(component -> state.primitive[right_index,component],8)))
            end
            area=geometry.metrics[4(axis-1)+1][padded]
            face=_rmhd_face_flux_dispatch(model,left,right,normal,area,state.faces[axis][padded],Val(R))
            slots=face.slots
            for component in 1:9
                transport.fluxes[axis][face_index+flux_offset,component]=slots[component]
            end
            if axis==1
                max_rate=max(max_rate,max(-face.wave_left,face.wave_right)/spacing[1])
                for direction in 2:3
                    tangent=SVector{3,T}(ntuple(component -> T(component==direction),3))
                    emf=ct_project_face_flux_to_edge_emf(face.total[6],face.total[7],face.total[8],
                        normal[1],normal[2],normal[3],tangent[1],tangent[2],tangent[3],area,face.normal_emf)*spacing[direction]
                    transport.edges[direction][face_index[1],:,:] .= emf
                end
            end
        end
    end
    if !apply_hi_x
        transport.fluxes[1][cells_x+1,:,:,:] .= transport.fluxes[1][1,:,:,:]
        for direction in 2:3
            transport.edges[direction][cells_x+1,:,:] .= transport.edges[direction][1,:,:]
        end
    elseif boundary!==nothing
        rmhd_zero_conducting_wall_edges!(transport,geometry.dimensions,boundary)
    end
    boundary!==nothing && apply_hi_x == false && rmhd_zero_conducting_wall_edges!(transport,geometry.dimensions,boundary)
    stats!==nothing && hasproperty(stats,:max_rate) && (stats.max_rate[]=max_rate)
    if reconstructed===nothing
        return nothing
    end
    theta_slice = use_padded ? @view(reconstructed.theta[(NG+1):(NG+cells_x)]) : reconstructed.theta
    return (;minimum_theta=minimum(theta_slice),limited_cells=count(<(one(T)),theta_slice),max_rate)
end
