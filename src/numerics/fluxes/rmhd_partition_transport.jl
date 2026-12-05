# Reuse the serial reconstruction and UCT arithmetic with direct padded
# neighbors. Periodic wrap belongs to the authority exchange, never a rank's
# local numerical stencil.
struct RMHDPartitionStencil end
@inline function _rmhd_volume_neighbor(cell,axis,delta,::RMHDPartitionStencil)
    return cell+CartesianIndex(ntuple(d -> d==axis ? delta : 0,3))
end

_rmhd_partition_slopes(model,primitive,i,stencil,::Val{3},::Val{M}=Val(:velocity)) where {M} =
    _rmhd_volume_slopes_theta(model,primitive,i,stencil,Val(M))

function _rmhd_partition_slopes(model,primitive,i,stencil,::Val{2},::Val{M}=Val(:velocity)) where {M}
    center=primitive[i]
    @static if isdefined(RelativisticHydro,:_rmhd_raw_axis_slope_nothrow)
        if M===:four_velocity
            RelativisticHydro.primitive_is_admissible(model,center) || throw(DomainError(center,"invalid CT reconstruction state"))
            sx=RelativisticHydro._rmhd_raw_axis_slope_nothrow(center,primitive[i-CartesianIndex(1,0,0)],primitive[i+CartesianIndex(1,0,0)],Val(M))
            sy=RelativisticHydro._rmhd_raw_axis_slope_nothrow(center,primitive[i-CartesianIndex(0,1,0)],primitive[i+CartesianIndex(0,1,0)],Val(M))
            all(isfinite,sx) && all(isfinite,sy) || throw(DomainError((sx,sy),"non-finite CT reconstruction slope"))
            x,y,th=RelativisticHydro._ct_limited_slopes_nothrow(model,center,sx,sy,Val(M))
            return x,y,zero(center),th
        end
    end
    sx=_rmhd_volume_raw_slope(primitive,center,i,stencil,1)
    sy=_rmhd_volume_raw_slope(primitive,center,i,stencil,2)
    x,y,th=RelativisticHydro._ct_limited_slopes(model,center,sx,sy)
    return x,y,zero(center),th
end

@inline function _rmhd_partition_muscl(model::RelativisticHydro.GammaLawRMHD{T},primitive,boundary::Symbol,::Val{M}) where {T,M}
    @static if isdefined(RelativisticHydro,:_rmhd_reconstruct_primitive_nothrow)
        if M===:four_velocity
            return RelativisticHydro.reconstruct_muscl(model,primitive;boundary,velocity_reconstruction=:four_velocity)
        end
    end
    return RelativisticHydro.reconstruct_muscl(model,primitive;boundary)
end

@inline function _rmhd_partition_face_1d(model::RelativisticHydro.GammaLawRMHD{T},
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

const _RMHDPartitionFace{T} = NamedTuple{(:flux,:lower_speed,:upper_speed,:normal_field),Tuple{SVector{8,T},T,T,T}}

function _rmhd_partition_face_cache(model,primitive,slopes,phi,area::T,owned,stencil,::Val{A},
    apply_hi::NTuple{3,Bool},::Val{R},::Val{M}) where {T,A,R,M}
    cache=Array{_RMHDPartitionFace{T},3}(undef,size(primitive))
    # An edge touches a lower transverse face strip. Non-periodic high walls
    # also require computing face cells[d]+1 locally.
    box=ntuple(d -> d==A ? (first(owned[d]):(last(owned[d])+Int(apply_hi[d]))) :
        ((first(owned[d])-1):(last(owned[d])+Int(apply_hi[d]))),3)
    for i in CartesianIndices(box)
        cache[i]=_rmhd_volume_face(model,primitive,slopes,phi,area,i,stencil,Val(A),Val(R),Val(M))
    end
    return cache
end

function _rmhd_partition_edge(model,primitive,slopes,faces,phi,areas,i,stencil,axis,::Val{3},::Val{R},::Val{M}) where {R,M}
    return _rmhd_volume_edge(model,primitive,slopes,faces,phi,areas,i,stencil,axis,Val(R),Val(M))
end

function _rmhd_partition_edge(model,primitive,slopes,faces,phi,areas,i,stencil,::Val{A},::Val{2},::Val{R},::Val{M}) where {A,R,M}
    T=eltype(eltype(primitive))
    A==1 && return (-faces[2][i].flux[8],zero(T),zero(T))
    A==2 && return (faces[1][i].flux[8],zero(T),zero(T))
    return _rmhd_volume_edge(model,primitive,slopes,faces,phi,areas,i,stencil,Val(3),Val(R),Val(M))
end

function _rmhd_partition_owned_transport_rates!(transport::RMHDStageTransport{T},
    state::RMHDStructuredStageState{T},model,geometry,spacing,dimension::Val{D};
    boundary=nothing,stats=nothing,riemann::Symbol=:hll,velocity_reconstruction::Symbol=:velocity,
    spatial_order::Int=2) where {T,D}
    if spatial_order == 5
        return _rmhd_weno5_transport_rates!(
            transport, state, model, geometry, spacing, dimension;
            boundary, stats, riemann, velocity_reconstruction, partitioned=true)
    end
    spatial_order == 2 || throw(ArgumentError("partitioned RMHD transport supports spatial_order 2 or 5"))
    if riemann===:hlld
        if velocity_reconstruction===:four_velocity
            return _rmhd_partition_owned_transport_rates_impl!(transport,state,model,geometry,spacing,dimension,boundary,stats,Val(:hlld),Val(:four_velocity))
        else
            return _rmhd_partition_owned_transport_rates_impl!(transport,state,model,geometry,spacing,dimension,boundary,stats,Val(:hlld),Val(:velocity))
        end
    elseif velocity_reconstruction===:four_velocity
        return _rmhd_partition_owned_transport_rates_impl!(transport,state,model,geometry,spacing,dimension,boundary,stats,Val(:hll),Val(:four_velocity))
    else
        return _rmhd_partition_owned_transport_rates_impl!(transport,state,model,geometry,spacing,dimension,boundary,stats,Val(:hll),Val(:velocity))
    end
end

function _rmhd_partition_owned_transport_rates_impl!(transport::RMHDStageTransport{T},
    state::RMHDStructuredStageState{T},model,geometry,spacing,::Val{1},boundary,stats,::Val{R},::Val{M}) where {T,R,M}
    foreach(buffer -> fill!(buffer,zero(T)),(transport.fluxes...,transport.edges...))
    j=k=NG+1
    halo=STRUCTURED_FLUX_TANGENTIAL_HALO
    primitive=[SVector{8,T}(ntuple(c -> state.primitive[i,j,k,c],8)) for i in axes(state.U,1)]
    reconstructed=_rmhd_partition_muscl(model,primitive,:outflow,Val(M))
    normals=ntuple(a -> SVector{3,T}(ntuple(d -> T(a==d),3)),3)
    apply_hi_x = boundary===nothing ? false : boundary.apply_hi[1]
    nx=geometry.dimensions[1]
    maximum_speed=zero(T)
    for a in 1:3, i in 1:(a==1 ? nx+Int(apply_hi_x) : nx)
        p=i+NG
        left,right=a==1 ? (reconstructed.upper_faces[p-1],reconstructed.lower_faces[p]) :
            (primitive[p],primitive[p])
        area=geometry.metrics[4(a-1)+1][p,j,k]
        face=_rmhd_partition_face_1d(model,left,right,normals[a],area,state.faces[a][p,j,k],Val(R))
        at=(i+(a==1 ? 0 : halo),1+(a==2 ? 0 : halo),1+(a==3 ? 0 : halo))
        transport.fluxes[a][at...,:].=face.slots
        if a==1
            maximum_speed=max(maximum_speed,-face.wave_left,face.wave_right)
            for tangent in 2:3
                emf=ct_project_face_flux_to_edge_emf(face.total[6],face.total[7],face.total[8],
                    normals[1][1],normals[1][2],normals[1][3],
                    normals[tangent][1],normals[tangent][2],normals[tangent][3],area,face.normal_emf)
                transport.edges[tangent][i,1,1]=emf*spacing[tangent]
            end
        end
    end
    boundary!==nothing && rmhd_zero_conducting_wall_edges!(transport,geometry.dimensions,boundary)
    if stats!==nothing
        theta_view=@view(reconstructed.theta[(NG+1):(NG+nx)])
        hasproperty(stats,:minimum) && (stats.minimum[]=min(stats.minimum[],minimum(theta_view)))
        hasproperty(stats,:limited) && (stats.limited[]+=count(<(one(T)),theta_view))
    end
    return (maximum_speed/spacing[1],)
end

function _rmhd_partition_owned_transport_rates_impl!(transport::RMHDStageTransport{T},
    state::RMHDStructuredStageState{T},model,geometry,spacing,dimension::Val{D},boundary,stats,::Val{R},::Val{M}) where {T,D,R,M}
    cells=geometry.dimensions
    offset=CartesianIndex(NG,NG,NG)
    owned=map(n -> NG+1:NG+n,cells)
    apply_hi=boundary===nothing ? (false,false,false) : boundary.apply_hi
    primitive=[SVector{8,T}(ntuple(c -> state.primitive[i,c],8))
        for i in CartesianIndices(size(state.U)[1:3])]
    slopes=Array{NTuple{3,SVector{8,T}},3}(undef,size(primitive))
    min_theta=one(T)
    limited=0
    for i in CartesianIndices(ntuple(d -> (first(owned[d])-1):(last(owned[d])+Int(d<=D && apply_hi[d])),3))
        sx,sy,sz,th=_rmhd_partition_slopes(model,primitive,i,RMHDPartitionStencil(),dimension,Val(M))
        slopes[i]=(sx,sy,sz)
        if all(d -> first(owned[d])<=i[d]<=last(owned[d]),1:3)
            min_theta=min(min_theta,th)
            th<one(T) && (limited+=1)
        end
    end
    origin=CartesianIndex(NG+1,NG+1,NG+1)
    areas=ntuple(a -> geometry.metrics[4(a-1)+1][origin],3)
    axes_v=(Val(1),Val(2),Val(3))
    faces=ntuple(Val(D)) do a
        _rmhd_partition_face_cache(model,primitive,slopes,state.faces[a],areas[a],owned,RMHDPartitionStencil(),axes_v[a],apply_hi,Val(R),Val(M))
    end
    foreach(buffer -> fill!(buffer,zero(T)),(transport.fluxes...,transport.edges...))
    for a in 1:D
        shift=CartesianIndex(ntuple(d -> d==a ? 0 : STRUCTURED_FLUX_TANGENTIAL_HALO,3))
        f_box=CartesianIndices(ntuple(d -> d==a ? (1:(cells[d]+Int(apply_hi[d]))) : (1:cells[d]),3))
        for i in f_box,c in 1:8
            transport.fluxes[a][i+shift,c]=faces[a][i+offset].flux[c]*areas[a]
        end
    end
    bounds=MVector{3,T}(zero(T),zero(T),zero(T))
    planar_rate=zero(T)
    for a in 1:3
        j,k=mod1(a+1,3),mod1(a+2,3)
        e_box=CartesianIndices(ntuple(d -> 1:(cells[d]+Int(d!=a && apply_hi[d])),3))
        for i in e_box
            value,speed_j,speed_k=_rmhd_partition_edge(model,primitive,slopes,faces,state.faces,areas,
                i+offset,RMHDPartitionStencil(),axes_v[a],dimension,Val(R),Val(M))
            transport.edges[a][i]=value*spacing[a]
            bounds[j]=max(bounds[j],speed_j)
            bounds[k]=max(bounds[k],speed_k)
            if D==2 && a==3
                planar_rate=max(planar_rate,speed_j/spacing[j]+speed_k/spacing[k])
            end
        end
    end
    boundary!==nothing && rmhd_zero_conducting_wall_edges!(transport,cells,boundary)
    if stats!==nothing
        hasproperty(stats,:minimum) && (stats.minimum[]=min(stats.minimum[],min_theta))
        hasproperty(stats,:limited) && (stats.limited[]+=limited)
    end
    return D==2 ? (planar_rate,) : (bounds[1]/spacing[1],bounds[2]/spacing[2],bounds[3]/spacing[3])
end

_rmhd_partition_owned_transport!(transport::RMHDStageTransport{T},
    state::RMHDStructuredStageState{T},model,geometry,spacing,dimension::Val{D};kwargs...) where {T,D} =
    sum(_rmhd_partition_owned_transport_rates!(transport,state,model,geometry,spacing,dimension;kwargs...))
