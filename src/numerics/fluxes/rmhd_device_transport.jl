const _RMHD_DEVICE_THREADS=(32,4,2)
const _RMHD_DEVICE_RATE_SLOTS=256

function _rmhd_device_threads(extent)
    extent[2]==1 && extent[3]==1 && return (256,1,1)
    extent[3]==1 && return (32,8,1)
    return _RMHD_DEVICE_THREADS
end

function _rmhd_device_heavy_threads(extent)
    extent[2]==1 && extent[3]==1 && return (256,1,1)
    return _RMHD_DEV_MODE === :rocm ? (64,2,1) : (32,4,1)
end

struct RMHDDeviceTransport{P,S,Th,F,R,M,I,EP,ER,EO,L,W}
    primitive::P
    slopes::S
    theta::Th
    faces::F
    rates::R
    summary::M
    status::I
    edge_pairs::EP
    edge_rates::ER
    edge_ok::EO
    cleared::Base.RefValue{Bool}
    lease::L
    weno5::W
end
const RMHDCUDATransport = RMHDDeviceTransport
const RMHDROCmTransport = RMHDDeviceTransport

function allocate_rmhd_device_transport!(workspace::RMHDDeviceWorkspace{Simflow.RMHDDeviceLayout{D}};
    spatial_order::Int=2) where {D}
    args=rmhd_device_kernel_parameters(workspace)
    args.layout.ghost==NG && args.layout.tangential_halo==STRUCTURED_FLUX_TANGENTIAL_HALO ||
        throw(ArgumentError("RMHD $_RMHD_DEV_LABEL runtime and workspace stencils differ"))
    spatial_order in (2, 5) || throw(ArgumentError("RMHD $_RMHD_DEV_LABEL transport supports spatial_order 2 or 5"))
    spatial_order == 5 && NG < 3 && throw(ArgumentError("RMHD $_RMHD_DEV_LABEL WENO5-Z transport requires NG >= 3"))
    T=eltype(args.state.U)
    padded=size(args.state.U)[1:3]
    face_dims=size(args.state.faces[1])
    cells=Int.(args.layout.cells)
    lease=workspace.lease
    primitive=_rmhd_device_buffer!(lease,SVector{8,T},padded)
    slopes=_rmhd_device_buffer!(lease,NTuple{3,SVector{8,T}},padded)
    theta=_rmhd_device_buffer!(lease,T,cells)
    faces=ntuple(_ -> _rmhd_device_buffer!(lease,_RMHDPartitionFace{T},padded),Val(D==1 ? 0 : D))
    n_rates=D==3 ? 3 : 1
    rates=ntuple(_ -> _rmhd_device_buffer!(lease,T,cells),Val(n_rates))
    summary=_rmhd_device_buffer!(lease,T,(_RMHD_DEVICE_RATE_SLOTS,n_rates+2))
    status=_rmhd_device_buffer!(lease,Int32,(1,))
    edge_shape=ntuple(d -> cells[d]+1,3)
    edge_pairs=D==3 ? _rmhd_device_buffer!(lease,T,(edge_shape...,4)) : _rmhd_device_buffer!(lease,T,(1,1,1,1))
    edge_rates=D==3 ? ntuple(_ -> _rmhd_device_buffer!(lease,T,edge_shape),Val(3)) : ()
    edge_ok=D==3 ? _rmhd_device_buffer!(lease,Int8,edge_shape) : _rmhd_device_buffer!(lease,Int8,(1,1,1))
    weno5=spatial_order == 5 ? _allocate_rmhd_device_weno5_scratch!(lease,T,cells,padded,face_dims,Val(D)) : nothing
    return RMHDDeviceTransport(primitive,slopes,theta,faces,rates,summary,status,edge_pairs,edge_rates,edge_ok,Ref(false),lease,weno5)
end
const allocate_rmhd_cuda_transport! = allocate_rmhd_device_transport!
const allocate_rmhd_rocm_transport! = allocate_rmhd_device_transport!

@inline function _rmhd_device_index(extent)
    i=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    j=(blockIdx().y-Int32(1))*blockDim().y+threadIdx().y
    k=(blockIdx().z-Int32(1))*blockDim().z+threadIdx().z
    (i>extent[1] || j>extent[2] || k>extent[3]) && return nothing
    return CartesianIndex(i,j,k)
end

function _rmhd_device_pack_primitive!(primitive,q,status,extent)
    i=_rmhd_device_index(extent)
    i===nothing && return
    if i==CartesianIndex(1,1,1)
        @inbounds status[1]=Int32(0)
    end
    @inbounds primitive[i]=SVector(ntuple(c -> q[i,c],Val(8)))
    return
end

@inline _rmhd_nan_max(a::T,b::T) where {T} =
    (isnan(a) || isnan(b)) ? T(NaN) : max(a,b)

@inline function _rmhd_device_nan_slopes(::Type{T}) where {T}
    nan8=RelativisticHydro._rmhd_nan_svector(SVector{8,T})
    return nan8,nan8,nan8
end

@inline function _rmhd_device_nan_face(::Type{T}) where {T}
    return (; flux=RelativisticHydro._rmhd_nan_svector(SVector{8,T}),
        lower_speed=T(NaN),upper_speed=T(NaN),normal_field=T(NaN))
end

@inline function _rmhd_device_reconstruct_state(center::SVector{8,T},delta::SVector{8,T},::Val{M}) where {T,M}
    @static if isdefined(RelativisticHydro,:_rmhd_reconstruct_primitive_nothrow)
        if M===:four_velocity
            return RelativisticHydro._rmhd_reconstruct_primitive_nothrow(center,delta,Val(M))
        end
    end
    return center+delta
end

@inline function _rmhd_device_face_riemann(model::RelativisticHydro.GammaLawRMHD{T},
    left::SVector{8,T},right::SVector{8,T},normal::SVector{3,T},::Val{R}) where {T,R}
    @static if isdefined(RelativisticHydro,:_rmhd_hlld_face_nothrow)
        if R===:hlld
            return RelativisticHydro._rmhd_hlld_face_nothrow(model,left,right,normal)
        end
    end
    return RelativisticHydro._rmhd_hll_face_nothrow(model,left,right,normal)
end

@inline function _rmhd_device_axis_face_riemann(model::RelativisticHydro.GammaLawRMHD{T},
    left::SVector{8,T},right::SVector{8,T},axis::Val{A},::Val{R}) where {T,A,R}
    @static if isdefined(RelativisticHydro,:_rmhd_hlld_axis_face_nothrow)
        if R===:hlld
            return RelativisticHydro._rmhd_hlld_axis_face_nothrow(model,left,right,axis)
        end
    end
    normal=SVector{3,T}(ntuple(d -> T(d==A),Val(3)))
    return _rmhd_device_face_riemann(model,left,right,normal,Val(R))
end

@inline function _rmhd_device_uct_riemann(model,corners,j_bottom,j_top,k_left,k_right,jump_k,jump_j,::Val{J},::Val{K},::Val{R}) where {J,K,R}
    @static if isdefined(RelativisticHydro,:_uct_hlld_electric_nothrow)
        if R===:hlld
            return RelativisticHydro._uct_hlld_electric_nothrow(model,corners,j_bottom,j_top,k_left,k_right,jump_k,jump_j,Val(J),Val(K))
        end
    end
    return RelativisticHydro._uct_hll_electric_nothrow(model,corners,j_bottom,j_top,k_left,k_right,jump_k,jump_j,Val(J),Val(K))
end

@inline function _rmhd_device_slopes_theta(model::RelativisticHydro.GammaLawRMHD{T},primitive,i,stencil,::Val{1},::Val{M}=Val(:velocity)) where {T,M}
    center=@inbounds primitive[i]
    prev_x=@inbounds primitive[i-CartesianIndex(1,0,0)]
    next_x=@inbounds primitive[i+CartesianIndex(1,0,0)]
    slope,th = @static if isdefined(RelativisticHydro,:_rmhd_raw_axis_slope_nothrow)
        if M===:four_velocity
            RelativisticHydro._rmhd_line_slope_nothrow(model,center,prev_x,next_x,Val(M))
        else
            RelativisticHydro._rmhd_line_slope_nothrow(model,center,prev_x,next_x)
        end
    else
        RelativisticHydro._rmhd_line_slope_nothrow(model,center,prev_x,next_x)
    end
    (isfinite(th) && all(isfinite,slope)) || return (_rmhd_device_nan_slopes(T),T(NaN))
    return (slope,zero(slope),zero(slope)),th
end

@inline function _rmhd_device_slopes_theta(model::RelativisticHydro.GammaLawRMHD{T},primitive,i,stencil,::Val{2},::Val{M}=Val(:velocity)) where {T,M}
    center=@inbounds primitive[i]
    RelativisticHydro.primitive_is_admissible(model,center) || return (_rmhd_device_nan_slopes(T),T(NaN))
    x,y,theta = @static if isdefined(RelativisticHydro,:_rmhd_raw_axis_slope_from_u4_nothrow)
        if M===:four_velocity
            c4=RelativisticHydro._rmhd_primitive_to_four_velocity(center)
            sx=RelativisticHydro._rmhd_raw_axis_slope_from_u4_nothrow(c4,@inbounds(primitive[i-CartesianIndex(1,0,0)]),@inbounds(primitive[i+CartesianIndex(1,0,0)]))
            sy=RelativisticHydro._rmhd_raw_axis_slope_from_u4_nothrow(c4,@inbounds(primitive[i-CartesianIndex(0,1,0)]),@inbounds(primitive[i+CartesianIndex(0,1,0)]))
            RelativisticHydro._ct_limited_slopes_nothrow(model,center,sx,sy,Val(M))
        else
            sx=_rmhd_volume_raw_slope(primitive,center,i,stencil,1)
            sy=_rmhd_volume_raw_slope(primitive,center,i,stencil,2)
            RelativisticHydro._ct_limited_slopes_nothrow(model,center,sx,sy)
        end
    else
        sx=_rmhd_volume_raw_slope(primitive,center,i,stencil,1)
        sy=_rmhd_volume_raw_slope(primitive,center,i,stencil,2)
        RelativisticHydro._ct_limited_slopes_nothrow(model,center,sx,sy)
    end
    (isfinite(theta) && all(isfinite,x) && all(isfinite,y)) || return (_rmhd_device_nan_slopes(T),T(NaN))
    return (x,y,zero(center)),theta
end

@inline function _rmhd_device_slopes_theta(model::RelativisticHydro.GammaLawRMHD{T},primitive,i,stencil,::Val{3},::Val{M}=Val(:velocity)) where {T,M}
    center=@inbounds primitive[i]
    RelativisticHydro.primitive_is_admissible(model,center) || return (_rmhd_device_nan_slopes(T),T(NaN))
    @static if isdefined(RelativisticHydro,:_ct_limited_slopes_3d_nothrow) &&
            isdefined(RelativisticHydro,:_rmhd_raw_axis_slope_from_u4_nothrow)
        if M===:four_velocity
            c4=RelativisticHydro._rmhd_primitive_to_four_velocity(center)
            rx=RelativisticHydro._rmhd_raw_axis_slope_from_u4_nothrow(c4,@inbounds(primitive[i-CartesianIndex(1,0,0)]),@inbounds(primitive[i+CartesianIndex(1,0,0)]))
            ry=RelativisticHydro._rmhd_raw_axis_slope_from_u4_nothrow(c4,@inbounds(primitive[i-CartesianIndex(0,1,0)]),@inbounds(primitive[i+CartesianIndex(0,1,0)]))
            rz=RelativisticHydro._rmhd_raw_axis_slope_from_u4_nothrow(c4,@inbounds(primitive[i-CartesianIndex(0,0,1)]),@inbounds(primitive[i+CartesianIndex(0,0,1)]))
            sx,sy,sz,th=RelativisticHydro._ct_limited_slopes_3d_nothrow(model,center,rx,ry,rz,Val(M))
            (isfinite(th) && all(isfinite,sx) && all(isfinite,sy) && all(isfinite,sz)) || return (_rmhd_device_nan_slopes(T),T(NaN))
            return (sx,sy,sz),th
        end
    end
    rx=_rmhd_volume_raw_slope(primitive,center,i,stencil,1)
    ry=_rmhd_volume_raw_slope(primitive,center,i,stencil,2)
    rz=_rmhd_volume_raw_slope(primitive,center,i,stencil,3)
    (all(isfinite,rx) && all(isfinite,ry) && all(isfinite,rz)) || return (_rmhd_device_nan_slopes(T),T(NaN))
    th=one(T)
    uc=zero(SVector{3,T})
    for _ in 1:64
        if RelativisticHydro._ct_volume_corners_admissible(model,center,uc,rx,ry,rz,th,Val(:velocity))
            return (th*rx,th*ry,th*rz),th
        end
        th/=T(2)
    end
    return (zero(rx),zero(ry),zero(rz)),zero(T)
end

@inline _rmhd_device_slopes(model::RelativisticHydro.GammaLawRMHD{T},primitive,i,stencil,
    dimension::Val{D},vel_mode::Val{M}=Val(:velocity)) where {T,D,M} =
    first(_rmhd_device_slopes_theta(model,primitive,i,stencil,dimension,vel_mode))

@inline function _rmhd_device_volume_face_nothrow(model::RelativisticHydro.GammaLawRMHD{T},
    primitive,slopes,phi,area,cell,cells,axis::Val{A},::Val{R}=Val(:hll),::Val{M}=Val(:velocity)) where {T,A,R,M}
    phi_val=@inbounds phi[cell]
    (isfinite(area) && area > zero(T) && isfinite(phi_val)) || return _rmhd_device_nan_face(T)
    previous=_rmhd_volume_neighbor(cell,A,-1,cells)
    magnetic=phi_val/area
    isfinite(magnetic) || return _rmhd_device_nan_face(T)
    left=@inbounds setindex(_rmhd_device_reconstruct_state(primitive[previous],slopes[previous][A]/T(2),Val(M)),magnetic,5+A)
    right=@inbounds setindex(_rmhd_device_reconstruct_state(primitive[cell],-slopes[cell][A]/T(2),Val(M)),magnetic,5+A)
    face=_rmhd_device_axis_face_riemann(model,left,right,axis,Val(R))
    return (; face...,normal_field=magnetic)
end

@inline function _rmhd_device_volume_edge_nothrow(model::RelativisticHydro.GammaLawRMHD{T},
    primitive,slopes,faces,phi,areas,cell,cells,::Val{A},::Val{R}=Val(:hll),::Val{M}=Val(:velocity)) where {T,A,R,M}
    j,k=mod1(A+1,3),mod1(A+2,3)
    (isfinite(areas[j]) && areas[j] > zero(T) && isfinite(areas[k]) && areas[k] > zero(T)) ||
        return T(NaN),T(NaN),T(NaN)
    left=_rmhd_volume_neighbor(cell,j,-1,cells)
    bottom=_rmhd_volume_neighbor(cell,k,-1,cells)
    bottom_left=_rmhd_volume_neighbor(bottom,j,-1,cells)
    j_bottom,j_top=faces[j][bottom],faces[j][cell]
    k_left,k_right=faces[k][left],faces[k][cell]
    bottom_j=j_bottom.normal_field+_rmhd_volume_transverse_field(phi[j],areas[j],bottom,Val(k),cells)/T(2)
    top_j=j_top.normal_field-_rmhd_volume_transverse_field(phi[j],areas[j],cell,Val(k),cells)/T(2)
    left_k=k_left.normal_field+_rmhd_volume_transverse_field(phi[k],areas[k],left,Val(j),cells)/T(2)
    right_k=k_right.normal_field-_rmhd_volume_transverse_field(phi[k],areas[k],cell,Val(j),cells)/T(2)
    corner(index,sj,sk,bj,bk)=setindex(setindex(
        _rmhd_device_reconstruct_state(primitive[index],(sj*slopes[index][j]+sk*slopes[index][k])/T(2),Val(M)),
        bj,5+j),bk,5+k)
    corners=(corner(bottom_left,1,1,bottom_j,left_k),corner(bottom,-1,1,bottom_j,right_k),
        corner(left,1,-1,top_j,left_k),corner(cell,-1,-1,top_j,right_k))
    return _rmhd_device_uct_riemann(model,corners,j_bottom,j_top,k_left,k_right,
        right_k-left_k,top_j-bottom_j,Val(j),Val(k),Val(R))
end

@inline function _rmhd_device_partition_edge_nothrow(model::RelativisticHydro.GammaLawRMHD{T},
    primitive,slopes,faces,phi,areas,cell,stencil,axis::Val{A},::Val{3},::Val{R}=Val(:hll),::Val{M}=Val(:velocity)) where {T,A,R,M}
    return _rmhd_device_volume_edge_nothrow(model,primitive,slopes,faces,phi,areas,cell,stencil,axis,Val(R),Val(M))
end

@inline function _rmhd_device_partition_edge_nothrow(model::RelativisticHydro.GammaLawRMHD{T},
    primitive,slopes,faces,phi,areas,cell,stencil,::Val{A},::Val{2},::Val{R}=Val(:hll),::Val{M}=Val(:velocity)) where {T,A,R,M}
    A==1 && return (-faces[2][cell].flux[8],zero(T),zero(T))
    A==2 && return (faces[1][cell].flux[8],zero(T),zero(T))
    return _rmhd_device_volume_edge_nothrow(model,primitive,slopes,faces,phi,areas,cell,stencil,Val(3),Val(R),Val(M))
end

@inline function _rmhd_device_line_face_nothrow(model::RelativisticHydro.GammaLawRMHD{T},
    left::SVector{8,T},right::SVector{8,T},normal::SVector{3,T},area::T,magnetic_flux::T,::Val{R}=Val(:hll)) where {T,R}
    nan8=RelativisticHydro._rmhd_nan_svector(SVector{8,T})
    nan_result=(; total=nan8,wave_left=T(NaN),wave_right=T(NaN),normal_emf=T(NaN))
    (all(isfinite,normal) && abs(sum(abs2,normal)-one(T)) <= T(32)*eps(T) &&
     isfinite(area) && area > zero(T) && isfinite(magnetic_flux) &&
     RelativisticHydro.primitive_is_admissible(model,left) &&
     RelativisticHydro.primitive_is_admissible(model,right)) || return nan_result
    normal_field=magnetic_flux/area
    isfinite(normal_field) || return nan_result
    left_mag=ct_constrain_face_flux(left[6],left[7],left[8],one(T),normal[1],normal[2],normal[3],normal_field)
    right_mag=ct_constrain_face_flux(right[6],right[7],right[8],one(T),normal[1],normal[2],normal[3],normal_field)
    left_face=SVector{8,T}(left[1],left[2],left[3],left[4],left[5],left_mag...)
    right_face=SVector{8,T}(right[1],right[2],right[3],right[4],right[5],right_mag...)
    hll=_rmhd_device_face_riemann(model,left_face,right_face,normal,Val(R))
    em_left=RelativisticHydro._rmhd_electromagnetic_nothrow(model,left_face)
    em_right=RelativisticHydro._rmhd_electromagnetic_nothrow(model,right_face)
    total=hll.flux*area
    normal_emf=dot((em_left.electric+em_right.electric)/T(2),normal)
    (all(isfinite,total) && isfinite(normal_emf) &&
     isfinite(hll.lower_speed) && isfinite(hll.upper_speed)) || return nan_result
    return (; total,wave_left=hll.lower_speed,wave_right=hll.upper_speed,normal_emf)
end

function _rmhd_device_reconstruct!(slopes,theta,model,primitive,cells,extent,dimension::Val{D},vel_mode) where {D}
    local_index=_rmhd_device_index(extent)
    local_index===nothing && return
    i=local_index+CartesianIndex(1<=D ? NG-1 : NG, 2<=D ? NG-1 : NG, 3<=D ? NG-1 : NG)
    s,th=_rmhd_device_slopes_theta(model,primitive,i,RMHDPartitionStencil(),dimension,vel_mode)
    @inbounds slopes[i]=s
    in_theta = (1<=D ? (2<=local_index[1]<=cells[1]+1) : true) &&
               (2<=D ? (2<=local_index[2]<=cells[2]+1) : true) &&
               (3<=D ? (2<=local_index[3]<=cells[3]+1) : true)
    if in_theta
        @inbounds theta[local_index-CartesianIndex(1<=D ? 1 : 0, 2<=D ? 1 : 0, 3<=D ? 1 : 0)]=th
    end
    return
end

function _rmhd_device_hll_faces!(cache,model,primitive,slopes,phi,area,extent,axis::Val{A},dimension::Val{D},riemann,vel_mode) where {A,D}
    local_index=_rmhd_device_index(extent)
    local_index===nothing && return
    i=local_index+CartesianIndex(
        (1==A || 1>D) ? NG : NG-1,
        (2==A || 2>D) ? NG : NG-1,
        (3==A || 3>D) ? NG : NG-1)
    @inbounds cache[i]=_rmhd_device_volume_face_nothrow(model,primitive,slopes,phi,area,i,RMHDPartitionStencil(),axis,riemann,vel_mode)
    return
end

@inline function _rmhd_device_store_flux!(output,flux,i,::Val{A}) where {A}
    h=STRUCTURED_FLUX_TANGENTIAL_HALO
    shift=CartesianIndex(1==A ? 0 : h, 2==A ? 0 : h, 3==A ? 0 : h)
    target=i+shift
    @inbounds for c in 1:8; output[target,c]=flux[c]; end
    @inbounds output[target,9]=zero(eltype(output))
    return nothing
end

function _rmhd_device_apply_faces!(output,cache,status,area,extent,axis)
    i=_rmhd_device_index(extent)
    i===nothing && return
    value=@inbounds cache[i+CartesianIndex(NG,NG,NG)].flux*area
    all(isfinite,value) || (@inbounds status[1]=Int32(1))
    _rmhd_device_store_flux!(output,value,i,axis)
    return
end

@inline function _rmhd_device_edges(model,primitive,slopes,faces,phi,areas,i,spacing,dimension,riemann,vel_mode)
    stencil=RMHDPartitionStencil()
    x,sxy,sxz=_rmhd_device_partition_edge_nothrow(model,primitive,slopes,faces,phi,areas,i,stencil,Val(1),dimension,riemann,vel_mode)
    y,syz,syx=_rmhd_device_partition_edge_nothrow(model,primitive,slopes,faces,phi,areas,i,stencil,Val(2),dimension,riemann,vel_mode)
    z,szx,szy=_rmhd_device_partition_edge_nothrow(model,primitive,slopes,faces,phi,areas,i,stencil,Val(3),dimension,riemann,vel_mode)
    return (x*spacing[1],y*spacing[2],z*spacing[3]),(_rmhd_nan_max(syx,szx),_rmhd_nan_max(sxy,szy),_rmhd_nan_max(sxz,syz))
end

@inline function _rmhd_device_write_edge!(edges,model,primitive,slopes,faces,phi,areas,spacing,
    local_index,dimension,riemann,vel_mode)
    i=local_index+CartesianIndex(NG,NG,NG)
    electric,speed=_rmhd_device_edges(model,primitive,slopes,faces,phi,areas,i,spacing,dimension,riemann,vel_mode)
    @inbounds begin
        edges[1][local_index]=electric[1]
        edges[2][local_index]=electric[2]
        edges[3][local_index]=electric[3]
    end
    return all(isfinite,electric) && all(isfinite,speed),speed
end

function _rmhd_device_apply_edges!(edges,rates,model,primitive,slopes,faces,phi,areas,spacing,extent,
    apply_hi::NTuple{3,Bool},dimension::Val{D},riemann,vel_mode) where {D}
    local_index=_rmhd_device_index(extent)
    local_index===nothing && return
    T=eltype(rates[1])
    ix,iy,iz=Tuple(local_index)
    hx=apply_hi[1] && ix==extent[1]
    hy=apply_hi[2] && iy==extent[2]
    hz=D==3 && apply_hi[3] && iz==extent[3]
    ok=true
    speed=(zero(T),zero(T),zero(T))
    first_edge=true
    for dz_i in 0:Int(hz), dy_i in 0:Int(hy), dx_i in 0:Int(hx)
        idx2=CartesianIndex(ix+dx_i,iy+dy_i,iz+dz_i)
        ok2,sp2=_rmhd_device_write_edge!(edges,model,primitive,slopes,faces,phi,areas,spacing,
            idx2,dimension,riemann,vel_mode)
        ok=ok && ok2
        speed = first_edge ? sp2 :
            (_rmhd_nan_max(speed[1],sp2[1]),_rmhd_nan_max(speed[2],sp2[2]),_rmhd_nan_max(speed[3],sp2[3]))
        first_edge=false
    end
    if D==2
        @inbounds rates[1][local_index]=ok ? (speed[1]/spacing[1]+speed[2]/spacing[2]) : T(NaN)
    else
        @inbounds begin
            rates[1][local_index]=ok ? speed[1]/spacing[1] : T(NaN)
            rates[2][local_index]=ok ? speed[2]/spacing[2] : T(NaN)
            rates[3][local_index]=ok ? speed[3]/spacing[3] : T(NaN)
        end
    end
    return
end

@inline function _rmhd_edge_corner_state(
    primitive,
    slopes,
    index::CartesianIndex{3},
    ::Val{J},
    ::Val{K},
    sj::Int,
    sk::Int,
    bj::T,
    bk::T,
    vel_mode::Val{M},
) where {T,J,K,M}
    sl=@inbounds slopes[index]
    delta=(T(sj)*sl[J]+T(sk)*sl[K])/T(2)
    q=@inbounds primitive[index]
    st=_rmhd_device_reconstruct_state(q,delta,vel_mode)
    return setindex(setindex(st,bj,5+J),bk,5+K)
end

function _rmhd_device_edge_hlld_pair_axis!(
    edge_pairs,
    model::RelativisticHydro.GammaLawRMHD{T},
    primitive,
    slopes,
    face_j,
    face_k,
    phi_j,
    phi_k,
    area_j::T,
    area_k::T,
    extent::NTuple{3,Int},
    bz_one::Int32,
    ::Val{A},
    ::Val{DirSlot},
    vel_mode::Val{M},
) where {T,A,DirSlot,M}
    sub_pair=(blockIdx().z-Int32(1))÷bz_one
    bz=(blockIdx().z-Int32(1))%bz_one+Int32(1)
    ix=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    iy=(blockIdx().y-Int32(1))*blockDim().y+threadIdx().y
    iz=(bz-Int32(1))*blockDim().z+threadIdx().z
    (ix>extent[1] || iy>extent[2] || iz>extent[3]) && return

    J=mod1(A+1,3)
    K=mod1(A+2,3)
    if !(isfinite(area_j) && area_j>zero(T) && isfinite(area_k) && area_k>zero(T))
        slot=DirSlot==1 ? (sub_pair==Int32(0) ? 1 : 2) : (sub_pair==Int32(0) ? 3 : 4)
        @inbounds edge_pairs[ix,iy,iz,slot]=T(NaN)
        return
    end

    stencil=RMHDPartitionStencil()
    cell=CartesianIndex(ix+NG,iy+NG,iz+NG)
    step_j=CartesianIndex(1==J ? 1 : 0, 2==J ? 1 : 0, 3==J ? 1 : 0)
    step_k=CartesianIndex(1==K ? 1 : 0, 2==K ? 1 : 0, 3==K ? 1 : 0)
    left=cell-step_j
    bottom=cell-step_k
    bottom_left=bottom-step_j

    if DirSlot==1
        left_k=@inbounds(face_k[left].normal_field)+_rmhd_volume_transverse_field(phi_k,area_k,left,Val(J),stencil)/T(2)
        right_k=@inbounds(face_k[cell].normal_field)-_rmhd_volume_transverse_field(phi_k,area_k,cell,Val(J),stencil)/T(2)
        sL,sR = if sub_pair==Int32(0)
            bottom_j=@inbounds(face_j[bottom].normal_field)+_rmhd_volume_transverse_field(phi_j,area_j,bottom,Val(K),stencil)/T(2)
            (_rmhd_edge_corner_state(primitive,slopes,bottom_left,Val(J),Val(K),1,1,bottom_j,left_k,vel_mode),
             _rmhd_edge_corner_state(primitive,slopes,bottom,Val(J),Val(K),-1,1,bottom_j,right_k,vel_mode))
        else
            top_j=@inbounds(face_j[cell].normal_field)-_rmhd_volume_transverse_field(phi_j,area_j,cell,Val(K),stencil)/T(2)
            (_rmhd_edge_corner_state(primitive,slopes,left,Val(J),Val(K),1,-1,top_j,left_k,vel_mode),
             _rmhd_edge_corner_state(primitive,slopes,cell,Val(J),Val(K),-1,-1,top_j,right_k,vel_mode))
        end
        val=-RelativisticHydro._rmhd_hlld_axis_induction_nothrow(model,sL,sR,Val(J),Val(K))
        @inbounds edge_pairs[ix,iy,iz,sub_pair==Int32(0) ? 1 : 2]=val
    else
        bottom_j=@inbounds(face_j[bottom].normal_field)+_rmhd_volume_transverse_field(phi_j,area_j,bottom,Val(K),stencil)/T(2)
        top_j=@inbounds(face_j[cell].normal_field)-_rmhd_volume_transverse_field(phi_j,area_j,cell,Val(K),stencil)/T(2)
        sL,sR = if sub_pair==Int32(0)
            left_k=@inbounds(face_k[left].normal_field)+_rmhd_volume_transverse_field(phi_k,area_k,left,Val(J),stencil)/T(2)
            (_rmhd_edge_corner_state(primitive,slopes,bottom_left,Val(J),Val(K),1,1,bottom_j,left_k,vel_mode),
             _rmhd_edge_corner_state(primitive,slopes,left,Val(J),Val(K),1,-1,top_j,left_k,vel_mode))
        else
            right_k=@inbounds(face_k[cell].normal_field)-_rmhd_volume_transverse_field(phi_k,area_k,cell,Val(J),stencil)/T(2)
            (_rmhd_edge_corner_state(primitive,slopes,bottom,Val(J),Val(K),-1,1,bottom_j,right_k,vel_mode),
             _rmhd_edge_corner_state(primitive,slopes,cell,Val(J),Val(K),-1,-1,top_j,right_k,vel_mode))
        end
        val=RelativisticHydro._rmhd_hlld_axis_induction_nothrow(model,sL,sR,Val(K),Val(J))
        @inbounds edge_pairs[ix,iy,iz,sub_pair==Int32(0) ? 3 : 4]=val
    end
    return
end

function _rmhd_device_combine_edge_axis!(
    edge_a,
    edge_ok,
    rate_j,
    rate_k,
    edge_pairs,
    model::RelativisticHydro.GammaLawRMHD{T},
    primitive,
    slopes,
    face_j,
    face_k,
    phi_j,
    phi_k,
    area_j::T,
    area_k::T,
    spacing_a::T,
    extent::NTuple{3,Int},
    ::Val{A},
    vel_mode::Val{M},
) where {T,A,M}
    local_index=_rmhd_device_index(extent)
    local_index===nothing && return
    ix,iy,iz=Tuple(local_index)
    J=mod1(A+1,3)
    K=mod1(A+2,3)

    e_val=T(NaN)
    s_j=T(NaN)
    s_k=T(NaN)
    if isfinite(area_j) && area_j>zero(T) && isfinite(area_k) && area_k>zero(T)
        stencil=RMHDPartitionStencil()
        cell=local_index+CartesianIndex(NG,NG,NG)
        step_j=CartesianIndex(1==J ? 1 : 0, 2==J ? 1 : 0, 3==J ? 1 : 0)
        step_k=CartesianIndex(1==K ? 1 : 0, 2==K ? 1 : 0, 3==K ? 1 : 0)
        left=cell-step_j
        bottom=cell-step_k
        bottom_left=bottom-step_j

        j_bottom=@inbounds face_j[bottom]
        j_top=@inbounds face_j[cell]
        k_left=@inbounds face_k[left]
        k_right=@inbounds face_k[cell]
        bottom_j=j_bottom.normal_field+_rmhd_volume_transverse_field(phi_j,area_j,bottom,Val(K),stencil)/T(2)
        top_j=j_top.normal_field-_rmhd_volume_transverse_field(phi_j,area_j,cell,Val(K),stencil)/T(2)
        left_k=k_left.normal_field+_rmhd_volume_transverse_field(phi_k,area_k,left,Val(J),stencil)/T(2)
        right_k=k_right.normal_field-_rmhd_volume_transverse_field(phi_k,area_k,cell,Val(J),stencil)/T(2)

        c1=_rmhd_edge_corner_state(primitive,slopes,bottom_left,Val(J),Val(K),1,1,bottom_j,left_k,vel_mode)
        c2=_rmhd_edge_corner_state(primitive,slopes,bottom,Val(J),Val(K),-1,1,bottom_j,right_k,vel_mode)
        c3=_rmhd_edge_corner_state(primitive,slopes,left,Val(J),Val(K),1,-1,top_j,left_k,vel_mode)
        c4=_rmhd_edge_corner_state(primitive,slopes,cell,Val(J),Val(K),-1,-1,top_j,right_k,vel_mode)
        corners=(c1,c2,c3,c4)

        pj,nj,pk,nk=RelativisticHydro._uct_wave_speeds_nothrow(model,corners,j_bottom,j_top,k_left,k_right,Val(J),Val(K))
        jump_k=right_k-left_k
        jump_j=top_j-bottom_j
        exB=@inbounds edge_pairs[ix,iy,iz,1]
        exT=@inbounds edge_pairs[ix,iy,iz,2]
        eyL=@inbounds edge_pairs[ix,iy,iz,3]
        eyR=@inbounds edge_pairs[ix,iy,iz,4]
        electric=(
            c1[1+K]*c1[5+J]-c1[1+J]*c1[5+K],
            c2[1+K]*c2[5+J]-c2[1+J]*c2[5+K],
            c3[1+K]*c3[5+J]-c3[1+J]*c3[5+K],
            c4[1+K]*c4[5+J]-c4[1+J]*c4[5+K],
        )
        if isfinite(pj) && isfinite(nj) && isfinite(pk) && isfinite(nk) &&
           isfinite(jump_j) && isfinite(jump_k) && pj+nj>=zero(T) && pk+nk>=zero(T) &&
           isfinite(exB) && isfinite(exT) && isfinite(eyL) && isfinite(eyR) && all(isfinite,electric)
            val,sj_tmp,sk_tmp=RelativisticHydro._uct_hlld_combine(pj,nj,pk,nk,electric,exB,exT,eyL,eyR)
            e_val=val*spacing_a
            s_j=sj_tmp
            s_k=sk_tmp
        end
    end

    ok=isfinite(e_val) && isfinite(s_j) && isfinite(s_k)
    @inbounds begin
        edge_a[local_index]=e_val
        if A==1
            edge_ok[local_index]=ok ? Int8(1) : Int8(0)
            rate_j[local_index]=s_j
            rate_k[local_index]=s_k
        elseif A==2
            edge_ok[local_index]=(edge_ok[local_index]==Int8(1) && ok) ? Int8(1) : Int8(0)
            rate_k[local_index]=s_k
            rate_j[local_index]=_rmhd_nan_max(rate_j[local_index],s_j)
        else
            edge_ok[local_index]=(edge_ok[local_index]==Int8(1) && ok) ? Int8(1) : Int8(0)
            rate_j[local_index]=_rmhd_nan_max(rate_j[local_index],s_j)
            rate_k[local_index]=_rmhd_nan_max(rate_k[local_index],s_k)
        end
    end
    return
end

function _rmhd_device_finalize_edge_rates!(
    rate1,rate2,rate3,
    erate1,erate2,erate3,edge_ok,
    sp1::T,sp2::T,sp3::T,
    extent::NTuple{3,Int},
    apply_hi::NTuple{3,Bool},
) where {T}
    local_index=_rmhd_device_index(extent)
    local_index===nothing && return
    ix,iy,iz=Tuple(local_index)
    hx=apply_hi[1] && ix==extent[1]
    hy=apply_hi[2] && iy==extent[2]
    hz=apply_hi[3] && iz==extent[3]
    ok=true
    s1=zero(T); s2=zero(T); s3=zero(T)
    first_edge=true
    @inbounds for dz_i in 0:Int(hz), dy_i in 0:Int(hy), dx_i in 0:Int(hx)
        idx2=CartesianIndex(ix+dx_i,iy+dy_i,iz+dz_i)
        ok=ok && (edge_ok[idx2]==Int8(1))
        e1=erate1[idx2]; e2=erate2[idx2]; e3=erate3[idx2]
        if first_edge
            s1=e1; s2=e2; s3=e3
            first_edge=false
        else
            s1=_rmhd_nan_max(s1,e1)
            s2=_rmhd_nan_max(s2,e2)
            s3=_rmhd_nan_max(s3,e3)
        end
    end
    @inbounds begin
        rate1[local_index]=ok ? s1/sp1 : T(NaN)
        rate2[local_index]=ok ? s2/sp2 : T(NaN)
        rate3[local_index]=ok ? s3/sp3 : T(NaN)
    end
    return
end

function _launch_rmhd_hlld_edge_axis!(
    args,scratch,model,stage,areas,spacing,edge_extent,
    pair_threads,pair_blocks,bz_one::Int32,comb_threads,comb_blocks,
    ::Val{A},vel_mode::Val{M},
) where {A,M}
    J=mod1(A+1,3)
    K=mod1(A+2,3)
    face_j=scratch.faces[J]; face_k=scratch.faces[K]
    phi_j=stage.faces[J]; phi_k=stage.faces[K]
    area_j=areas[J]; area_k=areas[K]
    @gpu_launch threads=pair_threads blocks=pair_blocks _rmhd_device_edge_hlld_pair_axis!(
        scratch.edge_pairs,model,scratch.primitive,scratch.slopes,
        face_j,face_k,phi_j,phi_k,area_j,area_k,edge_extent,bz_one,Val(A),Val(1),vel_mode)
    @gpu_launch threads=pair_threads blocks=pair_blocks _rmhd_device_edge_hlld_pair_axis!(
        scratch.edge_pairs,model,scratch.primitive,scratch.slopes,
        face_j,face_k,phi_j,phi_k,area_j,area_k,edge_extent,bz_one,Val(A),Val(2),vel_mode)
    @gpu_launch threads=comb_threads blocks=comb_blocks _rmhd_device_combine_edge_axis!(
        args.edges[A],scratch.edge_ok,scratch.edge_rates[J],scratch.edge_rates[K],scratch.edge_pairs,
        model,scratch.primitive,scratch.slopes,face_j,face_k,phi_j,phi_k,area_j,area_k,spacing[A],
        edge_extent,Val(A),vel_mode)
    return nothing
end

@inline function _rmhd_device_write_line_face!(fluxes,edges,model,primitive,slopes,phi,areas,spacing,i,
    ::Val{R},::Val{M}) where {R,M}
    p=i+CartesianIndex(NG,NG,NG)
    previous=p-CartesianIndex(1,0,0)
    q=primitive[p]
    T=eltype(q)
    x=SVector{3,T}(1,0,0); y=SVector{3,T}(0,1,0); z=SVector{3,T}(0,0,1)
    left=_rmhd_device_reconstruct_state(primitive[previous],slopes[previous][1]/T(2),Val(M))
    right=_rmhd_device_reconstruct_state(q,-slopes[p][1]/T(2),Val(M))
    face=_rmhd_device_line_face_nothrow(model,left,right,x,areas[1],phi[1][p],Val(R))
    _rmhd_device_store_flux!(fluxes[1],face.total,i,Val(1))
    emf2=T(NaN)
    emf3=T(NaN)
    if all(isfinite,face.total) && isfinite(face.normal_emf) && isfinite(areas[1]) && areas[1] > zero(T)
        emf2=ct_project_face_flux_to_edge_emf(face.total[6],face.total[7],face.total[8],
            x[1],x[2],x[3],y[1],y[2],y[3],areas[1],face.normal_emf)*spacing[2]
        emf3=ct_project_face_flux_to_edge_emf(face.total[6],face.total[7],face.total[8],
            x[1],x[2],x[3],z[1],z[2],z[3],areas[1],face.normal_emf)*spacing[3]
    end
    @inbounds edges[1][i]=zero(T)
    @inbounds edges[2][i]=emf2
    @inbounds edges[3][i]=emf3
    ok=all(isfinite,face.total) && isfinite(emf2) && isfinite(emf3)
    rate=ok ? _rmhd_nan_max(-face.wave_left,face.wave_right)/spacing[1] : T(NaN)
    return ok,rate,q
end

function _rmhd_device_line_flux!(fluxes,edges,rates,model,primitive,slopes,phi,areas,spacing,extent,
    apply_hi_x::Bool,riemann::Val{R},vel_mode::Val{M}) where {R,M}
    i=_rmhd_device_index(extent)
    i===nothing && return
    ok,rate,q=_rmhd_device_write_line_face!(fluxes,edges,model,primitive,slopes,phi,areas,spacing,i,riemann,vel_mode)
    T=eltype(q)
    p=i+CartesianIndex(NG,NG,NG)
    y=SVector{3,T}(0,1,0); z=SVector{3,T}(0,0,1)
    face_y=_rmhd_device_line_face_nothrow(model,q,q,y,areas[2],phi[2][p],riemann)
    face_z=_rmhd_device_line_face_nothrow(model,q,q,z,areas[3],phi[3][p],riemann)
    _rmhd_device_store_flux!(fluxes[2],face_y.total,i,Val(2))
    _rmhd_device_store_flux!(fluxes[3],face_z.total,i,Val(3))
    ok=ok && all(isfinite,face_y.total) && all(isfinite,face_z.total)
    if apply_hi_x && i[1]==extent[1]
        i_hi=i+CartesianIndex(1,0,0)
        ok_hi,rate_hi,_=_rmhd_device_write_line_face!(fluxes,edges,model,primitive,slopes,phi,areas,spacing,i_hi,riemann,vel_mode)
        ok=ok && ok_hi
        rate=_rmhd_nan_max(rate,rate_hi)
    end
    @inbounds rates[1][i]=ok ? rate : T(NaN)
    return
end

function _rmhd_device_face_replicas!(flux,cells,extent,::Val{A}) where {A}
    i=_rmhd_device_index(extent)
    (i===nothing || i[A]<=cells[A]) && return
    h=STRUCTURED_FLUX_TANGENTIAL_HALO
    shift=CartesianIndex(1==A ? 0 : h, 2==A ? 0 : h, 3==A ? 0 : h)
    src_i = A==1 ? CartesianIndex(1,i[2],i[3]) :
            A==2 ? CartesianIndex(i[1],1,i[3]) :
            CartesianIndex(i[1],i[2],1)
    source=src_i+shift
    target=i+shift
    @inbounds for c in 1:9; flux[target,c]=flux[source,c]; end
    return
end

@inline function _rmhd_edge_src_coord(i_d::Int,c_d::Integer,is_a::Bool,per_d::Bool,hi_d::Bool)
    c=Int(c_d)
    limit=c+Int(!is_a && hi_d)
    if i_d > limit
        return is_a ? (per_d ? 1 : c) : (per_d ? 1 : i_d)
    end
    return i_d
end

@inline function _rmhd_edge_axis_replica!(edge_a,a::Int,i::CartesianIndex{3},cells,
    periodic_axes::NTuple{3,Bool},apply_hi::NTuple{3,Bool})
    in_comp = (i[1] <= Int(cells[1])+Int(1!=a && apply_hi[1])) &&
              (i[2] <= Int(cells[2])+Int(2!=a && apply_hi[2])) &&
              (i[3] <= Int(cells[3])+Int(3!=a && apply_hi[3]))
    in_comp && return
    s1=_rmhd_edge_src_coord(i[1],cells[1],1==a,periodic_axes[1],apply_hi[1])
    s2=_rmhd_edge_src_coord(i[2],cells[2],2==a,periodic_axes[2],apply_hi[2])
    s3=_rmhd_edge_src_coord(i[3],cells[3],3==a,periodic_axes[3],apply_hi[3])
    valid = (1==a ? s1<=Int(cells[1]) : s1<=Int(cells[1])+Int(apply_hi[1])) &&
            (2==a ? s2<=Int(cells[2]) : s2<=Int(cells[2])+Int(apply_hi[2])) &&
            (3==a ? s3<=Int(cells[3]) : s3<=Int(cells[3])+Int(apply_hi[3]))
    valid || return
    src=CartesianIndex(s1,s2,s3)
    @inbounds edge_a[i]=edge_a[src]
    return
end

function _rmhd_device_edge_replicas!(edges,cells,periodic_axes::NTuple{3,Bool},apply_hi::NTuple{3,Bool},extent)
    i=_rmhd_device_index(extent)
    i===nothing && return
    _rmhd_edge_axis_replica!(edges[1],1,i,cells,periodic_axes,apply_hi)
    _rmhd_edge_axis_replica!(edges[2],2,i,cells,periodic_axes,apply_hi)
    _rmhd_edge_axis_replica!(edges[3],3,i,cells,periodic_axes,apply_hi)
    return
end

function _rmhd_device_zero_conducting_edges!(edges,cells,cw::NTuple{6,Bool},extent)
    i=_rmhd_device_index(extent)
    i===nothing && return
    T=eltype(edges[1])
    zero_xlo = cw[1] && i[1]==1
    zero_xhi = cw[2] && i[1]==cells[1]+1
    zero_ylo = cw[3] && i[2]==1
    zero_yhi = cw[4] && i[2]==cells[2]+1
    zero_zlo = cw[5] && i[3]==1
    zero_zhi = cw[6] && i[3]==cells[3]+1
    @inbounds begin
        if zero_ylo || zero_yhi || zero_zlo || zero_zhi
            edges[1][i]=zero(T)
        end
        if zero_xlo || zero_xhi || zero_zlo || zero_zhi
            edges[2][i]=zero(T)
        end
        if zero_xlo || zero_xhi || zero_ylo || zero_yhi
            edges[3][i]=zero(T)
        end
    end
    return
end

function _rmhd_device_reduce_rates!(summary,rates,theta,status,active_lanes::Int32,::Val{1})
    tid=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    tid>active_lanes && return
    T=eltype(summary)
    if @inbounds status[1]!=Int32(0)
        @inbounds for col in 1:3; summary[tid,col]=T(NaN); end
        return
    end
    r1=rates[1]
    total=Int32(length(r1))
    acc1=zero(T)
    acc_min=one(T)
    acc_lim=zero(T)
    idx=tid
    @inbounds while idx<=total
        acc1=_rmhd_nan_max(acc1,r1[idx])
        th=theta[idx]
        acc_min=min(acc_min,th)
        acc_lim+=(th < one(T) ? one(T) : zero(T))
        idx+=active_lanes
    end
    @inbounds begin
        summary[tid,1]=acc1
        summary[tid,2]=acc_min
        summary[tid,3]=acc_lim
    end
    return
end

function _rmhd_device_reduce_rates!(summary,rates,theta,status,active_lanes::Int32,::Val{3})
    tid=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    tid>active_lanes && return
    T=eltype(summary)
    if @inbounds status[1]!=Int32(0)
        @inbounds for col in 1:5; summary[tid,col]=T(NaN); end
        return
    end
    r1,r2,r3=rates
    total=Int32(length(r1))
    acc1=zero(T); acc2=zero(T); acc3=zero(T)
    acc_min=one(T)
    acc_lim=zero(T)
    idx=tid
    @inbounds while idx<=total
        acc1=_rmhd_nan_max(acc1,r1[idx])
        acc2=_rmhd_nan_max(acc2,r2[idx])
        acc3=_rmhd_nan_max(acc3,r3[idx])
        th=theta[idx]
        acc_min=min(acc_min,th)
        acc_lim+=(th < one(T) ? one(T) : zero(T))
        idx+=active_lanes
    end
    @inbounds begin
        summary[tid,1]=acc1
        summary[tid,2]=acc2
        summary[tid,3]=acc3
        summary[tid,4]=acc_min
        summary[tid,5]=acc_lim
    end
    return
end

function _rmhd_device_accepted_rates_kernel!(rates,q,model::RelativisticHydro.GammaLawRMHD{T},
    spacing::NTuple{3,T},cells,::Val{D}) where {T,D}
    i=_rmhd_device_index(cells)
    i===nothing && return
    p=i+CartesianIndex(NG,NG,NG)
    prim=SVector{8,T}(ntuple(c -> @inbounds(q[p,c]),Val(8)))
    if D==1
        lo,hi=RelativisticHydro._signal_speed_bounds_nothrow(model,prim,SVector{3,T}(one(T),zero(T),zero(T)))
        @inbounds rates[1][i]=max(-lo,hi)/spacing[1]
    elseif D==2
        lox,hix=RelativisticHydro._signal_speed_bounds_nothrow(model,prim,SVector{3,T}(one(T),zero(T),zero(T)))
        loy,hiy=RelativisticHydro._signal_speed_bounds_nothrow(model,prim,SVector{3,T}(zero(T),one(T),zero(T)))
        @inbounds rates[1][i]=max(-lox,hix)/spacing[1]+max(-loy,hiy)/spacing[2]
    else
        lox,hix=RelativisticHydro._signal_speed_bounds_nothrow(model,prim,SVector{3,T}(one(T),zero(T),zero(T)))
        loy,hiy=RelativisticHydro._signal_speed_bounds_nothrow(model,prim,SVector{3,T}(zero(T),one(T),zero(T)))
        loz,hiz=RelativisticHydro._signal_speed_bounds_nothrow(model,prim,SVector{3,T}(zero(T),zero(T),one(T)))
        @inbounds begin
            rates[1][i]=max(-lox,hix)/spacing[1]
            rates[2][i]=max(-loy,hiy)/spacing[2]
            rates[3][i]=max(-loz,hiz)/spacing[3]
        end
    end
    return
end

function _rmhd_device_reduce_wave_rates!(summary,rates,active_lanes::Int32,::Val{N}) where {N}
    tid=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    tid>active_lanes && return
    T=eltype(summary)
    total=Int32(length(rates[1]))
    if N==1
        r1=rates[1]
        acc=zero(T)
        idx=tid
        @inbounds while idx<=total
            acc=_rmhd_nan_max(acc,r1[idx])
            idx+=active_lanes
        end
        @inbounds summary[tid,1]=acc
    else
        r1,r2,r3=rates
        a1=zero(T); a2=zero(T); a3=zero(T)
        idx=tid
        @inbounds while idx<=total
            a1=_rmhd_nan_max(a1,r1[idx])
            a2=_rmhd_nan_max(a2,r2[idx])
            a3=_rmhd_nan_max(a3,r3[idx])
            idx+=active_lanes
        end
        @inbounds begin
            summary[tid,1]=a1
            summary[tid,2]=a2
            summary[tid,3]=a3
        end
    end
    return
end

function rmhd_device_accepted_wave_rate(workspace::RMHDDeviceWorkspace{Simflow.RMHDDeviceLayout{D}},
    scratch::RMHDDeviceTransport,model::RelativisticHydro.GammaLawRMHD{T},spacing::NTuple{3,T};
    domain=nothing) where {D,T}
    args=rmhd_device_kernel_parameters(workspace)
    cells=Int.(args.layout.cells)
    threads=_rmhd_device_threads(cells)
    @gpu_launch threads=threads blocks=cld.(cells,threads) _rmhd_device_accepted_rates_kernel!(
        scratch.rates,args.state.primitive,model,spacing,cells,Val(D))
    n_rates=Val(D==3 ? 3 : 1)
    ncells=prod(cells)
    active_lanes=min(ncells,_RMHD_DEVICE_RATE_SLOTS)
    red_threads=min(active_lanes,64)
    red_blocks=cld(active_lanes,red_threads)
    @gpu_launch threads=red_threads blocks=red_blocks _rmhd_device_reduce_wave_rates!(
        scratch.summary,scratch.rates,Int32(active_lanes),n_rates)
    host_summary=Array(view(scratch.summary,1:active_lanes,:))
    local_rates=D==3 ?
        T[reduce(_rmhd_nan_max,@view(host_summary[:,1]);init=zero(T)),
          reduce(_rmhd_nan_max,@view(host_summary[:,2]);init=zero(T)),
          reduce(_rmhd_nan_max,@view(host_summary[:,3]);init=zero(T))] :
        T[reduce(_rmhd_nan_max,@view(host_summary[:,1]);init=zero(T))]
    all(isfinite,local_rates) || throw(ArgumentError("nonfinite RMHD $_RMHD_DEV_LABEL wave speed"))
    global_rates = domain===nothing ? local_rates : domain.adapter.maximum(local_rates,domain.communicator)
    return sum(global_rates)::T
end

function rmhd_device_transport_rates!(workspace::RMHDDeviceWorkspace{Simflow.RMHDDeviceLayout{D}},scratch::RMHDDeviceTransport,
    model,spacing;periodic=true,boundary=nothing,stats=nothing,riemann::Symbol=:hll,
    velocity_reconstruction::Symbol=:velocity,spatial_order::Int=2) where {D}
    if spatial_order == 5
        if riemann===:hlld
            if velocity_reconstruction===:four_velocity
                return _rmhd_device_weno5_transport_rates_impl!(workspace,scratch,model,spacing,periodic,boundary,stats,Val(:hlld),Val(:four_velocity))
            else
                return _rmhd_device_weno5_transport_rates_impl!(workspace,scratch,model,spacing,periodic,boundary,stats,Val(:hlld),Val(:velocity))
            end
        elseif velocity_reconstruction===:four_velocity
            return _rmhd_device_weno5_transport_rates_impl!(workspace,scratch,model,spacing,periodic,boundary,stats,Val(:hll),Val(:four_velocity))
        else
            return _rmhd_device_weno5_transport_rates_impl!(workspace,scratch,model,spacing,periodic,boundary,stats,Val(:hll),Val(:velocity))
        end
    end
    spatial_order == 2 || throw(ArgumentError("RMHD $_RMHD_DEV_LABEL transport supports spatial_order 2 or 5"))
    if riemann===:hlld
        if velocity_reconstruction===:four_velocity
            return _rmhd_device_transport_rates_impl!(workspace,scratch,model,spacing,periodic,boundary,stats,Val(:hlld),Val(:four_velocity))
        else
            return _rmhd_device_transport_rates_impl!(workspace,scratch,model,spacing,periodic,boundary,stats,Val(:hlld),Val(:velocity))
        end
    elseif velocity_reconstruction===:four_velocity
        return _rmhd_device_transport_rates_impl!(workspace,scratch,model,spacing,periodic,boundary,stats,Val(:hll),Val(:four_velocity))
    else
        return _rmhd_device_transport_rates_impl!(workspace,scratch,model,spacing,periodic,boundary,stats,Val(:hll),Val(:velocity))
    end
end

function _rmhd_device_transport_rates_impl!(workspace::RMHDDeviceWorkspace{Simflow.RMHDDeviceLayout{D}},scratch::RMHDDeviceTransport,
    model,spacing,periodic,boundary,stats,riemann::Val{R},vel_mode::Val{M}) where {D,R,M}
    scratch.lease===workspace.lease || throw(ArgumentError("RMHD $_RMHD_DEV_LABEL transport workspace mismatch"))
    args=rmhd_device_kernel_parameters(workspace)
    stage=args.base
    cells=Int.(args.layout.cells)
    padded=size(stage.U)[1:3]
    periodic_axes = if boundary!==nothing
        boundary.periodic
    elseif periodic isa Tuple
        periodic
    else
        (Bool(periodic),Bool(periodic),Bool(periodic))
    end
    apply_hi = boundary===nothing ? (false,false,false) : boundary.apply_hi
    apply_lo = boundary===nothing ? (false,false,false) : boundary.apply_lo
    threads=_rmhd_device_threads(cells)
    blocks=cld.(cells,threads)
    pack_threads=_rmhd_device_threads(padded)
    @gpu_launch threads=pack_threads blocks=cld.(padded,pack_threads) _rmhd_device_pack_primitive!(
        scratch.primitive,stage.primitive,scratch.status,padded)
    recon=ntuple(d -> d<=D ? cells[d]+1+Int(apply_hi[d]) : cells[d],3)
    recon_threads = M===:four_velocity ? _rmhd_device_heavy_threads(recon) : _rmhd_device_threads(recon)
    @gpu_launch threads=recon_threads blocks=cld.(recon,recon_threads) _rmhd_device_reconstruct!(
        scratch.slopes,scratch.theta,model,scratch.primitive,cells,recon,Val(D),vel_mode)
    if !scratch.cleared[]
        foreach(buffer -> fill!(buffer,zero(eltype(buffer))),(args.fluxes...,args.edges...))
        scratch.cleared[]=true
    end
    volume=prod(spacing)
    areas=map(d -> volume/d,spacing)
    if D==1
        @gpu_launch threads=threads blocks=blocks _rmhd_device_line_flux!(args.fluxes,args.edges,scratch.rates,
            model,scratch.primitive,scratch.slopes,stage.faces,areas,spacing,cells,apply_hi[1],riemann,vel_mode)
    else
        for a in 1:D
            axis=Val(a)
            extent=ntuple(d -> cells[d]+(d<=D ? (d==a ? Int(apply_hi[a]) : 1+Int(apply_hi[d])) : 0),3)
            face_threads = R===:hlld ? _rmhd_device_heavy_threads(extent) : _rmhd_device_threads(extent)
            @gpu_launch threads=face_threads blocks=cld.(extent,face_threads) _rmhd_device_hll_faces!(
                scratch.faces[a],model,scratch.primitive,scratch.slopes,stage.faces[a],areas[a],extent,axis,Val(D),riemann,vel_mode)
            f_out_ext=apply_hi[a] ? ntuple(d -> cells[d]+Int(d==a),3) : cells
            f_threads=_rmhd_device_threads(f_out_ext)
            @gpu_launch threads=f_threads blocks=cld.(f_out_ext,f_threads) _rmhd_device_apply_faces!(
                args.fluxes[a],scratch.faces[a],scratch.status,areas[a],f_out_ext,axis)
        end
        if D==3 && R===:hlld
            edge_ext=ntuple(d -> cells[d]+Int(apply_hi[d]),3)
            pair_threads=_rmhd_device_heavy_threads(edge_ext)
            pbx=cld(edge_ext[1],pair_threads[1])
            pby=cld(edge_ext[2],pair_threads[2])
            pbz_one=cld(edge_ext[3],pair_threads[3])
            pair_blocks=(pbx,pby,pbz_one*2)
            comb_threads=_rmhd_device_threads(edge_ext)
            comb_blocks=cld.(edge_ext,comb_threads)
            _launch_rmhd_hlld_edge_axis!(args,scratch,model,stage,areas,spacing,edge_ext,
                pair_threads,pair_blocks,Int32(pbz_one),comb_threads,comb_blocks,Val(1),vel_mode)
            _launch_rmhd_hlld_edge_axis!(args,scratch,model,stage,areas,spacing,edge_ext,
                pair_threads,pair_blocks,Int32(pbz_one),comb_threads,comb_blocks,Val(2),vel_mode)
            _launch_rmhd_hlld_edge_axis!(args,scratch,model,stage,areas,spacing,edge_ext,
                pair_threads,pair_blocks,Int32(pbz_one),comb_threads,comb_blocks,Val(3),vel_mode)
            @gpu_launch threads=threads blocks=blocks _rmhd_device_finalize_edge_rates!(
                scratch.rates[1],scratch.rates[2],scratch.rates[3],
                scratch.edge_rates[1],scratch.edge_rates[2],scratch.edge_rates[3],scratch.edge_ok,
                spacing[1],spacing[2],spacing[3],cells,apply_hi)
        else
            @gpu_launch threads=threads blocks=blocks _rmhd_device_apply_edges!(args.edges,scratch.rates,model,scratch.primitive,
                scratch.slopes,scratch.faces,stage.faces,areas,spacing,cells,apply_hi,Val(D),riemann,vel_mode)
        end
    end
    if any(periodic_axes) && periodic !== false
        for a in 1:3
            (periodic_axes[a] && !apply_hi[a]) || continue
            extent=_rmhd_stage_face_dimensions(cells,a)
            rep_threads=_rmhd_device_threads(extent)
            @gpu_launch threads=rep_threads blocks=cld.(extent,rep_threads) _rmhd_device_face_replicas!(args.fluxes[a],cells,extent,Val(a))
        end
        edge_extent=cells .+ 1
        edge_threads=_rmhd_device_threads(edge_extent)
        @gpu_launch threads=edge_threads blocks=cld.(edge_extent,edge_threads) _rmhd_device_edge_replicas!(
            args.edges,cells,periodic_axes,apply_hi,edge_extent)
    end
    if boundary!==nothing
        cw=(apply_lo[1] && boundary.kinds[1]==RMHD_BC_CONDUCTING_WALL,
            apply_hi[1] && boundary.kinds[2]==RMHD_BC_CONDUCTING_WALL,
            apply_lo[2] && boundary.kinds[3]==RMHD_BC_CONDUCTING_WALL,
            apply_hi[2] && boundary.kinds[4]==RMHD_BC_CONDUCTING_WALL,
            apply_lo[3] && boundary.kinds[5]==RMHD_BC_CONDUCTING_WALL,
            apply_hi[3] && boundary.kinds[6]==RMHD_BC_CONDUCTING_WALL)
        if any(cw)
            edge_extent=cells .+ 1
            edge_threads=_rmhd_device_threads(edge_extent)
            @gpu_launch threads=edge_threads blocks=cld.(edge_extent,edge_threads) _rmhd_device_zero_conducting_edges!(
                args.edges,cells,cw,edge_extent)
        end
    end
    n_rates=Val(D==3 ? 3 : 1)
    nr=D==3 ? 3 : 1
    ncells=prod(cells)
    active_lanes=min(ncells,_RMHD_DEVICE_RATE_SLOTS)
    red_threads=min(active_lanes,64)
    red_blocks=cld(active_lanes,red_threads)
    @gpu_launch threads=red_threads blocks=red_blocks _rmhd_device_reduce_rates!(
        scratch.summary,scratch.rates,scratch.theta,scratch.status,Int32(active_lanes),n_rates)
    host_summary=Array(view(scratch.summary,1:active_lanes,:))
    T=eltype(host_summary)
    rates=D==3 ?
        (reduce(_rmhd_nan_max,@view(host_summary[:,1]);init=zero(T)),
         reduce(_rmhd_nan_max,@view(host_summary[:,2]);init=zero(T)),
         reduce(_rmhd_nan_max,@view(host_summary[:,3]);init=zero(T))) :
        (reduce(_rmhd_nan_max,@view(host_summary[:,1]);init=zero(T)),)
    all(isfinite,rates) || throw(ArgumentError("nonfinite RMHD $_RMHD_DEV_LABEL stage transport"))
    if stats!==nothing
        min_theta=minimum(@view(host_summary[:,nr+1]);init=one(T))
        limited=round(Int,sum(@view(host_summary[:,nr+2])))
        hasproperty(stats,:minimum) && (stats.minimum[]=min(stats.minimum[],min_theta))
        hasproperty(stats,:limited) && (stats.limited[]+=limited)
    end
    return rates
end

rmhd_device_transport!(workspace::RMHDDeviceWorkspace{Simflow.RMHDDeviceLayout{D}},scratch::RMHDDeviceTransport,
    model,spacing;kwargs...) where {D} =
    sum(rmhd_device_transport_rates!(workspace,scratch,model,spacing;kwargs...))
const rmhd_cuda_transport! = rmhd_device_transport!
const rmhd_rocm_transport! = rmhd_device_transport!
