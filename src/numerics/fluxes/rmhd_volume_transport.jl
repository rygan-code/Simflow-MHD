@inline function _rmhd_volume_neighbor(cell,axis,delta,cells)
    return CartesianIndex(Base.setindex(Tuple(cell),mod1(cell[axis]+delta,cells[axis]),axis))
end

@inline function _rmhd_volume_raw_slope(primitive,center::SVector{8,T},cell,cells,axis) where {T}
    left=@inbounds primitive[_rmhd_volume_neighbor(cell,axis,-1,cells)]
    right=@inbounds primitive[_rmhd_volume_neighbor(cell,axis,1,cells)]
    return SVector{8,T}(
        RelativisticHydro._mc_slope(center[1]-left[1],right[1]-center[1]),
        RelativisticHydro._mc_slope(center[2]-left[2],right[2]-center[2]),
        RelativisticHydro._mc_slope(center[3]-left[3],right[3]-center[3]),
        RelativisticHydro._mc_slope(center[4]-left[4],right[4]-center[4]),
        RelativisticHydro._mc_slope(center[5]-left[5],right[5]-center[5]),
        RelativisticHydro._mc_slope(center[6]-left[6],right[6]-center[6]),
        RelativisticHydro._mc_slope(center[7]-left[7],right[7]-center[7]),
        RelativisticHydro._mc_slope(center[8]-left[8],right[8]-center[8]),
    )
end

@inline function _rmhd_volume_corners_admissible(model::RelativisticHydro.GammaLawRMHD{T},center,raw,factor) where {T}
    sx_lim = factor * raw[1]
    sy_lim = factor * raw[2]
    sz_lim = factor * raw[3]
    for sz in (-1, 0, 1), sy in (-1, 0, 1), sx in (-1, 0, 1)
        (sx == 0 && sy == 0 && sz == 0) && continue
        RelativisticHydro.primitive_is_admissible(model,
            center + (sx * sx_lim + sy * sy_lim + sz * sz_lim) / T(2)) || return false
    end
    return true
end

@inline function _rmhd_volume_slopes_limited(model::RelativisticHydro.GammaLawRMHD{T},primitive,cell,cells) where {T}
    center = primitive[cell]
    raw = ntuple(Val(3)) do axis
        _rmhd_volume_raw_slope(primitive,center,cell,cells,axis)
    end
    if !RelativisticHydro.primitive_is_admissible(model,center) ||
       !all(s -> all(isfinite,s),raw)
        nan8 = RelativisticHydro._rmhd_nan_svector(SVector{8,T})
        return (nan8,nan8,nan8)
    end
    theta = one(T)
    # Every face center, edge midpoint, and vertex lies in the convex hull checked
    # above. Density, pressure and the speed ball are convex.
    for _ in 1:64
        factor = theta
        if _rmhd_volume_corners_admissible(model,center,raw,factor)
            return (factor*raw[1],factor*raw[2],factor*raw[3])
        end
        theta /= T(2)
    end
    return map(zero,raw)
end

function _rmhd_volume_slopes_theta(model::RelativisticHydro.GammaLawRMHD{T},primitive,cell,cells,::Val{M}=Val(:velocity)) where {T,M}
    center = primitive[cell]
    RelativisticHydro.primitive_is_admissible(model,center) ||
        throw(DomainError(center,"invalid volume RMHD reconstruction state"))
    @static if isdefined(RelativisticHydro,:_ct_limited_slopes_3d_nothrow) &&
            isdefined(RelativisticHydro,:_rmhd_raw_axis_slope_nothrow)
        if M===:four_velocity
            raw = ntuple(Val(3)) do axis
                left=primitive[_rmhd_volume_neighbor(cell,axis,-1,cells)]
                right=primitive[_rmhd_volume_neighbor(cell,axis,1,cells)]
                RelativisticHydro._rmhd_raw_axis_slope_nothrow(center,left,right,Val(M))
            end
            all(s -> all(isfinite,s),raw) || throw(DomainError(raw,"non-finite volume RMHD reconstruction slope"))
            return RelativisticHydro._ct_limited_slopes_3d_nothrow(model,center,raw[1],raw[2],raw[3],Val(M))
        end
    end
    raw = ntuple(Val(3)) do axis
        _rmhd_volume_raw_slope(primitive,center,cell,cells,axis)
    end
    all(s -> all(isfinite,s),raw) || throw(DomainError(raw,"non-finite volume RMHD reconstruction slope"))
    theta = one(T)
    for _ in 1:64
        if _rmhd_volume_corners_admissible(model,center,raw,theta)
            return theta*raw[1],theta*raw[2],theta*raw[3],theta
        end
        theta /= T(2)
    end
    return zero(raw[1]),zero(raw[2]),zero(raw[3]),zero(T)
end

function _rmhd_volume_slopes(model::RelativisticHydro.GammaLawRMHD{T},primitive,cell,cells) where {T}
    center = primitive[cell]
    RelativisticHydro.primitive_is_admissible(model,center) ||
        throw(DomainError(center,"invalid volume RMHD reconstruction state"))
    slopes = _rmhd_volume_slopes_limited(model,primitive,cell,cells)
    all(s -> all(isfinite,s),slopes) ||
        throw(DomainError(slopes,"non-finite volume RMHD reconstruction slope"))
    return slopes
end

@inline function _rmhd_volume_reconstruct(center::SVector{8,T},delta::SVector{8,T},::Val{M}) where {T,M}
    @static if isdefined(RelativisticHydro,:_rmhd_reconstruct_primitive_nothrow)
        if M===:four_velocity
            return RelativisticHydro._rmhd_reconstruct_primitive_nothrow(center,delta,Val(M))
        end
    end
    return center+delta
end

function _rmhd_volume_face(model,primitive,slopes,phi,area,cell,cells,::Val{A},
    ::Val{R}=Val(:hll),::Val{M}=Val(:velocity)) where {A,R,M}
    T = eltype(primitive[cell])
    previous = _rmhd_volume_neighbor(cell,A,-1,cells)
    normal = SVector{3,T}(ntuple(d -> T(d==A),3))
    magnetic = phi[cell]/area
    left = setindex(_rmhd_volume_reconstruct(primitive[previous],slopes[previous][A]/T(2),Val(M)),magnetic,5+A)
    right = setindex(_rmhd_volume_reconstruct(primitive[cell],-slopes[cell][A]/T(2),Val(M)),magnetic,5+A)
    face = @static if isdefined(RelativisticHydro,:_rmhd_hlld_face)
        if R===:hlld
            RelativisticHydro._rmhd_hlld_face(model,left,right,normal)
        else
            RelativisticHydro._rmhd_hll_face(model,left,right,normal)
        end
    else
        RelativisticHydro._rmhd_hll_face(model,left,right,normal)
    end
    return (;face...,normal_field=magnetic)
end

@inline function _rmhd_volume_transverse_field(phi,area,cell,::Val{axis},cells) where {axis}
    before = _rmhd_volume_neighbor(cell,axis,-1,cells)
    after = _rmhd_volume_neighbor(cell,axis,1,cells)
    return @inbounds RelativisticHydro._mc_slope(phi[cell]-phi[before],phi[after]-phi[cell])/area
end

@inline function _rmhd_volume_transverse_field(phi,area,cell,axis,cells)
    before = _rmhd_volume_neighbor(cell,axis,-1,cells)
    after = _rmhd_volume_neighbor(cell,axis,1,cells)
    return RelativisticHydro._mc_slope(phi[cell]-phi[before],phi[after]-phi[cell])/area
end

function _rmhd_volume_edge(model,primitive,slopes,faces,phi,areas,cell,cells,::Val{A},
    ::Val{R}=Val(:hll),::Val{M}=Val(:velocity)) where {A,R,M}
    j,k = mod1(A+1,3),mod1(A+2,3)
    T = eltype(primitive[cell])
    left = _rmhd_volume_neighbor(cell,j,-1,cells)
    bottom = _rmhd_volume_neighbor(cell,k,-1,cells)
    bottom_left = _rmhd_volume_neighbor(bottom,j,-1,cells)
    j_bottom,j_top = faces[j][bottom],faces[j][cell]
    k_left,k_right = faces[k][left],faces[k][cell]
    bottom_j = j_bottom.normal_field + _rmhd_volume_transverse_field(phi[j],areas[j],bottom,k,cells)/T(2)
    top_j = j_top.normal_field - _rmhd_volume_transverse_field(phi[j],areas[j],cell,k,cells)/T(2)
    left_k = k_left.normal_field + _rmhd_volume_transverse_field(phi[k],areas[k],left,j,cells)/T(2)
    right_k = k_right.normal_field - _rmhd_volume_transverse_field(phi[k],areas[k],cell,j,cells)/T(2)
    corner(index,sj,sk,bj,bk) = setindex(setindex(
        _rmhd_volume_reconstruct(primitive[index],(sj*slopes[index][j]+sk*slopes[index][k])/T(2),Val(M)),
        bj,5+j),bk,5+k)
    corners = (corner(bottom_left,1,1,bottom_j,left_k),corner(bottom,-1,1,bottom_j,right_k),
        corner(left,1,-1,top_j,left_k),corner(cell,-1,-1,top_j,right_k))
    @static if isdefined(RelativisticHydro,:_uct_hlld_electric)
        if R===:hlld
            return RelativisticHydro._uct_hlld_electric(model,corners,j_bottom,j_top,k_left,k_right,
                right_k-left_k,top_j-bottom_j,Val(j),Val(k))
        end
    end
    return RelativisticHydro._uct_hll_electric(model,corners,j_bottom,j_top,k_left,k_right,
        right_k-left_k,top_j-bottom_j,Val(j),Val(k))
end

function _rmhd_store_volume_transport!(transport,model,primitive,slopes,faces,phi,areas,
    spacing,cells,::Val{A},::Val{R}=Val(:hll),::Val{M}=Val(:velocity)) where {A,R,M}
    T = eltype(eltype(primitive))
    shift = CartesianIndex(ntuple(d -> d==A ? 0 : STRUCTURED_FLUX_TANGENTIAL_HALO,3))
    for index in CartesianIndices(_rmhd_stage_face_dimensions(cells,A))
        unique = _rmhd_volume_neighbor(index,A,0,cells)
        flux = faces[A][unique].flux
        for component in 1:8
            transport.fluxes[A][index+shift,component] = flux[component]*areas[A]
        end
    end
    j,k = mod1(A+1,3),mod1(A+2,3)
    bound_j,bound_k = zero(T),zero(T)
    edge = transport.edges[A]
    for cell in CartesianIndices(cells)
        value,speed_j,speed_k = _rmhd_volume_edge(model,primitive,slopes,faces,phi,areas,cell,cells,Val(A),Val(R),Val(M))
        edge[cell] = value*spacing[A]
        bound_j,bound_k = max(bound_j,speed_j),max(bound_k,speed_k)
    end
    # Finish all padded endpoint replicas, including the redundant endpoint
    # in the edge's own direction, after the unique edge solve.
    for index in CartesianIndices(edge)
        all(d -> index[d]<=cells[d],1:3) && continue
        source = CartesianIndex(ntuple(d -> mod1(index[d],cells[d]),3))
        edge[index] = edge[source]
    end
    return Base.setindex(Base.setindex((zero(T),zero(T),zero(T)),bound_j,j),bound_k,k)
end

function _rmhd_volume_transport_nonperiodic!(transport::RMHDStageTransport{T},state::RMHDStructuredStageState{T},
    model::RelativisticHydro.GammaLawRMHD{T},geometry::RMHDStructuredStageGeometry{T},spacing::NTuple{3,T},
    boundary,stats,::Val{R},::Val{M}) where {T,R,M}
    cells = geometry.dimensions
    NG >= 2 || throw(ArgumentError("nonperiodic volume RMHD transport requires ghost_width >= 2"))
    offset = CartesianIndex(NG,NG,NG)
    primitive = [SVector{8,T}(ntuple(c -> state.primitive[i,c],Val(8))) for i in CartesianIndices(size(state.U)[1:3])]
    slopes = Array{NTuple{3,SVector{8,T}},3}(undef,size(primitive))
    apply_hi = boundary.apply_hi
    periodic = boundary.periodic
    stencil = RMHDPartitionStencil()
    min_theta = one(T)
    limited = 0
    slope_box = CartesianIndices(ntuple(d -> NG:(NG+cells[d]+Int(apply_hi[d])),3))
    for i in slope_box
        sx,sy,sz,th = _rmhd_volume_slopes_theta(model,primitive,i,stencil,Val(M))
        slopes[i] = (sx,sy,sz)
        if all(d -> NG < i[d] <= NG+cells[d],1:3)
            min_theta = min(min_theta,th)
            th < one(T) && (limited += 1)
        end
    end
    origin = CartesianIndex(NG+1,NG+1,NG+1)
    areas = ntuple(a -> geometry.metrics[4(a-1)+1][origin],3)
    axes_v = (Val(1),Val(2),Val(3))
    faces = ntuple(Val(3)) do a
        cache = Array{NamedTuple{(:flux,:lower_speed,:upper_speed,:normal_field),Tuple{SVector{8,T},T,T,T}},3}(undef,size(primitive))
        fbox = CartesianIndices(ntuple(d -> d==a ? ((NG+1):(NG+cells[d]+Int(apply_hi[d]))) : (NG:(NG+cells[d]+Int(apply_hi[d]))),3))
        for i in fbox
            cache[i] = _rmhd_volume_face(model,primitive,slopes,state.faces[a],areas[a],i,stencil,axes_v[a],Val(R),Val(M))
        end
        cache
    end
    foreach(buffer -> fill!(buffer,zero(T)),(transport.fluxes...,transport.edges...))
    for a in 1:3
        shift = CartesianIndex(ntuple(d -> d==a ? 0 : STRUCTURED_FLUX_TANGENTIAL_HALO,3))
        store_box = CartesianIndices(ntuple(d -> d==a ? (1:(cells[d]+Int(apply_hi[d]))) : (1:cells[d]),3))
        for i in store_box, c in 1:8
            transport.fluxes[a][i+shift,c] = faces[a][i+offset].flux[c]*areas[a]
        end
        if periodic[a] && !apply_hi[a]
            hi_slice = selectdim(transport.fluxes[a],a,cells[a]+1)
            lo_slice = selectdim(transport.fluxes[a],a,1)
            hi_slice .= lo_slice
        end
    end
    bounds = MVector{3,T}(zero(T),zero(T),zero(T))
    for a in 1:3
        j,k = mod1(a+1,3),mod1(a+2,3)
        edge = transport.edges[a]
        ebox = CartesianIndices(ntuple(d -> 1:(cells[d]+Int(d!=a && apply_hi[d])),3))
        for i in ebox
            value,speed_j,speed_k = _rmhd_volume_edge(model,primitive,slopes,faces,state.faces,areas,
                i+offset,stencil,axes_v[a],Val(R),Val(M))
            edge[i] = value*spacing[a]
            bounds[j] = max(bounds[j],speed_j)
            bounds[k] = max(bounds[k],speed_k)
        end
        for i in CartesianIndices(edge)
            all(d -> i[d] <= cells[d] + Int(d!=a && apply_hi[d]),1:3) && continue
            src = CartesianIndex(ntuple(d -> begin
                if d==a
                    i[d] > cells[d] ? (periodic[d] ? 1 : cells[d]) : i[d]
                elseif i[d] > cells[d] + Int(apply_hi[d])
                    periodic[d] ? 1 : i[d]
                else
                    i[d]
                end
            end,3))
            all(d -> d==a ? src[d]<=cells[d] : src[d]<=cells[d]+Int(apply_hi[d]),1:3) || continue
            edge[i] = edge[src]
        end
    end
    rmhd_zero_conducting_wall_edges!(transport,cells,boundary)
    if stats !== nothing
        hasproperty(stats,:minimum) && (stats.minimum[] = min(stats.minimum[],min_theta))
        hasproperty(stats,:limited) && (stats.limited[] += limited)
    end
    return (bounds[1]/spacing[1] + bounds[2]/spacing[2] + bounds[3]/spacing[3])::T
end

"""Populate the 3D MUSCL-MC or WENO5-Z HLL/HLLD/UCT stage buffers and return a CFL rate bound."""
function rmhd_volume_transport!(transport::RMHDStageTransport{T},state::RMHDStructuredStageState{T},
    model::RelativisticHydro.GammaLawRMHD{T},geometry::RMHDStructuredStageGeometry{T},spacing::NTuple{3,T};
    boundary=nothing,stats=nothing,riemann::Symbol=:hll,velocity_reconstruction::Symbol=:velocity,
    spatial_order::Int=2) where {T}
    if spatial_order == 5
        return sum(_rmhd_weno5_transport_rates!(
            transport, state, model, geometry, spacing, Val(3);
            boundary, stats, riemann, velocity_reconstruction, partitioned=false))::T
    end
    spatial_order == 2 || throw(ArgumentError("volume RMHD transport supports spatial_order 2 or 5"))
    if riemann === :hlld
        if velocity_reconstruction === :four_velocity
            return _rmhd_volume_transport_dispatch!(transport,state,model,geometry,spacing,boundary,stats,Val(:hlld),Val(:four_velocity))::T
        else
            return _rmhd_volume_transport_dispatch!(transport,state,model,geometry,spacing,boundary,stats,Val(:hlld),Val(:velocity))::T
        end
    elseif velocity_reconstruction === :four_velocity
        return _rmhd_volume_transport_dispatch!(transport,state,model,geometry,spacing,boundary,stats,Val(:hll),Val(:four_velocity))::T
    else
        return _rmhd_volume_transport_dispatch!(transport,state,model,geometry,spacing,boundary,stats,Val(:hll),Val(:velocity))::T
    end
end

function _rmhd_volume_transport_dispatch!(transport::RMHDStageTransport{T},state::RMHDStructuredStageState{T},
    model::RelativisticHydro.GammaLawRMHD{T},geometry::RMHDStructuredStageGeometry{T},spacing::NTuple{3,T},
    boundary,stats,::Val{R},::Val{M}) where {T,R,M}
    cells = geometry.dimensions
    all(>=(2),cells) || throw(ArgumentError("volume RMHD transport requires three nondegenerate axes"))
    all(value -> isfinite(value) && value>0,spacing) || throw(ArgumentError("invalid volume RMHD Cartesian spacing"))
    if boundary !== nothing && (!all(boundary.periodic) || any(boundary.apply_hi))
        return _rmhd_volume_transport_nonperiodic!(transport,state,model,geometry,spacing,boundary,stats,Val(R),Val(M))::T
    end
    offset = CartesianIndex(NG,NG,NG)
    owned = ntuple(d -> NG+1:NG+cells[d],3)
    primitive = [SVector{8,T}(ntuple(c -> state.primitive[i+offset,c],8)) for i in CartesianIndices(cells)]
    phi = map(face -> view(face,owned...),state.faces)
    areas = ntuple(a -> geometry.metrics[4(a-1)+1][CartesianIndex(NG+1,NG+1,NG+1)],3)
    slopes = Array{NTuple{3,SVector{8,T}},3}(undef,cells)
    min_theta = one(T)
    limited = 0
    for i in CartesianIndices(cells)
        sx,sy,sz,th = _rmhd_volume_slopes_theta(model,primitive,i,cells,Val(M))
        slopes[i] = (sx,sy,sz)
        min_theta = min(min_theta,th)
        th < one(T) && (limited += 1)
    end
    axes = (Val(1),Val(2),Val(3))
    faces = map(axes,phi,areas) do axis,normal_phi,area
        [_rmhd_volume_face(model,primitive,slopes,normal_phi,area,i,cells,axis,Val(R),Val(M)) for i in CartesianIndices(cells)]
    end
    foreach(buffer -> fill!(buffer,zero(T)),transport.fluxes)
    bounds = map(axes) do axis
        _rmhd_store_volume_transport!(transport,model,primitive,slopes,faces,phi,areas,spacing,cells,axis,Val(R),Val(M))
    end
    if stats !== nothing
        hasproperty(stats,:minimum) && (stats.minimum[] = min(stats.minimum[],min_theta))
        hasproperty(stats,:limited) && (stats.limited[] += limited)
    end
    return sum(map(max,bounds...) ./ spacing)::T
end
