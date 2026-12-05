@inline function _rmhd_reconstruct_state_cpu(center::SVector{8,T},delta::SVector{8,T},::Val{M}) where {T,M}
    @static if isdefined(RelativisticHydro,:_rmhd_reconstruct_primitive_nothrow)
        if M===:four_velocity
            return RelativisticHydro._rmhd_reconstruct_primitive_nothrow(center,delta,Val(M))
        end
    end
    return center+delta
end

@inline function _rmhd_face_cpu(model::RelativisticHydro.GammaLawRMHD{T},
    left::SVector{8,T},right::SVector{8,T},normal::SVector{3,T},::Val{R}) where {T,R}
    @static if isdefined(RelativisticHydro,:_rmhd_hlld_face)
        if R===:hlld
            return RelativisticHydro._rmhd_hlld_face(model,left,right,normal)
        end
    end
    return RelativisticHydro._rmhd_hll_face(model,left,right,normal)
end

@inline function _rmhd_uct_cpu(model,corners,x_bottom,x_top,y_left,y_right,jump_y,jump_x,::Val{J},::Val{K},::Val{R}) where {J,K,R}
    @static if isdefined(RelativisticHydro,:_uct_hlld_electric)
        if R===:hlld
            return RelativisticHydro._uct_hlld_electric(model,corners,x_bottom,x_top,y_left,y_right,jump_y,jump_x,Val(J),Val(K))
        end
    end
    return RelativisticHydro._uct_hll_electric(model,corners,x_bottom,x_top,y_left,y_right,jump_y,jump_x,Val(J),Val(K))
end

@inline function _rmhd_planar_slope_pair(model::RelativisticHydro.GammaLawRMHD{T},center,xm,xp,ym,yp,::Val{M}) where {T,M}
    @static if isdefined(RelativisticHydro,:_rmhd_raw_axis_slope_nothrow)
        if M===:four_velocity
            sx=RelativisticHydro._rmhd_raw_axis_slope_nothrow(center,xm,xp,Val(M))
            sy=RelativisticHydro._rmhd_raw_axis_slope_nothrow(center,ym,yp,Val(M))
            RelativisticHydro.primitive_is_admissible(model,center) || throw(DomainError(center,"invalid CT reconstruction state"))
            all(isfinite,sx) && all(isfinite,sy) || throw(DomainError((sx,sy),"non-finite CT reconstruction slope"))
            return RelativisticHydro._ct_limited_slopes_nothrow(model,center,sx,sy,Val(M))
        end
    end
    sx=SVector{8,T}(ntuple(c -> RelativisticHydro._mc_slope(center[c]-xm[c],xp[c]-center[c]),Val(8)))
    sy=SVector{8,T}(ntuple(c -> RelativisticHydro._mc_slope(center[c]-ym[c],yp[c]-center[c]),Val(8)))
    return RelativisticHydro._ct_limited_slopes(model,center,sx,sy)
end

function _rmhd_planar_transport_padded!(transport::RMHDStageTransport{T},
    state::RMHDStructuredStageState{T},model::RelativisticHydro.GammaLawRMHD{T},
    geometry::RMHDStructuredStageGeometry{T},spacing::NTuple{3,T},boundary,stats,::Val{R},::Val{M}) where {T,R,M}
    nx,ny,_=geometry.dimensions
    dx,dy,dz=spacing
    k=NG+1
    hx = boundary===nothing ? false : boundary.apply_hi[1]
    hy = boundary===nothing ? false : boundary.apply_hi[2]
    px = boundary===nothing ? true : boundary.periodic[1]
    py = boundary===nothing ? true : boundary.periodic[2]
    areas=(geometry.metrics[1][NG+1,NG+1,k],geometry.metrics[5][NG+1,NG+1,k])
    primitive=[SVector{8,T}(ntuple(c -> state.primitive[i,j,k,c],Val(8)))
        for i in axes(state.U,1), j in axes(state.U,2)]
    slopes=Array{NTuple{2,SVector{8,T}},2}(undef,size(primitive))
    min_theta=one(T)
    limited=0
    rx_end=NG+nx+Int(hx)
    ry_end=NG+ny+Int(hy)
    for j in NG:ry_end, i in NG:rx_end
        sx,sy,th=_rmhd_planar_slope_pair(model,primitive[i,j],primitive[i-1,j],primitive[i+1,j],
            primitive[i,j-1],primitive[i,j+1],Val(M))
        slopes[i,j]=(sx,sy)
        if NG<i<=NG+nx && NG<j<=NG+ny
            min_theta=min(min_theta,th)
            th<one(T) && (limited+=1)
        end
    end
    fx_buf=Array{NamedTuple{(:flux,:lower_speed,:upper_speed,:normal_field),Tuple{SVector{8,T},T,T,T}},2}(undef,size(primitive))
    fy_buf=similar(fx_buf)
    nx_vec=SVector{3,T}(1,0,0); ny_vec=SVector{3,T}(0,1,0)
    for j in NG:ry_end, i in (NG+1):rx_end
        mag=state.faces[1][i,j,k]/areas[1]
        left=setindex(_rmhd_reconstruct_state_cpu(primitive[i-1,j],slopes[i-1,j][1]/T(2),Val(M)),mag,6)
        right=setindex(_rmhd_reconstruct_state_cpu(primitive[i,j],-slopes[i,j][1]/T(2),Val(M)),mag,6)
        face=_rmhd_face_cpu(model,left,right,nx_vec,Val(R))
        fx_buf[i,j]=(;face...,normal_field=mag)
    end
    for j in (NG+1):ry_end, i in NG:rx_end
        mag=state.faces[2][i,j,k]/areas[2]
        left=setindex(_rmhd_reconstruct_state_cpu(primitive[i,j-1],slopes[i,j-1][2]/T(2),Val(M)),mag,7)
        right=setindex(_rmhd_reconstruct_state_cpu(primitive[i,j],-slopes[i,j][2]/T(2),Val(M)),mag,7)
        face=_rmhd_face_cpu(model,left,right,ny_vec,Val(R))
        fy_buf[i,j]=(;face...,normal_field=mag)
    end
    foreach(buffer -> fill!(buffer,zero(T)),(transport.fluxes...,transport.edges...))
    halo=STRUCTURED_FLUX_TANGENTIAL_HALO
    for j in 1:ny, i in 1:(nx+Int(hx))
        f=fx_buf[NG+i,NG+j]
        for c in 1:8
            transport.fluxes[1][i,j+halo,1+halo,c]=f.flux[c]*areas[1]
        end
    end
    for j in 1:(ny+Int(hy)), i in 1:nx
        f=fy_buf[NG+i,NG+j]
        for c in 1:8
            transport.fluxes[2][i+halo,j,1+halo,c]=f.flux[c]*areas[2]
        end
    end
    if px && !hx
        transport.fluxes[1][nx+1,:,:,:] .= transport.fluxes[1][1,:,:,:]
    end
    if py && !hy
        transport.fluxes[2][:,ny+1,:,:] .= transport.fluxes[2][:,1,:,:]
    end
    max_rate=zero(T)
    for j in 1:(ny+Int(hy)), i in 1:(nx+Int(hx))
        ii=NG+i; jj=NG+j
        # Non-periodic tangential B corner slopes & UCT-EMF at corner (ii-1/2, jj-1/2)
        bx_lo=fx_buf[ii,jj-1].normal_field + RelativisticHydro._mc_slope(
            state.faces[1][ii,jj-1,k]-state.faces[1][ii,jj-2,k],
            state.faces[1][ii,jj,k]-state.faces[1][ii,jj-1,k])/(T(2)*areas[1])
        bx_hi=fx_buf[ii,jj].normal_field - RelativisticHydro._mc_slope(
            state.faces[1][ii,jj,k]-state.faces[1][ii,jj-1,k],
            state.faces[1][ii,jj+1,k]-state.faces[1][ii,jj,k])/(T(2)*areas[1])
        by_lo=fy_buf[ii-1,jj].normal_field + RelativisticHydro._mc_slope(
            state.faces[2][ii-1,jj,k]-state.faces[2][ii-2,jj,k],
            state.faces[2][ii,jj,k]-state.faces[2][ii-1,jj,k])/(T(2)*areas[2])
        by_hi=fy_buf[ii,jj].normal_field - RelativisticHydro._mc_slope(
            state.faces[2][ii,jj,k]-state.faces[2][ii-1,jj,k],
            state.faces[2][ii+1,jj,k]-state.faces[2][ii,jj,k])/(T(2)*areas[2])
        corner(ci,cj,sx_s,sy_s,bxv,byv)=begin
            q=_rmhd_reconstruct_state_cpu(primitive[ci,cj],
                (sx_s*slopes[ci,cj][1]+sy_s*slopes[ci,cj][2])/T(2),Val(M))
            setindex(setindex(q,bxv,6),byv,7)
        end
        corners=(corner(ii-1,jj-1,1,1,bx_lo,by_lo),corner(ii,jj-1,-1,1,bx_lo,by_hi),
            corner(ii-1,jj,1,-1,bx_hi,by_lo),corner(ii,jj,-1,-1,bx_hi,by_hi))
        ez,sx_rate,sy_rate=_rmhd_uct_cpu(model,corners,fx_buf[ii,jj-1],fx_buf[ii,jj],
            fy_buf[ii-1,jj],fy_buf[ii,jj],by_hi-by_lo,bx_hi-bx_lo,Val(1),Val(2),Val(R))
        max_rate=max(max_rate,sx_rate/dx+sy_rate/dy)
        transport.edges[1][i,j,:] .= -dx*fy_buf[ii,jj].flux[8]
        transport.edges[2][i,j,:] .= dy*fx_buf[ii,jj].flux[8]
        transport.edges[3][i,j,:] .= dz*ez
    end
    for e in 1:3
        if px && !hx
            transport.edges[e][nx+1,:,:] .= transport.edges[e][1,:,:]
        end
        if py && !hy
            transport.edges[e][:,ny+1,:] .= transport.edges[e][:,1,:]
        end
    end
    boundary!==nothing && rmhd_zero_conducting_wall_edges!(transport,geometry.dimensions,boundary)
    if stats!==nothing
        hasproperty(stats,:minimum) && (stats.minimum[]=min(stats.minimum[],min_theta))
        hasproperty(stats,:limited) && (stats.limited[]+=limited)
    end
    return max_rate
end

"""
Populate the production transport buffers from one recovered planar
RMHD stage. Pass the Cartesian spacing associated with `geometry`.
"""
function rmhd_planar_transport!(transport::RMHDStageTransport{T},
    state::RMHDStructuredStageState{T}, model::RelativisticHydro.GammaLawRMHD{T},
    geometry::RMHDStructuredStageGeometry{T}, spacing::NTuple{3,T};
    boundary=nothing,stats=nothing,riemann::Symbol=:hll,velocity_reconstruction::Symbol=:velocity,
    spatial_order::Int=2) where {T}
    nx, ny, nz = geometry.dimensions
    nx >= 2 && ny >= 2 && nz == 1 ||
        throw(ArgumentError("planar RMHD transport requires a nondegenerate (Nx, Ny, 1) stage"))
    all(value -> isfinite(value) && value > 0, spacing) ||
        throw(ArgumentError("invalid planar RMHD Cartesian spacing"))
    if spatial_order == 5
        return only(_rmhd_weno5_transport_rates!(
            transport, state, model, geometry, spacing, Val(2);
            boundary, stats, riemann, velocity_reconstruction, partitioned=false))::T
    end
    spatial_order == 2 || throw(ArgumentError("planar RMHD transport supports spatial_order 2 or 5"))
    if (boundary !== nothing && (!all(boundary.periodic[1:2]) || any(boundary.apply_hi))) ||
            riemann === :hlld || velocity_reconstruction === :four_velocity || stats !== nothing
        if NG >= 2
            if riemann === :hlld
                if velocity_reconstruction === :four_velocity
                    return _rmhd_planar_transport_padded!(transport,state,model,geometry,spacing,boundary,stats,Val(:hlld),Val(:four_velocity))::T
                else
                    return _rmhd_planar_transport_padded!(transport,state,model,geometry,spacing,boundary,stats,Val(:hlld),Val(:velocity))::T
                end
            elseif velocity_reconstruction === :four_velocity
                return _rmhd_planar_transport_padded!(transport,state,model,geometry,spacing,boundary,stats,Val(:hll),Val(:four_velocity))::T
            else
                return _rmhd_planar_transport_padded!(transport,state,model,geometry,spacing,boundary,stats,Val(:hll),Val(:velocity))::T
            end
        end
    end

    x, y, k = (NG+1):(NG+nx), (NG+1):(NG+ny), NG+1
    primitive = [SVector{8,T}(ntuple(c -> state.primitive[i,j,k,c],8)) for i in x, j in y]
    areas = (geometry.metrics[1][NG+1,NG+1,k], geometry.metrics[5][NG+1,NG+1,k])
    (; faces_x, faces_y, edges) = RelativisticHydro._rmhd_planar_face_edges(model,
        primitive, view(state.faces[1],x,y,k), view(state.faces[2],x,y,k), areas, spacing, 2)

    # The z direction has no flux difference. Clear its slots and the
    # unused tangential padding as part of producing this stage.
    foreach(buffer -> fill!(buffer,zero(T)), (transport.fluxes...,transport.edges...))
    halo = STRUCTURED_FLUX_TANGENTIAL_HALO
    dx, dy, dz = spacing
    for j in 1:ny, i in 1:nx+1
        face = faces_x[mod1(i,nx),j]
        for c in 1:8
            transport.fluxes[1][i,j+halo,1+halo,c] = face.flux[c]*areas[1]
        end
    end
    for j in 1:ny+1, i in 1:nx
        face = faces_y[i,mod1(j,ny)]
        for c in 1:8
            transport.fluxes[2][i+halo,j,1+halo,c] = face.flux[c]*areas[2]
        end
    end
    for j in 1:ny+1, i in 1:nx+1
        px, py = mod1(i,nx), mod1(j,ny)
        # F_y(Bz)=-Ex and F_x(Bz)=Ey. Identical z-plane copies give
        # the same Bz update on both extrusion faces.
        transport.edges[1][i,j,:] .= -dx*faces_y[px,py].flux[8]
        transport.edges[2][i,j,:] .= dy*faces_x[px,py].flux[8]
        transport.edges[3][i,j,:] .= dz*edges[px,py].value
    end
    boundary!==nothing && rmhd_zero_conducting_wall_edges!(transport,geometry.dimensions,boundary)
    return maximum(edge -> edge.rate,edges)
end
