function rmhd_structured_hydro_stage_kernel!(candidate,previous,base,flux_x,flux_y,flux_z,
    inverse_volume,dt,rk_weight,cells_x,cells_y,cells_z)
    horizontal = (blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    vertical = (blockIdx().y-Int32(1))*blockDim().y+threadIdx().y
    depth = (blockIdx().z-Int32(1))*blockDim().z+threadIdx().z
    (horizontal > cells_x || vertical > cells_y || depth > cells_z) && return
    index = CartesianIndex(horizontal+NG,vertical+NG,depth+NG)
    volume_dt = inverse_volume[index]*dt
    @inbounds for component in 1:5
        difference = _structured_face_flux_difference(flux_x,flux_y,flux_z,
            horizontal,vertical,depth,component)
        updated = previous[index,component]+difference*volume_dt
        candidate[index,component] = base[index,component]+
            rk_weight*(updated-base[index,component])
    end
    return
end

rmhd_structured_hydro_stage_kernel!(conserved,base,flux_x,flux_y,flux_z,
    inverse_volume,dt,rk_weight,cells_x,cells_y,cells_z) =
    rmhd_structured_hydro_stage_kernel!(conserved,conserved,base,flux_x,flux_y,flux_z,
        inverse_volume,dt,rk_weight,cells_x,cells_y,cells_z)

function rmhd_structured_face_stage_kernel!(bx,by,bz,prev_bx,prev_by,prev_bz,
    base_bx,base_by,base_bz,ex,ey,ez,dt,rk_a,nxp,nyp,nzp)
    i = (blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    j = (blockIdx().y-Int32(1))*blockDim().y+threadIdx().y
    k = (blockIdx().z-Int32(1))*blockDim().z+threadIdx().z
    if i <= nxp + Int32(1) && j <= nyp && k <= nzp
        ii = i + NG; jj = j + NG; kk = k + NG
        jp = min(j + Int32(1), nyp + Int32(1))
        kp = min(k + Int32(1), nzp + Int32(1))
        @inbounds begin
            bx_new = ct_stokes_update_i(prev_bx[ii,jj,kk],ey[i,j,k],ey[i,j,kp],ez[i,j,k],ez[i,jp,k],dt)
            bx[ii,jj,kk] = base_bx[ii,jj,kk] + rk_a * (bx_new - base_bx[ii,jj,kk])
        end
    end
    if i <= nxp && j <= nyp + Int32(1) && k <= nzp
        ii = i + NG; jj = j + NG; kk = k + NG
        ip = min(i + Int32(1), nxp + Int32(1))
        kp = min(k + Int32(1), nzp + Int32(1))
        @inbounds begin
            by_new = ct_stokes_update_j(prev_by[ii,jj,kk],ex[i,j,k],ex[i,j,kp],ez[i,j,k],ez[ip,j,k],dt)
            by[ii,jj,kk] = base_by[ii,jj,kk] + rk_a * (by_new - base_by[ii,jj,kk])
        end
    end
    if i <= nxp && j <= nyp && k <= nzp + Int32(1)
        ii = i + NG; jj = j + NG; kk = k + NG
        ip = min(i + Int32(1), nxp + Int32(1))
        jp = min(j + Int32(1), nyp + Int32(1))
        @inbounds begin
            bz_new = ct_stokes_update_k(prev_bz[ii,jj,kk],ex[i,j,k],ex[i,jp,k],ey[i,j,k],ey[ip,j,k],dt)
            bz[ii,jj,kk] = base_bz[ii,jj,kk] + rk_a * (bz_new - base_bz[ii,jj,kk])
        end
    end
    return
end

function _rmhd_stage_hydro!(candidate,previous,base,transport,geometry,dt,rk_weight,threads)
    blocks = cld.(geometry.dimensions,threads)
    @gpu_launch threads=threads blocks=blocks rmhd_structured_hydro_stage_kernel!(
        candidate.U,previous.U,base.U,transport.fluxes...,geometry.inverse_volume,dt,rk_weight,
        Int32.(geometry.dimensions)...)
    gpu_sync()
    return nothing
end

_rmhd_stage_hydro!(candidate,base,transport,geometry,dt,rk_weight,threads) =
    _rmhd_stage_hydro!(candidate,candidate,base,transport,geometry,dt,rk_weight,threads)

function _rmhd_stage_faces!(candidate,previous,base,transport,geometry,dt,rk_weight,threads)
    blocks = cld.(geometry.dimensions .+ 1,threads)
    @gpu_launch threads=threads blocks=blocks rmhd_structured_face_stage_kernel!(
        candidate.faces...,previous.faces...,base.faces...,transport.edges...,dt,rk_weight,
        Int32.(geometry.dimensions)...)
    gpu_sync()
    return nothing
end

function _rmhd_stage_faces!(candidate,base,transport,geometry,dt,rk_weight,threads)
    blocks = cld.(geometry.dimensions .+ 1,threads)
    @gpu_launch threads=threads blocks=blocks ct_update_face_b_from_emf_kernel!(
        candidate.faces...,base.faces...,transport.edges...,dt,rk_weight,
        Int32.(geometry.dimensions)...)
    gpu_sync()
    return nothing
end
