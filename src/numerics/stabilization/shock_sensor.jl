# Pressure and CT troubled-cell shock sensors.

@inline function _shock_sensor_homogeneous_axes()
    @static if @isdefined(ct_point6_homogeneous_axes)
        return ct_point6_homogeneous_axes
    else
        return (false, false, false)
    end
end

function shockSensor(ϕ, Q, nxp, nyp, nzp, shock_flag=nothing, shock_thresh::FT=FT(0.5))
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i < 2 || i > nxp+2*NG-1 || j < 2 || j > nyp+2*NG-1 || k < 2 || k > nzp+2*NG-1
        return
    end

    hom = _shock_sensor_homogeneous_axes()

    # MHD mode: pressure-based Ducros sensor (Q[5]=p, same as compressible)
    # Falls through to the compressible pressure sensor below

    ϕx = if hom[1]
        zero(FT)
    else
        @inbounds Px1 = Q[i-1, j, k, 5]
        @inbounds Px2 = Q[i,   j, k, 5]
        @inbounds Px3 = Q[i+1, j, k, 5]
        abs(-Px1 + 2*Px2 - Px3)/(Px1 + 2*Px2 + Px3 + FT(1.0e-20))
    end
    ϕy = if hom[2]
        zero(FT)
    else
        @inbounds Py1 = Q[i, j-1, k, 5]
        @inbounds Py2 = Q[i, j,   k, 5]
        @inbounds Py3 = Q[i, j+1, k, 5]
        abs(-Py1 + 2*Py2 - Py3)/(Py1 + 2*Py2 + Py3 + FT(1.0e-20))
    end
    ϕz = if hom[3]
        zero(FT)
    else
        @inbounds Pz1 = Q[i, j, k-1, 5]
        @inbounds Pz2 = Q[i, j, k  , 5]
        @inbounds Pz3 = Q[i, j, k+1, 5]
        abs(-Pz1 + 2*Pz2 - Pz3)/(Pz1 + 2*Pz2 + Pz3 + FT(1.0e-20))
    end
    val = ϕx + ϕy + ϕz
    @inbounds ϕ[i, j, k] = val
    if shock_flag !== nothing && !(val < shock_thresh)
        @inbounds shock_flag[1] = Int32(1)
    end
    return
end

@inline function _ct_troubled_level(value, thresholds)
    if !isfinite(value) || value >= thresholds[2]
        return CT_TROUBLED_STRONG
    elseif value >= thresholds[1]
        return CT_TROUBLED_RECOVERABLE
    end
    return CT_TROUBLED_SMOOTH
end

@inline function _ct_normalized_jump(center, neighbor)
    scale = abs(center) + abs(neighbor) + FT(64)*eps(FT)
    return abs(neighbor-center)/scale
end

@inline function _ct_normalized_curvature(left, center, right)
    scale = abs(left) + FT(2)*abs(center) + abs(right) +
            FT(64)*eps(FT)
    return abs(left-FT(2)*center+right)/scale
end

@inline function _ct_normalized_vector_curvature(
    lx,ly,lz,cx,cy,cz,rx,ry,rz,
)
    dx=lx-FT(2)*cx+rx
    dy=ly-FT(2)*cy+ry
    dz=lz-FT(2)*cz+rz
    numerator=sqrt(dx*dx+dy*dy+dz*dz)
    left_norm=sqrt(lx*lx+ly*ly+lz*lz)
    center_norm=sqrt(cx*cx+cy*cy+cz*cz)
    right_norm=sqrt(rx*rx+ry*ry+rz*rz)
    scale=left_norm+FT(2)*center_norm+right_norm+FT(64)*eps(FT)
    return numerator/scale
end

@inline function _ct_cell_total_pressure(Q, i, j, k)
    @inbounds return Q[i,j,k,5] + mhd_magnetic_pressure(
        Q[i,j,k,QBX],Q[i,j,k,QBY],Q[i,j,k,QBZ],
    )
end

@inline function _ct_velocity_face_flux(
    ul,vl,wl,ur,vr,wr,area,nx,ny,nz,
)
    half = FT(0.5)
    return area*half*(
        (ul+ur)*nx + (vl+vr)*ny + (wl+wr)*nz
    )
end

function ct_troubled_cell_sensor_kernel!(
    mask,Q,inverse_volume,
    Areai,nxi,nyi,nzi,Areaj,nxj,nyj,nzj,Areak,nxk,nyk,nzk,
    nxp,nyp,nzp,
)
    i = (blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    j = (blockIdx().y-Int32(1))*blockDim().y+threadIdx().y
    k = (blockIdx().z-Int32(1))*blockDim().z+threadIdx().z
    ni,nj,nk = nxp+Int32(2)*NG,nyp+Int32(2)*NG,nzp+Int32(2)*NG
    if i > ni || j > nj || k > nk
        return
    end
    if i <= Int32(1) || i >= ni || j <= Int32(1) || j >= nj ||
       k <= Int32(1) || k >= nk
        @inbounds mask[i,j,k] = FT(CT_TROUBLED_SMOOTH)
        return
    end

    state_is_finite = true
    for component in Int32(1):Int32(Nprim)
        @inbounds state_is_finite &= isfinite(Q[i,j,k,component])
    end
    if !state_is_finite
        @inbounds mask[i,j,k] = FT(CT_TROUBLED_MAGNETIC_STRONG)
        return
    end

    @inbounds begin
        hom = _shock_sensor_homogeneous_axes()
        pressure = Q[i,j,k,5]
        rho = Q[i,j,k,1]
        bx,by,bz = Q[i,j,k,QBX],Q[i,j,k,QBY],Q[i,j,k,QBZ]
        u,v,w = Q[i,j,k,2],Q[i,j,k,3],Q[i,j,k,4]
        uim,vim,wim = Q[i-Int32(1),j,k,2],Q[i-Int32(1),j,k,3],Q[i-Int32(1),j,k,4]
        uip,vip,wip = Q[i+Int32(1),j,k,2],Q[i+Int32(1),j,k,3],Q[i+Int32(1),j,k,4]
        ujm,vjm,wjm = Q[i,j-Int32(1),k,2],Q[i,j-Int32(1),k,3],Q[i,j-Int32(1),k,4]
        ujp,vjp,wjp = Q[i,j+Int32(1),k,2],Q[i,j+Int32(1),k,3],Q[i,j+Int32(1),k,4]
        ukm,vkm,wkm = Q[i,j,k-Int32(1),2],Q[i,j,k-Int32(1),3],Q[i,j,k-Int32(1),4]
        ukp,vkp,wkp = Q[i,j,k+Int32(1),2],Q[i,j,k+Int32(1),3],Q[i,j,k+Int32(1),4]

        div_x = hom[1] ? zero(FT) : (
            _ct_velocity_face_flux(
                u,v,w,uip,vip,wip,Areai[i+Int32(1),j,k],
                nxi[i+Int32(1),j,k],nyi[i+Int32(1),j,k],nzi[i+Int32(1),j,k],
            ) -
            _ct_velocity_face_flux(
                uim,vim,wim,u,v,w,Areai[i,j,k],
                nxi[i,j,k],nyi[i,j,k],nzi[i,j,k],
            )
        )
        div_y = hom[2] ? zero(FT) : (
            _ct_velocity_face_flux(
                u,v,w,ujp,vjp,wjp,Areaj[i,j+Int32(1),k],
                nxj[i,j+Int32(1),k],nyj[i,j+Int32(1),k],nzj[i,j+Int32(1),k],
            ) -
            _ct_velocity_face_flux(
                ujm,vjm,wjm,u,v,w,Areaj[i,j,k],
                nxj[i,j,k],nyj[i,j,k],nzj[i,j,k],
            )
        )
        div_z = hom[3] ? zero(FT) : (
            _ct_velocity_face_flux(
                u,v,w,ukp,vkp,wkp,Areak[i,j,k+Int32(1)],
                nxk[i,j,k+Int32(1)],nyk[i,j,k+Int32(1)],nzk[i,j,k+Int32(1)],
            ) -
            _ct_velocity_face_flux(
                ukm,vkm,wkm,u,v,w,Areak[i,j,k],
                nxk[i,j,k],nyk[i,j,k],nzk[i,j,k],
            )
        )
        divergence = inverse_volume[i,j,k]*(div_x + div_y + div_z)
        active_area_sum =
            (hom[1] ? zero(FT) : (Areai[i,j,k] + Areai[i+Int32(1),j,k])) +
            (hom[2] ? zero(FT) : (Areaj[i,j,k] + Areaj[i,j+Int32(1),k])) +
            (hom[3] ? zero(FT) : (Areak[i,j,k] + Areak[i,j,k+Int32(1)]))
        active_face_count =
            (hom[1] ? Int32(0) : Int32(2)) +
            (hom[2] ? Int32(0) : Int32(2)) +
            (hom[3] ? Int32(0) : Int32(2))
        inverse_length = active_face_count > Int32(0) ?
            inverse_volume[i,j,k] * (active_area_sum / FT(active_face_count)) :
            zero(FT)
        sound2 = max(mhd_sound_speed_squared(rho,pressure,FT(γ)),zero(FT))
        fast2 = sound2 + max(mhd_alfven_speed_squared(bx,by,bz,rho),zero(FT))
        speed = sqrt(u*u+v*v+w*w) + sqrt(fast2)
        compression = max(-divergence,zero(FT))/(
            speed*inverse_length + FT(64)*eps(FT)
        )

        pressure_jump = zero(FT)
        total_pressure_jump = zero(FT)
        total_pressure = _ct_cell_total_pressure(Q,i,j,k)
        pim,pip = Q[i-Int32(1),j,k,5],Q[i+Int32(1),j,k,5]
        pjm,pjp = Q[i,j-Int32(1),k,5],Q[i,j+Int32(1),k,5]
        pkm,pkp = Q[i,j,k-Int32(1),5],Q[i,j,k+Int32(1),5]
        bxim,byim,bzim = Q[i-Int32(1),j,k,QBX],Q[i-Int32(1),j,k,QBY],Q[i-Int32(1),j,k,QBZ]
        bxip,byip,bzip = Q[i+Int32(1),j,k,QBX],Q[i+Int32(1),j,k,QBY],Q[i+Int32(1),j,k,QBZ]
        bxjm,byjm,bzjm = Q[i,j-Int32(1),k,QBX],Q[i,j-Int32(1),k,QBY],Q[i,j-Int32(1),k,QBZ]
        bxjp,byjp,bzjp = Q[i,j+Int32(1),k,QBX],Q[i,j+Int32(1),k,QBY],Q[i,j+Int32(1),k,QBZ]
        bxkm,bykm,bzkm = Q[i,j,k-Int32(1),QBX],Q[i,j,k-Int32(1),QBY],Q[i,j,k-Int32(1),QBZ]
        bxkp,bykp,bzkp = Q[i,j,k+Int32(1),QBX],Q[i,j,k+Int32(1),QBY],Q[i,j,k+Int32(1),QBZ]
        pressure_jump = max(
            hom[1] ? zero(FT) : _ct_normalized_jump(pressure,pim),
            hom[1] ? zero(FT) : _ct_normalized_jump(pressure,pip),
            hom[2] ? zero(FT) : _ct_normalized_jump(pressure,pjm),
            hom[2] ? zero(FT) : _ct_normalized_jump(pressure,pjp),
            hom[3] ? zero(FT) : _ct_normalized_jump(pressure,pkm),
            hom[3] ? zero(FT) : _ct_normalized_jump(pressure,pkp),
        )
        total_pressure_jump = max(
            hom[1] ? zero(FT) : _ct_normalized_jump(total_pressure,_ct_cell_total_pressure(Q,i-Int32(1),j,k)),
            hom[1] ? zero(FT) : _ct_normalized_jump(total_pressure,_ct_cell_total_pressure(Q,i+Int32(1),j,k)),
            hom[2] ? zero(FT) : _ct_normalized_jump(total_pressure,_ct_cell_total_pressure(Q,i,j-Int32(1),k)),
            hom[2] ? zero(FT) : _ct_normalized_jump(total_pressure,_ct_cell_total_pressure(Q,i,j+Int32(1),k)),
            hom[3] ? zero(FT) : _ct_normalized_jump(total_pressure,_ct_cell_total_pressure(Q,i,j,k-Int32(1))),
            hom[3] ? zero(FT) : _ct_normalized_jump(total_pressure,_ct_cell_total_pressure(Q,i,j,k+Int32(1))),
        )
        pressure_curvature = max(
            hom[1] ? zero(FT) : _ct_normalized_curvature(pim,pressure,pip),
            hom[2] ? zero(FT) : _ct_normalized_curvature(pjm,pressure,pjp),
            hom[3] ? zero(FT) : _ct_normalized_curvature(pkm,pressure,pkp),
        )
        total_pressure_curvature = max(
            hom[1] ? zero(FT) : _ct_normalized_curvature(
                _ct_cell_total_pressure(Q,i-Int32(1),j,k),
                total_pressure,
                _ct_cell_total_pressure(Q,i+Int32(1),j,k),
            ),
            hom[2] ? zero(FT) : _ct_normalized_curvature(
                _ct_cell_total_pressure(Q,i,j-Int32(1),k),
                total_pressure,
                _ct_cell_total_pressure(Q,i,j+Int32(1),k),
            ),
            hom[3] ? zero(FT) : _ct_normalized_curvature(
                _ct_cell_total_pressure(Q,i,j,k-Int32(1)),
                total_pressure,
                _ct_cell_total_pressure(Q,i,j,k+Int32(1)),
            ),
        )
        magnetic_curvature = max(
            hom[1] ? zero(FT) : _ct_normalized_vector_curvature(
                bxim,byim,bzim,bx,by,bz,bxip,byip,bzip,
            ),
            hom[2] ? zero(FT) : _ct_normalized_vector_curvature(
                bxjm,byjm,bzjm,bx,by,bz,bxjp,byjp,bzjp,
            ),
            hom[3] ? zero(FT) : _ct_normalized_vector_curvature(
                bxkm,bykm,bzkm,bx,by,bz,bxkp,bykp,bzkp,
            ),
        )
    end
    compression_level = _ct_troubled_level(
        compression,ct_troubled_compression_thresholds,
    )
    jump_level = compression_level == CT_TROUBLED_SMOOTH ?
        CT_TROUBLED_SMOOTH : max(
            _ct_troubled_level(
                pressure_jump,ct_troubled_pressure_jump_thresholds,
            ),
            _ct_troubled_level(
                total_pressure_jump,ct_troubled_total_pressure_jump_thresholds,
            ),
        )
    base_level = max(
        compression_level,
        jump_level,
        _ct_troubled_level(
            pressure_curvature,ct_troubled_pressure_curvature_thresholds,
        ),
        _ct_troubled_level(
            total_pressure_curvature,
            ct_troubled_total_pressure_curvature_thresholds,
        ),
    )
    magnetic_level = _ct_troubled_level(
        magnetic_curvature,ct_troubled_magnetic_curvature_thresholds,
    )
    # CT_TROUBLED_STRONG remains the ordinary pressure/compression category.
    # Only a strong magnetic-vector curvature gets the dedicated Level 3 that
    # permits a piecewise-constant evolved state at the current sheet.
    level = magnetic_level >= CT_TROUBLED_STRONG ?
        CT_TROUBLED_MAGNETIC_STRONG : max(base_level,magnetic_level)
    @inbounds mask[i,j,k] = FT(level)
    return
end
