# Resistive electromotive force, energy transport and Joule operators.

function ct_compute_resistive_cell_emf_kernel!(
    emf_x, emf_y, emf_z, Q,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    Vol, nxp, nyp, nzp, background_cell=nothing,
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    ng = Int32(NG)
    if i < ng || i > nxp+ng+Int32(1) ||
       j < ng || j > nyp+ng+Int32(1) ||
       k < ng || k > nzp+ng+Int32(1)
        return
    end
    @inbounds current = ct_green_gauss_curl_b(
        Q,
        Areai, nxi, nyi, nzi,
        Areaj, nxj, nyj, nzj,
        Areak, nxk, nyk, nzk,
        Vol[i,j,k], i, j, k, background_cell,
    )
    @inbounds begin
        emf_x[i,j,k] = FT(η_mhd)*current[1]
        emf_y[i,j,k] = FT(η_mhd)*current[2]
        emf_z[i,j,k] = FT(η_mhd)*current[3]
    end
    return
end

@inline function _ct_resistive_energy_flux_from_edges_kernel!(
    flux, Q, face_b, background_face, Ex_edge, Ey_edge, Ez_edge,
    area_array, nx_array, ny_array, nz_array, x, y, z,
    nxp, nyp, nzp, additive, ::Val{DIRECTION},
) where {DIRECTION}
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if DIRECTION == 1
        (i > nxp+Int32(1) || j > nyp || k > nzp) && return
    elseif DIRECTION == 2
        (i > nxp || j > nyp+Int32(1) || k > nzp) && return
    else
        (i > nxp || j > nyp || k > nzp+Int32(1)) && return
    end

    ng = Int32(NG)
    half = FT(0.5)
    ni, nj, nk = i+ng, j+ng, k+ng
    @inbounds if DIRECTION == 1
        tangent_ax = half*((x[ni,nj+1,nk]-x[ni,nj,nk]) +
                           (x[ni,nj+1,nk+1]-x[ni,nj,nk+1]))
        tangent_ay = half*((y[ni,nj+1,nk]-y[ni,nj,nk]) +
                           (y[ni,nj+1,nk+1]-y[ni,nj,nk+1]))
        tangent_az = half*((z[ni,nj+1,nk]-z[ni,nj,nk]) +
                           (z[ni,nj+1,nk+1]-z[ni,nj,nk+1]))
        tangent_bx = half*((x[ni,nj,nk+1]-x[ni,nj,nk]) +
                           (x[ni,nj+1,nk+1]-x[ni,nj+1,nk]))
        tangent_by = half*((y[ni,nj,nk+1]-y[ni,nj,nk]) +
                           (y[ni,nj+1,nk+1]-y[ni,nj+1,nk]))
        tangent_bz = half*((z[ni,nj,nk+1]-z[ni,nj,nk]) +
                           (z[ni,nj+1,nk+1]-z[ni,nj+1,nk]))
        line_a = half*(Ey_edge[i,j,k] + Ey_edge[i,j,k+1])
        line_b = half*(Ez_edge[i,j,k] + Ez_edge[i,j+1,k])
        gi, gj, gk = ni, nj, nk
        li, lj, lk = gi-Int32(1), gj, gk
        ri, rj, rk = gi, gj, gk
        offset = STRUCTURED_FLUX_TANGENTIAL_HALO
        fi, fj, fk = i, j+offset, k+offset
    elseif DIRECTION == 2
        tangent_ax = half*((x[ni+1,nj,nk]-x[ni,nj,nk]) +
                           (x[ni+1,nj,nk+1]-x[ni,nj,nk+1]))
        tangent_ay = half*((y[ni+1,nj,nk]-y[ni,nj,nk]) +
                           (y[ni+1,nj,nk+1]-y[ni,nj,nk+1]))
        tangent_az = half*((z[ni+1,nj,nk]-z[ni,nj,nk]) +
                           (z[ni+1,nj,nk+1]-z[ni,nj,nk+1]))
        tangent_bx = half*((x[ni,nj,nk+1]-x[ni,nj,nk]) +
                           (x[ni+1,nj,nk+1]-x[ni+1,nj,nk]))
        tangent_by = half*((y[ni,nj,nk+1]-y[ni,nj,nk]) +
                           (y[ni+1,nj,nk+1]-y[ni+1,nj,nk]))
        tangent_bz = half*((z[ni,nj,nk+1]-z[ni,nj,nk]) +
                           (z[ni+1,nj,nk+1]-z[ni+1,nj,nk]))
        line_a = half*(Ex_edge[i,j,k] + Ex_edge[i,j,k+1])
        line_b = half*(Ez_edge[i,j,k] + Ez_edge[i+1,j,k])
        gi, gj, gk = ni, nj, nk
        li, lj, lk = gi, gj-Int32(1), gk
        ri, rj, rk = gi, gj, gk
        offset = STRUCTURED_FLUX_TANGENTIAL_HALO
        fi, fj, fk = i+offset, j, k+offset
    else
        tangent_ax = half*((x[ni+1,nj,nk]-x[ni,nj,nk]) +
                           (x[ni+1,nj+1,nk]-x[ni,nj+1,nk]))
        tangent_ay = half*((y[ni+1,nj,nk]-y[ni,nj,nk]) +
                           (y[ni+1,nj+1,nk]-y[ni,nj+1,nk]))
        tangent_az = half*((z[ni+1,nj,nk]-z[ni,nj,nk]) +
                           (z[ni+1,nj+1,nk]-z[ni,nj+1,nk]))
        tangent_bx = half*((x[ni,nj+1,nk]-x[ni,nj,nk]) +
                           (x[ni+1,nj+1,nk]-x[ni+1,nj,nk]))
        tangent_by = half*((y[ni,nj+1,nk]-y[ni,nj,nk]) +
                           (y[ni+1,nj+1,nk]-y[ni+1,nj,nk]))
        tangent_bz = half*((z[ni,nj+1,nk]-z[ni,nj,nk]) +
                           (z[ni+1,nj+1,nk]-z[ni+1,nj,nk]))
        line_a = half*(Ex_edge[i,j,k] + Ex_edge[i,j+1,k])
        line_b = half*(Ey_edge[i,j,k] + Ey_edge[i+1,j,k])
        gi, gj, gk = ni, nj, nk
        li, lj, lk = gi, gj, gk-Int32(1)
        ri, rj, rk = gi, gj, gk
        offset = STRUCTURED_FLUX_TANGENTIAL_HALO
        fi, fj, fk = i+offset, j+offset, k
    end

    @inbounds begin
        area = area_array[gi,gj,gk]
        normal_x = nx_array[gi,gj,gk]
        normal_y = ny_array[gi,gj,gk]
        normal_z = nz_array[gi,gj,gk]
        magnetic_x = half*(Q[li,lj,lk,QBX] + Q[ri,rj,rk,QBX])
        magnetic_y = half*(Q[li,lj,lk,QBY] + Q[ri,rj,rk,QBY])
        magnetic_z = half*(Q[li,lj,lk,QBZ] + Q[ri,rj,rk,QBZ])
        face_normal_b = _ct_total_face_flux(
            face_b, background_face, gi, gj, gk,
        ) / area
    end
    normal_correction = face_normal_b - (
        magnetic_x*normal_x + magnetic_y*normal_y + magnetic_z*normal_z)
    magnetic_x += normal_correction*normal_x
    magnetic_y += normal_correction*normal_y
    magnetic_z += normal_correction*normal_z
    energy_flux = ct_resistive_edge_poynting_flux(
        line_a, line_b,
        tangent_ax, tangent_ay, tangent_az,
        tangent_bx, tangent_by, tangent_bz,
        area*normal_x, area*normal_y, area*normal_z,
        magnetic_x, magnetic_y, magnetic_z,
    )
    @inbounds if additive
        flux[fi,fj,fk,5] += energy_flux
    else
        flux[fi,fj,fk,5] = energy_flux
    end
    return
end

function ct_resistive_energy_flux_i_from_edges_kernel!(
    flux, Q, face_b, Ex_edge, Ey_edge, Ez_edge,
    area, nx, ny, nz, x, y, z, nxp, nyp, nzp, additive,
    background_face=nothing,
)
    _ct_resistive_energy_flux_from_edges_kernel!(
        flux,Q,face_b,background_face,Ex_edge,Ey_edge,Ez_edge,
        area,nx,ny,nz,x,y,z,nxp,nyp,nzp,additive,Val(1))
end

function ct_resistive_energy_flux_j_from_edges_kernel!(
    flux, Q, face_b, Ex_edge, Ey_edge, Ez_edge,
    area, nx, ny, nz, x, y, z, nxp, nyp, nzp, additive,
    background_face=nothing,
)
    _ct_resistive_energy_flux_from_edges_kernel!(
        flux,Q,face_b,background_face,Ex_edge,Ey_edge,Ez_edge,
        area,nx,ny,nz,x,y,z,nxp,nyp,nzp,additive,Val(2))
end

function ct_resistive_energy_flux_k_from_edges_kernel!(
    flux, Q, face_b, Ex_edge, Ey_edge, Ez_edge,
    area, nx, ny, nz, x, y, z, nxp, nyp, nzp, additive,
    background_face=nothing,
)
    _ct_resistive_energy_flux_from_edges_kernel!(
        flux,Q,face_b,background_face,Ex_edge,Ey_edge,Ez_edge,
        area,nx,ny,nz,x,y,z,nxp,nyp,nzp,additive,Val(3))
end

# Positive edge-Hodge resistive operator. The compact face covectors are the
# exact gradient of the production LSQ2 cell magnetic energy. Applying the
# transpose CT incidence to them gives a positive edge dissipation
# E_e*(C'g)_e = alpha_e*(C'g)_e^2.
@inline function _ct_resistive_hodge_cell_q(
    area_i_lo, area_i_hi, area_j_lo, area_j_hi, area_k_lo, area_k_hi,
    flux_i_lo, flux_i_hi, flux_j_lo, flux_j_hi, flux_k_lo, flux_k_hi,
    inverse_volume,
)
    factor = _ct_cell_lsq_factorization(
        area_i_lo, area_i_hi, area_j_lo, area_j_hi, area_k_lo, area_k_hi)
    if factor === nothing
        invalid = oftype(inverse_volume, NaN)
        return SVector(invalid, invalid, invalid)
    end
    magnetic = _ct_cell_lsq_recover(factor, SVector(
        flux_i_lo, flux_i_hi, flux_j_lo, flux_j_hi, flux_k_lo, flux_k_hi))
    volume_over_area = inv(inverse_volume*factor.area_scale)
    return ((INV_MU0_SI*volume_over_area)/factor.area_scale)*
        _ct_cell_lsq_normal_solve(factor, magnetic)
end

function ct_resistive_hodge_cell_covector_kernel!(
    qx, qy, qz,
    Bx_face, By_face, Bz_face,
    B0x_face, B0y_face, B0z_face,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    inverse_volume, nxp, nyp, nzp, cell_vol=nothing,
)
    i = (blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    j = (blockIdx().y-Int32(1))*blockDim().y+threadIdx().y
    k = (blockIdx().z-Int32(1))*blockDim().z+threadIdx().z
    (i > nxp || j > nyp || k > nzp) && return
    ii, jj, kk = i+Int32(NG), j+Int32(NG), k+Int32(NG)
    @inbounds begin
        si0 = SVector(Areai[ii,jj,kk]*nxi[ii,jj,kk],
                      Areai[ii,jj,kk]*nyi[ii,jj,kk],
                      Areai[ii,jj,kk]*nzi[ii,jj,kk])
        si1 = SVector(Areai[ii+Int32(1),jj,kk]*nxi[ii+Int32(1),jj,kk],
                      Areai[ii+Int32(1),jj,kk]*nyi[ii+Int32(1),jj,kk],
                      Areai[ii+Int32(1),jj,kk]*nzi[ii+Int32(1),jj,kk])
        sj0 = SVector(Areaj[ii,jj,kk]*nxj[ii,jj,kk],
                      Areaj[ii,jj,kk]*nyj[ii,jj,kk],
                      Areaj[ii,jj,kk]*nzj[ii,jj,kk])
        sj1 = SVector(Areaj[ii,jj+Int32(1),kk]*nxj[ii,jj+Int32(1),kk],
                      Areaj[ii,jj+Int32(1),kk]*nyj[ii,jj+Int32(1),kk],
                      Areaj[ii,jj+Int32(1),kk]*nzj[ii,jj+Int32(1),kk])
        sk0 = SVector(Areak[ii,jj,kk]*nxk[ii,jj,kk],
                      Areak[ii,jj,kk]*nyk[ii,jj,kk],
                      Areak[ii,jj,kk]*nzk[ii,jj,kk])
        sk1 = SVector(Areak[ii,jj,kk+Int32(1)]*nxk[ii,jj,kk+Int32(1)],
                      Areak[ii,jj,kk+Int32(1)]*nyk[ii,jj,kk+Int32(1)],
                      Areak[ii,jj,kk+Int32(1)]*nzk[ii,jj,kk+Int32(1)])
        q = _ct_resistive_hodge_cell_q(
            si0,si1,sj0,sj1,sk0,sk1,
            _ct_total_face_flux(Bx_face,B0x_face,ii,jj,kk),
            _ct_total_face_flux(Bx_face,B0x_face,ii+Int32(1),jj,kk),
            _ct_total_face_flux(By_face,B0y_face,ii,jj,kk),
            _ct_total_face_flux(By_face,B0y_face,ii,jj+Int32(1),kk),
            _ct_total_face_flux(Bz_face,B0z_face,ii,jj,kk),
            _ct_total_face_flux(Bz_face,B0z_face,ii,jj,kk+Int32(1)),
            inverse_volume[ii,jj,kk],
        )
        pad = size(qx, 1) == nxp + Int32(2) ? Int32(1) : Int32(0)
        qx[i+pad,j+pad,k+pad], qy[i+pad,j+pad,k+pad], qz[i+pad,j+pad,k+pad] = q
        cell_vol === nothing || (cell_vol[i+pad,j+pad,k+pad] = one(FT)/inverse_volume[ii,jj,kk])
    end
    return
end

@inline _ct_resistive_node_minus(node,n,periodic) =
    node > Int32(1) ? node-Int32(1) : (periodic ? n : Int32(0))
@inline _ct_resistive_node_plus(node,n,periodic) =
    node <= n ? node : (periodic ? Int32(1) : Int32(0))

@inline function _ct_hodge_face_dot(
    area, nx, ny, nz, fi, fj, fk, qx, qy, qz, ci, cj, ck,
)
    @inbounds return area[fi, fj, fk] * (
        nx[fi, fj, fk] * qx[ci, cj, ck] +
        ny[fi, fj, fk] * qy[ci, cj, ck] +
        nz[fi, fj, fk] * qz[ci, cj, ck]
    )
end

@inline function _ct_hodge_face_covector_x!(
    gx, qx, qy, qz, Areai, nxi, nyi, nzi, cell_vol,
    periodic_x, nxp, nyp, i, j, k,
)
    ng = Int32(NG)
    qpad = size(qx, 1) == nxp + Int32(2) ? Int32(1) : Int32(0)
    gpad = size(gx, 2) == nyp + Int32(2) ? Int32(1) : Int32(0)
    fi, fj, fk = i + ng, j + ng, k + ng
    value = zero(FT)
    if qpad == Int32(1) && cell_vol !== nothing
        @inbounds if cell_vol[i, j+Int32(1), k+Int32(1)] > zero(FT)
            value += _ct_hodge_face_dot(
                Areai, nxi, nyi, nzi, fi, fj, fk,
                qx, qy, qz, i, j+Int32(1), k+Int32(1),
            )
        end
        @inbounds if cell_vol[i+Int32(1), j+Int32(1), k+Int32(1)] > zero(FT)
            value += _ct_hodge_face_dot(
                Areai, nxi, nyi, nzi, fi, fj, fk,
                qx, qy, qz, i+Int32(1), j+Int32(1), k+Int32(1),
            )
        end
    else
        left = _ct_resistive_node_minus(i, nxp, periodic_x)
        right = _ct_resistive_node_plus(i, nxp, periodic_x)
        if left > Int32(0)
            l_fi = qpad == Int32(0) ? (left + ng + Int32(1)) : fi
            value += _ct_hodge_face_dot(
                Areai, nxi, nyi, nzi, l_fi, fj, fk,
                qx, qy, qz, left + qpad, j + qpad, k + qpad,
            )
        end
        if right > Int32(0)
            r_fi = qpad == Int32(0) ? (right + ng) : fi
            value += _ct_hodge_face_dot(
                Areai, nxi, nyi, nzi, r_fi, fj, fk,
                qx, qy, qz, right + qpad, j + qpad, k + qpad,
            )
        end
    end
    @inbounds gx[i, j+gpad, k+gpad] = value
    return nothing
end

@inline function _ct_hodge_face_covector_y!(
    gy, qx, qy, qz, Areaj, nxj, nyj, nzj, cell_vol,
    periodic_y, nxp, nyp, i, j, k,
)
    ng = Int32(NG)
    qpad = size(qx, 1) == nxp + Int32(2) ? Int32(1) : Int32(0)
    gpad = size(gy, 1) == nxp + Int32(2) ? Int32(1) : Int32(0)
    fi, fj, fk = i + ng, j + ng, k + ng
    value = zero(FT)
    if qpad == Int32(1) && cell_vol !== nothing
        @inbounds if cell_vol[i+Int32(1), j, k+Int32(1)] > zero(FT)
            value += _ct_hodge_face_dot(
                Areaj, nxj, nyj, nzj, fi, fj, fk,
                qx, qy, qz, i+Int32(1), j, k+Int32(1),
            )
        end
        @inbounds if cell_vol[i+Int32(1), j+Int32(1), k+Int32(1)] > zero(FT)
            value += _ct_hodge_face_dot(
                Areaj, nxj, nyj, nzj, fi, fj, fk,
                qx, qy, qz, i+Int32(1), j+Int32(1), k+Int32(1),
            )
        end
    else
        lower = _ct_resistive_node_minus(j, nyp, periodic_y)
        upper = _ct_resistive_node_plus(j, nyp, periodic_y)
        if lower > Int32(0)
            l_fj = qpad == Int32(0) ? (lower + ng + Int32(1)) : fj
            value += _ct_hodge_face_dot(
                Areaj, nxj, nyj, nzj, fi, l_fj, fk,
                qx, qy, qz, i + qpad, lower + qpad, k + qpad,
            )
        end
        if upper > Int32(0)
            u_fj = qpad == Int32(0) ? (upper + ng) : fj
            value += _ct_hodge_face_dot(
                Areaj, nxj, nyj, nzj, fi, u_fj, fk,
                qx, qy, qz, i + qpad, upper + qpad, k + qpad,
            )
        end
    end
    @inbounds gy[i+gpad, j, k+gpad] = value
    return nothing
end

@inline function _ct_hodge_face_covector_z!(
    gz, qx, qy, qz, Areak, nxk, nyk, nzk, cell_vol,
    periodic_z, nxp, nzp, i, j, k,
)
    ng = Int32(NG)
    qpad = size(qx, 1) == nxp + Int32(2) ? Int32(1) : Int32(0)
    gpad = size(gz, 1) == nxp + Int32(2) ? Int32(1) : Int32(0)
    fi, fj, fk = i + ng, j + ng, k + ng
    value = zero(FT)
    if qpad == Int32(1) && cell_vol !== nothing
        @inbounds if cell_vol[i+Int32(1), j+Int32(1), k] > zero(FT)
            value += _ct_hodge_face_dot(
                Areak, nxk, nyk, nzk, fi, fj, fk,
                qx, qy, qz, i+Int32(1), j+Int32(1), k,
            )
        end
        @inbounds if cell_vol[i+Int32(1), j+Int32(1), k+Int32(1)] > zero(FT)
            value += _ct_hodge_face_dot(
                Areak, nxk, nyk, nzk, fi, fj, fk,
                qx, qy, qz, i+Int32(1), j+Int32(1), k+Int32(1),
            )
        end
    else
        lower = _ct_resistive_node_minus(k, nzp, periodic_z)
        upper = _ct_resistive_node_plus(k, nzp, periodic_z)
        if lower > Int32(0)
            l_fk = qpad == Int32(0) ? (lower + ng + Int32(1)) : fk
            value += _ct_hodge_face_dot(
                Areak, nxk, nyk, nzk, fi, fj, l_fk,
                qx, qy, qz, i + qpad, j + qpad, lower + qpad,
            )
        end
        if upper > Int32(0)
            u_fk = qpad == Int32(0) ? (upper + ng) : fk
            value += _ct_hodge_face_dot(
                Areak, nxk, nyk, nzk, fi, fj, u_fk,
                qx, qy, qz, i + qpad, j + qpad, upper + qpad,
            )
        end
    end
    @inbounds gz[i+gpad, j+gpad, k] = value
    return nothing
end

function ct_resistive_hodge_face_covector_kernel!(
    gx, gy, gz, qx, qy, qz,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    periodic_x, periodic_y, periodic_z, nxp, nyp, nzp,
    cell_vol,
)
    i = (blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    j = (blockIdx().y-Int32(1))*blockDim().y+threadIdx().y
    k = (blockIdx().z-Int32(1))*blockDim().z+threadIdx().z
    if i <= nxp+Int32(1) && j <= nyp && k <= nzp
        _ct_hodge_face_covector_x!(
            gx, qx, qy, qz, Areai, nxi, nyi, nzi, cell_vol,
            periodic_x, nxp, nyp, i, j, k,
        )
    end
    if i <= nxp && j <= nyp+Int32(1) && k <= nzp
        _ct_hodge_face_covector_y!(
            gy, qx, qy, qz, Areaj, nxj, nyj, nzj, cell_vol,
            periodic_y, nxp, nyp, i, j, k,
        )
    end
    if i <= nxp && j <= nyp && k <= nzp+Int32(1)
        _ct_hodge_face_covector_z!(
            gz, qx, qy, qz, Areak, nxk, nyk, nzk, cell_vol,
            periodic_z, nxp, nzp, i, j, k,
        )
    end
    return
end

function ct_resistive_hodge_face_covector_kernel!(
    gx, gy, gz, qx, qy, qz,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    periodic_x, periodic_y, periodic_z, nxp, nyp, nzp,
)
    i = (blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    j = (blockIdx().y-Int32(1))*blockDim().y+threadIdx().y
    k = (blockIdx().z-Int32(1))*blockDim().z+threadIdx().z
    ng = Int32(NG)
    if i <= nxp+Int32(1) && j <= nyp && k <= nzp
        if size(qx, 1) == nxp + Int32(2) || size(gx, 2) == nyp + Int32(2)
            _ct_hodge_face_covector_x!(
                gx, qx, qy, qz, Areai, nxi, nyi, nzi, nothing,
                periodic_x, nxp, nyp, i, j, k,
            )
        else
        left = _ct_resistive_node_minus(i,nxp,periodic_x)
        right = _ct_resistive_node_plus(i,nxp,periodic_x)
        value = zero(FT)
        @inbounds if left > 0
            li, lj, lk = left+ng, j+ng, k+ng
            value += Areai[li+Int32(1),lj,lk] * (
                nxi[li+Int32(1),lj,lk]*qx[left,j,k] +
                nyi[li+Int32(1),lj,lk]*qy[left,j,k] +
                nzi[li+Int32(1),lj,lk]*qz[left,j,k])
        end
        @inbounds if right > 0
            ri, rj, rk = right+ng, j+ng, k+ng
            value += Areai[ri,rj,rk] * (
                nxi[ri,rj,rk]*qx[right,j,k] +
                nyi[ri,rj,rk]*qy[right,j,k] +
                nzi[ri,rj,rk]*qz[right,j,k])
        end
        @inbounds gx[i,j,k] = value
        end
    end
    if i <= nxp && j <= nyp+Int32(1) && k <= nzp
        if size(qx, 1) == nxp + Int32(2) || size(gy, 1) == nxp + Int32(2)
            _ct_hodge_face_covector_y!(
                gy, qx, qy, qz, Areaj, nxj, nyj, nzj, nothing,
                periodic_y, nxp, nyp, i, j, k,
            )
        else
        lower = _ct_resistive_node_minus(j,nyp,periodic_y)
        upper = _ct_resistive_node_plus(j,nyp,periodic_y)
        value = zero(FT)
        @inbounds if lower > 0
            li, lj, lk = i+ng, lower+ng, k+ng
            value += Areaj[li,lj+Int32(1),lk] * (
                nxj[li,lj+Int32(1),lk]*qx[i,lower,k] +
                nyj[li,lj+Int32(1),lk]*qy[i,lower,k] +
                nzj[li,lj+Int32(1),lk]*qz[i,lower,k])
        end
        @inbounds if upper > 0
            ui, uj, uk = i+ng, upper+ng, k+ng
            value += Areaj[ui,uj,uk] * (
                nxj[ui,uj,uk]*qx[i,upper,k] +
                nyj[ui,uj,uk]*qy[i,upper,k] +
                nzj[ui,uj,uk]*qz[i,upper,k])
        end
        @inbounds gy[i,j,k] = value
        end
    end
    if i <= nxp && j <= nyp && k <= nzp+Int32(1)
        if size(qx, 1) == nxp + Int32(2) || size(gz, 1) == nxp + Int32(2)
            _ct_hodge_face_covector_z!(
                gz, qx, qy, qz, Areak, nxk, nyk, nzk, nothing,
                periodic_z, nxp, nzp, i, j, k,
            )
        else
        lower = _ct_resistive_node_minus(k,nzp,periodic_z)
        upper = _ct_resistive_node_plus(k,nzp,periodic_z)
        value = zero(FT)
        @inbounds if lower > 0
            li, lj, lk = i+ng, j+ng, lower+ng
            value += Areak[li,lj,lk+Int32(1)] * (
                nxk[li,lj,lk+Int32(1)]*qx[i,j,lower] +
                nyk[li,lj,lk+Int32(1)]*qy[i,j,lower] +
                nzk[li,lj,lk+Int32(1)]*qz[i,j,lower])
        end
        @inbounds if upper > 0
            ui, uj, uk = i+ng, j+ng, upper+ng
            value += Areak[ui,uj,uk] * (
                nxk[ui,uj,uk]*qx[i,j,upper] +
                nyk[ui,uj,uk]*qy[i,j,upper] +
                nzk[ui,uj,uk]*qz[i,j,upper])
        end
        @inbounds gz[i,j,k] = value
        end
    end
    return
end

@inline function _ct_resistive_real_cell_volume(inverse_volume,i,j,k)
    @inbounds return one(FT)/inverse_volume[
        i+Int32(NG),j+Int32(NG),k+Int32(NG)]
end

function ct_resistive_zero_gradient_faces(bid, face_bc, rank_coordinates, rank_dimensions)
    return ntuple(6) do face
        axis = (face+1) ÷ 2
        coordinate = isodd(face) ? 0 : rank_dimensions[axis]-1
        rank_coordinates[axis] == coordinate &&
            get(face_bc, (bid,face), BC_INTERBLOCK) == BC_ZERO_GRADIENT
    end
end

@inline function _ct_hodge_edge_length2(x, y, z, i1, j1, k1, i2, j2, k2)
    @inbounds return (x[i2, j2, k2] - x[i1, j1, k1])^2 +
                     (y[i2, j2, k2] - y[i1, j1, k1])^2 +
                     (z[i2, j2, k2] - z[i1, j1, k1])^2
end

@inline function _ct_hodge_write_edge!(edge, i, j, k, value, additive::Bool)
    @inbounds edge[i, j, k] = additive ? (edge[i, j, k] + value) : value
    return nothing
end

@inline function _ct_hodge_edge_emf_padded_x!(
    Ex_edge, gy, gz, cell_vol, x, y, z, nyp, nzp,
    zero_gradient_faces, additive::Bool, mu0_eta_four, i, j, k,
)
    ng = Int32(NG)
    @inbounds begin
        v00 = cell_vol[i+Int32(1), j, k]
        v01 = cell_vol[i+Int32(1), j, k+Int32(1)]
        v10 = cell_vol[i+Int32(1), j+Int32(1), k]
        v11 = cell_vol[i+Int32(1), j+Int32(1), k+Int32(1)]
        has_jp = (v11 > zero(FT)) || (v10 > zero(FT))
        has_jm = (v01 > zero(FT)) || (v00 > zero(FT))
        has_kp = (v11 > zero(FT)) || (v01 > zero(FT))
        has_km = (v10 > zero(FT)) || (v00 > zero(FT))
        effort = zero(FT)
        has_jp && (effort += gz[i+Int32(1), j+Int32(1), k])
        has_jm && (effort -= gz[i+Int32(1), j, k])
        has_kp && (effort -= gy[i+Int32(1), j, k+Int32(1)])
        has_km && (effort += gy[i+Int32(1), j, k])
        !has_jm && j == Int32(1) && zero_gradient_faces[3] &&
            (effort -= gz[i+Int32(1), j+Int32(1), k])
        !has_jp && j == nyp + Int32(1) && zero_gradient_faces[4] &&
            (effort += gz[i+Int32(1), j, k])
        !has_km && k == Int32(1) && zero_gradient_faces[5] &&
            (effort += gy[i+Int32(1), j, k+Int32(1)])
        !has_kp && k == nzp + Int32(1) && zero_gradient_faces[6] &&
            (effort -= gy[i+Int32(1), j, k])
        volume_sum = v00 + v01 + v10 + v11
    end
    length2 = _ct_hodge_edge_length2(
        x, y, z, i+ng, j+ng, k+ng, i+ng+Int32(1), j+ng, k+ng,
    )
    _ct_hodge_write_edge!(
        Ex_edge, i, j, k, mu0_eta_four * length2 / volume_sum * effort, additive,
    )
    return nothing
end

@inline function _ct_hodge_edge_emf_padded_y!(
    Ey_edge, gx, gz, cell_vol, x, y, z, nxp, nzp,
    zero_gradient_faces, additive::Bool, mu0_eta_four, i, j, k,
)
    ng = Int32(NG)
    @inbounds begin
        v00 = cell_vol[i, j+Int32(1), k]
        v01 = cell_vol[i, j+Int32(1), k+Int32(1)]
        v10 = cell_vol[i+Int32(1), j+Int32(1), k]
        v11 = cell_vol[i+Int32(1), j+Int32(1), k+Int32(1)]
        has_kp = (v11 > zero(FT)) || (v01 > zero(FT))
        has_km = (v10 > zero(FT)) || (v00 > zero(FT))
        has_ip = (v11 > zero(FT)) || (v10 > zero(FT))
        has_im = (v01 > zero(FT)) || (v00 > zero(FT))
        effort = zero(FT)
        has_kp && (effort += gx[i, j+Int32(1), k+Int32(1)])
        has_km && (effort -= gx[i, j+Int32(1), k])
        has_ip && (effort -= gz[i+Int32(1), j+Int32(1), k])
        has_im && (effort += gz[i, j+Int32(1), k])
        !has_km && k == Int32(1) && zero_gradient_faces[5] &&
            (effort -= gx[i, j+Int32(1), k+Int32(1)])
        !has_kp && k == nzp + Int32(1) && zero_gradient_faces[6] &&
            (effort += gx[i, j+Int32(1), k])
        !has_im && i == Int32(1) && zero_gradient_faces[1] &&
            (effort += gz[i+Int32(1), j+Int32(1), k])
        !has_ip && i == nxp + Int32(1) && zero_gradient_faces[2] &&
            (effort -= gz[i, j+Int32(1), k])
        volume_sum = v00 + v01 + v10 + v11
    end
    length2 = _ct_hodge_edge_length2(
        x, y, z, i+ng, j+ng, k+ng, i+ng, j+ng+Int32(1), k+ng,
    )
    _ct_hodge_write_edge!(
        Ey_edge, i, j, k, mu0_eta_four * length2 / volume_sum * effort, additive,
    )
    return nothing
end

@inline function _ct_hodge_edge_emf_padded_z!(
    Ez_edge, gx, gy, cell_vol, x, y, z, nxp, nyp,
    zero_gradient_faces, additive::Bool, mu0_eta_four, i, j, k,
)
    ng = Int32(NG)
    @inbounds begin
        v00 = cell_vol[i, j, k+Int32(1)]
        v01 = cell_vol[i, j+Int32(1), k+Int32(1)]
        v10 = cell_vol[i+Int32(1), j, k+Int32(1)]
        v11 = cell_vol[i+Int32(1), j+Int32(1), k+Int32(1)]
        has_ip = (v11 > zero(FT)) || (v10 > zero(FT))
        has_im = (v01 > zero(FT)) || (v00 > zero(FT))
        has_jp = (v11 > zero(FT)) || (v01 > zero(FT))
        has_jm = (v10 > zero(FT)) || (v00 > zero(FT))
        effort = zero(FT)
        has_ip && (effort += gy[i+Int32(1), j, k+Int32(1)])
        has_im && (effort -= gy[i, j, k+Int32(1)])
        has_jp && (effort -= gx[i, j+Int32(1), k+Int32(1)])
        has_jm && (effort += gx[i, j, k+Int32(1)])
        !has_im && i == Int32(1) && zero_gradient_faces[1] &&
            (effort -= gy[i+Int32(1), j, k+Int32(1)])
        !has_ip && i == nxp + Int32(1) && zero_gradient_faces[2] &&
            (effort += gy[i, j, k+Int32(1)])
        !has_jm && j == Int32(1) && zero_gradient_faces[3] &&
            (effort += gx[i, j+Int32(1), k+Int32(1)])
        !has_jp && j == nyp + Int32(1) && zero_gradient_faces[4] &&
            (effort -= gx[i, j, k+Int32(1)])
        volume_sum = v00 + v01 + v10 + v11
    end
    length2 = _ct_hodge_edge_length2(
        x, y, z, i+ng, j+ng, k+ng, i+ng, j+ng, k+ng+Int32(1),
    )
    _ct_hodge_write_edge!(
        Ez_edge, i, j, k, mu0_eta_four * length2 / volume_sum * effort, additive,
    )
    return nothing
end

function ct_resistive_hodge_edge_emf_kernel!(
    Ex_edge, Ey_edge, Ez_edge, gx, gy, gz, inverse_volume, x, y, z,
    periodic_x, periodic_y, periodic_z, nxp, nyp, nzp,
    zero_gradient_faces=ntuple(_ -> false, Val(6)),
    cell_vol=nothing,
    additive::Bool=false,
)
    i = (blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    j = (blockIdx().y-Int32(1))*blockDim().y+threadIdx().y
    k = (blockIdx().z-Int32(1))*blockDim().z+threadIdx().z
    mu0_eta_four = FT(4)*FT(η_mhd)/INV_MU0_SI
    if size(gx, 2) == nyp + Int32(2) && cell_vol !== nothing
        if i <= nxp && j <= nyp+Int32(1) && k <= nzp+Int32(1)
            _ct_hodge_edge_emf_padded_x!(
                Ex_edge, gy, gz, cell_vol, x, y, z, nyp, nzp,
                zero_gradient_faces, additive, mu0_eta_four, i, j, k,
            )
        end
        if i <= nxp+Int32(1) && j <= nyp && k <= nzp+Int32(1)
            _ct_hodge_edge_emf_padded_y!(
                Ey_edge, gx, gz, cell_vol, x, y, z, nxp, nzp,
                zero_gradient_faces, additive, mu0_eta_four, i, j, k,
            )
        end
        if i <= nxp+Int32(1) && j <= nyp+Int32(1) && k <= nzp
            _ct_hodge_edge_emf_padded_z!(
                Ez_edge, gx, gy, cell_vol, x, y, z, nxp, nyp,
                zero_gradient_faces, additive, mu0_eta_four, i, j, k,
            )
        end
        return
    end
    ng = Int32(NG)
    if i <= nxp && j <= nyp+Int32(1) && k <= nzp+Int32(1)
        jm = _ct_resistive_node_minus(j,nyp,periodic_y)
        jp = _ct_resistive_node_plus(j,nyp,periodic_y)
        km = _ct_resistive_node_minus(k,nzp,periodic_z)
        kp = _ct_resistive_node_plus(k,nzp,periodic_z)
        effort = zero(FT); volume_sum = zero(FT)
        @inbounds begin
            jp > 0 && (effort += gz[i,jp,k])
            jm > 0 && (effort -= gz[i,jm,k])
            kp > 0 && (effort -= gy[i,j,kp])
            km > 0 && (effort += gy[i,j,km])
            jm == 0 && zero_gradient_faces[3] && (effort -= gz[i,jp,k])
            jp == 0 && zero_gradient_faces[4] && (effort += gz[i,jm,k])
            km == 0 && zero_gradient_faces[5] && (effort += gy[i,j,kp])
            kp == 0 && zero_gradient_faces[6] && (effort -= gy[i,j,km])
        end
        for jj in (jm,jp), kk in (km,kp)
            jj > 0 && kk > 0 &&
                (volume_sum += _ct_resistive_real_cell_volume(
                    inverse_volume,i,jj,kk))
        end
        @inbounds length2 =
            (x[i+ng+Int32(1),j+ng,k+ng]-x[i+ng,j+ng,k+ng])^2 +
            (y[i+ng+Int32(1),j+ng,k+ng]-y[i+ng,j+ng,k+ng])^2 +
            (z[i+ng+Int32(1),j+ng,k+ng]-z[i+ng,j+ng,k+ng])^2
        _ct_hodge_write_edge!(Ex_edge, i, j, k, mu0_eta_four*length2/volume_sum*effort, additive)
    end
    if i <= nxp+Int32(1) && j <= nyp && k <= nzp+Int32(1)
        im = _ct_resistive_node_minus(i,nxp,periodic_x)
        ip = _ct_resistive_node_plus(i,nxp,periodic_x)
        km = _ct_resistive_node_minus(k,nzp,periodic_z)
        kp = _ct_resistive_node_plus(k,nzp,periodic_z)
        effort = zero(FT); volume_sum = zero(FT)
        @inbounds begin
            kp > 0 && (effort += gx[i,j,kp])
            km > 0 && (effort -= gx[i,j,km])
            ip > 0 && (effort -= gz[ip,j,k])
            im > 0 && (effort += gz[im,j,k])
            km == 0 && zero_gradient_faces[5] && (effort -= gx[i,j,kp])
            kp == 0 && zero_gradient_faces[6] && (effort += gx[i,j,km])
            im == 0 && zero_gradient_faces[1] && (effort += gz[ip,j,k])
            ip == 0 && zero_gradient_faces[2] && (effort -= gz[im,j,k])
        end
        for ii in (im,ip), kk in (km,kp)
            ii > 0 && kk > 0 &&
                (volume_sum += _ct_resistive_real_cell_volume(
                    inverse_volume,ii,j,kk))
        end
        @inbounds length2 =
            (x[i+ng,j+ng+Int32(1),k+ng]-x[i+ng,j+ng,k+ng])^2 +
            (y[i+ng,j+ng+Int32(1),k+ng]-y[i+ng,j+ng,k+ng])^2 +
            (z[i+ng,j+ng+Int32(1),k+ng]-z[i+ng,j+ng,k+ng])^2
        _ct_hodge_write_edge!(Ey_edge, i, j, k, mu0_eta_four*length2/volume_sum*effort, additive)
    end
    if i <= nxp+Int32(1) && j <= nyp+Int32(1) && k <= nzp
        im = _ct_resistive_node_minus(i,nxp,periodic_x)
        ip = _ct_resistive_node_plus(i,nxp,periodic_x)
        jm = _ct_resistive_node_minus(j,nyp,periodic_y)
        jp = _ct_resistive_node_plus(j,nyp,periodic_y)
        effort = zero(FT); volume_sum = zero(FT)
        @inbounds begin
            ip > 0 && (effort += gy[ip,j,k])
            im > 0 && (effort -= gy[im,j,k])
            jp > 0 && (effort -= gx[i,jp,k])
            jm > 0 && (effort += gx[i,jm,k])
            im == 0 && zero_gradient_faces[1] && (effort -= gy[ip,j,k])
            ip == 0 && zero_gradient_faces[2] && (effort += gy[im,j,k])
            jm == 0 && zero_gradient_faces[3] && (effort += gx[i,jp,k])
            jp == 0 && zero_gradient_faces[4] && (effort -= gx[i,jm,k])
        end
        for ii in (im,ip), jj in (jm,jp)
            ii > 0 && jj > 0 &&
                (volume_sum += _ct_resistive_real_cell_volume(
                    inverse_volume,ii,jj,k))
        end
        @inbounds length2 =
            (x[i+ng,j+ng,k+ng+Int32(1)]-x[i+ng,j+ng,k+ng])^2 +
            (y[i+ng,j+ng,k+ng+Int32(1)]-y[i+ng,j+ng,k+ng])^2 +
            (z[i+ng,j+ng,k+ng+Int32(1)]-z[i+ng,j+ng,k+ng])^2
        _ct_hodge_write_edge!(Ez_edge, i, j, k, mu0_eta_four*length2/volume_sum*effort, additive)
    end
    return
end

@inline function _ct_resistive_edge_square_over_length2(
    line_emf, x, y, z, i, j, k, di, dj, dk,
)
    ng = Int32(NG)
    @inbounds begin
        x0 = x[i+ng,j+ng,k+ng]
        y0 = y[i+ng,j+ng,k+ng]
        z0 = z[i+ng,j+ng,k+ng]
        dx = x[i+ng+di,j+ng+dj,k+ng+dk] - x0
        dy = y[i+ng+di,j+ng+dj,k+ng+dk] - y0
        dz = z[i+ng+di,j+ng+dj,k+ng+dk] - z0
        return line_emf*line_emf/(dx*dx+dy*dy+dz*dz)
    end
end

@inline function ct_resistive_hodge_joule_rate(
    Ex_edge, Ey_edge, Ez_edge, x, y, z, i, j, k,
)
    one_i = Int32(1)
    value =
        _ct_resistive_edge_square_over_length2(
            Ex_edge[i,j,k],x,y,z,i,j,k,one_i,Int32(0),Int32(0)) +
        _ct_resistive_edge_square_over_length2(
            Ex_edge[i,j+one_i,k],x,y,z,i,j+one_i,k,
            one_i,Int32(0),Int32(0)) +
        _ct_resistive_edge_square_over_length2(
            Ex_edge[i,j,k+one_i],x,y,z,i,j,k+one_i,
            one_i,Int32(0),Int32(0)) +
        _ct_resistive_edge_square_over_length2(
            Ex_edge[i,j+one_i,k+one_i],x,y,z,i,j+one_i,k+one_i,
            one_i,Int32(0),Int32(0)) +
        _ct_resistive_edge_square_over_length2(
            Ey_edge[i,j,k],x,y,z,i,j,k,Int32(0),one_i,Int32(0)) +
        _ct_resistive_edge_square_over_length2(
            Ey_edge[i+one_i,j,k],x,y,z,i+one_i,j,k,
            Int32(0),one_i,Int32(0)) +
        _ct_resistive_edge_square_over_length2(
            Ey_edge[i,j,k+one_i],x,y,z,i,j,k+one_i,
            Int32(0),one_i,Int32(0)) +
        _ct_resistive_edge_square_over_length2(
            Ey_edge[i+one_i,j,k+one_i],x,y,z,i+one_i,j,k+one_i,
            Int32(0),one_i,Int32(0)) +
        _ct_resistive_edge_square_over_length2(
            Ez_edge[i,j,k],x,y,z,i,j,k,Int32(0),Int32(0),one_i) +
        _ct_resistive_edge_square_over_length2(
            Ez_edge[i+one_i,j,k],x,y,z,i+one_i,j,k,
            Int32(0),Int32(0),one_i) +
        _ct_resistive_edge_square_over_length2(
            Ez_edge[i,j+one_i,k],x,y,z,i,j+one_i,k,
            Int32(0),Int32(0),one_i) +
        _ct_resistive_edge_square_over_length2(
            Ez_edge[i+one_i,j+one_i,k],x,y,z,i+one_i,j+one_i,k,
            Int32(0),Int32(0),one_i)
    eta = FT(η_mhd)
    eta > zero(FT) || return zero(FT)
    return INV_MU0_SI/(FT(4)*eta)*value
end

function ct_resistive_hodge_joule_rate_kernel!(
    joule_rate, Ex_edge, Ey_edge, Ez_edge, x, y, z, nxp, nyp, nzp,
)
    i = (blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    j = (blockIdx().y-Int32(1))*blockDim().y+threadIdx().y
    k = (blockIdx().z-Int32(1))*blockDim().z+threadIdx().z
    (i > nxp || j > nyp || k > nzp) && return
    @inbounds joule_rate[i,j,k] = ct_resistive_hodge_joule_rate(
        Ex_edge,Ey_edge,Ez_edge,x,y,z,i,j,k,
    )
    return
end

@inline function _ct_hodge_write_flux5!(flux, i, j, k, s, additive::Bool)
    @inbounds flux[i, j, k, 5] = additive ? (flux[i, j, k, 5] - s) : (-s)
    return nothing
end

@inline function _ct_hodge_face_energy_x!(
    flux_x, qx, qy, qz, gy, gz, Ey_edge, Ez_edge,
    Areai, nxi, nyi, nzi, cell_vol,
    periodic_x, nxp, nyp, i, j, k, additive::Bool,
)
    ng = Int32(NG)
    offset = STRUCTURED_FLUX_TANGENTIAL_HALO
    qpad = size(qx, 1) == nxp + Int32(2) ? Int32(1) : Int32(0)
    gy_pad = size(gy, 1) == nxp + Int32(2) ? Int32(1) : Int32(0)
    rate = @inbounds -(
        Ez_edge[i, j+Int32(1), k] - Ez_edge[i, j, k] -
        Ey_edge[i, j, k+Int32(1)] + Ey_edge[i, j, k]
    )
    s = zero(FT)
    if qpad == Int32(1) && gy_pad == Int32(1) && cell_vol !== nothing
        has_owner = @inbounds cell_vol[i, j+Int32(1), k+Int32(1)] > zero(FT)
        has_right = @inbounds cell_vol[i+Int32(1), j+Int32(1), k+Int32(1)] > zero(FT)
        @inbounds if has_owner && has_right
            s = -gy[i, j+Int32(1), k+Int32(1)] * Ez_edge[i, j+Int32(1), k] +
                 gz[i, j+Int32(1), k+Int32(1)] * Ey_edge[i, j, k+Int32(1)]
        end
        if has_right
            hlow = _ct_hodge_face_dot(
                Areai, nxi, nyi, nzi, i+ng, j+ng, k+ng,
                qx, qy, qz, i+Int32(1), j+Int32(1), k+Int32(1),
            )
            s += hlow * rate
        end
    else
        owner = _ct_resistive_node_minus(i, nxp, periodic_x)
        right = _ct_resistive_node_plus(i, nxp, periodic_x)
        @inbounds if owner > Int32(0) && right > Int32(0)
            s = -gy[owner+gy_pad, j+Int32(1), k+gy_pad] * Ez_edge[i, j+Int32(1), k] +
                 gz[owner+gy_pad, j+gy_pad, k+Int32(1)] * Ey_edge[i, j, k+Int32(1)]
        end
        if right > Int32(0)
            hlow = _ct_hodge_face_dot(
                Areai, nxi, nyi, nzi, right+ng, j+ng, k+ng,
                qx, qy, qz, right+qpad, j+qpad, k+qpad,
            )
            s += hlow * rate
        end
    end
    _ct_hodge_write_flux5!(flux_x, i, j+offset, k+offset, s, additive)
    return nothing
end

@inline function _ct_hodge_face_energy_y!(
    flux_y, qx, qy, qz, gx, gz, Ex_edge, Ez_edge,
    Areaj, nxj, nyj, nzj, cell_vol,
    periodic_y, nxp, nyp, i, j, k, additive::Bool,
)
    ng = Int32(NG)
    offset = STRUCTURED_FLUX_TANGENTIAL_HALO
    qpad = size(qx, 1) == nxp + Int32(2) ? Int32(1) : Int32(0)
    gpad = size(gx, 2) == nyp + Int32(2) ? Int32(1) : Int32(0)
    rate = @inbounds -(
        Ex_edge[i, j, k+Int32(1)] - Ex_edge[i, j, k] -
        Ez_edge[i+Int32(1), j, k] + Ez_edge[i, j, k]
    )
    s = zero(FT)
    if qpad == Int32(1) && gpad == Int32(1) && cell_vol !== nothing
        has_owner = @inbounds cell_vol[i+Int32(1), j, k+Int32(1)] > zero(FT)
        has_upper = @inbounds cell_vol[i+Int32(1), j+Int32(1), k+Int32(1)] > zero(FT)
        @inbounds if has_owner && has_upper
            s = gx[i+Int32(1), j, k+Int32(1)] * Ez_edge[i+Int32(1), j, k] -
                gz[i+Int32(1), j, k+Int32(1)] * Ex_edge[i, j, k+Int32(1)]
        end
        if has_upper
            hlow = _ct_hodge_face_dot(
                Areaj, nxj, nyj, nzj, i+ng, j+ng, k+ng,
                qx, qy, qz, i+Int32(1), j+Int32(1), k+Int32(1),
            )
            s += hlow * rate
        end
    else
        owner = _ct_resistive_node_minus(j, nyp, periodic_y)
        upper = _ct_resistive_node_plus(j, nyp, periodic_y)
        @inbounds if owner > Int32(0) && upper > Int32(0)
            s = gx[i+Int32(1), owner+gpad, k+gpad] * Ez_edge[i+Int32(1), j, k] -
                gz[i+gpad, owner+gpad, k+Int32(1)] * Ex_edge[i, j, k+Int32(1)]
        end
        if upper > Int32(0)
            hlow = _ct_hodge_face_dot(
                Areaj, nxj, nyj, nzj, i+ng, upper+ng, k+ng,
                qx, qy, qz, i+qpad, upper+qpad, k+qpad,
            )
            s += hlow * rate
        end
    end
    _ct_hodge_write_flux5!(flux_y, i+offset, j, k+offset, s, additive)
    return nothing
end

@inline function _ct_hodge_face_energy_z!(
    flux_z, qx, qy, qz, gx, gy, Ex_edge, Ey_edge,
    Areak, nxk, nyk, nzk, cell_vol,
    periodic_z, nxp, nyp, nzp, i, j, k, additive::Bool,
)
    ng = Int32(NG)
    offset = STRUCTURED_FLUX_TANGENTIAL_HALO
    qpad = size(qx, 1) == nxp + Int32(2) ? Int32(1) : Int32(0)
    gpad = size(gx, 2) == nyp + Int32(2) ? Int32(1) : Int32(0)
    rate = @inbounds -(
        Ey_edge[i+Int32(1), j, k] - Ey_edge[i, j, k] -
        Ex_edge[i, j+Int32(1), k] + Ex_edge[i, j, k]
    )
    s = zero(FT)
    if qpad == Int32(1) && gpad == Int32(1) && cell_vol !== nothing
        has_owner = @inbounds cell_vol[i+Int32(1), j+Int32(1), k] > zero(FT)
        has_upper = @inbounds cell_vol[i+Int32(1), j+Int32(1), k+Int32(1)] > zero(FT)
        @inbounds if has_owner && has_upper
            s = -gx[i+Int32(1), j+Int32(1), k] * Ey_edge[i+Int32(1), j, k] +
                  gy[i+Int32(1), j+Int32(1), k] * Ex_edge[i, j+Int32(1), k]
        end
        if has_upper
            hlow = _ct_hodge_face_dot(
                Areak, nxk, nyk, nzk, i+ng, j+ng, k+ng,
                qx, qy, qz, i+Int32(1), j+Int32(1), k+Int32(1),
            )
            s += hlow * rate
        end
    else
        owner = _ct_resistive_node_minus(k, nzp, periodic_z)
        upper = _ct_resistive_node_plus(k, nzp, periodic_z)
        @inbounds if owner > Int32(0) && upper > Int32(0)
            s = -gx[i+Int32(1), j+gpad, owner+gpad] * Ey_edge[i+Int32(1), j, k] +
                  gy[i+gpad, j+Int32(1), owner+gpad] * Ex_edge[i, j+Int32(1), k]
        end
        if upper > Int32(0)
            hlow = _ct_hodge_face_dot(
                Areak, nxk, nyk, nzk, i+ng, j+ng, upper+ng,
                qx, qy, qz, i+qpad, j+qpad, upper+qpad,
            )
            s += hlow * rate
        end
    end
    _ct_hodge_write_flux5!(flux_z, i+offset, j+offset, k, s, additive)
    return nothing
end

function ct_resistive_hodge_face_energy_kernel!(
    flux_x, flux_y, flux_z, qx, qy, qz, gx, gy, gz,
    Ex_edge, Ey_edge, Ez_edge,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    periodic_x, periodic_y, periodic_z, nxp, nyp, nzp,
    cell_vol, additive::Bool=false,
)
    i = (blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    j = (blockIdx().y-Int32(1))*blockDim().y+threadIdx().y
    k = (blockIdx().z-Int32(1))*blockDim().z+threadIdx().z
    if i <= nxp+Int32(1) && j <= nyp && k <= nzp
        _ct_hodge_face_energy_x!(
            flux_x, qx, qy, qz, gy, gz, Ey_edge, Ez_edge,
            Areai, nxi, nyi, nzi, cell_vol,
            periodic_x, nxp, nyp, i, j, k, additive,
        )
    end
    if i <= nxp && j <= nyp+Int32(1) && k <= nzp
        _ct_hodge_face_energy_y!(
            flux_y, qx, qy, qz, gx, gz, Ex_edge, Ez_edge,
            Areaj, nxj, nyj, nzj, cell_vol,
            periodic_y, nxp, nyp, i, j, k, additive,
        )
    end
    if i <= nxp && j <= nyp && k <= nzp+Int32(1)
        _ct_hodge_face_energy_z!(
            flux_z, qx, qy, qz, gx, gy, Ex_edge, Ey_edge,
            Areak, nxk, nyk, nzk, cell_vol,
            periodic_z, nxp, nyp, nzp, i, j, k, additive,
        )
    end
    return
end

function ct_resistive_hodge_face_energy_kernel!(
    flux_x, flux_y, flux_z, qx, qy, qz, gx, gy, gz,
    Ex_edge, Ey_edge, Ez_edge,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    periodic_x, periodic_y, periodic_z, nxp, nyp, nzp,
)
    i = (blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    j = (blockIdx().y-Int32(1))*blockDim().y+threadIdx().y
    k = (blockIdx().z-Int32(1))*blockDim().z+threadIdx().z
    ng = Int32(NG)
    offset = STRUCTURED_FLUX_TANGENTIAL_HALO
    if i <= nxp+Int32(1) && j <= nyp && k <= nzp
        owner = _ct_resistive_node_minus(i,nxp,periodic_x)
        right = _ct_resistive_node_plus(i,nxp,periodic_x)
        rate = @inbounds -(
            Ez_edge[i,j+Int32(1),k]-Ez_edge[i,j,k] -
            Ey_edge[i,j,k+Int32(1)]+Ey_edge[i,j,k])
        s = zero(FT)
        @inbounds if owner > 0 && right > 0
            s = -gy[owner,j+Int32(1),k]*Ez_edge[i,j+Int32(1),k] +
                 gz[owner,j,k+Int32(1)]*Ey_edge[i,j,k+Int32(1)]
        end
        @inbounds if right > 0
            ri, rj, rk = right+ng, j+ng, k+ng
            hlow = Areai[ri,rj,rk] * (
                nxi[ri,rj,rk]*qx[right,j,k] +
                nyi[ri,rj,rk]*qy[right,j,k] +
                nzi[ri,rj,rk]*qz[right,j,k])
            s += hlow*rate
        end
        @inbounds flux_x[i,j+offset,k+offset,5] = -s
    end
    if i <= nxp && j <= nyp+Int32(1) && k <= nzp
        owner = _ct_resistive_node_minus(j,nyp,periodic_y)
        upper = _ct_resistive_node_plus(j,nyp,periodic_y)
        rate = @inbounds -(
            Ex_edge[i,j,k+Int32(1)]-Ex_edge[i,j,k] -
            Ez_edge[i+Int32(1),j,k]+Ez_edge[i,j,k])
        s = zero(FT)
        @inbounds if owner > 0 && upper > 0
            s = gx[i+Int32(1),owner,k]*Ez_edge[i+Int32(1),j,k] -
                gz[i,owner,k+Int32(1)]*Ex_edge[i,j,k+Int32(1)]
        end
        @inbounds if upper > 0
            ui, uj, uk = i+ng, upper+ng, k+ng
            hlow = Areaj[ui,uj,uk] * (
                nxj[ui,uj,uk]*qx[i,upper,k] +
                nyj[ui,uj,uk]*qy[i,upper,k] +
                nzj[ui,uj,uk]*qz[i,upper,k])
            s += hlow*rate
        end
        @inbounds flux_y[i+offset,j,k+offset,5] = -s
    end
    if i <= nxp && j <= nyp && k <= nzp+Int32(1)
        owner = _ct_resistive_node_minus(k,nzp,periodic_z)
        upper = _ct_resistive_node_plus(k,nzp,periodic_z)
        rate = @inbounds -(
            Ey_edge[i+Int32(1),j,k]-Ey_edge[i,j,k] -
            Ex_edge[i,j+Int32(1),k]+Ex_edge[i,j,k])
        s = zero(FT)
        @inbounds if owner > 0 && upper > 0
            s = -gx[i+Int32(1),j,owner]*Ey_edge[i+Int32(1),j,k] +
                  gy[i,j+Int32(1),owner]*Ex_edge[i,j+Int32(1),k]
        end
        @inbounds if upper > 0
            ui, uj, uk = i+ng, j+ng, upper+ng
            hlow = Areak[ui,uj,uk] * (
                nxk[ui,uj,uk]*qx[i,j,upper] +
                nyk[ui,uj,uk]*qy[i,j,upper] +
                nzk[ui,uj,uk]*qz[i,j,upper])
            s += hlow*rate
        end
        @inbounds flux_z[i+offset,j+offset,k,5] = -s
    end
    return
end

@inline function ct_resistive_energy_rate(
    flux_x, flux_y, flux_z, inverse_volume, i, j, k, ii, jj, kk,
)
    tangential_offset = STRUCTURED_FLUX_TANGENTIAL_HALO
    return inverse_volume[ii,jj,kk] * (
        flux_x[i+Int32(1),j+tangential_offset,k+tangential_offset,5] -
            flux_x[i,j+tangential_offset,k+tangential_offset,5] +
        flux_y[i+tangential_offset,j+Int32(1),k+tangential_offset,5] -
            flux_y[i+tangential_offset,j,k+tangential_offset,5] +
        flux_z[i+tangential_offset,j+tangential_offset,k+Int32(1),5] -
            flux_z[i+tangential_offset,j+tangential_offset,k,5]
    )
end

@inline function ct_resistive_cell_joule_rate(
    emf_x, emf_y, emf_z, cell_i, cell_j, cell_k,
)
    FT(η_mhd) > zero(FT) || return zero(FT)
    @inbounds return INV_MU0_SI / FT(η_mhd) * (
        emf_x[cell_i,cell_j,cell_k]^2 +
        emf_y[cell_i,cell_j,cell_k]^2 +
        emf_z[cell_i,cell_j,cell_k]^2
    )
end

function ct_resistive_cell_joule_rate_kernel!(
    joule_rate, emf_x, emf_y, emf_z, nxp, nyp, nzp,
)
    local_i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    local_j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    local_k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    (local_i > nxp || local_j > nyp || local_k > nzp) && return
    @inbounds joule_rate[local_i,local_j,local_k] = ct_resistive_cell_joule_rate(
        emf_x, emf_y, emf_z,
        local_i+Int32(NG), local_j+Int32(NG), local_k+Int32(NG),
    )
    return
end

function ct_resistive_store_aux_kernel!(
    rho_e_aux, internal_current, nxp, nyp, nzp,
)
    local_i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    local_j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    local_k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    (local_i > nxp || local_j > nyp || local_k > nzp) && return
    @inbounds rho_e_aux[local_i+Int32(NG),local_j+Int32(NG),local_k+Int32(NG)] =
        internal_current[local_i,local_j,local_k]
    return
end



function ct_rkl2_energy_first_stage_kernel!(
    U, U0, E_pert, energy_previous2, energy_first,
    flux_x, flux_y, flux_z, inverse_volume,
    dt_coefficient, nxp, nyp, nzp, perturbation_base=nothing,
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if i > nxp || j > nyp || k > nzp
        return
    end
    ii, jj, kk = i+Int32(NG), j+Int32(NG), k+Int32(NG)
    @inbounds begin
        base = U[ii,jj,kk,5]
        U0[ii,jj,kk,5] = base
        increment = dt_coefficient * ct_resistive_energy_rate(
            flux_x, flux_y, flux_z, inverse_volume,
            i, j, k, ii, jj, kk,
        )
        U[ii,jj,kk,5] = base + increment
        if E_pert !== nothing && perturbation_base !== nothing
            base = E_pert[ii,jj,kk]
            perturbation_base[ii,jj,kk] = base
            E_pert[ii,jj,kk] = base + increment
        end
        energy_previous2[ii,jj,kk] = base
        energy_first[ii,jj,kk] = increment
    end
    return
end

function ct_rkl2_energy_stage_kernel!(
    U, U0, E_pert, energy_previous2, energy_first,
    flux_x, flux_y, flux_z, inverse_volume,
    rhs_dt_coefficient, mu, nu, base_weight, gamma_ratio,
    nxp, nyp, nzp, perturbation_base=nothing,
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if i > nxp || j > nyp || k > nzp
        return
    end
    ii, jj, kk = i+Int32(NG), j+Int32(NG), k+Int32(NG)
    @inbounds begin
        use_pert = E_pert !== nothing && perturbation_base !== nothing
        current = use_pert ? E_pert[ii,jj,kk] : U[ii,jj,kk,5]
        base = use_pert ? perturbation_base[ii,jj,kk] : U0[ii,jj,kk,5]
        increment = (mu-one(mu))*(current-base) +
            nu*(energy_previous2[ii,jj,kk]-base) +
            gamma_ratio*energy_first[ii,jj,kk] +
            rhs_dt_coefficient * ct_resistive_energy_rate(
                flux_x, flux_y, flux_z, inverse_volume,
                i, j, k, ii, jj, kk,
            )
        energy_previous2[ii,jj,kk] = current
        U[ii,jj,kk,5] += increment
        if use_pert
            E_pert[ii,jj,kk] = current + increment
        end
    end
    return
end

@inline function _ct_rkl2_work_cell_b(faces,metrics,ii,jj,kk)
    return _ct_recover_cell_b_from_face_fluxes(
        faces...,metrics...,CT_CELL_B_LSQ2,ii,jj,kk)
end

# After the original Joule-ledger proposal, replace its infinitesimal heat
# contribution with the same-stage conservative Poynting work and the RKL
# magnetic mix. The original face update has not yet rotated its histories.
function ct_rkl2_ledger_work_prepare_kernel!(
    internal_current,internal_base,internal_previous2,internal_first,joule_rate,
    U,fluxes,inverse_volume,current_faces,base_faces,previous2_faces,first_faces,
    background_faces,metrics,rhs_dt,mu,nu,gamma_ratio,first_stage,
    nxp,nyp,nzp,
)
    i=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    j=(blockIdx().y-Int32(1))*blockDim().y+threadIdx().y
    k=(blockIdx().z-Int32(1))*blockDim().z+threadIdx().z
    (i>nxp || j>nyp || k>nzp) && return
    ii,jj,kk=i+Int32(NG),j+Int32(NG),k+Int32(NG)
    current=_ct_rkl2_work_cell_b(current_faces,metrics,ii,jj,kk)
    background=background_faces[1]===nothing ? zero(current) :
        _ct_rkl2_work_cell_b(background_faces,metrics,ii,jj,kk)
    mix_minus_current=zero(FT)
    @inbounds if first_stage
        kinetic=FT(0.5)*(U[ii,jj,kk,2]^2+U[ii,jj,kk,3]^2+U[ii,jj,kk,4]^2)/U[ii,jj,kk,1]
        total_b=current+background
        magnetic=FT(0.5)*INV_MU0_SI*dot(total_b,total_b)
        primary=U[ii,jj,kk,5]-kinetic-magnetic
        # Same primary/carrier criterion as direct pressure recovery. Do not
        # force a low-beta carrier through the ill-conditioned subtraction.
        if primary>zero(FT) && primary>=CT_DUAL_E_CONDITION_ENTER*max(kinetic+magnetic,eps(FT))
            correction=primary-internal_base[i,j,k]
            internal_current[i,j,k]+=correction
            internal_base[i,j,k]=primary
            internal_previous2[i,j,k]=primary
        end
    else
        base=_ct_rkl2_work_cell_b(base_faces,metrics,ii,jj,kk)
        previous2=_ct_rkl2_work_cell_b(previous2_faces,metrics,ii,jj,kk)
        first=_ct_rkl2_work_cell_b(first_faces,metrics,ii,jj,kk)
        mix_minus_current=ct_rkl2_magnetic_mix_minus_current(
            current,previous2,base,first,background,mu,nu,gamma_ratio,INV_MU0_SI)
    end
    rate=ct_resistive_energy_rate(fluxes...,inverse_volume,i,j,k,ii,jj,kk)
    @inbounds internal_current[i,j,k]+=rhs_dt*(rate-joule_rate[i,j,k])+mix_minus_current
    return
end

# The original CT face kernel has now stored the old current face field in
# previous2. Correct by the actual finite magnetic change, then retain the
# complete corrected first value required by later original RKL coefficients.
function ct_rkl2_ledger_work_complete_kernel!(
    internal_current,internal_first,current_faces,old_current_faces,
    background_faces,metrics,first_stage,nxp,nyp,nzp,
)
    i=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    j=(blockIdx().y-Int32(1))*blockDim().y+threadIdx().y
    k=(blockIdx().z-Int32(1))*blockDim().z+threadIdx().z
    (i>nxp || j>nyp || k>nzp) && return
    ii,jj,kk=i+Int32(NG),j+Int32(NG),k+Int32(NG)
    current=_ct_rkl2_work_cell_b(current_faces,metrics,ii,jj,kk)
    previous=_ct_rkl2_work_cell_b(old_current_faces,metrics,ii,jj,kk)
    background=background_faces[1]===nothing ? zero(current) :
        _ct_rkl2_work_cell_b(background_faces,metrics,ii,jj,kk)
    change=ct_rkl2_magnetic_energy_difference(current,previous,background,INV_MU0_SI)
    @inbounds begin
        internal_current[i,j,k]-=change
        first_stage && (internal_first[i,j,k]=internal_current[i,j,k])
    end
    return
end

function ct_rkl2_internal_first_stage_kernel!(
    U, internal_current, internal_base, internal_previous2, internal_first,
    joule_rate,
    Bx_face, By_face, Bz_face,
    B0x_face, B0y_face, B0z_face,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    dt_coefficient, recovery_mode, prepared_internal, nxp, nyp, nzp,
    E_pert=nothing, B0_cell=nothing, rho_e_aux=nothing,
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if i > nxp || j > nyp || k > nzp
        return
    end
    ii, jj, kk = i+Int32(NG), j+Int32(NG), k+Int32(NG)
    @inbounds begin
        if prepared_internal === nothing
            magnetic = _ct_recover_cell_b_from_face_fluxes(
                Bx_face,By_face,Bz_face,
                Areai,nxi,nyi,nzi,Areaj,nxj,nyj,nzj,Areak,nxk,nyk,nzk,
                recovery_mode,ii,jj,kk,B0x_face,B0y_face,B0z_face,
            )
            kinetic = FT(0.5)*(
                U[ii,jj,kk,2]^2 + U[ii,jj,kk,3]^2 + U[ii,jj,kk,4]^2
            )/U[ii,jj,kk,1]
            magnetic_energy = FT(0.5)*INV_MU0_SI*dot(magnetic,magnetic)
            if rho_e_aux !== nothing
                base = rho_e_aux[ii,jj,kk]
            elseif E_pert !== nothing && B0_cell !== nothing
                background = SVector{3,FT}(
                    B0_cell[ii,jj,kk,1],
                    B0_cell[ii,jj,kk,2],
                    B0_cell[ii,jj,kk,3],
                )
                induced = _ct_recover_cell_b_from_face_fluxes(
                    Bx_face,By_face,Bz_face,
                    Areai,nxi,nyi,nzi,Areaj,nxj,nyj,nzj,Areak,nxk,nyk,nzk,
                    recovery_mode,ii,jj,kk,
                )
                split_magnetic_energy = INV_MU0_SI * (
                    dot(background, induced) + FT(0.5)*dot(induced, induced)
                )
                base = E_pert[ii,jj,kk] - kinetic - split_magnetic_energy
            else
                base = U[ii,jj,kk,5]-kinetic-magnetic_energy
            end
        else
            base = prepared_internal[ii,jj,kk]
        end
        value = base + dt_coefficient*joule_rate[i,j,k]
        internal_base[i,j,k] = base
        internal_previous2[i,j,k] = base
        internal_first[i,j,k] = value
        internal_current[i,j,k] = value
    end
    return
end


function ct_rkl2_internal_stage_kernel!(
    internal_current, internal_base, internal_previous2, internal_first,
    joule_rate,
    rhs_dt_coefficient, mu, nu, base_weight, gamma_ratio,
    nxp, nyp, nzp,
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if i > nxp || j > nyp || k > nzp
        return
    end
    @inbounds begin
        current = internal_current[i,j,k]
        value = ct_rkl2_combine(
            current,internal_previous2[i,j,k],internal_base[i,j,k],
            internal_first[i,j,k],rhs_dt_coefficient*joule_rate[i,j,k],
            mu, nu, base_weight, gamma_ratio,
        )
        internal_previous2[i,j,k] = current
        internal_current[i,j,k] = value
    end
    return
end

function ct_rkl2_recompose_total_energy_kernel!(
    U, internal_current,
    Bx_face, By_face, Bz_face,
    B0x_face, B0y_face, B0z_face,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    recovery_mode, nxp, nyp, nzp,
    E_pert=nothing, B0_cell=nothing, rho_e_aux=nothing,
)
    i = (blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    j = (blockIdx().y-Int32(1))*blockDim().y+threadIdx().y
    k = (blockIdx().z-Int32(1))*blockDim().z+threadIdx().z
    (i > nxp || j > nyp || k > nzp) && return
    ii, jj, kk = i+Int32(NG), j+Int32(NG), k+Int32(NG)
    @inbounds begin
        magnetic = _ct_recover_cell_b_from_face_fluxes(
            Bx_face,By_face,Bz_face,
            Areai,nxi,nyi,nzi,Areaj,nxj,nyj,nzj,Areak,nxk,nyk,nzk,
            recovery_mode,ii,jj,kk,B0x_face,B0y_face,B0z_face,
        )
        kinetic = FT(0.5)*(
            U[ii,jj,kk,2]^2 + U[ii,jj,kk,3]^2 + U[ii,jj,kk,4]^2
        )/U[ii,jj,kk,1]
        magnetic_energy = FT(0.5)*INV_MU0_SI*dot(magnetic,magnetic)
        U[ii,jj,kk,5] = kinetic + magnetic_energy + internal_current[i,j,k]
        if rho_e_aux !== nothing
            rho_e_aux[ii,jj,kk] = internal_current[i,j,k]
        end
        if E_pert !== nothing && B0_cell !== nothing
            # Keep the low-beta carrier on exactly the same RKL2 stage as U5,
            # but assemble it without subtracting the O(|B0|^2) energy from
            # the just-recomposed total.  `magnetic` is total B here because
            # the frozen-background face fields were supplied to the recovery.
            b0 = SVector{3,FT}(
                B0_cell[ii,jj,kk,1],
                B0_cell[ii,jj,kk,2],
                B0_cell[ii,jj,kk,3],
            )
            induced = _ct_recover_cell_b_from_face_fluxes(
                Bx_face,By_face,Bz_face,
                Areai,nxi,nyi,nzi,Areaj,nxj,nyj,nzj,Areak,nxk,nyk,nzk,
                recovery_mode,ii,jj,kk,
            )
            split_magnetic_energy = INV_MU0_SI*(
                dot(b0,induced)+FT(0.5)*dot(induced,induced)
            )
            E_pert[ii,jj,kk] = internal_current[i,j,k] + kinetic +
                split_magnetic_energy
        end
    end
    return
end

function ct_resistive_explicit_dt_kernel!(
    dt_array, inverse_volume, area_i, area_j, area_k,
    nxp, nyp, nzp,
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if i > nxp || j > nyp || k > nzp
        return
    end
    ii, jj, kk = i+Int32(NG), j+Int32(NG), k+Int32(NG)
    @inbounds begin
        volume = one(FT) / inverse_volume[ii,jj,kk]
        ai = FT(0.5) * (area_i[ii,jj,kk] + area_i[ii+1,jj,kk])
        aj = FT(0.5) * (area_j[ii,jj,kk] + area_j[ii,jj+1,kk])
        ak = FT(0.5) * (area_k[ii,jj,kk] + area_k[ii,jj,kk+1])
        inv_dx2 = (ai/volume)^2
        inv_dy2 = (aj/volume)^2
        inv_dz2 = (ak/volume)^2
        dt_array[ii,jj,kk] = FT(0.5) /
            (FT(η_mhd)*(inv_dx2+inv_dy2+inv_dz2) + FT(1e-30))
    end
    return
end

@inline function ct_xface_resistive_edge_data(
    flux, emf_x, emf_y, emf_z,
    Areai, nxi, nyi, nzi,
    face_index, tangent_x, tangent_y, tangent_z,
    tangential_halo=Int32(STRUCTURED_FLUX_TANGENTIAL_HALO),
)
    face_i, cell_j, cell_k = face_index
    gi, gj, gk = ct_xface_geometry_indices(
        face_i, cell_j, cell_k, Int32(NG), tangential_halo,
    )
    @inbounds begin
        area = Areai[gi,gj,gk]
        normal_x = nxi[gi,gj,gk]
        normal_y = nyi[gi,gj,gk]
        normal_z = nzi[gi,gj,gk]
        face_normal_emf = ct_face_normal_cached_emf(
            emf_x, emf_y, emf_z,
            gi-Int32(1), gj, gk, gi, gj, gk,
            normal_x, normal_y, normal_z,
        )
        return ct_project_resistive_face_flux_to_edge_emf(
            flux[face_i,cell_j,cell_k,UBX],
            flux[face_i,cell_j,cell_k,UBY],
            flux[face_i,cell_j,cell_k,UBZ],
            normal_x, normal_y, normal_z,
            tangent_x, tangent_y, tangent_z,
            area, face_normal_emf,
        )
    end
end

@inline function ct_yface_resistive_edge_data(
    flux, emf_x, emf_y, emf_z,
    Areaj, nxj, nyj, nzj,
    face_index, tangent_x, tangent_y, tangent_z,
    tangential_halo=Int32(STRUCTURED_FLUX_TANGENTIAL_HALO),
)
    cell_i, face_j, cell_k = face_index
    gi, gj, gk = ct_yface_geometry_indices(
        cell_i, face_j, cell_k, Int32(NG), tangential_halo,
    )
    @inbounds begin
        area = Areaj[gi,gj,gk]
        normal_x = nxj[gi,gj,gk]
        normal_y = nyj[gi,gj,gk]
        normal_z = nzj[gi,gj,gk]
        face_normal_emf = ct_face_normal_cached_emf(
            emf_x, emf_y, emf_z,
            gi, gj-Int32(1), gk, gi, gj, gk,
            normal_x, normal_y, normal_z,
        )
        return ct_project_resistive_face_flux_to_edge_emf(
            flux[cell_i,face_j,cell_k,UBX],
            flux[cell_i,face_j,cell_k,UBY],
            flux[cell_i,face_j,cell_k,UBZ],
            normal_x, normal_y, normal_z,
            tangent_x, tangent_y, tangent_z,
            area, face_normal_emf,
        )
    end
end

@inline function ct_zface_resistive_edge_data(
    flux, emf_x, emf_y, emf_z,
    Areak, nxk, nyk, nzk,
    face_index, tangent_x, tangent_y, tangent_z,
    tangential_halo=Int32(STRUCTURED_FLUX_TANGENTIAL_HALO),
)
    cell_i, cell_j, face_k = face_index
    gi, gj, gk = ct_zface_geometry_indices(
        cell_i, cell_j, face_k, Int32(NG), tangential_halo,
    )
    @inbounds begin
        area = Areak[gi,gj,gk]
        normal_x = nxk[gi,gj,gk]
        normal_y = nyk[gi,gj,gk]
        normal_z = nzk[gi,gj,gk]
        face_normal_emf = ct_face_normal_cached_emf(
            emf_x, emf_y, emf_z,
            gi, gj, gk-Int32(1), gi, gj, gk,
            normal_x, normal_y, normal_z,
        )
        return ct_project_resistive_face_flux_to_edge_emf(
            flux[cell_i,cell_j,face_k,UBX],
            flux[cell_i,cell_j,face_k,UBY],
            flux[cell_i,cell_j,face_k,UBZ],
            normal_x, normal_y, normal_z,
            tangent_x, tangent_y, tangent_z,
            area, face_normal_emf,
        )
    end
end

@inline function _ct_junction_resistive_face_edge_data(
    face, Fv_x, Fv_y, Fv_z, emf_x, emf_y, emf_z,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    cell_i, cell_j, cell_k,
    tangent_x, tangent_y, tangent_z, nxp, nyp, nzp,
)
    normal_axis = _ct_junction_face_axis(face)
    halo = Int32(STRUCTURED_FLUX_TANGENTIAL_HALO)
    if normal_axis == Int32(1)
        face_i = _ct_junction_boundary_node(face, nxp)
        return ct_xface_resistive_edge_data(
            Fv_x, emf_x, emf_y, emf_z, Areai, nxi, nyi, nzi,
            (face_i, cell_j + halo, cell_k + halo),
            tangent_x, tangent_y, tangent_z,
        )
    elseif normal_axis == Int32(2)
        face_j = _ct_junction_boundary_node(face, nyp)
        return ct_yface_resistive_edge_data(
            Fv_y, emf_x, emf_y, emf_z, Areaj, nxj, nyj, nzj,
            (cell_i + halo, face_j, cell_k + halo),
            tangent_x, tangent_y, tangent_z,
        )
    end
    face_k = _ct_junction_boundary_node(face, nzp)
    return ct_zface_resistive_edge_data(
        Fv_z, emf_x, emf_y, emf_z, Areak, nxk, nyk, nzk,
        (cell_i + halo, cell_j + halo, face_k),
        tangent_x, tangent_y, tangent_z,
    )
end

function ct_pack_generalized_junction_resistive_payload_kernel!(
    payload, Fv_x, Fv_y, Fv_z, emf_x, emf_y, emf_z,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    x, y, z, edge_axis, face1, face2, edge_orientation,
    nxp, nyp, nzp,
)
    segment = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    segment_extent = _ct_junction_dimension(edge_axis, nxp, nyp, nzp)
    segment > segment_extent && return
    face_x = _ct_junction_face_for_axis(face1, face2, Int32(1))
    face_y = _ct_junction_face_for_axis(face1, face2, Int32(2))
    face_z = _ct_junction_face_for_axis(face1, face2, Int32(3))
    edge_i = edge_axis == Int32(1) ? segment :
        _ct_junction_boundary_node(face_x, nxp)
    edge_j = edge_axis == Int32(2) ? segment :
        _ct_junction_boundary_node(face_y, nyp)
    edge_k = edge_axis == Int32(3) ? segment :
        _ct_junction_boundary_node(face_z, nzp)
    cell_i = edge_axis == Int32(1) ? segment :
        _ct_junction_boundary_cell(face_x, nxp)
    cell_j = edge_axis == Int32(2) ? segment :
        _ct_junction_boundary_cell(face_y, nyp)
    cell_k = edge_axis == Int32(3) ? segment :
        _ct_junction_boundary_cell(face_z, nzp)
    ng = Int32(NG)
    ni, nj, nk = edge_i + ng, edge_j + ng, edge_k + ng
    next_i = edge_axis == Int32(1) ? ni + Int32(1) : ni
    next_j = edge_axis == Int32(2) ? nj + Int32(1) : nj
    next_k = edge_axis == Int32(3) ? nk + Int32(1) : nk
    @inbounds tangent_x, tangent_y, tangent_z, _ = ct_edge_geometry(
        x[next_i, next_j, next_k] - x[ni, nj, nk],
        y[next_i, next_j, next_k] - y[ni, nj, nk],
        z[next_i, next_j, next_k] - z[ni, nj, nk],
    )
    cell_emf = ct_cached_edge_emf(
        emf_x, emf_y, emf_z,
        cell_i + ng, cell_j + ng, cell_k + ng,
        tangent_x, tangent_y, tangent_z,
    )
    face1_emf = _ct_junction_resistive_face_edge_data(
        face1, Fv_x, Fv_y, Fv_z, emf_x, emf_y, emf_z,
        Areai, nxi, nyi, nzi,
        Areaj, nxj, nyj, nzj,
        Areak, nxk, nyk, nzk,
        cell_i, cell_j, cell_k,
        tangent_x, tangent_y, tangent_z, nxp, nyp, nzp,
    )
    face2_emf = _ct_junction_resistive_face_edge_data(
        face2, Fv_x, Fv_y, Fv_z, emf_x, emf_y, emf_z,
        Areai, nxi, nyi, nzi,
        Areaj, nxj, nyj, nzj,
        Areak, nxk, nyk, nzk,
        cell_i, cell_j, cell_k,
        tangent_x, tangent_y, tangent_z, nxp, nyp, nzp,
    )
    canonical_segment = edge_orientation < 0 ?
        segment_extent - segment + Int32(1) : segment
    edge_sign = edge_orientation < 0 ? -one(cell_emf) : one(cell_emf)
    @inbounds begin
        payload[CT_JUNCTION_PAYLOAD_RESISTIVE_CELL_EMF,
                canonical_segment] = edge_sign * cell_emf
        payload[CT_JUNCTION_PAYLOAD_RESISTIVE_FACE1_EMF,
                canonical_segment] = edge_sign * face1_emf
        payload[CT_JUNCTION_PAYLOAD_RESISTIVE_FACE2_EMF,
                canonical_segment] = edge_sign * face2_emf
    end
    return
end

function ct_launch_generalized_junction_resistive_payload!(
    payload, b, Fv_x, Fv_y, Fv_z, emf_x, emf_y, emf_z,
    edge_axis, face1, face2, edge_orientation,
)
    segment_count = _ct_junction_dimension(
        Int32(edge_axis), Int32(b.Nx), Int32(b.Ny), Int32(b.Nz),
    )
    thread_count = Int32(min(256, max(1, segment_count)))
    threads = (thread_count, Int32(1), Int32(1))
    blocks = (
        Int32(cld(segment_count, thread_count)), Int32(1), Int32(1),
    )
    @gpu_launch threads=threads blocks=blocks ct_pack_generalized_junction_resistive_payload_kernel!(
        payload, Fv_x, Fv_y, Fv_z, emf_x, emf_y, emf_z,
        b.Areai, b.nxi, b.nyi, b.nzi,
        b.Areaj, b.nxj, b.nyj, b.nzj,
        b.Areak, b.nxk, b.nyk, b.nzk,
        b.x, b.y, b.z,
        Int32(edge_axis), Int32(face1), Int32(face2),
        Int8(edge_orientation),
        Int32(b.Nx), Int32(b.Ny), Int32(b.Nz),
    )
    return nothing
end

function ct_add_resistive_edge_line_emf_kernel!(
    Ex_edge, Ey_edge, Ez_edge,
    Fv_x, Fv_y, Fv_z,
    emf_x, emf_y, emf_z,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    x, y, z, nxp, nyp, nzp,
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    ng = Int32(NG)
    half = FT(0.5)

    if i <= nxp+Int32(1) && j <= nyp+Int32(1) && k <= nzp
        ni = i+ng; nj = j+ng; nk = k+ng
        @inbounds tx, ty, tz, edge_length = ct_edge_geometry(
            x[ni,nj,nk+Int32(1)]-x[ni,nj,nk],
            y[ni,nj,nk+Int32(1)]-y[ni,nj,nk],
            z[ni,nj,nk+Int32(1)]-z[ni,nj,nk],
        )
        (xf_jm, xf_j), (yf_im, yf_i) = ct_ez_face_flux_indices(
            i,j,k,Int32(STRUCTURED_FLUX_TANGENTIAL_HALO),
        )
        ez_xf_jm = ct_xface_resistive_edge_data(
            Fv_x, emf_x, emf_y, emf_z, Areai, nxi, nyi, nzi,
            xf_jm, tx, ty, tz,
        )
        ez_xf_j = ct_xface_resistive_edge_data(
            Fv_x, emf_x, emf_y, emf_z, Areai, nxi, nyi, nzi,
            xf_j, tx, ty, tz,
        )
        ez_yf_im = ct_yface_resistive_edge_data(
            Fv_y, emf_x, emf_y, emf_z, Areaj, nxj, nyj, nzj,
            yf_im, tx, ty, tz,
        )
        ez_yf_i = ct_yface_resistive_edge_data(
            Fv_y, emf_x, emf_y, emf_z, Areaj, nxj, nyj, nzj,
            yf_i, tx, ty, tz,
        )
        cc_jm_im = ct_cached_edge_emf(
            emf_x, emf_y, emf_z, i-Int32(1)+ng, j-Int32(1)+ng, k+ng,
            tx, ty, tz,
        )
        cc_jm_i = ct_cached_edge_emf(
            emf_x, emf_y, emf_z, i+ng, j-Int32(1)+ng, k+ng,
            tx, ty, tz,
        )
        cc_j_im = ct_cached_edge_emf(
            emf_x, emf_y, emf_z, i-Int32(1)+ng, j+ng, k+ng,
            tx, ty, tz,
        )
        cc_j_i = ct_cached_edge_emf(
            emf_x, emf_y, emf_z, i+ng, j+ng, k+ng,
            tx, ty, tz,
        )
        @inbounds Ez_edge[i,j,k] += edge_length*ct_sg07_edge_emf(
            ez_xf_jm, ez_xf_j, ez_yf_im, ez_yf_i,
            cc_jm_im, cc_jm_i, cc_j_im, cc_j_i,
            half, half, half, half,
        )
    end

    if i <= nxp+Int32(1) && j <= nyp && k <= nzp+Int32(1)
        ni = i+ng; nj = j+ng; nk = k+ng
        @inbounds tx, ty, tz, edge_length = ct_edge_geometry(
            x[ni,nj+Int32(1),nk]-x[ni,nj,nk],
            y[ni,nj+Int32(1),nk]-y[ni,nj,nk],
            z[ni,nj+Int32(1),nk]-z[ni,nj,nk],
        )
        (xf_km, xf_k), (zf_im, zf_i) = ct_ey_face_flux_indices(
            i,j,k,Int32(STRUCTURED_FLUX_TANGENTIAL_HALO),
        )
        ey_xf_km = ct_xface_resistive_edge_data(
            Fv_x, emf_x, emf_y, emf_z, Areai, nxi, nyi, nzi,
            xf_km, tx, ty, tz,
        )
        ey_xf_k = ct_xface_resistive_edge_data(
            Fv_x, emf_x, emf_y, emf_z, Areai, nxi, nyi, nzi,
            xf_k, tx, ty, tz,
        )
        ey_zf_im = ct_zface_resistive_edge_data(
            Fv_z, emf_x, emf_y, emf_z, Areak, nxk, nyk, nzk,
            zf_im, tx, ty, tz,
        )
        ey_zf_i = ct_zface_resistive_edge_data(
            Fv_z, emf_x, emf_y, emf_z, Areak, nxk, nyk, nzk,
            zf_i, tx, ty, tz,
        )
        cc_km_im = ct_cached_edge_emf(
            emf_x, emf_y, emf_z, i-Int32(1)+ng, j+ng, k-Int32(1)+ng,
            tx, ty, tz,
        )
        cc_km_i = ct_cached_edge_emf(
            emf_x, emf_y, emf_z, i+ng, j+ng, k-Int32(1)+ng,
            tx, ty, tz,
        )
        cc_k_im = ct_cached_edge_emf(
            emf_x, emf_y, emf_z, i-Int32(1)+ng, j+ng, k+ng,
            tx, ty, tz,
        )
        cc_k_i = ct_cached_edge_emf(
            emf_x, emf_y, emf_z, i+ng, j+ng, k+ng,
            tx, ty, tz,
        )
        @inbounds Ey_edge[i,j,k] += edge_length*ct_sg07_edge_emf(
            ey_xf_km, ey_xf_k, ey_zf_im, ey_zf_i,
            cc_km_im, cc_km_i, cc_k_im, cc_k_i,
            half, half, half, half,
        )
    end

    if i <= nxp && j <= nyp+Int32(1) && k <= nzp+Int32(1)
        ni = i+ng; nj = j+ng; nk = k+ng
        @inbounds tx, ty, tz, edge_length = ct_edge_geometry(
            x[ni+Int32(1),nj,nk]-x[ni,nj,nk],
            y[ni+Int32(1),nj,nk]-y[ni,nj,nk],
            z[ni+Int32(1),nj,nk]-z[ni,nj,nk],
        )
        (yf_km, yf_k), (zf_jm, zf_j) = ct_ex_face_flux_indices(
            i,j,k,Int32(STRUCTURED_FLUX_TANGENTIAL_HALO),
        )
        ex_yf_km = ct_yface_resistive_edge_data(
            Fv_y, emf_x, emf_y, emf_z, Areaj, nxj, nyj, nzj,
            yf_km, tx, ty, tz,
        )
        ex_yf_k = ct_yface_resistive_edge_data(
            Fv_y, emf_x, emf_y, emf_z, Areaj, nxj, nyj, nzj,
            yf_k, tx, ty, tz,
        )
        ex_zf_jm = ct_zface_resistive_edge_data(
            Fv_z, emf_x, emf_y, emf_z, Areak, nxk, nyk, nzk,
            zf_jm, tx, ty, tz,
        )
        ex_zf_j = ct_zface_resistive_edge_data(
            Fv_z, emf_x, emf_y, emf_z, Areak, nxk, nyk, nzk,
            zf_j, tx, ty, tz,
        )
        cc_km_jm = ct_cached_edge_emf(
            emf_x, emf_y, emf_z, i+ng, j-Int32(1)+ng, k-Int32(1)+ng,
            tx, ty, tz,
        )
        cc_km_j = ct_cached_edge_emf(
            emf_x, emf_y, emf_z, i+ng, j+ng, k-Int32(1)+ng,
            tx, ty, tz,
        )
        cc_k_jm = ct_cached_edge_emf(
            emf_x, emf_y, emf_z, i+ng, j-Int32(1)+ng, k+ng,
            tx, ty, tz,
        )
        cc_k_j = ct_cached_edge_emf(
            emf_x, emf_y, emf_z, i+ng, j+ng, k+ng,
            tx, ty, tz,
        )
        @inbounds Ex_edge[i,j,k] += edge_length*ct_sg07_edge_emf(
            ex_yf_km, ex_yf_k, ex_zf_jm, ex_zf_j,
            cc_km_jm, cc_km_j, cc_k_jm, cc_k_j,
            half, half, half, half,
        )
    end
    return
end
