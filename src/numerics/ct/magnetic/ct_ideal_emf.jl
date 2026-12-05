# Ideal edge electromotive force construction and limiter scaling.

# Metric-aware SG07 helpers operate on face magnetic fluxes and edge line EMFs.

@inline function ct_xface_edge_data(
    flux, rho_sum, U_stage, Q_stage, Areai, nxi, nyi, nzi, Vol,
    face_index, tangent_x, tangent_y, tangent_z, dt,
    flux_halo::Int32=Int32(1),
)
    face_i, cell_j, cell_k = face_index
    ng = Int32(NG)
    gi, gj, gk = face_i+ng, cell_j+ng-flux_halo, cell_k+ng-flux_halo
    @inbounds begin
        area = Areai[gi, gj, gk]
        normal_x = nxi[gi, gj, gk]
        normal_y = nyi[gi, gj, gk]
        normal_z = nzi[gi, gj, gk]
        face_normal_emf = ct_face_normal_emf_from_state_pair(
            U_stage, Q_stage,
            gi-Int32(1), gj, gk,
            gi, gj, gk,
            normal_x, normal_y, normal_z,
        )
        emf = ct_project_face_flux_to_edge_emf(
            flux[face_i, cell_j, cell_k, UBX],
            flux[face_i, cell_j, cell_k, UBY],
            flux[face_i, cell_j, cell_k, UBZ],
            normal_x, normal_y, normal_z,
            tangent_x, tangent_y, tangent_z, area, face_normal_emf,
        )
        density_flux = flux[face_i, cell_j, cell_k, 1] / area
        spacing = ct_face_normal_spacing(
            Vol[gi-Int32(1), gj, gk], Vol[gi, gj, gk], area,
        )
        weight = ct_emf_weight_from_density_sum(
            density_flux, rho_sum[face_i, cell_j, cell_k], spacing, dt,
        )
    end
    return emf, weight
end

@inline function ct_yface_edge_data(
    flux, rho_sum, U_stage, Q_stage, Areaj, nxj, nyj, nzj, Vol,
    face_index, tangent_x, tangent_y, tangent_z, dt,
    flux_halo::Int32=Int32(1),
)
    cell_i, face_j, cell_k = face_index
    ng = Int32(NG)
    gi, gj, gk = cell_i+ng-flux_halo, face_j+ng, cell_k+ng-flux_halo
    @inbounds begin
        area = Areaj[gi, gj, gk]
        normal_x = nxj[gi, gj, gk]
        normal_y = nyj[gi, gj, gk]
        normal_z = nzj[gi, gj, gk]
        face_normal_emf = ct_face_normal_emf_from_state_pair(
            U_stage, Q_stage,
            gi, gj-Int32(1), gk,
            gi, gj, gk,
            normal_x, normal_y, normal_z,
        )
        emf = ct_project_face_flux_to_edge_emf(
            flux[cell_i, face_j, cell_k, UBX],
            flux[cell_i, face_j, cell_k, UBY],
            flux[cell_i, face_j, cell_k, UBZ],
            normal_x, normal_y, normal_z,
            tangent_x, tangent_y, tangent_z, area, face_normal_emf,
        )
        density_flux = flux[cell_i, face_j, cell_k, 1] / area
        spacing = ct_face_normal_spacing(
            Vol[gi, gj-Int32(1), gk], Vol[gi, gj, gk], area,
        )
        weight = ct_emf_weight_from_density_sum(
            density_flux, rho_sum[cell_i, face_j, cell_k], spacing, dt,
        )
    end
    return emf, weight
end

@inline function ct_zface_edge_data(
    flux, rho_sum, U_stage, Q_stage, Areak, nxk, nyk, nzk, Vol,
    face_index, tangent_x, tangent_y, tangent_z, dt,
    flux_halo::Int32=Int32(1),
)
    cell_i, cell_j, face_k = face_index
    ng = Int32(NG)
    gi, gj, gk = cell_i+ng-flux_halo, cell_j+ng-flux_halo, face_k+ng
    @inbounds begin
        area = Areak[gi, gj, gk]
        normal_x = nxk[gi, gj, gk]
        normal_y = nyk[gi, gj, gk]
        normal_z = nzk[gi, gj, gk]
        face_normal_emf = ct_face_normal_emf_from_state_pair(
            U_stage, Q_stage,
            gi, gj, gk-Int32(1),
            gi, gj, gk,
            normal_x, normal_y, normal_z,
        )
        emf = ct_project_face_flux_to_edge_emf(
            flux[cell_i, cell_j, face_k, UBX],
            flux[cell_i, cell_j, face_k, UBY],
            flux[cell_i, cell_j, face_k, UBZ],
            normal_x, normal_y, normal_z,
            tangent_x, tangent_y, tangent_z, area, face_normal_emf,
        )
        density_flux = flux[cell_i, cell_j, face_k, 1] / area
        spacing = ct_face_normal_spacing(
            Vol[gi, gj, gk-Int32(1)], Vol[gi, gj, gk], area,
        )
        weight = ct_emf_weight_from_density_sum(
            density_flux, rho_sum[cell_i, cell_j, face_k], spacing, dt,
        )
    end
    return emf, weight
end

@inline _ct_junction_face_axis(face::Int32) = (face + Int32(1)) ÷ Int32(2)

@inline function _ct_junction_dimension(axis, nxp, nyp, nzp)
    return axis == Int32(1) ? nxp : (axis == Int32(2) ? nyp : nzp)
end

@inline function _ct_junction_face_for_axis(face1, face2, axis)
    return _ct_junction_face_axis(face1) == axis ? face1 : face2
end

@inline function _ct_junction_boundary_node(face, extent)
    return isodd(face) ? Int32(1) : extent + Int32(1)
end

@inline function _ct_junction_boundary_cell(face, extent)
    return isodd(face) ? Int32(1) : extent
end

@inline function _ct_junction_inward_face_normal(
    face,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    cell_i, cell_j, cell_k, nxp, nyp, nzp,
)
    normal_axis = _ct_junction_face_axis(face)
    halo = Int32(STRUCTURED_FLUX_TANGENTIAL_HALO)
    if normal_axis == Int32(1)
        face_i = _ct_junction_boundary_node(face, nxp)
        gi, gj, gk = ct_xface_geometry_indices(
            face_i, cell_j + halo, cell_k + halo, Int32(NG), halo,
        )
        @inbounds normal_x, normal_y, normal_z =
            nxi[gi,gj,gk], nyi[gi,gj,gk], nzi[gi,gj,gk]
    elseif normal_axis == Int32(2)
        face_j = _ct_junction_boundary_node(face, nyp)
        gi, gj, gk = ct_yface_geometry_indices(
            cell_i + halo, face_j, cell_k + halo, Int32(NG), halo,
        )
        @inbounds normal_x, normal_y, normal_z =
            nxj[gi,gj,gk], nyj[gi,gj,gk], nzj[gi,gj,gk]
    else
        face_k = _ct_junction_boundary_node(face, nzp)
        gi, gj, gk = ct_zface_geometry_indices(
            cell_i + halo, cell_j + halo, face_k, Int32(NG), halo,
        )
        @inbounds normal_x, normal_y, normal_z =
            nxk[gi,gj,gk], nyk[gi,gj,gk], nzk[gi,gj,gk]
    end
    # Metric normals point in the positive computational direction.  At a
    # low/high boundary the inward physical normal therefore has sign +/-.
    inward_sign = isodd(face) ? one(normal_x) : -one(normal_x)
    return inward_sign*normal_x, inward_sign*normal_y,
           inward_sign*normal_z
end

@inline function _ct_junction_sector_angle(
    normal1_x, normal1_y, normal1_z,
    normal2_x, normal2_y, normal2_z,
    tangent_x, tangent_y, tangent_z,
)
    tangent_dot_1 = normal1_x*tangent_x + normal1_y*tangent_y +
                    normal1_z*tangent_z
    tangent_dot_2 = normal2_x*tangent_x + normal2_y*tangent_y +
                    normal2_z*tangent_z
    projected1_x = normal1_x - tangent_dot_1*tangent_x
    projected1_y = normal1_y - tangent_dot_1*tangent_y
    projected1_z = normal1_z - tangent_dot_1*tangent_z
    projected2_x = normal2_x - tangent_dot_2*tangent_x
    projected2_y = normal2_y - tangent_dot_2*tangent_y
    projected2_z = normal2_z - tangent_dot_2*tangent_z
    norm_product = sqrt(
        (projected1_x^2 + projected1_y^2 + projected1_z^2) *
        (projected2_x^2 + projected2_y^2 + projected2_z^2),
    )
    norm_product > eps(typeof(norm_product)) ||
        return oftype(norm_product, NaN)
    cosine = (projected1_x*projected2_x +
              projected1_y*projected2_y +
              projected1_z*projected2_z) / norm_product
    cosine = max(-one(cosine), min(one(cosine), cosine))
    return oftype(cosine, pi) - acos(cosine)
end

@inline function _ct_junction_face_edge_data(
    face,
    Fx, Fy, Fz, rho_sum_x, rho_sum_y, rho_sum_z,
    U_stage, Q_stage,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    Vol, cell_i, cell_j, cell_k,
    tangent_x, tangent_y, tangent_z, dt, nxp, nyp, nzp,
)
    normal_axis = _ct_junction_face_axis(face)
    halo = Int32(STRUCTURED_FLUX_TANGENTIAL_HALO)
    if normal_axis == Int32(1)
        face_i = _ct_junction_boundary_node(face, nxp)
        return ct_xface_edge_data(
            Fx, rho_sum_x, U_stage, Q_stage,
            Areai, nxi, nyi, nzi, Vol,
            (face_i, cell_j + halo, cell_k + halo),
            tangent_x, tangent_y, tangent_z, dt, halo,
        )
    elseif normal_axis == Int32(2)
        face_j = _ct_junction_boundary_node(face, nyp)
        return ct_yface_edge_data(
            Fy, rho_sum_y, U_stage, Q_stage,
            Areaj, nxj, nyj, nzj, Vol,
            (cell_i + halo, face_j, cell_k + halo),
            tangent_x, tangent_y, tangent_z, dt, halo,
        )
    end
    face_k = _ct_junction_boundary_node(face, nzp)
    return ct_zface_edge_data(
        Fz, rho_sum_z, U_stage, Q_stage,
        Areak, nxk, nyk, nzk, Vol,
        (cell_i + halo, cell_j + halo, face_k),
        tangent_x, tangent_y, tangent_z, dt, halo,
    )
end

function ct_pack_generalized_junction_payload_kernel!(
    payload,
    Fx, Fy, Fz, rho_sum_x, rho_sum_y, rho_sum_z,
    U_stage, Q_stage, fofc_flags,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    Vol, x, y, z, dt,
    edge_axis, face1, face2,
    edge_orientation, face1_normal_orientation,
    face2_normal_orientation, nxp, nyp, nzp,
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
    @inbounds tangent_x, tangent_y, tangent_z, edge_length = ct_edge_geometry(
        x[next_i, next_j, next_k] - x[ni, nj, nk],
        y[next_i, next_j, next_k] - y[ni, nj, nk],
        z[next_i, next_j, next_k] - z[ni, nj, nk],
    )
    normal1_x, normal1_y, normal1_z = _ct_junction_inward_face_normal(
        face1,
        Areai, nxi, nyi, nzi,
        Areaj, nxj, nyj, nzj,
        Areak, nxk, nyk, nzk,
        cell_i, cell_j, cell_k, nxp, nyp, nzp,
    )
    normal2_x, normal2_y, normal2_z = _ct_junction_inward_face_normal(
        face2,
        Areai, nxi, nyi, nzi,
        Areaj, nxj, nyj, nzj,
        Areak, nxk, nyk, nzk,
        cell_i, cell_j, cell_k, nxp, nyp, nzp,
    )
    sector_angle = _ct_junction_sector_angle(
        normal1_x, normal1_y, normal1_z,
        normal2_x, normal2_y, normal2_z,
        tangent_x, tangent_y, tangent_z,
    )
    cell_emf = ct_cell_centered_edge_emf_from_state(
        U_stage, Q_stage,
        cell_i + ng, cell_j + ng, cell_k + ng,
        tangent_x, tangent_y, tangent_z,
    )
    face1_emf, face1_weight = _ct_junction_face_edge_data(
        face1,
        Fx, Fy, Fz, rho_sum_x, rho_sum_y, rho_sum_z,
        U_stage, Q_stage,
        Areai, nxi, nyi, nzi,
        Areaj, nxj, nyj, nzj,
        Areak, nxk, nyk, nzk,
        Vol, cell_i, cell_j, cell_k,
        tangent_x, tangent_y, tangent_z, dt, nxp, nyp, nzp,
    )
    face2_emf, face2_weight = _ct_junction_face_edge_data(
        face2,
        Fx, Fy, Fz, rho_sum_x, rho_sum_y, rho_sum_z,
        U_stage, Q_stage,
        Areai, nxi, nyi, nzi,
        Areaj, nxj, nyj, nzj,
        Areak, nxk, nyk, nzk,
        Vol, cell_i, cell_j, cell_k,
        tangent_x, tangent_y, tangent_z, dt, nxp, nyp, nzp,
    )

    canonical_segment = edge_orientation < 0 ?
        segment_extent - segment + Int32(1) : segment
    edge_sign = edge_orientation < 0 ? -one(cell_emf) : one(cell_emf)
    @inbounds begin
        payload[CT_JUNCTION_PAYLOAD_CELL_EMF, canonical_segment] =
            edge_sign * cell_emf
        payload[CT_JUNCTION_PAYLOAD_FACE1_EMF, canonical_segment] =
            edge_sign * face1_emf
        payload[CT_JUNCTION_PAYLOAD_FACE1_WEIGHT, canonical_segment] =
            face1_normal_orientation < 0 ?
            one(face1_weight) - face1_weight : face1_weight
        payload[CT_JUNCTION_PAYLOAD_FACE2_EMF, canonical_segment] =
            edge_sign * face2_emf
        payload[CT_JUNCTION_PAYLOAD_FACE2_WEIGHT, canonical_segment] =
            face2_normal_orientation < 0 ?
            one(face2_weight) - face2_weight : face2_weight
        payload[CT_JUNCTION_PAYLOAD_EDGE_LENGTH, canonical_segment] =
            edge_length
        payload[CT_JUNCTION_PAYLOAD_RESISTIVE_CELL_EMF,
                canonical_segment] = zero(cell_emf)
        payload[CT_JUNCTION_PAYLOAD_RESISTIVE_FACE1_EMF,
                canonical_segment] = zero(cell_emf)
        payload[CT_JUNCTION_PAYLOAD_RESISTIVE_FACE2_EMF,
                canonical_segment] = zero(cell_emf)
        payload[CT_JUNCTION_PAYLOAD_SECTOR_ANGLE, canonical_segment] =
            sector_angle
        flag_value = fofc_flags === nothing ? -one(cell_emf) :
            fofc_flags[cell_i+ng,cell_j+ng,cell_k+ng,1]
        payload[CT_JUNCTION_PAYLOAD_FOFC_SCALE, canonical_segment] =
            ct_fofc_flag_scale(flag_value)
    end
    return
end

function ct_launch_generalized_junction_payload!(
    payload, b,
    Fx, Fy, Fz, rho_sum_x, rho_sum_y, rho_sum_z, dt,
    edge_axis, face1, face2, edge_orientation,
    face1_normal_orientation, face2_normal_orientation,
)
    segment_count = _ct_junction_dimension(
        Int32(edge_axis), Int32(b.Nx), Int32(b.Ny), Int32(b.Nz),
    )
    thread_count = Int32(min(256, max(1, segment_count)))
    threads = (thread_count, Int32(1), Int32(1))
    blocks = (
        Int32(cld(segment_count, thread_count)), Int32(1), Int32(1),
    )
    fofc_flags = hasproperty(b,:fofc_flag) ? b.fofc_flag : nothing
    @gpu_launch threads=threads blocks=blocks ct_pack_generalized_junction_payload_kernel!(
        payload,
        Fx, Fy, Fz, rho_sum_x, rho_sum_y, rho_sum_z,
        b.U, b.Q, fofc_flags,
        b.Areai, b.nxi, b.nyi, b.nzi,
        b.Areaj, b.nxj, b.nyj, b.nzj,
        b.Areak, b.nxk, b.nyk, b.nzk,
        b.Vol, b.x, b.y, b.z, FT(dt),
        Int32(edge_axis), Int32(face1), Int32(face2),
        Int8(edge_orientation),
        Int8(face1_normal_orientation), Int8(face2_normal_orientation),
        Int32(b.Nx), Int32(b.Ny), Int32(b.Nz),
    )
    return nothing
end

# Metric-aware SG07 operator. Face fluxes are projected onto a common physical
# edge tangent, and the result is stored as an oriented line-integrated EMF.
@inline function ct_junction_edge_masked(
    mask::UInt16, axis::Int32, i, j, k, nxp, nyp, nzp,
)
    iszero(mask) && return false
    first_high = false
    second_high = false
    if axis == Int32(1)
        (j == Int32(1) || j == nyp + Int32(1)) || return false
        (k == Int32(1) || k == nzp + Int32(1)) || return false
        first_high = j == nyp + Int32(1)
        second_high = k == nzp + Int32(1)
    elseif axis == Int32(2)
        (i == Int32(1) || i == nxp + Int32(1)) || return false
        (k == Int32(1) || k == nzp + Int32(1)) || return false
        first_high = i == nxp + Int32(1)
        second_high = k == nzp + Int32(1)
    else
        (i == Int32(1) || i == nxp + Int32(1)) || return false
        (j == Int32(1) || j == nyp + Int32(1)) || return false
        first_high = i == nxp + Int32(1)
        second_high = j == nyp + Int32(1)
    end
    bit_index = Int32(4) * (axis - Int32(1)) +
        Int32(2) * Int32(first_high) + Int32(second_high)
    return (mask & (UInt16(1) << bit_index)) != UInt16(0)
end

@inline ct_fofc_edge_activity(::Nothing, axis, i, j, k) = (false,one(FT))

@inline function ct_fofc_edge_activity(flags, axis::Int32, i, j, k)
    ng = Int32(NG)
    if axis == Int32(1)
        cells = (
            (i,j-Int32(1),k-Int32(1)),(i,j,k-Int32(1)),
            (i,j-Int32(1),k),(i,j,k),
        )
    elseif axis == Int32(2)
        cells = (
            (i-Int32(1),j,k-Int32(1)),(i,j,k-Int32(1)),
            (i-Int32(1),j,k),(i,j,k),
        )
    else
        cells = (
            (i-Int32(1),j-Int32(1),k),(i,j-Int32(1),k),
            (i-Int32(1),j,k),(i,j,k),
        )
    end
    active = false
    scale = one(FT)
    for cell in cells
        @inbounds value = flags[cell[1]+ng,cell[2]+ng,cell[3]+ng,1]
        ct_fofc_flag_is_active(value) || continue
        active = true
        scale = min(scale,ct_fofc_flag_scale(value))
    end
    return active,scale
end

@inline ct_fofc_edge_flagged(::Nothing, axis, i, j, k) = false

@inline function ct_fofc_edge_flagged(flags, axis, i, j, k)
    active,_ = ct_fofc_edge_activity(flags,axis,i,j,k)
    return active
end

@inline ct_shock_edge_flagged(
    ::Nothing, axis::Int32, i, j, k, threshold,
) = false

@inline function ct_shock_edge_flagged(
    sensor, axis::Int32, i, j, k, threshold,
)
    ng = Int32(NG)
    if axis == Int32(1)
        cells = (
            (i,j-Int32(1),k-Int32(1)),(i,j,k-Int32(1)),
            (i,j-Int32(1),k),(i,j,k),
        )
    elseif axis == Int32(2)
        cells = (
            (i-Int32(1),j,k-Int32(1)),(i,j,k-Int32(1)),
            (i-Int32(1),j,k),(i,j,k),
        )
    else
        cells = (
            (i-Int32(1),j-Int32(1),k),(i,j-Int32(1),k),
            (i-Int32(1),j,k),(i,j,k),
        )
    end
    support_max = zero(eltype(sensor))
    for cell in cells
        @inbounds value=sensor[cell[1]+ng,cell[2]+ng,cell[3]+ng]
        isfinite(value) || return true
        support_max = max(support_max,value)
    end
    return support_max >= threshold
end

@inline function ct_edge_uses_sg07(
    sensor, fofc_flags, shock_threshold, axis, i, j, k,
)
    return ct_shock_edge_flagged(
        sensor,axis,i,j,k,shock_threshold,
    ) || ct_fofc_edge_flagged(fofc_flags,axis,i,j,k)
end

@inline function ct_weno7_cache_edge_data(
    cache, direction::Val{D}, si, sj, sk,
    tangent_x, tangent_y, tangent_z,
) where {D}
    emf =
        _ct_weno7_cache_component(cache,direction,si,sj,sk,1)*tangent_x +
        _ct_weno7_cache_component(cache,direction,si,sj,sk,2)*tangent_y +
        _ct_weno7_cache_component(cache,direction,si,sj,sk,3)*tangent_z
    return emf,_ct_weno7_cache_weight(cache,direction,si,sj,sk)
end

function ct_compute_edge_line_emf_from_weno7_cache_kernel!(
    Ex_edge, Ey_edge, Ez_edge, cache_i, cache_j, cache_k,
    U_stage, Q_stage, x, y, z, nxp, nyp, nzp,
    junction_edge_mask=UInt16(0), selective_only::Bool=true,
    shock_sensor=nothing, shock_threshold=zero(FT),
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    ng = Int32(NG)

    if i <= nxp + Int32(1) && j <= nyp + Int32(1) && k <= nzp &&
       !ct_junction_edge_masked(
           junction_edge_mask, Int32(3), i, j, k, nxp, nyp, nzp,
       ) && (!selective_only || ct_shock_edge_flagged(
           shock_sensor,Int32(3),i,j,k,shock_threshold,
       ))
        si, sj, sk = i+ng, j+ng, k+ng
        @inbounds tx, ty, tz, edge_length = ct_edge_geometry(
            x[si,sj,sk+Int32(1)]-x[si,sj,sk],
            y[si,sj,sk+Int32(1)]-y[si,sj,sk],
            z[si,sj,sk+Int32(1)]-z[si,sj,sk],
        )
        ez_xf_jm,w_xf_jm = ct_weno7_cache_edge_data(
            cache_i,Val(1),si,sj-Int32(1),sk,tx,ty,tz,
        )
        ez_xf_j,w_xf_j = ct_weno7_cache_edge_data(
            cache_i,Val(1),si,sj,sk,tx,ty,tz,
        )
        ez_yf_im,w_yf_im = ct_weno7_cache_edge_data(
            cache_j,Val(2),si-Int32(1),sj,sk,tx,ty,tz,
        )
        ez_yf_i,w_yf_i = ct_weno7_cache_edge_data(
            cache_j,Val(2),si,sj,sk,tx,ty,tz,
        )
        cc_jm_im = ct_cell_centered_edge_emf_from_state(
            U_stage,Q_stage,si-Int32(1),sj-Int32(1),sk,tx,ty,tz,
        )
        cc_jm_i = ct_cell_centered_edge_emf_from_state(
            U_stage,Q_stage,si,sj-Int32(1),sk,tx,ty,tz,
        )
        cc_j_im = ct_cell_centered_edge_emf_from_state(
            U_stage,Q_stage,si-Int32(1),sj,sk,tx,ty,tz,
        )
        cc_j_i = ct_cell_centered_edge_emf_from_state(
            U_stage,Q_stage,si,sj,sk,tx,ty,tz,
        )
        sg07_line = edge_length*ct_sg07_edge_emf(
            ez_xf_jm,ez_xf_j,ez_yf_im,ez_yf_i,
            cc_jm_im,cc_jm_i,cc_j_im,cc_j_i,
            w_xf_jm,w_xf_j,w_yf_im,w_yf_i,
        )
        @inbounds Ez_edge[i,j,k] = ct_select_sg07_edge_line(
            Ez_edge[i,j,k],sg07_line,
        )
    end

    if i <= nxp + Int32(1) && j <= nyp && k <= nzp + Int32(1) &&
       !ct_junction_edge_masked(
           junction_edge_mask, Int32(2), i, j, k, nxp, nyp, nzp,
       ) && (!selective_only || ct_shock_edge_flagged(
           shock_sensor,Int32(2),i,j,k,shock_threshold,
       ))
        si, sj, sk = i+ng, j+ng, k+ng
        @inbounds tx, ty, tz, edge_length = ct_edge_geometry(
            x[si,sj+Int32(1),sk]-x[si,sj,sk],
            y[si,sj+Int32(1),sk]-y[si,sj,sk],
            z[si,sj+Int32(1),sk]-z[si,sj,sk],
        )
        ey_xf_km,w_xf_km = ct_weno7_cache_edge_data(
            cache_i,Val(1),si,sj,sk-Int32(1),tx,ty,tz,
        )
        ey_xf_k,w_xf_k = ct_weno7_cache_edge_data(
            cache_i,Val(1),si,sj,sk,tx,ty,tz,
        )
        ey_zf_im,w_zf_im = ct_weno7_cache_edge_data(
            cache_k,Val(3),si-Int32(1),sj,sk,tx,ty,tz,
        )
        ey_zf_i,w_zf_i = ct_weno7_cache_edge_data(
            cache_k,Val(3),si,sj,sk,tx,ty,tz,
        )
        cc_km_im = ct_cell_centered_edge_emf_from_state(
            U_stage,Q_stage,si-Int32(1),sj,sk-Int32(1),tx,ty,tz,
        )
        cc_km_i = ct_cell_centered_edge_emf_from_state(
            U_stage,Q_stage,si,sj,sk-Int32(1),tx,ty,tz,
        )
        cc_k_im = ct_cell_centered_edge_emf_from_state(
            U_stage,Q_stage,si-Int32(1),sj,sk,tx,ty,tz,
        )
        cc_k_i = ct_cell_centered_edge_emf_from_state(
            U_stage,Q_stage,si,sj,sk,tx,ty,tz,
        )
        sg07_line = edge_length*ct_sg07_edge_emf(
            ey_xf_km,ey_xf_k,ey_zf_im,ey_zf_i,
            cc_km_im,cc_km_i,cc_k_im,cc_k_i,
            w_xf_km,w_xf_k,w_zf_im,w_zf_i,
        )
        @inbounds Ey_edge[i,j,k] = ct_select_sg07_edge_line(
            Ey_edge[i,j,k],sg07_line,
        )
    end

    if i <= nxp && j <= nyp + Int32(1) && k <= nzp + Int32(1) &&
       !ct_junction_edge_masked(
           junction_edge_mask, Int32(1), i, j, k, nxp, nyp, nzp,
       ) && (!selective_only || ct_shock_edge_flagged(
           shock_sensor,Int32(1),i,j,k,shock_threshold,
       ))
        si, sj, sk = i+ng, j+ng, k+ng
        @inbounds tx, ty, tz, edge_length = ct_edge_geometry(
            x[si+Int32(1),sj,sk]-x[si,sj,sk],
            y[si+Int32(1),sj,sk]-y[si,sj,sk],
            z[si+Int32(1),sj,sk]-z[si,sj,sk],
        )
        ex_yf_km,w_yf_km = ct_weno7_cache_edge_data(
            cache_j,Val(2),si,sj,sk-Int32(1),tx,ty,tz,
        )
        ex_yf_k,w_yf_k = ct_weno7_cache_edge_data(
            cache_j,Val(2),si,sj,sk,tx,ty,tz,
        )
        ex_zf_jm,w_zf_jm = ct_weno7_cache_edge_data(
            cache_k,Val(3),si,sj-Int32(1),sk,tx,ty,tz,
        )
        ex_zf_j,w_zf_j = ct_weno7_cache_edge_data(
            cache_k,Val(3),si,sj,sk,tx,ty,tz,
        )
        cc_km_jm = ct_cell_centered_edge_emf_from_state(
            U_stage,Q_stage,si,sj-Int32(1),sk-Int32(1),tx,ty,tz,
        )
        cc_km_j = ct_cell_centered_edge_emf_from_state(
            U_stage,Q_stage,si,sj,sk-Int32(1),tx,ty,tz,
        )
        cc_k_jm = ct_cell_centered_edge_emf_from_state(
            U_stage,Q_stage,si,sj-Int32(1),sk,tx,ty,tz,
        )
        cc_k_j = ct_cell_centered_edge_emf_from_state(
            U_stage,Q_stage,si,sj,sk,tx,ty,tz,
        )
        sg07_line = edge_length*ct_sg07_edge_emf(
            ex_yf_km,ex_yf_k,ex_zf_jm,ex_zf_j,
            cc_km_jm,cc_km_j,cc_k_jm,cc_k_j,
            w_yf_km,w_yf_k,w_zf_jm,w_zf_j,
        )
        @inbounds Ex_edge[i,j,k] = ct_select_sg07_edge_line(
            Ex_edge[i,j,k],sg07_line,
        )
    end
    return
end

function ct_compute_edge_line_emf_kernel!(
    Ex_edge, Ey_edge, Ez_edge,
    Fx, Fy, Fz, rho_sum_x, rho_sum_y, rho_sum_z, U_stage,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    Vol, x, y, z, dt, nxp, nyp, nzp, Q_stage,
    junction_edge_mask=UInt16(0), fofc_flags=nothing,
    selective_only::Bool=false, shock_sensor=nothing,
    shock_threshold=zero(FT), flux_halo::Int32=Int32(1),
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    ng = Int32(NG)

    if i <= nxp + Int32(1) && j <= nyp + Int32(1) && k <= nzp &&
       !ct_junction_edge_masked(
           junction_edge_mask, Int32(3), i, j, k, nxp, nyp, nzp,
       ) && (!selective_only || ct_edge_uses_sg07(
           shock_sensor,fofc_flags,shock_threshold,Int32(3),i,j,k,
       ))
        ni = i + ng; nj = j + ng; nk = k + ng
        @inbounds tx, ty, tz, edge_length = ct_edge_geometry(
            x[ni,nj,nk+Int32(1)] - x[ni,nj,nk],
            y[ni,nj,nk+Int32(1)] - y[ni,nj,nk],
            z[ni,nj,nk+Int32(1)] - z[ni,nj,nk],
        )
        (xf_jm, xf_j), (yf_im, yf_i) = ct_ez_face_flux_indices(
            i,j,k,flux_halo,
        )
        ez_xf_jm, w_xf_jm = ct_xface_edge_data(
            Fx, rho_sum_x, U_stage, Q_stage, Areai, nxi, nyi, nzi, Vol,
            xf_jm, tx, ty, tz, dt, flux_halo,
        )
        ez_xf_j, w_xf_j = ct_xface_edge_data(
            Fx, rho_sum_x, U_stage, Q_stage, Areai, nxi, nyi, nzi, Vol,
            xf_j, tx, ty, tz, dt, flux_halo,
        )
        ez_yf_im, w_yf_im = ct_yface_edge_data(
            Fy, rho_sum_y, U_stage, Q_stage, Areaj, nxj, nyj, nzj, Vol,
            yf_im, tx, ty, tz, dt, flux_halo,
        )
        ez_yf_i, w_yf_i = ct_yface_edge_data(
            Fy, rho_sum_y, U_stage, Q_stage, Areaj, nxj, nyj, nzj, Vol,
            yf_i, tx, ty, tz, dt, flux_halo,
        )
        cc_jm_im = ct_cell_centered_edge_emf_from_state(
            U_stage, Q_stage, i-Int32(1)+ng, j-Int32(1)+ng, k+ng, tx, ty, tz,
        )
        cc_jm_i = ct_cell_centered_edge_emf_from_state(
            U_stage, Q_stage, i+ng, j-Int32(1)+ng, k+ng, tx, ty, tz,
        )
        cc_j_im = ct_cell_centered_edge_emf_from_state(
            U_stage, Q_stage, i-Int32(1)+ng, j+ng, k+ng, tx, ty, tz,
        )
        cc_j_i = ct_cell_centered_edge_emf_from_state(
            U_stage, Q_stage, i+ng, j+ng, k+ng, tx, ty, tz,
        )
        corrected_line = edge_length * ct_sg07_edge_emf(
            ez_xf_jm, ez_xf_j, ez_yf_im, ez_yf_i,
            cc_jm_im, cc_jm_i, cc_j_im, cc_j_i,
            w_xf_jm, w_xf_j, w_yf_im, w_yf_i,
        )
        @inbounds Ez_edge[i,j,k] = selective_only ?
            ct_select_sg07_edge_line(Ez_edge[i,j,k],corrected_line) :
            corrected_line
    end

    if i <= nxp + Int32(1) && j <= nyp && k <= nzp + Int32(1) &&
       !ct_junction_edge_masked(
           junction_edge_mask, Int32(2), i, j, k, nxp, nyp, nzp,
       ) && (!selective_only || ct_edge_uses_sg07(
           shock_sensor,fofc_flags,shock_threshold,Int32(2),i,j,k,
       ))
        ni = i + ng; nj = j + ng; nk = k + ng
        @inbounds tx, ty, tz, edge_length = ct_edge_geometry(
            x[ni,nj+Int32(1),nk] - x[ni,nj,nk],
            y[ni,nj+Int32(1),nk] - y[ni,nj,nk],
            z[ni,nj+Int32(1),nk] - z[ni,nj,nk],
        )
        (xf_km, xf_k), (zf_im, zf_i) = ct_ey_face_flux_indices(
            i,j,k,flux_halo,
        )
        ey_xf_km, w_xf_km = ct_xface_edge_data(
            Fx, rho_sum_x, U_stage, Q_stage, Areai, nxi, nyi, nzi, Vol,
            xf_km, tx, ty, tz, dt, flux_halo,
        )
        ey_xf_k, w_xf_k = ct_xface_edge_data(
            Fx, rho_sum_x, U_stage, Q_stage, Areai, nxi, nyi, nzi, Vol,
            xf_k, tx, ty, tz, dt, flux_halo,
        )
        ey_zf_im, w_zf_im = ct_zface_edge_data(
            Fz, rho_sum_z, U_stage, Q_stage, Areak, nxk, nyk, nzk, Vol,
            zf_im, tx, ty, tz, dt, flux_halo,
        )
        ey_zf_i, w_zf_i = ct_zface_edge_data(
            Fz, rho_sum_z, U_stage, Q_stage, Areak, nxk, nyk, nzk, Vol,
            zf_i, tx, ty, tz, dt, flux_halo,
        )
        cc_km_im = ct_cell_centered_edge_emf_from_state(
            U_stage, Q_stage, i-Int32(1)+ng, j+ng, k-Int32(1)+ng, tx, ty, tz,
        )
        cc_km_i = ct_cell_centered_edge_emf_from_state(
            U_stage, Q_stage, i+ng, j+ng, k-Int32(1)+ng, tx, ty, tz,
        )
        cc_k_im = ct_cell_centered_edge_emf_from_state(
            U_stage, Q_stage, i-Int32(1)+ng, j+ng, k+ng, tx, ty, tz,
        )
        cc_k_i = ct_cell_centered_edge_emf_from_state(
            U_stage, Q_stage, i+ng, j+ng, k+ng, tx, ty, tz,
        )
        corrected_line = edge_length * ct_sg07_edge_emf(
            ey_xf_km, ey_xf_k, ey_zf_im, ey_zf_i,
            cc_km_im, cc_km_i, cc_k_im, cc_k_i,
            w_xf_km, w_xf_k, w_zf_im, w_zf_i,
        )
        @inbounds Ey_edge[i,j,k] = selective_only ?
            ct_select_sg07_edge_line(Ey_edge[i,j,k],corrected_line) :
            corrected_line
    end

    if i <= nxp && j <= nyp + Int32(1) && k <= nzp + Int32(1) &&
       !ct_junction_edge_masked(
           junction_edge_mask, Int32(1), i, j, k, nxp, nyp, nzp,
       ) && (!selective_only || ct_edge_uses_sg07(
           shock_sensor,fofc_flags,shock_threshold,Int32(1),i,j,k,
       ))
        ni = i + ng; nj = j + ng; nk = k + ng
        @inbounds tx, ty, tz, edge_length = ct_edge_geometry(
            x[ni+Int32(1),nj,nk] - x[ni,nj,nk],
            y[ni+Int32(1),nj,nk] - y[ni,nj,nk],
            z[ni+Int32(1),nj,nk] - z[ni,nj,nk],
        )
        (yf_km, yf_k), (zf_jm, zf_j) = ct_ex_face_flux_indices(
            i,j,k,flux_halo,
        )
        ex_yf_km, w_yf_km = ct_yface_edge_data(
            Fy, rho_sum_y, U_stage, Q_stage, Areaj, nxj, nyj, nzj, Vol,
            yf_km, tx, ty, tz, dt, flux_halo,
        )
        ex_yf_k, w_yf_k = ct_yface_edge_data(
            Fy, rho_sum_y, U_stage, Q_stage, Areaj, nxj, nyj, nzj, Vol,
            yf_k, tx, ty, tz, dt, flux_halo,
        )
        ex_zf_jm, w_zf_jm = ct_zface_edge_data(
            Fz, rho_sum_z, U_stage, Q_stage, Areak, nxk, nyk, nzk, Vol,
            zf_jm, tx, ty, tz, dt, flux_halo,
        )
        ex_zf_j, w_zf_j = ct_zface_edge_data(
            Fz, rho_sum_z, U_stage, Q_stage, Areak, nxk, nyk, nzk, Vol,
            zf_j, tx, ty, tz, dt, flux_halo,
        )
        cc_km_jm = ct_cell_centered_edge_emf_from_state(
            U_stage, Q_stage, i+ng, j-Int32(1)+ng, k-Int32(1)+ng, tx, ty, tz,
        )
        cc_km_j = ct_cell_centered_edge_emf_from_state(
            U_stage, Q_stage, i+ng, j+ng, k-Int32(1)+ng, tx, ty, tz,
        )
        cc_k_jm = ct_cell_centered_edge_emf_from_state(
            U_stage, Q_stage, i+ng, j-Int32(1)+ng, k+ng, tx, ty, tz,
        )
        cc_k_j = ct_cell_centered_edge_emf_from_state(
            U_stage, Q_stage, i+ng, j+ng, k+ng, tx, ty, tz,
        )
        corrected_line = edge_length * ct_sg07_edge_emf(
            ex_yf_km, ex_yf_k, ex_zf_jm, ex_zf_j,
            cc_km_jm, cc_km_j, cc_k_jm, cc_k_j,
            w_yf_km, w_yf_k, w_zf_jm, w_zf_j,
        )
        @inbounds Ex_edge[i,j,k] = selective_only ?
            ct_select_sg07_edge_line(Ex_edge[i,j,k],corrected_line) :
            corrected_line
    end
    return
end


function ct_scale_edge_line_emf_kernel!(
    Ex_edge,Ey_edge,Ez_edge,fofc_flags,nxp,nyp,nzp,
)
    i = (blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    j = (blockIdx().y-Int32(1))*blockDim().y+threadIdx().y
    k = (blockIdx().z-Int32(1))*blockDim().z+threadIdx().z

    if i <= nxp+Int32(1) && j <= nyp+Int32(1) && k <= nzp
        active,scale = ct_fofc_edge_activity(
            fofc_flags,Int32(3),i,j,k,
        )
        active && (@inbounds Ez_edge[i,j,k] *= scale)
    end
    if i <= nxp+Int32(1) && j <= nyp && k <= nzp+Int32(1)
        active,scale = ct_fofc_edge_activity(
            fofc_flags,Int32(2),i,j,k,
        )
        active && (@inbounds Ey_edge[i,j,k] *= scale)
    end
    if i <= nxp && j <= nyp+Int32(1) && k <= nzp+Int32(1)
        active,scale = ct_fofc_edge_activity(
            fofc_flags,Int32(1),i,j,k,
        )
        active && (@inbounds Ex_edge[i,j,k] *= scale)
    end
    return
end



function ct_weno7_build_edge_line!(
    Eedge, scratch, ::Val{D}, cache_i, cache_j, cache_k,
    x, y, z, fail_meta, fail_value,
    world_rank::Int, block_id::Int, rk_stage::Int32,
    nxp::Int, nyp::Int, nzp::Int,
    local_periodic::NTuple{3,Bool};
    reset_failure::Bool=true,
    check_failure::Bool=true,
)::Nothing where {D}
    line_extent = D == 1 ? (nxp, nyp+1, nzp+1) :
                  (D == 2 ? (nxp+1, nyp, nzp+1) :
                            (nxp+1, nyp+1, nzp))
    midpoint_extent = local_periodic[D] ? line_extent :
                      (D == 1 ? (nxp+2NG, nyp+1, nzp+1) :
                       (D == 2 ? (nxp+1, nyp+2NG, nzp+1) :
                                 (nxp+1, nyp+1, nzp+2NG)))
    midpoint_threads = isdefined(@__MODULE__, :_ct_coalesced_3d_threads) ?
        _ct_coalesced_3d_threads(midpoint_extent...) : nthreads
    line_threads = isdefined(@__MODULE__, :_ct_coalesced_3d_threads) ?
        _ct_coalesced_3d_threads(line_extent...) : nthreads
    midpoint_blocks = ntuple(
        axis -> cld(midpoint_extent[axis], midpoint_threads[axis]), 3,
    )
    line_blocks = ntuple(axis -> cld(line_extent[axis], line_threads[axis]), 3)
    direction = Int32(D)

    reset_failure && ct_weno7_reset_failure!(fail_meta, fail_value)
    @gpu_launch threads=midpoint_threads blocks=midpoint_blocks ct_weno7_edge_midpoint_kernel!(
        scratch, Val(D), cache_i, cache_j, cache_k, x, y, z,
        fail_meta, fail_value, rk_stage,
        Int32(nxp), Int32(nyp), Int32(nzp), local_periodic[D])

    if local_periodic[D]
        halo_extent = D == 1 ? (NG, nyp+1, nzp+1) :
                      (D == 2 ? (nxp+1, NG, nzp+1) :
                                (nxp+1, nyp+1, NG))
        halo_threads = isdefined(@__MODULE__, :_ct_coalesced_3d_threads) ?
            _ct_coalesced_3d_threads(halo_extent...) : nthreads
        halo_blocks = ntuple(
            axis -> cld(halo_extent[axis], halo_threads[axis]), 3,
        )
        @gpu_launch threads=halo_threads blocks=halo_blocks ct_weno7_periodic_point_halo_kernel!(
            scratch, direction,
            local_periodic[1], local_periodic[2], local_periodic[3],
            Int32(nxp), Int32(nyp), Int32(nzp))
    end

    @gpu_launch threads=line_threads blocks=line_blocks ct_weno7_edge_line_kernel!(
        Eedge, scratch, direction, fail_meta, fail_value, rk_stage,
        Int32(nxp), Int32(nyp), Int32(nzp))
    if check_failure
        gpu_sync()
        ct_weno7_check_failure!(
            fail_meta, fail_value;
            rank=world_rank, block=block_id, rk_stage=Int(rk_stage),
        )
    end
    return nothing
end

function ct_weno7_fill_periodic_cache_transverse!(
    cache, ::Val{DIR}, local_periodic::NTuple{3,Bool},
    nxp::Integer, nyp::Integer, nzp::Integer,
)::Nothing where {DIR}
    ng = Int(NG)
    n1 = DIR == 1 ? Int(nxp) + 1 : Int(nxp) + 2ng
    n2 = DIR == 2 ? Int(nyp) + 1 : Int(nyp) + 2ng
    n3 = DIR == 3 ? Int(nzp) + 1 : Int(nzp) + 2ng
    nxp32, nyp32, nzp32 = Int32(nxp), Int32(nyp), Int32(nzp)
    if DIR != 1 && local_periodic[1]
        th = isdefined(@__MODULE__, :_ct_coalesced_3d_threads) ?
            _ct_coalesced_3d_threads(ng, n2, n3) : nthreads
        nb = (cld(ng, th[1]), cld(n2, th[2]), cld(n3, th[3]))
        @gpu_launch threads=th blocks=nb ct_weno7_periodic_cache_axis_kernel!(
            cache, Val(DIR), Val(1), nxp32, nyp32, nzp32,
        )
    end
    if DIR != 2 && local_periodic[2]
        th = isdefined(@__MODULE__, :_ct_coalesced_3d_threads) ?
            _ct_coalesced_3d_threads(n1, ng, n3) : nthreads
        nb = (cld(n1, th[1]), cld(ng, th[2]), cld(n3, th[3]))
        @gpu_launch threads=th blocks=nb ct_weno7_periodic_cache_axis_kernel!(
            cache, Val(DIR), Val(2), nxp32, nyp32, nzp32,
        )
    end
    if DIR != 3 && local_periodic[3]
        th = isdefined(@__MODULE__, :_ct_coalesced_3d_threads) ?
            _ct_coalesced_3d_threads(n1, n2, ng) : nthreads
        nb = (cld(n1, th[1]), cld(n2, th[2]), cld(ng, th[3]))
        @gpu_launch threads=th blocks=nb ct_weno7_periodic_cache_axis_kernel!(
            cache, Val(DIR), Val(3), nxp32, nyp32, nzp32,
        )
    end
    return nothing
end
