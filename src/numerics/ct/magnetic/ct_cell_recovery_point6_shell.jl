@inline function _ct_active_shell_offset(layout, i, j, k)
    return ct_shell_offset(layout, i-NG, j-NG, k-NG)
end

@inline function _ct_shell_total_face_flux(
    face_flux, face_shell, background_flux, background_shell,
    layout, i, j, k,
)
    offset = _ct_active_shell_offset(layout, i, j, k)
    if offset == 0
        return _ct_total_face_flux(
            face_flux, background_flux, i, j, k,
        )
    end
    @inbounds value = face_shell[offset]
    if background_shell !== nothing
        @inbounds value += background_shell[offset]
    end
    return value
end

@inline function _ct_shell_face_area_vector(
    area, normal_x, normal_y, normal_z, area_vector_shell,
    layout, i, j, k,
)
    offset = _ct_active_shell_offset(layout, i, j, k)
    if offset == 0
        @inbounds local_area = area[i,j,k]
        @inbounds return SVector(
            local_area*normal_x[i,j,k], local_area*normal_y[i,j,k],
            local_area*normal_z[i,j,k],
        )
    end
    @inbounds return SVector(
        area_vector_shell[offset,1], area_vector_shell[offset,2],
        area_vector_shell[offset,3],
    )
end

@inline function _ct_face_point_data6_shell(
    face_flux, face_shell, background_flux, background_shell,
    area, normal_x, normal_y, normal_z, area_vector_shell,
    layout, i, j, k, ::Val{DIRECTION},
) where {DIRECTION}
    T = eltype(face_flux)
    homogeneous = _ct_point6_homogeneous_axes()
    first_hom = DIRECTION == 1 ? homogeneous[2] : homogeneous[1]
    second_hom = DIRECTION == 3 ? homogeneous[2] : homogeneous[3]
    flux_point = zero(T)
    area_vector_point = MVector{3,T}(zero(T), zero(T), zero(T))
    for first_index in 1:5
        first_hom && first_index != 3 && continue
        first_offset = first_index - 3
        first_weight = first_hom ? one(T) :
            _ct_average_to_point6_weight(T, first_index)
        for second_index in 1:5
            second_hom && second_index != 3 && continue
            second_offset = second_index - 3
            second_weight = second_hom ? one(T) :
                _ct_average_to_point6_weight(T, second_index)
            weight = first_weight * second_weight
            ii = DIRECTION == 1 ? i : i + first_offset
            jj = DIRECTION == 1 ? j + first_offset :
                 (DIRECTION == 2 ? j : j + second_offset)
            kk = DIRECTION == 3 ? k : k + second_offset
            flux_point += weight * _ct_shell_total_face_flux(
                face_flux, face_shell, background_flux, background_shell,
                layout, ii, jj, kk,
            )
            local_area_vector = _ct_shell_face_area_vector(
                area, normal_x, normal_y, normal_z, area_vector_shell,
                layout, ii, jj, kk,
            )
            area_vector_point[1] += weight*local_area_vector[1]
            area_vector_point[2] += weight*local_area_vector[2]
            area_vector_point[3] += weight*local_area_vector[3]
        end
    end
    return SVector{4,T}(
        flux_point, area_vector_point[1], area_vector_point[2],
        area_vector_point[3],
    )
end

@inline function ct_recover_cell_b_point6_shell(
    face_fluxes, face_shells, background_fluxes, background_shells,
    face_metrics, area_vector_shells, face_layout, i, j, k,
)
    T = eltype(face_fluxes[1])
    homogeneous = _ct_point6_homogeneous_axes()
    centered_i = if homogeneous[1]
        lo = _ct_face_point_data6_shell(
            face_fluxes[1], face_shells[1],
            background_fluxes[1], background_shells[1],
            face_metrics[1]..., area_vector_shells[1], face_layout,
            i, j, k, Val(1),
        )
        hi = _ct_face_point_data6_shell(
            face_fluxes[1], face_shells[1],
            background_fluxes[1], background_shells[1],
            face_metrics[1]..., area_vector_shells[1], face_layout,
            i + 1, j, k, Val(1),
        )
        T(0.5) * (lo + hi)
    else
        i_faces = ntuple(Val(6)) do face
            _ct_face_point_data6_shell(
                face_fluxes[1], face_shells[1],
                background_fluxes[1], background_shells[1],
                face_metrics[1]..., area_vector_shells[1], face_layout,
                i + face - 3, j, k, Val(1),
            )
        end
        SVector{4,T}(ntuple(Val(4)) do component
            ct_face_to_center6(SVector{6,T}(ntuple(
                face -> i_faces[face][component], Val(6),
            )))
        end)
    end
    centered_j = if homogeneous[2]
        lo = _ct_face_point_data6_shell(
            face_fluxes[2], face_shells[2],
            background_fluxes[2], background_shells[2],
            face_metrics[2]..., area_vector_shells[2], face_layout,
            i, j, k, Val(2),
        )
        hi = _ct_face_point_data6_shell(
            face_fluxes[2], face_shells[2],
            background_fluxes[2], background_shells[2],
            face_metrics[2]..., area_vector_shells[2], face_layout,
            i, j + 1, k, Val(2),
        )
        T(0.5) * (lo + hi)
    else
        j_faces = ntuple(Val(6)) do face
            _ct_face_point_data6_shell(
                face_fluxes[2], face_shells[2],
                background_fluxes[2], background_shells[2],
                face_metrics[2]..., area_vector_shells[2], face_layout,
                i, j + face - 3, k, Val(2),
            )
        end
        SVector{4,T}(ntuple(Val(4)) do component
            ct_face_to_center6(SVector{6,T}(ntuple(
                face -> j_faces[face][component], Val(6),
            )))
        end)
    end
    centered_k = if homogeneous[3]
        lo = _ct_face_point_data6_shell(
            face_fluxes[3], face_shells[3],
            background_fluxes[3], background_shells[3],
            face_metrics[3]..., area_vector_shells[3], face_layout,
            i, j, k, Val(3),
        )
        hi = _ct_face_point_data6_shell(
            face_fluxes[3], face_shells[3],
            background_fluxes[3], background_shells[3],
            face_metrics[3]..., area_vector_shells[3], face_layout,
            i, j, k + 1, Val(3),
        )
        T(0.5) * (lo + hi)
    else
        k_faces = ntuple(Val(6)) do face
            _ct_face_point_data6_shell(
                face_fluxes[3], face_shells[3],
                background_fluxes[3], background_shells[3],
                face_metrics[3]..., area_vector_shells[3], face_layout,
                i, j, k + face - 3, Val(3),
            )
        end
        SVector{4,T}(ntuple(Val(4)) do component
            ct_face_to_center6(SVector{6,T}(ntuple(
                face -> k_faces[face][component], Val(6),
            )))
        end)
    end
    return ct_solve_cell_b(
        SVector{3,T}(centered_i[2],centered_i[3],centered_i[4]),
        SVector{3,T}(centered_j[2],centered_j[3],centered_j[4]),
        SVector{3,T}(centered_k[2],centered_k[3],centered_k[4]),
        centered_i[1], centered_j[1], centered_k[1],
    )
end

@inline function ct_conservative_average_to_point6_shell(
    U, conservative_shell, inverse_volume, inverse_volume_shell,
    cell_layout, i, j, k,
)
    T = eltype(U)
    homogeneous = _ct_point6_homogeneous_axes()
    point = MVector{6,T}(
        zero(T), zero(T), zero(T), zero(T), zero(T), zero(T),
    )
    jacobian_point = zero(T)
    @static if @isdefined(Ncell_cons)
        has_psi = Ncell_cons >= 9
    else
        has_psi = size(U,4) >= 9
    end
    for x_index in 1:5
        homogeneous[1] && x_index != 3 && continue
        di = x_index - 3
        wx = homogeneous[1] ? one(T) : _ct_average_to_point6_weight(T, x_index)
        for y_index in 1:5
            homogeneous[2] && y_index != 3 && continue
            dj = y_index - 3
            wxy = wx * (homogeneous[2] ? one(T) : _ct_average_to_point6_weight(T, y_index))
            for z_index in 1:5
                homogeneous[3] && z_index != 3 && continue
                dk = z_index - 3
                weight = wxy * (homogeneous[3] ? one(T) : _ct_average_to_point6_weight(T, z_index))
                ii, jj, kk = i+di, j+dj, k+dk
                offset = _ct_active_shell_offset(cell_layout, ii, jj, kk)
                if offset == 0
                    @inbounds local_inverse_volume = inverse_volume[ii,jj,kk]
                else
                    @inbounds local_inverse_volume = inverse_volume_shell[offset]
                end
                jacobian_average = one(T)/local_inverse_volume
                weighted_jacobian = weight*jacobian_average
                jacobian_point += weighted_jacobian
                for component in 1:5
                    value = if offset == 0
                        @inbounds U[ii,jj,kk,component]
                    else
                        @inbounds conservative_shell[offset,component]
                    end
                    point[component] += weighted_jacobian*value
                end
                if has_psi
                    value = if offset == 0
                        @inbounds U[ii,jj,kk,9]
                    elseif size(conservative_shell,2) >= 9
                        @inbounds conservative_shell[offset,9]
                    else
                        zero(T)
                    end
                    point[6] += weighted_jacobian*value
                end
            end
        end
    end
    if !(isfinite(jacobian_point) && jacobian_point > zero(T))
        bad = T(NaN)
        return SVector{6,T}(ntuple(_ -> bad, Val(6)))
    end
    inverse_jacobian = one(T)/jacobian_point
    return SVector{6,T}(ntuple(
        component -> point[component]*inverse_jacobian, Val(6),
    ))
end

@inline function ct_recover_cell_b_lsq2_shell(
    face_fluxes, face_shells, background_fluxes, background_shells,
    face_metrics, area_vector_shells, face_layout, i, j, k,
)
    area_i_lo = _ct_shell_face_area_vector(
        face_metrics[1]...,area_vector_shells[1],face_layout,i,j,k,
    )
    area_i_hi = _ct_shell_face_area_vector(
        face_metrics[1]...,area_vector_shells[1],face_layout,i+1,j,k,
    )
    area_j_lo = _ct_shell_face_area_vector(
        face_metrics[2]...,area_vector_shells[2],face_layout,i,j,k,
    )
    area_j_hi = _ct_shell_face_area_vector(
        face_metrics[2]...,area_vector_shells[2],face_layout,i,j+1,k,
    )
    area_k_lo = _ct_shell_face_area_vector(
        face_metrics[3]...,area_vector_shells[3],face_layout,i,j,k,
    )
    area_k_hi = _ct_shell_face_area_vector(
        face_metrics[3]...,area_vector_shells[3],face_layout,i,j,k+1,
    )
    flux_i_lo = _ct_shell_total_face_flux(
        face_fluxes[1],face_shells[1],background_fluxes[1],
        background_shells[1],face_layout,i,j,k,
    )
    flux_i_hi = _ct_shell_total_face_flux(
        face_fluxes[1],face_shells[1],background_fluxes[1],
        background_shells[1],face_layout,i+1,j,k,
    )
    flux_j_lo = _ct_shell_total_face_flux(
        face_fluxes[2],face_shells[2],background_fluxes[2],
        background_shells[2],face_layout,i,j,k,
    )
    flux_j_hi = _ct_shell_total_face_flux(
        face_fluxes[2],face_shells[2],background_fluxes[2],
        background_shells[2],face_layout,i,j+1,k,
    )
    flux_k_lo = _ct_shell_total_face_flux(
        face_fluxes[3],face_shells[3],background_fluxes[3],
        background_shells[3],face_layout,i,j,k,
    )
    flux_k_hi = _ct_shell_total_face_flux(
        face_fluxes[3],face_shells[3],background_fluxes[3],
        background_shells[3],face_layout,i,j,k+1,
    )
    return ct_recover_cell_b(
        area_i_lo,area_i_hi,area_j_lo,area_j_hi,area_k_lo,area_k_hi,
        flux_i_lo,flux_i_hi,flux_j_lo,flux_j_hi,flux_k_lo,flux_k_hi,
    )
end

@inline function ct_conservative_direct_shell(
    U, conservative_shell, cell_layout, i, j, k,
)
    T = eltype(U)
    offset = _ct_active_shell_offset(cell_layout,i,j,k)
    if offset == 0
        @inbounds begin
            density = U[i,j,k,1]
            momentum_x = U[i,j,k,2]
            momentum_y = U[i,j,k,3]
            momentum_z = U[i,j,k,4]
            energy = U[i,j,k,5]
        end
    else
        @inbounds begin
            density = conservative_shell[offset,1]
            momentum_x = conservative_shell[offset,2]
            momentum_y = conservative_shell[offset,3]
            momentum_z = conservative_shell[offset,4]
            energy = conservative_shell[offset,5]
        end
    end
    return SVector{6,T}(
        density,momentum_x,momentum_y,momentum_z,energy,zero(T),
    )
end

@inline function _ct_point6_shell_stencil(
    U, conservative_shell, cell_layout, i, j, k, ::Val{DIRECTION},
) where {DIRECTION}
    return ntuple(Val(5)) do index
        offset = index-3
        ii = DIRECTION == 1 ? i+offset : i
        jj = DIRECTION == 2 ? j+offset : j
        kk = DIRECTION == 3 ? k+offset : k
        ct_conservative_direct_shell(
            U,conservative_shell,cell_layout,ii,jj,kk,
        )
    end
end

@inline function ct_point6_shell_ao_coefficients(
    U, conservative_shell, cell_layout, i, j, k,
)
    identity = _ct_point6_identity_coefficients(eltype(U))
    homogeneous = _ct_point6_homogeneous_axes()
    sensor_i,sensor_j,sensor_k = _ct_point6_sensor_center(i,j,k)
    x_coefficients, x_sensor = homogeneous[1] ? (identity,zero(eltype(U))) :
        ct_point6_ao_direction_coefficients(
            _ct_point6_shell_stencil(
                U,conservative_shell,cell_layout,
                sensor_i,sensor_j,sensor_k,Val(1),
            ),
        )
    y_coefficients, y_sensor = homogeneous[2] ? (identity,zero(eltype(U))) :
        ct_point6_ao_direction_coefficients(
            _ct_point6_shell_stencil(
                U,conservative_shell,cell_layout,
                sensor_i,sensor_j,sensor_k,Val(2),
            ),
        )
    z_coefficients, z_sensor = homogeneous[3] ? (identity,zero(eltype(U))) :
        ct_point6_ao_direction_coefficients(
            _ct_point6_shell_stencil(
                U,conservative_shell,cell_layout,
                sensor_i,sensor_j,sensor_k,Val(3),
            ),
        )
    return x_coefficients, y_coefficients, z_coefficients,
           x_sensor, y_sensor, z_sensor
end

@inline function ct_conservative_average_to_point_coefficients_shell(
    U, conservative_shell, inverse_volume, inverse_volume_shell,
    cell_layout, i, j, k,
    x_coefficients::SVector{5,T}, y_coefficients::SVector{5,T},
    z_coefficients::SVector{5,T},
) where {T}
    homogeneous = _ct_point6_homogeneous_axes()
    point = MVector{6,T}(
        zero(T),zero(T),zero(T),zero(T),zero(T),zero(T),
    )
    jacobian_point = zero(T)
    @static if @isdefined(Ncell_cons)
        has_psi = Ncell_cons >= 9
    else
        has_psi = size(U,4) >= 9
    end
    for x_index in 1:5
        homogeneous[1] && x_index != 3 && continue
        di = x_index-3
        for y_index in 1:5
            homogeneous[2] && y_index != 3 && continue
            dj = y_index-3
            for z_index in 1:5
                homogeneous[3] && z_index != 3 && continue
                dk = z_index-3
                weight = x_coefficients[x_index]*y_coefficients[y_index]*
                         z_coefficients[z_index]
                ii, jj, kk = i+di, j+dj, k+dk
                offset = _ct_active_shell_offset(cell_layout,ii,jj,kk)
                local_inverse_volume = if offset == 0
                    @inbounds inverse_volume[ii,jj,kk]
                else
                    @inbounds inverse_volume_shell[offset]
                end
                jacobian_average = one(T)/local_inverse_volume
                weighted_jacobian = weight*jacobian_average
                jacobian_point += weighted_jacobian
                for component in 1:5
                    value = if offset == 0
                        @inbounds U[ii,jj,kk,component]
                    else
                        @inbounds conservative_shell[offset,component]
                    end
                    point[component] += weighted_jacobian*value
                end
                if has_psi
                    value = if offset == 0
                        @inbounds U[ii,jj,kk,9]
                    elseif size(conservative_shell,2) >= 9
                        @inbounds conservative_shell[offset,9]
                    else
                        zero(T)
                    end
                    point[6] += weighted_jacobian*value
                end
            end
        end
    end
    if !(isfinite(jacobian_point) && jacobian_point > zero(T))
        bad = T(NaN)
        return SVector{6,T}(ntuple(_ -> bad,Val(6)))
    end
    return SVector{6,T}(point/jacobian_point)
end

@inline function _ct_shell_scalar_value(
    field, field_shell, cell_layout, i::Integer, j::Integer, k::Integer,
)
    offset = _ct_active_shell_offset(cell_layout, i, j, k)
    if offset == 0 || field_shell === nothing
        @inbounds return field[i,j,k]
    end
    @inbounds return field_shell[offset]
end

@inline function _ct_shell_stencil_all_local(
    field, cell_layout, i::Integer, j::Integer, k::Integer,
)
    homogeneous = _ct_point6_homogeneous_axes()
    for x_index in 1:5
        homogeneous[1] && x_index != 3 && continue
        ii = i + x_index - 3
        for y_index in 1:5
            homogeneous[2] && y_index != 3 && continue
            jj = j + y_index - 3
            for z_index in 1:5
                homogeneous[3] && z_index != 3 && continue
                kk = k + z_index - 3
                checkbounds(Bool, field, ii, jj, kk) || return false
                _ct_active_shell_offset(cell_layout, ii, jj, kk) == 0 || return false
            end
        end
    end
    return true
end

@inline function ct_scalar_average_to_point_coefficients_shell(
    field, field_shell, inverse_volume, inverse_volume_shell,
    cell_layout, i, j, k,
    x_coefficients::SVector{5,T}, y_coefficients::SVector{5,T},
    z_coefficients::SVector{5,T},
) where {T}
    homogeneous = _ct_point6_homogeneous_axes()
    point = zero(T)
    jacobian_point = zero(T)
    for x_index in 1:5
        homogeneous[1] && x_index != 3 && continue
        di = x_index - 3
        wx = homogeneous[1] ? one(T) : x_coefficients[x_index]
        for y_index in 1:5
            homogeneous[2] && y_index != 3 && continue
            dj = y_index - 3
            wxy = wx * (homogeneous[2] ? one(T) : y_coefficients[y_index])
            for z_index in 1:5
                homogeneous[3] && z_index != 3 && continue
                dk = z_index - 3
                weight = wxy * (homogeneous[3] ? one(T) : z_coefficients[z_index])
                ii, jj, kk = i+di, j+dj, k+dk
                offset = _ct_active_shell_offset(cell_layout, ii, jj, kk)
                local_inverse_volume = if offset == 0
                    @inbounds inverse_volume[ii,jj,kk]
                else
                    @inbounds inverse_volume_shell[offset]
                end
                jacobian_average = one(T)/local_inverse_volume
                weighted_jacobian = weight*jacobian_average
                jacobian_point += weighted_jacobian
                value = if offset == 0 || field_shell === nothing
                    @inbounds field[ii,jj,kk]
                else
                    @inbounds field_shell[offset]
                end
                point += weighted_jacobian*value
            end
        end
    end
    if !(isfinite(jacobian_point) && jacobian_point > zero(T))
        return T(NaN)
    end
    return point/jacobian_point
end

@inline function _ct_shell_lowbeta_direct_hydro(
    E_pert, E_pert_shell, low_background,
    U, conservative_shell, cell_layout, i, j, k,
)
    low_hydro = ct_conservative_direct_shell(
        U, conservative_shell, cell_layout, i, j, k,
    )
    @static if @isdefined(CT_LOWBETA_CONDITIONING) && CT_LOWBETA_CONDITIONING
        if E_pert !== nothing && low_background !== nothing &&
           (E_pert_shell !== nothing || checkbounds(Bool, E_pert, i, j, k))
            low_e_pert = _ct_shell_scalar_value(
                E_pert, E_pert_shell, cell_layout, i, j, k,
            )
            low_hydro = _ct_point6_lowbeta_anchor_hydro(
                low_hydro, low_e_pert, low_background,
            )
        end
    end
    return low_hydro
end

@inline function _ct_local_lowbeta_ao_hydro(
    E_pert, low_background,
    U, inverse_volume, i, j, k, x_ao, y_ao, z_ao,
)
    ao_hydro = ct_conservative_average_to_point_coefficients(
        U, inverse_volume, i, j, k, x_ao, y_ao, z_ao,
    )
    @static if @isdefined(CT_LOWBETA_CONDITIONING) && CT_LOWBETA_CONDITIONING
        if E_pert !== nothing && low_background !== nothing
            ao_e_pert = ct_scalar_average_to_point_coefficients(
                E_pert, inverse_volume, i, j, k, x_ao, y_ao, z_ao,
            )
            ao_hydro = _ct_point6_lowbeta_anchor_hydro(
                ao_hydro, ao_e_pert, low_background,
            )
        end
    end
    return ao_hydro
end

@inline function _ct_shell_lowbeta_ao_hydro(
    E_pert, E_pert_shell, low_background,
    U, conservative_shell, inverse_volume, inverse_volume_shell,
    cell_layout, i, j, k, x_ao, y_ao, z_ao,
)
    ao_hydro = ct_conservative_average_to_point_coefficients_shell(
        U, conservative_shell, inverse_volume, inverse_volume_shell,
        cell_layout, i, j, k, x_ao, y_ao, z_ao,
    )
    @static if @isdefined(CT_LOWBETA_CONDITIONING) && CT_LOWBETA_CONDITIONING
        if E_pert !== nothing && low_background !== nothing &&
           (E_pert_shell !== nothing || _ct_shell_stencil_all_local(E_pert, cell_layout, i, j, k))
            ao_e_pert = ct_scalar_average_to_point_coefficients_shell(
                E_pert, E_pert_shell, inverse_volume, inverse_volume_shell,
                cell_layout, i, j, k, x_ao, y_ao, z_ao,
            )
            ao_hydro = _ct_point6_lowbeta_anchor_hydro(
                ao_hydro, ao_e_pert, low_background,
            )
        end
    end
    return ao_hydro
end

@inline function _ct_conservative_average_to_point_adaptive_details_shell(
    U, conservative_shell, inverse_volume, inverse_volume_shell,
    cell_layout, i, j, k,
)
    T = eltype(U)
    fixed = _ct_point6_fixed_coefficients(T)
    homogeneous = _ct_point6_homogeneous_axes()
    identity = _ct_point6_identity_coefficients(T)
    fx = homogeneous[1] ? identity : fixed
    fy = homogeneous[2] ? identity : fixed
    fz = homogeneous[3] ? identity : fixed
    if !_ct_point6_adaptive_enabled()
        hydro = ct_conservative_average_to_point6_shell(
            U,conservative_shell,inverse_volume,inverse_volume_shell,
            cell_layout,i,j,k,
        )
        return hydro, fixed, fixed, fixed, fx, fy, fz, false
    end
    x_ao, y_ao, z_ao, x_sensor, y_sensor, z_sensor =
        ct_point6_shell_ao_coefficients(
            U,conservative_shell,cell_layout,i,j,k,
        )
    threshold = _ct_point6_sensor_threshold(T)
    x_coefficients,x_used = ct_point6_select_direction_coefficients(
        fixed,x_ao,x_sensor,threshold,
    )
    y_coefficients,y_used = ct_point6_select_direction_coefficients(
        fixed,y_ao,y_sensor,threshold,
    )
    z_coefficients,z_used = ct_point6_select_direction_coefficients(
        fixed,z_ao,z_sensor,threshold,
    )
    used_ao = x_used || y_used || z_used
    if !used_ao
        hydro = ct_conservative_average_to_point6_shell(
            U,conservative_shell,inverse_volume,inverse_volume_shell,
            cell_layout,i,j,k,
        )
        return hydro, x_ao, y_ao, z_ao, fx, fy, fz, false
    end
    hydro = ct_conservative_average_to_point_coefficients_shell(
        U,conservative_shell,inverse_volume,inverse_volume_shell,
        cell_layout,i,j,k,
        x_coefficients,y_coefficients,z_coefficients,
    )
    return hydro, x_ao, y_ao, z_ao, x_coefficients, y_coefficients, z_coefficients, true
end

@inline function ct_conservative_average_to_point_adaptive_shell(
    U, conservative_shell, inverse_volume, inverse_volume_shell,
    cell_layout, i, j, k,
)
    T = eltype(U)
    fixed = _ct_point6_fixed_coefficients(T)
    if !_ct_point6_adaptive_enabled()
        hydro = ct_conservative_average_to_point6_shell(
            U,conservative_shell,inverse_volume,inverse_volume_shell,
            cell_layout,i,j,k,
        )
        return hydro, fixed, fixed, fixed, false
    end
    x_ao, y_ao, z_ao, x_sensor, y_sensor, z_sensor =
        ct_point6_shell_ao_coefficients(
            U,conservative_shell,cell_layout,i,j,k,
        )
    threshold = _ct_point6_sensor_threshold(T)
    x_coefficients,x_used = ct_point6_select_direction_coefficients(
        fixed,x_ao,x_sensor,threshold,
    )
    y_coefficients,y_used = ct_point6_select_direction_coefficients(
        fixed,y_ao,y_sensor,threshold,
    )
    z_coefficients,z_used = ct_point6_select_direction_coefficients(
        fixed,z_ao,z_sensor,threshold,
    )
    used_ao = x_used || y_used || z_used
    if !used_ao
        hydro = ct_conservative_average_to_point6_shell(
            U,conservative_shell,inverse_volume,inverse_volume_shell,
            cell_layout,i,j,k,
        )
        return hydro, x_ao, y_ao, z_ao, false
    end
    hydro = ct_conservative_average_to_point_coefficients_shell(
        U,conservative_shell,inverse_volume,inverse_volume_shell,
        cell_layout,i,j,k,
        x_coefficients,y_coefficients,z_coefficients,
    )
    return hydro, x_ao, y_ao, z_ao, true
end

@inline function _ct_record_point6_recovery!(meta, mode::Int32)
    meta === nothing && return nothing
    @static if @isdefined(CT_POS_POINT6_TO_AO_COUNT)
        if mode == Int32(1) || mode == Int32(2)
            ct_record_fallback!(meta,CT_POS_POINT6_TO_AO_COUNT)
        end
        if mode == Int32(2)
            ct_record_fallback!(meta,CT_POS_POINT6_LIMIT_COUNT)
        end
        if mode == Int32(3)
            ct_record_fallback!(meta,CT_POS_POINT6_UNRECOVERABLE_COUNT)
        end
    end
    return nothing
end

@inline function _ct_point6_dual_sel_hydro(
    hydro::SVector{6,T}, magnetic::SVector{3,T},
    q_carrier, gamma::T,
    background::Union{Nothing,SVector{3,T}}=nothing,
) where {T}
    rho = hydro[1]
    if !(isfinite(rho) && rho > zero(T) &&
         all(isfinite, (hydro[2], hydro[3], hydro[4], hydro[5])) &&
         all(isfinite, magnetic) &&
         (background === nothing || all(isfinite, background)))
        return setindex(hydro, T(NaN), 5)
    end
    kinetic = T(0.5) * (hydro[2]^2 + hydro[3]^2 + hydro[4]^2) / rho
    mag_energy = _ct_point6_magnetic_energy(magnetic, background)
    e_primary = hydro[5] - kinetic - mag_energy
    isfinite(e_primary) || return setindex(hydro, T(NaN), 5)
    carrier_trusted_cell = @static if @isdefined(ct_carrier_trusted)
        ct_carrier_trusted(q_carrier, rho, gamma, e_primary)
    else
        true
    end
    e_eff = if !carrier_trusted_cell
        e_primary
    else
        ct_carrier_pressure_candidate(q_carrier, rho, gamma, e_primary)
    end
    return isfinite(e_eff) ? setindex(hydro, kinetic + e_eff, 5) : setindex(hydro, T(NaN), 5)
end

@inline function _ct_point6_current_low_is_admissible(
    low_hydro::SVector{6,T}, low_magnetic::SVector{3,T},
    q_carrier, gamma::T, min_rho::T, min_p::T,
    low_background::Union{Nothing,SVector{3,T}}=nothing,
) where {T}
    ct_point6_state_is_admissible(
        low_hydro, low_magnetic, gamma, min_rho, min_p, low_background,
    ) && return true
    @static if @isdefined(CT_DUAL_INTERNAL_ENERGY) && CT_DUAL_INTERNAL_ENERGY
        @static if @isdefined(ct_carrier_pressure_candidate)
            if !isothermal_mhd && q_carrier !== nothing &&
               all(isfinite, low_hydro) && all(isfinite, low_magnetic) &&
               (low_background === nothing || all(isfinite, low_background))
                rho_low = low_hydro[1]
                (isfinite(rho_low) && rho_low > zero(T) &&
                 rho_low >= min_rho) || return false
                min_internal = min_p / (gamma - one(T))
                e_low = _ct_point6_internal_energy(low_hydro, low_magnetic, low_background)
                isfinite(e_low) || return false
                carrier_trusted = @static if @isdefined(ct_carrier_trusted)
                    ct_carrier_trusted(q_carrier, rho_low, gamma, e_low)
                else
                    true
                end
                carrier_trusted || return false
                e_cand = ct_carrier_pressure_candidate(
                    q_carrier, rho_low, gamma, e_low,
                )
                return isfinite(e_cand) && e_cand > zero(T) &&
                       e_cand >= min_internal
            end
        end
    end
    return false
end

@inline function _ct_point6_select_with_dual_energy(
    candidate_hydro::SVector{6,T}, ao_hydro::SVector{6,T},
    low_hydro::SVector{6,T}, high_magnetic::SVector{3,T},
    low_magnetic::SVector{3,T}, q_carrier, gamma::T,
    min_rho::T, min_p::T, used_ao::Bool,
    high_background::Union{Nothing,SVector{3,T}}=nothing,
    low_background::Union{Nothing,SVector{3,T}}=nothing,
) where {T}
    @static if @isdefined(CT_DUAL_INTERNAL_ENERGY) && CT_DUAL_INTERNAL_ENERGY
        @static if @isdefined(ct_carrier_pressure_candidate)
            if !isothermal_mhd && q_carrier !== nothing &&
               all(isfinite, high_magnetic) && all(isfinite, low_magnetic)
                min_internal = min_p / (gamma - one(T))
                enter_ratio = @static if @isdefined(CT_DUAL_E_CONDITION_ENTER)
                    T(CT_DUAL_E_CONDITION_ENTER)
                else
                    T(0.05)
                end
                # Gate dual-energy mode strictly on the cell-average low-order state so
                # high-beta oscillatory shocks still engage WENO-AO/convex limiting first.
                rho_low = low_hydro[1]
                low_valid = isfinite(rho_low) && rho_low > zero(T) &&
                    all(isfinite, (low_hydro[2], low_hydro[3], low_hydro[4], low_hydro[5])) &&
                    (low_background === nothing || all(isfinite, low_background))
                low_in_dual_regime = false
                if low_valid
                    kinetic_low = T(0.5) * (low_hydro[2]^2 + low_hydro[3]^2 + low_hydro[4]^2) / rho_low
                    mag_low = T(0.5) * T(INV_MU0_SI) * (low_magnetic[1]^2 + low_magnetic[2]^2 + low_magnetic[3]^2)
                    e_low = low_hydro[5] - kinetic_low - _ct_point6_magnetic_energy(low_magnetic, low_background)
                    need_dual_low = isfinite(e_low) && (
                        !(e_low > zero(T) && e_low >= min_internal) ||
                        e_low < enter_ratio * max(kinetic_low + mag_low, eps(T))
                    )
                    low_carrier_trusted = @static if @isdefined(ct_carrier_trusted)
                        ct_carrier_trusted(q_carrier, rho_low, gamma, e_low)
                    else
                        true
                    end
                    if need_dual_low && low_carrier_trusted
                        e_cand_low = ct_carrier_pressure_candidate(q_carrier, rho_low, gamma, e_low)
                        low_in_dual_regime = isfinite(e_cand_low) && e_cand_low > zero(T) && e_cand_low >= min_internal
                    end
                end
                if low_in_dual_regime
                    cand_sel = _ct_point6_dual_sel_hydro(
                        candidate_hydro, high_magnetic, q_carrier, gamma, high_background,
                    )
                    ao_sel = used_ao ? cand_sel : _ct_point6_dual_sel_hydro(
                        ao_hydro, high_magnetic, q_carrier, gamma, high_background,
                    )
                    low_sel = _ct_point6_dual_sel_hydro(
                        low_hydro, low_magnetic, q_carrier, gamma, low_background,
                    )
                    hydro_sel, _, theta, recovery_mode = ct_point6_select_admissible_state(
                        cand_sel, ao_sel, low_sel,
                        zero(high_magnetic), zero(low_magnetic),
                        gamma, min_rho, min_p, used_ao,
                    )
                    magnetic = theta < one(theta) ?
                        _ct_point6_blend(low_magnetic, high_magnetic, theta) :
                        high_magnetic
                    primitive = ct_mhd_point_conservative_to_primitive(
                        hydro_sel, zero(high_magnetic), gamma,
                    )
                    primitive = SVector{9,T}(
                        primitive[1], primitive[2], primitive[3], primitive[4],
                        primitive[5], magnetic[1], magnetic[2], magnetic[3],
                        primitive[9],
                    )
                    if recovery_mode == Int32(3)
                        primitive = _ct_point6_apply_dual_energy_pressure(
                            primitive, q_carrier, gamma, min_p, recovery_mode,
                        )
                    end
                    return (theta, recovery_mode, primitive)
                end
            end
        end
    end
    hydro, magnetic, theta, recovery_mode = ct_point6_select_admissible_state(
        candidate_hydro, ao_hydro, low_hydro, high_magnetic, low_magnetic,
        gamma, min_rho, min_p, used_ao, high_background, low_background,
    )
    primitive = ct_mhd_point_conservative_to_primitive(
        hydro, magnetic, gamma,
        theta < one(theta) ? _ct_point6_blend_bg(low_background, high_background, theta) : high_background,
    )
    @static if @isdefined(CT_DUAL_INTERNAL_ENERGY) && CT_DUAL_INTERNAL_ENERGY
        if !isothermal_mhd && q_carrier !== nothing &&
           recovery_mode == Int32(3) &&
           all(isfinite, high_magnetic) && all(isfinite, low_magnetic) &&
           isfinite(primitive[5])
            primitive = _ct_point6_apply_dual_energy_pressure(
                primitive, q_carrier, gamma, min_p, recovery_mode,
            )
        end
    end
    return (theta, recovery_mode, primitive)
end

@inline function _ct_point6_apply_dual_energy_pressure(
    primitive::SVector{9,T}, q_carrier, gamma::T, minimum_pressure::T, recovery_mode::Int32,
) where {T}
    @static if @isdefined(CT_DUAL_INTERNAL_ENERGY) && CT_DUAL_INTERNAL_ENERGY
        @static if @isdefined(ct_carrier_pressure_candidate)
            if !isothermal_mhd && q_carrier !== nothing
                rho = primitive[1]
                if isfinite(rho) && rho > zero(T)
                    kinetic = T(0.5) * rho * (primitive[2]^2 + primitive[3]^2 + primitive[4]^2)
                    magnetic_energy = T(0.5) * T(INV_MU0_SI) * (primitive[6]^2 + primitive[7]^2 + primitive[8]^2)
                    internal_primary = primitive[5] / (gamma - one(T))
                    min_internal = minimum_pressure / (gamma - one(T))
                    enter_ratio = @static if @isdefined(CT_DUAL_E_CONDITION_ENTER)
                        T(CT_DUAL_E_CONDITION_ENTER)
                    else
                        T(0.05)
                    end
                    isfinite(internal_primary) || return primitive
                    invalid_primary = !(internal_primary > zero(T) &&
                                        internal_primary >= min_internal)
                    if invalid_primary || recovery_mode == Int32(3) ||
                       internal_primary < enter_ratio * max(kinetic + magnetic_energy, eps(T))
                        e_cand = ct_carrier_pressure_candidate(q_carrier, rho, gamma, internal_primary)
                        if isfinite(e_cand) && e_cand != internal_primary
                            return setindex(primitive, (gamma - one(T)) * e_cand, 5)
                        end
                    end
                end
            end
        end
    end
    return primitive
end

@inline function _ct_store_q_direct_shell!(
    Q, U, background_cell, conservative_shell, cell_layout,
    face_fluxes, face_shells, background_fluxes, background_shells,
    face_metrics, area_vector_shells, face_layout,
    i, j, k, gamma, gas_constant,
    rho_e_aux=nothing,
    E_pert=nothing,
    E_pert_shell=nothing,
    rho_e_aux_shell=nothing,
)
    magnetic = ct_recover_cell_b_lsq2_shell(
        face_fluxes,face_shells,background_fluxes,background_shells,
        face_metrics,area_vector_shells,face_layout,i,j,k,
    )
    background = nothing
    if background_cell !== nothing
        no_background = (nothing,nothing,nothing)
        background = ct_recover_cell_b_lsq2_shell(
            background_fluxes,background_shells,no_background,no_background,
            face_metrics,area_vector_shells,face_layout,i,j,k,
        )
    end
    hydro = _ct_shell_lowbeta_direct_hydro(
        E_pert, E_pert_shell, background,
        U, conservative_shell, cell_layout, i, j, k,
    )
    lowbeta_cond = @static if @isdefined(CT_LOWBETA_CONDITIONING) && CT_LOWBETA_CONDITIONING
        E_pert !== nothing && background !== nothing &&
            (E_pert_shell !== nothing || checkbounds(Bool, E_pert, i, j, k))
    else
        false
    end
    cond_bg = lowbeta_cond ? background : nothing
    primitive = ct_mhd_point_conservative_to_primitive(
        hydro,magnetic,gamma,cond_bg,
    )
    @static if @isdefined(CT_DUAL_INTERNAL_ENERGY) && CT_DUAL_INTERNAL_ENERGY
        if rho_e_aux !== nothing && !isothermal_mhd && isfinite(hydro[1]) && hydro[1] > zero(FT) &&
           isfinite(hydro[5]) && isfinite(primitive[5]) &&
           (rho_e_aux_shell !== nothing || checkbounds(Bool, rho_e_aux, i, j, k))
            q_carrier = _ct_shell_scalar_value(
                rho_e_aux, rho_e_aux_shell, cell_layout, i, j, k,
            )
            kinetic=FT(0.5)*(hydro[2]^2+hydro[3]^2+hydro[4]^2)/hydro[1]
            magnetic_energy=FT(0.5)*INV_MU0_SI*sum(abs2,magnetic)
            internal_primary = _ct_point6_internal_energy(hydro, magnetic, cond_bg)
            enter_ratio = @static if @isdefined(CT_DUAL_E_CONDITION_ENTER)
                CT_DUAL_E_CONDITION_ENTER
            else
                FT(0.05)
            end
            if isfinite(internal_primary) && internal_primary <
               enter_ratio*max(kinetic+magnetic_energy,eps(FT))
                primitive=setindex(primitive,
                    (gamma-one(FT))*ct_carrier_pressure_candidate(
                        q_carrier,hydro[1],gamma,
                        internal_primary),5)
            end
        end
    end
    if background !== nothing
        @inbounds begin
            background_cell[i,j,k,1]=background[1]
            background_cell[i,j,k,2]=background[2]
            background_cell[i,j,k,3]=background[3]
        end
    end
    temperature = (isfinite(primitive[1]) && primitive[1] > zero(FT)) ?
        primitive[5]/(primitive[1]*gas_constant) : FT(NaN)
    @inbounds begin
        Q[i,j,k,1]=primitive[1]; Q[i,j,k,2]=primitive[2]
        Q[i,j,k,3]=primitive[3]; Q[i,j,k,4]=primitive[4]
        Q[i,j,k,5]=primitive[5]; Q[i,j,k,6]=temperature
        Q[i,j,k,QBX]=primitive[6]; Q[i,j,k,QBY]=primitive[7]
        Q[i,j,k,QBZ]=primitive[8]; Q[i,j,k,QPSI]=zero(FT)
    end
    return
end

@inline function _ct_ghost_is_pure_physical(
    i, j, k, nxp, nyp, nzp, physical_faces, comm_faces,
)
    physical =
        (physical_faces[1] && i <= NG) ||
        (physical_faces[2] && i > nxp + NG) ||
        (physical_faces[3] && j <= NG) ||
        (physical_faces[4] && j > nyp + NG) ||
        (physical_faces[5] && k <= NG) ||
        (physical_faces[6] && k > nzp + NG)
    comm =
        (comm_faces[1] && i <= NG) ||
        (comm_faces[2] && i > nxp + NG) ||
        (comm_faces[3] && j <= NG) ||
        (comm_faces[4] && j > nyp + NG) ||
        (comm_faces[5] && k <= NG) ||
        (comm_faces[6] && k > nzp + NG)
    return physical && !comm
end

function ct_derive_q_direct_ghost_kernel!(
    Q, U, background_cell, conservative_shell, cell_layout,
    face_fluxes, face_shells, background_fluxes, background_shells,
    face_metrics, area_vector_shells, face_layout,
    nxp, nyp, nzp, gamma, gas_constant, physical_faces,
    rho_e_aux=nothing,
    E_pert=nothing,
    E_pert_shell=nothing,
    rho_e_aux_shell=nothing,
    comm_faces::NTuple{6,Bool}=ntuple(_ -> false, Val(6)),
)
    i = (blockIdx().x - Int32(1))*blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1))*blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1))*blockDim().z + threadIdx().z
    if i > nxp+2NG || j > nyp+2NG || k > nzp+2NG
        return
    end
    if NG < i <= nxp+NG && NG < j <= nyp+NG && NG < k <= nzp+NG
        return
    end
    _ct_ghost_is_pure_physical(i, j, k, nxp, nyp, nzp, physical_faces, comm_faces) && return
    _ct_store_q_direct_shell!(
        Q,U,background_cell,conservative_shell,cell_layout,
        face_fluxes,face_shells,background_fluxes,background_shells,
        face_metrics,area_vector_shells,face_layout,
        i,j,k,gamma,gas_constant,
        rho_e_aux,
        E_pert,
        E_pert_shell,
        rho_e_aux_shell,
    )
    return
end

function ct_derive_q_direct_ghost!(
    b, halo, nxp, nyp, nzp;
    gamma,
    gas_constant,
    physical_faces::NTuple{6,Bool}=ntuple(_ -> false,Val(6)),
    comm_faces::NTuple{6,Bool}=ntuple(_ -> false,Val(6)),
)
    face_fluxes=(b.Bx_face,b.By_face,b.Bz_face)
    background_fluxes=hasproperty(b,:B0x_face) ?
        (b.B0x_face,b.B0y_face,b.B0z_face) : (nothing,nothing,nothing)
    background_cell=hasproperty(b,:B0_cell) ? b.B0_cell : nothing
    face_metrics=(
        (b.Areai,b.nxi,b.nyi,b.nzi),
        (b.Areaj,b.nxj,b.nyj,b.nzj),
        (b.Areak,b.nxk,b.nyk,b.nzk),
    )
    total=(nxp+2NG,nyp+2NG,nzp+2NG)
    blocks=ntuple(axis -> cld(total[axis],nthreads[axis]),Val(3))
    @gpu_launch threads=nthreads blocks=blocks ct_derive_q_direct_ghost_kernel!(
        b.Q,b.U,background_cell,halo.conservative_shell,halo.cell_layout,
        face_fluxes,halo.face_b_shells,background_fluxes,
        halo.background_face_shells,face_metrics,halo.face_area_vector_shells,
        halo.face_layout,Int32(nxp),Int32(nyp),Int32(nzp),
        FT(gamma),FT(gas_constant),physical_faces,
        hasproperty(b,:rho_e_aux) ? b.rho_e_aux : nothing,
        hasproperty(b,:E_pert) ? b.E_pert : nothing,
        hasproperty(halo,:perturbation_energy_shell) ? halo.perturbation_energy_shell : nothing,
        hasproperty(halo,:rho_e_aux_shell) ? halo.rho_e_aux_shell : nothing,
        comm_faces,
    )
    return nothing
end

@inline function _ct_store_q_point6_shell!(
    Q, U, background_cell, conservative_shell,
    inverse_volume, inverse_volume_shell,
    cell_layout, face_fluxes, face_shells,
    background_fluxes, background_shells, face_metrics,
    area_vector_shells, face_layout, point_anchor, positivity_meta,
    i, j, k, gamma, gas_constant,
    E_pert=nothing, E_pert_shell=nothing,
    rho_e_aux=nothing, rho_e_aux_shell=nothing,
)
    return _ct_store_q_point6_shell_impl!(
        E_pert, E_pert_shell,
        Q, U, background_cell, conservative_shell,
        inverse_volume, inverse_volume_shell,
        cell_layout, face_fluxes, face_shells,
        background_fluxes, background_shells, face_metrics,
        area_vector_shells, face_layout, point_anchor, positivity_meta,
        i, j, k, gamma, gas_constant,
        rho_e_aux, rho_e_aux_shell,
    )
end

@inline function _ct_store_q_point6_shell_impl!(
    E_pert, E_pert_shell,
    Q, U, background_cell, conservative_shell,
    inverse_volume, inverse_volume_shell,
    cell_layout, face_fluxes, face_shells,
    background_fluxes, background_shells, face_metrics,
    area_vector_shells, face_layout, point_anchor, positivity_meta,
    i, j, k, gamma, gas_constant,
    rho_e_aux=nothing, rho_e_aux_shell=nothing,
)
    high_magnetic = ct_recover_cell_b_point6_shell(
        face_fluxes, face_shells, background_fluxes, background_shells,
        face_metrics, area_vector_shells, face_layout, i, j, k,
    )
    local_active = _ct_active_shell_offset(cell_layout,i,j,k) == 0
    low_magnetic = if local_active
        # The six faces adjacent to an active cell are present in the local
        # staggered arrays, including the duplicated normal endpoint of a thin
        # periodic direction.  They are the authoritative compact fallback;
        # using a packed topological face slot here can import an incomplete
        # wide-halo value even though all six local faces are finite.
        _ct_recover_cell_b_from_face_fluxes(
            face_fluxes[1],face_fluxes[2],face_fluxes[3],
            face_metrics[1]...,face_metrics[2]...,face_metrics[3]...,
            CT_CELL_B_LSQ2,i,j,k,background_fluxes...,
        )
    else
        ct_recover_cell_b_lsq2_shell(
            face_fluxes,face_shells,background_fluxes,background_shells,
            face_metrics,area_vector_shells,face_layout,i,j,k,
        )
    end
    no_background = (nothing,nothing,nothing)
    low_background = background_cell === nothing ? nothing : if local_active
        _ct_recover_cell_b_from_face_fluxes(
            background_fluxes[1],background_fluxes[2],background_fluxes[3],
            face_metrics[1]...,face_metrics[2]...,face_metrics[3]...,
            CT_CELL_B_LSQ2,i,j,k,
        )
    else
        ct_recover_cell_b_lsq2_shell(
            background_fluxes,background_shells,
            no_background,no_background,
            face_metrics,area_vector_shells,face_layout,i,j,k,
        )
    end
    high_background = background_cell === nothing ? nothing :
        ct_recover_cell_b_point6_shell(
            background_fluxes,background_shells,
            no_background,no_background,
            face_metrics,area_vector_shells,face_layout,i,j,k,
        )
    candidate_hydro, x_ao, y_ao, z_ao, x_coefficients, y_coefficients, z_coefficients, used_ao =
        _ct_conservative_average_to_point_adaptive_details_shell(
            U,conservative_shell,inverse_volume,inverse_volume_shell,
            cell_layout,i,j,k,
        )
    ao_hydro = used_ao ? candidate_hydro :
        ct_conservative_average_to_point_coefficients_shell(
            U,conservative_shell,inverse_volume,inverse_volume_shell,
            cell_layout,i,j,k,x_ao,y_ao,z_ao,
        )
    high_cond_bg = nothing
    low_cond_bg = nothing
    cand_conditioned = false
    low_conditioned = false
    @static if @isdefined(CT_LOWBETA_CONDITIONING) && CT_LOWBETA_CONDITIONING
        cand_conditioned = E_pert !== nothing && high_background !== nothing &&
            (E_pert_shell !== nothing || _ct_shell_stencil_all_local(E_pert,cell_layout,i,j,k))
        low_conditioned = E_pert !== nothing && low_background !== nothing &&
            (E_pert_shell !== nothing || checkbounds(Bool, E_pert, i, j, k))
        if cand_conditioned
            candidate_e_pert = ct_scalar_average_to_point_coefficients_shell(
                E_pert,E_pert_shell,inverse_volume,inverse_volume_shell,
                cell_layout,i,j,k,x_coefficients,y_coefficients,z_coefficients,
            )
            candidate_hydro = _ct_point6_lowbeta_anchor_hydro(
                candidate_hydro,candidate_e_pert,high_background,
            )
            if used_ao
                ao_hydro = candidate_hydro
            else
                ao_e_pert = ct_scalar_average_to_point_coefficients_shell(
                    E_pert,E_pert_shell,inverse_volume,inverse_volume_shell,
                    cell_layout,i,j,k,x_ao,y_ao,z_ao,
                )
                ao_hydro = _ct_point6_lowbeta_anchor_hydro(
                    ao_hydro,ao_e_pert,high_background,
                )
            end
            high_cond_bg = high_background
        end
    end
    low_hydro = if low_conditioned && !cand_conditioned
        low_e_pert = _ct_shell_scalar_value(
            E_pert, E_pert_shell, cell_layout, i, j, k,
        )
        raw_low = ct_conservative_direct_shell(U, conservative_shell, cell_layout, i, j, k)
        slot5_low = isfinite(raw_low[5]) ?
            low_e_pert + FT(0.5)*INV_MU0_SI*dot(low_background, low_background) : raw_low[5]
        setindex(raw_low, slot5_low, 5)
    else
        low_conditioned && (low_cond_bg = low_background)
        _ct_shell_lowbeta_direct_hydro(E_pert,E_pert_shell,low_background,
            U,conservative_shell,cell_layout,i,j,k,
        )
    end
    q_carrier_shell = @static if @isdefined(CT_DUAL_INTERNAL_ENERGY) && CT_DUAL_INTERNAL_ENERGY
        if rho_e_aux !== nothing &&
           (rho_e_aux_shell !== nothing || checkbounds(Bool, rho_e_aux, i, j, k))
            _ct_shell_scalar_value(
                rho_e_aux, rho_e_aux_shell, cell_layout, i, j, k,
            )
        else
            nothing
        end
    else
        nothing
    end
    @static if !isothermal_mhd
        if point_anchor !== nothing && _ct_point6_current_low_is_admissible(
            low_hydro, low_magnetic, q_carrier_shell, gamma,
            eltype(U)(density_floor), eltype(U)(pressure_floor), low_cond_bg,
        )
            @inbounds anchor_primitive = SVector{9,FT}(
                point_anchor[i,j,k,1],point_anchor[i,j,k,2],
                point_anchor[i,j,k,3],point_anchor[i,j,k,4],
                point_anchor[i,j,k,5],point_anchor[i,j,k,QBX],
                point_anchor[i,j,k,QBY],point_anchor[i,j,k,QBZ],
                point_anchor[i,j,k,QPSI],
            )
            temporal_hydro,temporal_magnetic,temporal_valid =
                ct_point6_temporal_anchor_candidate(
                    anchor_primitive,high_magnetic,low_magnetic,gamma,
                    eltype(U)(density_floor),eltype(U)(pressure_floor),
                    high_cond_bg,low_cond_bg,
                )
            if temporal_valid
                low_hydro = temporal_hydro
                low_magnetic = temporal_magnetic
                # The temporal anchor uses the finite POINT6 total magnetic
                # trace when available.  Its background partner must then be
                # POINT6 as well; blending from an LSQ2 B0 would manufacture
                # a perturbation even when every dynamic face flux is zero.
                if low_background !== nothing &&
                   _ct_point6_vector_is_finite(high_magnetic) &&
                   _ct_point6_vector_is_finite(high_background) &&
                   (high_cond_bg === nothing || _ct_point6_vector_is_finite(high_cond_bg))
                    low_background = high_background
                    high_cond_bg !== nothing && (low_cond_bg = high_cond_bg)
                end
            end
        end
    end
    theta, recovery_mode, primitive = _ct_point6_select_with_dual_energy(
        candidate_hydro, ao_hydro, low_hydro, high_magnetic, low_magnetic,
        q_carrier_shell, eltype(U)(gamma),
        eltype(U)(density_floor), eltype(U)(pressure_floor), used_ao,
        high_cond_bg, low_cond_bg,
    )
    _ct_record_point6_recovery!(positivity_meta, recovery_mode)
    if background_cell !== nothing
        background = high_background
        if theta < one(theta)
            background = _ct_point6_blend(
                low_background,high_background,theta,
            )
        end
        @inbounds begin
            background_cell[i,j,k,1]=background[1]
            background_cell[i,j,k,2]=background[2]
            background_cell[i,j,k,3]=background[3]
        end
    end
    temperature = (isfinite(primitive[1]) && primitive[1] > zero(FT)) ?
        primitive[5]/(primitive[1]*gas_constant) : FT(NaN)
    @inbounds begin
        Q[i,j,k,1]=primitive[1]; Q[i,j,k,2]=primitive[2]
        Q[i,j,k,3]=primitive[3]; Q[i,j,k,4]=primitive[4]
        Q[i,j,k,5]=primitive[5]; Q[i,j,k,6]=temperature
        Q[i,j,k,QBX]=primitive[6]; Q[i,j,k,QBY]=primitive[7]
        Q[i,j,k,QBZ]=primitive[8]; Q[i,j,k,QPSI]=zero(FT)
    end
    return
end

function ct_derive_q_point6_ghost_kernel!(
    Q, U, background_cell, conservative_shell,
    inverse_volume, inverse_volume_shell,
    cell_layout, face_fluxes, face_shells,
    background_fluxes, background_shells, face_metrics,
    area_vector_shells, face_layout, point_anchor, positivity_meta,
    nxp, nyp, nzp,
    gamma, gas_constant, physical_faces,
    E_pert=nothing, E_pert_shell=nothing,
    rho_e_aux=nothing, rho_e_aux_shell=nothing,
    comm_faces::NTuple{6,Bool}=ntuple(_ -> false, Val(6)),
    ioff::Int32=Int32(0), joff::Int32=Int32(0), koff::Int32=Int32(0),
)
    i = (blockIdx().x - Int32(1))*blockDim().x + threadIdx().x + ioff
    j = (blockIdx().y - Int32(1))*blockDim().y + threadIdx().y + joff
    k = (blockIdx().z - Int32(1))*blockDim().z + threadIdx().z + koff
    i_max = ioff > Int32(0) ? nxp + Int32(NG) : nxp + Int32(2)*Int32(NG)
    j_max = joff > Int32(0) ? nyp + Int32(NG) : nyp + Int32(2)*Int32(NG)
    k_max = koff > Int32(0) ? nzp + Int32(NG) : nzp + Int32(2)*Int32(NG)
    if i > i_max || j > j_max || k > k_max
        return
    end
    if NG < i <= nxp+NG && NG < j <= nyp+NG && NG < k <= nzp+NG
        return
    end
    _ct_ghost_is_pure_physical(i, j, k, nxp, nyp, nzp, physical_faces, comm_faces) && return
    _ct_store_q_point6_shell!(
        Q,U,background_cell,conservative_shell,
        inverse_volume,inverse_volume_shell,
        cell_layout,face_fluxes,face_shells,background_fluxes,
        background_shells,face_metrics,area_vector_shells,face_layout,
        point_anchor,positivity_meta,i,j,k,gamma,gas_constant,E_pert,E_pert_shell,
        rho_e_aux,rho_e_aux_shell,
    )
    return
end

function ct_derive_q_point6_topological_active_kernel!(
    Q, U, background_cell, conservative_shell,
    inverse_volume, inverse_volume_shell,
    cell_layout, face_fluxes, face_shells,
    background_fluxes, background_shells, face_metrics,
    area_vector_shells, face_layout, point_anchor, positivity_meta,
    nxp, nyp, nzp,
    gamma, gas_constant, physical_faces,
    E_pert=nothing, E_pert_shell=nothing,
    rho_e_aux=nothing, rho_e_aux_shell=nothing,
)
    i = (blockIdx().x - Int32(1))*blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1))*blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1))*blockDim().z + threadIdx().z
    if i > nxp || j > nyp || k > nzp
        return
    end
    homogeneous = _ct_point6_homogeneous_axes()
    reach = Int32(2)
    touches_topology =
        (!homogeneous[1] && ((i <= reach && !physical_faces[1]) || (i > nxp-reach && !physical_faces[2]))) ||
        (!homogeneous[2] && ((j <= reach && !physical_faces[3]) || (j > nyp-reach && !physical_faces[4]))) ||
        (!homogeneous[3] && ((k <= reach && !physical_faces[5]) || (k > nzp-reach && !physical_faces[6])))
    touches_physical =
        (!homogeneous[1] && ((i <= reach && physical_faces[1]) || (i > nxp-reach && physical_faces[2]))) ||
        (!homogeneous[2] && ((j <= reach && physical_faces[3]) || (j > nyp-reach && physical_faces[4]))) ||
        (!homogeneous[3] && ((k <= reach && physical_faces[5]) || (k > nzp-reach && physical_faces[6])))
    (touches_topology && !touches_physical) || return
    _ct_store_q_point6_shell!(
        Q,U,background_cell,conservative_shell,
        inverse_volume,inverse_volume_shell,
        cell_layout,face_fluxes,face_shells,background_fluxes,
        background_shells,face_metrics,area_vector_shells,face_layout,
        point_anchor,positivity_meta,i+NG,j+NG,k+NG,gamma,gas_constant,E_pert,E_pert_shell,
        rho_e_aux,rho_e_aux_shell,
    )
    return
end

function ct_derive_q_point6_ghost!(
    b, halo, nxp, nyp, nzp;
    physical_faces::NTuple{6,Bool}=ntuple(_ -> false, Val(6)),
    positivity_meta=nothing, point_anchor=nothing,
    comm_faces::NTuple{6,Bool}=ntuple(_ -> false, Val(6)),
    local_periodic::NTuple{3,Bool}=(false, false, false),
)
    all(local_periodic) && return nothing
    face_fluxes = (b.Bx_face,b.By_face,b.Bz_face)
    background_fluxes = hasproperty(b,:B0x_face) ?
        (b.B0x_face,b.B0y_face,b.B0z_face) : (nothing,nothing,nothing)
    background_cell = hasproperty(b,:B0_cell) ? b.B0_cell : nothing
    face_metrics = (
        (b.Areai,b.nxi,b.nyi,b.nzi),
        (b.Areaj,b.nxj,b.nyj,b.nzj),
        (b.Areak,b.nxk,b.nyk,b.nzk),
    )
    total = (
        local_periodic[1] ? nxp : nxp + 2NG,
        local_periodic[2] ? nyp : nyp + 2NG,
        local_periodic[3] ? nzp : nzp + 2NG,
    )
    ioff = local_periodic[1] ? Int32(NG) : Int32(0)
    joff = local_periodic[2] ? Int32(NG) : Int32(0)
    koff = local_periodic[3] ? Int32(NG) : Int32(0)
    th = isdefined(@__MODULE__, :_ct_coalesced_3d_threads) ?
        _ct_coalesced_3d_threads(total[1], total[2], total[3]) : nthreads
    blocks = ntuple(axis -> cld(total[axis],th[axis]), Val(3))
    @gpu_launch threads=th blocks=blocks ct_derive_q_point6_ghost_kernel!(
        b.Q,b.U,background_cell,halo.conservative_shell,
        b.Vol,halo.inverse_volume_shell,
        halo.cell_layout,face_fluxes,halo.face_b_shells,
        background_fluxes,halo.background_face_shells,face_metrics,
        halo.face_area_vector_shells,halo.face_layout,point_anchor,
        positivity_meta,
        Int32(nxp),Int32(nyp),Int32(nzp),FT(γ),FT(Rg),physical_faces,
        hasproperty(b,:E_pert) ? b.E_pert : nothing,
        hasproperty(halo,:perturbation_energy_shell) ? halo.perturbation_energy_shell : nothing,
        hasproperty(b,:rho_e_aux) ? b.rho_e_aux : nothing,
        hasproperty(halo,:rho_e_aux_shell) ? halo.rho_e_aux_shell : nothing,
        comm_faces, ioff, joff, koff)
    return nothing
end

function ct_derive_q_point6_topological_active!(
    b, halo, nxp, nyp, nzp;
    physical_faces::NTuple{6,Bool}=ntuple(_ -> false, Val(6)),
    positivity_meta=nothing, point_anchor=nothing,
)
    face_fluxes = (b.Bx_face,b.By_face,b.Bz_face)
    background_fluxes = hasproperty(b,:B0x_face) ?
        (b.B0x_face,b.B0y_face,b.B0z_face) : (nothing,nothing,nothing)
    background_cell = hasproperty(b,:B0_cell) ? b.B0_cell : nothing
    face_metrics = (
        (b.Areai,b.nxi,b.nyi,b.nzi),
        (b.Areaj,b.nxj,b.nyj,b.nzj),
        (b.Areak,b.nxk,b.nyk,b.nzk),
    )
    th = isdefined(@__MODULE__, :_ct_coalesced_3d_threads) ?
        _ct_coalesced_3d_threads(nxp, nyp, nzp) : nthreads
    blocks = (
        cld(nxp,th[1]), cld(nyp,th[2]), cld(nzp,th[3]),
    )
    @gpu_launch threads=th blocks=blocks ct_derive_q_point6_topological_active_kernel!(
        b.Q,b.U,background_cell,halo.conservative_shell,
        b.Vol,halo.inverse_volume_shell,
        halo.cell_layout,face_fluxes,halo.face_b_shells,
        background_fluxes,halo.background_face_shells,face_metrics,
        halo.face_area_vector_shells,halo.face_layout,point_anchor,
        positivity_meta,
        Int32(nxp),Int32(nyp),Int32(nzp),FT(γ),FT(Rg),physical_faces,
        hasproperty(b,:E_pert) ? b.E_pert : nothing,
        hasproperty(halo,:perturbation_energy_shell) ? halo.perturbation_energy_shell : nothing,
        hasproperty(b,:rho_e_aux) ? b.rho_e_aux : nothing,
        hasproperty(halo,:rho_e_aux_shell) ? halo.rho_e_aux_shell : nothing)
    return nothing
end

