@inline function ct_average_to_point6(v::SVector{5,T}) where {T}
    return T(3)/T(640)*v[1] - T(29)/T(480)*v[2] +
           T(1067)/T(960)*v[3] - T(29)/T(480)*v[4] +
           T(3)/T(640)*v[5]
end

@inline function ct_point_to_average6(v::SVector{5,T}) where {T}
    return -T(17)/T(5760)*v[1] + T(77)/T(1440)*v[2] +
           T(863)/T(960)*v[3] + T(77)/T(1440)*v[4] -
           T(17)/T(5760)*v[5]
end

@inline function _ct_point_to_average6_weight(::Type{T}, index) where {T}
    return index == 1 || index == 5 ? -T(17)/T(5760) :
           (index == 2 || index == 4 ? T(77)/T(1440) : T(863)/T(960))
end

# Convert the pointwise primitive total-energy density to the finite-volume
# cell average consumed by POINT6.  This is the inverse-direction companion
# of `ct_conservative_average_to_point6`: the tensor-product quadrature is
# sixth-order on a Cartesian structured block and changes only the numerical
# representation, not the prescribed primitive initial/boundary state.
@inline function ct_point6_primitive_energy_to_average(Q, i, j, k, gamma)
    T = eltype(Q)
    homogeneous = _ct_point6_homogeneous_axes()
    energy_average = zero(T)
    for x_index in 1:5
        homogeneous[1] && x_index != 3 && continue
        ii = i + x_index - 3
        weight_x = homogeneous[1] ? one(T) : _ct_point_to_average6_weight(T, x_index)
        for y_index in 1:5
            homogeneous[2] && y_index != 3 && continue
            jj = j + y_index - 3
            weight_y = homogeneous[2] ? one(T) : _ct_point_to_average6_weight(T, y_index)
            for z_index in 1:5
                homogeneous[3] && z_index != 3 && continue
                kk = k + z_index - 3
                weight_z = homogeneous[3] ? one(T) : _ct_point_to_average6_weight(T, z_index)
                @inbounds begin
                    rho = Q[ii,jj,kk,1]
                    velocity_x = Q[ii,jj,kk,2]
                    velocity_y = Q[ii,jj,kk,3]
                    velocity_z = Q[ii,jj,kk,4]
                    pressure = Q[ii,jj,kk,5]
                    magnetic_x = Q[ii,jj,kk,QBX]
                    magnetic_y = Q[ii,jj,kk,QBY]
                    magnetic_z = Q[ii,jj,kk,QBZ]
                end
                @static if @isdefined(isothermal_mhd) && isothermal_mhd
                    point_energy = pressure + T(0.5)*rho*(
                        velocity_x^2 + velocity_y^2 + velocity_z^2
                    ) + T(0.5)*INV_MU0_SI*(
                        magnetic_x^2 + magnetic_y^2 + magnetic_z^2
                    )
                else
                    thermal_denominator = gamma - one(T)
                    point_energy = (thermal_denominator == zero(T) ? T(NaN) : pressure/thermal_denominator) + T(0.5)*rho*(
                        velocity_x^2 + velocity_y^2 + velocity_z^2
                    ) + T(0.5)*INV_MU0_SI*(
                        magnetic_x^2 + magnetic_y^2 + magnetic_z^2
                    )
                end
                energy_average += weight_x*weight_y*weight_z*point_energy
            end
        end
    end
    return energy_average
end

@inline function ct_point6_primitive_internal_to_average(Q, i, j, k, gamma)
    T = eltype(Q)
    @static if @isdefined(isothermal_mhd) && isothermal_mhd
        return zero(T)
    end
    gamma == one(T) && return zero(T)
    homogeneous = _ct_point6_homogeneous_axes()
    internal_average = zero(T)
    for x_index in 1:5
        homogeneous[1] && x_index != 3 && continue
        ii = i+x_index-3
        weight_x = homogeneous[1] ? one(T) : _ct_point_to_average6_weight(T,x_index)
        for y_index in 1:5
            homogeneous[2] && y_index != 3 && continue
            jj = j+y_index-3
            weight_y = homogeneous[2] ? one(T) : _ct_point_to_average6_weight(T,y_index)
            for z_index in 1:5
                homogeneous[3] && z_index != 3 && continue
                kk = k+z_index-3
                weight_z = homogeneous[3] ? one(T) : _ct_point_to_average6_weight(T,z_index)
                @inbounds internal_average += weight_x*weight_y*weight_z*
                    Q[ii,jj,kk,5]/(gamma-one(T))
            end
        end
    end
    return internal_average
end

@inline function ct_scalar_average_to_point6(
    scalar_average, inverse_volume, i, j, k,
)
    T = eltype(scalar_average)
    homogeneous = _ct_point6_homogeneous_axes()
    scalar_point = zero(T)
    jacobian_point = zero(T)
    for x_index in 1:5
        homogeneous[1] && x_index != 3 && continue
        ii = i+x_index-3
        weight_x = homogeneous[1] ? one(T) : _ct_average_to_point6_weight(T,x_index)
        for y_index in 1:5
            homogeneous[2] && y_index != 3 && continue
            jj = j+y_index-3
            weight_y = homogeneous[2] ? one(T) : _ct_average_to_point6_weight(T,y_index)
            for z_index in 1:5
                homogeneous[3] && z_index != 3 && continue
                kk = k+z_index-3
                weight_z = homogeneous[3] ? one(T) : _ct_average_to_point6_weight(T,z_index)
                weight = weight_x*weight_y*weight_z
                @inbounds jacobian_average = one(T)/inverse_volume[ii,jj,kk]
                weighted_jacobian = weight*jacobian_average
                jacobian_point += weighted_jacobian
                @inbounds scalar_point +=
                    weighted_jacobian*scalar_average[ii,jj,kk]
            end
        end
    end
    return (isfinite(jacobian_point) && jacobian_point > zero(T)) ?
           scalar_point/jacobian_point : T(NaN)
end

@inline function ct_face_to_center6(v::SVector{6,T}) where {T}
    return (T(3)*v[1] - T(25)*v[2] + T(150)*v[3] +
            T(150)*v[4] - T(25)*v[5] + T(3)*v[6])/T(256)
end

@inline function _ct_average_to_point6_weight(::Type{T}, index) where {T}
    return index == 1 || index == 5 ? T(3)/T(640) :
           (index == 2 || index == 4 ? -T(29)/T(480) : T(1067)/T(960))
end

@inline function _ct_point6_fixed_coefficients(::Type{T}) where {T}
    return SVector{5,T}(
        T(3)/T(640), -T(29)/T(480), T(1067)/T(960),
        -T(29)/T(480), T(3)/T(640),
    )
end

@inline function _ct_point6_identity_coefficients(::Type{T}) where {T}
    return SVector{5,T}(zero(T), zero(T), one(T), zero(T), zero(T))
end

@inline function _ct_point6_adaptive_enabled()
    @static if @isdefined(ct_point6_adaptive_recovery)
        return ct_point6_adaptive_recovery
    else
        return true
    end
end

@inline function _ct_point6_sensor_threshold(::Type{T}) where {T}
    @static if @isdefined(ct_point6_smoothness_threshold)
        return T(ct_point6_smoothness_threshold)
    else
        return T(5.0e-1)
    end
end

@inline function _ct_point6_ao_high_weight(::Type{T}) where {T}
    @static if @isdefined(ct_point6_ao_high_weight)
        return T(ct_point6_ao_high_weight)
    else
        return T(0.85)
    end
end

@inline function _ct_point6_limit_iterations()
    @static if @isdefined(ct_point6_limiter_iterations)
        return Int(ct_point6_limiter_iterations)
    else
        return 16
    end
end

@inline function _ct_point6_smooth_activation(
    value::T, lower::T, upper::T,
) where {T}
    value <= lower && return zero(T)
    value >= upper && return one(T)
    upper > lower || return one(T)
    coordinate = (value-lower)/(upper-lower)
    return coordinate*coordinate*(T(3)-T(2)*coordinate)
end

@inline function ct_point6_select_direction_coefficients(
    fixed::SVector{5,T}, ao::SVector{5,T}, sensor::T, threshold::T,
) where {T}
    return sensor > threshold ? (ao,true) : (fixed,false)
end

@inline function _ct_point6_homogeneous_axes()
    @static if @isdefined(ct_point6_homogeneous_axes)
        return ct_point6_homogeneous_axes
    else
        return (false,false,false)
    end
end

@inline function _ct_point6_sensor_center(i, j, k)
    return (i, j, k)
end

@inline function _ct_point6_beta_high(v::SVector{5,T}) where {T}
    a1 = -(T(34)*v[2]-T(5)*v[1]-T(34)*v[4]+T(5)*v[5])/T(48)
    a2 = -(T(22)*v[3]-T(12)*v[2]+v[1]-T(12)*v[4]+v[5])/T(16)
    a3 = (T(2)*v[2]-v[1]-T(2)*v[4]+v[5])/T(12)
    a4 = (T(6)*v[3]-T(4)*v[2]+v[1]-T(4)*v[4]+v[5])/T(24)
    return a1*a1 + T(0.5)*a1*a3 + T(13)/T(3)*a2*a2 +
           T(21)/T(5)*a2*a4 + T(3129)/T(80)*a3*a3 +
           T(87617)/T(140)*a4*a4
end

@inline function _ct_point6_beta_low(v::SVector{5,T}) where {T}
    beta_left = T(13)/T(12)*(v[1]-T(2)*v[2]+v[3])^2 +
                T(0.25)*(v[1]-T(4)*v[2]+T(3)*v[3])^2
    beta_center = T(13)/T(12)*(v[2]-T(2)*v[3]+v[4])^2 +
                  T(0.25)*(v[2]-v[4])^2
    beta_right = T(13)/T(12)*(v[3]-T(2)*v[4]+v[5])^2 +
                 T(0.25)*(T(3)*v[3]-T(4)*v[4]+v[5])^2
    return SVector{3,T}(beta_left, beta_center, beta_right)
end

@inline function ct_point6_ao_direction_coefficients(
    stencil::NTuple{5,SVector{N,T}},
) where {N,T}
    beta_low = MVector{3,T}(zero(T), zero(T), zero(T))
    beta_high = zero(T)
    finite_stencil = true
    component_scales = MVector{N,T}(ntuple(_ -> zero(T), Val(N)))
    for component in 1:N
        for index in 1:5
            component_scales[component] = max(
                component_scales[component],abs(stencil[index][component]),
            )
        end
        finite_stencil &= isfinite(component_scales[component])
    end
    density_scale = component_scales[1]
    energy_scale = N >= 5 ? component_scales[5] : density_scale
    momentum_scale = sqrt(max(zero(T), density_scale*energy_scale))
    roundoff_scale = sqrt(eps(T))*sqrt(sqrt(eps(T)))
    for component in 1:N
        values = SVector{5,T}(ntuple(
            index -> stencil[index][component], Val(5),
        ))
        scale = component_scales[component]
        reference_scale = if component == 1
            density_scale
        elseif 2 <= component <= 4
            momentum_scale
        elseif component == 5
            energy_scale
        else
            scale
        end
        component_cutoff = roundoff_scale*reference_scale
        activation = if component_cutoff > zero(T)
            _ct_point6_smooth_activation(
                scale,component_cutoff,T(2)*component_cutoff,
            )
        else
            scale > zero(T) ? one(T) : zero(T)
        end
        if activation > zero(T)
            normalized = values/scale
            local_low = _ct_point6_beta_low(normalized)
            beta_low[1] += activation*local_low[1]
            beta_low[2] += activation*local_low[2]
            beta_low[3] += activation*local_low[3]
            beta_high += activation*_ct_point6_beta_high(normalized)
        end
    end

    fixed = _ct_point6_fixed_coefficients(T)
    left = SVector{5,T}(-T(1)/T(24), T(1)/T(12), T(23)/T(24), zero(T), zero(T))
    center = SVector{5,T}(zero(T), -T(1)/T(24), T(13)/T(12), -T(1)/T(24), zero(T))
    right = SVector{5,T}(zero(T), zero(T), T(23)/T(24), T(1)/T(12), -T(1)/T(24))
    finite_stencil || return center, one(T)

    gamma_high = _ct_point6_ao_high_weight(T)
    gamma_low = (one(T)-gamma_high)/T(3)
    tau = (
        abs(beta_high-beta_low[1]) + abs(beta_high-beta_low[2]) +
        abs(beta_high-beta_low[3])
    )/T(3)
    beta_scale = max(
        beta_high, (beta_low[1]+beta_low[2]+beta_low[3])/T(3),
    )
    epsilon_beta = T(64)*eps(T)
    sensor = tau/(beta_scale+epsilon_beta)

    alpha_high = gamma_high*(
        one(T)+(tau/(beta_high+epsilon_beta))^2
    )
    alpha_left = gamma_low*(
        one(T)+(tau/(beta_low[1]+epsilon_beta))^2
    )
    alpha_center = gamma_low*(
        one(T)+(tau/(beta_low[2]+epsilon_beta))^2
    )
    alpha_right = gamma_low*(
        one(T)+(tau/(beta_low[3]+epsilon_beta))^2
    )
    alpha_sum = alpha_high+alpha_left+alpha_center+alpha_right
    if !(isfinite(alpha_sum) && alpha_sum > zero(T))
        return center, one(T)
    end
    omega_high = alpha_high/alpha_sum
    omega_left = alpha_left/alpha_sum
    omega_center = alpha_center/alpha_sum
    omega_right = alpha_right/alpha_sum
    corrected_high = (
        fixed-gamma_low*(left+center+right)
    )/gamma_high
    coefficients = omega_high*corrected_high + omega_left*left +
                   omega_center*center + omega_right*right
    coefficient_sum = sum(coefficients)
    if !(isfinite(coefficient_sum) && abs(coefficient_sum) > eps(T))
        return center, one(T)
    end
    return coefficients/coefficient_sum, sensor
end

@inline function _ct_point6_cell_conservative(U, i, j, k)
    T = eltype(U)
    @static if @isdefined(Ncell_cons)
        has_psi = Ncell_cons >= 9
    else
        has_psi = size(U,4) >= 9
    end
    @inbounds return SVector{6,T}(
        U[i,j,k,1], U[i,j,k,2], U[i,j,k,3], U[i,j,k,4],
        U[i,j,k,5], has_psi ? U[i,j,k,9] : zero(T),
    )
end

@inline function _ct_point6_active_stencil(
    U, i, j, k, ::Val{DIRECTION},
) where {DIRECTION}
    return ntuple(Val(5)) do index
        offset = index-3
        ii = DIRECTION == 1 ? i+offset : i
        jj = DIRECTION == 2 ? j+offset : j
        kk = DIRECTION == 3 ? k+offset : k
        _ct_point6_cell_conservative(U, ii, jj, kk)
    end
end

@inline function ct_point6_active_ao_coefficients(U, i, j, k)
    identity = _ct_point6_identity_coefficients(eltype(U))
    homogeneous = _ct_point6_homogeneous_axes()
    sensor_i,sensor_j,sensor_k = _ct_point6_sensor_center(i,j,k)
    x_coefficients, x_sensor = homogeneous[1] ? (identity,zero(eltype(U))) :
        ct_point6_ao_direction_coefficients(
            _ct_point6_active_stencil(
                U,sensor_i,sensor_j,sensor_k,Val(1),
            ),
        )
    y_coefficients, y_sensor = homogeneous[2] ? (identity,zero(eltype(U))) :
        ct_point6_ao_direction_coefficients(
            _ct_point6_active_stencil(
                U,sensor_i,sensor_j,sensor_k,Val(2),
            ),
        )
    z_coefficients, z_sensor = homogeneous[3] ? (identity,zero(eltype(U))) :
        ct_point6_ao_direction_coefficients(
            _ct_point6_active_stencil(
                U,sensor_i,sensor_j,sensor_k,Val(3),
            ),
        )
    return x_coefficients, y_coefficients, z_coefficients,
           x_sensor, y_sensor, z_sensor
end

@inline function ct_conservative_average_to_point_coefficients(
    U, inverse_volume, i, j, k,
    x_coefficients::SVector{5,T}, y_coefficients::SVector{5,T},
    z_coefficients::SVector{5,T},
) where {T}
    point = MVector{6,T}(
        zero(T), zero(T), zero(T), zero(T), zero(T), zero(T),
    )
    jacobian_point = zero(T)
    homogeneous = _ct_point6_homogeneous_axes()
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
                @inbounds jacobian_average = one(T)/inverse_volume[ii,jj,kk]
                weighted_jacobian = weight*jacobian_average
                jacobian_point += weighted_jacobian
                @inbounds for component in 1:5
                    point[component] += weighted_jacobian*U[ii,jj,kk,component]
                end
                if has_psi
                    @inbounds point[6] += weighted_jacobian*U[ii,jj,kk,9]
                end
            end
        end
    end
    if !(isfinite(jacobian_point) && jacobian_point > zero(T))
        bad = T(NaN)
        return SVector{6,T}(ntuple(_ -> bad, Val(6)))
    end
    return SVector{6,T}(point/jacobian_point)
end

@inline function ct_scalar_average_to_point_coefficients(
    field, inverse_volume, i, j, k,
    x_coefficients::SVector{5,T}, y_coefficients::SVector{5,T},
    z_coefficients::SVector{5,T},
) where {T}
    point = zero(T)
    jacobian_point = zero(T)
    homogeneous = _ct_point6_homogeneous_axes()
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
                @inbounds jacobian_average = one(T)/inverse_volume[ii,jj,kk]
                weighted_jacobian = weight*jacobian_average
                jacobian_point += weighted_jacobian
                @inbounds point += weighted_jacobian*field[ii,jj,kk]
            end
        end
    end
    if !(isfinite(jacobian_point) && jacobian_point > zero(T))
        return T(NaN)
    end
    return point/jacobian_point
end

@inline function _ct_conservative_average_to_point_adaptive_details(
    U, inverse_volume, i, j, k,
)
    T = eltype(U)
    fixed = _ct_point6_fixed_coefficients(T)
    if !_ct_point6_adaptive_enabled()
        hydro = ct_conservative_average_to_point6(U,inverse_volume,i,j,k)
        return hydro, fixed, fixed, fixed, fixed, fixed, fixed, false
    end
    x_ao, y_ao, z_ao, x_sensor, y_sensor, z_sensor =
        ct_point6_active_ao_coefficients(U,i,j,k)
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
        hydro = ct_conservative_average_to_point6(U,inverse_volume,i,j,k)
        return hydro, x_ao, y_ao, z_ao, fixed, fixed, fixed, false
    end
    hydro = ct_conservative_average_to_point_coefficients(
        U,inverse_volume,i,j,k,
        x_coefficients,y_coefficients,z_coefficients,
    )
    return hydro, x_ao, y_ao, z_ao,
           x_coefficients, y_coefficients, z_coefficients, true
end

@inline function ct_conservative_average_to_point_adaptive(
    U, inverse_volume, i, j, k,
)
    hydro, x_ao, y_ao, z_ao, _, _, _, used_ao =
        _ct_conservative_average_to_point_adaptive_details(
            U,inverse_volume,i,j,k,
        )
    return hydro, x_ao, y_ao, z_ao, used_ao
end

@inline function _ct_point6_vector_is_finite(vector)
    finite = true
    for component in eachindex(vector)
        finite &= isfinite(vector[component])
    end
    return finite
end

@inline function _ct_point6_required_density(
    minimum_density::T, minimum_pressure::T,
) where {T}
    @static if isothermal_mhd
        thermal_coefficient = T(Rg)*T(isothermal_temperature)
        return max(minimum_density, minimum_pressure/thermal_coefficient)
    else
        return minimum_density
    end
end

# FOFC keeps the synchronized transport coefficient in channel 1 and a local
# Jacobi proposal in channel 2. Only channel 1 is exchanged across block/rank
# halos and consumed by face, edge, and junction operators.
const CT_FOFC_COMMITTED_CHANNEL = 1
const CT_FOFC_PROPOSAL_CHANNEL = 2

# A negative coefficient is inactive; an active value in [0,1] scales the
# low-order face fluxes and edge EMFs. This leaves zero available as the exact
# no-transport anchor required by the a posteriori convex limiter.
@inline ct_fofc_flag_is_active(value) = value >= zero(value)

@inline function ct_fofc_flag_scale(value)
    ct_fofc_flag_is_active(value) || return one(value)
    return clamp(value,zero(value),one(value))
end

@inline function _ct_point6_magnetic_energy(
    magnetic::SVector{3,T}, background::Nothing,
) where {T}
    return T(0.5)*INV_MU0_SI*dot(magnetic, magnetic)
end

@inline function _ct_point6_magnetic_energy(
    magnetic::SVector{3,T}, background::SVector{3,T},
) where {T}
    induced = magnetic - background
    return INV_MU0_SI*(dot(background, induced) + T(0.5)*dot(induced, induced))
end

@inline function _ct_point6_internal_energy(
    hydro::SVector{6,T}, magnetic::SVector{3,T},
    background::Union{Nothing,SVector{3,T}}=nothing,
) where {T}
    kinetic = T(0.5)*(hydro[2]^2 + hydro[3]^2 + hydro[4]^2)/hydro[1]
    return hydro[5] - kinetic - _ct_point6_magnetic_energy(magnetic, background)
end

@inline function ct_point6_state_is_admissible(
    hydro::SVector{6,T}, magnetic::SVector{3,T}, gamma::T,
    minimum_density::T, minimum_pressure::T,
    background::Union{Nothing,SVector{3,T}}=nothing,
) where {T}
    _ct_point6_vector_is_finite(hydro) || return false
    _ct_point6_vector_is_finite(magnetic) || return false
    background === nothing || _ct_point6_vector_is_finite(background) || return false
    rho = hydro[1]
    rho > zero(T) && rho >= _ct_point6_required_density(
        minimum_density,minimum_pressure,
    ) || return false
    @static if isothermal_mhd
        return true
    else
        gamma > one(T) || return false
        internal = _ct_point6_internal_energy(hydro, magnetic, background)
        return isfinite(internal) && internal > zero(T) &&
               internal >= minimum_pressure/(gamma-one(T))
    end
end

@inline function _ct_point6_blend(low::SVector{N,T}, high::SVector{N,T}, theta::T) where {N,T}
    iszero(theta) && return low
    theta == one(T) && return high
    return low+theta*(high-low)
end
@inline _ct_point6_blend_bg(::Nothing, ::Nothing, theta) = nothing
@inline function _ct_point6_blend_bg(low::SVector{3,T}, high::SVector{3,T}, theta::T) where {T}
    iszero(theta) && return low
    theta == one(T) && return high
    return low + theta*(high - low)
end

# Build an admissible point-conservative anchor from a previously committed
# primitive point state while retaining the current authoritative CT magnetic
# field.  This is a recovery-space operation only: it never changes the
# finite-volume carrier U or any face magnetic flux.  Reassembling the total
# energy with `magnetic` is essential in low beta; copying the old total energy
# would pair two different RK-stage magnetic fields.
@inline function ct_point6_temporal_anchor_conservative(
    primitive::SVector{9,T}, magnetic::SVector{3,T}, gamma::T,
    background::Union{Nothing,SVector{3,T}}=nothing,
) where {T}
    rho = primitive[1]
    velocity_x = primitive[2]
    velocity_y = primitive[3]
    velocity_z = primitive[4]
    pressure = primitive[5]
    momentum_x = rho*velocity_x
    momentum_y = rho*velocity_y
    momentum_z = rho*velocity_z
    kinetic = T(0.5)*rho*(
        velocity_x^2+velocity_y^2+velocity_z^2
    )
    magnetic_energy = _ct_point6_magnetic_energy(magnetic, background)
    energy = @static if isothermal_mhd
        kinetic + magnetic_energy
    else
        pressure/(gamma-one(T)) + kinetic + magnetic_energy
    end
    return SVector{6,T}(
        rho,momentum_x,momentum_y,momentum_z,energy,primitive[9],
    )
end

# Choose the highest-order finite magnetic trace that can be paired with the
# last committed point primitive.  At a thin periodic/topological boundary the
# POINT6 face stencil can be temporarily incomplete even though the compact
# six-face LSQ2 trace is finite.  In that case the temporal admissibility
# anchor must follow the compact trace; assembling it with a NaN POINT6 trace
# would discard the only valid recovery state.
@inline function ct_point6_temporal_anchor_candidate(
    primitive::SVector{9,T}, high_magnetic::SVector{3,T},
    low_magnetic::SVector{3,T}, gamma::T,
    minimum_density::T, minimum_pressure::T,
    high_background::Union{Nothing,SVector{3,T}}=nothing,
    low_background::Union{Nothing,SVector{3,T}}=nothing,
) where {T}
    use_high = _ct_point6_vector_is_finite(high_magnetic) &&
        (high_background === nothing || _ct_point6_vector_is_finite(high_background))
    magnetic = use_high ? high_magnetic : low_magnetic
    background = use_high ? high_background : low_background
    hydro = ct_point6_temporal_anchor_conservative(
        primitive,magnetic,gamma,background,
    )
    valid = ct_point6_state_is_admissible(
        hydro,magnetic,gamma,minimum_density,minimum_pressure,background,
    )
    return hydro,magnetic,valid
end

@inline function ct_point6_convex_limit(
    high_hydro::SVector{6,T}, high_magnetic::SVector{3,T},
    low_hydro::SVector{6,T}, low_magnetic::SVector{3,T}, gamma::T,
    minimum_density::T, minimum_pressure::T,
    high_background::Union{Nothing,SVector{3,T}}=nothing,
    low_background::Union{Nothing,SVector{3,T}}=nothing,
) where {T}
    ct_point6_state_is_admissible(
        low_hydro,low_magnetic,gamma,minimum_density,minimum_pressure,low_background,
    ) || return high_hydro, high_magnetic, one(T), false
    if !_ct_point6_vector_is_finite(high_hydro) ||
       !_ct_point6_vector_is_finite(high_magnetic) ||
       (high_background !== nothing && !_ct_point6_vector_is_finite(high_background))
        return low_hydro, low_magnetic, zero(T), true
    end

    required_density = _ct_point6_required_density(
        minimum_density,minimum_pressure,
    )
    theta_max = one(T)
    if high_hydro[1] < required_density
        denominator = low_hydro[1]-high_hydro[1]
        if !(isfinite(denominator) && denominator > zero(T))
            return low_hydro, low_magnetic, zero(T), true
        end
        theta_max = clamp(
            (low_hydro[1]-required_density)/denominator, zero(T), one(T),
        )
    end
    trial_hydro = _ct_point6_blend(low_hydro,high_hydro,theta_max)
    trial_magnetic = _ct_point6_blend(low_magnetic,high_magnetic,theta_max)
    trial_bg = _ct_point6_blend_bg(low_background,high_background,theta_max)
    if ct_point6_state_is_admissible(
        trial_hydro,trial_magnetic,gamma,minimum_density,minimum_pressure,trial_bg,
    )
        return trial_hydro, trial_magnetic, theta_max, true
    end

    low_theta = zero(T)
    high_theta = theta_max
    for _ in 1:_ct_point6_limit_iterations()
        middle = T(0.5)*(low_theta+high_theta)
        middle_hydro = _ct_point6_blend(low_hydro,high_hydro,middle)
        middle_magnetic = _ct_point6_blend(low_magnetic,high_magnetic,middle)
        middle_bg = _ct_point6_blend_bg(low_background,high_background,middle)
        if ct_point6_state_is_admissible(
            middle_hydro,middle_magnetic,gamma,
            minimum_density,minimum_pressure,middle_bg,
        )
            low_theta = middle
        else
            high_theta = middle
        end
    end
    limited_hydro = _ct_point6_blend(low_hydro,high_hydro,low_theta)
    limited_magnetic = _ct_point6_blend(
        low_magnetic,high_magnetic,low_theta,
    )
    return limited_hydro, limited_magnetic, low_theta, true
end

@inline function ct_point6_select_admissible_state(
    candidate_hydro::SVector{6,T}, ao_hydro::SVector{6,T},
    low_hydro::SVector{6,T}, high_magnetic::SVector{3,T},
    low_magnetic::SVector{3,T}, gamma::T,
    minimum_density::T, minimum_pressure::T, used_ao::Bool,
    high_background::Union{Nothing,SVector{3,T}}=nothing,
    low_background::Union{Nothing,SVector{3,T}}=nothing,
) where {T}
    if ct_point6_state_is_admissible(
        candidate_hydro,high_magnetic,gamma,minimum_density,minimum_pressure,high_background,
    )
        return candidate_hydro, high_magnetic, one(T),
               (used_ao ? Int32(1) : Int32(0))
    end
    if !used_ao && ct_point6_state_is_admissible(
        ao_hydro,high_magnetic,gamma,minimum_density,minimum_pressure,high_background,
    )
        return ao_hydro, high_magnetic, one(T), Int32(1)
    end
    limited_hydro, limited_magnetic, theta, limited = ct_point6_convex_limit(
        ao_hydro,high_magnetic,low_hydro,low_magnetic,gamma,
        minimum_density,minimum_pressure,high_background,low_background,
    )
    return limited_hydro, limited_magnetic, theta,
           (limited ? Int32(2) : Int32(3))
end

@inline function _ct_face_point_data6(
    face_flux, area, normal_x, normal_y, normal_z,
    i, j, k, ::Val{DIRECTION},
) where {DIRECTION}
    return _ct_face_point_data6(
        face_flux, nothing, area, normal_x, normal_y, normal_z,
        i, j, k, Val(DIRECTION),
    )
end

@inline function _ct_face_point_data6(
    face_flux, background_flux, area, normal_x, normal_y, normal_z,
    i, j, k, ::Val{DIRECTION},
) where {DIRECTION}
    T = eltype(face_flux)
    homogeneous = _ct_point6_homogeneous_axes()
    first_hom = DIRECTION == 1 ? homogeneous[2] : homogeneous[1]
    second_hom = DIRECTION == 3 ? homogeneous[2] : homogeneous[3]
    flux_point = zero(T)
    area_x_point = zero(T)
    area_y_point = zero(T)
    area_z_point = zero(T)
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
            @inbounds begin
                local_area = area[ii, jj, kk]
                flux_point += weight * _ct_total_face_flux(
                    face_flux, background_flux, ii, jj, kk,
                )
                area_x_point += weight * local_area * normal_x[ii, jj, kk]
                area_y_point += weight * local_area * normal_y[ii, jj, kk]
                area_z_point += weight * local_area * normal_z[ii, jj, kk]
            end
        end
    end
    return SVector{4,T}(
        flux_point, area_x_point, area_y_point, area_z_point,
    )
end

@inline function ct_solve_cell_b(
    area_i::SVector{3,T}, area_j::SVector{3,T}, area_k::SVector{3,T},
    flux_i::T, flux_j::T, flux_k::T,
) where {T}
    cross_jk = cross(area_j, area_k)
    determinant = dot(area_i, cross_jk)
    scale = max(norm(area_i), norm(area_j), norm(area_k))
    if !(isfinite(determinant) && isfinite(scale) && scale > zero(T) &&
         abs(determinant) > T(64)*eps(T)*scale^3)
        bad = T(NaN)
        return SVector{3,T}(bad, bad, bad)
    end
    return (
        flux_i*cross_jk + flux_j*cross(area_k, area_i) +
        flux_k*cross(area_i, area_j)
    ) / determinant
end

@inline function ct_recover_cell_b_point6(
    Bx_face, By_face, Bz_face,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    i, j, k,
)
    return ct_recover_cell_b_point6(
        Bx_face, By_face, Bz_face,
        nothing, nothing, nothing,
        Areai, nxi, nyi, nzi,
        Areaj, nxj, nyj, nzj,
        Areak, nxk, nyk, nzk,
        i, j, k,
    )
end

@inline function ct_recover_cell_b_point6(
    Bx_face, By_face, Bz_face,
    B0x_face, B0y_face, B0z_face,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    i, j, k,
)
    T = eltype(Bx_face)
    homogeneous = _ct_point6_homogeneous_axes()
    centered_i = if homogeneous[1]
        lo = _ct_face_point_data6(
            Bx_face, B0x_face, Areai, nxi, nyi, nzi, i, j, k, Val(1),
        )
        hi = _ct_face_point_data6(
            Bx_face, B0x_face, Areai, nxi, nyi, nzi, i + 1, j, k, Val(1),
        )
        T(0.5) * (lo + hi)
    else
        i_faces = ntuple(Val(6)) do face
            _ct_face_point_data6(
                Bx_face, B0x_face, Areai, nxi, nyi, nzi,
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
        lo = _ct_face_point_data6(
            By_face, B0y_face, Areaj, nxj, nyj, nzj, i, j, k, Val(2),
        )
        hi = _ct_face_point_data6(
            By_face, B0y_face, Areaj, nxj, nyj, nzj, i, j + 1, k, Val(2),
        )
        T(0.5) * (lo + hi)
    else
        j_faces = ntuple(Val(6)) do face
            _ct_face_point_data6(
                By_face, B0y_face, Areaj, nxj, nyj, nzj,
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
        lo = _ct_face_point_data6(
            Bz_face, B0z_face, Areak, nxk, nyk, nzk, i, j, k, Val(3),
        )
        hi = _ct_face_point_data6(
            Bz_face, B0z_face, Areak, nxk, nyk, nzk, i, j, k + 1, Val(3),
        )
        T(0.5) * (lo + hi)
    else
        k_faces = ntuple(Val(6)) do face
            _ct_face_point_data6(
                Bz_face, B0z_face, Areak, nxk, nyk, nzk,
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
        SVector{3,T}(centered_i[2], centered_i[3], centered_i[4]),
        SVector{3,T}(centered_j[2], centered_j[3], centered_j[4]),
        SVector{3,T}(centered_k[2], centered_k[3], centered_k[4]),
        centered_i[1], centered_j[1], centered_k[1],
    )
end

@inline function ct_conservative_average_to_point6(
    U, inverse_volume, i, j, k,
)
    T = eltype(U)
    homogeneous = _ct_point6_homogeneous_axes()
    jacobian_point = zero(T)
    density_point = zero(T)
    momentum_x_point = zero(T)
    momentum_y_point = zero(T)
    momentum_z_point = zero(T)
    energy_point = zero(T)
    psi_point = zero(T)
    @static if @isdefined(Ncell_cons)
        has_psi = Ncell_cons >= 9
    else
        # Standalone state tests may provide the legacy nine-component U.
        has_psi = size(U, 4) >= 9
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
                @inbounds jacobian_average = one(T)/inverse_volume[ii, jj, kk]
                weighted_jacobian = weight * jacobian_average
                jacobian_point += weighted_jacobian
                @inbounds begin
                    density_point += weighted_jacobian * U[ii, jj, kk, 1]
                    momentum_x_point += weighted_jacobian * U[ii, jj, kk, 2]
                    momentum_y_point += weighted_jacobian * U[ii, jj, kk, 3]
                    momentum_z_point += weighted_jacobian * U[ii, jj, kk, 4]
                    energy_point += weighted_jacobian * U[ii, jj, kk, 5]
                    if has_psi
                        psi_point += weighted_jacobian * U[ii, jj, kk, 9]
                    end
                end
            end
        end
    end
    if !(isfinite(jacobian_point) && jacobian_point > zero(T))
        bad = T(NaN)
        return SVector{6,T}(ntuple(_ -> bad, Val(6)))
    end
    inverse_jacobian = one(T)/jacobian_point
    return SVector{6,T}(
        density_point*inverse_jacobian,
        momentum_x_point*inverse_jacobian,
        momentum_y_point*inverse_jacobian,
        momentum_z_point*inverse_jacobian,
        energy_point*inverse_jacobian,
        psi_point*inverse_jacobian,
    )
end

@inline function ct_mhd_point_conservative_to_primitive(
    hydro::SVector{6,T}, magnetic::SVector{3,T}, gamma::T,
    background::Union{Nothing,SVector{3,T}}=nothing,
) where {T}
    rho = hydro[1]
    if !(isfinite(rho) && rho > zero(T))
        bad = T(NaN)
        return SVector{9,T}(ntuple(_ -> bad, Val(9)))
    end
    inverse_rho = one(T)/rho
    velocity_x = hydro[2]*inverse_rho
    velocity_y = hydro[3]*inverse_rho
    velocity_z = hydro[4]*inverse_rho
    internal = _ct_point6_internal_energy(hydro, magnetic, background)
    pressure = mhd_thermodynamic_pressure(
        rho, internal, gamma,
    )
    return SVector{9,T}(
        rho, velocity_x, velocity_y, velocity_z, pressure,
        magnetic[1], magnetic[2], magnetic[3], hydro[6],
    )
end

if !@isdefined(CT_CELL_LSQ_GEOMETRY_LOADED)
    include(joinpath(@__DIR__, "ct_cell_lsq_geometry.jl"))
end

include(joinpath(@__DIR__, "ct_stokes_update.jl"))

function ct_face_fluxes_from_edge_integrals(edge_x, edge_y, edge_z)
    ni = size(edge_y, 1)
    nj = size(edge_x, 2)
    nk = size(edge_x, 3)
    size(edge_x) == (ni - 1, nj, nk) || throw(DimensionMismatch(
        "x-edge integrals must have size (ni-1,nj,nk)",
    ))
    size(edge_y) == (ni, nj - 1, nk) || throw(DimensionMismatch(
        "y-edge integrals must have size (ni,nj-1,nk)",
    ))
    size(edge_z) == (ni, nj, nk - 1) || throw(DimensionMismatch(
        "z-edge integrals must have size (ni,nj,nk-1)",
    ))
    T = promote_type(eltype(edge_x), eltype(edge_y), eltype(edge_z))
    phi_x = Array{T,3}(undef, ni, nj - 1, nk - 1)
    phi_y = Array{T,3}(undef, ni - 1, nj, nk - 1)
    phi_z = Array{T,3}(undef, ni - 1, nj - 1, nk)
    @inbounds for k in 1:nk-1, j in 1:nj-1, i in 1:ni
        phi_x[i,j,k] = edge_y[i,j,k] + edge_z[i,j+1,k] -
                       edge_y[i,j,k+1] - edge_z[i,j,k]
    end
    @inbounds for k in 1:nk-1, j in 1:nj, i in 1:ni-1
        phi_y[i,j,k] = edge_z[i,j,k] + edge_x[i,j,k+1] -
                       edge_z[i+1,j,k] - edge_x[i,j,k]
    end
    @inbounds for k in 1:nk, j in 1:nj-1, i in 1:ni-1
        phi_z[i,j,k] = edge_x[i,j,k] + edge_y[i+1,j,k] -
                       edge_x[i,j+1,k] - edge_y[i,j,k]
    end
    return phi_x, phi_y, phi_z
end

function ct_face_flux_divergence(phi_x, phi_y, phi_z)
    nx, ny, nz = size(phi_z, 1), size(phi_x, 2), size(phi_x, 3)
    size(phi_x) == (nx + 1, ny, nz) || throw(DimensionMismatch(
        "x-face fluxes must have size (nx+1,ny,nz)",
    ))
    size(phi_y) == (nx, ny + 1, nz) || throw(DimensionMismatch(
        "y-face fluxes must have size (nx,ny+1,nz)",
    ))
    size(phi_z) == (nx, ny, nz + 1) || throw(DimensionMismatch(
        "z-face fluxes must have size (nx,ny,nz+1)",
    ))
    T = promote_type(eltype(phi_x), eltype(phi_y), eltype(phi_z))
    divergence = Array{T,3}(undef, nx, ny, nz)
    @inbounds for k in 1:nz, j in 1:ny, i in 1:nx
        divergence[i,j,k] =
            phi_x[i+1,j,k] - phi_x[i,j,k] +
            phi_y[i,j+1,k] - phi_y[i,j,k] +
            phi_z[i,j,k+1] - phi_z[i,j,k]
    end
    return divergence
end

function ct_relative_face_divergence(phi_x, phi_y, phi_z)
    divergence = ct_face_flux_divergence(phi_x, phi_y, phi_z)
    nx, ny, nz = size(divergence)
    maximum_relative = zero(eltype(divergence))
    @inbounds for k in 1:nz, j in 1:ny, i in 1:nx
        local_flux =
            abs(phi_x[i+1,j,k]) + abs(phi_x[i,j,k]) +
            abs(phi_y[i,j+1,k]) + abs(phi_y[i,j,k]) +
            abs(phi_z[i,j,k+1]) + abs(phi_z[i,j,k])
        scale = max(local_flux, one(local_flux))
        maximum_relative = max(
            maximum_relative, abs(divergence[i,j,k]) / scale,
        )
    end
    return maximum_relative
end

function _ct_negative_graph_laplacian!(output, field, periodic)
    nx, ny, nz = size(field)
    @inbounds for k in 1:nz, j in 1:ny, i in 1:nx
        center = field[i,j,k]
        value = zero(center)
        if i > 1
            value += center - field[i-1,j,k]
        elseif periodic[1]
            value += center - field[nx,j,k]
        end
        if i < nx
            value += center - field[i+1,j,k]
        elseif periodic[1]
            value += center - field[1,j,k]
        end
        if j > 1
            value += center - field[i,j-1,k]
        elseif periodic[2]
            value += center - field[i,ny,k]
        end
        if j < ny
            value += center - field[i,j+1,k]
        elseif periodic[2]
            value += center - field[i,1,k]
        end
        if k > 1
            value += center - field[i,j,k-1]
        elseif periodic[3]
            value += center - field[i,j,nz]
        end
        if k < nz
            value += center - field[i,j,k+1]
        elseif periodic[3]
            value += center - field[i,j,1]
        end
        output[i,j,k] = value
    end
    return output
end

function ct_project_face_flux_divergence!(
    phi_x, phi_y, phi_z;
    periodic=(false, false, false), tolerance=1.0e-12, max_iterations=10000,
)
    nx, ny, nz = size(phi_z, 1), size(phi_x, 2), size(phi_x, 3)
    if periodic[1]
        phi_x[1,:,:] .= (phi_x[1,:,:] .+ phi_x[end,:,:]) ./ 2
        phi_x[end,:,:] .= phi_x[1,:,:]
    end
    if periodic[2]
        phi_y[:,1,:] .= (phi_y[:,1,:] .+ phi_y[:,end,:]) ./ 2
        phi_y[:,end,:] .= phi_y[:,1,:]
    end
    if periodic[3]
        phi_z[:,:,1] .= (phi_z[:,:,1] .+ phi_z[:,:,end]) ./ 2
        phi_z[:,:,end] .= phi_z[:,:,1]
    end

    divergence = ct_face_flux_divergence(phi_x, phi_y, phi_z)
    flux_scale = max(
        maximum(abs, phi_x), maximum(abs, phi_y), maximum(abs, phi_z),
        one(eltype(divergence)),
    )
    compatibility = abs(sum(divergence)) / (length(divergence) * flux_scale)
    compatibility <= tolerance || error(
        "CT face projection cannot preserve boundary-normal flux: " *
        "relative net magnetic flux is $compatibility",
    )

    rhs = -divergence
    rhs .-= sum(rhs) / length(rhs)
    potential = zeros(eltype(rhs), nx, ny, nz)
    residual = copy(rhs)
    direction = copy(residual)
    operator_direction = similar(residual)
    residual_norm2 = sum(abs2, residual)
    solve_tolerance = tolerance / 10
    target_norm2 = max(
        solve_tolerance^2 * max(sum(abs2, rhs), one(residual_norm2)),
        eps(eltype(rhs))^2,
    )
    iterations = 0
    while residual_norm2 > target_norm2 && iterations < max_iterations
        iterations += 1
        _ct_negative_graph_laplacian!(
            operator_direction, direction, periodic,
        )
        denominator = sum(direction .* operator_direction)
        abs(denominator) > floatmin(eltype(rhs)) || break
        alpha = residual_norm2 / denominator
        potential .+= alpha .* direction
        residual .-= alpha .* operator_direction
        residual .-= sum(residual) / length(residual)
        new_norm2 = sum(abs2, residual)
        beta = new_norm2 / residual_norm2
        direction .= residual .+ beta .* direction
        direction .-= sum(direction) / length(direction)
        residual_norm2 = new_norm2
    end
    residual_norm2 <= target_norm2 || error(
        "CT face projection did not converge in $iterations iterations; " *
        "residual=$(sqrt(residual_norm2))",
    )

    @inbounds for k in 1:nz, j in 1:ny, i in 2:nx
        phi_x[i,j,k] -= potential[i,j,k] - potential[i-1,j,k]
    end
    if periodic[1]
        correction = @view(potential[1,:,:]) .- @view(potential[nx,:,:])
        phi_x[1,:,:] .-= correction
        phi_x[end,:,:] .= phi_x[1,:,:]
    end
    @inbounds for k in 1:nz, j in 2:ny, i in 1:nx
        phi_y[i,j,k] -= potential[i,j,k] - potential[i,j-1,k]
    end
    if periodic[2]
        correction = @view(potential[:,1,:]) .- @view(potential[:,ny,:])
        phi_y[:,1,:] .-= correction
        phi_y[:,end,:] .= phi_y[:,1,:]
    end
    @inbounds for k in 2:nz, j in 1:ny, i in 1:nx
        phi_z[i,j,k] -= potential[i,j,k] - potential[i,j,k-1]
    end
    if periodic[3]
        correction = @view(potential[:,:,1]) .- @view(potential[:,:,nz])
        phi_z[:,:,1] .-= correction
        phi_z[:,:,end] .= phi_z[:,:,1]
    end
    return (
        iterations=iterations,
        relative_divergence=ct_relative_face_divergence(phi_x, phi_y, phi_z),
    )
end

