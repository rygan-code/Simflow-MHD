if !@isdefined(AbstractCTCapture)
    include(joinpath(@__DIR__, "..", "..", "solver", "resources", "ct_capture_types.jl"))
end

using StaticArrays: SVector

if !@isdefined(STRUCTURED_FACE_QUADRATURE_LOADED)
const STRUCTURED_FACE_QUADRATURE_LOADED = true
if !@isdefined(STRUCTURED_FACE_MIDPOINT)
    const STRUCTURED_FACE_MIDPOINT = Int32(2)
end
if !@isdefined(STRUCTURED_FACE_POINT6)
    const STRUCTURED_FACE_POINT6 = Int32(6)
end
if !@isdefined(structured_face_quadrature)
    const structured_face_quadrature = STRUCTURED_FACE_MIDPOINT
end
if !@isdefined(CT_FACE_GEOMETRY_MIDPOINT)
    const CT_FACE_GEOMETRY_MIDPOINT = Int32(2)
end
if !@isdefined(CT_FACE_GEOMETRY_POINT6)
    const CT_FACE_GEOMETRY_POINT6 = Int32(6)
end
if !@isdefined(ct_face_geometry)
    const ct_face_geometry =
        structured_face_quadrature == STRUCTURED_FACE_POINT6 ?
        CT_FACE_GEOMETRY_POINT6 : CT_FACE_GEOMETRY_MIDPOINT
end
if !@isdefined(CT_FACE_BN_AVERAGE)
    const CT_FACE_BN_AVERAGE = Int32(2)
end
if !@isdefined(CT_FACE_BN_POINT6)
    const CT_FACE_BN_POINT6 = Int32(6)
end
if !@isdefined(CT_FACE_BN_ADAPTIVE)
    const CT_FACE_BN_ADAPTIVE = Int32(7)
end
if !@isdefined(ct_face_bn_recovery)
    const ct_face_bn_recovery =
        ct_face_geometry == CT_FACE_GEOMETRY_POINT6 ?
        CT_FACE_BN_ADAPTIVE : CT_FACE_BN_AVERAGE
end
if !@isdefined(STRUCTURED_FLUX_TANGENTIAL_HALO)
    const STRUCTURED_FLUX_TANGENTIAL_HALO =
        structured_face_quadrature == STRUCTURED_FACE_POINT6 ? Int32(2) :
        ((@isdefined(ct_mode) && ct_mode) ? Int32(1) : Int32(0))
end

@inline function structured_point_to_average6(v::SVector{5,T}) where {T}
    return -T(17)/T(5760)*v[1] + T(77)/T(1440)*v[2] +
           T(863)/T(960)*v[3] + T(77)/T(1440)*v[4] -
           T(17)/T(5760)*v[5]
end

const STRUCTURED_P2A_FIXED = Int32(0)
const STRUCTURED_P2A_AO = Int32(1)
const STRUCTURED_P2A_MIDPOINT = Int32(2)

# Keep this standalone quadrature module loadable in non-CT fixtures.  The
# troubled mask uses the same 0/1/2 representation as CT, but P2A should not
# require equation_config.jl merely to interpret those values.
@inline _structured_troubled_smooth() = Int32(0)
@inline _structured_troubled_recoverable() = Int32(1)
@inline _structured_troubled_strong() = Int32(2)

@inline function _structured_troubled_level(value)
    if !isfinite(value) || value >= typeof(value)(2)
        return _structured_troubled_strong()
    elseif value >= typeof(value)(1)
        return _structured_troubled_recoverable()
    end
    return _structured_troubled_smooth()
end

@inline function _structured_face_p2a_adaptive_enabled()
    @static if @isdefined(ct_face_p2a_adaptive)
        return ct_face_p2a_adaptive
    else
        return false
    end
end

@inline function _structured_face_p2a_threshold(::Type{T}) where {T}
    @static if @isdefined(ct_face_p2a_smoothness_threshold)
        return T(ct_face_p2a_smoothness_threshold)
    else
        return T(5.0e-1)
    end
end

@inline function _structured_face_p2a_high_weight(::Type{T}) where {T}
    @static if @isdefined(ct_face_p2a_ao_high_weight)
        return T(ct_face_p2a_ao_high_weight)
    else
        return T(0.85)
    end
end

@inline function _structured_face_p2a_gate_fraction(::Type{T}) where {T}
    @static if @isdefined(ct_face_p2a_ao_gate_fraction)
        return T(ct_face_p2a_ao_gate_fraction)
    else
        return T(0.8)
    end
end

@inline function _structured_p2a_beta_high(v::SVector{5,T}) where {T}
    a1 = -(T(34)*v[2]-T(5)*v[1]-T(34)*v[4]+T(5)*v[5])/T(48)
    a2 = -(T(22)*v[3]-T(12)*v[2]+v[1]-T(12)*v[4]+v[5])/T(16)
    a3 = (T(2)*v[2]-v[1]-T(2)*v[4]+v[5])/T(12)
    a4 = (T(6)*v[3]-T(4)*v[2]+v[1]-T(4)*v[4]+v[5])/T(24)
    return max(
        zero(T),
        a1*a1 + T(0.5)*a1*a3 + T(13)/T(3)*a2*a2 +
        T(21)/T(5)*a2*a4 + T(3129)/T(80)*a3*a3 +
        T(87617)/T(140)*a4*a4,
    )
end

@inline function _structured_p2a_beta_low(v::SVector{5,T}) where {T}
    left = T(13)/T(12)*(v[1]-T(2)*v[2]+v[3])^2 +
           T(0.25)*(v[1]-T(4)*v[2]+T(3)*v[3])^2
    center = T(13)/T(12)*(v[2]-T(2)*v[3]+v[4])^2 +
             T(0.25)*(v[2]-v[4])^2
    right = T(13)/T(12)*(v[3]-T(2)*v[4]+v[5])^2 +
            T(0.25)*(T(3)*v[3]-T(4)*v[4]+v[5])^2
    return SVector{3,T}(left,center,right)
end

@inline function _structured_apply_p2a_coefficients(
    coefficients::SVector{5,T}, values::SVector{5,T},
) where {T}
    return coefficients[1]*values[1] + coefficients[2]*values[2] +
           coefficients[3]*values[3] + coefficients[4]*values[4] +
           coefficients[5]*values[5]
end

@inline function structured_point_to_average_ao(
    values::SVector{5,T}, threshold::T, gamma_high::T,
) where {T}
    finite_stencil = true
    scale = zero(T)
    for index in 1:5
        finite_stencil &= isfinite(values[index])
        scale = max(scale,abs(values[index]))
    end
    if !finite_stencil
        return values[3],STRUCTURED_P2A_MIDPOINT,one(T)
    elseif iszero(scale)
        return structured_point_to_average6(values),STRUCTURED_P2A_FIXED,zero(T)
    end

    normalized = values/scale
    beta_low = _structured_p2a_beta_low(normalized)
    beta_high = _structured_p2a_beta_high(normalized)
    tau = (
        abs(beta_high-beta_low[1]) + abs(beta_high-beta_low[2]) +
        abs(beta_high-beta_low[3])
    )/T(3)
    beta_scale = max(
        beta_high,(beta_low[1]+beta_low[2]+beta_low[3])/T(3),
    )
    epsilon_beta = T(64)*eps(T)
    sensor = tau/(beta_scale+epsilon_beta)
    if !isfinite(sensor)
        return values[3],STRUCTURED_P2A_MIDPOINT,one(T)
    elseif sensor <= threshold
        return structured_point_to_average6(values),STRUCTURED_P2A_FIXED,sensor
    end

    gamma_low = (one(T)-gamma_high)/T(3)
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
        return values[3],STRUCTURED_P2A_MIDPOINT,sensor
    end

    fixed = SVector{5,T}(
        -T(17)/T(5760),T(77)/T(1440),T(863)/T(960),
        T(77)/T(1440),-T(17)/T(5760),
    )
    left = SVector{5,T}(
        T(1)/T(24),-T(1)/T(12),T(25)/T(24),zero(T),zero(T),
    )
    center = SVector{5,T}(
        zero(T),T(1)/T(24),T(11)/T(12),T(1)/T(24),zero(T),
    )
    right = SVector{5,T}(
        zero(T),zero(T),T(25)/T(24),-T(1)/T(12),T(1)/T(24),
    )
    corrected_high = (
        fixed-gamma_low*(left+center+right)
    )/gamma_high
    coefficients = (
        alpha_high*corrected_high + alpha_left*left +
        alpha_center*center + alpha_right*right
    )/alpha_sum
    coefficient_sum = sum(coefficients)
    if !(isfinite(coefficient_sum) && abs(coefficient_sum) > eps(T))
        return values[3],STRUCTURED_P2A_MIDPOINT,sensor
    end
    candidate = _structured_apply_p2a_coefficients(
        coefficients/coefficient_sum,values,
    )
    return isfinite(candidate) ?
        (candidate,STRUCTURED_P2A_AO,sensor) :
        (values[3],STRUCTURED_P2A_MIDPOINT,sensor)
end

const STRUCTURED_A2P_FIXED = Int32(0)
const STRUCTURED_A2P_AO = Int32(1)
const STRUCTURED_A2P_LIMITED = Int32(2)
const STRUCTURED_A2P_AVERAGE = Int32(3)

@inline function _structured_face_bn_threshold(::Type{T}) where {T}
    @static if @isdefined(ct_face_bn_smoothness_threshold)
        return T(ct_face_bn_smoothness_threshold)
    else
        return T(5.0e-1)
    end
end

@inline function _structured_face_bn_high_weight(::Type{T}) where {T}
    @static if @isdefined(ct_face_bn_ao_high_weight)
        return T(ct_face_bn_ao_high_weight)
    else
        return T(0.85)
    end
end

@inline function _structured_a2p_fixed_coefficients(::Type{T}) where {T}
    return SVector{5,T}(
        T(3)/T(640),-T(29)/T(480),T(1067)/T(960),
        -T(29)/T(480),T(3)/T(640),
    )
end

@inline function structured_average_to_point_ao_coefficients(
    values::SVector{5,T}, threshold::T, gamma_high::T,
) where {T}
    finite_stencil = true
    scale = zero(T)
    for index in 1:5
        finite_stencil &= isfinite(values[index])
        scale = max(scale,abs(values[index]))
    end
    center = SVector{5,T}(zero(T),zero(T),one(T),zero(T),zero(T))
    fixed = _structured_a2p_fixed_coefficients(T)
    if !finite_stencil
        return center,STRUCTURED_A2P_AVERAGE,one(T)
    elseif iszero(scale)
        return fixed,STRUCTURED_A2P_FIXED,zero(T)
    end

    normalized = values/scale
    beta_low = _structured_p2a_beta_low(normalized)
    beta_high = _structured_p2a_beta_high(normalized)
    tau = (
        abs(beta_high-beta_low[1]) + abs(beta_high-beta_low[2]) +
        abs(beta_high-beta_low[3])
    )/T(3)
    beta_scale = max(
        beta_high,(beta_low[1]+beta_low[2]+beta_low[3])/T(3),
    )
    epsilon_beta = T(64)*eps(T)
    sensor = tau/(beta_scale+epsilon_beta)
    if !isfinite(sensor)
        return center,STRUCTURED_A2P_AVERAGE,one(T)
    elseif sensor <= threshold
        return fixed,STRUCTURED_A2P_FIXED,sensor
    end

    gamma_low = (one(T)-gamma_high)/T(3)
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
        return center,STRUCTURED_A2P_AVERAGE,sensor
    end

    left = SVector{5,T}(
        -T(1)/T(24),T(1)/T(12),T(23)/T(24),zero(T),zero(T),
    )
    center_stencil = SVector{5,T}(
        zero(T),-T(1)/T(24),T(13)/T(12),-T(1)/T(24),zero(T),
    )
    right = SVector{5,T}(
        zero(T),zero(T),T(23)/T(24),T(1)/T(12),-T(1)/T(24),
    )
    corrected_high = (
        fixed-gamma_low*(left+center_stencil+right)
    )/gamma_high
    coefficients = (
        alpha_high*corrected_high + alpha_left*left +
        alpha_center*center_stencil + alpha_right*right
    )/alpha_sum
    coefficient_sum = sum(coefficients)
    if !(isfinite(coefficient_sum) && abs(coefficient_sum) > eps(T))
        return center,STRUCTURED_A2P_AVERAGE,sensor
    end
    return coefficients/coefficient_sum,STRUCTURED_A2P_AO,sensor
end

@inline function _structured_convex_bound(
    center::T, candidate::T, lower::T, upper::T,
) where {T}
    if !(isfinite(center) && isfinite(candidate) &&
         isfinite(lower) && isfinite(upper) && lower <= center <= upper)
        return center,true
    end
    tolerance = T(64)*eps(T)*max(one(T),abs(lower),abs(upper))
    if lower-tolerance <= candidate <= upper+tolerance
        return clamp(candidate,lower,upper),false
    end
    delta = candidate-center
    if iszero(delta)
        return center,false
    end
    theta = delta > zero(T) ? (upper-center)/delta : (lower-center)/delta
    theta = clamp(theta,zero(T),one(T))
    return center+theta*delta,true
end

@inline function structured_average_to_point_ao(
    values::SVector{5,T}, threshold::T, gamma_high::T,
) where {T}
    coefficients,mode,sensor = structured_average_to_point_ao_coefficients(
        values,threshold,gamma_high,
    )
    candidate = _structured_apply_p2a_coefficients(coefficients,values)
    mode == STRUCTURED_A2P_FIXED && return candidate,mode,sensor
    bounded,limited = _structured_convex_bound(
        values[3],candidate,minimum(values),maximum(values),
    )
    return bounded,
           (limited ? STRUCTURED_A2P_LIMITED : mode),sensor
end

@inline function _structured_a2p6_center_weight(::Type{T}, sample) where {T}
    return sample == 1 || sample == 5 ? T(3)/T(640) :
           (sample == 2 || sample == 4 ? -T(29)/T(480) :
            (sample == 3 ? T(1067)/T(960) : zero(T)))
end

@inline function _structured_a2p6_low_weight(
    ::Type{T}, target::Int32, sample::Int32,
) where {T}
    if target == Int32(1)
        return sample == 1 ? T(1627)/T(1920) :
               sample == 2 ? T(497)/T(960) :
               sample == 3 ? -T(683)/T(960) :
               sample == 4 ? T(41)/T(80) :
               sample == 5 ? -T(127)/T(640) : T(31)/T(960)
    end
    return sample == 1 ? -T(31)/T(960) :
           sample == 2 ? T(1999)/T(1920) :
           sample == 3 ? T(1)/T(30) :
           sample == 4 ? -T(21)/T(320) :
           sample == 5 ? T(9)/T(320) : -T(3)/T(640)
end

@inline function _structured_a2p6_sample(
    ::Type{T}, target, extent, sample,
) where {T}
    target_i = Int32(target)
    extent_i = Int32(extent)
    sample_i = Int32(sample)
    if extent_i < Int32(6)
        return target_i, sample_i == Int32(1) ? one(T) : zero(T)
    elseif target_i <= Int32(2)
        return sample_i, _structured_a2p6_low_weight(T, target_i, sample_i)
    elseif target_i >= extent_i-Int32(1)
        mirrored_target = extent_i-target_i+Int32(1)
        mirrored_sample = Int32(7)-sample_i
        return extent_i-Int32(6)+sample_i,
               _structured_a2p6_low_weight(T, mirrored_target, mirrored_sample)
    end
    if sample_i == Int32(6)
        return target_i, zero(T)
    end
    return target_i+sample_i-Int32(3),
           _structured_a2p6_center_weight(T, sample_i)
end

@inline function _structured_optional_face_value(
    field, i, j, k, ::Type{T},
) where {T}
    field === nothing && return zero(T)
    @inbounds return field[i,j,k]
end

@inline function _structured_face_homogeneous_axes()
    @static if @isdefined(ct_point6_homogeneous_axes)
        return ct_point6_homogeneous_axes
    else
        return (false, false, false)
    end
end

@inline function _structured_face_identity_coefficients(::Type{T}) where {T}
    return SVector{5,T}(zero(T), zero(T), one(T), zero(T), zero(T))
end

@inline function structured_face_point_data6(
    face_field, background_field,
    area, normal_x, normal_y, normal_z,
    i, j, k, ::Val{DIRECTION},
) where {DIRECTION}
    T = eltype(area)
    homogeneous = _structured_face_homogeneous_axes()
    first_axis = DIRECTION == 1 ? Int32(2) : Int32(1)
    second_axis = DIRECTION == 3 ? Int32(2) : Int32(3)
    first_hom = homogeneous[first_axis]
    second_hom = homogeneous[second_axis]
    first_target = first_axis == 1 ? i : j
    second_target = second_axis == 2 ? j : k
    first_extent = size(area, first_axis)
    second_extent = size(area, second_axis)
    field_point = zero(T)
    area_x_point = zero(T)
    area_y_point = zero(T)
    area_z_point = zero(T)
    for first_sample in Int32(1):Int32(6)
        if first_hom
            first_sample != Int32(3) && continue
            first_index, first_weight = first_target, one(T)
        else
            first_index, first_weight = _structured_a2p6_sample(
                T, first_target, first_extent, first_sample,
            )
        end
        for second_sample in Int32(1):Int32(6)
            if second_hom
                second_sample != Int32(3) && continue
                second_index, second_weight = second_target, one(T)
            else
                second_index, second_weight = _structured_a2p6_sample(
                    T, second_target, second_extent, second_sample,
                )
            end
            weight = first_weight*second_weight
            ii = first_axis == 1 ? first_index : i
            jj = first_axis == 2 ? first_index :
                 (second_axis == 2 ? second_index : j)
            kk = second_axis == 3 ? second_index : k
            @inbounds begin
                local_area = area[ii,jj,kk]
                field_point += weight*(
                    _structured_optional_face_value(face_field,ii,jj,kk,T) +
                    _structured_optional_face_value(background_field,ii,jj,kk,T)
                )
                area_x_point += weight*local_area*normal_x[ii,jj,kk]
                area_y_point += weight*local_area*normal_y[ii,jj,kk]
                area_z_point += weight*local_area*normal_z[ii,jj,kk]
            end
        end
    end
    return SVector{4,T}(
        field_point, area_x_point, area_y_point, area_z_point,
    )
end

@inline function _structured_total_face_value(
    face_field, background_field, i, j, k, ::Type{T},
) where {T}
    return _structured_optional_face_value(face_field,i,j,k,T) +
           _structured_optional_face_value(background_field,i,j,k,T)
end

@inline function _structured_joint_state_sensor(
    values::NTuple{5,SVector{2,T}},
) where {T}
    density_scale = zero(T)
    pressure_scale = zero(T)
    finite_stencil = true
    for index in 1:5
        density_scale = max(density_scale,abs(values[index][1]))
        pressure_scale = max(pressure_scale,abs(values[index][2]))
        finite_stencil &= all(isfinite,values[index])
    end
    finite_stencil || return one(T)
    beta_low = SVector{3,T}(zero(T),zero(T),zero(T))
    beta_high = zero(T)
    for component in 1:2
        scale = component == 1 ? density_scale : pressure_scale
        iszero(scale) && continue
        normalized = SVector{5,T}(ntuple(
            index -> values[index][component]/scale,Val(5),
        ))
        beta_low += _structured_p2a_beta_low(normalized)
        beta_high += _structured_p2a_beta_high(normalized)
    end
    tau = (
        abs(beta_high-beta_low[1]) + abs(beta_high-beta_low[2]) +
        abs(beta_high-beta_low[3])
    )/T(3)
    beta_scale = max(
        beta_high,(beta_low[1]+beta_low[2]+beta_low[3])/T(3),
    )
    sensor = tau/(beta_scale+T(64)*eps(T))
    return isfinite(sensor) ? sensor : one(T)
end

@inline function _structured_face_state_line_sensor(
    state_field, i, j, k, ::Val{DIRECTION}, axis::Int32, ::Type{T}=FT,
) where {DIRECTION,T}
    state_field === nothing && return zero(T)
    S = eltype(state_field)
    di = DIRECTION == 1 ? Int32(1) : Int32(0)
    dj = DIRECTION == 2 ? Int32(1) : Int32(0)
    dk = DIRECTION == 3 ? Int32(1) : Int32(0)
    low_i,low_j,low_k = i-di,j-dj,k-dk
    values = ntuple(Val(5)) do sample
        offset = Int32(sample-3)
        oi = axis == Int32(1) ? offset : Int32(0)
        oj = axis == Int32(2) ? offset : Int32(0)
        ok = axis == Int32(3) ? offset : Int32(0)
        li = clamp(low_i+oi,Int32(1),Int32(size(state_field,1)))
        lj = clamp(low_j+oj,Int32(1),Int32(size(state_field,2)))
        lk = clamp(low_k+ok,Int32(1),Int32(size(state_field,3)))
        hi = clamp(low_i+di+oi,Int32(1),Int32(size(state_field,1)))
        hj = clamp(low_j+dj+oj,Int32(1),Int32(size(state_field,2)))
        hk = clamp(low_k+dk+ok,Int32(1),Int32(size(state_field,3)))
        @inbounds SVector{2,S}(
            (state_field[li,lj,lk,1]+state_field[hi,hj,hk,1])/S(2),
            (state_field[li,lj,lk,5]+state_field[hi,hj,hk,5])/S(2),
        )
    end
    return T(_structured_joint_state_sensor(values))
end

@inline function _structured_face_state_support_sensor(
    state_field, i, j, k, direction, first_axis, second_axis, ::Type{T},
) where {T}
    state_field === nothing && return zero(T)
    homogeneous = _structured_face_homogeneous_axes()
    first_s = homogeneous[first_axis] ? zero(T) :
        _structured_face_state_line_sensor(
            state_field,i,j,k,direction,first_axis,T,
        )
    second_s = homogeneous[second_axis] ? zero(T) :
        _structured_face_state_line_sensor(
            state_field,i,j,k,direction,second_axis,T,
        )
    return max(first_s, second_s)
end

@inline function _structured_solve_sym3x3(
    g11::T, g12::T, g13::T, g22::T, g23::T, g33::T,
    r1::T, r2::T, r3::T,
) where {T}
    c11 = g22 * g33 - g23 * g23
    c12 = g13 * g23 - g12 * g33
    c13 = g12 * g23 - g13 * g22
    c22 = g11 * g33 - g13 * g13
    c23 = g12 * g13 - g11 * g23
    c33 = g11 * g22 - g12 * g12
    det_g = g11 * c11 + g12 * c12 + g13 * c13
    if !isfinite(det_g) || abs(det_g) <= floatmin(T)
        return zero(T), zero(T), zero(T), false
    end
    inv_det = inv(det_g)
    b1 = (c11 * r1 + c12 * r2 + c13 * r3) * inv_det
    b2 = (c12 * r1 + c22 * r2 + c23 * r3) * inv_det
    b3 = (c13 * r1 + c23 * r2 + c33 * r3) * inv_det
    if !(isfinite(b1) && isfinite(b2) && isfinite(b3))
        return zero(T), zero(T), zero(T), false
    end
    return b1, b2, b3, true
end

@inline function _structured_face_fit_const_b(
    face_field, background_field, area, normal_x, normal_y, normal_z,
    i, j, k, ::Val{DIRECTION}, first_axis::Int32, second_axis::Int32,
    first_hom::Bool, second_hom::Bool, center_area::T,
) where {DIRECTION,T}
    if !(isfinite(center_area) && center_area > zero(T))
        return zero(T), zero(T), zero(T), zero(T), one(T), false
    end
    inv_ref = inv(center_area)
    g11 = zero(T); g12 = zero(T); g13 = zero(T)
    g22 = zero(T); g23 = zero(T); g33 = zero(T)
    r1 = zero(T); r2 = zero(T); r3 = zero(T)
    flux_scale = zero(T)
    finite_all = true
    for first_sample in Int32(1):Int32(5)
        first_hom && first_sample != Int32(3) && continue
        first_offset = first_sample - Int32(3)
        for second_sample in Int32(1):Int32(5)
            second_hom && second_sample != Int32(3) && continue
            second_offset = second_sample - Int32(3)
            ii = DIRECTION == 1 ? i : i + first_offset
            jj = DIRECTION == 1 ? j + first_offset :
                 (DIRECTION == 2 ? j : j + second_offset)
            kk = DIRECTION == 3 ? k : k + second_offset
            @inbounds begin
                la = area[ii, jj, kk] * inv_ref
                sx = la * normal_x[ii, jj, kk]
                sy = la * normal_y[ii, jj, kk]
                sz = la * normal_z[ii, jj, kk]
            end
            phi = _structured_total_face_value(face_field, background_field, ii, jj, kk, T) * inv_ref
            finite_all &= isfinite(phi) & isfinite(sx) & isfinite(sy) & isfinite(sz)
            flux_scale = max(flux_scale, abs(phi))
            g11 += sx * sx; g12 += sx * sy; g13 += sx * sz
            g22 += sy * sy; g23 += sy * sz; g33 += sz * sz
            r1 += phi * sx; r2 += phi * sy; r3 += phi * sz
        end
    end
    if !finite_all
        return zero(T), zero(T), zero(T), zero(T), one(T), false
    end
    if iszero(flux_scale)
        return zero(T), zero(T), zero(T), zero(T), zero(T), true
    end
    tr_g = g11 + g22 + g33
    reg = (T(64) * eps(T)) * (T(64) * eps(T)) * tr_g + T(64) * floatmin(T)
    b1, b2, b3, ok = _structured_solve_sym3x3(
        g11 + reg, g12, g13, g22 + reg, g23, g33 + reg, r1, r2, r3,
    )
    ok || return zero(T), zero(T), zero(T), zero(T), one(T), false
    res_max = zero(T)
    for first_sample in Int32(1):Int32(5)
        first_hom && first_sample != Int32(3) && continue
        first_offset = first_sample - Int32(3)
        for second_sample in Int32(1):Int32(5)
            second_hom && second_sample != Int32(3) && continue
            second_offset = second_sample - Int32(3)
            ii = DIRECTION == 1 ? i : i + first_offset
            jj = DIRECTION == 1 ? j + first_offset :
                 (DIRECTION == 2 ? j : j + second_offset)
            kk = DIRECTION == 3 ? k : k + second_offset
            @inbounds begin
                la = area[ii, jj, kk] * inv_ref
                sx = la * normal_x[ii, jj, kk]
                sy = la * normal_y[ii, jj, kk]
                sz = la * normal_z[ii, jj, kk]
            end
            phi = _structured_total_face_value(face_field, background_field, ii, jj, kk, T) * inv_ref
            res_max = max(res_max, abs(phi - (b1 * sx + b2 * sy + b3 * sz)))
        end
    end
    return b1, b2, b3, res_max, flux_scale, true
end

@inline function _structured_face_residual_stencil_first(
    face_field, background_field, area,
    normal_x, normal_y, normal_z,
    i, j, k, first_axis::Int32, b1::T, b2::T, b3::T,
) where {T}
    return SVector{5,T}(ntuple(Val(5)) do sample
        offset = Int32(sample - 3)
        ii = first_axis == Int32(1) ? i + offset : i
        jj = first_axis == Int32(2) ? j + offset : j
        @inbounds la = area[ii, jj, k]
        @inbounds bdotS = la * (b1 * normal_x[ii, jj, k] + b2 * normal_y[ii, jj, k] + b3 * normal_z[ii, jj, k])
        _structured_total_face_value(face_field, background_field, ii, jj, k, T) - bdotS
    end)
end

@inline function _structured_face_residual_stencil_second(
    face_field, background_field, area,
    normal_x, normal_y, normal_z,
    i, j, k, second_axis::Int32, b1::T, b2::T, b3::T,
) where {T}
    return SVector{5,T}(ntuple(Val(5)) do sample
        offset = Int32(sample - 3)
        jj = second_axis == Int32(2) ? j + offset : j
        kk = second_axis == Int32(3) ? k + offset : k
        @inbounds la = area[i, jj, kk]
        @inbounds bdotS = la * (b1 * normal_x[i, jj, kk] + b2 * normal_y[i, jj, kk] + b3 * normal_z[i, jj, kk])
        _structured_total_face_value(face_field, background_field, i, jj, kk, T) - bdotS
    end)
end

@inline function structured_face_point_bn_ao(
    face_field, background_field, area,
    i, j, k, ::Val{DIRECTION}, fixed_flux_point::T, point_area::T,
    state_field=nothing,
    normal_x=nothing, normal_y=nothing, normal_z=nothing,
    point_area_vec=nothing,
) where {DIRECTION,T}
    first_axis = DIRECTION == 1 ? Int32(2) : Int32(1)
    second_axis = DIRECTION == 3 ? Int32(2) : Int32(3)
    homogeneous = _structured_face_homogeneous_axes()
    first_hom = homogeneous[first_axis]
    second_hom = homogeneous[second_axis]
    first_target = first_axis == 1 ? i : j
    second_target = second_axis == 2 ? j : k
    first_extent = size(area,first_axis)
    second_extent = size(area,second_axis)
    @inbounds center_area = area[i,j,k]
    center_flux = _structured_total_face_value(
        face_field,background_field,i,j,k,T,
    )
    center_bn = center_flux/center_area
    central_stencil =
        (first_hom || (first_extent >= Int32(6) && first_target > Int32(2) &&
            first_target < first_extent-Int32(1))) &&
        (second_hom || (second_extent >= Int32(6) && second_target > Int32(2) &&
            second_target < second_extent-Int32(1)))
    if !central_stencil
        return (center_bn,STRUCTURED_A2P_AVERAGE,one(T))
    end

    threshold = _structured_face_bn_threshold(T)
    high_weight = _structured_face_bn_high_weight(T)
    identity = _structured_face_identity_coefficients(T)
    first_coefficients,first_mode,first_sensor = if first_hom
        (identity,STRUCTURED_A2P_FIXED,zero(T))
    else
        first_values = SVector{5,T}(ntuple(Val(5)) do sample
            offset = Int32(sample-3)
            ii = first_axis == Int32(1) ? i+offset : i
            jj = first_axis == Int32(2) ? j+offset : j
            _structured_total_face_value(
                face_field,background_field,ii,jj,k,T,
            )
        end)
        structured_average_to_point_ao_coefficients(
            first_values,threshold,high_weight,
        )
    end
    second_coefficients,second_mode,second_sensor = if second_hom
        (identity,STRUCTURED_A2P_FIXED,zero(T))
    else
        second_values = SVector{5,T}(ntuple(Val(5)) do sample
            offset = Int32(sample-3)
            jj = second_axis == Int32(2) ? j+offset : j
            kk = second_axis == Int32(3) ? k+offset : k
            _structured_total_face_value(
                face_field,background_field,i,jj,kk,T,
            )
        end)
        structured_average_to_point_ao_coefficients(
            second_values,threshold,high_weight,
        )
    end
    state_sensor = _structured_face_state_support_sensor(
        state_field,i,j,k,Val(DIRECTION),first_axis,second_axis,T,
    )
    sensor = max(first_sensor,second_sensor,state_sensor)
    if state_sensor > threshold
        return center_bn,STRUCTURED_A2P_AVERAGE,sensor
    end
    if first_mode == STRUCTURED_A2P_FIXED &&
       second_mode == STRUCTURED_A2P_FIXED
        return fixed_flux_point/point_area,STRUCTURED_A2P_FIXED,sensor
    end

    # When curved face geometry alone triggers the flux-level sensor under a
    # uniform constant B field, strip out the local least-squares constant-B
    # projection B_ls * S before testing smoothness and computing AO weights.
    use_residual_ao = false
    b1 = zero(T); b2 = zero(T); b3 = zero(T)
    if normal_x !== nothing && normal_y !== nothing && normal_z !== nothing
        fb1, fb2, fb3, res_max, flux_scale, fit_ok = _structured_face_fit_const_b(
            face_field, background_field, area, normal_x, normal_y, normal_z,
            i, j, k, Val(DIRECTION), first_axis, second_axis, first_hom, second_hom, center_area,
        )
        if fit_ok
            const_tol = T === Float64 ? T(3.666852862501036e-11) :
                        T === Float32 ? T(2.4258525e-5) :
                        cbrt(eps(T)) * cbrt(eps(T))
            if iszero(flux_scale) || res_max <= const_tol * flux_scale
                return fixed_flux_point/point_area, STRUCTURED_A2P_FIXED, zero(T)
            end
            use_residual_ao = true
            b1 = fb1; b2 = fb2; b3 = fb3
            first_coefficients,first_mode,first_sensor = if first_hom
                (identity,STRUCTURED_A2P_FIXED,zero(T))
            else
                res1 = _structured_face_residual_stencil_first(
                    face_field, background_field, area, normal_x, normal_y, normal_z,
                    i, j, k, first_axis, fb1, fb2, fb3,
                )
                structured_average_to_point_ao_coefficients(res1,threshold,high_weight)
            end
            second_coefficients,second_mode,second_sensor = if second_hom
                (identity,STRUCTURED_A2P_FIXED,zero(T))
            else
                res2 = _structured_face_residual_stencil_second(
                    face_field, background_field, area, normal_x, normal_y, normal_z,
                    i, j, k, second_axis, fb1, fb2, fb3,
                )
                structured_average_to_point_ao_coefficients(res2,threshold,high_weight)
            end
            sensor = max(first_sensor, second_sensor, state_sensor)
            if first_mode == STRUCTURED_A2P_FIXED && second_mode == STRUCTURED_A2P_FIXED
                return fixed_flux_point/point_area, STRUCTURED_A2P_FIXED, sensor
            end
        end
    end

    if first_mode == STRUCTURED_A2P_AVERAGE ||
       second_mode == STRUCTURED_A2P_AVERAGE
        return center_bn,STRUCTURED_A2P_AVERAGE,sensor
    end

    flux_point = zero(T)
    lower_bn = center_bn
    upper_bn = center_bn
    finite_support = isfinite(center_bn)
    for first_sample in Int32(1):Int32(5)
        first_hom && first_sample != Int32(3) && continue
        first_offset = first_sample-Int32(3)
        for second_sample in Int32(1):Int32(5)
            second_hom && second_sample != Int32(3) && continue
            second_offset = second_sample-Int32(3)
            ii = DIRECTION == 1 ? i : i+first_offset
            jj = DIRECTION == 1 ? j+first_offset :
                 (DIRECTION == 2 ? j : j+second_offset)
            kk = DIRECTION == 3 ? k : k+second_offset
            @inbounds local_area = area[ii,jj,kk]
            local_flux = _structured_total_face_value(
                face_field,background_field,ii,jj,kk,T,
            )
            local_bn = local_flux/local_area
            finite_support &= isfinite(local_bn)
            lower_bn = min(lower_bn,local_bn)
            upper_bn = max(upper_bn,local_bn)
            sample_flux = if use_residual_ao
                @inbounds local_flux - local_area*(b1*normal_x[ii,jj,kk] + b2*normal_y[ii,jj,kk] + b3*normal_z[ii,jj,kk])
            else
                local_flux
            end
            flux_point += first_coefficients[first_sample]*
                          second_coefficients[second_sample]*sample_flux
        end
    end
    if use_residual_ao
        if point_area_vec !== nothing
            flux_point += b1*point_area_vec[1] + b2*point_area_vec[2] + b3*point_area_vec[3]
        else
            @inbounds flux_point += center_area*(b1*normal_x[i,j,k] + b2*normal_y[i,j,k] + b3*normal_z[i,j,k])
        end
    end
    if !(finite_support && isfinite(flux_point) &&
         isfinite(point_area) && point_area > zero(T))
        return center_bn,STRUCTURED_A2P_AVERAGE,sensor
    end
    candidate_bn = flux_point/point_area
    bounded_bn,limited = _structured_convex_bound(
        center_bn,candidate_bn,lower_bn,upper_bn,
    )
    return bounded_bn,
           (limited ? STRUCTURED_A2P_LIMITED : STRUCTURED_A2P_AO),sensor
end

@inline function structured_face_point_geometry6(
    area, normal_x, normal_y, normal_z, i, j, k, direction,
)
    data = structured_face_point_data6(
        nothing, nothing, area, normal_x, normal_y, normal_z,
        i, j, k, direction,
    )
    T = eltype(area)
    area_vector = SVector{3,T}(data[2],data[3],data[4])
    point_area = sqrt(sum(abs2,area_vector))
    inverse_area = inv(point_area)
    return point_area, area_vector[1]*inverse_area,
           area_vector[2]*inverse_area, area_vector[3]*inverse_area
end

@inline function structured_face_geometry(
    area, normal_x, normal_y, normal_z, i, j, k, direction,
)
    if structured_face_quadrature == STRUCTURED_FACE_POINT6
        return structured_face_point_geometry6(
            area,normal_x,normal_y,normal_z,i,j,k,direction,
        )
    else
        @inbounds return area[i,j,k],normal_x[i,j,k],normal_y[i,j,k],normal_z[i,j,k]
    end
end

@inline function structured_ct_face_geometry(
    area, normal_x, normal_y, normal_z, i, j, k, direction,
)
    if ct_face_geometry == CT_FACE_GEOMETRY_POINT6
        return structured_face_point_geometry6(
            area,normal_x,normal_y,normal_z,i,j,k,direction,
        )
    end
    @inbounds return area[i,j,k],normal_x[i,j,k],normal_y[i,j,k],normal_z[i,j,k]
end

@inline function structured_ct_face_geometry_bn(
    face_field, background_field,
    area, normal_x, normal_y, normal_z,
    i, j, k, direction, state_field=nothing,
    recovery_mode=ct_face_bn_recovery,
)
    if ct_face_geometry == CT_FACE_GEOMETRY_POINT6
        if recovery_mode != CT_FACE_BN_AVERAGE
            data = structured_face_point_data6(
                face_field,background_field,area,normal_x,normal_y,normal_z,
                i,j,k,direction,
            )
            T = eltype(area)
            area_vector = SVector{3,T}(data[2],data[3],data[4])
            point_area = sqrt(sum(abs2,area_vector))
            inverse_area = inv(point_area)
            if recovery_mode == CT_FACE_BN_ADAPTIVE
                if background_field !== nothing
                    # The adaptive A2P operator is nonlinear.  Applying it to
                    # `b+B0` and later applying fixed POINT6 to `B0` breaks the
                    # split identity Bn=bn+B0n near a sharp coil field, leaving
                    # an uncancelled pure-background Maxwell stress.  Recover
                    # the evolved and frozen fluxes separately so every
                    # downstream split-field consumer uses one exact
                    # decomposition.  The hydro sensor belongs only to the
                    # evolved perturbation; B0 is static and gets its own
                    # field-only smoothness decision.
                    perturbation_data = structured_face_point_data6(
                        face_field,nothing,
                        area,normal_x,normal_y,normal_z,
                        i,j,k,direction,
                    )
                    background_data = structured_face_point_data6(
                        background_field,nothing,
                        area,normal_x,normal_y,normal_z,
                        i,j,k,direction,
                    )
                    perturbation_bn,_,_ = structured_face_point_bn_ao(
                        face_field,nothing,area,
                        i,j,k,direction,perturbation_data[1],point_area,
                        state_field,
                        normal_x,normal_y,normal_z,area_vector,
                    )
                    background_bn,_,_ = structured_face_point_bn_ao(
                        background_field,nothing,area,
                        i,j,k,direction,background_data[1],point_area,nothing,
                        normal_x,normal_y,normal_z,area_vector,
                    )
                    return point_area,area_vector[1]*inverse_area,
                           area_vector[2]*inverse_area,
                           area_vector[3]*inverse_area,
                           perturbation_bn+background_bn
                end
                face_bn,_,_ = structured_face_point_bn_ao(
                    face_field,background_field,area,
                    i,j,k,direction,data[1],point_area,state_field,
                    normal_x,normal_y,normal_z,area_vector,
                )
                return point_area,area_vector[1]*inverse_area,
                       area_vector[2]*inverse_area,area_vector[3]*inverse_area,
                       face_bn
            end
            return point_area,area_vector[1]*inverse_area,
                   area_vector[2]*inverse_area,area_vector[3]*inverse_area,
                   data[1]*inverse_area
        end
        point_area,point_nx,point_ny,point_nz =
            structured_face_point_geometry6(
                area,normal_x,normal_y,normal_z,i,j,k,direction,
            )
        @inbounds face_bn = (
            _structured_optional_face_value(face_field,i,j,k,eltype(area)) +
            _structured_optional_face_value(background_field,i,j,k,eltype(area))
        )/area[i,j,k]
        return point_area,point_nx,point_ny,point_nz,face_bn
    else
        @inbounds begin
            local_area=area[i,j,k]
            face_bn=(face_field[i,j,k]+
                _structured_optional_face_value(background_field,i,j,k,eltype(area)))/local_area
            return local_area,normal_x[i,j,k],normal_y[i,j,k],normal_z[i,j,k],face_bn
        end
    end
end

@inline function _structured_p2a_axis_value(
    source, i, j, k, component, axis::Int32, extent::Int32,
)
    if extent <= Int32(1) || _structured_face_homogeneous_axes()[axis]
        @inbounds return source[i,j,k,component]
    end
    T = eltype(source)
    values = SVector{5,T}(ntuple(Val(5)) do sample
        offset = Int32(sample-3)
        ii = axis == Int32(1) ? i+offset : i
        jj = axis == Int32(2) ? j+offset : j
        kk = axis == Int32(3) ? k+offset : k
        @inbounds source[ii,jj,kk,component]
    end)
    return structured_point_to_average6(values)
end

@inline function _structured_p2a_stencil5_4d(source, i, j, k, component, axis::Int32)
    T = eltype(source)
    @inbounds if axis == Int32(1)
        return SVector{5,T}(
            source[i-Int32(2),j,k,component], source[i-Int32(1),j,k,component],
            source[i,j,k,component], source[i+Int32(1),j,k,component],
            source[i+Int32(2),j,k,component],
        )
    elseif axis == Int32(2)
        return SVector{5,T}(
            source[i,j-Int32(2),k,component], source[i,j-Int32(1),k,component],
            source[i,j,k,component], source[i,j+Int32(1),k,component],
            source[i,j+Int32(2),k,component],
        )
    else
        return SVector{5,T}(
            source[i,j,k-Int32(2),component], source[i,j,k-Int32(1),component],
            source[i,j,k,component], source[i,j,k+Int32(1),component],
            source[i,j,k+Int32(2),component],
        )
    end
end

@inline function _structured_p2a_stencil5_3d(source, i, j, k, axis::Int32)
    T = eltype(source)
    @inbounds if axis == Int32(1)
        return SVector{5,T}(
            source[i-Int32(2),j,k], source[i-Int32(1),j,k],
            source[i,j,k], source[i+Int32(1),j,k], source[i+Int32(2),j,k],
        )
    elseif axis == Int32(2)
        return SVector{5,T}(
            source[i,j-Int32(2),k], source[i,j-Int32(1),k],
            source[i,j,k], source[i,j+Int32(1),k], source[i,j+Int32(2),k],
        )
    else
        return SVector{5,T}(
            source[i,j,k-Int32(2)], source[i,j,k-Int32(1)],
            source[i,j,k], source[i,j,k+Int32(1)], source[i,j,k+Int32(2)],
        )
    end
end

@inline function _structured_p2a_axis_adaptive_value(
    source, i, j, k, component, axis::Int32, extent::Int32,
    allow_adaptive::Bool=true, force_adaptive::Bool=false,
)
    if extent <= Int32(1) || _structured_face_homogeneous_axes()[axis]
        @inbounds return source[i,j,k,component],STRUCTURED_P2A_FIXED
    end
    T = eltype(source)
    values = _structured_p2a_stencil5_4d(source, i, j, k, component, axis)
    if !allow_adaptive || !_structured_face_p2a_adaptive_enabled()
        return structured_point_to_average6(values),STRUCTURED_P2A_FIXED
    end
    value,mode,_ = structured_point_to_average_ao(
        values,
        force_adaptive ? zero(T) : _structured_face_p2a_threshold(T),
        _structured_face_p2a_high_weight(T),
    )
    return value,mode
end

# Scalar companion of `_structured_p2a_axis_adaptive_value`.  EM uses a
# three-dimensional face buffer for the captured electromagnetic energy, so it
# cannot be passed through the Ncons-component loop above.  Keep the sampling,
# AO threshold, and mode selection byte-for-byte equivalent to the vector
# path.
@inline function _structured_p2a_axis_adaptive_scalar(
    source, i, j, k, axis::Int32, extent::Int32,
    allow_adaptive::Bool=true, force_adaptive::Bool=false,
)
    if extent <= Int32(1) || _structured_face_homogeneous_axes()[axis]
        @inbounds return source[i,j,k],STRUCTURED_P2A_FIXED
    end
    T = eltype(source)
    values = _structured_p2a_stencil5_3d(source, i, j, k, axis)
    if !allow_adaptive || !_structured_face_p2a_adaptive_enabled()
        return structured_point_to_average6(values),STRUCTURED_P2A_FIXED
    end
    value,mode,_ = structured_point_to_average_ao(
        values,
        force_adaptive ? zero(T) : _structured_face_p2a_threshold(T),
        _structured_face_p2a_high_weight(T),
    )
    return value,mode
end

@inline function _structured_record_face_p2a_recovery!(
    meta, used_ao::Bool, used_midpoint::Bool,
)
    meta === nothing && return nothing
    @static if @isdefined(CT_POS_FACE_P2A_TO_AO_COUNT)
        used_ao && ct_record_fallback!(meta,CT_POS_FACE_P2A_TO_AO_COUNT)
        used_midpoint && ct_record_fallback!(
            meta,CT_POS_FACE_P2A_TO_MIDPOINT_COUNT,
        )
    end
    return nothing
end

# Typed capture traversal keeps the POINT6 averaging operation order
# identical for every stored snapshot and decomposition component.
@inline _structured_capture_component_count(c::AbstractCTCapture) = length(ct_capture_arrays(c))
@inline _structured_capture_component(c::AbstractCTCapture, component) = ct_capture_arrays(c)[component]
@inline _structured_capture_component_count(::NTuple{4}) = 4
@inline _structured_capture_component(field::NTuple{4}, component) = field[component]

@inline function _structured_producer_flux_component_value(field, i, j, k, n)
    @inbounds return field[i,j,k,n]
end

@inline function _structured_producer_flux_axis_adaptive(
    source, i, j, k, n, axis::Int32, extent::Int32,
    allow_adaptive::Bool=true, force_adaptive::Bool=false,
)
    if extent <= Int32(1) || _structured_face_homogeneous_axes()[axis]
        return _structured_producer_flux_component_value(source,i,j,k,n),STRUCTURED_P2A_FIXED
    end
    T = eltype(source)
    values = _structured_p2a_stencil5_4d(source, i, j, k, n, axis)
    if !allow_adaptive || !_structured_face_p2a_adaptive_enabled()
        return structured_point_to_average6(values),STRUCTURED_P2A_FIXED
    end
    value,mode,_ = structured_point_to_average_ao(
        values, force_adaptive ? zero(T) : _structured_face_p2a_threshold(T),
        _structured_face_p2a_high_weight(T),
    )
    return value,mode
end

function structured_face_p2a_first_kernel!(
    scratch, point_flux, nxp, nyp, nzp, ::Val{DIRECTION}, meta=nothing,
    sensor=nothing, shock_threshold=zero(eltype(point_flux)),
    scalar_scratch=nothing, scalar_point=nothing,
    producer_flux_scratch=nothing, producer_flux_point=nothing,
) where {DIRECTION}
    i=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    j=(blockIdx().y-Int32(1))*blockDim().y+threadIdx().y
    k=(blockIdx().z-Int32(1))*blockDim().z+threadIdx().z
    halo=Int32(2)
    if DIRECTION == 1
        (i>nxp+Int32(1) || j>nyp || k>nzp+Int32(2)*halo) && return
        fi,fj,fk=i,j+halo,k
        axis,extent=Int32(2),Int32(nyp)
        sensor_i,sensor_j,sensor_k=i,j,k-halo
    elseif DIRECTION == 2
        (i>nxp || j>nyp+Int32(1) || k>nzp+Int32(2)*halo) && return
        fi,fj,fk=i+halo,j,k
        axis,extent=Int32(1),Int32(nxp)
        sensor_i,sensor_j,sensor_k=i,j,k-halo
    else
        (i>nxp || j>nyp+Int32(2)*halo || k>nzp+Int32(1)) && return
        fi,fj,fk=i+halo,j,k
        axis,extent=Int32(1),Int32(nxp)
        sensor_i,sensor_j,sensor_k=i,j-halo,k
    end
    support_sensor = sensor === nothing ? zero(eltype(point_flux)) :
        _structured_face_p2a_first_sensor(
            sensor,sensor_i,sensor_j,sensor_k,Val(DIRECTION),
        )
    finite_support_sensor=isfinite(support_sensor)
    @static if @isdefined(ct_troubled_mask_enabled) && ct_troubled_mask_enabled
        mask_level=finite_support_sensor ?
            _structured_troubled_level(support_sensor) :
            _structured_troubled_strong()
        force_adaptive=mask_level == _structured_troubled_recoverable()
        allow_adaptive=force_adaptive
    else
        mask_level=_structured_troubled_smooth()
        force_adaptive=sensor !== nothing && finite_support_sensor &&
            support_sensor >= shock_threshold
        allow_adaptive=sensor === nothing || (finite_support_sensor &&
            support_sensor >= shock_threshold*
            _structured_face_p2a_gate_fraction(eltype(point_flux)))
    end
    used_ao=false
    used_midpoint=!finite_support_sensor ||
        mask_level == _structured_troubled_strong()
    @inbounds for component in 1:Ncons
        if !finite_support_sensor ||
           mask_level == _structured_troubled_strong()
            value=point_flux[fi,fj,fk,component]
            mode=STRUCTURED_P2A_MIDPOINT
        else
            value,mode=_structured_p2a_axis_adaptive_value(
                point_flux,fi,fj,fk,component,axis,extent,
                allow_adaptive,force_adaptive,
            )
        end
        used_ao |= mode == STRUCTURED_P2A_AO
        used_midpoint |= mode == STRUCTURED_P2A_MIDPOINT
        scratch[fi,fj,fk,component]=value
    end
    _structured_record_face_p2a_recovery!(meta,used_ao,used_midpoint)
    if scalar_scratch !== nothing && scalar_point !== nothing
        for component in 1:_structured_capture_component_count(scalar_point)
            point_component = _structured_capture_component(scalar_point, component)
            scratch_component = _structured_capture_component(scalar_scratch, component)
            if !finite_support_sensor ||
               mask_level == _structured_troubled_strong()
                scalar_value = @inbounds point_component[fi,fj,fk]
            else
                scalar_value,_ = _structured_p2a_axis_adaptive_scalar(
                    point_component,fi,fj,fk,axis,extent,
                    allow_adaptive,force_adaptive,
                )
            end
            @inbounds scratch_component[fi,fj,fk] = scalar_value
        end
    end
    if producer_flux_scratch !== nothing && producer_flux_point !== nothing
        @inbounds for part in 1:4, component in 1:Ncons
            point_component = producer_flux_point[part]
            scratch_component = producer_flux_scratch[part]
            if !finite_support_sensor || mask_level == _structured_troubled_strong()
                value = point_component[fi,fj,fk,component]
            else
                value,_ = _structured_producer_flux_axis_adaptive(
                    point_component,fi,fj,fk,component,axis,extent,
                    allow_adaptive,force_adaptive,
                )
            end
            scratch_component[fi,fj,fk,component] = value
        end
    end
    return
end

@inline function _structured_face_adjacent_max_sensor(
    sensor, i, j, k, ::Val{DIRECTION},
) where {DIRECTION}
    ng=Int32(NG)
    if DIRECTION == 1
        li,lj,lk=i+ng-Int32(1),j+ng,k+ng
        ri,rj,rk=li+Int32(1),lj,lk
    elseif DIRECTION == 2
        li,lj,lk=i+ng,j+ng-Int32(1),k+ng
        ri,rj,rk=li,lj+Int32(1),lk
    else
        li,lj,lk=i+ng,j+ng,k+ng-Int32(1)
        ri,rj,rk=li,lj,lk+Int32(1)
    end
    @inbounds left=sensor[li,lj,lk]
    @inbounds right=sensor[ri,rj,rk]
    (!isfinite(left) || !isfinite(right)) && return oftype(left,Inf)
    return max(left,right)
end

@inline function _structured_face_p2a_sensor(
    sensor, i, j, k, direction,
)
    @static if @isdefined(ct_troubled_mask_enabled) && ct_troubled_mask_enabled
        return _structured_face_categorical_support_level(
            sensor,i,j,k,direction,false,
        )
    else
        return _structured_face_support_max_sensor(
            sensor,i,j,k,direction,
        )
    end
end

@inline function _structured_face_categorical_support_level(
    sensor,i,j,k,direction,first_pass::Bool,
)
    adjacent=_structured_face_adjacent_max_sensor(sensor,i,j,k,direction)
    !isfinite(adjacent) && return adjacent
    adjacent_level=_structured_troubled_level(adjacent)
    adjacent_level == _structured_troubled_strong() && return adjacent
    support=first_pass ?
        _structured_face_first_support_max_sensor(sensor,i,j,k,direction) :
        _structured_face_support_max_sensor(sensor,i,j,k,direction)
    !isfinite(support) && return oftype(adjacent,one(adjacent))
    return _structured_troubled_level(support) >=
           _structured_troubled_recoverable() ?
        oftype(adjacent,one(adjacent)) : adjacent
end

@inline function _structured_face_first_support_max_sensor(
    sensor, i, j, k, ::Val{DIRECTION},
) where {DIRECTION}
    ng=Int32(NG)
    hom = _structured_face_homogeneous_axes()
    maximum_sensor=zero(eltype(sensor))
    if DIRECTION == 1
        li,lj,lk=i+ng-Int32(1),j+ng,k+ng
        ri,rj,rk=li+Int32(1),lj,lk
        for offset in Int32(-2):Int32(2)
            hom[2] && offset != Int32(0) && continue
            @inbounds left=sensor[li,lj+offset,lk]
            @inbounds right=sensor[ri,rj+offset,rk]
            (!isfinite(left) || !isfinite(right)) &&
                return oftype(maximum_sensor,Inf)
            maximum_sensor=max(maximum_sensor,max(left,right))
        end
    elseif DIRECTION == 2
        li,lj,lk=i+ng,j+ng-Int32(1),k+ng
        ri,rj,rk=li,lj+Int32(1),lk
        for offset in Int32(-2):Int32(2)
            hom[1] && offset != Int32(0) && continue
            @inbounds left=sensor[li+offset,lj,lk]
            @inbounds right=sensor[ri+offset,rj,rk]
            (!isfinite(left) || !isfinite(right)) &&
                return oftype(maximum_sensor,Inf)
            maximum_sensor=max(maximum_sensor,max(left,right))
        end
    else
        li,lj,lk=i+ng,j+ng,k+ng-Int32(1)
        ri,rj,rk=li,lj,lk+Int32(1)
        for offset in Int32(-2):Int32(2)
            hom[1] && offset != Int32(0) && continue
            @inbounds left=sensor[li+offset,lj,lk]
            @inbounds right=sensor[ri+offset,rj,rk]
            (!isfinite(left) || !isfinite(right)) &&
                return oftype(maximum_sensor,Inf)
            maximum_sensor=max(maximum_sensor,max(left,right))
        end
    end
    return maximum_sensor
end

@inline function _structured_face_p2a_first_sensor(
    sensor, i, j, k, direction,
)
    @static if @isdefined(ct_troubled_mask_enabled) && ct_troubled_mask_enabled
        return _structured_face_categorical_support_level(
            sensor,i,j,k,direction,true,
        )
    else
        return _structured_face_support_max_sensor(
            sensor,i,j,k,direction,
        )
    end
end

@inline function _structured_face_support_max_sensor(
    sensor, i, j, k, ::Val{DIRECTION},
) where {DIRECTION}
    ng=Int32(NG)
    hom = _structured_face_homogeneous_axes()
    maximum_sensor=zero(eltype(sensor))
    if DIRECTION == 1
        li,lj,lk=i+ng-Int32(1),j+ng,k+ng
        ri,rj,rk=li+Int32(1),lj,lk
        for first_offset in Int32(-2):Int32(2)
            hom[2] && first_offset != Int32(0) && continue
            for second_offset in Int32(-2):Int32(2)
                hom[3] && second_offset != Int32(0) && continue
                @inbounds begin
                    left=sensor[li,lj+first_offset,lk+second_offset]
                    right=sensor[ri,rj+first_offset,rk+second_offset]
                end
                (!isfinite(left) || !isfinite(right)) &&
                    return oftype(maximum_sensor,Inf)
                maximum_sensor=max(maximum_sensor,max(left,right))
            end
        end
    elseif DIRECTION == 2
        li,lj,lk=i+ng,j+ng-Int32(1),k+ng
        ri,rj,rk=li,lj+Int32(1),lk
        for first_offset in Int32(-2):Int32(2)
            hom[1] && first_offset != Int32(0) && continue
            for second_offset in Int32(-2):Int32(2)
                hom[3] && second_offset != Int32(0) && continue
                @inbounds begin
                    left=sensor[li+first_offset,lj,lk+second_offset]
                    right=sensor[ri+first_offset,rj,rk+second_offset]
                end
                (!isfinite(left) || !isfinite(right)) &&
                    return oftype(maximum_sensor,Inf)
                maximum_sensor=max(maximum_sensor,max(left,right))
            end
        end
    else
        li,lj,lk=i+ng,j+ng,k+ng-Int32(1)
        ri,rj,rk=li,lj,lk+Int32(1)
        for first_offset in Int32(-2):Int32(2)
            hom[1] && first_offset != Int32(0) && continue
            for second_offset in Int32(-2):Int32(2)
                hom[2] && second_offset != Int32(0) && continue
                @inbounds begin
                    left=sensor[li+first_offset,lj+second_offset,lk]
                    right=sensor[ri+first_offset,rj+second_offset,rk]
                end
                (!isfinite(left) || !isfinite(right)) &&
                    return oftype(maximum_sensor,Inf)
                maximum_sensor=max(maximum_sensor,max(left,right))
            end
        end
    end
    return maximum_sensor
end

function structured_face_p2a_second_kernel!(
    face_average, first_average, point_flux, sensor,
    nxp, nyp, nzp, shock_threshold,
    ::Val{DIRECTION}, meta=nothing,
    scalar_face_average=nothing, scalar_first_average=nothing,
    scalar_point=nothing,
    producer_flux_face_average=nothing, producer_flux_first_average=nothing, producer_flux_point=nothing,
) where {DIRECTION}
    i=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    j=(blockIdx().y-Int32(1))*blockDim().y+threadIdx().y
    k=(blockIdx().z-Int32(1))*blockDim().z+threadIdx().z
    if i>nxp+(DIRECTION==1 ? Int32(1) : Int32(0)) ||
       j>nyp+(DIRECTION==2 ? Int32(1) : Int32(0)) ||
       k>nzp+(DIRECTION==3 ? Int32(1) : Int32(0))
        return
    end
    halo=Int32(2)
    fi=i+(DIRECTION==1 ? Int32(0) : halo)
    fj=j+(DIRECTION==2 ? Int32(0) : halo)
    fk=k+(DIRECTION==3 ? Int32(0) : halo)
    second_axis=DIRECTION==3 ? Int32(2) : Int32(3)
    second_extent=DIRECTION==3 ? Int32(nyp) : Int32(nzp)
    support_sensor=sensor === nothing ? zero(eltype(point_flux)) :
        _structured_face_p2a_sensor(
            sensor,i,j,k,Val(DIRECTION),
        )
    finite_support_sensor=isfinite(support_sensor)
    @static if @isdefined(ct_troubled_mask_enabled) && ct_troubled_mask_enabled
        mask_level=finite_support_sensor ?
            _structured_troubled_level(support_sensor) :
            _structured_troubled_strong()
        force_adaptive=mask_level == _structured_troubled_recoverable()
        allow_adaptive=force_adaptive
    else
        mask_level=_structured_troubled_smooth()
        force_adaptive=sensor !== nothing && finite_support_sensor &&
            support_sensor >= shock_threshold
        allow_adaptive=sensor === nothing || (finite_support_sensor &&
            support_sensor >=
            shock_threshold*_structured_face_p2a_gate_fraction(eltype(point_flux)))
    end
    used_ao=false
    used_midpoint=!finite_support_sensor ||
        mask_level == _structured_troubled_strong()
    @inbounds for component in 1:Ncons
        if !finite_support_sensor ||
           mask_level == _structured_troubled_strong()
            value=point_flux[fi,fj,fk,component]
            mode=STRUCTURED_P2A_MIDPOINT
        else
            value,mode=_structured_p2a_axis_adaptive_value(
                first_average,fi,fj,fk,component,second_axis,second_extent,
                allow_adaptive,force_adaptive,
            )
            if mode == STRUCTURED_P2A_MIDPOINT
                value=point_flux[fi,fj,fk,component]
            end
        end
        used_ao |= mode == STRUCTURED_P2A_AO
        used_midpoint |= mode == STRUCTURED_P2A_MIDPOINT
        face_average[fi,fj,fk,component]=value
    end
    _structured_record_face_p2a_recovery!(meta,used_ao,used_midpoint)
    if scalar_face_average !== nothing && scalar_first_average !== nothing &&
       scalar_point !== nothing
        for component in 1:_structured_capture_component_count(scalar_point)
            point_component = _structured_capture_component(scalar_point, component)
            first_component = _structured_capture_component(scalar_first_average, component)
            average_component = _structured_capture_component(scalar_face_average, component)
            if !finite_support_sensor ||
               mask_level == _structured_troubled_strong()
                scalar_value = @inbounds point_component[fi,fj,fk]
            else
                scalar_value,scalar_mode = _structured_p2a_axis_adaptive_scalar(
                    first_component,fi,fj,fk,second_axis,second_extent,
                    allow_adaptive,force_adaptive,
                )
                if scalar_mode == STRUCTURED_P2A_MIDPOINT
                    scalar_value = @inbounds point_component[fi,fj,fk]
                end
            end
            @inbounds average_component[fi,fj,fk] = scalar_value
        end
    end
    if producer_flux_face_average !== nothing && producer_flux_first_average !== nothing && producer_flux_point !== nothing
        @inbounds for part in 1:4, component in 1:Ncons
            point_component = producer_flux_point[part]
            first_component = producer_flux_first_average[part]
            average_component = producer_flux_face_average[part]
            if part == 1
                # The producer total and the live flux enter this kernel
                # bitwise equal.  Repeating the two POINT6 contractions in a
                # separate capture loop can nevertheless round differently on
                # GPU (and made every production face fail the final-write
                # provenance check).  The capture contract is observational:
                # its authoritative total is the value actually written.
                value = face_average[fi,fj,fk,component]
            elseif !finite_support_sensor || mask_level == _structured_troubled_strong()
                value = point_component[fi,fj,fk,component]
            else
                value,mode = _structured_producer_flux_axis_adaptive(
                    first_component,fi,fj,fk,component,second_axis,second_extent,
                    allow_adaptive,force_adaptive,
                )
                if mode == STRUCTURED_P2A_MIDPOINT
                    value = point_component[fi,fj,fk,component]
                end
            end
            average_component[fi,fj,fk,component] = value
        end
    end
    return
end

@static if (@isdefined(USE_CUDA) && USE_CUDA) || (@isdefined(USE_ROCM) && USE_ROCM)
@inline function _structured_p2a_fused_2d_load!(
    tile_in, point_flux, idx::Int32, fixed_n::Int32,
    gi_base::Int32, gt_base::Int32, nxp::Int32, nyp::Int32, nzp::Int32,
    component::Int, ::Val{DIRECTION},
) where {DIRECTION}
    T = eltype(point_flux)
    li = (idx - Int32(1)) % Int32(20) + Int32(1)
    lt = (idx - Int32(1)) ÷ Int32(20) + Int32(1)
    fi = gi_base + li - Int32(1)
    ft = gt_base + lt - Int32(1)
    @inbounds if DIRECTION == 2
        val = (fi <= nxp + Int32(4) && fixed_n <= nyp + Int32(1) && ft <= nzp + Int32(4)) ?
            point_flux[fi, fixed_n, ft, component] : zero(T)
        tile_in[li, lt] = val
    else
        val = (fi <= nxp + Int32(4) && ft <= nyp + Int32(4) && fixed_n <= nzp + Int32(1)) ?
            point_flux[fi, ft, fixed_n, component] : zero(T)
        tile_in[li, lt] = val
    end
    return nothing
end

@inline function _structured_p2a_fused_2d_pass1!(
    tile_mid, tile_in, idx::Int32, do_i::Bool,
)
    li = ((idx - Int32(1)) & Int32(15)) + Int32(1)
    lt = ((idx - Int32(1)) >> Int32(4)) + Int32(1)
    T = eltype(tile_in)
    @inbounds tile_mid[li, lt] = do_i ?
        structured_point_to_average6(SVector{5,T}(
            tile_in[li, lt], tile_in[li + Int32(1), lt], tile_in[li + Int32(2), lt],
            tile_in[li + Int32(3), lt], tile_in[li + Int32(4), lt],
        )) :
        tile_in[li + Int32(2), lt]
    return nothing
end

function structured_face_p2a_fused_kernel!(
    face_average, point_flux::AbstractArray{T}, nxp::Int32, nyp::Int32, nzp::Int32, ::Val{DIRECTION},
) where {T, DIRECTION}
    hom = _structured_face_homogeneous_axes()
    if DIRECTION == 1
        tile_in = @gpu_static_shmem(T, (16, 8, 8))
        tile_mid = @gpu_static_shmem(T, (16, 4, 8))
        do_j = !(nyp <= Int32(1) || hom[2])
        do_k = !(nzp <= Int32(1) || hom[3])
        tx = threadIdx().x; ty = threadIdx().y; tz = threadIdx().z
        gi = (blockIdx().x - Int32(1)) * Int32(16) + tx
        gj_base = (blockIdx().y - Int32(1)) * Int32(4) + Int32(1)
        gk_base = (blockIdx().z - Int32(1)) * Int32(4) + Int32(1)
        gj_out = (blockIdx().y - Int32(1)) * Int32(4) + ty
        gk_out = (blockIdx().z - Int32(1)) * Int32(4) + tz
        gi_valid = gi <= nxp + Int32(1)
        @inbounds for component in 1:Ncons
            for dj in (Int32(0), Int32(4)), dk in (Int32(0), Int32(4))
                lj = ty + dj
                lk = tz + dk
                fj = gj_base + lj - Int32(1)
                fk = gk_base + lk - Int32(1)
                tile_in[tx, lj, lk] = (gi_valid && fj <= nyp + Int32(4) && fk <= nzp + Int32(4)) ?
                    point_flux[gi, fj, fk, component] : zero(T)
            end
            gpu_sync_threads()
            for dk in (Int32(0), Int32(4))
                lk = tz + dk
                tile_mid[tx, ty, lk] = do_j ?
                    structured_point_to_average6(SVector{5,T}(
                        tile_in[tx, ty, lk], tile_in[tx, ty + Int32(1), lk], tile_in[tx, ty + Int32(2), lk],
                        tile_in[tx, ty + Int32(3), lk], tile_in[tx, ty + Int32(4), lk],
                    )) :
                    tile_in[tx, ty + Int32(2), lk]
            end
            gpu_sync_threads()
            if gi_valid && gj_out <= nyp && gk_out <= nzp
                val = do_k ?
                    structured_point_to_average6(SVector{5,T}(
                        tile_mid[tx, ty, tz], tile_mid[tx, ty, tz + Int32(1)], tile_mid[tx, ty, tz + Int32(2)],
                        tile_mid[tx, ty, tz + Int32(3)], tile_mid[tx, ty, tz + Int32(4)],
                    )) :
                    tile_mid[tx, ty, tz + Int32(2)]
                face_average[gi, gj_out + Int32(2), gk_out + Int32(2), component] = val
            end
            gpu_sync_threads()
        end
    else
        tile_in = @gpu_static_shmem(T, (20, 20))
        tile_mid = @gpu_static_shmem(T, (16, 20))
        do_i = !(nxp <= Int32(1) || hom[1])
        do_t = DIRECTION == 2 ? !(nzp <= Int32(1) || hom[3]) : !(nyp <= Int32(1) || hom[2])
        tx = threadIdx().x
        tt = DIRECTION == 2 ? threadIdx().z : threadIdx().y
        tid = (tt - Int32(1)) * Int32(16) + tx
        fixed_n = DIRECTION == 2 ? blockIdx().y : blockIdx().z
        gi_base = (blockIdx().x - Int32(1)) * Int32(16) + Int32(1)
        gt_base = ((DIRECTION == 2 ? blockIdx().z : blockIdx().y) - Int32(1)) * Int32(16) + Int32(1)
        gi_out = gi_base + tx - Int32(1)
        gt_out = gt_base + tt - Int32(1)
        nt_max = DIRECTION == 2 ? nzp : nyp
        n_fixed_max = DIRECTION == 2 ? nyp + Int32(1) : nzp + Int32(1)
        out_valid = gi_out <= nxp && gt_out <= nt_max && fixed_n <= n_fixed_max
        @inbounds for component in 1:Ncons
            _structured_p2a_fused_2d_load!(
                tile_in, point_flux, tid, fixed_n, gi_base, gt_base,
                nxp, nyp, nzp, component, Val(DIRECTION),
            )
            if tid <= Int32(144)
                _structured_p2a_fused_2d_load!(
                    tile_in, point_flux, tid + Int32(256), fixed_n, gi_base, gt_base,
                    nxp, nyp, nzp, component, Val(DIRECTION),
                )
            end
            gpu_sync_threads()
            _structured_p2a_fused_2d_pass1!(tile_mid, tile_in, tid, do_i)
            if tid <= Int32(64)
                _structured_p2a_fused_2d_pass1!(tile_mid, tile_in, tid + Int32(256), do_i)
            end
            gpu_sync_threads()
            if out_valid
                val = do_t ?
                    structured_point_to_average6(SVector{5,T}(
                        tile_mid[tx, tt], tile_mid[tx, tt + Int32(1)], tile_mid[tx, tt + Int32(2)],
                        tile_mid[tx, tt + Int32(3)], tile_mid[tx, tt + Int32(4)],
                    )) :
                    tile_mid[tx, tt + Int32(2)]
                if DIRECTION == 2
                    face_average[gi_out + Int32(2), fixed_n, gt_out + Int32(2), component] = val
                else
                    face_average[gi_out + Int32(2), gt_out + Int32(2), fixed_n, component] = val
                end
            end
            gpu_sync_threads()
        end
    end
    return
end

function _structured_copy_face_avg_kernel!(
    dst, src, nxp::Int32, nyp::Int32, nzp::Int32, ::Val{DIRECTION},
) where {DIRECTION}
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    nx_f = DIRECTION == 1 ? nxp + Int32(1) : nxp
    ny_f = DIRECTION == 2 ? nyp + Int32(1) : nyp
    nz_f = DIRECTION == 3 ? nzp + Int32(1) : nzp
    (i > nx_f || j > ny_f || k > nz_f) && return
    fi = DIRECTION == 1 ? i : i + Int32(2)
    fj = DIRECTION == 2 ? j : j + Int32(2)
    fk = DIRECTION == 3 ? k : k + Int32(2)
    @inbounds for component in 1:Ncons
        dst[fi, fj, fk, component] = src[fi, fj, fk, component]
    end
    return
end
end

end
