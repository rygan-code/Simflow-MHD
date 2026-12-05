@inline function _rmhd_validate_velocity_reconstruction(mode::Symbol)
    (mode === :velocity || mode === :four_velocity) ||
        throw(ArgumentError("unsupported RMHD velocity reconstruction mode: $mode"))
    return mode
end

@inline function _rmhd_velocity_to_four_velocity(v::SVector{3,T}) where {T}
    v2 = v[1] * v[1] + v[2] * v[2] + v[3] * v[3]
    inv_w2 = one(T) - v2
    inv_w2 > zero(T) || return _rmhd_nan_svector(SVector{3,T})
    return v / sqrt(max(zero(T), inv_w2))
end

@inline function _rmhd_four_velocity_to_velocity(u::SVector{3,T}) where {T}
    all(isfinite, u) || return _rmhd_nan_svector(SVector{3,T})
    umax = max(abs(u[1]), abs(u[2]), abs(u[3]))
    iszero(umax) && return zero(SVector{3,T})
    if umax <= one(T)
        u2 = u[1] * u[1] + u[2] * u[2] + u[3] * u[3]
        return u / sqrt(one(T) + u2)
    end
    inv_umax = one(T) / umax
    s = u * inv_umax
    s2 = s[1] * s[1] + s[2] * s[2] + s[3] * s[3]
    return s / sqrt(inv_umax * inv_umax + s2)
end

@inline function _rmhd_primitive_to_four_velocity(state::SVector{8,T}) where {T}
    u = _rmhd_velocity_to_four_velocity(SVector{3,T}(state[2], state[3], state[4]))
    return SVector{8,T}(state[1], u[1], u[2], u[3], state[5], state[6], state[7], state[8])
end

@inline function _rmhd_four_velocity_to_primitive(state4::SVector{8,T}) where {T}
    v = _rmhd_four_velocity_to_velocity(SVector{3,T}(state4[2], state4[3], state4[4]))
    return SVector{8,T}(state4[1], v[1], v[2], v[3], state4[5], state4[6], state4[7], state4[8])
end

@inline _rmhd_reconstruct_primitive_nothrow(
    center::SVector{8,T},
    delta::SVector{8,T},
    ::Val{:velocity},
) where {T} = center + delta

@inline function _rmhd_reconstruct_primitive_u4_nothrow(
    center::SVector{8,T},
    uc::SVector{3,T},
    delta::SVector{8,T},
) where {T}
    du = SVector{3,T}(delta[2], delta[3], delta[4])
    if iszero(du)
        return SVector{8,T}(
            center[1] + delta[1],
            center[2],
            center[3],
            center[4],
            center[5] + delta[5],
            center[6] + delta[6],
            center[7] + delta[7],
            center[8] + delta[8],
        )
    end
    v = _rmhd_four_velocity_to_velocity(uc + du)
    return SVector{8,T}(
        center[1] + delta[1],
        v[1],
        v[2],
        v[3],
        center[5] + delta[5],
        center[6] + delta[6],
        center[7] + delta[7],
        center[8] + delta[8],
    )
end

@inline function _rmhd_reconstruct_primitive_nothrow(
    center::SVector{8,T},
    delta::SVector{8,T},
    ::Val{:four_velocity},
) where {T}
    du = SVector{3,T}(delta[2], delta[3], delta[4])
    if iszero(du)
        return SVector{8,T}(
            center[1] + delta[1],
            center[2],
            center[3],
            center[4],
            center[5] + delta[5],
            center[6] + delta[6],
            center[7] + delta[7],
            center[8] + delta[8],
        )
    end
    uc = _rmhd_velocity_to_four_velocity(SVector{3,T}(center[2], center[3], center[4]))
    return _rmhd_reconstruct_primitive_u4_nothrow(center, uc, delta)
end

@inline _rmhd_reconstruct_primitive_nothrow(
    center::SVector{8,T},
    delta::SVector{8,T},
) where {T} = _rmhd_reconstruct_primitive_nothrow(center, delta, Val(:velocity))

@inline function _rmhd_reconstruct_primitive(
    center::SVector{8,T},
    delta::SVector{8,T},
    velocity_reconstruction::Symbol=:velocity,
) where {T}
    _rmhd_validate_velocity_reconstruction(velocity_reconstruction)
    return velocity_reconstruction === :four_velocity ?
        _rmhd_reconstruct_primitive_nothrow(center, delta, Val(:four_velocity)) :
        _rmhd_reconstruct_primitive_nothrow(center, delta, Val(:velocity))
end

@inline function _rmhd_raw_axis_slope_nothrow(
    center::SVector{8,T},
    previous::SVector{8,T},
    following::SVector{8,T},
    ::Val{:velocity},
) where {T}
    left_jump = center - previous
    right_jump = following - center
    return SVector{8,T}(
        _mc_slope(left_jump[1], right_jump[1]),
        _mc_slope(left_jump[2], right_jump[2]),
        _mc_slope(left_jump[3], right_jump[3]),
        _mc_slope(left_jump[4], right_jump[4]),
        _mc_slope(left_jump[5], right_jump[5]),
        _mc_slope(left_jump[6], right_jump[6]),
        _mc_slope(left_jump[7], right_jump[7]),
        _mc_slope(left_jump[8], right_jump[8]),
    )
end

@inline function _rmhd_raw_axis_slope_from_u4_nothrow(
    c4::SVector{8,T},
    previous::SVector{8,T},
    following::SVector{8,T},
) where {T}
    p4 = _rmhd_primitive_to_four_velocity(previous)
    f4 = _rmhd_primitive_to_four_velocity(following)
    left_jump = c4 - p4
    right_jump = f4 - c4
    return SVector{8,T}(
        _mc_slope(left_jump[1], right_jump[1]),
        _mc_slope(left_jump[2], right_jump[2]),
        _mc_slope(left_jump[3], right_jump[3]),
        _mc_slope(left_jump[4], right_jump[4]),
        _mc_slope(left_jump[5], right_jump[5]),
        _mc_slope(left_jump[6], right_jump[6]),
        _mc_slope(left_jump[7], right_jump[7]),
        _mc_slope(left_jump[8], right_jump[8]),
    )
end

@inline function _rmhd_raw_axis_slope_nothrow(
    center::SVector{8,T},
    previous::SVector{8,T},
    following::SVector{8,T},
    ::Val{:four_velocity},
) where {T}
    c4 = _rmhd_primitive_to_four_velocity(center)
    return _rmhd_raw_axis_slope_from_u4_nothrow(c4, previous, following)
end

@inline function _admissible_muscl_slope_nothrow(
    model::GammaLawRMHD{T},
    state::SVector{8,T},
    slope::SVector{8,T},
    mode::Val{M},
) where {T,M}
    if !all(isfinite, slope)
        return _rmhd_nan_svector(SVector{8,T}), T(NaN)
    end
    theta = one(T)
    half = T(0.5)
    for _ in 1:64
        limited = theta * slope
        lower_state = _rmhd_reconstruct_primitive_nothrow(state, -half * limited, mode)
        upper_state = _rmhd_reconstruct_primitive_nothrow(state, half * limited, mode)
        if primitive_is_admissible(model, lower_state) && primitive_is_admissible(model, upper_state)
            return limited, theta
        end
        theta /= T(2)
    end
    return zero(slope), zero(T)
end

@inline _admissible_muscl_slope_nothrow(
    model::GammaLawRMHD{T},
    state::SVector{8,T},
    slope::SVector{8,T},
) where {T} = _admissible_muscl_slope_nothrow(model, state, slope, Val(:velocity))

function _admissible_muscl_slope(
    model::GammaLawRMHD{T},
    state::SVector{8,T},
    slope::SVector{8,T},
    mode::Val{M}=Val(:velocity),
) where {T,M}
    primitive_is_admissible(model, state) || throw(DomainError(state, "invalid RMHD MUSCL cell state"))
    return _admissible_muscl_slope_nothrow(model, state, slope, mode)
end

@inline function _rmhd_line_slope_raw(center::SVector{8,T}, previous::SVector{8,T}, following::SVector{8,T}) where {T}
    left_jump = center - previous
    right_jump = following - center
    return SVector{8,T}(ntuple(c -> c == 6 ? zero(T) : _mc_slope(left_jump[c], right_jump[c]), Val(8)))
end

@inline function _rmhd_line_slope_raw(
    center::SVector{8,T},
    previous::SVector{8,T},
    following::SVector{8,T},
    mode::Val{M},
) where {T,M}
    raw = _rmhd_raw_axis_slope_nothrow(center, previous, following, mode)
    return setindex(raw, zero(T), 6)
end

@inline function _rmhd_line_slope(
    model::GammaLawRMHD{T},
    center,
    previous,
    following;
    velocity_reconstruction::Symbol=:velocity,
) where {T}
    _rmhd_validate_velocity_reconstruction(velocity_reconstruction)
    return velocity_reconstruction === :four_velocity ?
        _admissible_muscl_slope(model, center, _rmhd_line_slope_raw(center, previous, following, Val(:four_velocity)), Val(:four_velocity)) :
        _admissible_muscl_slope(model, center, _rmhd_line_slope_raw(center, previous, following, Val(:velocity)), Val(:velocity))
end

@inline function _rmhd_line_slope_nothrow(
    model::GammaLawRMHD{T},
    center::SVector{8,T},
    previous::SVector{8,T},
    following::SVector{8,T},
    mode::Val{M}=Val(:velocity),
) where {T,M}
    primitive_is_admissible(model, center) || return (_rmhd_nan_svector(SVector{8,T}), T(NaN))
    return _admissible_muscl_slope_nothrow(model, center, _rmhd_line_slope_raw(center, previous, following, mode), mode)
end

function reconstruct_muscl(
    model::GammaLawRMHD{T},
    primitive::Vector{SVector{8,T}};
    boundary::Symbol=:outflow,
    velocity_reconstruction::Symbol=:velocity,
) where {T}
    length(primitive) >= 2 || throw(ArgumentError("MUSCL requires at least two cells"))
    boundary in (:periodic, :outflow) || throw(ArgumentError("unsupported RMHD MUSCL boundary"))
    _rmhd_validate_velocity_reconstruction(velocity_reconstruction)
    all(state -> state[6] == primitive[1][6], primitive) ||
        throw(ArgumentError("one-dimensional RMHD requires a spatially constant Bx"))
    lower_faces, upper_faces = similar(primitive), similar(primitive)
    theta = ones(T, length(primitive))
    half = T(0.5)
    for cell in eachindex(primitive)
        previous = cell == 1 ? (boundary == :periodic ? length(primitive) : 1) : cell - 1
        following = cell == length(primitive) ? (boundary == :periodic ? 1 : cell) : cell + 1
        limited, theta[cell] = _rmhd_line_slope(
            model, primitive[cell], primitive[previous], primitive[following];
            velocity_reconstruction,
        )
        if velocity_reconstruction === :four_velocity
            lower_faces[cell] = _rmhd_reconstruct_primitive_nothrow(primitive[cell], -half * limited, Val(:four_velocity))
            upper_faces[cell] = _rmhd_reconstruct_primitive_nothrow(primitive[cell], half * limited, Val(:four_velocity))
        else
            lower_faces[cell] = _rmhd_reconstruct_primitive_nothrow(primitive[cell], -half * limited, Val(:velocity))
            upper_faces[cell] = _rmhd_reconstruct_primitive_nothrow(primitive[cell], half * limited, Val(:velocity))
        end
    end
    return (; lower_faces, upper_faces, theta)
end
