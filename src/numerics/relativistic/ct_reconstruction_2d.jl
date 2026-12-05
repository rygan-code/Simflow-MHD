@inline function _ct_corner_admissible(
    model::GammaLawRMHD{T},
    state::SVector{8,T},
    uc::SVector{3,T},
    delta::SVector{8,T},
    ::Val{M},
) where {T,M}
    corner = M === :four_velocity ?
        _rmhd_reconstruct_primitive_u4_nothrow(state, uc, delta) :
        _rmhd_reconstruct_primitive_nothrow(state, delta, Val(M))
    return primitive_is_admissible(model, corner)
end

@inline function _ct_planar_corners_admissible(
    model::GammaLawRMHD{T},
    state::SVector{8,T},
    uc::SVector{3,T},
    slope_x::SVector{8,T},
    slope_y::SVector{8,T},
    theta::T,
    mode::Val{M}=Val(:velocity),
) where {T,M}
    half = T(0.5)
    sx_lim = theta * slope_x
    sy_lim = theta * slope_y
    _ct_corner_admissible(model, state, uc, half * (-sx_lim - sy_lim), mode) || return false
    _ct_corner_admissible(model, state, uc, half * (sy_lim - sx_lim), mode) || return false
    _ct_corner_admissible(model, state, uc, half * (-sx_lim), mode) || return false
    _ct_corner_admissible(model, state, uc, half * (-sy_lim), mode) || return false
    _ct_corner_admissible(model, state, uc, half * sy_lim, mode) || return false
    _ct_corner_admissible(model, state, uc, half * (sx_lim - sy_lim), mode) || return false
    _ct_corner_admissible(model, state, uc, half * sx_lim, mode) || return false
    _ct_corner_admissible(model, state, uc, half * (sx_lim + sy_lim), mode) || return false
    return true
end

@inline function _ct_volume_corners_admissible(
    model::GammaLawRMHD{T},
    state::SVector{8,T},
    uc::SVector{3,T},
    slope_x::SVector{8,T},
    slope_y::SVector{8,T},
    slope_z::SVector{8,T},
    theta::T,
    mode::Val{M}=Val(:velocity),
) where {T,M}
    half = T(0.5)
    sx_lim = theta * slope_x
    sy_lim = theta * slope_y
    # Check x/y faces & xy edges before bringing z into live registers
    _ct_corner_admissible(model, state, uc, half * (-sx_lim), mode) || return false
    _ct_corner_admissible(model, state, uc, half * sx_lim, mode) || return false
    _ct_corner_admissible(model, state, uc, half * (-sy_lim), mode) || return false
    _ct_corner_admissible(model, state, uc, half * sy_lim, mode) || return false
    _ct_corner_admissible(model, state, uc, half * (-sx_lim - sy_lim), mode) || return false
    _ct_corner_admissible(model, state, uc, half * (sx_lim - sy_lim), mode) || return false
    _ct_corner_admissible(model, state, uc, half * (-sx_lim + sy_lim), mode) || return false
    _ct_corner_admissible(model, state, uc, half * (sx_lim + sy_lim), mode) || return false
    sz_lim = theta * slope_z
    _ct_corner_admissible(model, state, uc, half * (-sz_lim), mode) || return false
    _ct_corner_admissible(model, state, uc, half * sz_lim, mode) || return false
    _ct_corner_admissible(model, state, uc, half * (-sx_lim - sz_lim), mode) || return false
    _ct_corner_admissible(model, state, uc, half * (sx_lim - sz_lim), mode) || return false
    _ct_corner_admissible(model, state, uc, half * (-sx_lim + sz_lim), mode) || return false
    _ct_corner_admissible(model, state, uc, half * (sx_lim + sz_lim), mode) || return false
    _ct_corner_admissible(model, state, uc, half * (-sy_lim - sz_lim), mode) || return false
    _ct_corner_admissible(model, state, uc, half * (sy_lim - sz_lim), mode) || return false
    _ct_corner_admissible(model, state, uc, half * (-sy_lim + sz_lim), mode) || return false
    _ct_corner_admissible(model, state, uc, half * (sy_lim + sz_lim), mode) || return false
    return true
end

@inline function _ct_raw_slopes_from_stencil_nothrow(
    center::SVector{8,T},
    prev_x::SVector{8,T},
    next_x::SVector{8,T},
    prev_y::SVector{8,T},
    next_y::SVector{8,T},
    mode::Val{M}=Val(:velocity),
) where {T,M}
    raw_x = _rmhd_raw_axis_slope_nothrow(center, prev_x, next_x, mode)
    raw_y = _rmhd_raw_axis_slope_nothrow(center, prev_y, next_y, mode)
    return raw_x, raw_y
end

@inline function _ct_limited_slopes_nothrow(
    model::GammaLawRMHD{T},
    state::SVector{8,T},
    slope_x::SVector{8,T},
    slope_y::SVector{8,T},
    mode::Val{M}=Val(:velocity),
) where {T,M}
    if !primitive_is_admissible(model, state) || !all(isfinite, slope_x) || !all(isfinite, slope_y)
        nan8 = _rmhd_nan_svector(SVector{8,T})
        return nan8, nan8, T(NaN)
    end
    uc = M === :four_velocity ? _rmhd_velocity_to_four_velocity(SVector{3,T}(state[2], state[3], state[4])) : zero(SVector{3,T})
    theta = one(T)
    for _ in 1:64
        if _ct_planar_corners_admissible(model, state, uc, slope_x, slope_y, theta, mode)
            return theta * slope_x, theta * slope_y, theta
        end
        theta /= T(2)
    end
    return zero(slope_x), zero(slope_y), zero(T)
end

@inline function _ct_limited_slopes_from_stencil_nothrow(
    model::GammaLawRMHD{T},
    center::SVector{8,T},
    prev_x::SVector{8,T},
    next_x::SVector{8,T},
    prev_y::SVector{8,T},
    next_y::SVector{8,T},
    mode::Val{M}=Val(:velocity),
) where {T,M}
    if !primitive_is_admissible(model, center)
        nan8 = _rmhd_nan_svector(SVector{8,T})
        return nan8, nan8, T(NaN)
    end
    raw_x, raw_y = _ct_raw_slopes_from_stencil_nothrow(center, prev_x, next_x, prev_y, next_y, mode)
    return _ct_limited_slopes_nothrow(model, center, raw_x, raw_y, mode)
end

@inline function _ct_limited_slopes_3d_nothrow(
    model::GammaLawRMHD{T},
    state::SVector{8,T},
    slope_x::SVector{8,T},
    slope_y::SVector{8,T},
    slope_z::SVector{8,T},
    mode::Val{M}=Val(:velocity),
) where {T,M}
    if !primitive_is_admissible(model, state) ||
       !all(isfinite, slope_x) || !all(isfinite, slope_y) || !all(isfinite, slope_z)
        nan8 = _rmhd_nan_svector(SVector{8,T})
        return nan8, nan8, nan8, T(NaN)
    end
    uc = M === :four_velocity ? _rmhd_velocity_to_four_velocity(SVector{3,T}(state[2], state[3], state[4])) : zero(SVector{3,T})
    theta = one(T)
    for _ in 1:64
        if _ct_volume_corners_admissible(model, state, uc, slope_x, slope_y, slope_z, theta, mode)
            return theta * slope_x, theta * slope_y, theta * slope_z, theta
        end
        theta /= T(2)
    end
    return zero(slope_x), zero(slope_y), zero(slope_z), zero(T)
end

function _ct_limited_slopes(
    model::GammaLawRMHD{T},
    state::SVector{8,T},
    slope_x::SVector{8,T},
    slope_y::SVector{8,T};
    velocity_reconstruction::Symbol=:velocity,
) where {T}
    _rmhd_validate_velocity_reconstruction(velocity_reconstruction)
    primitive_is_admissible(model, state) || throw(DomainError(state, "invalid CT reconstruction state"))
    all(isfinite, slope_x) && all(isfinite, slope_y) ||
        throw(DomainError((slope_x, slope_y), "non-finite CT reconstruction slope"))
    return velocity_reconstruction === :four_velocity ?
        _ct_limited_slopes_nothrow(model, state, slope_x, slope_y, Val(:four_velocity)) :
        _ct_limited_slopes_nothrow(model, state, slope_x, slope_y, Val(:velocity))
end

function _ct_reconstruction(
    model::GammaLawRMHD{T},
    primitive,
    x_flux,
    y_flux,
    areas,
    order;
    velocity_reconstruction::Symbol=:velocity,
) where {T}
    _rmhd_validate_velocity_reconstruction(velocity_reconstruction)
    cells_x, cells_y = size(primitive)
    slope_x, slope_y = zero.(primitive), zero.(primitive)
    magnetic_x_y, magnetic_y_x = zeros(T, cells_x, cells_y), zeros(T, cells_x, cells_y)
    if order == 2
        mode = velocity_reconstruction === :four_velocity ? Val(:four_velocity) : Val(:velocity)
        for horizontal in 1:cells_x, vertical in 1:cells_y
            previous_x, following_x = mod1(horizontal - 1, cells_x), mod1(horizontal + 1, cells_x)
            previous_y, following_y = mod1(vertical - 1, cells_y), mod1(vertical + 1, cells_y)
            center = primitive[horizontal, vertical]
            raw_x, raw_y = _ct_raw_slopes_from_stencil_nothrow(
                center,
                primitive[previous_x, vertical],
                primitive[following_x, vertical],
                primitive[horizontal, previous_y],
                primitive[horizontal, following_y],
                mode,
            )
            slope_x[horizontal, vertical], slope_y[horizontal, vertical], _ =
                _ct_limited_slopes(model, center, raw_x, raw_y; velocity_reconstruction)
            magnetic_x_y[horizontal, vertical] = _mc_slope(
                x_flux[horizontal, vertical] - x_flux[horizontal, previous_y],
                x_flux[horizontal, following_y] - x_flux[horizontal, vertical],
            ) / areas[1]
            magnetic_y_x[horizontal, vertical] = _mc_slope(
                y_flux[horizontal, vertical] - y_flux[previous_x, vertical],
                y_flux[following_x, vertical] - y_flux[horizontal, vertical],
            ) / areas[2]
        end
    end
    return (; slope_x, slope_y, magnetic_x_y, magnetic_y_x)
end
