function _uct_edge_electric(
    model::GammaLawRMHD{T},
    primitive,
    reconstruction,
    faces_x,
    faces_y,
    spacing,
    horizontal,
    vertical;
    riemann::Symbol=:hll,
    velocity_reconstruction::Symbol=:velocity,
) where {T}
    _rmhd_validate_velocity_reconstruction(velocity_reconstruction)
    (riemann === :hll || riemann === :hlld) || throw(ArgumentError("unsupported RMHD UCT Riemann solver: $riemann"))
    cells_x, cells_y = size(primitive)
    previous_x, previous_y = mod1(horizontal - 1, cells_x), mod1(vertical - 1, cells_y)
    x_bottom, x_top = faces_x[horizontal, previous_y], faces_x[horizontal, vertical]
    y_left, y_right = faces_y[previous_x, vertical], faces_y[horizontal, vertical]
    half = T(0.5)
    bottom_x = x_bottom.normal_field + half * reconstruction.magnetic_x_y[horizontal, previous_y]
    top_x = x_top.normal_field - half * reconstruction.magnetic_x_y[horizontal, vertical]
    left_y = y_left.normal_field + half * reconstruction.magnetic_y_x[previous_x, vertical]
    right_y = y_right.normal_field - half * reconstruction.magnetic_y_x[horizontal, vertical]
    recon_mode = velocity_reconstruction === :four_velocity ? Val(:four_velocity) : Val(:velocity)
    @inline function corner_state(ii, jj, side_x, side_y)
        delta = half * (T(side_x) * reconstruction.slope_x[ii, jj] + T(side_y) * reconstruction.slope_y[ii, jj])
        return _rmhd_reconstruct_primitive_nothrow(primitive[ii, jj], delta, recon_mode)
    end
    corners = (
        setindex(setindex(corner_state(previous_x, previous_y, 1, 1), bottom_x, 6), left_y, 7),
        setindex(setindex(corner_state(horizontal, previous_y, -1, 1), bottom_x, 6), right_y, 7),
        setindex(setindex(corner_state(previous_x, vertical, 1, -1), top_x, 6), left_y, 7),
        setindex(setindex(corner_state(horizontal, vertical, -1, -1), top_x, 6), right_y, 7),
    )
    value, speed_x, speed_y = riemann === :hlld ?
        _uct_hlld_electric(model, corners, x_bottom, x_top, y_left, y_right, right_y - left_y, top_x - bottom_x, Val(1), Val(2)) :
        _uct_hll_electric(model, corners, x_bottom, x_top, y_left, y_right, right_y - left_y, top_x - bottom_x, Val(1), Val(2))
    return (; value, rate=speed_x / spacing[1] + speed_y / spacing[2])
end

@inline function _uct_hll_combine(
    positive_x::T,
    negative_x::T,
    positive_y::T,
    negative_y::T,
    electric,
    jump_y::T,
    jump_x::T,
) where {T}
    sum_x, sum_y = positive_x + negative_x, positive_y + negative_y
    half = T(0.5)
    wx_p = sum_x > zero(T) ? positive_x / sum_x : half
    wx_m = sum_x > zero(T) ? negative_x / sum_x : half
    wy_p = sum_y > zero(T) ? positive_y / sum_y : half
    wy_m = sum_y > zero(T) ? negative_y / sum_y : half
    centered = wx_p * wy_p * electric[1] + wx_m * wy_p * electric[2] +
               wx_p * wy_m * electric[3] + wx_m * wy_m * electric[4]
    diff_x = sum_x > zero(T) ? (positive_x * negative_x / sum_x) * jump_y : zero(T)
    diff_y = sum_y > zero(T) ? (positive_y * negative_y / sum_y) * jump_x : zero(T)
    value = centered + diff_x - diff_y
    return value, max(positive_x, negative_x), max(positive_y, negative_y)
end

@inline function _uct_hlld_combine(
    positive_x::T,
    negative_x::T,
    positive_y::T,
    negative_y::T,
    electric,
    exB::T,
    exT::T,
    eyL::T,
    eyR::T,
) where {T}
    sum_x, sum_y = positive_x + negative_x, positive_y + negative_y
    half = T(0.5)
    wx_p = sum_x > zero(T) ? positive_x / sum_x : half
    wx_m = sum_x > zero(T) ? negative_x / sum_x : half
    wy_p = sum_y > zero(T) ? positive_y / sum_y : half
    wy_m = sum_y > zero(T) ? negative_y / sum_y : half
    e_avg = wx_p * wy_p * electric[1] + wx_m * wy_p * electric[2] +
            wx_p * wy_m * electric[3] + wx_m * wy_m * electric[4]
    value = (wy_p * exB + wy_m * exT) + (wx_p * eyL + wx_m * eyR) - e_avg
    return value, max(positive_x, negative_x), max(positive_y, negative_y)
end

@inline function _uct_wave_speeds(
    model::GammaLawRMHD{T},
    corners,
    x_bottom,
    x_top,
    y_left,
    y_right,
    ::Val{X},
    ::Val{Y},
) where {T,X,Y}
    positive_x = max(x_bottom.upper_speed, x_top.upper_speed)
    negative_x = -min(x_bottom.lower_speed, x_top.lower_speed)
    positive_y = max(y_left.upper_speed, y_right.upper_speed)
    negative_y = -min(y_left.lower_speed, y_right.lower_speed)
    normal_x = SVector{3,T}(ntuple(d -> T(d == X), Val(3)))
    normal_y = SVector{3,T}(ntuple(d -> T(d == Y), Val(3)))
    c1, c2, c3, c4 = corners
    l1x, u1x = signal_speed_bounds(model, c1, normal_x)
    l1y, u1y = signal_speed_bounds(model, c1, normal_y)
    l2x, u2x = signal_speed_bounds(model, c2, normal_x)
    l2y, u2y = signal_speed_bounds(model, c2, normal_y)
    l3x, u3x = signal_speed_bounds(model, c3, normal_x)
    l3y, u3y = signal_speed_bounds(model, c3, normal_y)
    l4x, u4x = signal_speed_bounds(model, c4, normal_x)
    l4y, u4y = signal_speed_bounds(model, c4, normal_y)
    positive_x = max(positive_x, u1x, u2x, u3x, u4x)
    negative_x = max(negative_x, -l1x, -l2x, -l3x, -l4x)
    positive_y = max(positive_y, u1y, u2y, u3y, u4y)
    negative_y = max(negative_y, -l1y, -l2y, -l3y, -l4y)
    return positive_x, negative_x, positive_y, negative_y
end

@inline function _uct_wave_speeds_nothrow(
    model::GammaLawRMHD{T},
    corners,
    x_bottom,
    x_top,
    y_left,
    y_right,
    ::Val{X},
    ::Val{Y},
) where {T,X,Y}
    positive_x = max(x_bottom.upper_speed, x_top.upper_speed)
    negative_x = -min(x_bottom.lower_speed, x_top.lower_speed)
    positive_y = max(y_left.upper_speed, y_right.upper_speed)
    negative_y = -min(y_left.lower_speed, y_right.lower_speed)
    if !(isfinite(positive_x) && isfinite(negative_x) && isfinite(positive_y) && isfinite(negative_y))
        return T(NaN), T(NaN), T(NaN), T(NaN)
    end
    normal_x = SVector{3,T}(ntuple(d -> T(d == X), Val(3)))
    normal_y = SVector{3,T}(ntuple(d -> T(d == Y), Val(3)))
    c1, c2, c3, c4 = corners
    l1x, u1x = _signal_speed_bounds_nothrow(model, c1, normal_x)
    l1y, u1y = _signal_speed_bounds_nothrow(model, c1, normal_y)
    (isfinite(l1x) && isfinite(u1x) && isfinite(l1y) && isfinite(u1y)) || return T(NaN), T(NaN), T(NaN), T(NaN)
    positive_x, negative_x = max(positive_x, u1x), max(negative_x, -l1x)
    positive_y, negative_y = max(positive_y, u1y), max(negative_y, -l1y)

    l2x, u2x = _signal_speed_bounds_nothrow(model, c2, normal_x)
    l2y, u2y = _signal_speed_bounds_nothrow(model, c2, normal_y)
    (isfinite(l2x) && isfinite(u2x) && isfinite(l2y) && isfinite(u2y)) || return T(NaN), T(NaN), T(NaN), T(NaN)
    positive_x, negative_x = max(positive_x, u2x), max(negative_x, -l2x)
    positive_y, negative_y = max(positive_y, u2y), max(negative_y, -l2y)

    l3x, u3x = _signal_speed_bounds_nothrow(model, c3, normal_x)
    l3y, u3y = _signal_speed_bounds_nothrow(model, c3, normal_y)
    (isfinite(l3x) && isfinite(u3x) && isfinite(l3y) && isfinite(u3y)) || return T(NaN), T(NaN), T(NaN), T(NaN)
    positive_x, negative_x = max(positive_x, u3x), max(negative_x, -l3x)
    positive_y, negative_y = max(positive_y, u3y), max(negative_y, -l3y)

    l4x, u4x = _signal_speed_bounds_nothrow(model, c4, normal_x)
    l4y, u4y = _signal_speed_bounds_nothrow(model, c4, normal_y)
    (isfinite(l4x) && isfinite(u4x) && isfinite(l4y) && isfinite(u4y)) || return T(NaN), T(NaN), T(NaN), T(NaN)
    positive_x, negative_x = max(positive_x, u4x), max(negative_x, -l4x)
    positive_y, negative_y = max(positive_y, u4y), max(negative_y, -l4y)

    return positive_x, negative_x, positive_y, negative_y
end

function _uct_hll_electric(
    model::GammaLawRMHD{T},
    corners,
    x_bottom,
    x_top,
    y_left,
    y_right,
    jump_y,
    jump_x,
    vx::Val{X},
    vy::Val{Y},
) where {T,X,Y}
    positive_x, negative_x, positive_y, negative_y = _uct_wave_speeds(model, corners, x_bottom, x_top, y_left, y_right, vx, vy)
    electric = map(corner -> corner[1 + Y] * corner[5 + X] - corner[1 + X] * corner[5 + Y], corners)
    return _uct_hll_combine(positive_x, negative_x, positive_y, negative_y, electric, jump_y, jump_x)
end

@inline function _uct_hll_electric_nothrow(
    model::GammaLawRMHD{T},
    corners,
    x_bottom,
    x_top,
    y_left,
    y_right,
    jump_y,
    jump_x,
    vx::Val{X},
    vy::Val{Y},
) where {T,X,Y}
    positive_x, negative_x, positive_y, negative_y = _uct_wave_speeds_nothrow(model, corners, x_bottom, x_top, y_left, y_right, vx, vy)
    electric = map(corner -> corner[1 + Y] * corner[5 + X] - corner[1 + X] * corner[5 + Y], corners)
    (isfinite(positive_x) && isfinite(negative_x) && isfinite(positive_y) && isfinite(negative_y) &&
     all(isfinite, electric) && isfinite(jump_x) && isfinite(jump_y) &&
     positive_x + negative_x >= zero(T) && positive_y + negative_y >= zero(T)) ||
        return T(NaN), T(NaN), T(NaN)
    return _uct_hll_combine(positive_x, negative_x, positive_y, negative_y, electric, jump_y, jump_x)
end

"""
    _uct_hlld_electric(model, corners, x_bottom, x_top, y_left, y_right, jump_y, jump_x, Val(X), Val(Y))

Constructs the UCT-HLLD edge electric field `E = v_Y B_X - v_X B_Y` by blending
the four edge-pair 1D HLLD induction fluxes (`(SW,SE)`, `(NW,NE)` along `X`;
`(SW,NW)`, `(SE,NE)` along `Y`) without double-counting the 2D wave-weighted corner average,
reducing exactly to 1D HLLD along either coordinate axis and preserving contact/current sheets.
"""
function _uct_hlld_electric(
    model::GammaLawRMHD{T},
    corners,
    x_bottom,
    x_top,
    y_left,
    y_right,
    jump_y,
    jump_x,
    vx::Val{X},
    vy::Val{Y},
) where {T,X,Y}
    isfinite(jump_x) && isfinite(jump_y) || throw(DomainError((jump_x, jump_y), "non-finite UCT magnetic jump"))
    positive_x, negative_x, positive_y, negative_y = _uct_wave_speeds(model, corners, x_bottom, x_top, y_left, y_right, vx, vy)
    normal_x = SVector{3,T}(ntuple(d -> T(d == X), Val(3)))
    normal_y = SVector{3,T}(ntuple(d -> T(d == Y), Val(3)))
    exB = -_rmhd_hlld_face(model, corners[1], corners[2], normal_x).flux[5 + Y]
    exT = -_rmhd_hlld_face(model, corners[3], corners[4], normal_x).flux[5 + Y]
    eyL = _rmhd_hlld_face(model, corners[1], corners[3], normal_y).flux[5 + X]
    eyR = _rmhd_hlld_face(model, corners[2], corners[4], normal_y).flux[5 + X]
    electric = map(corner -> corner[1 + Y] * corner[5 + X] - corner[1 + X] * corner[5 + Y], corners)
    return _uct_hlld_combine(positive_x, negative_x, positive_y, negative_y, electric, exB, exT, eyL, eyR)
end

@inline function _uct_hlld_electric_nothrow(
    model::GammaLawRMHD{T},
    corners,
    x_bottom,
    x_top,
    y_left,
    y_right,
    jump_y,
    jump_x,
    vx::Val{X},
    vy::Val{Y},
) where {T,X,Y}
    positive_x, negative_x, positive_y, negative_y = _uct_wave_speeds_nothrow(model, corners, x_bottom, x_top, y_left, y_right, vx, vy)
    (isfinite(positive_x) && isfinite(negative_x) && isfinite(positive_y) && isfinite(negative_y) &&
     isfinite(jump_x) && isfinite(jump_y) &&
     positive_x + negative_x >= zero(T) && positive_y + negative_y >= zero(T)) ||
        return T(NaN), T(NaN), T(NaN)
    exB = -_rmhd_hlld_axis_induction_nothrow(model, corners[1], corners[2], vx, vy)
    exT = -_rmhd_hlld_axis_induction_nothrow(model, corners[3], corners[4], vx, vy)
    eyL = _rmhd_hlld_axis_induction_nothrow(model, corners[1], corners[3], vy, vx)
    eyR = _rmhd_hlld_axis_induction_nothrow(model, corners[2], corners[4], vy, vx)
    c1, c2, c3, c4 = corners
    electric = (
        c1[1 + Y] * c1[5 + X] - c1[1 + X] * c1[5 + Y],
        c2[1 + Y] * c2[5 + X] - c2[1 + X] * c2[5 + Y],
        c3[1 + Y] * c3[5 + X] - c3[1 + X] * c3[5 + Y],
        c4[1 + Y] * c4[5 + X] - c4[1 + X] * c4[5 + Y],
    )
    (isfinite(exB) && isfinite(exT) && isfinite(eyL) && isfinite(eyR) && all(isfinite, electric)) ||
        return T(NaN), T(NaN), T(NaN)
    return _uct_hlld_combine(positive_x, negative_x, positive_y, negative_y, electric, exB, exT, eyL, eyR)
end
