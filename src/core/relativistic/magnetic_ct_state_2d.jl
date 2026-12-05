struct MagneticCTState2D{T<:AbstractFloat}
    cell::Matrix{SVector{6,T}}
    x_flux::Matrix{T}
    y_flux::Matrix{T}
    dx::T
    dy::T
end

function _check_ct_layout(state::MagneticCTState2D)
    size(state.cell) == size(state.x_flux) == size(state.y_flux) ||
        throw(ArgumentError("periodic CT cell and unique-face arrays must have equal sizes"))
    minimum(size(state.cell)) >= 2 || throw(ArgumentError("CT requires at least two cells per dimension"))
    isfinite(state.dx) && state.dx > 0 && isfinite(state.dy) && state.dy > 0 ||
        throw(ArgumentError("CT spacings must be finite and positive"))
    isfinite(state.dx*state.dy) && state.dx*state.dy > 0 ||
        throw(ArgumentError("CT cell area is outside the representable range"))
    all(value -> all(isfinite,value),state.cell) && all(isfinite,state.x_flux) && all(isfinite,state.y_flux) ||
        throw(ArgumentError("CT arrays must be finite"))
    return nothing
end

@inline function _ct_cell_field(state::MagneticCTState2D{T}, horizontal, vertical) where {T}
    cells_x,cells_y = size(state.cell)
    following_x,following_y = mod1(horizontal+1,cells_x),mod1(vertical+1,cells_y)
    return SVector{3,T}((state.x_flux[horizontal,vertical]+state.x_flux[following_x,vertical])/(T(2)*state.dy),
        (state.y_flux[horizontal,vertical]+state.y_flux[horizontal,following_y])/(T(2)*state.dx),
        state.cell[horizontal,vertical][6])
end

function _ct_conservative(state::MagneticCTState2D{T}) where {T}
    return [SVector{8,T}(state.cell[horizontal,vertical][1:5]...,
        _ct_cell_field(state,horizontal,vertical)...)
        for horizontal in axes(state.cell,1), vertical in axes(state.cell,2)]
end
