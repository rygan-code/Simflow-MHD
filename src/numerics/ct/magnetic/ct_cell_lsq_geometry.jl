@inline function _ct_cell_area_scale(
    area_i_lo, area_i_hi, area_j_lo, area_j_hi, area_k_lo, area_k_hi,
)
    return max(
        maximum(abs, area_i_lo), maximum(abs, area_i_hi),
        maximum(abs, area_j_lo), maximum(abs, area_j_hi),
        maximum(abs, area_k_lo), maximum(abs, area_k_hi),
    )
end

@inline function _ct_cell_lsq_factorization(
    area_i_lo::SVector{3,T}, area_i_hi::SVector{3,T},
    area_j_lo::SVector{3,T}, area_j_hi::SVector{3,T},
    area_k_lo::SVector{3,T}, area_k_hi::SVector{3,T},
) where {T}
    area_scale = _ct_cell_area_scale(
        area_i_lo, area_i_hi, area_j_lo, area_j_hi, area_k_lo, area_k_hi,
    )
    isfinite(area_scale) && area_scale > zero(T) || return nothing
    column_first = SVector(area_i_lo[1], area_i_hi[1], area_j_lo[1],
        area_j_hi[1], area_k_lo[1], area_k_hi[1])/area_scale
    column_second = SVector(area_i_lo[2], area_i_hi[2], area_j_lo[2],
        area_j_hi[2], area_k_lo[2], area_k_hi[2])/area_scale
    column_third = SVector(area_i_lo[3], area_i_hi[3], area_j_lo[3],
        area_j_hi[3], area_k_lo[3], area_k_hi[3])/area_scale
    norm_first = sum(abs2, column_first)
    norm_second = sum(abs2, column_second)
    norm_third = sum(abs2, column_third)
    order_first, order_second, order_third = Int32(1), Int32(2), Int32(3)
    if norm_second > norm_first && norm_second >= norm_third
        column_first, column_second = column_second, column_first
        order_first, order_second = order_second, order_first
    elseif norm_third > norm_first
        column_first, column_third = column_third, column_first
        order_first, order_third = order_third, order_first
    end
    diagonal_first = sqrt(sum(abs2, column_first))
    basis_first = column_first/diagonal_first
    upper_first_second = dot(basis_first, column_second)
    upper_first_third = dot(basis_first, column_third)
    column_second -= upper_first_second*basis_first
    column_third -= upper_first_third*basis_first
    correction_second = dot(basis_first, column_second)
    correction_third = dot(basis_first, column_third)
    column_second -= correction_second*basis_first
    column_third -= correction_third*basis_first
    upper_first_second += correction_second
    upper_first_third += correction_third
    if sum(abs2, column_third) > sum(abs2, column_second)
        column_second, column_third = column_third, column_second
        upper_first_second, upper_first_third = upper_first_third, upper_first_second
        order_second, order_third = order_third, order_second
    end
    rank_tolerance = T(32)*eps(T)*diagonal_first
    diagonal_second = sqrt(sum(abs2, column_second))
    diagonal_second > rank_tolerance || return nothing
    basis_second = column_second/diagonal_second
    upper_second_third = dot(basis_second, column_third)
    column_third -= upper_second_third*basis_second
    correction_first = dot(basis_first, column_third)
    column_third -= correction_first*basis_first
    upper_first_third += correction_first
    correction_second = dot(basis_second, column_third)
    column_third -= correction_second*basis_second
    upper_second_third += correction_second
    diagonal_third = sqrt(sum(abs2, column_third))
    diagonal_third > rank_tolerance || return nothing
    return (;area_scale, basis_first, basis_second,
        basis_third=column_third/diagonal_third,
        order=SVector(order_first, order_second, order_third),
        diagonal_first, diagonal_second, diagonal_third,
        upper_first_second, upper_first_third, upper_second_third)
end

@inline function _ct_cell_lsq_backsolve(factor, rhs)
    solution_third = rhs[3]/factor.diagonal_third
    solution_second = (rhs[2]-factor.upper_second_third*solution_third)/factor.diagonal_second
    solution_first = (rhs[1]-factor.upper_first_second*solution_second-
        factor.upper_first_third*solution_third)/factor.diagonal_first
    return SVector(ntuple(axis -> factor.order[1] == axis ? solution_first :
        factor.order[2] == axis ? solution_second : solution_third, Val(3)))
end

@inline function _ct_cell_lsq_recover(factor, face_flux)
    scaled_flux = face_flux/factor.area_scale
    return _ct_cell_lsq_backsolve(factor, SVector(
        dot(factor.basis_first, scaled_flux), dot(factor.basis_second, scaled_flux),
        dot(factor.basis_third, scaled_flux)))
end

@inline function _ct_cell_lsq_normal_solve(factor, rhs)
    solution_first = rhs[factor.order[1]]/factor.diagonal_first
    solution_second = (rhs[factor.order[2]]-
        factor.upper_first_second*solution_first)/factor.diagonal_second
    solution_third = (rhs[factor.order[3]]-factor.upper_first_third*solution_first-
        factor.upper_second_third*solution_second)/factor.diagonal_third
    return _ct_cell_lsq_backsolve(factor, SVector(solution_first, solution_second, solution_third))
end

@inline function ct_recover_cell_b(
    area_i_lo::SVector{3,T}, area_i_hi::SVector{3,T},
    area_j_lo::SVector{3,T}, area_j_hi::SVector{3,T},
    area_k_lo::SVector{3,T}, area_k_hi::SVector{3,T},
    flux_i_lo::T, flux_i_hi::T,
    flux_j_lo::T, flux_j_hi::T,
    flux_k_lo::T, flux_k_hi::T,
) where {T}
    factor = _ct_cell_lsq_factorization(
        area_i_lo, area_i_hi, area_j_lo, area_j_hi, area_k_lo, area_k_hi)
    factor === nothing && return SVector{3,T}(T(NaN), T(NaN), T(NaN))
    return _ct_cell_lsq_recover(factor, SVector(
        flux_i_lo, flux_i_hi, flux_j_lo, flux_j_hi, flux_k_lo, flux_k_hi))
end

const CT_CELL_LSQ_GEOMETRY_LOADED = true
