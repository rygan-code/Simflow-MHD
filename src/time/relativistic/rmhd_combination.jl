function _rmhd_1d_combination(base::Vector{SVector{8,T}}, base_weight, stage,
    stage_weight, derivative, derivative_weight) where {T}
    all(cell -> iszero(derivative[cell][6]) && stage[cell][6] == base[cell][6],eachindex(base)) ||
        throw(ArgumentError("the one-dimensional normal magnetic field is not an evolved variable"))
    return [SVector{8,T}(ntuple(component -> component == 6 ? base[cell][6] :
        base_weight*base[cell][component]+stage_weight*stage[cell][component]+
        derivative_weight*derivative[cell][component],8)) for cell in eachindex(base)]
end
