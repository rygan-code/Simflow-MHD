@inline function _mc_slope(left::T, right::T) where {T<:AbstractFloat}
    (!isfinite(left) || !isfinite(right)) && return T(NaN)
    left > zero(T) && right > zero(T) &&
        return min(T(2)*left, (left+right)/T(2), T(2)*right)
    left < zero(T) && right < zero(T) &&
        return max(T(2)*left, (left+right)/T(2), T(2)*right)
    return zero(T)
end

function _admissible_muscl_slope(model::GammaLawSRHD{T}, state::SVector{5,T},
    slope::SVector{5,T}) where {T}
    primitive_is_admissible(model, state) || throw(DomainError(state, "invalid MUSCL cell state"))
    if !all(isfinite, slope)
        return SVector{5,T}(ntuple(_ -> T(NaN), Val(5))), T(NaN)
    end
    theta = one(T)
    for attempt in 1:64
        limited = theta * slope
        lower = state - limited/T(2)
        upper = state + limited/T(2)
        if primitive_is_admissible(model, lower) && primitive_is_admissible(model, upper)
            return limited, theta
        end
        theta /= T(2)
    end
    return zero(slope), zero(T)
end

function reconstruct_muscl(model::GammaLawSRHD{T}, primitive::Vector{SVector{5,T}};
    boundary::Symbol=:outflow) where {T}
    length(primitive) >= 2 || throw(ArgumentError("MUSCL requires at least two cells"))
    boundary in (:outflow, :periodic) || throw(ArgumentError("unsupported MUSCL boundary"))
    all(state -> primitive_is_admissible(model,state), primitive) ||
        throw(DomainError(primitive, "invalid MUSCL input"))
    lower_faces = similar(primitive)
    upper_faces = similar(primitive)
    theta = ones(T, length(primitive))
    for cell in eachindex(primitive)
        left_index = cell == 1 ? (boundary == :periodic ? length(primitive) : 1) : cell-1
        right_index = cell == length(primitive) ? (boundary == :periodic ? 1 : cell) : cell+1
        left_jump = primitive[cell] - primitive[left_index]
        right_jump = primitive[right_index] - primitive[cell]
        slope = SVector{5,T}(ntuple(component ->
            _mc_slope(left_jump[component],right_jump[component]),5))
        limited, theta[cell] = _admissible_muscl_slope(model, primitive[cell], slope)
        lower_faces[cell] = primitive[cell] - limited/T(2)
        upper_faces[cell] = primitive[cell] + limited/T(2)
    end
    return (; lower_faces, upper_faces, theta)
end
