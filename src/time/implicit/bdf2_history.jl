# Time coefficients shared by the residual, LU-SGS and matrix-free operator.
# A missing previous accepted step selects backward Euler to establish history.
function bdf2_coefficients(h::T, h_prev::Union{Nothing,Real}=nothing) where {T<:AbstractFloat}
    isfinite(h) && h > zero(T) || throw(ArgumentError("physical dt must be finite and positive, got $h"))
    h_prev === nothing && return (one(T), -one(T), zero(T))
    previous = T(h_prev)
    isfinite(previous) && previous > zero(T) || throw(ArgumentError("previous accepted dt must be finite and positive, got $h_prev"))
    ratio = h / previous
    isfinite(ratio) || throw(ArgumentError("non-finite BDF2 step ratio"))
    denominator = one(T) + ratio
    return ((one(T) + T(2)*ratio)/denominator, -denominator,
            ratio*(ratio/denominator))
end

function bdf2_limit_step(h::T, h_prev; growth_limit::Real=T(1.5)) where {T<:AbstractFloat}
    bdf2_coefficients(h, h_prev) # validate both steps before applying a cap
    growth = T(growth_limit)
    isfinite(growth) && growth >= one(T) || throw(ArgumentError("BDF2 growth limit must be finite and at least one"))
    return h_prev === nothing ? h : min(h, growth*T(h_prev))
end
