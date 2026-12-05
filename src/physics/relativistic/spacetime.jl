abstract type AbstractSpacetime end

struct MinkowskiCartesian <: AbstractSpacetime end

function spacetime_metric(::MinkowskiCartesian, position::SVector{3,T}, time::T) where {T<:AbstractFloat}
    return (
        lapse=one(T),
        shift=zero(SVector{3,T}),
        spatial_metric=one(SMatrix{3,3,T,9}),
        sqrt_spatial_determinant=one(T),
    )
end

@inline spatial_norm_squared(::MinkowskiCartesian, velocity::SVector{3}) = sum(abs2, velocity)
