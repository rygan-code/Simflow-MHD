# Exact integrals of the Lagrange interpolants on one logical edge, s in [0,1].
# W[a,b] = integral(l_a(s) * l_b'(s), s=0..1). Integer numerators preserve the
# integration-by-parts identity W + W' = endpoint outer-product difference.
# The stencils use nodes (0,1), (-1,0,1,2), and (-2,-1,0,1,2,3).
@inline structured_edge_integral_weights(::Val{2}) = (
    ((-1,1),(-1,1)), 2,
)
@inline structured_edge_integral_weights(::Val{4}) = (
    ((0,31,-32,1),(-31,-360,423,-32),
     (32,-423,360,31),(-1,32,-31,0)), 720,
)
@inline structured_edge_integral_weights(::Val{6}) = (
    ((0,313,-29302,30048,-1162,103),
     (-313,0,245140,-255830,12165,-1162),
     (29302,-245140,-1814400,2256020,-255830,30048),
     (-30048,255830,-2256020,1814400,245140,-29302),
     (1162,-12165,255830,-245140,0,313),
     (-103,1162,-30048,29302,-313,0)), 3628800,
)

@inline function structured_edge_stencil(cell::Int, node_count::Int)
    cell <= 2 || cell >= node_count-1 ? Val(2) :
        cell <= 4 || cell >= node_count-3 ? Val(4) : Val(6)
end

@inline function _structured_edge_samples(arrays, axis::Int, index, ::Val{N}) where {N}
    return ntuple(Val(N)) do sample
        at = ntuple(d -> index[d] + (d == axis ? sample-N÷2 : 0), Val(3))
        ntuple(component -> @inbounds(arrays[component][at...]), Val(3))
    end
end

@inline _structured_cross(a,b) = (
    a[2]*b[3]-a[3]*b[2], a[3]*b[1]-a[1]*b[3], a[1]*b[2]-a[2]*b[1],
)

"""Return 1/2 integral(r × dr) along the interpolated coordinate edge."""
@inline function structured_edge_area_potential(points::NTuple{N,NTuple{3,T}}) where {N,T}
    origin = points[N÷2]
    relative = ntuple(a -> ntuple(c -> points[a][c]-origin[c], Val(3)), Val(N))
    delta = relative[N÷2+1]
    initial = _structured_cross(origin,delta)
    sx,sy,sz = initial[1]/T(2),initial[2]/T(2),initial[3]/T(2)
    numerators,denominator = structured_edge_integral_weights(Val(N))
    scale = inv(T(denominator))
    # Off-diagonal W is antisymmetric, so the 1/2 and pair multiplicity cancel.
    # Subtracting a physical endpoint avoids multiplying two large absolute
    # coordinates in the curvature term. Translation adds exactly 1/2 a×Δr.
    for a in 1:N-1, b in a+1:N
        cross = _structured_cross(relative[a],relative[b])
        weight = T(numerators[a][b])*scale
        sx += weight*cross[1]; sy += weight*cross[2]; sz += weight*cross[3]
    end
    return sx,sy,sz
end

"""Return the translation-invariant curvature part of 1/2 integral(r × dr) along one edge."""
@inline function structured_edge_area_potential_curvature(points::NTuple{N,NTuple{3,T}}) where {N,T}
    origin = points[N÷2]
    relative = ntuple(a -> ntuple(c -> points[a][c]-origin[c], Val(3)), Val(N))
    numerators,denominator = structured_edge_integral_weights(Val(N))
    scale = inv(T(denominator))
    sx,sy,sz = zero(T),zero(T),zero(T)
    for a in 1:N-1, b in a+1:N
        cross = _structured_cross(relative[a],relative[b])
        weight = T(numerators[a][b])*scale
        sx += weight*cross[1]; sy += weight*cross[2]; sz += weight*cross[3]
    end
    return sx,sy,sz
end

"""Integrate interpolated nodal vector values dotted with the coordinate tangent."""
@inline function structured_edge_vector_integral(
    values::NTuple{N,NTuple{3,T}}, points::NTuple{N,NTuple{3,P}},
) where {N,T,P}
    origin = points[N÷2]
    value_origin = values[N÷2]
    relative = ntuple(a -> ntuple(c -> points[a][c]-origin[c], Val(3)), Val(N))
    relative_values = ntuple(a -> ntuple(c -> values[a][c]-value_origin[c], Val(3)), Val(N))
    delta = relative[N÷2+1]
    result = sum(value_origin[c]*delta[c] for c in 1:3)
    numerators,denominator = structured_edge_integral_weights(Val(N))
    scale = inv(T(denominator))
    for a in 1:N, b in 1:N
        product = sum(relative_values[a][c]*relative[b][c] for c in 1:3)
        result += T(numerators[a][b])*scale*product
    end
    return result
end

@inline function structured_coordinate_edge_potential(arrays, axis, index, stencil)
    return structured_edge_area_potential(_structured_edge_samples(arrays,axis,index,stencil))
end

@inline function structured_coordinate_edge_curvature(arrays, axis, index, stencil)
    return structured_edge_area_potential_curvature(_structured_edge_samples(arrays,axis,index,stencil))
end

@inline function structured_coordinate_vector_integral(values, arrays, axis, index, stencil)
    return structured_edge_vector_integral(
        _structured_edge_samples(values,axis,index,stencil),
        _structured_edge_samples(arrays,axis,index,stencil),
    )
end

@inline function structured_coordinate_edge_displacement(array, axis::Integer, index)
    endpoint = ntuple(d -> index[d] + (d == axis), Val(3))
    @inbounds return array[endpoint...] - array[index...]
end
