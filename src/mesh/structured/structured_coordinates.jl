# Shared coordinate sampling helpers for structured node-based meshes.

@inline function structured_cell_center_coordinates(x, y, z, i, j, k)
    T = eltype(x)
    scale = one(T) / 8
    i1 = min(i + one(i), oftype(i, size(x, 1)))
    j1 = min(j + one(j), oftype(j, size(x, 2)))
    k1 = min(k + one(k), oftype(k, size(x, 3)))
    @inbounds return SVector(
        scale * (
            x[i,  j,  k]  + x[i1, j,  k] +
            x[i,  j1, k]  + x[i1, j1, k] +
            x[i,  j,  k1] + x[i1, j,  k1] +
            x[i,  j1, k1] + x[i1, j1, k1]
        ),
        scale * (
            y[i,  j,  k]  + y[i1, j,  k] +
            y[i,  j1, k]  + y[i1, j1, k] +
            y[i,  j,  k1] + y[i1, j,  k1] +
            y[i,  j1, k1] + y[i1, j1, k1]
        ),
        scale * (
            z[i,  j,  k]  + z[i1, j,  k] +
            z[i,  j1, k]  + z[i1, j1, k] +
            z[i,  j,  k1] + z[i1, j,  k1] +
            z[i,  j1, k1] + z[i1, j1, k1]
        ),
    )
end
