const _UNSTRUCT_WALL_SIN2_HALF_CREASE = 0.030153689607045804 # sin(10 deg)^2 = (1 - cos(20 deg)) / 2

@inline function _unstruct_jacobi_givens(app::FT, aqq::FT, apq::FT) where {FT}
    abs(apq) <= FT(4) * eps(FT) && return one(FT), zero(FT), app, aqq
    theta = (app - aqq) / (FT(2) * apq)
    t = copysign(one(FT), theta) / (abs(theta) + sqrt(one(FT) + theta * theta))
    c = inv(sqrt(one(FT) + t * t))
    s = t * c
    app_new = app + t * apq
    aqq_new = aqq - t * apq
    return c, s, app_new, aqq_new
end

@inline function _unstruct_sym3_jacobi_eigen(
    a11::FT, a12::FT, a13::FT,
    a22::FT, a23::FT, a33::FT,
) where {FT}
    z = zero(FT)
    o = one(FT)
    v11 = o; v21 = z; v31 = z
    v12 = z; v22 = o; v32 = z
    v13 = z; v23 = z; v33 = o

    for _ in 1:6
        # Pair (1, 2)
        c, s, a11, a22 = _unstruct_jacobi_givens(a11, a22, a12)
        a12 = z
        a13_new = c * a13 + s * a23
        a23_new = -s * a13 + c * a23
        a13 = a13_new; a23 = a23_new
        t1 = c * v11 + s * v12; t2 = -s * v11 + c * v12; v11 = t1; v12 = t2
        t1 = c * v21 + s * v22; t2 = -s * v21 + c * v22; v21 = t1; v22 = t2
        t1 = c * v31 + s * v32; t2 = -s * v31 + c * v32; v31 = t1; v32 = t2

        # Pair (1, 3)
        c, s, a11, a33 = _unstruct_jacobi_givens(a11, a33, a13)
        a13 = z
        a12_new = c * a12 + s * a23
        a23_new = -s * a12 + c * a23
        a12 = a12_new; a23 = a23_new
        t1 = c * v11 + s * v13; t2 = -s * v11 + c * v13; v11 = t1; v13 = t2
        t1 = c * v21 + s * v23; t2 = -s * v21 + c * v23; v21 = t1; v23 = t2
        t1 = c * v31 + s * v33; t2 = -s * v31 + c * v33; v31 = t1; v33 = t2

        # Pair (2, 3)
        c, s, a22, a33 = _unstruct_jacobi_givens(a22, a33, a23)
        a23 = z
        a12_new = c * a12 + s * a13
        a13_new = -s * a12 + c * a13
        a12 = a12_new; a13 = a13_new
        t1 = c * v12 + s * v13; t2 = -s * v12 + c * v13; v12 = t1; v13 = t2
        t1 = c * v22 + s * v23; t2 = -s * v22 + c * v23; v22 = t1; v23 = t2
        t1 = c * v32 + s * v33; t2 = -s * v32 + c * v33; v32 = t1; v33 = t2
    end

    return a11, a22, a33, v11, v21, v31, v12, v22, v32, v13, v23, v33
end

@inline function _unstruct_ct_spsd_pseudoinverse_solve(
    m11::FT, m12::FT, m13::FT,
    m22::FT, m23::FT, m33::FT,
    b1::FT, b2::FT, b3::FT,
) where {FT}
    if !(isfinite(m11) && isfinite(m12) && isfinite(m13) &&
         isfinite(m22) && isfinite(m23) && isfinite(m33) &&
         isfinite(b1) && isfinite(b2) && isfinite(b3))
        return FT(NaN), FT(NaN), FT(NaN)
    end
    matrix_scale = max(abs(m11), max(abs(m22), abs(m33)))
    if !(isfinite(matrix_scale) && matrix_scale > zero(FT))
        return FT(NaN), FT(NaN), FT(NaN)
    end
    inv_scale = inv(matrix_scale)
    s11 = m11 * inv_scale; s12 = m12 * inv_scale; s13 = m13 * inv_scale
    s22 = m22 * inv_scale; s23 = m23 * inv_scale; s33 = m33 * inv_scale
    sb1 = b1 * inv_scale; sb2 = b2 * inv_scale; sb3 = b3 * inv_scale

    d1, d2, d3, v11, v21, v31, v12, v22, v32, v13, v23, v33 =
        _unstruct_sym3_jacobi_eigen(s11, s12, s13, s22, s23, s33)
    max_eig = max(d1, max(d2, d3))
    if !(isfinite(max_eig) && max_eig > zero(FT))
        return FT(NaN), FT(NaN), FT(NaN)
    end

    eig_tol = max(FT(1e-10), FT(1e3) * eps(FT)) * max_eig
    x1 = zero(FT); x2 = zero(FT); x3 = zero(FT)
    if d1 > eig_tol
        coeff = (v11 * sb1 + v21 * sb2 + v31 * sb3) / d1
        x1 += coeff * v11; x2 += coeff * v21; x3 += coeff * v31
    end
    if d2 > eig_tol
        coeff = (v12 * sb1 + v22 * sb2 + v32 * sb3) / d2
        x1 += coeff * v12; x2 += coeff * v22; x3 += coeff * v32
    end
    if d3 > eig_tol
        coeff = (v13 * sb1 + v23 * sb2 + v33 * sb3) / d3
        x1 += coeff * v13; x2 += coeff * v23; x3 += coeff * v33
    end
    return x1, x2, x3
end

@inline function _unstruct_wall_scatter_accumulate(
    nx::FT, ny::FT, nz::FT,
    w11::FT, w12::FT, w13::FT,
    w22::FT, w23::FT, w33::FT,
    wcount::Int,
) where {FT}
    len2 = nx * nx + ny * ny + nz * nz
    len2 > eps(FT)^2 || return w11, w12, w13, w22, w23, w33, wcount
    inv_len = inv(sqrt(len2))
    ux = nx * inv_len
    uy = ny * inv_len
    uz = nz * inv_len
    return (
        w11 + ux * ux, w12 + ux * uy, w13 + ux * uz,
        w22 + uy * uy, w23 + uy * uz, w33 + uz * uz,
        wcount + 1,
    )
end

@inline function _unstruct_wall_scatter_project(
    gx1::FT, gx2::FT, gx3::FT,
    gy1::FT, gy2::FT, gy3::FT,
    gz1::FT, gz2::FT, gz3::FT,
    w11::FT, w12::FT, w13::FT,
    w22::FT, w23::FT, w33::FT,
    wcount::Int,
) where {FT}
    wcount <= 0 && return gx1, gx2, gx3, gy1, gy2, gy3, gz1, gz2, gz3
    tr = w11 + w22 + w33
    (isfinite(tr) && tr > zero(FT)) || return gx1, gx2, gx3, gy1, gy2, gy3, gz1, gz2, gz3
    inv_tr = inv(tr)
    d1, d2, d3, v11, v21, v31, v12, v22, v32, v13, v23, v33 =
        _unstruct_sym3_jacobi_eigen(
            w11 * inv_tr, w12 * inv_tr, w13 * inv_tr,
            w22 * inv_tr, w23 * inv_tr, w33 * inv_tr,
        )
    thresh = FT(_UNSTRUCT_WALL_SIN2_HALF_CREASE)
    if d1 > thresh
        dx = gx1 * v11 + gx2 * v21 + gx3 * v31
        dy = gy1 * v11 + gy2 * v21 + gy3 * v31
        dz = gz1 * v11 + gz2 * v21 + gz3 * v31
        gx1 -= dx * v11; gx2 -= dx * v21; gx3 -= dx * v31
        gy1 -= dy * v11; gy2 -= dy * v21; gy3 -= dy * v31
        gz1 -= dz * v11; gz2 -= dz * v21; gz3 -= dz * v31
    end
    if d2 > thresh
        dx = gx1 * v12 + gx2 * v22 + gx3 * v32
        dy = gy1 * v12 + gy2 * v22 + gy3 * v32
        dz = gz1 * v12 + gz2 * v22 + gz3 * v32
        gx1 -= dx * v12; gx2 -= dx * v22; gx3 -= dx * v32
        gy1 -= dy * v12; gy2 -= dy * v22; gy3 -= dy * v32
        gz1 -= dz * v12; gz2 -= dz * v22; gz3 -= dz * v32
    end
    if d3 > thresh
        dx = gx1 * v13 + gx2 * v23 + gx3 * v33
        dy = gy1 * v13 + gy2 * v23 + gy3 * v33
        dz = gz1 * v13 + gz2 * v23 + gz3 * v33
        gx1 -= dx * v13; gx2 -= dx * v23; gx3 -= dx * v33
        gy1 -= dy * v13; gy2 -= dy * v23; gy3 -= dy * v33
        gz1 -= dz * v13; gz2 -= dz * v23; gz3 -= dz * v33
    end
    return gx1, gx2, gx3, gy1, gy2, gy3, gz1, gz2, gz3
end
