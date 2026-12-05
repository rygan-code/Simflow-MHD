function _rmhd_planar_face_edges_weno5(
    model::GammaLawRMHD{T},
    primitive,
    x_flux,
    y_flux,
    areas,
    spacing;
    riemann::Symbol=:hll,
    velocity_reconstruction::Symbol=:velocity,
    cell_conservative=nothing,
) where {T}
    cells_x, cells_y = size(primitive)
    cells_x >= 4 && cells_y >= 4 || throw(ArgumentError("2D WENO5-Z requires at least four cells per axis"))
    mode = velocity_reconstruction === :four_velocity ? Val(:four_velocity) : Val(:velocity)
    dx, dy = spacing

    # 1. Cell smoothness sensor and 6th-order deconvolution of face magnetic fluxes and cell averages.
    smooth = fill(Int8(1), cells_x, cells_y)
    bx_pt = Array{T,2}(undef, cells_x, cells_y)
    by_pt = Array{T,2}(undef, cells_x, cells_y)
    inv_ax, inv_ay = inv(areas[1]), inv(areas[2])

    for j in 1:cells_y, i in 1:cells_x
        im2, im1, ip1, ip2 = mod1(i - 2, cells_x), mod1(i - 1, cells_x), mod1(i + 1, cells_x), mod1(i + 2, cells_x)
        jm2, jm1, jp1, jp2 = mod1(j - 2, cells_y), mod1(j - 1, cells_y), mod1(j + 1, cells_y), mod1(j + 2, cells_y)
        r_lo = min(primitive[im2, j][1], primitive[im1, j][1], primitive[i, j][1], primitive[ip1, j][1], primitive[ip2, j][1],
            primitive[i, jm2][1], primitive[i, jm1][1], primitive[i, jp1][1], primitive[i, jp2][1])
        r_hi = max(primitive[im2, j][1], primitive[im1, j][1], primitive[i, j][1], primitive[ip1, j][1], primitive[ip2, j][1],
            primitive[i, jm2][1], primitive[i, jm1][1], primitive[i, jp1][1], primitive[i, jp2][1])
        p_lo = min(primitive[im2, j][5], primitive[im1, j][5], primitive[i, j][5], primitive[ip1, j][5], primitive[ip2, j][5],
            primitive[i, jm2][5], primitive[i, jm1][5], primitive[i, jp1][5], primitive[i, jp2][5])
        p_hi = max(primitive[im2, j][5], primitive[im1, j][5], primitive[i, j][5], primitive[ip1, j][5], primitive[ip2, j][5],
            primitive[i, jm2][5], primitive[i, jm1][5], primitive[i, jp1][5], primitive[i, jp2][5])
        if !(r_lo > zero(T) && p_lo > zero(T) && r_hi <= T(2) * r_lo && p_hi <= T(2) * p_lo)
            smooth[i, j] = Int8(0)
        end
    end

    for j in 1:cells_y, i in 1:cells_x
        im1 = mod1(i - 1, cells_x)
        jm2, jm1, jp1, jp2 = mod1(j - 2, cells_y), mod1(j - 1, cells_y), mod1(j + 1, cells_y), mod1(j + 2, cells_y)
        ok_x = smooth[i, j] == Int8(1) && smooth[im1, j] == Int8(1) &&
            smooth[i, jm2] == Int8(1) && smooth[i, jm1] == Int8(1) && smooth[i, jp1] == Int8(1) && smooth[i, jp2] == Int8(1)
        bx_pt[i, j] = ok_x ?
            _rmhd_deconv6_1d(x_flux[i, jm2], x_flux[i, jm1], x_flux[i, j], x_flux[i, jp1], x_flux[i, jp2]) * inv_ax :
            x_flux[i, j] * inv_ax

        im2, ip1, ip2 = mod1(i - 2, cells_x), mod1(i + 1, cells_x), mod1(i + 2, cells_x)
        ok_y = smooth[i, j] == Int8(1) && smooth[i, jm1] == Int8(1) &&
            smooth[im2, j] == Int8(1) && smooth[im1, j] == Int8(1) && smooth[ip1, j] == Int8(1) && smooth[ip2, j] == Int8(1)
        by_pt[i, j] = ok_y ?
            _rmhd_deconv6_1d(y_flux[im2, j], y_flux[im1, j], y_flux[i, j], y_flux[ip1, j], y_flux[ip2, j]) * inv_ay :
            y_flux[i, j] * inv_ay
    end

    q_pt = similar(primitive)
    if cell_conservative === nothing
        copyto!(q_pt, primitive)
    else
        for j in 1:cells_y, i in 1:cells_x
            q_avg = primitive[i, j]
            if smooth[i, j] == Int8(0)
                q_pt[i, j] = q_avg
                continue
            end
            im2, im1, ip1, ip2, ip3 = mod1(i - 2, cells_x), mod1(i - 1, cells_x), mod1(i + 1, cells_x), mod1(i + 2, cells_x), mod1(i + 3, cells_x)
            jm2, jm1, jp1, jp2, jp3 = mod1(j - 2, cells_y), mod1(j - 1, cells_y), mod1(j + 1, cells_y), mod1(j + 2, cells_y), mod1(j + 3, cells_y)
            c0 = cell_conservative[i, j]
            u_pt = SVector{5,T}(ntuple(Val(5)) do c
                v0 = c0[c]
                d2x = cell_conservative[im1, j][c] - T(2) * v0 + cell_conservative[ip1, j][c]
                d2y = cell_conservative[i, jm1][c] - T(2) * v0 + cell_conservative[i, jp1][c]
                d4x = cell_conservative[im2, j][c] - T(4) * cell_conservative[im1, j][c] + T(6) * v0 -
                    T(4) * cell_conservative[ip1, j][c] + cell_conservative[ip2, j][c]
                d4y = cell_conservative[i, jm2][c] - T(4) * cell_conservative[i, jm1][c] + T(6) * v0 -
                    T(4) * cell_conservative[i, jp1][c] + cell_conservative[i, jp2][c]
                d2xy = (cell_conservative[im1, jm1][c] - T(2) * cell_conservative[i, jm1][c] + cell_conservative[ip1, jm1][c]) -
                    T(2) * d2x +
                    (cell_conservative[im1, jp1][c] - T(2) * cell_conservative[i, jp1][c] + cell_conservative[ip1, jp1][c])
                v0 - (d2x + d2y) / T(24) + (T(3) / T(640)) * (d4x + d4y) + d2xy / T(576)
            end)
            bz0 = c0[6]
            d2x_bz = cell_conservative[im1, j][6] - T(2) * bz0 + cell_conservative[ip1, j][6]
            d2y_bz = cell_conservative[i, jm1][6] - T(2) * bz0 + cell_conservative[i, jp1][6]
            d4x_bz = cell_conservative[im2, j][6] - T(4) * cell_conservative[im1, j][6] + T(6) * bz0 -
                T(4) * cell_conservative[ip1, j][6] + cell_conservative[ip2, j][6]
            d4y_bz = cell_conservative[i, jm2][6] - T(4) * cell_conservative[i, jm1][6] + T(6) * bz0 -
                T(4) * cell_conservative[i, jp1][6] + cell_conservative[i, jp2][6]
            d2xy_bz = (cell_conservative[im1, jm1][6] - T(2) * cell_conservative[i, jm1][6] + cell_conservative[ip1, jm1][6]) -
                T(2) * d2x_bz +
                (cell_conservative[im1, jp1][6] - T(2) * cell_conservative[i, jp1][6] + cell_conservative[ip1, jp1][6])
            bz_c = bz0 - (d2x_bz + d2y_bz) / T(24) + (T(3) / T(640)) * (d4x_bz + d4y_bz) + d2xy_bz / T(576)
            bx_c = _rmhd_face_to_center6(bx_pt[im2, j], bx_pt[im1, j], bx_pt[i, j], bx_pt[ip1, j], bx_pt[ip2, j], bx_pt[ip3, j])
            by_c = _rmhd_face_to_center6(by_pt[i, jm2], by_pt[i, jm1], by_pt[i, j], by_pt[i, jp1], by_pt[i, jp2], by_pt[i, jp3])
            q_pt[i, j], smooth[i, j] = _rmhd_deconv_cell_nothrow(
                model, q_avg, u_pt, SVector{3,T}(bx_c, by_c, bz_c),
                q_avg[1], q_avg[1], q_avg[5], q_avg[5],
            )
        end
    end

    # 2. Face WENO5-Z reconstruction + positivity limiting + point Riemann solve.
    qL_x, qR_x = similar(q_pt), similar(q_pt)
    qL_y, qR_y = similar(q_pt), similar(q_pt)
    nx_vec = SVector{3,T}(1, 0, 0)
    ny_vec = SVector{3,T}(0, 1, 0)
    FaceT = NamedTuple{(:flux, :lower_speed, :upper_speed, :normal_field),Tuple{SVector{8,T},T,T,T}}
    pt_fx = Array{FaceT,2}(undef, cells_x, cells_y)
    pt_fy = Array{FaceT,2}(undef, cells_x, cells_y)

    for j in 1:cells_y, i in 1:cells_x
        im3, im2, im1, ip1, ip2 = mod1(i - 3, cells_x), mod1(i - 2, cells_x), mod1(i - 1, cells_x), mod1(i + 1, cells_x), mod1(i + 2, cells_x)
        rawL, rawR = _rmhd_weno5z_state_pair_nothrow(q_pt[im3, j], q_pt[im2, j], q_pt[im1, j], q_pt[i, j], q_pt[ip1, j], q_pt[ip2, j], mode)
        limL, _ = _rmhd_weno5z_limit_state_nothrow(model, q_pt[im1, j], rawL, mode)
        limR, _ = _rmhd_weno5z_limit_state_nothrow(model, q_pt[i, j], rawR, mode)
        qL_x[i, j] = limL
        qR_x[i, j] = limR
        bn = bx_pt[i, j]
        face = riemann === :hlld ?
            _rmhd_hlld_face(model, setindex(limL, bn, 6), setindex(limR, bn, 6), nx_vec) :
            _rmhd_hll_face(model, setindex(limL, bn, 6), setindex(limR, bn, 6), nx_vec)
        pt_fx[i, j] = (; face..., normal_field=bn)

        jm3, jm2, jm1, jp1, jp2 = mod1(j - 3, cells_y), mod1(j - 2, cells_y), mod1(j - 1, cells_y), mod1(j + 1, cells_y), mod1(j + 2, cells_y)
        rawLy, rawRy = _rmhd_weno5z_state_pair_nothrow(q_pt[i, jm3], q_pt[i, jm2], q_pt[i, jm1], q_pt[i, j], q_pt[i, jp1], q_pt[i, jp2], mode)
        limLy, _ = _rmhd_weno5z_limit_state_nothrow(model, q_pt[i, jm1], rawLy, mode)
        limRy, _ = _rmhd_weno5z_limit_state_nothrow(model, q_pt[i, j], rawRy, mode)
        qL_y[i, j] = limLy
        qR_y[i, j] = limRy
        bny = by_pt[i, j]
        facey = riemann === :hlld ?
            _rmhd_hlld_face(model, setindex(limLy, bny, 7), setindex(limRy, bny, 7), ny_vec) :
            _rmhd_hll_face(model, setindex(limLy, bny, 7), setindex(limRy, bny, 7), ny_vec)
        pt_fy[i, j] = (; facey..., normal_field=bny)
    end

    # 3. Smoothness-gated 6th-order transverse flux convolution (exact conservation).
    faces_x = Array{FaceT,2}(undef, cells_x, cells_y)
    faces_y = Array{FaceT,2}(undef, cells_x, cells_y)
    for j in 1:cells_y, i in 1:cells_x
        im1 = mod1(i - 1, cells_x)
        jm2, jm1, jp1, jp2 = mod1(j - 2, cells_y), mod1(j - 1, cells_y), mod1(j + 1, cells_y), mod1(j + 2, cells_y)
        ok_cx = smooth[im1, jm2] == Int8(1) && smooth[im1, jm1] == Int8(1) && smooth[im1, j] == Int8(1) && smooth[im1, jp1] == Int8(1) && smooth[im1, jp2] == Int8(1) &&
            smooth[i, jm2] == Int8(1) && smooth[i, jm1] == Int8(1) && smooth[i, j] == Int8(1) && smooth[i, jp1] == Int8(1) && smooth[i, jp2] == Int8(1)
        fx0 = pt_fx[i, j]
        avg_fx = ok_cx ? SVector{8,T}(ntuple(c -> _rmhd_conv6_1d(
            pt_fx[i, jm2].flux[c], pt_fx[i, jm1].flux[c], fx0.flux[c],
            pt_fx[i, jp1].flux[c], pt_fx[i, jp2].flux[c]), Val(8))) : fx0.flux
        faces_x[i, j] = (; flux=avg_fx, fx0.lower_speed, fx0.upper_speed, fx0.normal_field)

        im2, ip1, ip2 = mod1(i - 2, cells_x), mod1(i + 1, cells_x), mod1(i + 2, cells_x)
        ok_cy = smooth[im2, jm1] == Int8(1) && smooth[im1, jm1] == Int8(1) && smooth[i, jm1] == Int8(1) && smooth[ip1, jm1] == Int8(1) && smooth[ip2, jm1] == Int8(1) &&
            smooth[im2, j] == Int8(1) && smooth[im1, j] == Int8(1) && smooth[i, j] == Int8(1) && smooth[ip1, j] == Int8(1) && smooth[ip2, j] == Int8(1)
        fy0 = pt_fy[i, j]
        avg_fy = ok_cy ? SVector{8,T}(ntuple(c -> _rmhd_conv6_1d(
            pt_fy[im2, j].flux[c], pt_fy[im1, j].flux[c], fy0.flux[c],
            pt_fy[ip1, j].flux[c], pt_fy[ip2, j].flux[c]), Val(8))) : fy0.flux
        faces_y[i, j] = (; flux=avg_fy, fy0.lower_speed, fy0.upper_speed, fy0.normal_field)
    end

    # 4. Symmetric 5th-order corner WENO5-Z + UCT-HLL/HLLD edge electric field.
    edges = Array{NamedTuple{(:value, :rate),Tuple{T,T}},2}(undef, cells_x, cells_y)
    half = T(0.5)
    for j in 1:cells_y, i in 1:cells_x
        im3, im2, im1, ip1, ip2 = mod1(i - 3, cells_x), mod1(i - 2, cells_x), mod1(i - 1, cells_x), mod1(i + 1, cells_x), mod1(i + 2, cells_x)
        jm3, jm2, jm1, jp1, jp2 = mod1(j - 3, cells_y), mod1(j - 2, cells_y), mod1(j - 1, cells_y), mod1(j + 1, cells_y), mod1(j + 2, cells_y)

        bx_lo = _rmhd_weno5z_pt_right(bx_pt[i, jm3], bx_pt[i, jm2], bx_pt[i, jm1], bx_pt[i, j], bx_pt[i, jp1])
        bx_hi = _rmhd_weno5z_pt_left(bx_pt[i, jm2], bx_pt[i, jm1], bx_pt[i, j], bx_pt[i, jp1], bx_pt[i, jp2])
        by_lo = _rmhd_weno5z_pt_right(by_pt[im3, j], by_pt[im2, j], by_pt[im1, j], by_pt[i, j], by_pt[ip1, j])
        by_hi = _rmhd_weno5z_pt_left(by_pt[im2, j], by_pt[im1, j], by_pt[i, j], by_pt[ip1, j], by_pt[ip2, j])

        sw_xy, nw_xy = _rmhd_weno5z_state_pair_nothrow(qL_x[i, jm3], qL_x[i, jm2], qL_x[i, jm1], qL_x[i, j], qL_x[i, jp1], qL_x[i, jp2], mode)
        se_xy, ne_xy = _rmhd_weno5z_state_pair_nothrow(qR_x[i, jm3], qR_x[i, jm2], qR_x[i, jm1], qR_x[i, j], qR_x[i, jp1], qR_x[i, jp2], mode)
        sw_yx, se_yx = _rmhd_weno5z_state_pair_nothrow(qL_y[im3, j], qL_y[im2, j], qL_y[im1, j], qL_y[i, j], qL_y[ip1, j], qL_y[ip2, j], mode)
        nw_yx, ne_yx = _rmhd_weno5z_state_pair_nothrow(qR_y[im3, j], qR_y[im2, j], qR_y[im1, j], qR_y[i, j], qR_y[ip1, j], qR_y[ip2, j], mode)

        sw = half * (first(_rmhd_weno5z_limit_state_nothrow(model, q_pt[im1, jm1], sw_xy, mode)) +
                     first(_rmhd_weno5z_limit_state_nothrow(model, q_pt[im1, jm1], sw_yx, mode)))
        se = half * (first(_rmhd_weno5z_limit_state_nothrow(model, q_pt[i, jm1], se_xy, mode)) +
                     first(_rmhd_weno5z_limit_state_nothrow(model, q_pt[i, jm1], se_yx, mode)))
        nw = half * (first(_rmhd_weno5z_limit_state_nothrow(model, q_pt[im1, j], nw_xy, mode)) +
                     first(_rmhd_weno5z_limit_state_nothrow(model, q_pt[im1, j], nw_yx, mode)))
        ne = half * (first(_rmhd_weno5z_limit_state_nothrow(model, q_pt[i, j], ne_xy, mode)) +
                     first(_rmhd_weno5z_limit_state_nothrow(model, q_pt[i, j], ne_yx, mode)))

        corners = (
            setindex(setindex(sw, bx_lo, 6), by_lo, 7),
            setindex(setindex(se, bx_lo, 6), by_hi, 7),
            setindex(setindex(nw, bx_hi, 6), by_lo, 7),
            setindex(setindex(ne, bx_hi, 6), by_hi, 7),
        )
        value, sx_rate, sy_rate = riemann === :hlld ?
            _uct_hlld_electric(model, corners, pt_fx[i, jm1], pt_fx[i, j], pt_fy[im1, j], pt_fy[i, j], by_hi - by_lo, bx_hi - bx_lo, Val(1), Val(2)) :
            _uct_hll_electric(model, corners, pt_fx[i, jm1], pt_fx[i, j], pt_fy[im1, j], pt_fy[i, j], by_hi - by_lo, bx_hi - bx_lo, Val(1), Val(2))
        edges[i, j] = (; value, rate=sx_rate / dx + sy_rate / dy)
    end
    return (; faces_x, faces_y, edges)
end

# Shared periodic face/edge assembly. Each face is solved once. Its flux is
# used for transport and its normal field and wave bounds are used by UCT.
function _rmhd_planar_face_edges(
    model::GammaLawRMHD{T},
    primitive,
    x_flux,
    y_flux,
    areas,
    spacing,
    order;
    riemann::Symbol=:hll,
    velocity_reconstruction::Symbol=:velocity,
    cell_conservative=nothing,
) where {T}
    (riemann === :hll || riemann === :hlld) || throw(ArgumentError("unsupported RMHD Riemann solver: $riemann"))
    _rmhd_validate_velocity_reconstruction(velocity_reconstruction)
    if order == 5
        return _rmhd_planar_face_edges_weno5(
            model, primitive, x_flux, y_flux, areas, spacing;
            riemann, velocity_reconstruction, cell_conservative,
        )
    end
    cells_x, cells_y = size(primitive)
    reconstruction = _ct_reconstruction(model, primitive, x_flux, y_flux, areas, order; velocity_reconstruction)
    recon_mode = velocity_reconstruction === :four_velocity ? Val(:four_velocity) : Val(:velocity)
    half = T(0.5)
    function face_result(horizontal, vertical, direction)
        if direction == 1
            normal = SVector{3,T}(1, 0, 0)
            previous = mod1(horizontal - 1, cells_x)
            left = _rmhd_reconstruct_primitive_nothrow(primitive[previous, vertical], half * reconstruction.slope_x[previous, vertical], recon_mode)
            right = _rmhd_reconstruct_primitive_nothrow(primitive[horizontal, vertical], -half * reconstruction.slope_x[horizontal, vertical], recon_mode)
            magnetic = x_flux[horizontal, vertical] / areas[1]
        else
            normal = SVector{3,T}(0, 1, 0)
            previous = mod1(vertical - 1, cells_y)
            left = _rmhd_reconstruct_primitive_nothrow(primitive[horizontal, previous], half * reconstruction.slope_y[horizontal, previous], recon_mode)
            right = _rmhd_reconstruct_primitive_nothrow(primitive[horizontal, vertical], -half * reconstruction.slope_y[horizontal, vertical], recon_mode)
            magnetic = y_flux[horizontal, vertical] / areas[2]
        end
        left_n = setindex(left, magnetic, 5 + direction)
        right_n = setindex(right, magnetic, 5 + direction)
        face = riemann === :hlld ?
            _rmhd_hlld_face(model, left_n, right_n, normal) :
            _rmhd_hll_face(model, left_n, right_n, normal)
        return (; face..., normal_field=magnetic)
    end
    faces_x = [face_result(horizontal, vertical, 1) for horizontal in 1:cells_x, vertical in 1:cells_y]
    faces_y = [face_result(horizontal, vertical, 2) for horizontal in 1:cells_x, vertical in 1:cells_y]
    edges = [_uct_edge_electric(model, primitive, reconstruction, faces_x, faces_y, spacing, horizontal, vertical;
        riemann, velocity_reconstruction) for horizontal in 1:cells_x, vertical in 1:cells_y]
    return (; faces_x, faces_y, edges)
end
