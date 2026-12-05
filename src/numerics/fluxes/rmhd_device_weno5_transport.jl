# Backend-agnostic GPU (CUDA & ROCm) WENO5-Z + 6th-order smoothness-gated
# deconvolution/convolution + convex positivity-preserving limiting transport.
# Split into lightweight low-register kernels to guarantee zero PTX bloat and
# local_mem <= 256 B across 1D/2D/3D HLL and HLLD.

struct RMHDDeviceWENO5Scratch{QP,SM,BP,FL,TF,EC,EB,EP,EPA,ER,EO}
    q_pt::QP
    smooth::SM
    b_pt::BP
    face_L::FL
    face_R::FL
    theta_face::TF
    c1::EC
    c2::EC
    c3::EC
    c4::EC
    edge_b::EB
    edge_pt::EP
    edge_pairs::EPA
    edge_rates::ER
    edge_ok::EO
end

function _allocate_rmhd_device_weno5_scratch!(lease, ::Type{T}, cells::NTuple{3,Int},
    padded::NTuple{3,Int}, face_dims::NTuple{3,Int}, ::Val{D}) where {T,D}
    q_pt = _rmhd_device_buffer!(lease, SVector{8,T}, padded)
    smooth = _rmhd_device_buffer!(lease, Int8, padded)
    b_pt = ntuple(_ -> _rmhd_device_buffer!(lease, T, face_dims), Val(D))
    face_L = ntuple(_ -> _rmhd_device_buffer!(lease, SVector{8,T}, padded), Val(D))
    face_R = ntuple(_ -> _rmhd_device_buffer!(lease, SVector{8,T}, padded), Val(D))
    theta_face = ntuple(_ -> _rmhd_device_buffer!(lease, SVector{2,T}, padded), Val(D))
    if D == 1
        d1 = (1, 1, 1)
        c1 = _rmhd_device_buffer!(lease, SVector{8,T}, d1)
        c2 = _rmhd_device_buffer!(lease, SVector{8,T}, d1)
        c3 = _rmhd_device_buffer!(lease, SVector{8,T}, d1)
        c4 = _rmhd_device_buffer!(lease, SVector{8,T}, d1)
        edge_b = _rmhd_device_buffer!(lease, SVector{4,T}, d1)
        edge_pt = _rmhd_device_buffer!(lease, T, (cells[1] + 1, 1, 1))
        edge_pairs = _rmhd_device_buffer!(lease, T, (1, 1, 1, 1))
        edge_rates = ()
        edge_ok = _rmhd_device_buffer!(lease, Int8, d1)
    else
        c1 = _rmhd_device_buffer!(lease, SVector{8,T}, padded)
        c2 = _rmhd_device_buffer!(lease, SVector{8,T}, padded)
        c3 = _rmhd_device_buffer!(lease, SVector{8,T}, padded)
        c4 = _rmhd_device_buffer!(lease, SVector{8,T}, padded)
        edge_b = _rmhd_device_buffer!(lease, SVector{4,T}, padded)
        edge_pt = _rmhd_device_buffer!(lease, T, padded)
        edge_shape = ntuple(d -> d <= D ? cells[d] + 1 : 1, 3)
        pair_shape = D == 3 ? padded : edge_shape
        edge_pairs = _rmhd_device_buffer!(lease, T, (pair_shape..., 4))
        edge_rates = ntuple(_ -> _rmhd_device_buffer!(lease, T, edge_shape), Val(D))
        edge_ok = _rmhd_device_buffer!(lease, Int8, edge_shape)
    end
    return RMHDDeviceWENO5Scratch(
        q_pt, smooth, b_pt, face_L, face_R, theta_face,
        c1, c2, c3, c4, edge_b, edge_pt, edge_pairs, edge_rates, edge_ok)
end

function _rmhd_device_w5_smooth_kernel!(
    smooth, status, q_avg,
    cells::NTuple{3,Int}, padded::NTuple{3,Int}, wrap::NTuple{3,Bool},
    extent::NTuple{3,Int}, ::Val{D},
) where {D}
    loc = _rmhd_device_index(extent)
    loc === nothing && return
    if loc == CartesianIndex(1, 1, 1)
        @inbounds status[1] = Int32(0)
    end
    i = D >= 1 ? Int(loc[1]) : NG + 1
    j = D >= 2 ? Int(loc[2]) : NG + 1
    k = D == 3 ? Int(loc[3]) : NG + 1
    @inbounds smooth[i, j, k] = _rmhd_w5_smooth_cell(q_avg, i, j, k, cells, padded, wrap, Val(D))
    return
end

function _rmhd_device_w5_b_deconv_kernel!(
    b_pt_a, phi_a, smooth, area_a::T,
    cells::NTuple{3,Int}, padded::NTuple{3,Int}, wrap::NTuple{3,Bool},
    extent::NTuple{3,Int}, ::Val{A}, ::Val{D},
) where {T,A,D}
    loc = _rmhd_device_index(extent)
    loc === nothing && return
    i = (A == 1 || D >= 1) ? Int(loc[1]) : NG + 1
    j = (A == 2 || D >= 2) ? Int(loc[2]) : NG + 1
    k = (A == 3 || D == 3) ? Int(loc[3]) : NG + 1
    @inbounds b_pt_a[i, j, k] = _rmhd_w5_face_deconv_point(
        phi_a, smooth, area_a, i, j, k, cells, padded, wrap, Val(A), Val(D))
    return
end

function _rmhd_device_w5_q_deconv_kernel!(
    q_pt, smooth, U, q_avg, faces, b_pt,
    model::RelativisticHydro.GammaLawRMHD{T},
    inv_areas::NTuple{3,T},
    cells::NTuple{3,Int}, padded::NTuple{3,Int}, face_dims::NTuple{3,Int},
    wrap::NTuple{3,Bool}, extent::NTuple{3,Int}, ::Val{D},
) where {T,D}
    loc = _rmhd_device_index(extent)
    loc === nothing && return
    i = D >= 1 ? Int(loc[1]) : NG + 1
    j = D >= 2 ? Int(loc[2]) : NG + 1
    k = D == 3 ? Int(loc[3]) : NG + 1
    idx = CartesianIndex(i, j, k)
    q_cell = SVector{8,T}(ntuple(c -> @inbounds(q_avg[i, j, k, c]), Val(8)))
    if @inbounds smooth[idx] == Int8(0)
        @inbounds q_pt[idx] = q_cell
        return
    end
    u_pt = SVector{5,T}(ntuple(c -> _rmhd_w5_deconv_u_component(
        U, i, j, k, c, cells, padded, wrap, Val(D)), Val(5)))
    bx_c = _rmhd_w5_face_to_cell_b(b_pt[1], i, j, k, cells, face_dims, wrap, Val(1))
    by_c = D >= 2 ?
        _rmhd_w5_face_to_cell_b(b_pt[2], i, j, k, cells, face_dims, wrap, Val(2)) :
        _rmhd_w5_deconv_scalar3d(faces[2], i, j, k, cells, padded, wrap, Val(1)) * inv_areas[2]
    bz_c = D == 3 ?
        _rmhd_w5_face_to_cell_b(b_pt[3], i, j, k, cells, face_dims, wrap, Val(3)) :
        _rmhd_w5_deconv_scalar3d(faces[3], i, j, k, cells, padded, wrap, Val(D)) * inv_areas[3]
    qp, sm = RelativisticHydro._rmhd_deconv_cell_nothrow(
        model, q_cell, u_pt, SVector{3,T}(bx_c, by_c, bz_c),
        q_cell[1], q_cell[1], q_cell[5], q_cell[5])
    @inbounds begin
        q_pt[idx] = qp
        smooth[idx] = sm
    end
    return
end

function _rmhd_device_w5_face_recon_kernel!(
    face_L_a, face_R_a, theta_face_a,
    model::RelativisticHydro.GammaLawRMHD{T},
    q_pt, origin_shift::CartesianIndex{3}, extent::NTuple{3,Int},
    ::Val{A}, ::Val{M},
) where {T,A,M}
    loc = _rmhd_device_index(extent)
    loc === nothing && return
    p = loc + origin_shift
    sa = _rmhd_w5_step(A)
    @inbounds begin
        s1 = q_pt[p - 3 * sa]
        s2 = q_pt[p - 2 * sa]
        s3 = q_pt[p - sa]
        s4 = q_pt[p]
        s5 = q_pt[p + sa]
        s6 = q_pt[p + 2 * sa]
    end
    rawL, rawR = RelativisticHydro._rmhd_weno5z_state_pair_nothrow(s1, s2, s3, s4, s5, s6, Val(M))
    limL, thL = RelativisticHydro._rmhd_weno5z_limit_state_nothrow(model, s3, rawL, Val(M))
    limR, thR = RelativisticHydro._rmhd_weno5z_limit_state_nothrow(model, s4, rawR, Val(M))
    @inbounds begin
        face_L_a[p] = limL
        face_R_a[p] = limR
        theta_face_a[p] = SVector{2,T}(thL, thR)
    end
    return
end

function _rmhd_device_w5_collect_theta_kernel!(theta, theta_face, cells::NTuple{3,Int}, ::Val{D}) where {D}
    loc = _rmhd_device_index(cells)
    loc === nothing && return
    p = loc + CartesianIndex(NG, NG, NG)
    @inbounds begin
        th = min(theta_face[1][p][2], theta_face[1][p + CartesianIndex(1, 0, 0)][1])
        if D >= 2
            th = min(th, theta_face[2][p][2], theta_face[2][p + CartesianIndex(0, 1, 0)][1])
        end
        if D == 3
            th = min(th, theta_face[3][p][2], theta_face[3][p + CartesianIndex(0, 0, 1)][1])
        end
        theta[loc] = th
    end
    return
end

function _rmhd_device_w5_face_riemann_kernel!(
    cache_a, model::RelativisticHydro.GammaLawRMHD{T},
    face_L_a, face_R_a, b_pt_a,
    origin_shift::CartesianIndex{3}, extent::NTuple{3,Int},
    axis::Val{A}, riemann::Val{R},
) where {T,A,R}
    loc = _rmhd_device_index(extent)
    loc === nothing && return
    p = loc + origin_shift
    bn = @inbounds b_pt_a[p]
    if !isfinite(bn)
        @inbounds cache_a[p] = _rmhd_device_nan_face(T)
        return
    end
    left = setindex(@inbounds(face_L_a[p]), bn, 5 + A)
    right = setindex(@inbounds(face_R_a[p]), bn, 5 + A)
    face = _rmhd_device_axis_face_riemann(model, left, right, axis, riemann)
    @inbounds cache_a[p] = (; face..., normal_field=bn)
    return
end

# Shock-localized low-beta (smooth == 0 && 2p/B^2 < 0.05) HLL positivity overwrite pass
# for HLLD faces; kept separate from the HLLD kernel for minimal register / local_mem usage.
function _rmhd_device_w5_face_lowbeta_hll_kernel!(
    cache_a, model::RelativisticHydro.GammaLawRMHD{T},
    face_L_a, face_R_a, b_pt_a, smooth,
    origin_shift::CartesianIndex{3}, extent::NTuple{3,Int},
    axis::Val{A},
) where {T,A}
    loc = _rmhd_device_index(extent)
    loc === nothing && return
    p = loc + origin_shift
    sa = _rmhd_w5_step(A)
    (@inbounds(smooth[p - sa]) == Int8(0) || @inbounds(smooth[p]) == Int8(0)) || return
    bn = @inbounds b_pt_a[p]
    isfinite(bn) || return
    left = setindex(@inbounds(face_L_a[p]), bn, 5 + A)
    right = setindex(@inbounds(face_R_a[p]), bn, 5 + A)
    (_rmhd_w5_is_low_beta(left) || _rmhd_w5_is_low_beta(right)) || return
    face = _rmhd_device_axis_face_riemann(model, left, right, axis, Val(:hll))
    @inbounds cache_a[p] = (; face..., normal_field=bn)
    return
end

@inline function _rmhd_device_w5_conv_flux_2d(
    cache_a, smooth, p::CartesianIndex{3}, pL::CartesianIndex{3}, ::Val{A}, ::Type{T},
) where {A,T}
    st = _rmhd_w5_step(3 - A)
    @inbounds ok = smooth[pL - 2 * st] == Int8(1) && smooth[pL - st] == Int8(1) && smooth[pL] == Int8(1) &&
        smooth[pL + st] == Int8(1) && smooth[pL + 2 * st] == Int8(1) &&
        smooth[p - 2 * st] == Int8(1) && smooth[p - st] == Int8(1) && smooth[p] == Int8(1) &&
        smooth[p + st] == Int8(1) && smooth[p + 2 * st] == Int8(1)
    if ok
        @inbounds begin
            fm2 = cache_a[p - 2 * st].flux
            fm1 = cache_a[p - st].flux
            fc = cache_a[p].flux
            fp1 = cache_a[p + st].flux
            fp2 = cache_a[p + 2 * st].flux
        end
        return -(T(17) / T(5760)) * (fm2 + fp2) + (T(77) / T(1440)) * (fm1 + fp1) + (T(863) / T(960)) * fc
    end
    return @inbounds cache_a[p].flux
end

@inline function _rmhd_device_w5_conv_flux_3d(
    cache_a, smooth, p::CartesianIndex{3}, pL::CartesianIndex{3}, ::Val{A}, ::Type{T},
) where {A,T}
    s1 = _rmhd_w5_step(mod1(A + 1, 3))
    s2 = _rmhd_w5_step(mod1(A + 2, 3))
    @inbounds ok =
        smooth[pL] == Int8(1) && smooth[pL - 2 * s1] == Int8(1) && smooth[pL - s1] == Int8(1) &&
        smooth[pL + s1] == Int8(1) && smooth[pL + 2 * s1] == Int8(1) &&
        smooth[pL - 2 * s2] == Int8(1) && smooth[pL - s2] == Int8(1) &&
        smooth[pL + s2] == Int8(1) && smooth[pL + 2 * s2] == Int8(1) &&
        smooth[pL - s1 - s2] == Int8(1) && smooth[pL + s1 - s2] == Int8(1) &&
        smooth[pL - s1 + s2] == Int8(1) && smooth[pL + s1 + s2] == Int8(1) &&
        smooth[p] == Int8(1) && smooth[p - 2 * s1] == Int8(1) && smooth[p - s1] == Int8(1) &&
        smooth[p + s1] == Int8(1) && smooth[p + 2 * s1] == Int8(1) &&
        smooth[p - 2 * s2] == Int8(1) && smooth[p - s2] == Int8(1) &&
        smooth[p + s2] == Int8(1) && smooth[p + 2 * s2] == Int8(1) &&
        smooth[p - s1 - s2] == Int8(1) && smooth[p + s1 - s2] == Int8(1) &&
        smooth[p - s1 + s2] == Int8(1) && smooth[p + s1 + s2] == Int8(1)
    if ok
        fc = @inbounds cache_a[p].flux
        fm11 = @inbounds cache_a[p - s1].flux
        fp11 = @inbounds cache_a[p + s1].flux
        d2_1 = fm11 - T(2) * fc + fp11
        d4_1 = @inbounds(cache_a[p - 2 * s1].flux) - T(4) * fm11 + T(6) * fc - T(4) * fp11 + @inbounds(cache_a[p + 2 * s1].flux)
        acc = fc + d2_1 / T(24) - (T(17) / T(5760)) * d4_1 - (T(2) / T(576)) * d2_1
        fm12 = @inbounds cache_a[p - s2].flux
        fp12 = @inbounds cache_a[p + s2].flux
        d2_2 = fm12 - T(2) * fc + fp12
        d4_2 = @inbounds(cache_a[p - 2 * s2].flux) - T(4) * fm12 + T(6) * fc - T(4) * fp12 + @inbounds(cache_a[p + 2 * s2].flux)
        acc = acc + d2_2 / T(24) - (T(17) / T(5760)) * d4_2 +
            (@inbounds(cache_a[p - s1 - s2].flux) - T(2) * fm12 + @inbounds(cache_a[p + s1 - s2].flux) +
             @inbounds(cache_a[p - s1 + s2].flux) - T(2) * fp12 + @inbounds(cache_a[p + s1 + s2].flux)) / T(576)
        return acc
    end
    return @inbounds cache_a[p].flux
end

function _rmhd_device_w5_conv_flux_kernel!(
    flux_out, cache_a, smooth, status, area_a::T,
    extent::NTuple{3,Int}, ::Val{A}, ::Val{D},
) where {T,A,D}
    loc = _rmhd_device_index(extent)
    loc === nothing && return
    p = loc + CartesianIndex(NG, NG, NG)
    pL = p - _rmhd_w5_step(A)
    flux_vec = D == 2 ?
        _rmhd_device_w5_conv_flux_2d(cache_a, smooth, p, pL, Val(A), T) :
        _rmhd_device_w5_conv_flux_3d(cache_a, smooth, p, pL, Val(A), T)
    value = flux_vec * area_a
    all(isfinite, value) || (@inbounds status[1] = Int32(1))
    _rmhd_device_store_flux!(flux_out, value, loc, Val(A))
    return
end

# 1D WENO5-Z split line-flux kernels:
# (a) 1 axis Riemann solve per x-face thread (low register count, local_mem <= 256 B)
function _rmhd_device_w5_line_flux_x_kernel!(
    flux1, edges, rate_x, model::RelativisticHydro.GammaLawRMHD{T},
    face_L_1, face_R_1, phi1, area_x::T, spacing::NTuple{3,T},
    extent_x::NTuple{3,Int}, riemann::Val{R},
) where {T,R}
    i = _rmhd_device_index(extent_x)
    i === nothing && return
    p = i + CartesianIndex(NG, NG, NG)
    left = @inbounds face_L_1[p]
    right = @inbounds face_R_1[p]
    phi_val = @inbounds phi1[p]
    nan8 = RelativisticHydro._rmhd_nan_svector(SVector{8,T})
    bn = (isfinite(area_x) && area_x > zero(T) && isfinite(phi_val)) ? (phi_val / area_x) : T(NaN)
    if !isfinite(bn)
        _rmhd_device_store_flux!(flux1, nan8, i, Val(1))
        @inbounds begin
            edges[1][i] = zero(T)
            edges[2][i] = T(NaN)
            edges[3][i] = T(NaN)
            rate_x[i] = T(NaN)
        end
        return
    end
    left_f = setindex(left, bn, 6)
    right_f = setindex(right, bn, 6)
    face = _rmhd_device_axis_face_riemann(model, left_f, right_f, Val(1), riemann)
    total = face.flux * area_x
    normal_emf = ((left_f[4] * left_f[7] - left_f[3] * left_f[8]) +
                  (right_f[4] * right_f[7] - right_f[3] * right_f[8])) / T(2)
    emf2 = T(NaN)
    emf3 = T(NaN)
    if all(isfinite, total) && isfinite(normal_emf) && isfinite(face.lower_speed) && isfinite(face.upper_speed)
        emf2 = ct_project_face_flux_to_edge_emf(total[6], total[7], total[8],
            one(T), zero(T), zero(T), zero(T), one(T), zero(T), area_x, normal_emf) * spacing[2]
        emf3 = ct_project_face_flux_to_edge_emf(total[6], total[7], total[8],
            one(T), zero(T), zero(T), zero(T), zero(T), one(T), area_x, normal_emf) * spacing[3]
    end
    _rmhd_device_store_flux!(flux1, total, i, Val(1))
    ok = all(isfinite, total) && isfinite(emf2) && isfinite(emf3)
    rate = ok ? _rmhd_nan_max(-face.lower_speed, face.upper_speed) / spacing[1] : T(NaN)
    @inbounds begin
        edges[1][i] = zero(T)
        edges[2][i] = emf2
        edges[3][i] = emf3
        rate_x[i] = rate
    end
    return
end

# (b) 1D identical-state transverse fluxes (physical_flux, zero Riemann solves) + rate reduction
function _rmhd_device_w5_line_transverse_kernel!(
    flux2, flux3, rate1, rate_x, model::RelativisticHydro.GammaLawRMHD{T},
    q_pt, phi2, phi3, area_y::T, area_z::T,
    cells::NTuple{3,Int}, apply_hi_x::Bool,
) where {T}
    i = _rmhd_device_index(cells)
    i === nothing && return
    p = i + CartesianIndex(NG, NG, NG)
    q = @inbounds q_pt[p]
    nan8 = RelativisticHydro._rmhd_nan_svector(SVector{8,T})
    by = (isfinite(area_y) && area_y > zero(T) && isfinite(@inbounds(phi2[p]))) ? (@inbounds(phi2[p]) / area_y) : T(NaN)
    bz = (isfinite(area_z) && area_z > zero(T) && isfinite(@inbounds(phi3[p]))) ? (@inbounds(phi3[p]) / area_z) : T(NaN)
    fy = isfinite(by) ? RelativisticHydro._rmhd_physical_flux_nothrow(model, setindex(q, by, 7), SVector{3,T}(0, 1, 0)) * area_y : nan8
    fz = isfinite(bz) ? RelativisticHydro._rmhd_physical_flux_nothrow(model, setindex(q, bz, 8), SVector{3,T}(0, 0, 1)) * area_z : nan8
    _rmhd_device_store_flux!(flux2, fy, i, Val(2))
    _rmhd_device_store_flux!(flux3, fz, i, Val(3))
    rate = @inbounds rate_x[i]
    if apply_hi_x && i[1] == cells[1]
        rate = _rmhd_nan_max(rate, @inbounds(rate_x[i + CartesianIndex(1, 0, 0)]))
    end
    ok = all(isfinite, fy) && all(isfinite, fz) && isfinite(rate)
    @inbounds rate1[i] = ok ? rate : T(NaN)
    return
end

# Sequential one-corner WENO5-Z helper to minimize GPU register pressure.
@inline function _rmhd_device_w5_one_corner(
    model::RelativisticHydro.GammaLawRMHD{T},
    q_cell::SVector{8,T},
    face_j, face_k, p::CartesianIndex{3}, sj::CartesianIndex{3}, sk::CartesianIndex{3},
    is_right_j::Bool, is_right_k::Bool,
    bj::T, bk::T, ::Val{J}, ::Val{K}, mode::Val{M},
) where {T,J,K,M}
    raw_jk = if is_right_k
        @inbounds RelativisticHydro._rmhd_weno5z_state_right_nothrow(
            face_j[p - 3 * sk], face_j[p - 2 * sk], face_j[p - sk], face_j[p], face_j[p + sk], mode)
    else
        @inbounds RelativisticHydro._rmhd_weno5z_state_left_nothrow(
            face_j[p - 2 * sk], face_j[p - sk], face_j[p], face_j[p + sk], face_j[p + 2 * sk], mode)
    end
    raw_kj = if is_right_j
        @inbounds RelativisticHydro._rmhd_weno5z_state_right_nothrow(
            face_k[p - 3 * sj], face_k[p - 2 * sj], face_k[p - sj], face_k[p], face_k[p + sj], mode)
    else
        @inbounds RelativisticHydro._rmhd_weno5z_state_left_nothrow(
            face_k[p - 2 * sj], face_k[p - sj], face_k[p], face_k[p + sj], face_k[p + 2 * sj], mode)
    end
    l1, _ = RelativisticHydro._rmhd_weno5z_limit_state_nothrow(model, q_cell, raw_jk, mode)
    l2, _ = RelativisticHydro._rmhd_weno5z_limit_state_nothrow(model, q_cell, raw_kj, mode)
    q_avg = T(0.5) * (l1 + l2)
    return setindex(setindex(q_avg, bj, 5 + J), bk, 5 + K)
end

function _rmhd_device_w5_edge_corners_kernel!(
    c1, c2, c3, c4, edge_b,
    model::RelativisticHydro.GammaLawRMHD{T},
    q_pt, face_L_j, face_R_j, face_L_k, face_R_k, b_pt_j, b_pt_k,
    origin_shift::CartesianIndex{3}, extent::NTuple{3,Int},
    ::Val{J}, ::Val{K}, mode::Val{M},
) where {T,J,K,M}
    loc = _rmhd_device_index(extent)
    loc === nothing && return
    p = loc + origin_shift
    sj = _rmhd_w5_step(J)
    sk = _rmhd_w5_step(K)
    @inbounds begin
        bj_lo = RelativisticHydro._rmhd_weno5z_pt_right(
            b_pt_j[p - 3 * sk], b_pt_j[p - 2 * sk], b_pt_j[p - sk], b_pt_j[p], b_pt_j[p + sk])
        bj_hi = RelativisticHydro._rmhd_weno5z_pt_left(
            b_pt_j[p - 2 * sk], b_pt_j[p - sk], b_pt_j[p], b_pt_j[p + sk], b_pt_j[p + 2 * sk])
        bk_lo = RelativisticHydro._rmhd_weno5z_pt_right(
            b_pt_k[p - 3 * sj], b_pt_k[p - 2 * sj], b_pt_k[p - sj], b_pt_k[p], b_pt_k[p + sj])
        bk_hi = RelativisticHydro._rmhd_weno5z_pt_left(
            b_pt_k[p - 2 * sj], b_pt_k[p - sj], b_pt_k[p], b_pt_k[p + sj], b_pt_k[p + 2 * sj])
        edge_b[p] = SVector{4,T}(bj_lo, bj_hi, bk_lo, bk_hi)
    end
    @inbounds c1[p] = _rmhd_device_w5_one_corner(
        model, q_pt[p - sj - sk], face_L_j, face_L_k, p, sj, sk, true, true, bj_lo, bk_lo, Val(J), Val(K), mode)
    @inbounds c2[p] = _rmhd_device_w5_one_corner(
        model, q_pt[p - sk], face_R_j, face_L_k, p, sj, sk, false, true, bj_lo, bk_hi, Val(J), Val(K), mode)
    @inbounds c3[p] = _rmhd_device_w5_one_corner(
        model, q_pt[p - sj], face_L_j, face_R_k, p, sj, sk, true, false, bj_hi, bk_lo, Val(J), Val(K), mode)
    @inbounds c4[p] = _rmhd_device_w5_one_corner(
        model, q_pt[p], face_R_j, face_R_k, p, sj, sk, false, false, bj_hi, bk_hi, Val(J), Val(K), mode)
    return
end

function _rmhd_device_w5_edge_uct_hll_kernel!(
    edge_pt, edge_ok, rate_j, rate_k,
    model::RelativisticHydro.GammaLawRMHD{T},
    c1, c2, c3, c4, edge_b, face_j, face_k,
    origin_shift::CartesianIndex{3}, extent::NTuple{3,Int},
    cells::NTuple{3,Int}, apply_hi_a::Bool, ::Val{A}, ::Val{D},
) where {T,A,D}
    loc = _rmhd_device_index(extent)
    loc === nothing && return
    p = loc + origin_shift
    J = mod1(A + 1, 3)
    K = mod1(A + 2, 3)
    sj = _rmhd_w5_step(J)
    sk = _rmhd_w5_step(K)
    @inbounds begin
        eb = edge_b[p]
        corners = (c1[p], c2[p], c3[p], c4[p])
        j_bottom = face_j[p - sk]
        j_top = face_j[p]
        k_left = face_k[p - sj]
        k_right = face_k[p]
    end
    val, s_j, s_k = RelativisticHydro._uct_hll_electric_nothrow(
        model, corners, j_bottom, j_top, k_left, k_right, eb[4] - eb[3], eb[2] - eb[1], Val(J), Val(K))
    @inbounds edge_pt[p] = val
    in_owned_a = D == 2 ? true : (NG < p[A] <= NG + cells[A] + Int(apply_hi_a))
    if in_owned_a
        out_idx = p - CartesianIndex(NG, NG, NG)
        ok = isfinite(val) && isfinite(s_j) && isfinite(s_k)
        @inbounds begin
            if D == 2
                edge_ok[out_idx] = ok ? Int8(1) : Int8(0)
                rate_j[out_idx] = s_j
                rate_k[out_idx] = s_k
            elseif A == 1
                edge_ok[out_idx] = ok ? Int8(1) : Int8(0)
                rate_j[out_idx] = s_j
                rate_k[out_idx] = s_k
            elseif A == 2
                edge_ok[out_idx] = (edge_ok[out_idx] == Int8(1) && ok) ? Int8(1) : Int8(0)
                rate_k[out_idx] = s_k
                rate_j[out_idx] = _rmhd_nan_max(rate_j[out_idx], s_j)
            else
                edge_ok[out_idx] = (edge_ok[out_idx] == Int8(1) && ok) ? Int8(1) : Int8(0)
                rate_j[out_idx] = _rmhd_nan_max(rate_j[out_idx], s_j)
                rate_k[out_idx] = _rmhd_nan_max(rate_k[out_idx], s_k)
            end
        end
    end
    return
end

function _rmhd_device_w5_edge_hlld_pair_kernel!(
    edge_pairs,
    model::RelativisticHydro.GammaLawRMHD{T},
    c1, c2, c3, c4,
    origin_shift::CartesianIndex{3}, extent::NTuple{3,Int},
    bz_one::Int32, ::Val{A}, ::Val{DirSlot},
) where {T,A,DirSlot}
    sub_pair = (blockIdx().z - Int32(1)) ÷ bz_one
    bz = (blockIdx().z - Int32(1)) % bz_one + Int32(1)
    ix = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    iy = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    iz = (bz - Int32(1)) * blockDim().z + threadIdx().z
    (ix > extent[1] || iy > extent[2] || iz > extent[3]) && return
    p = CartesianIndex(Int(ix), Int(iy), Int(iz)) + origin_shift
    J = mod1(A + 1, 3)
    K = mod1(A + 2, 3)
    if DirSlot == 1
        sL, sR = sub_pair == Int32(0) ? (@inbounds(c1[p]), @inbounds(c2[p])) : (@inbounds(c3[p]), @inbounds(c4[p]))
        val = -RelativisticHydro._rmhd_hlld_axis_induction_nothrow(model, sL, sR, Val(J), Val(K))
        @inbounds edge_pairs[ix, iy, iz, sub_pair == Int32(0) ? 1 : 2] = val
    else
        sL, sR = sub_pair == Int32(0) ? (@inbounds(c1[p]), @inbounds(c3[p])) : (@inbounds(c2[p]), @inbounds(c4[p]))
        val = RelativisticHydro._rmhd_hlld_axis_induction_nothrow(model, sL, sR, Val(K), Val(J))
        @inbounds edge_pairs[ix, iy, iz, sub_pair == Int32(0) ? 3 : 4] = val
    end
    return
end

function _rmhd_device_w5_edge_hlld_combine_kernel!(
    edge_pt, edge_ok, rate_j, rate_k, edge_pairs,
    model::RelativisticHydro.GammaLawRMHD{T},
    c1, c2, c3, c4, edge_b, face_j, face_k, smooth,
    origin_shift::CartesianIndex{3}, extent::NTuple{3,Int},
    cells::NTuple{3,Int}, apply_hi_a::Bool, ::Val{A}, ::Val{D},
) where {T,A,D}
    loc = _rmhd_device_index(extent)
    loc === nothing && return
    ix, iy, iz = Tuple(loc)
    p = loc + origin_shift
    J = mod1(A + 1, 3)
    K = mod1(A + 2, 3)
    sj = _rmhd_w5_step(J)
    sk = _rmhd_w5_step(K)
    @inbounds begin
        eb = edge_b[p]
        q1 = c1[p]; q2 = c2[p]; q3 = c3[p]; q4 = c4[p]
        j_bottom = face_j[p - sk]
        j_top = face_j[p]
        k_left = face_k[p - sj]
        k_right = face_k[p]
        exB = edge_pairs[ix, iy, iz, 1]
        exT = edge_pairs[ix, iy, iz, 2]
        eyL = edge_pairs[ix, iy, iz, 3]
        eyR = edge_pairs[ix, iy, iz, 4]
        non_smooth = smooth[p - sj - sk] == Int8(0) || smooth[p - sk] == Int8(0) ||
            smooth[p - sj] == Int8(0) || smooth[p] == Int8(0)
    end
    corners = (q1, q2, q3, q4)
    pj, nj, pk, nk = RelativisticHydro._uct_wave_speeds_nothrow(model, corners, j_bottom, j_top, k_left, k_right, Val(J), Val(K))
    jump_j = eb[2] - eb[1]
    jump_k = eb[4] - eb[3]
    electric = (
        q1[1 + K] * q1[5 + J] - q1[1 + J] * q1[5 + K],
        q2[1 + K] * q2[5 + J] - q2[1 + J] * q2[5 + K],
        q3[1 + K] * q3[5 + J] - q3[1 + J] * q3[5 + K],
        q4[1 + K] * q4[5 + J] - q4[1 + J] * q4[5 + K],
    )
    val = T(NaN); s_j = T(NaN); s_k = T(NaN)
    hll_fb = non_smooth && (_rmhd_w5_is_low_beta(q1) || _rmhd_w5_is_low_beta(q2) ||
        _rmhd_w5_is_low_beta(q3) || _rmhd_w5_is_low_beta(q4))
    if isfinite(pj) && isfinite(nj) && isfinite(pk) && isfinite(nk) &&
       isfinite(jump_j) && isfinite(jump_k) && pj + nj >= zero(T) && pk + nk >= zero(T) &&
       all(isfinite, electric)
        if hll_fb
            val, s_j, s_k = RelativisticHydro._uct_hll_combine(pj, nj, pk, nk, electric, jump_k, jump_j)
        elseif isfinite(exB) && isfinite(exT) && isfinite(eyL) && isfinite(eyR)
            val, s_j, s_k = RelativisticHydro._uct_hlld_combine(pj, nj, pk, nk, electric, exB, exT, eyL, eyR)
        end
    end
    @inbounds edge_pt[p] = val
    in_owned_a = D == 2 ? true : (NG < p[A] <= NG + cells[A] + Int(apply_hi_a))
    if in_owned_a
        out_idx = p - CartesianIndex(NG, NG, NG)
        ok = isfinite(val) && isfinite(s_j) && isfinite(s_k)
        @inbounds begin
            if D == 2
                edge_ok[out_idx] = ok ? Int8(1) : Int8(0)
                rate_j[out_idx] = s_j
                rate_k[out_idx] = s_k
            elseif A == 1
                edge_ok[out_idx] = ok ? Int8(1) : Int8(0)
                rate_j[out_idx] = s_j
                rate_k[out_idx] = s_k
            elseif A == 2
                edge_ok[out_idx] = (edge_ok[out_idx] == Int8(1) && ok) ? Int8(1) : Int8(0)
                rate_k[out_idx] = s_k
                rate_j[out_idx] = _rmhd_nan_max(rate_j[out_idx], s_j)
            else
                edge_ok[out_idx] = (edge_ok[out_idx] == Int8(1) && ok) ? Int8(1) : Int8(0)
                rate_j[out_idx] = _rmhd_nan_max(rate_j[out_idx], s_j)
                rate_k[out_idx] = _rmhd_nan_max(rate_k[out_idx], s_k)
            end
        end
    end
    return
end

function _rmhd_device_w5_store_edges_2d_kernel!(
    edges, flux1, flux2, pt_face1, pt_face2, edge_pt,
    inv_ax::T, inv_ay::T, dx::T, dy::T, dz::T,
    cells::NTuple{3,Int}, extent::NTuple{3,Int},
) where {T}
    loc = _rmhd_device_index(extent)
    loc === nothing && return
    i, j, _ = Tuple(loc)
    p = CartesianIndex(NG + i, NG + j, NG + 1)
    halo = STRUCTURED_FLUX_TANGENTIAL_HALO
    fy_bz = i <= cells[1] ? (@inbounds(flux2[i + halo, j, 1 + halo, 8]) * inv_ay) : @inbounds(pt_face2[p].flux[8])
    fx_bz = j <= cells[2] ? (@inbounds(flux1[i, j + halo, 1 + halo, 8]) * inv_ax) : @inbounds(pt_face1[p].flux[8])
    ez = @inbounds edge_pt[p]
    @inbounds begin
        edges[1][i, j, 1] = -dx * fy_bz
        edges[2][i, j, 1] = dy * fx_bz
        edges[3][i, j, 1] = dz * ez
    end
    return
end

function _rmhd_device_w5_finalize_rates_2d_kernel!(
    rate1, erate1, erate2, edge_ok,
    dx::T, dy::T, cells::NTuple{3,Int}, apply_hi::NTuple{3,Bool},
) where {T}
    loc = _rmhd_device_index(cells)
    loc === nothing && return
    ix, iy, _ = Tuple(loc)
    hx = apply_hi[1] && ix == cells[1]
    hy = apply_hi[2] && iy == cells[2]
    ok = true
    s1 = zero(T); s2 = zero(T)
    first_e = true
    @inbounds for dy_i in 0:Int(hy), dx_i in 0:Int(hx)
        idx2 = CartesianIndex(ix + dx_i, iy + dy_i, 1)
        ok = ok && (edge_ok[idx2] == Int8(1))
        e1 = erate1[idx2]; e2 = erate2[idx2]
        if first_e
            s1 = e1; s2 = e2
            first_e = false
        else
            s1 = _rmhd_nan_max(s1, e1)
            s2 = _rmhd_nan_max(s2, e2)
        end
    end
    @inbounds rate1[loc] = ok ? (s1 / dx + s2 / dy) : T(NaN)
    return
end

function _rmhd_device_w5_conv_edge_3d_kernel!(
    edge_out, edge_pt, smooth, spacing_a::T,
    extent::NTuple{3,Int}, ::Val{A},
) where {T,A}
    loc = _rmhd_device_index(extent)
    loc === nothing && return
    p = loc + CartesianIndex(NG, NG, NG)
    sa = _rmhd_w5_step(A)
    sj = _rmhd_w5_step(mod1(A + 1, 3))
    sk = _rmhd_w5_step(mod1(A + 2, 3))
    ok = true
    @inbounds for da in -2:2
        q = p + da * sa
        ok = ok && smooth[q - sj - sk] == Int8(1) && smooth[q - sk] == Int8(1) &&
            smooth[q - sj] == Int8(1) && smooth[q] == Int8(1)
    end
    val = ok ? RelativisticHydro._rmhd_conv6_1d(
        @inbounds(edge_pt[p - 2 * sa]), @inbounds(edge_pt[p - sa]), @inbounds(edge_pt[p]),
        @inbounds(edge_pt[p + sa]), @inbounds(edge_pt[p + 2 * sa])) : @inbounds(edge_pt[p])
    @inbounds edge_out[loc] = val * spacing_a
    return
end

function _launch_rmhd_device_w5_edge_axis!(
    args, scratch, w5, model, spacing, cells, apply_hi,
    ::Val{A}, ::Val{D}, riemann::Val{R}, vel_mode::Val{M},
) where {A,D,R,M}
    J = mod1(A + 1, 3)
    K = mod1(A + 2, 3)
    val_j = Val(J); val_k = Val(K)
    origin_shift = CartesianIndex(
        D == 3 && A == 1 ? NG - 2 : (1 <= D ? NG : NG),
        D == 3 && A == 2 ? NG - 2 : (2 <= D ? NG : NG),
        D == 3 && A == 3 ? NG - 2 : (3 <= D ? NG : NG))
    pt_ext = ntuple(d -> begin
        if D == 3 && d == A
            cells[d] + 4
        elseif d <= D
            cells[d] + Int(apply_hi[d])
        else
            1
        end
    end, 3)
    c_threads = _rmhd_device_heavy_threads(pt_ext)
    c_blocks = cld.(pt_ext, c_threads)
    @gpu_launch threads=c_threads blocks=c_blocks _rmhd_device_w5_edge_corners_kernel!(
        w5.c1, w5.c2, w5.c3, w5.c4, w5.edge_b, model, w5.q_pt,
        w5.face_L[J], w5.face_R[J], w5.face_L[K], w5.face_R[K],
        w5.b_pt[J], w5.b_pt[K], origin_shift, pt_ext, val_j, val_k, vel_mode)

    rate_j = w5.edge_rates[J]
    rate_k = w5.edge_rates[K]
    if R === :hlld
        pair_threads = _rmhd_device_heavy_threads(pt_ext)
        pbx = cld(pt_ext[1], pair_threads[1])
        pby = cld(pt_ext[2], pair_threads[2])
        pbz_one = cld(pt_ext[3], pair_threads[3])
        pair_blocks = (pbx, pby, pbz_one * 2)
        @gpu_launch threads=pair_threads blocks=pair_blocks _rmhd_device_w5_edge_hlld_pair_kernel!(
            w5.edge_pairs, model, w5.c1, w5.c2, w5.c3, w5.c4,
            origin_shift, pt_ext, Int32(pbz_one), Val(A), Val(1))
        @gpu_launch threads=pair_threads blocks=pair_blocks _rmhd_device_w5_edge_hlld_pair_kernel!(
            w5.edge_pairs, model, w5.c1, w5.c2, w5.c3, w5.c4,
            origin_shift, pt_ext, Int32(pbz_one), Val(A), Val(2))
        comb_threads = _rmhd_device_threads(pt_ext)
        comb_blocks = cld.(pt_ext, comb_threads)
        @gpu_launch threads=comb_threads blocks=comb_blocks _rmhd_device_w5_edge_hlld_combine_kernel!(
            w5.edge_pt, w5.edge_ok, rate_j, rate_k, w5.edge_pairs, model,
            w5.c1, w5.c2, w5.c3, w5.c4, w5.edge_b, scratch.faces[J], scratch.faces[K], w5.smooth,
            origin_shift, pt_ext, cells, apply_hi[A], Val(A), Val(D))
    else
        uct_threads = _rmhd_device_threads(pt_ext)
        uct_blocks = cld.(pt_ext, uct_threads)
        @gpu_launch threads=uct_threads blocks=uct_blocks _rmhd_device_w5_edge_uct_hll_kernel!(
            w5.edge_pt, w5.edge_ok, rate_j, rate_k, model,
            w5.c1, w5.c2, w5.c3, w5.c4, w5.edge_b, scratch.faces[J], scratch.faces[K],
            origin_shift, pt_ext, cells, apply_hi[A], Val(A), Val(D))
    end

    if D == 3
        e_ext = ntuple(d -> cells[d] + Int(d != A && apply_hi[d]), 3)
        e_threads = _rmhd_device_threads(e_ext)
        @gpu_launch threads=e_threads blocks=cld.(e_ext, e_threads) _rmhd_device_w5_conv_edge_3d_kernel!(
            args.edges[A], w5.edge_pt, w5.smooth, spacing[A], e_ext, Val(A))
    end
    return nothing
end

function _rmhd_device_weno5_transport_rates_impl!(
    workspace::RMHDDeviceWorkspace{Simflow.RMHDDeviceLayout{D}},
    scratch::RMHDDeviceTransport,
    model::RelativisticHydro.GammaLawRMHD{T},
    spacing::NTuple{3,T},
    periodic,
    boundary,
    stats,
    riemann::Val{R},
    vel_mode::Val{M},
) where {D,T,R,M}
    NG >= 3 || throw(ArgumentError("RMHD $_RMHD_DEV_LABEL WENO5-Z transport requires NG >= 3"))
    scratch.lease === workspace.lease || throw(ArgumentError("RMHD $_RMHD_DEV_LABEL transport workspace mismatch"))
    w5 = scratch.weno5
    w5 === nothing && throw(ArgumentError("RMHD $_RMHD_DEV_LABEL transport was not allocated for spatial_order=5"))

    args = rmhd_device_kernel_parameters(workspace)
    stage = args.base
    cells = Int.(args.layout.cells)
    padded = size(stage.U)[1:3]
    face_dims = size(stage.faces[1])
    periodic_axes = if boundary !== nothing
        boundary.periodic
    elseif periodic isa Tuple
        periodic
    else
        (Bool(periodic), Bool(periodic), Bool(periodic))
    end
    partitioned = periodic === false
    apply_hi = boundary === nothing ? (false, false, false) : boundary.apply_hi
    apply_lo = boundary === nothing ? (false, false, false) : boundary.apply_lo
    wrap = ntuple(d -> d <= D && periodic_axes[d] && !partitioned, 3)

    if !scratch.cleared[]
        foreach(buffer -> fill!(buffer, zero(eltype(buffer))), (args.fluxes..., args.edges...))
        scratch.cleared[] = true
    end

    volume = prod(spacing)
    areas = map(d -> volume / d, spacing)
    inv_areas = map(inv, areas)
    active_ext = ntuple(d -> d <= D ? padded[d] : 1, 3)

    # 1. Cell smoothness indicator
    sm_threads = _rmhd_device_threads(active_ext)
    @gpu_launch threads=sm_threads blocks=cld.(active_ext, sm_threads) _rmhd_device_w5_smooth_kernel!(
        w5.smooth, scratch.status, stage.primitive, cells, padded, wrap, active_ext, Val(D))

    # 2. Face magnetic field transverse deconvolution -> b_pt
    for a in 1:D
        f_ext = ntuple(d -> d == a ? face_dims[d] : (d <= D ? padded[d] : 1), 3)
        bt = _rmhd_device_threads(f_ext)
        @gpu_launch threads=bt blocks=cld.(f_ext, bt) _rmhd_device_w5_b_deconv_kernel!(
            w5.b_pt[a], stage.faces[a], w5.smooth, areas[a], cells, padded, wrap, f_ext, Val(a), Val(D))
    end

    # 3. Cell-average to point 6th-order gated deconvolution -> q_pt
    qd_threads = _rmhd_device_heavy_threads(active_ext)
    @gpu_launch threads=qd_threads blocks=cld.(active_ext, qd_threads) _rmhd_device_w5_q_deconv_kernel!(
        w5.q_pt, w5.smooth, stage.U, stage.primitive, stage.faces, w5.b_pt,
        model, inv_areas, cells, padded, face_dims, wrap, active_ext, Val(D))

    # 4. Face WENO5-Z reconstruction + convex positivity limiting
    for a in 1:D
        origin_shift = CartesianIndex(ntuple(d -> begin
            if d == a
                NG
            elseif d <= D
                NG - 3
            else
                NG
            end
        end, 3))
        r_ext = ntuple(d -> begin
            if d == a
                cells[d] + 1
            elseif d <= D
                cells[d] + 5 + Int(apply_hi[d])
            else
                1
            end
        end, 3)
        rt = _rmhd_device_heavy_threads(r_ext)
        @gpu_launch threads=rt blocks=cld.(r_ext, rt) _rmhd_device_w5_face_recon_kernel!(
            w5.face_L[a], w5.face_R[a], w5.theta_face[a], model, w5.q_pt,
            origin_shift, r_ext, Val(a), vel_mode)
    end
    threads = _rmhd_device_threads(cells)
    blocks = cld.(cells, threads)
    @gpu_launch threads=threads blocks=blocks _rmhd_device_w5_collect_theta_kernel!(
        scratch.theta, w5.theta_face, cells, Val(D))

    # 5. Riemann solves, transverse conv6, and CT/UCT edges
    if D == 1
        ext_x = (cells[1] + Int(apply_hi[1]), 1, 1)
        tx = R === :hlld ? _rmhd_device_heavy_threads(ext_x) : _rmhd_device_threads(ext_x)
        @gpu_launch threads=tx blocks=cld.(ext_x, tx) _rmhd_device_w5_line_flux_x_kernel!(
            args.fluxes[1], args.edges, w5.edge_pt, model,
            w5.face_L[1], w5.face_R[1], stage.faces[1], areas[1], spacing, ext_x, riemann)
        @gpu_launch threads=threads blocks=blocks _rmhd_device_w5_line_transverse_kernel!(
            args.fluxes[2], args.fluxes[3], scratch.rates[1], w5.edge_pt, model,
            w5.q_pt, stage.faces[2], stage.faces[3], areas[2], areas[3], cells, apply_hi[1])
    else
        for a in 1:D
            axis = Val(a)
            f_shift = CartesianIndex(ntuple(d -> begin
                if d == a
                    NG
                elseif d <= D
                    NG - 2
                else
                    NG
                end
            end, 3))
            f_ext = ntuple(d -> begin
                if d == a
                    cells[d] + Int(apply_hi[d])
                elseif d <= D
                    cells[d] + 4
                else
                    1
                end
            end, 3)
            ft = R === :hlld ? _rmhd_device_heavy_threads(f_ext) : _rmhd_device_threads(f_ext)
            @gpu_launch threads=ft blocks=cld.(f_ext, ft) _rmhd_device_w5_face_riemann_kernel!(
                scratch.faces[a], model, w5.face_L[a], w5.face_R[a], w5.b_pt[a], f_shift, f_ext, axis, riemann)
            if R === :hlld
                lbt = _rmhd_device_threads(f_ext)
                @gpu_launch threads=lbt blocks=cld.(f_ext, lbt) _rmhd_device_w5_face_lowbeta_hll_kernel!(
                    scratch.faces[a], model, w5.face_L[a], w5.face_R[a], w5.b_pt[a], w5.smooth, f_shift, f_ext, axis)
            end
            out_ext = apply_hi[a] ? ntuple(d -> cells[d] + Int(d == a), 3) : cells
            ot = _rmhd_device_threads(out_ext)
            @gpu_launch threads=ot blocks=cld.(out_ext, ot) _rmhd_device_w5_conv_flux_kernel!(
                args.fluxes[a], scratch.faces[a], w5.smooth, scratch.status, areas[a], out_ext, axis, Val(D))
        end

        if D == 2
            _launch_rmhd_device_w5_edge_axis!(args, scratch, w5, model, spacing, cells, apply_hi, Val(3), Val(2), riemann, vel_mode)
            e2_ext = (cells[1] + Int(apply_hi[1]), cells[2] + Int(apply_hi[2]), 1)
            e2_t = _rmhd_device_threads(e2_ext)
            @gpu_launch threads=e2_t blocks=cld.(e2_ext, e2_t) _rmhd_device_w5_store_edges_2d_kernel!(
                args.edges, args.fluxes[1], args.fluxes[2], scratch.faces[1], scratch.faces[2], w5.edge_pt,
                inv_areas[1], inv_areas[2], spacing[1], spacing[2], spacing[3], cells, e2_ext)
            @gpu_launch threads=threads blocks=blocks _rmhd_device_w5_finalize_rates_2d_kernel!(
                scratch.rates[1], w5.edge_rates[1], w5.edge_rates[2], w5.edge_ok,
                spacing[1], spacing[2], cells, apply_hi)
        else
            _launch_rmhd_device_w5_edge_axis!(args, scratch, w5, model, spacing, cells, apply_hi, Val(1), Val(3), riemann, vel_mode)
            _launch_rmhd_device_w5_edge_axis!(args, scratch, w5, model, spacing, cells, apply_hi, Val(2), Val(3), riemann, vel_mode)
            _launch_rmhd_device_w5_edge_axis!(args, scratch, w5, model, spacing, cells, apply_hi, Val(3), Val(3), riemann, vel_mode)
            @gpu_launch threads=threads blocks=blocks _rmhd_device_finalize_edge_rates!(
                scratch.rates[1], scratch.rates[2], scratch.rates[3],
                w5.edge_rates[1], w5.edge_rates[2], w5.edge_rates[3], w5.edge_ok,
                spacing[1], spacing[2], spacing[3], cells, apply_hi)
        end
    end

    # 6. Periodic replicas, conducting wall edges, and rate/theta reduction (shared with MUSCL2)
    if any(periodic_axes) && periodic !== false
        for a in 1:3
            (periodic_axes[a] && !apply_hi[a]) || continue
            extent = _rmhd_stage_face_dimensions(cells, a)
            rep_threads = _rmhd_device_threads(extent)
            @gpu_launch threads=rep_threads blocks=cld.(extent, rep_threads) _rmhd_device_face_replicas!(args.fluxes[a], cells, extent, Val(a))
        end
        edge_extent = cells .+ 1
        edge_threads = _rmhd_device_threads(edge_extent)
        @gpu_launch threads=edge_threads blocks=cld.(edge_extent, edge_threads) _rmhd_device_edge_replicas!(
            args.edges, cells, periodic_axes, apply_hi, edge_extent)
    end
    if boundary !== nothing
        cw = (apply_lo[1] && boundary.kinds[1] == RMHD_BC_CONDUCTING_WALL,
              apply_hi[1] && boundary.kinds[2] == RMHD_BC_CONDUCTING_WALL,
              apply_lo[2] && boundary.kinds[3] == RMHD_BC_CONDUCTING_WALL,
              apply_hi[2] && boundary.kinds[4] == RMHD_BC_CONDUCTING_WALL,
              apply_lo[3] && boundary.kinds[5] == RMHD_BC_CONDUCTING_WALL,
              apply_hi[3] && boundary.kinds[6] == RMHD_BC_CONDUCTING_WALL)
        if any(cw)
            edge_extent = cells .+ 1
            edge_threads = _rmhd_device_threads(edge_extent)
            @gpu_launch threads=edge_threads blocks=cld.(edge_extent, edge_threads) _rmhd_device_zero_conducting_edges!(
                args.edges, cells, cw, edge_extent)
        end
    end

    n_rates = Val(D == 3 ? 3 : 1)
    nr = D == 3 ? 3 : 1
    ncells = prod(cells)
    active_lanes = min(ncells, _RMHD_DEVICE_RATE_SLOTS)
    red_threads = min(active_lanes, 64)
    red_blocks = cld(active_lanes, red_threads)
    @gpu_launch threads=red_threads blocks=red_blocks _rmhd_device_reduce_rates!(
        scratch.summary, scratch.rates, scratch.theta, scratch.status, Int32(active_lanes), n_rates)
    host_summary = Array(view(scratch.summary, 1:active_lanes, :))
    rates = D == 3 ?
        (reduce(_rmhd_nan_max, @view(host_summary[:, 1]); init=zero(T)),
         reduce(_rmhd_nan_max, @view(host_summary[:, 2]); init=zero(T)),
         reduce(_rmhd_nan_max, @view(host_summary[:, 3]); init=zero(T))) :
        (reduce(_rmhd_nan_max, @view(host_summary[:, 1]); init=zero(T)),)
    all(isfinite, rates) || throw(ArgumentError("nonfinite RMHD $_RMHD_DEV_LABEL stage transport"))
    if stats !== nothing
        min_theta = minimum(@view(host_summary[:, nr + 1]); init=one(T))
        limited = round(Int, sum(@view(host_summary[:, nr + 2])))
        hasproperty(stats, :minimum) && (stats.minimum[] = min(stats.minimum[], min_theta))
        hasproperty(stats, :limited) && (stats.limited[] += limited)
    end
    return rates
end
