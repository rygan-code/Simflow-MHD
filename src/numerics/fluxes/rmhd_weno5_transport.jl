# Unified 1D/2D/3D CPU WENO5-Z + 6th-order smoothness-gated deconvolution/convolution
# + convex positivity-preserving limiting transport for strict c=1 RMHD.
# Used identically by serial (periodic & physical BC) and MPI-partitioned CPU paths.

@inline function _rmhd_w5_line_face(
    model::RelativisticHydro.GammaLawRMHD{T},
    left::SVector{8,T},
    right::SVector{8,T},
    normal::SVector{3,T},
    area::T,
    magnetic_flux::T,
    ::Val{R},
) where {T,R}
    @static if isdefined(RelativisticHydro, :_rmhd_hlld_face)
        if R === :hlld
            RelativisticHydro._check_unit_normal(normal)
            isfinite(area) && area > zero(T) && isfinite(magnetic_flux) ||
                throw(ArgumentError("RMHD face area must be positive and face magnetic flux finite"))
            left_face = _rmhd_face_primitive(model, left, normal, area, magnetic_flux)
            right_face = _rmhd_face_primitive(model, right, normal, area, magnetic_flux)
            face = RelativisticHydro._rmhd_hlld_face(model, left_face, right_face, normal)
            total = face.flux * area
            all(isfinite, total) || throw(DomainError(area, "integrated RMHD face flux overflow"))
            left_electric = RelativisticHydro.electromagnetic_state(model, left_face).electric
            right_electric = RelativisticHydro.electromagnetic_state(model, right_face).electric
            normal_emf = dot((left_electric + right_electric) / T(2), normal)
            return (; total, slots=SVector{9,T}(total..., zero(T)), normal_emf,
                wave_left=face.lower_speed, wave_right=face.upper_speed)
        end
    end
    res = rmhd_structured_face_flux(model, left, right, normal, area, magnetic_flux)
    slots = rmhd_structured_flux_slots(res.flux)
    speeds = res.flux.production_metadata
    return (; total=res.flux.total, slots, normal_emf=res.normal_emf,
        wave_left=speeds.wave_left, wave_right=speeds.wave_right)
end

@inline function _rmhd_w5_step(axis::Int)
    return axis == 1 ? CartesianIndex(1, 0, 0) :
           axis == 2 ? CartesianIndex(0, 1, 0) :
           CartesianIndex(0, 0, 1)
end

@inline function _rmhd_w5_wrap_coord(p::Int, cells_d::Int, wrap_d::Bool)
    return wrap_d ? (NG + mod1(p - NG, cells_d)) : p
end

@inline function _rmhd_w5_clamp_coord(p::Int, padded_d::Int)
    return clamp(p, 1, padded_d)
end

@inline function _rmhd_w5_cell_coord(p::Int, cells_d::Int, padded_d::Int, wrap_d::Bool)
    return wrap_d ? (NG + mod1(p - NG, cells_d)) : clamp(p, 1, padded_d)
end

@inline function _rmhd_w5_face_coord(f::Int, cells_d::Int, face_d::Int, wrap_d::Bool)
    return wrap_d ? (NG + mod1(f - NG, cells_d)) : clamp(f, 1, face_d)
end

@inline function _rmhd_w5_has6(p::Int, cells_d::Int, wrap_d::Bool)
    return wrap_d || (p >= 3 && p <= cells_d + 2 * NG - 2)
end

@inline function _rmhd_w5_has4(p::Int, cells_d::Int, wrap_d::Bool)
    return wrap_d || (p >= 2 && p <= cells_d + 2 * NG - 1)
end

@inline function _rmhd_w5_is_low_beta(q::SVector{8,T}) where {T}
    b2 = q[6] * q[6] + q[7] * q[7] + q[8] * q[8]
    return T(2) * q[5] < T(0.05) * b2
end

@inline function _rmhd_w5_idx3(va::Int, vj::Int, vk::Int, ::Val{A}) where {A}
    return A == 1 ? CartesianIndex(va, vj, vk) :
           (A == 2 ? CartesianIndex(vk, va, vj) : CartesianIndex(vj, vk, va))
end

@inline function _rmhd_w5_idx_a(i::Int, j::Int, k::Int, v::Int, ::Val{A}) where {A}
    return A == 1 ? CartesianIndex(v, j, k) :
           (A == 2 ? CartesianIndex(i, v, k) : CartesianIndex(i, j, v))
end

@inline function _rmhd_w5_smooth_cell(
    primitive,
    i::Int, j::Int, k::Int,
    cells::NTuple{3,Int},
    padded::NTuple{3,Int},
    wrap::NTuple{3,Bool},
    ::Val{D},
) where {D}
    T = eltype(primitive)
    @inbounds begin
        r_lo = primitive[i, j, k, 1]
        r_hi = r_lo
        p_lo = primitive[i, j, k, 5]
        p_hi = p_lo
    end
    for d in (-2, -1, 1, 2)
        ii = _rmhd_w5_cell_coord(i + d, cells[1], padded[1], wrap[1])
        @inbounds begin
            rv = primitive[ii, j, k, 1]
            pv = primitive[ii, j, k, 5]
        end
        r_lo = min(r_lo, rv); r_hi = max(r_hi, rv)
        p_lo = min(p_lo, pv); p_hi = max(p_hi, pv)
    end
    if D >= 2
        for d in (-2, -1, 1, 2)
            jj = _rmhd_w5_cell_coord(j + d, cells[2], padded[2], wrap[2])
            @inbounds begin
                rv = primitive[i, jj, k, 1]
                pv = primitive[i, jj, k, 5]
            end
            r_lo = min(r_lo, rv); r_hi = max(r_hi, rv)
            p_lo = min(p_lo, pv); p_hi = max(p_hi, pv)
        end
    end
    if D == 3
        for d in (-2, -1, 1, 2)
            kk = _rmhd_w5_cell_coord(k + d, cells[3], padded[3], wrap[3])
            @inbounds begin
                rv = primitive[i, j, kk, 1]
                pv = primitive[i, j, kk, 5]
            end
            r_lo = min(r_lo, rv); r_hi = max(r_hi, rv)
            p_lo = min(p_lo, pv); p_hi = max(p_hi, pv)
        end
    end
    ok = isfinite(r_lo) && isfinite(r_hi) && isfinite(p_lo) && isfinite(p_hi) &&
        r_lo > zero(T) && p_lo > zero(T) && r_hi <= T(2) * r_lo && p_hi <= T(2) * p_lo
    return ok ? Int8(1) : Int8(0)
end

@inline function _rmhd_w5_deconv_u_component(
    arr, i::Int, j::Int, k::Int, c::Int,
    cells::NTuple{3,Int}, padded::NTuple{3,Int}, wrap::NTuple{3,Bool},
    ::Val{D},
) where {D}
    T = eltype(arr)
    v0 = @inbounds arr[i, j, k, c]
    if D == 1
        if _rmhd_w5_has6(i, cells[1], wrap[1])
            im2 = _rmhd_w5_cell_coord(i - 2, cells[1], padded[1], wrap[1])
            im1 = _rmhd_w5_cell_coord(i - 1, cells[1], padded[1], wrap[1])
            ip1 = _rmhd_w5_cell_coord(i + 1, cells[1], padded[1], wrap[1])
            ip2 = _rmhd_w5_cell_coord(i + 2, cells[1], padded[1], wrap[1])
            @inbounds return RelativisticHydro._rmhd_deconv6_1d(arr[im2, j, k, c], arr[im1, j, k, c], v0, arr[ip1, j, k, c], arr[ip2, j, k, c])
        elseif _rmhd_w5_has4(i, cells[1], wrap[1])
            im1 = _rmhd_w5_cell_coord(i - 1, cells[1], padded[1], wrap[1])
            ip1 = _rmhd_w5_cell_coord(i + 1, cells[1], padded[1], wrap[1])
            @inbounds return RelativisticHydro._rmhd_deconv4_1d(arr[im1, j, k, c], v0, arr[ip1, j, k, c])
        end
        return v0
    elseif D == 2
        if _rmhd_w5_has6(i, cells[1], wrap[1]) && _rmhd_w5_has6(j, cells[2], wrap[2])
            im2 = _rmhd_w5_cell_coord(i - 2, cells[1], padded[1], wrap[1])
            im1 = _rmhd_w5_cell_coord(i - 1, cells[1], padded[1], wrap[1])
            ip1 = _rmhd_w5_cell_coord(i + 1, cells[1], padded[1], wrap[1])
            ip2 = _rmhd_w5_cell_coord(i + 2, cells[1], padded[1], wrap[1])
            jm2 = _rmhd_w5_cell_coord(j - 2, cells[2], padded[2], wrap[2])
            jm1 = _rmhd_w5_cell_coord(j - 1, cells[2], padded[2], wrap[2])
            jp1 = _rmhd_w5_cell_coord(j + 1, cells[2], padded[2], wrap[2])
            jp2 = _rmhd_w5_cell_coord(j + 2, cells[2], padded[2], wrap[2])
            @inbounds begin
                d2x = arr[im1, j, k, c] - T(2) * v0 + arr[ip1, j, k, c]
                d2y = arr[i, jm1, k, c] - T(2) * v0 + arr[i, jp1, k, c]
                d4x = arr[im2, j, k, c] - T(4) * arr[im1, j, k, c] + T(6) * v0 - T(4) * arr[ip1, j, k, c] + arr[ip2, j, k, c]
                d4y = arr[i, jm2, k, c] - T(4) * arr[i, jm1, k, c] + T(6) * v0 - T(4) * arr[i, jp1, k, c] + arr[i, jp2, k, c]
                d2xy = (arr[im1, jm1, k, c] - T(2) * arr[i, jm1, k, c] + arr[ip1, jm1, k, c]) - T(2) * d2x +
                    (arr[im1, jp1, k, c] - T(2) * arr[i, jp1, k, c] + arr[ip1, jp1, k, c])
            end
            return v0 - (d2x + d2y) / T(24) + (T(3) / T(640)) * (d4x + d4y) + d2xy / T(576)
        elseif _rmhd_w5_has4(i, cells[1], wrap[1]) && _rmhd_w5_has4(j, cells[2], wrap[2])
            im1 = _rmhd_w5_cell_coord(i - 1, cells[1], padded[1], wrap[1])
            ip1 = _rmhd_w5_cell_coord(i + 1, cells[1], padded[1], wrap[1])
            jm1 = _rmhd_w5_cell_coord(j - 1, cells[2], padded[2], wrap[2])
            jp1 = _rmhd_w5_cell_coord(j + 1, cells[2], padded[2], wrap[2])
            @inbounds d2 = (arr[im1, j, k, c] + arr[ip1, j, k, c] + arr[i, jm1, k, c] + arr[i, jp1, k, c]) - T(4) * v0
            return v0 - d2 / T(24)
        end
        return v0
    else
        if _rmhd_w5_has6(i, cells[1], wrap[1]) && _rmhd_w5_has6(j, cells[2], wrap[2]) && _rmhd_w5_has6(k, cells[3], wrap[3])
            im2 = _rmhd_w5_cell_coord(i - 2, cells[1], padded[1], wrap[1])
            im1 = _rmhd_w5_cell_coord(i - 1, cells[1], padded[1], wrap[1])
            ip1 = _rmhd_w5_cell_coord(i + 1, cells[1], padded[1], wrap[1])
            ip2 = _rmhd_w5_cell_coord(i + 2, cells[1], padded[1], wrap[1])
            jm2 = _rmhd_w5_cell_coord(j - 2, cells[2], padded[2], wrap[2])
            jm1 = _rmhd_w5_cell_coord(j - 1, cells[2], padded[2], wrap[2])
            jp1 = _rmhd_w5_cell_coord(j + 1, cells[2], padded[2], wrap[2])
            jp2 = _rmhd_w5_cell_coord(j + 2, cells[2], padded[2], wrap[2])
            km2 = _rmhd_w5_cell_coord(k - 2, cells[3], padded[3], wrap[3])
            km1 = _rmhd_w5_cell_coord(k - 1, cells[3], padded[3], wrap[3])
            kp1 = _rmhd_w5_cell_coord(k + 1, cells[3], padded[3], wrap[3])
            kp2 = _rmhd_w5_cell_coord(k + 2, cells[3], padded[3], wrap[3])
            @inbounds begin
                d2x = arr[im1, j, k, c] - T(2) * v0 + arr[ip1, j, k, c]
                d2y = arr[i, jm1, k, c] - T(2) * v0 + arr[i, jp1, k, c]
                d2z = arr[i, j, km1, c] - T(2) * v0 + arr[i, j, kp1, c]
                d4x = arr[im2, j, k, c] - T(4) * arr[im1, j, k, c] + T(6) * v0 - T(4) * arr[ip1, j, k, c] + arr[ip2, j, k, c]
                d4y = arr[i, jm2, k, c] - T(4) * arr[i, jm1, k, c] + T(6) * v0 - T(4) * arr[i, jp1, k, c] + arr[i, jp2, k, c]
                d4z = arr[i, j, km2, c] - T(4) * arr[i, j, km1, c] + T(6) * v0 - T(4) * arr[i, j, kp1, c] + arr[i, j, kp2, c]
                d2xy = (arr[im1, jm1, k, c] - T(2) * arr[i, jm1, k, c] + arr[ip1, jm1, k, c]) - T(2) * d2x +
                    (arr[im1, jp1, k, c] - T(2) * arr[i, jp1, k, c] + arr[ip1, jp1, k, c])
                d2xz = (arr[im1, j, km1, c] - T(2) * arr[i, j, km1, c] + arr[ip1, j, km1, c]) - T(2) * d2x +
                    (arr[im1, j, kp1, c] - T(2) * arr[i, j, kp1, c] + arr[ip1, j, kp1, c])
                d2yz = (arr[i, jm1, km1, c] - T(2) * arr[i, j, km1, c] + arr[i, jp1, km1, c]) - T(2) * d2y +
                    (arr[i, jm1, kp1, c] - T(2) * arr[i, j, kp1, c] + arr[i, jp1, kp1, c])
            end
            return v0 - (d2x + d2y + d2z) / T(24) + (T(3) / T(640)) * (d4x + d4y + d4z) + (d2xy + d2xz + d2yz) / T(576)
        elseif _rmhd_w5_has4(i, cells[1], wrap[1]) && _rmhd_w5_has4(j, cells[2], wrap[2]) && _rmhd_w5_has4(k, cells[3], wrap[3])
            im1 = _rmhd_w5_cell_coord(i - 1, cells[1], padded[1], wrap[1])
            ip1 = _rmhd_w5_cell_coord(i + 1, cells[1], padded[1], wrap[1])
            jm1 = _rmhd_w5_cell_coord(j - 1, cells[2], padded[2], wrap[2])
            jp1 = _rmhd_w5_cell_coord(j + 1, cells[2], padded[2], wrap[2])
            km1 = _rmhd_w5_cell_coord(k - 1, cells[3], padded[3], wrap[3])
            kp1 = _rmhd_w5_cell_coord(k + 1, cells[3], padded[3], wrap[3])
            @inbounds d2 = (arr[im1, j, k, c] + arr[ip1, j, k, c] + arr[i, jm1, k, c] + arr[i, jp1, k, c] +
                arr[i, j, km1, c] + arr[i, j, kp1, c]) - T(6) * v0
            return v0 - d2 / T(24)
        end
        return v0
    end
end

@inline function _rmhd_w5_deconv_scalar3d(
    arr, i::Int, j::Int, k::Int,
    cells::NTuple{3,Int}, padded::NTuple{3,Int}, wrap::NTuple{3,Bool},
    ::Val{D},
) where {D}
    T = eltype(arr)
    v0 = @inbounds arr[i, j, k]
    if D == 1
        if _rmhd_w5_has6(i, cells[1], wrap[1])
            im2 = _rmhd_w5_cell_coord(i - 2, cells[1], padded[1], wrap[1])
            im1 = _rmhd_w5_cell_coord(i - 1, cells[1], padded[1], wrap[1])
            ip1 = _rmhd_w5_cell_coord(i + 1, cells[1], padded[1], wrap[1])
            ip2 = _rmhd_w5_cell_coord(i + 2, cells[1], padded[1], wrap[1])
            @inbounds return RelativisticHydro._rmhd_deconv6_1d(arr[im2, j, k], arr[im1, j, k], v0, arr[ip1, j, k], arr[ip2, j, k])
        elseif _rmhd_w5_has4(i, cells[1], wrap[1])
            im1 = _rmhd_w5_cell_coord(i - 1, cells[1], padded[1], wrap[1])
            ip1 = _rmhd_w5_cell_coord(i + 1, cells[1], padded[1], wrap[1])
            @inbounds return RelativisticHydro._rmhd_deconv4_1d(arr[im1, j, k], v0, arr[ip1, j, k])
        end
        return v0
    else # D == 2 (used for Bz cell average)
        if _rmhd_w5_has6(i, cells[1], wrap[1]) && _rmhd_w5_has6(j, cells[2], wrap[2])
            im2 = _rmhd_w5_cell_coord(i - 2, cells[1], padded[1], wrap[1])
            im1 = _rmhd_w5_cell_coord(i - 1, cells[1], padded[1], wrap[1])
            ip1 = _rmhd_w5_cell_coord(i + 1, cells[1], padded[1], wrap[1])
            ip2 = _rmhd_w5_cell_coord(i + 2, cells[1], padded[1], wrap[1])
            jm2 = _rmhd_w5_cell_coord(j - 2, cells[2], padded[2], wrap[2])
            jm1 = _rmhd_w5_cell_coord(j - 1, cells[2], padded[2], wrap[2])
            jp1 = _rmhd_w5_cell_coord(j + 1, cells[2], padded[2], wrap[2])
            jp2 = _rmhd_w5_cell_coord(j + 2, cells[2], padded[2], wrap[2])
            @inbounds begin
                d2x = arr[im1, j, k] - T(2) * v0 + arr[ip1, j, k]
                d2y = arr[i, jm1, k] - T(2) * v0 + arr[i, jp1, k]
                d4x = arr[im2, j, k] - T(4) * arr[im1, j, k] + T(6) * v0 - T(4) * arr[ip1, j, k] + arr[ip2, j, k]
                d4y = arr[i, jm2, k] - T(4) * arr[i, jm1, k] + T(6) * v0 - T(4) * arr[i, jp1, k] + arr[i, jp2, k]
                d2xy = (arr[im1, jm1, k] - T(2) * arr[i, jm1, k] + arr[ip1, jm1, k]) - T(2) * d2x +
                    (arr[im1, jp1, k] - T(2) * arr[i, jp1, k] + arr[ip1, jp1, k])
            end
            return v0 - (d2x + d2y) / T(24) + (T(3) / T(640)) * (d4x + d4y) + d2xy / T(576)
        elseif _rmhd_w5_has4(i, cells[1], wrap[1]) && _rmhd_w5_has4(j, cells[2], wrap[2])
            im1 = _rmhd_w5_cell_coord(i - 1, cells[1], padded[1], wrap[1])
            ip1 = _rmhd_w5_cell_coord(i + 1, cells[1], padded[1], wrap[1])
            jm1 = _rmhd_w5_cell_coord(j - 1, cells[2], padded[2], wrap[2])
            jp1 = _rmhd_w5_cell_coord(j + 1, cells[2], padded[2], wrap[2])
            @inbounds d2 = (arr[im1, j, k] + arr[ip1, j, k] + arr[i, jm1, k] + arr[i, jp1, k]) - T(4) * v0
            return v0 - d2 / T(24)
        end
        return v0
    end
end

@inline function _rmhd_w5_face_deconv_point(
    phi_a, smooth, area_a::T,
    i::Int, j::Int, k::Int,
    cells::NTuple{3,Int}, padded::NTuple{3,Int}, wrap::NTuple{3,Bool},
    ::Val{A}, ::Val{D},
) where {T,A,D}
    inv_area = inv(area_a)
    f0 = @inbounds phi_a[i, j, k] * inv_area
    D == 1 && return f0
    if D == 2
        if A == 1
            iL = _rmhd_w5_cell_coord(i - 1, cells[1], padded[1], wrap[1])
            iR = _rmhd_w5_cell_coord(i, cells[1], padded[1], wrap[1])
            if _rmhd_w5_has6(j, cells[2], wrap[2])
                jm2 = _rmhd_w5_cell_coord(j - 2, cells[2], padded[2], wrap[2])
                jm1 = _rmhd_w5_cell_coord(j - 1, cells[2], padded[2], wrap[2])
                jp1 = _rmhd_w5_cell_coord(j + 1, cells[2], padded[2], wrap[2])
                jp2 = _rmhd_w5_cell_coord(j + 2, cells[2], padded[2], wrap[2])
                @inbounds ok = smooth[iL, jm2, k] == Int8(1) && smooth[iL, jm1, k] == Int8(1) && smooth[iL, j, k] == Int8(1) &&
                    smooth[iL, jp1, k] == Int8(1) && smooth[iL, jp2, k] == Int8(1) &&
                    smooth[iR, jm2, k] == Int8(1) && smooth[iR, jm1, k] == Int8(1) && smooth[iR, j, k] == Int8(1) &&
                    smooth[iR, jp1, k] == Int8(1) && smooth[iR, jp2, k] == Int8(1)
                ok && return RelativisticHydro._rmhd_deconv6_1d(
                    @inbounds(phi_a[i, jm2, k]), @inbounds(phi_a[i, jm1, k]), @inbounds(phi_a[i, j, k]),
                    @inbounds(phi_a[i, jp1, k]), @inbounds(phi_a[i, jp2, k])) * inv_area
            elseif _rmhd_w5_has4(j, cells[2], wrap[2])
                jm1 = _rmhd_w5_cell_coord(j - 1, cells[2], padded[2], wrap[2])
                jp1 = _rmhd_w5_cell_coord(j + 1, cells[2], padded[2], wrap[2])
                @inbounds ok = smooth[iL, jm1, k] == Int8(1) && smooth[iL, j, k] == Int8(1) && smooth[iL, jp1, k] == Int8(1) &&
                    smooth[iR, jm1, k] == Int8(1) && smooth[iR, j, k] == Int8(1) && smooth[iR, jp1, k] == Int8(1)
                ok && return RelativisticHydro._rmhd_deconv4_1d(
                    @inbounds(phi_a[i, jm1, k]), @inbounds(phi_a[i, j, k]), @inbounds(phi_a[i, jp1, k])) * inv_area
            end
            return f0
        else # A == 2
            jL = _rmhd_w5_cell_coord(j - 1, cells[2], padded[2], wrap[2])
            jR = _rmhd_w5_cell_coord(j, cells[2], padded[2], wrap[2])
            if _rmhd_w5_has6(i, cells[1], wrap[1])
                im2 = _rmhd_w5_cell_coord(i - 2, cells[1], padded[1], wrap[1])
                im1 = _rmhd_w5_cell_coord(i - 1, cells[1], padded[1], wrap[1])
                ip1 = _rmhd_w5_cell_coord(i + 1, cells[1], padded[1], wrap[1])
                ip2 = _rmhd_w5_cell_coord(i + 2, cells[1], padded[1], wrap[1])
                @inbounds ok = smooth[im2, jL, k] == Int8(1) && smooth[im1, jL, k] == Int8(1) && smooth[i, jL, k] == Int8(1) &&
                    smooth[ip1, jL, k] == Int8(1) && smooth[ip2, jL, k] == Int8(1) &&
                    smooth[im2, jR, k] == Int8(1) && smooth[im1, jR, k] == Int8(1) && smooth[i, jR, k] == Int8(1) &&
                    smooth[ip1, jR, k] == Int8(1) && smooth[ip2, jR, k] == Int8(1)
                ok && return RelativisticHydro._rmhd_deconv6_1d(
                    @inbounds(phi_a[im2, j, k]), @inbounds(phi_a[im1, j, k]), @inbounds(phi_a[i, j, k]),
                    @inbounds(phi_a[ip1, j, k]), @inbounds(phi_a[ip2, j, k])) * inv_area
            elseif _rmhd_w5_has4(i, cells[1], wrap[1])
                im1 = _rmhd_w5_cell_coord(i - 1, cells[1], padded[1], wrap[1])
                ip1 = _rmhd_w5_cell_coord(i + 1, cells[1], padded[1], wrap[1])
                @inbounds ok = smooth[im1, jL, k] == Int8(1) && smooth[i, jL, k] == Int8(1) && smooth[ip1, jL, k] == Int8(1) &&
                    smooth[im1, jR, k] == Int8(1) && smooth[i, jR, k] == Int8(1) && smooth[ip1, jR, k] == Int8(1)
                ok && return RelativisticHydro._rmhd_deconv4_1d(
                    @inbounds(phi_a[im1, j, k]), @inbounds(phi_a[i, j, k]), @inbounds(phi_a[ip1, j, k])) * inv_area
            end
            return f0
        end
    end
    # D == 3: transverse 2D deconvolution in plane (J, K)
    J = mod1(A + 1, 3)
    K = mod1(A + 2, 3)
    coord = (i, j, k)
    pA, pJ, pK = coord[A], coord[J], coord[K]
    aL = _rmhd_w5_cell_coord(pA - 1, cells[A], padded[A], wrap[A])
    aR = _rmhd_w5_cell_coord(pA, cells[A], padded[A], wrap[A])
    if _rmhd_w5_has6(pJ, cells[J], wrap[J]) && _rmhd_w5_has6(pK, cells[K], wrap[K])
        jm2 = _rmhd_w5_cell_coord(pJ - 2, cells[J], padded[J], wrap[J])
        jm1 = _rmhd_w5_cell_coord(pJ - 1, cells[J], padded[J], wrap[J])
        jp1 = _rmhd_w5_cell_coord(pJ + 1, cells[J], padded[J], wrap[J])
        jp2 = _rmhd_w5_cell_coord(pJ + 2, cells[J], padded[J], wrap[J])
        km2 = _rmhd_w5_cell_coord(pK - 2, cells[K], padded[K], wrap[K])
        km1 = _rmhd_w5_cell_coord(pK - 1, cells[K], padded[K], wrap[K])
        kp1 = _rmhd_w5_cell_coord(pK + 1, cells[K], padded[K], wrap[K])
        kp2 = _rmhd_w5_cell_coord(pK + 2, cells[K], padded[K], wrap[K])
        ok = true
        @inbounds for side in (aL, aR)
            ok = ok && smooth[_rmhd_w5_idx3(side, pJ, pK, Val(A))] == Int8(1) &&
                smooth[_rmhd_w5_idx3(side, jm2, pK, Val(A))] == Int8(1) && smooth[_rmhd_w5_idx3(side, jm1, pK, Val(A))] == Int8(1) &&
                smooth[_rmhd_w5_idx3(side, jp1, pK, Val(A))] == Int8(1) && smooth[_rmhd_w5_idx3(side, jp2, pK, Val(A))] == Int8(1) &&
                smooth[_rmhd_w5_idx3(side, pJ, km2, Val(A))] == Int8(1) && smooth[_rmhd_w5_idx3(side, pJ, km1, Val(A))] == Int8(1) &&
                smooth[_rmhd_w5_idx3(side, pJ, kp1, Val(A))] == Int8(1) && smooth[_rmhd_w5_idx3(side, pJ, kp2, Val(A))] == Int8(1) &&
                smooth[_rmhd_w5_idx3(side, jm1, km1, Val(A))] == Int8(1) && smooth[_rmhd_w5_idx3(side, jp1, km1, Val(A))] == Int8(1) &&
                smooth[_rmhd_w5_idx3(side, jm1, kp1, Val(A))] == Int8(1) && smooth[_rmhd_w5_idx3(side, jp1, kp1, Val(A))] == Int8(1)
        end
        if ok
            @inbounds begin
                v0 = phi_a[_rmhd_w5_idx3(pA, pJ, pK, Val(A))]
                d2j = phi_a[_rmhd_w5_idx3(pA, jm1, pK, Val(A))] - T(2) * v0 + phi_a[_rmhd_w5_idx3(pA, jp1, pK, Val(A))]
                d2k = phi_a[_rmhd_w5_idx3(pA, pJ, km1, Val(A))] - T(2) * v0 + phi_a[_rmhd_w5_idx3(pA, pJ, kp1, Val(A))]
                d4j = phi_a[_rmhd_w5_idx3(pA, jm2, pK, Val(A))] - T(4) * phi_a[_rmhd_w5_idx3(pA, jm1, pK, Val(A))] + T(6) * v0 -
                    T(4) * phi_a[_rmhd_w5_idx3(pA, jp1, pK, Val(A))] + phi_a[_rmhd_w5_idx3(pA, jp2, pK, Val(A))]
                d4k = phi_a[_rmhd_w5_idx3(pA, pJ, km2, Val(A))] - T(4) * phi_a[_rmhd_w5_idx3(pA, pJ, km1, Val(A))] + T(6) * v0 -
                    T(4) * phi_a[_rmhd_w5_idx3(pA, pJ, kp1, Val(A))] + phi_a[_rmhd_w5_idx3(pA, pJ, kp2, Val(A))]
                d2jk = (phi_a[_rmhd_w5_idx3(pA, jm1, km1, Val(A))] - T(2) * phi_a[_rmhd_w5_idx3(pA, pJ, km1, Val(A))] + phi_a[_rmhd_w5_idx3(pA, jp1, km1, Val(A))]) - T(2) * d2j +
                    (phi_a[_rmhd_w5_idx3(pA, jm1, kp1, Val(A))] - T(2) * phi_a[_rmhd_w5_idx3(pA, pJ, kp1, Val(A))] + phi_a[_rmhd_w5_idx3(pA, jp1, kp1, Val(A))])
            end
            return (v0 - (d2j + d2k) / T(24) + (T(3) / T(640)) * (d4j + d4k) + d2jk / T(576)) * inv_area
        end
    elseif _rmhd_w5_has4(pJ, cells[J], wrap[J]) && _rmhd_w5_has4(pK, cells[K], wrap[K])
        jm1 = _rmhd_w5_cell_coord(pJ - 1, cells[J], padded[J], wrap[J])
        jp1 = _rmhd_w5_cell_coord(pJ + 1, cells[J], padded[J], wrap[J])
        km1 = _rmhd_w5_cell_coord(pK - 1, cells[K], padded[K], wrap[K])
        kp1 = _rmhd_w5_cell_coord(pK + 1, cells[K], padded[K], wrap[K])
        ok = true
        @inbounds for side in (aL, aR)
            ok = ok && smooth[_rmhd_w5_idx3(side, pJ, pK, Val(A))] == Int8(1) &&
                smooth[_rmhd_w5_idx3(side, jm1, pK, Val(A))] == Int8(1) && smooth[_rmhd_w5_idx3(side, jp1, pK, Val(A))] == Int8(1) &&
                smooth[_rmhd_w5_idx3(side, pJ, km1, Val(A))] == Int8(1) && smooth[_rmhd_w5_idx3(side, pJ, kp1, Val(A))] == Int8(1)
        end
        if ok
            @inbounds begin
                v0 = phi_a[_rmhd_w5_idx3(pA, pJ, pK, Val(A))]
                d2 = (phi_a[_rmhd_w5_idx3(pA, jm1, pK, Val(A))] + phi_a[_rmhd_w5_idx3(pA, jp1, pK, Val(A))] +
                    phi_a[_rmhd_w5_idx3(pA, pJ, km1, Val(A))] + phi_a[_rmhd_w5_idx3(pA, pJ, kp1, Val(A))]) - T(4) * v0
            end
            return (v0 - d2 / T(24)) * inv_area
        end
    end
    return f0
end

@inline function _rmhd_w5_face_to_cell_b(
    b_pt_a, i::Int, j::Int, k::Int,
    cells::NTuple{3,Int}, face_dims::NTuple{3,Int}, wrap::NTuple{3,Bool},
    ::Val{A},
) where {A}
    T = eltype(b_pt_a)
    coord = (i, j, k)
    p = coord[A]
    if _rmhd_w5_has6(p, cells[A], wrap[A])
        fm2 = _rmhd_w5_face_coord(p - 2, cells[A], face_dims[A], wrap[A])
        fm1 = _rmhd_w5_face_coord(p - 1, cells[A], face_dims[A], wrap[A])
        f0 = _rmhd_w5_face_coord(p, cells[A], face_dims[A], wrap[A])
        f1 = _rmhd_w5_face_coord(p + 1, cells[A], face_dims[A], wrap[A])
        f2 = _rmhd_w5_face_coord(p + 2, cells[A], face_dims[A], wrap[A])
        f3 = _rmhd_w5_face_coord(p + 3, cells[A], face_dims[A], wrap[A])
        @inbounds return RelativisticHydro._rmhd_face_to_center6(
            b_pt_a[_rmhd_w5_idx_a(i, j, k, fm2, Val(A))], b_pt_a[_rmhd_w5_idx_a(i, j, k, fm1, Val(A))],
            b_pt_a[_rmhd_w5_idx_a(i, j, k, f0, Val(A))], b_pt_a[_rmhd_w5_idx_a(i, j, k, f1, Val(A))],
            b_pt_a[_rmhd_w5_idx_a(i, j, k, f2, Val(A))], b_pt_a[_rmhd_w5_idx_a(i, j, k, f3, Val(A))])
    elseif _rmhd_w5_has4(p, cells[A], wrap[A])
        fm1 = _rmhd_w5_face_coord(p - 1, cells[A], face_dims[A], wrap[A])
        f0 = _rmhd_w5_face_coord(p, cells[A], face_dims[A], wrap[A])
        f1 = _rmhd_w5_face_coord(p + 1, cells[A], face_dims[A], wrap[A])
        f2 = _rmhd_w5_face_coord(p + 2, cells[A], face_dims[A], wrap[A])
        @inbounds return RelativisticHydro._rmhd_face_to_center4(
            b_pt_a[_rmhd_w5_idx_a(i, j, k, fm1, Val(A))], b_pt_a[_rmhd_w5_idx_a(i, j, k, f0, Val(A))],
            b_pt_a[_rmhd_w5_idx_a(i, j, k, f1, Val(A))], b_pt_a[_rmhd_w5_idx_a(i, j, k, f2, Val(A))])
    end
    f0 = _rmhd_w5_face_coord(p, cells[A], face_dims[A], wrap[A])
    f1 = _rmhd_w5_face_coord(p + 1, cells[A], face_dims[A], wrap[A])
    @inbounds return T(0.5) * (b_pt_a[_rmhd_w5_idx_a(i, j, k, f0, Val(A))] + b_pt_a[_rmhd_w5_idx_a(i, j, k, f1, Val(A))])
end

@inline function _rmhd_w5_corner_states(
    model::RelativisticHydro.GammaLawRMHD{T},
    q_pt, face_L_j, face_R_j, face_L_k, face_R_k,
    b_pt_j, b_pt_k,
    p::CartesianIndex{3}, ::Val{J}, ::Val{K}, mode::Val{M},
) where {T,J,K,M}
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

        sw_jk, nw_jk = RelativisticHydro._rmhd_weno5z_state_pair_nothrow(
            face_L_j[p - 3 * sk], face_L_j[p - 2 * sk], face_L_j[p - sk],
            face_L_j[p], face_L_j[p + sk], face_L_j[p + 2 * sk], mode)
        se_jk, ne_jk = RelativisticHydro._rmhd_weno5z_state_pair_nothrow(
            face_R_j[p - 3 * sk], face_R_j[p - 2 * sk], face_R_j[p - sk],
            face_R_j[p], face_R_j[p + sk], face_R_j[p + 2 * sk], mode)
        sw_kj, se_kj = RelativisticHydro._rmhd_weno5z_state_pair_nothrow(
            face_L_k[p - 3 * sj], face_L_k[p - 2 * sj], face_L_k[p - sj],
            face_L_k[p], face_L_k[p + sj], face_L_k[p + 2 * sj], mode)
        nw_kj, ne_kj = RelativisticHydro._rmhd_weno5z_state_pair_nothrow(
            face_R_k[p - 3 * sj], face_R_k[p - 2 * sj], face_R_k[p - sj],
            face_R_k[p], face_R_k[p + sj], face_R_k[p + 2 * sj], mode)

        q_sw = q_pt[p - sj - sk]
        q_se = q_pt[p - sk]
        q_nw = q_pt[p - sj]
        q_ne = q_pt[p]
    end
    half = T(0.5)
    sw = half * (first(RelativisticHydro._rmhd_weno5z_limit_state_nothrow(model, q_sw, sw_jk, mode)) +
                 first(RelativisticHydro._rmhd_weno5z_limit_state_nothrow(model, q_sw, sw_kj, mode)))
    se = half * (first(RelativisticHydro._rmhd_weno5z_limit_state_nothrow(model, q_se, se_jk, mode)) +
                 first(RelativisticHydro._rmhd_weno5z_limit_state_nothrow(model, q_se, se_kj, mode)))
    nw = half * (first(RelativisticHydro._rmhd_weno5z_limit_state_nothrow(model, q_nw, nw_jk, mode)) +
                 first(RelativisticHydro._rmhd_weno5z_limit_state_nothrow(model, q_nw, nw_kj, mode)))
    ne = half * (first(RelativisticHydro._rmhd_weno5z_limit_state_nothrow(model, q_ne, ne_jk, mode)) +
                 first(RelativisticHydro._rmhd_weno5z_limit_state_nothrow(model, q_ne, ne_kj, mode)))
    corners = (
        setindex(setindex(sw, bj_lo, 5 + J), bk_lo, 5 + K),
        setindex(setindex(se, bj_lo, 5 + J), bk_hi, 5 + K),
        setindex(setindex(nw, bj_hi, 5 + J), bk_lo, 5 + K),
        setindex(setindex(ne, bj_hi, 5 + J), bk_hi, 5 + K),
    )
    return corners, bj_lo, bj_hi, bk_lo, bk_hi
end

"""
    _rmhd_weno5_transport_rates!(transport, state, model, geometry, spacing, dimension; ...)

Unified 1D/2D/3D CPU WENO5-Z transport with 6th-order smoothness-gated
deconvolution/convolution, convex positivity-preserving limiting, and exact
`div B = 0` UCT-HLL/HLLD electric fields. Works identically for serial
(periodic and physical BC) and MPI-partitioned stages with `NG >= 3`.
"""
function _rmhd_weno5_transport_rates!(
    transport::RMHDStageTransport{T},
    state::RMHDStructuredStageState{T},
    model::RelativisticHydro.GammaLawRMHD{T},
    geometry::RMHDStructuredStageGeometry{T},
    spacing::NTuple{3,T},
    dimension::Val{D};
    boundary=nothing,
    stats=nothing,
    riemann::Symbol=:hll,
    velocity_reconstruction::Symbol=:velocity,
    partitioned::Bool=false,
) where {T,D}
    if riemann === :hlld
        if velocity_reconstruction === :four_velocity
            return _rmhd_weno5_transport_rates_impl!(
                transport, state, model, geometry, spacing, dimension,
                boundary, stats, partitioned, Val(:hlld), Val(:four_velocity))
        else
            return _rmhd_weno5_transport_rates_impl!(
                transport, state, model, geometry, spacing, dimension,
                boundary, stats, partitioned, Val(:hlld), Val(:velocity))
        end
    elseif velocity_reconstruction === :four_velocity
        return _rmhd_weno5_transport_rates_impl!(
            transport, state, model, geometry, spacing, dimension,
            boundary, stats, partitioned, Val(:hll), Val(:four_velocity))
    else
        return _rmhd_weno5_transport_rates_impl!(
            transport, state, model, geometry, spacing, dimension,
            boundary, stats, partitioned, Val(:hll), Val(:velocity))
    end
end

function _rmhd_weno5_transport_rates_impl!(
    transport::RMHDStageTransport{T},
    state::RMHDStructuredStageState{T},
    model::RelativisticHydro.GammaLawRMHD{T},
    geometry::RMHDStructuredStageGeometry{T},
    spacing::NTuple{3,T},
    dimension::Val{D},
    boundary,
    stats,
    partitioned::Bool,
    ::Val{R},
    ::Val{M},
) where {T,D,R,M}
    NG >= 3 || throw(ArgumentError("WENO5-Z RMHD transport requires NG >= 3"))
    cells = geometry.dimensions
    all(>=(2), cells[1:D]) || throw(ArgumentError("WENO5-Z RMHD transport requires nondegenerate active axes"))
    all(v -> isfinite(v) && v > zero(T), spacing) || throw(ArgumentError("invalid RMHD Cartesian spacing"))

    padded = size(state.U)[1:3]
    face_dims = size(state.faces[1])
    periodic_axes = boundary === nothing ? (true, true, true) : boundary.periodic
    apply_hi = boundary === nothing ? (false, false, false) : boundary.apply_hi
    wrap = ntuple(d -> d <= D && periodic_axes[d] && !partitioned, 3)

    origin = CartesianIndex(NG + 1, NG + 1, NG + 1)
    areas = ntuple(a -> geometry.metrics[4 * (a - 1) + 1][origin], 3)
    axes_v = (Val(1), Val(2), Val(3))

    active_ranges = ntuple(d -> d <= D ? (1:padded[d]) : ((NG + 1):(NG + 1)), 3)
    active_box = CartesianIndices(active_ranges)

    # 1. Cell smoothness indicator
    smooth = fill(Int8(1), padded)
    for idx in active_box
        @inbounds smooth[idx] = _rmhd_w5_smooth_cell(
            state.primitive, idx[1], idx[2], idx[3], cells, padded, wrap, dimension)
    end

    # 2. Face magnetic field transverse deconvolution -> point face normal B
    b_pt = ntuple(Val(D)) do a
        arr = Array{T,3}(undef, face_dims)
        f_ranges = ntuple(d -> d == a ? (1:face_dims[d]) : active_ranges[d], 3)
        for idx in CartesianIndices(f_ranges)
            @inbounds arr[idx] = _rmhd_w5_face_deconv_point(
                state.faces[a], smooth, areas[a], idx[1], idx[2], idx[3],
                cells, padded, wrap, axes_v[a], dimension)
        end
        arr
    end

    # 3. Cell-average to point-value 6th-order gated deconvolution -> q_pt
    q_pt = Array{SVector{8,T},3}(undef, padded)
    inv_areas = map(inv, areas)
    for idx in active_box
        i, j, k = Tuple(idx)
        q_avg = SVector{8,T}(ntuple(c -> @inbounds(state.primitive[i, j, k, c]), Val(8)))
        if @inbounds smooth[idx] == Int8(0)
            @inbounds q_pt[idx] = q_avg
            continue
        end
        u_pt = SVector{5,T}(ntuple(c -> _rmhd_w5_deconv_u_component(
            state.U, i, j, k, c, cells, padded, wrap, dimension), Val(5)))
        bx_c = _rmhd_w5_face_to_cell_b(b_pt[1], i, j, k, cells, face_dims, wrap, Val(1))
        by_c = D >= 2 ?
            _rmhd_w5_face_to_cell_b(b_pt[2], i, j, k, cells, face_dims, wrap, Val(2)) :
            _rmhd_w5_deconv_scalar3d(state.faces[2], i, j, k, cells, padded, wrap, Val(1)) * inv_areas[2]
        bz_c = D == 3 ?
            _rmhd_w5_face_to_cell_b(b_pt[3], i, j, k, cells, face_dims, wrap, Val(3)) :
            _rmhd_w5_deconv_scalar3d(state.faces[3], i, j, k, cells, padded, wrap, dimension) * inv_areas[3]
        qp, sm = RelativisticHydro._rmhd_deconv_cell_nothrow(
            model, q_avg, u_pt, SVector{3,T}(bx_c, by_c, bz_c),
            q_avg[1], q_avg[1], q_avg[5], q_avg[5])
        @inbounds begin
            q_pt[idx] = qp
            smooth[idx] = sm
        end
    end

    # 4. Face WENO5-Z reconstruction + convex positivity limiting
    face_L = ntuple(_ -> Array{SVector{8,T},3}(undef, padded), Val(D))
    face_R = ntuple(_ -> Array{SVector{8,T},3}(undef, padded), Val(D))
    cell_theta = ones(T, cells)
    offset = CartesianIndex(NG, NG, NG)

    for a in 1:D
        step_a = _rmhd_w5_step(a)
        r_box = CartesianIndices(ntuple(d -> begin
            if d == a
                (NG + 1):(NG + cells[d] + 1)
            elseif d <= D
                (NG - 2):(NG + cells[d] + 2 + Int(apply_hi[d]))
            else
                (NG + 1):(NG + 1)
            end
        end, 3))
        fL = face_L[a]
        fR = face_R[a]
        for p in r_box
            @inbounds begin
                s1 = q_pt[p - 3 * step_a]
                s2 = q_pt[p - 2 * step_a]
                s3 = q_pt[p - step_a]
                s4 = q_pt[p]
                s5 = q_pt[p + step_a]
                s6 = q_pt[p + 2 * step_a]
            end
            rawL, rawR = RelativisticHydro._rmhd_weno5z_state_pair_nothrow(s1, s2, s3, s4, s5, s6, Val(M))
            limL, thL = RelativisticHydro._rmhd_weno5z_limit_state_nothrow(model, s3, rawL, Val(M))
            limR, thR = RelativisticHydro._rmhd_weno5z_limit_state_nothrow(model, s4, rawR, Val(M))
            @inbounds begin
                fL[p] = limL
                fR[p] = limR
            end
            # Record per-cell positivity telemetry on owned cells
            cL = p - step_a - offset
            if 1 <= cL[1] <= cells[1] && 1 <= cL[2] <= cells[2] && 1 <= cL[3] <= cells[3]
                @inbounds cell_theta[cL] = min(cell_theta[cL], thL)
            end
            cR = p - offset
            if 1 <= cR[1] <= cells[1] && 1 <= cR[2] <= cells[2] && 1 <= cR[3] <= cells[3]
                @inbounds cell_theta[cR] = min(cell_theta[cR], thR)
            end
        end
    end

    min_theta = minimum(cell_theta)
    limited = count(<(one(T)), cell_theta)
    foreach(buffer -> fill!(buffer, zero(T)), (transport.fluxes..., transport.edges...))

    # 5. Dimension-specific Riemann solve, transverse conv6, and CT/UCT edge EMFs
    if D == 1
        nx = cells[1]
        j0 = NG + 1; k0 = NG + 1
        halo = STRUCTURED_FLUX_TANGENTIAL_HALO
        normals = (SVector{3,T}(1, 0, 0), SVector{3,T}(0, 1, 0), SVector{3,T}(0, 0, 1))
        max_speed = zero(T)
        for i in 1:(nx + Int(apply_hi[1]))
            p = CartesianIndex(NG + i, j0, k0)
            bn = @inbounds b_pt[1][p]
            left = setindex(@inbounds(face_L[1][p]), bn, 6)
            right = setindex(@inbounds(face_R[1][p]), bn, 6)
            face = _rmhd_w5_line_face(model, left, right, normals[1], areas[1], state.faces[1][p], Val(R))
            for c in 1:9
                @inbounds transport.fluxes[1][i, 1 + halo, 1 + halo, c] = face.slots[c]
            end
            max_speed = max(max_speed, -face.wave_left, face.wave_right)
            for dir in 2:3
                tangent = normals[dir]
                emf = ct_project_face_flux_to_edge_emf(face.total[6], face.total[7], face.total[8],
                    normals[1][1], normals[1][2], normals[1][3],
                    tangent[1], tangent[2], tangent[3], areas[1], face.normal_emf) * spacing[dir]
                if partitioned
                    @inbounds transport.edges[dir][i, 1, 1] = emf
                else
                    transport.edges[dir][i, :, :] .= emf
                end
            end
        end
        for a in 2:3, i in 1:nx
            p = CartesianIndex(NG + i, j0, k0)
            qp = @inbounds q_pt[p]
            face = _rmhd_w5_line_face(model, qp, qp, normals[a], areas[a], state.faces[a][p], Val(R))
            at = (i + halo, 1 + (a == 2 ? 0 : halo), 1 + (a == 3 ? 0 : halo))
            for c in 1:9
                @inbounds transport.fluxes[a][at..., c] = face.slots[c]
            end
        end
        if !partitioned
            transport.fluxes[2][:, 2, :, :] .= transport.fluxes[2][:, 1, :, :]
            transport.fluxes[3][:, :, 2, :] .= transport.fluxes[3][:, :, 1, :]
            if periodic_axes[1] && !apply_hi[1]
                transport.fluxes[1][nx + 1, :, :, :] .= transport.fluxes[1][1, :, :, :]
                for dir in 2:3
                    transport.edges[dir][nx + 1, :, :] .= transport.edges[dir][1, :, :]
                end
            end
        end
        boundary !== nothing && rmhd_zero_conducting_wall_edges!(transport, cells, boundary)
        rate = max_speed / spacing[1]
        if stats !== nothing
            hasproperty(stats, :max_rate) && (stats.max_rate[] = rate)
            hasproperty(stats, :minimum) && (stats.minimum[] = min(stats.minimum[], min_theta))
            hasproperty(stats, :limited) && (stats.limited[] += limited)
        end
        return (rate,)
    end

    # 2D and 3D point face Riemann solves
    FaceT = NamedTuple{(:flux, :lower_speed, :upper_speed, :normal_field),Tuple{SVector{8,T},T,T,T}}
    normals = (SVector{3,T}(1, 0, 0), SVector{3,T}(0, 1, 0), SVector{3,T}(0, 0, 1))
    pt_faces = ntuple(Val(D)) do a
        cache = Array{FaceT,3}(undef, padded)
        fbox = CartesianIndices(ntuple(d -> begin
            if d == a
                (NG + 1):(NG + cells[d] + Int(apply_hi[d]))
            elseif d <= D
                (NG - 1):(NG + cells[d] + 2)
            else
                (NG + 1):(NG + 1)
            end
        end, 3))
        fL = face_L[a]; fR = face_R[a]; bp = b_pt[a]; nvec = normals[a]; sa = _rmhd_w5_step(a)
        for p in fbox
            bn = @inbounds bp[p]
            left = setindex(@inbounds(fL[p]), bn, 5 + a)
            right = setindex(@inbounds(fR[p]), bn, 5 + a)
            hll_fb = R === :hlld &&
                (@inbounds(smooth[p - sa]) == Int8(0) || @inbounds(smooth[p]) == Int8(0)) &&
                (_rmhd_w5_is_low_beta(left) || _rmhd_w5_is_low_beta(right))
            face = hll_fb ?
                _rmhd_face_cpu(model, left, right, nvec, Val(:hll)) :
                _rmhd_face_cpu(model, left, right, nvec, Val(R))
            @inbounds cache[p] = (; face..., normal_field=bn)
        end
        cache
    end

    # Smoothness-gated transverse 6th-order flux convolution -> transport.fluxes[a]
    halo = STRUCTURED_FLUX_TANGENTIAL_HALO
    for a in 1:D
        shift = CartesianIndex(ntuple(d -> d == a ? 0 : halo, 3))
        store_box = CartesianIndices(ntuple(d -> d == a ? (1:(cells[d] + Int(apply_hi[d]))) : (1:cells[d]), 3))
        pf = pt_faces[a]
        sa = _rmhd_w5_step(a)
        area_a = areas[a]
        if D == 2
            t = 3 - a
            st = _rmhd_w5_step(t)
            for loc in store_box
                p = loc + offset
                pL = p - sa
                @inbounds ok = smooth[pL - 2 * st] == Int8(1) && smooth[pL - st] == Int8(1) && smooth[pL] == Int8(1) &&
                    smooth[pL + st] == Int8(1) && smooth[pL + 2 * st] == Int8(1) &&
                    smooth[p - 2 * st] == Int8(1) && smooth[p - st] == Int8(1) && smooth[p] == Int8(1) &&
                    smooth[p + st] == Int8(1) && smooth[p + 2 * st] == Int8(1)
                flux_vec = if ok
                    @inbounds begin
                        fm2 = pf[p - 2 * st].flux
                        fm1 = pf[p - st].flux
                        f0 = pf[p].flux
                        fp1 = pf[p + st].flux
                        fp2 = pf[p + 2 * st].flux
                    end
                    SVector{8,T}(ntuple(c -> RelativisticHydro._rmhd_conv6_1d(fm2[c], fm1[c], f0[c], fp1[c], fp2[c]), Val(8)))
                else
                    @inbounds pf[p].flux
                end
                tgt = loc + shift
                @inbounds for c in 1:8
                    transport.fluxes[a][tgt, c] = flux_vec[c] * area_a
                end
            end
        else # D == 3
            t1 = mod1(a + 1, 3)
            t2 = mod1(a + 2, 3)
            s1 = _rmhd_w5_step(t1)
            s2 = _rmhd_w5_step(t2)
            for loc in store_box
                p = loc + offset
                pL = p - sa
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
                flux_vec = if ok
                    @inbounds begin
                        f0 = pf[p].flux
                        fm21 = pf[p - 2 * s1].flux; fm11 = pf[p - s1].flux; fp11 = pf[p + s1].flux; fp21 = pf[p + 2 * s1].flux
                        fm22 = pf[p - 2 * s2].flux; fm12 = pf[p - s2].flux; fp12 = pf[p + s2].flux; fp22 = pf[p + 2 * s2].flux
                        fmm = pf[p - s1 - s2].flux; fpm = pf[p + s1 - s2].flux; fmp = pf[p - s1 + s2].flux; fpp = pf[p + s1 + s2].flux
                    end
                    SVector{8,T}(ntuple(Val(8)) do c
                        v0 = f0[c]
                        d2_1 = fm11[c] - T(2) * v0 + fp11[c]
                        d2_2 = fm12[c] - T(2) * v0 + fp12[c]
                        d4_1 = fm21[c] - T(4) * fm11[c] + T(6) * v0 - T(4) * fp11[c] + fp21[c]
                        d4_2 = fm22[c] - T(4) * fm12[c] + T(6) * v0 - T(4) * fp12[c] + fp22[c]
                        d2_12 = (fmm[c] - T(2) * fm12[c] + fpm[c]) - T(2) * d2_1 + (fmp[c] - T(2) * fp12[c] + fpp[c])
                        v0 + (d2_1 + d2_2) / T(24) - (T(17) / T(5760)) * (d4_1 + d4_2) + d2_12 / T(576)
                    end)
                else
                    @inbounds pf[p].flux
                end
                tgt = loc + shift
                @inbounds for c in 1:8
                    transport.fluxes[a][tgt, c] = flux_vec[c] * area_a
                end
            end
        end
        if !partitioned && periodic_axes[a] && !apply_hi[a]
            selectdim(transport.fluxes[a], a, cells[a] + 1) .= selectdim(transport.fluxes[a], a, 1)
        end
    end

    # 6. Symmetric 5th-order UCT edge EMFs (and 3D line conv6 along edge axis)
    if D == 2
        nx, ny, _ = cells
        dx, dy, dz = spacing
        inv_ax, inv_ay = inv(areas[1]), inv(areas[2])
        sx_step = CartesianIndex(1, 0, 0)
        sy_step = CartesianIndex(0, 1, 0)
        planar_rate = zero(T)
        for j in 1:(ny + Int(apply_hi[2])), i in 1:(nx + Int(apply_hi[1]))
            p = CartesianIndex(NG + i, NG + j, NG + 1)
            corners, bx_lo, bx_hi, by_lo, by_hi = _rmhd_w5_corner_states(
                model, q_pt, face_L[1], face_R[1], face_L[2], face_R[2],
                b_pt[1], b_pt[2], p, Val(1), Val(2), Val(M))
            hll_fb = R === :hlld &&
                (@inbounds(smooth[p - sx_step - sy_step]) == Int8(0) || @inbounds(smooth[p - sy_step]) == Int8(0) ||
                 @inbounds(smooth[p - sx_step]) == Int8(0) || @inbounds(smooth[p]) == Int8(0)) &&
                (_rmhd_w5_is_low_beta(corners[1]) || _rmhd_w5_is_low_beta(corners[2]) ||
                 _rmhd_w5_is_low_beta(corners[3]) || _rmhd_w5_is_low_beta(corners[4]))
            ez, sx_rate, sy_rate = hll_fb ?
                _rmhd_uct_cpu(model, corners, pt_faces[1][p - sy_step], pt_faces[1][p],
                    pt_faces[2][p - sx_step], pt_faces[2][p], by_hi - by_lo, bx_hi - bx_lo,
                    Val(1), Val(2), Val(:hll)) :
                _rmhd_uct_cpu(model, corners, pt_faces[1][p - sy_step], pt_faces[1][p],
                    pt_faces[2][p - sx_step], pt_faces[2][p], by_hi - by_lo, bx_hi - bx_lo,
                    Val(1), Val(2), Val(R))
            planar_rate = max(planar_rate, sx_rate / dx + sy_rate / dy)
            # Use face-averaged (conv6) F_y(Bz) and F_x(Bz) for 5th-order 2D Bz evolution
            fy_bz = i <= nx ? (transport.fluxes[2][i + halo, j, 1 + halo, 8] * inv_ay) : pt_faces[2][p].flux[8]
            fx_bz = j <= ny ? (transport.fluxes[1][i, j + halo, 1 + halo, 8] * inv_ax) : pt_faces[1][p].flux[8]
            if partitioned
                @inbounds begin
                    transport.edges[1][i, j, 1] = -dx * fy_bz
                    transport.edges[2][i, j, 1] = dy * fx_bz
                    transport.edges[3][i, j, 1] = dz * ez
                end
            else
                transport.edges[1][i, j, :] .= -dx * fy_bz
                transport.edges[2][i, j, :] .= dy * fx_bz
                transport.edges[3][i, j, :] .= dz * ez
            end
        end
        if !partitioned
            for e in 1:3
                if periodic_axes[1] && !apply_hi[1]
                    transport.edges[e][nx + 1, :, :] .= transport.edges[e][1, :, :]
                end
                if periodic_axes[2] && !apply_hi[2]
                    transport.edges[e][:, ny + 1, :] .= transport.edges[e][:, 1, :]
                end
            end
        end
        boundary !== nothing && rmhd_zero_conducting_wall_edges!(transport, cells, boundary)
        if stats !== nothing
            hasproperty(stats, :minimum) && (stats.minimum[] = min(stats.minimum[], min_theta))
            hasproperty(stats, :limited) && (stats.limited[] += limited)
        end
        return (planar_rate,)
    end

    # D == 3: point UCT EMFs on 2 ghost layers along edge axis + smoothness-gated 1D conv6
    bounds = MVector{3,T}(zero(T), zero(T), zero(T))
    edge_pt = Array{T,3}(undef, padded)
    for a in 1:3
        j = mod1(a + 1, 3)
        k = mod1(a + 2, 3)
        sa = _rmhd_w5_step(a)
        sj = _rmhd_w5_step(j)
        sk = _rmhd_w5_step(k)
        val_j = axes_v[j]; val_k = axes_v[k]
        pt_box = CartesianIndices(ntuple(d -> begin
            if d == a
                (NG - 1):(NG + cells[d] + 2)
            else
                (NG + 1):(NG + cells[d] + Int(apply_hi[d]))
            end
        end, 3))
        for p in pt_box
            corners, bj_lo, bj_hi, bk_lo, bk_hi = _rmhd_w5_corner_states(
                model, q_pt, face_L[j], face_R[j], face_L[k], face_R[k],
                b_pt[j], b_pt[k], p, val_j, val_k, Val(M))
            hll_fb = R === :hlld &&
                (@inbounds(smooth[p - sj - sk]) == Int8(0) || @inbounds(smooth[p - sk]) == Int8(0) ||
                 @inbounds(smooth[p - sj]) == Int8(0) || @inbounds(smooth[p]) == Int8(0)) &&
                (_rmhd_w5_is_low_beta(corners[1]) || _rmhd_w5_is_low_beta(corners[2]) ||
                 _rmhd_w5_is_low_beta(corners[3]) || _rmhd_w5_is_low_beta(corners[4]))
            ea, speed_j, speed_k = hll_fb ?
                _rmhd_uct_cpu(model, corners, pt_faces[j][p - sk], pt_faces[j][p],
                    pt_faces[k][p - sj], pt_faces[k][p], bk_hi - bk_lo, bj_hi - bj_lo,
                    val_j, val_k, Val(:hll)) :
                _rmhd_uct_cpu(model, corners, pt_faces[j][p - sk], pt_faces[j][p],
                    pt_faces[k][p - sj], pt_faces[k][p], bk_hi - bk_lo, bj_hi - bj_lo,
                    val_j, val_k, Val(R))
            @inbounds edge_pt[p] = ea
            if NG < p[a] <= NG + cells[a]
                bounds[j] = max(bounds[j], speed_j)
                bounds[k] = max(bounds[k], speed_k)
            end
        end
        edge_out = transport.edges[a]
        ebox = CartesianIndices(ntuple(d -> 1:(cells[d] + Int(d != a && apply_hi[d])), 3))
        sp_a = spacing[a]
        for loc in ebox
            p = loc + offset
            ok = true
            @inbounds for da in -2:2
                q = p + da * sa
                ok = ok && smooth[q - sj - sk] == Int8(1) && smooth[q - sk] == Int8(1) &&
                    smooth[q - sj] == Int8(1) && smooth[q] == Int8(1)
            end
            val = ok ? RelativisticHydro._rmhd_conv6_1d(
                @inbounds(edge_pt[p - 2 * sa]), @inbounds(edge_pt[p - sa]), @inbounds(edge_pt[p]),
                @inbounds(edge_pt[p + sa]), @inbounds(edge_pt[p + 2 * sa])) : @inbounds(edge_pt[p])
            @inbounds edge_out[loc] = val * sp_a
        end
        if !partitioned
            for idx in CartesianIndices(edge_out)
                all(d -> idx[d] <= cells[d] + Int(d != a && apply_hi[d]), 1:3) && continue
                src = CartesianIndex(ntuple(d -> begin
                    if d == a
                        idx[d] > cells[d] ? (periodic_axes[d] ? 1 : cells[d]) : idx[d]
                    elseif idx[d] > cells[d] + Int(apply_hi[d])
                        periodic_axes[d] ? 1 : idx[d]
                    else
                        idx[d]
                    end
                end, 3))
                all(d -> d == a ? src[d] <= cells[d] : src[d] <= cells[d] + Int(apply_hi[d]), 1:3) || continue
                @inbounds edge_out[idx] = edge_out[src]
            end
        end
    end
    boundary !== nothing && rmhd_zero_conducting_wall_edges!(transport, cells, boundary)
    if stats !== nothing
        hasproperty(stats, :minimum) && (stats.minimum[] = min(stats.minimum[], min_theta))
        hasproperty(stats, :limited) && (stats.limited[] += limited)
    end
    return (bounds[1] / spacing[1], bounds[2] / spacing[2], bounds[3] / spacing[3])
end
