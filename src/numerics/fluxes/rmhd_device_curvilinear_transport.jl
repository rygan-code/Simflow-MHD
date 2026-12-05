# Backend-agnostic low-register GPU kernels (CUDA + ROCm / Julia 1.10 compatible)
# for flat-spacetime curvilinear & multi-block RMHD (MUSCL2 & WENO5-Z, HLL & HLLD,
# velocity & four-velocity, orthonormal face-frame projection, curvilinear SG07 CT,
# precomputed 18-FMA QR cell-B recovery, and atomic multi-block rollback).

struct RMHDCurvilinearDeviceGeometry{A3,A4}
    dimensions::NTuple{3,Int}
    inverse_volume::A3
    metrics::NTuple{12,A3}
    edge_vectors::NTuple{3,NTuple{3,A3}}
    edge_lengths::NTuple{3,A3}
    cell_b_pinv::A4
    active_dimension::Int
    axis_aligned::Bool
    uniform::Bool
end

struct RMHDCurvilinearDeviceBlock{T,S,G,F,E,SV,FSV,SP,R,M,B,L}
    bid::Int
    dimensions::NTuple{3,Int}
    face_bcs::NTuple{6,Int32}
    state::S
    base::S
    candidate::S
    geometry::G
    fluxes::F
    edges::E
    prim_sv::SV
    slopes::SV
    face_L::FSV
    face_R::FSV
    speeds::SP
    rates::R
    rate_summary::M
    marks::B
    status::B
    lease::L
end

# ── Pure device helpers (zero MVector, zero Core.Box, zero dynamic dispatch) ──

@inline function _rmhd_dev_curv_idx(extent::NTuple{3,Int32})
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    (i > extent[1] || j > extent[2] || k > extent[3]) && return nothing
    return CartesianIndex(i, j, k)
end

@inline function _rmhd_dev_curv_step(::Val{1}) return CartesianIndex(1, 0, 0) end
@inline function _rmhd_dev_curv_step(::Val{2}) return CartesianIndex(0, 1, 0) end
@inline function _rmhd_dev_curv_step(::Val{3}) return CartesianIndex(0, 0, 1) end

@inline function _rmhd_dev_curv_shift_axis(ax::Int)
    h = STRUCTURED_FLUX_TANGENTIAL_HALO
    return ax == 1 ? CartesianIndex(0, h, h) :
           ax == 2 ? CartesianIndex(h, 0, h) :
                     CartesianIndex(h, h, 0)
end

# ── Kernel 1: Pack padded 4D primitive array into SVector{8,T} ──

function _rmhd_dev_curv_pack_prim_kernel!(prim_sv, q_arr, status, extent::NTuple{3,Int32})
    idx = _rmhd_dev_curv_idx(extent)
    idx === nothing && return
    if idx == CartesianIndex(1, 1, 1)
        @inbounds status[1] = Int32(0)
    end
    T = eltype(q_arr)
    @inbounds prim_sv[idx] = SVector{8,T}(
        q_arr[idx, 1], q_arr[idx, 2], q_arr[idx, 3], q_arr[idx, 4],
        q_arr[idx, 5], q_arr[idx, 6], q_arr[idx, 7], q_arr[idx, 8],
    )
    return
end

# ── Kernel 2a: 1D MUSCL-MC limited slopes along one axis ──

function _rmhd_dev_curv_muscl_slope_kernel!(
    slopes_out,
    prim_sv,
    status,
    model::RelativisticHydro.GammaLawRMHD{T},
    origin_shift::CartesianIndex{3},
    extent::NTuple{3,Int32},
    axis::Val{A},
    mode::Val{M},
) where {T,A,M}
    loc = _rmhd_dev_curv_idx(extent)
    loc === nothing && return
    p = loc + origin_shift
    step = _rmhd_dev_curv_step(axis)
    @inbounds begin
        qc = prim_sv[p]
        ql = prim_sv[p - step]
        qr = prim_sv[p + step]
    end
    if !RelativisticHydro.primitive_is_admissible(model, qc)
        gpu_atomic_max!(status, 1, Int32(1))
        @inbounds slopes_out[p] = RelativisticHydro._rmhd_nan_svector(SVector{8,T})
        return
    end
    raw = RelativisticHydro._rmhd_raw_axis_slope_nothrow(qc, ql, qr, mode)
    s, th = RelativisticHydro._admissible_muscl_slope_nothrow(model, qc, raw, mode)
    if !(isfinite(th) && all(isfinite, s))
        gpu_atomic_max!(status, 1, Int32(1))
    end
    @inbounds slopes_out[p] = s
    return
end

# ── Kernel 2b: Reconstruct face_L / face_R for MUSCL2 along one axis ──

function _rmhd_dev_curv_muscl_recon_kernel!(
    face_L,
    face_R,
    prim_sv,
    slopes,
    extent::NTuple{3,Int32},
    active_axis::Bool,
    axis::Val{A},
    mode::Val{M},
) where {A,M}
    loc = _rmhd_dev_curv_idx(extent)
    loc === nothing && return
    T = eltype(eltype(prim_sv))
    p = loc + CartesianIndex(NG, NG, NG)
    if !active_axis
        cell_p = CartesianIndex(
            A == 1 ? NG + 1 : p[1],
            A == 2 ? NG + 1 : p[2],
            A == 3 ? NG + 1 : p[3],
        )
        @inbounds begin
            q0 = prim_sv[cell_p]
            face_L[loc] = q0
            face_R[loc] = q0
        end
        return
    end
    step = _rmhd_dev_curv_step(axis)
    pL = p - step
    half = T(0.5)
    @inbounds begin
        qL = RelativisticHydro._rmhd_reconstruct_primitive_nothrow(prim_sv[pL], half * slopes[pL], mode)
        qR = RelativisticHydro._rmhd_reconstruct_primitive_nothrow(prim_sv[p], -half * slopes[p], mode)
        face_L[loc] = qL
        face_R[loc] = qR
    end
    return
end

# ── Kernel 2c: Reconstruct face_L / face_R for WENO5-Z + convex positivity limiting ──

function _rmhd_dev_curv_w5_recon_kernel!(
    face_L,
    face_R,
    prim_sv,
    status,
    model::RelativisticHydro.GammaLawRMHD{T},
    extent::NTuple{3,Int32},
    active_axis::Bool,
    axis::Val{A},
    mode::Val{M},
) where {T,A,M}
    loc = _rmhd_dev_curv_idx(extent)
    loc === nothing && return
    p = loc + CartesianIndex(NG, NG, NG)
    if !active_axis
        cell_p = CartesianIndex(
            A == 1 ? NG + 1 : p[1],
            A == 2 ? NG + 1 : p[2],
            A == 3 ? NG + 1 : p[3],
        )
        @inbounds begin
            q0 = prim_sv[cell_p]
            face_L[loc] = q0
            face_R[loc] = q0
        end
        return
    end
    s1 = _rmhd_dev_curv_step(axis)
    s2 = s1 + s1
    s3 = s2 + s1
    @inbounds begin
        c1 = prim_sv[p - s3]
        c2 = prim_sv[p - s2]
        c3 = prim_sv[p - s1]
        c4 = prim_sv[p]
        c5 = prim_sv[p + s1]
        c6 = prim_sv[p + s2]
    end
    qL_raw, qR_raw = RelativisticHydro._rmhd_weno5z_state_pair_nothrow(c1, c2, c3, c4, c5, c6, mode)
    qL, thL = RelativisticHydro._rmhd_weno5z_limit_state_nothrow(model, c3, qL_raw, mode)
    qR, thR = RelativisticHydro._rmhd_weno5z_limit_state_nothrow(model, c4, qR_raw, mode)
    if !(isfinite(thL) && isfinite(thR) && all(isfinite, qL) && all(isfinite, qR))
        gpu_atomic_max!(status, 1, Int32(1))
    end
    @inbounds begin
        face_L[loc] = qL
        face_R[loc] = qR
    end
    return
end

# ── Kernel 3a: Project face_L / face_R into local orthonormal face frame (in-place, 0 B local_mem) ──

function _rmhd_dev_curv_project_face_kernel!(
    face_L,
    face_R,
    phi_arr,
    m_area,
    m_nx,
    m_ny,
    m_nz,
    extent::NTuple{3,Int32},
)
    loc = _rmhd_dev_curv_idx(extent)
    loc === nothing && return
    T = eltype(phi_arr)
    p = loc + CartesianIndex(NG, NG, NG)
    @inbounds begin
        qL = face_L[loc]
        qR = face_R[loc]
        area = m_area[p]
        bn = phi_arr[p] / area
        n0 = SVector{3,T}(m_nx[p], m_ny[p], m_nz[p])
    end
    n_hat, t1_hat, t2_hat = rmhd_face_orthonormal_frame(n0)
    @inbounds begin
        face_L[loc] = rmhd_rotate_to_face_frame(qL, bn, n_hat, t1_hat, t2_hat)
        face_R[loc] = rmhd_rotate_to_face_frame(qR, bn, n_hat, t1_hat, t2_hat)
    end
    return
end

# ── Kernel 3b: Pure Val(1) face Riemann solve (HLL / HLLD, zero frame/metric live regs!) ──

function _rmhd_dev_curv_face_riemann_kernel!(
    flux_out,
    speed_out,
    face_L,
    face_R,
    model::RelativisticHydro.GammaLawRMHD{T},
    extent::NTuple{3,Int32},
    axis::Val{A},
    riemann::Val{R},
) where {T,A,R}
    loc = _rmhd_dev_curv_idx(extent)
    loc === nothing && return
    @inbounds begin
        qL_loc = face_L[loc]
        qR_loc = face_R[loc]
    end
    res = if R === :hlld
        RelativisticHydro._rmhd_hlld_axis_face_nothrow(model, qL_loc, qR_loc, Val(1))
    else
        RelativisticHydro._rmhd_hll_face_nothrow(model, qL_loc, qR_loc, SVector{3,T}(one(T), zero(T), zero(T)))
    end
    fidx = loc + _rmhd_dev_curv_shift_axis(A)
    @inbounds begin
        flux_out[fidx, 1] = res.flux[1]
        flux_out[fidx, 2] = res.flux[2]
        flux_out[fidx, 3] = res.flux[3]
        flux_out[fidx, 4] = res.flux[4]
        flux_out[fidx, 5] = res.flux[5]
        flux_out[fidx, 6] = res.flux[6]
        flux_out[fidx, 7] = res.flux[7]
        flux_out[fidx, 8] = res.flux[8]
        speed_out[loc] = max(-res.lower_speed, res.upper_speed)
    end
    return
end

# ── Kernel 3c: Rotate local face flux to lab frame, scale by area & check finiteness (0 B local_mem) ──

function _rmhd_dev_curv_rotate_flux_kernel!(
    flux_out,
    speed_out,
    status,
    m_area,
    m_nx,
    m_ny,
    m_nz,
    extent::NTuple{3,Int32},
    axis::Val{A},
) where {A}
    loc = _rmhd_dev_curv_idx(extent)
    loc === nothing && return
    T = eltype(flux_out)
    p = loc + CartesianIndex(NG, NG, NG)
    fidx = loc + _rmhd_dev_curv_shift_axis(A)
    @inbounds begin
        floc = SVector{8,T}(
            flux_out[fidx, 1], flux_out[fidx, 2], flux_out[fidx, 3], flux_out[fidx, 4],
            flux_out[fidx, 5], flux_out[fidx, 6], flux_out[fidx, 7], flux_out[fidx, 8],
        )
        spd = speed_out[loc]
        area = m_area[p]
        n0 = SVector{3,T}(m_nx[p], m_ny[p], m_nz[p])
    end
    n_hat, t1_hat, t2_hat = rmhd_face_orthonormal_frame(n0)
    flux_lab = rmhd_rotate_flux_from_face_frame(floc, n_hat, t1_hat, t2_hat)
    if !(all(isfinite, flux_lab) && isfinite(spd))
        gpu_atomic_max!(status, 1, Int32(1))
    end
    @inbounds begin
        flux_out[fidx, 1] = area * flux_lab[1]
        flux_out[fidx, 2] = area * flux_lab[2]
        flux_out[fidx, 3] = area * flux_lab[3]
        flux_out[fidx, 4] = area * flux_lab[4]
        flux_out[fidx, 5] = area * flux_lab[5]
        flux_out[fidx, 6] = area * flux_lab[6]
        flux_out[fidx, 7] = area * flux_lab[7]
        flux_out[fidx, 8] = area * flux_lab[8]
        flux_out[fidx, 9] = zero(T)
    end
    return
end

# ── Kernel 4: Curvilinear 4-sector SG07 interior & non-interblock edge EMF (zero Riemann solves!) ──

@inline function _rmhd_dev_curv_face_emf_w(
    flux_arr, U_arr, prim_arr,
    m_a, m_nx, m_ny, m_nz,
    face_loc::CartesianIndex{3},
    c_lo::CartesianIndex{3},
    c_hi::CartesianIndex{3},
    t_hat::SVector{3,T},
    fshift::CartesianIndex{3},
) where {T}
    fidx = face_loc + fshift
    pf = face_loc + CartesianIndex(NG, NG, NG)
    @inbounds begin
        area = m_a[pf]
        nx = m_nx[pf]; ny = m_ny[pf]; nz = m_nz[pf]
        fd = flux_arr[fidx, 1]
        fbx = flux_arr[fidx, 6]; fby = flux_arr[fidx, 7]; fbz = flux_arr[fidx, 8]
        d_lo = U_arr[c_lo, 1]; d_hi = U_arr[c_hi, 1]
        vxl = prim_arr[c_lo, 2]; vyl = prim_arr[c_lo, 3]; vzl = prim_arr[c_lo, 4]
        bxl = prim_arr[c_lo, 6]; byl = prim_arr[c_lo, 7]; bzl = prim_arr[c_lo, 8]
        vxr = prim_arr[c_hi, 2]; vyr = prim_arr[c_hi, 3]; vzr = prim_arr[c_hi, 4]
        bxr = prim_arr[c_hi, 6]; byr = prim_arr[c_hi, 7]; bzr = prim_arr[c_hi, 8]
    end
    elx = vzl * byl - vyl * bzl; ely = vxl * bzl - vzl * bxl; elz = vyl * bxl - vxl * byl
    erx = vzr * byr - vyr * bzr; ery = vxr * bzr - vzr * bxr; erz = vyr * bxr - vxr * byr
    e_norm = T(0.5) * ((elx * nx + ely * ny + elz * nz) + (erx * nx + ery * ny + erz * nz))
    emf_t = ct_project_face_flux_to_edge_emf(fbx, fby, fbz, nx, ny, nz, t_hat[1], t_hat[2], t_hat[3], area, e_norm)
    w = _rmhd_curv_face_weight(fd, area, d_lo, d_hi)
    return emf_t, w
end

@inline function _rmhd_dev_curv_cell_et(prim_arr, c::CartesianIndex{3}, t_hat::SVector{3,T}) where {T}
    @inbounds begin
        vx = prim_arr[c, 2]; vy = prim_arr[c, 3]; vz = prim_arr[c, 4]
        bx = prim_arr[c, 6]; by = prim_arr[c, 7]; bz = prim_arr[c, 8]
    end
    ex = vz * by - vy * bz
    ey = vx * bz - vz * bx
    ez = vy * bx - vx * by
    return ex * t_hat[1] + ey * t_hat[2] + ez * t_hat[3]
end

@inline function _rmhd_dev_curv_cidx(ax_j::Int, ax_k::Int, vj::Int, vk::Int, p::CartesianIndex{3})
    i1 = ax_j == 1 ? vj : (ax_k == 1 ? vk : p[1])
    i2 = ax_j == 2 ? vj : (ax_k == 2 ? vk : p[2])
    i3 = ax_j == 3 ? vj : (ax_k == 3 ? vk : p[3])
    return CartesianIndex(i1, i2, i3)
end

function _rmhd_dev_curv_edge_emf_kernel!(
    edge_out,
    fj, fk,
    U_arr, prim_arr,
    mj_a, mj_nx, mj_ny, mj_nz,
    mk_a, mk_nx, mk_ny, mk_nz,
    evx, evy, evz, elen,
    dims::NTuple{3,Int32},
    per::NTuple{3,Bool},
    ib_flags::NTuple{4,Bool},
    extent::NTuple{3,Int32},
    axis::Val{A},
) where {A}
    loc = _rmhd_dev_curv_idx(extent)
    loc === nothing && return
    T = eltype(edge_out)
    j = mod1(A + 1, 3)
    k = mod1(A + 2, 3)
    nj = Int(dims[j]); nk = Int(dims[k])
    lj = loc[j]; lk = loc[k]
    if (lj == 1 && ib_flags[1]) || (lj == nj + 1 && ib_flags[2]) ||
       (lk == 1 && ib_flags[3]) || (lk == nk + 1 && ib_flags[4])
        @inbounds edge_out[loc] = zero(T)
        return
    end
    @inbounds begin
        dl = elen[loc]
        t_hat = SVector{3,T}(evx[loc] / dl, evy[loc] / dl, evz[loc] / dl)
    end
    p = loc + CartesianIndex(NG, NG, NG)
    per_j = per[j]; per_k = per[k]
    jm1 = lj == 1 ? (per_j ? NG + nj : NG) : p[j] - 1
    jp0 = lj == nj + 1 ? (per_j ? NG + 1 : NG + nj + 1) : p[j]
    km1 = lk == 1 ? (per_k ? NG + nk : NG) : p[k] - 1
    kp0 = lk == nk + 1 ? (per_k ? NG + 1 : NG + nk + 1) : p[k]

    c1 = _rmhd_dev_curv_cidx(j, k, jm1, km1, p)
    c2 = _rmhd_dev_curv_cidx(j, k, jp0, km1, p)
    c3 = _rmhd_dev_curv_cidx(j, k, jp0, kp0, p)
    c4 = _rmhd_dev_curv_cidx(j, k, jm1, kp0, p)

    ec1 = _rmhd_dev_curv_cell_et(prim_arr, c1, t_hat)
    ec2 = _rmhd_dev_curv_cell_et(prim_arr, c2, t_hat)
    ec3 = _rmhd_dev_curv_cell_et(prim_arr, c3, t_hat)
    ec4 = _rmhd_dev_curv_cell_et(prim_arr, c4, t_hat)

    sh_j = _rmhd_dev_curv_shift_axis(j)
    sh_k = _rmhd_dev_curv_shift_axis(k)
    lj_use = (per_j && lj == nj + 1) ? 1 : lj
    lk_use = (per_k && lk == nk + 1) ? 1 : lk

    ef1, w1 = if lk > 1 || per_k
        f1k = lk == 1 ? nk : lk - 1
        fl = _rmhd_dev_curv_cidx(j, k, lj_use, f1k, loc)
        _rmhd_dev_curv_face_emf_w(fj, U_arr, prim_arr, mj_a, mj_nx, mj_ny, mj_nz, fl, c1, c2, t_hat, sh_j)
    else
        (T(0.5) * (ec1 + ec2), T(0.5))
    end
    ef3, w3 = if lk <= nk || per_k
        f3k = lk == nk + 1 ? 1 : lk
        fl = _rmhd_dev_curv_cidx(j, k, lj_use, f3k, loc)
        _rmhd_dev_curv_face_emf_w(fj, U_arr, prim_arr, mj_a, mj_nx, mj_ny, mj_nz, fl, c4, c3, t_hat, sh_j)
    else
        (T(0.5) * (ec4 + ec3), T(0.5))
    end
    ef4, w4 = if lj > 1 || per_j
        f4j = lj == 1 ? nj : lj - 1
        fl = _rmhd_dev_curv_cidx(j, k, f4j, lk_use, loc)
        _rmhd_dev_curv_face_emf_w(fk, U_arr, prim_arr, mk_a, mk_nx, mk_ny, mk_nz, fl, c1, c4, t_hat, sh_k)
    else
        (T(0.5) * (ec1 + ec4), T(0.5))
    end
    ef2, w2 = if lj <= nj || per_j
        f2j = lj == nj + 1 ? 1 : lj
        fl = _rmhd_dev_curv_cidx(j, k, f2j, lk_use, loc)
        _rmhd_dev_curv_face_emf_w(fk, U_arr, prim_arr, mk_a, mk_nx, mk_ny, mk_nz, fl, c2, c3, t_hat, sh_k)
    else
        (T(0.5) * (ec2 + ec3), T(0.5))
    end

    e_t = _rmhd_curv_sg07_4sector(ef1, ef2, ef3, ef4, w1, w2, w3, w4, ec1, ec2, ec3, ec4)
    @inbounds edge_out[loc] = e_t * dl
    return
end

# ── Kernel 5: Cell CFL rate evaluation ──

function _rmhd_dev_curv_cell_rate_kernel!(
    rate_out,
    sp1, sp2, sp3,
    m1, m5, m9,
    inv_vol,
    dims::NTuple{3,Int32},
)
    loc = _rmhd_dev_curv_idx(dims)
    loc === nothing && return
    T = eltype(rate_out)
    i, j, k = loc[1], loc[2], loc[3]
    gi, gj, gk = i + NG, j + NG, k + NG
    a1_act = dims[1] >= Int32(2) || (dims[2] == Int32(1) && dims[3] == Int32(1))
    a2_act = dims[2] >= Int32(2)
    a3_act = dims[3] >= Int32(2)
    r = zero(T)
    @inbounds begin
        if a1_act
            r += T(0.5) * (m1[gi, gj, gk] * sp1[i, j, k] + m1[gi + 1, gj, gk] * sp1[i + 1, j, k])
        end
        if a2_act
            r += T(0.5) * (m5[gi, gj, gk] * sp2[i, j, k] + m5[gi, gj + 1, gk] * sp2[i, j + 1, k])
        end
        if a3_act
            r += T(0.5) * (m9[gi, gj, gk] * sp3[i, j, k] + m9[gi, gj, gk + 1] * sp3[i, j, k + 1])
        end
        rate_out[loc] = r * inv_vol[gi, gj, gk]
    end
    return
end

# ── Kernel 6: Strict zero-floor curvilinear primitive recovery using precomputed 18-FMA QR pinv ──

function _rmhd_dev_curv_recover_cells_kernel!(
    U,
    primitive,
    phi1, phi2, phi3,
    cell_b_pinv,
    model::RelativisticHydro.GammaLawRMHD{T},
    marks,
    dims::NTuple{3,Int32},
    rtol::T,
    max_iterations::Int,
    grid_x::Int32,
    grid_y::Int32,
    zstride::Int32,
) where {T}
    x = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    y = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    (x > dims[1] || y > dims[2]) && return
    z0 = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    z0 > dims[3] && return
    local_max = Int32(0)
    first_bad = typemax(Int32)
    z = z0
    @inbounds while z <= dims[3]
        gi = Int32(NG) + x
        gj = Int32(NG) + y
        gk = Int32(NG) + z
        p = CartesianIndex(gi, gj, gk)
        f1 = phi1[gi, gj, gk]; f2 = phi1[gi + Int32(1), gj, gk]
        f3 = phi2[gi, gj, gk]; f4 = phi2[gi, gj + Int32(1), gk]
        f5 = phi3[gi, gj, gk]; f6 = phi3[gi, gj, gk + Int32(1)]
        bx = cell_b_pinv[p, 1] * f1 + cell_b_pinv[p, 4] * f2 +
             cell_b_pinv[p, 7] * f3 + cell_b_pinv[p, 10] * f4 +
             cell_b_pinv[p, 13] * f5 + cell_b_pinv[p, 16] * f6
        by = cell_b_pinv[p, 2] * f1 + cell_b_pinv[p, 5] * f2 +
             cell_b_pinv[p, 8] * f3 + cell_b_pinv[p, 11] * f4 +
             cell_b_pinv[p, 14] * f5 + cell_b_pinv[p, 17] * f6
        bz = cell_b_pinv[p, 3] * f1 + cell_b_pinv[p, 6] * f2 +
             cell_b_pinv[p, 9] * f3 + cell_b_pinv[p, 12] * f4 +
             cell_b_pinv[p, 15] * f5 + cell_b_pinv[p, 18] * f6
        cons = SVector{8,T}(U[p, 1], U[p, 2], U[p, 3], U[p, 4], U[p, 5], bx, by, bz)
        res = RelativisticHydro._recover_rmhd_primitive(model, cons, rtol, max_iterations)
        local_max = max(local_max, unsafe_trunc(Int32, res.iterations))
        if res.status == RelativisticHydro.RecoverySuccess
            q = res.primitive
            primitive[p, 1] = q[1]; primitive[p, 2] = q[2]; primitive[p, 3] = q[3]; primitive[p, 4] = q[4]
            primitive[p, 5] = q[5]; primitive[p, 6] = q[6]; primitive[p, 7] = q[7]; primitive[p, 8] = q[8]
        else
            id = x + dims[1] * ((y - Int32(1)) + dims[2] * (z - Int32(1)))
            first_bad = min(first_bad, id)
        end
        z += zstride
    end
    first_bad != typemax(Int32) && _rmhd_device_mark_first!(marks, first_bad)
    if local_max > Int32(0)
        block_linear = (blockIdx().x - Int32(1)) + grid_x * ((blockIdx().y - Int32(1)) + grid_y * (blockIdx().z - Int32(1)))
        slot = Int32(2) + (block_linear & Int32(length(marks) - 2))
        if local_max > @inbounds marks[slot]
            gpu_atomic_max!(marks, slot, local_max)
        end
    end
    return
end

# ── Kernel 7: Reduce maximum cell CFL rate on device ──

function _rmhd_dev_curv_reduce_rate_kernel!(summary, rate_arr, status, n_lanes::Int32)
    lane = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    lane > n_lanes && return
    T = eltype(summary)
    n = Int32(length(rate_arr))
    best = zero(T)
    idx = lane
    @inbounds while idx <= n
        v = rate_arr[idx]
        best = (isnan(best) || isnan(v)) ? T(NaN) : max(best, v)
        idx += n_lanes
    end
    @inbounds if status[1] != Int32(0)
        best = T(NaN)
    end
    @inbounds summary[lane] = best
    return
end

# ── Host orchestration for curvilinear GPU single-block & multi-block execution ──

function allocate_rmhd_curvilinear_device_block!(
    lease,
    bid::Int,
    host_state::RMHDStructuredStageState{T},
    host_geom::RMHDCurvilinearGeometry{T},
    face_bcs::NTuple{6,Int32},
) where {T<:AbstractFloat}
    dims = host_geom.stage.dimensions
    padded = dims .+ 2 * NG
    state = _rmhd_device_state!(lease, host_state)
    base = _rmhd_device_state!(lease, host_state)
    candidate = _rmhd_device_state!(lease, host_state)
    dev_geom = RMHDCurvilinearDeviceGeometry(
        dims,
        _rmhd_device_upload!(lease, host_geom.stage.inverse_volume),
        map(a -> _rmhd_device_upload!(lease, a), host_geom.stage.metrics),
        map(t -> map(a -> _rmhd_device_upload!(lease, a), t), host_geom.edge_vectors),
        map(a -> _rmhd_device_upload!(lease, a), host_geom.edge_lengths),
        _rmhd_device_upload!(lease, host_geom.cell_b_pinv),
        host_geom.active_dimension,
        host_geom.axis_aligned,
        host_geom.uniform,
    )
    fluxes = ntuple(a -> fill!(_rmhd_device_buffer!(lease, T, (Simflow._rmhd_flux_backing(dims, a, STRUCTURED_FLUX_TANGENTIAL_HALO)..., 9)), zero(T)), 3)
    edges = ntuple(_ -> fill!(_rmhd_device_buffer!(lease, T, dims .+ 1), zero(T)), 3)
    prim_sv = _rmhd_device_buffer!(lease, SVector{8,T}, padded)
    slopes = _rmhd_device_buffer!(lease, SVector{8,T}, padded)
    face_L = ntuple(a -> _rmhd_device_buffer!(lease, SVector{8,T}, _rmhd_stage_face_dimensions(dims, a)), 3)
    face_R = ntuple(a -> _rmhd_device_buffer!(lease, SVector{8,T}, _rmhd_stage_face_dimensions(dims, a)), 3)
    speeds = ntuple(a -> _rmhd_device_buffer!(lease, T, _rmhd_stage_face_dimensions(dims, a)), 3)
    rates = _rmhd_device_buffer!(lease, T, dims)
    rate_summary = _rmhd_device_buffer!(lease, T, (_RMHD_DEVICE_RATE_SLOTS,))
    marks = _rmhd_device_buffer!(lease, Int32, (1 + _RMHD_RECOVERY_ITER_SLOTS,))
    status = _rmhd_device_buffer!(lease, Int32, (1,))
    return RMHDCurvilinearDeviceBlock{
        T, typeof(state), typeof(dev_geom), typeof(fluxes), typeof(edges),
        typeof(prim_sv), typeof(face_L), typeof(speeds), typeof(rates),
        typeof(rate_summary), typeof(marks), typeof(lease),
    }(
        bid, dims, face_bcs, state, base, candidate, dev_geom,
        fluxes, edges, prim_sv, slopes, face_L, face_R, speeds, rates, rate_summary,
        marks, status, lease,
    )
end

function _rmhd_dev_curv_upload_state!(dev_st, host_st)
    copyto!(dev_st.U, host_st.U)
    copyto!(dev_st.primitive, host_st.primitive)
    for a in 1:3; copyto!(dev_st.faces[a], host_st.faces[a]); end
    return nothing
end

function _rmhd_dev_curv_download_state!(host_st, dev_st)
    copyto!(host_st.U, dev_st.U)
    copyto!(host_st.primitive, dev_st.primitive)
    for a in 1:3; copyto!(host_st.faces[a], dev_st.faces[a]); end
    return nothing
end

function _rmhd_dev_curv_copy_dev_state!(dst, src)
    copyto!(dst.U, src.U)
    copyto!(dst.primitive, src.primitive)
    for a in 1:3; copyto!(dst.faces[a], src.faces[a]); end
    return nothing
end

"""Launch curvilinear GPU flux + local-edge kernels for one device block and return max cell CFL rate."""
function rmhd_device_curvilinear_block_fluxes!(
    blk::RMHDCurvilinearDeviceBlock{T},
    stage_st,
    model::RelativisticHydro.GammaLawRMHD{T};
    spatial_order::Int=2,
    riemann::Symbol=:hll,
    velocity_reconstruction::Symbol=:velocity,
) where {T<:AbstractFloat}
    dims = blk.dimensions
    padded = dims .+ 2 * NG
    r_val = riemann === :hlld ? Val(:hlld) : Val(:hll)
    m_val = velocity_reconstruction === :four_velocity ? Val(:four_velocity) : Val(:velocity)
    pt = _rmhd_device_threads(padded)
    @gpu_launch threads=pt blocks=cld.(padded, pt) _rmhd_dev_curv_pack_prim_kernel!(
        blk.prim_sv, stage_st.primitive, blk.status, Int32.(padded))

    for a in 1:3
        ax = Val(a)
        active_axis = dims[a] >= 2
        fdims = _rmhd_stage_face_dimensions(dims, a)
        if spatial_order == 2
            if active_axis
                slo = ntuple(d -> d == a ? NG : NG + 1, 3)
                shi = ntuple(d -> d == a ? NG + dims[d] + 1 : NG + dims[d], 3)
                sdims = shi .- slo .+ 1
                st = _rmhd_device_threads(sdims)
                @gpu_launch threads=st blocks=cld.(sdims, st) _rmhd_dev_curv_muscl_slope_kernel!(
                    blk.slopes, blk.prim_sv, blk.status, model, CartesianIndex(slo .- 1), Int32.(sdims), ax, m_val)
            end
            ft = _rmhd_device_threads(fdims)
            @gpu_launch threads=ft blocks=cld.(fdims, ft) _rmhd_dev_curv_muscl_recon_kernel!(
                blk.face_L[a], blk.face_R[a], blk.prim_sv, blk.slopes, Int32.(fdims), active_axis, ax, m_val)
        else
            ft = _rmhd_device_heavy_threads(fdims)
            @gpu_launch threads=ft blocks=cld.(fdims, ft) _rmhd_dev_curv_w5_recon_kernel!(
                blk.face_L[a], blk.face_R[a], blk.prim_sv, blk.status, model, Int32.(fdims), active_axis, ax, m_val)
        end
        off = 4 * (a - 1)
        m = blk.geometry.metrics
        pt_f = _rmhd_device_threads(fdims)
        @gpu_launch threads=pt_f blocks=cld.(fdims, pt_f) _rmhd_dev_curv_project_face_kernel!(
            blk.face_L[a], blk.face_R[a], stage_st.faces[a],
            m[off + 1], m[off + 2], m[off + 3], m[off + 4], Int32.(fdims))
        rt = riemann === :hlld ? _rmhd_device_heavy_threads(fdims) : _rmhd_device_threads(fdims)
        @gpu_launch threads=rt blocks=cld.(fdims, rt) _rmhd_dev_curv_face_riemann_kernel!(
            blk.fluxes[a], blk.speeds[a], blk.face_L[a], blk.face_R[a],
            model, Int32.(fdims), ax, r_val)
        @gpu_launch threads=pt_f blocks=cld.(fdims, pt_f) _rmhd_dev_curv_rotate_flux_kernel!(
            blk.fluxes[a], blk.speeds[a], blk.status,
            m[off + 1], m[off + 2], m[off + 3], m[off + 4], Int32.(fdims), ax)
    end

    ct = _rmhd_device_threads(dims)
    @gpu_launch threads=ct blocks=cld.(dims, ct) _rmhd_dev_curv_cell_rate_kernel!(
        blk.rates, blk.speeds[1], blk.speeds[2], blk.speeds[3],
        blk.geometry.metrics[1], blk.geometry.metrics[5], blk.geometry.metrics[9],
        blk.geometry.inverse_volume, Int32.(dims))

    n_lanes = min(prod(dims), _RMHD_DEVICE_RATE_SLOTS)
    red_t = min(n_lanes, 64)
    @gpu_launch threads=red_t blocks=cld(n_lanes, red_t) _rmhd_dev_curv_reduce_rate_kernel!(
        blk.rate_summary, blk.rates, blk.status, Int32(n_lanes))
    _rmhd_dev_stream_sync!()
    host_sum = Array(view(blk.rate_summary, 1:n_lanes))
    rate = reduce(_rmhd_nan_max, host_sum; init=zero(T))
    isfinite(rate) || throw(DomainError(blk.bid, "nonfinite curvilinear RMHD $_RMHD_DEV_LABEL transport on block $(blk.bid)"))
    return rate
end

function rmhd_device_curvilinear_block_edges!(
    blk::RMHDCurvilinearDeviceBlock{T},
    stage_st,
) where {T}
    dims = blk.dimensions
    fbcs = blk.face_bcs
    per = ntuple(d -> fbcs[2 * d - 1] == RMHD_BC_PERIODIC && fbcs[2 * d] == RMHD_BC_PERIODIC, 3)
    m = blk.geometry.metrics
    for a in 1:3
        j = mod1(a + 1, 3); k = mod1(a + 2, 3)
        oj = 4 * (j - 1); ok = 4 * (k - 1)
        ib_flags = (fbcs[2 * j - 1] == RMHD_BC_INTERBLOCK, fbcs[2 * j] == RMHD_BC_INTERBLOCK,
                    fbcs[2 * k - 1] == RMHD_BC_INTERBLOCK, fbcs[2 * k] == RMHD_BC_INTERBLOCK)
        eext = ntuple(d -> d == a ? dims[d] : (dims[d] + 1), 3)
        et = _rmhd_device_threads(eext)
        ev = blk.geometry.edge_vectors[a]
        @gpu_launch threads=et blocks=cld.(eext, et) _rmhd_dev_curv_edge_emf_kernel!(
            blk.edges[a], blk.fluxes[j], blk.fluxes[k], stage_st.U, stage_st.primitive,
            m[oj + 1], m[oj + 2], m[oj + 3], m[oj + 4],
            m[ok + 1], m[ok + 2], m[ok + 3], m[ok + 4],
            ev[1], ev[2], ev[3], blk.geometry.edge_lengths[a],
            Int32.(dims), per, ib_flags, Int32.(eext), Val(a))
    end
    return nothing
end

function rmhd_device_curvilinear_recover_block!(
    blk::RMHDCurvilinearDeviceBlock{T},
    cand_st,
    model::RelativisticHydro.GammaLawRMHD{T},
    stage::Int;
    rtol::T=T(32) * eps(T),
    max_iterations::Int=160,
) where {T}
    dims = blk.dimensions
    threads = _rmhd_device_recovery_threads(dims)
    z_blocks = dims[3] > 1 ? cld(dims[3], threads[3] * 4) : 1
    blocks = (cld(dims[1], threads[1]), cld(dims[2], threads[2]), z_blocks)
    @gpu_launch threads=min(length(blk.marks), 256) blocks=1 _rmhd_device_reset_recovery!(blk.marks)
    @gpu_launch threads=threads blocks=blocks _rmhd_dev_curv_recover_cells_kernel!(
        cand_st.U, cand_st.primitive,
        cand_st.faces[1], cand_st.faces[2], cand_st.faces[3],
        blk.geometry.cell_b_pinv, model, blk.marks, Int32.(dims), rtol, max_iterations,
        Int32(blocks[1]), Int32(blocks[2]), Int32(blocks[3] * threads[3]))
    _rmhd_dev_stream_sync!()
    hmarks = Array(blk.marks)
    first_bad = hmarks[1]
    iters = Int(maximum(@view(hmarks[2:end]); init=Int32(0)))
    if first_bad != typemax(Int32)
        cell = CartesianIndices(dims)[first_bad]
        return false, iters, cell
    end
    return true, iters, nothing
end

"""
    advance_rmhd_device_multiblock_step!(dev_blocks, host_run; dt, cfl, spatial_order=2, riemann=:hll, velocity_reconstruction=:velocity)

Advance a multi-block curvilinear RMHD run on GPU (CUDA/ROCm) with all volumetric
reconstruction, orthonormal-frame Riemann solves, SG07 interior edges, hydro/CT stage
updates, and precomputed 18-FMA QR primitive recovery running on GPU, and atomic
all-block fluid + CT rollback on any recovery or CFL failure!
"""
function advance_rmhd_device_multiblock_step!(
    dev_blocks::AbstractDict{Int},
    host_run::RMHDMultiblockRunState{T};
    dt::T,
    cfl::T=T(0.4),
    spatial_order::Int=2,
    riemann::Symbol=:hll,
    velocity_reconstruction::Symbol=:velocity,
    rtol::T=T(32) * eps(T),
    max_iterations::Int=160,
    stage_hook=nothing,
) where {T<:AbstractFloat}
    topo = host_run.topology
    local_bids = topo.local_blocks
    has_interblock = !isempty(topo.interfaces)
    use_mpi = host_run.comm !== nothing && host_run.nprocs > 1
    stage_cur = Dict{Int,Any}()
    stage_cand = Dict{Int,Any}()

    # Keep blk.state untouched as immutable accepted epoch until stage 3 succeeds on all blocks!
    for bid in local_bids
        blk = dev_blocks[bid]
        _rmhd_dev_curv_copy_dev_state!(blk.base, blk.state)
        stage_cur[bid] = blk.base
        stage_cand[bid] = blk.candidate
    end
    _rmhd_dev_stream_sync!()

    max_iters = 0
    max_rate = zero(T)

    for stage in 1:3
        rk_w = structured_rk_weight(T, stage)
        # 1. GPU face fluxes + CFL rate on all blocks with MPI-collective failure & rate sync.
        local_flux_ok = true
        local_flux_err = nothing
        rate_s = zero(T)
        for bid in local_bids
            try
                r = rmhd_device_curvilinear_block_fluxes!(
                    dev_blocks[bid], stage_cur[bid], host_run.model;
                    spatial_order, riemann, velocity_reconstruction,
                )
                rate_s = max(rate_s, r)
            catch err
                local_flux_ok = false
                local_flux_err = err
                break
            end
        end
        global_flux_ok = use_mpi ? MPI.Allreduce(local_flux_ok, &, host_run.comm) : local_flux_ok
        if !global_flux_ok
            for bid in local_bids
                blk = dev_blocks[bid]
                _rmhd_dev_curv_copy_dev_state!(blk.base, blk.state)
                _rmhd_dev_curv_copy_dev_state!(blk.candidate, blk.state)
            end
            _rmhd_dev_stream_sync!()
            local_flux_err !== nothing && throw(local_flux_err)
            throw(RMHDMultiblockPeerFailure(stage, :transport_failed))
        end
        global_rate = use_mpi ? MPI.Allreduce(rate_s, max, host_run.comm) : rate_s
        max_rate = max(max_rate, global_rate)
        if !(dt * global_rate <= cfl * (one(T) + T(64) * eps(T)))
            for bid in local_bids
                blk = dev_blocks[bid]
                _rmhd_dev_curv_copy_dev_state!(blk.base, blk.state)
                _rmhd_dev_curv_copy_dev_state!(blk.candidate, blk.state)
            end
            _rmhd_dev_stream_sync!()
            throw(RMHDPartitionCFLRejected(stage, global_rate, dt, cfl))
        end

        # 2. If multi-block, sync canonical shared-face fluxes before computing edges.
        if has_interblock
            for bid in local_bids
                tr = host_run.transports[bid]
                blk = dev_blocks[bid]
                for a in 1:3; copyto!(tr.fluxes[a], blk.fluxes[a]); end
            end
            rmhd_multiblock_sync_face_fluxes!(host_run.transports, topo; comm=host_run.comm)
            for bid in local_bids
                tr = host_run.transports[bid]
                blk = dev_blocks[bid]
                for a in 1:3; copyto!(blk.fluxes[a], tr.fluxes[a]); end
            end
        end

        # 3. GPU interior SG07 edges on all blocks, then sync multi-block interface/junction edges & walls.
        for bid in local_bids
            rmhd_device_curvilinear_block_edges!(dev_blocks[bid], stage_cur[bid])
        end
        _rmhd_dev_stream_sync!()

        for bid in local_bids
            blk = dev_blocks[bid]
            tr = host_run.transports[bid]
            _rmhd_dev_curv_download_state!(host_run.workspaces[bid].base, stage_cur[bid])
            for a in 1:3; copyto!(tr.edges[a], blk.edges[a]); end
            if !has_interblock
                # Apply conducting walls & redundant axis endpoints on single block.
                fbcs = blk.face_bcs
                dims = blk.dimensions
                rmhd_curvilinear_zero_conducting_edges!(tr, dims, fbcs)
                per = ntuple(d -> fbcs[2 * d - 1] == RMHD_BC_PERIODIC && fbcs[2 * d] == RMHD_BC_PERIODIC, 3)
                for a in 1:3
                    edge_out = tr.edges[a]
                    @inbounds for idx in CartesianIndices(edge_out)
                        idx[a] <= dims[a] && continue
                        src = CartesianIndex(Base.setindex(Tuple(idx), per[a] ? 1 : dims[a], a))
                        edge_out[idx] = edge_out[src]
                    end
                end
                for a in 1:3; copyto!(blk.edges[a], tr.edges[a]); end
            end
        end
        if has_interblock
            host_stage_map = Dict{Int,RMHDStructuredStageState{T}}(bid => host_run.workspaces[bid].base for bid in local_bids)
            _rmhd_sync_interface_interior_edges!(host_stage_map, host_run.transports, host_run.geometries, topo; comm=host_run.comm)
            _rmhd_sync_edge_groups!(host_stage_map, host_run.transports, host_run.geometries, topo; comm=host_run.comm)
            for bid in local_bids
                blk = dev_blocks[bid]
                tr = host_run.transports[bid]
                fbcs = blk.face_bcs
                dims = blk.dimensions
                rmhd_curvilinear_zero_conducting_edges!(tr, dims, fbcs)
                per = ntuple(d -> fbcs[2 * d - 1] == RMHD_BC_PERIODIC && fbcs[2 * d] == RMHD_BC_PERIODIC, 3)
                for a in 1:3
                    edge_out = tr.edges[a]
                    @inbounds for idx in CartesianIndices(edge_out)
                        idx[a] <= dims[a] && continue
                        src = CartesianIndex(Base.setindex(Tuple(idx), per[a] ? 1 : dims[a], a))
                        edge_out[idx] = edge_out[src]
                    end
                    copyto!(blk.edges[a], edge_out)
                end
            end
        end

        # 4. GPU hydro divergence + CT Stokes face magnetic flux candidate update.
        for bid in local_bids
            blk = dev_blocks[bid]
            dims = blk.dimensions
            d32 = Int32.(dims)
            ct = _rmhd_device_threads(dims)
            @gpu_launch threads=ct blocks=cld.(dims, ct) rmhd_structured_hydro_stage_kernel!(
                stage_cand[bid].U, stage_cur[bid].U, blk.state.U,
                blk.fluxes[1], blk.fluxes[2], blk.fluxes[3], blk.geometry.inverse_volume,
                dt, rk_w, d32[1], d32[2], d32[3])
            eext = dims .+ 1
            et = _rmhd_device_threads(eext)
            @gpu_launch threads=et blocks=cld.(eext, et) rmhd_structured_face_stage_kernel!(
                stage_cand[bid].faces[1], stage_cand[bid].faces[2], stage_cand[bid].faces[3],
                stage_cur[bid].faces[1], stage_cur[bid].faces[2], stage_cur[bid].faces[3],
                blk.state.faces[1], blk.state.faces[2], blk.state.faces[3],
                blk.edges[1], blk.edges[2], blk.edges[3], dt, rk_w, d32[1], d32[2], d32[3])
        end

        stage_hook === nothing || stage_hook(stage, stage_cand, dev_blocks)

        # 5. GPU strict zero-floor primitive recovery across ALL blocks & ranks -> atomic rollback on any failure!
        all_ok = true
        fail_info = nothing
        local_iters = 0
        for bid in local_bids
            ok, iters, bad_cell = rmhd_device_curvilinear_recover_block!(
                dev_blocks[bid], stage_cand[bid], host_run.model, stage; rtol, max_iterations,
            )
            local_iters = max(local_iters, iters)
            if !ok
                all_ok = false
                fail_info = (bid, bad_cell)
                break
            end
        end
        global_ok = use_mpi ? MPI.Allreduce(all_ok, &, host_run.comm) : all_ok
        if !global_ok
            # Diagnose failed cell BEFORE resetting scratch buffers (blk.state is untouched!).
            local_err = nothing
            if fail_info !== nothing
                bid_f, cell_f = fail_info
                _rmhd_dev_curv_download_state!(host_run.workspaces[bid_f].candidate, stage_cand[bid_f])
                _rmhd_dev_stream_sync!()
                p = cell_f + CartesianIndex(NG, NG, NG)
                st_f = host_run.workspaces[bid_f].candidate
                b_f = rmhd_curvilinear_cell_magnetic(st_f, host_run.geometries[bid_f], p)
                cons_f = SVector{8,T}(st_f.U[p, 1], st_f.U[p, 2], st_f.U[p, 3], st_f.U[p, 4], st_f.U[p, 5], b_f[1], b_f[2], b_f[3])
                rec_f = RelativisticHydro.recover_primitive(host_run.model, cons_f; rtol, max_iterations)
                local_err = RMHDMultiblockRecoveryFailure(bid_f, stage, cell_f, rec_f, cons_f)
            end
            # Atomic rollback across all local blocks on every rank: blk.state was NEVER touched.
            for bid in local_bids
                blk = dev_blocks[bid]
                _rmhd_dev_curv_copy_dev_state!(blk.base, blk.state)
                _rmhd_dev_curv_copy_dev_state!(blk.candidate, blk.state)
            end
            _rmhd_dev_stream_sync!()
            local_err !== nothing && throw(local_err)
            throw(RMHDMultiblockPeerFailure(stage, :recovery_failed))
        end
        global_iters = use_mpi ? MPI.Allreduce(local_iters, max, host_run.comm) : local_iters
        max_iters = max(max_iters, global_iters)

        # 6. Exchange interblock & physical boundary ghosts on recovered candidate and promote.
        cand_host = Dict{Int,RMHDStructuredStageState{T}}()
        for bid in local_bids
            _rmhd_dev_curv_download_state!(host_run.workspaces[bid].candidate, stage_cand[bid])
            cand_host[bid] = host_run.workspaces[bid].candidate
        end
        rmhd_multiblock_exchange_ghosts!(cand_host, host_run.geometries, topo, host_run.model;
            comm=host_run.comm, inflow_by_block=host_run.inflow_by_block)
        for bid in local_bids
            _rmhd_dev_curv_upload_state!(stage_cand[bid], cand_host[bid])
            stage_cur[bid], stage_cand[bid] = stage_cand[bid], stage_cur[bid]
        end
    end

    # All 3 stages passed globally: atomic GPU + host commit!
    for bid in local_bids
        _rmhd_dev_curv_copy_dev_state!(dev_blocks[bid].state, stage_cur[bid])
        _rmhd_dev_curv_download_state!(host_run.states[bid], dev_blocks[bid].state)
    end
    _rmhd_dev_stream_sync!()
    host_run.time += dt
    host_run.steps += 1
    host_run.last_dt = dt
    host_run.maximum_iterations = max(host_run.maximum_iterations, max_iters)
    return (; time=host_run.time, steps=host_run.steps, last_dt=dt,
        maximum_iterations=max_iters, maximum_rate=max_rate)
end

"""Advance one GPU multi-block curvilinear step with synchronous half-step retry on CFL or recovery failure."""
function advance_rmhd_device_multiblock_step_with_retry!(
    dev_blocks::AbstractDict{Int},
    host_run::RMHDMultiblockRunState{T};
    dt::T,
    cfl::T=T(0.4),
    spatial_order::Int=2,
    riemann::Symbol=:hll,
    velocity_reconstruction::Symbol=:velocity,
    max_retries::Int=8,
    rtol::T=T(32) * eps(T),
    max_iterations::Int=160,
    stage_hook=nothing,
) where {T<:AbstractFloat}
    trial_dt = dt
    rejected = 0
    for attempt in 0:max_retries
        try
            res = advance_rmhd_device_multiblock_step!(
                dev_blocks, host_run;
                dt=trial_dt, cfl, spatial_order, riemann, velocity_reconstruction,
                rtol, max_iterations, stage_hook,
            )
            return merge(res, (rejected_attempts=rejected,))
        catch err
            if !(err isa RMHDMultiblockRecoveryFailure || err isa RMHDMultiblockPeerFailure ||
                 err isa RMHDPartitionCFLRejected || err isa DomainError)
                rethrow()
            end
            attempt == max_retries && rethrow()
            rejected += 1
            trial_dt *= T(0.5)
        end
    end
    error("unreachable")
end

struct RMHDMultiblockDeviceCaseRun{T,D,L}
    host::RMHDMultiblockRunState{T}
    dev_blocks::D
    lease::L
end

function initialize_rmhd_hdf5_device_configured!(case_state, config)
    _rmhd_dev_check_functional!()
    host = initialize_rmhd_hdf5_configured!(case_state, config)
    owner = case_state.lifecycle.execution_owner
    lease = Simflow.acquire_case_resource!(case_state.lifecycle.resources, _rmhd_dev_op(:curv_multiblock);
        phase=case_state.lifecycle.phase, cleanup=_rmhd_release_device_workspace!) do
        RMHDDeviceWorkspaceLease(owner, _rmhd_dev_array_base()[], _rmhd_dev_event_type()[], true)
    end
    dev_blocks = Dict{Int,RMHDCurvilinearDeviceBlock{Float64}}()
    for bid in host.topology.local_blocks
        fb = ntuple(f -> host.topology.face_bc[(bid, f)], 6)
        dev_blocks[bid] = allocate_rmhd_curvilinear_device_block!(
            lease, bid, host.states[bid], host.geometries[bid], fb)
    end
    return RMHDMultiblockDeviceCaseRun(host, dev_blocks, lease)
end

function advance_rmhd_hdf5_device_configured!(drun::RMHDMultiblockDeviceCaseRun{Float64}, config; after_accept=nothing)
    run = drun.host
    method = Simflow.rmhd_algorithm_plan(config)
    params = Simflow.rmhd_case_parameter_values(config)
    cfl = Float64(config.numerics.cfl)
    cfl_mode = Symbol(get(params, :rmhd_cfl_mode, "wave_speed"))
    vrec = Symbol(get(params, :rmhd_velocity_reconstruction, "velocity"))
    riemann = config.numerics.riemann
    final_time = Float64(config.time.final_time)
    retries = 0
    while run.time < final_time && run.steps < config.time.max_steps
        rem = final_time - run.time
        dt = min(rmhd_multiblock_dt(run, cfl; cfl_mode), rem)
        res = advance_rmhd_device_multiblock_step_with_retry!(
            drun.dev_blocks, run;
            dt, cfl, spatial_order=method.spatial_order, riemann, velocity_reconstruction=vrec,
        )
        retries += res.rejected_attempts
        if dt == rem && res.rejected_attempts == 0
            run.time = final_time
        end
        if run.rank == 0 && (run.steps == 1 ||
                (config.time.output_interval > 0 && run.steps % config.time.output_interval == 0) ||
                run.time >= final_time || run.steps >= config.time.max_steps)
            Simflow.Printf.@printf("Step: %d Time: %.6e dt: %.6e\n", run.steps, run.time, run.last_dt)
            flush(stdout)
        end
        after_accept === nothing || after_accept(run)
    end
    diag = merge(rmhd_multiblock_diagnostics(run), (rejected_attempts=retries,))
    outcome = Simflow.run_outcome(;
        accepted_time=run.time, accepted_steps=run.steps, last_dt=run.last_dt,
        final_time=final_time, max_steps=config.time.max_steps,
    )
    return Simflow.with_run_outcome((
        blocks=[run.states[bid] for bid in sort(run.topology.local_blocks)],
        time=run.time, steps=run.steps,
        completed=run.time >= final_time || run.steps >= config.time.max_steps,
        reached_final_time=run.time >= final_time,
        diagnostics=diag,
        run_state=drun,
    ), outcome)
end
