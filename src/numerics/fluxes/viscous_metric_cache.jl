# =============================================================================
# Viscous Geometry Analysis & Static Per-Block Face-Normal Metric Cache (FP64)
#
# 1. Per-direction exact orthogonality & spacing-uniformity detection:
#    - Evaluates each face axis's OWN stencil independently so boundary-ghost
#      artifacts at non-periodic INLET/OUTLET faces (`i = NG` / `i = Nx+NG+1`)
#      never poison `j`-faces, `k`-faces, or interior `i`-faces (`NG+3..Nx+NG-3`).
#    - Guards zero-area degenerate tangential ghost faces (`a == 0 => a*d == 0`).
# 2. Static per-block exact-Float64 viscous metric cache (`OPENCFD_VISCOUS_METRIC_CACHE`):
#    - Precomputes `(n_dot_n, wL_signed[, t1_dot_n][, t2_dot_n])` once per block.
#    - Automatically detects exact bitwise `i`-invariance (extruded meshes such
#      as pipes/channels/ducts) and compresses storage from `(dx, dy, dz, ncomp)`
#      to `(1, dy, dz, ncomp)` (~350x VRAM reduction, L2-cache resident) with
#      0.0 ULP bitwise parity.
# =============================================================================

const _VISCOUS_ORTHO_CACHE = WeakKeyDict{Any, Any}()
const _VISCOUS_METRIC_CACHE = WeakKeyDict{Any, Dict{Int, Any}}()

@inline _viscous_metric_cache_key(block) = ismutable(block) ? block : block.Areai

@inline function _viscous_face_cross_bad(
    fnx::T, fny::T, fnz::T,
    A, nx, ny, nz,
    bi::Int32, bj::Int32, bk::Int32,
    di1::Int32, dj1::Int32, dk1::Int32,
    di2::Int32, dj2::Int32, dk2::Int32,
    tol::T,
) where {T}
    bad = false
    max_d = zero(T)
    @inbounds for s1 in Int32(0):Int32(1), s2 in Int32(0):Int32(1)
        ii = bi + s1 * di1 + s2 * di2
        jj = bj + s1 * dj1 + s2 * dj2
        kk = bk + s1 * dk1 + s2 * dk2
        a = A[ii, jj, kk]
        d = nx[ii, jj, kk] * fnx + ny[ii, jj, kk] * fny + nz[ii, jj, kk] * fnz
        ad = abs(d)
        # `_viscous_cross_dot4` multiplies `d` by `a`, so an exact zero-area
        # degenerate tangential ghost face contributes exact 0.0 regardless of n.
        bad |= !isfinite(a) || !isfinite(d) || (a != zero(T) && ad > tol)
        if a != zero(T) && isfinite(ad) && ad > max_d
            max_d = ad
        end
    end
    return bad, max_d
end

@inline function _viscous_rel_close(a::T, b::T, tol::T)::Bool where {T}
    return isfinite(a) && isfinite(b) && abs(a - b) <= tol * max(abs(a), abs(b))
end

# flags layout (Int32[12], 0 = true / satisfied, 1 = false / violated):
#   1: i_ortho_j      2: i_ortho_k      3: j_ortho_i      4: j_ortho_k
#   5: k_ortho_i      6: k_ortho_j      7: unif_i         8: unif_j
#   9: unif_k        10: i_in_ortho_j  11: i_in_ortho_k  12: unif_i_in
function _structured_check_viscous_ortho_kernel!(
    flags, max_dots,
    Areai, Areaj, Areak,
    nxi, nyi, nzi, nxj, nyj, nzj, nxk, nyk, nzk, Vol,
    nxp::Int32, nyp::Int32, nzp::Int32,
)
    dx = nxp + Int32(1)
    dy = nyp + Int32(1)
    dz = nzp + Int32(1)
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    idx > dx * dy * dz && return
    x, y, z = _viscous_udiv_coords(idx - Int32(1), dx, dy)
    ng = Int32(NG)
    ii = x + ng - Int32(1)
    jj = y + ng - Int32(1)
    kk = z + ng - Int32(1)
    T = eltype(nxi)
    tol = T === Float32 ? T(1.0e-6) : T(1.0e-13)
    n_ai = size(Areai, 1) % Int32
    n_aj = size(Areaj, 2) % Int32
    n_ak = size(Areak, 3) % Int32
    check_unif = @static if viscous_order != 2 && NG >= 3
        true
    else
        false
    end
    i_interior = (ii >= ng + Int32(3)) && (ii <= nxp + ng - Int32(3))
    m_ij = zero(T); m_ik = zero(T); m_jk = zero(T)
    @inbounds begin
        if jj >= ng + Int32(1) && kk >= ng + Int32(1)
            ai_f = Areai[ii + Int32(1), jj, kk]
            fnx = nxi[ii + Int32(1), jj, kk]; fny = nyi[ii + Int32(1), jj, kk]; fnz = nzi[ii + Int32(1), jj, kk]
            face_bad = !isfinite(ai_f) || !isfinite(fnx) || !isfinite(fny) || !isfinite(fnz)
            b1, d1 = _viscous_face_cross_bad(fnx, fny, fnz, Areaj, nxj, nyj, nzj, ii, jj, kk,
                Int32(1), Int32(0), Int32(0), Int32(0), Int32(1), Int32(0), tol)
            b2, d2 = _viscous_face_cross_bad(fnx, fny, fnz, Areak, nxk, nyk, nzk, ii, jj, kk,
                Int32(1), Int32(0), Int32(0), Int32(0), Int32(0), Int32(1), tol)
            if (face_bad || b1) && flags[1] == Int32(0); flags[1] = Int32(1); end
            if (face_bad || b2) && flags[2] == Int32(0); flags[2] = Int32(1); end
            if i_interior
                if (face_bad || b1) && flags[10] == Int32(0); flags[10] = Int32(1); end
                if (face_bad || b2) && flags[11] == Int32(0); flags[11] = Int32(1); end
            end
            m_ij = max(m_ij, d1); m_ik = max(m_ik, d2)
            if check_unif && (flags[7] == Int32(0) || (i_interior && flags[12] == Int32(0)))
                v0 = Vol[ii, jj, kk]; v1 = Vol[ii + Int32(1), jj, kk]
                p0 = _viscous_cell_inv_h(v0, Areai[ii, jj, kk], Areai[min(ii + Int32(1), n_ai), jj, kk], ai_f)
                p1 = _viscous_cell_inv_h(v1, Areai[ii + Int32(1), jj, kk], Areai[min(ii + Int32(2), n_ai), jj, kk], ai_f)
                pm1 = _viscous_cell_inv_h(Vol[ii - Int32(1), jj, kk], Areai[ii - Int32(1), jj, kk], Areai[ii, jj, kk], ai_f)
                pm2 = _viscous_cell_inv_h(Vol[ii - Int32(2), jj, kk], Areai[ii - Int32(2), jj, kk], Areai[ii - Int32(1), jj, kk], ai_f)
                p2 = _viscous_cell_inv_h(Vol[ii + Int32(2), jj, kk], Areai[ii + Int32(2), jj, kk], Areai[min(ii + Int32(3), n_ai), jj, kk], ai_f)
                p3 = _viscous_cell_inv_h(Vol[ii + Int32(3), jj, kk], Areai[ii + Int32(3), jj, kk], Areai[min(ii + Int32(4), n_ai), jj, kk], ai_f)
                if !(_viscous_rel_close(v0, v1, tol) && p0 > zero(T) &&
                     _viscous_rel_close(p0, p1, tol) && _viscous_rel_close(p0, pm1, tol) &&
                     _viscous_rel_close(p0, pm2, tol) && _viscous_rel_close(p0, p2, tol) &&
                     _viscous_rel_close(p0, p3, tol))
                    flags[7] = Int32(1)
                    if i_interior
                        flags[12] = Int32(1)
                    end
                end
            end
        end
        if ii >= ng + Int32(1) && kk >= ng + Int32(1)
            aj_f = Areaj[ii, jj + Int32(1), kk]
            fnx = nxj[ii, jj + Int32(1), kk]; fny = nyj[ii, jj + Int32(1), kk]; fnz = nzj[ii, jj + Int32(1), kk]
            face_bad = !isfinite(aj_f) || !isfinite(fnx) || !isfinite(fny) || !isfinite(fnz)
            b1, d1 = _viscous_face_cross_bad(fnx, fny, fnz, Areai, nxi, nyi, nzi, ii, jj, kk,
                Int32(1), Int32(0), Int32(0), Int32(0), Int32(1), Int32(0), tol)
            b2, d2 = _viscous_face_cross_bad(fnx, fny, fnz, Areak, nxk, nyk, nzk, ii, jj, kk,
                Int32(0), Int32(1), Int32(0), Int32(0), Int32(0), Int32(1), tol)
            if (face_bad || b1) && flags[3] == Int32(0); flags[3] = Int32(1); end
            if (face_bad || b2) && flags[4] == Int32(0); flags[4] = Int32(1); end
            m_ij = max(m_ij, d1); m_jk = max(m_jk, d2)
            if check_unif && flags[8] == Int32(0)
                v0 = Vol[ii, jj, kk]; v1 = Vol[ii, jj + Int32(1), kk]
                p0 = _viscous_cell_inv_h(v0, Areaj[ii, jj, kk], Areaj[ii, min(jj + Int32(1), n_aj), kk], aj_f)
                p1 = _viscous_cell_inv_h(v1, Areaj[ii, jj + Int32(1), kk], Areaj[ii, min(jj + Int32(2), n_aj), kk], aj_f)
                pm1 = _viscous_cell_inv_h(Vol[ii, jj - Int32(1), kk], Areaj[ii, jj - Int32(1), kk], Areaj[ii, jj, kk], aj_f)
                pm2 = _viscous_cell_inv_h(Vol[ii, jj - Int32(2), kk], Areaj[ii, jj - Int32(2), kk], Areaj[ii, jj - Int32(1), kk], aj_f)
                p2 = _viscous_cell_inv_h(Vol[ii, jj + Int32(2), kk], Areaj[ii, jj + Int32(2), kk], Areaj[ii, min(jj + Int32(3), n_aj), kk], aj_f)
                p3 = _viscous_cell_inv_h(Vol[ii, jj + Int32(3), kk], Areaj[ii, jj + Int32(3), kk], Areaj[ii, min(jj + Int32(4), n_aj), kk], aj_f)
                if !(_viscous_rel_close(v0, v1, tol) && p0 > zero(T) &&
                     _viscous_rel_close(p0, p1, tol) && _viscous_rel_close(p0, pm1, tol) &&
                     _viscous_rel_close(p0, pm2, tol) && _viscous_rel_close(p0, p2, tol) &&
                     _viscous_rel_close(p0, p3, tol))
                    flags[8] = Int32(1)
                end
            end
        end
        if ii >= ng + Int32(1) && jj >= ng + Int32(1)
            ak_f = Areak[ii, jj, kk + Int32(1)]
            fnx = nxk[ii, jj, kk + Int32(1)]; fny = nyk[ii, jj, kk + Int32(1)]; fnz = nzk[ii, jj, kk + Int32(1)]
            face_bad = !isfinite(ak_f) || !isfinite(fnx) || !isfinite(fny) || !isfinite(fnz)
            b1, d1 = _viscous_face_cross_bad(fnx, fny, fnz, Areai, nxi, nyi, nzi, ii, jj, kk,
                Int32(1), Int32(0), Int32(0), Int32(0), Int32(0), Int32(1), tol)
            b2, d2 = _viscous_face_cross_bad(fnx, fny, fnz, Areaj, nxj, nyj, nzj, ii, jj, kk,
                Int32(0), Int32(1), Int32(0), Int32(0), Int32(0), Int32(1), tol)
            if (face_bad || b1) && flags[5] == Int32(0); flags[5] = Int32(1); end
            if (face_bad || b2) && flags[6] == Int32(0); flags[6] = Int32(1); end
            m_ik = max(m_ik, d1); m_jk = max(m_jk, d2)
            if check_unif && flags[9] == Int32(0)
                v0 = Vol[ii, jj, kk]; v1 = Vol[ii, jj, kk + Int32(1)]
                p0 = _viscous_cell_inv_h(v0, Areak[ii, jj, kk], Areak[ii, jj, min(kk + Int32(1), n_ak)], ak_f)
                p1 = _viscous_cell_inv_h(v1, Areak[ii, jj, kk + Int32(1)], Areak[ii, jj, min(kk + Int32(2), n_ak)], ak_f)
                pm1 = _viscous_cell_inv_h(Vol[ii, jj, kk - Int32(1)], Areak[ii, jj, kk - Int32(1)], Areak[ii, jj, kk], ak_f)
                pm2 = _viscous_cell_inv_h(Vol[ii, jj, kk - Int32(2)], Areak[ii, jj, kk - Int32(2)], Areak[ii, jj, kk - Int32(1)], ak_f)
                p2 = _viscous_cell_inv_h(Vol[ii, jj, kk + Int32(2)], Areak[ii, jj, kk + Int32(2)], Areak[ii, jj, min(kk + Int32(3), n_ak)], ak_f)
                p3 = _viscous_cell_inv_h(Vol[ii, jj, kk + Int32(3)], Areak[ii, jj, kk + Int32(3)], Areak[ii, jj, min(kk + Int32(4), n_ak)], ak_f)
                if !(_viscous_rel_close(v0, v1, tol) && p0 > zero(T) &&
                     _viscous_rel_close(p0, p1, tol) && _viscous_rel_close(p0, pm1, tol) &&
                     _viscous_rel_close(p0, pm2, tol) && _viscous_rel_close(p0, p2, tol) &&
                     _viscous_rel_close(p0, p3, tol))
                    flags[9] = Int32(1)
                end
            end
        end
        if Float64(m_ij) > max_dots[1]; gpu_atomic_max!(max_dots, Int32(1), Float64(m_ij)); end
        if Float64(m_ik) > max_dots[2]; gpu_atomic_max!(max_dots, Int32(2), Float64(m_ik)); end
        if Float64(m_jk) > max_dots[3]; gpu_atomic_max!(max_dots, Int32(3), Float64(m_jk)); end
    end
    return
end

function _block_viscous_geom_flags(block)
    src_ids = (
        objectid(block.Areai), objectid(block.Areaj), objectid(block.Areak),
        objectid(block.nxi), objectid(block.nyi), objectid(block.nzi),
        objectid(block.nxj), objectid(block.nyj), objectid(block.nzj),
        objectid(block.nxk), objectid(block.nyk), objectid(block.nzk),
        objectid(block.Vol),
    )
    key = _viscous_metric_cache_key(block)
    cached = get(_VISCOUS_ORTHO_CACHE, key, nothing)
    if cached !== nothing && cached.src_ids === src_ids
        return cached.flags
    end
    nxp, nyp, nzp = Int32(block.Nx), Int32(block.Ny), Int32(block.Nz)
    check_unif = @static if viscous_order != 2 && NG >= 3
        true
    else
        false
    end
    init_u = check_unif ? Int32(0) : Int32(1)
    has_i_in = (nxp >= Int32(7))
    init_in = has_i_in ? Int32(0) : Int32(1)
    init_u_in = (check_unif && has_i_in) ? Int32(0) : Int32(1)
    flags_d = GPUArray(Int32[0, 0, 0, 0, 0, 0, init_u, init_u, init_u, init_in, init_in, init_u_in])
    max_dots_d = GPUArray(Float64[0.0, 0.0, 0.0])
    total = Int(nxp + Int32(1)) * Int(nyp + Int32(1)) * Int(nzp + Int32(1))
    tpb = (@isdefined(USE_CPU) && USE_CPU) ? Int32(min(64, max(total, 1))) : Int32(256)
    @gpu_launch threads=(tpb, Int32(1), Int32(1)) blocks=(Int32(cld(max(total, 1), Int(tpb))), Int32(1), Int32(1)) _structured_check_viscous_ortho_kernel!(
        flags_d, max_dots_d,
        block.Areai, block.Areaj, block.Areak,
        block.nxi, block.nyi, block.nzi,
        block.nxj, block.nyj, block.nzj,
        block.nxk, block.nyk, block.nzk,
        block.Vol, nxp, nyp, nzp,
    )
    gpu_sync()
    fh = Array(flags_d)
    md = Array(max_dots_d)
    i_oj = fh[1] == Int32(0); i_ok = fh[2] == Int32(0)
    j_oi = fh[3] == Int32(0); j_ok = fh[4] == Int32(0)
    k_oi = fh[5] == Int32(0); k_oj = fh[6] == Int32(0)
    flags = (
        ortho_ij = i_oj && j_oi, ortho_ik = i_ok && k_oi, ortho_jk = j_ok && k_oj,
        unif_i = fh[7] == Int32(0), unif_j = fh[8] == Int32(0), unif_k = fh[9] == Int32(0),
        i_ortho_j = i_oj, i_ortho_k = i_ok,
        i_in_ortho_j = fh[10] == Int32(0), i_in_ortho_k = fh[11] == Int32(0),
        unif_i_in = fh[12] == Int32(0),
        j_ortho_i = j_oi, j_ortho_k = j_ok,
        k_ortho_i = k_oi, k_ortho_j = k_oj,
    )
    _VISCOUS_ORTHO_CACHE[key] = (src_ids=src_ids, flags=flags, max_dots=(md[1], md[2], md[3]))
    return flags
end

function _block_viscous_geom_max_dots(block)
    _block_viscous_geom_flags(block)
    cached = get(_VISCOUS_ORTHO_CACHE, _viscous_metric_cache_key(block), nothing)
    return cached === nothing ? (0.0, 0.0, 0.0) : cached.max_dots
end

function _block_viscous_is_orthogonal(block)::Bool
    f = _block_viscous_geom_flags(block)
    return f.ortho_ij && f.ortho_ik && f.ortho_jk
end

# ═════════════════════════════════════════════════════════════════════════════
# Bitwise i-invariance detection for extruded meshes (pipe / channel / duct)
# ═════════════════════════════════════════════════════════════════════════════
function _check_array_i_invariant_kernel!(
    bad_flag, arr, i_lo::Int32, i_hi::Int32, i_ref::Int32,
    j_lo::Int32, j_hi::Int32, k_lo::Int32, k_hi::Int32,
)
    di = i_hi - i_lo + Int32(1)
    dj = j_hi - j_lo + Int32(1)
    dk = k_hi - k_lo + Int32(1)
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    idx > di * dj * dk && return
    li, lj, lk = _viscous_udiv_coords(idx - Int32(1), di, dj)
    ii = i_lo + li - Int32(1)
    jj = j_lo + lj - Int32(1)
    kk = k_lo + lk - Int32(1)
    @inbounds begin
        if bad_flag[1] == Int32(0) && arr[ii, jj, kk] != arr[i_ref, jj, kk]
            bad_flag[1] = Int32(1)
        end
    end
    return
end

function _array_is_i_invariant(
    arr, i_lo::Int, i_hi::Int, i_ref::Int, j_lo::Int, j_hi::Int, k_lo::Int, k_hi::Int,
)::Bool
    i_hi <= i_lo && return true
    di = i_hi - i_lo + 1
    dj = j_hi - j_lo + 1
    dk = k_hi - k_lo + 1
    (di <= 0 || dj <= 0 || dk <= 0) && return true
    bad_d = GPUArray(Int32[0])
    total = di * dj * dk
    tpb = (@isdefined(USE_CPU) && USE_CPU) ? Int32(min(64, max(total, 1))) : Int32(256)
    @gpu_launch threads=(tpb, Int32(1), Int32(1)) blocks=(Int32(cld(max(total, 1), Int(tpb))), Int32(1), Int32(1)) _check_array_i_invariant_kernel!(
        bad_d, arr, Int32(i_lo), Int32(i_hi), Int32(i_ref),
        Int32(j_lo), Int32(j_hi), Int32(k_lo), Int32(k_hi),
    )
    gpu_sync()
    return Array(bad_d)[1] == Int32(0)
end

function _viscous_metric_cache_dir_is_i_invariant(
    block, wall_Tw::NTuple{6, FT}, ::Val{DIR}, ::Val{OT1}, ::Val{OT2},
)::Bool where {DIR, OT1, OT2}
    nxp, nyp, nzp = Int(block.Nx), Int(block.Ny), Int(block.Nz)
    nxp <= 1 && return false
    ng = Int(NG)
    i_ref = ng + 1
    if DIR == 1
        (wall_Tw[1] > zero(FT) || wall_Tw[2] > zero(FT)) && return false
        # DIR=1 reads i in [ng-2 .. nxp+ng+4] for Areai/Vol and [ng .. nxp+ng+1] for cross faces.
        i_a_lo = max(1, ng - 2)
        i_a_hi = min(size(block.Areai, 1), nxp + ng + 4)
        i_v_hi = min(size(block.Vol, 1), nxp + ng + 3)
        j_lo, j_hi = ng + 1, nyp + ng
        k_lo, k_hi = ng + 1, nzp + ng
        _array_is_i_invariant(block.Areai, i_a_lo, i_a_hi, i_ref, j_lo, j_hi, k_lo, k_hi) || return false
        _array_is_i_invariant(block.Vol, i_a_lo, i_v_hi, i_ref, j_lo, j_hi, k_lo, k_hi) || return false
        for arr in (block.nxi, block.nyi, block.nzi)
            _array_is_i_invariant(arr, ng + 1, nxp + ng + 1, i_ref, j_lo, j_hi, k_lo, k_hi) || return false
        end
        if !OT1
            for arr in (block.Areaj, block.nxj, block.nyj, block.nzj)
                _array_is_i_invariant(arr, ng, nxp + ng + 1, i_ref, j_lo, j_hi + 1, k_lo, k_hi) || return false
            end
        end
        if !OT2
            for arr in (block.Areak, block.nxk, block.nyk, block.nzk)
                _array_is_i_invariant(arr, ng, nxp + ng + 1, i_ref, j_lo, j_hi, k_lo, k_hi + 1) || return false
            end
        end
        return true
    elseif DIR == 2
        # DIR=2 ONLY accesses i in [ng+1 .. nxp+ng] (and i+1 <= nxp+ng+1 for Areai/n_i if !OT1).
        # Never touches INLET/OUTLET ghost slices i <= ng or i > nxp+ng!
        i_lo, i_hi = ng + 1, nxp + ng
        j_a_lo, j_a_hi = max(1, ng - 2), min(size(block.Areaj, 2), nyp + ng + 4)
        j_v_hi = min(size(block.Vol, 2), nyp + ng + 3)
        k_lo, k_hi = ng + 1, nzp + ng
        _array_is_i_invariant(block.Areaj, i_lo, i_hi, i_ref, j_a_lo, j_a_hi, k_lo, k_hi) || return false
        _array_is_i_invariant(block.Vol, i_lo, i_hi, i_ref, j_a_lo, j_v_hi, k_lo, k_hi) || return false
        for arr in (block.nxj, block.nyj, block.nzj)
            _array_is_i_invariant(arr, i_lo, i_hi, i_ref, ng + 1, nyp + ng + 1, k_lo, k_hi) || return false
        end
        if !OT1
            for arr in (block.Areai, block.nxi, block.nyi, block.nzi)
                _array_is_i_invariant(arr, i_lo, i_hi + 1, i_ref, ng, nyp + ng + 1, k_lo, k_hi) || return false
            end
        end
        if !OT2
            for arr in (block.Areak, block.nxk, block.nyk, block.nzk)
                _array_is_i_invariant(arr, i_lo, i_hi, i_ref, ng, nyp + ng + 1, k_lo, k_hi + 1) || return false
            end
        end
        return true
    else
        # DIR=3 ONLY accesses i in [ng+1 .. nxp+ng] (and i+1 <= nxp+ng+1 for Areai/n_i if !OT1).
        i_lo, i_hi = ng + 1, nxp + ng
        j_lo, j_hi = ng + 1, nyp + ng
        k_a_lo, k_a_hi = max(1, ng - 2), min(size(block.Areak, 3), nzp + ng + 4)
        k_v_hi = min(size(block.Vol, 3), nzp + ng + 3)
        _array_is_i_invariant(block.Areak, i_lo, i_hi, i_ref, j_lo, j_hi, k_a_lo, k_a_hi) || return false
        _array_is_i_invariant(block.Vol, i_lo, i_hi, i_ref, j_lo, j_hi, k_a_lo, k_v_hi) || return false
        for arr in (block.nxk, block.nyk, block.nzk)
            _array_is_i_invariant(arr, i_lo, i_hi, i_ref, j_lo, j_hi, ng + 1, nzp + ng + 1) || return false
        end
        if !OT1
            for arr in (block.Areai, block.nxi, block.nyi, block.nzi)
                _array_is_i_invariant(arr, i_lo, i_hi + 1, i_ref, j_lo, j_hi, ng, nzp + ng + 1) || return false
            end
        end
        if !OT2
            for arr in (block.Areaj, block.nxj, block.nyj, block.nzj)
                _array_is_i_invariant(arr, i_lo, i_hi, i_ref, j_lo, j_hi + 1, ng, nzp + ng + 1) || return false
            end
        end
        return true
    end
end

# ═════════════════════════════════════════════════════════════════════════════
# Static per-block viscous metric cache
# ═════════════════════════════════════════════════════════════════════════════
function _viscous_metric_cache_mode()::Symbol
    env = isdefined(@__MODULE__, :ENV) ? getfield(@__MODULE__, :ENV) : Base.ENV
    raw = lowercase(strip(String(get(env, "OPENCFD_VISCOUS_METRIC_CACHE", "auto"))))
    raw in ("0", "false", "no", "off") && return :off
    raw in ("1", "true", "yes", "on") && return :on
    return :auto
end

function _viscous_metric_cache_min_free_bytes()::Int64
    env = isdefined(@__MODULE__, :ENV) ? getfield(@__MODULE__, :ENV) : Base.ENV
    raw = strip(String(get(env, "OPENCFD_VISCOUS_METRIC_MIN_FREE_MB", "3072")))
    parsed = tryparse(Int64, raw)
    mb = parsed === nothing ? Int64(3072) : max(Int64(0), parsed)
    return mb * Int64(1_048_576)
end

@inline _viscous_metric_cache_ncomp(::Val{true}, ::Val{true}) = Int32(2)
@inline _viscous_metric_cache_ncomp(::Val{true}, ::Val{false}) = Int32(3)
@inline _viscous_metric_cache_ncomp(::Val{false}, ::Val{true}) = Int32(3)
@inline _viscous_metric_cache_ncomp(::Val{false}, ::Val{false}) = Int32(4)

function _viscous_fill_metric_cache_kernel!(
    vcache,
    Areai, Areaj, Areak,
    nxi, nyi, nzi, nxj, nyj, nzj, nxk, nyk, nzk,
    Vol, nxp::Int32, nyp::Int32, nzp::Int32,
    tw_lo::FT, tw_hi::FT,
    ::Val{DIR}, ::Val{OT1}, ::Val{OT2}, ::Val{INV_I},
) where {DIR, OT1, OT2, INV_I}
    dx = INV_I ? Int32(1) : (DIR == 1 ? nxp + Int32(1) : nxp)
    dy = DIR == 2 ? nyp + Int32(1) : nyp
    dz = DIR == 3 ? nzp + Int32(1) : nzp
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    idx > dx * dy * dz && return
    fi, fj, fk = _viscous_udiv_coords(idx - Int32(1), dx, dy)
    ng = Int32(NG)
    i = INV_I ? (ng + Int32(1)) : (DIR == 1 ? (fi + ng - Int32(1)) : (fi + ng))
    j = DIR == 2 ? (fj + ng - Int32(1)) : (fj + ng)
    k = DIR == 3 ? (fk + ng - Int32(1)) : (fk + ng)

    @inbounds begin
        if DIR == 1
            iL = i; iR = i + Int32(1)
            area_f = Areai[iR, j, k]
            fnx = nxi[iR, j, k]; fny = nyi[iR, j, k]; fnz = nzi[iR, j, k]
            use_high, metric_scale, wL, _ = _viscous_face_norm_i(
                Areai, Vol, area_f, Int(i), Int(j), Int(k), tw_lo, tw_hi, Int(nxp),
            )
            Vf_inv = _viscous_face_vf_inv(Vol[iL, j, k], Vol[iR, j, k], i, Int(nxp), tw_lo, tw_hi)
            n_dot_n = (fnx * fnx + fny * fny + fnz * fnz) * area_f * (Vf_inv * metric_scale)
            t1_dot_n = OT1 ? zero(FT) : _viscous_cross_dot4(
                Areaj, nxj, nyj, nzj, fnx, fny, fnz,
                iL, j, k, iL, j + Int32(1), k, iR, j, k, iR, j + Int32(1), k,
            ) * FT(0.25) * Vf_inv
            t2_dot_n = OT2 ? zero(FT) : _viscous_cross_dot4(
                Areak, nxk, nyk, nzk, fnx, fny, fnz,
                iL, j, k, iL, j, k + Int32(1), iR, j, k, iR, j, k + Int32(1),
            ) * FT(0.25) * Vf_inv
        elseif DIR == 2
            jL = j; jR = j + Int32(1)
            area_f = Areaj[i, jR, k]
            fnx = nxj[i, jR, k]; fny = nyj[i, jR, k]; fnz = nzj[i, jR, k]
            use_high, metric_scale, wL, _ = _viscous_face_norm_j(
                Areaj, Vol, area_f, Int(i), Int(j), Int(k), tw_lo, tw_hi, Int(nyp),
            )
            Vf_inv = _viscous_face_vf_inv(Vol[i, jL, k], Vol[i, jR, k], j, Int(nyp), tw_lo, tw_hi)
            n_dot_n = (fnx * fnx + fny * fny + fnz * fnz) * area_f * (Vf_inv * metric_scale)
            t1_dot_n = OT1 ? zero(FT) : _viscous_cross_dot4(
                Areai, nxi, nyi, nzi, fnx, fny, fnz,
                i, jL, k, i + Int32(1), jL, k, i, jR, k, i + Int32(1), jR, k,
            ) * FT(0.25) * Vf_inv
            t2_dot_n = OT2 ? zero(FT) : _viscous_cross_dot4(
                Areak, nxk, nyk, nzk, fnx, fny, fnz,
                i, jL, k, i, jL, k + Int32(1), i, jR, k, i, jR, k + Int32(1),
            ) * FT(0.25) * Vf_inv
        else
            kL = k; kR = k + Int32(1)
            area_f = Areak[i, j, kR]
            fnx = nxk[i, j, kR]; fny = nyk[i, j, kR]; fnz = nzk[i, j, kR]
            use_high, metric_scale, wL, _ = _viscous_face_norm_k(
                Areak, Vol, area_f, Int(i), Int(j), Int(k), tw_lo, tw_hi, Int(nzp),
            )
            Vf_inv = _viscous_face_vf_inv(Vol[i, j, kL], Vol[i, j, kR], k, Int(nzp), tw_lo, tw_hi)
            n_dot_n = (fnx * fnx + fny * fny + fnz * fnz) * area_f * (Vf_inv * metric_scale)
            t1_dot_n = OT1 ? zero(FT) : _viscous_cross_dot4(
                Areai, nxi, nyi, nzi, fnx, fny, fnz,
                i, j, kL, i + Int32(1), j, kL, i, j, kR, i + Int32(1), j, kR,
            ) * FT(0.25) * Vf_inv
            t2_dot_n = OT2 ? zero(FT) : _viscous_cross_dot4(
                Areaj, nxj, nyj, nzj, fnx, fny, fnz,
                i, j, kL, i, j + Int32(1), kL, i, j, kR, i, j + Int32(1), kR,
            ) * FT(0.25) * Vf_inv
        end
        vcache[fi, fj, fk, 1] = n_dot_n
        vcache[fi, fj, fk, 2] = use_high ? wL : -wL
        if !OT1 && !OT2
            vcache[fi, fj, fk, 3] = t1_dot_n
            vcache[fi, fj, fk, 4] = t2_dot_n
        elseif !OT1
            vcache[fi, fj, fk, 3] = t1_dot_n
        elseif !OT2
            vcache[fi, fj, fk, 3] = t2_dot_n
        end
    end
    return
end

@inline function _viscous_eval_cached_full_gg_flux(
    Q, gg_buf, vcache,
    i::Int32, j::Int32, k::Int32,
    ci_v::Int32, cj::Int32, ck::Int32,
    n_cells::Int32, use_high::Bool, tw_lo::FT, tw_hi::FT,
    fnx::FT, fny::FT, fnz::FT,
    n_dot_n::FT, t1_dot_n::FT, t2_dot_n::FT,
    ::Val{DIR}, ::Val{OT1}, ::Val{OT2},
) where {DIR, OT1, OT2}
    iR = DIR == 1 ? i + Int32(1) : i
    jR = DIR == 2 ? j + Int32(1) : j
    kR = DIR == 3 ? k + Int32(1) : k
    idx_dir = DIR == 1 ? i : (DIR == 2 ? j : k)
    T1 = DIR == 1 ? 2 : 1
    T2 = DIR == 3 ? 2 : 3
    dT_dn = zero(FT)
    divu = zero(FT)
    acc_x = zero(FT)
    acc_y = zero(FT)
    acc_z = zero(FT)
    @_gpu_nounroll for iter in Int32(1):Int32(4)
        c = iter == Int32(1) ? Int32(6) : iter
        dn = n_dot_n * _viscous_grad_face_dir(Q, i, j, k, c, use_high, n_cells, tw_lo, tw_hi, Val(DIR))
        if !OT1 && t1_dot_n != zero(FT)
            dn += t1_dot_n * _viscous_grad_cell_avg_dir(Q, i, j, k, iR, jR, kR, c, false, Val(T1))
        end
        if !OT2 && t2_dot_n != zero(FT)
            dn += t2_dot_n * _viscous_grad_cell_avg_dir(Q, i, j, k, iR, jR, kR, c, false, Val(T2))
        end
        if iter == Int32(1)
            dT_dn = dn
            continue
        end
        ggx, ggy, ggz = _viscous_gg_face_read(gg_buf, i, j, k, iR, jR, kR, iter)
        corr = dn - (ggx * fnx + ggy * fny + ggz * fnz)
        gx = ggx + corr * fnx
        gy = ggy + corr * fny
        gz = ggz + corr * fnz
        divu, acc_x, acc_y, acc_z = _viscous_accum_stress(
            iter, divu, acc_x, acc_y, acc_z, gx, gy, gz, dn, fnx, fny, fnz,
        )
    end
    @inbounds begin
        wL = abs(vcache[ci_v, cj, ck, 2])
        wR = one(FT) - wL
        u_f = wL * Q[i, j, k, 2] + wR * Q[iR, jR, kR, 2]
        v_f = wL * Q[i, j, k, 3] + wR * Q[iR, jR, kR, 3]
        w_f = wL * Q[i, j, k, 4] + wR * Q[iR, jR, kR, 4]
        T_f = _wall_face_temperature(wL * Q[i, j, k, 6] + wR * Q[iR, jR, kR, 6], idx_dir, n_cells, tw_lo, tw_hi)
    end
    mu = get_viscosity(T_f)
    kappa = mu * Cp / Pr
    c_div = (FT(2e0) / FT(3e0)) * divu
    fv_rhou = mu * (acc_x - c_div * fnx)
    fv_rhov = mu * (acc_y - c_div * fny)
    fv_rhow = mu * (acc_z - c_div * fnz)
    qn = -kappa * dT_dn
    fv_E = (fv_rhou * u_f + fv_rhov * v_f + fv_rhow * w_f) - qn
    return fv_rhou, fv_rhov, fv_rhow, fv_E
end

function viscous_flux_cached_dir_kernel!(
    Q, Fv, Area_d, fnx_arr, fny_arr, fnz_arr, vcache, gg_buf,
    nxp::Int32, nyp::Int32, nzp::Int32,
    tw_lo::FT, tw_hi::FT,
    i0::Int32, j0::Int32, k0::Int32,
    dx_lin::Int32, dy_lin::Int32, dz_lin::Int32,
    ::Val{DIR}, ::Val{OT1}, ::Val{OT2},
) where {DIR, OT1, OT2}
    ok_coord, i, j, k = _viscous_thread_coords(i0, j0, k0, dx_lin, dy_lin, dz_lin)
    ok_coord || return
    ng = Int32(NG)
    i_lo = DIR == 1 ? ng : ng + Int32(1)
    j_lo = DIR == 2 ? ng : ng + Int32(1)
    k_lo = DIR == 3 ? ng : ng + Int32(1)
    if i > nxp + ng || j > nyp + ng || k > nzp + ng || i < i_lo || j < j_lo || k < k_lo
        return
    end
    fi_g = DIR == 1 ? i + Int32(1) : i
    fj_g = DIR == 2 ? j + Int32(1) : j
    fk_g = DIR == 3 ? k + Int32(1) : k
    ci_v = size(vcache, 1) == 1 ? Int32(1) : (DIR == 1 ? (i - ng + Int32(1)) : (i - ng))
    cj = DIR == 2 ? (j - ng + Int32(1)) : (j - ng)
    ck = DIR == 3 ? (k - ng + Int32(1)) : (k - ng)
    @inbounds begin
        fnx = fnx_arr[fi_g, fj_g, fk_g]
        fny = fny_arr[fi_g, fj_g, fk_g]
        fnz = fnz_arr[fi_g, fj_g, fk_g]
        n_dot_n = vcache[ci_v, cj, ck, 1]
        use_high = vcache[ci_v, cj, ck, 2] > zero(FT)
        t1_dot_n = OT1 ? zero(FT) : vcache[ci_v, cj, ck, 3]
        t2_dot_n = OT2 ? zero(FT) : (OT1 ? vcache[ci_v, cj, ck, 3] : vcache[ci_v, cj, ck, 4])
    end
    n_cells = DIR == 1 ? nxp : (DIR == 2 ? nyp : nzp)
    fv_rhou, fv_rhov, fv_rhow, fv_E = _viscous_eval_cached_full_gg_flux(
        Q, gg_buf, vcache, i, j, k, ci_v, cj, ck,
        n_cells, use_high, tw_lo, tw_hi,
        fnx, fny, fnz, n_dot_n, t1_dot_n, t2_dot_n,
        Val(DIR), Val(OT1), Val(OT2),
    )
    th = Int32(STRUCTURED_FLUX_TANGENTIAL_HALO)
    fi_out = DIR == 1 ? (i - ng + Int32(1)) : (i - ng + th)
    fj_out = DIR == 2 ? (j - ng + Int32(1)) : (j - ng + th)
    fk_out = DIR == 3 ? (k - ng + Int32(1)) : (k - ng + th)
    @inbounds begin
        area = Area_d[fi_g, fj_g, fk_g]
        Fv[fi_out, fj_out, fk_out, 1] = zero(FT)
        Fv[fi_out, fj_out, fk_out, 2] = fv_rhou * area
        Fv[fi_out, fj_out, fk_out, 3] = fv_rhov * area
        Fv[fi_out, fj_out, fk_out, 4] = fv_rhow * area
        Fv[fi_out, fj_out, fk_out, 5] = fv_E * area
        @static if equation_type == :MHD
            Fv[fi_out, fj_out, fk_out, 6] = zero(FT)
            Fv[fi_out, fj_out, fk_out, 7] = zero(FT)
            Fv[fi_out, fj_out, fk_out, 8] = zero(FT)
            Fv[fi_out, fj_out, fk_out, 9] = zero(FT)
        end
    end
    return
end

function _viscous_metric_cache_entry(
    block, wall_Tw::NTuple{6, FT},
    ortho_val::Val{ORTHO}, unif_val::Val{UNIF_N}, ::Val{DIR},
) where {ORTHO, UNIF_N, DIR}
    mode = _viscous_metric_cache_mode()
    mode === :off && return nothing
    ot1_val = _viscous_ortho_t1_val(ortho_val)
    ot2_val = _viscous_ortho_t2_val(ortho_val)
    ot1 = ot1_val === Val(true)
    ot2 = ot2_val === Val(true)
    # Uniform & doubly-orthogonal axes already bypass all metric setup at zero VRAM cost.
    (mode === :auto && UNIF_N && ot1 && ot2) && return nothing

    tw_lo = wall_Tw[2 * DIR - 1]
    tw_hi = wall_Tw[2 * DIR]
    sig = (
        objectid(block.Areai), objectid(block.Areaj), objectid(block.Areak),
        objectid(block.nxi), objectid(block.nyi), objectid(block.nzi),
        objectid(block.nxj), objectid(block.nyj), objectid(block.nzj),
        objectid(block.nxk), objectid(block.nyk), objectid(block.nzk),
        objectid(block.Vol), tw_lo, tw_hi, ot1, ot2,
    )
    per_block = get!(_VISCOUS_METRIC_CACHE, _viscous_metric_cache_key(block)) do
        Dict{Int, Any}()
    end
    cached = get(per_block, DIR, nothing)
    if cached !== nothing && cached.sig === sig
        return cached.arr === nothing ? nothing : cached
    end

    nxp, nyp, nzp = Int(block.Nx), Int(block.Ny), Int(block.Nz)
    inv_i = _viscous_metric_cache_dir_is_i_invariant(block, wall_Tw, Val(DIR), ot1_val, ot2_val)
    dx = inv_i ? 1 : (DIR == 1 ? nxp + 1 : nxp)
    dy = DIR == 2 ? nyp + 1 : nyp
    dz = DIR == 3 ? nzp + 1 : nzp
    ncomp = Int(_viscous_metric_cache_ncomp(ot1_val, ot2_val))
    old_b = cached === nothing ? Int64(0) :
        (cached.arr === nothing ? Int64(0) : Int64(length(cached.arr)) * Int64(sizeof(eltype(cached.arr))))
    if mode === :auto &&
       ((@isdefined(USE_CUDA) && USE_CUDA) || (@isdefined(USE_ROCM) && USE_ROCM)) &&
       isdefined(@__MODULE__, :gpu_memory_info)
        free_b, total_b = gpu_memory_info()
        if total_b > UInt64(0)
            needed_b = Int64(dx) * Int64(dy) * Int64(dz) * Int64(ncomp) * Int64(sizeof(FT))
            min_free_b = inv_i ? min(_viscous_metric_cache_min_free_bytes(), Int64(512) * Int64(1_048_576)) :
                                 _viscous_metric_cache_min_free_bytes()
            if Int64(free_b) + old_b - needed_b < min_free_b
                per_block[DIR] = (sig=sig, arr=nothing, inv_i=false)
                return nothing
            end
        end
    end
    if cached !== nothing && cached.arr !== nothing
        delete!(per_block, DIR)
        isdefined(@__MODULE__, :gpu_sync) && gpu_sync()
        isdefined(@__MODULE__, :gpu_unsafe_free!) && gpu_unsafe_free!(cached.arr)
    end
    vcache = similar(block.Areai, FT, dx, dy, dz, ncomp)
    total = dx * dy * dz
    tpb = (@isdefined(USE_CPU) && USE_CPU) ? Int32(min(64, max(total, 1))) : Int32(256)
    if inv_i
        @gpu_launch threads=(tpb, Int32(1), Int32(1)) blocks=(Int32(cld(max(total, 1), Int(tpb))), Int32(1), Int32(1)) _viscous_fill_metric_cache_kernel!(
            vcache,
            block.Areai, block.Areaj, block.Areak,
            block.nxi, block.nyi, block.nzi,
            block.nxj, block.nyj, block.nzj,
            block.nxk, block.nyk, block.nzk,
            block.Vol, Int32(nxp), Int32(nyp), Int32(nzp),
            tw_lo, tw_hi, Val(DIR), ot1_val, ot2_val, Val(true),
        )
    else
        @gpu_launch threads=(tpb, Int32(1), Int32(1)) blocks=(Int32(cld(max(total, 1), Int(tpb))), Int32(1), Int32(1)) _viscous_fill_metric_cache_kernel!(
            vcache,
            block.Areai, block.Areaj, block.Areak,
            block.nxi, block.nyi, block.nzi,
            block.nxj, block.nyj, block.nzj,
            block.nxk, block.nyk, block.nzk,
            block.Vol, Int32(nxp), Int32(nyp), Int32(nzp),
            tw_lo, tw_hi, Val(DIR), ot1_val, ot2_val, Val(false),
        )
    end
    entry = (sig=sig, arr=vcache, inv_i=inv_i)
    per_block[DIR] = entry
    return entry
end

function _viscous_metric_cache_get(
    block, wall_Tw::NTuple{6, FT},
    ortho_val::Val{ORTHO}, unif_val::Val{UNIF_N}, ::Val{DIR},
) where {ORTHO, UNIF_N, DIR}
    entry = _viscous_metric_cache_entry(block, wall_Tw, ortho_val, unif_val, Val(DIR))
    return entry === nothing ? nothing : entry.arr
end

function _viscous_launch_cached_interior!(
    Q, Fv, block, nxp, nyp, nzp, wall_Tw::NTuple{6, FT}, gg_buf,
    th, nb, i0::Int32, j0::Int32, k0::Int32, dx::Int32, dy::Int32, dz::Int32,
    ortho_val::Val{ORTHO}, unif_val::Val{UNIF_N}, ::Val{DIR},
)::Bool where {ORTHO, UNIF_N, DIR}
    gg_buf === nothing && return false
    entry = _viscous_metric_cache_entry(block, wall_Tw, ortho_val, unif_val, Val(DIR))
    entry === nothing && return false
    vcache = entry.arr
    Area_d = DIR == 1 ? block.Areai : (DIR == 2 ? block.Areaj : block.Areak)
    fnx_a = DIR == 1 ? block.nxi : (DIR == 2 ? block.nxj : block.nxk)
    fny_a = DIR == 1 ? block.nyi : (DIR == 2 ? block.nyj : block.nyk)
    fnz_a = DIR == 1 ? block.nzi : (DIR == 2 ? block.nzj : block.nzk)
    tw_lo = wall_Tw[2 * DIR - 1]
    tw_hi = wall_Tw[2 * DIR]
    ot1_val = _viscous_ortho_t1_val(ortho_val)
    ot2_val = _viscous_ortho_t2_val(ortho_val)
    @gpu_launch threads=th blocks=nb viscous_flux_cached_dir_kernel!(
        Q, Fv, Area_d, fnx_a, fny_a, fnz_a, vcache, gg_buf,
        Int32(nxp), Int32(nyp), Int32(nzp), tw_lo, tw_hi,
        i0, j0, k0, dx, dy, dz, Val(DIR), ot1_val, ot2_val,
    )
    return true
end

function clear_viscous_metric_cache!(blocks=nothing)
    freed_any = false
    if blocks === nothing
        for (_, per_block) in _VISCOUS_METRIC_CACHE
            for (_, entry) in per_block
                entry.arr === nothing && continue
                if !freed_any
                    isdefined(@__MODULE__, :gpu_sync) && gpu_sync()
                    freed_any = true
                end
                isdefined(@__MODULE__, :gpu_unsafe_free!) && gpu_unsafe_free!(entry.arr)
            end
        end
        empty!(_VISCOUS_METRIC_CACHE)
    else
        for (_, b) in blocks
            per_block = pop!(_VISCOUS_METRIC_CACHE, _viscous_metric_cache_key(b), nothing)
            per_block === nothing && continue
            for (_, entry) in per_block
                entry.arr === nothing && continue
                if !freed_any
                    isdefined(@__MODULE__, :gpu_sync) && gpu_sync()
                    freed_any = true
                end
                isdefined(@__MODULE__, :gpu_unsafe_free!) && gpu_unsafe_free!(entry.arr)
            end
        end
    end
    return nothing
end
