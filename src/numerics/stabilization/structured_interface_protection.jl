# Interface stencil tapering and geometric smoothness protection.


# ═══════════════════════════════════════════════════════════════════════════════
# Interface Stencil Tapering & Cross-Type Protection
# ═══════════════════════════════════════════════════════════════════════════════

# Central stencils (symmetric about the face)
const _CD2_C = Float64[0.0,  0.0,     0.0,    1/2,    1/2,    0.0,     0.0]
const _CD4_C = Float64[0.0,  0.0,    -1/12,   7/12,   7/12,  -1/12,    0.0]
const _CD6_C = Float64[0.0,  1/60,   -2/15,  37/60,  37/60,  -2/15,   1/60]

# Upwind stencils (biased toward the L-side cell j)
const _UP1_U = Float64[0.0,  0.0,     0.0,    1.0,    0.0,    0.0,     0.0]
const _UP3_U = Float64[0.0,  0.0,    -1/6,    5/6,    1/3,    0.0,     0.0]
const _UP5_U = Float64[0.0,  2/60,  -13/60,  47/60,  27/60,  -3/60,   0.0]

# Delta = upwind - central for each level
const _Δ_CD2 = _UP1_U .- _CD2_C
const _Δ_CD4 = _UP3_U .- _CD4_C
const _Δ_CD6 = _UP5_U .- _CD6_C

# Upwind boost at interblock boundaries
const _INTERFACE_PHI = Float64[0.50, 0.50, 0.40, 0.30, 0.20, 0.15, 0.10, 0.08]
const _INTERFACE_PHI_K = Float64[0.50, 0.50, 0.40, 0.30, 0.20, 0.15, 0.10, 0.08]

const _CROSSTYPE_N_PROTECT = 4
const _CROSSTYPE_PHI = Float64[1.0, 1.0, 0.80, 0.60]

# Topology singularity info is computed by compute_connectivity_singularity_info
# (via load_multiblock_connectivity) and owned by run_state.singularity_info,
# then passed explicitly to prepare_structured_block_geometry /
# apply_topology_smoothness_protection!.
const _GEOM_MILD_ANGLE_THRESHOLD = 0.5      # degrees (C1 bend / mild C0 kink)
const _GEOM_MILD_STRETCH_THRESHOLD = 1.05   # ratio / cross-seam slope jump
const _GEOM_ANGLE_THRESHOLD = 5.0           # degrees (severe C0 kink)
const _GEOM_STRETCH_THRESHOLD = 1.2         # ratio (severe stretch jump)
const _GEOM_WLSQ_ANGLE_THRESHOLD = 15.0     # degrees (severe non-singular C0 kink routed to WLSQ)
const _GEOM_MAX_TIER1_STRETCH = 2.5         # ratio (stretch above this routes to WLSQ)
const _GEOM_C1_PHI = Float64[0.50, 0.40, 0.30, 0.20]

@inline function _interface_face_bc_4(face_bc, bid::Int)
    return (
        get(face_bc, (bid, 3), Int32(-1)),
        get(face_bc, (bid, 4), Int32(-1)),
        get(face_bc, (bid, 5), Int32(-1)),
        get(face_bc, (bid, 6), Int32(-1)),
    )
end

@inline function _interface_write_stencil_2d!(Lin, ΔLin, phi, idx1::Int, idx2::Int,
                                              central, delta, phi_val)
    FTl = eltype(phi)
    p = FTl(phi_val)
    @inbounds for s in 1:7
        c = FTl(central[s])
        d = FTl(delta[s])
        Lin[idx1, idx2, s] = c + p * d
        ΔLin[idx1, idx2, s] = d
    end
    @inbounds phi[idx1, idx2] = p
    return nothing
end

@inline function _interface_boost_phi_2d!(Lin, ΔLin, phi, idx1::Int, idx2::Int, boost_val)
    FTl = eltype(phi)
    b = FTl(boost_val)
    @inbounds cur = phi[idx1, idx2]
    if b > cur
        Δϕ = b - cur
        @inbounds for s in 1:7
            Lin[idx1, idx2, s] += Δϕ * ΔLin[idx1, idx2, s]
        end
        @inbounds phi[idx1, idx2] = b
    end
    return nothing
end

@inline function _interface_write_stencil_1d!(Lin, ΔLin, phi, idx::Int, central, delta, phi_val)
    FTl = eltype(phi)
    p = FTl(phi_val)
    @inbounds for s in 1:7
        c = FTl(central[s])
        d = FTl(delta[s])
        Lin[idx, s] = c + p * d
        ΔLin[idx, s] = d
    end
    @inbounds phi[idx] = p
    return nothing
end

@inline function _interface_boost_phi_1d!(Lin, ΔLin, phi, idx::Int, boost_val)
    FTl = eltype(phi)
    b = FTl(boost_val)
    @inbounds cur = phi[idx]
    if b > cur
        Δϕ = b - cur
        @inbounds for s in 1:7
            Lin[idx, s] += Δϕ * ΔLin[idx, s]
        end
        @inbounds phi[idx] = b
    end
    return nothing
end

function apply_interface_taper!(Lin_j, ΔLin_j, phi_j,
                                Lin_k, ΔLin_k, phi_k,
                                face_bc, bid::Int, nyp::Int, nzp::Int, NG_val::Int;
                                verbose::Bool=false,
                                offsets::NTuple{3,Int}=(0, 0, 0),
                                global_dims::NTuple{3,Int}=(0, nyp, nzp))
    bc_jlo, bc_jhi, bc_klo, bc_khi = _interface_face_bc_4(face_bc, bid)
    jlo_inter = (bc_jlo == Int32(0))
    jhi_inter = (bc_jhi == Int32(0))
    klo_inter = (bc_klo == Int32(0))
    khi_inter = (bc_khi == Int32(0))

    # Tier-1 C1-accurate stencils for standalone taper callers:
    # d=0 uses CD4/UP3 (3rd order, exact +h/2 centroid, ZERO 1st-order bias);
    # d=1 uses CD6/UP5; d=2..7 boost phi preserving existing stencil width.
    order_central = (_CD4_C, _CD6_C)
    order_delta   = (_Δ_CD4, _Δ_CD6)
    order_phi     = (_GEOM_C1_PHI[1], _GEOM_C1_PHI[2])
    taper_phi     = (0.50, 0.40, 0.30, 0.20, 0.15, 0.10, 0.08)
    n_replace     = length(order_central)
    n_boost       = length(taper_phi)

    if jlo_inter || jhi_inter
        N2 = size(phi_j, 2)
        ny_g = global_dims[2]
        oy = offsets[2]
        for (active, is_hi) in ((jlo_inter, false), (jhi_inter, true))
            active || continue
            for d in 0:(n_replace - 1)
                idx = (is_hi ? (NG_val + ny_g - d) : (NG_val + d)) - oy
                (idx < NG_val || idx > nyp + NG_val || idx < 1 || idx > size(phi_j, 1)) && continue
                for i2 in 1:N2
                    _interface_write_stencil_2d!(
                        Lin_j, ΔLin_j, phi_j, idx, i2,
                        order_central[d + 1], order_delta[d + 1], order_phi[d + 1],
                    )
                end
            end
            for d in n_replace:(n_boost - 1)
                idx = (is_hi ? (NG_val + ny_g - d) : (NG_val + d)) - oy
                (idx < NG_val || idx > nyp + NG_val || idx < 1 || idx > size(phi_j, 1)) && continue
                for i2 in 1:N2
                    _interface_boost_phi_2d!(Lin_j, ΔLin_j, phi_j, idx, i2, taper_phi[d + 1])
                end
            end
        end
        if verbose
            println("    Block $bid η-interface: lo=$(jlo_inter) hi=$(jhi_inter) (Tier-1 CD4→CD6 taper)")
        end
    end

    if klo_inter || khi_inter
        N1 = size(phi_k, 1)
        nz_g = global_dims[3]
        oz = offsets[3]
        for (active, is_hi) in ((klo_inter, false), (khi_inter, true))
            active || continue
            for d in 0:(n_replace - 1)
                idx = (is_hi ? (NG_val + nz_g - d) : (NG_val + d)) - oz
                (idx < NG_val || idx > nzp + NG_val || idx < 1 || idx > size(phi_k, 2)) && continue
                for i1 in 1:N1
                    _interface_write_stencil_2d!(
                        Lin_k, ΔLin_k, phi_k, i1, idx,
                        order_central[d + 1], order_delta[d + 1], order_phi[d + 1],
                    )
                end
            end
            for d in n_replace:(n_boost - 1)
                idx = (is_hi ? (NG_val + nz_g - d) : (NG_val + d)) - oz
                (idx < NG_val || idx > nzp + NG_val || idx < 1 || idx > size(phi_k, 2)) && continue
                for i1 in 1:N1
                    _interface_boost_phi_2d!(Lin_k, ΔLin_k, phi_k, i1, idx, taper_phi[d + 1])
                end
            end
        end
        if verbose
            println("    Block $bid ζ-interface: lo=$(klo_inter) hi=$(khi_inter) (Tier-1 CD4→CD6 taper)")
        end
    end
end

@inline function _interface_face_bc_all(face_bc, bid::Int)
    return ntuple(fid -> Int32(get(face_bc, (bid, fid), Int32(-1))), Val(6))
end

@inline function _normalized_face_angle_cos(ax::Float64, ay::Float64, az::Float64,
                                            bx::Float64, by::Float64, bz::Float64)
    na = hypot(ax, ay, az)
    nb = hypot(bx, by, bz)
    (na > 1e-30 && nb > 1e-30) || return 1.0
    return clamp((ax * bx + ay * by + az * bz) / (na * nb), -1.0, 1.0)
end

@inline function _seam_normal_cell_thickness(Vol_h, A_face::Float64, ci::Int, cj::Int, ck::Int)
    @inbounds inv_v = Float64(Vol_h[ci, cj, ck])
    (inv_v > 1e-30 && A_face > 1e-30 && isfinite(inv_v) && isfinite(A_face)) || return 0.0
    return 1.0 / (inv_v * A_face)
end

function apply_geometric_smoothness_protection!(
    Lin_j, ΔLin_j, phi_j,
    Lin_k, ΔLin_k, phi_k,
    Areaj_h, nxj_h, nyj_h, nzj_h,
    Areak_h, nxk_h, nyk_h, nzk_h,
    face_bc, bid::Int, nxp::Int, nyp::Int, nzp::Int, NG_val::Int;
    verbose::Bool=false,
    owns_faces::NTuple{6,Bool}=(true, true, true, true, true, true)
)
    cos_threshold = cos(deg2rad(_GEOM_ANGLE_THRESHOLD))
    stretch_threshold = _GEOM_STRETCH_THRESHOLD
    n_protect = min(_CROSSTYPE_N_PROTECT, length(_CROSSTYPE_PHI))
    bc_jlo, bc_jhi, bc_klo, bc_khi = _interface_face_bc_4(face_bc, bid)

    for (fid, active, is_k, is_hi) in (
        (3, owns_faces[3] && bc_jlo == Int32(0), false, false),
        (4, owns_faces[4] && bc_jhi == Int32(0), false, true),
        (5, owns_faces[5] && bc_klo == Int32(0), true,  false),
        (6, owns_faces[6] && bc_khi == Int32(0), true,  true),
    )
        active || continue
        Area_h = is_k ? Areak_h : Areaj_h
        nx_h = is_k ? nxk_h : nxj_h
        ny_h = is_k ? nyk_h : nyj_h
        nz_h = is_k ? nzk_h : nzj_h
        Lin = is_k ? Lin_k : Lin_j
        ΔLin = is_k ? ΔLin_k : ΔLin_j
        phi = is_k ? phi_k : phi_j
        n_normal = is_k ? nzp : nyp
        n_perp = is_k ? nyp : nzp
        f1 = is_hi ? (n_normal + NG_val + 1) : (NG_val + 1)
        f2 = is_hi ? (n_normal + NG_val) : (NG_val + 2)
        for p in (NG_val + 1):(n_perp + NG_val)
            violated = false
            local_cos = 1.0
            local_r = 1.0
            for i in (NG_val + 1):(nxp + NG_val)
                jj1, kk1 = is_k ? (p, f1) : (f1, p)
                jj2, kk2 = is_k ? (p, f2) : (f2, p)
                @inbounds A1 = Float64(Area_h[i, jj1, kk1])
                @inbounds A2 = Float64(Area_h[i, jj2, kk2])
                @inbounds local_cos = Float64(
                    nx_h[i, jj1, kk1] * nx_h[i, jj2, kk2] +
                    ny_h[i, jj1, kk1] * ny_h[i, jj2, kk2] +
                    nz_h[i, jj1, kk1] * nz_h[i, jj2, kk2]
                )
                local_r = A1 / (A2 + 1e-30)
                if local_cos < cos_threshold || local_r > stretch_threshold || local_r < (1.0 / stretch_threshold)
                    violated = true
                    break
                end
            end
            violated || continue
            if verbose
                tag = is_k ? (is_hi ? "ζ-hi row j=$p" : "ζ-lo row j=$p") : (is_hi ? "η-hi column k=$p" : "η-lo column k=$p")
                println("      > Block $bid $tag violated smoothness (cos=$(round(local_cos, digits=5)), ratio=$(round(local_r, digits=5))). Boosting phi...")
            end
            for d in 0:(n_protect - 1)
                idx = is_hi ? (n_normal + NG_val - d) : (NG_val + d)
                idx1, idx2 = is_k ? (p, idx) : (idx, p)
                _interface_boost_phi_2d!(Lin, ΔLin, phi, idx1, idx2, _CROSSTYPE_PHI[d + 1])
            end
        end
    end
end

@inline function _extrap_seam_normal(ax::Float64, ay::Float64, az::Float64,
                                     bx::Float64, by::Float64, bz::Float64)
    ex = 1.5 * bx - 0.5 * ax
    ey = 1.5 * by - 0.5 * ay
    ez = 1.5 * bz - 0.5 * az
    en = hypot(ex, ey, ez)
    if en > 1e-30
        return (ex / en, ey / en, ez / en)
    end
    bn = hypot(bx, by, bz)
    return bn > 1e-30 ? (bx / bn, by / bn, bz / bn) : (1.0, 0.0, 0.0)
end

@inline function _transverse_seam_kink_and_curv(
    nx_h, ny_h, nz_h,
    g2_i::Int, g2_j::Int, g2_k::Int,
    g1_i::Int, g1_j::Int, g1_k::Int,
    i1_i::Int, i1_j::Int, i1_k::Int,
    i2_i::Int, i2_j::Int, i2_k::Int,
)
    @inbounds begin
        ag2x, ag2y, ag2z = Float64(nx_h[g2_i, g2_j, g2_k]), Float64(ny_h[g2_i, g2_j, g2_k]), Float64(nz_h[g2_i, g2_j, g2_k])
        ag1x, ag1y, ag1z = Float64(nx_h[g1_i, g1_j, g1_k]), Float64(ny_h[g1_i, g1_j, g1_k]), Float64(nz_h[g1_i, g1_j, g1_k])
        ai1x, ai1y, ai1z = Float64(nx_h[i1_i, i1_j, i1_k]), Float64(ny_h[i1_i, i1_j, i1_k]), Float64(nz_h[i1_i, i1_j, i1_k])
        ai2x, ai2y, ai2z = Float64(nx_h[i2_i, i2_j, i2_k]), Float64(ny_h[i2_i, i2_j, i2_k]), Float64(nz_h[i2_i, i2_j, i2_k])
    end
    nLx, nLy, nLz = _extrap_seam_normal(ag2x, ag2y, ag2z, ag1x, ag1y, ag1z)
    nRx, nRy, nRz = _extrap_seam_normal(ai2x, ai2y, ai2z, ai1x, ai1y, ai1z)
    cos_kink = _normalized_face_angle_cos(nLx, nLy, nLz, nRx, nRy, nRz)
    curv_jump = hypot((ai2x - ai1x) - (ag1x - ag2x),
                      (ai2y - ai1y) - (ag1y - ag2y),
                      (ai2z - ai1z) - (ag1z - ag2z))
    return cos_kink, curv_jump
end

function _classify_seam_point_tier(
    Areai_h, nxi_h, nyi_h, nzi_h,
    Areaj_h, nxj_h, nyj_h, nzj_h,
    Areak_h, nxk_h, nyk_h, nzk_h,
    Vol_h, fid::Int, u::Int, v::Int,
    nxp::Int, nyp::Int, nzp::Int, NG_val::Int,
    cos_mild::Float64, cos_sev::Float64,
    stretch_mild::Float64, stretch_sev::Float64,
)::Int8
    # Cell-center indices straddling interface fid:
    # ghost2 (m1), ghost1 (0), interior1 (1), interior2 (2)
    axis = cld(fid, 2)
    is_hi = iseven(fid)
    n_normal = axis == 1 ? nxp : (axis == 2 ? nyp : nzp)
    n_face_seam = is_hi ? (n_normal + NG_val + 1) : (NG_val + 1)
    n_face_in   = is_hi ? (n_normal + NG_val)     : (NG_val + 2)
    n_face_in2  = is_hi ? max(1, n_normal + NG_val - 1) : min(n_normal + 2 * NG_val + 1, NG_val + 3)
    n_face_out  = is_hi ? min(n_normal + 2 * NG_val + 1, n_normal + NG_val + 2) : max(1, NG_val)
    n_face_out2 = is_hi ? min(n_normal + 2 * NG_val + 1, n_normal + NG_val + 3) : max(1, NG_val - 1)
    step_in = is_hi ? -1 : 1
    c_in1 = is_hi ? (n_normal + NG_val) : (NG_val + 1)
    c_in2 = clamp(c_in1 + step_in, 1, n_normal + 2 * NG_val)
    c_gh1 = c_in1 - step_in
    c_gh2 = clamp(c_gh1 - step_in, 1, n_normal + 2 * NG_val)

    @inline function cell_ijk(nc::Int)
        if axis == 1
            return (nc, u + NG_val, v + NG_val)
        elseif axis == 2
            return (u + NG_val, nc, v + NG_val)
        else
            return (u + NG_val, v + NG_val, nc)
        end
    end

    @inline function face_normal_sample(fc::Int)
        fi, fj, fk = cell_ijk(fc)
        if axis == 1
            @inbounds return Float64(Areai_h[fi, fj, fk]), Float64(nxi_h[fi, fj, fk]), Float64(nyi_h[fi, fj, fk]), Float64(nzi_h[fi, fj, fk])
        elseif axis == 2
            @inbounds return Float64(Areaj_h[fi, fj, fk]), Float64(nxj_h[fi, fj, fk]), Float64(nyj_h[fi, fj, fk]), Float64(nzj_h[fi, fj, fk])
        else
            @inbounds return Float64(Areak_h[fi, fj, fk]), Float64(nxk_h[fi, fj, fk]), Float64(nyk_h[fi, fj, fk]), Float64(nzk_h[fi, fj, fk])
        end
    end

    A_seam, nxs, nys, nzs = face_normal_sample(n_face_seam)
    A_in,   nxi, nyi, nzi = face_normal_sample(n_face_in)
    _,      nx2, ny2, nz2 = face_normal_sample(n_face_in2)
    A_out,  nxo, nyo, nzo = face_normal_sample(n_face_out)
    _,      nxo2, nyo2, nzo2 = face_normal_sample(n_face_out2)

    # Normal face kink via linear extrapolation to seam from each side (immune to smooth curvature)
    nLx_n, nLy_n, nLz_n = _extrap_seam_normal(nxo2, nyo2, nzo2, nxo, nyo, nzo)
    nRx_n, nRy_n, nRz_n = _extrap_seam_normal(nx2, ny2, nz2, nxi, nyi, nzi)
    # _extrap_seam_normal evaluates 1.5*b - 0.5*a (0.5 step past b); for face centers separated by 1 step
    # from the seam (b is 1 step away), use 2*b - a instead:
    nL2x, nL2y, nL2z = 2.0 * nxo - nxo2, 2.0 * nyo - nyo2, 2.0 * nzo - nzo2
    nR2x, nR2y, nR2z = 2.0 * nxi - nx2,  2.0 * nyi - ny2,  2.0 * nzi - nz2
    cos_kink = _normalized_face_angle_cos(nL2x, nL2y, nL2z, nR2x, nR2y, nR2z)
    cos_kink = min(cos_kink,
                   _normalized_face_angle_cos(nxs, nys, nzs, nL2x, nL2y, nL2z),
                   _normalized_face_angle_cos(nxs, nys, nzs, nR2x, nR2y, nR2z))
    curv_jump = hypot((nxi - nxs) - (nxs - nxo), (nyi - nys) - (nys - nyo), (nzi - nzs) - (nzs - nzo))

    r_area_in = A_seam / (A_in + 1e-30)
    r_area_out = A_seam / (A_out + 1e-30)
    r_area_seam = max(r_area_in, 1.0 / (r_area_in + 1e-30), r_area_out, 1.0 / (r_area_out + 1e-30))
    r_area_jump = abs((A_in - A_seam) - (A_seam - A_out)) / max(A_seam, 1e-30)

    # Transverse face normals across ghost2, ghost1, interior1, interior2
    g2_i, g2_j, g2_k = cell_ijk(c_gh2)
    g1_i, g1_j, g1_k = cell_ijk(c_gh1)
    i1_i, i1_j, i1_k = cell_ijk(c_in1)
    i2_i, i2_j, i2_k = cell_ijk(c_in2)
    if axis != 1
        ck, cj = _transverse_seam_kink_and_curv(nxi_h, nyi_h, nzi_h, g2_i, g2_j, g2_k, g1_i, g1_j, g1_k, i1_i, i1_j, i1_k, i2_i, i2_j, i2_k)
        cos_kink = min(cos_kink, ck)
        curv_jump = max(curv_jump, cj)
    end
    if axis != 2
        ck, cj = _transverse_seam_kink_and_curv(nxj_h, nyj_h, nzj_h, g2_i, g2_j, g2_k, g1_i, g1_j, g1_k, i1_i, i1_j, i1_k, i2_i, i2_j, i2_k)
        cos_kink = min(cos_kink, ck)
        curv_jump = max(curv_jump, cj)
    end
    if axis != 3
        ck, cj = _transverse_seam_kink_and_curv(nxk_h, nyk_h, nzk_h, g2_i, g2_j, g2_k, g1_i, g1_j, g1_k, i1_i, i1_j, i1_k, i2_i, i2_j, i2_k)
        cos_kink = min(cos_kink, ck)
        curv_jump = max(curv_jump, cj)
    end

    # Cell thickness ratio & cross-seam spacing-slope jump from synced Vol_h
    h_m1 = _seam_normal_cell_thickness(Vol_h, A_seam, g2_i, g2_j, g2_k)
    h_0  = _seam_normal_cell_thickness(Vol_h, A_seam, g1_i, g1_j, g1_k)
    h_1  = _seam_normal_cell_thickness(Vol_h, A_seam, i1_i, i1_j, i1_k)
    h_2  = _seam_normal_cell_thickness(Vol_h, A_seam, i2_i, i2_j, i2_k)

    r_seam = 1.0
    slope_jump = 0.0
    if h_m1 > 0.0 && h_0 > 0.0 && h_1 > 0.0 && h_2 > 0.0
        r_seam = max(h_0 / h_1, h_1 / h_0)
        slope_jump = abs((h_2 - h_1) - (h_0 - h_m1)) / max(min(h_0, h_1), 1e-30)
    end

    curv_mild_rad = deg2rad(_GEOM_MILD_ANGLE_THRESHOLD)
    if cos_kink < cos_sev || r_seam > stretch_sev || r_area_seam > stretch_sev
        return Int8(2)
    elseif cos_kink < cos_mild || curv_jump > curv_mild_rad ||
           r_seam > stretch_mild || slope_jump > (stretch_mild - 1.0) || r_area_jump > (stretch_mild - 1.0)
        return Int8(1)
    else
        return Int8(0)
    end
end

function classify_seam_interface_tiers(
    Areai_h, nxi_h, nyi_h, nzi_h,
    Areaj_h, nxj_h, nyj_h, nzj_h,
    Areak_h, nxk_h, nyk_h, nzk_h,
    Vol_h, face_bc, bid::Int, nxp::Int, nyp::Int, nzp::Int, NG_val::Int;
    owns_faces::NTuple{6,Bool}=(true, true, true, true, true, true),
    wlsq_mode::Bool=false,
)
    cos_mild = cos(deg2rad(_GEOM_MILD_ANGLE_THRESHOLD))
    cos_sev  = cos(deg2rad(wlsq_mode ? _GEOM_WLSQ_ANGLE_THRESHOLD : _GEOM_ANGLE_THRESHOLD))
    s_mild   = _GEOM_MILD_STRETCH_THRESHOLD
    s_sev    = wlsq_mode ? _GEOM_MAX_TIER1_STRETCH : _GEOM_STRETCH_THRESHOLD

    face_tiers = Dict{Int, Matrix{Int8}}()
    face_bcs = _interface_face_bc_all(face_bc, bid)
    uv_dims = ((nyp, nzp), (nyp, nzp), (nxp, nzp), (nxp, nzp), (nxp, nyp), (nxp, nyp))

    for fid in 1:6
        (owns_faces[fid] && face_bcs[fid] == Int32(0)) || continue
        u_len, v_len = uv_dims[fid]
        mat = zeros(Int8, u_len, v_len)
        for v in 1:v_len, u in 1:u_len
            @inbounds mat[u, v] = _classify_seam_point_tier(
                Areai_h, nxi_h, nyi_h, nzi_h,
                Areaj_h, nxj_h, nyj_h, nzj_h,
                Areak_h, nxk_h, nyk_h, nzk_h,
                Vol_h, fid, u, v, nxp, nyp, nzp, NG_val,
                cos_mild, cos_sev, s_mild, s_sev,
            )
        end
        face_tiers[fid] = mat
    end
    return face_tiers
end

function apply_cross_seam_interface_protection!(
    Lin_i, ΔLin_i, phi_i,
    Lin_j, ΔLin_j, phi_j,
    Lin_k, ΔLin_k, phi_k,
    face_tiers::Dict{Int, Matrix{Int8}},
    bid::Int, nxp::Int, nyp::Int, nzp::Int, NG_val::Int;
    verbose::Bool=false,
    baseline_phi::Real=0.0,
    intf_filter_i=nothing,
    intf_filter_j=nothing,
    intf_filter_k=nothing,
    wlsq_mode::Bool=false,
)
    tier1_central = (_CD4_C, _CD6_C)
    tier1_delta   = (_Δ_CD4, _Δ_CD6)
    tier2_central = (_CD2_C, _CD4_C, _CD6_C)
    tier2_delta   = (_Δ_CD2, _Δ_CD4, _Δ_CD6)
    base_p = Float64(baseline_phi)

    # Track active tier per entry so Tier 2 never downgrades back to Tier 1 on overlap
    tier_i = zeros(Int8, length(phi_i))
    tier_j = zeros(Int8, size(phi_j))
    tier_k = zeros(Int8, size(phi_k))

    @inline function apply_layer_2d!(Lin, ΔLin, phi, tmat, idx1::Int, idx2::Int, tier::Int8, d::Int)
        tier <= Int8(0) && return nothing
        @inbounds cur_t = tmat[idx1, idx2]
        tier < cur_t && return nothing
        @inbounds tmat[idx1, idx2] = tier
        if tier == Int8(1)
            phi_val = max(base_p, _GEOM_C1_PHI[d + 1])
            if d < 2
                _interface_write_stencil_2d!(Lin, ΔLin, phi, idx1, idx2, tier1_central[d + 1], tier1_delta[d + 1], phi_val)
            else
                _interface_boost_phi_2d!(Lin, ΔLin, phi, idx1, idx2, phi_val)
            end
        elseif wlsq_mode
            if d == 0
                phi_val = max(base_p, _GEOM_C1_PHI[1])
                _interface_write_stencil_2d!(Lin, ΔLin, phi, idx1, idx2, _CD4_C, _Δ_CD4, phi_val)
            elseif d == 1
                phi_val = max(base_p, _GEOM_C1_PHI[2])
                _interface_write_stencil_2d!(Lin, ΔLin, phi, idx1, idx2, _CD6_C, _Δ_CD6, phi_val)
            else
                phi_val = max(base_p, _GEOM_C1_PHI[d + 1])
                _interface_boost_phi_2d!(Lin, ΔLin, phi, idx1, idx2, phi_val)
            end
        else
            phi_val = max(base_p, _CROSSTYPE_PHI[d + 1])
            if d < 3
                _interface_write_stencil_2d!(Lin, ΔLin, phi, idx1, idx2, tier2_central[d + 1], tier2_delta[d + 1], phi_val)
            else
                _interface_boost_phi_2d!(Lin, ΔLin, phi, idx1, idx2, phi_val)
            end
        end
        return nothing
    end

    @inline function apply_layer_1d!(Lin, ΔLin, phi, tvec, idx::Int, tier::Int8, d::Int)
        tier <= Int8(0) && return nothing
        @inbounds cur_t = tvec[idx]
        tier < cur_t && return nothing
        @inbounds tvec[idx] = tier
        if tier == Int8(1)
            phi_val = max(base_p, _GEOM_C1_PHI[d + 1])
            if d < 2
                _interface_write_stencil_1d!(Lin, ΔLin, phi, idx, tier1_central[d + 1], tier1_delta[d + 1], phi_val)
            else
                _interface_boost_phi_1d!(Lin, ΔLin, phi, idx, phi_val)
            end
        elseif wlsq_mode
            if d == 0
                phi_val = max(base_p, _GEOM_C1_PHI[1])
                _interface_write_stencil_1d!(Lin, ΔLin, phi, idx, _CD4_C, _Δ_CD4, phi_val)
            elseif d == 1
                phi_val = max(base_p, _GEOM_C1_PHI[2])
                _interface_write_stencil_1d!(Lin, ΔLin, phi, idx, _CD6_C, _Δ_CD6, phi_val)
            else
                phi_val = max(base_p, _GEOM_C1_PHI[d + 1])
                _interface_boost_phi_1d!(Lin, ΔLin, phi, idx, phi_val)
            end
        else
            phi_val = max(base_p, _CROSSTYPE_PHI[d + 1])
            if d < 3
                _interface_write_stencil_1d!(Lin, ΔLin, phi, idx, tier2_central[d + 1], tier2_delta[d + 1], phi_val)
            else
                _interface_boost_phi_1d!(Lin, ΔLin, phi, idx, phi_val)
            end
        end
        return nothing
    end

    # Tier 1 first, Tier 2 second (plus cur_t guard) guarantees monotonic stencil replacement
    n_t1 = 0
    n_t2 = 0
    layer_lo = wlsq_mode ? 2 : 1
    for target_tier in (Int8(1), Int8(2))
        for fid in 1:6
            haskey(face_tiers, fid) || continue
            mat = face_tiers[fid]
            isempty(mat) && continue
            axis = cld(fid, 2)
            is_hi = iseven(fid)
            n_norm = axis == 1 ? nxp : (axis == 2 ? nyp : nzp)
            if axis == 1
                tmax = maximum(mat)
                tmax == target_tier || continue
                for d in 0:3
                    idx = is_hi ? (n_norm + NG_val - d) : (NG_val + d)
                    (1 <= idx <= length(phi_i)) && apply_layer_1d!(Lin_i, ΔLin_i, phi_i, tier_i, idx, target_tier, d)
                end
                if target_tier == Int8(2) && intf_filter_i !== nothing
                    FTf = eltype(intf_filter_i)
                    for layer in layer_lo:min(4, n_norm)
                        ci = is_hi ? (n_norm + NG_val + 1 - layer) : (NG_val + layer)
                        @inbounds intf_filter_i[ci] = max(intf_filter_i[ci], FTf(_CROSSTYPE_PHI[layer]))
                    end
                end
                target_tier == Int8(1) ? (n_t1 += 1) : (n_t2 += 1)
            elseif axis == 2
                for k_loc in 1:nzp
                    tcol = maximum(@view mat[:, k_loc])
                    tcol == target_tier || continue
                    k = k_loc + NG_val
                    for d in 0:3
                        idx = is_hi ? (n_norm + NG_val - d) : (NG_val + d)
                        (1 <= idx <= size(phi_j, 1)) && apply_layer_2d!(Lin_j, ΔLin_j, phi_j, tier_j, idx, k, target_tier, d)
                    end
                    if target_tier == Int8(2) && intf_filter_j !== nothing
                        FTf = eltype(intf_filter_j)
                        for layer in layer_lo:min(4, n_norm)
                            cj = is_hi ? (n_norm + NG_val + 1 - layer) : (NG_val + layer)
                            @inbounds intf_filter_j[cj, k] = max(intf_filter_j[cj, k], FTf(_CROSSTYPE_PHI[layer]))
                        end
                    end
                    target_tier == Int8(1) ? (n_t1 += 1) : (n_t2 += 1)
                end
            else
                for j_loc in 1:nyp
                    trow = maximum(@view mat[:, j_loc])
                    trow == target_tier || continue
                    j = j_loc + NG_val
                    for d in 0:3
                        idx = is_hi ? (n_norm + NG_val - d) : (NG_val + d)
                        (1 <= idx <= size(phi_k, 2)) && apply_layer_2d!(Lin_k, ΔLin_k, phi_k, tier_k, j, idx, target_tier, d)
                    end
                    if target_tier == Int8(2) && intf_filter_k !== nothing
                        FTf = eltype(intf_filter_k)
                        for layer in layer_lo:min(4, n_norm)
                            ck = is_hi ? (n_norm + NG_val + 1 - layer) : (NG_val + layer)
                            @inbounds intf_filter_k[j, ck] = max(intf_filter_k[j, ck], FTf(_CROSSTYPE_PHI[layer]))
                        end
                    end
                    target_tier == Int8(1) ? (n_t1 += 1) : (n_t2 += 1)
                end
            end
        end
    end

    if verbose && (n_t1 > 0 || n_t2 > 0)
        println("    Block $bid cross-seam protection: Tier-1(C1)=$n_t1 lines, Tier-2(severe)=$n_t2 lines")
    end
    return nothing
end

"""
    fv_nonuniform_1d_weights(h, face_after_slot, left_slot, right_slot) -> Union{Nothing, NTuple{7, Float64}}

Compute exact finite-volume cell-average-to-face interpolation weights in Float64
for cells `left_slot:right_slot` (within a 7-slot window `1:7`) evaluated at the
interface immediately after `face_after_slot`.

Returns `nothing` if any width is non-positive/non-finite or if the stencil is
ill-conditioned (`maximum(abs, w) > 10.0`).
"""
function fv_nonuniform_1d_weights(
    h::AbstractVector{<:Real},
    face_after_slot::Int,
    left_slot::Int,
    right_slot::Int,
)
    (1 <= left_slot <= face_after_slot < right_slot <= 7) || return nothing
    m = right_slot - left_slot + 1
    hn = Vector{Float64}(undef, m)
    s_h = 0.0
    @inbounds for r in 1:m
        hr = Float64(h[left_slot + r - 1])
        (isfinite(hr) && hr > 0.0) || return nothing
        hn[r] = hr
        s_h += hr
    end
    hm = s_h / m
    (isfinite(hm) && hm > 0.0) || return nothing
    @inbounds for r in 1:m
        hn[r] /= hm
    end

    f = face_after_slot - left_slot + 1
    x = Vector{Float64}(undef, m + 1)
    @inbounds x[1] = 0.0
    @inbounds for k in 1:m
        x[k + 1] = x[k] + hn[k]
    end
    @inbounds x_shift = x[f + 1]
    @inbounds for k in 0:m
        x[k + 1] -= x_shift
    end

    lp = Vector{Float64}(undef, m + 1)
    @inbounds for k in 0:m
        if k == f
            acc = 0.0
            for j in 0:m
                j == f && continue
                xj = x[j + 1]
                abs(xj) > 1e-30 || return nothing
                acc -= 1.0 / xj
            end
            lp[k + 1] = acc
        else
            num = 1.0
            den = 1.0
            xk = x[k + 1]
            for j in 0:m
                j == k && continue
                if j != f
                    num *= -x[j + 1]
                end
                diff = xk - x[j + 1]
                abs(diff) > 1e-30 || return nothing
                den *= diff
            end
            lp[k + 1] = num / den
        end
    end

    w = zeros(Float64, 7)
    w_sum = 0.0
    @inbounds for r in 1:m
        tail_sum = 0.0
        for k in r:m
            tail_sum += lp[k + 1]
        end
        wr = hn[r] * tail_sum
        isfinite(wr) || return nothing
        w[left_slot + r - 1] = wr
        w_sum += wr
    end

    if !isfinite(w_sum) || abs(w_sum - 1.0) > 1e-10 || maximum(abs, w) > 10.0
        return nothing
    end
    return NTuple{7, Float64}(w)
end

@inline function _tier1_cell_thickness(Vol_h, Area_h, axis::Int, ci::Int, cj::Int, ck::Int)
    @inbounds inv_v = Float64(Vol_h[ci, cj, ck])
    (isfinite(inv_v) && inv_v > 1e-30) || return 0.0
    if axis == 1
        (1 <= ci && ci + 1 <= size(Area_h, 1)) || return 0.0
        @inbounds a_avg = 0.5 * (Float64(Area_h[ci, cj, ck]) + Float64(Area_h[ci + 1, cj, ck]))
    elseif axis == 2
        (1 <= cj && cj + 1 <= size(Area_h, 2)) || return 0.0
        @inbounds a_avg = 0.5 * (Float64(Area_h[ci, cj, ck]) + Float64(Area_h[ci, cj + 1, ck]))
    else
        (1 <= ck && ck + 1 <= size(Area_h, 3)) || return 0.0
        @inbounds a_avg = 0.5 * (Float64(Area_h[ci, cj, ck]) + Float64(Area_h[ci, cj, ck + 1]))
    end
    (isfinite(a_avg) && a_avg > 1e-30) || return 0.0
    return 1.0 / (inv_v * a_avg)
end

@inline function _write_pair_weights_1d!(Lin, ΔLin, phi, Lin_R, ΔLin_R, idx::Int,
                                         cL::NTuple{7, Float64}, uL::NTuple{7, Float64},
                                         cR::NTuple{7, Float64}, uR::NTuple{7, Float64},
                                         phi_val::Float64)
    FTl = eltype(phi)
    p = FTl(phi_val)
    @inbounds for s in 1:7
        dL = uL[s] - cL[s]
        dR = uR[s] - cR[s]
        Lin[idx, s]    = FTl(cL[s] + phi_val * dL)
        ΔLin[idx, s]   = FTl(dL)
        Lin_R[idx, s]  = FTl(cR[s] + phi_val * dR)
        ΔLin_R[idx, s] = FTl(dR)
    end
    @inbounds phi[idx] = p
    return nothing
end

@inline function _write_pair_weights_2d!(Lin, ΔLin, phi, Lin_R, ΔLin_R, idx1::Int, idx2::Int,
                                         cL::NTuple{7, Float64}, uL::NTuple{7, Float64},
                                         cR::NTuple{7, Float64}, uR::NTuple{7, Float64},
                                         phi_val::Float64)
    FTl = eltype(phi)
    p = FTl(phi_val)
    @inbounds for s in 1:7
        dL = uL[s] - cL[s]
        dR = uR[s] - cR[s]
        Lin[idx1, idx2, s]    = FTl(cL[s] + phi_val * dL)
        ΔLin[idx1, idx2, s]   = FTl(dL)
        Lin_R[idx1, idx2, s]  = FTl(cR[s] + phi_val * dR)
        ΔLin_R[idx1, idx2, s] = FTl(dR)
    end
    @inbounds phi[idx1, idx2] = p
    return nothing
end

function _line_arc_length_weights(Vol_h, Area_h, axis::Int, idx::Int, n_cells_tot::Int,
                                  range_a::UnitRange{Int}, range_b::UnitRange{Int},
                                  d::Int, fixed_idx::Int)
    (idx - 3 >= 1 && idx + 4 <= n_cells_tot) || return nothing
    h_prof = Vector{Float64}(undef, 8)
    for slot in 1:8
        c_norm = idx - 4 + slot
        h_sum = 0.0
        h_min = Inf
        h_max = 0.0
        count = 0
        for b_idx in range_b, a_idx in range_a
            ci, cj, ck = axis == 1 ? (c_norm, a_idx, b_idx) :
                         axis == 2 ? (a_idx, c_norm, fixed_idx) :
                                     (a_idx, fixed_idx, c_norm)
            hc = _tier1_cell_thickness(Vol_h, Area_h, axis, ci, cj, ck)
            (isfinite(hc) && hc > 0.0) || return nothing
            h_sum += hc
            hc < h_min && (h_min = hc)
            hc > h_max && (h_max = hc)
            count += 1
        end
        count > 0 || return nothing
        h_mean = h_sum / count
        (h_max - h_min) <= 0.05 * h_mean || return nothing
        h_prof[slot] = h_mean
    end

    hL = @view h_prof[1:7]
    hR = (h_prof[8], h_prof[7], h_prof[6], h_prof[5], h_prof[4], h_prof[3], h_prof[2])
    left_c  = d == 0 ? 3 : 2
    right_c = d == 0 ? 6 : 7
    left_u  = d == 0 ? 3 : 2
    right_u = d == 0 ? 5 : 6

    cL = fv_nonuniform_1d_weights(hL, 4, left_c, right_c)
    uL = fv_nonuniform_1d_weights(hL, 4, left_u, right_u)
    cR = fv_nonuniform_1d_weights(collect(hR), 4, left_c, right_c)
    uR = fv_nonuniform_1d_weights(collect(hR), 4, left_u, right_u)
    (cL !== nothing && uL !== nothing && cR !== nothing && uR !== nothing) || return nothing
    return (cL, uL, cR, uR)
end

"""
    apply_arc_length_tier1_stencils!(...)

Upgrade Tier-1 (`tier == Int8(1)`) cross-seam layers `d in (0, 1)` to exact
physical-arc-length non-uniform 1D finite-volume weights stored asymmetrically
in `Lin_*` (left state) and `Lin_R_*` (right state). Falls back to uniform weights
automatically when transverse cell-width variation exceeds 5% or weights are
ill-conditioned.
"""
function apply_arc_length_tier1_stencils!(
    Lin_i, ΔLin_i, phi_i, Lin_R_i, ΔLin_R_i,
    Lin_j, ΔLin_j, phi_j, Lin_R_j, ΔLin_R_j,
    Lin_k, ΔLin_k, phi_k, Lin_R_k, ΔLin_R_k,
    face_tiers::Dict{Int, Matrix{Int8}},
    Areai_h, Areaj_h, Areak_h, Vol_h,
    bid::Int, nxp::Int, nyp::Int, nzp::Int, NG_val::Int;
    baseline_phi::Real=0.0,
)
    base_p = Float64(baseline_phi)
    n_tot = (size(Vol_h, 1), size(Vol_h, 2), size(Vol_h, 3))
    j_int = (NG_val + 1):(nyp + NG_val)
    k_int = (NG_val + 1):(nzp + NG_val)
    i_int = (NG_val + 1):(nxp + NG_val)

    n_upgraded = 0
    for fid in 1:6
        haskey(face_tiers, fid) || continue
        mat = face_tiers[fid]
        isempty(mat) && continue
        axis = cld(fid, 2)
        is_hi = iseven(fid)
        n_norm = axis == 1 ? nxp : (axis == 2 ? nyp : nzp)
        Area_h = axis == 1 ? Areai_h : (axis == 2 ? Areaj_h : Areak_h)

        if axis == 1
            maximum(mat) == Int8(1) || continue
            for d in 0:1
                idx = is_hi ? (n_norm + NG_val - d) : (NG_val + d)
                (1 <= idx <= length(phi_i)) || continue
                weights = _line_arc_length_weights(Vol_h, Area_h, 1, idx, n_tot[1], j_int, k_int, d, 0)
                weights === nothing && continue
                cL, uL, cR, uR = weights
                phi_val = max(base_p, _GEOM_C1_PHI[d + 1])
                _write_pair_weights_1d!(Lin_i, ΔLin_i, phi_i, Lin_R_i, ΔLin_R_i, idx, cL, uL, cR, uR, phi_val)
                n_upgraded += 1
            end
        elseif axis == 2
            for k_loc in 1:nzp
                maximum(@view mat[:, k_loc]) == Int8(1) || continue
                k = k_loc + NG_val
                for d in 0:1
                    idx = is_hi ? (n_norm + NG_val - d) : (NG_val + d)
                    (1 <= idx <= size(phi_j, 1)) || continue
                    weights = _line_arc_length_weights(Vol_h, Area_h, 2, idx, n_tot[2], i_int, 1:1, d, k)
                    weights === nothing && continue
                    cL, uL, cR, uR = weights
                    phi_val = max(base_p, _GEOM_C1_PHI[d + 1])
                    _write_pair_weights_2d!(Lin_j, ΔLin_j, phi_j, Lin_R_j, ΔLin_R_j, idx, k, cL, uL, cR, uR, phi_val)
                    n_upgraded += 1
                end
            end
        else
            for j_loc in 1:nyp
                maximum(@view mat[:, j_loc]) == Int8(1) || continue
                j = j_loc + NG_val
                for d in 0:1
                    idx = is_hi ? (n_norm + NG_val - d) : (NG_val + d)
                    (1 <= idx <= size(phi_k, 2)) || continue
                    weights = _line_arc_length_weights(Vol_h, Area_h, 3, idx, n_tot[3], i_int, 1:1, d, j)
                    weights === nothing && continue
                    cL, uL, cR, uR = weights
                    phi_val = max(base_p, _GEOM_C1_PHI[d + 1])
                    _write_pair_weights_2d!(Lin_k, ΔLin_k, phi_k, Lin_R_k, ΔLin_R_k, j, idx, cL, uL, cR, uR, phi_val)
                    n_upgraded += 1
                end
            end
        end
    end
    return n_upgraded
end
