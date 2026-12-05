# Flat-spacetime curvilinear 2D/3D RMHD transport (MUSCL2 & WENO5-Z, HLL & HLLD,
# velocity & four-velocity reconstruction, orthonormal face-frame Riemann solves,
# and curvilinear SG07 edge EMF construction with exact free-stream preservation).

@inline function _rmhd_curv_step(axis::Int)
    return axis == 1 ? CartesianIndex(1, 0, 0) :
           axis == 2 ? CartesianIndex(0, 1, 0) :
           CartesianIndex(0, 0, 1)
end

@inline function _rmhd_curv_flux_shift(axis::Int)
    h = STRUCTURED_FLUX_TANGENTIAL_HALO
    return axis == 1 ? CartesianIndex(0, h, h) :
           axis == 2 ? CartesianIndex(h, 0, h) :
           CartesianIndex(h, h, 0)
end

@inline function _rmhd_curv_cell_electric(q::SVector{8,T}) where {T}
    # Ideal Ohm's law E = -v x B.
    vx, vy, vz = q[2], q[3], q[4]
    bx, by, bz = q[6], q[7], q[8]
    return SVector{3,T}(vz * by - vy * bz, vx * bz - vz * bx, vy * bx - vx * by)
end

@inline function _rmhd_curv_face_weight(
    mass_flux::T,
    area::T,
    d_lo::T,
    d_hi::T,
) where {T<:AbstractFloat}
    half = T(0.5)
    denom = area * (d_lo + d_hi)
    (isfinite(denom) && denom > zero(T) && isfinite(mass_flux)) || return half
    # Dimensionless relativistic mass-transport velocity in c=1 units; antisymmetric under normal flip.
    s = T(128) * mass_flux / denom
    return half + clamp(s, -half, half)
end

@inline function _rmhd_curv_face_edge_sample(
    flux_arr,
    U_arr,
    prim_arr,
    metrics,
    face_loc::CartesianIndex{3},
    cell_lo::CartesianIndex{3},
    cell_hi::CartesianIndex{3},
    axis::Int,
    t_hat::SVector{3,T},
) where {T<:AbstractFloat}
    shift = _rmhd_curv_flux_shift(axis)
    fidx = face_loc + shift
    p_face = face_loc + CartesianIndex(NG, NG, NG)
    off = 4 * (axis - 1)
    @inbounds begin
        area = metrics[off + 1][p_face]
        nx = metrics[off + 2][p_face]
        ny = metrics[off + 3][p_face]
        nz = metrics[off + 4][p_face]
        fd = flux_arr[fidx, 1]
        fbx = flux_arr[fidx, 6]
        fby = flux_arr[fidx, 7]
        fbz = flux_arr[fidx, 8]
        d_lo = U_arr[cell_lo, 1]
        d_hi = U_arr[cell_hi, 1]
        q_lo = SVector{8,T}(
            prim_arr[cell_lo, 1], prim_arr[cell_lo, 2], prim_arr[cell_lo, 3], prim_arr[cell_lo, 4],
            prim_arr[cell_lo, 5], prim_arr[cell_lo, 6], prim_arr[cell_lo, 7], prim_arr[cell_lo, 8],
        )
        q_hi = SVector{8,T}(
            prim_arr[cell_hi, 1], prim_arr[cell_hi, 2], prim_arr[cell_hi, 3], prim_arr[cell_hi, 4],
            prim_arr[cell_hi, 5], prim_arr[cell_hi, 6], prim_arr[cell_hi, 7], prim_arr[cell_hi, 8],
        )
    end
    e_lo = _rmhd_curv_cell_electric(q_lo)
    e_hi = _rmhd_curv_cell_electric(q_hi)
    n_hat = SVector{3,T}(nx, ny, nz)
    e_norm = T(0.5) * (dot(e_lo, n_hat) + dot(e_hi, n_hat))
    emf_t = ct_project_face_flux_to_edge_emf(
        fbx, fby, fbz, nx, ny, nz, t_hat[1], t_hat[2], t_hat[3], area, e_norm,
    )
    w = _rmhd_curv_face_weight(fd, area, d_lo, d_hi)
    return emf_t, w
end

@inline function _rmhd_curv_sg07_4sector(
    ef1::T, ef2::T, ef3::T, ef4::T,
    w1::T, w2::T, w3::T, w4::T,
    ec1::T, ec2::T, ec3::T, ec4::T,
) where {T<:AbstractFloat}
    # 4-sector Gardiner-Stone (2005/2008) UCT-Contact edge EMF.
    # Sector layout around edge: c1=(--), c2=(+-), c3=(++), c4=(-+).
    # Faces: f1(c1->c2), f2(c2->c3), f3(c4->c3), f4(c1->c4).
    t1 = ef1 + w1 * (ef4 - ec1) + (one(T) - w1) * (ef2 - ec2)
    t2 = ef2 + w2 * (ef1 - ec2) + (one(T) - w2) * (ef3 - ec3)
    t3 = ef3 + w3 * (ef4 - ec4) + (one(T) - w3) * (ef2 - ec3)
    t4 = ef4 + w4 * (ef1 - ec1) + (one(T) - w4) * (ef3 - ec4)
    return T(0.25) * (t1 + t2 + t3 + t4)
end

@inline function _rmhd_curv_face_riemann_local(
    model::RelativisticHydro.GammaLawRMHD{T},
    qL::SVector{8,T},
    qR::SVector{8,T},
    normal::SVector{3,T},
    bn::T,
    ::Val{R},
    use_hll_fallback::Bool=false,
) where {T<:AbstractFloat,R}
    n_hat, t1_hat, t2_hat = rmhd_face_orthonormal_frame(normal)
    qL_loc = rmhd_rotate_to_face_frame(qL, bn, n_hat, t1_hat, t2_hat)
    qR_loc = rmhd_rotate_to_face_frame(qR, bn, n_hat, t1_hat, t2_hat)
    res = if R === :hlld && !use_hll_fallback
        RelativisticHydro._rmhd_hlld_axis_face_nothrow(model, qL_loc, qR_loc, Val(1))
    else
        RelativisticHydro._rmhd_hll_face_nothrow(model, qL_loc, qR_loc, SVector{3,T}(one(T), zero(T), zero(T)))
    end
    flux_lab = rmhd_rotate_flux_from_face_frame(res.flux, n_hat, t1_hat, t2_hat)
    return (; flux=flux_lab, lower_speed=res.lower_speed, upper_speed=res.upper_speed)
end

@inline function _rmhd_curv_read_prim(prim::Array{T,4}, idx::CartesianIndex{3}) where {T}
    @inbounds return SVector{8,T}(
        prim[idx, 1], prim[idx, 2], prim[idx, 3], prim[idx, 4],
        prim[idx, 5], prim[idx, 6], prim[idx, 7], prim[idx, 8],
    )
end

@inline function _rmhd_curv_is_low_beta(q::SVector{8,T}) where {T}
    b2 = q[6] * q[6] + q[7] * q[7] + q[8] * q[8]
    return T(2) * q[5] < T(0.05) * b2
end

@inline function _rmhd_curv_axis_slope(
    model::RelativisticHydro.GammaLawRMHD{T},
    prim::Array{T,4},
    idx::CartesianIndex{3},
    step::CartesianIndex{3},
    ::Val{M},
) where {T,M}
    qc = _rmhd_curv_read_prim(prim, idx)
    ql = _rmhd_curv_read_prim(prim, idx - step)
    qr = _rmhd_curv_read_prim(prim, idx + step)
    RelativisticHydro.primitive_is_admissible(model, qc) ||
        return RelativisticHydro._rmhd_nan_svector(SVector{8,T}), T(NaN)
    raw = RelativisticHydro._rmhd_raw_axis_slope_nothrow(qc, ql, qr, Val(M))
    return RelativisticHydro._admissible_muscl_slope_nothrow(model, qc, raw, Val(M))
end

function _rmhd_curv_compute_axis_fluxes!(
    flux_out::Array{T,4},
    speed_out::Array{T,3},
    state::RMHDStructuredStageState{T},
    model::RelativisticHydro.GammaLawRMHD{T},
    geom::RMHDCurvilinearGeometry{T},
    axis::Int,
    spatial_order::Int,
    ::Val{R},
    ::Val{M},
    min_theta_ref::Base.RefValue{T},
    limited_ref::Base.RefValue{Int},
) where {T<:AbstractFloat,R,M}
    g = geom.stage
    dims = g.dimensions
    fdims = _rmhd_stage_face_dimensions(dims, axis)
    shift = _rmhd_curv_flux_shift(axis)
    step = _rmhd_curv_step(axis)
    offset = CartesianIndex(NG, NG, NG)
    off_m = 4 * (axis - 1)
    m = g.metrics
    prim = state.primitive
    phi_arr = state.faces[axis]
    active_axis = dims[axis] >= 2
    half = T(0.5)
    min_th = min_theta_ref[]
    lim = limited_ref[]

    if !active_axis
        # Degenerate/extruded axis (e.g. z in 2D Nz==1): zero normal gradient, exact free-stream & induction flux.
        @inbounds for loc in CartesianIndices(fdims)
            p = loc + offset
            cell_p = CartesianIndex(
                axis == 1 ? NG + 1 : p[1],
                axis == 2 ? NG + 1 : p[2],
                axis == 3 ? NG + 1 : p[3],
            )
            q0 = _rmhd_curv_read_prim(prim, cell_p)
            area = m[off_m + 1][p]
            n_hat = SVector{3,T}(m[off_m + 2][p], m[off_m + 3][p], m[off_m + 4][p])
            bn = phi_arr[p] / area
            res = _rmhd_curv_face_riemann_local(model, q0, q0, n_hat, bn, Val(R), false)
            (all(isfinite, res.flux) && isfinite(res.lower_speed) && isfinite(res.upper_speed)) ||
                throw(DomainError(q0, "non-finite curvilinear RMHD face flux on axis $axis at $(Tuple(loc))"))
            fidx = loc + shift
            for c in 1:8
                flux_out[fidx, c] = area * res.flux[c]
            end
            flux_out[fidx, 9] = zero(T)
            speed_out[loc] = max(-res.lower_speed, res.upper_speed)
        end
        return nothing
    end

    if spatial_order == 2
        NG >= 2 || throw(ArgumentError("curvilinear MUSCL2 RMHD requires NG >= 2"))
        # Compute 1D axis slopes only along the interior transverse slab + 1 normal ghost layer.
        slope_lo = ntuple(d -> d == axis ? NG : NG + 1, 3)
        slope_hi = ntuple(d -> d == axis ? NG + dims[d] + 1 : NG + dims[d], 3)
        slope_dims = slope_hi .- slope_lo .+ 1
        slopes = Array{SVector{8,T},3}(undef, slope_dims)
        base_s = CartesianIndex(slope_lo .- 1)
        @inbounds for sloc in CartesianIndices(slope_dims)
            p = sloc + base_s
            s, th = _rmhd_curv_axis_slope(model, prim, p, step, Val(M))
            (isfinite(th) && all(isfinite, s)) ||
                throw(DomainError(Tuple(p), "invalid curvilinear RMHD MUSCL2 slope on axis $axis"))
            slopes[sloc] = s
            if NG < p[axis] <= NG + dims[axis]
                min_th = min(min_th, th)
                th < one(T) && (lim += 1)
            end
        end
        @inbounds for loc in CartesianIndices(fdims)
            p = loc + offset
            pL = p - step
            sL = slopes[pL - base_s]
            sR = slopes[p - base_s]
            qL = RelativisticHydro._rmhd_reconstruct_primitive_nothrow(_rmhd_curv_read_prim(prim, pL), half * sL, Val(M))
            qR = RelativisticHydro._rmhd_reconstruct_primitive_nothrow(_rmhd_curv_read_prim(prim, p), -half * sR, Val(M))
            area = m[off_m + 1][p]
            n_hat = SVector{3,T}(m[off_m + 2][p], m[off_m + 3][p], m[off_m + 4][p])
            bn = phi_arr[p] / area
            res = _rmhd_curv_face_riemann_local(model, qL, qR, n_hat, bn, Val(R), false)
            (all(isfinite, res.flux) && isfinite(res.lower_speed) && isfinite(res.upper_speed)) ||
                throw(DomainError((qL, qR), "non-finite curvilinear RMHD MUSCL2 flux on axis $axis at $(Tuple(loc))"))
            fidx = loc + shift
            for c in 1:8
                flux_out[fidx, c] = area * res.flux[c]
            end
            flux_out[fidx, 9] = zero(T)
            speed_out[loc] = max(-res.lower_speed, res.upper_speed)
        end
    elseif spatial_order == 5
        NG >= 3 || throw(ArgumentError("curvilinear WENO5-Z RMHD requires NG >= 3"))
        s2 = step + step
        s3 = s2 + step
        @inbounds for loc in CartesianIndices(fdims)
            p = loc + offset
            c1 = _rmhd_curv_read_prim(prim, p - s3)
            c2 = _rmhd_curv_read_prim(prim, p - s2)
            c3 = _rmhd_curv_read_prim(prim, p - step)
            c4 = _rmhd_curv_read_prim(prim, p)
            c5 = _rmhd_curv_read_prim(prim, p + step)
            c6 = _rmhd_curv_read_prim(prim, p + s2)
            qL_raw, qR_raw = RelativisticHydro._rmhd_weno5z_state_pair_nothrow(c1, c2, c3, c4, c5, c6, Val(M))
            qL, thL = RelativisticHydro._rmhd_weno5z_limit_state_nothrow(model, c3, qL_raw, Val(M))
            qR, thR = RelativisticHydro._rmhd_weno5z_limit_state_nothrow(model, c4, qR_raw, Val(M))
            (isfinite(thL) && isfinite(thR) && all(isfinite, qL) && all(isfinite, qR)) ||
                throw(DomainError((c3, c4), "invalid curvilinear RMHD WENO5-Z reconstruction on axis $axis at $(Tuple(loc))"))
            th = min(thL, thR)
            min_th = min(min_th, th)
            th < one(T) && (lim += 1)
            area = m[off_m + 1][p]
            n_hat = SVector{3,T}(m[off_m + 2][p], m[off_m + 3][p], m[off_m + 4][p])
            bn = phi_arr[p] / area
            low_beta_fb = R === :hlld && th < one(T) && (_rmhd_curv_is_low_beta(qL) || _rmhd_curv_is_low_beta(qR))
            res = _rmhd_curv_face_riemann_local(model, qL, qR, n_hat, bn, Val(R), low_beta_fb)
            (all(isfinite, res.flux) && isfinite(res.lower_speed) && isfinite(res.upper_speed)) ||
                throw(DomainError((qL, qR), "non-finite curvilinear RMHD WENO5-Z flux on axis $axis at $(Tuple(loc))"))
            fidx = loc + shift
            for c in 1:8
                flux_out[fidx, c] = area * res.flux[c]
            end
            flux_out[fidx, 9] = zero(T)
            speed_out[loc] = max(-res.lower_speed, res.upper_speed)
        end
    else
        throw(ArgumentError("curvilinear RMHD transport supports spatial_order 2 or 5, got $spatial_order"))
    end

    min_theta_ref[] = min_th
    limited_ref[] = lim
    return nothing
end

function _rmhd_curv_compute_local_edges!(
    transport::RMHDStageTransport{T},
    state::RMHDStructuredStageState{T},
    geom::RMHDCurvilinearGeometry{T},
    face_bcs::NTuple{6,Int32},
) where {T<:AbstractFloat}
    g = geom.stage
    dims = g.dimensions
    m = g.metrics
    U = state.U
    prim = state.primitive
    offset = CartesianIndex(NG, NG, NG)
    per = ntuple(d -> face_bcs[2 * d - 1] == RMHD_BC_PERIODIC && face_bcs[2 * d] == RMHD_BC_PERIODIC, 3)

    for a in 1:3
        j = mod1(a + 1, 3)
        k = mod1(a + 2, 3)
        sj = _rmhd_curv_step(j)
        sk = _rmhd_curv_step(k)
        edge_out = transport.edges[a]
        evx, evy, evz = geom.edge_vectors[a]
        elen = geom.edge_lengths[a]
        f_j = transport.fluxes[j]
        f_k = transport.fluxes[k]
        nj, nk = dims[j], dims[k]

        ebox = CartesianIndices(ntuple(d -> d == a ? (1:dims[d]) : (1:(dims[d] + 1)), 3))
        j_lo_ib = face_bcs[2 * j - 1] == RMHD_BC_INTERBLOCK
        j_hi_ib = face_bcs[2 * j] == RMHD_BC_INTERBLOCK
        k_lo_ib = face_bcs[2 * k - 1] == RMHD_BC_INTERBLOCK
        k_hi_ib = face_bcs[2 * k] == RMHD_BC_INTERBLOCK
        @inbounds for loc in ebox
            lj, lk = loc[j], loc[k]
            if (lj == 1 && j_lo_ib) || (lj == nj + 1 && j_hi_ib) ||
               (lk == 1 && k_lo_ib) || (lk == nk + 1 && k_hi_ib)
                # Filled by multi-block interface/junction CT edge sync (never reads diagonal ghosts).
                edge_out[loc] = zero(T)
                continue
            end
            dl = elen[loc]
            t_hat = SVector{3,T}(evx[loc] / dl, evy[loc] / dl, evz[loc] / dl)
            p = loc + offset

            # Surrounding 4 padded cell indices (wrapping on periodic axes).
            jm1_pad = lj == 1 ? (per[j] ? NG + nj : NG) : p[j] - 1
            jp0_pad = lj == nj + 1 ? (per[j] ? NG + 1 : NG + nj + 1) : p[j]
            km1_pad = lk == 1 ? (per[k] ? NG + nk : NG) : p[k] - 1
            kp0_pad = lk == nk + 1 ? (per[k] ? NG + 1 : NG + nk + 1) : p[k]

            c1 = CartesianIndex(ntuple(d -> d == j ? jm1_pad : d == k ? km1_pad : p[d], 3))
            c2 = CartesianIndex(ntuple(d -> d == j ? jp0_pad : d == k ? km1_pad : p[d], 3))
            c3 = CartesianIndex(ntuple(d -> d == j ? jp0_pad : d == k ? kp0_pad : p[d], 3))
            c4 = CartesianIndex(ntuple(d -> d == j ? jm1_pad : d == k ? kp0_pad : p[d], 3))

            ec1 = dot(_rmhd_curv_cell_electric(_rmhd_curv_read_prim(prim, c1)), t_hat)
            ec2 = dot(_rmhd_curv_cell_electric(_rmhd_curv_read_prim(prim, c2)), t_hat)
            ec3 = dot(_rmhd_curv_cell_electric(_rmhd_curv_read_prim(prim, c3)), t_hat)
            ec4 = dot(_rmhd_curv_cell_electric(_rmhd_curv_read_prim(prim, c4)), t_hat)

            # Face 1 (j-face at lj, k-cell lk-1): exists in flux[j] if lk > 1 or per[k].
            has_f1 = lk > 1 || per[k]
            f1_k = lk == 1 ? nk : lk - 1
            ef1, w1 = if has_f1
                floc = CartesianIndex(ntuple(d -> d == k ? f1_k : loc[d], 3))
                # If wrapped on periodic j at lj == nj + 1, use face 1 (same periodic seam).
                floc_use = (per[j] && lj == nj + 1) ? CartesianIndex(Base.setindex(Tuple(floc), 1, j)) : floc
                _rmhd_curv_face_edge_sample(f_j, U, prim, m, floc_use, c1, c2, j, t_hat)
            else
                (T(0.5) * (ec1 + ec2), T(0.5))
            end

            # Face 3 (j-face at lj, k-cell lk): exists in flux[j] if lk <= nk or per[k].
            has_f3 = lk <= nk || per[k]
            f3_k = lk == nk + 1 ? 1 : lk
            ef3, w3 = if has_f3
                floc = CartesianIndex(ntuple(d -> d == k ? f3_k : loc[d], 3))
                floc_use = (per[j] && lj == nj + 1) ? CartesianIndex(Base.setindex(Tuple(floc), 1, j)) : floc
                _rmhd_curv_face_edge_sample(f_j, U, prim, m, floc_use, c4, c3, j, t_hat)
            else
                (T(0.5) * (ec4 + ec3), T(0.5))
            end

            # Face 4 (k-face at j-cell lj-1, lk): exists in flux[k] if lj > 1 or per[j].
            has_f4 = lj > 1 || per[j]
            f4_j = lj == 1 ? nj : lj - 1
            ef4, w4 = if has_f4
                floc = CartesianIndex(ntuple(d -> d == j ? f4_j : loc[d], 3))
                floc_use = (per[k] && lk == nk + 1) ? CartesianIndex(Base.setindex(Tuple(floc), 1, k)) : floc
                _rmhd_curv_face_edge_sample(f_k, U, prim, m, floc_use, c1, c4, k, t_hat)
            else
                (T(0.5) * (ec1 + ec4), T(0.5))
            end

            # Face 2 (k-face at j-cell lj, lk): exists in flux[k] if lj <= nj or per[j].
            has_f2 = lj <= nj || per[j]
            f2_j = lj == nj + 1 ? 1 : lj
            ef2, w2 = if has_f2
                floc = CartesianIndex(ntuple(d -> d == j ? f2_j : loc[d], 3))
                floc_use = (per[k] && lk == nk + 1) ? CartesianIndex(Base.setindex(Tuple(floc), 1, k)) : floc
                _rmhd_curv_face_edge_sample(f_k, U, prim, m, floc_use, c2, c3, k, t_hat)
            else
                (T(0.5) * (ec2 + ec3), T(0.5))
            end

            e_t = _rmhd_curv_sg07_4sector(ef1, ef2, ef3, ef4, w1, w2, w3, w4, ec1, ec2, ec3, ec4)
            edge_out[loc] = e_t * dl
        end

        # Fill redundant endpoint slice along edge's own axis `a` so `_rmhd_validate_stage_transport` sees finite values.
        @inbounds for idx in CartesianIndices(edge_out)
            idx[a] <= dims[a] && continue
            src = CartesianIndex(Base.setindex(Tuple(idx), per[a] ? 1 : dims[a], a))
            edge_out[idx] = edge_out[src]
        end
    end
    return nothing
end

"""Zero tangential edge EMFs on physical conducting-wall faces (`RMHD_BC_CONDUCTING_WALL`)."""
function rmhd_curvilinear_zero_conducting_edges!(
    transport::RMHDStageTransport{T},
    dims::NTuple{3,Int},
    face_bcs::NTuple{6,Int32},
) where {T}
    for face in 1:6
        face_bcs[face] == RMHD_BC_CONDUCTING_WALL || continue
        normal_ax = (face + 1) ÷ 2
        wall_idx = isodd(face) ? 1 : dims[normal_ax] + 1
        for e_ax in 1:3
            e_ax == normal_ax && continue
            edge = transport.edges[e_ax]
            selectdim(edge, normal_ax, wall_idx) .= zero(T)
        end
    end
    return nothing
end

"""Compute exact finite-volume curvilinear CFL rate `max_c 0.5 * sum_{active a} (A_lo*s_lo + A_hi*s_hi) / V`."""
function _rmhd_curv_max_cfl_rate(
    speeds::NTuple{3,Array{T,3}},
    geom::RMHDCurvilinearGeometry{T},
) where {T<:AbstractFloat}
    g = geom.stage
    dims = g.dimensions
    m = g.metrics
    inv_v = g.inverse_volume
    a1_act = dims[1] >= 2 || (dims[2] == 1 && dims[3] == 1)
    a2_act = dims[2] >= 2
    a3_act = dims[3] >= 2
    max_rate = zero(T)
    @inbounds for k in 1:dims[3], j in 1:dims[2], i in 1:dims[1]
        gi, gj, gk = i + NG, j + NG, k + NG
        r = zero(T)
        if a1_act
            r += T(0.5) * (m[1][gi, gj, gk] * speeds[1][i, j, k] + m[1][gi + 1, gj, gk] * speeds[1][i + 1, j, k])
        end
        if a2_act
            r += T(0.5) * (m[5][gi, gj, gk] * speeds[2][i, j, k] + m[5][gi, gj + 1, gk] * speeds[2][i, j + 1, k])
        end
        if a3_act
            r += T(0.5) * (m[9][gi, gj, gk] * speeds[3][i, j, k] + m[9][gi, gj, gk + 1] * speeds[3][i, j, k + 1])
        end
        max_rate = max(max_rate, r * inv_v[gi, gj, gk])
    end
    return max_rate
end

"""Compute curvilinear light-speed (`c=1`) CFL rate `max_c 0.5 * sum_{active a} (A_lo + A_hi) / V`."""
function rmhd_curvilinear_c1_rate(geom::RMHDCurvilinearGeometry{T}) where {T<:AbstractFloat}
    g = geom.stage
    dims = g.dimensions
    m = g.metrics
    inv_v = g.inverse_volume
    a1_act = dims[1] >= 2 || (dims[2] == 1 && dims[3] == 1)
    a2_act = dims[2] >= 2
    a3_act = dims[3] >= 2
    max_rate = zero(T)
    @inbounds for k in 1:dims[3], j in 1:dims[2], i in 1:dims[1]
        gi, gj, gk = i + NG, j + NG, k + NG
        r = zero(T)
        if a1_act
            r += T(0.5) * (m[1][gi, gj, gk] + m[1][gi + 1, gj, gk])
        end
        if a2_act
            r += T(0.5) * (m[5][gi, gj, gk] + m[5][gi, gj + 1, gk])
        end
        if a3_act
            r += T(0.5) * (m[9][gi, gj, gk] + m[9][gi, gj, gk + 1])
        end
        max_rate = max(max_rate, r * inv_v[gi, gj, gk])
    end
    return max_rate
end

"""Compute accepted-state curvilinear wave-speed CFL rate across owned cells."""
function rmhd_curvilinear_wave_rate(
    state::RMHDStructuredStageState{T},
    model::RelativisticHydro.GammaLawRMHD{T},
    geom::RMHDCurvilinearGeometry{T},
) where {T<:AbstractFloat}
    g = geom.stage
    dims = g.dimensions
    m = g.metrics
    inv_v = g.inverse_volume
    active_axes = (dims[1] >= 2 || (dims[2] == 1 && dims[3] == 1), dims[2] >= 2, dims[3] >= 2)
    max_rate = zero(T)
    @inbounds for k in 1:dims[3], j in 1:dims[2], i in 1:dims[1]
        gi, gj, gk = i + NG, j + NG, k + NG
        p = CartesianIndex(gi, gj, gk)
        q = _rmhd_curv_read_prim(state.primitive, p)
        r = zero(T)
        for a in 1:3
            active_axes[a] || continue
            off = 4 * (a - 1)
            p_hi = p + _rmhd_curv_step(a)
            n_lo = SVector{3,T}(m[off + 2][p], m[off + 3][p], m[off + 4][p])
            n_hi = SVector{3,T}(m[off + 2][p_hi], m[off + 3][p_hi], m[off + 4][p_hi])
            l_lo, u_lo = RelativisticHydro.signal_speed_bounds(model, q, n_lo)
            l_hi, u_hi = RelativisticHydro.signal_speed_bounds(model, q, n_hi)
            r += T(0.5) * (m[off + 1][p] * max(-l_lo, u_lo) + m[off + 1][p_hi] * max(-l_hi, u_hi))
        end
        max_rate = max(max_rate, r * inv_v[p])
    end
    return max_rate
end

"""
    rmhd_curvilinear_transport!(transport, state, model, geom; ...) -> max_cfl_rate

Populate integrated face fluxes and local SG07 line-integrated edge EMFs for one
curvilinear block. Supports `spatial_order in (2, 5)`, `riemann in (:hll, :hlld)`,
and `velocity_reconstruction in (:velocity, :four_velocity)`.
"""
function rmhd_curvilinear_transport!(
    transport::RMHDStageTransport{T},
    state::RMHDStructuredStageState{T},
    model::RelativisticHydro.GammaLawRMHD{T},
    geom::RMHDCurvilinearGeometry{T};
    face_bcs::NTuple{6,Int32}=ntuple(_ -> RMHD_BC_PERIODIC, 6),
    spatial_order::Int=2,
    riemann::Symbol=:hll,
    velocity_reconstruction::Symbol=:velocity,
    stats=nothing,
    compute_edges::Bool=true,
    zero_conducting_walls::Bool=true,
) where {T<:AbstractFloat}
    spatial_order in (2, 5) || throw(ArgumentError("curvilinear RMHD transport supports spatial_order 2 or 5"))
    riemann in (:hll, :hlld) || throw(ArgumentError("unsupported RMHD Riemann solver :$riemann"))
    velocity_reconstruction in (:velocity, :four_velocity) ||
        throw(ArgumentError("unsupported velocity_reconstruction :$velocity_reconstruction"))
    foreach(b -> fill!(b, zero(T)), transport.fluxes)
    dims = geom.stage.dimensions
    speeds = ntuple(a -> zeros(T, _rmhd_stage_face_dimensions(dims, a)), 3)
    min_th_ref = Ref(one(T))
    lim_ref = Ref(0)
    r_val = riemann === :hlld ? Val(:hlld) : Val(:hll)
    m_val = velocity_reconstruction === :four_velocity ? Val(:four_velocity) : Val(:velocity)
    for a in 1:3
        _rmhd_curv_compute_axis_fluxes!(
            transport.fluxes[a], speeds[a], state, model, geom, a, spatial_order,
            r_val, m_val, min_th_ref, lim_ref,
        )
    end
    if compute_edges
        _rmhd_curv_compute_local_edges!(transport, state, geom, face_bcs)
        zero_conducting_walls && rmhd_curvilinear_zero_conducting_edges!(transport, dims, face_bcs)
    end
    if stats !== nothing
        hasproperty(stats, :minimum) && (stats.minimum[] = min(stats.minimum[], min_th_ref[]))
        hasproperty(stats, :limited) && (stats.limited[] += lim_ref[])
    end
    return _rmhd_curv_max_cfl_rate(speeds, geom)
end
