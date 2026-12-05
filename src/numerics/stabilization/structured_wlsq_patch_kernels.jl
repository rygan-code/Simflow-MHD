# Sparse GPU kernels and orchestration for the physical-space 2nd-order WLSQ
# patch around topological singularities (edges & vertices of arbitrary valence)
# and severe non-singular C0 seams.

const _WLSQ_BLOCK_THREADS = (@isdefined(USE_CPU) && USE_CPU) ? 64 : 256

@inline function _wlsq_bj_venkat(allowed::FT, inc::FT, eps2::FT, eps_s::FT)::FT
    abs(inc) <= FT(1e-30) && return one(FT)
    if inc > zero(FT)
        if allowed <= zero(FT)
            s = max(inc, eps_s)
            s == zero(FT) && return zero(FT)
            inv_s = one(FT) / s
            d = inc * inv_s
            e2 = (eps2 * inv_s) * inv_s
            return clamp(e2 / (d * d + e2), zero(FT), one(FT))
        end
        inc <= allowed && return one(FT)
        s = max(inc, eps_s)
        inv_s = one(FT) / s
        a = allowed * inv_s
        d = inc * inv_s
        e2 = (eps2 * inv_s) * inv_s
        den = d * d + a * d + e2
        den > zero(FT) || return one(FT)
        return clamp((a * a + a * d + e2) / den, zero(FT), one(FT))
    else
        ainc = -inc
        if allowed >= zero(FT)
            s = max(ainc, eps_s)
            s == zero(FT) && return zero(FT)
            inv_s = one(FT) / s
            d = ainc * inv_s
            e2 = (eps2 * inv_s) * inv_s
            return clamp(e2 / (d * d + e2), zero(FT), one(FT))
        end
        aall = -allowed
        ainc <= aall && return one(FT)
        s = max(ainc, eps_s)
        inv_s = one(FT) / s
        a = aall * inv_s
        d = ainc * inv_s
        e2 = (eps2 * inv_s) * inv_s
        den = d * d + a * d + e2
        den > zero(FT) || return one(FT)
        return clamp((a * a + a * d + e2) / den, zero(FT), one(FT))
    end
end

@inline function _wlsq_bj_venkat(allowed::FT, inc::FT, eps2::FT)::FT
    return _wlsq_bj_venkat(allowed, inc, eps2, sqrt(max(zero(FT), eps2)))
end

@inline function _wlsq_corrected_face_gradient(
    gxL::FT, gyL::FT, gzL::FT,
    gxR::FT, gyR::FT, gzR::FT,
    valL::FT, valR::FT,
    dx::FT, dy::FT, dz::FT,
)
    gx_avg = FT(0.5) * (gxL + gxR)
    gy_avg = FT(0.5) * (gyL + gyR)
    gz_avg = FT(0.5) * (gzL + gzR)
    d2 = dx * dx + dy * dy + dz * dz
    if !(isfinite(d2) && d2 > FT(1e-30))
        return gx_avg, gy_avg, gz_avg
    end
    proj = gx_avg * dx + gy_avg * dy + gz_avg * dz
    corr = ((valR - valL) - proj) / d2
    return gx_avg + corr * dx, gy_avg + corr * dy, gz_avg + corr * dz
end

"""Compute unlimited physical WLSQ gradient and Barth-Jespersen/Venkatakrishnan limiter on active cells."""
function wlsq_patch_grad_lim_kernel!(
    grad, lim_buf, Q,
    cell_i, cell_j, cell_k,
    cell_wx, cell_wy, cell_wz,
    cell_fx, cell_fy, cell_fz,
    cell_eps2_geom,
    n_cells::Int32, n_vars::Int32,
)
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    idx > n_cells && return

    @inbounds begin
        i = cell_i[idx]
        j = cell_j[idx]
        k = cell_k[idx]
        eps2_g = cell_eps2_geom[idx]

        rho_c = max(Q[i, j, k, Int32(1)], FT(1e-30))
        u_c = Q[i, j, k, Int32(2)]
        v_c = Q[i, j, k, Int32(3)]
        w_c = Q[i, j, k, Int32(4)]
        p_c = max(Q[i, j, k, Int32(5)], zero(FT))
    end
    c2_c = @static if equation_type == :MHD && isothermal_mhd
        FT(Rg) * FT(isothermal_temperature)
    else
        FT(γ) * p_c / rho_c
    end
    vel_scale2 = max(u_c * u_c + v_c * v_c + w_c * w_c + c2_c, FT(1e-24))
    @static if equation_type == :MHD
        @inbounds begin
            bx_c = Q[i, j, k, Int32(7)]
            by_c = Q[i, j, k, Int32(8)]
            bz_c = Q[i, j, k, Int32(9)]
        end
        mag_scale2 = max(bx_c * bx_c + by_c * by_c + bz_c * bz_c + (one(FT) / INV_MU0_SI) * p_c, FT(1e-24))
    end

    for v in Int32(1):n_vars
        @inbounds begin
            qc = Q[i, j, k, v]
            d1 = Q[i - Int32(1), j, k, v] - qc
            d2 = Q[i + Int32(1), j, k, v] - qc
            d3 = Q[i, j - Int32(1), k, v] - qc
            d4 = Q[i, j + Int32(1), k, v] - qc
            d5 = Q[i, j, k - Int32(1), v] - qc
            d6 = Q[i, j, k + Int32(1), v] - qc

            gx = cell_wx[idx, 1] * d1 + cell_wx[idx, 2] * d2 + cell_wx[idx, 3] * d3 +
                 cell_wx[idx, 4] * d4 + cell_wx[idx, 5] * d5 + cell_wx[idx, 6] * d6
            gy = cell_wy[idx, 1] * d1 + cell_wy[idx, 2] * d2 + cell_wy[idx, 3] * d3 +
                 cell_wy[idx, 4] * d4 + cell_wy[idx, 5] * d5 + cell_wy[idx, 6] * d6
            gz = cell_wz[idx, 1] * d1 + cell_wz[idx, 2] * d2 + cell_wz[idx, 3] * d3 +
                 cell_wz[idx, 4] * d4 + cell_wz[idx, 5] * d5 + cell_wz[idx, 6] * d6
        end

        if !(isfinite(qc) && isfinite(gx) && isfinite(gy) && isfinite(gz))
            @inbounds begin
                grad[1, v, idx] = zero(FT)
                grad[2, v, idx] = zero(FT)
                grad[3, v, idx] = zero(FT)
                lim_buf[v, idx] = zero(FT)
            end
            continue
        end

        dmax = max(zero(FT), d1, d2, d3, d4, d5, d6)
        dmin = min(zero(FT), d1, d2, d3, d4, d5, d6)
        scale_q2 = if v == Int32(2) || v == Int32(3) || v == Int32(4)
            vel_scale2
        else
            @static if equation_type == :MHD
                (v == Int32(7) || v == Int32(8) || v == Int32(9)) ? mag_scale2 : max(qc * qc, FT(1e-24))
            else
                max(qc * qc, FT(1e-24))
            end
        end
        eps2 = eps2_g * scale_q2
        eps_s = sqrt(max(zero(FT), eps2))

        phi = one(FT)
        @inbounds for f in Int32(1):Int32(6)
            inc = gx * cell_fx[idx, f] + gy * cell_fy[idx, f] + gz * cell_fz[idx, f]
            phi = min(phi, _wlsq_bj_venkat(inc > zero(FT) ? dmax : dmin, inc, eps2, eps_s))
        end

        if !isfinite(phi)
            phi = zero(FT)
        end
        @inbounds begin
            grad[1, v, idx] = gx
            grad[2, v, idx] = gy
            grad[3, v, idx] = gz
            lim_buf[v, idx] = phi
        end
    end
    return
end

function wlsq_local_copy_kernel!(
    dst_grad, dst_lim, dst_slots,
    src_grad, src_lim, src_slots,
    n_items::Int32, n_vars::Int32,
)
    m = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    m > n_items && return
    @inbounds ds = dst_slots[m]
    @inbounds ss = src_slots[m]
    @inbounds for v in Int32(1):n_vars
        dst_grad[1, v, ds] = src_grad[1, v, ss]
        dst_grad[2, v, ds] = src_grad[2, v, ss]
        dst_grad[3, v, ds] = src_grad[3, v, ss]
        dst_lim[v, ds] = src_lim[v, ss]
    end
    return
end

function wlsq_pack_mpi_kernel!(
    buf_d, grad, lim_buf, slots, msg_indices,
    n_items::Int32, n_vars::Int32,
)
    m = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    m > n_items && return
    @inbounds s = slots[m]
    @inbounds base = msg_indices[m] * Int32(4) * n_vars
    @inbounds for v in Int32(1):n_vars
        off = base + (v - Int32(1)) * Int32(4)
        buf_d[off + Int32(1)] = grad[1, v, s]
        buf_d[off + Int32(2)] = grad[2, v, s]
        buf_d[off + Int32(3)] = grad[3, v, s]
        buf_d[off + Int32(4)] = lim_buf[v, s]
    end
    return
end

function wlsq_unpack_mpi_kernel!(
    grad, lim_buf, buf_d, slots, msg_indices,
    n_items::Int32, n_vars::Int32,
)
    m = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    m > n_items && return
    @inbounds s = slots[m]
    @inbounds base = msg_indices[m] * Int32(4) * n_vars
    @inbounds for v in Int32(1):n_vars
        off = base + (v - Int32(1)) * Int32(4)
        grad[1, v, s] = buf_d[off + Int32(1)]
        grad[2, v, s] = buf_d[off + Int32(2)]
        grad[3, v, s] = buf_d[off + Int32(3)]
        lim_buf[v, s] = buf_d[off + Int32(4)]
    end
    return
end

@inline function _wlsq_eval_inviscid_states(
    Q, grad, lim_buf,
    iL, jL, kL, iR, jR, kR,
    slotL, slotR,
    rLx, rLy, rLz, rRx, rRy, rRz,
    nx, ny, nz, face_bn, bg_face,
    lim_scale::FT,
)
    @inbounds begin
        q1L = Q[iL, jL, kL, 1] + lim_scale * lim_buf[1, slotL] * (grad[1, 1, slotL] * rLx + grad[2, 1, slotL] * rLy + grad[3, 1, slotL] * rLz)
        q2L = Q[iL, jL, kL, 2] + lim_scale * lim_buf[2, slotL] * (grad[1, 2, slotL] * rLx + grad[2, 2, slotL] * rLy + grad[3, 2, slotL] * rLz)
        q3L = Q[iL, jL, kL, 3] + lim_scale * lim_buf[3, slotL] * (grad[1, 3, slotL] * rLx + grad[2, 3, slotL] * rLy + grad[3, 3, slotL] * rLz)
        q4L = Q[iL, jL, kL, 4] + lim_scale * lim_buf[4, slotL] * (grad[1, 4, slotL] * rLx + grad[2, 4, slotL] * rLy + grad[3, 4, slotL] * rLz)
        q5L = Q[iL, jL, kL, 5] + lim_scale * lim_buf[5, slotL] * (grad[1, 5, slotL] * rLx + grad[2, 5, slotL] * rLy + grad[3, 5, slotL] * rLz)

        q1R = Q[iR, jR, kR, 1] + lim_scale * lim_buf[1, slotR] * (grad[1, 1, slotR] * rRx + grad[2, 1, slotR] * rRy + grad[3, 1, slotR] * rRz)
        q2R = Q[iR, jR, kR, 2] + lim_scale * lim_buf[2, slotR] * (grad[1, 2, slotR] * rRx + grad[2, 2, slotR] * rRy + grad[3, 2, slotR] * rRz)
        q3R = Q[iR, jR, kR, 3] + lim_scale * lim_buf[3, slotR] * (grad[1, 3, slotR] * rRx + grad[2, 3, slotR] * rRy + grad[3, 3, slotR] * rRz)
        q4R = Q[iR, jR, kR, 4] + lim_scale * lim_buf[4, slotR] * (grad[1, 4, slotR] * rRx + grad[2, 4, slotR] * rRy + grad[3, 4, slotR] * rRz)
        q5R = Q[iR, jR, kR, 5] + lim_scale * lim_buf[5, slotR] * (grad[1, 5, slotR] * rRx + grad[2, 5, slotR] * rRy + grad[3, 5, slotR] * rRz)
    end

    @inbounds if !(isfinite(q1L) && isfinite(q5L) && isfinite(q2L) && isfinite(q3L) && isfinite(q4L) &&
                   q1L > FT(1e-12) && q5L > FT(1e-12))
        q1L = Q[iL, jL, kL, 1]; q2L = Q[iL, jL, kL, 2]; q3L = Q[iL, jL, kL, 3]; q4L = Q[iL, jL, kL, 4]; q5L = Q[iL, jL, kL, 5]
        sL = zero(FT)
    else
        sL = lim_scale
    end
    @inbounds if !(isfinite(q1R) && isfinite(q5R) && isfinite(q2R) && isfinite(q3R) && isfinite(q4R) &&
                   q1R > FT(1e-12) && q5R > FT(1e-12))
        q1R = Q[iR, jR, kR, 1]; q2R = Q[iR, jR, kR, 2]; q3R = Q[iR, jR, kR, 3]; q4R = Q[iR, jR, kR, 4]; q5R = Q[iR, jR, kR, 5]
        sR = zero(FT)
    else
        sR = lim_scale
    end

    @static if equation_type == :MHD
        @inbounds begin
            b1L = Q[iL, jL, kL, 7] + sL * lim_buf[7, slotL] * (grad[1, 7, slotL] * rLx + grad[2, 7, slotL] * rLy + grad[3, 7, slotL] * rLz)
            b2L = Q[iL, jL, kL, 8] + sL * lim_buf[8, slotL] * (grad[1, 8, slotL] * rLx + grad[2, 8, slotL] * rLy + grad[3, 8, slotL] * rLz)
            b3L = Q[iL, jL, kL, 9] + sL * lim_buf[9, slotL] * (grad[1, 9, slotL] * rLx + grad[2, 9, slotL] * rLy + grad[3, 9, slotL] * rLz)
            psiL = ct_mode ? zero(FT) : (Q[iL, jL, kL, 10] + sL * lim_buf[10, slotL] * (grad[1, 10, slotL] * rLx + grad[2, 10, slotL] * rLy + grad[3, 10, slotL] * rLz))

            b1R = Q[iR, jR, kR, 7] + sR * lim_buf[7, slotR] * (grad[1, 7, slotR] * rRx + grad[2, 7, slotR] * rRy + grad[3, 7, slotR] * rRz)
            b2R = Q[iR, jR, kR, 8] + sR * lim_buf[8, slotR] * (grad[1, 8, slotR] * rRx + grad[2, 8, slotR] * rRy + grad[3, 8, slotR] * rRz)
            b3R = Q[iR, jR, kR, 9] + sR * lim_buf[9, slotR] * (grad[1, 9, slotR] * rRx + grad[2, 9, slotR] * rRy + grad[3, 9, slotR] * rRz)
            psiR = ct_mode ? zero(FT) : (Q[iR, jR, kR, 10] + sR * lim_buf[10, slotR] * (grad[1, 10, slotR] * rRx + grad[2, 10, slotR] * rRy + grad[3, 10, slotR] * rRz))
        end
        @static if isothermal_mhd
            q5L = q1L * Rg * isothermal_temperature
            q5R = q1R * Rg * isothermal_temperature
        end
        pL = SVector{10, FT}(q1L, q2L, q3L, q4L, q5L, zero(FT), b1L, b2L, b3L, psiL)
        pR = SVector{10, FT}(q1R, q2R, q3R, q4R, q5R, zero(FT), b1R, b2R, b3R, psiR)
        inv_gm1 = one(FT) / (FT(γ) - one(FT))
        keL = FT(0.5) * q1L * (q2L * q2L + q3L * q3L + q4L * q4L)
        meL = FT(0.5) * INV_MU0_SI * (b1L * b1L + b2L * b2L + b3L * b3L)
        EL = isothermal_mhd ? (keL + meL + q5L) : (q5L * inv_gm1 + keL + meL)
        UL = SVector{9, FT}(q1L, q1L * q2L, q1L * q3L, q1L * q4L, EL, b1L, b2L, b3L, psiL)
        keR = FT(0.5) * q1R * (q2R * q2R + q3R * q3R + q4R * q4R)
        meR = FT(0.5) * INV_MU0_SI * (b1R * b1R + b2R * b2R + b3R * b3R)
        ER = isothermal_mhd ? (keR + meR + q5R) : (q5R * inv_gm1 + keR + meR)
        UR = SVector{9, FT}(q1R, q1R * q2R, q1R * q3R, q1R * q4R, ER, b1R, b2R, b3R, psiR)
        @static if (!@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE) && ct_mode
            UL = ct_impose_face_bn_preserve_p(UL, nx, ny, nz, face_bn)
            UR = ct_impose_face_bn_preserve_p(UR, nx, ny, nz, face_bn)
        end
        return UL, UR, (isothermal_mhd ? nothing : (q5L, q5R))
    else
        pL = SVector{5, FT}(q1L, q2L, q3L, q4L, q5L)
        pR = SVector{5, FT}(q1R, q2R, q3R, q4R, q5R)
        return euler_primitive_to_conservative(pL, FT(γ)),
               euler_primitive_to_conservative(pR, FT(γ)),
               nothing
    end
end

@inline function _wlsq_eval_flux_tuple(
    UL, UR, nx, ny, nz, ch_glm::FT, bg_face, p_pair,
)
    @static if (!@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE) && equation_type == :MHD &&
               (CT_EM_FLUX_CAPTURE || CT_PRODUCER_FLUX_CAPTURE)
        _audit_obj = Blend_Flux(UL, UR, nx, ny, nz, one(FT), zero(FT), one(FT), Val(splitMethodID), ch_glm, bg_face, Val(true), p_pair)
        if ct_mode && bg_face !== nothing
            _audit_obj = apply_background_split_flux_correction!(
                _audit_obj, bg_face, nx, ny, nz, _ct_face_velocity(UL, UR),
            )
        end
        return _audit_obj.total, _audit_obj.em.energy_central, _audit_obj.em.energy_diss, _audit_obj
    else
        flux_vec = Blend_Flux(UL, UR, nx, ny, nz, one(FT), zero(FT), one(FT), Val(splitMethodID), ch_glm, bg_face, Val(false), p_pair)
        @static if (!@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE) && equation_type == :MHD && ct_mode
            if bg_face !== nothing
                flux_vec = apply_background_split_flux_correction!(
                    flux_vec, bg_face, nx, ny, nz, _ct_face_velocity(UL, UR),
                )
            end
        end
        return flux_vec, zero(FT), zero(FT), nothing
    end
end

"""Overwrite inviscid face fluxes on active WLSQ patch faces using Riemann solver on reconstructed states."""
function wlsq_patch_inviscid_flux_kernel!(
    Fx, Fy, Fz,
    rho_sum_x, rho_sum_y, rho_sum_z,
    Q, grad, lim_buf,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    Bx_face, By_face, Bz_face,
    B0x_face, B0y_face, B0z_face,
    B0_cell, Vol, dt_stage::FT, ch_glm::FT,
    cache_i, cache_j, cache_k,
    em_capture_x, em_capture_y, em_capture_z,
    producer_flux_capture_x, producer_flux_capture_y, producer_flux_capture_z,
    face_axis, face_i, face_j, face_k,
    face_L_slot, face_R_slot,
    face_rLx, face_rLy, face_rLz,
    face_rRx, face_rRy, face_rRz,
    n_faces::Int32,
)
    f = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    f > n_faces && return

    @inbounds begin
        axis = face_axis[f]
        i = face_i[f]; j = face_j[f]; k = face_k[f]
        slotL = face_L_slot[f]; slotR = face_R_slot[f]
        rLx = face_rLx[f]; rLy = face_rLy[f]; rLz = face_rLz[f]
        rRx = face_rRx[f]; rRy = face_rRy[f]; rRz = face_rRz[f]
    end

    iR = axis == Int8(1) ? i + Int32(1) : i
    jR = axis == Int8(2) ? j + Int32(1) : j
    kR = axis == Int8(3) ? k + Int32(1) : k

    @inbounds begin
        if axis == Int8(1)
            Area = Areai[iR, j, k]; nx = nxi[iR, j, k]; ny = nyi[iR, j, k]; nz = nzi[iR, j, k]
        elseif axis == Int8(2)
            Area = Areaj[i, jR, k]; nx = nxj[i, jR, k]; ny = nyj[i, jR, k]; nz = nzj[i, jR, k]
        else
            Area = Areak[i, j, kR]; nx = nxk[i, j, kR]; ny = nyk[i, j, kR]; nz = nzk[i, j, kR]
        end
    end

    face_bn = zero(FT)
    @static if (!@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE) && equation_type == :MHD && ct_mode
        @inbounds begin
            bf = axis == Int8(1) ? Bx_face[iR, j, k] :
                 axis == Int8(2) ? By_face[i, jR, k] :
                                   Bz_face[i, j, kR]
            b0f = zero(FT)
            if axis == Int8(1) && B0x_face !== nothing
                b0f = B0x_face[iR, j, k]
            elseif axis == Int8(2) && B0y_face !== nothing
                b0f = B0y_face[i, jR, k]
            elseif axis == Int8(3) && B0z_face !== nothing
                b0f = B0z_face[i, j, kR]
            end
            face_bn = (bf + b0f) / Area
        end
    end
    bg_face = @static if (!@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE) && equation_type == :MHD && ct_mode
        B0_cell !== nothing ? SVector{3, FT}(
            @inbounds(FT(0.5) * (B0_cell[i, j, k, 1] + B0_cell[iR, jR, kR, 1])),
            @inbounds(FT(0.5) * (B0_cell[i, j, k, 2] + B0_cell[iR, jR, kR, 2])),
            @inbounds(FT(0.5) * (B0_cell[i, j, k, 3] + B0_cell[iR, jR, kR, 3])),
        ) : nothing
    else
        nothing
    end

    UL, UR, p_pair = _wlsq_eval_inviscid_states(
        Q, grad, lim_buf, i, j, k, iR, jR, kR, slotL, slotR,
        rLx, rLy, rLz, rRx, rRy, rRz, nx, ny, nz, face_bn, bg_face, one(FT),
    )
    flux_vec, _em_central, _em_diss, _audit_obj = _wlsq_eval_flux_tuple(
        UL, UR, nx, ny, nz, ch_glm, bg_face, p_pair,
    )
    if !all(isfinite, flux_vec)
        UL, UR, p_pair = _wlsq_eval_inviscid_states(
            Q, grad, lim_buf, i, j, k, iR, jR, kR, slotL, slotR,
            rLx, rLy, rLz, rRx, rRy, rRz, nx, ny, nz, face_bn, bg_face, zero(FT),
        )
        flux_vec, _em_central, _em_diss, _audit_obj = _wlsq_eval_flux_tuple(
            UL, UR, nx, ny, nz, ch_glm, bg_face, p_pair,
        )
    end
    _em_dens = _em_central + _em_diss

    halo = STRUCTURED_FLUX_TANGENTIAL_HALO
    ng = Int32(NG)
    if axis == Int8(1)
        fi = i - ng + Int32(1); fj = j - ng + halo; fk = k - ng + halo
        @inbounds for n in Int32(1):Int32(Ncons)
            Fx[fi, fj, fk, n] = flux_vec[n] * Area
        end
        @static if (!@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE) && equation_type == :MHD && ct_mode
            @inbounds rho_sum_x[fi, fj, fk] = UL[1] + UR[1]
            @static if @isdefined(ct_emf_scheme) && ct_emf_scheme == CT_EMF_WENO7_SG07
                if cache_i !== nothing
                    etan = ct_face_tangential_electric(SVector{3, FT}(flux_vec[UBX], flux_vec[UBY], flux_vec[UBZ]), SVector{3, FT}(nx, ny, nz))
                    @inbounds spacing = ct_face_normal_spacing(Vol[i, j, k], Vol[iR, j, k], Area)
                    w_emf = ct_emf_weight_from_density_sum(flux_vec[1], UL[1] + UR[1], spacing, dt_stage)
                    @inbounds begin
                        cache_i[fi, j, k, 1] = etan[1]; cache_i[fi, j, k, 2] = etan[2]
                        cache_i[fi, j, k, 3] = etan[3]; cache_i[fi, j, k, 4] = w_emf
                    end
                end
            end
            @static if CT_EM_FLUX_CAPTURE
                em_capture_x === nothing || _ct_em_producer_capture_write!(
                    em_capture_x, fi, fj, fk, _em_dens * Area, _em_central * Area, _em_diss * Area,
                )
            end
            @static if CT_PRODUCER_FLUX_CAPTURE
                producer_flux_capture_x === nothing || _ct_producer_flux_capture_write!(
                    producer_flux_capture_x, fi, fj, fk, _audit_obj, Area,
                )
            end
        end
    elseif axis == Int8(2)
        fi = i - ng + halo; fj = j - ng + Int32(1); fk = k - ng + halo
        @inbounds for n in Int32(1):Int32(Ncons)
            Fy[fi, fj, fk, n] = flux_vec[n] * Area
        end
        @static if (!@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE) && equation_type == :MHD && ct_mode
            @inbounds rho_sum_y[fi, fj, fk] = UL[1] + UR[1]
            @static if @isdefined(ct_emf_scheme) && ct_emf_scheme == CT_EMF_WENO7_SG07
                if cache_j !== nothing
                    etan = ct_face_tangential_electric(SVector{3, FT}(flux_vec[UBX], flux_vec[UBY], flux_vec[UBZ]), SVector{3, FT}(nx, ny, nz))
                    @inbounds spacing = ct_face_normal_spacing(Vol[i, j, k], Vol[i, jR, k], Area)
                    w_emf = ct_emf_weight_from_density_sum(flux_vec[1], UL[1] + UR[1], spacing, dt_stage)
                    @inbounds begin
                        cache_j[i, fj, k, 1] = etan[1]; cache_j[i, fj, k, 2] = etan[2]
                        cache_j[i, fj, k, 3] = etan[3]; cache_j[i, fj, k, 4] = w_emf
                    end
                end
            end
            @static if CT_EM_FLUX_CAPTURE
                em_capture_y === nothing || _ct_em_producer_capture_write!(
                    em_capture_y, fi, fj, fk, _em_dens * Area, _em_central * Area, _em_diss * Area,
                )
            end
            @static if CT_PRODUCER_FLUX_CAPTURE
                producer_flux_capture_y === nothing || _ct_producer_flux_capture_write!(
                    producer_flux_capture_y, fi, fj, fk, _audit_obj, Area,
                )
            end
        end
    else
        fi = i - ng + halo; fj = j - ng + halo; fk = k - ng + Int32(1)
        @inbounds for n in Int32(1):Int32(Ncons)
            Fz[fi, fj, fk, n] = flux_vec[n] * Area
        end
        @static if (!@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE) && equation_type == :MHD && ct_mode
            @inbounds rho_sum_z[fi, fj, fk] = UL[1] + UR[1]
            @static if @isdefined(ct_emf_scheme) && ct_emf_scheme == CT_EMF_WENO7_SG07
                if cache_k !== nothing
                    etan = ct_face_tangential_electric(SVector{3, FT}(flux_vec[UBX], flux_vec[UBY], flux_vec[UBZ]), SVector{3, FT}(nx, ny, nz))
                    @inbounds spacing = ct_face_normal_spacing(Vol[i, j, k], Vol[i, j, kR], Area)
                    w_emf = ct_emf_weight_from_density_sum(flux_vec[1], UL[1] + UR[1], spacing, dt_stage)
                    @inbounds begin
                        cache_k[i, j, fk, 1] = etan[1]; cache_k[i, j, fk, 2] = etan[2]
                        cache_k[i, j, fk, 3] = etan[3]; cache_k[i, j, fk, 4] = w_emf
                    end
                end
            end
            @static if CT_EM_FLUX_CAPTURE
                em_capture_z === nothing || _ct_em_producer_capture_write!(
                    em_capture_z, fi, fj, fk, _em_dens * Area, _em_central * Area, _em_diss * Area,
                )
            end
            @static if CT_PRODUCER_FLUX_CAPTURE
                producer_flux_capture_z === nothing || _ct_producer_flux_capture_write!(
                    producer_flux_capture_z, fi, fj, fk, _audit_obj, Area,
                )
            end
        end
    end
    return
end

"""Overwrite diffusive (viscous + resistive) fluxes on active WLSQ patch faces."""
function wlsq_patch_diffusive_flux_kernel!(
    Fv_x, Fv_y, Fv_z,
    Q, grad,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    face_axis, face_i, face_j, face_k,
    face_L_slot, face_R_slot,
    face_dLRx, face_dLRy, face_dLRz,
    face_wL,
    n_faces::Int32,
)
    @static if !((!@isdefined(ENABLE_VISCOUS_MODULE) || ENABLE_VISCOUS_MODULE) ||
                 (!@isdefined(ENABLE_RESISTIVE_MODULE) || ENABLE_RESISTIVE_MODULE))
        return
    end
    f = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    f > n_faces && return

    @inbounds begin
        axis = face_axis[f]
        i = face_i[f]; j = face_j[f]; k = face_k[f]
        slotL = face_L_slot[f]; slotR = face_R_slot[f]
        dx = face_dLRx[f]; dy = face_dLRy[f]; dz = face_dLRz[f]
        wL = face_wL[f]; wR = one(FT) - wL
    end

    iR = axis == Int8(1) ? i + Int32(1) : i
    jR = axis == Int8(2) ? j + Int32(1) : j
    kR = axis == Int8(3) ? k + Int32(1) : k

    @inbounds begin
        if axis == Int8(1)
            area = Areai[iR, j, k]; fnx = nxi[iR, j, k]; fny = nyi[iR, j, k]; fnz = nzi[iR, j, k]
        elseif axis == Int8(2)
            area = Areaj[i, jR, k]; fnx = nxj[i, jR, k]; fny = nyj[i, jR, k]; fnz = nzj[i, jR, k]
        else
            area = Areak[i, j, kR]; fnx = nxk[i, j, kR]; fny = nyk[i, j, kR]; fnz = nzk[i, j, kR]
        end
    end

    fv_rhou = zero(FT); fv_rhov = zero(FT); fv_rhow = zero(FT); fv_E = zero(FT)
    @static if (!@isdefined(ENABLE_VISCOUS_MODULE) || ENABLE_VISCOUS_MODULE)
        if viscous
            @inbounds begin
                uL = Q[i, j, k, 2]; uR = Q[iR, jR, kR, 2]
                vL = Q[i, j, k, 3]; vR = Q[iR, jR, kR, 3]
                wL_vel = Q[i, j, k, 4]; wR_vel = Q[iR, jR, kR, 4]
                TL = Q[i, j, k, 6]; TR = Q[iR, jR, kR, 6]

                u_f = wL * uL + wR * uR
                v_f = wL * vL + wR * vR
                w_f = wL * wL_vel + wR * wR_vel
                T_f = wL * TL + wR * TR

                dudx, dudy, dudz = _wlsq_corrected_face_gradient(
                    grad[1, 2, slotL], grad[2, 2, slotL], grad[3, 2, slotL],
                    grad[1, 2, slotR], grad[2, 2, slotR], grad[3, 2, slotR], uL, uR, dx, dy, dz)
                dvdx, dvdy, dvdz = _wlsq_corrected_face_gradient(
                    grad[1, 3, slotL], grad[2, 3, slotL], grad[3, 3, slotL],
                    grad[1, 3, slotR], grad[2, 3, slotR], grad[3, 3, slotR], vL, vR, dx, dy, dz)
                dwdx, dwdy, dwdz = _wlsq_corrected_face_gradient(
                    grad[1, 4, slotL], grad[2, 4, slotL], grad[3, 4, slotL],
                    grad[1, 4, slotR], grad[2, 4, slotR], grad[3, 4, slotR], wL_vel, wR_vel, dx, dy, dz)
                dTdx, dTdy, dTdz = _wlsq_corrected_face_gradient(
                    grad[1, 6, slotL], grad[2, 6, slotL], grad[3, 6, slotL],
                    grad[1, 6, slotR], grad[2, 6, slotR], grad[3, 6, slotR], TL, TR, dx, dy, dz)
            end
            mu = get_viscosity(T_f)
            kappa = mu * Cp / Pr
            divu = dudx + dvdy + dwdz
            tau_xx = mu * (FT(2e0) * dudx - FT(2e0) / FT(3e0) * divu)
            tau_yy = mu * (FT(2e0) * dvdy - FT(2e0) / FT(3e0) * divu)
            tau_zz = mu * (FT(2e0) * dwdz - FT(2e0) / FT(3e0) * divu)
            tau_xy = mu * (dudy + dvdx)
            tau_xz = mu * (dudz + dwdx)
            tau_yz = mu * (dvdz + dwdy)
            fv_rhou = tau_xx * fnx + tau_xy * fny + tau_xz * fnz
            fv_rhov = tau_xy * fnx + tau_yy * fny + tau_yz * fnz
            fv_rhow = tau_xz * fnx + tau_yz * fny + tau_zz * fnz
            qx = -kappa * dTdx; qy = -kappa * dTdy; qz = -kappa * dTdz
            fv_E = (fv_rhou * u_f + fv_rhov * v_f + fv_rhow * w_f) - (qx * fnx + qy * fny + qz * fnz)
        end
    end

    @static if (!@isdefined(ENABLE_RESISTIVE_MODULE) || ENABLE_RESISTIVE_MODULE) && equation_type == :MHD
        fres_Bx = zero(FT); fres_By = zero(FT); fres_Bz = zero(FT); fres_E = zero(FT)
        resistive_flux_active = resistive && ct_resistive_main_explicit
        if resistive_flux_active
            @inbounds begin
                BxL = Q[i, j, k, 7]; BxR = Q[iR, jR, kR, 7]
                ByL = Q[i, j, k, 8]; ByR = Q[iR, jR, kR, 8]
                BzL = Q[i, j, k, 9]; BzR = Q[iR, jR, kR, 9]
                Bx_f = wL * BxL + wR * BxR
                By_f = wL * ByL + wR * ByR
                Bz_f = wL * BzL + wR * BzR

                dBxdx, dBxdy, dBxdz = _wlsq_corrected_face_gradient(
                    grad[1, 7, slotL], grad[2, 7, slotL], grad[3, 7, slotL],
                    grad[1, 7, slotR], grad[2, 7, slotR], grad[3, 7, slotR], BxL, BxR, dx, dy, dz)
                dBydx, dBydy, dBydz = _wlsq_corrected_face_gradient(
                    grad[1, 8, slotL], grad[2, 8, slotL], grad[3, 8, slotL],
                    grad[1, 8, slotR], grad[2, 8, slotR], grad[3, 8, slotR], ByL, ByR, dx, dy, dz)
                dBzdx, dBzdy, dBzdz = _wlsq_corrected_face_gradient(
                    grad[1, 9, slotL], grad[2, 9, slotL], grad[3, 9, slotL],
                    grad[1, 9, slotR], grad[2, 9, slotR], grad[3, 9, slotR], BzL, BzR, dx, dy, dz)
            end
            Jx = dBzdy - dBydz
            Jy = dBxdz - dBzdx
            Jz = dBydx - dBxdy
            fres_Bx = η_mhd * (Jy * fnz - Jz * fny)
            fres_By = η_mhd * (Jz * fnx - Jx * fnz)
            fres_Bz = η_mhd * (Jx * fny - Jy * fnx)
            fres_E  = (fres_Bx * Bx_f + fres_By * By_f + fres_Bz * Bz_f) * INV_MU0_SI
            if !ct_mode
                fv_E += fres_E
            end
        end
    end

    halo = STRUCTURED_FLUX_TANGENTIAL_HALO
    ng = Int32(NG)
    @inbounds begin
        if axis == Int8(1)
            fi = i - ng + Int32(1); fj = j - ng + halo; fk = k - ng + halo
            Fv_x[fi, fj, fk, 1] = zero(FT)
            Fv_x[fi, fj, fk, 2] = fv_rhou * area
            Fv_x[fi, fj, fk, 3] = fv_rhov * area
            Fv_x[fi, fj, fk, 4] = fv_rhow * area
            Fv_x[fi, fj, fk, 5] = fv_E * area
            @static if equation_type == :MHD
                @static if !@isdefined(ENABLE_RESISTIVE_MODULE) || ENABLE_RESISTIVE_MODULE
                    Fv_x[fi, fj, fk, 6] = resistive_flux_active ? fres_Bx * area : zero(FT)
                    Fv_x[fi, fj, fk, 7] = resistive_flux_active ? fres_By * area : zero(FT)
                    Fv_x[fi, fj, fk, 8] = resistive_flux_active ? fres_Bz * area : zero(FT)
                else
                    Fv_x[fi, fj, fk, 6] = zero(FT); Fv_x[fi, fj, fk, 7] = zero(FT); Fv_x[fi, fj, fk, 8] = zero(FT)
                end
                Fv_x[fi, fj, fk, 9] = zero(FT)
            end
        elseif axis == Int8(2)
            fi = i - ng + halo; fj = j - ng + Int32(1); fk = k - ng + halo
            Fv_y[fi, fj, fk, 1] = zero(FT)
            Fv_y[fi, fj, fk, 2] = fv_rhou * area
            Fv_y[fi, fj, fk, 3] = fv_rhov * area
            Fv_y[fi, fj, fk, 4] = fv_rhow * area
            Fv_y[fi, fj, fk, 5] = fv_E * area
            @static if equation_type == :MHD
                @static if !@isdefined(ENABLE_RESISTIVE_MODULE) || ENABLE_RESISTIVE_MODULE
                    Fv_y[fi, fj, fk, 6] = resistive_flux_active ? fres_Bx * area : zero(FT)
                    Fv_y[fi, fj, fk, 7] = resistive_flux_active ? fres_By * area : zero(FT)
                    Fv_y[fi, fj, fk, 8] = resistive_flux_active ? fres_Bz * area : zero(FT)
                else
                    Fv_y[fi, fj, fk, 6] = zero(FT); Fv_y[fi, fj, fk, 7] = zero(FT); Fv_y[fi, fj, fk, 8] = zero(FT)
                end
                Fv_y[fi, fj, fk, 9] = zero(FT)
            end
        else
            fi = i - ng + halo; fj = j - ng + halo; fk = k - ng + Int32(1)
            Fv_z[fi, fj, fk, 1] = zero(FT)
            Fv_z[fi, fj, fk, 2] = fv_rhou * area
            Fv_z[fi, fj, fk, 3] = fv_rhov * area
            Fv_z[fi, fj, fk, 4] = fv_rhow * area
            Fv_z[fi, fj, fk, 5] = fv_E * area
            @static if equation_type == :MHD
                @static if !@isdefined(ENABLE_RESISTIVE_MODULE) || ENABLE_RESISTIVE_MODULE
                    Fv_z[fi, fj, fk, 6] = resistive_flux_active ? fres_Bx * area : zero(FT)
                    Fv_z[fi, fj, fk, 7] = resistive_flux_active ? fres_By * area : zero(FT)
                    Fv_z[fi, fj, fk, 8] = resistive_flux_active ? fres_Bz * area : zero(FT)
                else
                    Fv_z[fi, fj, fk, 6] = zero(FT); Fv_z[fi, fj, fk, 7] = zero(FT); Fv_z[fi, fj, fk, 8] = zero(FT)
                end
                Fv_z[fi, fj, fk, 9] = zero(FT)
            end
        end
    end
    return
end

"""Compute sparse WLSQ gradients/limiters on active cells and synchronize ghost slots."""
function prepare_structured_rk_wlsq_gradients!(task)
    comm_res = hasproperty(task, :communication) ? task.communication : nothing
    plan = comm_res !== nothing && hasproperty(comm_res, :wlsq_patch_plan) ? comm_res.wlsq_patch_plan : nothing
    (plan === nothing || !plan.active) && return nothing

    _dp_wg0 = isdefined(@__MODULE__, :_diag_prof_enter) ? _diag_prof_enter() : UInt64(0)
    try
        n_vars = Int32(plan.n_vars)
        threads = _WLSQ_BLOCK_THREADS
        for (bid, bp) in plan.blocks
            haskey(task.mesh.blocks, bid) || continue
            bp.n_cells > 0 || continue
            b = task.mesh.blocks[bid]
            blocks_g = cld(bp.n_cells, threads)
            @gpu_launch threads=threads blocks=blocks_g wlsq_patch_grad_lim_kernel!(
                bp.grad, bp.lim, b.Q,
                bp.cell_i, bp.cell_j, bp.cell_k,
                bp.cell_wx, bp.cell_wy, bp.cell_wz,
                bp.cell_fx, bp.cell_fy, bp.cell_fz,
                bp.cell_eps2_geom,
                Int32(bp.n_cells), n_vars,
            )
        end

        for cp in plan.local_copies
            haskey(plan.blocks, cp.src_bid) || continue
            haskey(plan.blocks, cp.dst_bid) || continue
            n_items = length(cp.src_slots)
            n_items > 0 || continue
            bp_s = plan.blocks[cp.src_bid]
            bp_d = plan.blocks[cp.dst_bid]
            blocks_c = cld(n_items, threads)
            @gpu_launch threads=threads blocks=blocks_c wlsq_local_copy_kernel!(
                bp_d.grad, bp_d.lim, cp.dst_slots,
                bp_s.grad, bp_s.lim, cp.src_slots,
                Int32(n_items), n_vars,
            )
        end

        if !isempty(plan.mpi_channels)
            comm = MPI.COMM_WORLD
            reqs = MPI.Request[]
            use_gpu_aware = (@isdefined(gpu_aware_mpi) && gpu_aware_mpi) &&
                !(isdefined(@__MODULE__, :USE_CPU) && getfield(@__MODULE__, :USE_CPU))
            use_async_copy = !use_gpu_aware &&
                !(isdefined(@__MODULE__, :USE_CPU) && getfield(@__MODULE__, :USE_CPU)) &&
                isdefined(@__MODULE__, :gpu_copy_d2h_async!) &&
                isdefined(@__MODULE__, :gpu_copy_h2d_async!)
            for ch in plan.mpi_channels
                ch.n_send_items > 0 || continue
                for grp in ch.send_groups
                    bp_s = plan.blocks[grp.bid]
                    n_items = length(grp.slots)
                    n_items > 0 || continue
                    blocks_p = cld(n_items, threads)
                    @gpu_launch threads=threads blocks=blocks_p wlsq_pack_mpi_kernel!(
                        ch.send_buf_d, bp_s.grad, bp_s.lim, grp.slots, grp.msg_indices,
                        Int32(n_items), n_vars,
                    )
                end
                if use_async_copy
                    gpu_copy_d2h_async!(ch.send_buf_h, 1, ch.send_buf_d, 1, length(ch.send_buf_h); stream=nothing)
                end
            end
            gpu_sync()
            # Post Irecv! after gpu_sync() so any prior async H2D/unpack on recv_buf has completed.
            for ch in plan.mpi_channels
                if ch.n_recv_items > 0
                    rbuf = use_gpu_aware ?
                        (isdefined(@__MODULE__, :_structured_mpi_buffer) ?
                            _structured_mpi_buffer(ch.recv_buf_d, length(ch.recv_buf_d)) : ch.recv_buf_d) :
                        ch.recv_buf_h
                    push!(reqs, MPI.Irecv!(rbuf, comm; source=ch.peer_rank, tag=WLSQ_MPI_TAG_BASE))
                end
            end
            for ch in plan.mpi_channels
                ch.n_send_items > 0 || continue
                if !use_gpu_aware && !use_async_copy
                    copyto!(ch.send_buf_h, ch.send_buf_d)
                end
                sbuf = use_gpu_aware ?
                    (isdefined(@__MODULE__, :_structured_mpi_buffer) ?
                        _structured_mpi_buffer(ch.send_buf_d, length(ch.send_buf_d)) : ch.send_buf_d) :
                    ch.send_buf_h
                push!(reqs, MPI.Isend(sbuf, comm; dest=ch.peer_rank, tag=WLSQ_MPI_TAG_BASE))
            end
            isempty(reqs) || MPI.Waitall(reqs)
            for ch in plan.mpi_channels
                ch.n_recv_items > 0 || continue
                if !use_gpu_aware
                    if use_async_copy
                        gpu_copy_h2d_async!(ch.recv_buf_d, 1, ch.recv_buf_h, 1, length(ch.recv_buf_h); stream=nothing)
                    else
                        copyto!(ch.recv_buf_d, ch.recv_buf_h)
                    end
                end
                for grp in ch.recv_groups
                    bp_d = plan.blocks[grp.bid]
                    n_items = length(grp.slots)
                    n_items > 0 || continue
                    blocks_u = cld(n_items, threads)
                    @gpu_launch threads=threads blocks=blocks_u wlsq_unpack_mpi_kernel!(
                        bp_d.grad, bp_d.lim, ch.recv_buf_d, grp.slots, grp.msg_indices,
                        Int32(n_items), n_vars,
                    )
                end
            end
        end
    finally
        _dp_wg0 != UInt64(0) && isdefined(@__MODULE__, :_diag_prof_exit!) && _diag_prof_exit!(:wlsq_grad, _dp_wg0)
    end
    return nothing
end

"""Overwrite inviscid face fluxes on active WLSQ patch faces for block `bid`."""
function apply_structured_wlsq_inviscid_patch!(task, b, bid::Integer)
    comm_res = hasproperty(task, :communication) ? task.communication : nothing
    plan = comm_res !== nothing && hasproperty(comm_res, :wlsq_patch_plan) ? comm_res.wlsq_patch_plan : nothing
    (plan === nothing || !plan.active) && return nothing
    bp = get(plan.blocks, Int(bid), nothing)
    (bp === nothing || bp.n_faces == 0) && return nothing

    ch_glm = (hasproperty(task, :control) && hasproperty(task.control, :ch_glm_current) &&
        task.control.ch_glm_current !== nothing) ? FT(task.control.ch_glm_current) : zero(FT)
    dt_stage = FT(task.step[:current_dt])
    ws = task.workspace

    @static if (!@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE) && equation_type == :MHD && ct_mode
        bx_f = b.Bx_face; by_f = b.By_face; bz_f = b.Bz_face
        b0x_f = b.B0x_face; b0y_f = b.B0y_face; b0z_f = b.B0z_face; b0_c = b.B0_cell
        emx = ws.shared_em_x; emy = ws.shared_em_y; emz = ws.shared_em_z
        pfx = ws.shared_producer_flux_x; pfy = ws.shared_producer_flux_y; pfz = ws.shared_producer_flux_z
        ci = hasproperty(ws, :cache_i) ? ws.cache_i : nothing
        cj = hasproperty(ws, :cache_j) ? ws.cache_j : nothing
        ck = hasproperty(ws, :cache_k) ? ws.cache_k : nothing
    else
        bx_f = nothing; by_f = nothing; bz_f = nothing
        b0x_f = nothing; b0y_f = nothing; b0z_f = nothing; b0_c = nothing
        emx = nothing; emy = nothing; emz = nothing
        pfx = nothing; pfy = nothing; pfz = nothing
        ci = nothing; cj = nothing; ck = nothing
    end

    threads = _WLSQ_BLOCK_THREADS
    blocks_f = cld(bp.n_faces, threads)
    @gpu_launch threads=threads blocks=blocks_f wlsq_patch_inviscid_flux_kernel!(
        ws.shared_Fx, ws.shared_Fy, ws.shared_Fz,
        ws.shared_rho_sum_x, ws.shared_rho_sum_y, ws.shared_rho_sum_z,
        b.Q, bp.grad, bp.lim,
        b.Areai, b.nxi, b.nyi, b.nzi,
        b.Areaj, b.nxj, b.nyj, b.nzj,
        b.Areak, b.nxk, b.nyk, b.nzk,
        bx_f, by_f, bz_f, b0x_f, b0y_f, b0z_f, b0_c,
        b.Vol, dt_stage, ch_glm, ci, cj, ck,
        emx, emy, emz, pfx, pfy, pfz,
        bp.face_axis, bp.face_i, bp.face_j, bp.face_k,
        bp.face_L_slot, bp.face_R_slot,
        bp.face_rLx, bp.face_rLy, bp.face_rLz,
        bp.face_rRx, bp.face_rRy, bp.face_rRz,
        Int32(bp.n_faces),
    )
    return nothing
end

"""Overwrite diffusive (viscous + resistive) face fluxes on active WLSQ patch faces for block `bid`."""
function apply_structured_wlsq_diffusive_patch!(task, b, bid::Integer)
    @static if !((!@isdefined(ENABLE_VISCOUS_MODULE) || ENABLE_VISCOUS_MODULE) ||
                 (!@isdefined(ENABLE_RESISTIVE_MODULE) || ENABLE_RESISTIVE_MODULE))
        return nothing
    end
    @static if !(viscous || (equation_type == :MHD && resistive))
        return nothing
    end
    comm_res = hasproperty(task, :communication) ? task.communication : nothing
    plan = comm_res !== nothing && hasproperty(comm_res, :wlsq_patch_plan) ? comm_res.wlsq_patch_plan : nothing
    (plan === nothing || !plan.active) && return nothing
    bp = get(plan.blocks, Int(bid), nothing)
    (bp === nothing || bp.n_faces == 0) && return nothing

    ws = task.workspace
    threads = _WLSQ_BLOCK_THREADS
    blocks_f = cld(bp.n_faces, threads)
    @gpu_launch threads=threads blocks=blocks_f wlsq_patch_diffusive_flux_kernel!(
        ws.shared_Fvx, ws.shared_Fvy, ws.shared_Fvz,
        b.Q, bp.grad,
        b.Areai, b.nxi, b.nyi, b.nzi,
        b.Areaj, b.nxj, b.nyj, b.nzj,
        b.Areak, b.nxk, b.nyk, b.nzk,
        bp.face_axis, bp.face_i, bp.face_j, bp.face_k,
        bp.face_L_slot, bp.face_R_slot,
        bp.face_dLRx, bp.face_dLRy, bp.face_dLRz,
        bp.face_wL,
        Int32(bp.n_faces),
    )
    return nothing
end
