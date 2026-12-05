# Viscous flux — Jacobian metric transformation + optional GG non-orthogonal correction
# Strategy: high-order FD in computational space (ξ,η,ζ), mapped to physical space via J^{-T}
# gg_blend=0 → pure Jacobian (default), gg_blend>0 → blend in GG cross-derivative correction
# GG uses a SINGLE merged function to minimize GPU register pressure

if !@isdefined(MHD_SI_UNITS_LOADED)
    include(joinpath(@__DIR__, "..", "..", "core", "state", "mhd_units.jl"))
end
if !isdefined(@__MODULE__, Symbol("@_rocm_nounroll"))
    macro _rocm_nounroll(ex)
        if isdefined(__module__, :USE_ROCM) && getfield(__module__, :USE_ROCM) === true
            if Meta.isexpr(ex, (:for, :while)) && Meta.isexpr(ex.args[2], :block)
                body = Expr(:block, ex.args[2].args..., Expr(:loopinfo, (Symbol("llvm.loop.unroll.disable"),)))
                return esc(Expr(ex.head, ex.args[1], body))
            end
        end
        return esc(ex)
    end
end
if !isdefined(@__MODULE__, Symbol("@_gpu_nounroll"))
    macro _gpu_nounroll(ex)
        use_cuda = isdefined(__module__, :USE_CUDA) && getfield(__module__, :USE_CUDA) === true
        use_rocm = isdefined(__module__, :USE_ROCM) && getfield(__module__, :USE_ROCM) === true
        if use_cuda || use_rocm
            if Meta.isexpr(ex, (:for, :while)) && Meta.isexpr(ex.args[2], :block)
                body = Expr(:block, ex.args[2].args..., Expr(:loopinfo, (Symbol("llvm.loop.unroll.disable"),)))
                return esc(Expr(ex.head, ex.args[1], body))
            end
        end
        return esc(ex)
    end
end

@inline function _viscous_sqrt(x::Float64)
    @static if @isdefined(USE_ROCM) && USE_ROCM
        return sqrt(x)
    else
        return Core.Intrinsics.sqrt_llvm(x)
    end
end
@inline function _viscous_sqrt(x::Float32)
    @static if @isdefined(USE_ROCM) && USE_ROCM
        return sqrt(x)
    else
        return Core.Intrinsics.sqrt_llvm(x)
    end
end
@inline _viscous_sqrt(x) = sqrt(x)

@inline function get_viscosity(T::FT)
    if !isfinite(T) || T <= zero(FT)
        return FT(NaN)
    end
    return C_s * T * _viscous_sqrt(max(zero(FT), T)) / (T + T_s)
end

@inline function gradFace(fLLL, fLL, fL, fR, fRR, fRRR, ds)
    if viscous_order == 2
        return (fR - fL) / ds
    elseif viscous_order == 4
        return ((FT(9) / FT(8)) * (fR - fL) - (FT(1) / FT(24)) * (fRR - fLL)) / ds
    else
        return ((FT(75) / FT(64)) * (fR - fL) - (FT(25) / FT(384)) * (fRR - fLL) + (FT(3) / FT(640)) * (fRRR - fLLL)) / ds
    end
end

@inline function gradCell(fLLL, fLL, fL, fR, fRR, fRRR, ds)
    if viscous_order == 2
        return (fR - fL) / (FT(2.0) * ds)
    elseif viscous_order == 4
        return ((FT(2) / FT(3)) * (fR - fL) - (FT(1) / FT(12)) * (fRR - fLL)) / ds
    else
        return ((FT(3) / FT(4)) * (fR - fL) - (FT(3) / FT(20)) * (fRR - fLL) + (FT(1) / FT(60)) * (fRRR - fLLL)) / ds
    end
end


# ─── Merged GG: compute ALL 12 gradient components at ONE cell center ──
# Returns (dudx,dudy,dudz, dvdx,dvdy,dvdz, dwdx,dwdy,dwdz, dTdx,dTdy,dTdz)
# This avoids 4 separate gg_scalar calls → much less register pressure
@inline function gg_cell_all(i, j, k, Q,
        Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk, Vol)
    @inbounds begin
        v = Vol[i,j,k]
        # Cache cell-center values
        uc = Q[i,j,k,2]; vc = Q[i,j,k,3]; wc = Q[i,j,k,4]; Tc = Q[i,j,k,6]

        # ── I-faces ──
        aR = Areai[i+1,j,k]; aL = Areai[i,j,k]
        nxR = nxi[i+1,j,k]*aR; nyR = nyi[i+1,j,k]*aR; nzR = nzi[i+1,j,k]*aR
        nxL = nxi[i,j,k]*aL;   nyL = nyi[i,j,k]*aL;   nzL = nzi[i,j,k]*aL
        # Face-averaged scalars
        uR = FT(0.5)*(uc+Q[i+1,j,k,2]); uL = FT(0.5)*(Q[i-1,j,k,2]+uc)
        vR = FT(0.5)*(vc+Q[i+1,j,k,3]); vL = FT(0.5)*(Q[i-1,j,k,3]+vc)
        wR = FT(0.5)*(wc+Q[i+1,j,k,4]); wL = FT(0.5)*(Q[i-1,j,k,4]+wc)
        TR = FT(0.5)*(Tc+Q[i+1,j,k,6]); TL = FT(0.5)*(Q[i-1,j,k,6]+Tc)
        # Accumulate (φ_R*n*A - φ_L*n*A) for each gradient component
        dudx=uR*nxR-uL*nxL; dudy=uR*nyR-uL*nyL; dudz=uR*nzR-uL*nzL
        dvdx=vR*nxR-vL*nxL; dvdy=vR*nyR-vL*nyL; dvdz=vR*nzR-vL*nzL
        dwdx=wR*nxR-wL*nxL; dwdy=wR*nyR-wL*nyL; dwdz=wR*nzR-wL*nzL
        dTdx=TR*nxR-TL*nxL; dTdy=TR*nyR-TL*nyL; dTdz=TR*nzR-TL*nzL

        # ── J-faces ──
        aR = Areaj[i,j+1,k]; aL = Areaj[i,j,k]
        nxR = nxj[i,j+1,k]*aR; nyR = nyj[i,j+1,k]*aR; nzR = nzj[i,j+1,k]*aR
        nxL = nxj[i,j,k]*aL;   nyL = nyj[i,j,k]*aL;   nzL = nzj[i,j,k]*aL
        uR = FT(0.5)*(uc+Q[i,j+1,k,2]); uL = FT(0.5)*(Q[i,j-1,k,2]+uc)
        vR = FT(0.5)*(vc+Q[i,j+1,k,3]); vL = FT(0.5)*(Q[i,j-1,k,3]+vc)
        wR = FT(0.5)*(wc+Q[i,j+1,k,4]); wL = FT(0.5)*(Q[i,j-1,k,4]+wc)
        TR = FT(0.5)*(Tc+Q[i,j+1,k,6]); TL = FT(0.5)*(Q[i,j-1,k,6]+Tc)
        dudx+=uR*nxR-uL*nxL; dudy+=uR*nyR-uL*nyL; dudz+=uR*nzR-uL*nzL
        dvdx+=vR*nxR-vL*nxL; dvdy+=vR*nyR-vL*nyL; dvdz+=vR*nzR-vL*nzL
        dwdx+=wR*nxR-wL*nxL; dwdy+=wR*nyR-wL*nyL; dwdz+=wR*nzR-wL*nzL
        dTdx+=TR*nxR-TL*nxL; dTdy+=TR*nyR-TL*nyL; dTdz+=TR*nzR-TL*nzL

        # ── K-faces ──
        aR = Areak[i,j,k+1]; aL = Areak[i,j,k]
        nxR = nxk[i,j,k+1]*aR; nyR = nyk[i,j,k+1]*aR; nzR = nzk[i,j,k+1]*aR
        nxL = nxk[i,j,k]*aL;   nyL = nyk[i,j,k]*aL;   nzL = nzk[i,j,k]*aL
        uR = FT(0.5)*(uc+Q[i,j,k+1,2]); uL = FT(0.5)*(Q[i,j,k-1,2]+uc)
        vR = FT(0.5)*(vc+Q[i,j,k+1,3]); vL = FT(0.5)*(Q[i,j,k-1,3]+vc)
        wR = FT(0.5)*(wc+Q[i,j,k+1,4]); wL = FT(0.5)*(Q[i,j,k-1,4]+wc)
        TR = FT(0.5)*(Tc+Q[i,j,k+1,6]); TL = FT(0.5)*(Q[i,j,k-1,6]+Tc)
        dudx+=uR*nxR-uL*nxL; dudy+=uR*nyR-uL*nyL; dudz+=uR*nzR-uL*nzL
        dvdx+=vR*nxR-vL*nxL; dvdy+=vR*nyR-vL*nyL; dvdz+=vR*nzR-vL*nzL
        dwdx+=wR*nxR-wL*nxL; dwdy+=wR*nyR-wL*nyL; dwdz+=wR*nzR-wL*nzL
        dTdx+=TR*nxR-TL*nxL; dTdy+=TR*nyR-TL*nyL; dTdz+=TR*nzR-TL*nzL
    end
    # Multiply by 1/Volume
    return dudx*v,dudy*v,dudz*v, dvdx*v,dvdy*v,dvdz*v, dwdx*v,dwdy*v,dwdz*v, dTdx*v,dTdy*v,dTdz*v
end

@inline function gg_cell_vel(i, j, k, Q,
        Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk, Vol)
    @inbounds begin
        v = Vol[i,j,k]
        uc = Q[i,j,k,2]; vc = Q[i,j,k,3]; wc = Q[i,j,k,4]

        aR = Areai[i+1,j,k]; aL = Areai[i,j,k]
        nxR = nxi[i+1,j,k]*aR; nyR = nyi[i+1,j,k]*aR; nzR = nzi[i+1,j,k]*aR
        nxL = nxi[i,j,k]*aL;   nyL = nyi[i,j,k]*aL;   nzL = nzi[i,j,k]*aL
        uR = FT(0.5)*(uc+Q[i+1,j,k,2]); uL = FT(0.5)*(Q[i-1,j,k,2]+uc)
        vR = FT(0.5)*(vc+Q[i+1,j,k,3]); vL = FT(0.5)*(Q[i-1,j,k,3]+vc)
        wR = FT(0.5)*(wc+Q[i+1,j,k,4]); wL = FT(0.5)*(Q[i-1,j,k,4]+wc)
        dudx=uR*nxR-uL*nxL; dudy=uR*nyR-uL*nyL; dudz=uR*nzR-uL*nzL
        dvdx=vR*nxR-vL*nxL; dvdy=vR*nyR-vL*nyL; dvdz=vR*nzR-vL*nzL
        dwdx=wR*nxR-wL*nxL; dwdy=wR*nyR-wL*nyL; dwdz=wR*nzR-wL*nzL

        aR = Areaj[i,j+1,k]; aL = Areaj[i,j,k]
        nxR = nxj[i,j+1,k]*aR; nyR = nyj[i,j+1,k]*aR; nzR = nzj[i,j+1,k]*aR
        nxL = nxj[i,j,k]*aL;   nyL = nyj[i,j,k]*aL;   nzL = nzj[i,j,k]*aL
        uR = FT(0.5)*(uc+Q[i,j+1,k,2]); uL = FT(0.5)*(Q[i,j-1,k,2]+uc)
        vR = FT(0.5)*(vc+Q[i,j+1,k,3]); vL = FT(0.5)*(Q[i,j-1,k,3]+vc)
        wR = FT(0.5)*(wc+Q[i,j+1,k,4]); wL = FT(0.5)*(Q[i,j-1,k,4]+wc)
        dudx+=uR*nxR-uL*nxL; dudy+=uR*nyR-uL*nyL; dudz+=uR*nzR-uL*nzL
        dvdx+=vR*nxR-vL*nxL; dvdy+=vR*nyR-vL*nyL; dvdz+=vR*nzR-vL*nzL
        dwdx+=wR*nxR-wL*nxL; dwdy+=wR*nyR-wL*nyL; dwdz+=wR*nzR-wL*nzL

        aR = Areak[i,j,k+1]; aL = Areak[i,j,k]
        nxR = nxk[i,j,k+1]*aR; nyR = nyk[i,j,k+1]*aR; nzR = nzk[i,j,k+1]*aR
        nxL = nxk[i,j,k]*aL;   nyL = nyk[i,j,k]*aL;   nzL = nzk[i,j,k]*aL
        uR = FT(0.5)*(uc+Q[i,j,k+1,2]); uL = FT(0.5)*(Q[i,j,k-1,2]+uc)
        vR = FT(0.5)*(vc+Q[i,j,k+1,3]); vL = FT(0.5)*(Q[i,j,k-1,3]+vc)
        wR = FT(0.5)*(wc+Q[i,j,k+1,4]); wL = FT(0.5)*(Q[i,j,k-1,4]+wc)
        dudx+=uR*nxR-uL*nxL; dudy+=uR*nyR-uL*nyL; dudz+=uR*nzR-uL*nzL
        dvdx+=vR*nxR-vL*nxL; dvdy+=vR*nyR-vL*nyL; dvdz+=vR*nzR-vL*nzL
        dwdx+=wR*nxR-wL*nxL; dwdy+=wR*nyR-wL*nyL; dwdz+=wR*nzR-wL*nzL
    end
    return dudx*v,dudy*v,dudz*v, dvdx*v,dvdy*v,dvdz*v, dwdx*v,dwdy*v,dwdz*v
end

@inline function _gg_cell_var(i, j, k, c::Int32, Q,
        Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk, Vol)
    @inbounds begin
        v = Vol[i, j, k]
        qc = Q[i, j, k, c]
        aRi = Areai[i + Int32(1), j, k]; aLi = Areai[i, j, k]
        qRi = FT(0.5) * (qc + Q[i + Int32(1), j, k, c]); qLi = FT(0.5) * (Q[i - Int32(1), j, k, c] + qc)
        gx = qRi * (nxi[i + Int32(1), j, k] * aRi) - qLi * (nxi[i, j, k] * aLi)
        gy = qRi * (nyi[i + Int32(1), j, k] * aRi) - qLi * (nyi[i, j, k] * aLi)
        gz = qRi * (nzi[i + Int32(1), j, k] * aRi) - qLi * (nzi[i, j, k] * aLi)

        aRj = Areaj[i, j + Int32(1), k]; aLj = Areaj[i, j, k]
        qRj = FT(0.5) * (qc + Q[i, j + Int32(1), k, c]); qLj = FT(0.5) * (Q[i, j - Int32(1), k, c] + qc)
        gx += qRj * (nxj[i, j + Int32(1), k] * aRj) - qLj * (nxj[i, j, k] * aLj)
        gy += qRj * (nyj[i, j + Int32(1), k] * aRj) - qLj * (nyj[i, j, k] * aLj)
        gz += qRj * (nzj[i, j + Int32(1), k] * aRj) - qLj * (nzj[i, j, k] * aLj)

        aRk = Areak[i, j, k + Int32(1)]; aLk = Areak[i, j, k]
        qRk = FT(0.5) * (qc + Q[i, j, k + Int32(1), c]); qLk = FT(0.5) * (Q[i, j, k - Int32(1), c] + qc)
        gx += qRk * (nxk[i, j, k + Int32(1)] * aRk) - qLk * (nxk[i, j, k] * aLk)
        gy += qRk * (nyk[i, j, k + Int32(1)] * aRk) - qLk * (nyk[i, j, k] * aLk)
        gz += qRk * (nzk[i, j, k + Int32(1)] * aRk) - qLk * (nzk[i, j, k] * aLk)
        return gx * v, gy * v, gz * v
    end
end

@inline function _gg_face_var(iL, jL, kL, iR, jR, kR, c::Int32, Q,
        Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk, Vol)
    gLx, gLy, gLz = _gg_cell_var(
        iL, jL, kL, c, Q, Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk, Vol,
    )
    gRx, gRy, gRz = _gg_cell_var(
        iR, jR, kR, c, Q, Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk, Vol,
    )
    return FT(0.5) * (gLx + gRx), FT(0.5) * (gLy + gRy), FT(0.5) * (gLz + gRz)
end

# ═══════════════════════════════════════════════════════════════════════
# Viscous flux kernels — ds-based + optional GG correction via gg_blend
# ═══════════════════════════════════════════════════════════════════════
@inline function blend_tangential_gradient(dx,dy,dz,gx,gy,gz,nx,ny,nz,weight)
    change_x = gx-dx
    change_y = gy-dy
    change_z = gz-dz
    normal_change = change_x*nx+change_y*ny+change_z*nz
    return dx+weight*(change_x-normal_change*nx),
        dy+weight*(change_y-normal_change*ny),
        dz+weight*(change_z-normal_change*nz)
end

@inline function gradCell2(fL, fR, ds)
    return (fR - fL) / (FT(2e0) * ds)
end

@inline function _viscous_cell_inv_h(inv_vol::FT, area_lo::FT, area_hi::FT, fallback_area::FT)::FT
    a_bar = FT(0.5) * (area_lo + area_hi)
    a_eff = a_bar > zero(FT) ? a_bar : fallback_area
    if !isfinite(inv_vol) || inv_vol <= zero(FT) || !isfinite(a_eff) || a_eff <= zero(FT)
        return zero(FT)
    end
    return inv_vol * a_eff
end

@inline function _viscous_batch_inv6(p1::FT, p2::FT, p3::FT, p4::FT, p5::FT, p6::FT)
    if isfinite(p1) && isfinite(p2) && isfinite(p3) && isfinite(p4) && isfinite(p5) && isfinite(p6) &&
       p1 > zero(FT) && p2 > zero(FT) && p3 > zero(FT) && p4 > zero(FT) && p5 > zero(FT) && p6 > zero(FT)
        u1 = p1
        u2 = u1 * p2
        u3 = u2 * p3
        u4 = u3 * p4
        u5 = u4 * p5
        u6 = u5 * p6
        if isfinite(u6) && u6 > floatmin(FT) * FT(1.0e6) && u6 < floatmax(FT) * FT(1.0e-6)
            inv_u = inv(u6)
            r6 = inv_u * u5; inv_u *= p6
            r5 = inv_u * u4; inv_u *= p5
            r4 = inv_u * u3; inv_u *= p4
            r3 = inv_u * u2; inv_u *= p3
            r2 = inv_u * u1
            r1 = inv_u * p2
            return r1, r2, r3, r4, r5, r6
        end
    end
    return (
        (isfinite(p1) && p1 > zero(FT)) ? inv(p1) : zero(FT),
        (isfinite(p2) && p2 > zero(FT)) ? inv(p2) : zero(FT),
        (isfinite(p3) && p3 > zero(FT)) ? inv(p3) : zero(FT),
        (isfinite(p4) && p4 > zero(FT)) ? inv(p4) : zero(FT),
        (isfinite(p5) && p5 > zero(FT)) ? inv(p5) : zero(FT),
        (isfinite(p6) && p6 > zero(FT)) ? inv(p6) : zero(FT),
    )
end

@inline function _viscous_cell_thickness(inv_vol::FT, area_lo::FT, area_hi::FT, fallback_area::FT)::FT
    p = _viscous_cell_inv_h(inv_vol, area_lo, area_hi, fallback_area)
    p <= zero(FT) && return zero(FT)
    return inv(p)
end

@inline function _viscous_normal_weights(h_0::FT, h_1::FT)
    if isfinite(h_0) && isfinite(h_1) && h_0 > zero(FT) && h_1 > zero(FT)
        inv_sum = inv(h_0 + h_1)
        return h_1 * inv_sum, h_0 * inv_sum
    end
    return FT(0.5), FT(0.5)
end

@inline function _viscous_face_vf_inv(vol_L::FT, vol_R::FT, idx, n_cells::Int, tw_lo::FT, tw_hi::FT)::FT
    if idx == NG && tw_lo > zero(FT)
        return vol_R
    elseif idx == n_cells + NG && tw_hi > zero(FT)
        return vol_L
    elseif vol_L == vol_R
        return vol_L
    end
    prod_v = vol_L * vol_R
    sum_v = vol_L + vol_R
    if isfinite(prod_v) && isfinite(sum_v) && prod_v > floatmin(FT) * FT(1.0e6) && sum_v > zero(FT)
        return (FT(2.0) * prod_v) / sum_v
    end
    return FT(2.0) / (FT(1.0) / vol_L + FT(1.0) / vol_R)
end

@inline function _viscous_chain_scale(h_m2::FT, h_m1::FT, h_0::FT, h_1::FT, h_2::FT, h_3::FT)
    if viscous_order == 2
        return false, one(FT)
    end
    if !(isfinite(h_m2) && isfinite(h_m1) && isfinite(h_0) && isfinite(h_1) && isfinite(h_2) && isfinite(h_3) &&
         h_m2 > zero(FT) && h_m1 > zero(FT) && h_0 > zero(FT) && h_1 > zero(FT) && h_2 > zero(FT) && h_3 > zero(FT))
        return false, one(FT)
    end
    ds_2 = FT(0.5) * (h_0 + h_1)
    s_0  = -FT(0.5) * h_0
    s_1  =  FT(0.5) * h_1
    s_m1 = s_0 - FT(0.5) * (h_m1 + h_0)
    s_2  = s_1 + FT(0.5) * (h_1 + h_2)
    s_m2 = s_m1 - FT(0.5) * (h_m2 + h_m1)
    s_3  = s_2 + FT(0.5) * (h_2 + h_3)
    ds_high = gradFace(s_m2, s_m1, s_0, s_1, s_2, s_3, FT(1.0))
    if isfinite(ds_high) && ds_high >= FT(0.5) * ds_2 && ds_high <= FT(1.5) * ds_2
        return true, ds_2 / ds_high
    end
    return false, one(FT)
end

@inline function _viscous_inv_pair_sum(pa::FT, pb::FT)::FT
    if isfinite(pa) && isfinite(pb) && pa > zero(FT) && pb > zero(FT)
        prod_p = pa * pb
        if isfinite(prod_p) && prod_p > floatmin(FT) * FT(1.0e6) && prod_p < floatmax(FT) * FT(1.0e-6)
            return (pa + pb) / prod_p
        end
        return inv(pa) + inv(pb)
    end
    return zero(FT)
end

@inline function _viscous_inv_double(p::FT)::FT
    return (isfinite(p) && p > zero(FT)) ? (FT(2.0) / p) : zero(FT)
end

@inline function _viscous_chain_scale_sums(sum01::FT, sum12::FT, sum23::FT)
    if viscous_order == 2
        return false, one(FT)
    end
    if !(isfinite(sum01) && isfinite(sum12) && isfinite(sum23) &&
         sum01 > zero(FT) && sum12 > zero(FT) && sum23 > zero(FT))
        return false, one(FT)
    end
    if sum01 == sum12 && sum01 == sum23
        return true, one(FT)
    end
    ds_2 = FT(0.5) * sum01
    d2 = sum01 + FT(0.5) * sum12
    if viscous_order == 4
        ds_high = (FT(9) / FT(8)) * ds_2 - (FT(1) / FT(24)) * d2
    else
        d3 = sum01 + sum12 + FT(0.5) * sum23
        ds_high = (FT(75) / FT(64)) * ds_2 - (FT(25) / FT(384)) * d2 + (FT(3) / FT(640)) * d3
    end
    if isfinite(ds_high) && ds_high >= FT(0.5) * ds_2 && ds_high <= FT(1.5) * ds_2
        return true, ds_2 / ds_high
    end
    return false, one(FT)
end

@inline function _viscous_p_at(Area, Vol, area_face::FT, i::Int, j::Int, k::Int, s::Int, n_a::Int, ::Val{DIR})::FT where {DIR}
    ii = DIR == 1 ? i + s : i
    jj = DIR == 2 ? j + s : j
    kk = DIR == 3 ? k + s : k
    ii2 = DIR == 1 ? min(ii + 1, n_a) : ii
    jj2 = DIR == 2 ? min(jj + 1, n_a) : jj
    kk2 = DIR == 3 ? min(kk + 1, n_a) : kk
    return @inbounds _viscous_cell_inv_h(Vol[ii, jj, kk], Area[ii, jj, kk], Area[ii2, jj2, kk2], area_face)
end

@inline function _viscous_face_norm_dir(Area, Vol, area_face::FT, i::Int, j::Int, k::Int,
                                        tw_lo::FT, tw_hi::FT, n_cells::Int, ::Val{DIR}) where {DIR}
    idx = DIR == 1 ? i : (DIR == 2 ? j : k)
    n_a = size(Area, DIR)
    at_lo_wall = (idx == NG && tw_lo > zero(FT))
    at_hi_wall = (idx == n_cells + NG && tw_hi > zero(FT))
    p_0 = _viscous_p_at(Area, Vol, area_face, i, j, k, 0, n_a, Val(DIR))
    p_1 = _viscous_p_at(Area, Vol, area_face, i, j, k, 1, n_a, Val(DIR))
    if viscous_order == 2
        if at_lo_wall || at_hi_wall || p_0 == p_1 || !(p_0 > zero(FT) && p_1 > zero(FT))
            return false, one(FT), FT(0.5), FT(0.5)
        end
        inv_p = inv(p_0 + p_1)
        return false, one(FT), p_0 * inv_p, p_1 * inv_p
    end
    if at_lo_wall
        use_high, metric_scale = _viscous_chain_scale_sums(
            _viscous_inv_double(p_1),
            _viscous_inv_double(_viscous_p_at(Area, Vol, area_face, i, j, k, 2, n_a, Val(DIR))),
            _viscous_inv_double(_viscous_p_at(Area, Vol, area_face, i, j, k, 3, n_a, Val(DIR))),
        )
        return use_high, metric_scale, FT(0.5), FT(0.5)
    elseif at_hi_wall
        use_high, metric_scale = _viscous_chain_scale_sums(
            _viscous_inv_double(p_0),
            _viscous_inv_double(_viscous_p_at(Area, Vol, area_face, i, j, k, -1, n_a, Val(DIR))),
            _viscous_inv_double(_viscous_p_at(Area, Vol, area_face, i, j, k, -2, n_a, Val(DIR))),
        )
        return use_high, metric_scale, FT(0.5), FT(0.5)
    end
    wL = (p_0 > zero(FT) && p_1 > zero(FT)) ? (p_0 / (p_0 + p_1)) : FT(0.5)
    wR = one(FT) - wL
    use_high, metric_scale = _viscous_chain_scale_sums(
        _viscous_inv_pair_sum(p_0, p_1),
        _viscous_inv_pair_sum(
            _viscous_p_at(Area, Vol, area_face, i, j, k, -1, n_a, Val(DIR)),
            _viscous_p_at(Area, Vol, area_face, i, j, k, 2, n_a, Val(DIR)),
        ),
        _viscous_inv_pair_sum(
            _viscous_p_at(Area, Vol, area_face, i, j, k, -2, n_a, Val(DIR)),
            _viscous_p_at(Area, Vol, area_face, i, j, k, 3, n_a, Val(DIR)),
        ),
    )
    return use_high, metric_scale, wL, wR
end

@inline _viscous_face_norm_i(Areai, Vol, area_face::FT, i::Int, j::Int, k::Int, tw_lo::FT, tw_hi::FT, nxp::Int) =
    _viscous_face_norm_dir(Areai, Vol, area_face, i, j, k, tw_lo, tw_hi, nxp, Val(1))
@inline _viscous_face_norm_j(Areaj, Vol, area_face::FT, i::Int, j::Int, k::Int, tw_lo::FT, tw_hi::FT, nyp::Int) =
    _viscous_face_norm_dir(Areaj, Vol, area_face, i, j, k, tw_lo, tw_hi, nyp, Val(2))
@inline _viscous_face_norm_k(Areak, Vol, area_face::FT, i::Int, j::Int, k::Int, tw_lo::FT, tw_hi::FT, nzp::Int) =
    _viscous_face_norm_dir(Areak, Vol, area_face, i, j, k, tw_lo, tw_hi, nzp, Val(3))

const _VISCOUS_GG_WORKSPACE = Dict{Any, Any}()

function _viscous_gg_workspace_mode()::Symbol
    env = isdefined(@__MODULE__, :ENV) ? getfield(@__MODULE__, :ENV) : Base.ENV
    raw = lowercase(strip(String(get(env, "OPENCFD_VISCOUS_GG_WORKSPACE", "auto"))))
    raw in ("off", "0", "false", "no") && return :off
    raw in ("on", "1", "true", "yes") && return :on
    return :auto
end

function _viscous_gg_root_array(a)
    root = a
    while root isa Union{SubArray, Base.ReshapedArray}
        root = parent(root)
    end
    return root
end

function _viscous_gg_min_free_bytes()::Int64
    env = isdefined(@__MODULE__, :ENV) ? getfield(@__MODULE__, :ENV) : Base.ENV
    raw = strip(String(get(env, "OPENCFD_VISCOUS_GG_MIN_FREE_MB", "2560")))
    parsed = tryparse(Int64, raw)
    mb = parsed === nothing ? Int64(2560) : max(Int64(0), parsed)
    return mb * Int64(1_048_576)
end

function _viscous_gg_dtype_mode()::Symbol
    env = isdefined(@__MODULE__, :ENV) ? getfield(@__MODULE__, :ENV) : Base.ENV
    raw = lowercase(strip(String(get(env, "OPENCFD_VISCOUS_GG_DTYPE", "fp64"))))
    raw in ("fp32", "float32", "f32") && return :fp32
    return :fp64
end

function _viscous_gg_workspace_buffer(template, nx_g::Int, ny_g::Int, nz_g::Int)
    mode = _viscous_gg_workspace_mode()
    mode === :off && return nothing
    T_base = eltype(template)
    gg_dtype = isdefined(@__MODULE__, :_viscous_gg_dtype_mode) ? _viscous_gg_dtype_mode() : :fp64
    T = (T_base === Float64 && gg_dtype === :fp32) ? Float32 : T_base
    key = Base.typename(typeof(_viscous_gg_root_array(template)))
    entry = get(_VISCOUS_GG_WORKSPACE, key, nothing)
    if entry !== nothing && eltype(entry) === T &&
       size(entry, 1) >= nx_g && size(entry, 2) >= ny_g && size(entry, 3) >= nz_g
        return entry
    end
    same_eltype = entry !== nothing && eltype(entry) === T
    new_x = same_eltype ? max(nx_g, size(entry, 1)) : nx_g
    new_y = same_eltype ? max(ny_g, size(entry, 2)) : ny_g
    new_z = same_eltype ? max(nz_g, size(entry, 3)) : nz_g
    old_b = entry === nothing ? Int64(0) : Int64(length(entry)) * Int64(sizeof(eltype(entry)))
    if mode === :auto &&
       ((@isdefined(USE_CUDA) && USE_CUDA) || (@isdefined(USE_ROCM) && USE_ROCM)) &&
       isdefined(@__MODULE__, :gpu_memory_info)
        free_b, total_b = gpu_memory_info()
        if total_b > UInt64(0)
            needed_b = Int64(new_x) * Int64(new_y) * Int64(new_z) * Int64(9) * Int64(sizeof(T))
            if Int64(free_b) + old_b - needed_b < _viscous_gg_min_free_bytes()
                return nothing
            end
        end
    end
    if entry !== nothing
        delete!(_VISCOUS_GG_WORKSPACE, key)
        isdefined(@__MODULE__, :gpu_sync) && gpu_sync()
        isdefined(@__MODULE__, :gpu_unsafe_free!) && gpu_unsafe_free!(entry)
    end
    buf = similar(template, T, new_x, new_y, new_z, 9)
    _VISCOUS_GG_WORKSPACE[key] = buf
    return buf
end

@inline function _viscous_udiv_coords(idx0::Int32, dx::Int32, dy::Int32)
    u0 = idx0 % UInt32
    udx = dx % UInt32
    udy = dy % UInt32
    t = Base.udiv_int(u0, udx)
    li = ((u0 - t * udx) % Int32) + Int32(1)
    lk_u = Base.udiv_int(t, udy)
    lj = ((t - lk_u * udy) % Int32) + Int32(1)
    lk = (lk_u % Int32) + Int32(1)
    return li, lj, lk
end

function viscous_gg_cell_grad_kernel!(
    gg_buf, Q,
    Areai, Areaj, Areak,
    nxi, nyi, nzi, nxj, nyj, nzj, nxk, nyk, nzk,
    Vol, nxp::Int32, nyp::Int32, nzp::Int32,
)
    nx_g = nxp + Int32(2)
    ny_g = nyp + Int32(2)
    nz_g = nzp + Int32(2)
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    idx > nx_g * ny_g * nz_g && return
    li, lj, lk = _viscous_udiv_coords(idx - Int32(1), nx_g, ny_g)
    off = Int32(NG - 1)
    ii = li + off
    jj = lj + off
    kk = lk + off
    (ii < Int32(2) || jj < Int32(2) || kk < Int32(2)) && return
    dudx, dudy, dudz, dvdx, dvdy, dvdz, dwdx, dwdy, dwdz = gg_cell_vel(
        ii, jj, kk, Q, Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk, Vol,
    )
    T_gg = eltype(gg_buf)
    @inbounds begin
        gg_buf[li, lj, lk, 1] = T_gg(dudx); gg_buf[li, lj, lk, 2] = T_gg(dudy); gg_buf[li, lj, lk, 3] = T_gg(dudz)
        gg_buf[li, lj, lk, 4] = T_gg(dvdx); gg_buf[li, lj, lk, 5] = T_gg(dvdy); gg_buf[li, lj, lk, 6] = T_gg(dvdz)
        gg_buf[li, lj, lk, 7] = T_gg(dwdx); gg_buf[li, lj, lk, 8] = T_gg(dwdy); gg_buf[li, lj, lk, 9] = T_gg(dwdz)
    end
    return
end

# The split-field induction equation evolves only the induced field b while
# Q stores the total field B0+b.  Every resistive derivative must therefore
# apply the same representation before its high-order stencil is evaluated.
# Keeping the subtraction at each stencil sample also makes a prescribed,
# spatially varying B0 an exact null input when b == 0; no initial state is
# modified and total-field cases pass `nothing` to retain their old behavior.
@inline function structured_resistive_b_component(
    Q, background_cell, i, j, k, q_component, background_component,
)
    @inbounds value = Q[i,j,k,q_component]
    if background_cell !== nothing
        @inbounds value -= background_cell[i,j,k,background_component]
    end
    return value
end

@inline function structured_resistive_grad_face(
    Q, background_cell, i, j, k, q_component, background_component,
    di, dj, dk, use_high::Bool=true,
)
    if !use_high
        left = structured_resistive_b_component(
            Q, background_cell, i, j, k, q_component, background_component,
        )
        right = structured_resistive_b_component(
            Q, background_cell, i + di, j + dj, k + dk, q_component, background_component,
        )
        return right - left
    end
    return gradFace(
        structured_resistive_b_component(Q,background_cell,i-2di,j-2dj,k-2dk,q_component,background_component),
        structured_resistive_b_component(Q,background_cell,i-di,j-dj,k-dk,q_component,background_component),
        structured_resistive_b_component(Q,background_cell,i,j,k,q_component,background_component),
        structured_resistive_b_component(Q,background_cell,i+di,j+dj,k+dk,q_component,background_component),
        structured_resistive_b_component(Q,background_cell,i+2di,j+2dj,k+2dk,q_component,background_component),
        structured_resistive_b_component(Q,background_cell,i+3di,j+3dj,k+3dk,q_component,background_component),
        one(FT),
    )
end

@inline function structured_resistive_grad_cell(
    Q, background_cell, i, j, k, q_component, background_component,
    di, dj, dk,
)
    return gradCell(
        structured_resistive_b_component(Q,background_cell,i-3di,j-3dj,k-3dk,q_component,background_component),
        structured_resistive_b_component(Q,background_cell,i-2di,j-2dj,k-2dk,q_component,background_component),
        structured_resistive_b_component(Q,background_cell,i-di,j-dj,k-dk,q_component,background_component),
        structured_resistive_b_component(Q,background_cell,i+di,j+dj,k+dk,q_component,background_component),
        structured_resistive_b_component(Q,background_cell,i+2di,j+2dj,k+2dk,q_component,background_component),
        structured_resistive_b_component(Q,background_cell,i+3di,j+3dj,k+3dk,q_component,background_component),
        one(FT),
    )
end

@inline function structured_resistive_grad_cell2(
    Q, background_cell, i, j, k, q_component, background_component,
    di, dj, dk,
)
    left = structured_resistive_b_component(
        Q,background_cell,i-di,j-dj,k-dk,q_component,background_component,
    )
    right = structured_resistive_b_component(
        Q,background_cell,i+di,j+dj,k+dk,q_component,background_component,
    )
    return gradCell2(left,right,one(FT))
end

@inline function _wall_face_temperature(T_f::FT, face_idx, n_cells, tw_lo::FT, tw_hi::FT)
    if face_idx == NG && tw_lo > zero(FT)
        return tw_lo
    elseif face_idx == n_cells + NG && tw_hi > zero(FT)
        return tw_hi
    end
    return T_f
end

@inline function _wall_face_temp_grad_lo(q_p1::FT, q_p2::FT, q_p3::FT, tw::FT)
    two_tw = FT(2.0) * tw
    return gradFace(two_tw - q_p3, two_tw - q_p2, two_tw - q_p1, q_p1, q_p2, q_p3, FT(1.0))
end

@inline function _wall_face_temp_grad_hi(q_m2::FT, q_m1::FT, q_0::FT, tw::FT)
    two_tw = FT(2.0) * tw
    return gradFace(q_m2, q_m1, q_0, two_tw - q_0, two_tw - q_m1, two_tw - q_m2, FT(1.0))
end

@inline function _viscous_grad_phys_i(
    Q, i, j, k, c::Integer, use_high::Bool, near_inter_j::Bool, near_inter_k::Bool,
    xix, xiy, xiz, etax, etay, etaz, zetax, zetay, zetaz, nxp, tw_lo::FT, tw_hi::FT,
)
    @inbounds begin
        iL = i
        iR = i + Int32(1)
        if use_high
            if c == 6 && i == NG && tw_lo > zero(FT)
                dfdxi = _wall_face_temp_grad_lo(Q[i+1,j,k,6], Q[i+2,j,k,6], Q[i+3,j,k,6], tw_lo)
            elseif c == 6 && i == nxp + NG && tw_hi > zero(FT)
                dfdxi = _wall_face_temp_grad_hi(Q[i-2,j,k,6], Q[i-1,j,k,6], Q[i,j,k,6], tw_hi)
            else
                dfdxi = gradFace(Q[i-2,j,k,c], Q[i-1,j,k,c], Q[i,j,k,c], Q[i+1,j,k,c], Q[i+2,j,k,c], Q[i+3,j,k,c], FT(1.0))
            end
        else
            if c == 6 && i == NG && tw_lo > zero(FT)
                dfdxi = FT(2.0) * (Q[iR,j,k,6] - tw_lo)
            elseif c == 6 && i == nxp + NG && tw_hi > zero(FT)
                dfdxi = FT(2.0) * (tw_hi - Q[iL,j,k,6])
            else
                dfdxi = Q[iR,j,k,c] - Q[iL,j,k,c]
            end
        end
        if near_inter_j
            dfdeta = FT(0.5) * (gradCell2(Q[iL,j-1,k,c], Q[iL,j+1,k,c], FT(1.0)) +
                                gradCell2(Q[iR,j-1,k,c], Q[iR,j+1,k,c], FT(1.0)))
        else
            dfdeta = FT(0.5) * (gradCell(Q[iL,j-3,k,c], Q[iL,j-2,k,c], Q[iL,j-1,k,c], Q[iL,j+1,k,c], Q[iL,j+2,k,c], Q[iL,j+3,k,c], FT(1.0)) +
                                gradCell(Q[iR,j-3,k,c], Q[iR,j-2,k,c], Q[iR,j-1,k,c], Q[iR,j+1,k,c], Q[iR,j+2,k,c], Q[iR,j+3,k,c], FT(1.0)))
        end
        if near_inter_k
            dfdzeta = FT(0.5) * (gradCell2(Q[iL,j,k-1,c], Q[iL,j,k+1,c], FT(1.0)) +
                                 gradCell2(Q[iR,j,k-1,c], Q[iR,j,k+1,c], FT(1.0)))
        else
            dfdzeta = FT(0.5) * (gradCell(Q[iL,j,k-3,c], Q[iL,j,k-2,c], Q[iL,j,k-1,c], Q[iL,j,k+1,c], Q[iL,j,k+2,c], Q[iL,j,k+3,c], FT(1.0)) +
                                 gradCell(Q[iR,j,k-3,c], Q[iR,j,k-2,c], Q[iR,j,k-1,c], Q[iR,j,k+1,c], Q[iR,j,k+2,c], Q[iR,j,k+3,c], FT(1.0)))
        end
    end
    dfdx = xix*dfdxi + etax*dfdeta + zetax*dfdzeta
    dfdy = xiy*dfdxi + etay*dfdeta + zetay*dfdzeta
    dfdz = xiz*dfdxi + etaz*dfdeta + zetaz*dfdzeta
    return dfdx, dfdy, dfdz
end

@inline function _viscous_grad_phys_j(
    Q, i, j, k, c::Integer, use_high::Bool, near_inter_i::Bool, near_inter_k::Bool,
    xix, xiy, xiz, etax, etay, etaz, zetax, zetay, zetaz, nyp, tw_lo::FT, tw_hi::FT,
)
    @inbounds begin
        jL = j
        jR = j + Int32(1)
        if use_high
            if c == 6 && j == NG && tw_lo > zero(FT)
                dfdeta = _wall_face_temp_grad_lo(Q[i,j+1,k,6], Q[i,j+2,k,6], Q[i,j+3,k,6], tw_lo)
            elseif c == 6 && j == nyp + NG && tw_hi > zero(FT)
                dfdeta = _wall_face_temp_grad_hi(Q[i,j-2,k,6], Q[i,j-1,k,6], Q[i,j,k,6], tw_hi)
            else
                dfdeta = gradFace(Q[i,j-2,k,c], Q[i,j-1,k,c], Q[i,j,k,c], Q[i,j+1,k,c], Q[i,j+2,k,c], Q[i,j+3,k,c], FT(1.0))
            end
        else
            if c == 6 && j == NG && tw_lo > zero(FT)
                dfdeta = FT(2.0) * (Q[i,jR,k,6] - tw_lo)
            elseif c == 6 && j == nyp + NG && tw_hi > zero(FT)
                dfdeta = FT(2.0) * (tw_hi - Q[i,jL,k,6])
            else
                dfdeta = Q[i,jR,k,c] - Q[i,jL,k,c]
            end
        end
        if near_inter_i
            dfdxi = FT(0.5) * (gradCell2(Q[i-1,jL,k,c], Q[i+1,jL,k,c], FT(1.0)) +
                               gradCell2(Q[i-1,jR,k,c], Q[i+1,jR,k,c], FT(1.0)))
        else
            dfdxi = FT(0.5) * (gradCell(Q[i-3,jL,k,c], Q[i-2,jL,k,c], Q[i-1,jL,k,c], Q[i+1,jL,k,c], Q[i+2,jL,k,c], Q[i+3,jL,k,c], FT(1.0)) +
                               gradCell(Q[i-3,jR,k,c], Q[i-2,jR,k,c], Q[i-1,jR,k,c], Q[i+1,jR,k,c], Q[i+2,jR,k,c], Q[i+3,jR,k,c], FT(1.0)))
        end
        if near_inter_k
            dfdzeta = FT(0.5) * (gradCell2(Q[i,jL,k-1,c], Q[i,jL,k+1,c], FT(1.0)) +
                                 gradCell2(Q[i,jR,k-1,c], Q[i,jR,k+1,c], FT(1.0)))
        else
            dfdzeta = FT(0.5) * (gradCell(Q[i,jL,k-3,c], Q[i,jL,k-2,c], Q[i,jL,k-1,c], Q[i,jL,k+1,c], Q[i,jL,k+2,c], Q[i,jL,k+3,c], FT(1.0)) +
                                 gradCell(Q[i,jR,k-3,c], Q[i,jR,k-2,c], Q[i,jR,k-1,c], Q[i,jR,k+1,c], Q[i,jR,k+2,c], Q[i,jR,k+3,c], FT(1.0)))
        end
    end
    dfdx = xix*dfdxi + etax*dfdeta + zetax*dfdzeta
    dfdy = xiy*dfdxi + etay*dfdeta + zetay*dfdzeta
    dfdz = xiz*dfdxi + etaz*dfdeta + zetaz*dfdzeta
    return dfdx, dfdy, dfdz
end

@inline function _viscous_grad_phys_k(
    Q, i, j, k, c::Integer, use_high::Bool, near_inter_i::Bool, near_inter_j::Bool,
    xix, xiy, xiz, etax, etay, etaz, zetax, zetay, zetaz, nzp, tw_lo::FT, tw_hi::FT,
)
    @inbounds begin
        kL = k
        kR = k + Int32(1)
        if use_high
            if c == 6 && k == NG && tw_lo > zero(FT)
                dfdzeta = _wall_face_temp_grad_lo(Q[i,j,k+1,6], Q[i,j,k+2,6], Q[i,j,k+3,6], tw_lo)
            elseif c == 6 && k == nzp + NG && tw_hi > zero(FT)
                dfdzeta = _wall_face_temp_grad_hi(Q[i,j,k-2,6], Q[i,j,k-1,6], Q[i,j,k,6], tw_hi)
            else
                dfdzeta = gradFace(Q[i,j,k-2,c], Q[i,j,k-1,c], Q[i,j,k,c], Q[i,j,k+1,c], Q[i,j,k+2,c], Q[i,j,k+3,c], FT(1.0))
            end
        else
            if c == 6 && k == NG && tw_lo > zero(FT)
                dfdzeta = FT(2.0) * (Q[i,j,kR,6] - tw_lo)
            elseif c == 6 && k == nzp + NG && tw_hi > zero(FT)
                dfdzeta = FT(2.0) * (tw_hi - Q[i,j,kL,6])
            else
                dfdzeta = Q[i,j,kR,c] - Q[i,j,kL,c]
            end
        end
        if near_inter_i
            dfdxi = FT(0.5) * (gradCell2(Q[i-1,j,kL,c], Q[i+1,j,kL,c], FT(1.0)) +
                               gradCell2(Q[i-1,j,kR,c], Q[i+1,j,kR,c], FT(1.0)))
        else
            dfdxi = FT(0.5) * (gradCell(Q[i-3,j,kL,c], Q[i-2,j,kL,c], Q[i-1,j,kL,c], Q[i+1,j,kL,c], Q[i+2,j,kL,c], Q[i+3,j,kL,c], FT(1.0)) +
                               gradCell(Q[i-3,j,kR,c], Q[i-2,j,kR,c], Q[i-1,j,kR,c], Q[i+1,j,kR,c], Q[i+2,j,kR,c], Q[i+3,j,kR,c], FT(1.0)))
        end
        if near_inter_j
            dfdeta = FT(0.5) * (gradCell2(Q[i,j-1,kL,c], Q[i,j+1,kL,c], FT(1.0)) +
                                gradCell2(Q[i,j-1,kR,c], Q[i,j+1,kR,c], FT(1.0)))
        else
            dfdeta = FT(0.5) * (gradCell(Q[i,j-3,kL,c], Q[i,j-2,kL,c], Q[i,j-1,kL,c], Q[i,j+1,kL,c], Q[i,j+2,kL,c], Q[i,j+3,kL,c], FT(1.0)) +
                                gradCell(Q[i,j-3,kR,c], Q[i,j-2,kR,c], Q[i,j-1,kR,c], Q[i,j+1,kR,c], Q[i,j+2,kR,c], Q[i,j+3,kR,c], FT(1.0)))
        end
    end
    dfdx = xix*dfdxi + etax*dfdeta + zetax*dfdzeta
    dfdy = xiy*dfdxi + etay*dfdeta + zetay*dfdzeta
    dfdz = xiz*dfdxi + etaz*dfdeta + zetaz*dfdzeta
    return dfdx, dfdy, dfdz
end

@inline function _viscous_thread_coords(
    i0::Int32, j0::Int32, k0::Int32,
    dx_lin::Int32, dy_lin::Int32, dz_lin::Int32,
)
    if dx_lin > Int32(0)
        idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
        if idx > dx_lin * dy_lin * dz_lin
            return false, Int32(0), Int32(0), Int32(0)
        end
        li, lj, lk = _viscous_udiv_coords(idx - Int32(1), dx_lin, dy_lin)
        return true, li + i0, lj + j0, lk + k0
    end
    return true,
        (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x + i0,
        (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y + j0,
        (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z + k0
end

@inline function _viscous_gg_face_read(gg_buf, iL::Int32, jL::Int32, kL::Int32, iR::Int32, jR::Int32, kR::Int32, iter::Int32)
    off = (iter - Int32(2)) * Int32(3) + Int32(1)
    shift = Int32(NG - 1)
    liL = iL - shift; ljL = jL - shift; lkL = kL - shift
    liR = iR - shift; ljR = jR - shift; lkR = kR - shift
    @inbounds begin
        ggx = FT(0.5) * (FT(gg_buf[liL, ljL, lkL, off]) + FT(gg_buf[liR, ljR, lkR, off]))
        ggy = FT(0.5) * (FT(gg_buf[liL, ljL, lkL, off + Int32(1)]) + FT(gg_buf[liR, ljR, lkR, off + Int32(1)]))
        ggz = FT(0.5) * (FT(gg_buf[liL, ljL, lkL, off + Int32(2)]) + FT(gg_buf[liR, ljR, lkR, off + Int32(2)]))
    end
    return ggx, ggy, ggz
end

@inline _viscous_ortho_t1(::Val{true}) = true
@inline _viscous_ortho_t1(::Val{false}) = false
@inline _viscous_ortho_t1(::Val{(true, false)}) = true
@inline _viscous_ortho_t1(::Val{(false, true)}) = false
@inline _viscous_ortho_t1(::Val{(true, true)}) = true
@inline _viscous_ortho_t1(::Val{(false, false)}) = false
@inline _viscous_ortho_t2(::Val{true}) = true
@inline _viscous_ortho_t2(::Val{false}) = false
@inline _viscous_ortho_t2(::Val{(true, false)}) = false
@inline _viscous_ortho_t2(::Val{(false, true)}) = true
@inline _viscous_ortho_t2(::Val{(true, true)}) = true
@inline _viscous_ortho_t2(::Val{(false, false)}) = false

@inline _viscous_ortho_t1_val(::Val{true}) = Val(true)
@inline _viscous_ortho_t1_val(::Val{false}) = Val(false)
@inline _viscous_ortho_t1_val(::Val{(true, false)}) = Val(true)
@inline _viscous_ortho_t1_val(::Val{(false, true)}) = Val(false)
@inline _viscous_ortho_t1_val(::Val{(true, true)}) = Val(true)
@inline _viscous_ortho_t1_val(::Val{(false, false)}) = Val(false)
@inline _viscous_ortho_t2_val(::Val{true}) = Val(true)
@inline _viscous_ortho_t2_val(::Val{false}) = Val(false)
@inline _viscous_ortho_t2_val(::Val{(true, false)}) = Val(false)
@inline _viscous_ortho_t2_val(::Val{(false, true)}) = Val(true)
@inline _viscous_ortho_t2_val(::Val{(true, true)}) = Val(true)
@inline _viscous_ortho_t2_val(::Val{(false, false)}) = Val(false)

@inline function _viscous_grad_face_dir(
    Q, i, j, k, c::Int32, use_high::Bool, n_cells, tw_lo::FT, tw_hi::FT, ::Val{DIR},
) where {DIR}
    di = DIR == 1 ? Int32(1) : Int32(0)
    dj = DIR == 2 ? Int32(1) : Int32(0)
    dk = DIR == 3 ? Int32(1) : Int32(0)
    idx_dir = DIR == 1 ? i : (DIR == 2 ? j : k)
    @inbounds if use_high
        if c == Int32(6) && idx_dir == NG && tw_lo > zero(FT)
            return _wall_face_temp_grad_lo(
                Q[i + di, j + dj, k + dk, 6],
                Q[i + Int32(2) * di, j + Int32(2) * dj, k + Int32(2) * dk, 6],
                Q[i + Int32(3) * di, j + Int32(3) * dj, k + Int32(3) * dk, 6],
                tw_lo,
            )
        elseif c == Int32(6) && idx_dir == n_cells + NG && tw_hi > zero(FT)
            return _wall_face_temp_grad_hi(
                Q[i - Int32(2) * di, j - Int32(2) * dj, k - Int32(2) * dk, 6],
                Q[i - di, j - dj, k - dk, 6],
                Q[i, j, k, 6],
                tw_hi,
            )
        else
            return gradFace(
                Q[i - Int32(2) * di, j - Int32(2) * dj, k - Int32(2) * dk, c],
                Q[i - di, j - dj, k - dk, c],
                Q[i, j, k, c],
                Q[i + di, j + dj, k + dk, c],
                Q[i + Int32(2) * di, j + Int32(2) * dj, k + Int32(2) * dk, c],
                Q[i + Int32(3) * di, j + Int32(3) * dj, k + Int32(3) * dk, c],
                FT(1.0),
            )
        end
    else
        if c == Int32(6) && idx_dir == NG && tw_lo > zero(FT)
            return FT(2.0) * (Q[i + di, j + dj, k + dk, 6] - tw_lo)
        elseif c == Int32(6) && idx_dir == n_cells + NG && tw_hi > zero(FT)
            return FT(2.0) * (tw_hi - Q[i, j, k, 6])
        else
            return Q[i + di, j + dj, k + dk, c] - Q[i, j, k, c]
        end
    end
end

@inline function _viscous_grad_cell_avg_dir(
    Q, iL, jL, kL, iR, jR, kR, c::Int32, near_inter::Bool, ::Val{AXIS},
) where {AXIS}
    di = AXIS == 1 ? Int32(1) : Int32(0)
    dj = AXIS == 2 ? Int32(1) : Int32(0)
    dk = AXIS == 3 ? Int32(1) : Int32(0)
    @inbounds begin
        if near_inter || viscous_order == 2
            gL = gradCell2(Q[iL - di, jL - dj, kL - dk, c], Q[iL + di, jL + dj, kL + dk, c], FT(1.0))
            gR = gradCell2(Q[iR - di, jR - dj, kR - dk, c], Q[iR + di, jR + dj, kR + dk, c], FT(1.0))
            return FT(0.5) * (gL + gR)
        end
        di2 = Int32(2) * di; dj2 = Int32(2) * dj; dk2 = Int32(2) * dk
        di3 = Int32(3) * di; dj3 = Int32(3) * dj; dk3 = Int32(3) * dk
        gL = gradCell(
            Q[iL - di3, jL - dj3, kL - dk3, c], Q[iL - di2, jL - dj2, kL - dk2, c], Q[iL - di, jL - dj, kL - dk, c],
            Q[iL + di, jL + dj, kL + dk, c], Q[iL + di2, jL + dj2, kL + dk2, c], Q[iL + di3, jL + dj3, kL + dk3, c],
            FT(1.0),
        )
        gR = gradCell(
            Q[iR - di3, jR - dj3, kR - dk3, c], Q[iR - di2, jR - dj2, kR - dk2, c], Q[iR - di, jR - dj, kR - dk, c],
            Q[iR + di, jR + dj, kR + dk, c], Q[iR + di2, jR + dj2, kR + dk2, c], Q[iR + di3, jR + dj3, kR + dk3, c],
            FT(1.0),
        )
        return FT(0.5) * (gL + gR)
    end
end

@inline function _viscous_cross_dot4(
    A, nx, ny, nz, fnx::FT, fny::FT, fnz::FT,
    i00, j00, k00, i01, j01, k01, i10, j10, k10, i11, j11, k11,
)::FT
    @inbounds begin
        s = (nx[i00,j00,k00]*fnx + ny[i00,j00,k00]*fny + nz[i00,j00,k00]*fnz) * A[i00,j00,k00]
        s += (nx[i01,j01,k01]*fnx + ny[i01,j01,k01]*fny + nz[i01,j01,k01]*fnz) * A[i01,j01,k01]
        s += (nx[i10,j10,k10]*fnx + ny[i10,j10,k10]*fny + nz[i10,j10,k10]*fnz) * A[i10,j10,k10]
        s += (nx[i11,j11,k11]*fnx + ny[i11,j11,k11]*fny + nz[i11,j11,k11]*fnz) * A[i11,j11,k11]
    end
    return s
end

@inline function _viscous_grad_normal_dir(
    Q, i, j, k, c::Int32, use_high::Bool, near_inter_1::Bool, near_inter_2::Bool,
    n_dot_n::FT, t1_dot_n::FT, t2_dot_n::FT, n_cells, tw_lo::FT, tw_hi::FT, ::Val{DIR},
)::FT where {DIR}
    T1 = DIR == 1 ? 2 : 1
    T2 = DIR == 3 ? 2 : 3
    iR = DIR == 1 ? i + Int32(1) : i
    jR = DIR == 2 ? j + Int32(1) : j
    kR = DIR == 3 ? k + Int32(1) : k
    dn = n_dot_n * _viscous_grad_face_dir(Q, i, j, k, c, use_high, n_cells, tw_lo, tw_hi, Val(DIR))
    if t1_dot_n != zero(FT)
        dn += t1_dot_n * _viscous_grad_cell_avg_dir(Q, i, j, k, iR, jR, kR, c, near_inter_1, Val(T1))
    end
    if t2_dot_n != zero(FT)
        dn += t2_dot_n * _viscous_grad_cell_avg_dir(Q, i, j, k, iR, jR, kR, c, near_inter_2, Val(T2))
    end
    return dn
end

@inline function _viscous_accum_stress(
    iter::Int32, divu::FT, acc_x::FT, acc_y::FT, acc_z::FT,
    gx::FT, gy::FT, gz::FT, gn::FT, fnx::FT, fny::FT, fnz::FT,
)
    if iter == Int32(2)
        return divu + gx, acc_x + (gn + gx * fnx), acc_y + gy * fnx, acc_z + gz * fnx
    elseif iter == Int32(3)
        return divu + gy, acc_x + gx * fny, acc_y + (gn + gy * fny), acc_z + gz * fny
    else
        return divu + gz, acc_x + gx * fnz, acc_y + gy * fnz, acc_z + (gn + gz * fnz)
    end
end

@inline function _viscous_eval_all_full_gg_flux(
    Q, gg_buf,
    Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk, Vol,
    i::Int32, j::Int32, k::Int32, n_cells,
    use_high::Bool, wL::FT, tw_lo::FT, tw_hi::FT,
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
        ggx, ggy, ggz = if gg_buf !== nothing
            _viscous_gg_face_read(gg_buf, i, j, k, iR, jR, kR, iter)
        else
            _gg_face_var(
                i, j, k, iR, jR, kR, iter, Q,
                Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk, Vol,
            )
        end
        corr = dn - (ggx * fnx + ggy * fny + ggz * fnz)
        gx = ggx + corr * fnx
        gy = ggy + corr * fny
        gz = ggz + corr * fnz
        divu, acc_x, acc_y, acc_z = _viscous_accum_stress(
            iter, divu, acc_x, acc_y, acc_z, gx, gy, gz, dn, fnx, fny, fnz,
        )
    end
    wR = one(FT) - wL
    @inbounds begin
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

function viscous_flux_i(Q, Fv_x,
        Areai, Areaj, Areak,
        nxi, nyi, nzi, nxj, nyj, nzj, nxk, nyk, nzk,
        Vol, nxp, nyp, nzp, is_inter, resistive_only, background_cell,
        wall_Tw::NTuple{6, FT}=ntuple(_ -> zero(FT), Val(6)),
        i0::Int32=Int32(0), j0::Int32=Int32(0), k0::Int32=Int32(0),
        gg_buf=nothing, dx_lin::Int32=Int32(0), dy_lin::Int32=Int32(0), dz_lin::Int32=Int32(0),
        all_full_gg_val::Val{ALL_FULL_GG}=Val(false),
        ortho_val::Val{ORTHO}=Val(false),
        unif_val::Val{UNIF_N}=Val(false)) where {ALL_FULL_GG, ORTHO, UNIF_N}
    ok_coord, i, j, k = _viscous_thread_coords(i0, j0, k0, dx_lin, dy_lin, dz_lin)
    ok_coord || return
    @static if ct_mode
        j_lo = NG; j_hi = nyp+NG+1
        k_lo = NG; k_hi = nzp+NG+1
    else
        j_lo = NG+1; j_hi = nyp+NG
        k_lo = NG+1; k_hi = nzp+NG
    end
    if i > nxp+NG || j > j_hi || k > k_hi || i < NG || j < j_lo || k < k_lo
        return
    end
    tw_lo = UNIF_N ? zero(FT) : wall_Tw[1]
    tw_hi = UNIF_N ? zero(FT) : wall_Tw[2]
    iL = i; iR = i + Int32(1)
    ot1 = _viscous_ortho_t1(ortho_val)
    ot2 = _viscous_ortho_t2(ortho_val)
    resistive_tensors = @static if equation_type == :MHD && resistive
        true
    else
        false
    end
    if !ALL_FULL_GG || resistive_tensors
        near_inter_j = (is_inter[3] && j <= NG + 2) || (is_inter[4] && j >= nyp + NG - 1)
        near_inter_k = (is_inter[5] && k <= NG + 2) || (is_inter[6] && k >= nzp + NG - 1)
    else
        near_inter_j = false
        near_inter_k = false
    end
    @inbounds begin
        _area_setup = Areai[i+1,j,k]; fnx = nxi[i+1,j,k]; fny = nyi[i+1,j,k]; fnz = nzi[i+1,j,k]
        if UNIF_N
            use_high = viscous_order != 2
            metric_scale = one(FT)
            wL = FT(0.5)
            Vf_inv = Vol[iL,j,k]
        else
            use_high, metric_scale, wL, _ = _viscous_face_norm_i(
                Areai, Vol, _area_setup, Int(i), Int(j), Int(k), tw_lo, tw_hi, Int(nxp),
            )
            Vf_inv = _viscous_face_vf_inv(Vol[iL,j,k], Vol[iR,j,k], i, Int(nxp), tw_lo, tw_hi)
        end
        Vf_inv_norm = Vf_inv * metric_scale
        if !ALL_FULL_GG || resistive_tensors
            xix = fnx * _area_setup * Vf_inv_norm
            xiy = fny * _area_setup * Vf_inv_norm
            xiz = fnz * _area_setup * Vf_inv_norm
            etax = FT(0.25) * (nxj[iL,j,k]*Areaj[iL,j,k] + nxj[iL,j+1,k]*Areaj[iL,j+1,k] + nxj[iR,j,k]*Areaj[iR,j,k] + nxj[iR,j+1,k]*Areaj[iR,j+1,k]) * Vf_inv
            etay = FT(0.25) * (nyj[iL,j,k]*Areaj[iL,j,k] + nyj[iL,j+1,k]*Areaj[iL,j+1,k] + nyj[iR,j,k]*Areaj[iR,j,k] + nyj[iR,j+1,k]*Areaj[iR,j+1,k]) * Vf_inv
            etaz = FT(0.25) * (nzj[iL,j,k]*Areaj[iL,j,k] + nzj[iL,j+1,k]*Areaj[iL,j+1,k] + nzj[iR,j,k]*Areaj[iR,j,k] + nzj[iR,j+1,k]*Areaj[iR,j+1,k]) * Vf_inv
            zetax = FT(0.25) * (nxk[iL,j,k]*Areak[iL,j,k] + nxk[iL,j,k+1]*Areak[iL,j,k+1] + nxk[iR,j,k]*Areak[iR,j,k] + nxk[iR,j,k+1]*Areak[iR,j,k+1]) * Vf_inv
            zetay = FT(0.25) * (nyk[iL,j,k]*Areak[iL,j,k] + nyk[iL,j,k+1]*Areak[iL,j,k+1] + nyk[iR,j,k]*Areak[iR,j,k] + nyk[iR,j,k+1]*Areak[iR,j,k+1]) * Vf_inv
            zetaz = FT(0.25) * (nzk[iL,j,k]*Areak[iL,j,k] + nzk[iL,j,k+1]*Areak[iL,j,k+1] + nzk[iR,j,k]*Areak[iR,j,k] + nzk[iR,j,k+1]*Areak[iR,j,k+1]) * Vf_inv
        else
            xi_dot_n = (fnx * fnx + fny * fny + fnz * fnz) * _area_setup * Vf_inv_norm
            eta_dot_n = ot1 ? zero(FT) : _viscous_cross_dot4(
                Areaj, nxj, nyj, nzj, fnx, fny, fnz,
                iL, j, k, iL, j+Int32(1), k, iR, j, k, iR, j+Int32(1), k,
            ) * FT(0.25) * Vf_inv
            zeta_dot_n = ot2 ? zero(FT) : _viscous_cross_dot4(
                Areak, nxk, nyk, nzk, fnx, fny, fnz,
                iL, j, k, iL, j, k+Int32(1), iR, j, k, iR, j, k+Int32(1),
            ) * FT(0.25) * Vf_inv
        end
    end
    resistive_flux_active = resistive &&
        (ct_resistive_main_explicit || resistive_only)
    if viscous && !resistive_only
        if ALL_FULL_GG
            fv_rhou, fv_rhov, fv_rhow, fv_E = _viscous_eval_all_full_gg_flux(
                Q, gg_buf,
                Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk, Vol,
                i, j, k, nxp, use_high, wL, tw_lo, tw_hi, fnx, fny, fnz,
                xi_dot_n, eta_dot_n, zeta_dot_n, Val(1),
                _viscous_ortho_t1_val(ortho_val), _viscous_ortho_t2_val(ortho_val),
            )
        else
            dT_dn = zero(FT)
            divu = zero(FT)
            acc_x = zero(FT)
            acc_y = zero(FT)
            acc_z = zero(FT)
            @static if @isdefined(gg_blend) && gg_blend == one(FT)
                tangential_halo = j < NG+1 || j > nyp+NG || k < NG+1 || k > nzp+NG
                has_full_gg = !(near_inter_j || near_inter_k || tangential_halo)
                @_gpu_nounroll for iter in Int32(1):Int32(4)
                    c = iter == Int32(1) ? Int32(6) : iter
                    df_n = _viscous_grad_face_dir(Q, i, j, k, c, use_high, nxp, tw_lo, tw_hi, Val(1))
                    if iter == Int32(1) || has_full_gg
                        xi_dot_n = xix * fnx + xiy * fny + xiz * fnz
                        dn = xi_dot_n * df_n
                        if !ot1
                            eta_dot_n = etax * fnx + etay * fny + etaz * fnz
                            if eta_dot_n != zero(FT)
                                dn += eta_dot_n * _viscous_grad_cell_avg_dir(Q, i, j, k, iR, j, k, c, near_inter_j, Val(2))
                            end
                        end
                        if !ot2
                            zeta_dot_n = zetax * fnx + zetay * fny + zetaz * fnz
                            if zeta_dot_n != zero(FT)
                                dn += zeta_dot_n * _viscous_grad_cell_avg_dir(Q, i, j, k, iR, j, k, c, near_inter_k, Val(3))
                            end
                        end
                        if iter == Int32(1)
                            dT_dn = dn
                            continue
                        end
                        ggx, ggy, ggz = if gg_buf !== nothing
                            _viscous_gg_face_read(gg_buf, iL, j, k, iR, j, k, iter)
                        else
                            _gg_face_var(
                                iL, j, k, iR, j, k, c, Q,
                                Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk, Vol,
                            )
                        end
                        corr = dn - (ggx * fnx + ggy * fny + ggz * fnz)
                        gx = ggx + corr * fnx
                        gy = ggy + corr * fny
                        gz = ggz + corr * fnz
                        gn = dn
                    else
                        df_t1 = _viscous_grad_cell_avg_dir(Q, i, j, k, iR, j, k, c, near_inter_j, Val(2))
                        df_t2 = _viscous_grad_cell_avg_dir(Q, i, j, k, iR, j, k, c, near_inter_k, Val(3))
                        gx = xix * df_n + etax * df_t1 + zetax * df_t2
                        gy = xiy * df_n + etay * df_t1 + zetay * df_t2
                        gz = xiz * df_n + etaz * df_t1 + zetaz * df_t2
                        gn = gx * fnx + gy * fny + gz * fnz
                    end
                    divu, acc_x, acc_y, acc_z = _viscous_accum_stress(
                        iter, divu, acc_x, acc_y, acc_z, gx, gy, gz, gn, fnx, fny, fnz,
                    )
                end
            else
                @static if @isdefined(gg_blend) && gg_blend > zero(FT)
                    tangential_halo = j < NG+1 || j > nyp+NG || k < NG+1 || k > nzp+NG
                    local_gg_blend = (near_inter_j || near_inter_k || tangential_halo) ? zero(FT) : gg_blend
                    use_gg = local_gg_blend > zero(FT)
                    @_gpu_nounroll for iter in Int32(1):Int32(4)
                        c = iter == Int32(1) ? Int32(6) : iter
                        df_n = _viscous_grad_face_dir(Q, i, j, k, c, use_high, nxp, tw_lo, tw_hi, Val(1))
                        if iter == Int32(1)
                            dT_dn = (xix * fnx + xiy * fny + xiz * fnz) * df_n
                            if !ot1
                                eta_dot_n = etax * fnx + etay * fny + etaz * fnz
                                if eta_dot_n != zero(FT)
                                    dT_dn += eta_dot_n * _viscous_grad_cell_avg_dir(Q, i, j, k, iR, j, k, c, near_inter_j, Val(2))
                                end
                            end
                            if !ot2
                                zeta_dot_n = zetax * fnx + zetay * fny + zetaz * fnz
                                if zeta_dot_n != zero(FT)
                                    dT_dn += zeta_dot_n * _viscous_grad_cell_avg_dir(Q, i, j, k, iR, j, k, c, near_inter_k, Val(3))
                                end
                            end
                            continue
                        end
                        df_t1 = _viscous_grad_cell_avg_dir(Q, i, j, k, iR, j, k, c, near_inter_j, Val(2))
                        df_t2 = _viscous_grad_cell_avg_dir(Q, i, j, k, iR, j, k, c, near_inter_k, Val(3))
                        gx = xix * df_n + etax * df_t1 + zetax * df_t2
                        gy = xiy * df_n + etay * df_t1 + zetay * df_t2
                        gz = xiz * df_n + etaz * df_t1 + zetaz * df_t2
                        if use_gg
                            ggx, ggy, ggz = if gg_buf !== nothing
                                _viscous_gg_face_read(gg_buf, iL, j, k, iR, j, k, iter)
                            else
                                _gg_face_var(
                                    iL, j, k, iR, j, k, c, Q,
                                    Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk, Vol,
                                )
                            end
                            gx, gy, gz = blend_tangential_gradient(gx, gy, gz, ggx, ggy, ggz, fnx, fny, fnz, local_gg_blend)
                        end
                        gn = gx * fnx + gy * fny + gz * fnz
                        divu, acc_x, acc_y, acc_z = _viscous_accum_stress(
                            iter, divu, acc_x, acc_y, acc_z, gx, gy, gz, gn, fnx, fny, fnz,
                        )
                    end
                else
                    @_gpu_nounroll for iter in Int32(1):Int32(4)
                        c = iter == Int32(1) ? Int32(6) : iter
                        df_n = _viscous_grad_face_dir(Q, i, j, k, c, use_high, nxp, tw_lo, tw_hi, Val(1))
                        if iter == Int32(1)
                            dT_dn = (xix * fnx + xiy * fny + xiz * fnz) * df_n
                            if !ot1
                                eta_dot_n = etax * fnx + etay * fny + etaz * fnz
                                if eta_dot_n != zero(FT)
                                    dT_dn += eta_dot_n * _viscous_grad_cell_avg_dir(Q, i, j, k, iR, j, k, c, near_inter_j, Val(2))
                                end
                            end
                            if !ot2
                                zeta_dot_n = zetax * fnx + zetay * fny + zetaz * fnz
                                if zeta_dot_n != zero(FT)
                                    dT_dn += zeta_dot_n * _viscous_grad_cell_avg_dir(Q, i, j, k, iR, j, k, c, near_inter_k, Val(3))
                                end
                            end
                            continue
                        end
                        df_t1 = _viscous_grad_cell_avg_dir(Q, i, j, k, iR, j, k, c, near_inter_j, Val(2))
                        df_t2 = _viscous_grad_cell_avg_dir(Q, i, j, k, iR, j, k, c, near_inter_k, Val(3))
                        gx = xix * df_n + etax * df_t1 + zetax * df_t2
                        gy = xiy * df_n + etay * df_t1 + zetay * df_t2
                        gz = xiz * df_n + etaz * df_t1 + zetaz * df_t2
                        gn = gx * fnx + gy * fny + gz * fnz
                        divu, acc_x, acc_y, acc_z = _viscous_accum_stress(
                            iter, divu, acc_x, acc_y, acc_z, gx, gy, gz, gn, fnx, fny, fnz,
                        )
                    end
                end
            end
            @inbounds begin
                wR = one(FT) - wL
                u_f = wL*Q[iL,j,k,2] + wR*Q[iR,j,k,2]
                v_f = wL*Q[iL,j,k,3] + wR*Q[iR,j,k,3]
                w_f = wL*Q[iL,j,k,4] + wR*Q[iR,j,k,4]
                T_f = _wall_face_temperature(wL*Q[iL,j,k,6] + wR*Q[iR,j,k,6], i, nxp, tw_lo, tw_hi)
            end
            mu = viscous && !resistive_only ? get_viscosity(T_f) : zero(FT)
            kappa = mu * Cp / Pr
            qn = -kappa * dT_dn
            c_div = (FT(2e0) / FT(3e0)) * divu
            fv_rhou = mu * (acc_x - c_div * fnx)
            fv_rhov = mu * (acc_y - c_div * fny)
            fv_rhow = mu * (acc_z - c_div * fnz)
            fv_E = (fv_rhou * u_f + fv_rhov * v_f + fv_rhow * w_f) - qn
        end
    else
        # Do not form 0*NaN when the viscous operator is disabled.  The CT
        # resistive path shares this kernel and may legitimately leave deep
        # hydrodynamic point ghosts outside its magnetic stencil contract.
        fv_rhou=zero(FT); fv_rhov=zero(FT); fv_rhow=zero(FT); fv_E=zero(FT)
    end
    @static if equation_type == :MHD
        if resistive_flux_active
            dBxdxi = structured_resistive_grad_face(Q,background_cell,i,j,k,7,1,1,0,0,use_high)
            dBydxi = structured_resistive_grad_face(Q,background_cell,i,j,k,8,2,1,0,0,use_high)
            dBzdxi = structured_resistive_grad_face(Q,background_cell,i,j,k,9,3,1,0,0,use_high)

            if near_inter_j
                dBxdetaL=structured_resistive_grad_cell2(Q,background_cell,iL,j,k,7,1,0,1,0);dBxdetaR=structured_resistive_grad_cell2(Q,background_cell,iR,j,k,7,1,0,1,0);dBxdeta=FT(0.5)*(dBxdetaL+dBxdetaR)
                dBydetaL=structured_resistive_grad_cell2(Q,background_cell,iL,j,k,8,2,0,1,0);dBydetaR=structured_resistive_grad_cell2(Q,background_cell,iR,j,k,8,2,0,1,0);dBydeta=FT(0.5)*(dBydetaL+dBydetaR)
                dBzdetaL=structured_resistive_grad_cell2(Q,background_cell,iL,j,k,9,3,0,1,0);dBzdetaR=structured_resistive_grad_cell2(Q,background_cell,iR,j,k,9,3,0,1,0);dBzdeta=FT(0.5)*(dBzdetaL+dBzdetaR)
            else
                dBxdetaL=structured_resistive_grad_cell(Q,background_cell,iL,j,k,7,1,0,1,0);dBxdetaR=structured_resistive_grad_cell(Q,background_cell,iR,j,k,7,1,0,1,0);dBxdeta=FT(0.5)*(dBxdetaL+dBxdetaR)
                dBydetaL=structured_resistive_grad_cell(Q,background_cell,iL,j,k,8,2,0,1,0);dBydetaR=structured_resistive_grad_cell(Q,background_cell,iR,j,k,8,2,0,1,0);dBydeta=FT(0.5)*(dBydetaL+dBydetaR)
                dBzdetaL=structured_resistive_grad_cell(Q,background_cell,iL,j,k,9,3,0,1,0);dBzdetaR=structured_resistive_grad_cell(Q,background_cell,iR,j,k,9,3,0,1,0);dBzdeta=FT(0.5)*(dBzdetaL+dBzdetaR)
            end
            if near_inter_k
                dBxdzetaL=structured_resistive_grad_cell2(Q,background_cell,iL,j,k,7,1,0,0,1);dBxdzetaR=structured_resistive_grad_cell2(Q,background_cell,iR,j,k,7,1,0,0,1);dBxdzeta=FT(0.5)*(dBxdzetaL+dBxdzetaR)
                dBydzetaL=structured_resistive_grad_cell2(Q,background_cell,iL,j,k,8,2,0,0,1);dBydzetaR=structured_resistive_grad_cell2(Q,background_cell,iR,j,k,8,2,0,0,1);dBydzeta=FT(0.5)*(dBydzetaL+dBydzetaR)
                dBzdzetaL=structured_resistive_grad_cell2(Q,background_cell,iL,j,k,9,3,0,0,1);dBzdzetaR=structured_resistive_grad_cell2(Q,background_cell,iR,j,k,9,3,0,0,1);dBzdzeta=FT(0.5)*(dBzdzetaL+dBzdzetaR)
            else
                dBxdzetaL=structured_resistive_grad_cell(Q,background_cell,iL,j,k,7,1,0,0,1);dBxdzetaR=structured_resistive_grad_cell(Q,background_cell,iR,j,k,7,1,0,0,1);dBxdzeta=FT(0.5)*(dBxdzetaL+dBxdzetaR)
                dBydzetaL=structured_resistive_grad_cell(Q,background_cell,iL,j,k,8,2,0,0,1);dBydzetaR=structured_resistive_grad_cell(Q,background_cell,iR,j,k,8,2,0,0,1);dBydzeta=FT(0.5)*(dBydzetaL+dBydzetaR)
                dBzdzetaL=structured_resistive_grad_cell(Q,background_cell,iL,j,k,9,3,0,0,1);dBzdzetaR=structured_resistive_grad_cell(Q,background_cell,iR,j,k,9,3,0,0,1);dBzdzeta=FT(0.5)*(dBzdzetaL+dBzdzetaR)
            end
            dBxdx = xix*dBxdxi + etax*dBxdeta + zetax*dBxdzeta; dBxdy = xiy*dBxdxi + etay*dBxdeta + zetay*dBxdzeta; dBxdz = xiz*dBxdxi + etaz*dBxdeta + zetaz*dBxdzeta
            dBydx = xix*dBydxi + etax*dBydeta + zetax*dBydzeta; dBydy = xiy*dBydxi + etay*dBydeta + zetay*dBydzeta; dBydz = xiz*dBydxi + etaz*dBydeta + zetaz*dBydzeta
            dBzdx = xix*dBzdxi + etax*dBzdeta + zetax*dBzdzeta; dBzdy = xiy*dBzdxi + etay*dBzdeta + zetay*dBzdzeta; dBzdz = xiz*dBzdxi + etaz*dBzdeta + zetaz*dBzdzeta

            Jx = dBzdy - dBydz
            Jy = dBxdz - dBzdx
            Jz = dBydx - dBxdy

            fres_Bx = η_mhd * (Jy * fnz - Jz * fny)
            fres_By = η_mhd * (Jz * fnx - Jx * fnz)
            fres_Bz = η_mhd * (Jx * fny - Jy * fnx)
            @inbounds begin
                wR = one(FT) - wL
                Bx_f = wL*Q[iL,j,k,7] + wR*Q[iR,j,k,7]
                By_f = wL*Q[iL,j,k,8] + wR*Q[iR,j,k,8]
                Bz_f = wL*Q[iL,j,k,9] + wR*Q[iR,j,k,9]
            end
            fres_E  = (fres_Bx * Bx_f + fres_By * By_f + fres_Bz * Bz_f) *
                      INV_MU0_SI
        end
    end
    @static if equation_type == :MHD
        if resistive_flux_active && !ct_mode
            fv_E += fres_E
        end
    end
    tangential_halo = STRUCTURED_FLUX_TANGENTIAL_HALO
    fi = i-NG+1
    fj = j-NG+tangential_halo
    fk = k-NG+tangential_halo
    @inbounds begin
        area = Areai[i+1,j,k]
        Fv_x[fi,fj,fk,1]=FT(0e0); Fv_x[fi,fj,fk,2]=fv_rhou*area
        Fv_x[fi,fj,fk,3]=fv_rhov*area; Fv_x[fi,fj,fk,4]=fv_rhow*area; Fv_x[fi,fj,fk,5]=fv_E*area
        @static if equation_type == :MHD
            Fv_x[fi,fj,fk,6] = resistive_flux_active ? fres_Bx * area : zero(FT)
            Fv_x[fi,fj,fk,7] = resistive_flux_active ? fres_By * area : zero(FT)
            Fv_x[fi,fj,fk,8] = resistive_flux_active ? fres_Bz * area : zero(FT)
            Fv_x[fi,fj,fk,9] = zero(FT)
        end
    end
    return
end


function viscous_flux_j(Q, Fv_y,
        Areai, Areaj, Areak,
        nxi, nyi, nzi, nxj, nyj, nzj, nxk, nyk, nzk,
        Vol, nxp, nyp, nzp, is_inter, resistive_only, background_cell,
        wall_Tw::NTuple{6, FT}=ntuple(_ -> zero(FT), Val(6)),
        i0::Int32=Int32(0), j0::Int32=Int32(0), k0::Int32=Int32(0),
        gg_buf=nothing, dx_lin::Int32=Int32(0), dy_lin::Int32=Int32(0), dz_lin::Int32=Int32(0),
        all_full_gg_val::Val{ALL_FULL_GG}=Val(false),
        ortho_val::Val{ORTHO}=Val(false),
        unif_val::Val{UNIF_N}=Val(false)) where {ALL_FULL_GG, ORTHO, UNIF_N}
    ok_coord, i, j, k = _viscous_thread_coords(i0, j0, k0, dx_lin, dy_lin, dz_lin)
    ok_coord || return
    @static if ct_mode
        i_lo = NG; i_hi = nxp+NG+1
        k_lo = NG; k_hi = nzp+NG+1
    else
        i_lo = NG+1; i_hi = nxp+NG
        k_lo = NG+1; k_hi = nzp+NG
    end
    if i > i_hi || j > nyp+NG || k > k_hi || i < i_lo || j < NG || k < k_lo
        return
    end
    tw_lo = UNIF_N ? zero(FT) : wall_Tw[3]
    tw_hi = UNIF_N ? zero(FT) : wall_Tw[4]
    jL = j; jR = j + Int32(1)
    ot1 = _viscous_ortho_t1(ortho_val)
    ot2 = _viscous_ortho_t2(ortho_val)
    resistive_tensors = @static if equation_type == :MHD && resistive
        true
    else
        false
    end
    if !ALL_FULL_GG || resistive_tensors
        near_inter_i = (is_inter[1] && i <= NG + 2) || (is_inter[2] && i >= nxp + NG - 1)
        near_inter_k = (is_inter[5] && k <= NG + 2) || (is_inter[6] && k >= nzp + NG - 1)
    else
        near_inter_i = false
        near_inter_k = false
    end
    @inbounds begin
        _area_setup = Areaj[i,j+1,k]; fnx = nxj[i,j+1,k]; fny = nyj[i,j+1,k]; fnz = nzj[i,j+1,k]
        if UNIF_N
            use_high = viscous_order != 2
            metric_scale = one(FT)
            wL = FT(0.5)
            Vf_inv = Vol[i,jL,k]
        else
            use_high, metric_scale, wL, _ = _viscous_face_norm_j(
                Areaj, Vol, _area_setup, Int(i), Int(j), Int(k), tw_lo, tw_hi, Int(nyp),
            )
            Vf_inv = _viscous_face_vf_inv(Vol[i,jL,k], Vol[i,jR,k], j, Int(nyp), tw_lo, tw_hi)
        end
        Vf_inv_norm = Vf_inv * metric_scale
        if !ALL_FULL_GG || resistive_tensors
            xix = FT(0.25) * (nxi[i,jL,k]*Areai[i,jL,k] + nxi[i+1,jL,k]*Areai[i+1,jL,k] + nxi[i,jR,k]*Areai[i,jR,k] + nxi[i+1,jR,k]*Areai[i+1,jR,k]) * Vf_inv
            xiy = FT(0.25) * (nyi[i,jL,k]*Areai[i,jL,k] + nyi[i+1,jL,k]*Areai[i+1,jL,k] + nyi[i,jR,k]*Areai[i,jR,k] + nyi[i+1,jR,k]*Areai[i+1,jR,k]) * Vf_inv
            xiz = FT(0.25) * (nzi[i,jL,k]*Areai[i,jL,k] + nzi[i+1,jL,k]*Areai[i+1,jL,k] + nzi[i,jR,k]*Areai[i,jR,k] + nzi[i+1,jR,k]*Areai[i+1,jR,k]) * Vf_inv
            etax = fnx * _area_setup * Vf_inv_norm
            etay = fny * _area_setup * Vf_inv_norm
            etaz = fnz * _area_setup * Vf_inv_norm
            zetax = FT(0.25) * (nxk[i,jL,k]*Areak[i,jL,k] + nxk[i,jL,k+1]*Areak[i,jL,k+1] + nxk[i,jR,k]*Areak[i,jR,k] + nxk[i,jR,k+1]*Areak[i,jR,k+1]) * Vf_inv
            zetay = FT(0.25) * (nyk[i,jL,k]*Areak[i,jL,k] + nyk[i,jL,k+1]*Areak[i,jL,k+1] + nyk[i,jR,k]*Areak[i,jR,k] + nyk[i,jR,k+1]*Areak[i,jR,k+1]) * Vf_inv
            zetaz = FT(0.25) * (nzk[i,jL,k]*Areak[i,jL,k] + nzk[i,jL,k+1]*Areak[i,jL,k+1] + nzk[i,jR,k]*Areak[i,jR,k] + nzk[i,jR,k+1]*Areak[i,jR,k+1]) * Vf_inv
        else
            xi_dot_n = ot1 ? zero(FT) : _viscous_cross_dot4(
                Areai, nxi, nyi, nzi, fnx, fny, fnz,
                i, jL, k, i+Int32(1), jL, k, i, jR, k, i+Int32(1), jR, k,
            ) * FT(0.25) * Vf_inv
            eta_dot_n = (fnx * fnx + fny * fny + fnz * fnz) * _area_setup * Vf_inv_norm
            zeta_dot_n = ot2 ? zero(FT) : _viscous_cross_dot4(
                Areak, nxk, nyk, nzk, fnx, fny, fnz,
                i, jL, k, i, jL, k+Int32(1), i, jR, k, i, jR, k+Int32(1),
            ) * FT(0.25) * Vf_inv
        end
    end
    resistive_flux_active = resistive &&
        (ct_resistive_main_explicit || resistive_only)
    if viscous && !resistive_only
        if ALL_FULL_GG
            fv_rhou, fv_rhov, fv_rhow, fv_E = _viscous_eval_all_full_gg_flux(
                Q, gg_buf,
                Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk, Vol,
                i, j, k, nyp, use_high, wL, tw_lo, tw_hi, fnx, fny, fnz,
                eta_dot_n, xi_dot_n, zeta_dot_n, Val(2),
                _viscous_ortho_t1_val(ortho_val), _viscous_ortho_t2_val(ortho_val),
            )
        else
            dT_dn = zero(FT)
            divu = zero(FT)
            acc_x = zero(FT)
            acc_y = zero(FT)
            acc_z = zero(FT)
            @static if @isdefined(gg_blend) && gg_blend == one(FT)
                tangential_halo = i < NG+1 || i > nxp+NG || k < NG+1 || k > nzp+NG
                has_full_gg = !(near_inter_i || near_inter_k || tangential_halo)
                @_gpu_nounroll for iter in Int32(1):Int32(4)
                    c = iter == Int32(1) ? Int32(6) : iter
                    df_n = _viscous_grad_face_dir(Q, i, j, k, c, use_high, nyp, tw_lo, tw_hi, Val(2))
                    if iter == Int32(1) || has_full_gg
                        eta_dot_n = etax * fnx + etay * fny + etaz * fnz
                        dn = eta_dot_n * df_n
                        if !ot1
                            xi_dot_n = xix * fnx + xiy * fny + xiz * fnz
                            if xi_dot_n != zero(FT)
                                dn += xi_dot_n * _viscous_grad_cell_avg_dir(Q, i, j, k, i, jR, k, c, near_inter_i, Val(1))
                            end
                        end
                        if !ot2
                            zeta_dot_n = zetax * fnx + zetay * fny + zetaz * fnz
                            if zeta_dot_n != zero(FT)
                                dn += zeta_dot_n * _viscous_grad_cell_avg_dir(Q, i, j, k, i, jR, k, c, near_inter_k, Val(3))
                            end
                        end
                        if iter == Int32(1)
                            dT_dn = dn
                            continue
                        end
                        ggx, ggy, ggz = if gg_buf !== nothing
                            _viscous_gg_face_read(gg_buf, i, jL, k, i, jR, k, iter)
                        else
                            _gg_face_var(
                                i, jL, k, i, jR, k, c, Q,
                                Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk, Vol,
                            )
                        end
                        corr = dn - (ggx * fnx + ggy * fny + ggz * fnz)
                        gx = ggx + corr * fnx
                        gy = ggy + corr * fny
                        gz = ggz + corr * fnz
                        gn = dn
                    else
                        df_t1 = _viscous_grad_cell_avg_dir(Q, i, j, k, i, jR, k, c, near_inter_i, Val(1))
                        df_t2 = _viscous_grad_cell_avg_dir(Q, i, j, k, i, jR, k, c, near_inter_k, Val(3))
                        gx = xix * df_t1 + etax * df_n + zetax * df_t2
                        gy = xiy * df_t1 + etay * df_n + zetay * df_t2
                        gz = xiz * df_t1 + etaz * df_n + zetaz * df_t2
                        gn = gx * fnx + gy * fny + gz * fnz
                    end
                    divu, acc_x, acc_y, acc_z = _viscous_accum_stress(
                        iter, divu, acc_x, acc_y, acc_z, gx, gy, gz, gn, fnx, fny, fnz,
                    )
                end
            else
                @static if @isdefined(gg_blend) && gg_blend > zero(FT)
                    tangential_halo = i < NG+1 || i > nxp+NG || k < NG+1 || k > nzp+NG
                    local_gg_blend = (near_inter_i || near_inter_k || tangential_halo) ? zero(FT) : gg_blend
                    use_gg = local_gg_blend > zero(FT)
                    @_gpu_nounroll for iter in Int32(1):Int32(4)
                        c = iter == Int32(1) ? Int32(6) : iter
                        df_n = _viscous_grad_face_dir(Q, i, j, k, c, use_high, nyp, tw_lo, tw_hi, Val(2))
                        if iter == Int32(1)
                            dT_dn = (etax * fnx + etay * fny + etaz * fnz) * df_n
                            if !ot1
                                xi_dot_n = xix * fnx + xiy * fny + xiz * fnz
                                if xi_dot_n != zero(FT)
                                    dT_dn += xi_dot_n * _viscous_grad_cell_avg_dir(Q, i, j, k, i, jR, k, c, near_inter_i, Val(1))
                                end
                            end
                            if !ot2
                                zeta_dot_n = zetax * fnx + zetay * fny + zetaz * fnz
                                if zeta_dot_n != zero(FT)
                                    dT_dn += zeta_dot_n * _viscous_grad_cell_avg_dir(Q, i, j, k, i, jR, k, c, near_inter_k, Val(3))
                                end
                            end
                            continue
                        end
                        df_t1 = _viscous_grad_cell_avg_dir(Q, i, j, k, i, jR, k, c, near_inter_i, Val(1))
                        df_t2 = _viscous_grad_cell_avg_dir(Q, i, j, k, i, jR, k, c, near_inter_k, Val(3))
                        gx = xix * df_t1 + etax * df_n + zetax * df_t2
                        gy = xiy * df_t1 + etay * df_n + zetay * df_t2
                        gz = xiz * df_t1 + etaz * df_n + zetaz * df_t2
                        if use_gg
                            ggx, ggy, ggz = if gg_buf !== nothing
                                _viscous_gg_face_read(gg_buf, i, jL, k, i, jR, k, iter)
                            else
                                _gg_face_var(
                                    i, jL, k, i, jR, k, c, Q,
                                    Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk, Vol,
                                )
                            end
                            gx, gy, gz = blend_tangential_gradient(gx, gy, gz, ggx, ggy, ggz, fnx, fny, fnz, local_gg_blend)
                        end
                        gn = gx * fnx + gy * fny + gz * fnz
                        divu, acc_x, acc_y, acc_z = _viscous_accum_stress(
                            iter, divu, acc_x, acc_y, acc_z, gx, gy, gz, gn, fnx, fny, fnz,
                        )
                    end
                else
                    @_gpu_nounroll for iter in Int32(1):Int32(4)
                        c = iter == Int32(1) ? Int32(6) : iter
                        df_n = _viscous_grad_face_dir(Q, i, j, k, c, use_high, nyp, tw_lo, tw_hi, Val(2))
                        if iter == Int32(1)
                            dT_dn = (etax * fnx + etay * fny + etaz * fnz) * df_n
                            if !ot1
                                xi_dot_n = xix * fnx + xiy * fny + xiz * fnz
                                if xi_dot_n != zero(FT)
                                    dT_dn += xi_dot_n * _viscous_grad_cell_avg_dir(Q, i, j, k, i, jR, k, c, near_inter_i, Val(1))
                                end
                            end
                            if !ot2
                                zeta_dot_n = zetax * fnx + zetay * fny + zetaz * fnz
                                if zeta_dot_n != zero(FT)
                                    dT_dn += zeta_dot_n * _viscous_grad_cell_avg_dir(Q, i, j, k, i, jR, k, c, near_inter_k, Val(3))
                                end
                            end
                            continue
                        end
                        df_t1 = _viscous_grad_cell_avg_dir(Q, i, j, k, i, jR, k, c, near_inter_i, Val(1))
                        df_t2 = _viscous_grad_cell_avg_dir(Q, i, j, k, i, jR, k, c, near_inter_k, Val(3))
                        gx = xix * df_t1 + etax * df_n + zetax * df_t2
                        gy = xiy * df_t1 + etay * df_n + zetay * df_t2
                        gz = xiz * df_t1 + etaz * df_n + zetaz * df_t2
                        gn = gx * fnx + gy * fny + gz * fnz
                        divu, acc_x, acc_y, acc_z = _viscous_accum_stress(
                            iter, divu, acc_x, acc_y, acc_z, gx, gy, gz, gn, fnx, fny, fnz,
                        )
                    end
                end
            end
            @inbounds begin
                wR = one(FT) - wL
                u_f = wL*Q[i,jL,k,2] + wR*Q[i,jR,k,2]
                v_f = wL*Q[i,jL,k,3] + wR*Q[i,jR,k,3]
                w_f = wL*Q[i,jL,k,4] + wR*Q[i,jR,k,4]
                T_f = _wall_face_temperature(wL*Q[i,jL,k,6] + wR*Q[i,jR,k,6], j, nyp, tw_lo, tw_hi)
            end
            mu = viscous && !resistive_only ? get_viscosity(T_f) : zero(FT)
            kappa = mu * Cp / Pr
            qn = -kappa * dT_dn
            c_div = (FT(2e0) / FT(3e0)) * divu
            fv_rhou = mu * (acc_x - c_div * fnx)
            fv_rhov = mu * (acc_y - c_div * fny)
            fv_rhow = mu * (acc_z - c_div * fnz)
            fv_E = (fv_rhou * u_f + fv_rhov * v_f + fv_rhow * w_f) - qn
        end
    else
        fv_rhou=zero(FT); fv_rhov=zero(FT); fv_rhow=zero(FT); fv_E=zero(FT)
    end
    @static if equation_type == :MHD
        if resistive_flux_active
            dBxdeta = structured_resistive_grad_face(Q,background_cell,i,j,k,7,1,0,1,0,use_high)
            dBydeta = structured_resistive_grad_face(Q,background_cell,i,j,k,8,2,0,1,0,use_high)
            dBzdeta = structured_resistive_grad_face(Q,background_cell,i,j,k,9,3,0,1,0,use_high)

            if near_inter_i
                dBxdxiL=structured_resistive_grad_cell2(Q,background_cell,i,jL,k,7,1,1,0,0);dBxdxiR=structured_resistive_grad_cell2(Q,background_cell,i,jR,k,7,1,1,0,0);dBxdxi=FT(0.5)*(dBxdxiL+dBxdxiR)
                dBydxiL=structured_resistive_grad_cell2(Q,background_cell,i,jL,k,8,2,1,0,0);dBydxiR=structured_resistive_grad_cell2(Q,background_cell,i,jR,k,8,2,1,0,0);dBydxi=FT(0.5)*(dBydxiL+dBydxiR)
                dBzdxiL=structured_resistive_grad_cell2(Q,background_cell,i,jL,k,9,3,1,0,0);dBzdxiR=structured_resistive_grad_cell2(Q,background_cell,i,jR,k,9,3,1,0,0);dBzdxi=FT(0.5)*(dBzdxiL+dBzdxiR)
            else
                dBxdxiL=structured_resistive_grad_cell(Q,background_cell,i,jL,k,7,1,1,0,0);dBxdxiR=structured_resistive_grad_cell(Q,background_cell,i,jR,k,7,1,1,0,0);dBxdxi=FT(0.5)*(dBxdxiL+dBxdxiR)
                dBydxiL=structured_resistive_grad_cell(Q,background_cell,i,jL,k,8,2,1,0,0);dBydxiR=structured_resistive_grad_cell(Q,background_cell,i,jR,k,8,2,1,0,0);dBydxi=FT(0.5)*(dBydxiL+dBydxiR)
                dBzdxiL=structured_resistive_grad_cell(Q,background_cell,i,jL,k,9,3,1,0,0);dBzdxiR=structured_resistive_grad_cell(Q,background_cell,i,jR,k,9,3,1,0,0);dBzdxi=FT(0.5)*(dBzdxiL+dBzdxiR)
            end
            if near_inter_k
                dBxdzetaL=structured_resistive_grad_cell2(Q,background_cell,i,jL,k,7,1,0,0,1);dBxdzetaR=structured_resistive_grad_cell2(Q,background_cell,i,jR,k,7,1,0,0,1);dBxdzeta=FT(0.5)*(dBxdzetaL+dBxdzetaR)
                dBydzetaL=structured_resistive_grad_cell2(Q,background_cell,i,jL,k,8,2,0,0,1);dBydzetaR=structured_resistive_grad_cell2(Q,background_cell,i,jR,k,8,2,0,0,1);dBydzeta=FT(0.5)*(dBydzetaL+dBydzetaR)
                dBzdzetaL=structured_resistive_grad_cell2(Q,background_cell,i,jL,k,9,3,0,0,1);dBzdzetaR=structured_resistive_grad_cell2(Q,background_cell,i,jR,k,9,3,0,0,1);dBzdzeta=FT(0.5)*(dBzdzetaL+dBzdzetaR)
            else
                dBxdzetaL=structured_resistive_grad_cell(Q,background_cell,i,jL,k,7,1,0,0,1);dBxdzetaR=structured_resistive_grad_cell(Q,background_cell,i,jR,k,7,1,0,0,1);dBxdzeta=FT(0.5)*(dBxdzetaL+dBxdzetaR)
                dBydzetaL=structured_resistive_grad_cell(Q,background_cell,i,jL,k,8,2,0,0,1);dBydzetaR=structured_resistive_grad_cell(Q,background_cell,i,jR,k,8,2,0,0,1);dBydzeta=FT(0.5)*(dBydzetaL+dBydzetaR)
                dBzdzetaL=structured_resistive_grad_cell(Q,background_cell,i,jL,k,9,3,0,0,1);dBzdzetaR=structured_resistive_grad_cell(Q,background_cell,i,jR,k,9,3,0,0,1);dBzdzeta=FT(0.5)*(dBzdzetaL+dBzdzetaR)
            end
            dBxdx = xix*dBxdxi + etax*dBxdeta + zetax*dBxdzeta; dBxdy = xiy*dBxdxi + etay*dBxdeta + zetay*dBxdzeta; dBxdz = xiz*dBxdxi + etaz*dBxdeta + zetaz*dBxdzeta
            dBydx = xix*dBydxi + etax*dBydeta + zetax*dBydzeta; dBydy = xiy*dBydxi + etay*dBydeta + zetay*dBydzeta; dBydz = xiz*dBydxi + etaz*dBydeta + zetaz*dBydzeta
            dBzdx = xix*dBzdxi + etax*dBzdeta + zetax*dBzdzeta; dBzdy = xiy*dBzdxi + etay*dBzdeta + zetay*dBzdzeta; dBzdz = xiz*dBzdxi + etaz*dBzdeta + zetaz*dBzdzeta

            Jx = dBzdy - dBydz
            Jy = dBxdz - dBzdx
            Jz = dBydx - dBxdy

            fres_Bx = η_mhd * (Jy * fnz - Jz * fny)
            fres_By = η_mhd * (Jz * fnx - Jx * fnz)
            fres_Bz = η_mhd * (Jx * fny - Jy * fnx)
            @inbounds begin
                wR = one(FT) - wL
                Bx_f = wL*Q[i,jL,k,7] + wR*Q[i,jR,k,7]
                By_f = wL*Q[i,jL,k,8] + wR*Q[i,jR,k,8]
                Bz_f = wL*Q[i,jL,k,9] + wR*Q[i,jR,k,9]
            end
            fres_E  = (fres_Bx * Bx_f + fres_By * By_f + fres_Bz * Bz_f) *
                      INV_MU0_SI
        end
    end
    @static if equation_type == :MHD
        if resistive_flux_active && !ct_mode
            fv_E += fres_E
        end
    end
    tangential_halo = STRUCTURED_FLUX_TANGENTIAL_HALO
    fi = i-NG+tangential_halo
    fj = j-NG+1
    fk = k-NG+tangential_halo
    @inbounds begin
        area = Areaj[i,j+1,k]
        Fv_y[fi,fj,fk,1]=FT(0e0); Fv_y[fi,fj,fk,2]=fv_rhou*area
        Fv_y[fi,fj,fk,3]=fv_rhov*area; Fv_y[fi,fj,fk,4]=fv_rhow*area; Fv_y[fi,fj,fk,5]=fv_E*area
        @static if equation_type == :MHD
            Fv_y[fi,fj,fk,6] = resistive_flux_active ? fres_Bx * area : zero(FT)
            Fv_y[fi,fj,fk,7] = resistive_flux_active ? fres_By * area : zero(FT)
            Fv_y[fi,fj,fk,8] = resistive_flux_active ? fres_Bz * area : zero(FT)
            Fv_y[fi,fj,fk,9] = zero(FT)
        end
    end
    return
end


function viscous_flux_k(Q, Fv_z,
        Areai, Areaj, Areak,
        nxi, nyi, nzi, nxj, nyj, nzj, nxk, nyk, nzk,
        Vol, nxp, nyp, nzp, is_inter, resistive_only, background_cell,
        wall_Tw::NTuple{6, FT}=ntuple(_ -> zero(FT), Val(6)),
        i0::Int32=Int32(0), j0::Int32=Int32(0), k0::Int32=Int32(0),
        gg_buf=nothing, dx_lin::Int32=Int32(0), dy_lin::Int32=Int32(0), dz_lin::Int32=Int32(0),
        all_full_gg_val::Val{ALL_FULL_GG}=Val(false),
        ortho_val::Val{ORTHO}=Val(false),
        unif_val::Val{UNIF_N}=Val(false)) where {ALL_FULL_GG, ORTHO, UNIF_N}
    ok_coord, i, j, k = _viscous_thread_coords(i0, j0, k0, dx_lin, dy_lin, dz_lin)
    ok_coord || return
    @static if ct_mode
        i_lo = NG; i_hi = nxp+NG+1
        j_lo = NG; j_hi = nyp+NG+1
    else
        i_lo = NG+1; i_hi = nxp+NG
        j_lo = NG+1; j_hi = nyp+NG
    end
    if i > i_hi || j > j_hi || k > nzp+NG || i < i_lo || j < j_lo || k < NG
        return
    end
    tw_lo = UNIF_N ? zero(FT) : wall_Tw[5]
    tw_hi = UNIF_N ? zero(FT) : wall_Tw[6]
    kL = k; kR = k + Int32(1)
    ot1 = _viscous_ortho_t1(ortho_val)
    ot2 = _viscous_ortho_t2(ortho_val)
    resistive_tensors = @static if equation_type == :MHD && resistive
        true
    else
        false
    end
    if !ALL_FULL_GG || resistive_tensors
        near_inter_i = (is_inter[1] && i <= NG + 2) || (is_inter[2] && i >= nxp + NG - 1)
        near_inter_j = (is_inter[3] && j <= NG + 2) || (is_inter[4] && j >= nyp + NG - 1)
    else
        near_inter_i = false
        near_inter_j = false
    end
    @inbounds begin
        _area_setup = Areak[i,j,k+1]; fnx = nxk[i,j,k+1]; fny = nyk[i,j,k+1]; fnz = nzk[i,j,k+1]
        if UNIF_N
            use_high = viscous_order != 2
            metric_scale = one(FT)
            wL = FT(0.5)
            Vf_inv = Vol[i,j,kL]
        else
            use_high, metric_scale, wL, _ = _viscous_face_norm_k(
                Areak, Vol, _area_setup, Int(i), Int(j), Int(k), tw_lo, tw_hi, Int(nzp),
            )
            Vf_inv = _viscous_face_vf_inv(Vol[i,j,kL], Vol[i,j,kR], k, Int(nzp), tw_lo, tw_hi)
        end
        Vf_inv_norm = Vf_inv * metric_scale
        if !ALL_FULL_GG || resistive_tensors
            xix = FT(0.25) * (nxi[i,j,kL]*Areai[i,j,kL] + nxi[i+1,j,kL]*Areai[i+1,j,kL] + nxi[i,j,kR]*Areai[i,j,kR] + nxi[i+1,j,kR]*Areai[i+1,j,kR]) * Vf_inv
            xiy = FT(0.25) * (nyi[i,j,kL]*Areai[i,j,kL] + nyi[i+1,j,kL]*Areai[i+1,j,kL] + nyi[i,j,kR]*Areai[i,j,kR] + nyi[i+1,j,kR]*Areai[i+1,j,kR]) * Vf_inv
            xiz = FT(0.25) * (nzi[i,j,kL]*Areai[i,j,kL] + nzi[i+1,j,kL]*Areai[i+1,j,kL] + nzi[i,j,kR]*Areai[i,j,kR] + nzi[i+1,j,kR]*Areai[i+1,j,kR]) * Vf_inv
            etax = FT(0.25) * (nxj[i,j,kL]*Areaj[i,j,kL] + nxj[i,j+1,kL]*Areaj[i,j+1,kL] + nxj[i,j,kR]*Areaj[i,j,kR] + nxj[i,j+1,kR]*Areaj[i,j+1,kR]) * Vf_inv
            etay = FT(0.25) * (nyj[i,j,kL]*Areaj[i,j,kL] + nyj[i,j+1,kL]*Areaj[i,j+1,kL] + nyj[i,j,kR]*Areaj[i,j,kR] + nyj[i,j+1,kR]*Areaj[i,j+1,kR]) * Vf_inv
            etaz = FT(0.25) * (nzj[i,j,kL]*Areaj[i,j,kL] + nzj[i,j+1,kL]*Areaj[i,j+1,kL] + nzj[i,j,kR]*Areaj[i,j,kR] + nzj[i,j+1,kR]*Areaj[i,j+1,kR]) * Vf_inv
            zetax = fnx * _area_setup * Vf_inv_norm
            zetay = fny * _area_setup * Vf_inv_norm
            zetaz = fnz * _area_setup * Vf_inv_norm
        else
            xi_dot_n = ot1 ? zero(FT) : _viscous_cross_dot4(
                Areai, nxi, nyi, nzi, fnx, fny, fnz,
                i, j, kL, i+Int32(1), j, kL, i, j, kR, i+Int32(1), j, kR,
            ) * FT(0.25) * Vf_inv
            eta_dot_n = ot2 ? zero(FT) : _viscous_cross_dot4(
                Areaj, nxj, nyj, nzj, fnx, fny, fnz,
                i, j, kL, i, j+Int32(1), kL, i, j, kR, i, j+Int32(1), kR,
            ) * FT(0.25) * Vf_inv
            zeta_dot_n = (fnx * fnx + fny * fny + fnz * fnz) * _area_setup * Vf_inv_norm
        end
    end
    resistive_flux_active = resistive &&
        (ct_resistive_main_explicit || resistive_only)
    if viscous && !resistive_only
        if ALL_FULL_GG
            fv_rhou, fv_rhov, fv_rhow, fv_E = _viscous_eval_all_full_gg_flux(
                Q, gg_buf,
                Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk, Vol,
                i, j, k, nzp, use_high, wL, tw_lo, tw_hi, fnx, fny, fnz,
                zeta_dot_n, xi_dot_n, eta_dot_n, Val(3),
                _viscous_ortho_t1_val(ortho_val), _viscous_ortho_t2_val(ortho_val),
            )
        else
            dT_dn = zero(FT)
            divu = zero(FT)
            acc_x = zero(FT)
            acc_y = zero(FT)
            acc_z = zero(FT)
            @static if @isdefined(gg_blend) && gg_blend == one(FT)
                tangential_halo = i < NG+1 || i > nxp+NG || j < NG+1 || j > nyp+NG
                has_full_gg = !(near_inter_i || near_inter_j || tangential_halo)
                @_gpu_nounroll for iter in Int32(1):Int32(4)
                    c = iter == Int32(1) ? Int32(6) : iter
                    df_n = _viscous_grad_face_dir(Q, i, j, k, c, use_high, nzp, tw_lo, tw_hi, Val(3))
                    if iter == Int32(1) || has_full_gg
                        zeta_dot_n = zetax * fnx + zetay * fny + zetaz * fnz
                        dn = zeta_dot_n * df_n
                        if !ot1
                            xi_dot_n = xix * fnx + xiy * fny + xiz * fnz
                            if xi_dot_n != zero(FT)
                                dn += xi_dot_n * _viscous_grad_cell_avg_dir(Q, i, j, k, i, j, kR, c, near_inter_i, Val(1))
                            end
                        end
                        if !ot2
                            eta_dot_n = etax * fnx + etay * fny + etaz * fnz
                            if eta_dot_n != zero(FT)
                                dn += eta_dot_n * _viscous_grad_cell_avg_dir(Q, i, j, k, i, j, kR, c, near_inter_j, Val(2))
                            end
                        end
                        if iter == Int32(1)
                            dT_dn = dn
                            continue
                        end
                        ggx, ggy, ggz = if gg_buf !== nothing
                            _viscous_gg_face_read(gg_buf, i, j, kL, i, j, kR, iter)
                        else
                            _gg_face_var(
                                i, j, kL, i, j, kR, c, Q,
                                Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk, Vol,
                            )
                        end
                        corr = dn - (ggx * fnx + ggy * fny + ggz * fnz)
                        gx = ggx + corr * fnx
                        gy = ggy + corr * fny
                        gz = ggz + corr * fnz
                        gn = dn
                    else
                        df_t1 = _viscous_grad_cell_avg_dir(Q, i, j, k, i, j, kR, c, near_inter_i, Val(1))
                        df_t2 = _viscous_grad_cell_avg_dir(Q, i, j, k, i, j, kR, c, near_inter_j, Val(2))
                        gx = xix * df_t1 + etax * df_t2 + zetax * df_n
                        gy = xiy * df_t1 + etay * df_t2 + zetay * df_n
                        gz = xiz * df_t1 + etaz * df_t2 + zetaz * df_n
                        gn = gx * fnx + gy * fny + gz * fnz
                    end
                    divu, acc_x, acc_y, acc_z = _viscous_accum_stress(
                        iter, divu, acc_x, acc_y, acc_z, gx, gy, gz, gn, fnx, fny, fnz,
                    )
                end
            else
                @static if @isdefined(gg_blend) && gg_blend > zero(FT)
                    tangential_halo = i < NG+1 || i > nxp+NG || j < NG+1 || j > nyp+NG
                    local_gg_blend = (near_inter_i || near_inter_j || tangential_halo) ? zero(FT) : gg_blend
                    use_gg = local_gg_blend > zero(FT)
                    @_gpu_nounroll for iter in Int32(1):Int32(4)
                        c = iter == Int32(1) ? Int32(6) : iter
                        df_n = _viscous_grad_face_dir(Q, i, j, k, c, use_high, nzp, tw_lo, tw_hi, Val(3))
                        if iter == Int32(1)
                            dT_dn = (zetax * fnx + zetay * fny + zetaz * fnz) * df_n
                            if !ot1
                                xi_dot_n = xix * fnx + xiy * fny + xiz * fnz
                                if xi_dot_n != zero(FT)
                                    dT_dn += xi_dot_n * _viscous_grad_cell_avg_dir(Q, i, j, k, i, j, kR, c, near_inter_i, Val(1))
                                end
                            end
                            if !ot2
                                eta_dot_n = etax * fnx + etay * fny + etaz * fnz
                                if eta_dot_n != zero(FT)
                                    dT_dn += eta_dot_n * _viscous_grad_cell_avg_dir(Q, i, j, k, i, j, kR, c, near_inter_j, Val(2))
                                end
                            end
                            continue
                        end
                        df_t1 = _viscous_grad_cell_avg_dir(Q, i, j, k, i, j, kR, c, near_inter_i, Val(1))
                        df_t2 = _viscous_grad_cell_avg_dir(Q, i, j, k, i, j, kR, c, near_inter_j, Val(2))
                        gx = xix * df_t1 + etax * df_t2 + zetax * df_n
                        gy = xiy * df_t1 + etay * df_t2 + zetay * df_n
                        gz = xiz * df_t1 + etaz * df_t2 + zetaz * df_n
                        if use_gg
                            ggx, ggy, ggz = if gg_buf !== nothing
                                _viscous_gg_face_read(gg_buf, i, j, kL, i, j, kR, iter)
                            else
                                _gg_face_var(
                                    i, j, kL, i, j, kR, c, Q,
                                    Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk, Vol,
                                )
                            end
                            gx, gy, gz = blend_tangential_gradient(gx, gy, gz, ggx, ggy, ggz, fnx, fny, fnz, local_gg_blend)
                        end
                        gn = gx * fnx + gy * fny + gz * fnz
                        divu, acc_x, acc_y, acc_z = _viscous_accum_stress(
                            iter, divu, acc_x, acc_y, acc_z, gx, gy, gz, gn, fnx, fny, fnz,
                        )
                    end
                else
                    @_gpu_nounroll for iter in Int32(1):Int32(4)
                        c = iter == Int32(1) ? Int32(6) : iter
                        df_n = _viscous_grad_face_dir(Q, i, j, k, c, use_high, nzp, tw_lo, tw_hi, Val(3))
                        if iter == Int32(1)
                            dT_dn = (zetax * fnx + zetay * fny + zetaz * fnz) * df_n
                            if !ot1
                                xi_dot_n = xix * fnx + xiy * fny + xiz * fnz
                                if xi_dot_n != zero(FT)
                                    dT_dn += xi_dot_n * _viscous_grad_cell_avg_dir(Q, i, j, k, i, j, kR, c, near_inter_i, Val(1))
                                end
                            end
                            if !ot2
                                eta_dot_n = etax * fnx + etay * fny + etaz * fnz
                                if eta_dot_n != zero(FT)
                                    dT_dn += eta_dot_n * _viscous_grad_cell_avg_dir(Q, i, j, k, i, j, kR, c, near_inter_j, Val(2))
                                end
                            end
                            continue
                        end
                        df_t1 = _viscous_grad_cell_avg_dir(Q, i, j, k, i, j, kR, c, near_inter_i, Val(1))
                        df_t2 = _viscous_grad_cell_avg_dir(Q, i, j, k, i, j, kR, c, near_inter_j, Val(2))
                        gx = xix * df_t1 + etax * df_t2 + zetax * df_n
                        gy = xiy * df_t1 + etay * df_t2 + zetay * df_n
                        gz = xiz * df_t1 + etaz * df_t2 + zetaz * df_n
                        gn = gx * fnx + gy * fny + gz * fnz
                        divu, acc_x, acc_y, acc_z = _viscous_accum_stress(
                            iter, divu, acc_x, acc_y, acc_z, gx, gy, gz, gn, fnx, fny, fnz,
                        )
                    end
                end
            end
            @inbounds begin
                wR = one(FT) - wL
                u_f = wL*Q[i,j,kL,2] + wR*Q[i,j,kR,2]
                v_f = wL*Q[i,j,kL,3] + wR*Q[i,j,kR,3]
                w_f = wL*Q[i,j,kL,4] + wR*Q[i,j,kR,4]
                T_f = _wall_face_temperature(wL*Q[i,j,kL,6] + wR*Q[i,j,kR,6], k, nzp, tw_lo, tw_hi)
            end
            mu = viscous && !resistive_only ? get_viscosity(T_f) : zero(FT)
            kappa = mu * Cp / Pr
            qn = -kappa * dT_dn
            c_div = (FT(2e0) / FT(3e0)) * divu
            fv_rhou = mu * (acc_x - c_div * fnx)
            fv_rhov = mu * (acc_y - c_div * fny)
            fv_rhow = mu * (acc_z - c_div * fnz)
            fv_E = (fv_rhou * u_f + fv_rhov * v_f + fv_rhow * w_f) - qn
        end
    else
        fv_rhou=zero(FT); fv_rhov=zero(FT); fv_rhow=zero(FT); fv_E=zero(FT)
    end
    @static if equation_type == :MHD
        if resistive_flux_active
            dBxdzeta = structured_resistive_grad_face(Q,background_cell,i,j,k,7,1,0,0,1,use_high)
            dBydzeta = structured_resistive_grad_face(Q,background_cell,i,j,k,8,2,0,0,1,use_high)
            dBzdzeta = structured_resistive_grad_face(Q,background_cell,i,j,k,9,3,0,0,1,use_high)

            if near_inter_i
                dBxdxiL=structured_resistive_grad_cell2(Q,background_cell,i,j,kL,7,1,1,0,0);dBxdxiR=structured_resistive_grad_cell2(Q,background_cell,i,j,kR,7,1,1,0,0);dBxdxi=FT(0.5)*(dBxdxiL+dBxdxiR)
                dBydxiL=structured_resistive_grad_cell2(Q,background_cell,i,j,kL,8,2,1,0,0);dBydxiR=structured_resistive_grad_cell2(Q,background_cell,i,j,kR,8,2,1,0,0);dBydxi=FT(0.5)*(dBydxiL+dBydxiR)
                dBzdxiL=structured_resistive_grad_cell2(Q,background_cell,i,j,kL,9,3,1,0,0);dBzdxiR=structured_resistive_grad_cell2(Q,background_cell,i,j,kR,9,3,1,0,0);dBzdxi=FT(0.5)*(dBzdxiL+dBzdxiR)
            else
                dBxdxiL=structured_resistive_grad_cell(Q,background_cell,i,j,kL,7,1,1,0,0);dBxdxiR=structured_resistive_grad_cell(Q,background_cell,i,j,kR,7,1,1,0,0);dBxdxi=FT(0.5)*(dBxdxiL+dBxdxiR)
                dBydxiL=structured_resistive_grad_cell(Q,background_cell,i,j,kL,8,2,1,0,0);dBydxiR=structured_resistive_grad_cell(Q,background_cell,i,j,kR,8,2,1,0,0);dBydxi=FT(0.5)*(dBydxiL+dBydxiR)
                dBzdxiL=structured_resistive_grad_cell(Q,background_cell,i,j,kL,9,3,1,0,0);dBzdxiR=structured_resistive_grad_cell(Q,background_cell,i,j,kR,9,3,1,0,0);dBzdxi=FT(0.5)*(dBzdxiL+dBzdxiR)
            end
            if near_inter_j
                dBxdetaL=structured_resistive_grad_cell2(Q,background_cell,i,j,kL,7,1,0,1,0);dBxdetaR=structured_resistive_grad_cell2(Q,background_cell,i,j,kR,7,1,0,1,0);dBxdeta=FT(0.5)*(dBxdetaL+dBxdetaR)
                dBydetaL=structured_resistive_grad_cell2(Q,background_cell,i,j,kL,8,2,0,1,0);dBydetaR=structured_resistive_grad_cell2(Q,background_cell,i,j,kR,8,2,0,1,0);dBydeta=FT(0.5)*(dBydetaL+dBydetaR)
                dBzdetaL=structured_resistive_grad_cell2(Q,background_cell,i,j,kL,9,3,0,1,0);dBzdetaR=structured_resistive_grad_cell2(Q,background_cell,i,j,kR,9,3,0,1,0);dBzdeta=FT(0.5)*(dBzdetaL+dBzdetaR)
            else
                dBxdetaL=structured_resistive_grad_cell(Q,background_cell,i,j,kL,7,1,0,1,0);dBxdetaR=structured_resistive_grad_cell(Q,background_cell,i,j,kR,7,1,0,1,0);dBxdeta=FT(0.5)*(dBxdetaL+dBxdetaR)
                dBydetaL=structured_resistive_grad_cell(Q,background_cell,i,j,kL,8,2,0,1,0);dBydetaR=structured_resistive_grad_cell(Q,background_cell,i,j,kR,8,2,0,1,0);dBydeta=FT(0.5)*(dBydetaL+dBydetaR)
                dBzdetaL=structured_resistive_grad_cell(Q,background_cell,i,j,kL,9,3,0,1,0);dBzdetaR=structured_resistive_grad_cell(Q,background_cell,i,j,kR,9,3,0,1,0);dBzdeta=FT(0.5)*(dBzdetaL+dBzdetaR)
            end
            dBxdx = xix*dBxdxi + etax*dBxdeta + zetax*dBxdzeta; dBxdy = xiy*dBxdxi + etay*dBxdeta + zetay*dBxdzeta; dBxdz = xiz*dBxdxi + etaz*dBxdeta + zetaz*dBxdzeta
            dBydx = xix*dBydxi + etax*dBydeta + zetax*dBydzeta; dBydy = xiy*dBydxi + etay*dBydeta + zetay*dBydzeta; dBydz = xiz*dBydxi + etaz*dBydeta + zetaz*dBydzeta
            dBzdx = xix*dBzdxi + etax*dBzdeta + zetax*dBzdzeta; dBzdy = xiy*dBzdxi + etay*dBzdeta + zetay*dBzdzeta; dBzdz = xiz*dBzdxi + etaz*dBzdeta + zetaz*dBzdzeta

            Jx = dBzdy - dBydz
            Jy = dBxdz - dBzdx
            Jz = dBydx - dBxdy

            fres_Bx = η_mhd * (Jy * fnz - Jz * fny)
            fres_By = η_mhd * (Jz * fnx - Jx * fnz)
            fres_Bz = η_mhd * (Jx * fny - Jy * fnx)
            @inbounds begin
                wR = one(FT) - wL
                Bx_f = wL*Q[i,j,kL,7] + wR*Q[i,j,kR,7]
                By_f = wL*Q[i,j,kL,8] + wR*Q[i,j,kR,8]
                Bz_f = wL*Q[i,j,kL,9] + wR*Q[i,j,kR,9]
            end
            fres_E  = (fres_Bx * Bx_f + fres_By * By_f + fres_Bz * Bz_f) *
                      INV_MU0_SI
        end
    end
    @static if equation_type == :MHD
        if resistive_flux_active && !ct_mode
            fv_E += fres_E
        end
    end
    tangential_halo = STRUCTURED_FLUX_TANGENTIAL_HALO
    fi = i-NG+tangential_halo
    fj = j-NG+tangential_halo
    fk = k-NG+1
    @inbounds begin
        area = Areak[i,j,k+1]
        Fv_z[fi,fj,fk,1]=FT(0e0); Fv_z[fi,fj,fk,2]=fv_rhou*area
        Fv_z[fi,fj,fk,3]=fv_rhov*area; Fv_z[fi,fj,fk,4]=fv_rhow*area; Fv_z[fi,fj,fk,5]=fv_E*area
        @static if equation_type == :MHD
            Fv_z[fi,fj,fk,6] = resistive_flux_active ? fres_Bx * area : zero(FT)
            Fv_z[fi,fj,fk,7] = resistive_flux_active ? fres_By * area : zero(FT)
            Fv_z[fi,fj,fk,8] = resistive_flux_active ? fres_Bz * area : zero(FT)
            Fv_z[fi,fj,fk,9] = zero(FT)
        end
    end
    return
end
