# Directional characteristic reconstruction for the structured solver.

if !@isdefined(weno7_smoothness)
    include(joinpath(@__DIR__, "weno7_reconstruction.jl"))
end
include(joinpath(@__DIR__, "glm_characteristic_reconstruction.jl"))
if !@isdefined(_structured_reconstructed_state_admissible)
    include(joinpath(@__DIR__, "reconstructed_state_admissibility.jl"))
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

@inline function _eigen_reconstruct_failsafe!(state, U, Q, i, j, k)
    @inbounds rho = state[1]
    @inbounds rhou2 = state[2]^2 + state[3]^2 + state[4]^2
    @static if equation_type == :MHD
        @inbounds b2 = state[6]^2 + state[7]^2 + state[8]^2
    else
        b2 = zero(FT)
    end
    _rho_min, _ei_min = _structured_reconstruction_floors()
    _all_finite = true
    for n = 1:Ncons
        @inbounds _all_finite &= isfinite(state[n])
    end
    if !_all_finite || !_structured_reconstructed_state_admissible(rho, rhou2, state[5], b2, _rho_min, _ei_min)
        for n = 1:Ncons
            @inbounds state[n] = _structured_state_component(U, Q, i, j, k, n)
        end
    end
    return nothing
end

@inline function _eigen_reconstruct_failsafe(
    state::SVector{Ncons, FT}, U, Q, i, j, k,
)::SVector{Ncons, FT}
    @inbounds rho = state[1]
    @inbounds rhou2 = state[2]^2 + state[3]^2 + state[4]^2
    @static if equation_type == :MHD
        @inbounds b2 = state[6]^2 + state[7]^2 + state[8]^2
    else
        b2 = zero(FT)
    end
    _rho_min, _ei_min = _structured_reconstruction_floors()
    @static if Ncons == 5
        @inbounds _all_finite = isfinite(state[1]) & isfinite(state[2]) &
            isfinite(state[3]) & isfinite(state[4]) & isfinite(state[5])
    else
        _all_finite = true
        @inbounds for n = 1:Ncons
            _all_finite &= isfinite(state[n])
        end
    end
    if !_all_finite || !_structured_reconstructed_state_admissible(rho, rhou2, state[5], b2, _rho_min, _ei_min)
        @static if Ncons == 5
            return @inbounds SVector{5, FT}(
                _structured_state_component(U, Q, i, j, k, 1),
                _structured_state_component(U, Q, i, j, k, 2),
                _structured_state_component(U, Q, i, j, k, 3),
                _structured_state_component(U, Q, i, j, k, 4),
                _structured_state_component(U, Q, i, j, k, 5),
            )
        elseif Ncons == 9
            return @inbounds SVector{9, FT}(
                _structured_state_component(U, Q, i, j, k, 1),
                _structured_state_component(U, Q, i, j, k, 2),
                _structured_state_component(U, Q, i, j, k, 3),
                _structured_state_component(U, Q, i, j, k, 4),
                _structured_state_component(U, Q, i, j, k, 5),
                _structured_state_component(U, Q, i, j, k, 6),
                _structured_state_component(U, Q, i, j, k, 7),
                _structured_state_component(U, Q, i, j, k, 8),
                _structured_state_component(U, Q, i, j, k, 9),
            )
        else
            return SVector{Ncons, FT}(ntuple(n -> @inbounds(_structured_state_component(U, Q, i, j, k, n)), Val(Ncons)))
        end
    end
    return state
end

@inline function _eigen_smooth_dot7(
    U, Q, i, j, k, ::Val{DIR}, ::Val{SIDE}, c::Int,
    L1::FT, L2::FT, L3::FT, L4::FT, L5::FT, L6::FT, L7::FT,
)::FT where {DIR, SIDE}
    off0 = SIDE === :L ? -Int32(3) : Int32(4)
    step = SIDE === :L ? Int32(1) : -Int32(1)
    @inbounds if DIR == 1
        v1 = _structured_state_component(U, Q, i + off0, j, k, c)
        v2 = _structured_state_component(U, Q, i + off0 + step, j, k, c)
        v3 = _structured_state_component(U, Q, i + off0 + Int32(2) * step, j, k, c)
        v4 = _structured_state_component(U, Q, i + off0 + Int32(3) * step, j, k, c)
        v5 = _structured_state_component(U, Q, i + off0 + Int32(4) * step, j, k, c)
        v6 = _structured_state_component(U, Q, i + off0 + Int32(5) * step, j, k, c)
        v7 = _structured_state_component(U, Q, i + off0 + Int32(6) * step, j, k, c)
    elseif DIR == 2
        v1 = _structured_state_component(U, Q, i, j + off0, k, c)
        v2 = _structured_state_component(U, Q, i, j + off0 + step, k, c)
        v3 = _structured_state_component(U, Q, i, j + off0 + Int32(2) * step, k, c)
        v4 = _structured_state_component(U, Q, i, j + off0 + Int32(3) * step, k, c)
        v5 = _structured_state_component(U, Q, i, j + off0 + Int32(4) * step, k, c)
        v6 = _structured_state_component(U, Q, i, j + off0 + Int32(5) * step, k, c)
        v7 = _structured_state_component(U, Q, i, j + off0 + Int32(6) * step, k, c)
    else
        v1 = _structured_state_component(U, Q, i, j, k + off0, c)
        v2 = _structured_state_component(U, Q, i, j, k + off0 + step, c)
        v3 = _structured_state_component(U, Q, i, j, k + off0 + Int32(2) * step, c)
        v4 = _structured_state_component(U, Q, i, j, k + off0 + Int32(3) * step, c)
        v5 = _structured_state_component(U, Q, i, j, k + off0 + Int32(4) * step, c)
        v6 = _structured_state_component(U, Q, i, j, k + off0 + Int32(5) * step, c)
        v7 = _structured_state_component(U, Q, i, j, k + off0 + Int32(6) * step, c)
    end
    return L1*v1 + L2*v2 + L3*v3 + L4*v4 + L5*v5 + L6*v6 + L7*v7
end

@inline function _eigen_smooth_reconstruct_state(
    U, Q, i, j, k, ::Val{DIR}, ::Val{SIDE},
    L1::FT, L2::FT, L3::FT, L4::FT, L5::FT, L6::FT, L7::FT,
)::SVector{Ncons, FT} where {DIR, SIDE}
    @static if Ncons == 5
        return SVector{5, FT}(
            _eigen_smooth_dot7(U, Q, i, j, k, Val(DIR), Val(SIDE), 1, L1, L2, L3, L4, L5, L6, L7),
            _eigen_smooth_dot7(U, Q, i, j, k, Val(DIR), Val(SIDE), 2, L1, L2, L3, L4, L5, L6, L7),
            _eigen_smooth_dot7(U, Q, i, j, k, Val(DIR), Val(SIDE), 3, L1, L2, L3, L4, L5, L6, L7),
            _eigen_smooth_dot7(U, Q, i, j, k, Val(DIR), Val(SIDE), 4, L1, L2, L3, L4, L5, L6, L7),
            _eigen_smooth_dot7(U, Q, i, j, k, Val(DIR), Val(SIDE), 5, L1, L2, L3, L4, L5, L6, L7),
        )
    elseif Ncons == 9
        return SVector{9, FT}(
            _eigen_smooth_dot7(U, Q, i, j, k, Val(DIR), Val(SIDE), 1, L1, L2, L3, L4, L5, L6, L7),
            _eigen_smooth_dot7(U, Q, i, j, k, Val(DIR), Val(SIDE), 2, L1, L2, L3, L4, L5, L6, L7),
            _eigen_smooth_dot7(U, Q, i, j, k, Val(DIR), Val(SIDE), 3, L1, L2, L3, L4, L5, L6, L7),
            _eigen_smooth_dot7(U, Q, i, j, k, Val(DIR), Val(SIDE), 4, L1, L2, L3, L4, L5, L6, L7),
            _eigen_smooth_dot7(U, Q, i, j, k, Val(DIR), Val(SIDE), 5, L1, L2, L3, L4, L5, L6, L7),
            _eigen_smooth_dot7(U, Q, i, j, k, Val(DIR), Val(SIDE), 6, L1, L2, L3, L4, L5, L6, L7),
            _eigen_smooth_dot7(U, Q, i, j, k, Val(DIR), Val(SIDE), 7, L1, L2, L3, L4, L5, L6, L7),
            _eigen_smooth_dot7(U, Q, i, j, k, Val(DIR), Val(SIDE), 8, L1, L2, L3, L4, L5, L6, L7),
            _eigen_smooth_dot7(U, Q, i, j, k, Val(DIR), Val(SIDE), 9, L1, L2, L3, L4, L5, L6, L7),
        )
    else
        return SVector{Ncons, FT}(ntuple(
            n -> _eigen_smooth_dot7(U, Q, i, j, k, Val(DIR), Val(SIDE), n, L1, L2, L3, L4, L5, L6, L7),
            Val(Ncons),
        ))
    end
end

@inline function _eigen_char_weno_scalar_impl(
    V1::FT, V2::FT, V3::FT, V4::FT, V5::FT, V6::FT, V7::FT,
    ϕx::FT, ss::FT, is_right::Bool,
)::FT
    WENOϵ1 = FT(1.0e-10)
    WENOϵ2 = FT(1.0e-8)
    tmp1 = one(FT) / FT(12.0)
    tmp2 = one(FT) / FT(6.0e0)
    if ϕx < hybrid_ϕ2
        Is1, Is2, Is3, Is4 = weno7_smoothness(SVector{7, FT}(V1, V2, V3, V4, V5, V6, V7))
        td1 = WENOϵ1 + Is1*ss
        td2 = WENOϵ1 + Is2*ss
        td3 = WENOϵ1 + Is3*ss
        td4 = WENOϵ1 + Is4*ss
        @static if weno_z
            τ7 = abs(Is1 - Is4) * ss
            if FT === Float64 && max(td1, td2, td3, td4, τ7) <= FT(1.0e60)
                p12 = td1 * td2
                p34 = td3 * td4
                α1 = (td1 + τ7) * (td2 * p34)
                α2 = FT(12.0) * (td2 + τ7) * (td1 * p34)
                α3 = FT(18.0e0) * (td3 + τ7) * (p12 * td4)
                α4 = FT(4.0) * (td4 + τ7) * (p12 * td3)
            else
                α1 = one(FT) * (one(FT) + τ7 / td1)
                α2 = FT(12.0) * (one(FT) + τ7 / td2)
                α3 = FT(18.0e0) * (one(FT) + τ7 / td3)
                α4 = FT(4.0) * (one(FT) + τ7 / td4)
            end
        else
            α1 = one(FT) / (td1*td1)
            α2 = FT(12.0) / (td2*td2)
            α3 = FT(18.0e0) / (td3*td3)
            α4 = FT(4.0) / (td4*td4)
        end
        invsum = one(FT) / (α1 + α2 + α3 + α4)
        q1 = -FT(3.0)*V1 + FT(13.0)*V2 - FT(23.0)*V3 + FT(25.0e0)*V4
        acc = α1*q1
        q2 = V2 - FT(5.0e0)*V3 + FT(13.0)*V4 + FT(3.0)*V5
        acc += α2*q2
        q3 = -V3 + FT(7.0e0)*V4 + FT(7.0e0)*V5 - V6
        acc += α3*q3
        q4 = FT(3.0)*V4 + FT(13.0)*V5 - FT(5.0e0)*V6 + V7
        acc += α4*q4
        return invsum * acc * tmp1
    elseif ϕx < hybrid_ϕ3
        t1 = V2 - FT(2.0)*V3 + V4; t2 = V2 - FT(4.0)*V3 + FT(3.0)*V4; s1 = FT(13.0)*t1*t1 + FT(3.0)*t2*t2
        t1 = V3 - FT(2.0)*V4 + V5; t2 = V3 - V5;                       s2 = FT(13.0)*t1*t1 + FT(3.0)*t2*t2
        t1 = V4 - FT(2.0)*V5 + V6; t2 = FT(3.0)*V4 - FT(4.0)*V5 + V6; s3 = FT(13.0)*t1*t1 + FT(3.0)*t2*t2
        td1 = WENOϵ2 + s1*ss
        td2 = WENOϵ2 + s2*ss
        td3 = WENOϵ2 + s3*ss
        @static if weno_z
            τ5 = abs(s1 - s3) * ss
            if (FT === Float64 && max(td1, td2, td3, τ5) <= FT(1.0e90)) ||
               (FT === Float32 && max(td1, td2, td3, τ5) <= FT(1.0e10))
                α1 = (td1 + τ5) * (td2 * td3)
                α2 = FT(6.0e0) * (td2 + τ5) * (td1 * td3)
                α3 = FT(3.0) * (td3 + τ5) * (td1 * td2)
            else
                α1 = one(FT) * (one(FT) + τ5 / td1)
                α2 = FT(6.0e0) * (one(FT) + τ5 / td2)
                α3 = FT(3.0) * (one(FT) + τ5 / td3)
            end
        else
            α1 = one(FT) / (td1*td1)
            α2 = FT(6.0e0) / (td2*td2)
            α3 = FT(3.0) / (td3*td3)
        end
        invsum = one(FT) / (α1 + α2 + α3)
        return invsum * (α1*(FT(2.0)*V2 - FT(7.0e0)*V3 + FT(11.0)*V4) +
                         α2*(-V3 + FT(5.0e0)*V4 + FT(2.0)*V5) +
                         α3*(FT(2.0)*V4 + FT(5.0e0)*V5 - V6)) * tmp2
    else
        return is_right ? (V4 - FT(0.5) * minmod(V3 - V4, V4 - V5)) :
                          (V4 + FT(0.5) * minmod(V4 - V3, V5 - V4))
    end
end

@static if @isdefined(USE_ROCM) && USE_ROCM
    @inline function _eigen_char_weno_scalar(
        V1::FT, V2::FT, V3::FT, V4::FT, V5::FT, V6::FT, V7::FT,
        ϕx::FT, ss::FT, is_right::Bool,
    )::FT
        return _eigen_char_weno_scalar_impl(V1, V2, V3, V4, V5, V6, V7, ϕx, ss, is_right)
    end
else
    @noinline function _eigen_char_weno_scalar(
        V1::FT, V2::FT, V3::FT, V4::FT, V5::FT, V6::FT, V7::FT,
        ϕx::FT, ss::FT, is_right::Bool,
    )::FT
        return _eigen_char_weno_scalar_impl(V1, V2, V3, V4, V5, V6, V7, ϕx, ss, is_right)
    end
end

@inline function _structured_euler_tangent_l(nx, ny, nz)
    if abs(nz) <= abs(ny)
        inv_den = one(nx) / sqrt(max(zero(nx), nx*nx + ny*ny))
        return -ny * inv_den, nx * inv_den, zero(nx)
    else
        inv_den = one(nx) / sqrt(max(zero(nx), nx*nx + nz*nz))
        return -nz * inv_den, zero(nx), nx * inv_den
    end
end

@inline function _structured_euler_tangent_m(nx, ny, nz)
    lx, ly, lz = _structured_euler_tangent_l(nx, ny, nz)
    return ny*lz - nz*ly, nz*lx - nx*lz, nx*ly - ny*lx
end

# The chosen plane contains the normal's largest transverse component.
# For a unit normal its denominator is at least 1/sqrt(2), including axes.
@inline function structured_euler_tangents(nx, ny, nz)
    lx, ly, lz = _structured_euler_tangent_l(nx, ny, nz)
    mx = ny*lz - nz*ly
    my = nz*lx - nx*lz
    mz = nx*ly - ny*lx
    return lx, ly, lz, mx, my, mz
end

function Eigen_reconstruct_i(Q, U, ϕ, S, Fx, Areai, nxi, nyi, nzi, nxp, nyp, nzp,
                             stencil_arr, Δstencil_arr, lin_phi_arr,
                             stencil_R_arr, Δstencil_R_arr,
                             ch_glm::FT=one(FT), mode::Int32=Int32(0),
                             i0::Int32=Int32(0), j0::Int32=Int32(0), k0::Int32=Int32(0))
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x + i0
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y + j0
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z + k0
    
    # 1. Boundary check. Point-face quadrature stores two tangential layers.
    tangential_halo = STRUCTURED_FLUX_TANGENTIAL_HALO
    if i > nxp+NG || j > nyp+NG+tangential_halo ||
       k > nzp+NG+tangential_halo || i < NG ||
       j < NG+Int32(1)-tangential_halo ||
       k < NG+Int32(1)-tangential_halo
        return
    end
    # Interior/boundary mode filter (stencil width=4 in i)
    if mode == Int32(1) && (i < NG+Int32(4) || i > nxp+NG-Int32(4)); return; end
    if mode == Int32(2) && (i >= NG+Int32(4) && i <= nxp+NG-Int32(4)); return; end
    # 2. Geometry
    Area,nx,ny,nz = structured_face_geometry(
        Areai,nxi,nyi,nzi,i+Int32(1),j,k,Val(1),
    )

    # 3. 激波传感器
    @inbounds ϕx = max(ϕ[i-2, j, k], ϕ[i-1, j, k], ϕ[i, j, k], ϕ[i+1, j, k], ϕ[i+2, j, k], ϕ[i+3, j, k])

    @inbounds local_lin_ϕ = lin_phi_arr[i]
    if ϕx < hybrid_ϕ1
        α_adapt = min(ϕx / hybrid_ϕ1, one(FT)) * (one(FT) - local_lin_ϕ)
        @inbounds L1 = stencil_arr[i,1] + α_adapt * Δstencil_arr[i,1]; @inbounds L2 = stencil_arr[i,2] + α_adapt * Δstencil_arr[i,2]
        @inbounds L3 = stencil_arr[i,3] + α_adapt * Δstencil_arr[i,3]; @inbounds L4 = stencil_arr[i,4] + α_adapt * Δstencil_arr[i,4]
        @inbounds L5 = stencil_arr[i,5] + α_adapt * Δstencil_arr[i,5]; @inbounds L6 = stencil_arr[i,6] + α_adapt * Δstencil_arr[i,6]
        @inbounds L7 = stencil_arr[i,7] + α_adapt * Δstencil_arr[i,7]
        UL_vec = _eigen_smooth_reconstruct_state(U, Q, i, j, k, Val(1), Val(:L), L1, L2, L3, L4, L5, L6, L7)
        @inbounds L1 = stencil_R_arr[i,1] + α_adapt * Δstencil_R_arr[i,1]; @inbounds L2 = stencil_R_arr[i,2] + α_adapt * Δstencil_R_arr[i,2]
        @inbounds L3 = stencil_R_arr[i,3] + α_adapt * Δstencil_R_arr[i,3]; @inbounds L4 = stencil_R_arr[i,4] + α_adapt * Δstencil_R_arr[i,4]
        @inbounds L5 = stencil_R_arr[i,5] + α_adapt * Δstencil_R_arr[i,5]; @inbounds L6 = stencil_R_arr[i,6] + α_adapt * Δstencil_R_arr[i,6]
        @inbounds L7 = stencil_R_arr[i,7] + α_adapt * Δstencil_R_arr[i,7]
        UR_vec = _eigen_smooth_reconstruct_state(U, Q, i, j, k, Val(1), Val(:R), L1, L2, L3, L4, L5, L6, L7)
    elseif equation_type == :MHD && !ct_mode
        UL_vec, UR_vec = _glm_characteristic_interface_states(
            Q,i,j,k,Val(1),nx,ny,nz,ch_glm,ϕx)
    else
        # 0. Safety Check for uninitialized/vacuum states
        @inbounds ρL = Q[i, j, k, 1]; ρR = Q[i+1, j, k, 1]
        @inbounds uL = Q[i, j, k, 2]; uR = Q[i+1, j, k, 2]
        @inbounds vL = Q[i, j, k, 3]; vR = Q[i+1, j, k, 3]
        @inbounds wL = Q[i, j, k, 4]; wR = Q[i+1, j, k, 4]
        @inbounds pL = Q[i, j, k, 5]; pR = Q[i+1, j, k, 5]
        if positivity_is_invalid(ρL, pL) || positivity_is_invalid(ρR, pR) ||
           !all(isfinite, (uL, uR, vL, vR, wL, wR))
            @inbounds for n = 1:Ncons
                Fx[i-NG+1,j-NG+tangential_halo,
                   k-NG+tangential_halo,n] = FT(NaN)
            end
            return
        end

        sqρL = sqrt(max(zero(FT), ρL)); sqρR = sqrt(max(zero(FT), ρR))
        inv_sq = one(FT) / (sqρL + sqρR)

        u = (sqρL * uL + sqρR * uR) * inv_sq
        v = (sqρL * vL + sqρR * vR) * inv_sq
        w = (sqρL * wL + sqρR * wR) * inv_sq

        v2 = FT(0.5)*(u^2 + v^2 + w^2)
        c2 = (sqρL * (γ * pL / ρL) + sqρR * (γ * pR / ρR)) * inv_sq +
             (γ - one(FT)) * FT(0.5) * sqρL * sqρR * (inv_sq * inv_sq) *
             ((uR - uL)^2 + (vR - vL)^2 + (wR - wL)^2)
        H = v2 + c2 / (γ - one(FT))
        c = sqrt(max(zero(FT), c2))
        
        # Orthonormal shear basis shared by all three reconstruction directions.
        lx, ly, lz, mx, my, mz = structured_euler_tangents(nx, ny, nz)

        invc = one(FT)/c; invc2 = invc*invc
        K = γ - one(FT)
        Ku = K*u*invc2; Kv = K*v*invc2; Kw = K*w*invc2
        Kv2 = K*v2*invc2; Kc2 = K*invc2
        un = u*nx + v*ny + w*nz; ul = u*lx + v*ly + w*lz; um = u*mx + v*my + w*mz
        un_invc = un*invc; nx_invc = nx*invc; ny_invc = ny*invc; nz_invc = nz*invc
        half = FT(0.5); mhalf = -FT(0.5)

        @inbounds ss = FT(2.0)/(S[i+1, j, k] + S[i, j, k] + FT(1.0e-20))
        ul1 = zero(FT); ul2 = zero(FT); ul3 = zero(FT); ul4 = zero(FT); ul5 = zero(FT)
        ur1 = zero(FT); ur2 = zero(FT); ur3 = zero(FT); ur4 = zero(FT); ur5 = zero(FT)

        for n = 1:5
            if n == 1; ln1 = half*(Kv2 + un_invc); ln2 = mhalf*(Ku + nx_invc); ln3 = mhalf*(Kv + ny_invc); ln4 = mhalf*(Kw + nz_invc); ln5 = half*Kc2
            elseif n == 2; ln1 = one(FT) - Kv2; ln2 = Ku; ln3 = Kv; ln4 = Kw; ln5 = -Kc2
            elseif n == 3; ln1 = half*(Kv2 - un_invc); ln2 = mhalf*(Ku - nx_invc); ln3 = mhalf*(Kv - ny_invc); ln4 = mhalf*(Kw - nz_invc); ln5 = half*Kc2
            elseif n == 4; ln1 = -ul; ln2 = lx; ln3 = ly; ln4 = lz; ln5 = zero(FT)
            else; ln1 = -um; ln2 = mx; ln3 = my; ln4 = mz; ln5 = zero(FT); end

            @inbounds V1 = ln1*U[i-3,j,k,1] + ln2*U[i-3,j,k,2] + ln3*U[i-3,j,k,3] + ln4*U[i-3,j,k,4] + ln5*U[i-3,j,k,5]
            @inbounds V2 = ln1*U[i-2,j,k,1] + ln2*U[i-2,j,k,2] + ln3*U[i-2,j,k,3] + ln4*U[i-2,j,k,4] + ln5*U[i-2,j,k,5]
            @inbounds V3 = ln1*U[i-1,j,k,1] + ln2*U[i-1,j,k,2] + ln3*U[i-1,j,k,3] + ln4*U[i-1,j,k,4] + ln5*U[i-1,j,k,5]
            @inbounds V4 = ln1*U[i,j,k,1]   + ln2*U[i,j,k,2]   + ln3*U[i,j,k,3]   + ln4*U[i,j,k,4]   + ln5*U[i,j,k,5]
            @inbounds V5 = ln1*U[i+1,j,k,1] + ln2*U[i+1,j,k,2] + ln3*U[i+1,j,k,3] + ln4*U[i+1,j,k,4] + ln5*U[i+1,j,k,5]
            @inbounds V6 = ln1*U[i+2,j,k,1] + ln2*U[i+2,j,k,2] + ln3*U[i+2,j,k,3] + ln4*U[i+2,j,k,4] + ln5*U[i+2,j,k,5]
            @inbounds V7 = ln1*U[i+3,j,k,1] + ln2*U[i+3,j,k,2] + ln3*U[i+3,j,k,3] + ln4*U[i+3,j,k,4] + ln5*U[i+3,j,k,5]
            valL = _eigen_char_weno_scalar(V1, V2, V3, V4, V5, V6, V7, ϕx, ss, false)

            @inbounds V1 = ln1*U[i+4,j,k,1] + ln2*U[i+4,j,k,2] + ln3*U[i+4,j,k,3] + ln4*U[i+4,j,k,4] + ln5*U[i+4,j,k,5]
            @inbounds V2 = ln1*U[i+3,j,k,1] + ln2*U[i+3,j,k,2] + ln3*U[i+3,j,k,3] + ln4*U[i+3,j,k,4] + ln5*U[i+3,j,k,5]
            @inbounds V3 = ln1*U[i+2,j,k,1] + ln2*U[i+2,j,k,2] + ln3*U[i+2,j,k,3] + ln4*U[i+2,j,k,4] + ln5*U[i+2,j,k,5]
            @inbounds V4 = ln1*U[i+1,j,k,1] + ln2*U[i+1,j,k,2] + ln3*U[i+1,j,k,3] + ln4*U[i+1,j,k,4] + ln5*U[i+1,j,k,5]
            @inbounds V5 = ln1*U[i,j,k,1]   + ln2*U[i,j,k,2]   + ln3*U[i,j,k,3]   + ln4*U[i,j,k,4]   + ln5*U[i,j,k,5]
            @inbounds V6 = ln1*U[i-1,j,k,1] + ln2*U[i-1,j,k,2] + ln3*U[i-1,j,k,3] + ln4*U[i-1,j,k,4] + ln5*U[i-1,j,k,5]
            @inbounds V7 = ln1*U[i-2,j,k,1] + ln2*U[i-2,j,k,2] + ln3*U[i-2,j,k,3] + ln4*U[i-2,j,k,4] + ln5*U[i-2,j,k,5]
            valR = _eigen_char_weno_scalar(V1, V2, V3, V4, V5, V6, V7, ϕx, ss, true)

            if n == 1; rn1=one(FT); rn2=u-nx*c; rn3=v-ny*c; rn4=w-nz*c; rn5=H-un*c
            elseif n == 2; rn1=one(FT); rn2=u; rn3=v; rn4=w; rn5=v2
            elseif n == 3; rn1=one(FT); rn2=u+nx*c; rn3=v+ny*c; rn4=w+nz*c; rn5=H+un*c
            elseif n == 4; rn1=zero(FT); rn2=lx; rn3=ly; rn4=lz; rn5=ul
            else; rn1=zero(FT); rn2=mx; rn3=my; rn4=mz; rn5=um; end

            ul1 += rn1 * valL; ul2 += rn2 * valL; ul3 += rn3 * valL; ul4 += rn4 * valL; ul5 += rn5 * valL
            ur1 += rn1 * valR; ur2 += rn2 * valR; ur3 += rn3 * valR; ur4 += rn4 * valR; ur5 += rn5 * valR
        end
        @static if Ncons == 5
            UL_vec = SVector{5, FT}(ul1, ul2, ul3, ul4, ul5)
            UR_vec = SVector{5, FT}(ur1, ur2, ur3, ur4, ur5)
        else
            UL_vec = SVector{Ncons, FT}(ntuple(m -> m == 1 ? ul1 : m == 2 ? ul2 : m == 3 ? ul3 : m == 4 ? ul4 : m == 5 ? ul5 : zero(FT), Val(Ncons)))
            UR_vec = SVector{Ncons, FT}(ntuple(m -> m == 1 ? ur1 : m == 2 ? ur2 : m == 3 ? ur3 : m == 4 ? ur4 : m == 5 ? ur5 : zero(FT), Val(Ncons)))
        end
    end

    # Failsafe: if reconstruction produces a non-physical state, fall back to 1st order.
    UL_vec = _eigen_reconstruct_failsafe(UL_vec, U, Q, i, j, k)
    UR_vec = _eigen_reconstruct_failsafe(UR_vec, U, Q, i + 1, j, k)

    # Hybrid flux: Continuous blending of KEP with an upwind Riemann flux
    flux_temp = Blend_Flux(UL_vec, UR_vec, nx, ny, nz, ϕx, hybrid_ϕ1, local_lin_ϕ, Val(splitMethodID), ch_glm)

    @inbounds for n = 1:Ncons
        Fx[i-NG+1,j-NG+tangential_halo,
           k-NG+tangential_halo,n] = flux_temp[n]*Area
    end
    return
end

function Eigen_reconstruct_j(Q, U, ϕ, S, Fy, Areaj, nxj, nyj, nzj, nxp, nyp, nzp,
                             stencil_arr, Δstencil_arr, lin_phi_arr,
                             stencil_R_arr, Δstencil_R_arr,
                             ch_glm::FT, mode::Int32,
                             i0::Int32=Int32(0), j0::Int32=Int32(0), k0::Int32=Int32(0))
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x + i0
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y + j0
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z + k0
    
    # 1. 边界检查(J接口)
    tangential_halo = STRUCTURED_FLUX_TANGENTIAL_HALO
    if i > nxp+NG+tangential_halo || j > nyp+NG ||
       k > nzp+NG+tangential_halo ||
       i < NG+Int32(1)-tangential_halo || j < NG ||
       k < NG+Int32(1)-tangential_halo
        return
    end
    # Interior/boundary mode filter (stencil width=4 in j)
    if mode == Int32(1) && (j < NG+Int32(4) || j > nyp+NG-Int32(4)); return; end
    if mode == Int32(2) && (j >= NG+Int32(4) && j <= nyp+NG-Int32(4)); return; end

    # 2. Geometry
    Area,nx,ny,nz = structured_face_geometry(
        Areaj,nxj,nyj,nzj,i,j+Int32(1),k,Val(2),
    )

    # 3. 激波传感器 (J 方向)
    @inbounds ϕx = max(ϕ[i, j-2, k], ϕ[i, j-1, k], ϕ[i, j, k], ϕ[i, j+1, k], ϕ[i, j+2, k], ϕ[i, j+3, k])

    @inbounds local_lin_ϕ = lin_phi_arr[j,k]
    if ϕx < hybrid_ϕ1
        α_adapt = min(ϕx / hybrid_ϕ1, one(FT)) * (one(FT) - local_lin_ϕ)
        @inbounds L1 = stencil_arr[j,k,1] + α_adapt * Δstencil_arr[j,k,1]; @inbounds L2 = stencil_arr[j,k,2] + α_adapt * Δstencil_arr[j,k,2]
        @inbounds L3 = stencil_arr[j,k,3] + α_adapt * Δstencil_arr[j,k,3]; @inbounds L4 = stencil_arr[j,k,4] + α_adapt * Δstencil_arr[j,k,4]
        @inbounds L5 = stencil_arr[j,k,5] + α_adapt * Δstencil_arr[j,k,5]; @inbounds L6 = stencil_arr[j,k,6] + α_adapt * Δstencil_arr[j,k,6]
        @inbounds L7 = stencil_arr[j,k,7] + α_adapt * Δstencil_arr[j,k,7]
        UL_vec = _eigen_smooth_reconstruct_state(U, Q, i, j, k, Val(2), Val(:L), L1, L2, L3, L4, L5, L6, L7)
        @inbounds L1 = stencil_R_arr[j,k,1] + α_adapt * Δstencil_R_arr[j,k,1]; @inbounds L2 = stencil_R_arr[j,k,2] + α_adapt * Δstencil_R_arr[j,k,2]
        @inbounds L3 = stencil_R_arr[j,k,3] + α_adapt * Δstencil_R_arr[j,k,3]; @inbounds L4 = stencil_R_arr[j,k,4] + α_adapt * Δstencil_R_arr[j,k,4]
        @inbounds L5 = stencil_R_arr[j,k,5] + α_adapt * Δstencil_R_arr[j,k,5]; @inbounds L6 = stencil_R_arr[j,k,6] + α_adapt * Δstencil_R_arr[j,k,6]
        @inbounds L7 = stencil_R_arr[j,k,7] + α_adapt * Δstencil_R_arr[j,k,7]
        UR_vec = _eigen_smooth_reconstruct_state(U, Q, i, j, k, Val(2), Val(:R), L1, L2, L3, L4, L5, L6, L7)
    elseif equation_type == :MHD && !ct_mode
        UL_vec, UR_vec = _glm_characteristic_interface_states(
            Q,i,j,k,Val(2),nx,ny,nz,ch_glm,ϕx)
    else
        # 0. Safety Check for uninitialized/vacuum states
        @inbounds ρL = Q[i, j, k, 1]; ρR = Q[i, j+1, k, 1]
        @inbounds uL = Q[i, j, k, 2]; uR = Q[i, j+1, k, 2]
        @inbounds vL = Q[i, j, k, 3]; vR = Q[i, j+1, k, 3]
        @inbounds wL = Q[i, j, k, 4]; wR = Q[i, j+1, k, 4]
        @inbounds pL = Q[i, j, k, 5]; pR = Q[i, j+1, k, 5]
        if positivity_is_invalid(ρL, pL) || positivity_is_invalid(ρR, pR) ||
           !all(isfinite, (uL, uR, vL, vR, wL, wR))
            @inbounds for n = 1:Ncons
                Fy[i-NG+tangential_halo,j-NG+1,
                   k-NG+tangential_halo,n] = FT(NaN)
            end
            return
        end

        sqρL = sqrt(max(zero(FT), ρL)); sqρR = sqrt(max(zero(FT), ρR))
        inv_sq = one(FT) / (sqρL + sqρR)

        u = (sqρL * uL + sqρR * uR) * inv_sq
        v = (sqρL * vL + sqρR * vR) * inv_sq
        w = (sqρL * wL + sqρR * wR) * inv_sq

        v2 = FT(0.5)*(u^2 + v^2 + w^2)
        c2 = (sqρL * (γ * pL / ρL) + sqρR * (γ * pR / ρR)) * inv_sq +
             (γ - one(FT)) * FT(0.5) * sqρL * sqρR * (inv_sq * inv_sq) *
             ((uR - uL)^2 + (vR - vL)^2 + (wR - wL)^2)
        H = v2 + c2 / (γ - one(FT))
        c = sqrt(max(zero(FT), c2))
        
        lx, ly, lz, mx, my, mz = structured_euler_tangents(nx, ny, nz)

        invc = one(FT)/c; invc2 = invc*invc
        K = γ - one(FT)
        Ku = K*u*invc2; Kv = K*v*invc2; Kw = K*w*invc2
        Kv2 = K*v2*invc2; Kc2 = K*invc2
        un = u*nx + v*ny + w*nz; ul = u*lx + v*ly + w*lz; um = u*mx + v*my + w*mz
        un_invc = un*invc; nx_invc = nx*invc; ny_invc = ny*invc; nz_invc = nz*invc
        half = FT(0.5); mhalf = -FT(0.5)

        @inbounds ss = FT(2.0)/(S[i, j+1, k] + S[i, j, k] + FT(1.0e-20))
        ul1 = zero(FT); ul2 = zero(FT); ul3 = zero(FT); ul4 = zero(FT); ul5 = zero(FT)
        ur1 = zero(FT); ur2 = zero(FT); ur3 = zero(FT); ur4 = zero(FT); ur5 = zero(FT)

        for n = 1:5
            if n == 1; ln1 = half*(Kv2 + un_invc); ln2 = mhalf*(Ku + nx_invc); ln3 = mhalf*(Kv + ny_invc); ln4 = mhalf*(Kw + nz_invc); ln5 = half*Kc2
            elseif n == 2; ln1 = one(FT) - Kv2; ln2 = Ku; ln3 = Kv; ln4 = Kw; ln5 = -Kc2
            elseif n == 3; ln1 = half*(Kv2 - un_invc); ln2 = mhalf*(Ku - nx_invc); ln3 = mhalf*(Kv - ny_invc); ln4 = mhalf*(Kw - nz_invc); ln5 = half*Kc2
            elseif n == 4; ln1 = -ul; ln2 = lx; ln3 = ly; ln4 = lz; ln5 = zero(FT)
            else; ln1 = -um; ln2 = mx; ln3 = my; ln4 = mz; ln5 = zero(FT); end

            @inbounds V1 = ln1*U[i,j-3,k,1] + ln2*U[i,j-3,k,2] + ln3*U[i,j-3,k,3] + ln4*U[i,j-3,k,4] + ln5*U[i,j-3,k,5]
            @inbounds V2 = ln1*U[i,j-2,k,1] + ln2*U[i,j-2,k,2] + ln3*U[i,j-2,k,3] + ln4*U[i,j-2,k,4] + ln5*U[i,j-2,k,5]
            @inbounds V3 = ln1*U[i,j-1,k,1] + ln2*U[i,j-1,k,2] + ln3*U[i,j-1,k,3] + ln4*U[i,j-1,k,4] + ln5*U[i,j-1,k,5]
            @inbounds V4 = ln1*U[i,j,k,1]   + ln2*U[i,j,k,2]   + ln3*U[i,j,k,3]   + ln4*U[i,j,k,4]   + ln5*U[i,j,k,5]
            @inbounds V5 = ln1*U[i,j+1,k,1] + ln2*U[i,j+1,k,2] + ln3*U[i,j+1,k,3] + ln4*U[i,j+1,k,4] + ln5*U[i,j+1,k,5]
            @inbounds V6 = ln1*U[i,j+2,k,1] + ln2*U[i,j+2,k,2] + ln3*U[i,j+2,k,3] + ln4*U[i,j+2,k,4] + ln5*U[i,j+2,k,5]
            @inbounds V7 = ln1*U[i,j+3,k,1] + ln2*U[i,j+3,k,2] + ln3*U[i,j+3,k,3] + ln4*U[i,j+3,k,4] + ln5*U[i,j+3,k,5]
            valL = _eigen_char_weno_scalar(V1, V2, V3, V4, V5, V6, V7, ϕx, ss, false)

            @inbounds V1 = ln1*U[i,j+4,k,1] + ln2*U[i,j+4,k,2] + ln3*U[i,j+4,k,3] + ln4*U[i,j+4,k,4] + ln5*U[i,j+4,k,5]
            @inbounds V2 = ln1*U[i,j+3,k,1] + ln2*U[i,j+3,k,2] + ln3*U[i,j+3,k,3] + ln4*U[i,j+3,k,4] + ln5*U[i,j+3,k,5]
            @inbounds V3 = ln1*U[i,j+2,k,1] + ln2*U[i,j+2,k,2] + ln3*U[i,j+2,k,3] + ln4*U[i,j+2,k,4] + ln5*U[i,j+2,k,5]
            @inbounds V4 = ln1*U[i,j+1,k,1] + ln2*U[i,j+1,k,2] + ln3*U[i,j+1,k,3] + ln4*U[i,j+1,k,4] + ln5*U[i,j+1,k,5]
            @inbounds V5 = ln1*U[i,j,k,1]   + ln2*U[i,j,k,2]   + ln3*U[i,j,k,3]   + ln4*U[i,j,k,4]   + ln5*U[i,j,k,5]
            @inbounds V6 = ln1*U[i,j-1,k,1] + ln2*U[i,j-1,k,2] + ln3*U[i,j-1,k,3] + ln4*U[i,j-1,k,4] + ln5*U[i,j-1,k,5]
            @inbounds V7 = ln1*U[i,j-2,k,1] + ln2*U[i,j-2,k,2] + ln3*U[i,j-2,k,3] + ln4*U[i,j-2,k,4] + ln5*U[i,j-2,k,5]
            valR = _eigen_char_weno_scalar(V1, V2, V3, V4, V5, V6, V7, ϕx, ss, true)

            if n == 1; rn1=one(FT); rn2=u-nx*c; rn3=v-ny*c; rn4=w-nz*c; rn5=H-un*c
            elseif n == 2; rn1=one(FT); rn2=u; rn3=v; rn4=w; rn5=v2
            elseif n == 3; rn1=one(FT); rn2=u+nx*c; rn3=v+ny*c; rn4=w+nz*c; rn5=H+un*c
            elseif n == 4; rn1=zero(FT); rn2=lx; rn3=ly; rn4=lz; rn5=ul
            else; rn1=zero(FT); rn2=mx; rn3=my; rn4=mz; rn5=um; end

            ul1 += rn1 * valL; ul2 += rn2 * valL; ul3 += rn3 * valL; ul4 += rn4 * valL; ul5 += rn5 * valL
            ur1 += rn1 * valR; ur2 += rn2 * valR; ur3 += rn3 * valR; ur4 += rn4 * valR; ur5 += rn5 * valR
        end
        @static if Ncons == 5
            UL_vec = SVector{5, FT}(ul1, ul2, ul3, ul4, ul5)
            UR_vec = SVector{5, FT}(ur1, ur2, ur3, ur4, ur5)
        else
            UL_vec = SVector{Ncons, FT}(ntuple(m -> m == 1 ? ul1 : m == 2 ? ul2 : m == 3 ? ul3 : m == 4 ? ul4 : m == 5 ? ul5 : zero(FT), Val(Ncons)))
            UR_vec = SVector{Ncons, FT}(ntuple(m -> m == 1 ? ur1 : m == 2 ? ur2 : m == 3 ? ur3 : m == 4 ? ur4 : m == 5 ? ur5 : zero(FT), Val(Ncons)))
        end
    end

    # Failsafe: if reconstruction produces a non-physical state, fall back to 1st order.
    UL_vec = _eigen_reconstruct_failsafe(UL_vec, U, Q, i, j, k)
    UR_vec = _eigen_reconstruct_failsafe(UR_vec, U, Q, i, j + 1, k)

    # Hybrid flux: Continuous blending of KEP with an upwind Riemann flux
    flux_temp = Blend_Flux(UL_vec, UR_vec, nx, ny, nz, ϕx, hybrid_ϕ1, local_lin_ϕ, Val(splitMethodID), ch_glm)

    @inbounds for n = 1:Ncons
        Fy[i-NG+tangential_halo,j-NG+1,
           k-NG+tangential_halo,n] = flux_temp[n]*Area
    end
    return
end

function Eigen_reconstruct_k(Q, U, ϕ, S, Fz, Areak, nxk, nyk, nzk, nxp, nyp, nzp,
                             stencil_arr, Δstencil_arr, lin_phi_arr,
                             stencil_R_arr, Δstencil_R_arr,
                             ch_glm::FT, mode::Int32,
                             i0::Int32=Int32(0), j0::Int32=Int32(0), k0::Int32=Int32(0))
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x + i0
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y + j0
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z + k0
    
    # 1. 边界检查(K接口)
    tangential_halo = STRUCTURED_FLUX_TANGENTIAL_HALO
    if i > nxp+NG+tangential_halo ||
       j > nyp+NG+tangential_halo || k > nzp+NG ||
       i < NG+Int32(1)-tangential_halo ||
       j < NG+Int32(1)-tangential_halo || k < NG
        return
    end

    # Interior/boundary mode filter (stencil width=4 in k)
    if mode == Int32(1) && (k < NG+Int32(4) || k > nzp+NG-Int32(4)); return; end
    if mode == Int32(2) && (k >= NG+Int32(4) && k <= nzp+NG-Int32(4)); return; end

    # 2. Geometry
    Area,nx,ny,nz = structured_face_geometry(
        Areak,nxk,nyk,nzk,i,j,k+Int32(1),Val(3),
    )

    # 3. 激波传感器 (K 方向)
    @inbounds ϕx = max(ϕ[i, j, k-2], ϕ[i, j, k-1], ϕ[i, j, k], ϕ[i, j, k+1], ϕ[i, j, k+2], ϕ[i, j, k+3])

    @inbounds local_lin_ϕ = lin_phi_arr[j,k]
    if ϕx < hybrid_ϕ1
        α_adapt = min(ϕx / hybrid_ϕ1, one(FT)) * (one(FT) - local_lin_ϕ)
        @inbounds L1 = stencil_arr[j,k,1] + α_adapt * Δstencil_arr[j,k,1]; @inbounds L2 = stencil_arr[j,k,2] + α_adapt * Δstencil_arr[j,k,2]
        @inbounds L3 = stencil_arr[j,k,3] + α_adapt * Δstencil_arr[j,k,3]; @inbounds L4 = stencil_arr[j,k,4] + α_adapt * Δstencil_arr[j,k,4]
        @inbounds L5 = stencil_arr[j,k,5] + α_adapt * Δstencil_arr[j,k,5]; @inbounds L6 = stencil_arr[j,k,6] + α_adapt * Δstencil_arr[j,k,6]
        @inbounds L7 = stencil_arr[j,k,7] + α_adapt * Δstencil_arr[j,k,7]
        UL_vec = _eigen_smooth_reconstruct_state(U, Q, i, j, k, Val(3), Val(:L), L1, L2, L3, L4, L5, L6, L7)
        @inbounds L1 = stencil_R_arr[j,k,1] + α_adapt * Δstencil_R_arr[j,k,1]; @inbounds L2 = stencil_R_arr[j,k,2] + α_adapt * Δstencil_R_arr[j,k,2]
        @inbounds L3 = stencil_R_arr[j,k,3] + α_adapt * Δstencil_R_arr[j,k,3]; @inbounds L4 = stencil_R_arr[j,k,4] + α_adapt * Δstencil_R_arr[j,k,4]
        @inbounds L5 = stencil_R_arr[j,k,5] + α_adapt * Δstencil_R_arr[j,k,5]; @inbounds L6 = stencil_R_arr[j,k,6] + α_adapt * Δstencil_R_arr[j,k,6]
        @inbounds L7 = stencil_R_arr[j,k,7] + α_adapt * Δstencil_R_arr[j,k,7]
        UR_vec = _eigen_smooth_reconstruct_state(U, Q, i, j, k, Val(3), Val(:R), L1, L2, L3, L4, L5, L6, L7)
    elseif equation_type == :MHD && !ct_mode
        UL_vec, UR_vec = _glm_characteristic_interface_states(
            Q,i,j,k,Val(3),nx,ny,nz,ch_glm,ϕx)
    else
        # 0. Safety Check for uninitialized/vacuum states
        @inbounds ρL = Q[i, j, k, 1]; ρR = Q[i, j, k+1, 1]
        @inbounds uL = Q[i, j, k, 2]; uR = Q[i, j, k+1, 2]
        @inbounds vL = Q[i, j, k, 3]; vR = Q[i, j, k+1, 3]
        @inbounds wL = Q[i, j, k, 4]; wR = Q[i, j, k+1, 4]
        @inbounds pL = Q[i, j, k, 5]; pR = Q[i, j, k+1, 5]
        if positivity_is_invalid(ρL, pL) || positivity_is_invalid(ρR, pR) ||
           !all(isfinite, (uL, uR, vL, vR, wL, wR))
            @inbounds for n = 1:Ncons
                Fz[i-NG+tangential_halo,j-NG+tangential_halo,
                   k-NG+1,n] = FT(NaN)
            end
            return
        end

        sqρL = sqrt(max(zero(FT), ρL)); sqρR = sqrt(max(zero(FT), ρR))
        inv_sq = one(FT) / (sqρL + sqρR)

        u = (sqρL * uL + sqρR * uR) * inv_sq
        v = (sqρL * vL + sqρR * vR) * inv_sq
        w = (sqρL * wL + sqρR * wR) * inv_sq

        v2 = FT(0.5)*(u^2 + v^2 + w^2)
        c2 = (sqρL * (γ * pL / ρL) + sqρR * (γ * pR / ρR)) * inv_sq +
             (γ - one(FT)) * FT(0.5) * sqρL * sqρR * (inv_sq * inv_sq) *
             ((uR - uL)^2 + (vR - vL)^2 + (wR - wL)^2)
        H = v2 + c2 / (γ - one(FT))
        c = sqrt(max(zero(FT), c2))
        
        lx, ly, lz, mx, my, mz = structured_euler_tangents(nx, ny, nz)

        invc = one(FT)/c; invc2 = invc*invc
        K = γ - one(FT)
        Ku = K*u*invc2; Kv = K*v*invc2; Kw = K*w*invc2
        Kv2 = K*v2*invc2; Kc2 = K*invc2
        un = u*nx + v*ny + w*nz; ul = u*lx + v*ly + w*lz; um = u*mx + v*my + w*mz
        un_invc = un*invc; nx_invc = nx*invc; ny_invc = ny*invc; nz_invc = nz*invc
        half = FT(0.5); mhalf = -FT(0.5)

        @inbounds ss = FT(2.0)/(S[i, j, k+1] + S[i, j, k] + FT(1.0e-20))
        ul1 = zero(FT); ul2 = zero(FT); ul3 = zero(FT); ul4 = zero(FT); ul5 = zero(FT)
        ur1 = zero(FT); ur2 = zero(FT); ur3 = zero(FT); ur4 = zero(FT); ur5 = zero(FT)

        for n = 1:5
            if n == 1; ln1 = half*(Kv2 + un_invc); ln2 = mhalf*(Ku + nx_invc); ln3 = mhalf*(Kv + ny_invc); ln4 = mhalf*(Kw + nz_invc); ln5 = half*Kc2
            elseif n == 2; ln1 = one(FT) - Kv2; ln2 = Ku; ln3 = Kv; ln4 = Kw; ln5 = -Kc2
            elseif n == 3; ln1 = half*(Kv2 - un_invc); ln2 = mhalf*(Ku - nx_invc); ln3 = mhalf*(Kv - ny_invc); ln4 = mhalf*(Kw - nz_invc); ln5 = half*Kc2
            elseif n == 4; ln1 = -ul; ln2 = lx; ln3 = ly; ln4 = lz; ln5 = zero(FT)
            else; ln1 = -um; ln2 = mx; ln3 = my; ln4 = mz; ln5 = zero(FT); end

            @inbounds V1 = ln1*U[i,j,k-3,1] + ln2*U[i,j,k-3,2] + ln3*U[i,j,k-3,3] + ln4*U[i,j,k-3,4] + ln5*U[i,j,k-3,5]
            @inbounds V2 = ln1*U[i,j,k-2,1] + ln2*U[i,j,k-2,2] + ln3*U[i,j,k-2,3] + ln4*U[i,j,k-2,4] + ln5*U[i,j,k-2,5]
            @inbounds V3 = ln1*U[i,j,k-1,1] + ln2*U[i,j,k-1,2] + ln3*U[i,j,k-1,3] + ln4*U[i,j,k-1,4] + ln5*U[i,j,k-1,5]
            @inbounds V4 = ln1*U[i,j,k,1]   + ln2*U[i,j,k,2]   + ln3*U[i,j,k,3]   + ln4*U[i,j,k,4]   + ln5*U[i,j,k,5]
            @inbounds V5 = ln1*U[i,j,k+1,1] + ln2*U[i,j,k+1,2] + ln3*U[i,j,k+1,3] + ln4*U[i,j,k+1,4] + ln5*U[i,j,k+1,5]
            @inbounds V6 = ln1*U[i,j,k+2,1] + ln2*U[i,j,k+2,2] + ln3*U[i,j,k+2,3] + ln4*U[i,j,k+2,4] + ln5*U[i,j,k+2,5]
            @inbounds V7 = ln1*U[i,j,k+3,1] + ln2*U[i,j,k+3,2] + ln3*U[i,j,k+3,3] + ln4*U[i,j,k+3,4] + ln5*U[i,j,k+3,5]
            valL = _eigen_char_weno_scalar(V1, V2, V3, V4, V5, V6, V7, ϕx, ss, false)

            @inbounds V1 = ln1*U[i,j,k+4,1] + ln2*U[i,j,k+4,2] + ln3*U[i,j,k+4,3] + ln4*U[i,j,k+4,4] + ln5*U[i,j,k+4,5]
            @inbounds V2 = ln1*U[i,j,k+3,1] + ln2*U[i,j,k+3,2] + ln3*U[i,j,k+3,3] + ln4*U[i,j,k+3,4] + ln5*U[i,j,k+3,5]
            @inbounds V3 = ln1*U[i,j,k+2,1] + ln2*U[i,j,k+2,2] + ln3*U[i,j,k+2,3] + ln4*U[i,j,k+2,4] + ln5*U[i,j,k+2,5]
            @inbounds V4 = ln1*U[i,j,k+1,1] + ln2*U[i,j,k+1,2] + ln3*U[i,j,k+1,3] + ln4*U[i,j,k+1,4] + ln5*U[i,j,k+1,5]
            @inbounds V5 = ln1*U[i,j,k,1]   + ln2*U[i,j,k,2]   + ln3*U[i,j,k,3]   + ln4*U[i,j,k,4]   + ln5*U[i,j,k,5]
            @inbounds V6 = ln1*U[i,j,k-1,1] + ln2*U[i,j,k-1,2] + ln3*U[i,j,k-1,3] + ln4*U[i,j,k-1,4] + ln5*U[i,j,k-1,5]
            @inbounds V7 = ln1*U[i,j,k-2,1] + ln2*U[i,j,k-2,2] + ln3*U[i,j,k-2,3] + ln4*U[i,j,k-2,4] + ln5*U[i,j,k-2,5]
            valR = _eigen_char_weno_scalar(V1, V2, V3, V4, V5, V6, V7, ϕx, ss, true)

            if n == 1; rn1=one(FT); rn2=u-nx*c; rn3=v-ny*c; rn4=w-nz*c; rn5=H-un*c
            elseif n == 2; rn1=one(FT); rn2=u; rn3=v; rn4=w; rn5=v2
            elseif n == 3; rn1=one(FT); rn2=u+nx*c; rn3=v+ny*c; rn4=w+nz*c; rn5=H+un*c
            elseif n == 4; rn1=zero(FT); rn2=lx; rn3=ly; rn4=lz; rn5=ul
            else; rn1=zero(FT); rn2=mx; rn3=my; rn4=mz; rn5=um; end

            ul1 += rn1 * valL; ul2 += rn2 * valL; ul3 += rn3 * valL; ul4 += rn4 * valL; ul5 += rn5 * valL
            ur1 += rn1 * valR; ur2 += rn2 * valR; ur3 += rn3 * valR; ur4 += rn4 * valR; ur5 += rn5 * valR
        end
        @static if Ncons == 5
            UL_vec = SVector{5, FT}(ul1, ul2, ul3, ul4, ul5)
            UR_vec = SVector{5, FT}(ur1, ur2, ur3, ur4, ur5)
        else
            UL_vec = SVector{Ncons, FT}(ntuple(m -> m == 1 ? ul1 : m == 2 ? ul2 : m == 3 ? ul3 : m == 4 ? ul4 : m == 5 ? ul5 : zero(FT), Val(Ncons)))
            UR_vec = SVector{Ncons, FT}(ntuple(m -> m == 1 ? ur1 : m == 2 ? ur2 : m == 3 ? ur3 : m == 4 ? ur4 : m == 5 ? ur5 : zero(FT), Val(Ncons)))
        end
    end

    # Failsafe: if reconstruction produces a non-physical state, fall back to 1st order.
    UL_vec = _eigen_reconstruct_failsafe(UL_vec, U, Q, i, j, k)
    UR_vec = _eigen_reconstruct_failsafe(UR_vec, U, Q, i, j, k + 1)

    # Hybrid flux: Continuous blending of KEP with an upwind Riemann flux
    flux_temp = Blend_Flux(UL_vec, UR_vec, nx, ny, nz, ϕx, hybrid_ϕ1, local_lin_ϕ, Val(splitMethodID), ch_glm)

    @inbounds for n = 1:Ncons
        Fz[i-NG+tangential_halo,j-NG+tangential_halo,
           k-NG+1,n] = flux_temp[n]*Area
    end
    return
end

@inline function _eigen_dir_bounds_ok(i, j, k, nxp, nyp, nzp, mode::Int32, ::Val{DIR}) where {DIR}
    th = STRUCTURED_FLUX_TANGENTIAL_HALO
    if DIR == 1
        if i > nxp + NG || j > nyp + NG + th || k > nzp + NG + th ||
           i < NG || j < NG + Int32(1) - th || k < NG + Int32(1) - th
            return false
        end
        if mode == Int32(1) && (i < NG + Int32(4) || i > nxp + NG - Int32(4)); return false; end
        if mode == Int32(2) && (i >= NG + Int32(4) && i <= nxp + NG - Int32(4)); return false; end
    elseif DIR == 2
        if i > nxp + NG + th || j > nyp + NG || k > nzp + NG + th ||
           i < NG + Int32(1) - th || j < NG || k < NG + Int32(1) - th
            return false
        end
        if mode == Int32(1) && (j < NG + Int32(4) || j > nyp + NG - Int32(4)); return false; end
        if mode == Int32(2) && (j >= NG + Int32(4) && j <= nyp + NG - Int32(4)); return false; end
    else
        if i > nxp + NG + th || j > nyp + NG + th || k > nzp + NG ||
           i < NG + Int32(1) - th || j < NG + Int32(1) - th || k < NG
            return false
        end
        if mode == Int32(1) && (k < NG + Int32(4) || k > nzp + NG - Int32(4)); return false; end
        if mode == Int32(2) && (k >= NG + Int32(4) && k <= nzp + NG - Int32(4)); return false; end
    end
    return true
end

@inline function _eigen_dir_phi_max(ϕ, i, j, k, ::Val{DIR}) where {DIR}
    @inbounds if DIR == 1
        return max(ϕ[i-2, j, k], ϕ[i-1, j, k], ϕ[i, j, k], ϕ[i+1, j, k], ϕ[i+2, j, k], ϕ[i+3, j, k])
    elseif DIR == 2
        return max(ϕ[i, j-2, k], ϕ[i, j-1, k], ϕ[i, j, k], ϕ[i, j+1, k], ϕ[i, j+2, k], ϕ[i, j+3, k])
    else
        return max(ϕ[i, j, k-2], ϕ[i, j, k-1], ϕ[i, j, k], ϕ[i, j, k+1], ϕ[i, j, k+2], ϕ[i, j, k+3])
    end
end

@inline function _eigen_dir_smooth_coeff(stencil_arr, Δstencil_arr, α_adapt::FT, i, j, k, m::Int, ::Val{DIR}) where {DIR}
    @inbounds if DIR == 1
        return stencil_arr[i, m] + α_adapt * Δstencil_arr[i, m]
    else
        return stencil_arr[j, k, m] + α_adapt * Δstencil_arr[j, k, m]
    end
end

@inline function _eigen_dir_coords(
    i0::Int32, j0::Int32, k0::Int32,
    dx_lin::Int32, dy_lin::Int32, dz_lin::Int32,
)
    if dx_lin > Int32(0)
        idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
        if idx > dx_lin * dy_lin * dz_lin
            return false, Int32(0), Int32(0), Int32(0)
        end
        u0 = (idx - Int32(1)) % UInt32
        udx = dx_lin % UInt32
        udy = dy_lin % UInt32
        t = Base.udiv_int(u0, udx)
        li = ((u0 - t * udx) % Int32) + Int32(1)
        lk_u = Base.udiv_int(t, udy)
        lj = ((t - lk_u * udy) % Int32) + Int32(1)
        lk = (lk_u % Int32) + Int32(1)
        return true, li + i0, lj + j0, lk + k0
    end
    return true,
        (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x + i0,
        (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y + j0,
        (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z + k0
end

@inline function _eigen_smooth_eval_side(
    U, Q, stencil_arr, Δstencil_arr, α_adapt::FT,
    i::Int32, j::Int32, k::Int32, ::Val{DIR}, ::Val{SIDE},
)::SVector{Ncons, FT} where {DIR, SIDE}
    @static if Ncons == 5
        off0 = SIDE === :L ? -Int32(3) : Int32(4)
        step = SIDE === :L ? Int32(1) : -Int32(1)
        di = DIR == 1 ? Int32(1) : Int32(0)
        dj = DIR == 2 ? Int32(1) : Int32(0)
        dk = DIR == 3 ? Int32(1) : Int32(0)
        u1 = zero(FT); u2 = zero(FT); u3 = zero(FT); u4 = zero(FT); u5 = zero(FT)
        @_gpu_nounroll for m in Int32(1):Int32(7)
            off = off0 + (m - Int32(1)) * step
            ii = i + off * di
            jj = j + off * dj
            kk = k + off * dk
            w = α_adapt == zero(FT) ?
                @inbounds(DIR == 1 ? stencil_arr[i, m] : stencil_arr[j, k, m]) :
                _eigen_dir_smooth_coeff(stencil_arr, Δstencil_arr, α_adapt, i, j, k, Int(m), Val(DIR))
            @inbounds begin
                u1 += w * _structured_state_component(U, Q, ii, jj, kk, 1)
                u2 += w * _structured_state_component(U, Q, ii, jj, kk, 2)
                u3 += w * _structured_state_component(U, Q, ii, jj, kk, 3)
                u4 += w * _structured_state_component(U, Q, ii, jj, kk, 4)
                u5 += w * _structured_state_component(U, Q, ii, jj, kk, 5)
            end
        end
        return SVector{5, FT}((u1, u2, u3, u4, u5))
    else
        if α_adapt == zero(FT)
            if DIR == 1
                @inbounds begin
                    w1 = stencil_arr[i, 1]; w2 = stencil_arr[i, 2]; w3 = stencil_arr[i, 3]; w4 = stencil_arr[i, 4]
                    w5 = stencil_arr[i, 5]; w6 = stencil_arr[i, 6]; w7 = stencil_arr[i, 7]
                end
            else
                @inbounds begin
                    w1 = stencil_arr[j, k, 1]; w2 = stencil_arr[j, k, 2]; w3 = stencil_arr[j, k, 3]; w4 = stencil_arr[j, k, 4]
                    w5 = stencil_arr[j, k, 5]; w6 = stencil_arr[j, k, 6]; w7 = stencil_arr[j, k, 7]
                end
            end
            return _eigen_smooth_reconstruct_state(U, Q, i, j, k, Val(DIR), Val(SIDE), w1, w2, w3, w4, w5, w6, w7)
        else
            w1 = _eigen_dir_smooth_coeff(stencil_arr, Δstencil_arr, α_adapt, i, j, k, 1, Val(DIR))
            w2 = _eigen_dir_smooth_coeff(stencil_arr, Δstencil_arr, α_adapt, i, j, k, 2, Val(DIR))
            w3 = _eigen_dir_smooth_coeff(stencil_arr, Δstencil_arr, α_adapt, i, j, k, 3, Val(DIR))
            w4 = _eigen_dir_smooth_coeff(stencil_arr, Δstencil_arr, α_adapt, i, j, k, 4, Val(DIR))
            w5 = _eigen_dir_smooth_coeff(stencil_arr, Δstencil_arr, α_adapt, i, j, k, 5, Val(DIR))
            w6 = _eigen_dir_smooth_coeff(stencil_arr, Δstencil_arr, α_adapt, i, j, k, 6, Val(DIR))
            w7 = _eigen_dir_smooth_coeff(stencil_arr, Δstencil_arr, α_adapt, i, j, k, 7, Val(DIR))
            return _eigen_smooth_reconstruct_state(U, Q, i, j, k, Val(DIR), Val(SIDE), w1, w2, w3, w4, w5, w6, w7)
        end
    end
end

@inline function _eigen_smooth_dir!(
    Q, U, ϕ, F_out, Area_arr, nx_arr, ny_arr, nz_arr, nxp, nyp, nzp,
    stencil_arr, Δstencil_arr, lin_phi_arr, stencil_R_arr, Δstencil_R_arr,
    ch_glm::FT, mode::Int32, i0::Int32, j0::Int32, k0::Int32,
    dx_lin::Int32, dy_lin::Int32, dz_lin::Int32, ::Val{DIR},
    precomputed_geom::Val{PG}=Val(false),
) where {DIR, PG}
    ok_coord, i, j, k = _eigen_dir_coords(i0, j0, k0, dx_lin, dy_lin, dz_lin)
    ok_coord || return
    _eigen_dir_bounds_ok(i, j, k, nxp, nyp, nzp, mode, Val(DIR)) || return

    ϕx = _eigen_dir_phi_max(ϕ, i, j, k, Val(DIR))
    if !(ϕx < hybrid_ϕ1)
        return
    end

    gi = DIR == 1 ? i + Int32(1) : i
    gj = DIR == 2 ? j + Int32(1) : j
    gk = DIR == 3 ? k + Int32(1) : k

    @inbounds local_lin_ϕ = DIR == 1 ? lin_phi_arr[i] : lin_phi_arr[j, k]
    α_adapt = (local_lin_ϕ >= one(FT) || ϕx <= zero(FT)) ? zero(FT) :
        min(ϕx * (one(FT) / hybrid_ϕ1), one(FT)) * (one(FT) - local_lin_ϕ)

    UL_vec = _eigen_reconstruct_failsafe(
        _eigen_smooth_eval_side(U, Q, stencil_arr, Δstencil_arr, α_adapt, i, j, k, Val(DIR), Val(:L)),
        U, Q, i, j, k,
    )
    UR_vec = _eigen_reconstruct_failsafe(
        _eigen_smooth_eval_side(U, Q, stencil_R_arr, Δstencil_R_arr, α_adapt, i, j, k, Val(DIR), Val(:R)),
        U, Q, gi, gj, gk,
    )

    if PG
        @inbounds nx = nx_arr[gi, gj, gk]
        @inbounds ny = ny_arr[gi, gj, gk]
        @inbounds nz = nz_arr[gi, gj, gk]
        Area_non_pg = zero(FT)
    else
        Area_non_pg, nx, ny, nz = structured_face_geometry(Area_arr, nx_arr, ny_arr, nz_arr, gi, gj, gk, Val(DIR))
    end

    flux_temp = Blend_Flux(UL_vec, UR_vec, nx, ny, nz, -one(FT), hybrid_ϕ1, local_lin_ϕ, Val(splitMethodID), ch_glm)
    Area = PG ? @inbounds(Area_arr[gi, gj, gk]) : Area_non_pg
    th = STRUCTURED_FLUX_TANGENTIAL_HALO
    fi = DIR == 1 ? i - NG + 1 : i - NG + th
    fj = DIR == 2 ? j - NG + 1 : j - NG + th
    fk = DIR == 3 ? k - NG + 1 : k - NG + th
    @static if Ncons == 5
        @inbounds begin
            F_out[fi, fj, fk, 1] = flux_temp[1] * Area
            F_out[fi, fj, fk, 2] = flux_temp[2] * Area
            F_out[fi, fj, fk, 3] = flux_temp[3] * Area
            F_out[fi, fj, fk, 4] = flux_temp[4] * Area
            F_out[fi, fj, fk, 5] = flux_temp[5] * Area
        end
    else
        @inbounds for n = 1:Ncons
            F_out[fi, fj, fk, n] = flux_temp[n] * Area
        end
    end
    return
end

@inline function _eigen_proj5(
    U, ii::Int32, jj::Int32, kk::Int32,
    ln1::FT, ln2::FT, ln3::FT, ln4::FT, ln5::FT,
)::FT
    @inbounds return ln1*U[ii, jj, kk, 1] + ln2*U[ii, jj, kk, 2] + ln3*U[ii, jj, kk, 3] +
                     ln4*U[ii, jj, kk, 4] + ln5*U[ii, jj, kk, 5]
end

@inline function _eigen_shock_dir!(
    Q, U, ϕ, S, F_out, Area_arr, nx_arr, ny_arr, nz_arr, nxp, nyp, nzp,
    lin_phi_arr, ch_glm::FT, mode::Int32, i0::Int32, j0::Int32, k0::Int32,
    dx_lin::Int32, dy_lin::Int32, dz_lin::Int32, ::Val{DIR},
    precomputed_geom::Val{PG}=Val(false),
) where {DIR, PG}
    ok_coord, i, j, k = _eigen_dir_coords(i0, j0, k0, dx_lin, dy_lin, dz_lin)
    ok_coord || return
    _eigen_dir_bounds_ok(i, j, k, nxp, nyp, nzp, mode, Val(DIR)) || return

    ϕx = _eigen_dir_phi_max(ϕ, i, j, k, Val(DIR))
    if ϕx < hybrid_ϕ1
        return
    end

    gi = DIR == 1 ? i + Int32(1) : i
    gj = DIR == 2 ? j + Int32(1) : j
    gk = DIR == 3 ? k + Int32(1) : k
    if PG
        @inbounds nx = nx_arr[gi, gj, gk]
        @inbounds ny = ny_arr[gi, gj, gk]
        @inbounds nz = nz_arr[gi, gj, gk]
        Area_non_pg = zero(FT)
    else
        Area_non_pg, nx, ny, nz = structured_face_geometry(Area_arr, nx_arr, ny_arr, nz_arr, gi, gj, gk, Val(DIR))
    end
    th = STRUCTURED_FLUX_TANGENTIAL_HALO
    fi = DIR == 1 ? i - NG + 1 : i - NG + th
    fj = DIR == 2 ? j - NG + 1 : j - NG + th
    fk = DIR == 3 ? k - NG + 1 : k - NG + th

    @static if equation_type == :MHD && !ct_mode
        UL_vec, UR_vec = _glm_characteristic_interface_states(
            Q, i, j, k, Val(DIR), nx, ny, nz, ch_glm, ϕx,
        )
    else
        @inbounds begin
            ρL = Q[i, j, k, 1]; ρR = Q[gi, gj, gk, 1]
            uL = Q[i, j, k, 2]; uR = Q[gi, gj, gk, 2]
            vL = Q[i, j, k, 3]; vR = Q[gi, gj, gk, 3]
            wL = Q[i, j, k, 4]; wR = Q[gi, gj, gk, 4]
            pL = Q[i, j, k, 5]; pR = Q[gi, gj, gk, 5]
        end
        if positivity_is_invalid(ρL, pL) || positivity_is_invalid(ρR, pR) ||
           !all(isfinite, (uL, uR, vL, vR, wL, wR))
            @inbounds for n = 1:Ncons
                F_out[fi, fj, fk, n] = FT(NaN)
            end
            return
        end

        sqρL = sqrt(max(zero(FT), ρL)); sqρR = sqrt(max(zero(FT), ρR))
        inv_sq = one(FT) / (sqρL + sqρR)
        u = (sqρL * uL + sqρR * uR) * inv_sq
        v = (sqρL * vL + sqρR * vR) * inv_sq
        w = (sqρL * wL + sqρR * wR) * inv_sq
        v2 = FT(0.5) * (u^2 + v^2 + w^2)
        c2 = (sqρL * (γ * pL / ρL) + sqρR * (γ * pR / ρR)) * inv_sq +
             (γ - one(FT)) * FT(0.5) * sqρL * sqρR * (inv_sq * inv_sq) *
             ((uR - uL)^2 + (vR - vL)^2 + (wR - wL)^2)
        H = v2 + c2 * (one(FT) / (γ - one(FT)))
        c = sqrt(max(zero(FT), c2))

        invc = one(FT) / c
        Kc2 = (γ - one(FT)) * (invc * invc)
        un = u*nx + v*ny + w*nz
        half = FT(0.5); mhalf = -FT(0.5)

        @inbounds ss = FT(2.0) / (S[gi, gj, gk] + S[i, j, k] + FT(1.0e-20))
        ul1 = zero(FT); ul2 = zero(FT); ul3 = zero(FT); ul4 = zero(FT); ul5 = zero(FT)
        ur1 = zero(FT); ur2 = zero(FT); ur3 = zero(FT); ur4 = zero(FT); ur5 = zero(FT)

        di = DIR == 1 ? Int32(1) : Int32(0)
        dj = DIR == 2 ? Int32(1) : Int32(0)
        dk = DIR == 3 ? Int32(1) : Int32(0)
        @_gpu_nounroll for iter = Int32(0):Int32(9)
            n = (iter >> Int32(1)) + Int32(1)
            side = iter & Int32(1)
            if n == Int32(1)
                Kv2 = v2 * Kc2; un_invc = un * invc
                ln1 = half*(Kv2 + un_invc); ln2 = mhalf*(Kc2*u + nx*invc); ln3 = mhalf*(Kc2*v + ny*invc); ln4 = mhalf*(Kc2*w + nz*invc); ln5 = half*Kc2
            elseif n == Int32(2)
                Kv2 = v2 * Kc2
                ln1 = one(FT) - Kv2; ln2 = Kc2*u; ln3 = Kc2*v; ln4 = Kc2*w; ln5 = -Kc2
            elseif n == Int32(3)
                Kv2 = v2 * Kc2; un_invc = un * invc
                ln1 = half*(Kv2 - un_invc); ln2 = mhalf*(Kc2*u - nx*invc); ln3 = mhalf*(Kc2*v - ny*invc); ln4 = mhalf*(Kc2*w - nz*invc); ln5 = half*Kc2
            elseif n == Int32(4)
                lx, ly, lz = _structured_euler_tangent_l(nx, ny, nz)
                ln1 = -(u*lx + v*ly + w*lz); ln2 = lx; ln3 = ly; ln4 = lz; ln5 = zero(FT)
            else
                mx, my, mz = _structured_euler_tangent_m(nx, ny, nz)
                ln1 = -(u*mx + v*my + w*mz); ln2 = mx; ln3 = my; ln4 = mz; ln5 = zero(FT)
            end

            off0 = side == Int32(0) ? Int32(-3) : Int32(4)
            step = side == Int32(0) ? Int32(1) : Int32(-1)
            V1 = _eigen_proj5(U, i + off0*di, j + off0*dj, k + off0*dk, ln1, ln2, ln3, ln4, ln5)
            o2 = off0 + step
            V2 = _eigen_proj5(U, i + o2*di, j + o2*dj, k + o2*dk, ln1, ln2, ln3, ln4, ln5)
            o3 = off0 + Int32(2)*step
            V3 = _eigen_proj5(U, i + o3*di, j + o3*dj, k + o3*dk, ln1, ln2, ln3, ln4, ln5)
            o4 = off0 + Int32(3)*step
            V4 = _eigen_proj5(U, i + o4*di, j + o4*dj, k + o4*dk, ln1, ln2, ln3, ln4, ln5)
            o5 = off0 + Int32(4)*step
            V5 = _eigen_proj5(U, i + o5*di, j + o5*dj, k + o5*dk, ln1, ln2, ln3, ln4, ln5)
            o6 = off0 + Int32(5)*step
            V6 = _eigen_proj5(U, i + o6*di, j + o6*dj, k + o6*dk, ln1, ln2, ln3, ln4, ln5)
            o7 = off0 + Int32(6)*step
            V7 = _eigen_proj5(U, i + o7*di, j + o7*dj, k + o7*dk, ln1, ln2, ln3, ln4, ln5)
            val = _eigen_char_weno_scalar(V1, V2, V3, V4, V5, V6, V7, ϕx, ss, side != Int32(0))

            if n == Int32(1)
                rn1 = one(FT); rn2 = u - nx*c; rn3 = v - ny*c; rn4 = w - nz*c; rn5 = H - un*c
            elseif n == Int32(2)
                rn1 = one(FT); rn2 = u; rn3 = v; rn4 = w; rn5 = v2
            elseif n == Int32(3)
                rn1 = one(FT); rn2 = u + nx*c; rn3 = v + ny*c; rn4 = w + nz*c; rn5 = H + un*c
            elseif n == Int32(4)
                lx, ly, lz = _structured_euler_tangent_l(nx, ny, nz)
                rn1 = zero(FT); rn2 = lx; rn3 = ly; rn4 = lz; rn5 = u*lx + v*ly + w*lz
            else
                mx, my, mz = _structured_euler_tangent_m(nx, ny, nz)
                rn1 = zero(FT); rn2 = mx; rn3 = my; rn4 = mz; rn5 = u*mx + v*my + w*mz
            end

            if side == Int32(0)
                ul1 += rn1 * val; ul2 += rn2 * val; ul3 += rn3 * val; ul4 += rn4 * val; ul5 += rn5 * val
            else
                ur1 += rn1 * val; ur2 += rn2 * val; ur3 += rn3 * val; ur4 += rn4 * val; ur5 += rn5 * val
            end
        end
        @static if Ncons == 5
            UL_vec = SVector{5, FT}(ul1, ul2, ul3, ul4, ul5)
            UR_vec = SVector{5, FT}(ur1, ur2, ur3, ur4, ur5)
        else
            UL_vec = SVector{Ncons, FT}(ntuple(m -> m == 1 ? ul1 : m == 2 ? ul2 : m == 3 ? ul3 : m == 4 ? ul4 : m == 5 ? ul5 : zero(FT), Val(Ncons)))
            UR_vec = SVector{Ncons, FT}(ntuple(m -> m == 1 ? ur1 : m == 2 ? ur2 : m == 3 ? ur3 : m == 4 ? ur4 : m == 5 ? ur5 : zero(FT), Val(Ncons)))
        end
    end

    UL_vec = _eigen_reconstruct_failsafe(UL_vec, U, Q, i, j, k)
    UR_vec = _eigen_reconstruct_failsafe(UR_vec, U, Q, gi, gj, gk)

    Area = PG ? @inbounds(Area_arr[gi, gj, gk]) : Area_non_pg
    @inbounds local_lin_ϕ = DIR == 1 ? lin_phi_arr[i] : lin_phi_arr[j, k]
    flux_temp = Blend_Flux(UL_vec, UR_vec, nx, ny, nz, ϕx, hybrid_ϕ1, local_lin_ϕ, Val(splitMethodID), ch_glm)
    @static if Ncons == 5
        @inbounds begin
            F_out[fi, fj, fk, 1] = flux_temp[1] * Area
            F_out[fi, fj, fk, 2] = flux_temp[2] * Area
            F_out[fi, fj, fk, 3] = flux_temp[3] * Area
            F_out[fi, fj, fk, 4] = flux_temp[4] * Area
            F_out[fi, fj, fk, 5] = flux_temp[5] * Area
        end
    else
        @inbounds for n = 1:Ncons
            F_out[fi, fj, fk, n] = flux_temp[n] * Area
        end
    end
    return
end

function Eigen_reconstruct_smooth_i(Q, U, ϕ, Fx, Areai, nxi, nyi, nzi, nxp, nyp, nzp,
                                    stencil_arr, Δstencil_arr, lin_phi_arr,
                                    stencil_R_arr, Δstencil_R_arr,
                                    ch_glm::FT=one(FT), mode::Int32=Int32(0),
                                    i0::Int32=Int32(0), j0::Int32=Int32(0), k0::Int32=Int32(0),
                                    dx_lin::Int32=Int32(0), dy_lin::Int32=Int32(0), dz_lin::Int32=Int32(0),
                                    precomputed_geom::Val{PG}=Val(false)) where {PG}
    _eigen_smooth_dir!(
        Q, U, ϕ, Fx, Areai, nxi, nyi, nzi, nxp, nyp, nzp,
        stencil_arr, Δstencil_arr, lin_phi_arr, stencil_R_arr, Δstencil_R_arr,
        ch_glm, mode, i0, j0, k0, dx_lin, dy_lin, dz_lin, Val(1), Val(PG),
    )
    return
end

function Eigen_reconstruct_smooth_j(Q, U, ϕ, Fy, Areaj, nxj, nyj, nzj, nxp, nyp, nzp,
                                    stencil_arr, Δstencil_arr, lin_phi_arr,
                                    stencil_R_arr, Δstencil_R_arr,
                                    ch_glm::FT=one(FT), mode::Int32=Int32(0),
                                    i0::Int32=Int32(0), j0::Int32=Int32(0), k0::Int32=Int32(0),
                                    dx_lin::Int32=Int32(0), dy_lin::Int32=Int32(0), dz_lin::Int32=Int32(0),
                                    precomputed_geom::Val{PG}=Val(false)) where {PG}
    _eigen_smooth_dir!(
        Q, U, ϕ, Fy, Areaj, nxj, nyj, nzj, nxp, nyp, nzp,
        stencil_arr, Δstencil_arr, lin_phi_arr, stencil_R_arr, Δstencil_R_arr,
        ch_glm, mode, i0, j0, k0, dx_lin, dy_lin, dz_lin, Val(2), Val(PG),
    )
    return
end

function Eigen_reconstruct_smooth_k(Q, U, ϕ, Fz, Areak, nxk, nyk, nzk, nxp, nyp, nzp,
                                    stencil_arr, Δstencil_arr, lin_phi_arr,
                                    stencil_R_arr, Δstencil_R_arr,
                                    ch_glm::FT=one(FT), mode::Int32=Int32(0),
                                    i0::Int32=Int32(0), j0::Int32=Int32(0), k0::Int32=Int32(0),
                                    dx_lin::Int32=Int32(0), dy_lin::Int32=Int32(0), dz_lin::Int32=Int32(0),
                                    precomputed_geom::Val{PG}=Val(false)) where {PG}
    _eigen_smooth_dir!(
        Q, U, ϕ, Fz, Areak, nxk, nyk, nzk, nxp, nyp, nzp,
        stencil_arr, Δstencil_arr, lin_phi_arr, stencil_R_arr, Δstencil_R_arr,
        ch_glm, mode, i0, j0, k0, dx_lin, dy_lin, dz_lin, Val(3), Val(PG),
    )
    return
end

function Eigen_reconstruct_shock_i(Q, U, ϕ, S, Fx, Areai, nxi, nyi, nzi, nxp, nyp, nzp,
                                   lin_phi_arr, ch_glm::FT=one(FT), mode::Int32=Int32(0),
                                   i0::Int32=Int32(0), j0::Int32=Int32(0), k0::Int32=Int32(0),
                                   dx_lin::Int32=Int32(0), dy_lin::Int32=Int32(0), dz_lin::Int32=Int32(0),
                                   precomputed_geom::Val{PG}=Val(false)) where {PG}
    _eigen_shock_dir!(
        Q, U, ϕ, S, Fx, Areai, nxi, nyi, nzi, nxp, nyp, nzp,
        lin_phi_arr, ch_glm, mode, i0, j0, k0, dx_lin, dy_lin, dz_lin, Val(1), Val(PG),
    )
    return
end

function Eigen_reconstruct_shock_j(Q, U, ϕ, S, Fy, Areaj, nxj, nyj, nzj, nxp, nyp, nzp,
                                   lin_phi_arr, ch_glm::FT=one(FT), mode::Int32=Int32(0),
                                   i0::Int32=Int32(0), j0::Int32=Int32(0), k0::Int32=Int32(0),
                                   dx_lin::Int32=Int32(0), dy_lin::Int32=Int32(0), dz_lin::Int32=Int32(0),
                                   precomputed_geom::Val{PG}=Val(false)) where {PG}
    _eigen_shock_dir!(
        Q, U, ϕ, S, Fy, Areaj, nxj, nyj, nzj, nxp, nyp, nzp,
        lin_phi_arr, ch_glm, mode, i0, j0, k0, dx_lin, dy_lin, dz_lin, Val(2), Val(PG),
    )
    return
end

function Eigen_reconstruct_shock_k(Q, U, ϕ, S, Fz, Areak, nxk, nyk, nzk, nxp, nyp, nzp,
                                   lin_phi_arr, ch_glm::FT=one(FT), mode::Int32=Int32(0),
                                   i0::Int32=Int32(0), j0::Int32=Int32(0), k0::Int32=Int32(0),
                                   dx_lin::Int32=Int32(0), dy_lin::Int32=Int32(0), dz_lin::Int32=Int32(0),
                                   precomputed_geom::Val{PG}=Val(false)) where {PG}
    _eigen_shock_dir!(
        Q, U, ϕ, S, Fz, Areak, nxk, nyk, nzk, nxp, nyp, nzp,
        lin_phi_arr, ch_glm, mode, i0, j0, k0, dx_lin, dy_lin, dz_lin, Val(3), Val(PG),
    )
    return
end
