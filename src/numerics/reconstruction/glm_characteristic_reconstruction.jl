# GLM uses the seven-wave MHD basis plus the independent (Bn, psi) system.
# See Mignone, Tzeferacos & Bodo (2010), section 3.1:
# https://arxiv.org/abs/1001.2832
# Shared MHD algebra is in ct_state.jl; no CT face storage is used here.

@inline function _glm_scalar_face(values::SVector{7,T}, sensor::T) where {T}
    # Center and normalize each wave before forming smoothness indicators.
    # This keeps the same stencil meaningful for both SI magnetic fields and
    # fluid variables, and makes a constant wave exactly constant.
    center = values[4]
    delta = values .- center
    scale = maximum(abs, delta)
    scale == zero(T) && return center
    v = delta / scale
    if sensor < hybrid_ϕ2
        reconstructed = weno7_face_left(v, one(T))
    elseif sensor < hybrid_ϕ3
        a,b,c,d,e = v[2],v[3],v[4],v[5],v[6]
        beta1 = T(13)*(a-T(2)*b+c)^2 + T(3)*(a-T(4)*b+T(3)*c)^2
        beta2 = T(13)*(b-T(2)*c+d)^2 + T(3)*(b-d)^2
        beta3 = T(13)*(c-T(2)*d+e)^2 + T(3)*(T(3)*c-T(4)*d+e)^2
        epsilon = T === Float64 ? T(1e-12) : T(1e-6)
        den1,den2,den3 = epsilon+beta1,epsilon+beta2,epsilon+beta3
        tau = abs(beta1-beta3)
        @static if weno_z
            a1 = one(T)+tau/den1
            a2 = T(6)*(one(T)+tau/den2)
            a3 = T(3)*(one(T)+tau/den3)
        else
            a1,a2,a3 = inv(den1^2),T(6)/den2^2,T(3)/den3^2
        end
        reconstructed = (
            a1*(T(2)*a-T(7)*b+T(11)*c) +
            a2*(-b+T(5)*c+T(2)*d) + a3*(T(2)*c+T(5)*d-e)
        ) / (T(6)*(a1+a2+a3))
    else
        left,right = v[4]-v[3],v[5]-v[4]
        slope = left*right > zero(T) ? copysign(min(abs(left),abs(right)),left) : zero(T)
        reconstructed = v[4]+T(0.5)*slope
    end
    return center + scale*reconstructed
end

@inline function _glm_normal_field(W::SVector{9,T}, frame) where {T}
    return W[6]*frame[1] + W[7]*frame[2] + W[8]*frame[3]
end

@inline function glm_characteristic_interface_primitives(
    stencil::NTuple{8,SVector{9,T}}, nx::T, ny::T, nz::T,
    ch::T, sensor::T, gamma::T,
) where {T}
    frame = ct_mhd_local_frame(nx,ny,nz)
    inv_ch = ch > zero(T) ? one(T) / ch : zero(T)
    # The positive cleaning wave comes from the left, the negative from the
    # right. Reversing the right stencil permits the same scalar interpolator.
    plus = SVector{7,T}(ntuple(Val(7)) do s
        W = stencil[s]
        T(0.5)*(_glm_normal_field(W,frame) + W[9]*inv_ch)
    end)
    minus = SVector{7,T}(ntuple(Val(7)) do s
        W = stencil[9-s]
        T(0.5)*(_glm_normal_field(W,frame) - W[9]*inv_ch)
    end)
    plus_face = _glm_scalar_face(plus,sensor)
    minus_face = _glm_scalar_face(minus,sensor)
    bn = plus_face + minus_face
    psi = ch*(plus_face-minus_face)

    reference = T(0.5)*(ct_mhd_global_to_local(stencil[4],frame) +
                        ct_mhd_global_to_local(stencil[5],frame))
    gamma_eff = @static if @isdefined(isothermal_mhd) && isothermal_mhd
        one(T)
    else
        gamma
    end
    basis = ct_mhd_characteristic_basis(reference,bn,gamma_eff)
    projected = ntuple(Val(8)) do s
        ct_mhd_primitive_to_characteristic(
            basis,ct_mhd_global_to_local(stencil[s],frame)-reference,
        )
    end
    left_waves = SVector{7,T}(ntuple(Val(7)) do wave
        _glm_scalar_face(SVector{7,T}(ntuple(s->projected[s][wave],Val(7))),sensor)
    end)
    right_waves = SVector{7,T}(ntuple(Val(7)) do wave
        _glm_scalar_face(SVector{7,T}(ntuple(s->projected[9-s][wave],Val(7))),sensor)
    end)
    left = reference + ct_mhd_characteristic_to_primitive(basis,left_waves)
    right = reference + ct_mhd_characteristic_to_primitive(basis,right_waves)
    @static if @isdefined(isothermal_mhd) && isothermal_mhd
        left = setindex(left, left[1] * T(Rg) * T(isothermal_temperature), 5)
        right = setindex(right, right[1] * T(Rg) * T(isothermal_temperature), 5)
    end
    # Revert an inadmissible MHD reconstruction to its donor cell, retaining
    # the common GLM solution so Bn and psi fluxes remain consistent.
    if !(all(isfinite,left) && left[1] > zero(T) && left[5] > zero(T))
        left = ct_mhd_global_to_local(stencil[4],frame)
        @static if @isdefined(isothermal_mhd) && isothermal_mhd
            left = setindex(left, left[1] * T(Rg) * T(isothermal_temperature), 5)
        end
    end
    if !(all(isfinite,right) && right[1] > zero(T) && right[5] > zero(T))
        right = ct_mhd_global_to_local(stencil[5],frame)
        @static if @isdefined(isothermal_mhd) && isothermal_mhd
            right = setindex(right, right[1] * T(Rg) * T(isothermal_temperature), 5)
        end
    end
    return ct_mhd_local_to_global(left,psi,bn,frame),
           ct_mhd_local_to_global(right,psi,bn,frame)
end

@inline function _glm_characteristic_interface_states(
    Q,i,j,k,::Val{DIRECTION},nx,ny,nz,ch,sensor,
) where {DIRECTION}
    stencil = ntuple(Val(8)) do s
        offset = Int32(s-4)
        ct_primitive_state(Q,
            i+(DIRECTION==1 ? offset : Int32(0)),
            j+(DIRECTION==2 ? offset : Int32(0)),
            k+(DIRECTION==3 ? offset : Int32(0)))
    end
    left,right = glm_characteristic_interface_primitives(stencil,nx,ny,nz,ch,sensor,γ)
    # Val(0) preserves all three reconstructed magnetic components and psi.
    return ct_primitive_to_conservative(left,Val(0),zero(FT),γ),
           ct_primitive_to_conservative(right,Val(0),zero(FT),γ)
end
