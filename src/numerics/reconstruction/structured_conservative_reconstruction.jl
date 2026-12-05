# Directional conservative- and primitive-variable reconstruction for the
# structured solver.  Conser_* and Prim_* are separate public kernels; their
# common setup and finish stages are shared by _structured_reconstruct_*.

if !@isdefined(reconstruction) || !@isdefined(RECONSTRUCTION_PRIMITIVE) ||
   !@isdefined(CT_POSITIVITY_DIAGNOSTICS)
    Base.include(@__MODULE__, joinpath(@__DIR__, "..", "..", "core", "config", "reconstruction_config.jl"))
end

if !@isdefined(_structured_reconstructed_state_admissible)
    include(joinpath(@__DIR__, "reconstructed_state_admissibility.jl"))
end
# Public directional entry points.  The mode is fixed by the function name;
# neither entry reads the global reconstruction policy.
@inline function Conser_reconstruct_i(
        Q, U, ϕ, S, Fx, rho_sum_x, Areai, nxi, nyi, nzi, nxp, nyp, nzp,
        stencil_arr, Δstencil_arr, lin_phi_arr,
        stencil_R_arr, Δstencil_R_arr,
        ch_glm::FT, mode::Int32, Bx_face_CT,
        cache_i, Vol, dt_stage::FT,
        rk_stage::Int32, pos_meta, pos_values,
        B0x_face_CT=nothing, B0_cell_CT=nothing,
        em_capture=nothing, producer_flux_capture=nothing,
        rho_e_aux=nothing,
        interface_trace_capture=nothing,
        interface_trace_target_i=0, interface_trace_target_j=0,
        interface_trace_target_k=0)
    return _structured_reconstruct_i(
        _conser_core_i, Q, U, ϕ, S, Fx, rho_sum_x, Areai, nxi, nyi, nzi, nxp, nyp, nzp,
        stencil_arr, Δstencil_arr, lin_phi_arr, stencil_R_arr, Δstencil_R_arr,
        ch_glm, mode, Bx_face_CT, cache_i, Vol, dt_stage, rk_stage,
        pos_meta, pos_values, B0x_face_CT, B0_cell_CT, em_capture,
        producer_flux_capture, rho_e_aux, interface_trace_capture,
        interface_trace_target_i, interface_trace_target_j, interface_trace_target_k,
    )
end

@inline function Prim_reconstruct_i(
        Q, U, ϕ, S, Fx, rho_sum_x, Areai, nxi, nyi, nzi, nxp, nyp, nzp,
        stencil_arr, Δstencil_arr, lin_phi_arr,
        stencil_R_arr, Δstencil_R_arr,
        ch_glm::FT, mode::Int32, Bx_face_CT,
        cache_i, Vol, dt_stage::FT,
        rk_stage::Int32, pos_meta, pos_values,
        B0x_face_CT=nothing, B0_cell_CT=nothing,
        em_capture=nothing, producer_flux_capture=nothing,
        rho_e_aux=nothing,
        interface_trace_capture=nothing,
        interface_trace_target_i=0, interface_trace_target_j=0,
        interface_trace_target_k=0)
    return _structured_reconstruct_i(
        _prim_core_i, Q, U, ϕ, S, Fx, rho_sum_x, Areai, nxi, nyi, nzi, nxp, nyp, nzp,
        stencil_arr, Δstencil_arr, lin_phi_arr, stencil_R_arr, Δstencil_R_arr,
        ch_glm, mode, Bx_face_CT, cache_i, Vol, dt_stage, rk_stage,
        pos_meta, pos_values, B0x_face_CT, B0_cell_CT, em_capture,
        producer_flux_capture, rho_e_aux, interface_trace_capture,
        interface_trace_target_i, interface_trace_target_j, interface_trace_target_k,
    )
end

@inline function Conser_reconstruct_j(
        Q, U, ϕ, S, Fy, rho_sum_y, Areaj, nxj, nyj, nzj, nxp, nyp, nzp,
        stencil_arr, Δstencil_arr, lin_phi_arr,
        stencil_R_arr, Δstencil_R_arr,
        ch_glm::FT, mode::Int32, By_face_CT,
        cache_j, Vol, dt_stage::FT,
        rk_stage::Int32, pos_meta, pos_values,
        B0y_face_CT=nothing, B0_cell_CT=nothing,
        em_capture=nothing, producer_flux_capture=nothing,
        rho_e_aux=nothing,
        interface_trace_capture=nothing,
        interface_trace_target_i=0, interface_trace_target_j=0,
        interface_trace_target_k=0)
    return _structured_reconstruct_j(
        _conser_core_j, Q, U, ϕ, S, Fy, rho_sum_y, Areaj, nxj, nyj, nzj, nxp, nyp, nzp,
        stencil_arr, Δstencil_arr, lin_phi_arr, stencil_R_arr, Δstencil_R_arr,
        ch_glm, mode, By_face_CT, cache_j, Vol, dt_stage, rk_stage,
        pos_meta, pos_values, B0y_face_CT, B0_cell_CT, em_capture,
        producer_flux_capture, rho_e_aux, interface_trace_capture,
        interface_trace_target_i, interface_trace_target_j, interface_trace_target_k,
    )
end

@inline function Prim_reconstruct_j(
        Q, U, ϕ, S, Fy, rho_sum_y, Areaj, nxj, nyj, nzj, nxp, nyp, nzp,
        stencil_arr, Δstencil_arr, lin_phi_arr,
        stencil_R_arr, Δstencil_R_arr,
        ch_glm::FT, mode::Int32, By_face_CT,
        cache_j, Vol, dt_stage::FT,
        rk_stage::Int32, pos_meta, pos_values,
        B0y_face_CT=nothing, B0_cell_CT=nothing,
        em_capture=nothing, producer_flux_capture=nothing,
        rho_e_aux=nothing,
        interface_trace_capture=nothing,
        interface_trace_target_i=0, interface_trace_target_j=0,
        interface_trace_target_k=0)
    return _structured_reconstruct_j(
        _prim_core_j, Q, U, ϕ, S, Fy, rho_sum_y, Areaj, nxj, nyj, nzj, nxp, nyp, nzp,
        stencil_arr, Δstencil_arr, lin_phi_arr, stencil_R_arr, Δstencil_R_arr,
        ch_glm, mode, By_face_CT, cache_j, Vol, dt_stage, rk_stage,
        pos_meta, pos_values, B0y_face_CT, B0_cell_CT, em_capture,
        producer_flux_capture, rho_e_aux, interface_trace_capture,
        interface_trace_target_i, interface_trace_target_j, interface_trace_target_k,
    )
end

@inline function Conser_reconstruct_k(
        Q, U, ϕ, S, Fz, rho_sum_z, Areak, nxk, nyk, nzk, nxp, nyp, nzp,
        stencil_arr, Δstencil_arr, lin_phi_arr,
        stencil_R_arr, Δstencil_R_arr,
        ch_glm::FT, mode::Int32, Bz_face_CT,
        cache_k, Vol, dt_stage::FT,
        rk_stage::Int32, pos_meta, pos_values,
        B0z_face_CT=nothing, B0_cell_CT=nothing,
        em_capture=nothing, producer_flux_capture=nothing,
        rho_e_aux=nothing,
        interface_trace_capture=nothing,
        interface_trace_target_i=0, interface_trace_target_j=0,
        interface_trace_target_k=0)
    return _structured_reconstruct_k(
        _conser_core_k, Q, U, ϕ, S, Fz, rho_sum_z, Areak, nxk, nyk, nzk, nxp, nyp, nzp,
        stencil_arr, Δstencil_arr, lin_phi_arr, stencil_R_arr, Δstencil_R_arr,
        ch_glm, mode, Bz_face_CT, cache_k, Vol, dt_stage, rk_stage,
        pos_meta, pos_values, B0z_face_CT, B0_cell_CT, em_capture,
        producer_flux_capture, rho_e_aux, interface_trace_capture,
        interface_trace_target_i, interface_trace_target_j, interface_trace_target_k,
    )
end

@inline function Prim_reconstruct_k(
        Q, U, ϕ, S, Fz, rho_sum_z, Areak, nxk, nyk, nzk, nxp, nyp, nzp,
        stencil_arr, Δstencil_arr, lin_phi_arr,
        stencil_R_arr, Δstencil_R_arr,
        ch_glm::FT, mode::Int32, Bz_face_CT,
        cache_k, Vol, dt_stage::FT,
        rk_stage::Int32, pos_meta, pos_values,
        B0z_face_CT=nothing, B0_cell_CT=nothing,
        em_capture=nothing, producer_flux_capture=nothing,
        rho_e_aux=nothing,
        interface_trace_capture=nothing,
        interface_trace_target_i=0, interface_trace_target_j=0,
        interface_trace_target_k=0)
    return _structured_reconstruct_k(
        _prim_core_k, Q, U, ϕ, S, Fz, rho_sum_z, Areak, nxk, nyk, nzk, nxp, nyp, nzp,
        stencil_arr, Δstencil_arr, lin_phi_arr, stencil_R_arr, Δstencil_R_arr,
        ch_glm, mode, Bz_face_CT, cache_k, Vol, dt_stage, rk_stage,
        pos_meta, pos_values, B0z_face_CT, B0_cell_CT, em_capture,
        producer_flux_capture, rho_e_aux, interface_trace_capture,
        interface_trace_target_i, interface_trace_target_j, interface_trace_target_k,
    )
end


@inline function _conser_core_i(
        Q, U, S, i, j, k, ϕx, local_lin_ϕ,
        stencil_arr, Δstencil_arr, stencil_R_arr, Δstencil_R_arr,
        nx, ny, nz, _Bn_geometry, pos_meta, pos_values)
    UL_final = MVector{Ncons, FT}(ntuple(_ -> zero(FT), Val(Ncons)))
    UR_final = MVector{Ncons, FT}(ntuple(_ -> zero(FT), Val(Ncons)))
    if ϕx < hybrid_ϕ1
        α_adapt = min(ϕx / hybrid_ϕ1, one(FT)) * (one(FT) - local_lin_ϕ)
        # Left-state weights
        @inbounds L1 = stencil_arr[i,1] + α_adapt * Δstencil_arr[i,1]; @inbounds L2 = stencil_arr[i,2] + α_adapt * Δstencil_arr[i,2]
        @inbounds L3 = stencil_arr[i,3] + α_adapt * Δstencil_arr[i,3]; @inbounds L4 = stencil_arr[i,4] + α_adapt * Δstencil_arr[i,4]
        @inbounds L5 = stencil_arr[i,5] + α_adapt * Δstencil_arr[i,5]; @inbounds L6 = stencil_arr[i,6] + α_adapt * Δstencil_arr[i,6]
        @inbounds L7 = stencil_arr[i,7] + α_adapt * Δstencil_arr[i,7]
        for n = 1:Ncons
            @inbounds v1 = _structured_state_component(U,Q,i-3,j,k,n); v2 = _structured_state_component(U,Q,i-2,j,k,n); v3 = _structured_state_component(U,Q,i-1,j,k,n)
            @inbounds v4 = _structured_state_component(U,Q,i,j,k,n); v5 = _structured_state_component(U,Q,i+1,j,k,n); v6 = _structured_state_component(U,Q,i+2,j,k,n); v7 = _structured_state_component(U,Q,i+3,j,k,n)
            UL_final[n] = L1*v1 + L2*v2 + L3*v3 + L4*v4 + L5*v5 + L6*v6 + L7*v7
        end
        # Right-state weights (temporal register reuse)
        @inbounds L1 = stencil_R_arr[i,1] + α_adapt * Δstencil_R_arr[i,1]; @inbounds L2 = stencil_R_arr[i,2] + α_adapt * Δstencil_R_arr[i,2]
        @inbounds L3 = stencil_R_arr[i,3] + α_adapt * Δstencil_R_arr[i,3]; @inbounds L4 = stencil_R_arr[i,4] + α_adapt * Δstencil_R_arr[i,4]
        @inbounds L5 = stencil_R_arr[i,5] + α_adapt * Δstencil_R_arr[i,5]; @inbounds L6 = stencil_R_arr[i,6] + α_adapt * Δstencil_R_arr[i,6]
        @inbounds L7 = stencil_R_arr[i,7] + α_adapt * Δstencil_R_arr[i,7]
        for n = 1:Ncons
            @inbounds r1 = _structured_state_component(U,Q,i+4,j,k,n); r2 = _structured_state_component(U,Q,i+3,j,k,n); r3 = _structured_state_component(U,Q,i+2,j,k,n)
            @inbounds r4 = _structured_state_component(U,Q,i+1,j,k,n); r5 = _structured_state_component(U,Q,i,j,k,n); r6 = _structured_state_component(U,Q,i-1,j,k,n); r7 = _structured_state_component(U,Q,i-2,j,k,n)
            UR_final[n] = L1*r1 + L2*r2 + L3*r3 + L4*r4 + L5*r5 + L6*r6 + L7*r7
        end


    # ==============================
    # 分支 B: 间断???(特征分解模式)
    # ==============================
    else
        WENOϵ1 = FT(1.0e-10); WENOϵ2 = FT(1.0e-8)
        tmp1 = one(FT)/FT(12.0); tmp2 = one(FT)/FT(6.0e0)
        @inbounds ss = FT(2.0)/(S[i+1, j, k] + S[i, j, k])

        for n = 1:Ncons

            # 2b. 投影 U -> V (Component-wise Reconstruction)
            @inbounds V1L = _structured_state_component(U,Q,i-3,j,k,n)
            @inbounds V2L = _structured_state_component(U,Q,i-2,j,k,n)
            @inbounds V3L = _structured_state_component(U,Q,i-1,j,k,n)
            @inbounds V4L = _structured_state_component(U,Q,i,j,k,n)
            @inbounds V5L = _structured_state_component(U,Q,i+1,j,k,n)
            @inbounds V6L = _structured_state_component(U,Q,i+2,j,k,n)
            @inbounds V7L = _structured_state_component(U,Q,i+3,j,k,n)

            @inbounds V1R = _structured_state_component(U,Q,i+4,j,k,n)
            @inbounds V2R = _structured_state_component(U,Q,i+3,j,k,n)
            @inbounds V3R = _structured_state_component(U,Q,i+2,j,k,n)
            @inbounds V4R = _structured_state_component(U,Q,i+1,j,k,n)
            @inbounds V5R = _structured_state_component(U,Q,i,j,k,n)
            @inbounds V6R = _structured_state_component(U,Q,i-1,j,k,n)
            @inbounds V7R = _structured_state_component(U,Q,i-2,j,k,n)

            valL = zero(FT); valR = zero(FT)

            # 2c. WENO Reconstruction
            if ϕx < hybrid_ϕ2 # WENO7
                samplesL = SVector{7,FT}(V1L, V2L, V3L, V4L, V5L, V6L, V7L)
                samplesR = SVector{7,FT}(V7R, V6R, V5R, V4R, V3R, V2R, V1R)
                valL = weno7_face_left(samplesL, ss)
                valR = weno7_face_right(samplesR, ss)

                # ... (valL ???valR 计算完毕) ...

            # ===  WENO5 分支 ===
            elseif ϕx < hybrid_ϕ3 # WENO5
                # ...
                # V2L (i-2), V3L (i-1), V4L (i), V5L (i+1), V6L (i+2)
                # 对应标准 WENO5 ???v1...v5

                # Left Side
                # Beta 1: (13/12)(v1-2v2+v3)^2 + (1/4)(v1-4v2+3v3)^2
                t1 = V2L - FT(2.0)*V3L + V4L; t2 = V2L - FT(4.0)*V3L + FT(3.0)*V4L
                s1L = FT(13.0) * t1*t1 + FT(3.0) * t2*t2

                # Beta 2: (13/12)(v2-2v3+v4)^2 + (1/4)(v2-v4)^2
                t1 = V3L - FT(2.0)*V4L + V5L; t2 = V3L - V5L
                s2L = FT(13.0) * t1*t1 + FT(3.0) * t2*t2

                # Beta 3: (13/12)(v3-2v4+v5)^2 + (1/4)(3v3-4v4+v5)^2
                t1 = V4L - FT(2.0)*V5L + V6L; t2 = FT(3.0)*V4L - FT(4.0)*V5L + V6L
                s3L = FT(13.0) * t1*t1 + FT(3.0) * t2*t2

                # Weights (d0=1/10, d1=6/10, d2=3/10 -> relative 1, 6, 3)
                t_d1L = WENOϵ2 + s1L*ss; t_resourceL = WENOϵ2 + s2L*ss; t_d3L = WENOϵ2 + s3L*ss
                @static if weno_z
                    τ5L = abs(s1L - s3L) * ss
                    α1L = one(FT)*(one(FT)+τ5L/t_d1L)
                    α2L = FT(6.0e0)*(one(FT)+τ5L/t_resourceL)
                    α3L = FT(3.0)*(one(FT)+τ5L/t_d3L)
                else
                    α1L = one(FT)/(t_d1L * t_d1L)
                    α2L = FT(6.0e0)/(t_resourceL * t_resourceL)
                    α3L = FT(3.0)/(t_d3L * t_d3L)
                end
                invsumL = one(FT)/(α1L+α2L+α3L)

                # Candidates
                v1 = FT(2.0)*V2L - FT(7.0e0)*V3L + FT(11.0)*V4L
                v2 = -one(FT)*V3L + FT(5.0e0)*V4L + FT(2.0)*V5L
                v3 = FT(2.0)*V4L + FT(5.0e0)*V5L - one(FT)*V6L

                valL = invsumL * (α1L*v1 + α2L*v2 + α3L*v3) * tmp2 # tmp2 is 1/6

                # Right Side (Symmetric)
                # Use V2R...V6R
                t1 = V2R - FT(2.0)*V3R + V4R; t2 = V2R - FT(4.0)*V3R + FT(3.0)*V4R
                s1R = FT(13.0) * t1*t1 + FT(3.0) * t2*t2
                t1 = V3R - FT(2.0)*V4R + V5R; t2 = V3R - V5R
                s2R = FT(13.0) * t1*t1 + FT(3.0) * t2*t2
                t1 = V4R - FT(2.0)*V5R + V6R; t2 = FT(3.0)*V4R - FT(4.0)*V5R + V6R
                s3R = FT(13.0) * t1*t1 + FT(3.0) * t2*t2

                t_d1R = WENOϵ2 + s1R*ss; t_resourceR = WENOϵ2 + s2R*ss; t_d3R = WENOϵ2 + s3R*ss
                @static if weno_z
                    τ5R = abs(s1R - s3R) * ss
                    α1R = one(FT)*(one(FT)+τ5R/t_d1R)
                    α2R = FT(6.0e0)*(one(FT)+τ5R/t_resourceR)
                    α3R = FT(3.0)*(one(FT)+τ5R/t_d3R)
                else
                    α1R = one(FT)/(t_d1R * t_d1R)
                    α2R = FT(6.0e0)/(t_resourceR * t_resourceR)
                    α3R = FT(3.0)/(t_d3R * t_d3R)
                end
                invsumR = one(FT)/(α1R+α2R+α3R)

                v1 = FT(2.0)*V2R - FT(7.0e0)*V3R + FT(11.0)*V4R
                v2 = -one(FT)*V3R + FT(5.0e0)*V4R + FT(2.0)*V5R
                v3 = FT(2.0)*V4R + FT(5.0e0)*V5R - one(FT)*V6R

                valR = invsumR * (α1R*v1 + α2R*v2 + α3R*v3) * tmp2

            else # Minmod
                valL = V4L + FT(0.5)*minmod(V4L - V3L, V5L - V4L)
                valR = V4R - FT(0.5)*minmod(V3R - V4R, V4R - V5R)
            end

            UL_final[n] = valL; UR_final[n] = valR
        end
    end

    @inbounds _ρL = UL_final[1]; _ρR = UR_final[1]
    _ρuL2 = UL_final[2]^2 + UL_final[3]^2 + UL_final[4]^2
    _ρuR2 = UR_final[2]^2 + UR_final[3]^2 + UR_final[4]^2
    @static if equation_type == :MHD
        _B2L = UL_final[6]^2 + UL_final[7]^2 + UL_final[8]^2
        _B2R = UR_final[6]^2 + UR_final[7]^2 + UR_final[8]^2
    else
        _B2L = zero(FT)
        _B2R = zero(FT)
    end
    _rho_min, _ei_min = _structured_reconstruction_floors()
    _psiL_ok = @static if Ncons >= 9; isfinite(UL_final[9]); else; true; end
    _psiR_ok = @static if Ncons >= 9; isfinite(UR_final[9]); else; true; end
    if !_structured_reconstructed_state_admissible(_ρL, _ρuL2, UL_final[5], _B2L, _rho_min, _ei_min) || !_psiL_ok
        for n = 1:Ncons; @inbounds UL_final[n] = _structured_state_component(U,Q,i,j,k,n); end
    end
    if !_structured_reconstructed_state_admissible(_ρR, _ρuR2, UR_final[5], _B2R, _rho_min, _ei_min) || !_psiR_ok
        for n = 1:Ncons; @inbounds UR_final[n] = _structured_state_component(U,Q,i+1,j,k,n); end
    end
    @static if CT_POSITIVITY_DIAGNOSTICS && ct_mode
        _UL_reconstructed = SVector{Ncons,FT}(
            ntuple(n -> @inbounds(UL_final[n]), Val(Ncons))::NTuple{Ncons,FT},
        )
        _UR_reconstructed = SVector{Ncons,FT}(
            ntuple(n -> @inbounds(UR_final[n]), Val(Ncons))::NTuple{Ncons,FT},
        )
        ct_record_state_if_invalid!(
            pos_meta, pos_values, CT_POS_SITE_RECONSTRUCTED,
            Int32(1), Int32(1), i, j, k, _UL_reconstructed,
            _Bn_geometry, FT(γ),
        )
        ct_record_state_if_invalid!(
            pos_meta, pos_values, CT_POS_SITE_RECONSTRUCTED,
            Int32(1), Int32(2), i, j, k, _UR_reconstructed,
            _Bn_geometry, FT(γ),
        )
    end
    _split_energy_source = nothing
    @static if ct_mode
        _split_energy_source = _ct_split_energy_cell_source(U, Val(false))
    end
    return UL_final, UR_final, nothing, false, _split_energy_source
end

@inline function _prim_core_i(
        Q, U, S, i, j, k, ϕx, local_lin_ϕ,
        stencil_arr, Δstencil_arr, stencil_R_arr, Δstencil_R_arr,
        nx, ny, nz, _Bn_geometry, pos_meta, pos_values)
    UL_final = MVector{Ncons, FT}(ntuple(_ -> zero(FT), Val(Ncons)))
    UR_final = MVector{Ncons, FT}(ntuple(_ -> zero(FT), Val(Ncons)))
        for n = 1:Ncons
            qn = ct_primitive_reconstruction_slot(n)
            @inbounds qm = Q[i-1,j,k,qn]
            @inbounds qc = Q[i  ,j,k,qn]
            @inbounds qp = Q[i+1,j,k,qn]
            @inbounds qpp = Q[i+2,j,k,qn]
            UL_final[n] = ct_plm_plus(qm, qc, qp)
            UR_final[n] = ct_plm_minus(qc, qp, qpp)
        end
        _Bn_recon = _Bn_geometry
        _WL_reconstructed = SVector{Ncons,FT}(
            ntuple(n -> @inbounds(UL_final[n]), Val(Ncons))::NTuple{Ncons,FT},
        )
        _WR_reconstructed = SVector{Ncons,FT}(
            ntuple(n -> @inbounds(UR_final[n]), Val(Ncons))::NTuple{Ncons,FT},
        )
        _UL_reconstructed = ct_primitive_to_conservative(
            _WL_reconstructed, nx, ny, nz, _Bn_recon, FT(γ),
        )
        _UR_reconstructed = ct_primitive_to_conservative(
            _WR_reconstructed, nx, ny, nz, _Bn_recon, FT(γ),
        )
        for n = 1:Ncons
            @inbounds UL_final[n] = _UL_reconstructed[n]
            @inbounds UR_final[n] = _UR_reconstructed[n]
        end
        _ct_hlld_pressures = (
            _WL_reconstructed[5], _WR_reconstructed[5],
        )
        @static if CT_POSITIVITY_DIAGNOSTICS && ct_mode
            ct_record_state_with_pressure_if_invalid!(
                pos_meta, pos_values, CT_POS_SITE_RECONSTRUCTED,
                Int32(1), Int32(1), i, j, k, _UL_reconstructed, _Bn_recon,
                _ct_hlld_pressures[1],
                SVector{7,FT}(
                    FT(2), _WL_reconstructed[1], _WL_reconstructed[5],
                    _WL_reconstructed[6], _WL_reconstructed[7],
                    _WL_reconstructed[8], _WL_reconstructed[9],
                ),
            )
            ct_record_state_with_pressure_if_invalid!(
                pos_meta, pos_values, CT_POS_SITE_RECONSTRUCTED,
                Int32(1), Int32(2), i, j, k, _UR_reconstructed, _Bn_recon,
                _ct_hlld_pressures[2],
                SVector{7,FT}(
                    FT(2), _WR_reconstructed[1], _WR_reconstructed[5],
                    _WR_reconstructed[6], _WR_reconstructed[7],
                    _WR_reconstructed[8], _WR_reconstructed[9],
                ),
            )
        end
    _split_energy_source = nothing
    @static if ct_mode
        _split_energy_source = _ct_split_energy_cell_source(U, Val(true))
    end
    return UL_final, UR_final, _ct_hlld_pressures, true, _split_energy_source
end

@inline function _conser_core_j(
        Q, U, S, i, j, k, ϕy, local_lin_ϕ,
        stencil_arr, Δstencil_arr, stencil_R_arr, Δstencil_R_arr,
        nx, ny, nz, _Bn_geometry, pos_meta, pos_values)
    UL_final = MVector{Ncons, FT}(ntuple(_ -> zero(FT), Val(Ncons)))
    UR_final = MVector{Ncons, FT}(ntuple(_ -> zero(FT), Val(Ncons)))
    if ϕy < hybrid_ϕ1
        # ═══ Original 1D 7-point reconstruction ═══
        α_adapt = min(ϕy / hybrid_ϕ1, one(FT)) * (one(FT) - local_lin_ϕ)
        @inbounds L1 = stencil_arr[j,k,1] + α_adapt * Δstencil_arr[j,k,1]; @inbounds L2 = stencil_arr[j,k,2] + α_adapt * Δstencil_arr[j,k,2]
        @inbounds L3 = stencil_arr[j,k,3] + α_adapt * Δstencil_arr[j,k,3]; @inbounds L4 = stencil_arr[j,k,4] + α_adapt * Δstencil_arr[j,k,4]
        @inbounds L5 = stencil_arr[j,k,5] + α_adapt * Δstencil_arr[j,k,5]; @inbounds L6 = stencil_arr[j,k,6] + α_adapt * Δstencil_arr[j,k,6]
        @inbounds L7 = stencil_arr[j,k,7] + α_adapt * Δstencil_arr[j,k,7]
        for n = 1:Ncons
            @inbounds v1 = _structured_state_component(U,Q,i,j-3,k,n); v2 = _structured_state_component(U,Q,i,j-2,k,n); v3 = _structured_state_component(U,Q,i,j-1,k,n)
            @inbounds v4 = _structured_state_component(U,Q,i,j,k,n); v5 = _structured_state_component(U,Q,i,j+1,k,n); v6 = _structured_state_component(U,Q,i,j+2,k,n); v7 = _structured_state_component(U,Q,i,j+3,k,n)
            UL_final[n] = L1*v1 + L2*v2 + L3*v3 + L4*v4 + L5*v5 + L6*v6 + L7*v7
        end
        @inbounds L1 = stencil_R_arr[j,k,1] + α_adapt * Δstencil_R_arr[j,k,1]; @inbounds L2 = stencil_R_arr[j,k,2] + α_adapt * Δstencil_R_arr[j,k,2]
        @inbounds L3 = stencil_R_arr[j,k,3] + α_adapt * Δstencil_R_arr[j,k,3]; @inbounds L4 = stencil_R_arr[j,k,4] + α_adapt * Δstencil_R_arr[j,k,4]
        @inbounds L5 = stencil_R_arr[j,k,5] + α_adapt * Δstencil_R_arr[j,k,5]; @inbounds L6 = stencil_R_arr[j,k,6] + α_adapt * Δstencil_R_arr[j,k,6]
        @inbounds L7 = stencil_R_arr[j,k,7] + α_adapt * Δstencil_R_arr[j,k,7]
        for n = 1:Ncons
            @inbounds r1 = _structured_state_component(U,Q,i,j+4,k,n); r2 = _structured_state_component(U,Q,i,j+3,k,n); r3 = _structured_state_component(U,Q,i,j+2,k,n)
            @inbounds r4 = _structured_state_component(U,Q,i,j+1,k,n); r5 = _structured_state_component(U,Q,i,j,k,n); r6 = _structured_state_component(U,Q,i,j-1,k,n); r7 = _structured_state_component(U,Q,i,j-2,k,n)
            UR_final[n] = L1*r1 + L2*r2 + L3*r3 + L4*r4 + L5*r5 + L6*r6 + L7*r7
        end

    # ==============================
    # Branch B: Discontinuous region
    # ==============================
    else
        WENOϵ1 = FT(1.0e-10); WENOϵ2 = FT(1.0e-8)
        tmp1 = one(FT)/FT(12.0); tmp2 = one(FT)/FT(6.0e0)
        # 平滑因子 ss
        @inbounds ss = FT(2.0)/(S[i, j+1, k] + S[i, j, k])

        for n = 1:Ncons
            @inbounds V1L = _structured_state_component(U,Q,i,j-3,k,n)
            @inbounds V2L = _structured_state_component(U,Q,i,j-2,k,n)
            @inbounds V3L = _structured_state_component(U,Q,i,j-1,k,n)
            @inbounds V4L = _structured_state_component(U,Q,i,j,k,n)
            @inbounds V5L = _structured_state_component(U,Q,i,j+1,k,n)
            @inbounds V6L = _structured_state_component(U,Q,i,j+2,k,n)
            @inbounds V7L = _structured_state_component(U,Q,i,j+3,k,n)

            @inbounds V1R = _structured_state_component(U,Q,i,j+4,k,n)
            @inbounds V2R = _structured_state_component(U,Q,i,j+3,k,n)
            @inbounds V3R = _structured_state_component(U,Q,i,j+2,k,n)
            @inbounds V4R = _structured_state_component(U,Q,i,j+1,k,n)
            @inbounds V5R = _structured_state_component(U,Q,i,j,k,n)
            @inbounds V6R = _structured_state_component(U,Q,i,j-1,k,n)
            @inbounds V7R = _structured_state_component(U,Q,i,j-2,k,n)

            valL = zero(FT); valR = zero(FT)

            if ϕy < hybrid_ϕ2 # WENO7
                samplesL = SVector{7,FT}(V1L, V2L, V3L, V4L, V5L, V6L, V7L)
                samplesR = SVector{7,FT}(V7R, V6R, V5R, V4R, V3R, V2R, V1R)
                valL = weno7_face_left(samplesL, ss)
                valR = weno7_face_right(samplesR, ss)

            elseif ϕy < hybrid_ϕ3 # WENO5
                t1 = V2L - FT(2.0)*V3L + V4L; t2 = V2L - FT(4.0)*V3L + FT(3.0)*V4L
                s1L = FT(13.0) * t1*t1 + FT(3.0) * t2*t2
                t1 = V3L - FT(2.0)*V4L + V5L; t2 = V3L - V5L
                s2L = FT(13.0) * t1*t1 + FT(3.0) * t2*t2
                t1 = V4L - FT(2.0)*V5L + V6L; t2 = FT(3.0)*V4L - FT(4.0)*V5L + V6L
                s3L = FT(13.0) * t1*t1 + FT(3.0) * t2*t2

                t_d1L = WENOϵ2 + s1L*ss; t_resourceL = WENOϵ2 + s2L*ss; t_d3L = WENOϵ2 + s3L*ss
                @static if weno_z
                    τ5L = abs(s1L - s3L) * ss
                    α1L = one(FT)*(one(FT)+τ5L/t_d1L)
                    α2L = FT(6.0e0)*(one(FT)+τ5L/t_resourceL)
                    α3L = FT(3.0)*(one(FT)+τ5L/t_d3L)
                else
                    α1L = one(FT)/(t_d1L * t_d1L)
                    α2L = FT(6.0e0)/(t_resourceL * t_resourceL)
                    α3L = FT(3.0)/(t_d3L * t_d3L)
                end
                invsumL = one(FT)/(α1L+α2L+α3L)

                v1 = FT(2.0)*V2L - FT(7.0e0)*V3L + FT(11.0)*V4L
                v2 = -one(FT)*V3L + FT(5.0e0)*V4L + FT(2.0)*V5L
                v3 = FT(2.0)*V4L + FT(5.0e0)*V5L - one(FT)*V6L

                valL = invsumL * (α1L*v1 + α2L*v2 + α3L*v3) * tmp2

                t1 = V2R - FT(2.0)*V3R + V4R; t2 = V2R - FT(4.0)*V3R + FT(3.0)*V4R
                s1R = FT(13.0) * t1*t1 + FT(3.0) * t2*t2
                t1 = V3R - FT(2.0)*V4R + V5R; t2 = V3R - V5R
                s2R = FT(13.0) * t1*t1 + FT(3.0) * t2*t2
                t1 = V4R - FT(2.0)*V5R + V6R; t2 = FT(3.0)*V4R - FT(4.0)*V5R + V6R
                s3R = FT(13.0) * t1*t1 + FT(3.0) * t2*t2

                t_d1R = WENOϵ2 + s1R*ss; t_resourceR = WENOϵ2 + s2R*ss; t_d3R = WENOϵ2 + s3R*ss
                @static if weno_z
                    τ5R = abs(s1R - s3R) * ss
                    α1R = one(FT)*(one(FT)+τ5R/t_d1R)
                    α2R = FT(6.0e0)*(one(FT)+τ5R/t_resourceR)
                    α3R = FT(3.0)*(one(FT)+τ5R/t_d3R)
                else
                    α1R = one(FT)/(t_d1R * t_d1R)
                    α2R = FT(6.0e0)/(t_resourceR * t_resourceR)
                    α3R = FT(3.0)/(t_d3R * t_d3R)
                end
                invsumR = one(FT)/(α1R+α2R+α3R)

                v1 = FT(2.0)*V2R - FT(7.0e0)*V3R + FT(11.0)*V4R
                v2 = -one(FT)*V3R + FT(5.0e0)*V4R + FT(2.0)*V5R
                v3 = FT(2.0)*V4R + FT(5.0e0)*V5R - one(FT)*V6R

                valR = invsumR * (α1R*v1 + α2R*v2 + α3R*v3) * tmp2

            else # Minmod
                valL = V4L + FT(0.5)*minmod(V4L - V3L, V5L - V4L)
                valR = V4R - FT(0.5)*minmod(V3R - V4R, V4R - V5R)
            end

            UL_final[n] = valL; UR_final[n] = valR
        end
    end

    @inbounds _ρL = UL_final[1]; _ρR = UR_final[1]
    _ρuL2 = UL_final[2]^2 + UL_final[3]^2 + UL_final[4]^2
    _ρuR2 = UR_final[2]^2 + UR_final[3]^2 + UR_final[4]^2
    @static if equation_type == :MHD
        _B2L = UL_final[6]^2 + UL_final[7]^2 + UL_final[8]^2
        _B2R = UR_final[6]^2 + UR_final[7]^2 + UR_final[8]^2
    else
        _B2L = zero(FT)
        _B2R = zero(FT)
    end
    _rho_min, _ei_min = _structured_reconstruction_floors()
    _psiL_ok = @static if Ncons >= 9; isfinite(UL_final[9]); else; true; end
    _psiR_ok = @static if Ncons >= 9; isfinite(UR_final[9]); else; true; end
    if !_structured_reconstructed_state_admissible(_ρL, _ρuL2, UL_final[5], _B2L, _rho_min, _ei_min) || !_psiL_ok
        for n = 1:Ncons; @inbounds UL_final[n] = _structured_state_component(U,Q,i,j,k,n); end
    end
    if !_structured_reconstructed_state_admissible(_ρR, _ρuR2, UR_final[5], _B2R, _rho_min, _ei_min) || !_psiR_ok
        for n = 1:Ncons; @inbounds UR_final[n] = _structured_state_component(U,Q,i,j+1,k,n); end
    end
    @static if CT_POSITIVITY_DIAGNOSTICS && ct_mode
        _UL_reconstructed = SVector{Ncons,FT}(
            ntuple(n -> @inbounds(UL_final[n]), Val(Ncons))::NTuple{Ncons,FT},
        )
        _UR_reconstructed = SVector{Ncons,FT}(
            ntuple(n -> @inbounds(UR_final[n]), Val(Ncons))::NTuple{Ncons,FT},
        )
        ct_record_state_if_invalid!(
            pos_meta, pos_values, CT_POS_SITE_RECONSTRUCTED,
            Int32(2), Int32(1), i, j, k, _UL_reconstructed,
            _Bn_geometry, FT(γ),
        )
        ct_record_state_if_invalid!(
            pos_meta, pos_values, CT_POS_SITE_RECONSTRUCTED,
            Int32(2), Int32(2), i, j, k, _UR_reconstructed,
            _Bn_geometry, FT(γ),
        )
    end
    _split_energy_source = nothing
    @static if ct_mode
        _split_energy_source = _ct_split_energy_cell_source(U, Val(false))
    end
    return UL_final, UR_final, nothing, false, _split_energy_source
end

@inline function _prim_core_j(
        Q, U, S, i, j, k, ϕy, local_lin_ϕ,
        stencil_arr, Δstencil_arr, stencil_R_arr, Δstencil_R_arr,
        nx, ny, nz, _Bn_geometry, pos_meta, pos_values)
    UL_final = MVector{Ncons, FT}(ntuple(_ -> zero(FT), Val(Ncons)))
    UR_final = MVector{Ncons, FT}(ntuple(_ -> zero(FT), Val(Ncons)))
        for n = 1:Ncons
            qn = ct_primitive_reconstruction_slot(n)
            @inbounds qm = Q[i,j-1,k,qn]
            @inbounds qc = Q[i,j  ,k,qn]
            @inbounds qp = Q[i,j+1,k,qn]
            @inbounds qpp = Q[i,j+2,k,qn]
            UL_final[n] = ct_plm_plus(qm, qc, qp)
            UR_final[n] = ct_plm_minus(qc, qp, qpp)
        end
        _Bn_recon = _Bn_geometry
        _WL_reconstructed = SVector{Ncons,FT}(
            ntuple(n -> @inbounds(UL_final[n]), Val(Ncons))::NTuple{Ncons,FT},
        )
        _WR_reconstructed = SVector{Ncons,FT}(
            ntuple(n -> @inbounds(UR_final[n]), Val(Ncons))::NTuple{Ncons,FT},
        )
        _UL_reconstructed = ct_primitive_to_conservative(
            _WL_reconstructed, nx, ny, nz, _Bn_recon, FT(γ),
        )
        _UR_reconstructed = ct_primitive_to_conservative(
            _WR_reconstructed, nx, ny, nz, _Bn_recon, FT(γ),
        )
        for n = 1:Ncons
            @inbounds UL_final[n] = _UL_reconstructed[n]
            @inbounds UR_final[n] = _UR_reconstructed[n]
        end
        _ct_hlld_pressures = (
            _WL_reconstructed[5], _WR_reconstructed[5],
        )
        @static if CT_POSITIVITY_DIAGNOSTICS && ct_mode
            ct_record_state_with_pressure_if_invalid!(
                pos_meta, pos_values, CT_POS_SITE_RECONSTRUCTED,
                Int32(2), Int32(1), i, j, k, _UL_reconstructed, _Bn_recon,
                _ct_hlld_pressures[1],
                SVector{7,FT}(
                    FT(2), _WL_reconstructed[1], _WL_reconstructed[5],
                    _WL_reconstructed[6], _WL_reconstructed[7],
                    _WL_reconstructed[8], _WL_reconstructed[9],
                ),
            )
            ct_record_state_with_pressure_if_invalid!(
                pos_meta, pos_values, CT_POS_SITE_RECONSTRUCTED,
                Int32(2), Int32(2), i, j, k, _UR_reconstructed, _Bn_recon,
                _ct_hlld_pressures[2],
                SVector{7,FT}(
                    FT(2), _WR_reconstructed[1], _WR_reconstructed[5],
                    _WR_reconstructed[6], _WR_reconstructed[7],
                    _WR_reconstructed[8], _WR_reconstructed[9],
                ),
            )
        end
    _split_energy_source = nothing
    @static if ct_mode
        _split_energy_source = _ct_split_energy_cell_source(U, Val(true))
    end
    return UL_final, UR_final, _ct_hlld_pressures, true, _split_energy_source
end

@inline function _conser_core_k(
        Q, U, S, i, j, k, ϕz, local_lin_ϕ,
        stencil_arr, Δstencil_arr, stencil_R_arr, Δstencil_R_arr,
        nx, ny, nz, _Bn_geometry, pos_meta, pos_values)
    UL_final = MVector{Ncons, FT}(ntuple(_ -> zero(FT), Val(Ncons)))
    UR_final = MVector{Ncons, FT}(ntuple(_ -> zero(FT), Val(Ncons)))
    if ϕz < hybrid_ϕ1
        α_adapt = min(ϕz / hybrid_ϕ1, one(FT)) * (one(FT) - local_lin_ϕ)
        @inbounds L1 = stencil_arr[j,k,1] + α_adapt * Δstencil_arr[j,k,1]; @inbounds L2 = stencil_arr[j,k,2] + α_adapt * Δstencil_arr[j,k,2]
        @inbounds L3 = stencil_arr[j,k,3] + α_adapt * Δstencil_arr[j,k,3]; @inbounds L4 = stencil_arr[j,k,4] + α_adapt * Δstencil_arr[j,k,4]
        @inbounds L5 = stencil_arr[j,k,5] + α_adapt * Δstencil_arr[j,k,5]; @inbounds L6 = stencil_arr[j,k,6] + α_adapt * Δstencil_arr[j,k,6]
        @inbounds L7 = stencil_arr[j,k,7] + α_adapt * Δstencil_arr[j,k,7]
        for n = 1:Ncons
            @inbounds v1 = _structured_state_component(U,Q,i,j,k-3,n); v2 = _structured_state_component(U,Q,i,j,k-2,n); v3 = _structured_state_component(U,Q,i,j,k-1,n)
            @inbounds v4 = _structured_state_component(U,Q,i,j,k,n); v5 = _structured_state_component(U,Q,i,j,k+1,n); v6 = _structured_state_component(U,Q,i,j,k+2,n); v7 = _structured_state_component(U,Q,i,j,k+3,n)
            UL_final[n] = L1*v1 + L2*v2 + L3*v3 + L4*v4 + L5*v5 + L6*v6 + L7*v7
        end
        @inbounds L1 = stencil_R_arr[j,k,1] + α_adapt * Δstencil_R_arr[j,k,1]; @inbounds L2 = stencil_R_arr[j,k,2] + α_adapt * Δstencil_R_arr[j,k,2]
        @inbounds L3 = stencil_R_arr[j,k,3] + α_adapt * Δstencil_R_arr[j,k,3]; @inbounds L4 = stencil_R_arr[j,k,4] + α_adapt * Δstencil_R_arr[j,k,4]
        @inbounds L5 = stencil_R_arr[j,k,5] + α_adapt * Δstencil_R_arr[j,k,5]; @inbounds L6 = stencil_R_arr[j,k,6] + α_adapt * Δstencil_R_arr[j,k,6]
        @inbounds L7 = stencil_R_arr[j,k,7] + α_adapt * Δstencil_R_arr[j,k,7]
        for n = 1:Ncons
            @inbounds r1 = _structured_state_component(U,Q,i,j,k+4,n); r2 = _structured_state_component(U,Q,i,j,k+3,n); r3 = _structured_state_component(U,Q,i,j,k+2,n)
            @inbounds r4 = _structured_state_component(U,Q,i,j,k+1,n); r5 = _structured_state_component(U,Q,i,j,k,n); r6 = _structured_state_component(U,Q,i,j,k-1,n); r7 = _structured_state_component(U,Q,i,j,k-2,n)
            UR_final[n] = L1*r1 + L2*r2 + L3*r3 + L4*r4 + L5*r5 + L6*r6 + L7*r7
        end

    # ==============================
    # Branch B: Discontinuous region
    # ==============================
    else
        WENOϵ1 = FT(1.0e-10); WENOϵ2 = FT(1.0e-8)
        tmp1 = one(FT)/FT(12.0); tmp2 = one(FT)/FT(6.0e0)
        # 平滑因子 ss
        @inbounds ss = FT(2.0)/(S[i, j, k+1] + S[i, j, k])

        for n = 1:Ncons
            @inbounds V1L = _structured_state_component(U,Q,i,j,k-3,n)
            @inbounds V2L = _structured_state_component(U,Q,i,j,k-2,n)
            @inbounds V3L = _structured_state_component(U,Q,i,j,k-1,n)
            @inbounds V4L = _structured_state_component(U,Q,i,j,k,n)
            @inbounds V5L = _structured_state_component(U,Q,i,j,k+1,n)
            @inbounds V6L = _structured_state_component(U,Q,i,j,k+2,n)
            @inbounds V7L = _structured_state_component(U,Q,i,j,k+3,n)

            @inbounds V1R = _structured_state_component(U,Q,i,j,k+4,n)
            @inbounds V2R = _structured_state_component(U,Q,i,j,k+3,n)
            @inbounds V3R = _structured_state_component(U,Q,i,j,k+2,n)
            @inbounds V4R = _structured_state_component(U,Q,i,j,k+1,n)
            @inbounds V5R = _structured_state_component(U,Q,i,j,k,n)
            @inbounds V6R = _structured_state_component(U,Q,i,j,k-1,n)
            @inbounds V7R = _structured_state_component(U,Q,i,j,k-2,n)

            valL = zero(FT); valR = zero(FT)

            if ϕz < hybrid_ϕ2 # WENO7
                samplesL = SVector{7,FT}(V1L, V2L, V3L, V4L, V5L, V6L, V7L)
                samplesR = SVector{7,FT}(V7R, V6R, V5R, V4R, V3R, V2R, V1R)
                valL = weno7_face_left(samplesL, ss)
                valR = weno7_face_right(samplesR, ss)

            elseif ϕz < hybrid_ϕ3 # WENO5
                t1 = V2L - FT(2.0)*V3L + V4L; t2 = V2L - FT(4.0)*V3L + FT(3.0)*V4L
                s1L = FT(13.0) * t1*t1 + FT(3.0) * t2*t2
                t1 = V3L - FT(2.0)*V4L + V5L; t2 = V3L - V5L
                s2L = FT(13.0) * t1*t1 + FT(3.0) * t2*t2
                t1 = V4L - FT(2.0)*V5L + V6L; t2 = FT(3.0)*V4L - FT(4.0)*V5L + V6L
                s3L = FT(13.0) * t1*t1 + FT(3.0) * t2*t2

                t_d1L = WENOϵ2 + s1L*ss; t_resourceL = WENOϵ2 + s2L*ss; t_d3L = WENOϵ2 + s3L*ss
                @static if weno_z
                    τ5L = abs(s1L - s3L) * ss
                    α1L = one(FT)*(one(FT)+τ5L/t_d1L)
                    α2L = FT(6.0e0)*(one(FT)+τ5L/t_resourceL)
                    α3L = FT(3.0)*(one(FT)+τ5L/t_d3L)
                else
                    α1L = one(FT)/(t_d1L * t_d1L)
                    α2L = FT(6.0e0)/(t_resourceL * t_resourceL)
                    α3L = FT(3.0)/(t_d3L * t_d3L)
                end
                invsumL = one(FT)/(α1L+α2L+α3L)

                v1 = FT(2.0)*V2L - FT(7.0e0)*V3L + FT(11.0)*V4L
                v2 = -one(FT)*V3L + FT(5.0e0)*V4L + FT(2.0)*V5L
                v3 = FT(2.0)*V4L + FT(5.0e0)*V5L - one(FT)*V6L

                valL = invsumL * (α1L*v1 + α2L*v2 + α3L*v3) * tmp2

                t1 = V2R - FT(2.0)*V3R + V4R; t2 = V2R - FT(4.0)*V3R + FT(3.0)*V4R
                s1R = FT(13.0) * t1*t1 + FT(3.0) * t2*t2
                t1 = V3R - FT(2.0)*V4R + V5R; t2 = V3R - V5R
                s2R = FT(13.0) * t1*t1 + FT(3.0) * t2*t2
                t1 = V4R - FT(2.0)*V5R + V6R; t2 = FT(3.0)*V4R - FT(4.0)*V5R + V6R
                s3R = FT(13.0) * t1*t1 + FT(3.0) * t2*t2

                t_d1R = WENOϵ2 + s1R*ss; t_resourceR = WENOϵ2 + s2R*ss; t_d3R = WENOϵ2 + s3R*ss
                @static if weno_z
                    τ5R = abs(s1R - s3R) * ss
                    α1R = one(FT)*(one(FT)+τ5R/t_d1R)
                    α2R = FT(6.0e0)*(one(FT)+τ5R/t_resourceR)
                    α3R = FT(3.0)*(one(FT)+τ5R/t_d3R)
                else
                    α1R = one(FT)/(t_d1R * t_d1R)
                    α2R = FT(6.0e0)/(t_resourceR * t_resourceR)
                    α3R = FT(3.0)/(t_d3R * t_d3R)
                end
                invsumR = one(FT)/(α1R+α2R+α3R)

                v1 = FT(2.0)*V2R - FT(7.0e0)*V3R + FT(11.0)*V4R
                v2 = -one(FT)*V3R + FT(5.0e0)*V4R + FT(2.0)*V5R
                v3 = FT(2.0)*V4R + FT(5.0e0)*V5R - one(FT)*V6R

                valR = invsumR * (α1R*v1 + α2R*v2 + α3R*v3) * tmp2

            else # Minmod
                valL = V4L + FT(0.5)*minmod(V4L - V3L, V5L - V4L)
                valR = V4R - FT(0.5)*minmod(V3R - V4R, V4R - V5R)
            end

            UL_final[n] = valL; UR_final[n] = valR
        end
    end

    @inbounds _ρL = UL_final[1]; _ρR = UR_final[1]
    _ρuL2 = UL_final[2]^2 + UL_final[3]^2 + UL_final[4]^2
    _ρuR2 = UR_final[2]^2 + UR_final[3]^2 + UR_final[4]^2
    @static if equation_type == :MHD
        _B2L = UL_final[6]^2 + UL_final[7]^2 + UL_final[8]^2
        _B2R = UR_final[6]^2 + UR_final[7]^2 + UR_final[8]^2
    else
        _B2L = zero(FT)
        _B2R = zero(FT)
    end
    _rho_min, _ei_min = _structured_reconstruction_floors()
    _psiL_ok = (Ncons < 9) || isfinite(@inbounds UL_final[9])
    _psiR_ok = (Ncons < 9) || isfinite(@inbounds UR_final[9])
    if !_structured_reconstructed_state_admissible(_ρL, _ρuL2, UL_final[5], _B2L, _rho_min, _ei_min) || !_psiL_ok
        for n = 1:Ncons; @inbounds UL_final[n] = _structured_state_component(U,Q,i,j,k,n); end
    end
    if !_structured_reconstructed_state_admissible(_ρR, _ρuR2, UR_final[5], _B2R, _rho_min, _ei_min) || !_psiR_ok
        for n = 1:Ncons; @inbounds UR_final[n] = _structured_state_component(U,Q,i,j,k+1,n); end
    end
    @static if CT_POSITIVITY_DIAGNOSTICS && ct_mode
        _UL_reconstructed = SVector{Ncons,FT}(
            ntuple(n -> @inbounds(UL_final[n]), Val(Ncons))::NTuple{Ncons,FT},
        )
        _UR_reconstructed = SVector{Ncons,FT}(
            ntuple(n -> @inbounds(UR_final[n]), Val(Ncons))::NTuple{Ncons,FT},
        )
        ct_record_state_if_invalid!(
            pos_meta, pos_values, CT_POS_SITE_RECONSTRUCTED,
            Int32(3), Int32(1), i, j, k, _UL_reconstructed,
            _Bn_geometry, FT(γ),
        )
        ct_record_state_if_invalid!(
            pos_meta, pos_values, CT_POS_SITE_RECONSTRUCTED,
            Int32(3), Int32(2), i, j, k, _UR_reconstructed,
            _Bn_geometry, FT(γ),
        )
    end
    _split_energy_source = nothing
    @static if ct_mode
        _split_energy_source = _ct_split_energy_cell_source(U, Val(false))
    end
    return UL_final, UR_final, nothing, false, _split_energy_source
end

@inline function _prim_core_k(
        Q, U, S, i, j, k, ϕz, local_lin_ϕ,
        stencil_arr, Δstencil_arr, stencil_R_arr, Δstencil_R_arr,
        nx, ny, nz, _Bn_geometry, pos_meta, pos_values)
    UL_final = MVector{Ncons, FT}(ntuple(_ -> zero(FT), Val(Ncons)))
    UR_final = MVector{Ncons, FT}(ntuple(_ -> zero(FT), Val(Ncons)))
        for n = 1:Ncons
            qn = ct_primitive_reconstruction_slot(n)
            @inbounds qm = Q[i,j,k-1,qn]
            @inbounds qc = Q[i,j,k  ,qn]
            @inbounds qp = Q[i,j,k+1,qn]
            @inbounds qpp = Q[i,j,k+2,qn]
            UL_final[n] = ct_plm_plus(qm, qc, qp)
            UR_final[n] = ct_plm_minus(qc, qp, qpp)
        end
        _Bn_recon = _Bn_geometry
        _WL_reconstructed = SVector{Ncons,FT}(
            ntuple(n -> @inbounds(UL_final[n]), Val(Ncons))::NTuple{Ncons,FT},
        )
        _WR_reconstructed = SVector{Ncons,FT}(
            ntuple(n -> @inbounds(UR_final[n]), Val(Ncons))::NTuple{Ncons,FT},
        )
        _UL_reconstructed = ct_primitive_to_conservative(
            _WL_reconstructed, nx, ny, nz, _Bn_recon, FT(γ),
        )
        _UR_reconstructed = ct_primitive_to_conservative(
            _WR_reconstructed, nx, ny, nz, _Bn_recon, FT(γ),
        )
        for n = 1:Ncons
            @inbounds UL_final[n] = _UL_reconstructed[n]
            @inbounds UR_final[n] = _UR_reconstructed[n]
        end
        _ct_hlld_pressures = (
            _WL_reconstructed[5], _WR_reconstructed[5],
        )
        @static if CT_POSITIVITY_DIAGNOSTICS && ct_mode
            ct_record_state_with_pressure_if_invalid!(
                pos_meta, pos_values, CT_POS_SITE_RECONSTRUCTED,
                Int32(3), Int32(1), i, j, k, _UL_reconstructed, _Bn_recon,
                _ct_hlld_pressures[1],
                SVector{7,FT}(
                    FT(2), _WL_reconstructed[1], _WL_reconstructed[5],
                    _WL_reconstructed[6], _WL_reconstructed[7],
                    _WL_reconstructed[8], _WL_reconstructed[9],
                ),
            )
            ct_record_state_with_pressure_if_invalid!(
                pos_meta, pos_values, CT_POS_SITE_RECONSTRUCTED,
                Int32(3), Int32(2), i, j, k, _UR_reconstructed, _Bn_recon,
                _ct_hlld_pressures[2],
                SVector{7,FT}(
                    FT(2), _WR_reconstructed[1], _WR_reconstructed[5],
                    _WR_reconstructed[6], _WR_reconstructed[7],
                    _WR_reconstructed[8], _WR_reconstructed[9],
                ),
            )
        end
    _split_energy_source = nothing
    @static if ct_mode
        _split_energy_source = _ct_split_energy_cell_source(U, Val(true))
    end
    return UL_final, UR_final, _ct_hlld_pressures, true, _split_energy_source
end

function _structured_reconstruct_i(core::F,
                              Q, U, ϕ, S, Fx, rho_sum_x, Areai, nxi, nyi, nzi, nxp, nyp, nzp,
                              stencil_arr, Δstencil_arr, lin_phi_arr,
                              stencil_R_arr, Δstencil_R_arr,
                              ch_glm::FT, mode::Int32, Bx_face_CT,
                              cache_i, Vol, dt_stage::FT,
                              rk_stage::Int32, pos_meta, pos_values,
                              B0x_face_CT=nothing, B0_cell_CT=nothing,
                              em_capture=nothing, producer_flux_capture=nothing,
                              rho_e_aux=nothing,
                              interface_trace_capture=nothing,
                              interface_trace_target_i=0, interface_trace_target_j=0,
                              interface_trace_target_k=0) where {F}
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    # 1. Boundary check. The WENO7 edge cache spans the full Q halo; only the
    # finite-volume flux is stored in the configured tangential halo.
    tangential_halo = STRUCTURED_FLUX_TANGENTIAL_HALO
    @static if ct_mode && @isdefined(ct_emf_scheme) &&
               ct_emf_scheme == CT_EMF_WENO7_SG07
            t_lo = max(Int32(1), NG-Int32(3))
            if i > nxp+NG ||
               j > min(nyp+Int32(2)*NG, nyp+NG+Int32(4)) ||
               k > min(nzp+Int32(2)*NG, nzp+NG+Int32(4)) ||
               i < NG || j < t_lo || k < t_lo
                return
            end
    else
        if i > nxp+NG || j > nyp+NG+tangential_halo ||
           k > nzp+NG+tangential_halo || i < NG ||
           j < NG+Int32(1)-tangential_halo ||
           k < NG+Int32(1)-tangential_halo
            return
        end
    end
    # Interior/boundary mode filter (stencil width=4 in i)
    if mode == Int32(1) && (i < NG+Int32(4) || i > nxp+NG-Int32(4)); return; end
    if mode == Int32(2) && (i >= NG+Int32(4) && i <= nxp+NG-Int32(4)); return; end
    # 2. Geometry
    _Bn_geometry = zero(FT)
    _B0n_geometry = zero(FT)
    @static if ct_mode
        _bi, _bj, _bk = ct_face_index(Val(6), i, j, k)
        Area,nx,ny,nz,_Bn_geometry = structured_ct_face_geometry_bn(
            Bx_face_CT,B0x_face_CT,Areai,nxi,nyi,nzi,
            _bi,_bj,_bk,Val(1),Q,
        )
        _B0n_geometry = zero(FT)
        if B0_cell_CT !== nothing
            _,_,_,_,_B0n_geometry = structured_ct_face_geometry_bn(
                B0x_face_CT,nothing,Areai,nxi,nyi,nzi,
                _bi,_bj,_bk,Val(1),nothing,
            )
        end
    else
        Area,nx,ny,nz = structured_face_geometry(
            Areai,nxi,nyi,nzi,i+Int32(1),j,k,Val(1),
        )
    end
    # @inbounds Area *= INV_SCALE_FACTOR
    # @cuprintf("nx=%e, ny=%e, nz=%e, Area=%e\n", nx, ny, nz, Area)

    # 3. 激波传感器
    @inbounds ϕx = max(ϕ[i-2, j, k], ϕ[i-1, j, k], ϕ[i, j, k], ϕ[i+1, j, k], ϕ[i+2, j, k], ϕ[i+3, j, k])

    @static if CT_INTERFACE_TRACE_ENABLED && ct_mode
        _interface_trace_slot = _ct_interface_trace_face_slot(
            Val(1), i, j, k,
            interface_trace_target_i, interface_trace_target_j, interface_trace_target_k,
        )
        if interface_trace_capture !== nothing && _interface_trace_slot != Int32(0)
            _ct_interface_trace_capture_cell_pair!(
                interface_trace_capture, _interface_trace_slot, U, Q,
                i, j, k, i + Int32(1), j, k,
            )
            _ct_interface_trace_capture_geometry!(
                interface_trace_capture, _interface_trace_slot, Area, nx, ny, nz,
                _Bn_geometry, _B0n_geometry,
            )
            @inbounds interface_trace_capture[
                _interface_trace_slot, CT_INTERFACE_TRACE_CAPTURE_PHI] = ϕx
        end
    end

    # ...

    # ==============================
    # 分支 A: 光滑???(极速模???
    # ==============================
    @inbounds local_lin_ϕ = lin_phi_arr[i]
    UL_final, UR_final, _ct_hlld_pressures, _primitive_plm, _split_energy_source =
        core(Q, U, S, i, j, k, ϕx, local_lin_ϕ,
             stencil_arr, Δstencil_arr, stencil_R_arr, Δstencil_R_arr,
             nx, ny, nz, _Bn_geometry, pos_meta, pos_values)
    # 4. 组装并计算通量 (use Tuple construction to avoid StaticArray dynamic dispatch on GPU)
    UL_vec = SVector{Ncons, FT}(ntuple(n -> @inbounds(UL_final[n]), Val(Ncons))::NTuple{Ncons, FT})
    UR_vec = SVector{Ncons, FT}(ntuple(n -> @inbounds(UR_final[n]), Val(Ncons))::NTuple{Ncons, FT})

    @static if CT_INTERFACE_TRACE_ENABLED && ct_mode
        if interface_trace_capture !== nothing && _interface_trace_slot != Int32(0)
            _ct_interface_trace_capture_state!(
                interface_trace_capture, _interface_trace_slot, CT_INTERFACE_TRACE_CAPTURE_RECON_UL, UL_vec,
            )
            _ct_interface_trace_capture_state!(
                interface_trace_capture, _interface_trace_slot, CT_INTERFACE_TRACE_CAPTURE_RECON_UR, UR_vec,
            )
        end
    end

    _background_face = SVector{3,FT}(zero(FT),zero(FT),zero(FT))
    @static if ct_mode
        if B0_cell_CT !== nothing
            @inbounds _split_ss = FT(2)/(S[i+Int32(1),j,k]+S[i,j,k])
            UL_vec,UR_vec,_background_face =
                ct_background_split_interface_states(
                    UL_vec,UR_vec,Q,B0_cell_CT,i,j,k,_split_ss,
                    nx,ny,nz,_B0n_geometry,Val(1),CT_TROUBLED_SMOOTH,
                    _split_energy_source,
                    _primitive_plm,
                )
        end
    end

    @static if CT_INTERFACE_TRACE_ENABLED && ct_mode
        if interface_trace_capture !== nothing && _interface_trace_slot != Int32(0)
            _ct_interface_trace_capture_state!(
                interface_trace_capture, _interface_trace_slot, CT_INTERFACE_TRACE_CAPTURE_SPLIT_UL, UL_vec,
            )
            _ct_interface_trace_capture_state!(
                interface_trace_capture, _interface_trace_slot, CT_INTERFACE_TRACE_CAPTURE_SPLIT_UR, UR_vec,
            )
            _ct_interface_trace_capture_background!(
                interface_trace_capture, _interface_trace_slot, _background_face,
            )
        end
    end

    # CT: replace normal B (Bx=UBX) with face-centered Bn for both L and R states
    # Reconstruction thread (i,j,k) solves the interface between cells i and
    # i+1, so the matching staggered x-face is at normal index i+1.
    @static if ct_mode
        _Bn_face = _Bn_geometry
        _UL_before_face_b = UL_vec
        _UR_before_face_b = UR_vec
        @static if CT_INTERFACE_TRACE_ENABLED
            if interface_trace_capture !== nothing && _interface_trace_slot != Int32(0)
                _ct_interface_trace_capture_state!(
                    interface_trace_capture, _interface_trace_slot,
                    CT_INTERFACE_TRACE_CAPTURE_FACE_IN_UL, _UL_before_face_b,
                )
                _ct_interface_trace_capture_state!(
                    interface_trace_capture, _interface_trace_slot,
                    CT_INTERFACE_TRACE_CAPTURE_FACE_IN_UR, _UR_before_face_b,
                )
            end
        end
        UL_vec = ct_impose_face_bn_preserve_p(UL_vec, nx, ny, nz, _Bn_face)
        UR_vec = ct_impose_face_bn_preserve_p(UR_vec, nx, ny, nz, _Bn_face)
        @static if CT_INTERFACE_TRACE_ENABLED
            if interface_trace_capture !== nothing && _interface_trace_slot != Int32(0)
                _ct_interface_trace_capture_state!(
                    interface_trace_capture, _interface_trace_slot,
                    CT_INTERFACE_TRACE_CAPTURE_FACE_OUT_UL, UL_vec,
                )
                _ct_interface_trace_capture_state!(
                    interface_trace_capture, _interface_trace_slot,
                    CT_INTERFACE_TRACE_CAPTURE_FACE_OUT_UR, UR_vec,
                )
            end
        end
        @static if CT_POSITIVITY_DIAGNOSTICS
            if splitMethodID == Int32(4)
                _ct_record_pressure_change!(
                    pos_meta, pos_values, Int32(1), Int32(1), i, j, k,
                    _UL_before_face_b, UL_vec, _Bn_face,
                )
                _ct_record_pressure_change!(
                    pos_meta, pos_values, Int32(1), Int32(2), i, j, k,
                    _UR_before_face_b, UR_vec, _Bn_face,
                )
            end
        end
    end

    # Dual-energy interface states use the same thermal carrier as recovery.
    # eint at the low-beta sides (raw interface eint < criterion -> rebuild the
    # interface total energy from rho_e_aux of the owner cell).  Flag off:
    # @static-eliminated, no call, no read of rho_e_aux.
    @static if CT_DUAL_ENERGY_INTERFACE_STATE
        if rho_e_aux !== nothing
            if _ct_hlld_pressures !== nothing
                UL_vec, _pL_dual = _ct_dual_energy_interface_state_and_pressure(
                    UL_vec, _background_face, rho_e_aux[i, j, k], Q[i, j, k, 1],
                    _ct_hlld_pressures[1],
                )
                UR_vec, _pR_dual = _ct_dual_energy_interface_state_and_pressure(
                    UR_vec, _background_face, rho_e_aux[i+1, j, k], Q[i+1, j, k, 1],
                    _ct_hlld_pressures[2],
                )
                _ct_hlld_pressures = (_pL_dual, _pR_dual)
            else
                UL_vec = _ct_dual_energy_interface_state(
                    UL_vec, _background_face, rho_e_aux[i,   j,   k], Q[i,   j,   k,1],
                )
                UR_vec = _ct_dual_energy_interface_state(
                    UR_vec, _background_face, rho_e_aux[i+1, j,   k], Q[i+1, j,   k,1],
                )
            end
        end
    end
    @static if CT_POSITIVITY_DIAGNOSTICS && ct_mode
        if splitMethodID == Int32(4)
            if _ct_hlld_pressures !== nothing
                ct_record_state_with_pressure_if_invalid!(
                    pos_meta, pos_values, CT_POS_SITE_HLLD_INPUT,
                    Int32(1), Int32(1), i, j, k, UL_vec, _Bn_face,
                    _ct_hlld_pressures[1],
                )
                ct_record_state_with_pressure_if_invalid!(
                    pos_meta, pos_values, CT_POS_SITE_HLLD_INPUT,
                    Int32(1), Int32(2), i, j, k, UR_vec, _Bn_face,
                    _ct_hlld_pressures[2],
                )
            else
                ct_record_state_if_invalid!(
                    pos_meta, pos_values, CT_POS_SITE_HLLD_INPUT,
                    Int32(1), Int32(1), i, j, k, UL_vec, _Bn_face, FT(γ),
                )
                ct_record_state_if_invalid!(
                    pos_meta, pos_values, CT_POS_SITE_HLLD_INPUT,
                    Int32(1), Int32(2), i, j, k, UR_vec, _Bn_face, FT(γ),
                )
            end
        end
    end

    # Hybrid flux: Continuous blending of KEP with an upwind Riemann flux
    # EM capture-on: evaluate the REAL Blend_Flux(...,Val(true)) MHDFluxResult
    # so the scalar electromagnetic energy decomposition (energy_central+diss)
    # is captured from the actual applied flux; .total is bit-identical to the
    # default SVector so the rest of the kernel is unchanged.
    _ct_em_density = zero(FT)
    _ct_em_central = zero(FT)
    _ct_em_diss = zero(FT)
    _flux_background = B0_cell_CT === nothing ? nothing : _background_face
    @static if CT_EM_FLUX_CAPTURE || CT_PRODUCER_FLUX_CAPTURE ||
               CT_INTERFACE_TRACE_ENABLED
        _audit = Blend_Flux(UL_vec, UR_vec, nx, ny, nz, ϕx, hybrid_ϕ1, local_lin_ϕ, splitMethodID, ch_glm, _flux_background, Val(true), _ct_hlld_pressures)
        @static if ct_mode
            if B0_cell_CT !== nothing
                _audit = apply_background_split_flux_correction!(
                    _audit,_background_face,nx,ny,nz,
                    _ct_face_velocity(UL_vec,UR_vec),
                )
            end
        end
        flux_temp = _audit.total
        @static if CT_EM_FLUX_CAPTURE
            _ct_em_central = _audit.em.energy_central
            _ct_em_diss = _audit.em.energy_diss
            _ct_em_density = _ct_em_central + _ct_em_diss
        end
        else
            flux_temp = Blend_Flux(UL_vec, UR_vec, nx, ny, nz, ϕx, hybrid_ϕ1, local_lin_ϕ, splitMethodID, ch_glm, _flux_background, Val(false), _ct_hlld_pressures)
        @static if ct_mode
            if B0_cell_CT !== nothing
                flux_temp = apply_background_split_flux_correction!(
                    flux_temp,_background_face,nx,ny,nz,
                    _ct_face_velocity(UL_vec,UR_vec),
                )
            end
        end
    end

    @static if CT_INTERFACE_TRACE_ENABLED && ct_mode
        if interface_trace_capture !== nothing && _interface_trace_slot != Int32(0)
            _ct_interface_trace_capture_flux!(
                interface_trace_capture, _interface_trace_slot, flux_temp,
                _audit.em.energy_central, _audit.em.energy_diss,
                _audit.production_metadata,
            )
        end
    end

    @static if ct_mode
        @static if @isdefined(ct_emf_scheme) &&
                   ct_emf_scheme == CT_EMF_WENO7_SG07
            flux_b = SVector{3,FT}(
                flux_temp[UBX], flux_temp[UBY], flux_temp[UBZ],
            )
            normal = SVector{3,FT}(nx, ny, nz)
            etan = ct_face_tangential_electric(flux_b, normal)
            @inbounds spacing = ct_face_normal_spacing(
                Vol[i, j, k], Vol[i+Int32(1), j, k], Area,
            )
            weight = ct_emf_weight_from_density_sum(
                flux_temp[1], UL_vec[1] + UR_vec[1], spacing, dt_stage,
            )
            @inbounds begin
                cache_i[i-NG+1, j, k, 1] = etan[1]
                cache_i[i-NG+1, j, k, 2] = etan[2]
                cache_i[i-NG+1, j, k, 3] = etan[3]
                cache_i[i-NG+1, j, k, 4] = weight
            end
        end
    end
    if j >= NG+Int32(1)-tangential_halo &&
       j <= nyp+NG+tangential_halo &&
       k >= NG+Int32(1)-tangential_halo &&
       k <= nzp+NG+tangential_halo
        fi=i-NG+1; fj=j-NG+tangential_halo; fk=k-NG+tangential_halo
        @static if ct_mode
            @inbounds rho_sum_x[fi,fj,fk] = UL_vec[1] + UR_vec[1]
        end
        @inbounds for n = 1:Ncons
            Fx[fi,fj,fk,n] = flux_temp[n]*Area
        end
        @static if CT_EM_FLUX_CAPTURE
            if em_capture !== nothing
                _ct_em_producer_capture_write!(
                    em_capture, fi, fj, fk,
                    _ct_em_density*Area,
                    _ct_em_central*Area,
                    _ct_em_diss*Area,
                )
            end
        end
        @static if CT_PRODUCER_FLUX_CAPTURE
            producer_flux_capture === nothing || _ct_producer_flux_capture_write!(
                producer_flux_capture, fi, fj, fk, _audit, Area,
            )
        end
    end
    return
end

function _structured_reconstruct_j(core::F,
                              Q, U, ϕ, S, Fy, rho_sum_y, Areaj, nxj, nyj, nzj, nxp, nyp, nzp,
                              stencil_arr, Δstencil_arr, lin_phi_arr,
                              stencil_R_arr, Δstencil_R_arr,
                              ch_glm::FT, mode::Int32, By_face_CT,
                              cache_j, Vol, dt_stage::FT,
                              rk_stage::Int32, pos_meta, pos_values,
                              B0y_face_CT=nothing, B0_cell_CT=nothing,
                              em_capture=nothing, producer_flux_capture=nothing,
                              rho_e_aux=nothing,
                              interface_trace_capture=nothing,
                              interface_trace_target_i=0, interface_trace_target_j=0,
                              interface_trace_target_k=0) where {F}
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    # 1. Boundary check; WENO7 also fills the full tangential edge cache.
    tangential_halo = STRUCTURED_FLUX_TANGENTIAL_HALO
    @static if ct_mode && @isdefined(ct_emf_scheme) &&
               ct_emf_scheme == CT_EMF_WENO7_SG07
            t_lo = max(Int32(1), NG-Int32(3))
            if i > min(nxp+Int32(2)*NG, nxp+NG+Int32(4)) ||
               j > nyp+NG ||
               k > min(nzp+Int32(2)*NG, nzp+NG+Int32(4)) ||
               i < t_lo || j < NG || k < t_lo
                return
            end
    else
        if i > nxp+NG+tangential_halo || j > nyp+NG ||
           k > nzp+NG+tangential_halo ||
           i < NG+Int32(1)-tangential_halo || j < NG ||
           k < NG+Int32(1)-tangential_halo
            return
        end
    end
    # Interior/boundary mode filter (stencil width=4 in j)
    if mode == Int32(1) && (j < NG+Int32(4) || j > nyp+NG-Int32(4)); return; end
    if mode == Int32(2) && (j >= NG+Int32(4) && j <= nyp+NG-Int32(4)); return; end

    # 2. Geometry
    _Bn_geometry = zero(FT)
    _B0n_geometry = zero(FT)
    @static if ct_mode
        _bi, _bj, _bk = ct_face_index(Val(7), i, j, k)
        Area,nx,ny,nz,_Bn_geometry = structured_ct_face_geometry_bn(
            By_face_CT,B0y_face_CT,Areaj,nxj,nyj,nzj,
            _bi,_bj,_bk,Val(2),Q,
        )
        _B0n_geometry = zero(FT)
        if B0_cell_CT !== nothing
            _,_,_,_,_B0n_geometry = structured_ct_face_geometry_bn(
                B0y_face_CT,nothing,Areaj,nxj,nyj,nzj,
                _bi,_bj,_bk,Val(2),nothing,
            )
        end
    else
        Area,nx,ny,nz = structured_face_geometry(
            Areaj,nxj,nyj,nzj,i,j+Int32(1),k,Val(2),
        )
    end

    # 3. 激波传感器
    @inbounds ϕy = max(ϕ[i, j-2, k], ϕ[i, j-1, k], ϕ[i, j, k], ϕ[i, j+1, k], ϕ[i, j+2, k], ϕ[i, j+3, k])

    @static if CT_INTERFACE_TRACE_ENABLED && ct_mode
        _interface_trace_slot = _ct_interface_trace_face_slot(
            Val(2), i, j, k,
            interface_trace_target_i, interface_trace_target_j, interface_trace_target_k,
        )
        if interface_trace_capture !== nothing && _interface_trace_slot != Int32(0)
            _ct_interface_trace_capture_cell_pair!(
                interface_trace_capture, _interface_trace_slot, U, Q,
                i, j, k, i, j + Int32(1), k,
            )
            _ct_interface_trace_capture_geometry!(
                interface_trace_capture, _interface_trace_slot, Area, nx, ny, nz,
                _Bn_geometry, _B0n_geometry,
            )
            @inbounds interface_trace_capture[
                _interface_trace_slot, CT_INTERFACE_TRACE_CAPTURE_PHI] = ϕy
        end
    end


    # ==============================
    # Branch A: Smooth region
    # ==============================
    @inbounds local_lin_ϕ = lin_phi_arr[j,k]
    UL_final, UR_final, _ct_hlld_pressures, _primitive_plm, _split_energy_source =
        core(Q, U, S, i, j, k, ϕy, local_lin_ϕ,
             stencil_arr, Δstencil_arr, stencil_R_arr, Δstencil_R_arr,
             nx, ny, nz, _Bn_geometry, pos_meta, pos_values)
    # 4. 组装并计算通量
    UL_vec = SVector{Ncons, FT}(ntuple(n -> @inbounds(UL_final[n]), Val(Ncons))::NTuple{Ncons, FT})
    UR_vec = SVector{Ncons, FT}(ntuple(n -> @inbounds(UR_final[n]), Val(Ncons))::NTuple{Ncons, FT})

    @static if CT_INTERFACE_TRACE_ENABLED && ct_mode
        if interface_trace_capture !== nothing && _interface_trace_slot != Int32(0)
            _ct_interface_trace_capture_state!(
                interface_trace_capture, _interface_trace_slot, CT_INTERFACE_TRACE_CAPTURE_RECON_UL, UL_vec,
            )
            _ct_interface_trace_capture_state!(
                interface_trace_capture, _interface_trace_slot, CT_INTERFACE_TRACE_CAPTURE_RECON_UR, UR_vec,
            )
        end
    end

    _background_face = SVector{3,FT}(zero(FT),zero(FT),zero(FT))
    @static if ct_mode
        if B0_cell_CT !== nothing
            @inbounds _split_ss = FT(2)/(S[i,j+Int32(1),k]+S[i,j,k])
            UL_vec,UR_vec,_background_face =
                ct_background_split_interface_states(
                    UL_vec,UR_vec,Q,B0_cell_CT,i,j,k,_split_ss,
                    nx,ny,nz,_B0n_geometry,Val(2),CT_TROUBLED_SMOOTH,
                    _split_energy_source,
                    _primitive_plm,
                )
        end
    end

    @static if CT_INTERFACE_TRACE_ENABLED && ct_mode
        if interface_trace_capture !== nothing && _interface_trace_slot != Int32(0)
            _ct_interface_trace_capture_state!(
                interface_trace_capture, _interface_trace_slot, CT_INTERFACE_TRACE_CAPTURE_SPLIT_UL, UL_vec,
            )
            _ct_interface_trace_capture_state!(
                interface_trace_capture, _interface_trace_slot, CT_INTERFACE_TRACE_CAPTURE_SPLIT_UR, UR_vec,
            )
            _ct_interface_trace_capture_background!(
                interface_trace_capture, _interface_trace_slot, _background_face,
            )
        end
    end

    # CT: replace normal B (By=UBY) with face-centered Bn
    @static if ct_mode
        _Bn_face = _Bn_geometry
        _UL_before_face_b = UL_vec
        _UR_before_face_b = UR_vec
        @static if CT_INTERFACE_TRACE_ENABLED
            if interface_trace_capture !== nothing && _interface_trace_slot != Int32(0)
                _ct_interface_trace_capture_state!(
                    interface_trace_capture, _interface_trace_slot,
                    CT_INTERFACE_TRACE_CAPTURE_FACE_IN_UL, _UL_before_face_b,
                )
                _ct_interface_trace_capture_state!(
                    interface_trace_capture, _interface_trace_slot,
                    CT_INTERFACE_TRACE_CAPTURE_FACE_IN_UR, _UR_before_face_b,
                )
            end
        end
        UL_vec = ct_impose_face_bn_preserve_p(UL_vec, nx, ny, nz, _Bn_face)
        UR_vec = ct_impose_face_bn_preserve_p(UR_vec, nx, ny, nz, _Bn_face)
        @static if CT_INTERFACE_TRACE_ENABLED
            if interface_trace_capture !== nothing && _interface_trace_slot != Int32(0)
                _ct_interface_trace_capture_state!(
                    interface_trace_capture, _interface_trace_slot,
                    CT_INTERFACE_TRACE_CAPTURE_FACE_OUT_UL, UL_vec,
                )
                _ct_interface_trace_capture_state!(
                    interface_trace_capture, _interface_trace_slot,
                    CT_INTERFACE_TRACE_CAPTURE_FACE_OUT_UR, UR_vec,
                )
            end
        end
        @static if CT_POSITIVITY_DIAGNOSTICS
            if splitMethodID == Int32(4)
                _ct_record_pressure_change!(
                    pos_meta, pos_values, Int32(2), Int32(1), i, j, k,
                    _UL_before_face_b, UL_vec, _Bn_face,
                )
                _ct_record_pressure_change!(
                    pos_meta, pos_values, Int32(2), Int32(2), i, j, k,
                    _UR_before_face_b, UR_vec, _Bn_face,
                )
            end
        end
    end

    # Dual-energy interface states use the same thermal carrier as recovery.
    # eint at the low-beta sides.  Flag off: @static-eliminated.
    @static if CT_DUAL_ENERGY_INTERFACE_STATE
        if rho_e_aux !== nothing
            if _ct_hlld_pressures !== nothing
                UL_vec, _pL_dual = _ct_dual_energy_interface_state_and_pressure(
                    UL_vec, _background_face, rho_e_aux[i, j, k], Q[i, j, k, 1],
                    _ct_hlld_pressures[1],
                )
                UR_vec, _pR_dual = _ct_dual_energy_interface_state_and_pressure(
                    UR_vec, _background_face, rho_e_aux[i, j+1, k], Q[i, j+1, k, 1],
                    _ct_hlld_pressures[2],
                )
                _ct_hlld_pressures = (_pL_dual, _pR_dual)
            else
                UL_vec = _ct_dual_energy_interface_state(
                    UL_vec, _background_face, rho_e_aux[i, j,   k], Q[i, j,   k,1],
                )
                UR_vec = _ct_dual_energy_interface_state(
                    UR_vec, _background_face, rho_e_aux[i, j+1, k], Q[i, j+1, k,1],
                )
            end
        end
    end
    @static if CT_POSITIVITY_DIAGNOSTICS && ct_mode
        if splitMethodID == Int32(4)
            if _ct_hlld_pressures !== nothing
                ct_record_state_with_pressure_if_invalid!(
                    pos_meta, pos_values, CT_POS_SITE_HLLD_INPUT,
                    Int32(2), Int32(1), i, j, k, UL_vec, _Bn_face,
                    _ct_hlld_pressures[1],
                )
                ct_record_state_with_pressure_if_invalid!(
                    pos_meta, pos_values, CT_POS_SITE_HLLD_INPUT,
                    Int32(2), Int32(2), i, j, k, UR_vec, _Bn_face,
                    _ct_hlld_pressures[2],
                )
            else
                ct_record_state_if_invalid!(
                    pos_meta, pos_values, CT_POS_SITE_HLLD_INPUT,
                    Int32(2), Int32(1), i, j, k, UL_vec, _Bn_face, FT(γ),
                )
                ct_record_state_if_invalid!(
                    pos_meta, pos_values, CT_POS_SITE_HLLD_INPUT,
                    Int32(2), Int32(2), i, j, k, UR_vec, _Bn_face, FT(γ),
                )
            end
        end
    end

    # Hybrid flux: Continuous blending of KEP with an upwind Riemann flux
    _ct_em_density = zero(FT)
    _ct_em_central = zero(FT)
    _ct_em_diss = zero(FT)
    _flux_background = B0_cell_CT === nothing ? nothing : _background_face
    @static if CT_EM_FLUX_CAPTURE || CT_PRODUCER_FLUX_CAPTURE ||
               CT_INTERFACE_TRACE_ENABLED
        _audit = Blend_Flux(UL_vec, UR_vec, nx, ny, nz, ϕy, hybrid_ϕ1, local_lin_ϕ, splitMethodID, ch_glm, _flux_background, Val(true), _ct_hlld_pressures)
        @static if ct_mode
            if B0_cell_CT !== nothing
                _audit = apply_background_split_flux_correction!(
                    _audit,_background_face,nx,ny,nz,
                    _ct_face_velocity(UL_vec,UR_vec),
                )
            end
        end
        flux_temp = _audit.total
        @static if CT_EM_FLUX_CAPTURE
            _ct_em_central = _audit.em.energy_central
            _ct_em_diss = _audit.em.energy_diss
            _ct_em_density = _ct_em_central + _ct_em_diss
        end
    else
        flux_temp = Blend_Flux(UL_vec, UR_vec, nx, ny, nz, ϕy, hybrid_ϕ1, local_lin_ϕ, splitMethodID, ch_glm, _flux_background, Val(false), _ct_hlld_pressures)
        @static if ct_mode
            if B0_cell_CT !== nothing
                flux_temp = apply_background_split_flux_correction!(
                    flux_temp,_background_face,nx,ny,nz,
                    _ct_face_velocity(UL_vec,UR_vec),
                )
            end
        end
    end

    @static if CT_INTERFACE_TRACE_ENABLED && ct_mode
        if interface_trace_capture !== nothing && _interface_trace_slot != Int32(0)
            _ct_interface_trace_capture_flux!(
                interface_trace_capture, _interface_trace_slot, flux_temp,
                _audit.em.energy_central, _audit.em.energy_diss,
                _audit.production_metadata,
            )
        end
    end

    @static if ct_mode
        @static if @isdefined(ct_emf_scheme) &&
                   ct_emf_scheme == CT_EMF_WENO7_SG07
            flux_b = SVector{3,FT}(
                flux_temp[UBX], flux_temp[UBY], flux_temp[UBZ],
            )
            normal = SVector{3,FT}(nx, ny, nz)
            etan = ct_face_tangential_electric(flux_b, normal)
            @inbounds spacing = ct_face_normal_spacing(
                Vol[i, j, k], Vol[i, j+Int32(1), k], Area,
            )
            weight = ct_emf_weight_from_density_sum(
                flux_temp[1], UL_vec[1] + UR_vec[1], spacing, dt_stage,
            )
            @inbounds begin
                cache_j[i, j-NG+1, k, 1] = etan[1]
                cache_j[i, j-NG+1, k, 2] = etan[2]
                cache_j[i, j-NG+1, k, 3] = etan[3]
                cache_j[i, j-NG+1, k, 4] = weight
            end
        end
    end
    if i >= NG+Int32(1)-tangential_halo &&
       i <= nxp+NG+tangential_halo &&
       k >= NG+Int32(1)-tangential_halo &&
       k <= nzp+NG+tangential_halo
        fi=i-NG+tangential_halo; fj=j-NG+1; fk=k-NG+tangential_halo
        @static if ct_mode
            @inbounds rho_sum_y[fi,fj,fk] = UL_vec[1] + UR_vec[1]
        end
        @inbounds for n = 1:Ncons
            Fy[fi,fj,fk,n] = flux_temp[n]*Area
        end
        @static if CT_EM_FLUX_CAPTURE
            if em_capture !== nothing
                _ct_em_producer_capture_write!(
                    em_capture, fi, fj, fk,
                    _ct_em_density*Area,
                    _ct_em_central*Area,
                    _ct_em_diss*Area,
                )
            end
        end
        @static if CT_PRODUCER_FLUX_CAPTURE
            producer_flux_capture === nothing || _ct_producer_flux_capture_write!(
                producer_flux_capture, fi, fj, fk, _audit, Area,
            )
        end
    end
    return
end

function _structured_reconstruct_k(core::F,
                              Q, U, ϕ, S, Fz, rho_sum_z, Areak, nxk, nyk, nzk, nxp, nyp, nzp,
                              stencil_arr, Δstencil_arr, lin_phi_arr,
                              stencil_R_arr, Δstencil_R_arr,
                              ch_glm::FT, mode::Int32, Bz_face_CT,
                              cache_k, Vol, dt_stage::FT,
                              rk_stage::Int32, pos_meta, pos_values,
                              B0z_face_CT=nothing, B0_cell_CT=nothing,
                              em_capture=nothing, producer_flux_capture=nothing,
                              rho_e_aux=nothing,
                              interface_trace_capture=nothing,
                              interface_trace_target_i=0, interface_trace_target_j=0,
                              interface_trace_target_k=0) where {F}
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    # 1. Boundary check; WENO7 also fills the full tangential edge cache.
    tangential_halo = STRUCTURED_FLUX_TANGENTIAL_HALO
    @static if ct_mode && @isdefined(ct_emf_scheme) &&
               ct_emf_scheme == CT_EMF_WENO7_SG07
            t_lo = max(Int32(1), NG-Int32(3))
            if i > min(nxp+Int32(2)*NG, nxp+NG+Int32(4)) ||
               j > min(nyp+Int32(2)*NG, nyp+NG+Int32(4)) ||
               k > nzp+NG || i < t_lo || j < t_lo || k < NG
                return
            end
    else
        if i > nxp+NG+tangential_halo ||
           j > nyp+NG+tangential_halo || k > nzp+NG ||
           i < NG+Int32(1)-tangential_halo ||
           j < NG+Int32(1)-tangential_halo || k < NG
            return
        end
    end


    # Interior/boundary mode filter (stencil width=4 in k)
    if mode == Int32(1) && (k < NG+Int32(4) || k > nzp+NG-Int32(4)); return; end
    if mode == Int32(2) && (k >= NG+Int32(4) && k <= nzp+NG-Int32(4)); return; end

    # 2. Geometry
    _Bn_geometry = zero(FT)
    _B0n_geometry = zero(FT)
    @static if ct_mode
        _bi, _bj, _bk = ct_face_index(Val(8), i, j, k)
        Area,nx,ny,nz,_Bn_geometry = structured_ct_face_geometry_bn(
            Bz_face_CT,B0z_face_CT,Areak,nxk,nyk,nzk,
            _bi,_bj,_bk,Val(3),Q,
        )
        _B0n_geometry = zero(FT)
        if B0_cell_CT !== nothing
            _,_,_,_,_B0n_geometry = structured_ct_face_geometry_bn(
                B0z_face_CT,nothing,Areak,nxk,nyk,nzk,
                _bi,_bj,_bk,Val(3),nothing,
            )
        end
    else
        Area,nx,ny,nz = structured_face_geometry(
            Areak,nxk,nyk,nzk,i,j,k+Int32(1),Val(3),
        )
    end

    # 3. 激波传感器
    @inbounds ϕz = max(ϕ[i, j, k-2], ϕ[i, j, k-1], ϕ[i, j, k], ϕ[i, j, k+1], ϕ[i, j, k+2], ϕ[i, j, k+3])

    @static if CT_INTERFACE_TRACE_ENABLED && ct_mode
        _interface_trace_slot = _ct_interface_trace_face_slot(
            Val(3), i, j, k,
            interface_trace_target_i, interface_trace_target_j, interface_trace_target_k,
        )
        if interface_trace_capture !== nothing && _interface_trace_slot != Int32(0)
            _ct_interface_trace_capture_cell_pair!(
                interface_trace_capture, _interface_trace_slot, U, Q,
                i, j, k, i, j, k + Int32(1),
            )
            _ct_interface_trace_capture_geometry!(
                interface_trace_capture, _interface_trace_slot, Area, nx, ny, nz,
                _Bn_geometry, _B0n_geometry,
            )
            @inbounds interface_trace_capture[
                _interface_trace_slot, CT_INTERFACE_TRACE_CAPTURE_PHI] = ϕz
        end
    end


    # ==============================
    # Branch A: Smooth region
    # ==============================
    @inbounds local_lin_ϕ = lin_phi_arr[j,k]
    UL_final, UR_final, _ct_hlld_pressures, _primitive_plm, _split_energy_source =
        core(Q, U, S, i, j, k, ϕz, local_lin_ϕ,
             stencil_arr, Δstencil_arr, stencil_R_arr, Δstencil_R_arr,
             nx, ny, nz, _Bn_geometry, pos_meta, pos_values)
    # 4. 组装并计算通量
    UL_vec = SVector{Ncons, FT}(ntuple(n -> @inbounds(UL_final[n]), Val(Ncons))::NTuple{Ncons, FT})
    UR_vec = SVector{Ncons, FT}(ntuple(n -> @inbounds(UR_final[n]), Val(Ncons))::NTuple{Ncons, FT})

    @static if CT_INTERFACE_TRACE_ENABLED && ct_mode
        if interface_trace_capture !== nothing && _interface_trace_slot != Int32(0)
            _ct_interface_trace_capture_state!(
                interface_trace_capture, _interface_trace_slot, CT_INTERFACE_TRACE_CAPTURE_RECON_UL, UL_vec,
            )
            _ct_interface_trace_capture_state!(
                interface_trace_capture, _interface_trace_slot, CT_INTERFACE_TRACE_CAPTURE_RECON_UR, UR_vec,
            )
        end
    end

    _background_face = SVector{3,FT}(zero(FT),zero(FT),zero(FT))
    @static if ct_mode
        if B0_cell_CT !== nothing
            @inbounds _split_ss = FT(2)/(S[i,j,k+Int32(1)]+S[i,j,k])
            UL_vec,UR_vec,_background_face =
                ct_background_split_interface_states(
                    UL_vec,UR_vec,Q,B0_cell_CT,i,j,k,_split_ss,
                    nx,ny,nz,_B0n_geometry,Val(3),CT_TROUBLED_SMOOTH,
                    _split_energy_source,
                    _primitive_plm,
                )
        end
    end

    @static if CT_INTERFACE_TRACE_ENABLED && ct_mode
        if interface_trace_capture !== nothing && _interface_trace_slot != Int32(0)
            _ct_interface_trace_capture_state!(
                interface_trace_capture, _interface_trace_slot, CT_INTERFACE_TRACE_CAPTURE_SPLIT_UL, UL_vec,
            )
            _ct_interface_trace_capture_state!(
                interface_trace_capture, _interface_trace_slot, CT_INTERFACE_TRACE_CAPTURE_SPLIT_UR, UR_vec,
            )
            _ct_interface_trace_capture_background!(
                interface_trace_capture, _interface_trace_slot, _background_face,
            )
        end
    end

    # CT: replace normal B (Bz=UBZ) with face-centered Bn
    @static if ct_mode
        _Bn_face = _Bn_geometry
        _UL_before_face_b = UL_vec
        _UR_before_face_b = UR_vec
        @static if CT_INTERFACE_TRACE_ENABLED
            if interface_trace_capture !== nothing && _interface_trace_slot != Int32(0)
                _ct_interface_trace_capture_state!(
                    interface_trace_capture, _interface_trace_slot,
                    CT_INTERFACE_TRACE_CAPTURE_FACE_IN_UL, _UL_before_face_b,
                )
                _ct_interface_trace_capture_state!(
                    interface_trace_capture, _interface_trace_slot,
                    CT_INTERFACE_TRACE_CAPTURE_FACE_IN_UR, _UR_before_face_b,
                )
            end
        end
        UL_vec = ct_impose_face_bn_preserve_p(UL_vec, nx, ny, nz, _Bn_face)
        UR_vec = ct_impose_face_bn_preserve_p(UR_vec, nx, ny, nz, _Bn_face)
        @static if CT_INTERFACE_TRACE_ENABLED
            if interface_trace_capture !== nothing && _interface_trace_slot != Int32(0)
                _ct_interface_trace_capture_state!(
                    interface_trace_capture, _interface_trace_slot,
                    CT_INTERFACE_TRACE_CAPTURE_FACE_OUT_UL, UL_vec,
                )
                _ct_interface_trace_capture_state!(
                    interface_trace_capture, _interface_trace_slot,
                    CT_INTERFACE_TRACE_CAPTURE_FACE_OUT_UR, UR_vec,
                )
            end
        end
        @static if CT_POSITIVITY_DIAGNOSTICS
            if splitMethodID == Int32(4)
                _ct_record_pressure_change!(
                    pos_meta, pos_values, Int32(3), Int32(1), i, j, k,
                    _UL_before_face_b, UL_vec, _Bn_face,
                )
                _ct_record_pressure_change!(
                    pos_meta, pos_values, Int32(3), Int32(2), i, j, k,
                    _UR_before_face_b, UR_vec, _Bn_face,
                )
            end
        end
    end

    # Dual-energy interface states use the same thermal carrier as recovery.
    # eint at the low-beta sides.  Flag off: @static-eliminated.
    @static if CT_DUAL_ENERGY_INTERFACE_STATE
        if rho_e_aux !== nothing
            if _ct_hlld_pressures !== nothing
                UL_vec, _pL_dual = _ct_dual_energy_interface_state_and_pressure(
                    UL_vec, _background_face, rho_e_aux[i, j, k], Q[i, j, k, 1],
                    _ct_hlld_pressures[1],
                )
                UR_vec, _pR_dual = _ct_dual_energy_interface_state_and_pressure(
                    UR_vec, _background_face, rho_e_aux[i, j, k+1], Q[i, j, k+1, 1],
                    _ct_hlld_pressures[2],
                )
                _ct_hlld_pressures = (_pL_dual, _pR_dual)
            else
                UL_vec = _ct_dual_energy_interface_state(
                    UL_vec, _background_face, rho_e_aux[i, j,   k], Q[i, j,   k,1],
                )
                UR_vec = _ct_dual_energy_interface_state(
                    UR_vec, _background_face, rho_e_aux[i, j, k+1], Q[i, j, k+1,1],
                )
            end
        end
    end
    @static if CT_POSITIVITY_DIAGNOSTICS && ct_mode
        if splitMethodID == Int32(4)
            if _ct_hlld_pressures !== nothing
                ct_record_state_with_pressure_if_invalid!(
                    pos_meta, pos_values, CT_POS_SITE_HLLD_INPUT,
                    Int32(3), Int32(1), i, j, k, UL_vec, _Bn_face,
                    _ct_hlld_pressures[1],
                )
                ct_record_state_with_pressure_if_invalid!(
                    pos_meta, pos_values, CT_POS_SITE_HLLD_INPUT,
                    Int32(3), Int32(2), i, j, k, UR_vec, _Bn_face,
                    _ct_hlld_pressures[2],
                )
            else
                ct_record_state_if_invalid!(
                    pos_meta, pos_values, CT_POS_SITE_HLLD_INPUT,
                    Int32(3), Int32(1), i, j, k, UL_vec, _Bn_face, FT(γ),
                )
                ct_record_state_if_invalid!(
                    pos_meta, pos_values, CT_POS_SITE_HLLD_INPUT,
                    Int32(3), Int32(2), i, j, k, UR_vec, _Bn_face, FT(γ),
                )
            end
        end
    end

    # Hybrid flux: Continuous blending of KEP with an upwind Riemann flux
    _ct_em_density = zero(FT)
    _ct_em_central = zero(FT)
    _ct_em_diss = zero(FT)
    _flux_background = B0_cell_CT === nothing ? nothing : _background_face
    @static if CT_EM_FLUX_CAPTURE || CT_PRODUCER_FLUX_CAPTURE ||
               CT_INTERFACE_TRACE_ENABLED
        _audit = Blend_Flux(UL_vec, UR_vec, nx, ny, nz, ϕz, hybrid_ϕ1, local_lin_ϕ, splitMethodID, ch_glm, _flux_background, Val(true), _ct_hlld_pressures)
        @static if ct_mode
            if B0_cell_CT !== nothing
                _audit = apply_background_split_flux_correction!(
                    _audit,_background_face,nx,ny,nz,
                    _ct_face_velocity(UL_vec,UR_vec),
                )
            end
        end
        flux_temp = _audit.total
        @static if CT_EM_FLUX_CAPTURE
            _ct_em_central = _audit.em.energy_central
            _ct_em_diss = _audit.em.energy_diss
            _ct_em_density = _ct_em_central + _ct_em_diss
        end
    else
        flux_temp = Blend_Flux(UL_vec, UR_vec, nx, ny, nz, ϕz, hybrid_ϕ1, local_lin_ϕ, splitMethodID, ch_glm, _flux_background, Val(false), _ct_hlld_pressures)
        @static if ct_mode
            if B0_cell_CT !== nothing
                flux_temp = apply_background_split_flux_correction!(
                    flux_temp,_background_face,nx,ny,nz,
                    _ct_face_velocity(UL_vec,UR_vec),
                )
            end
        end
    end

    @static if CT_INTERFACE_TRACE_ENABLED && ct_mode
        if interface_trace_capture !== nothing && _interface_trace_slot != Int32(0)
            _ct_interface_trace_capture_flux!(
                interface_trace_capture, _interface_trace_slot, flux_temp,
                _audit.em.energy_central, _audit.em.energy_diss,
                _audit.production_metadata,
            )
        end
    end

    @static if ct_mode
        @static if @isdefined(ct_emf_scheme) &&
                   ct_emf_scheme == CT_EMF_WENO7_SG07
            flux_b = SVector{3,FT}(
                flux_temp[UBX], flux_temp[UBY], flux_temp[UBZ],
            )
            normal = SVector{3,FT}(nx, ny, nz)
            etan = ct_face_tangential_electric(flux_b, normal)
            @inbounds spacing = ct_face_normal_spacing(
                Vol[i, j, k], Vol[i, j, k+Int32(1)], Area,
            )
            weight = ct_emf_weight_from_density_sum(
                flux_temp[1], UL_vec[1] + UR_vec[1], spacing, dt_stage,
            )
            @inbounds begin
                cache_k[i, j, k-NG+1, 1] = etan[1]
                cache_k[i, j, k-NG+1, 2] = etan[2]
                cache_k[i, j, k-NG+1, 3] = etan[3]
                cache_k[i, j, k-NG+1, 4] = weight
            end
        end
    end
    if i >= NG+Int32(1)-tangential_halo &&
       i <= nxp+NG+tangential_halo &&
       j >= NG+Int32(1)-tangential_halo &&
       j <= nyp+NG+tangential_halo
        fi=i-NG+tangential_halo; fj=j-NG+tangential_halo; fk=k-NG+1
        @static if ct_mode
            @inbounds rho_sum_z[fi,fj,fk] = UL_vec[1] + UR_vec[1]
        end
        @inbounds for n = 1:Ncons
            Fz[fi,fj,fk,n] = flux_temp[n]*Area
        end
        @static if CT_EM_FLUX_CAPTURE
            if em_capture !== nothing
                _ct_em_producer_capture_write!(
                    em_capture, fi, fj, fk,
                    _ct_em_density*Area,
                    _ct_em_central*Area,
                    _ct_em_diss*Area,
                )
            end
        end
        @static if CT_PRODUCER_FLUX_CAPTURE
            producer_flux_capture === nothing || _ct_producer_flux_capture_write!(
                producer_flux_capture, fi, fj, fk, _audit, Area,
            )
        end
    end
    return
end
