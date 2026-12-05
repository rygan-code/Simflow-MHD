# Launch reconstruction, face quadrature, diffusion and flux corrections.

if !@isdefined(CT_POSITIVITY_DIAGNOSTICS) || !@isdefined(RECONSTRUCTION_EIGEN)
    Base.include(@__MODULE__, joinpath(@__DIR__, "..", "..", "core", "config", "reconstruction_config.jl"))
end


# Rank-shared WENO7 buffers are allocated by time_step and referenced by the
# reconstruction launch helpers, including implicit face-flux callers.
# Workspace buffers (WENO7 caches, fail tracking) are passed from SolverWorkspace via kwargs.


@inline function _structured_face_linear_launch(
    nxp, nyp, nzp, halo::Int32, threads, ::Val{DIR},
) where {DIR}
    if DIR == 1
        dx = Int32(nxp) + Int32(1)
        dy = Int32(nyp) + Int32(2) * halo
        dz = Int32(nzp) + Int32(2) * halo
        orig = (Int32(NG - 1), Int32(NG) - halo, Int32(NG) - halo)
    elseif DIR == 2
        dx = Int32(nxp) + Int32(2) * halo
        dy = Int32(nyp) + Int32(1)
        dz = Int32(nzp) + Int32(2) * halo
        orig = (Int32(NG) - halo, Int32(NG - 1), Int32(NG) - halo)
    else
        dx = Int32(nxp) + Int32(2) * halo
        dy = Int32(nyp) + Int32(2) * halo
        dz = Int32(nzp) + Int32(1)
        orig = (Int32(NG) - halo, Int32(NG) - halo, Int32(NG - 1))
    end
    @static if @isdefined(USE_CPU) && USE_CPU
        nb = (
            Int32(cld(dx, threads[1])),
            Int32(cld(dy, threads[2])),
            Int32(cld(dz, threads[3])),
        )
        return threads, nb, orig[1], orig[2], orig[3], Int32(0), Int32(0), Int32(0)
    else
        tpb = Int32(max(prod(threads), 1))
        th_1d = (tpb, Int32(1), Int32(1))
        nb_1d = (Int32(cld(dx * dy * dz, tpb)), Int32(1), Int32(1))
        return th_1d, nb_1d, orig[1], orig[2], orig[3], dx, dy, dz
    end
end

@inline function _ct_hlld_point6_geom_match()
    is_ct_p6 = @static if @isdefined(ct_face_geometry) && @isdefined(CT_FACE_GEOMETRY_POINT6)
        ct_face_geometry == CT_FACE_GEOMETRY_POINT6
    else
        false
    end
    is_struct_p6 = @static if @isdefined(structured_face_quadrature) && @isdefined(STRUCTURED_FACE_POINT6)
        structured_face_quadrature == STRUCTURED_FACE_POINT6
    else
        false
    end
    return is_ct_p6 == is_struct_p6
end

@inline function _ct_em_capture_is_inactive(cap)
    return cap === nothing ||
        (isdefined(@__MODULE__, :CTDisabledCapture) && cap isa getfield(@__MODULE__, :CTDisabledCapture)) ||
        (isdefined(@__MODULE__, :AbstractCTCapture) && cap isa getfield(@__MODULE__, :AbstractCTCapture) && ct_capture_total(cap) === nothing)
end

@inline function _ct_use_compact_face_launch(
    block::Block, b0_face, local_periodic::NTuple{3,Bool}, em_capture, ::Val{DIR},
) where {DIR}
    (block.B0_cell === nothing && b0_face === nothing) || return false
    _ct_em_capture_is_inactive(em_capture) || return false
    h = STRUCTURED_FLUX_TANGENTIAL_HALO
    t1 = DIR == 1 ? 2 : 1
    t2 = DIR == 3 ? 2 : 3
    return local_periodic[DIR] || (h > 0 && (local_periodic[t1] || local_periodic[t2]))
end

@inline function _ct_compact_face_launch_config(
    nxp, nyp, nzp,
    local_periodic::NTuple{3,Bool}, ::Val{DIR}, threads_base, compact_launch::Bool,
) where {DIR}
    i_lo, i_hi, j_lo, j_hi, k_lo, k_hi = _ct_face_compact_bounds(
        Int32(nxp), Int32(nyp), Int32(nzp), local_periodic, Val(DIR), compact_launch,
    )
    if !compact_launch
        nb = (
            Int32(cld(i_hi, threads_base[1])),
            Int32(cld(j_hi, threads_base[2])),
            Int32(cld(k_hi, threads_base[3])),
        )
        return threads_base, nb
    end
    dx = i_hi - i_lo + Int32(1)
    dy = j_hi - j_lo + Int32(1)
    dz = k_hi - k_lo + Int32(1)
    th = @static if @isdefined(USE_CPU) && USE_CPU
        threads_base
    else
        max_tpb = Int32(max(prod(threads_base), 1))
        tx_cap = @static if @isdefined(USE_ROCM) && USE_ROCM
            Int32(64)
        else
            Int32(32)
        end
        tx = min(tx_cap, max_tpb)
        tz = (dz <= Int32(1) || (dz <= Int32(3) && isodd(dz))) ? Int32(1) :
             min(Int32(2), max(Int32(1), max_tpb ÷ tx))
        ty = max(Int32(1), max_tpb ÷ (tx * tz))
        (tx, ty, tz)
    end
    nb = (
        Int32(cld(dx, th[1])),
        Int32(cld(dy, th[2])),
        Int32(cld(dz, th[3])),
    )
    return th, nb
end

function _ct_fill_periodic_face_flux!(
    flux, rho_sum, cache, ::Val{DIR},
    local_periodic::NTuple{3,Bool}, nxp::Integer, nyp::Integer, nzp::Integer,
)::Nothing where {DIR}
    nxp32, nyp32, nzp32 = Int32(nxp), Int32(nyp), Int32(nzp)
    h = Int32(STRUCTURED_FLUX_TANGENTIAL_HALO)
    if local_periodic[DIR]
        lo1 = (DIR != 1 && local_periodic[1]) ? h + Int32(1) : Int32(1)
        hi1 = (DIR != 1 && local_periodic[1]) ? nxp32 + h : nxp32 + Int32(2) * h
        lo2 = (DIR != 2 && local_periodic[2]) ? h + Int32(1) : Int32(1)
        hi2 = (DIR != 2 && local_periodic[2]) ? nyp32 + h : nyp32 + Int32(2) * h
        lo3 = (DIR != 3 && local_periodic[3]) ? h + Int32(1) : Int32(1)
        hi3 = (DIR != 3 && local_periodic[3]) ? nzp32 + h : nzp32 + Int32(2) * h
        t1_len = DIR == 1 ? (hi2 - lo2 + Int32(1)) : (hi1 - lo1 + Int32(1))
        t2_len = DIR == 3 ? (hi2 - lo2 + Int32(1)) : (hi3 - lo3 + Int32(1))
        th = _ct_coalesced_3d_threads(t1_len, t2_len, Int32(1))
        nb = (cld(t1_len, th[1]), cld(t2_len, th[2]), Int32(1))
        @gpu_launch threads=th blocks=nb ct_mhd_fill_periodic_face_normal_kernel!(
            flux, rho_sum, cache, Val(DIR), nxp32, nyp32, nzp32, local_periodic,
        )
    end
    if h > Int32(0)
        n1 = DIR == 1 ? nxp32 + Int32(1) : nxp32 + Int32(2) * h
        n2 = DIR == 2 ? nyp32 + Int32(1) : nyp32 + Int32(2) * h
        n3 = DIR == 3 ? nzp32 + Int32(1) : nzp32 + Int32(2) * h
        if DIR != 1 && local_periodic[1]
            th = _ct_coalesced_3d_threads(h, n2, n3)
            nb = (cld(h, th[1]), cld(n2, th[2]), cld(n3, th[3]))
            @gpu_launch threads=th blocks=nb ct_mhd_fill_periodic_face_transverse_kernel!(
                flux, rho_sum, Val(DIR), Val(1), nxp32, nyp32, nzp32,
            )
        end
        if DIR != 2 && local_periodic[2]
            th = _ct_coalesced_3d_threads(n1, h, n3)
            nb = (cld(n1, th[1]), cld(h, th[2]), cld(n3, th[3]))
            @gpu_launch threads=th blocks=nb ct_mhd_fill_periodic_face_transverse_kernel!(
                flux, rho_sum, Val(DIR), Val(2), nxp32, nyp32, nzp32,
            )
        end
        if DIR != 3 && local_periodic[3]
            th = _ct_coalesced_3d_threads(n1, n2, h)
            nb = (cld(n1, th[1]), cld(n2, th[2]), cld(h, th[3]))
            @gpu_launch threads=th blocks=nb ct_mhd_fill_periodic_face_transverse_kernel!(
                flux, rho_sum, Val(DIR), Val(3), nxp32, nyp32, nzp32,
            )
        end
    end
    return nothing
end

function compute_structured_point_face_fluxes!(block::Block, dt, ϕ, Fx, Fy, Fz,
                      rho_sum_x, rho_sum_y, rho_sum_z,
                      Fv_x, Fv_y, Fv_z, world_rank, tt,
                      threads_recon_i, threads_recon_j, threads_recon_k,
                      threads_visc_i, threads_visc_j, threads_visc_k,
                      rk_stage::Int32, pos_meta, pos_values,
                      em_capture_x=nothing, em_capture_y=nothing, em_capture_z=nothing,
                      producer_flux_capture_x=nothing, producer_flux_capture_y=nothing, producer_flux_capture_z=nothing,
                      interface_trace_capture=nothing,
                      interface_trace_target_i=0, interface_trace_target_j=0, interface_trace_target_k=0;
                      positivity_hook=nothing,
                      local_periodic::NTuple{3,Bool}=(false,false,false),
                      ch_glm::FT=zero(FT),
                      cache_i=nothing, cache_j=nothing, cache_k=nothing,
                      weno7_fail_meta=nothing, weno7_fail_value=nothing,
                      build_weno7_cache::Bool=true,
                      run_shock_pass::Bool=true)
    Q = block.Q
    U = block.U
    Areai, nxi, nyi, nzi = block.Areai, block.nxi, block.nyi, block.nzi
    Areaj, nxj, nyj, nzj = block.Areaj, block.nxj, block.nyj, block.nzj
    Areak, nxk, nyk, nzk = block.Areak, block.nxk, block.nyk, block.nzk
    Vol = block.Vol
    nxp, nyp, nzp = block.Nx, block.Ny, block.Nz
    positivity_periodic_context = (
        Q=Q, U=U, E_pert=block.E_pert,
        dims=(Int(nxp), Int(nyp), Int(nzp)),
        periodic=local_periodic,
    )

    # Per-direction grid sizes using per-direction auto-tuned thread configs
    nb_recon_i = (Int32(cld(nxp+2*NG, threads_recon_i[1])), Int32(cld(nyp+2*NG, threads_recon_i[2])), Int32(cld(nzp+2*NG, threads_recon_i[3])))
    nb_recon_j = (Int32(cld(nxp+2*NG, threads_recon_j[1])), Int32(cld(nyp+2*NG, threads_recon_j[2])), Int32(cld(nzp+2*NG, threads_recon_j[3])))
    nb_recon_k = (Int32(cld(nxp+2*NG, threads_recon_k[1])), Int32(cld(nyp+2*NG, threads_recon_k[2])), Int32(cld(nzp+2*NG, threads_recon_k[3])))
    nb_ct_recon_i = (Int32(cld(nxp+NG, threads_recon_i[1])), Int32(cld(nyp+NG+STRUCTURED_FLUX_TANGENTIAL_HALO, threads_recon_i[2])), Int32(cld(nzp+NG+STRUCTURED_FLUX_TANGENTIAL_HALO, threads_recon_i[3])))
    nb_ct_recon_j = (Int32(cld(nxp+NG+STRUCTURED_FLUX_TANGENTIAL_HALO, threads_recon_j[1])), Int32(cld(nyp+NG, threads_recon_j[2])), Int32(cld(nzp+NG+STRUCTURED_FLUX_TANGENTIAL_HALO, threads_recon_j[3])))
    nb_ct_recon_k = (Int32(cld(nxp+NG+STRUCTURED_FLUX_TANGENTIAL_HALO, threads_recon_k[1])), Int32(cld(nyp+NG+STRUCTURED_FLUX_TANGENTIAL_HALO, threads_recon_k[2])), Int32(cld(nzp+NG, threads_recon_k[3])))
    @static if ct_emf_scheme == CT_EMF_WENO7_SG07
        nb_weno_i = (Int32(cld(nxp+NG, threads_recon_i[1])), Int32(cld(nyp+2*NG, threads_recon_i[2])), Int32(cld(nzp+2*NG, threads_recon_i[3])))
        nb_weno_j = (Int32(cld(nxp+2*NG, threads_recon_j[1])), Int32(cld(nyp+NG, threads_recon_j[2])), Int32(cld(nzp+2*NG, threads_recon_j[3])))
        nb_weno_k = (Int32(cld(nxp+2*NG, threads_recon_k[1])), Int32(cld(nyp+2*NG, threads_recon_k[2])), Int32(cld(nzp+NG, threads_recon_k[3])))
        th_weno_scan_i = _ct_coalesced_3d_threads(nxp+1, nyp+2*NG, nzp+2*NG)
        th_weno_scan_j = _ct_coalesced_3d_threads(nxp+2*NG, nyp+1, nzp+2*NG)
        th_weno_scan_k = _ct_coalesced_3d_threads(nxp+2*NG, nyp+2*NG, nzp+1)
        nb_weno_scan_i = (Int32(cld(nxp+1, th_weno_scan_i[1])), Int32(cld(nyp+2*NG, th_weno_scan_i[2])), Int32(cld(nzp+2*NG, th_weno_scan_i[3])))
        nb_weno_scan_j = (Int32(cld(nxp+2*NG, th_weno_scan_j[1])), Int32(cld(nyp+1, th_weno_scan_j[2])), Int32(cld(nzp+2*NG, th_weno_scan_j[3])))
        nb_weno_scan_k = (Int32(cld(nxp+2*NG, th_weno_scan_k[1])), Int32(cld(nyp+2*NG, th_weno_scan_k[2])), Int32(cld(nzp+1, th_weno_scan_k[3])))
        nb_conser_i, nb_conser_j, nb_conser_k = nb_weno_i, nb_weno_j, nb_weno_k
    else
        nb_conser_i, nb_conser_j, nb_conser_k = nb_recon_i, nb_recon_j, nb_recon_k
    end
    nb_visc_i  = (Int32(cld(nxp+2*NG, threads_visc_i[1])),  Int32(cld(nyp+2*NG, threads_visc_i[2])),  Int32(cld(nzp+2*NG, threads_visc_i[3])))
    nb_visc_j  = (Int32(cld(nxp+2*NG, threads_visc_j[1])),  Int32(cld(nyp+2*NG, threads_visc_j[2])),  Int32(cld(nzp+2*NG, threads_visc_j[3])))
    nb_visc_k  = (Int32(cld(nxp+2*NG, threads_visc_k[1])),  Int32(cld(nyp+2*NG, threads_visc_k[2])),  Int32(cld(nzp+2*NG, threads_visc_k[3])))

    si = block.stencil_i; Δsi = block.Δstencil_i; lpi = block.lin_phi_i
    sj = block.stencil_j; Δsj = block.Δstencil_j; lpj = block.lin_phi_j
    sk = block.stencil_k; Δsk = block.Δstencil_k; lpk = block.lin_phi_k
    sRi = block.stencil_R_i; ΔsRi = block.Δstencil_R_i
    sRj = block.stencil_R_j; ΔsRj = block.Δstencil_R_j
    sRk = block.stencil_R_k; ΔsRk = block.Δstencil_R_k
    is_ct_eigen = (reconstruction == RECONSTRUCTION_EIGEN && equation_type == :MHD && ct_mode)
    need_weno7_cache = build_weno7_cache || !is_ct_eigen
    @static if ct_emf_scheme == CT_EMF_WENO7_SG07
        need_weno7_cache && ct_weno7_reset_failure!(weno7_fail_meta, weno7_fail_value)
    end
    if reconstruction == RECONSTRUCTION_EIGEN && equation_type == :MHD && ct_mode
        # F* temporarily stores left states and Fv_* stores right states. HLLD
        # consumes them immediately; viscous/resistive kernels overwrite Fv_* below.
        @static if ct_emf_scheme == CT_EMF_WENO7_SG07
            hlld_cache_i = build_weno7_cache ? cache_i : nothing
            hlld_cache_j = build_weno7_cache ? cache_j : nothing
            hlld_cache_k = build_weno7_cache ? cache_k : nothing
            hlld_vol = build_weno7_cache ? Vol : nothing
            hlld_dt = build_weno7_cache ? FT(dt) : zero(FT)
        else
            hlld_cache_i = nothing
            hlld_cache_j = nothing
            hlld_cache_k = nothing
            hlld_vol = nothing
            hlld_dt = zero(FT)
        end
        use_hlld_pg = (block.B0_cell === nothing && _ct_hlld_point6_geom_match())
        hlld_pg_val = use_hlld_pg ? Val(true) : Val(false)
        hAreai, hnxi, hnyi, hnzi, hAreaj, hnxj, hnyj, hnzj, hAreak, hnxk, hnyk, hnzk = use_hlld_pg ?
            _structured_point6_face_geom(block) :
            (Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk)
        use_pregeom_i = (block.B0_cell === nothing && block.B0x_face === nothing)
        use_compact_i = _ct_use_compact_face_launch(block, block.B0x_face, local_periodic, em_capture_x, Val(1))
        th_ct_i, nb_ct_i = _ct_compact_face_launch_config(nxp, nyp, nzp, local_periodic, Val(1), threads_recon_i, use_compact_i)
        if use_pregeom_i
            @gpu_launch threads=th_ct_i blocks=nb_ct_i ct_mhd_face_geometry_bn_i_kernel!(Q, Fv_x, Areai, nxi, nyi, nzi, block.Bx_face, nxp, nyp, nzp, Int32(0), local_periodic, use_compact_i)
        end
        face_geom_i = use_pregeom_i ? Fv_x : nothing
        @gpu_launch threads=th_ct_i blocks=nb_ct_i ct_mhd_characteristic_reconstruct_left_i_kernel!(Q, Fx, Areai, nxi, nyi, nzi, block.Bx_face, nxp, nyp, nzp, Int32(0), pos_meta, pos_values, block.B0x_face, block.B0_cell, ϕ, local_periodic, face_geom_i, use_compact_i)
        @gpu_launch threads=th_ct_i blocks=nb_ct_i ct_mhd_characteristic_reconstruct_right_i_kernel!(Q, Fv_x, Areai, nxi, nyi, nzi, block.Bx_face, nxp, nyp, nzp, Int32(0), pos_meta, pos_values, block.B0x_face, block.B0_cell, ϕ, local_periodic, face_geom_i, use_compact_i)
        @gpu_launch threads=th_ct_i blocks=nb_ct_i ct_mhd_hlld_flux_i_kernel!(Fx, Fv_x, Fx, rho_sum_x, hAreai, hnxi, hnyi, hnzi, nxp, nyp, nzp, ch_glm, Int32(0), pos_meta, block.B0x_face, block.B0_cell, ϕ, hlld_cache_i, hlld_vol, hlld_dt, local_periodic, use_compact_i, hlld_pg_val, em_capture_x)
        use_compact_i && _ct_fill_periodic_face_flux!(Fx, rho_sum_x, hlld_cache_i, Val(1), local_periodic, nxp, nyp, nzp)
        @static if (!@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE) && CT_POSITIVITY_DIAGNOSTICS && CT_INTERFACE_TRACE_ENABLED
            if positivity_hook !== nothing
                gpu_sync()
                positivity_hook(pos_meta, pos_values, Int32(1))
                ct_check_positivity_or_abort!(
                    pos_meta, pos_values; rank=world_rank, block=block.id,
                    step=tt, rk_stage=rk_stage,
                    periodic_context=positivity_periodic_context,
                )
            end
        end
        @check_nan(Fx, "Fx after split characteristic HLLD", block.id, world_rank, tt)
        @static if ct_emf_scheme == CT_EMF_WENO7_SG07
            if build_weno7_cache
                use_per_i = (block.B0_cell === nothing && block.B0x_face === nothing)
                if !(use_per_i && local_periodic[2] && local_periodic[3])
                    @gpu_launch threads=threads_recon_i blocks=nb_weno_i ct_mhd_characteristic_weno7_cache_i_kernel!(Q, cache_i, Areai, nxi, nyi, nzi, block.Bx_face, Vol, nxp, nyp, nzp, ch_glm, dt, Int32(0), block.B0x_face, block.B0_cell, pos_meta, ϕ, Fx, rho_sum_x, local_periodic, true, use_per_i)
                end
                if use_per_i && (local_periodic[2] || local_periodic[3])
                    ct_weno7_fill_periodic_cache_transverse!(cache_i, Val(1), local_periodic, nxp, nyp, nzp)
                end
            end
        end

        use_pregeom_j = (block.B0_cell === nothing && block.B0y_face === nothing)
        use_compact_j = _ct_use_compact_face_launch(block, block.B0y_face, local_periodic, em_capture_y, Val(2))
        th_ct_j, nb_ct_j = _ct_compact_face_launch_config(nxp, nyp, nzp, local_periodic, Val(2), threads_recon_j, use_compact_j)
        if use_pregeom_j
            @gpu_launch threads=th_ct_j blocks=nb_ct_j ct_mhd_face_geometry_bn_j_kernel!(Q, Fv_y, Areaj, nxj, nyj, nzj, block.By_face, nxp, nyp, nzp, Int32(0), local_periodic, use_compact_j)
        end
        face_geom_j = use_pregeom_j ? Fv_y : nothing
        @gpu_launch threads=th_ct_j blocks=nb_ct_j ct_mhd_characteristic_reconstruct_left_j_kernel!(Q, Fy, Areaj, nxj, nyj, nzj, block.By_face, nxp, nyp, nzp, Int32(0), pos_meta, pos_values, block.B0y_face, block.B0_cell, ϕ, local_periodic, face_geom_j, use_compact_j)
        @gpu_launch threads=th_ct_j blocks=nb_ct_j ct_mhd_characteristic_reconstruct_right_j_kernel!(Q, Fv_y, Areaj, nxj, nyj, nzj, block.By_face, nxp, nyp, nzp, Int32(0), pos_meta, pos_values, block.B0y_face, block.B0_cell, ϕ, local_periodic, face_geom_j, use_compact_j)
        @gpu_launch threads=th_ct_j blocks=nb_ct_j ct_mhd_hlld_flux_j_kernel!(Fy, Fv_y, Fy, rho_sum_y, hAreaj, hnxj, hnyj, hnzj, nxp, nyp, nzp, ch_glm, Int32(0), pos_meta, block.B0y_face, block.B0_cell, ϕ, hlld_cache_j, hlld_vol, hlld_dt, local_periodic, use_compact_j, hlld_pg_val, em_capture_y)
        use_compact_j && _ct_fill_periodic_face_flux!(Fy, rho_sum_y, hlld_cache_j, Val(2), local_periodic, nxp, nyp, nzp)
        @static if (!@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE) && CT_POSITIVITY_DIAGNOSTICS && CT_INTERFACE_TRACE_ENABLED
            if positivity_hook !== nothing
                gpu_sync()
                positivity_hook(pos_meta, pos_values, Int32(2))
                ct_check_positivity_or_abort!(
                    pos_meta, pos_values; rank=world_rank, block=block.id,
                    step=tt, rk_stage=rk_stage,
                    periodic_context=positivity_periodic_context,
                )
            end
        end
        @check_nan(Fy, "Fy after split characteristic HLLD", block.id, world_rank, tt)
        @static if ct_emf_scheme == CT_EMF_WENO7_SG07
            if build_weno7_cache
                use_per_j = (block.B0_cell === nothing && block.B0y_face === nothing)
                if !(use_per_j && local_periodic[1] && local_periodic[3])
                    @gpu_launch threads=threads_recon_j blocks=nb_weno_j ct_mhd_characteristic_weno7_cache_j_kernel!(Q, cache_j, Areaj, nxj, nyj, nzj, block.By_face, Vol, nxp, nyp, nzp, ch_glm, dt, Int32(0), block.B0y_face, block.B0_cell, pos_meta, ϕ, Fy, rho_sum_y, local_periodic, true, use_per_j)
                end
                if use_per_j && (local_periodic[1] || local_periodic[3])
                    ct_weno7_fill_periodic_cache_transverse!(cache_j, Val(2), local_periodic, nxp, nyp, nzp)
                end
            end
        end

        use_pregeom_k = (block.B0_cell === nothing && block.B0z_face === nothing)
        use_compact_k = _ct_use_compact_face_launch(block, block.B0z_face, local_periodic, em_capture_z, Val(3))
        th_ct_k, nb_ct_k = _ct_compact_face_launch_config(nxp, nyp, nzp, local_periodic, Val(3), threads_recon_k, use_compact_k)
        if use_pregeom_k
            @gpu_launch threads=th_ct_k blocks=nb_ct_k ct_mhd_face_geometry_bn_k_kernel!(Q, Fv_z, Areak, nxk, nyk, nzk, block.Bz_face, nxp, nyp, nzp, Int32(0), local_periodic, use_compact_k)
        end
        face_geom_k = use_pregeom_k ? Fv_z : nothing
        @gpu_launch threads=th_ct_k blocks=nb_ct_k ct_mhd_characteristic_reconstruct_left_k_kernel!(Q, Fz, Areak, nxk, nyk, nzk, block.Bz_face, nxp, nyp, nzp, Int32(0), pos_meta, pos_values, block.B0z_face, block.B0_cell, ϕ, local_periodic, face_geom_k, use_compact_k)
        @gpu_launch threads=th_ct_k blocks=nb_ct_k ct_mhd_characteristic_reconstruct_right_k_kernel!(Q, Fv_z, Areak, nxk, nyk, nzk, block.Bz_face, nxp, nyp, nzp, Int32(0), pos_meta, pos_values, block.B0z_face, block.B0_cell, ϕ, local_periodic, face_geom_k, use_compact_k)
        @gpu_launch threads=th_ct_k blocks=nb_ct_k ct_mhd_hlld_flux_k_kernel!(Fz, Fv_z, Fz, rho_sum_z, hAreak, hnxk, hnyk, hnzk, nxp, nyp, nzp, ch_glm, Int32(0), pos_meta, block.B0z_face, block.B0_cell, ϕ, hlld_cache_k, hlld_vol, hlld_dt, local_periodic, use_compact_k, hlld_pg_val, em_capture_z)
        use_compact_k && _ct_fill_periodic_face_flux!(Fz, rho_sum_z, hlld_cache_k, Val(3), local_periodic, nxp, nyp, nzp)
        @static if (!@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE) && CT_POSITIVITY_DIAGNOSTICS && CT_INTERFACE_TRACE_ENABLED
            if positivity_hook !== nothing
                gpu_sync()
                positivity_hook(pos_meta, pos_values, Int32(3))
                ct_check_positivity_or_abort!(
                    pos_meta, pos_values; rank=world_rank, block=block.id,
                    step=tt, rk_stage=rk_stage,
                    periodic_context=positivity_periodic_context,
                )
            end
        end
        @check_nan(Fz, "Fz after split characteristic HLLD", block.id, world_rank, tt)
        @static if ct_emf_scheme == CT_EMF_WENO7_SG07
            if build_weno7_cache
                use_per_k = (block.B0_cell === nothing && block.B0z_face === nothing)
                if !(use_per_k && local_periodic[1] && local_periodic[2])
                    @gpu_launch threads=threads_recon_k blocks=nb_weno_k ct_mhd_characteristic_weno7_cache_k_kernel!(Q, cache_k, Areak, nxk, nyk, nzk, block.Bz_face, Vol, nxp, nyp, nzp, ch_glm, dt, Int32(0), block.B0z_face, block.B0_cell, pos_meta, ϕ, Fz, rho_sum_z, local_periodic, true, use_per_k)
                end
                if use_per_k && (local_periodic[1] || local_periodic[2])
                    ct_weno7_fill_periodic_cache_transverse!(cache_k, Val(3), local_periodic, nxp, nyp, nzp)
                end
            end
        end
    elseif reconstruction == RECONSTRUCTION_EIGEN
        use_pg, geom = _structured_point6_face_geom_optional(block)
        if use_pg
            _launch_eigen_point_reconstruct!(
                block, Q, U, ϕ, Fx, Fy, Fz, geom, threads_recon_i, threads_recon_j, threads_recon_k,
                ch_glm, Int32(0), nothing, Val(true), run_shock_pass, true, world_rank, tt,
            )
        else
            _launch_eigen_point_reconstruct!(
                block, Q, U, ϕ, Fx, Fy, Fz, geom, threads_recon_i, threads_recon_j, threads_recon_k,
                ch_glm, Int32(0), nothing, Val(false), run_shock_pass, true, world_rank, tt,
            )
        end
    elseif reconstruction == RECONSTRUCTION_PRIMITIVE
        _bx_ct = ct_mode ? block.Bx_face : block.ϕ
        _by_ct = ct_mode ? block.By_face : block.ϕ
        _bz_ct = ct_mode ? block.Bz_face : block.ϕ
        @gpu_launch threads=threads_recon_i blocks=nb_conser_i Prim_reconstruct_i(Q, U, ϕ, Areai, Fx, rho_sum_x, Areai, nxi, nyi, nzi, nxp, nyp, nzp, si, Δsi, lpi, sRi, ΔsRi, ch_glm, Int32(0), _bx_ct, cache_i, Vol, dt, rk_stage, pos_meta, pos_values, block.B0x_face, block.B0_cell, em_capture_x, producer_flux_capture_x, block.rho_e_aux, interface_trace_capture, interface_trace_target_i, interface_trace_target_j, interface_trace_target_k)
        @static if (!@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE) && CT_POSITIVITY_DIAGNOSTICS
            gpu_sync()
            @static if CT_INTERFACE_TRACE_ENABLED
                positivity_hook === nothing ||
                    positivity_hook(pos_meta, pos_values, Int32(1))
            end
            ct_check_positivity_or_abort!(pos_meta, pos_values; rank=world_rank, block=block.id, step=tt, rk_stage=rk_stage)
        end
        @check_nan(Fx, "Fx after Prim_reconstruct_i", block.id, world_rank, tt)
        @gpu_launch threads=threads_recon_j blocks=nb_conser_j Prim_reconstruct_j(Q, U, ϕ, Areaj, Fy, rho_sum_y, Areaj, nxj, nyj, nzj, nxp, nyp, nzp, sj, Δsj, lpj, sRj, ΔsRj, ch_glm, Int32(0), _by_ct, cache_j, Vol, dt, rk_stage, pos_meta, pos_values, block.B0y_face, block.B0_cell, em_capture_y, producer_flux_capture_y, block.rho_e_aux, interface_trace_capture, interface_trace_target_i, interface_trace_target_j, interface_trace_target_k)
        @static if (!@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE) && CT_POSITIVITY_DIAGNOSTICS
            gpu_sync()
            @static if CT_INTERFACE_TRACE_ENABLED
                positivity_hook === nothing ||
                    positivity_hook(pos_meta, pos_values, Int32(2))
            end
            ct_check_positivity_or_abort!(pos_meta, pos_values; rank=world_rank, block=block.id, step=tt, rk_stage=rk_stage)
        end
        @check_nan(Fy, "Fy after Prim_reconstruct_j", block.id, world_rank, tt)
        @gpu_launch threads=threads_recon_k blocks=nb_conser_k Prim_reconstruct_k(Q, U, ϕ, Areak, Fz, rho_sum_z, Areak, nxk, nyk, nzk, nxp, nyp, nzp, sk, Δsk, lpk, sRk, ΔsRk, ch_glm, Int32(0), _bz_ct, cache_k, Vol, dt, rk_stage, pos_meta, pos_values, block.B0z_face, block.B0_cell, em_capture_z, producer_flux_capture_z, block.rho_e_aux, interface_trace_capture, interface_trace_target_i, interface_trace_target_j, interface_trace_target_k)
        @static if (!@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE) && CT_POSITIVITY_DIAGNOSTICS
            gpu_sync()
            @static if CT_INTERFACE_TRACE_ENABLED
                positivity_hook === nothing ||
                    positivity_hook(pos_meta, pos_values, Int32(3))
            end
            ct_check_positivity_or_abort!(pos_meta, pos_values; rank=world_rank, block=block.id, step=tt, rk_stage=rk_stage)
        end
        @check_nan(Fz, "Fz after Prim_reconstruct_k", block.id, world_rank, tt)
    else
        _bx_ct = ct_mode ? block.Bx_face : block.ϕ
        _by_ct = ct_mode ? block.By_face : block.ϕ
        _bz_ct = ct_mode ? block.Bz_face : block.ϕ
        @gpu_launch threads=threads_recon_i blocks=nb_conser_i Conser_reconstruct_i(Q, U, ϕ, Areai, Fx, rho_sum_x, Areai, nxi, nyi, nzi, nxp, nyp, nzp, si, Δsi, lpi, sRi, ΔsRi, ch_glm, Int32(0), _bx_ct, cache_i, Vol, dt, rk_stage, pos_meta, pos_values, block.B0x_face, block.B0_cell, em_capture_x, producer_flux_capture_x, block.rho_e_aux, interface_trace_capture, interface_trace_target_i, interface_trace_target_j, interface_trace_target_k)
        @static if (!@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE) && CT_POSITIVITY_DIAGNOSTICS
            gpu_sync()
            @static if CT_INTERFACE_TRACE_ENABLED
                positivity_hook === nothing ||
                    positivity_hook(pos_meta, pos_values, Int32(1))
            end
            ct_check_positivity_or_abort!(pos_meta, pos_values; rank=world_rank, block=block.id, step=tt, rk_stage=rk_stage)
        end
        @check_nan(Fx, "Fx after Conser_reconstruct_i", block.id, world_rank, tt)
        @gpu_launch threads=threads_recon_j blocks=nb_conser_j Conser_reconstruct_j(Q, U, ϕ, Areaj, Fy, rho_sum_y, Areaj, nxj, nyj, nzj, nxp, nyp, nzp, sj, Δsj, lpj, sRj, ΔsRj, ch_glm, Int32(0), _by_ct, cache_j, Vol, dt, rk_stage, pos_meta, pos_values, block.B0y_face, block.B0_cell, em_capture_y, producer_flux_capture_y, block.rho_e_aux, interface_trace_capture, interface_trace_target_i, interface_trace_target_j, interface_trace_target_k)
        @static if (!@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE) && CT_POSITIVITY_DIAGNOSTICS
            gpu_sync()
            @static if CT_INTERFACE_TRACE_ENABLED
                positivity_hook === nothing ||
                    positivity_hook(pos_meta, pos_values, Int32(2))
            end
            ct_check_positivity_or_abort!(pos_meta, pos_values; rank=world_rank, block=block.id, step=tt, rk_stage=rk_stage)
        end
        @check_nan(Fy, "Fy after Conser_reconstruct_j", block.id, world_rank, tt)
        @gpu_launch threads=threads_recon_k blocks=nb_conser_k Conser_reconstruct_k(Q, U, ϕ, Areak, Fz, rho_sum_z, Areak, nxk, nyk, nzk, nxp, nyp, nzp, sk, Δsk, lpk, sRk, ΔsRk, ch_glm, Int32(0), _bz_ct, cache_k, Vol, dt, rk_stage, pos_meta, pos_values, block.B0z_face, block.B0_cell, em_capture_z, producer_flux_capture_z, block.rho_e_aux, interface_trace_capture, interface_trace_target_i, interface_trace_target_j, interface_trace_target_k)
        @static if (!@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE) && CT_POSITIVITY_DIAGNOSTICS
            gpu_sync()
            @static if CT_INTERFACE_TRACE_ENABLED
                positivity_hook === nothing ||
                    positivity_hook(pos_meta, pos_values, Int32(3))
            end
            ct_check_positivity_or_abort!(pos_meta, pos_values; rank=world_rank, block=block.id, step=tt, rk_stage=rk_stage)
        end
        @check_nan(Fz, "Fz after Conser_reconstruct_k", block.id, world_rank, tt)
    end
    @static if ct_emf_scheme == CT_EMF_WENO7_SG07
        if need_weno7_cache
            @gpu_launch threads=th_weno_scan_i blocks=nb_weno_scan_i ct_weno7_validate_finite_kernel!(weno7_fail_meta, weno7_fail_value, cache_i, Int32(1), Int32(1), Int32(nxp+1), Int32(nyp+2NG), Int32(nzp+2NG), Int32(4))
            @gpu_launch threads=th_weno_scan_j blocks=nb_weno_scan_j ct_weno7_validate_finite_kernel!(weno7_fail_meta, weno7_fail_value, cache_j, Int32(1), Int32(2), Int32(nxp+2NG), Int32(nyp+1), Int32(nzp+2NG), Int32(4))
            @gpu_launch threads=th_weno_scan_k blocks=nb_weno_scan_k ct_weno7_validate_finite_kernel!(weno7_fail_meta, weno7_fail_value, cache_k, Int32(1), Int32(3), Int32(nxp+2NG), Int32(nyp+2NG), Int32(nzp+1), Int32(4))
            gpu_sync()
            @static if (!@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE) && CT_POSITIVITY_DIAGNOSTICS
                if is_ct_eigen && positivity_hook === nothing
                    ct_check_positivity_or_abort!(
                        pos_meta, pos_values; rank=world_rank, block=block.id,
                        step=tt, rk_stage=rk_stage,
                        periodic_context=positivity_periodic_context,
                    )
                end
            end
            ct_weno7_check_failure!(weno7_fail_meta, weno7_fail_value; rank=world_rank, block=block.id, rk_stage=Int(rk_stage))
        else
            @static if (!@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE) && CT_POSITIVITY_DIAGNOSTICS
                if is_ct_eigen && positivity_hook === nothing
                    gpu_sync()
                    ct_check_positivity_or_abort!(
                        pos_meta, pos_values; rank=world_rank, block=block.id,
                        step=tt, rk_stage=rk_stage,
                        periodic_context=positivity_periodic_context,
                    )
                end
            end
        end
    else
        @static if (!@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE) && CT_POSITIVITY_DIAGNOSTICS
            if is_ct_eigen && positivity_hook === nothing
                gpu_sync()
                ct_check_positivity_or_abort!(
                    pos_meta, pos_values; rank=world_rank, block=block.id,
                    step=tt, rk_stage=rk_stage,
                    periodic_context=positivity_periodic_context,
                )
            end
        end
    end

end

@inline function _structured_coalesced_3d_threads(nxp, nyp, nzp)
    @static if @isdefined(USE_CPU) && USE_CPU
        return nthreads
    elseif @isdefined(USE_ROCM) && USE_ROCM
        return nzp <= Int32(1) ? (Int32(64), Int32(4), Int32(1)) : (Int32(64), Int32(2), Int32(1))
    else
        return nzp <= Int32(1) ? (Int32(32), Int32(8), Int32(1)) : (Int32(32), Int32(4), Int32(2))
    end
end

@inline function _ct_coalesced_3d_threads(n1, n2, n3)
    @static if @isdefined(USE_CPU) && USE_CPU
        return nthreads
    elseif @isdefined(USE_ROCM) && USE_ROCM
        return (n3 <= Int32(1) || (n3 <= Int32(3) && isodd(n3))) ? (Int32(64), Int32(4), Int32(1)) : (Int32(64), Int32(2), Int32(2))
    else
        return (n3 <= Int32(1) || (n3 <= Int32(3) && isodd(n3))) ? (Int32(32), Int32(8), Int32(1)) : (Int32(32), Int32(4), Int32(2))
    end
end

const _POINT6_FACE_GEOM_CACHE = WeakKeyDict{Any, Any}()

function structured_precompute_point6_geom_kernel!(
    pt_Area, pt_nx, pt_ny, pt_nz, Area, nx, ny, nz,
    nx_d::Int32, ny_d::Int32, nz_d::Int32, ::Val{DIR},
) where {DIR}
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    (i > nx_d || j > ny_d || k > nz_d) && return
    a, x, y, z = structured_face_point_geometry6(Area, nx, ny, nz, i, j, k, Val(DIR))
    @inbounds begin
        pt_Area[i, j, k] = a
        pt_nx[i, j, k] = x
        pt_ny[i, j, k] = y
        pt_nz[i, j, k] = z
    end
    return
end

function _structured_point6_face_geom(block::Block)
    is_point6 = @static if @isdefined(structured_face_quadrature) && @isdefined(STRUCTURED_FACE_POINT6)
        structured_face_quadrature == STRUCTURED_FACE_POINT6
    else
        false
    end
    if !is_point6
        return (
            block.Areai, block.nxi, block.nyi, block.nzi,
            block.Areaj, block.nxj, block.nyj, block.nzj,
            block.Areak, block.nxk, block.nyk, block.nzk,
        )
    end
    src_ids = (objectid(block.Areai), objectid(block.Areaj), objectid(block.Areak))
    cached = get(_POINT6_FACE_GEOM_CACHE, block, nothing)
    if cached !== nothing && cached.src_ids === src_ids
        return cached.geom
    end
    geom = (
        similar(block.Areai), similar(block.nxi), similar(block.nyi), similar(block.nzi),
        similar(block.Areaj), similar(block.nxj), similar(block.nyj), similar(block.nzj),
        similar(block.Areak), similar(block.nxk), similar(block.nyk), similar(block.nzk),
    )
    configs = (
        (geom[1], geom[2], geom[3], geom[4], block.Areai, block.nxi, block.nyi, block.nzi, Val(1)),
        (geom[5], geom[6], geom[7], geom[8], block.Areaj, block.nxj, block.nyj, block.nzj, Val(2)),
        (geom[9], geom[10], geom[11], geom[12], block.Areak, block.nxk, block.nyk, block.nzk, Val(3)),
    )
    for (pA, px, py, pz, A, x, y, z, dir_val) in configs
        nxd = Int32(size(A, 1)); nyd = Int32(size(A, 2)); nzd = Int32(size(A, 3))
        th = _structured_coalesced_3d_threads(nxd, nyd, nzd)
        nb = (Int32(cld(nxd, th[1])), Int32(cld(nyd, th[2])), Int32(cld(nzd, th[3])))
        @gpu_launch threads=th blocks=nb structured_precompute_point6_geom_kernel!(
            pA, px, py, pz, A, x, y, z, nxd, nyd, nzd, dir_val,
        )
    end
    gpu_sync()
    _POINT6_FACE_GEOM_CACHE[block] = (src_ids=src_ids, geom=geom)
    return geom
end

function clear_point6_face_geom_cache!(blocks=nothing)
    freed_any = false
    if blocks === nothing
        for (_, entry) in _POINT6_FACE_GEOM_CACHE
            if !freed_any
                isdefined(@__MODULE__, :gpu_sync) && gpu_sync()
                freed_any = true
            end
            if isdefined(@__MODULE__, :gpu_unsafe_free!)
                for arr in entry.geom
                    gpu_unsafe_free!(arr)
                end
            end
        end
        empty!(_POINT6_FACE_GEOM_CACHE)
    else
        for (_, b) in blocks
            entry = pop!(_POINT6_FACE_GEOM_CACHE, b, nothing)
            entry === nothing && continue
            if !freed_any
                isdefined(@__MODULE__, :gpu_sync) && gpu_sync()
                freed_any = true
            end
            if isdefined(@__MODULE__, :gpu_unsafe_free!)
                for arr in entry.geom
                    gpu_unsafe_free!(arr)
                end
            end
        end
    end
    return nothing
end

function _structured_point6_geom_cache_mode()::Symbol
    env = isdefined(@__MODULE__, :ENV) ? getfield(@__MODULE__, :ENV) : Base.ENV
    raw = lowercase(strip(String(get(env, "OPENCFD_POINT6_GEOM_CACHE", "auto"))))
    raw in ("off", "0", "false", "no") && return :off
    raw in ("on", "1", "true", "yes") && return :on
    return :auto
end

function _structured_point6_geom_min_free_bytes()::Int64
    env = isdefined(@__MODULE__, :ENV) ? getfield(@__MODULE__, :ENV) : Base.ENV
    raw = strip(String(get(env, "OPENCFD_POINT6_GEOM_MIN_FREE_MB", "5632")))
    parsed = tryparse(Int64, raw)
    mb = parsed === nothing ? Int64(5632) : max(Int64(0), parsed)
    return mb * Int64(1_048_576)
end

function _structured_point6_geom_would_cache(block::Block)::Bool
    is_point6 = @static if @isdefined(structured_face_quadrature) && @isdefined(STRUCTURED_FACE_POINT6)
        structured_face_quadrature == STRUCTURED_FACE_POINT6
    else
        false
    end
    is_point6 || return true
    mode = _structured_point6_geom_cache_mode()
    mode === :off && return false
    mode === :on && return true
    src_ids = (objectid(block.Areai), objectid(block.Areaj), objectid(block.Areak))
    cached = get(_POINT6_FACE_GEOM_CACHE, block, nothing)
    if cached !== nothing && cached.src_ids === src_ids
        return true
    end
    if ((@isdefined(USE_CUDA) && USE_CUDA) || (@isdefined(USE_ROCM) && USE_ROCM)) &&
       isdefined(@__MODULE__, :gpu_memory_info)
        free_b, total_b = gpu_memory_info()
        if total_b > UInt64(0)
            needed_b = Int64(4) * (Int64(sizeof(block.Areai)) + Int64(sizeof(block.Areaj)) + Int64(sizeof(block.Areak)))
            Int64(free_b) - needed_b < _structured_point6_geom_min_free_bytes() && return false
        end
    end
    return true
end

function _structured_point6_face_geom_optional(block::Block)
    raw_geom = (
        block.Areai, block.nxi, block.nyi, block.nzi,
        block.Areaj, block.nxj, block.nyj, block.nzj,
        block.Areak, block.nxk, block.nyk, block.nzk,
    )
    _structured_point6_geom_would_cache(block) || return (false, raw_geom)
    return (true, _structured_point6_face_geom(block))
end

@inline function _launch_eigen_dir_pass!(
    stream, th, nb, smooth_kernel, shock_kernel,
    Q, U, ϕ, Area_raw, F_out, gArea, gnx, gny, gnz,
    nxp, nyp, nzp, s, Δs, lp, sR, ΔsR, ch_glm, mode::Int32,
    i0::Int32, j0::Int32, k0::Int32, dx::Int32, dy::Int32, dz::Int32,
    pg_val::Val{PG}, run_shock_pass::Bool,
    check_label::String, block_id, world_rank, tt, profile_and_check::Bool,
) where {PG}
    _dp_t0 = (profile_and_check && isdefined(@__MODULE__, :_diag_prof_enter)) ? _diag_prof_enter() : UInt64(0)
    if stream === nothing
        @gpu_launch threads=th blocks=nb smooth_kernel(
            Q, U, ϕ, F_out, gArea, gnx, gny, gnz,
            nxp, nyp, nzp, s, Δs, lp, sR, ΔsR, ch_glm, mode,
            i0, j0, k0, dx, dy, dz, pg_val,
        )
    else
        @gpu_launch_stream stream threads=th blocks=nb smooth_kernel(
            Q, U, ϕ, F_out, gArea, gnx, gny, gnz,
            nxp, nyp, nzp, s, Δs, lp, sR, ΔsR, ch_glm, mode,
            i0, j0, k0, dx, dy, dz, pg_val,
        )
    end
    _dp_t0 != UInt64(0) && isdefined(@__MODULE__, :_diag_prof_exit!) && _diag_prof_exit!(:recon_smooth, _dp_t0)
    if run_shock_pass
        _dp_t1 = (profile_and_check && isdefined(@__MODULE__, :_diag_prof_enter)) ? _diag_prof_enter() : UInt64(0)
        if stream === nothing
            @gpu_launch threads=th blocks=nb shock_kernel(
                Q, U, ϕ, Area_raw, F_out, gArea, gnx, gny, gnz,
                nxp, nyp, nzp, lp, ch_glm, mode,
                i0, j0, k0, dx, dy, dz, pg_val,
            )
        else
            @gpu_launch_stream stream threads=th blocks=nb shock_kernel(
                Q, U, ϕ, Area_raw, F_out, gArea, gnx, gny, gnz,
                nxp, nyp, nzp, lp, ch_glm, mode,
                i0, j0, k0, dx, dy, dz, pg_val,
            )
        end
        _dp_t1 != UInt64(0) && isdefined(@__MODULE__, :_diag_prof_exit!) && _diag_prof_exit!(:recon_shock, _dp_t1)
    end
    if profile_and_check
        @check_nan(F_out, check_label, block_id, world_rank, tt)
    end
    return nothing
end

function _launch_eigen_point_reconstruct!(
    block::Block, Q, U, ϕ, Fx, Fy, Fz,
    geom, threads_recon_i, threads_recon_j, threads_recon_k,
    ch_glm::FT, mode::Int32, stream, pg_val::Val{PG}, run_shock_pass::Bool,
    profile_and_check::Bool=false, world_rank=0, tt=0,
) where {PG}
    nxp, nyp, nzp = block.Nx, block.Ny, block.Nz
    gAreai, gnxi, gnyi, gnzi, gAreaj, gnxj, gnyj, gnzj, gAreak, gnxk, gnyk, gnzk = geom
    th = Int32(STRUCTURED_FLUX_TANGENTIAL_HALO)
    th_i, nb_e_i, ei0, ej0, ek0, edx_i, edy_i, edz_i = _structured_face_linear_launch(nxp, nyp, nzp, th, threads_recon_i, Val(1))
    _launch_eigen_dir_pass!(
        stream, th_i, nb_e_i, Eigen_reconstruct_smooth_i, Eigen_reconstruct_shock_i,
        Q, U, ϕ, block.Areai, Fx, gAreai, gnxi, gnyi, gnzi,
        nxp, nyp, nzp, block.stencil_i, block.Δstencil_i, block.lin_phi_i, block.stencil_R_i, block.Δstencil_R_i,
        ch_glm, mode, ei0, ej0, ek0, edx_i, edy_i, edz_i, pg_val, run_shock_pass,
        "Fx after Eigen_reconstruct_i", block.id, world_rank, tt, profile_and_check,
    )
    th_j, nb_e_j, ji0, jj0, jk0, edx_j, edy_j, edz_j = _structured_face_linear_launch(nxp, nyp, nzp, th, threads_recon_j, Val(2))
    _launch_eigen_dir_pass!(
        stream, th_j, nb_e_j, Eigen_reconstruct_smooth_j, Eigen_reconstruct_shock_j,
        Q, U, ϕ, block.Areaj, Fy, gAreaj, gnxj, gnyj, gnzj,
        nxp, nyp, nzp, block.stencil_j, block.Δstencil_j, block.lin_phi_j, block.stencil_R_j, block.Δstencil_R_j,
        ch_glm, mode, ji0, jj0, jk0, edx_j, edy_j, edz_j, pg_val, run_shock_pass,
        "Fy after Eigen_reconstruct_j", block.id, world_rank, tt, profile_and_check,
    )
    th_k, nb_e_k, ki0, kj0, kk0, edx_k, edy_k, edz_k = _structured_face_linear_launch(nxp, nyp, nzp, th, threads_recon_k, Val(3))
    _launch_eigen_dir_pass!(
        stream, th_k, nb_e_k, Eigen_reconstruct_smooth_k, Eigen_reconstruct_shock_k,
        Q, U, ϕ, block.Areak, Fz, gAreak, gnxk, gnyk, gnzk,
        nxp, nyp, nzp, block.stencil_k, block.Δstencil_k, block.lin_phi_k, block.stencil_R_k, block.Δstencil_R_k,
        ch_glm, mode, ki0, kj0, kk0, edx_k, edy_k, edz_k, pg_val, run_shock_pass,
        "Fz after Eigen_reconstruct_k", block.id, world_rank, tt, profile_and_check,
    )
    return nothing
end

function average_structured_point_face_fluxes!(
    block::Block, sensor, Fx, Fy, Fz, scratch_x, scratch_y, scratch_z,
    pos_meta=nothing,
    em_capture_x=nothing, em_capture_y=nothing, em_capture_z=nothing,
    em_scratch_x=nothing, em_scratch_y=nothing, em_scratch_z=nothing,
    producer_flux_capture_x=nothing, producer_flux_capture_y=nothing, producer_flux_capture_z=nothing,
    producer_flux_scratch_x=nothing, producer_flux_scratch_y=nothing, producer_flux_scratch_z=nothing,
)
    @static if structured_face_quadrature != STRUCTURED_FACE_POINT6
        return nothing
    end
    nxp,nyp,nzp=Int32(block.Nx),Int32(block.Ny),Int32(block.Nz)
    halo=Int32(STRUCTURED_FLUX_TANGENTIAL_HALO)
    p2a_threads = _structured_coalesced_3d_threads(nxp, nyp, nzp)
    first_i=(cld(nxp+Int32(1),p2a_threads[1]),cld(nyp,p2a_threads[2]),
             cld(nzp+Int32(2)*halo,p2a_threads[3]))
    first_j=(cld(nxp,p2a_threads[1]),cld(nyp+Int32(1),p2a_threads[2]),
             cld(nzp+Int32(2)*halo,p2a_threads[3]))
    first_k=(cld(nxp,p2a_threads[1]),cld(nyp+Int32(2)*halo,p2a_threads[2]),
             cld(nzp+Int32(1),p2a_threads[3]))
    second_i=(cld(nxp+Int32(1),p2a_threads[1]),cld(nyp,p2a_threads[2]),cld(nzp,p2a_threads[3]))
    second_j=(cld(nxp,p2a_threads[1]),cld(nyp+Int32(1),p2a_threads[2]),cld(nzp,p2a_threads[3]))
    second_k=(cld(nxp,p2a_threads[1]),cld(nyp,p2a_threads[2]),cld(nzp+Int32(1),p2a_threads[3]))
    p2a_sensor = sensor
    @static if (!@isdefined(ct_troubled_mask_enabled) || !ct_troubled_mask_enabled) &&
               (!@isdefined(ct_face_p2a_adaptive) || !ct_face_p2a_adaptive)
        p2a_sensor = nothing
    elseif @isdefined(ct_troubled_mask_enabled) && ct_troubled_mask_enabled &&
           @isdefined(ct_troubled_face_p2a_enabled) && !ct_troubled_face_p2a_enabled
        p2a_sensor = nothing
    end
    @gpu_launch threads=p2a_threads blocks=first_i structured_face_p2a_first_kernel!(
        scratch_x,Fx,nxp,nyp,nzp,Val(1),pos_meta,p2a_sensor,FT(hybrid_ϕ1),
        (CT_EM_FLUX_CAPTURE ? em_scratch_x : nothing),
        (CT_EM_FLUX_CAPTURE ? em_capture_x : nothing),
        (CT_PRODUCER_FLUX_CAPTURE ? producer_flux_scratch_x : nothing),
        (CT_PRODUCER_FLUX_CAPTURE ? producer_flux_capture_x : nothing))
    @gpu_launch threads=p2a_threads blocks=second_i structured_face_p2a_second_kernel!(
        Fx,scratch_x,Fx,p2a_sensor,nxp,nyp,nzp,FT(hybrid_ϕ1),Val(1),
        pos_meta,(CT_EM_FLUX_CAPTURE ? em_capture_x : nothing),
        (CT_EM_FLUX_CAPTURE ? em_scratch_x : nothing),
        (CT_EM_FLUX_CAPTURE ? em_capture_x : nothing),
        (CT_PRODUCER_FLUX_CAPTURE ? producer_flux_capture_x : nothing),
        (CT_PRODUCER_FLUX_CAPTURE ? producer_flux_scratch_x : nothing),
        (CT_PRODUCER_FLUX_CAPTURE ? producer_flux_capture_x : nothing))
    @gpu_launch threads=p2a_threads blocks=first_j structured_face_p2a_first_kernel!(
        scratch_y,Fy,nxp,nyp,nzp,Val(2),pos_meta,p2a_sensor,FT(hybrid_ϕ1),
        (CT_EM_FLUX_CAPTURE ? em_scratch_y : nothing),
        (CT_EM_FLUX_CAPTURE ? em_capture_y : nothing),
        (CT_PRODUCER_FLUX_CAPTURE ? producer_flux_scratch_y : nothing),
        (CT_PRODUCER_FLUX_CAPTURE ? producer_flux_capture_y : nothing))
    @gpu_launch threads=p2a_threads blocks=second_j structured_face_p2a_second_kernel!(
        Fy,scratch_y,Fy,p2a_sensor,nxp,nyp,nzp,FT(hybrid_ϕ1),Val(2),
        pos_meta,(CT_EM_FLUX_CAPTURE ? em_capture_y : nothing),
        (CT_EM_FLUX_CAPTURE ? em_scratch_y : nothing),
        (CT_EM_FLUX_CAPTURE ? em_capture_y : nothing),
        (CT_PRODUCER_FLUX_CAPTURE ? producer_flux_capture_y : nothing),
        (CT_PRODUCER_FLUX_CAPTURE ? producer_flux_scratch_y : nothing),
        (CT_PRODUCER_FLUX_CAPTURE ? producer_flux_capture_y : nothing))
    @gpu_launch threads=p2a_threads blocks=first_k structured_face_p2a_first_kernel!(
        scratch_z,Fz,nxp,nyp,nzp,Val(3),pos_meta,p2a_sensor,FT(hybrid_ϕ1),
        (CT_EM_FLUX_CAPTURE ? em_scratch_z : nothing),
        (CT_EM_FLUX_CAPTURE ? em_capture_z : nothing),
        (CT_PRODUCER_FLUX_CAPTURE ? producer_flux_scratch_z : nothing),
        (CT_PRODUCER_FLUX_CAPTURE ? producer_flux_capture_z : nothing))
    @gpu_launch threads=p2a_threads blocks=second_k structured_face_p2a_second_kernel!(
        Fz,scratch_z,Fz,p2a_sensor,nxp,nyp,nzp,FT(hybrid_ϕ1),Val(3),
        pos_meta,(CT_EM_FLUX_CAPTURE ? em_capture_z : nothing),
        (CT_EM_FLUX_CAPTURE ? em_scratch_z : nothing),
        (CT_EM_FLUX_CAPTURE ? em_capture_z : nothing),
        (CT_PRODUCER_FLUX_CAPTURE ? producer_flux_capture_z : nothing),
        (CT_PRODUCER_FLUX_CAPTURE ? producer_flux_scratch_z : nothing),
        (CT_PRODUCER_FLUX_CAPTURE ? producer_flux_capture_z : nothing))
    return nothing
end

function correct_structured_ct_fofc_face_fluxes!(
    block::Block, Fx, Fy, Fz, rho_sum_x, rho_sum_y, rho_sum_z,
    fallback_meta; record_faces::Bool=true,
    em_capture_x=nothing, em_capture_y=nothing, em_capture_z=nothing,
    producer_flux_capture_x=nothing, producer_flux_capture_y=nothing, producer_flux_capture_z=nothing,
    ch_glm::FT=zero(FT),
)
    @static if !(equation_type == :MHD && ct_mode &&
                 ct_first_order_flux_correction)
        return nothing
    end
    block.fofc_flag === nothing && return nothing
    tangent = Int32(STRUCTURED_FLUX_TANGENTIAL_HALO)
    nxp,nyp,nzp = Int32(block.Nx),Int32(block.Ny),Int32(block.Nz)
    th_i = _ct_coalesced_3d_threads(nxp+Int32(1),nyp+Int32(2)*tangent,nzp+Int32(2)*tangent)
    th_j = _ct_coalesced_3d_threads(nxp+Int32(2)*tangent,nyp+Int32(1),nzp+Int32(2)*tangent)
    th_k = _ct_coalesced_3d_threads(nxp+Int32(2)*tangent,nyp+Int32(2)*tangent,nzp+Int32(1))
    blocks_i = (
        cld(nxp+Int32(1),th_i[1]),
        cld(nyp+Int32(2)*tangent,th_i[2]),
        cld(nzp+Int32(2)*tangent,th_i[3]),
    )
    blocks_j = (
        cld(nxp+Int32(2)*tangent,th_j[1]),
        cld(nyp+Int32(1),th_j[2]),
        cld(nzp+Int32(2)*tangent,th_j[3]),
    )
    blocks_k = (
        cld(nxp+Int32(2)*tangent,th_k[1]),
        cld(nyp+Int32(2)*tangent,th_k[2]),
        cld(nzp+Int32(1),th_k[3]),
    )
    @gpu_launch threads=th_i blocks=blocks_i ct_fofc_replace_face_flux_kernel!(
        Fx,rho_sum_x,block.fofc_flag,block.U,
        block.Bx_face,block.By_face,block.Bz_face,
        block.B0x_face,block.B0y_face,block.B0z_face,
        block.Areai,block.nxi,block.nyi,block.nzi,
        block.Areaj,block.nxj,block.nyj,block.nzj,
        block.Areak,block.nxk,block.nyk,block.nzk,
        nxp,nyp,nzp,ch_glm,fallback_meta,record_faces,
        em_capture_x,Val(1),producer_flux_capture_x,block.Q,
    )
    @gpu_launch threads=th_j blocks=blocks_j ct_fofc_replace_face_flux_kernel!(
        Fy,rho_sum_y,block.fofc_flag,block.U,
        block.Bx_face,block.By_face,block.Bz_face,
        block.B0x_face,block.B0y_face,block.B0z_face,
        block.Areai,block.nxi,block.nyi,block.nzi,
        block.Areaj,block.nxj,block.nyj,block.nzj,
        block.Areak,block.nxk,block.nyk,block.nzk,
        nxp,nyp,nzp,ch_glm,fallback_meta,record_faces,
        em_capture_y,Val(2),producer_flux_capture_y,block.Q,
    )
    @gpu_launch threads=th_k blocks=blocks_k ct_fofc_replace_face_flux_kernel!(
        Fz,rho_sum_z,block.fofc_flag,block.U,
        block.Bx_face,block.By_face,block.Bz_face,
        block.B0x_face,block.B0y_face,block.B0z_face,
        block.Areai,block.nxi,block.nyi,block.nzi,
        block.Areaj,block.nxj,block.nyj,block.nzj,
        block.Areak,block.nxk,block.nyk,block.nzk,
        nxp,nyp,nzp,ch_glm,fallback_meta,record_faces,
        em_capture_z,Val(3),producer_flux_capture_z,block.Q,
    )
    return nothing
end

function scale_structured_ct_fofc_transport!(
    block::Block,Fx,Fy,Fz,Fv_x,Fv_y,Fv_z,
    em_capture_x=nothing, em_capture_y=nothing, em_capture_z=nothing,
    producer_flux_capture_x=nothing, producer_flux_capture_y=nothing, producer_flux_capture_z=nothing,
)
    @static if !(equation_type == :MHD && ct_mode &&
                 ct_first_order_flux_correction)
        return nothing
    end
    block.fofc_flag === nothing && return nothing
    tangent = Int32(STRUCTURED_FLUX_TANGENTIAL_HALO)
    nxp,nyp,nzp = Int32(block.Nx),Int32(block.Ny),Int32(block.Nz)
    th_i = _ct_coalesced_3d_threads(nxp+Int32(1),nyp+Int32(2)*tangent,nzp+Int32(2)*tangent)
    th_j = _ct_coalesced_3d_threads(nxp+Int32(2)*tangent,nyp+Int32(1),nzp+Int32(2)*tangent)
    th_k = _ct_coalesced_3d_threads(nxp+Int32(2)*tangent,nyp+Int32(2)*tangent,nzp+Int32(1))
    blocks_i = (
        cld(nxp+Int32(1),th_i[1]),
        cld(nyp+Int32(2)*tangent,th_i[2]),
        cld(nzp+Int32(2)*tangent,th_i[3]),
    )
    blocks_j = (
        cld(nxp+Int32(2)*tangent,th_j[1]),
        cld(nyp+Int32(1),th_j[2]),
        cld(nzp+Int32(2)*tangent,th_j[3]),
    )
    blocks_k = (
        cld(nxp+Int32(2)*tangent,th_k[1]),
        cld(nyp+Int32(2)*tangent,th_k[2]),
        cld(nzp+Int32(1),th_k[3]),
    )
    @gpu_launch threads=th_i blocks=blocks_i ct_fofc_scale_face_flux_kernel!(
        Fx,Fv_x,em_capture_x,block.fofc_flag,nxp,nyp,nzp,Val(1),producer_flux_capture_x,
    )
    @gpu_launch threads=th_j blocks=blocks_j ct_fofc_scale_face_flux_kernel!(
        Fy,Fv_y,em_capture_y,block.fofc_flag,nxp,nyp,nzp,Val(2),producer_flux_capture_y,
    )
    @gpu_launch threads=th_k blocks=blocks_k ct_fofc_scale_face_flux_kernel!(
        Fz,Fv_z,em_capture_z,block.fofc_flag,nxp,nyp,nzp,Val(3),producer_flux_capture_z,
    )
    return nothing
end

function mark_structured_ct_fofc_candidate!(
    block::Block, Fx, Fy, Fz, Fv_x, Fv_y, Fv_z,
    dt, rk_a, fallback_meta, fallback_values,
    em_capture_x=nothing, em_capture_y=nothing, em_capture_z=nothing,
    producer_flux_capture_x=nothing, producer_flux_capture_y=nothing, producer_flux_capture_z=nothing,
)
    @static if !(equation_type == :MHD && ct_mode &&
                 ct_first_order_flux_correction)
        return nothing
    end
    block.fofc_flag === nothing && return nothing
    em_x = ct_capture_total(em_capture_x)
    em_y = ct_capture_total(em_capture_y)
    em_z = ct_capture_total(em_capture_z)
    emc_x = producer_flux_capture_x isa Tuple && length(producer_flux_capture_x) >= 4 ?
        producer_flux_capture_x[3] : nothing
    emd_x = producer_flux_capture_x isa Tuple && length(producer_flux_capture_x) >= 4 ?
        producer_flux_capture_x[4] : nothing
    emc_y = producer_flux_capture_y isa Tuple && length(producer_flux_capture_y) >= 4 ?
        producer_flux_capture_y[3] : nothing
    emd_y = producer_flux_capture_y isa Tuple && length(producer_flux_capture_y) >= 4 ?
        producer_flux_capture_y[4] : nothing
    emc_z = producer_flux_capture_z isa Tuple && length(producer_flux_capture_z) >= 4 ?
        producer_flux_capture_z[3] : nothing
    emd_z = producer_flux_capture_z isa Tuple && length(producer_flux_capture_z) >= 4 ?
        producer_flux_capture_z[4] : nothing
    th = _ct_coalesced_3d_threads(block.Nx,block.Ny,block.Nz)
    nb = (
        cld(block.Nx,th[1]),
        cld(block.Ny,th[2]),
        cld(block.Nz,th[3]),
    )
    @gpu_launch threads=th blocks=nb ct_mark_fofc_candidate_kernel!(
        block.fofc_flag,fallback_meta,fallback_values,
        block.U,block.Un,block.Q,Fx,Fy,Fz,Fv_x,Fv_y,Fv_z,block.Vol,
        block.Bx_face,block.By_face,block.Bz_face,
        block.Bx_face_n,block.By_face_n,block.Bz_face_n,
        block.B0x_face,block.B0y_face,block.B0z_face,
        block.Ex_edge,block.Ey_edge,block.Ez_edge,
        block.Areai,block.nxi,block.nyi,block.nzi,
        block.Areaj,block.nxj,block.nyj,block.nzj,
        block.Areak,block.nxk,block.nyk,block.nzk,
        FT(dt),FT(rk_a),FT(γ),FT(density_floor),FT(pressure_floor),
        Int32(block.Nx),Int32(block.Ny),Int32(block.Nz),
        block.E_pert,block.E_pert_n,block.B0_cell,
        em_x,em_y,em_z,emc_x,emd_x,emc_y,emd_y,emc_z,emd_z,
        block.rho_e_aux,block.rho_e_aux_n,
    )
    return nothing
end

function commit_structured_ct_fofc_candidate!(
    block::Block, fallback_meta; force_commit::Bool=false,
)
    @static if !(equation_type == :MHD && ct_mode &&
                 ct_first_order_flux_correction)
        return nothing
    end
    block.fofc_flag === nothing && return nothing
    th = _ct_coalesced_3d_threads(block.Nx,block.Ny,block.Nz)
    nb = (
        cld(block.Nx,th[1]),
        cld(block.Ny,th[2]),
        cld(block.Nz,th[3]),
    )
    @gpu_launch threads=th blocks=nb ct_commit_fofc_candidate_kernel!(
        block.fofc_flag,fallback_meta,Int32(block.Nx),Int32(block.Ny),Int32(block.Nz),
        force_commit,
    )
    return nothing
end

function _structured_block_isothermal_wall_tw(
    bid, b, face_bc, bc_params, Block_Nprocs,
)::NTuple{6, FT}
    if face_bc === nothing || Block_Nprocs === nothing ||
       !@isdefined(BC_ISOTHERMAL_WALL) || !@isdefined(BC_MHD_INSULATING_WALL) || !@isdefined(BC_DIFFROT_WALL)
        return ntuple(_ -> zero(FT), Val(6))
    end
    nprocs = Block_Nprocs[bid + 1]
    coords = (b.rx, b.ry, b.rz)
    default_tw = @isdefined(Tw) ? FT(Tw) : zero(FT)
    return ntuple(Val(6)) do face_id
        axis = fld(face_id + 1, 2)
        owns_face = isodd(face_id) ?
            (coords[axis] == 0) :
            (coords[axis] == nprocs[axis] - 1)
        owns_face || return zero(FT)
        bc_type = Int32(get(face_bc, (bid, face_id), Int32(0)))
        if bc_type == Int32(BC_ISOTHERMAL_WALL) ||
           bc_type == Int32(BC_MHD_INSULATING_WALL) ||
           bc_type == Int32(BC_DIFFROT_WALL)
            @static if @isdefined(isothermal_mhd) && isothermal_mhd
                return FT(isothermal_temperature)
            end
            tw_param = (bc_params !== nothing && haskey(bc_params, (bid, face_id))) ?
                FT(bc_params[(bid, face_id)][1]) : zero(FT)
            return tw_param > zero(FT) ? tw_param : default_tw
        end
        return zero(FT)
    end
end

@inline function _structured_viscous_subbox_launch(
    i_lo::Int32, i_hi::Int32,
    j_lo::Int32, j_hi::Int32,
    k_lo::Int32, k_hi::Int32,
    threads_cfg,
)
    dx = i_hi - i_lo + Int32(1)
    dy = j_hi - j_lo + Int32(1)
    dz = k_hi - k_lo + Int32(1)
    total = Int(dx) * Int(dy) * Int(dz)
    tpb = @static if @isdefined(USE_CPU) && USE_CPU
        Int32(min(64, max(total, 1)))
    else
        Int32(max(prod(threads_cfg), 1))
    end
    th = (tpb, Int32(1), Int32(1))
    nb = (Int32(cld(max(total, 1), Int(tpb))), Int32(1), Int32(1))
    return th, nb, i_lo - Int32(1), j_lo - Int32(1), k_lo - Int32(1), dx, dy, dz
end

@inline function _viscous_ortho_val(ot1::Bool, ot2::Bool)
    if ot1 && ot2
        return Val(true)
    elseif ot1
        return Val((true, false))
    elseif ot2
        return Val((false, true))
    else
        return Val(false)
    end
end

@inline function _viscous_cap_strip_threads(threads_cfg)
    tpb = prod(threads_cfg)
    return tpb > 256 ? (256, 1, 1) : threads_cfg
end

function _launch_viscous_axis_split!(
    kernel, Q, Fv, block::Block, nxp, nyp, nzp,
    wall_Tw::NTuple{6, FT}, gg_buf, threads_cfg,
    is_ortho_val::Val{ORTHO}, unif_val::Val{UNIF_N}, ::Val{DIR},
    i_in_fast::Bool=false,
) where {ORTHO, UNIF_N, DIR}
    nx32, ny32, nz32 = Int32(nxp), Int32(nyp), Int32(nzp)
    ng = Int32(NG)
    is_inter = block.is_interblock
    i_lo = DIR == 1 ? ng : ng + Int32(1)
    i_hi = nx32 + ng
    j_lo = DIR == 2 ? ng : ng + Int32(1)
    j_hi = ny32 + ng
    k_lo = DIR == 3 ? ng : ng + Int32(1)
    k_hi = nz32 + ng

    if DIR == 1
        t1_lo, t1_hi = j_lo, j_hi
        t2_lo, t2_hi = k_lo, k_hi
        in_t1_lo = is_inter[3] ? ng + Int32(3) : t1_lo
        in_t1_hi = is_inter[4] ? ny32 + ng - Int32(2) : t1_hi
        in_t2_lo = is_inter[5] ? ng + Int32(3) : t2_lo
        in_t2_hi = is_inter[6] ? nz32 + ng - Int32(2) : t2_hi
        strips = (
            (is_inter[3], (i_lo, i_hi, t1_lo, min(ng + Int32(2), t1_hi), t2_lo, t2_hi)),
            (is_inter[4], (i_lo, i_hi, max(ny32 + ng - Int32(1), t1_lo), t1_hi, t2_lo, t2_hi)),
            (is_inter[5], (i_lo, i_hi, in_t1_lo, in_t1_hi, t2_lo, min(ng + Int32(2), t2_hi))),
            (is_inter[6], (i_lo, i_hi, in_t1_lo, in_t1_hi, max(nz32 + ng - Int32(1), t2_lo), t2_hi)),
        )
        in_box = (i_lo, i_hi, in_t1_lo, in_t1_hi, in_t2_lo, in_t2_hi)
    elseif DIR == 2
        t1_lo, t1_hi = i_lo, i_hi
        t2_lo, t2_hi = k_lo, k_hi
        in_t1_lo = is_inter[1] ? ng + Int32(3) : t1_lo
        in_t1_hi = is_inter[2] ? nx32 + ng - Int32(2) : t1_hi
        in_t2_lo = is_inter[5] ? ng + Int32(3) : t2_lo
        in_t2_hi = is_inter[6] ? nz32 + ng - Int32(2) : t2_hi
        strips = (
            (is_inter[1], (t1_lo, min(ng + Int32(2), t1_hi), j_lo, j_hi, t2_lo, t2_hi)),
            (is_inter[2], (max(nx32 + ng - Int32(1), t1_lo), t1_hi, j_lo, j_hi, t2_lo, t2_hi)),
            (is_inter[5], (in_t1_lo, in_t1_hi, j_lo, j_hi, t2_lo, min(ng + Int32(2), t2_hi))),
            (is_inter[6], (in_t1_lo, in_t1_hi, j_lo, j_hi, max(nz32 + ng - Int32(1), t2_lo), t2_hi)),
        )
        in_box = (in_t1_lo, in_t1_hi, j_lo, j_hi, in_t2_lo, in_t2_hi)
    else
        t1_lo, t1_hi = i_lo, i_hi
        t2_lo, t2_hi = j_lo, j_hi
        in_t1_lo = is_inter[1] ? ng + Int32(3) : t1_lo
        in_t1_hi = is_inter[2] ? nx32 + ng - Int32(2) : t1_hi
        in_t2_lo = is_inter[3] ? ng + Int32(3) : t2_lo
        in_t2_hi = is_inter[4] ? ny32 + ng - Int32(2) : t2_hi
        strips = (
            (is_inter[1], (t1_lo, min(ng + Int32(2), t1_hi), t2_lo, t2_hi, k_lo, k_hi)),
            (is_inter[2], (max(nx32 + ng - Int32(1), t1_lo), t1_hi, t2_lo, t2_hi, k_lo, k_hi)),
            (is_inter[3], (in_t1_lo, in_t1_hi, t2_lo, min(ng + Int32(2), t2_hi), k_lo, k_hi)),
            (is_inter[4], (in_t1_lo, in_t1_hi, max(ny32 + ng - Int32(1), t2_lo), t2_hi, k_lo, k_hi)),
        )
        in_box = (in_t1_lo, in_t1_hi, in_t2_lo, in_t2_hi, k_lo, k_hi)
    end

    Areai, nxi, nyi, nzi = block.Areai, block.nxi, block.nyi, block.nzi
    Areaj, nxj, nyj, nzj = block.Areaj, block.nxj, block.nyj, block.nzj
    Areak, nxk, nyk, nzk = block.Areak, block.nxk, block.nyk, block.nzk
    strip_cfg = _viscous_cap_strip_threads(threads_cfg)
    if in_t1_lo <= in_t1_hi && in_t2_lo <= in_t2_hi
        if DIR == 1 && i_in_fast && (ng + Int32(3) <= nx32 + ng - Int32(3))
            # Interior i-faces [ng+3 .. nx+ng-3] are exact uniform+orthogonal even
            # when INLET/OUTLET boundary ghost slices (i = ng / nx+ng+1) are not.
            th_in, nb_in, ii0, ij0, ik0, idx_in, idy_in, idz_in = _structured_viscous_subbox_launch(
                ng + Int32(3), nx32 + ng - Int32(3), in_box[3], in_box[4], in_box[5], in_box[6], threads_cfg,
            )
            @gpu_launch threads=th_in blocks=nb_in kernel(
                Q, Fv, Areai, Areaj, Areak, nxi, nyi, nzi, nxj, nyj, nzj, nxk, nyk, nzk,
                block.Vol, nxp, nyp, nzp, is_inter, false, block.B0_cell, wall_Tw,
                ii0, ij0, ik0, gg_buf, idx_in, idy_in, idz_in, Val(true), Val(true), Val(true),
            )
            for (bi_lo, bi_hi) in ((in_box[1], ng + Int32(2)), (nx32 + ng - Int32(2), in_box[2]))
                bi_lo <= bi_hi || continue
                b_th, b_nb, bi0, bj0, bk0, bdx, bdy, bdz = _structured_viscous_subbox_launch(
                    bi_lo, bi_hi, in_box[3], in_box[4], in_box[5], in_box[6], strip_cfg,
                )
                @gpu_launch threads=b_th blocks=b_nb kernel(
                    Q, Fv, Areai, Areaj, Areak, nxi, nyi, nzi, nxj, nyj, nzj, nxk, nyk, nzk,
                    block.Vol, nxp, nyp, nzp, is_inter, false, block.B0_cell, wall_Tw,
                    bi0, bj0, bk0, gg_buf, bdx, bdy, bdz, Val(true), is_ortho_val, unif_val,
                )
            end
        else
            th, nb, i0, j0, k0, dx, dy, dz = _structured_viscous_subbox_launch(
                in_box[1], in_box[2], in_box[3], in_box[4], in_box[5], in_box[6], threads_cfg,
            )
            used_cache = isdefined(@__MODULE__, :_viscous_launch_cached_interior!) &&
                _viscous_launch_cached_interior!(
                    Q, Fv, block, nxp, nyp, nzp, wall_Tw, gg_buf,
                    th, nb, i0, j0, k0, dx, dy, dz, is_ortho_val, unif_val, Val(DIR),
                )
            if !used_cache
                if prod(th) > Int32(256) && !(is_ortho_val === Val(true) && unif_val === Val(true))
                    th, nb, i0, j0, k0, dx, dy, dz = _structured_viscous_subbox_launch(
                        in_box[1], in_box[2], in_box[3], in_box[4], in_box[5], in_box[6], strip_cfg,
                    )
                end
                @gpu_launch threads=th blocks=nb kernel(
                    Q, Fv, Areai, Areaj, Areak, nxi, nyi, nzi, nxj, nyj, nzj, nxk, nyk, nzk,
                    block.Vol, nxp, nyp, nzp, is_inter, false, block.B0_cell, wall_Tw,
                    i0, j0, k0, gg_buf, dx, dy, dz, Val(true), is_ortho_val, unif_val,
                )
            end
        end
        for (active, box) in strips
            active || continue
            (box[1] <= box[2] && box[3] <= box[4] && box[5] <= box[6]) || continue
            sh_th, sh_nb, si0, sj0, sk0, sdx, sdy, sdz = _structured_viscous_subbox_launch(
                box[1], box[2], box[3], box[4], box[5], box[6], strip_cfg,
            )
            @gpu_launch threads=sh_th blocks=sh_nb kernel(
                Q, Fv, Areai, Areaj, Areak, nxi, nyi, nzi, nxj, nyj, nzj, nxk, nyk, nzk,
                block.Vol, nxp, nyp, nzp, is_inter, false, block.B0_cell, wall_Tw,
                si0, sj0, sk0, gg_buf, sdx, sdy, sdz, Val(false), is_ortho_val, unif_val,
            )
        end
    else
        th, nb, i0, j0, k0, dx, dy, dz = _structured_viscous_subbox_launch(
            i_lo, i_hi, j_lo, j_hi, k_lo, k_hi, strip_cfg,
        )
        @gpu_launch threads=th blocks=nb kernel(
            Q, Fv, Areai, Areaj, Areak, nxi, nyi, nzi, nxj, nyj, nzj, nxk, nyk, nzk,
            block.Vol, nxp, nyp, nzp, is_inter, false, block.B0_cell, wall_Tw,
            i0, j0, k0, gg_buf, dx, dy, dz, Val(false), is_ortho_val, unif_val,
        )
    end
    return nothing
end

function _launch_viscous_axis_dispatch!(
    kernel, Q, Fv, block::Block, nxp, nyp, nzp, vh::Int32,
    wall_Tw::NTuple{6, FT}, gg_buf, threads_cfg,
    full_gg_mode::Bool, all_full_gg::Bool,
    ortho_val::Val{ORTHO}, unif_val::Val{UNIF_N}, ::Val{DIR},
    i_in_fast::Bool=false,
) where {ORTHO, UNIF_N, DIR}
    if full_gg_mode && (!all_full_gg || (DIR == 1 && i_in_fast))
        _launch_viscous_axis_split!(
            kernel, Q, Fv, block, nxp, nyp, nzp,
            wall_Tw, gg_buf, threads_cfg, ortho_val, unif_val, Val(DIR), i_in_fast,
        )
    else
        eff_cfg = all_full_gg ? threads_cfg : _viscous_cap_strip_threads(threads_cfg)
        th, nb, i0, j0, k0, vdx, vdy, vdz = _structured_face_linear_launch(nxp, nyp, nzp, vh, eff_cfg, Val(DIR))
        used_cache = all_full_gg && isdefined(@__MODULE__, :_viscous_launch_cached_interior!) &&
            _viscous_launch_cached_interior!(
                Q, Fv, block, nxp, nyp, nzp, wall_Tw, gg_buf,
                th, nb, i0, j0, k0, vdx, vdy, vdz, ortho_val, unif_val, Val(DIR),
            )
        if !used_cache
            if prod(th) > Int32(256) && !(ortho_val === Val(true) && unif_val === Val(true))
                th, nb, i0, j0, k0, vdx, vdy, vdz = _structured_face_linear_launch(
                    nxp, nyp, nzp, vh, _viscous_cap_strip_threads(eff_cfg), Val(DIR),
                )
            end
            gg_val = all_full_gg ? Val(true) : Val(false)
            @gpu_launch threads=th blocks=nb kernel(
                Q, Fv, block.Areai, block.Areaj, block.Areak,
                block.nxi, block.nyi, block.nzi,
                block.nxj, block.nyj, block.nzj,
                block.nxk, block.nyk, block.nzk,
                block.Vol, nxp, nyp, nzp, block.is_interblock, false, block.B0_cell, wall_Tw,
                i0, j0, k0, gg_buf, vdx, vdy, vdz, gg_val, ortho_val, unif_val,
            )
        end
    end
    return nothing
end

function compute_structured_diffusive_face_fluxes!(
    block::Block, Fv_x, Fv_y, Fv_z, world_rank, tt,
    threads_visc_i, threads_visc_j, threads_visc_k;
    wall_Tw::NTuple{6, FT}=ntuple(_ -> zero(FT), Val(6)),
)
    @static if !@isdefined(ENABLE_VISCOUS_MODULE) || ENABLE_VISCOUS_MODULE || !@isdefined(ENABLE_RESISTIVE_MODULE) || ENABLE_RESISTIVE_MODULE
        @static if !(viscous || (equation_type == :MHD && resistive))
            return nothing
        end
    else
        return nothing
    end
    Q=block.Q
    Areai,nxi,nyi,nzi=block.Areai,block.nxi,block.nyi,block.nzi
    Areaj,nxj,nyj,nzj=block.Areaj,block.nxj,block.nyj,block.nzj
    Areak,nxk,nyk,nzk=block.Areak,block.nxk,block.nyk,block.nzk
    nxp,nyp,nzp=block.Nx,block.Ny,block.Nz
    vh = @static if ct_mode; Int32(1); else; Int32(0); end
    gg_buf = @static if @isdefined(gg_blend) && gg_blend > zero(FT) && viscous
        nx_g = Int(nxp) + 2; ny_g = Int(nyp) + 2; nz_g = Int(nzp) + 2
        buf = _viscous_gg_workspace_buffer(Q, nx_g, ny_g, nz_g)
        if buf !== nothing
            gg_tpb = (@isdefined(USE_ROCM) && USE_ROCM) ? Int32(256) : Int32(128)
            gg_threads = (gg_tpb, Int32(1), Int32(1))
            gg_blocks = (Int32(cld(nx_g * ny_g * nz_g, gg_tpb)), Int32(1), Int32(1))
            _dp_gg0 = isdefined(@__MODULE__, :_diag_prof_enter) ? _diag_prof_enter() : UInt64(0)
            @gpu_launch threads=gg_threads blocks=gg_blocks viscous_gg_cell_grad_kernel!(
                buf, Q, Areai, Areaj, Areak, nxi, nyi, nzi, nxj, nyj, nzj, nxk, nyk, nzk,
                block.Vol, Int32(nxp), Int32(nyp), Int32(nzp),
            )
            _dp_gg0 != UInt64(0) && isdefined(@__MODULE__, :_diag_prof_exit!) && _diag_prof_exit!(:visc_gg, _dp_gg0)
        end
        buf
    else
        nothing
    end
    full_gg_mode = @static if !ct_mode && @isdefined(gg_blend) && gg_blend == one(FT) &&
                                !(equation_type == :MHD && resistive) && viscous
        true
    else
        false
    end
    all_full_gg = full_gg_mode && !any(block.is_interblock)
    geom_flags = @static if !ct_mode && !(equation_type == :MHD && resistive) && viscous
        _block_viscous_geom_flags(block)
    else
        (ortho_ij=false, ortho_ik=false, ortho_jk=false, unif_i=false, unif_j=false, unif_k=false,
         i_ortho_j=false, i_ortho_k=false, i_in_ortho_j=false, i_in_ortho_k=false, unif_i_in=false,
         j_ortho_i=false, j_ortho_k=false, k_ortho_i=false, k_ortho_j=false)
    end
    ortho_i = _viscous_ortho_val(geom_flags.i_ortho_j, geom_flags.i_ortho_k)
    ortho_j = _viscous_ortho_val(geom_flags.j_ortho_i, geom_flags.j_ortho_k)
    ortho_k = _viscous_ortho_val(geom_flags.k_ortho_i, geom_flags.k_ortho_j)
    unif_i_b = geom_flags.unif_i && wall_Tw[1] == zero(FT) && wall_Tw[2] == zero(FT)
    unif_i = unif_i_b ? Val(true) : Val(false)
    unif_j = (geom_flags.unif_j && wall_Tw[3] == zero(FT) && wall_Tw[4] == zero(FT)) ? Val(true) : Val(false)
    unif_k = (geom_flags.unif_k && wall_Tw[5] == zero(FT) && wall_Tw[6] == zero(FT)) ? Val(true) : Val(false)
    i_in_fast = !(geom_flags.i_ortho_j && geom_flags.i_ortho_k && unif_i_b) &&
                geom_flags.i_in_ortho_j && geom_flags.i_in_ortho_k && geom_flags.unif_i_in &&
                wall_Tw[1] == zero(FT) && wall_Tw[2] == zero(FT) && Int(nxp) >= 7
    _dp_visc0 = isdefined(@__MODULE__, :_diag_prof_enter) ? _diag_prof_enter() : UInt64(0)
    try
        _launch_viscous_axis_dispatch!(
            viscous_flux_i, Q, Fv_x, block, nxp, nyp, nzp, vh,
            wall_Tw, gg_buf, threads_visc_i, full_gg_mode, all_full_gg, ortho_i, unif_i, Val(1), i_in_fast,
        )
        @check_nan(Fv_x,"Fv_x after viscous_flux_i",block.id,world_rank,tt)
        _launch_viscous_axis_dispatch!(
            viscous_flux_j, Q, Fv_y, block, nxp, nyp, nzp, vh,
            wall_Tw, gg_buf, threads_visc_j, full_gg_mode, all_full_gg, ortho_j, unif_j, Val(2),
        )
        @check_nan(Fv_y,"Fv_y after viscous_flux_j",block.id,world_rank,tt)
        _launch_viscous_axis_dispatch!(
            viscous_flux_k, Q, Fv_z, block, nxp, nyp, nzp, vh,
            wall_Tw, gg_buf, threads_visc_k, full_gg_mode, all_full_gg, ortho_k, unif_k, Val(3),
        )
        @check_nan(Fv_z,"Fv_z after viscous_flux_k",block.id,world_rank,tt)
    finally
        _dp_visc0 != UInt64(0) && isdefined(@__MODULE__, :_diag_prof_exit!) && _diag_prof_exit!(:visc, _dp_visc0)
    end
    return nothing
end

@inline _similar_capture_scratch(::Nothing) = nothing
@inline _similar_capture_scratch(array::AbstractArray) = similar(array)
@inline _similar_capture_scratch(values::Tuple) = map(_similar_capture_scratch, values)

function _structured_fused_p2a_disabled()::Bool
    env = isdefined(@__MODULE__, :ENV) ? getfield(@__MODULE__, :ENV) : Base.ENV
    raw = lowercase(strip(String(get(env, "OPENCFD_DISABLE_FUSED_P2A", "false"))))
    return raw in ("1", "true", "yes", "on")
end

@inline function _structured_p2a_can_fuse(Fx, Fy, Fz, Fvx, Fvy, Fvz, em_x=nothing, prod_x=nothing)
    _structured_fused_p2a_disabled() && return false
    @static if !((@isdefined(USE_CUDA) && USE_CUDA) || (@isdefined(USE_ROCM) && USE_ROCM)) ||
               structured_face_quadrature != STRUCTURED_FACE_POINT6 ||
               (@isdefined(ct_mode) && ct_mode) ||
               (@isdefined(CT_EM_FLUX_CAPTURE) && CT_EM_FLUX_CAPTURE) ||
               (@isdefined(CT_PRODUCER_FLUX_CAPTURE) && CT_PRODUCER_FLUX_CAPTURE) ||
               (@isdefined(ct_troubled_mask_enabled) && ct_troubled_mask_enabled) ||
               (@isdefined(ct_face_p2a_adaptive) && ct_face_p2a_adaptive)
        return false
    end
    em_inactive = em_x === nothing || (isdefined(@__MODULE__, :CTDisabledCapture) && em_x isa CTDisabledCapture)
    prod_inactive = prod_x === nothing || (prod_x isa Tuple && !isempty(prod_x) && size(prod_x[1]) == (1, 1, 1, Ncons))
    return em_inactive && prod_inactive &&
           Fvx !== nothing && Fvy !== nothing && Fvz !== nothing &&
           size(Fvx) == size(Fx) && size(Fvy) == size(Fy) && size(Fvz) == size(Fz)
end

function average_structured_point_face_fluxes_fused!(
    block::Block, Fx, Fy, Fz, point_x, point_y, point_z;
    in_place::Bool=false,
)
    @static if (@isdefined(USE_CUDA) && USE_CUDA) || (@isdefined(USE_ROCM) && USE_ROCM)
        nxp, nyp, nzp = Int32(block.Nx), Int32(block.Ny), Int32(block.Nz)
        th1 = (Int32(16), Int32(4), Int32(4))
        nb1 = (Int32(cld(nxp + Int32(1), Int32(16))), Int32(cld(nyp, Int32(4))), Int32(cld(nzp, Int32(4))))
        th2 = (Int32(16), Int32(1), Int32(16))
        nb2 = (Int32(cld(nxp, Int32(16))), nyp + Int32(1), Int32(cld(nzp, Int32(16))))
        th3 = (Int32(16), Int32(16), Int32(1))
        nb3 = (Int32(cld(nxp, Int32(16))), Int32(cld(nyp, Int32(16))), nzp + Int32(1))
        if in_place
            # Point fluxes reside in (Fx, Fy, Fz) so any `:rk_flux` wrapper sees
            # and modifies the canonical face-flux buffers before P2A runs.
            @gpu_launch threads=th1 blocks=nb1 structured_face_p2a_fused_kernel!(
                point_x, Fx, nxp, nyp, nzp, Val(1),
            )
            c_th1 = _structured_coalesced_3d_threads(nxp + Int32(1), nyp, nzp)
            c_nb1 = (Int32(cld(nxp + Int32(1), c_th1[1])), Int32(cld(nyp, c_th1[2])), Int32(cld(nzp, c_th1[3])))
            @gpu_launch threads=c_th1 blocks=c_nb1 _structured_copy_face_avg_kernel!(
                Fx, point_x, nxp, nyp, nzp, Val(1),
            )
            @gpu_launch threads=th2 blocks=nb2 structured_face_p2a_fused_kernel!(
                point_y, Fy, nxp, nyp, nzp, Val(2),
            )
            c_th2 = _structured_coalesced_3d_threads(nxp, nyp + Int32(1), nzp)
            c_nb2 = (Int32(cld(nxp, c_th2[1])), Int32(cld(nyp + Int32(1), c_th2[2])), Int32(cld(nzp, c_th2[3])))
            @gpu_launch threads=c_th2 blocks=c_nb2 _structured_copy_face_avg_kernel!(
                Fy, point_y, nxp, nyp, nzp, Val(2),
            )
            @gpu_launch threads=th3 blocks=nb3 structured_face_p2a_fused_kernel!(
                point_z, Fz, nxp, nyp, nzp, Val(3),
            )
            c_th3 = _structured_coalesced_3d_threads(nxp, nyp, nzp + Int32(1))
            c_nb3 = (Int32(cld(nxp, c_th3[1])), Int32(cld(nyp, c_th3[2])), Int32(cld(nzp + Int32(1), c_th3[3])))
            @gpu_launch threads=c_th3 blocks=c_nb3 _structured_copy_face_avg_kernel!(
                Fz, point_z, nxp, nyp, nzp, Val(3),
            )
        else
            @gpu_launch threads=th1 blocks=nb1 structured_face_p2a_fused_kernel!(
                Fx, point_x, nxp, nyp, nzp, Val(1),
            )
            @gpu_launch threads=th2 blocks=nb2 structured_face_p2a_fused_kernel!(
                Fy, point_y, nxp, nyp, nzp, Val(2),
            )
            @gpu_launch threads=th3 blocks=nb3 structured_face_p2a_fused_kernel!(
                Fz, point_z, nxp, nyp, nzp, Val(3),
            )
        end
    end
    return nothing
end

function compute_structured_face_fluxes!(block::Block, dt, sensor, Fx, Fy, Fz,
                      rho_sum_x, rho_sum_y, rho_sum_z,
                      Fv_x, Fv_y, Fv_z, world_rank, tt,
                      threads_recon_i, threads_recon_j, threads_recon_k,
                      threads_visc_i, threads_visc_j, threads_visc_k,
                      rk_stage::Int32, pos_meta, pos_values,
                      em_capture_x=nothing, em_capture_y=nothing,
                      em_capture_z=nothing,
                      producer_flux_capture_x=nothing, producer_flux_capture_y=nothing,
                      producer_flux_capture_z=nothing,
                      interface_trace_capture=nothing,
                      interface_trace_target_i=0, interface_trace_target_j=0, interface_trace_target_k=0;
                      wall_Tw::NTuple{6, FT}=ntuple(_ -> zero(FT), Val(6)),
                      local_periodic::NTuple{3,Bool}=(false,false,false),
                      em_scratch_x=nothing, em_scratch_y=nothing, em_scratch_z=nothing,
                      producer_flux_scratch_x=nothing, producer_flux_scratch_y=nothing,
                      producer_flux_scratch_z=nothing,
                      ch_glm::FT=zero(FT),
                      cache_i=nothing, cache_j=nothing, cache_k=nothing,
                      weno7_fail_meta=nothing, weno7_fail_value=nothing,
                      run_shock_pass::Bool=true)
    fused_p2a = _structured_p2a_can_fuse(
        Fx, Fy, Fz, Fv_x, Fv_y, Fv_z, em_capture_x, producer_flux_capture_x,
    )
    pt_Fx = fused_p2a ? Fv_x : Fx
    pt_Fy = fused_p2a ? Fv_y : Fy
    pt_Fz = fused_p2a ? Fv_z : Fz
    pt_Fvx = fused_p2a ? Fx : Fv_x
    pt_Fvy = fused_p2a ? Fy : Fv_y
    pt_Fvz = fused_p2a ? Fz : Fv_z
    compute_structured_point_face_fluxes!(
        block,dt,sensor,pt_Fx,pt_Fy,pt_Fz,rho_sum_x,rho_sum_y,rho_sum_z,
        pt_Fvx,pt_Fvy,pt_Fvz,world_rank,tt,
        threads_recon_i,threads_recon_j,threads_recon_k,
        threads_visc_i,threads_visc_j,threads_visc_k,
        rk_stage,pos_meta,pos_values,
        em_capture_x,em_capture_y,em_capture_z,
        producer_flux_capture_x,producer_flux_capture_y,producer_flux_capture_z,
        interface_trace_capture,interface_trace_target_i,interface_trace_target_j,interface_trace_target_k;
        local_periodic=local_periodic, ch_glm=ch_glm,
        cache_i=cache_i, cache_j=cache_j, cache_k=cache_k,
        weno7_fail_meta=weno7_fail_meta, weno7_fail_value=weno7_fail_value,
        run_shock_pass=run_shock_pass)
    if fused_p2a
        average_structured_point_face_fluxes_fused!(block, Fx, Fy, Fz, Fv_x, Fv_y, Fv_z)
    else
        em_scratch_x_eff = em_scratch_x === nothing ? _similar_capture_scratch(em_capture_x) : em_scratch_x
        em_scratch_y_eff = em_scratch_y === nothing ? _similar_capture_scratch(em_capture_y) : em_scratch_y
        em_scratch_z_eff = em_scratch_z === nothing ? _similar_capture_scratch(em_capture_z) : em_scratch_z
        producer_scratch_x_eff = producer_flux_scratch_x === nothing ?
            _similar_capture_scratch(producer_flux_capture_x) : producer_flux_scratch_x
        producer_scratch_y_eff = producer_flux_scratch_y === nothing ?
            _similar_capture_scratch(producer_flux_capture_y) : producer_flux_scratch_y
        producer_scratch_z_eff = producer_flux_scratch_z === nothing ?
            _similar_capture_scratch(producer_flux_capture_z) : producer_flux_scratch_z
        average_structured_point_face_fluxes!(
            block,sensor,Fx,Fy,Fz,Fv_x,Fv_y,Fv_z,pos_meta,
            em_capture_x,em_capture_y,em_capture_z,
            em_scratch_x_eff,em_scratch_y_eff,em_scratch_z_eff,
            producer_flux_capture_x,producer_flux_capture_y,producer_flux_capture_z,
            producer_scratch_x_eff,producer_scratch_y_eff,producer_scratch_z_eff)
    end
    compute_structured_diffusive_face_fluxes!(
        block,Fv_x,Fv_y,Fv_z,world_rank,tt,
        threads_visc_i,threads_visc_j,threads_visc_k;
        wall_Tw=wall_Tw)
    return nothing
end

# ── Phase 2: Interior-only face fluxes on compute_stream ──
# Launches reconstruction with mode=1 (interior only, no ghost dependency)
# on a separate HIP stream. These kernels execute during MPI communication.
function compute_structured_interior_face_fluxes!(block::Block, dt, ϕ, Fx, Fy, Fz,
                               rho_sum_x, rho_sum_y, rho_sum_z,
                               Fv_x, Fv_y, Fv_z,
                               threads_recon_i, threads_recon_j, threads_recon_k,
                               threads_visc_i, threads_visc_j, threads_visc_k, stream,
                                rk_stage::Int32, pos_meta, pos_values,
                                em_capture_x=nothing, em_capture_y=nothing, em_capture_z=nothing,
                                producer_flux_capture_x=nothing, producer_flux_capture_y=nothing, producer_flux_capture_z=nothing,
                                interface_trace_capture=nothing,
                                interface_trace_target_i=0, interface_trace_target_j=0, interface_trace_target_k=0;
                                local_periodic::NTuple{3,Bool}=(false,false,false),
                                ch_glm::FT=zero(FT),
                                cache_i=nothing, cache_j=nothing, cache_k=nothing,
                                weno7_fail_meta=nothing, weno7_fail_value=nothing,
                                run_shock_pass::Bool=true)
    Q_raw = block.Q; U_raw = block.U; ϕ_raw = ϕ
    Q = isdefined(@__MODULE__, :gpu_concurrent_device_view) ? gpu_concurrent_device_view(Q_raw) : Q_raw
    U = isdefined(@__MODULE__, :gpu_concurrent_device_view) ? gpu_concurrent_device_view(U_raw) : U_raw
    ϕ = isdefined(@__MODULE__, :gpu_concurrent_device_view) ? gpu_concurrent_device_view(ϕ_raw) : ϕ_raw
    Vol = block.Vol
    Areai, nxi, nyi, nzi = block.Areai, block.nxi, block.nyi, block.nzi
    Areaj, nxj, nyj, nzj = block.Areaj, block.nxj, block.nyj, block.nzj
    Areak, nxk, nyk, nzk = block.Areak, block.nxk, block.nyk, block.nzk
    nxp, nyp, nzp = block.Nx, block.Ny, block.Nz
    nb_recon_i = (Int32(cld(nxp+2*NG, threads_recon_i[1])), Int32(cld(nyp+2*NG, threads_recon_i[2])), Int32(cld(nzp+2*NG, threads_recon_i[3])))
    nb_recon_j = (Int32(cld(nxp+2*NG, threads_recon_j[1])), Int32(cld(nyp+2*NG, threads_recon_j[2])), Int32(cld(nzp+2*NG, threads_recon_j[3])))
    nb_recon_k = (Int32(cld(nxp+2*NG, threads_recon_k[1])), Int32(cld(nyp+2*NG, threads_recon_k[2])), Int32(cld(nzp+2*NG, threads_recon_k[3])))
    nb_ct_recon_i = (Int32(cld(nxp+NG, threads_recon_i[1])), Int32(cld(nyp+NG+STRUCTURED_FLUX_TANGENTIAL_HALO, threads_recon_i[2])), Int32(cld(nzp+NG+STRUCTURED_FLUX_TANGENTIAL_HALO, threads_recon_i[3])))
    nb_ct_recon_j = (Int32(cld(nxp+NG+STRUCTURED_FLUX_TANGENTIAL_HALO, threads_recon_j[1])), Int32(cld(nyp+NG, threads_recon_j[2])), Int32(cld(nzp+NG+STRUCTURED_FLUX_TANGENTIAL_HALO, threads_recon_j[3])))
    nb_ct_recon_k = (Int32(cld(nxp+NG+STRUCTURED_FLUX_TANGENTIAL_HALO, threads_recon_k[1])), Int32(cld(nyp+NG+STRUCTURED_FLUX_TANGENTIAL_HALO, threads_recon_k[2])), Int32(cld(nzp+NG, threads_recon_k[3])))
    @static if ct_emf_scheme == CT_EMF_WENO7_SG07
        nb_weno_i = (Int32(cld(nxp+NG, threads_recon_i[1])), Int32(cld(nyp+2*NG, threads_recon_i[2])), Int32(cld(nzp+2*NG, threads_recon_i[3])))
        nb_weno_j = (Int32(cld(nxp+2*NG, threads_recon_j[1])), Int32(cld(nyp+NG, threads_recon_j[2])), Int32(cld(nzp+2*NG, threads_recon_j[3])))
        nb_weno_k = (Int32(cld(nxp+2*NG, threads_recon_k[1])), Int32(cld(nyp+2*NG, threads_recon_k[2])), Int32(cld(nzp+NG, threads_recon_k[3])))
        nb_conser_i, nb_conser_j, nb_conser_k = nb_weno_i, nb_weno_j, nb_weno_k
    else
        nb_conser_i, nb_conser_j, nb_conser_k = nb_recon_i, nb_recon_j, nb_recon_k
    end

    si = block.stencil_i; Δsi = block.Δstencil_i; lpi = block.lin_phi_i
    sj = block.stencil_j; Δsj = block.Δstencil_j; lpj = block.lin_phi_j
    sk = block.stencil_k; Δsk = block.Δstencil_k; lpk = block.lin_phi_k
    sRi = block.stencil_R_i; ΔsRi = block.Δstencil_R_i
    sRj = block.stencil_R_j; ΔsRj = block.Δstencil_R_j
    sRk = block.stencil_R_k; ΔsRk = block.Δstencil_R_k
    GC.@preserve Q_raw U_raw ϕ_raw begin
    if reconstruction == RECONSTRUCTION_EIGEN && equation_type == :MHD && ct_mode
        @static if ct_emf_scheme == CT_EMF_WENO7_SG07
            ct_weno7_reset_failure!(weno7_fail_meta, weno7_fail_value)
            gpu_sync()
            hlld_cache_i = cache_i
            hlld_cache_j = cache_j
            hlld_cache_k = cache_k
            hlld_vol = Vol
            hlld_dt = FT(dt)
        else
            hlld_cache_i = nothing
            hlld_cache_j = nothing
            hlld_cache_k = nothing
            hlld_vol = nothing
            hlld_dt = zero(FT)
        end
        use_hlld_pg = (block.B0_cell === nothing && _ct_hlld_point6_geom_match())
        hlld_pg_val = use_hlld_pg ? Val(true) : Val(false)
        hAreai, hnxi, hnyi, hnzi, hAreaj, hnxj, hnyj, hnzj, hAreak, hnxk, hnyk, hnzk = use_hlld_pg ?
            _structured_point6_face_geom(block) :
            (Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk)
        use_pregeom_i = (block.B0_cell === nothing && block.B0x_face === nothing)
        use_compact_i = _ct_use_compact_face_launch(block, block.B0x_face, local_periodic, em_capture_x, Val(1))
        th_ct_i, nb_ct_i = _ct_compact_face_launch_config(nxp, nyp, nzp, local_periodic, Val(1), threads_recon_i, use_compact_i)
        if use_pregeom_i
            @gpu_launch_stream stream threads=th_ct_i blocks=nb_ct_i ct_mhd_face_geometry_bn_i_kernel!(Q, Fv_x, Areai, nxi, nyi, nzi, block.Bx_face, nxp, nyp, nzp, Int32(1), local_periodic, use_compact_i)
        end
        face_geom_i = use_pregeom_i ? Fv_x : nothing
        @gpu_launch_stream stream threads=th_ct_i blocks=nb_ct_i ct_mhd_characteristic_reconstruct_left_i_kernel!(Q, Fx, Areai, nxi, nyi, nzi, block.Bx_face, nxp, nyp, nzp, Int32(1), pos_meta, pos_values, block.B0x_face, block.B0_cell, ϕ, local_periodic, face_geom_i, use_compact_i)
        @gpu_launch_stream stream threads=th_ct_i blocks=nb_ct_i ct_mhd_characteristic_reconstruct_right_i_kernel!(Q, Fv_x, Areai, nxi, nyi, nzi, block.Bx_face, nxp, nyp, nzp, Int32(1), pos_meta, pos_values, block.B0x_face, block.B0_cell, ϕ, local_periodic, face_geom_i, use_compact_i)
        @gpu_launch_stream stream threads=th_ct_i blocks=nb_ct_i ct_mhd_hlld_flux_i_kernel!(Fx, Fv_x, Fx, rho_sum_x, hAreai, hnxi, hnyi, hnzi, nxp, nyp, nzp, ch_glm, Int32(1), pos_meta, block.B0x_face, block.B0_cell, ϕ, hlld_cache_i, hlld_vol, hlld_dt, local_periodic, use_compact_i, hlld_pg_val, em_capture_x)

        use_pregeom_j = (block.B0_cell === nothing && block.B0y_face === nothing)
        use_compact_j = _ct_use_compact_face_launch(block, block.B0y_face, local_periodic, em_capture_y, Val(2))
        th_ct_j, nb_ct_j = _ct_compact_face_launch_config(nxp, nyp, nzp, local_periodic, Val(2), threads_recon_j, use_compact_j)
        if use_pregeom_j
            @gpu_launch_stream stream threads=th_ct_j blocks=nb_ct_j ct_mhd_face_geometry_bn_j_kernel!(Q, Fv_y, Areaj, nxj, nyj, nzj, block.By_face, nxp, nyp, nzp, Int32(1), local_periodic, use_compact_j)
        end
        face_geom_j = use_pregeom_j ? Fv_y : nothing
        @gpu_launch_stream stream threads=th_ct_j blocks=nb_ct_j ct_mhd_characteristic_reconstruct_left_j_kernel!(Q, Fy, Areaj, nxj, nyj, nzj, block.By_face, nxp, nyp, nzp, Int32(1), pos_meta, pos_values, block.B0y_face, block.B0_cell, ϕ, local_periodic, face_geom_j, use_compact_j)
        @gpu_launch_stream stream threads=th_ct_j blocks=nb_ct_j ct_mhd_characteristic_reconstruct_right_j_kernel!(Q, Fv_y, Areaj, nxj, nyj, nzj, block.By_face, nxp, nyp, nzp, Int32(1), pos_meta, pos_values, block.B0y_face, block.B0_cell, ϕ, local_periodic, face_geom_j, use_compact_j)
        @gpu_launch_stream stream threads=th_ct_j blocks=nb_ct_j ct_mhd_hlld_flux_j_kernel!(Fy, Fv_y, Fy, rho_sum_y, hAreaj, hnxj, hnyj, hnzj, nxp, nyp, nzp, ch_glm, Int32(1), pos_meta, block.B0y_face, block.B0_cell, ϕ, hlld_cache_j, hlld_vol, hlld_dt, local_periodic, use_compact_j, hlld_pg_val, em_capture_y)

        use_pregeom_k = (block.B0_cell === nothing && block.B0z_face === nothing)
        use_compact_k = _ct_use_compact_face_launch(block, block.B0z_face, local_periodic, em_capture_z, Val(3))
        th_ct_k, nb_ct_k = _ct_compact_face_launch_config(nxp, nyp, nzp, local_periodic, Val(3), threads_recon_k, use_compact_k)
        if use_pregeom_k
            @gpu_launch_stream stream threads=th_ct_k blocks=nb_ct_k ct_mhd_face_geometry_bn_k_kernel!(Q, Fv_z, Areak, nxk, nyk, nzk, block.Bz_face, nxp, nyp, nzp, Int32(1), local_periodic, use_compact_k)
        end
        face_geom_k = use_pregeom_k ? Fv_z : nothing
        @gpu_launch_stream stream threads=th_ct_k blocks=nb_ct_k ct_mhd_characteristic_reconstruct_left_k_kernel!(Q, Fz, Areak, nxk, nyk, nzk, block.Bz_face, nxp, nyp, nzp, Int32(1), pos_meta, pos_values, block.B0z_face, block.B0_cell, ϕ, local_periodic, face_geom_k, use_compact_k)
        @gpu_launch_stream stream threads=th_ct_k blocks=nb_ct_k ct_mhd_characteristic_reconstruct_right_k_kernel!(Q, Fv_z, Areak, nxk, nyk, nzk, block.Bz_face, nxp, nyp, nzp, Int32(1), pos_meta, pos_values, block.B0z_face, block.B0_cell, ϕ, local_periodic, face_geom_k, use_compact_k)
        @gpu_launch_stream stream threads=th_ct_k blocks=nb_ct_k ct_mhd_hlld_flux_k_kernel!(Fz, Fv_z, Fz, rho_sum_z, hAreak, hnxk, hnyk, hnzk, nxp, nyp, nzp, ch_glm, Int32(1), pos_meta, block.B0z_face, block.B0_cell, ϕ, hlld_cache_k, hlld_vol, hlld_dt, local_periodic, use_compact_k, hlld_pg_val, em_capture_z)
    elseif reconstruction == RECONSTRUCTION_EIGEN && !(equation_type == :MHD && ct_mode)
        use_pg, geom = _structured_point6_face_geom_optional(block)
        if use_pg
            _launch_eigen_point_reconstruct!(
                block, Q, U, ϕ, Fx, Fy, Fz, geom, threads_recon_i, threads_recon_j, threads_recon_k,
                ch_glm, Int32(1), stream, Val(true), run_shock_pass, false,
            )
        else
            _launch_eigen_point_reconstruct!(
                block, Q, U, ϕ, Fx, Fy, Fz, geom, threads_recon_i, threads_recon_j, threads_recon_k,
                ch_glm, Int32(1), stream, Val(false), run_shock_pass, false,
            )
        end
    elseif reconstruction == RECONSTRUCTION_PRIMITIVE
        _bx_ct = ct_mode ? block.Bx_face : ϕ
        _by_ct = ct_mode ? block.By_face : ϕ
        _bz_ct = ct_mode ? block.Bz_face : ϕ
        @static if ct_emf_scheme == CT_EMF_WENO7_SG07
            ct_weno7_reset_failure!(weno7_fail_meta, weno7_fail_value)
        end
        @gpu_launch_stream stream threads=threads_recon_i blocks=nb_conser_i Prim_reconstruct_i(Q, U, ϕ, Areai, Fx, rho_sum_x, Areai, nxi, nyi, nzi, nxp, nyp, nzp, si, Δsi, lpi, sRi, ΔsRi, ch_glm, Int32(1), _bx_ct, cache_i, Vol, dt, rk_stage, pos_meta, pos_values, block.B0x_face, block.B0_cell, em_capture_x, producer_flux_capture_x, block.rho_e_aux, interface_trace_capture, interface_trace_target_i, interface_trace_target_j, interface_trace_target_k)
        @gpu_launch_stream stream threads=threads_recon_j blocks=nb_conser_j Prim_reconstruct_j(Q, U, ϕ, Areaj, Fy, rho_sum_y, Areaj, nxj, nyj, nzj, nxp, nyp, nzp, sj, Δsj, lpj, sRj, ΔsRj, ch_glm, Int32(1), _by_ct, cache_j, Vol, dt, rk_stage, pos_meta, pos_values, block.B0y_face, block.B0_cell, em_capture_y, producer_flux_capture_y, block.rho_e_aux, interface_trace_capture, interface_trace_target_i, interface_trace_target_j, interface_trace_target_k)
        @gpu_launch_stream stream threads=threads_recon_k blocks=nb_conser_k Prim_reconstruct_k(Q, U, ϕ, Areak, Fz, rho_sum_z, Areak, nxk, nyk, nzk, nxp, nyp, nzp, sk, Δsk, lpk, sRk, ΔsRk, ch_glm, Int32(1), _bz_ct, cache_k, Vol, dt, rk_stage, pos_meta, pos_values, block.B0z_face, block.B0_cell, em_capture_z, producer_flux_capture_z, block.rho_e_aux, interface_trace_capture, interface_trace_target_i, interface_trace_target_j, interface_trace_target_k)
    else
        _bx_ct = ct_mode ? block.Bx_face : ϕ
        _by_ct = ct_mode ? block.By_face : ϕ
        _bz_ct = ct_mode ? block.Bz_face : ϕ
        @static if ct_emf_scheme == CT_EMF_WENO7_SG07
            ct_weno7_reset_failure!(weno7_fail_meta, weno7_fail_value)
        end
        @gpu_launch_stream stream threads=threads_recon_i blocks=nb_conser_i Conser_reconstruct_i(Q, U, ϕ, Areai, Fx, rho_sum_x, Areai, nxi, nyi, nzi, nxp, nyp, nzp, si, Δsi, lpi, sRi, ΔsRi, ch_glm, Int32(1), _bx_ct, cache_i, Vol, dt, rk_stage, pos_meta, pos_values, block.B0x_face, block.B0_cell, em_capture_x, producer_flux_capture_x, block.rho_e_aux, interface_trace_capture, interface_trace_target_i, interface_trace_target_j, interface_trace_target_k)
        @gpu_launch_stream stream threads=threads_recon_j blocks=nb_conser_j Conser_reconstruct_j(Q, U, ϕ, Areaj, Fy, rho_sum_y, Areaj, nxj, nyj, nzj, nxp, nyp, nzp, sj, Δsj, lpj, sRj, ΔsRj, ch_glm, Int32(1), _by_ct, cache_j, Vol, dt, rk_stage, pos_meta, pos_values, block.B0y_face, block.B0_cell, em_capture_y, producer_flux_capture_y, block.rho_e_aux, interface_trace_capture, interface_trace_target_i, interface_trace_target_j, interface_trace_target_k)
        @gpu_launch_stream stream threads=threads_recon_k blocks=nb_conser_k Conser_reconstruct_k(Q, U, ϕ, Areak, Fz, rho_sum_z, Areak, nxk, nyk, nzk, nxp, nyp, nzp, sk, Δsk, lpk, sRk, ΔsRk, ch_glm, Int32(1), _bz_ct, cache_k, Vol, dt, rk_stage, pos_meta, pos_values, block.B0z_face, block.B0_cell, em_capture_z, producer_flux_capture_z, block.rho_e_aux, interface_trace_capture, interface_trace_target_i, interface_trace_target_j, interface_trace_target_k)
    end
    end
    # The rk_diffusive_flux task exclusively owns full-domain Fv writes.
end

# ── Phase 2: Boundary-only face fluxes on default stream ──
# Launches reconstruction with mode=2 (boundary only, needs ghost cells)
# Called AFTER sync_blocks! ensures ghost cells are valid.
function compute_structured_boundary_face_fluxes!(block::Block, dt, ϕ, Fx, Fy, Fz,
                               rho_sum_x, rho_sum_y, rho_sum_z,
                               Fv_x, Fv_y, Fv_z,
                               world_rank, tt,
                               threads_recon_i, threads_recon_j, threads_recon_k,
                                rk_stage::Int32, pos_meta, pos_values,
                                em_capture_x=nothing, em_capture_y=nothing, em_capture_z=nothing,
                                producer_flux_capture_x=nothing, producer_flux_capture_y=nothing, producer_flux_capture_z=nothing,
                                interface_trace_capture=nothing,
                                interface_trace_target_i=0, interface_trace_target_j=0, interface_trace_target_k=0;
                                positivity_hook=nothing,
                                local_periodic::NTuple{3,Bool}=(false,false,false),
                                ch_glm::FT=zero(FT),
                                cache_i=nothing, cache_j=nothing, cache_k=nothing,
                                weno7_fail_meta=nothing, weno7_fail_value=nothing,
                                build_weno7_cache::Bool=true,
                                run_shock_pass::Bool=true)
    Q = block.Q; U = block.U
    Vol = block.Vol
    Areai, nxi, nyi, nzi = block.Areai, block.nxi, block.nyi, block.nzi
    Areaj, nxj, nyj, nzj = block.Areaj, block.nxj, block.nyj, block.nzj
    Areak, nxk, nyk, nzk = block.Areak, block.nxk, block.nyk, block.nzk
    nxp, nyp, nzp = block.Nx, block.Ny, block.Nz
    nb_recon_i = (Int32(cld(nxp+2*NG, threads_recon_i[1])), Int32(cld(nyp+2*NG, threads_recon_i[2])), Int32(cld(nzp+2*NG, threads_recon_i[3])))
    nb_recon_j = (Int32(cld(nxp+2*NG, threads_recon_j[1])), Int32(cld(nyp+2*NG, threads_recon_j[2])), Int32(cld(nzp+2*NG, threads_recon_j[3])))
    nb_recon_k = (Int32(cld(nxp+2*NG, threads_recon_k[1])), Int32(cld(nyp+2*NG, threads_recon_k[2])), Int32(cld(nzp+2*NG, threads_recon_k[3])))
    nb_ct_recon_i = (Int32(cld(nxp+NG, threads_recon_i[1])), Int32(cld(nyp+NG+STRUCTURED_FLUX_TANGENTIAL_HALO, threads_recon_i[2])), Int32(cld(nzp+NG+STRUCTURED_FLUX_TANGENTIAL_HALO, threads_recon_i[3])))
    nb_ct_recon_j = (Int32(cld(nxp+NG+STRUCTURED_FLUX_TANGENTIAL_HALO, threads_recon_j[1])), Int32(cld(nyp+NG, threads_recon_j[2])), Int32(cld(nzp+NG+STRUCTURED_FLUX_TANGENTIAL_HALO, threads_recon_j[3])))
    nb_ct_recon_k = (Int32(cld(nxp+NG+STRUCTURED_FLUX_TANGENTIAL_HALO, threads_recon_k[1])), Int32(cld(nyp+NG+STRUCTURED_FLUX_TANGENTIAL_HALO, threads_recon_k[2])), Int32(cld(nzp+NG, threads_recon_k[3])))
    @static if ct_emf_scheme == CT_EMF_WENO7_SG07
        nb_weno_i = (Int32(cld(nxp+NG, threads_recon_i[1])), Int32(cld(nyp+2*NG, threads_recon_i[2])), Int32(cld(nzp+2*NG, threads_recon_i[3])))
        nb_weno_j = (Int32(cld(nxp+2*NG, threads_recon_j[1])), Int32(cld(nyp+NG, threads_recon_j[2])), Int32(cld(nzp+2*NG, threads_recon_j[3])))
        nb_weno_k = (Int32(cld(nxp+2*NG, threads_recon_k[1])), Int32(cld(nyp+2*NG, threads_recon_k[2])), Int32(cld(nzp+NG, threads_recon_k[3])))
        th_weno_scan_i = _ct_coalesced_3d_threads(nxp+1, nyp+2*NG, nzp+2*NG)
        th_weno_scan_j = _ct_coalesced_3d_threads(nxp+2*NG, nyp+1, nzp+2*NG)
        th_weno_scan_k = _ct_coalesced_3d_threads(nxp+2*NG, nyp+2*NG, nzp+1)
        nb_weno_scan_i = (Int32(cld(nxp+1, th_weno_scan_i[1])), Int32(cld(nyp+2*NG, th_weno_scan_i[2])), Int32(cld(nzp+2*NG, th_weno_scan_i[3])))
        nb_weno_scan_j = (Int32(cld(nxp+2*NG, th_weno_scan_j[1])), Int32(cld(nyp+1, th_weno_scan_j[2])), Int32(cld(nzp+2*NG, th_weno_scan_j[3])))
        nb_weno_scan_k = (Int32(cld(nxp+2*NG, th_weno_scan_k[1])), Int32(cld(nyp+2*NG, th_weno_scan_k[2])), Int32(cld(nzp+1, th_weno_scan_k[3])))
        nb_conser_i, nb_conser_j, nb_conser_k = nb_weno_i, nb_weno_j, nb_weno_k
    else
        nb_conser_i, nb_conser_j, nb_conser_k = nb_recon_i, nb_recon_j, nb_recon_k
    end

    si = block.stencil_i; Δsi = block.Δstencil_i; lpi = block.lin_phi_i
    sj = block.stencil_j; Δsj = block.Δstencil_j; lpj = block.lin_phi_j
    sk = block.stencil_k; Δsk = block.Δstencil_k; lpk = block.lin_phi_k
    sRi = block.stencil_R_i; ΔsRi = block.Δstencil_R_i
    sRj = block.stencil_R_j; ΔsRj = block.Δstencil_R_j
    sRk = block.stencil_R_k; ΔsRk = block.Δstencil_R_k
    if reconstruction == RECONSTRUCTION_EIGEN && equation_type == :MHD && ct_mode
        positivity_periodic_context = (
            Q=Q, U=U, E_pert=block.E_pert,
            dims=(Int(nxp), Int(nyp), Int(nzp)),
            periodic=local_periodic,
        )
        @static if ct_emf_scheme == CT_EMF_WENO7_SG07
            hlld_cache_i = build_weno7_cache ? cache_i : nothing
            hlld_cache_j = build_weno7_cache ? cache_j : nothing
            hlld_cache_k = build_weno7_cache ? cache_k : nothing
            hlld_vol = build_weno7_cache ? Vol : nothing
            hlld_dt = build_weno7_cache ? FT(dt) : zero(FT)
        else
            hlld_cache_i = nothing
            hlld_cache_j = nothing
            hlld_cache_k = nothing
            hlld_vol = nothing
            hlld_dt = zero(FT)
        end
        use_hlld_pg = (block.B0_cell === nothing && _ct_hlld_point6_geom_match())
        hlld_pg_val = use_hlld_pg ? Val(true) : Val(false)
        hAreai, hnxi, hnyi, hnzi, hAreaj, hnxj, hnyj, hnzj, hAreak, hnxk, hnyk, hnzk = use_hlld_pg ?
            _structured_point6_face_geom(block) :
            (Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk)
        use_pregeom_i = (block.B0_cell === nothing && block.B0x_face === nothing)
        use_compact_i = _ct_use_compact_face_launch(block, block.B0x_face, local_periodic, em_capture_x, Val(1))
        th_ct_i, nb_ct_i = _ct_compact_face_launch_config(nxp, nyp, nzp, local_periodic, Val(1), threads_recon_i, use_compact_i)
        if use_pregeom_i
            @gpu_launch threads=th_ct_i blocks=nb_ct_i ct_mhd_face_geometry_bn_i_kernel!(Q, Fv_x, Areai, nxi, nyi, nzi, block.Bx_face, nxp, nyp, nzp, Int32(2), local_periodic, use_compact_i)
        end
        face_geom_i = use_pregeom_i ? Fv_x : nothing
        @gpu_launch threads=th_ct_i blocks=nb_ct_i ct_mhd_characteristic_reconstruct_left_i_kernel!(Q, Fx, Areai, nxi, nyi, nzi, block.Bx_face, nxp, nyp, nzp, Int32(2), pos_meta, pos_values, block.B0x_face, block.B0_cell, ϕ, local_periodic, face_geom_i, use_compact_i)
        @gpu_launch threads=th_ct_i blocks=nb_ct_i ct_mhd_characteristic_reconstruct_right_i_kernel!(Q, Fv_x, Areai, nxi, nyi, nzi, block.Bx_face, nxp, nyp, nzp, Int32(2), pos_meta, pos_values, block.B0x_face, block.B0_cell, ϕ, local_periodic, face_geom_i, use_compact_i)
        @gpu_launch threads=th_ct_i blocks=nb_ct_i ct_mhd_hlld_flux_i_kernel!(Fx, Fv_x, Fx, rho_sum_x, hAreai, hnxi, hnyi, hnzi, nxp, nyp, nzp, ch_glm, Int32(2), pos_meta, block.B0x_face, block.B0_cell, ϕ, hlld_cache_i, hlld_vol, hlld_dt, local_periodic, use_compact_i, hlld_pg_val, em_capture_x)
        use_compact_i && _ct_fill_periodic_face_flux!(Fx, rho_sum_x, hlld_cache_i, Val(1), local_periodic, nxp, nyp, nzp)
        @static if (!@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE) && CT_POSITIVITY_DIAGNOSTICS && CT_INTERFACE_TRACE_ENABLED
            if positivity_hook !== nothing
                gpu_sync()
                positivity_hook(pos_meta, pos_values, Int32(1))
                ct_check_positivity_or_abort!(
                    pos_meta, pos_values; rank=world_rank, block=block.id,
                    step=tt, rk_stage=rk_stage,
                    periodic_context=positivity_periodic_context,
                )
            end
        end
        @check_nan(Fx, "Fx after split characteristic HLLD", block.id, world_rank, tt)
        @static if ct_emf_scheme == CT_EMF_WENO7_SG07
            if build_weno7_cache
                use_per_i = (block.B0_cell === nothing && block.B0x_face === nothing)
                if !(use_per_i && local_periodic[2] && local_periodic[3])
                    @gpu_launch threads=threads_recon_i blocks=nb_weno_i ct_mhd_characteristic_weno7_cache_i_kernel!(Q, cache_i, Areai, nxi, nyi, nzi, block.Bx_face, Vol, nxp, nyp, nzp, ch_glm, dt, Int32(2), block.B0x_face, block.B0_cell, pos_meta, ϕ, Fx, rho_sum_x, local_periodic, true, use_per_i)
                end
                if use_per_i && (local_periodic[2] || local_periodic[3])
                    ct_weno7_fill_periodic_cache_transverse!(cache_i, Val(1), local_periodic, nxp, nyp, nzp)
                end
            end
        end

        use_pregeom_j = (block.B0_cell === nothing && block.B0y_face === nothing)
        use_compact_j = _ct_use_compact_face_launch(block, block.B0y_face, local_periodic, em_capture_y, Val(2))
        th_ct_j, nb_ct_j = _ct_compact_face_launch_config(nxp, nyp, nzp, local_periodic, Val(2), threads_recon_j, use_compact_j)
        if use_pregeom_j
            @gpu_launch threads=th_ct_j blocks=nb_ct_j ct_mhd_face_geometry_bn_j_kernel!(Q, Fv_y, Areaj, nxj, nyj, nzj, block.By_face, nxp, nyp, nzp, Int32(2), local_periodic, use_compact_j)
        end
        face_geom_j = use_pregeom_j ? Fv_y : nothing
        @gpu_launch threads=th_ct_j blocks=nb_ct_j ct_mhd_characteristic_reconstruct_left_j_kernel!(Q, Fy, Areaj, nxj, nyj, nzj, block.By_face, nxp, nyp, nzp, Int32(2), pos_meta, pos_values, block.B0y_face, block.B0_cell, ϕ, local_periodic, face_geom_j, use_compact_j)
        @gpu_launch threads=th_ct_j blocks=nb_ct_j ct_mhd_characteristic_reconstruct_right_j_kernel!(Q, Fv_y, Areaj, nxj, nyj, nzj, block.By_face, nxp, nyp, nzp, Int32(2), pos_meta, pos_values, block.B0y_face, block.B0_cell, ϕ, local_periodic, face_geom_j, use_compact_j)
        @gpu_launch threads=th_ct_j blocks=nb_ct_j ct_mhd_hlld_flux_j_kernel!(Fy, Fv_y, Fy, rho_sum_y, hAreaj, hnxj, hnyj, hnzj, nxp, nyp, nzp, ch_glm, Int32(2), pos_meta, block.B0y_face, block.B0_cell, ϕ, hlld_cache_j, hlld_vol, hlld_dt, local_periodic, use_compact_j, hlld_pg_val, em_capture_y)
        use_compact_j && _ct_fill_periodic_face_flux!(Fy, rho_sum_y, hlld_cache_j, Val(2), local_periodic, nxp, nyp, nzp)
        @static if (!@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE) && CT_POSITIVITY_DIAGNOSTICS && CT_INTERFACE_TRACE_ENABLED
            if positivity_hook !== nothing
                gpu_sync()
                positivity_hook(pos_meta, pos_values, Int32(2))
                ct_check_positivity_or_abort!(
                    pos_meta, pos_values; rank=world_rank, block=block.id,
                    step=tt, rk_stage=rk_stage,
                    periodic_context=positivity_periodic_context,
                )
            end
        end
        @check_nan(Fy, "Fy after split characteristic HLLD", block.id, world_rank, tt)
        @static if ct_emf_scheme == CT_EMF_WENO7_SG07
            if build_weno7_cache
                use_per_j = (block.B0_cell === nothing && block.B0y_face === nothing)
                if !(use_per_j && local_periodic[1] && local_periodic[3])
                    @gpu_launch threads=threads_recon_j blocks=nb_weno_j ct_mhd_characteristic_weno7_cache_j_kernel!(Q, cache_j, Areaj, nxj, nyj, nzj, block.By_face, Vol, nxp, nyp, nzp, ch_glm, dt, Int32(2), block.B0y_face, block.B0_cell, pos_meta, ϕ, Fy, rho_sum_y, local_periodic, true, use_per_j)
                end
                if use_per_j && (local_periodic[1] || local_periodic[3])
                    ct_weno7_fill_periodic_cache_transverse!(cache_j, Val(2), local_periodic, nxp, nyp, nzp)
                end
            end
        end

        use_pregeom_k = (block.B0_cell === nothing && block.B0z_face === nothing)
        use_compact_k = _ct_use_compact_face_launch(block, block.B0z_face, local_periodic, em_capture_z, Val(3))
        th_ct_k, nb_ct_k = _ct_compact_face_launch_config(nxp, nyp, nzp, local_periodic, Val(3), threads_recon_k, use_compact_k)
        if use_pregeom_k
            @gpu_launch threads=th_ct_k blocks=nb_ct_k ct_mhd_face_geometry_bn_k_kernel!(Q, Fv_z, Areak, nxk, nyk, nzk, block.Bz_face, nxp, nyp, nzp, Int32(2), local_periodic, use_compact_k)
        end
        face_geom_k = use_pregeom_k ? Fv_z : nothing
        @gpu_launch threads=th_ct_k blocks=nb_ct_k ct_mhd_characteristic_reconstruct_left_k_kernel!(Q, Fz, Areak, nxk, nyk, nzk, block.Bz_face, nxp, nyp, nzp, Int32(2), pos_meta, pos_values, block.B0z_face, block.B0_cell, ϕ, local_periodic, face_geom_k, use_compact_k)
        @gpu_launch threads=th_ct_k blocks=nb_ct_k ct_mhd_characteristic_reconstruct_right_k_kernel!(Q, Fv_z, Areak, nxk, nyk, nzk, block.Bz_face, nxp, nyp, nzp, Int32(2), pos_meta, pos_values, block.B0z_face, block.B0_cell, ϕ, local_periodic, face_geom_k, use_compact_k)
        @gpu_launch threads=th_ct_k blocks=nb_ct_k ct_mhd_hlld_flux_k_kernel!(Fz, Fv_z, Fz, rho_sum_z, hAreak, hnxk, hnyk, hnzk, nxp, nyp, nzp, ch_glm, Int32(2), pos_meta, block.B0z_face, block.B0_cell, ϕ, hlld_cache_k, hlld_vol, hlld_dt, local_periodic, use_compact_k, hlld_pg_val, em_capture_z)
        use_compact_k && _ct_fill_periodic_face_flux!(Fz, rho_sum_z, hlld_cache_k, Val(3), local_periodic, nxp, nyp, nzp)
        @static if (!@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE) && CT_POSITIVITY_DIAGNOSTICS && CT_INTERFACE_TRACE_ENABLED
            if positivity_hook !== nothing
                gpu_sync()
                positivity_hook(pos_meta, pos_values, Int32(3))
                ct_check_positivity_or_abort!(
                    pos_meta, pos_values; rank=world_rank, block=block.id,
                    step=tt, rk_stage=rk_stage,
                    periodic_context=positivity_periodic_context,
                )
            end
        end
        @check_nan(Fz, "Fz after split characteristic HLLD", block.id, world_rank, tt)
        @static if ct_emf_scheme == CT_EMF_WENO7_SG07
            if build_weno7_cache
                use_per_k = (block.B0_cell === nothing && block.B0z_face === nothing)
                if !(use_per_k && local_periodic[1] && local_periodic[2])
                    @gpu_launch threads=threads_recon_k blocks=nb_weno_k ct_mhd_characteristic_weno7_cache_k_kernel!(Q, cache_k, Areak, nxk, nyk, nzk, block.Bz_face, Vol, nxp, nyp, nzp, ch_glm, dt, Int32(2), block.B0z_face, block.B0_cell, pos_meta, ϕ, Fz, rho_sum_z, local_periodic, true, use_per_k)
                end
                if use_per_k && (local_periodic[1] || local_periodic[2])
                    ct_weno7_fill_periodic_cache_transverse!(cache_k, Val(3), local_periodic, nxp, nyp, nzp)
                end
                @gpu_launch threads=th_weno_scan_i blocks=nb_weno_scan_i ct_weno7_validate_finite_kernel!(weno7_fail_meta, weno7_fail_value, cache_i, Int32(1), Int32(1), Int32(nxp+1), Int32(nyp+2NG), Int32(nzp+2NG), Int32(4))
                @gpu_launch threads=th_weno_scan_j blocks=nb_weno_scan_j ct_weno7_validate_finite_kernel!(weno7_fail_meta, weno7_fail_value, cache_j, Int32(1), Int32(2), Int32(nxp+2NG), Int32(nyp+1), Int32(nzp+2NG), Int32(4))
                @gpu_launch threads=th_weno_scan_k blocks=nb_weno_scan_k ct_weno7_validate_finite_kernel!(weno7_fail_meta, weno7_fail_value, cache_k, Int32(1), Int32(3), Int32(nxp+2NG), Int32(nyp+2NG), Int32(nzp+1), Int32(4))
                gpu_sync()
                @static if (!@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE) && CT_POSITIVITY_DIAGNOSTICS
                    if positivity_hook === nothing
                        ct_check_positivity_or_abort!(
                            pos_meta, pos_values; rank=world_rank, block=block.id,
                            step=tt, rk_stage=rk_stage,
                            periodic_context=positivity_periodic_context,
                        )
                    end
                end
                ct_weno7_check_failure!(weno7_fail_meta, weno7_fail_value; rank=world_rank, block=block.id, rk_stage=Int(rk_stage))
            else
                @static if (!@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE) && CT_POSITIVITY_DIAGNOSTICS
                    if positivity_hook === nothing
                        gpu_sync()
                        ct_check_positivity_or_abort!(
                            pos_meta, pos_values; rank=world_rank, block=block.id,
                            step=tt, rk_stage=rk_stage,
                            periodic_context=positivity_periodic_context,
                        )
                    end
                end
            end
        else
            @static if (!@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE) && CT_POSITIVITY_DIAGNOSTICS
                if positivity_hook === nothing
                    gpu_sync()
                    ct_check_positivity_or_abort!(
                        pos_meta, pos_values; rank=world_rank, block=block.id,
                        step=tt, rk_stage=rk_stage,
                        periodic_context=positivity_periodic_context,
                    )
                end
            end
        end
    elseif reconstruction == RECONSTRUCTION_EIGEN && !(equation_type == :MHD && ct_mode)
        use_pg, geom = _structured_point6_face_geom_optional(block)
        if use_pg
            _launch_eigen_point_reconstruct!(
                block, Q, U, ϕ, Fx, Fy, Fz, geom, threads_recon_i, threads_recon_j, threads_recon_k,
                ch_glm, Int32(2), nothing, Val(true), run_shock_pass, false,
            )
        else
            _launch_eigen_point_reconstruct!(
                block, Q, U, ϕ, Fx, Fy, Fz, geom, threads_recon_i, threads_recon_j, threads_recon_k,
                ch_glm, Int32(2), nothing, Val(false), run_shock_pass, false,
            )
        end
    elseif reconstruction == RECONSTRUCTION_PRIMITIVE
        _bx_ct = ct_mode ? block.Bx_face : block.ϕ
        _by_ct = ct_mode ? block.By_face : block.ϕ
        _bz_ct = ct_mode ? block.Bz_face : block.ϕ
        @gpu_launch threads=threads_recon_i blocks=nb_conser_i Prim_reconstruct_i(Q, U, ϕ, Areai, Fx, rho_sum_x, Areai, nxi, nyi, nzi, nxp, nyp, nzp, si, Δsi, lpi, sRi, ΔsRi, ch_glm, Int32(2), _bx_ct, cache_i, Vol, dt, rk_stage, pos_meta, pos_values, block.B0x_face, block.B0_cell, em_capture_x, producer_flux_capture_x, block.rho_e_aux, interface_trace_capture, interface_trace_target_i, interface_trace_target_j, interface_trace_target_k)
        @gpu_launch threads=threads_recon_j blocks=nb_conser_j Prim_reconstruct_j(Q, U, ϕ, Areaj, Fy, rho_sum_y, Areaj, nxj, nyj, nzj, nxp, nyp, nzp, sj, Δsj, lpj, sRj, ΔsRj, ch_glm, Int32(2), _by_ct, cache_j, Vol, dt, rk_stage, pos_meta, pos_values, block.B0y_face, block.B0_cell, em_capture_y, producer_flux_capture_y, block.rho_e_aux, interface_trace_capture, interface_trace_target_i, interface_trace_target_j, interface_trace_target_k)
        @gpu_launch threads=threads_recon_k blocks=nb_conser_k Prim_reconstruct_k(Q, U, ϕ, Areak, Fz, rho_sum_z, Areak, nxk, nyk, nzk, nxp, nyp, nzp, sk, Δsk, lpk, sRk, ΔsRk, ch_glm, Int32(2), _bz_ct, cache_k, Vol, dt, rk_stage, pos_meta, pos_values, block.B0z_face, block.B0_cell, em_capture_z, producer_flux_capture_z, block.rho_e_aux, interface_trace_capture, interface_trace_target_i, interface_trace_target_j, interface_trace_target_k)
        @static if ct_emf_scheme == CT_EMF_WENO7_SG07
            @gpu_launch threads=th_weno_scan_i blocks=nb_weno_scan_i ct_weno7_validate_finite_kernel!(weno7_fail_meta, weno7_fail_value, cache_i, Int32(1), Int32(1), Int32(nxp+1), Int32(nyp+2NG), Int32(nzp+2NG), Int32(4))
            @gpu_launch threads=th_weno_scan_j blocks=nb_weno_scan_j ct_weno7_validate_finite_kernel!(weno7_fail_meta, weno7_fail_value, cache_j, Int32(1), Int32(2), Int32(nxp+2NG), Int32(nyp+1), Int32(nzp+2NG), Int32(4))
            @gpu_launch threads=th_weno_scan_k blocks=nb_weno_scan_k ct_weno7_validate_finite_kernel!(weno7_fail_meta, weno7_fail_value, cache_k, Int32(1), Int32(3), Int32(nxp+2NG), Int32(nyp+2NG), Int32(nzp+1), Int32(4))
            gpu_sync()
            ct_weno7_check_failure!(weno7_fail_meta, weno7_fail_value; rank=world_rank, block=block.id, rk_stage=Int(rk_stage))
        end
    else
        _bx_ct = ct_mode ? block.Bx_face : block.ϕ
        _by_ct = ct_mode ? block.By_face : block.ϕ
        _bz_ct = ct_mode ? block.Bz_face : block.ϕ
        @gpu_launch threads=threads_recon_i blocks=nb_conser_i Conser_reconstruct_i(Q, U, ϕ, Areai, Fx, rho_sum_x, Areai, nxi, nyi, nzi, nxp, nyp, nzp, si, Δsi, lpi, sRi, ΔsRi, ch_glm, Int32(2), _bx_ct, cache_i, Vol, dt, rk_stage, pos_meta, pos_values, block.B0x_face, block.B0_cell, em_capture_x, producer_flux_capture_x, block.rho_e_aux, interface_trace_capture, interface_trace_target_i, interface_trace_target_j, interface_trace_target_k)
        @gpu_launch threads=threads_recon_j blocks=nb_conser_j Conser_reconstruct_j(Q, U, ϕ, Areaj, Fy, rho_sum_y, Areaj, nxj, nyj, nzj, nxp, nyp, nzp, sj, Δsj, lpj, sRj, ΔsRj, ch_glm, Int32(2), _by_ct, cache_j, Vol, dt, rk_stage, pos_meta, pos_values, block.B0y_face, block.B0_cell, em_capture_y, producer_flux_capture_y, block.rho_e_aux, interface_trace_capture, interface_trace_target_i, interface_trace_target_j, interface_trace_target_k)
        @gpu_launch threads=threads_recon_k blocks=nb_conser_k Conser_reconstruct_k(Q, U, ϕ, Areak, Fz, rho_sum_z, Areak, nxk, nyk, nzk, nxp, nyp, nzp, sk, Δsk, lpk, sRk, ΔsRk, ch_glm, Int32(2), _bz_ct, cache_k, Vol, dt, rk_stage, pos_meta, pos_values, block.B0z_face, block.B0_cell, em_capture_z, producer_flux_capture_z, block.rho_e_aux, interface_trace_capture, interface_trace_target_i, interface_trace_target_j, interface_trace_target_k)
        @static if ct_emf_scheme == CT_EMF_WENO7_SG07
            @gpu_launch threads=th_weno_scan_i blocks=nb_weno_scan_i ct_weno7_validate_finite_kernel!(weno7_fail_meta, weno7_fail_value, cache_i, Int32(1), Int32(1), Int32(nxp+1), Int32(nyp+2NG), Int32(nzp+2NG), Int32(4))
            @gpu_launch threads=th_weno_scan_j blocks=nb_weno_scan_j ct_weno7_validate_finite_kernel!(weno7_fail_meta, weno7_fail_value, cache_j, Int32(1), Int32(2), Int32(nxp+2NG), Int32(nyp+1), Int32(nzp+2NG), Int32(4))
            @gpu_launch threads=th_weno_scan_k blocks=nb_weno_scan_k ct_weno7_validate_finite_kernel!(weno7_fail_meta, weno7_fail_value, cache_k, Int32(1), Int32(3), Int32(nxp+2NG), Int32(nyp+2NG), Int32(nzp+1), Int32(4))
            gpu_sync()
            ct_weno7_check_failure!(weno7_fail_meta, weno7_fail_value; rank=world_rank, block=block.id, rk_stage=Int(rk_stage))
        end
    end
    # rk_diffusive_flux owns the separate full-domain diffusion pass.
end
