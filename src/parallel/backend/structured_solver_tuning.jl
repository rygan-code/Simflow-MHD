if !@isdefined(RECONSTRUCTION_EIGEN)
    Base.include(@__MODULE__, joinpath(@__DIR__, "..", "..", "core", "config", "reconstruction_config.jl"))
end

function _cap_shared_threads(primary_cfg::KernelConfig, peer_cfgs::KernelConfig...)
    limit = minimum(c.max_threads for c in (primary_cfg, peer_cfgs...))
    t = primary_cfg.threads
    prod(t) <= limit && return t
    best = nothing
    for c in (primary_cfg, peer_cfgs...)
        if prod(c.threads) <= limit && (best === nothing || prod(c.threads) > prod(best))
            best = c.threads
        end
    end
    best !== nothing && return best
    tx, ty, tz = Int(t[1]), Int(t[2]), Int(t[3])
    while tx * ty * tz > limit && (tx > 1 || ty > 1 || tz > 1)
        if tx >= ty && tx >= tz && tx > 1
            tx = max(1, tx ÷ 2)
        elseif ty >= tx && ty >= tz && ty > 1
            ty = max(1, ty ÷ 2)
        else
            tz = max(1, tz ÷ 2)
        end
    end
    return (Int32(tx), Int32(ty), Int32(tz))
end

function _select_structured_tuning_block(blocks)
    selected_bid = first(keys(blocks))
    selected_b = blocks[selected_bid]
    selected_cells = Int64(selected_b.Nx) * Int64(selected_b.Ny) * Int64(selected_b.Nz)
    for (bid, blk) in blocks
        cells = Int64(blk.Nx) * Int64(blk.Ny) * Int64(blk.Nz)
        if cells > selected_cells || (cells == selected_cells && bid < selected_bid)
            selected_bid = bid
            selected_b = blk
            selected_cells = cells
        end
    end
    return selected_bid, selected_b
end

function tune_structured_solver_kernels!(run_state::StructuredSolverState)
    # (Spectral Warmup block removed as high-order CMD6 metrics resolve grid stretching)

    # ── Auto-tune kernel launch configurations ──
    run_state.first_bid, first_b = _select_structured_tuning_block(run_state.blocks)
    nxp_t, nyp_t, nzp_t = first_b.Nx, first_b.Ny, first_b.Nz
    ch_glm = _structured_ch_glm(run_state)
    tune_configs = KernelConfig[]

    # Reconstruction kernels →per-direction auto-tuning
    # Each direction gets its own optimal block size to match memory access patterns.
    _verbose = (run_state.world_rank == 0)
    if reconstruction == RECONSTRUCTION_EIGEN && equation_type == :MHD && ct_mode
        weno7_cache_on = @static if @isdefined(ct_emf_scheme) && @isdefined(CT_EMF_WENO7_SG07)
            ct_emf_scheme == CT_EMF_WENO7_SG07
        else
            false
        end
        tune_dt = FT(run_state.current_dt)
        use_hlld_pg_t = (first_b.B0_cell === nothing && _ct_hlld_point6_geom_match())
        hlld_pg_t = use_hlld_pg_t ? Val(true) : Val(false)
        hAreai_t, hnxi_t, hnyi_t, hnzi_t, hAreaj_t, hnxj_t, hnyj_t, hnzj_t, hAreak_t, hnxk_t, hnyk_t, hnzk_t = use_hlld_pg_t ?
            _structured_point6_face_geom(first_b) :
            (first_b.Areai, first_b.nxi, first_b.nyi, first_b.nzi,
             first_b.Areaj, first_b.nxj, first_b.nyj, first_b.nzj,
             first_b.Areak, first_b.nxk, first_b.nyk, first_b.nzk)
        cfg_state_left_i = auto_tune_kernel("CTMHD_charL_i", ct_mhd_characteristic_reconstruct_left_i_kernel!,
            first_b.Q, run_state.shared_Fx,
            first_b.Areai, first_b.nxi, first_b.nyi, first_b.nzi, first_b.Bx_face,
            nxp_t, nyp_t, nzp_t, Int32(0), run_state.shared_ct_pos_meta, run_state.shared_ct_pos_values, first_b.B0x_face, first_b.B0_cell, first_b.ϕ, (false, false, false),
            (first_b.B0_cell === nothing && first_b.B0x_face === nothing) ? run_state.shared_Fvx : nothing, false;
            nxp=nxp_t, nyp=nyp_t, nzp=nzp_t, verbose=_verbose)
        cfg_state_right_i = auto_tune_kernel("CTMHD_charR_i", ct_mhd_characteristic_reconstruct_right_i_kernel!,
            first_b.Q, run_state.shared_Fvx,
            first_b.Areai, first_b.nxi, first_b.nyi, first_b.nzi, first_b.Bx_face,
            nxp_t, nyp_t, nzp_t, Int32(0), run_state.shared_ct_pos_meta, run_state.shared_ct_pos_values, first_b.B0x_face, first_b.B0_cell, first_b.ϕ, (false, false, false),
            (first_b.B0_cell === nothing && first_b.B0x_face === nothing) ? run_state.shared_Fvx : nothing, false;
            nxp=nxp_t, nyp=nyp_t, nzp=nzp_t, verbose=_verbose)
        cfg_recon_i = auto_tune_kernel("CTMHD_hlld_i", ct_mhd_hlld_flux_i_kernel!,
            run_state.shared_Fx, run_state.shared_Fvx, run_state.shared_Fx, run_state.shared_rho_sum_x,
            hAreai_t, hnxi_t, hnyi_t, hnzi_t,
            nxp_t, nyp_t, nzp_t, ch_glm, Int32(0), run_state.shared_ct_pos_meta,
            first_b.B0x_face, first_b.B0_cell, first_b.ϕ,
            weno7_cache_on ? run_state.cache_i : nothing,
            weno7_cache_on ? first_b.Vol : nothing,
            weno7_cache_on ? tune_dt : zero(FT),
            (false, false, false), false, hlld_pg_t,
            run_state.shared_em_x;
            nxp=nxp_t, nyp=nyp_t, nzp=nzp_t, verbose=_verbose)
        cfg_state_left_j = auto_tune_kernel("CTMHD_charL_j", ct_mhd_characteristic_reconstruct_left_j_kernel!,
            first_b.Q, run_state.shared_Fy,
            first_b.Areaj, first_b.nxj, first_b.nyj, first_b.nzj, first_b.By_face,
            nxp_t, nyp_t, nzp_t, Int32(0), run_state.shared_ct_pos_meta, run_state.shared_ct_pos_values, first_b.B0y_face, first_b.B0_cell, first_b.ϕ, (false, false, false),
            (first_b.B0_cell === nothing && first_b.B0y_face === nothing) ? run_state.shared_Fvy : nothing, false;
            nxp=nxp_t, nyp=nyp_t, nzp=nzp_t, verbose=_verbose)
        cfg_state_right_j = auto_tune_kernel("CTMHD_charR_j", ct_mhd_characteristic_reconstruct_right_j_kernel!,
            first_b.Q, run_state.shared_Fvy,
            first_b.Areaj, first_b.nxj, first_b.nyj, first_b.nzj, first_b.By_face,
            nxp_t, nyp_t, nzp_t, Int32(0), run_state.shared_ct_pos_meta, run_state.shared_ct_pos_values, first_b.B0y_face, first_b.B0_cell, first_b.ϕ, (false, false, false),
            (first_b.B0_cell === nothing && first_b.B0y_face === nothing) ? run_state.shared_Fvy : nothing, false;
            nxp=nxp_t, nyp=nyp_t, nzp=nzp_t, verbose=_verbose)
        cfg_recon_j = auto_tune_kernel("CTMHD_hlld_j", ct_mhd_hlld_flux_j_kernel!,
            run_state.shared_Fy, run_state.shared_Fvy, run_state.shared_Fy, run_state.shared_rho_sum_y,
            hAreaj_t, hnxj_t, hnyj_t, hnzj_t,
            nxp_t, nyp_t, nzp_t, ch_glm, Int32(0), run_state.shared_ct_pos_meta,
            first_b.B0y_face, first_b.B0_cell, first_b.ϕ,
            weno7_cache_on ? run_state.cache_j : nothing,
            weno7_cache_on ? first_b.Vol : nothing,
            weno7_cache_on ? tune_dt : zero(FT),
            (false, false, false), false, hlld_pg_t,
            run_state.shared_em_y;
            nxp=nxp_t, nyp=nyp_t, nzp=nzp_t, verbose=_verbose)
        cfg_state_left_k = auto_tune_kernel("CTMHD_charL_k", ct_mhd_characteristic_reconstruct_left_k_kernel!,
            first_b.Q, run_state.shared_Fz,
            first_b.Areak, first_b.nxk, first_b.nyk, first_b.nzk, first_b.Bz_face,
            nxp_t, nyp_t, nzp_t, Int32(0), run_state.shared_ct_pos_meta, run_state.shared_ct_pos_values, first_b.B0z_face, first_b.B0_cell, first_b.ϕ, (false, false, false),
            (first_b.B0_cell === nothing && first_b.B0z_face === nothing) ? run_state.shared_Fvz : nothing, false;
            nxp=nxp_t, nyp=nyp_t, nzp=nzp_t, verbose=_verbose)
        cfg_state_right_k = auto_tune_kernel("CTMHD_charR_k", ct_mhd_characteristic_reconstruct_right_k_kernel!,
            first_b.Q, run_state.shared_Fvz,
            first_b.Areak, first_b.nxk, first_b.nyk, first_b.nzk, first_b.Bz_face,
            nxp_t, nyp_t, nzp_t, Int32(0), run_state.shared_ct_pos_meta, run_state.shared_ct_pos_values, first_b.B0z_face, first_b.B0_cell, first_b.ϕ, (false, false, false),
            (first_b.B0_cell === nothing && first_b.B0z_face === nothing) ? run_state.shared_Fvz : nothing, false;
            nxp=nxp_t, nyp=nyp_t, nzp=nzp_t, verbose=_verbose)
        cfg_recon_k = auto_tune_kernel("CTMHD_hlld_k", ct_mhd_hlld_flux_k_kernel!,
            run_state.shared_Fz, run_state.shared_Fvz, run_state.shared_Fz, run_state.shared_rho_sum_z,
            hAreak_t, hnxk_t, hnyk_t, hnzk_t,
            nxp_t, nyp_t, nzp_t, ch_glm, Int32(0), run_state.shared_ct_pos_meta,
            first_b.B0z_face, first_b.B0_cell, first_b.ϕ,
            weno7_cache_on ? run_state.cache_k : nothing,
            weno7_cache_on ? first_b.Vol : nothing,
            weno7_cache_on ? tune_dt : zero(FT),
            (false, false, false), false, hlld_pg_t,
            run_state.shared_em_z;
            nxp=nxp_t, nyp=nyp_t, nzp=nzp_t, verbose=_verbose)
        push!(tune_configs,
            cfg_state_left_i, cfg_state_right_i,
            cfg_state_left_j, cfg_state_right_j,
            cfg_state_left_k, cfg_state_right_k)
        need_weno7_i = false
        need_weno7_j = false
        need_weno7_k = false
        if weno7_cache_on
            face_bc_t = run_state.mesh.face_bc
            block_nprocs_t = run_state.mesh.Block_Nprocs
            if face_bc_t === nothing || block_nprocs_t === nothing || !@isdefined(BC_PERIODIC)
                need_weno7_i = true
                need_weno7_j = true
                need_weno7_k = true
            else
                for (bid_t, b_t) in run_state.blocks
                    lp_t = isdefined(@__MODULE__, :ct_local_periodic_directions) ?
                        ct_local_periodic_directions(bid_t, face_bc_t, block_nprocs_t, BC_PERIODIC) :
                        ntuple(axis -> block_nprocs_t[bid_t + 1][axis] == 1 &&
                            get(face_bc_t, (bid_t, 2axis - 1), Int32(-1)) == BC_PERIODIC &&
                            get(face_bc_t, (bid_t, 2axis), Int32(-1)) == BC_PERIODIC, Val(3))
                    need_weno7_i |= !(b_t.B0_cell === nothing && b_t.B0x_face === nothing && lp_t[2] && lp_t[3])
                    need_weno7_j |= !(b_t.B0_cell === nothing && b_t.B0y_face === nothing && lp_t[1] && lp_t[3])
                    need_weno7_k |= !(b_t.B0_cell === nothing && b_t.B0z_face === nothing && lp_t[1] && lp_t[2])
                end
            end
        end
        cfg_weno_i = nothing
        cfg_weno_j = nothing
        cfg_weno_k = nothing
        if need_weno7_i
            cfg_weno_i = auto_tune_kernel("CTMHD_weno7_i", ct_mhd_characteristic_weno7_cache_i_kernel!,
                first_b.Q, run_state.cache_i, first_b.Areai, first_b.nxi, first_b.nyi, first_b.nzi,
                first_b.Bx_face, first_b.Vol, nxp_t, nyp_t, nzp_t, ch_glm, tune_dt, Int32(0),
                first_b.B0x_face, first_b.B0_cell, run_state.shared_ct_pos_meta, first_b.ϕ,
                run_state.shared_Fx, run_state.shared_rho_sum_x, (false, false, false), true, false;
                nxp=nxp_t, nyp=nyp_t, nzp=nzp_t, verbose=_verbose)
            push!(tune_configs, cfg_weno_i)
        end
        if need_weno7_j
            cfg_weno_j = auto_tune_kernel("CTMHD_weno7_j", ct_mhd_characteristic_weno7_cache_j_kernel!,
                first_b.Q, run_state.cache_j, first_b.Areaj, first_b.nxj, first_b.nyj, first_b.nzj,
                first_b.By_face, first_b.Vol, nxp_t, nyp_t, nzp_t, ch_glm, tune_dt, Int32(0),
                first_b.B0y_face, first_b.B0_cell, run_state.shared_ct_pos_meta, first_b.ϕ,
                run_state.shared_Fy, run_state.shared_rho_sum_y, (false, false, false), true, false;
                nxp=nxp_t, nyp=nyp_t, nzp=nzp_t, verbose=_verbose)
            push!(tune_configs, cfg_weno_j)
        end
        if need_weno7_k
            cfg_weno_k = auto_tune_kernel("CTMHD_weno7_k", ct_mhd_characteristic_weno7_cache_k_kernel!,
                first_b.Q, run_state.cache_k, first_b.Areak, first_b.nxk, first_b.nyk, first_b.nzk,
                first_b.Bz_face, first_b.Vol, nxp_t, nyp_t, nzp_t, ch_glm, tune_dt, Int32(0),
                first_b.B0z_face, first_b.B0_cell, run_state.shared_ct_pos_meta, first_b.ϕ,
                run_state.shared_Fz, run_state.shared_rho_sum_z, (false, false, false), true, false;
                nxp=nxp_t, nyp=nyp_t, nzp=nzp_t, verbose=_verbose)
            push!(tune_configs, cfg_weno_k)
        end
    elseif reconstruction == RECONSTRUCTION_EIGEN
        use_linear_1d = !(@isdefined(USE_CPU) && USE_CPU)
        th_lin = Int32(STRUCTURED_FLUX_TANGENTIAL_HALO)
        one_th = (Int32(1), Int32(1), Int32(1))
        _, _, ei0, ej0, ek0, edx_i, edy_i, edz_i = use_linear_1d ?
            _structured_face_linear_launch(nxp_t, nyp_t, nzp_t, th_lin, one_th, Val(1)) :
            (one_th, one_th, Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0))
        _, _, ji0, jj0, jk0, edx_j, edy_j, edz_j = use_linear_1d ?
            _structured_face_linear_launch(nxp_t, nyp_t, nzp_t, th_lin, one_th, Val(2)) :
            (one_th, one_th, Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0))
        _, _, ki0, kj0, kk0, edx_k, edy_k, edz_k = use_linear_1d ?
            _structured_face_linear_launch(nxp_t, nyp_t, nzp_t, th_lin, one_th, Val(3)) :
            (one_th, one_th, Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0))
        pg_t = _structured_point6_geom_would_cache(first_b) ? Val(true) : Val(false)
        cfg_smooth_i = auto_tune_kernel("Eigen_smooth_i", Eigen_reconstruct_smooth_i,
            first_b.Q, first_b.U, first_b.ϕ, run_state.shared_Fx, first_b.Areai,
            first_b.nxi, first_b.nyi, first_b.nzi, nxp_t, nyp_t, nzp_t,
            first_b.stencil_i, first_b.Δstencil_i, first_b.lin_phi_i,
            first_b.stencil_R_i, first_b.Δstencil_R_i, ch_glm, Int32(0),
            ei0, ej0, ek0, edx_i, edy_i, edz_i, pg_t;
            nxp=use_linear_1d ? Int(edx_i) : nxp_t,
            nyp=use_linear_1d ? Int(edy_i) : nyp_t,
            nzp=use_linear_1d ? Int(edz_i) : nzp_t,
            verbose=_verbose, linear_1d=use_linear_1d)
        cfg_smooth_j = auto_tune_kernel("Eigen_smooth_j", Eigen_reconstruct_smooth_j,
            first_b.Q, first_b.U, first_b.ϕ, run_state.shared_Fy, first_b.Areaj,
            first_b.nxj, first_b.nyj, first_b.nzj, nxp_t, nyp_t, nzp_t,
            first_b.stencil_j, first_b.Δstencil_j, first_b.lin_phi_j,
            first_b.stencil_R_j, first_b.Δstencil_R_j, ch_glm, Int32(0),
            ji0, jj0, jk0, edx_j, edy_j, edz_j, pg_t;
            nxp=use_linear_1d ? Int(edx_j) : nxp_t,
            nyp=use_linear_1d ? Int(edy_j) : nyp_t,
            nzp=use_linear_1d ? Int(edz_j) : nzp_t,
            verbose=_verbose, linear_1d=use_linear_1d)
        cfg_smooth_k = auto_tune_kernel("Eigen_smooth_k", Eigen_reconstruct_smooth_k,
            first_b.Q, first_b.U, first_b.ϕ, run_state.shared_Fz, first_b.Areak,
            first_b.nxk, first_b.nyk, first_b.nzk, nxp_t, nyp_t, nzp_t,
            first_b.stencil_k, first_b.Δstencil_k, first_b.lin_phi_k,
            first_b.stencil_R_k, first_b.Δstencil_R_k, ch_glm, Int32(0),
            ki0, kj0, kk0, edx_k, edy_k, edz_k, pg_t;
            nxp=use_linear_1d ? Int(edx_k) : nxp_t,
            nyp=use_linear_1d ? Int(edy_k) : nyp_t,
            nzp=use_linear_1d ? Int(edz_k) : nzp_t,
            verbose=_verbose, linear_1d=use_linear_1d)
        cfg_shock_i = auto_tune_kernel("Eigen_shock_i", Eigen_reconstruct_shock_i,
            first_b.Q, first_b.U, first_b.ϕ, first_b.Areai, run_state.shared_Fx, first_b.Areai,
            first_b.nxi, first_b.nyi, first_b.nzi, nxp_t, nyp_t, nzp_t,
            first_b.lin_phi_i, ch_glm, Int32(0),
            ei0, ej0, ek0, edx_i, edy_i, edz_i, pg_t;
            nxp=use_linear_1d ? Int(edx_i) : nxp_t,
            nyp=use_linear_1d ? Int(edy_i) : nyp_t,
            nzp=use_linear_1d ? Int(edz_i) : nzp_t,
            verbose=_verbose, linear_1d=use_linear_1d)
        cfg_shock_j = auto_tune_kernel("Eigen_shock_j", Eigen_reconstruct_shock_j,
            first_b.Q, first_b.U, first_b.ϕ, first_b.Areaj, run_state.shared_Fy, first_b.Areaj,
            first_b.nxj, first_b.nyj, first_b.nzj, nxp_t, nyp_t, nzp_t,
            first_b.lin_phi_j, ch_glm, Int32(0),
            ji0, jj0, jk0, edx_j, edy_j, edz_j, pg_t;
            nxp=use_linear_1d ? Int(edx_j) : nxp_t,
            nyp=use_linear_1d ? Int(edy_j) : nyp_t,
            nzp=use_linear_1d ? Int(edz_j) : nzp_t,
            verbose=_verbose, linear_1d=use_linear_1d)
        cfg_shock_k = auto_tune_kernel("Eigen_shock_k", Eigen_reconstruct_shock_k,
            first_b.Q, first_b.U, first_b.ϕ, first_b.Areak, run_state.shared_Fz, first_b.Areak,
            first_b.nxk, first_b.nyk, first_b.nzk, nxp_t, nyp_t, nzp_t,
            first_b.lin_phi_k, ch_glm, Int32(0),
            ki0, kj0, kk0, edx_k, edy_k, edz_k, pg_t;
            nxp=use_linear_1d ? Int(edx_k) : nxp_t,
            nyp=use_linear_1d ? Int(edy_k) : nyp_t,
            nzp=use_linear_1d ? Int(edz_k) : nzp_t,
            verbose=_verbose, linear_1d=use_linear_1d)
        cfg_recon_i = cfg_smooth_i
        cfg_recon_j = cfg_smooth_j
        cfg_recon_k = cfg_smooth_k
        push!(tune_configs, cfg_shock_i, cfg_shock_j, cfg_shock_k)
    elseif reconstruction == RECONSTRUCTION_PRIMITIVE
        cfg_recon_i = auto_tune_kernel("Prim_recon_i", Prim_reconstruct_i,
            first_b.Q, first_b.U, first_b.ϕ, first_b.Areai,
            run_state.shared_Fx, run_state.shared_rho_sum_x, first_b.Areai,
            first_b.nxi, first_b.nyi, first_b.nzi, nxp_t, nyp_t, nzp_t,
            first_b.stencil_i, first_b.Δstencil_i, first_b.lin_phi_i,
            first_b.stencil_R_i, first_b.Δstencil_R_i, ch_glm, Int32(0),
            ct_mode ? first_b.Bx_face : first_b.ϕ,
            run_state.cache_i, first_b.Vol, run_state.current_dt,
            Int32(1), run_state.shared_ct_pos_meta, run_state.shared_ct_pos_values,
            first_b.B0x_face, first_b.B0_cell,
            run_state.shared_em_x, run_state.shared_producer_flux_x,
            first_b.rho_e_aux, nothing, 0, 0, 0;
            nxp=nxp_t, nyp=nyp_t, nzp=nzp_t, verbose=_verbose)
        cfg_recon_j = auto_tune_kernel("Prim_recon_j", Prim_reconstruct_j,
            first_b.Q, first_b.U, first_b.ϕ, first_b.Areaj,
            run_state.shared_Fy, run_state.shared_rho_sum_y, first_b.Areaj,
            first_b.nxj, first_b.nyj, first_b.nzj, nxp_t, nyp_t, nzp_t,
            first_b.stencil_j, first_b.Δstencil_j, first_b.lin_phi_j,
            first_b.stencil_R_j, first_b.Δstencil_R_j, ch_glm, Int32(0),
            ct_mode ? first_b.By_face : first_b.ϕ,
            run_state.cache_j, first_b.Vol, run_state.current_dt,
            Int32(1), run_state.shared_ct_pos_meta, run_state.shared_ct_pos_values,
            first_b.B0y_face, first_b.B0_cell,
            run_state.shared_em_y, run_state.shared_producer_flux_y,
            first_b.rho_e_aux, nothing, 0, 0, 0;
            nxp=nxp_t, nyp=nyp_t, nzp=nzp_t, verbose=_verbose)
        cfg_recon_k = auto_tune_kernel("Prim_recon_k", Prim_reconstruct_k,
            first_b.Q, first_b.U, first_b.ϕ, first_b.Areak,
            run_state.shared_Fz, run_state.shared_rho_sum_z, first_b.Areak,
            first_b.nxk, first_b.nyk, first_b.nzk, nxp_t, nyp_t, nzp_t,
            first_b.stencil_k, first_b.Δstencil_k, first_b.lin_phi_k,
            first_b.stencil_R_k, first_b.Δstencil_R_k, ch_glm, Int32(0),
            ct_mode ? first_b.Bz_face : first_b.ϕ,
            run_state.cache_k, first_b.Vol, run_state.current_dt,
            Int32(1), run_state.shared_ct_pos_meta, run_state.shared_ct_pos_values,
            first_b.B0z_face, first_b.B0_cell,
            run_state.shared_em_z, run_state.shared_producer_flux_z,
            first_b.rho_e_aux, nothing, 0, 0, 0;
            nxp=nxp_t, nyp=nyp_t, nzp=nzp_t, verbose=_verbose)
    else
        cfg_recon_i = auto_tune_kernel("Conser_recon_i", Conser_reconstruct_i,
            first_b.Q, first_b.U, first_b.ϕ, first_b.Areai,
            run_state.shared_Fx, run_state.shared_rho_sum_x, first_b.Areai,
            first_b.nxi, first_b.nyi, first_b.nzi, nxp_t, nyp_t, nzp_t,
            first_b.stencil_i, first_b.Δstencil_i, first_b.lin_phi_i,
            first_b.stencil_R_i, first_b.Δstencil_R_i, ch_glm, Int32(0),
            ct_mode ? first_b.Bx_face : first_b.ϕ,
            run_state.cache_i, first_b.Vol, run_state.current_dt,
            Int32(1), run_state.shared_ct_pos_meta, run_state.shared_ct_pos_values,
            first_b.B0x_face, first_b.B0_cell,
            run_state.shared_em_x, run_state.shared_producer_flux_x,
            first_b.rho_e_aux, nothing, 0, 0, 0;
            nxp=nxp_t, nyp=nyp_t, nzp=nzp_t, verbose=_verbose)
        cfg_recon_j = auto_tune_kernel("Conser_recon_j", Conser_reconstruct_j,
            first_b.Q, first_b.U, first_b.ϕ, first_b.Areaj,
            run_state.shared_Fy, run_state.shared_rho_sum_y, first_b.Areaj,
            first_b.nxj, first_b.nyj, first_b.nzj, nxp_t, nyp_t, nzp_t,
            first_b.stencil_j, first_b.Δstencil_j, first_b.lin_phi_j,
            first_b.stencil_R_j, first_b.Δstencil_R_j, ch_glm, Int32(0),
            ct_mode ? first_b.By_face : first_b.ϕ,
            run_state.cache_j, first_b.Vol, run_state.current_dt,
            Int32(1), run_state.shared_ct_pos_meta, run_state.shared_ct_pos_values,
            first_b.B0y_face, first_b.B0_cell,
            run_state.shared_em_y, run_state.shared_producer_flux_y,
            first_b.rho_e_aux, nothing, 0, 0, 0;
            nxp=nxp_t, nyp=nyp_t, nzp=nzp_t, verbose=_verbose)
        cfg_recon_k = auto_tune_kernel("Conser_recon_k", Conser_reconstruct_k,
            first_b.Q, first_b.U, first_b.ϕ, first_b.Areak,
            run_state.shared_Fz, run_state.shared_rho_sum_z, first_b.Areak,
            first_b.nxk, first_b.nyk, first_b.nzk, nxp_t, nyp_t, nzp_t,
            first_b.stencil_k, first_b.Δstencil_k, first_b.lin_phi_k,
            first_b.stencil_R_k, first_b.Δstencil_R_k, ch_glm, Int32(0),
            ct_mode ? first_b.Bz_face : first_b.ϕ,
            run_state.cache_k, first_b.Vol, run_state.current_dt,
            Int32(1), run_state.shared_ct_pos_meta, run_state.shared_ct_pos_values,
            first_b.B0z_face, first_b.B0_cell,
            run_state.shared_em_z, run_state.shared_producer_flux_z,
            first_b.rho_e_aux, nothing, 0, 0, 0;
            nxp=nxp_t, nyp=nyp_t, nzp=nzp_t, verbose=_verbose)
    end
    push!(tune_configs, cfg_recon_i)
    push!(tune_configs, cfg_recon_j)
    push!(tune_configs, cfg_recon_k)
    if reconstruction == RECONSTRUCTION_EIGEN && equation_type == :MHD && ct_mode
        run_state.threads_recon_i = cfg_weno_i === nothing ?
            _cap_shared_threads(cfg_recon_i, cfg_state_left_i, cfg_state_right_i) :
            _cap_shared_threads(cfg_recon_i, cfg_state_left_i, cfg_state_right_i, cfg_weno_i)
        run_state.threads_recon_j = cfg_weno_j === nothing ?
            _cap_shared_threads(cfg_recon_j, cfg_state_left_j, cfg_state_right_j) :
            _cap_shared_threads(cfg_recon_j, cfg_state_left_j, cfg_state_right_j, cfg_weno_j)
        run_state.threads_recon_k = cfg_weno_k === nothing ?
            _cap_shared_threads(cfg_recon_k, cfg_state_left_k, cfg_state_right_k) :
            _cap_shared_threads(cfg_recon_k, cfg_state_left_k, cfg_state_right_k, cfg_weno_k)
    elseif reconstruction == RECONSTRUCTION_EIGEN
        run_state.threads_recon_i = _cap_shared_threads(cfg_smooth_i, cfg_shock_i)
        run_state.threads_recon_j = _cap_shared_threads(cfg_smooth_j, cfg_shock_j)
        run_state.threads_recon_k = _cap_shared_threads(cfg_smooth_k, cfg_shock_k)
    else
        run_state.threads_recon_i = cfg_recon_i.threads
        run_state.threads_recon_j = cfg_recon_j.threads
        run_state.threads_recon_k = cfg_recon_k.threads
    end

    # Viscous flux kernels →per-direction
    @static if !@isdefined(ENABLE_VISCOUS_MODULE) || ENABLE_VISCOUS_MODULE || !@isdefined(ENABLE_RESISTIVE_MODULE) || ENABLE_RESISTIVE_MODULE
    if viscous || (equation_type == :MHD && resistive)
        zero_tw = ntuple(_ -> zero(FT), Val(6))
        use_visc_linear = !(@isdefined(USE_CPU) && USE_CPU)
        vh_t = @static if ct_mode; Int32(1); else; Int32(0); end
        one_vth = (Int32(1), Int32(1), Int32(1))
        _, _, vi0, vj0, vk0, vdx_i, vdy_i, vdz_i = use_visc_linear ?
            _structured_face_linear_launch(nxp_t, nyp_t, nzp_t, vh_t, one_vth, Val(1)) :
            (one_vth, one_vth, Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0))
        _, _, wi0, wj0, wk0, vdx_j, vdy_j, vdz_j = use_visc_linear ?
            _structured_face_linear_launch(nxp_t, nyp_t, nzp_t, vh_t, one_vth, Val(2)) :
            (one_vth, one_vth, Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0))
        _, _, zi0, zj0, zk0, vdx_k, vdy_k, vdz_k = use_visc_linear ?
            _structured_face_linear_launch(nxp_t, nyp_t, nzp_t, vh_t, one_vth, Val(3)) :
            (one_vth, one_vth, Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0))
        gg_buf_tune = @static if @isdefined(gg_blend) && gg_blend > zero(FT) && viscous
            nx_g_t = Int(nxp_t) + 2; ny_g_t = Int(nyp_t) + 2; nz_g_t = Int(nzp_t) + 2
            buf_t = _viscous_gg_workspace_buffer(first_b.Q, nx_g_t, ny_g_t, nz_g_t)
            if buf_t !== nothing
                cfg_visc_gg = auto_tune_kernel("visc_gg", viscous_gg_cell_grad_kernel!,
                    buf_t, first_b.Q, first_b.Areai, first_b.Areaj, first_b.Areak,
                    first_b.nxi, first_b.nyi, first_b.nzi,
                    first_b.nxj, first_b.nyj, first_b.nzj,
                    first_b.nxk, first_b.nyk, first_b.nzk,
                    first_b.Vol, Int32(nxp_t), Int32(nyp_t), Int32(nzp_t);
                    nxp=use_visc_linear ? nx_g_t : nxp_t,
                    nyp=use_visc_linear ? ny_g_t : nyp_t,
                    nzp=use_visc_linear ? nz_g_t : nzp_t,
                    verbose=_verbose, linear_1d=use_visc_linear)
                push!(tune_configs, cfg_visc_gg)
            end
            buf_t
        else
            nothing
        end
        all_full_gg = @static if !ct_mode && @isdefined(gg_blend) && gg_blend == one(FT) &&
                                 !(equation_type == :MHD && resistive) && viscous
            !any(first_b.is_interblock) || (nxp_t > 4 && nyp_t > 4 && nzp_t > 4)
        else
            false
        end
        gg_flag_val = all_full_gg ? Val(true) : Val(false)
        geom_flags_tune = @static if !ct_mode && !(equation_type == :MHD && resistive) && viscous
            _block_viscous_geom_flags(first_b)
        else
            (ortho_ij=false, ortho_ik=false, ortho_jk=false, unif_i=false, unif_j=false, unif_k=false,
             i_ortho_j=false, i_ortho_k=false, i_in_ortho_j=false, i_in_ortho_k=false, unif_i_in=false,
             j_ortho_i=false, j_ortho_k=false, k_ortho_i=false, k_ortho_j=false)
        end
        i_in_fast_tune = !(geom_flags_tune.i_ortho_j && geom_flags_tune.i_ortho_k && geom_flags_tune.unif_i) &&
                         geom_flags_tune.i_in_ortho_j && geom_flags_tune.i_in_ortho_k && geom_flags_tune.unif_i_in &&
                         Int(nxp_t) >= 7
        ortho_i_val = i_in_fast_tune ? Val(true) : _viscous_ortho_val(geom_flags_tune.i_ortho_j, geom_flags_tune.i_ortho_k)
        ortho_j_val = _viscous_ortho_val(geom_flags_tune.j_ortho_i, geom_flags_tune.j_ortho_k)
        ortho_k_val = _viscous_ortho_val(geom_flags_tune.k_ortho_i, geom_flags_tune.k_ortho_j)
        unif_i_val = (i_in_fast_tune || geom_flags_tune.unif_i) ? Val(true) : Val(false)
        unif_j_val = geom_flags_tune.unif_j ? Val(true) : Val(false)
        unif_k_val = geom_flags_tune.unif_k ? Val(true) : Val(false)
        can_vcache = all_full_gg && gg_buf_tune !== nothing && isdefined(@__MODULE__, :_viscous_metric_cache_get)
        vc_i = (can_vcache && !i_in_fast_tune) ? _viscous_metric_cache_get(first_b, zero_tw, ortho_i_val, unif_i_val, Val(1)) : nothing
        vc_j = can_vcache ? _viscous_metric_cache_get(first_b, zero_tw, ortho_j_val, unif_j_val, Val(2)) : nothing
        vc_k = can_vcache ? _viscous_metric_cache_get(first_b, zero_tw, ortho_k_val, unif_k_val, Val(3)) : nothing
        if _verbose
            md = isdefined(@__MODULE__, :_block_viscous_geom_max_dots) ?
                _block_viscous_geom_max_dots(first_b) : (0.0, 0.0, 0.0)
            _vc_tag(v) = v === nothing ? "off" : (size(v, 1) == 1 ? "2d($(size(v,4)))" : "3d($(size(v,4)))")
            @printf("  VISC_GEOM_FLAGS bid=%d ortho=(ij=%s,ik=%s,jk=%s) i_in=(%s,%s,u=%s) j_o=(%s,%s) k_o=(%s,%s) unif=(%s,%s,%s) max_dot=(%.2e,%.2e,%.2e) vcache=(i=%s,j=%s,k=%s)\n",
                    first_b.id,
                    string(geom_flags_tune.ortho_ij), string(geom_flags_tune.ortho_ik), string(geom_flags_tune.ortho_jk),
                    string(geom_flags_tune.i_in_ortho_j), string(geom_flags_tune.i_in_ortho_k), string(geom_flags_tune.unif_i_in),
                    string(geom_flags_tune.j_ortho_i), string(geom_flags_tune.j_ortho_k),
                    string(geom_flags_tune.k_ortho_i), string(geom_flags_tune.k_ortho_j),
                    string(geom_flags_tune.unif_i), string(geom_flags_tune.unif_j), string(geom_flags_tune.unif_k),
                    md[1], md[2], md[3], _vc_tag(vc_i), _vc_tag(vc_j), _vc_tag(vc_k))
        end
        cfg_visc_i = if vc_i !== nothing
            auto_tune_kernel("visc_i_c", viscous_flux_cached_dir_kernel!,
                first_b.Q, run_state.shared_Fvx, first_b.Areai,
                first_b.nxi, first_b.nyi, first_b.nzi, vc_i, gg_buf_tune,
                Int32(nxp_t), Int32(nyp_t), Int32(nzp_t), zero(FT), zero(FT),
                vi0, vj0, vk0, vdx_i, vdy_i, vdz_i,
                Val(1), _viscous_ortho_t1_val(ortho_i_val), _viscous_ortho_t2_val(ortho_i_val);
                nxp=use_visc_linear ? Int(vdx_i) : nxp_t,
                nyp=use_visc_linear ? Int(vdy_i) : nyp_t,
                nzp=use_visc_linear ? Int(vdz_i) : nzp_t,
                verbose=_verbose, linear_1d=use_visc_linear)
        else
            auto_tune_kernel("visc_i", viscous_flux_i,
                first_b.Q, run_state.shared_Fvx, first_b.Areai, first_b.Areaj, first_b.Areak,
                first_b.nxi, first_b.nyi, first_b.nzi,
                first_b.nxj, first_b.nyj, first_b.nzj,
                first_b.nxk, first_b.nyk, first_b.nzk,
                first_b.Vol, nxp_t, nyp_t, nzp_t, first_b.is_interblock, false,
                first_b.B0_cell, zero_tw, vi0, vj0, vk0,
                gg_buf_tune, vdx_i, vdy_i, vdz_i, gg_flag_val, ortho_i_val, unif_i_val;
                nxp=use_visc_linear ? Int(vdx_i) : nxp_t,
                nyp=use_visc_linear ? Int(vdy_i) : nyp_t,
                nzp=use_visc_linear ? Int(vdz_i) : nzp_t,
                verbose=_verbose, linear_1d=use_visc_linear)
        end
        cfg_visc_j = if vc_j !== nothing
            auto_tune_kernel("visc_j_c", viscous_flux_cached_dir_kernel!,
                first_b.Q, run_state.shared_Fvy, first_b.Areaj,
                first_b.nxj, first_b.nyj, first_b.nzj, vc_j, gg_buf_tune,
                Int32(nxp_t), Int32(nyp_t), Int32(nzp_t), zero(FT), zero(FT),
                wi0, wj0, wk0, vdx_j, vdy_j, vdz_j,
                Val(2), _viscous_ortho_t1_val(ortho_j_val), _viscous_ortho_t2_val(ortho_j_val);
                nxp=use_visc_linear ? Int(vdx_j) : nxp_t,
                nyp=use_visc_linear ? Int(vdy_j) : nyp_t,
                nzp=use_visc_linear ? Int(vdz_j) : nzp_t,
                verbose=_verbose, linear_1d=use_visc_linear)
        else
            auto_tune_kernel("visc_j", viscous_flux_j,
                first_b.Q, run_state.shared_Fvy, first_b.Areai, first_b.Areaj, first_b.Areak,
                first_b.nxi, first_b.nyi, first_b.nzi,
                first_b.nxj, first_b.nyj, first_b.nzj,
                first_b.nxk, first_b.nyk, first_b.nzk,
                first_b.Vol, nxp_t, nyp_t, nzp_t, first_b.is_interblock, false,
                first_b.B0_cell, zero_tw, wi0, wj0, wk0,
                gg_buf_tune, vdx_j, vdy_j, vdz_j, gg_flag_val, ortho_j_val, unif_j_val;
                nxp=use_visc_linear ? Int(vdx_j) : nxp_t,
                nyp=use_visc_linear ? Int(vdy_j) : nyp_t,
                nzp=use_visc_linear ? Int(vdz_j) : nzp_t,
                verbose=_verbose, linear_1d=use_visc_linear)
        end
        cfg_visc_k = if vc_k !== nothing
            auto_tune_kernel("visc_k_c", viscous_flux_cached_dir_kernel!,
                first_b.Q, run_state.shared_Fvz, first_b.Areak,
                first_b.nxk, first_b.nyk, first_b.nzk, vc_k, gg_buf_tune,
                Int32(nxp_t), Int32(nyp_t), Int32(nzp_t), zero(FT), zero(FT),
                zi0, zj0, zk0, vdx_k, vdy_k, vdz_k,
                Val(3), _viscous_ortho_t1_val(ortho_k_val), _viscous_ortho_t2_val(ortho_k_val);
                nxp=use_visc_linear ? Int(vdx_k) : nxp_t,
                nyp=use_visc_linear ? Int(vdy_k) : nyp_t,
                nzp=use_visc_linear ? Int(vdz_k) : nzp_t,
                verbose=_verbose, linear_1d=use_visc_linear)
        else
            auto_tune_kernel("visc_k", viscous_flux_k,
                first_b.Q, run_state.shared_Fvz, first_b.Areai, first_b.Areaj, first_b.Areak,
                first_b.nxi, first_b.nyi, first_b.nzi,
                first_b.nxj, first_b.nyj, first_b.nzj,
                first_b.nxk, first_b.nyk, first_b.nzk,
                first_b.Vol, nxp_t, nyp_t, nzp_t, first_b.is_interblock, false,
                first_b.B0_cell, zero_tw, zi0, zj0, zk0,
                gg_buf_tune, vdx_k, vdy_k, vdz_k, gg_flag_val, ortho_k_val, unif_k_val;
                nxp=use_visc_linear ? Int(vdx_k) : nxp_t,
                nyp=use_visc_linear ? Int(vdy_k) : nyp_t,
                nzp=use_visc_linear ? Int(vdz_k) : nzp_t,
                verbose=_verbose, linear_1d=use_visc_linear)
        end
        push!(tune_configs, cfg_visc_i)
        push!(tune_configs, cfg_visc_j)
        push!(tune_configs, cfg_visc_k)
        run_state.threads_visc_i = cfg_visc_i.threads
        run_state.threads_visc_j = cfg_visc_j.threads
        run_state.threads_visc_k = cfg_visc_k.threads
    else
        run_state.threads_visc_i = run_state.threads_recon_i
        run_state.threads_visc_j = run_state.threads_recon_j
        run_state.threads_visc_k = run_state.threads_recon_k
    end
    else
        run_state.threads_visc_i = run_state.threads_recon_i
        run_state.threads_visc_j = run_state.threads_recon_j
        run_state.threads_visc_k = run_state.threads_recon_k
    end

    # Tune the sensor that the selected equation path actually launches.  The
    # CT categorical sensor has more live values than the legacy pressure-only
    # sensor; borrowing the latter's 512-thread launch can exceed the former's
    # device-specific kernel limit.
    @static if ct_troubled_mask_enabled
        cfg_shock = auto_tune_kernel(
            "ctTroubledSensor",ct_troubled_cell_sensor_kernel!,
            first_b.ϕ,first_b.Q,first_b.Vol,
            first_b.Areai,first_b.nxi,first_b.nyi,first_b.nzi,
            first_b.Areaj,first_b.nxj,first_b.nyj,first_b.nzj,
            first_b.Areak,first_b.nxk,first_b.nyk,first_b.nzk,
            nxp_t,nyp_t,nzp_t;
            nxp=nxp_t,nyp=nyp_t,nzp=nzp_t,verbose=_verbose,
        )
    else
        cfg_shock = auto_tune_kernel(
            "shockSensor",shockSensor,
            first_b.ϕ,first_b.Q,nxp_t,nyp_t,nzp_t;
            nxp=nxp_t,nyp=nyp_t,nzp=nzp_t,verbose=_verbose,
        )
    end
    push!(tune_configs, cfg_shock)

    cfg_c2p = auto_tune_kernel("c2Prim", c2Prim,
        first_b.U, first_b.Q, nxp_t, nyp_t, nzp_t;
        nxp=nxp_t, nyp=nyp_t, nzp=nzp_t, verbose=_verbose)
    push!(tune_configs, cfg_c2p)
    run_state.threads_light = _cap_shared_threads(cfg_shock, cfg_c2p)

    if run_state.world_rank == 0
        gpu_name = gpu_device_name()
        print_tune_report(tune_configs, gpu_name)
        println(">>> All blocks loaded and initialized. Starting time loop...")
        gpu_sync()
        if implicit
            if dual_time
                println(">>> Time advancement: IMPLICIT + variable-step BDF2 dual-time (CFL=$(implicit_CFL), sweeps=$(implicit_lusgs_sweeps), sub_iters=$(dual_time_sub_iters), tol=$(dual_time_tol), dt_growth_limit=$(run_state.bdf2_growth_limit))")
            else
                println(">>> Time advancement: IMPLICIT LU-SGS 1st-order (CFL=$(implicit_CFL), sweeps=$(implicit_lusgs_sweeps))")
            end
        else
            if adaptive_dt
                println(">>> Time advancement: EXPLICIT RK3 (adaptive_dt, CFL=$(CFL), LTS=$(LTS))")
            else
                println(">>> Time advancement: EXPLICIT RK3 (fixed dt=$(dt))")
            end
        end
    end

    # Initialize allocation-free NaN check buffer
    @static if !@isdefined(ENABLE_DIAGNOSTICS_MODULE) || ENABLE_DIAGNOSTICS_MODULE
        run_state.nan_flag_gpu = gpu_zeros(Int64, 2)
        run_state.nan_flag_cpu = zeros(Int64, 2)
    end
    return nothing
end
