function allocate_structured_flux_resources!(run_state::StructuredSolverState)
    validate_structured_capture_configuration(;
        split_closure=CT_SPLIT_ENERGY_CLOSURE,
        em=CT_EM_FLUX_CAPTURE, producer=CT_PRODUCER_FLUX_CAPTURE)
    # Global dimensions for flux buffers (max across all local blocks)
    run_state.max_nxp = maximum(b.Nx for (_, b) in run_state.blocks)
    run_state.max_nyp = maximum(b.Ny for (_, b) in run_state.blocks)
    run_state.max_nzp = maximum(b.Nz for (_, b) in run_state.blocks)

    # Point-flux storage uses the same compile-time tangential halo everywhere:
    # zero for legacy hydro/GLM, one for SG07 CT, two for POINT6 face averages.
    run_state._g = 2*Int(STRUCTURED_FLUX_TANGENTIAL_HALO)
    run_state.shared_Fx  = gpu_zeros(FT, run_state.max_nxp+1, run_state.max_nyp+run_state._g, run_state.max_nzp+run_state._g, Ncons)
    run_state.shared_Fy  = gpu_zeros(FT, run_state.max_nxp+run_state._g, run_state.max_nyp+1, run_state.max_nzp+run_state._g, Ncons)
    run_state.shared_Fz  = gpu_zeros(FT, run_state.max_nxp+run_state._g, run_state.max_nyp+run_state._g, run_state.max_nzp+1, Ncons)
    # Full diagnostic snapshots share the same applied flux mutations as the
    # algorithm's final capture. Disabled capture has no backing allocation.
    _em_capture(shape) = allocate_structured_em_capture(
        () -> gpu_zeros(FT, shape...);
        full_snapshots=@isdefined(CT_EM_PRODUCTION_CAPTURE_ENABLED) && CT_EM_PRODUCTION_CAPTURE_ENABLED)
    _em_xshape = (run_state.max_nxp+1, run_state.max_nyp+run_state._g, run_state.max_nzp+run_state._g)
    _em_yshape = (run_state.max_nxp+run_state._g, run_state.max_nyp+1, run_state.max_nzp+run_state._g)
    _em_zshape = (run_state.max_nxp+run_state._g, run_state.max_nyp+run_state._g, run_state.max_nzp+1)
    run_state.shared_em_x = CT_EM_FLUX_CAPTURE ? _em_capture(_em_xshape) : CTDisabledCapture()
    run_state.shared_em_y = CT_EM_FLUX_CAPTURE ? _em_capture(_em_yshape) : CTDisabledCapture()
    run_state.shared_em_z = CT_EM_FLUX_CAPTURE ? _em_capture(_em_zshape) : CTDisabledCapture()
    run_state.shared_em_scratch_x = CT_EM_FLUX_CAPTURE ? _em_capture(_em_xshape) : CTDisabledCapture()
    run_state.shared_em_scratch_y = CT_EM_FLUX_CAPTURE ? _em_capture(_em_yshape) : CTDisabledCapture()
    run_state.shared_em_scratch_z = CT_EM_FLUX_CAPTURE ? _em_capture(_em_zshape) : CTDisabledCapture()
    # PRODUCER_FLUX producer-native applied decomposition: four 9-component buffers per
    # direction, plus matching POINT6 scratch.  The fallback keeps capture-off
    # kernels allocation-compatible and inert.
    _producer_flux_xshape = (run_state.max_nxp+1, run_state.max_nyp+run_state._g, run_state.max_nzp+run_state._g, Ncons)
    _producer_flux_yshape = (run_state.max_nxp+run_state._g, run_state.max_nyp+1, run_state.max_nzp+run_state._g, Ncons)
    _producer_flux_zshape = (run_state.max_nxp+run_state._g, run_state.max_nyp+run_state._g, run_state.max_nzp+1, Ncons)
    _producer_flux_alloc(shape) = CT_PRODUCER_FLUX_CAPTURE ?
        ntuple(_ -> gpu_zeros(FT, shape...), 4) :
        ((!@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE) ?
            ntuple(_ -> gpu_zeros(FT, 1, 1, 1, Ncons), 4) : nothing)
    run_state.shared_producer_flux_x = _producer_flux_alloc(_producer_flux_xshape)
    run_state.shared_producer_flux_y = _producer_flux_alloc(_producer_flux_yshape)
    run_state.shared_producer_flux_z = _producer_flux_alloc(_producer_flux_zshape)
    run_state.shared_producer_flux_scratch_x = _producer_flux_alloc(_producer_flux_xshape)
    run_state.shared_producer_flux_scratch_y = _producer_flux_alloc(_producer_flux_yshape)
    run_state.shared_producer_flux_scratch_z = _producer_flux_alloc(_producer_flux_zshape)
    run_state.ct_stage_flux_captures = allocate_ct_stage_flux_captures(
        run_state.blocks, (run_state.shared_em_x,run_state.shared_em_y,run_state.shared_em_z),
        (run_state.shared_producer_flux_x,run_state.shared_producer_flux_y,run_state.shared_producer_flux_z);
        enabled=CT_SPLIT_ENERGY_CLOSURE,
    )
    @static if CT_SPLIT_ENERGY_CLOSURE
        run_state.split_face_before = Dict{Int,Any}()
        run_state.split_energy_rhs5 = Dict{Int,Any}()
        for (bid, b) in run_state.blocks
            b.Bx_face === nothing && continue
            run_state.split_face_before[bid] = (
                gpu_zeros(FT, size(b.Bx_face)...),
                gpu_zeros(FT, size(b.By_face)...),
                gpu_zeros(FT, size(b.Bz_face)...),
            )
            run_state.split_energy_rhs5[bid] = gpu_zeros(FT, size(b.Vol)...)
        end
    else
        run_state.split_face_before = nothing
        run_state.split_energy_rhs5 = nothing
    end
    return nothing
end

function allocate_structured_transport_resources!(run_state::StructuredSolverState)
    run_state.shared_rho_sum_x = ct_mode ? gpu_zeros(FT, run_state.max_nxp+1, run_state.max_nyp+run_state._g, run_state.max_nzp+run_state._g) : CTDisabledCapture()
    run_state.shared_rho_sum_y = ct_mode ? gpu_zeros(FT, run_state.max_nxp+run_state._g, run_state.max_nyp+1, run_state.max_nzp+run_state._g) : CTDisabledCapture()
    run_state.shared_rho_sum_z = ct_mode ? gpu_zeros(FT, run_state.max_nxp+run_state._g, run_state.max_nyp+run_state._g, run_state.max_nzp+1) : CTDisabledCapture()
    fv_dimensions = structured_fv_dimensions(run_state.max_nxp,run_state.max_nyp,run_state.max_nzp,Ncons,run_state._g,
        structured_fv_required(@__MODULE__))
    run_state.shared_Fvx = gpu_zeros(FT,fv_dimensions[1]...)
    run_state.shared_Fvy = gpu_zeros(FT,fv_dimensions[2]...)
    run_state.shared_Fvz = gpu_zeros(FT,fv_dimensions[3]...)
    run_state.shared_dU_forced = gpu_zeros(FT, run_state.max_nxp, run_state.max_nyp, run_state.max_nzp, Ncell_cons)
    if (!@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE) && (ct_mode || CT_POSITIVITY_DIAGNOSTICS)
        run_state.shared_ct_pos_meta = gpu_zeros(Int32, CT_POS_META_LEN)
        run_state.shared_ct_pos_values = gpu_zeros(FT, CT_POS_VALUE_LEN)
    else
        run_state.shared_ct_pos_meta = nothing
        run_state.shared_ct_pos_values = nothing
    end
    run_state.shared_positivity_count = gpu_zeros(Int32, 1)
    run_state.shared_shock_flag = gpu_zeros(Int32, 1)
    run_state.shared_shock_flag_host = zeros(Int32, 1)

    if ct_mode && ct_emf_scheme == CT_EMF_WENO7_SG07
        run_state.cache_i = gpu_zeros(FT, run_state.max_nxp+1, run_state.max_nyp+2NG, run_state.max_nzp+2NG, 4)
        run_state.cache_j = gpu_zeros(FT, run_state.max_nxp+2NG, run_state.max_nyp+1, run_state.max_nzp+2NG, 4)
        run_state.cache_k = gpu_zeros(FT, run_state.max_nxp+2NG, run_state.max_nyp+2NG, run_state.max_nzp+1, 4)
        run_state.point_scratch = gpu_zeros(
            FT, run_state.max_nxp+2NG+1, run_state.max_nyp+2NG+1, run_state.max_nzp+2NG+1,
        )
        run_state.weno7_fail_meta = gpu_zeros(Int32, 8)
        run_state.weno7_fail_value = gpu_zeros(FT, 1)
    else
        run_state.cache_i = nothing
        run_state.cache_j = nothing
        run_state.cache_k = nothing
        run_state.point_scratch = nothing
        run_state.weno7_fail_meta = nothing
        run_state.weno7_fail_value = nothing
    end

    # Cell-centered resistive E=eta*curl(B), including one layer around the
    # physical domain for the four-cell corner correction at boundary edges.
    if ct_mode && resistive
        _cce_sz = (run_state.max_nxp+2NG, run_state.max_nyp+2NG, run_state.max_nzp+2NG)
        run_state.shared_cc_ex = gpu_zeros(FT, _cce_sz...)
        run_state.shared_cc_ey = gpu_zeros(FT, _cce_sz...)
        run_state.shared_cc_ez = gpu_zeros(FT, _cce_sz...)
        # Q-like magnetic scratch for the sixth-order resistive operator.  In a
        # background-split run this is recovered directly from the authoritative
        # perturbation face fluxes.  Differentiating Q[B]-B0_cell instead can turn
        # independent POINT6/boundary representations into a large curl-free
        # numerical E field: CT then leaves B almost unchanged while the Poynting
        # flux spuriously transports energy.
        run_state.shared_resistive_q = gpu_zeros(FT, _cce_sz..., Nprim)
    else
        run_state.shared_cc_ex = nothing
        run_state.shared_cc_ey = nothing
        run_state.shared_cc_ez = nothing
        run_state.shared_resistive_q = nothing
    end

    run_state.resistive_edge_buffers = Dict{Int,Any}()
    @static if equation_type == :MHD && ct_mode &&
               (@isdefined(resistive) && resistive) &&
               (@isdefined(ct_resistive_main_explicit) && ct_resistive_main_explicit)
        for (bid, b) in run_state.blocks
            b.Bx_face === nothing && continue
            run_state.resistive_edge_buffers[bid] = (
                ex=gpu_zeros(FT, size(b.Ex_edge)...),
                ey=gpu_zeros(FT, size(b.Ey_edge)...),
                ez=gpu_zeros(FT, size(b.Ez_edge)...),
            )
        end
    end

    run_state.resistive_hodge_buffers = Dict{Int,Any}()
    @static if CT_RESISTIVE_HODGE_COMPATIBLE
        for (bid, b) in run_state.blocks
            b.Bx_face === nothing && continue
            run_state.resistive_hodge_buffers[bid] = (
                qx=gpu_zeros(FT, b.Nx + 2, b.Ny + 2, b.Nz + 2),
                qy=gpu_zeros(FT, b.Nx + 2, b.Ny + 2, b.Nz + 2),
                qz=gpu_zeros(FT, b.Nx + 2, b.Ny + 2, b.Nz + 2),
                gx=gpu_zeros(FT, b.Nx + 1, b.Ny + 2, b.Nz + 2),
                gy=gpu_zeros(FT, b.Nx + 2, b.Ny + 1, b.Nz + 2),
                gz=gpu_zeros(FT, b.Nx + 2, b.Ny + 2, b.Nz + 1),
                cell_vol=gpu_zeros(FT, b.Nx + 2, b.Ny + 2, b.Nz + 2),
            )
        end
    end

    run_state.rkl2_buffers = Dict{Int,Any}()
    @static if ct_resistive_rkl2_active
        for (bid, b) in run_state.blocks
            b.Bx_face === nothing && continue
            energy_size = (size(b.U,1), size(b.U,2), size(b.U,3))
            internal_size = (b.Nx,b.Ny,b.Nz)
            run_state.rkl2_buffers[bid] = (
                bx_previous2=gpu_zeros(FT, size(b.Bx_face)...),
                by_previous2=gpu_zeros(FT, size(b.By_face)...),
                bz_previous2=gpu_zeros(FT, size(b.Bz_face)...),
                bx_first=gpu_zeros(FT, size(b.Bx_face)...),
                by_first=gpu_zeros(FT, size(b.By_face)...),
                bz_first=gpu_zeros(FT, size(b.Bz_face)...),
                energy_previous2=gpu_zeros(FT, energy_size...),
                energy_first=gpu_zeros(FT, energy_size...),
                perturbation_base=b.E_pert === nothing ? nothing : similar(b.E_pert),
                joule_rate=gpu_zeros(FT, internal_size...),
                internal_current=gpu_zeros(FT, internal_size...),
                internal_base=gpu_zeros(FT, internal_size...),
                internal_previous2=gpu_zeros(FT, internal_size...),
                internal_first=gpu_zeros(FT, internal_size...),
                internal_padded=gpu_zeros(FT, energy_size...),
            )
        end
    end
    return nothing
end

function initialize_structured_task_resources!(run_state::StructuredSolverState)
    # Face CT data do not exist until the first U/Q ghost synchronization and
    # ct_init_face_b! have completed. Once ready, POINT6 owns both the physical
    # point state and the Q halo exchanged for characteristic reconstruction.
    run_state.ct_face_state_ready = Ref(false)
    run_state.structured_task_context = nothing
    run_state.runtime_scratch_dicts = Any[]
    assert_structured_taskgraph_only!()
    run_state.structured_task_gamma = FT(γ)
    run_state.structured_task_ct_active = equation_type == :MHD && ct_mode
    run_state.structured_task_sync_state = Ref{Any}(nothing)
    run_state.structured_rk_task_context = nothing
    run_state.structured_rk_task_state = Ref{Union{Nothing,RKStepState}}(nothing)
    # F2 migration scratch: rk_source writes only this per-block candidate;
    # rk_divergence is the sole callback that publishes back into b.U.
    run_state.structured_rk_source_buffers = Dict{Int,Any}()
    run_state.structured_source_energy_increments = Dict{Int,Any}()
    run_state.structured_source_internal_increments = Dict{Int,Any}()
    run_state.structured_split_source_buffers = Dict{Int,Any}()
    _cebl_main_blocks = isdefined(@__MODULE__, :_cebl_main_block_count) ?
        _cebl_main_block_count(length(run_state.Block_Nprocs)) : 5
    run_state.structured_rk_source_active = Dict(
        bid => structured_rk_source_enabled(
            test_case, flow_forcing, flow_forcing ? forcing_mode : 0,
            _rotating_frame_active &&
                isdefined((@__MODULE__), :Omega_x) && !iszero((@__MODULE__).Omega_x),
            isdefined((@__MODULE__), :cebl_forcing) && (@__MODULE__).cebl_forcing;
            fringe_active=_fringe_active && b.U_target_fringe !== nothing,
            trip_forcing=isdefined((@__MODULE__), :trip_forcing) && Bool((@__MODULE__).trip_forcing),
            block_id=bid,
            cebl_main_blocks=_cebl_main_blocks,
        ) for (bid, b) in run_state.blocks
    )
    run_state.structured_post_task_context = nothing
    run_state.structured_final_plot_task_context = nothing
    run_state.structured_post_task_state = Ref{Union{Nothing,PostStepState}}(nothing)
    run_state.structured_resistive_task_context = nothing
    run_state.structured_resistive_task_state = Ref{Union{Nothing,ResistiveStepState}}(nothing)
    run_state.structured_implicit_task_context = nothing
    run_state.structured_implicit_task_state = Ref{Union{Nothing,ImplicitStepState}}(nothing)
    run_state.structured_taskgraph_sync! = nothing
    run_state.ct_background_split_enabled =
        equation_type == :MHD && ct_mode &&
        isdefined((@__MODULE__), :external_magnetic_background_splitting) &&
        Bool((@__MODULE__).external_magnetic_background_splitting)
    run_state.ct_background_ready = Ref(false)
    run_state.ct_point6_temporal_anchors = Dict{Int,Any}()
    @static if ct_primitive_recovery == CT_PRIMITIVE_POINT6
        for (bid, payload) in run_state.restored_ct_point6_anchor_payloads
            anchor = similar(run_state.blocks[bid].Q)
            copyto!(anchor, GPUArray(FT.(payload)))
            run_state.ct_point6_temporal_anchors[bid] = anchor
        end
        isempty(run_state.restored_ct_point6_anchor_payloads) || gpu_sync()
    end
    return nothing
end
