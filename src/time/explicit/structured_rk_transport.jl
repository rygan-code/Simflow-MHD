# Original explicit RK face flux/averaging, diffusion and edge-EMF operations.
# Borrow the existing task owners/workspace. Shared flux lifetime and device
# completion, stage1 face-base and diagnostic read windows remain unchanged.

function compute_structured_rk_face_fluxes!(task, b, stage::Integer, bid::Integer, node)
    state = task.step
    fofc_cache = isdefined(@__MODULE__, :_ct_fofc_stage_cache_for) ?
        _ct_fofc_stage_cache_for(task) : nothing
    if fofc_cache !== nothing && _ct_fofc_can_reuse_flux(fofc_cache, state, stage, bid, node.metadata.phase)
        _ct_fofc_stage_cache_restore!(fofc_cache, task, bid)
        task.diagnostics._ct_point6_pressure_audit_node!(
            state, node, :unchanged_stage_input; bid=bid,
        )
        return nothing
    end
    current_dt_local = state[:current_dt]
    interface_trace_capture = nothing
    interface_trace_target_i = 0
    interface_trace_target_j = 0
    interface_trace_target_k = 0
    @static if CT_INTERFACE_TRACE_ENABLED
        if !structured_task_fofc_auxiliary(node) &&
           task.diagnostics.ct_interface_trace_scratch !== nothing &&
           ct_interface_trace_target_matches(
               task.diagnostics.ct_interface_trace_cfg, state[:tt], stage, bid,
           )
            ct_interface_trace_prepare_stage!(
                task.diagnostics.ct_interface_trace_scratch, state[:tt], stage,
            )
            interface_trace_capture = task.diagnostics.ct_interface_trace_scratch.producer
            interface_trace_target_i, interface_trace_target_j, interface_trace_target_k =
                task.diagnostics.ct_interface_trace_cfg.lcell
        end
    end
    positivity_hook = nothing
    @static if CT_INTERFACE_TRACE_ENABLED
        if interface_trace_capture !== nothing
            positivity_hook = (meta, values, direction) -> begin
                meta_h, _ = ct_positivity_snapshot(meta, values)
                meta_h[1] == Int32(0) && return nothing
                # The reconstruction check can abort before the
                # face-B update. Preserve only the directions whose
                # producer has already run, plus the current CT state.
                ct_interface_trace_snapshot_final_flux!(
                    task.diagnostics.ct_interface_trace_scratch.final_flux,
                    task.workspace.shared_Fx, task.workspace.shared_Fy, task.workspace.shared_Fz,
                    task.diagnostics.ct_interface_trace_cfg.lcell;
                    direction=Int(direction),
                )
                ct_interface_trace_snapshot_barrier_faceb!(
                    task.diagnostics.ct_interface_trace_scratch.faceb_barrier, b,
                    task.diagnostics.ct_interface_trace_cfg.lcell,
                )
                ct_interface_trace_snapshot_edge_emf!(
                    task.diagnostics.ct_interface_trace_scratch.edge_emf, b,
                    task.diagnostics.ct_interface_trace_cfg.lcell,
                )
                ct_interface_trace_emit_stage!(
                    task.diagnostics.ct_interface_trace_capture_log, task.diagnostics.ct_interface_trace_scratch;
                    step=state[:tt], stage=stage, rank=task.mesh.world_rank,
                    block=bid, cell_local=task.diagnostics.ct_interface_trace_cfg.lcell,
                    phase="pre_positivity",
                    trigger_direction=Int(direction),
                    compact=task.diagnostics.ct_interface_trace_cfg.compact,
                    dt=state[:current_dt],
                    rk_coeff=structured_rk_weight(FT,stage),
                    inv_volume=task.diagnostics.ct_interface_trace_inv_volume,
                )
                return nothing
            end
        end
    end

    # The previous stage's U-halo task may have launched this producer
    # after MPI post. The ghost task joined it before refreshing Q.
    local_periodic = isdefined(@__MODULE__, :ct_local_periodic_directions) ?
        ct_local_periodic_directions(
            bid, task.mesh.face_bc, task.mesh.Block_Nprocs, BC_PERIODIC,
        ) : ntuple(axis -> task.mesh.Block_Nprocs[bid + 1][axis] == 1 &&
            get(task.mesh.face_bc, (bid, 2axis - 1), Int32(-1)) == BC_PERIODIC &&
            get(task.mesh.face_bc, (bid, 2axis), Int32(-1)) == BC_PERIODIC, Val(3))
    ch_glm = (hasproperty(task, :control) && hasproperty(task.control, :ch_glm_current) &&
        task.control.ch_glm_current !== nothing) ? FT(task.control.ch_glm_current) : zero(FT)
    use_interior_overlap = stage > 1 && task.communication.structured_interior_ready[]
    build_weno7_cache = node.metadata.phase !== :fofc_detect
    ws = task.workspace
    # Always write point inviscid fluxes into canonical shared_F{x,y,z} so any
    # `:rk_flux` case-extension wrapper modifies the live buffers before P2A.
    pt_Fx = ws.shared_Fx
    pt_Fy = ws.shared_Fy
    pt_Fz = ws.shared_Fz
    pt_Fvx = ws.shared_Fvx
    pt_Fvy = ws.shared_Fvy
    pt_Fvz = ws.shared_Fvz
    if use_interior_overlap
        task.communication.structured_interior_ready[] = false
        compute_structured_boundary_face_fluxes!(
            b, current_dt_local, b.ϕ,
            pt_Fx, pt_Fy, pt_Fz,
            ws.shared_rho_sum_x, ws.shared_rho_sum_y, ws.shared_rho_sum_z,
            pt_Fvx, pt_Fvy, pt_Fvz,
            task.mesh.world_rank, state[:tt],
            ws.threads_recon_i, ws.threads_recon_j, ws.threads_recon_k,
            Int32(stage), ws.shared_ct_pos_meta, ws.shared_ct_pos_values,
             ws.shared_em_x, ws.shared_em_y, ws.shared_em_z,
             ws.shared_producer_flux_x, ws.shared_producer_flux_y, ws.shared_producer_flux_z,
             interface_trace_capture,
             interface_trace_target_i, interface_trace_target_j, interface_trace_target_k,
             positivity_hook=positivity_hook, local_periodic=local_periodic,
             ch_glm=ch_glm,
             cache_i=ws.cache_i, cache_j=ws.cache_j, cache_k=ws.cache_k,
             weno7_fail_meta=ws.weno7_fail_meta, weno7_fail_value=ws.weno7_fail_value,
             build_weno7_cache=build_weno7_cache,
             run_shock_pass=get(state, :eigen_has_shock, true),
         )
    else
        compute_structured_point_face_fluxes!(
            b, current_dt_local, b.ϕ,
            pt_Fx, pt_Fy, pt_Fz,
            ws.shared_rho_sum_x, ws.shared_rho_sum_y, ws.shared_rho_sum_z,
            pt_Fvx, pt_Fvy, pt_Fvz,
            task.mesh.world_rank, state[:tt],
            ws.threads_recon_i, ws.threads_recon_j, ws.threads_recon_k,
            ws.threads_visc_i, ws.threads_visc_j, ws.threads_visc_k,
            Int32(stage), ws.shared_ct_pos_meta, ws.shared_ct_pos_values,
             ws.shared_em_x, ws.shared_em_y, ws.shared_em_z,
             ws.shared_producer_flux_x, ws.shared_producer_flux_y, ws.shared_producer_flux_z,
             interface_trace_capture,
             interface_trace_target_i, interface_trace_target_j, interface_trace_target_k,
             positivity_hook=positivity_hook, local_periodic=local_periodic,
             ch_glm=ch_glm,
             cache_i=ws.cache_i, cache_j=ws.cache_j, cache_k=ws.cache_k,
             weno7_fail_meta=ws.weno7_fail_meta, weno7_fail_value=ws.weno7_fail_value,
             build_weno7_cache=build_weno7_cache,
             run_shock_pass=get(state, :eigen_has_shock, true),
         )
    end
    @static if !(reconstruction == RECONSTRUCTION_EIGEN && equation_type == :MHD && ct_mode) &&
               (!@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE) && CT_POSITIVITY_DIAGNOSTICS
        gpu_sync()
        ct_check_positivity_or_abort!(
            task.workspace.shared_ct_pos_meta, task.workspace.shared_ct_pos_values;
            rank=task.mesh.world_rank, block=bid, step=state[:tt],
            rk_stage=stage,
        )
    end

    task.diagnostics._ct_point6_pressure_audit_node!(
        state, node, :unchanged_stage_input; bid=bid,
    )

    return nothing
end

function average_structured_rk_face_fluxes!(task, b, bid::Integer, node)
    stage = structured_task_stage(node)
    fofc_cache = isdefined(@__MODULE__, :_ct_fofc_stage_cache_for) ?
        _ct_fofc_stage_cache_for(task) : nothing
    if fofc_cache !== nothing && _ct_fofc_can_reuse_flux(fofc_cache, task.step, stage, bid, node.metadata.phase)
        task.diagnostics._ct_point6_pressure_audit_node!(
            task.step, node, :unchanged_stage_input;
            bid=bid,
        )
        return nothing
    end
    ws = task.workspace
    _dp_p0 = isdefined(@__MODULE__, :_diag_prof_enter) ? _diag_prof_enter() : UInt64(0)
    try
        if isdefined(@__MODULE__, :_structured_p2a_can_fuse) &&
           _structured_p2a_can_fuse(
               ws.shared_Fx, ws.shared_Fy, ws.shared_Fz,
               ws.shared_Fvx, ws.shared_Fvy, ws.shared_Fvz,
               ws.shared_em_x, ws.shared_producer_flux_x,
           )
            if ismutable(ws) &&
               typeof(ws.shared_Fx) === typeof(ws.shared_Fvx) &&
               typeof(ws.shared_Fy) === typeof(ws.shared_Fvy) &&
               typeof(ws.shared_Fz) === typeof(ws.shared_Fvz) &&
               size(ws.shared_Fx) == size(ws.shared_Fvx) &&
               size(ws.shared_Fy) == size(ws.shared_Fvy) &&
               size(ws.shared_Fz) == size(ws.shared_Fvz)
                # Point fluxes reside in canonical shared_F{x,y,z} (including any
                # `:rk_flux` mutations). Write P2A averages into shared_Fv{x,y,z}
                # and swap buffer references to avoid 3 full-buffer copy kernels.
                average_structured_point_face_fluxes_fused!(
                    b, ws.shared_Fvx, ws.shared_Fvy, ws.shared_Fvz,
                    ws.shared_Fx, ws.shared_Fy, ws.shared_Fz;
                    in_place=false,
                )
                ws.shared_Fx, ws.shared_Fvx = ws.shared_Fvx, ws.shared_Fx
                ws.shared_Fy, ws.shared_Fvy = ws.shared_Fvy, ws.shared_Fy
                ws.shared_Fz, ws.shared_Fvz = ws.shared_Fvz, ws.shared_Fz
            else
                average_structured_point_face_fluxes_fused!(
                    b, ws.shared_Fx, ws.shared_Fy, ws.shared_Fz,
                    ws.shared_Fvx, ws.shared_Fvy, ws.shared_Fvz;
                    in_place=true,
                )
            end
        else
            average_structured_point_face_fluxes!(
                b,b.ϕ,ws.shared_Fx,ws.shared_Fy,ws.shared_Fz,
                ws.shared_Fvx,ws.shared_Fvy,ws.shared_Fvz,ws.shared_ct_pos_meta,
                ws.shared_em_x,ws.shared_em_y,ws.shared_em_z,
                ws.shared_em_scratch_x,ws.shared_em_scratch_y,ws.shared_em_scratch_z,
                ws.shared_producer_flux_x,ws.shared_producer_flux_y,ws.shared_producer_flux_z,
                ws.shared_producer_flux_scratch_x,ws.shared_producer_flux_scratch_y,ws.shared_producer_flux_scratch_z)
        end
    finally
        _dp_p0 != UInt64(0) && isdefined(@__MODULE__, :_diag_prof_exit!) && _diag_prof_exit!(:p2a, _dp_p0)
    end
    wlsq_plan = hasproperty(task, :communication) && hasproperty(task.communication, :wlsq_patch_plan) ?
        task.communication.wlsq_patch_plan : nothing
    _dp_w0 = (wlsq_plan !== nothing && wlsq_plan.active && isdefined(@__MODULE__, :_diag_prof_enter)) ? _diag_prof_enter() : UInt64(0)
    try
        apply_structured_wlsq_inviscid_patch!(task, b, bid)
    finally
        _dp_w0 != UInt64(0) && isdefined(@__MODULE__, :_diag_prof_exit!) && _diag_prof_exit!(:wlsq_patch, _dp_w0)
    end
    if fofc_cache !== nothing && fofc_cache.enabled &&
       fofc_cache.step == Int(task.step[:tt]) && fofc_cache.stage == Int(stage) &&
       node.metadata.phase === :fofc_edge &&
       structured_task_iteration(node; required=false) == 0
        _ct_fofc_stage_cache_save!(fofc_cache, task, bid)
    end
    task.diagnostics._ct_point6_pressure_audit_node!(
        task.step, node, :unchanged_stage_input;
        bid=bid,
    )
    return nothing
end

function compute_structured_rk_diffusive_fluxes!(task, b, stage::Integer, bid::Integer, node)
    state = task.step
    wall_Tw = _structured_block_isothermal_wall_tw(
        bid, b, task.mesh.face_bc, task.mesh.bc_params, task.mesh.Block_Nprocs,
    )
    compute_structured_diffusive_face_fluxes!(
        b,task.workspace.shared_Fvx,task.workspace.shared_Fvy,task.workspace.shared_Fvz,
        task.mesh.world_rank,state[:tt],
        task.workspace.threads_visc_i,task.workspace.threads_visc_j,task.workspace.threads_visc_k;
        wall_Tw=wall_Tw)
    wlsq_plan = hasproperty(task, :communication) && hasproperty(task.communication, :wlsq_patch_plan) ?
        task.communication.wlsq_patch_plan : nothing
    _dp_w0 = (wlsq_plan !== nothing && wlsq_plan.active && isdefined(@__MODULE__, :_diag_prof_enter)) ? _diag_prof_enter() : UInt64(0)
    try
        apply_structured_wlsq_diffusive_patch!(task, b, bid)
    finally
        _dp_w0 != UInt64(0) && isdefined(@__MODULE__, :_diag_prof_exit!) && _diag_prof_exit!(:wlsq_patch, _dp_w0)
    end
    if _ct_energy_budget_enabled &&
       !structured_task_fofc_auxiliary(node)
        gpu_sync()
        s=task.diagnostics.ct_energy_budget_scratch[bid]
        ct_energy_budget_reset_flux!(s.flux)
        ct_energy_budget_accumulate_flux!(
            s.flux,task.workspace.shared_Fx,task.workspace.shared_Fy,task.workspace.shared_Fz,
            task.workspace.shared_Fvx,task.workspace.shared_Fvy,task.workspace.shared_Fvz,
            state[:current_dt],structured_rk_weight(FT,stage),
            b.Nx,b.Ny,b.Nz,nthreads,Int32(1))
    end
    @static if equation_type == :MHD && ct_mode && resistive &&
               ct_resistive_main_explicit
        task.operations.set_resistive_ct_face_energy!(b;additive=true)
    end
    return nothing
end

function build_structured_rk_edge_emf!(task, b, stage::Integer, bid::Integer, fofc_iteration, node)
    state = task.step
    if node.metadata.phase === :rk &&
       isdefined(@__MODULE__, :_ct_fofc_stage_cache_for) &&
       _ct_fofc_stage_edges_reusable(_ct_fofc_stage_cache_for(task), state, stage)
        return nothing
    end
    threads_ct = isdefined(@__MODULE__, :_ct_coalesced_3d_threads) ?
        _ct_coalesced_3d_threads(b.Nx + 1, b.Ny + 1, b.Nz + 1) : nthreads
    nb_ct = (
        cld(b.Nx + 1, threads_ct[1]),
        cld(b.Ny + 1, threads_ct[2]),
        cld(b.Nz + 1, threads_ct[3]),
    )
    if stage == 1 &&
       (!ct_first_order_flux_correction || fofc_iteration == 0)
        ct_backup_face_b!(b, b.Nx, b.Ny, b.Nz)
    end
    @static if CT_SPLIT_ENERGY_CLOSURE
        ct_split_copy_face_b!(
            task.workspace.split_face_before[bid], b, b.Nx, b.Ny, b.Nz;
            threads=nthreads,
        )
    end
    local_periodic = ct_local_periodic_directions(
        bid,task.mesh.face_bc,task.mesh.Block_Nprocs,BC_PERIODIC,
    )
    @static if ct_emf_scheme == CT_EMF_WENO7_SG07
        ct_weno7_reset_failure!(
            task.workspace.weno7_fail_meta, task.workspace.weno7_fail_value,
        )
        ct_weno7_build_edge_line!(
            b.Ex_edge, task.workspace.point_scratch, Val(1),
            task.workspace.cache_i, task.workspace.cache_j, task.workspace.cache_k, b.x, b.y, b.z,
            task.workspace.weno7_fail_meta, task.workspace.weno7_fail_value,
            task.mesh.world_rank, bid, Int32(stage), b.Nx, b.Ny, b.Nz,
            local_periodic; reset_failure=false, check_failure=false,
        )
        ct_weno7_build_edge_line!(
            b.Ey_edge, task.workspace.point_scratch, Val(2),
            task.workspace.cache_i, task.workspace.cache_j, task.workspace.cache_k, b.x, b.y, b.z,
            task.workspace.weno7_fail_meta, task.workspace.weno7_fail_value,
            task.mesh.world_rank, bid, Int32(stage), b.Nx, b.Ny, b.Nz,
            local_periodic; reset_failure=false, check_failure=false,
        )
        ct_weno7_build_edge_line!(
            b.Ez_edge, task.workspace.point_scratch, Val(3),
            task.workspace.cache_i, task.workspace.cache_j, task.workspace.cache_k, b.x, b.y, b.z,
            task.workspace.weno7_fail_meta, task.workspace.weno7_fail_value,
            task.mesh.world_rank, bid, Int32(stage), b.Nx, b.Ny, b.Nz,
            local_periodic; reset_failure=false, check_failure=false,
        )
        gpu_sync()
        ct_weno7_check_failure!(
            task.workspace.weno7_fail_meta, task.workspace.weno7_fail_value;
            rank=task.mesh.world_rank, block=bid, rk_stage=Int(stage),
        )
        # Preserve WENO7 in smooth regions, but restore SG07's
        # multidimensional upwinding on shock- or FOFC-adjacent edges.
        shock_edge_sensor = ct_troubled_consumer_sensor(
            b.ϕ,Val(ct_troubled_edge_emf_enabled),
        )
        @gpu_launch threads=threads_ct blocks=nb_ct ct_compute_edge_line_emf_from_weno7_cache_kernel!(
            b.Ex_edge,b.Ey_edge,b.Ez_edge,
            task.workspace.cache_i,task.workspace.cache_j,task.workspace.cache_k,b.U,b.Q,b.x,b.y,b.z,
            Int32(b.Nx),Int32(b.Ny),Int32(b.Nz),
            ct_junction_edge_mask(task.communication.ct_junction_plan,bid),
            ct_weno7_sg07_selective_only,shock_edge_sensor,
            FT(CT_TROUBLED_RECOVERABLE),
        )
        @static if ct_first_order_flux_correction
            # FOFC replaces selected face fluxes after POINT6 averaging.
            # Rebuild only those edges from the corrected buffer using
            # its actual tangential halo; shock-only SG07 above consumes
            # the original HLLD point cache instead.
            @gpu_launch threads=threads_ct blocks=nb_ct ct_compute_edge_line_emf_kernel!(
                b.Ex_edge,b.Ey_edge,b.Ez_edge,
                task.workspace.shared_Fx,task.workspace.shared_Fy,task.workspace.shared_Fz,
                task.workspace.shared_rho_sum_x,task.workspace.shared_rho_sum_y,task.workspace.shared_rho_sum_z,
                b.U,
                b.Areai,b.nxi,b.nyi,b.nzi,
                b.Areaj,b.nxj,b.nyj,b.nzj,
                b.Areak,b.nxk,b.nyk,b.nzk,
                b.Vol,b.x,b.y,b.z,state[:current_dt],
                Int32(b.Nx),Int32(b.Ny),Int32(b.Nz),b.Q,
                ct_junction_edge_mask(task.communication.ct_junction_plan,bid),
                b.fofc_flag,true,nothing,
                FT(CT_TROUBLED_RECOVERABLE),
                Int32(STRUCTURED_FLUX_TANGENTIAL_HALO),
            )
        end
    else
        @gpu_launch threads=threads_ct blocks=nb_ct ct_compute_edge_line_emf_kernel!(
            b.Ex_edge, b.Ey_edge, b.Ez_edge,
            task.workspace.shared_Fx, task.workspace.shared_Fy, task.workspace.shared_Fz,
            task.workspace.shared_rho_sum_x, task.workspace.shared_rho_sum_y, task.workspace.shared_rho_sum_z,
            b.U,
            b.Areai, b.nxi, b.nyi, b.nzi,
            b.Areaj, b.nxj, b.nyj, b.nzj,
            b.Areak, b.nxk, b.nyk, b.nzk,
            b.Vol, b.x, b.y, b.z, state[:current_dt],
            Int32(b.Nx), Int32(b.Ny), Int32(b.Nz), b.Q,
            ct_junction_edge_mask(task.communication.ct_junction_plan,bid),
        )
    end
    @static if CT_INTERFACE_TRACE_ENABLED &&
               ct_emf_scheme == CT_EMF_SG07
        if task.diagnostics.ct_interface_trace_scratch !== nothing &&
           ct_interface_trace_target_matches(
               task.diagnostics.ct_interface_trace_cfg, state[:tt], stage, bid,
           )
            ct_interface_trace_snapshot_ex_sg07_inputs!(
                task.diagnostics.ct_interface_trace_scratch.ex_sg07, b,
                task.workspace.shared_Fy, task.workspace.shared_Fz,
                task.workspace.shared_rho_sum_y, task.workspace.shared_rho_sum_z,
                state[:current_dt], task.diagnostics.ct_interface_trace_cfg.lcell,
            )
        end
    end
    @static if ct_emf_scheme == CT_EMF_WENO7_SG07
        if !isempty(task.communication.ct_junction_plan.topologies)
            error(
                "generalized junction UCT currently requires " *
                "CT_EMF_SG07; WENO7 junction quadrature must not " *
                "fall back to a midpoint payload",
            )
        end
    else
        ct_pack_generalized_junction_payloads!(
            task.communication.ct_junction_plan,b,
            structured_task_junction_epoch(node,state),
            task.workspace.shared_Fx, task.workspace.shared_Fy, task.workspace.shared_Fz,
            task.workspace.shared_rho_sum_x, task.workspace.shared_rho_sum_y, task.workspace.shared_rho_sum_z,
            state[:current_dt],
        )
    end
    @static if resistive && ct_resistive_main_explicit
        @static if @isdefined(CT_RESISTIVE_HODGE_COMPATIBLE) &&
                   CT_RESISTIVE_HODGE_COMPATIBLE
            res_emf = resistive_explicit_edge_emf(task.workspace, bid, b)
            if res_emf.x !== b.Ex_edge
                b.Ex_edge .+= res_emf.x
                b.Ey_edge .+= res_emf.y
                b.Ez_edge .+= res_emf.z
            else
                task.operations.compute_resistive_ct_edge_emf!(
                    b; reset_edges=false, recompute_face_flux=false,
                )
            end
        else
            task.operations.compute_resistive_ct_edge_emf!(
                b; reset_edges=false, recompute_face_flux=false,
            )
            ct_pack_generalized_junction_resistive_payloads!(
                task.communication.ct_junction_plan,b,
                structured_task_junction_epoch(node,state),
                task.workspace.shared_Fvx,task.workspace.shared_Fvy,task.workspace.shared_Fvz,
                task.workspace.shared_cc_ex,task.workspace.shared_cc_ey,task.workspace.shared_cc_ez,
            )
        end
    end
    if b.fofc_flag !== nothing
        @gpu_launch threads=threads_ct blocks=nb_ct ct_scale_edge_line_emf_kernel!(
            b.Ex_edge,b.Ey_edge,b.Ez_edge,b.fofc_flag,
            Int32(b.Nx),Int32(b.Ny),Int32(b.Nz),
        )
    end
    boundary = structured_boundary_context(
        b, task.mesh.face_bc, task.mesh.bc_params, task.mesh.Block_Nprocs[bid+1];
        step=state[:tt], stage, dt=state[:current_dt], phase=:rk, operation=:edge_emf,
        time=LTS ? state[:active_time] : structured_rk_source_time(
            structured_rk_step_parameters(state), stage),
    )
    apply_structured_edge_boundary!(task.operations.boundary_provider, boundary)
    @gpu_launch threads=threads_ct blocks=nb_ct ct_sync_periodic_edge_emf_kernel!(
        b.Ex_edge, b.Ey_edge, b.Ez_edge,
        local_periodic[1], local_periodic[2], local_periodic[3],
        Int32(b.Nx), Int32(b.Ny), Int32(b.Nz),
    )
    @static if ct_first_order_flux_correction
        # The task-graph callback is synchronous on the host, but the
        # edge kernels above are asynchronous on the device.  The
        # following FOFC detect pass consumes this edge candidate and
        # may otherwise classify a cell against the previous pass's
        # partially completed edge state.  Make the declared
        # edge-resource dependency a real device completion boundary.
        gpu_sync()
    end
    return nothing
end
