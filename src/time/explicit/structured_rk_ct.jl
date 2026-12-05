# Classic explicit RK CT face evolution, scheme-specific energy publishing,
# existing recovery transaction, and observations. Numerical bodies/guards and
# ordering are preserved from the runtime callbacks.
# No whole-step rollback or new physical acceptance point is introduced here.

function sync_structured_rk_ct_edges!(task)
    ct_sync_rank_sheets!(
        task.mesh.blocks, task.communication.block_comms, task.mesh.Block_Nprocs;
        face_bc=task.mesh.face_bc,
        sync_face_flux=false, sync_edges=true,
    )
    ct_sync_interface_sheets!(
        task.mesh.blocks, task.communication.ct_sync_plan;
        sync_face_flux=false, sync_edges=true,
    )
    return nothing
end

function solve_structured_rk_ct_junctions!(task, node)
    state = task.step
    @static if @isdefined(CT_RESISTIVE_HODGE_COMPATIBLE) &&
               CT_RESISTIVE_HODGE_COMPATIBLE &&
               resistive && ct_resistive_main_explicit
        additive_edge_emfs = hasproperty(task.workspace, :resistive_edge_buffers) ?
            task.workspace.resistive_edge_buffers : nothing
        ct_solve_generalized_junctions!(
            task.mesh.blocks, task.communication.ct_junction_plan,
            structured_task_junction_epoch(node, state);
            require_resistive=false, additive_edge_emfs=additive_edge_emfs,
        )
    else
        ct_solve_generalized_junctions!(
            task.mesh.blocks,task.communication.ct_junction_plan,
            structured_task_junction_epoch(node,state);
            require_resistive=resistive && ct_resistive_main_explicit,
        )
    end
    return nothing
end

function update_structured_rk_ct_faces!(task, b, stage::Integer, bid::Integer, node)
    state = task.step
    ct_assert_generalized_junction_solution_ready!(
        task.communication.ct_junction_plan,
        (task.step[:tt], stage),
    )
    th_ct = isdefined(@__MODULE__, :_ct_coalesced_3d_threads) ?
        _ct_coalesced_3d_threads(b.Nx + 1, b.Ny + 1, b.Nz + 1) : nthreads
    nb_ct = (
        cld(b.Nx + 1, th_ct[1]),
        cld(b.Ny + 1, th_ct[2]),
        cld(b.Nz + 1, th_ct[3]),
    )
    @static if CT_INTERFACE_TRACE_ENABLED
        if task.diagnostics.ct_interface_trace_scratch !== nothing &&
           ct_interface_trace_target_matches(
               task.diagnostics.ct_interface_trace_cfg, state[:tt], stage, bid,
           )
            ct_interface_trace_snapshot_faceb!(
                task.diagnostics.ct_interface_trace_scratch.faceb_before, b,
                task.diagnostics.ct_interface_trace_cfg.lcell, Int32(1),
            )
        end
    end
    task.diagnostics._ct_local_audit_faceb!(state, stage, bid, Int32(1))
    @gpu_launch threads=th_ct blocks=nb_ct ct_update_face_b_from_emf_kernel!(
        b.Bx_face, b.By_face, b.Bz_face,
        b.Bx_face_n, b.By_face_n, b.Bz_face_n,
        b.Ex_edge, b.Ey_edge, b.Ez_edge,
        task.step[:current_dt], structured_rk_weight(FT,stage),
        Int32(b.Nx), Int32(b.Ny), Int32(b.Nz),
    )
    need_faceb_host_sync =
        (@isdefined(CT_INTERFACE_TRACE_ENABLED) && CT_INTERFACE_TRACE_ENABLED &&
         hasproperty(task.diagnostics, :ct_interface_trace_scratch) &&
         task.diagnostics.ct_interface_trace_scratch !== nothing &&
         ct_interface_trace_target_matches(
             task.diagnostics.ct_interface_trace_cfg, state[:tt], stage, bid,
         )) ||
        (hasproperty(task.diagnostics, :_ct_local_audit_enabled) &&
         task.diagnostics._ct_local_audit_enabled === true) ||
        (@isdefined(CT_POINT6_PRESSURE_AUDIT) && CT_POINT6_PRESSURE_AUDIT &&
         let _ppa_max = hasproperty(task.diagnostics, :ct_point6_pressure_audit_max_step) ?
                 task.diagnostics.ct_point6_pressure_audit_max_step : nothing
             _ppa_max === nothing || state[:tt] <= _ppa_max
         end)
    need_faceb_host_sync && gpu_sync()
    @static if @isdefined(CT_RESISTIVE_HODGE_COMPATIBLE) &&
               CT_RESISTIVE_HODGE_COMPATIBLE &&
               (@isdefined(equation_type) ? equation_type == :MHD : true) &&
               ct_mode && resistive && ct_resistive_main_explicit
        if hasproperty(task.operations, :set_resistive_ct_face_energy!) &&
           task.operations.set_resistive_ct_face_energy! !== nothing
            task.operations.set_resistive_ct_face_energy!(
                b; additive=false, hodge_phase=:invalidate,
            )
        end
    end
    @static if CT_INTERFACE_TRACE_ENABLED
        if task.diagnostics.ct_interface_trace_scratch !== nothing &&
           ct_interface_trace_target_matches(
               task.diagnostics.ct_interface_trace_cfg, state[:tt], stage, bid,
           )
            ct_interface_trace_snapshot_faceb!(
                task.diagnostics.ct_interface_trace_scratch.faceb_after, b,
                task.diagnostics.ct_interface_trace_cfg.lcell, Int32(2),
            )
        end
    end
    task.diagnostics._ct_local_audit_faceb!(state, stage, bid, Int32(2))
    task.diagnostics._ct_point6_pressure_audit_node!(
        state, node, :new_u_new_local_face_b_stale_q; bid=bid,
    )
    return nothing
end

function synchronize_structured_rk_ct_faces!(task, stage::Integer, node)
    state = task.step
    task.operations.finalize_ct_face_b_stage!(
        step=state[:tt], rk_stage=stage,
        metadata=(; step=state[:tt], stage, dt=state[:current_dt], phase=:rk,
            time=LTS ? state[:active_time] : structured_rk_output_time(
                state[:active_time], state[:current_dt], stage)),
    )
    @static if CT_INTERFACE_TRACE_ENABLED
        if task.diagnostics.ct_interface_trace_scratch !== nothing &&
           ct_interface_trace_target_matches(
               task.diagnostics.ct_interface_trace_cfg, state[:tt], stage, task.diagnostics.ct_interface_trace_cfg.block,
           )
            b = task.mesh.blocks[task.diagnostics.ct_interface_trace_cfg.block]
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
                block=task.diagnostics.ct_interface_trace_cfg.block, cell_local=task.diagnostics.ct_interface_trace_cfg.lcell,
                compact=task.diagnostics.ct_interface_trace_cfg.compact,
                dt=state[:current_dt],
                rk_coeff=structured_rk_weight(FT,stage),
                inv_volume=task.diagnostics.ct_interface_trace_inv_volume,
            )
        end
    end
    # B4.1 observational solver-side CT-Hodge shared-face power capture.
    # Runs only when CT_SOLVER_HODGE_CAPTURE=true (default false, so this
    # block is @static-eliminated: no allocation, no kernel, no readback on
    # the default path).  Reads the REAL same-stage face-B (combined +
    # stage-base _n -> Phi_mid) and REAL same-stage synced edge-EMF after
    # every block's face-B update but before the next stage overwrites the
    # edge-EMF buffers.  Host (Array) blocks only; pure observational.
    @static if CT_SOLVER_HODGE_CAPTURE
        task.diagnostics._capture_solver_hodge_stage!(
            task.mesh.blocks, state, structured_task_stage(node),
        )
        # B4.2 observational closure pairing in the same co-valid
        # window: pairs the REAL B4.1 solver-side S_Hodge (same stage,
        # same owner/orientation) with the REAL final applied
        # production Riemann EM scalar held in shared_em_* (all writers
        # for the stage - Conser_reconstruct_*, point6 p2a, FOFC
        # replace, FOFC transport scale - have completed).  Default
        # off: @static-eliminated unless CT_HODGE_RIEMANN_PAIRING and
        # CT_EM_FLUX_CAPTURE are also true.  Purely observational.
        @static if CT_HODGE_RIEMANN_PAIRING && CT_EM_FLUX_CAPTURE
            _capture_solver_hodge_flux_pairing_stage!(
                task.mesh.blocks, state, structured_task_stage(node),
                _ct_em_capture_total(task.workspace.shared_em_x),
                _ct_em_capture_total(task.workspace.shared_em_y),
                _ct_em_capture_total(task.workspace.shared_em_z),
                em_central_x=_structured_capture_component(task.workspace.shared_em_x, 2),
                em_central_y=_structured_capture_component(task.workspace.shared_em_y, 2),
                em_central_z=_structured_capture_component(task.workspace.shared_em_z, 2),
                em_diss_x=_structured_capture_component(task.workspace.shared_em_x, 3),
                em_diss_y=_structured_capture_component(task.workspace.shared_em_y, 3),
                em_diss_z=_structured_capture_component(task.workspace.shared_em_z, 3),
            )
        end
    end
    if task.diagnostics._ct_energy_audit_enabled
        ct_energy_audit_record_stage!(
            task.diagnostics.ct_energy_audit_log, task.mesh.world_rank, MPI.COMM_WORLD,
            state[:tt], structured_task_stage(node),
            state[:current_dt],
            structured_rk_weight(FT,structured_task_stage(node)),
            task.diagnostics.ct_energy_audit_cfg, task.mesh.blocks, task.diagnostics.ct_energy_audit_scratch,
        )
    end
    task.diagnostics._ct_local_audit_after_face_update!(state, structured_task_stage(node))
    task.diagnostics._ct_point6_pressure_audit_node!(
        state, node, :new_u_new_face_b_stale_q,
    )
    return nothing
end

function observe_structured_rk_carrier_before_recovery!(task, stage::Integer)
    state = task.step
    # Carrier min probe: ONE host read per stage, after every block's
    # :rk_divergence has already launched its reduction. This is the
    # only place the partials are collapsed; the per-block path stays
    # GPU-only.
    @static if CT_CARRIER_MIN_PROBE
        if !task.diagnostics.ct_carrier_min_probe_hit
            # ONE sync for the whole stage, then only tiny per-block
            # reads. Syncing inside the loop (or on the per-block path)
            # is what stalled job 123217254.
            gpu_sync()
            worst = FT(Inf); wbid = -1; wflat = -1; wctx = nothing
            for (bid, b) in task.mesh.blocks
                hasproperty(b, :rho_e_aux) && b.rho_e_aux === nothing && continue
                p = task.diagnostics.ct_carrier_min_probe[bid]
                (p === nothing) && continue
                (mn, fl) = ct_carrier_min_collapse_nosync(p)
                if mn < worst
                    worst = mn; wbid = bid; wflat = fl; wctx = p.ctx
                end
            end
            if worst <= zero(FT) && wbid >= 0
                task.diagnostics.ct_carrier_min_probe_hit = true
                b = task.mesh.blocks[wbid]
                sel = ct_carrier_min_unflatten(wflat, b.Nx, b.Ny)
                @printf("CT_CARRIER_MIN A_HIT step=%d rk=%d min_q=%.17e rank=%d block=%d origin=(%d,%d,%d) cell=(%d,%d,%d)\n",
                        state[:tt], stage, worst, task.mesh.world_rank, wbid,
                        b.ox, b.oy, b.oz, sel[1], sel[2], sel[3])
                flush(stdout)
                carrier_context = Array(wctx)
                @printf("CT_CARRIER_MIN A_CTX q_n=%.17e q_stage=%.17e dt=%.17e rk_a=%.17e Q1=%.17e U1=%.17e Vol=%.17e\n",
                        carrier_context[1], carrier_context[2], carrier_context[3], carrier_context[4], carrier_context[5], carrier_context[7], carrier_context[6])
                @printf("CT_CARRIER_MIN A_MDOT=[%.17e,%.17e,%.17e,%.17e,%.17e,%.17e]\n",
                        carrier_context[11], carrier_context[12], carrier_context[13], carrier_context[14], carrier_context[15], carrier_context[16])
                @printf("CT_CARRIER_MIN A_UPWIND_Q=[%.17e,%.17e,%.17e,%.17e,%.17e,%.17e]\n",
                        carrier_context[17], carrier_context[18], carrier_context[19], carrier_context[20], carrier_context[21], carrier_context[22])
                @printf("CT_CARRIER_MIN A_UPWIND_RHO=[%.17e,%.17e,%.17e,%.17e,%.17e,%.17e]\n",
                        carrier_context[23], carrier_context[24], carrier_context[25], carrier_context[26], carrier_context[27], carrier_context[28])
                @printf("CT_CARRIER_MIN A_OUTFLOW=%.17e\n", carrier_context[29])
                flush(stdout)
            end
        end
    end
    @static if CT_CARRIER_POSITIVITY_PROBE
        # Once per STAGE, not once per block: every block's
        # advance_ct_internal_energy! has already run at :rk_divergence,
        # so all records are in the buffer by now. The report early-returns
        # when no slot is set, which is the common case.
        if task.diagnostics.ct_carrier_positivity_probe !== nothing
            ct_carrier_positivity_probe_report(
                task.diagnostics.ct_carrier_positivity_probe, stdout,
                state[:tt], stage,
            )
        end
    end
    return nothing
end

function commit_structured_rk_ct_energy!(task, stage::Integer)
    state = task.step
    # The auxiliary carrier has already committed the same RK stage
    # as U in rk_divergence, before primitive recovery reads it.
    @static if CT_DUAL_INTERNAL_ENERGY
        @static if CT_LOWBETA_DIAGNOSTICS
            if task.mesh.world_rank == 0 && stage == 3 && state[:tt] <= 200
                for (_, b) in task.mesh.blocks
                    print_ct_lowbeta_diagnostics(stdout, b, state[:tt])
                end
            end
        end
    end
    @static if CT_SPLIT_ENERGY_CLOSURE
        # Default split-field production closure: U has already been
        # advanced by the real Riemann divergence.  Add only the
        # signed residual between the authoritative total magnetic
        # increment plus the kinetic work of the applied Maxwell
        # impulse and that same applied EM energy divergence.  The
        # kernel writes U5 only; rho and momentum retain the production
        # conservative update.
        split_signed_local = 0.0
        split_absolute_local = 0.0
        split_positive_local = 0.0
        split_negative_local = 0.0
        split_linf_local = 0.0
        for (bid, b) in task.mesh.blocks
            b.Bx_face === nothing && continue
            ct_split_stage_energy_rhs!(
                task.workspace.split_energy_rhs5[bid], task.workspace.split_face_before[bid], b,
                state[:current_dt];
                rk_a=structured_rk_weight(FT,stage),
                em_capture_x=task.workspace.ct_stage_flux_captures[bid].em[1],
                em_capture_y=task.workspace.ct_stage_flux_captures[bid].em[2],
                em_capture_z=task.workspace.ct_stage_flux_captures[bid].em[3],
                producer_flux_capture_x=task.workspace.ct_stage_flux_captures[bid].producer[1],
                producer_flux_capture_y=task.workspace.ct_stage_flux_captures[bid].producer[2],
                producer_flux_capture_z=task.workspace.ct_stage_flux_captures[bid].producer[3],
                threads=nthreads,
            )
            task.diagnostics._ct_local_audit_split_correction!(
                state, stage, bid, task.workspace.split_energy_rhs5[bid],
                state[:current_dt],
            )
            if task.diagnostics._split_energy_audit_enabled
                gpu_sync()
                budget = ct_split_stage_energy_budget(
                    task.workspace.split_energy_rhs5[bid], b.Vol,
                    state[:current_dt], b.Nx, b.Ny, b.Nz,
                )
                split_signed_local += budget.signed_integral
                split_absolute_local += budget.absolute_integral
                split_positive_local += budget.positive_integral
                split_negative_local += budget.negative_integral
                if budget.correction_density_linf > split_linf_local
                    split_linf_local = budget.correction_density_linf
                end
            end
            ct_split_stage_energy_commit!(
                b, task.workspace.split_energy_rhs5[bid], state[:current_dt];
                threads=nthreads,
            )
        end
        if task.diagnostics._split_energy_audit_enabled
            split_sums_global = MPI.Allreduce(
                FT[split_signed_local, split_absolute_local,
                   split_positive_local, split_negative_local],
                MPI.SUM, MPI.COMM_WORLD,
            )
            split_signed_global = split_sums_global[1]
            split_absolute_global = split_sums_global[2]
            split_positive_global = split_sums_global[3]
            split_negative_global = split_sums_global[4]
            split_linf_global = MPI.Allreduce(
                split_linf_local, MPI.MAX, MPI.COMM_WORLD,
            )
            if task.diagnostics.split_energy_audit_log !== nothing
                @printf(
                    task.diagnostics.split_energy_audit_log,
                    "%d %d %.16e %.16e %.16e %.16e %.16e %.16e\n",
                    state[:tt], stage, state[:current_dt],
                    split_signed_global, split_absolute_global,
                    split_positive_global, split_negative_global,
                    split_linf_global,
                )
                flush(task.diagnostics.split_energy_audit_log)
            end
        end
    end
    # Ephemeral observation context; no second owner or persistent stage state.
    return nothing
end

if !@isdefined(recover_structured_rk_stage!)
    include(joinpath(@__DIR__, "structured_rk_stage_recovery.jl"))
end

function observe_structured_rk_recovered_state!(task, stage::Integer, node, _unused=nothing)
    state = task.step
    @static if @isdefined(CT_CARRIER_FACE_DIAG) && CT_CARRIER_FACE_DIAG
        for (bid, b) in task.mesh.blocks
            diag = get(task.diagnostics.ct_carrier_face_diag, bid, nothing)
            diag === nothing || ct_carrier_face_diag_report_advection!(
                diag, b, state[:tt], stage, stdout, task.mesh.world_rank,
            )
        end
    end
    if _ct_energy_budget_enabled
        ct_energy_budget_record_stage!(
            task.diagnostics.ct_energy_budget_log, task.mesh.world_rank, MPI.COMM_WORLD,
            state[:tt], stage, state[:current_dt],
            structured_rk_weight(FT,stage),
            task.mesh.blocks, task.diagnostics.ct_energy_budget_scratch,
            state[:ct_energy_budget_stage_start],
            state[:ct_energy_budget_prediv], nthreads,
        )
    end
    task.diagnostics._ct_local_audit_after_recovery!(state, stage)
    task.diagnostics._ct_point6_pressure_audit_node!(
        state, node, :coherent_u_face_b_q,
    )
    return nothing
end

# Existing stage publishing order, not an all-state acceptance transaction.
function finalize_structured_rk_stage!(task, stage::Integer, node)
    observe_structured_rk_carrier_before_recovery!(task, stage)
    commit_structured_rk_ct_energy!(task, stage)
    recover_structured_rk_stage!(task, stage)
    observe_structured_rk_recovered_state!(task, stage, node)
    return nothing
end

function report_structured_rk_positivity!(task, stage::Integer)
    state = task.step
    @static if CT_POSITIVITY_DIAGNOSTICS && ct_mode
        # This path is diagnostic only.  Avoid forcing GPU-to-host
        # copies and thirteen MPI reductions at every RK stage when
        # a sparse report interval is requested for long runs.
        if task.diagnostics._ct_should_report_fallback(state[:tt])
            fallback_counts = ct_fallback_counts(
                task.workspace.shared_ct_pos_meta,
            )
            global_counts = MPI.Allreduce(
                [
                    fallback_counts.weno_to_plm,
                    fallback_counts.plm_to_first,
                    fallback_counts.hlld_to_hlle,
                    fallback_counts.characteristic_limited,
                    fallback_counts.point6_to_ao,
                    fallback_counts.point6_limited,
                    ct_point6_unrecoverable_count(task.workspace.shared_ct_pos_meta),
                    fallback_counts.face_p2a_to_ao,
                    fallback_counts.face_p2a_to_midpoint,
                    fallback_counts.fofc_cells,
                    fallback_counts.fofc_faces,
                    fallback_counts.fofc_limited,
                ],
                MPI.SUM, MPI.COMM_WORLD,
            )
            global_weno_to_plm = global_counts[1]
            global_plm_to_first = global_counts[2]
            global_hlld_to_hlle = global_counts[3]
            global_characteristic_limited = global_counts[4]
            global_point6_to_ao = global_counts[5]
            global_point6_limited = global_counts[6]
            global_point6_unrecoverable = global_counts[7]
            global_face_p2a_to_ao = global_counts[8]
            global_face_p2a_to_midpoint = global_counts[9]
            global_fofc_cells = global_counts[10]
            global_fofc_faces = global_counts[11]
            global_fofc_limited = global_counts[12]
            if task.mesh.world_rank == 0 &&
               global_weno_to_plm + global_plm_to_first +
               global_hlld_to_hlle + global_characteristic_limited +
               global_point6_to_ao +
               global_point6_limited + global_point6_unrecoverable +
               global_face_p2a_to_ao +
               global_face_p2a_to_midpoint + global_fofc_cells +
               global_fofc_faces + global_fofc_limited > 0
                @printf(
                    "CT_FALLBACK taskgraph step=%d rk=%d weno_to_plm=%d plm_to_first=%d hlld_to_hlle=%d characteristic_limited=%d point6_to_ao=%d point6_limited=%d point6_unrecoverable=%d face_p2a_to_ao=%d face_p2a_to_midpoint=%d fofc_cells=%d fofc_faces=%d fofc_limited=%d\n",
                    state[:tt], stage, global_weno_to_plm,
                    global_plm_to_first,global_hlld_to_hlle,
                    global_characteristic_limited,
                    global_point6_to_ao,global_point6_limited,
                    global_point6_unrecoverable,
                    global_face_p2a_to_ao,global_face_p2a_to_midpoint,
                    global_fofc_cells,global_fofc_faces,
                    global_fofc_limited,
                )
            end
        end
    end
    # Phase 1E T4: sample AFTER the entire rk_positivity/fallback work,
    # so T4 reflects the post-positivity state. Default-OFF read-only
    # no-op when disabled (does not alter the production fallback path).
    task.diagnostics._ct_local_audit_after_positivity!(state, stage)
    return nothing
end
