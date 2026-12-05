if !@isdefined(CT_POSITIVITY_DIAGNOSTICS)
    Base.include(@__MODULE__, joinpath(@__DIR__, "..", "..", "core", "config", "reconstruction_config.jl"))
end

function ct_local_audit_replay_before_update!(run_state, state, stage::Int, bid::Int)
    return run_state._ct_local_audit_div!(state, stage, bid; replay=true)
end

function initialize_structured_stage_audits!(run_state::StructuredSolverState)
    function _ct_local_audit_target()
        cfg = run_state.ct_local_audit_cfg
        (cfg === nothing || run_state._ct_local_audit_enabled == false) && return nothing
        cfg.lcell == (0, 0, 0) && return nothing   # not owner of target cell
        return cfg
    end

    # Original pressure-audit points now describe actual field epochs. The
    # legacy authority label remains a log field, never the event contract.
    run_state._ct_point6_pressure_audit_node! = function(
        state, node, authority::Symbol; bid=nothing,
    )
        @static if CT_POINT6_PRESSURE_AUDIT
            state[:tt] <= run_state.ct_point6_pressure_audit_max_step || return nothing
            stage = run_state._structured_rk_stage_from_node(node)
            selected = bid === nothing ? sort!(collect(keys(run_state.blocks))) : [Int(bid)]
            for block_id in selected
                haskey(run_state.blocks, block_id) || continue
                haskey(run_state.ct_point6_pressure_audit_scratch, block_id) || continue
                b = run_state.blocks[block_id]
                b.Bx_face === nothing && continue
                operation = node.metadata.operation
                metadata = (; step=Int(state[:tt]), stage, block=block_id,
                    rank=run_state.world_rank, node=node.id, operation,
                    phase=node.metadata.phase, iteration=node.metadata.iteration,
                    auxiliary=node.metadata.phase in (:fofc_edge, :fofc_detect, :fofc_control),
                    scope=:owned_cell_pressure_sample, ghost_width=NG,
                    step_time=state[:active_time], dt=state[:current_dt],
                    rhs_time=structured_rk_source_time(state[:active_time], state[:current_dt], stage),
                    output_time=structured_rk_output_time(state[:active_time], state[:current_dt], stage),
                    time_kind=LTS ? :pseudo_rk : :physical_rk, outer_step_accepted=false)
                Simflow.with_structured_pressure_observer(
                    b; metadata, ct=ct_mode, compatible=false,
                    candidate_U=nothing,
                ) do event
                    # Trusted legacy native sampler: unwrap only these live
                    # fields, preserving the original kernel/sync/readback.
                    record = ct_point6_pressure_audit_sample!(
                        run_state.ct_point6_pressure_audit_scratch[block_id],
                        Simflow._observer_native_fields(event),
                        event.metadata.step, event.metadata.stage, event.metadata.rank,
                        event.metadata.node, authority,
                        isdefined((@__MODULE__), :external_magnetic_background_splitting) &&
                            Bool((@__MODULE__).external_magnetic_background_splitting),
                        nthreads,
                    )
                    ct_point6_pressure_audit_emit(
                        run_state.ct_point6_pressure_audit_log, record,
                    )
                end
            end
        end
        return nothing
    end

    # Create/reuse the per-stage buffer and record the step-base U5 + Jacobian.
    run_state._ct_local_audit_seed! = function(state, stage::Int)
        # Close the previous stage's record at this stage boundary (its T5 is
        # the pre-reconstruction state we are entering). No-op when disabled.
        stage > 1 && run_state._ct_local_audit_stage_close!(state, stage - 1)
        cfg = _ct_local_audit_target()
        cfg === nothing && return nothing
        cfg.start_step <= state[:tt] <= cfg.end_step || return nothing
        haskey(run_state.blocks, cfg.block) || return nothing
        b = run_state.blocks[cfg.block]
        b.Bx_face === nothing && return nothing
        aud = get!(state, :_ct_local_audit, Dict{Int,Any}())
        buf = get(aud, stage, nothing)
        if buf === nothing
            buf = allocate_ct_local_energy_audit_buffer(
                state[:tt], stage, run_state.world_rank, cfg.block,
                cfg.cell, cfg.lcell,
            )
            base = ct_local_audit_base!(
                run_state.ct_local_audit_scratch[cfg.block].snap, b, cfg.lcell,
            )
            buf.u5base = base[1]
            buf.jac = base[2]
            # Capture the owner cell's fixed face geometry and optional frozen
            # background face flux once per RK stage. This is diagnostic-only;
            # it does not participate in any production writer or task edge.
            buf.face_geom = ct_local_audit_face_geometry!(
                run_state.ct_local_audit_scratch[cfg.block].face_geom, b, cfg.lcell,
            )
            buf.posmode = @sprintf(
                "ct_positivity_diagnostics=%s splitMethodID=%d recover=%s",
                ct_positivity_diagnostics, splitMethodID,
                ct_primitive_recovery == CT_PRIMITIVE_POINT6 ?
                    "POINT6" : "DIRECT",
            )
            aud[stage] = buf
        end
        # T0 = the consistent stage-input state (before shared-face-flux
        # construction; the stage seed has already prepared U/ghosts).
        v = ct_local_audit_snapshot!(
            run_state.ct_local_audit_scratch[cfg.block].snap, b, cfg.lcell,
            cfg.split_active,
        )
        ct_local_audit_snap!(buf, :t0, v)
        # Stage-1 T0 IS the SSP-RK3 step base (Un at rk_prepare): stash it as
        # the shared base snapshot for the affine applied-increment algebra of
        # every stage (A(X) = (X_t2 - X_b) - a*(X_t0 - X_b)).
        if stage == 1
            state[:_ct_local_audit_base_snap] = v
        end
        return buf
    end

    # L5 (six-face U5 divergence) + T1 (U5 after divergence, face-B not yet
    # CT-updated) for the target block/cell.
    run_state._ct_local_audit_div! = function(state, stage::Int, bid::Int; replay::Bool=false)
        cfg = _ct_local_audit_target()
        cfg === nothing && return nothing
        cfg.block == bid || return nothing
        haskey(run_state.blocks, bid) || return nothing
        b = run_state.blocks[bid]
        b.Bx_face === nothing && return nothing
        aud = get(state, :_ct_local_audit, nothing)
        aud === nothing && return nothing
        buf = get(aud, stage, nothing)
        buf === nothing && return nothing
        if replay
            if run_state._ct_local_rusanov_enabled && rface_host_ok(b)
                rf = get!(state, :_ct_local_audit_rusanov, Dict{Int,Any}())
                rf[stage] = ct_rusanov_face_build(
                    b, cfg.lcell, run_state.shared_Fx, run_state.shared_Fy, run_state.shared_Fz,
                    Int(STRUCTURED_FLUX_TANGENTIAL_HALO),
                    Float64((hasproperty(run_state, :ch_glm_current) && run_state.ch_glm_current !== nothing) ?
                        run_state.ch_glm_current : zero(FT)),
                    producer_producer_flux=(run_state.shared_producer_flux_x,
                        run_state.shared_producer_flux_y, run_state.shared_producer_flux_z),
                    rank=run_state.world_rank, block_id=bid,
                )
            end
            return buf
        end
        sc = run_state.ct_local_audit_scratch[bid]
        l5 = ct_local_audit_fluxdiv!(
            sc.flux, b, cfg.lcell,
            run_state.shared_Fx, run_state.shared_Fy, run_state.shared_Fz,
            run_state.shared_Fvx, run_state.shared_Fvy, run_state.shared_Fvz,
        )
        buf.l5 = l5
        @static if CT_EM_FLUX_CAPTURE && CT_PRODUCER_FLUX_CAPTURE
            buf.face_transport = ct_local_audit_face_transport!(
                sc.face_transport, cfg.lcell,
                run_state.shared_Fx, run_state.shared_Fy, run_state.shared_Fz,
                run_state.shared_em_x, run_state.shared_em_y, run_state.shared_em_z,
                run_state.shared_producer_flux_x, run_state.shared_producer_flux_y, run_state.shared_producer_flux_z,
            )
        end
        v = ct_local_audit_snapshot!(sc.snap, b, cfg.lcell, cfg.split_active)
        ct_local_audit_snap!(buf, :t1, v)
        return buf
    end

    # Exact signed U5 correction produced by the split closure for the target
    # cell. Called after rhs5 construction and before its U5-only commit.
    run_state._ct_local_audit_split_correction! = function(state, stage::Int, bid::Int, rhs5, dt)
        cfg = _ct_local_audit_target()
        cfg === nothing && return nothing
        cfg.block == bid || return nothing
        aud = get(state, :_ct_local_audit, nothing)
        aud === nothing && return nothing
        buf = get(aud, stage, nothing)
        buf === nothing && return nothing
        sc = run_state.ct_local_audit_scratch[bid]
        buf.split_correction = ct_local_audit_split_correction!(
            sc.split_correction, rhs5, cfg.lcell, dt,
        )
        return buf
    end

    # Phase 1F host guard: the replay indexes the block arrays directly, which is
    # only valid on the CPU backend (GPUArray == Array). On a device backend the
    # owner arrays are CuArray/ROCArray; we skip the replay (documented scope).
    function rface_host_ok(b)
        if run_state._ct_local_rusanov_enabled == false
            return false
        end
        ok = (b.U isa Array && b.Q isa Array && b.ϕ isa Array &&
              b.Areai isa Array && b.Areaj isa Array && b.Areak isa Array &&
              b.nxi isa Array && b.nxj isa Array && b.nxk isa Array)
        ok = ok && b.Bx_face isa Array &&
             b.By_face isa Array && b.Bz_face isa Array
        # Total-field CT runs intentionally do not allocate B0 caches.  The
        # replay accepts `nothing` for those inputs; split-field runs still
        # require the complete background face/cell cache.
        split_active = isdefined((@__MODULE__), :external_magnetic_background_splitting) &&
                       Bool((@__MODULE__).external_magnetic_background_splitting)
        if split_active
            ok = ok && b.B0_cell !== nothing &&
                 b.B0x_face !== nothing && b.B0y_face !== nothing &&
                 b.B0z_face !== nothing
        end
        ok = ok && b.stencil_i isa Array && b.stencil_j isa Array && b.stencil_k isa Array
        return ok
    end

    # face-B before/base/loop-curl (pre) and after (post) around the CT update.
    run_state._ct_local_audit_faceb! = function(state, stage::Int, bid::Int, mode::Int32)
        cfg = _ct_local_audit_target()
        cfg === nothing && return nothing
        cfg.block == bid || return nothing
        haskey(run_state.blocks, bid) || return nothing
        b = run_state.blocks[bid]
        b.Bx_face === nothing && return nothing
        aud = get(state, :_ct_local_audit, nothing)
        aud === nothing && return nothing
        buf = get(aud, stage, nothing)
        buf === nothing && return nothing
        f = ct_local_audit_faceb!(
            run_state.ct_local_audit_scratch[bid].faceb, b, cfg.lcell, mode,
        )
        mode == Int32(1) ? (buf.fb_before = f) : (buf.fb_after = f)
        return buf
    end

    # B4.1 observational solver-side CT-Hodge shared-face power capture.
    # Called only under `@static if CT_SOLVER_HODGE_CAPTURE` (default
    # false), so the default path allocates nothing.  Runs in the co-valid
    # window: after every block's rk_face_b_update (face-B freshly curled,
    # edge-EMF still the same-stage synced values) and before the next stage's
    # rk_edge_emf overwrites the edge-EMF.  Reads the REAL same-stage face-B
    # (combined + stage-base _face_n -> Phi_mid) and REAL same-stage synced
    # edge-EMF, then appends purely diagnostic records to state - never a
    # production U5/CT/pressure write.  Host (Array) blocks only.
    run_state._capture_solver_hodge_stage! = function(blocks, state, stage::Int)
        anycaptured = false
        for (bid, b) in blocks
            ct_solver_hodge_host_ok(b) || continue
            faces = ct_solver_hodge_capture_face_power!(b, bid, Int(stage))
            if !isempty(faces)
                anycaptured = true
                # The per-(step,stage,block) bucket keys with a NamedTuple; the
                # previous Dict{Int,Any} could never accept them (observation
                # storage only - no physics).
                bucket = get!(state, :solver_hodge_faces, Dict{Any,Any}())
                key = (tt=state[:tt], stage=stage, bid=bid)
                push!(get!(bucket, key, Any[]), faces...)
            end
        end
        return anycaptured
    end

    # T2 snapshot after the CT face-B update, before cell-B recovery.
    run_state._ct_local_audit_after_face_update! = function(state, stage::Int)
        cfg = _ct_local_audit_target()
        cfg === nothing && return nothing
        haskey(run_state.blocks, cfg.block) || return nothing
        b = run_state.blocks[cfg.block]
        b.Bx_face === nothing && return nothing
        aud = get(state, :_ct_local_audit, nothing)
        aud === nothing && return nothing
        buf = get(aud, stage, nothing)
        buf === nothing && return nothing
        v = ct_local_audit_snapshot!(
            run_state.ct_local_audit_scratch[cfg.block].snap, b, cfg.lcell,
            cfg.split_active,
        )
        ct_local_audit_snap!(buf, :t2, v)
        return buf
    end

    # T3 snapshot after cell-B recovery + stage sync. Emission is deferred to
    # the T5 boundary (next-stage seed / step end) so the record carries the
    # full T0..T5 window; this keeps the log a single coherent per-stage block.
    run_state._ct_local_audit_after_recovery! = function(state, stage::Int)
        cfg = _ct_local_audit_target()
        cfg === nothing && return nothing
        haskey(run_state.blocks, cfg.block) || return nothing
        b = run_state.blocks[cfg.block]
        b.Bx_face === nothing && return nothing
        aud = get(state, :_ct_local_audit, nothing)
        aud === nothing && return nothing
        buf = get(aud, stage, nothing)
        buf === nothing && return nothing
        v = ct_local_audit_snapshot!(
            run_state.ct_local_audit_scratch[cfg.block].snap, b, cfg.lcell,
            cfg.split_active,
        )
        ct_local_audit_snap!(buf, :t3, v)
        return buf
    end

    # T4 snapshot after the rk_positivity node (post positivity / fallback).
    run_state._ct_local_audit_after_positivity! = function(state, stage::Int)
        cfg = _ct_local_audit_target()
        cfg === nothing && return nothing
        haskey(run_state.blocks, cfg.block) || return nothing
        b = run_state.blocks[cfg.block]
        b.Bx_face === nothing && return nothing
        aud = get(state, :_ct_local_audit, nothing)
        aud === nothing && return nothing
        buf = get(aud, stage, nothing)
        buf === nothing && return nothing
        v = ct_local_audit_snapshot!(
            run_state.ct_local_audit_scratch[cfg.block].snap, b, cfg.lcell,
            cfg.split_active,
        )
        ct_local_audit_snap!(buf, :t4, v)
        return buf
    end

    # T5 boundary into the next stage: snapshot at the next-stage seed (before
    # next-stage reconstruction/flux) and emit the finished per-stage record.
    # `fill_t5=false` (used on an aborted step) keeps t5 = NaN and still emits
    # whatever T0..T4 were captured so the failing stage is not lost.
    run_state._ct_local_audit_stage_close! = function(state, stage::Int, fill_t5::Bool=true)
        cfg = _ct_local_audit_target()
        cfg === nothing && return nothing
        haskey(run_state.blocks, cfg.block) || return nothing
        b = run_state.blocks[cfg.block]
        b.Bx_face === nothing && return nothing
        aud = get(state, :_ct_local_audit, nothing)
        aud === nothing && return nothing
        buf = get(aud, stage, nothing)
        buf === nothing && return nothing
        if fill_t5
            v = ct_local_audit_snapshot!(
                run_state.ct_local_audit_scratch[cfg.block].snap, b, cfg.lcell,
                cfg.split_active,
            )
            ct_local_audit_snap!(buf, :t5, v)
        end
        if run_state.ct_local_audit_log !== nothing
            ct_local_audit_emit(
                run_state.ct_local_audit_log, buf,
                Float64(run_state._structured_rk_a(stage)),
                Float64(state[:current_dt]),
            )
            # Phase 1F rface closure emission (best-effort, needs T0/T2 snapshots).
            rf = get(state, :_ct_local_audit_rusanov, nothing)
            rows = rf === nothing ? nothing : get(rf, stage, nothing)
            if rows !== nothing && run_state._ct_local_rusanov_enabled
                b0x = buf.t0[CT_LOCAL_SNAP_B0]
                b0y = buf.t0[CT_LOCAL_SNAP_B0 + 1]
                b0z = buf.t0[CT_LOCAL_SNAP_B0 + 2]
                me_t0 = ct_audit_me_total_snapshot(
                    buf.t0[CT_LOCAL_SNAP_BLS], buf.t0[CT_LOCAL_SNAP_BLS + 1],
                    buf.t0[CT_LOCAL_SNAP_BLS + 2], b0x, b0y, b0z, INV_MU0_SI,
                )
                me_t2 = ct_audit_me_total_snapshot(
                    buf.t2[CT_LOCAL_SNAP_BLS], buf.t2[CT_LOCAL_SNAP_BLS + 1],
                    buf.t2[CT_LOCAL_SNAP_BLS + 2], b0x, b0y, b0z, INV_MU0_SI,
                )
                _rk = Float64(run_state._structured_rk_a(stage))
                _basesnap = get(state, :_ct_local_audit_base_snap, nothing)
                # Applied (carry-free) same-stage increments under the SSP-RK3
                # update U = Un + a*(updated - Un), A(X) =
                # (X_t2 - X_b) - a*(X_t0 - X_b) with X_b the step-base snapshot
                # (= stage-1 T0). Raw T2-T0 windows include the carry from
                # earlier stages; the flux-applied divergence a*dt*J*L5 closes
                # against A(X), exactly mirroring the legacy
                # ct_local_u5_closure. CT raises B full-dt per stage, so ΔME_CT
                # (me_t2-me_t0 raw) stays authoritative for the magnetic gap
                # while the ledger's magnetic term uses A(ME).
                if _basesnap !== nothing
                    me_b = ct_audit_me_total_snapshot(
                        _basesnap[CT_LOCAL_SNAP_BLS],
                        _basesnap[CT_LOCAL_SNAP_BLS + 1],
                        _basesnap[CT_LOCAL_SNAP_BLS + 2],
                        b0x, b0y, b0z, INV_MU0_SI,
                    )
                    _dke = ct_audit_applied_increment(
                        _basesnap[CT_LOCAL_SNAP_KINETIC],
                        buf.t0[CT_LOCAL_SNAP_KINETIC],
                        buf.t2[CT_LOCAL_SNAP_KINETIC], _rk,
                    )
                    _deint = ct_audit_applied_increment(
                        _basesnap[CT_LOCAL_SNAP_INT_LS],
                        buf.t0[CT_LOCAL_SNAP_INT_LS],
                        buf.t2[CT_LOCAL_SNAP_INT_LS], _rk,
                    )
                    _dme = ct_audit_applied_increment(me_b, me_t0, me_t2, _rk)
                    _du5_obs = ct_audit_applied_increment(
                        _basesnap[CT_LOCAL_SNAP_U5],
                        buf.t0[CT_LOCAL_SNAP_U5],
                        buf.t2[CT_LOCAL_SNAP_U5], _rk,
                    )
                else
                    # Defensive fallback (no base snapshot): raw T0..T2 window.
                    _dke = buf.t2[CT_LOCAL_SNAP_KINETIC] - buf.t0[CT_LOCAL_SNAP_KINETIC]
                    _deint = buf.t2[CT_LOCAL_SNAP_INT_LS] - buf.t0[CT_LOCAL_SNAP_INT_LS]
                    _dme = me_t2 - me_t0
                    _du5_obs = buf.t2[CT_LOCAL_SNAP_U5] - buf.t0[CT_LOCAL_SNAP_U5]
                end
                _u5c = ct_local_audit_stage_derived(
                    buf, _rk,
                    Float64(state[:current_dt]),
                )
                ct_local_audit_rusanov_emit(
                    run_state.ct_local_audit_log, rows, buf.jac,
                    Float64(state[:current_dt]), me_t0, me_t2,
                    _dke, _deint;
                    observed_delta_u5=_du5_obs,
                    rk_carry=_u5c[1][3],
                    rk_coeff=_rk,
                    delta_me_applied=_dme,
                )
            end
        end
        delete!(aud, stage)
        _rusanov = get(state, :_ct_local_audit_rusanov, nothing)
        _rusanov === nothing || delete!(_rusanov, stage)
        return nothing
    end

    # ── Phase 1E: default-OFF read-only global first-bad-cell locator. ─────────
    # Reuses the production floor-positivity kernel (reads U/Q, writes only the
    # diagnostic meta/values buffers, which we reset) to find the FIRST real
    # cell with rho<floor | p<floor | !finite at the moment of a strict
    # positivity abort. Bound to the exact production detection (Q-based B_Q,
    # same density/pressure floors), so it reports the same cells the solver
    # would trip on. Enabled only via OPENCFD_CT_FIRST_VIOLATION; when disabled
    # it allocates nothing, launches nothing and writes nothing.
    _ct_first_violation_enabled =
        lowercase(get(ENV, "OPENCFD_CT_FIRST_VIOLATION", "false")) in
        ("1", "true", "yes", "on")
    run_state._ct_fofc_anchor_diagnostic_enabled =
        lowercase(get(ENV, "OPENCFD_CT_FOFC_ANCHOR_DIAGNOSTIC", "false")) in
        ("1", "true", "yes", "on")
    run_state._ct_first_violation_locate! = function(state)
        _ct_first_violation_enabled || return nothing
        for (bid, b) in run_state.blocks
            (b.U === nothing || b.Q === nothing || b.x === nothing) && continue
            ct_reset_positivity_violation!(
                run_state.shared_ct_pos_meta, run_state.shared_ct_pos_values)
            _nb = (
                cld(b.Nx, nthreads[1]),
                cld(b.Ny, nthreads[2]),
                cld(b.Nz, nthreads[3]),
            )
            @gpu_launch threads=nthreads blocks=_nb ct_check_cell_floor_positivity_kernel!(
                run_state.shared_ct_pos_meta, run_state.shared_ct_pos_values,
                b.U, b.Q, b.x, b.y, b.z,
                FT(γ), FT(density_floor), FT(pressure_floor), FT(Rg),
                CT_POS_SITE_FINALIZE_FLOOR,
                Int32(b.Nx), Int32(b.Ny), Int32(b.Nz),
                b.E_pert, b.B0_cell, b.rho_e_aux,
            )
            gpu_sync()
            _mh, _vh = ct_positivity_snapshot(
                run_state.shared_ct_pos_meta, run_state.shared_ct_pos_values)
            if _mh[1] != Int32(0)
                @printf(
                    "PHASE1E_FIRST_VIOLATION step=%d rk=%d rank=%d block=%d idx=(%d,%d,%d) lcell=(%d,%d,%d) rho=%.6e KE=%.6e ME=%.6e raw_ei=%.6e raw_p=%.6e U5=%.6e\n",
                    state[:tt], get(state, :rk_stage, 0), run_state.world_rank, bid,
                    _mh[5], _mh[6], _mh[7],
                    Int(_mh[5]) - Int32(NG), Int(_mh[6]) - Int32(NG),
                    Int(_mh[7]) - Int32(NG),
                    _vh[1], _vh[2], _vh[3], _vh[4], _vh[5], _vh[10],
                )
                flush(stdout)
            end
        end
        return nothing
    end
    return nothing
end
