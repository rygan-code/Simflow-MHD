# Original RK source candidate and cell-transport publication operations.
# Source accumulation is private; cell transport retains its original source/U/
# carrier and E_pert writes.
# This extraction does not introduce whole-step rollback or delay publication.

# Builtin legacy region/controller selection stays in the assembler below.
# This numerical adapter receives explicit borrowed inputs and only writes the
# private full-state candidate and unweighted Euler carrier increments. Fringe
# reads the evaluation conservative state, never the already-forced candidate.
function apply_structured_builtin_rk_sources!(source::SourceContext, forcing, launch)
    @static if !@isdefined(ENABLE_FLOW_CONTROL_MODULE) || ENABLE_FLOW_CONTROL_MODULE
    source.phase == :rk && source.form == :rate ||
        throw(ArgumentError("builtin RK sources require a rate evaluation context"))
    geometry = source.geometry
    require_private_source_buffer(launch.rate,source.candidate,"source rate/candidate")
    require_private_source_buffer(launch.rate,source.conservative,"source rate/evaluation")
    require_private_source_buffer(launch.rate,source.primitive,"source rate/primitive")
    require_private_source_buffer(launch.rate,source.energy,"source rate/energy")
    require_private_source_buffer(launch.rate,source.internal,"source rate/internal")
    nb_l = (
        Int32(cld(geometry.Nx+2*NG, launch.light[1])),
        Int32(cld(geometry.Ny+2*NG, launch.light[2])),
        Int32(cld(geometry.Nz+2*NG, launch.light[3])),
    )
    apply_trip = hasproperty(forcing, :trip) && Bool(forcing.trip)
    if forcing.enabled || apply_trip || forcing.omega_x != zero(FT)
        nb_f = (
            cld(geometry.Nx, launch.forcing[1]),
            cld(geometry.Ny, launch.forcing[2]),
            cld(geometry.Nz, launch.forcing[3]),
        )
        if forcing.omega_x != zero(FT)
            @gpu_launch threads=launch.forcing blocks=nb_f zero_dU_forced_kernel!(
                launch.rate, geometry.Nx, geometry.Ny, geometry.Nz,
            )
            @gpu_launch threads=launch.light blocks=nb_l Volume_force_kernel!(
                launch.rate, source.primitive, geometry.y, geometry.z,
                geometry.Nx, geometry.Ny, geometry.Nz, forcing.omega_x,
            )
            if forcing.enabled && forcing.mode == 1
                Apply_bulk_force!(
                    launch.rate, source.primitive, forcing.forcex,
                    forcing.flowx, source.interval,
                    geometry.Nx, geometry.Ny, geometry.Nz,
                )
            elseif forcing.enabled && forcing.mode == 2
                Apply_const_massflux_force!(
                    launch.rate, source.primitive, forcing.cmf_f1,
                    geometry.Nx, geometry.Ny, geometry.Nz,
                )
            elseif forcing.enabled && (forcing.mode == 3 || forcing.mode == 4 ||
                   forcing.cebl)
                force_update = forcing.mode == 4 ?
                    Apply_selected_deschamps_pipe_force! : Apply_deschamps_pipe_force!
                force_update(
                    launch.rate, source.primitive, forcing.deschamps_f1, forcing.deschamps_flowx,
                    source.interval, geometry.Nx, geometry.Ny, geometry.Nz,
                )
            end
            if apply_trip
                Apply_trip_force!(
                    launch.rate, source.primitive, geometry.x, geometry.y, geometry.z,
                    geometry.Nx, geometry.Ny, geometry.Nz, source.time,
                )
            end
            @gpu_launch threads=launch.light blocks=nb_l add_source_kernel!(
                source.candidate, launch.rate, source.interval,
                geometry.Vol, geometry.Nx, geometry.Ny, geometry.Nz, source.energy, source.internal, source.primitive,
            )
        else
            if forcing.enabled && forcing.mode == 1
                @gpu_launch threads=launch.forcing blocks=nb_f zero_dU_forced_kernel!(
                    launch.rate, geometry.Nx, geometry.Ny, geometry.Nz,
                )
                Apply_bulk_force!(
                    launch.rate, source.primitive, forcing.forcex, forcing.flowx,
                    source.interval, geometry.Nx, geometry.Ny, geometry.Nz,
                )
                if apply_trip
                    Apply_trip_force!(
                        launch.rate, source.primitive, geometry.x, geometry.y, geometry.z,
                        geometry.Nx, geometry.Ny, geometry.Nz, source.time,
                    )
                end
                @gpu_launch threads=launch.light blocks=nb_l add_source_kernel!(
                    source.candidate, launch.rate, source.interval,
                    geometry.Vol, geometry.Nx, geometry.Ny, geometry.Nz, source.energy, source.internal, source.primitive,
                )
            elseif forcing.enabled && forcing.mode == 2
                @gpu_launch threads=launch.forcing blocks=nb_f zero_dU_forced_kernel!(
                    launch.rate, geometry.Nx, geometry.Ny, geometry.Nz,
                )
                Apply_const_massflux_force!(
                    launch.rate, source.primitive, forcing.cmf_f1,
                    geometry.Nx, geometry.Ny, geometry.Nz,
                )
                if apply_trip
                    Apply_trip_force!(
                        launch.rate, source.primitive, geometry.x, geometry.y, geometry.z,
                        geometry.Nx, geometry.Ny, geometry.Nz, source.time,
                    )
                end
                @gpu_launch threads=launch.light blocks=nb_l add_source_kernel!(
                    source.candidate, launch.rate, source.interval,
                    geometry.Vol, geometry.Nx, geometry.Ny, geometry.Nz, source.energy, source.internal, source.primitive,
                )
            elseif forcing.enabled && (forcing.mode == 3 || forcing.mode == 4 || forcing.cebl)
                if forcing.mode == 4
                    source.energy === nothing && source.internal === nothing ||
                        error("Pipe mode-4 source is hydrodynamic only")
                    Apply_selected_fused_deschamps_pipe_force!(
                        source.candidate, source.primitive, forcing.deschamps_f1, forcing.deschamps_flowx,
                        source.interval, geometry.Nx, geometry.Ny, geometry.Nz,
                    )
                else
                    @gpu_launch threads=launch.forcing blocks=nb_f fused_deschamps_source_kernel!(
                        source.candidate, source.primitive, forcing.deschamps_f1, forcing.deschamps_flowx,
                        source.interval, geometry.Nx, geometry.Ny, geometry.Nz,
                        source.energy, source.internal,
                    )
                end
                if apply_trip
                    @gpu_launch threads=launch.forcing blocks=nb_f zero_dU_forced_kernel!(
                        launch.rate, geometry.Nx, geometry.Ny, geometry.Nz,
                    )
                    Apply_trip_force!(
                        launch.rate, source.primitive, geometry.x, geometry.y, geometry.z,
                        geometry.Nx, geometry.Ny, geometry.Nz, source.time,
                    )
                    @gpu_launch threads=launch.light blocks=nb_l add_source_kernel!(
                        source.candidate, launch.rate, source.interval,
                        geometry.Vol, geometry.Nx, geometry.Ny, geometry.Nz, source.energy, source.internal, source.primitive,
                    )
                end
            elseif apply_trip
                @gpu_launch threads=launch.forcing blocks=nb_f zero_dU_forced_kernel!(
                    launch.rate, geometry.Nx, geometry.Ny, geometry.Nz,
                )
                Apply_trip_force!(
                    launch.rate, source.primitive, geometry.x, geometry.y, geometry.z,
                    geometry.Nx, geometry.Ny, geometry.Nz, source.time,
                )
                @gpu_launch threads=launch.light blocks=nb_l add_source_kernel!(
                    source.candidate, launch.rate, source.interval,
                    geometry.Vol, geometry.Nx, geometry.Ny, geometry.Nz, source.energy, source.internal, source.primitive,
                )
            end
        end
    end
    if forcing.fringe && forcing.fringe_target !== nothing
        @gpu_launch threads=launch.light blocks=nb_l zero_dU_forced_kernel!(
            launch.rate, geometry.Nx, geometry.Ny, geometry.Nz,
        )
        @gpu_launch threads=launch.light blocks=nb_l fringe_forcing_kernel!(
            launch.rate, source.conservative, forcing.fringe_target,
            forcing.fringe_lambda, geometry.Nx, geometry.Ny, geometry.Nz, source.interval,
        )
        @gpu_launch threads=launch.light blocks=nb_l add_source_kernel!(
            source.candidate, launch.rate, source.interval,
            geometry.Vol, geometry.Nx, geometry.Ny, geometry.Nz, source.energy, source.internal, source.primitive,
        )
    end
    if forcing.hit
        @gpu_launch threads=launch.light blocks=nb_l zero_dU_forced_kernel!(
            launch.rate, geometry.Nx, geometry.Ny, geometry.Nz,
        )
        Apply_HIT_forcing!(
            launch.rate, source.primitive, forcing.hit_amplitude,
            forcing.hit_means[1], forcing.hit_means[2], forcing.hit_means[3],
            forcing.hit_means[4], forcing.hit_means[5], forcing.hit_means[6],
            geometry.Nx, geometry.Ny, geometry.Nz,
        )
        @gpu_launch threads=launch.light blocks=nb_l add_source_kernel!(
            source.candidate, launch.rate, source.interval,
            geometry.Vol, geometry.Nx, geometry.Ny, geometry.Nz, source.energy, source.internal, source.primitive,
        )
    end
    end
    return nothing
end

function build_structured_rk_source_candidate!(task, b, stage::Integer, bid::Integer)
    state = task.step
    if task.diagnostics._ct_local_audit_enabled
        task.operations.replay_before_update!(state,
            stage,bid)
    end
    # Inactive sources read the committed state for optional budget
    # sampling without allocating or copying a full candidate.
    source_u = b.U
    source_energy = nothing
    source_internal = nothing
    if task.operations.structured_rk_source_active[bid]
        source_u = get!(task.workspace.structured_rk_source_buffers, bid) do
            gpu_zeros(FT, size(b.U)...)
        end
        require_private_source_buffer(source_u,b.Q,"source candidate/Q block $bid")
        b.E_pert === nothing || require_private_source_buffer(
            source_u,b.E_pert,"source candidate/Epert block $bid")
        b.rho_e_aux === nothing || require_private_source_buffer(
            source_u,b.rho_e_aux,"source candidate/aux block $bid")
        if b.E_pert !== nothing
            source_energy = get!(task.workspace.structured_source_energy_increments,bid) do
                similar(b.E_pert)
            end
            require_private_source_buffer(source_energy,b.E_pert,"source energy block $bid")
            require_private_source_buffer(source_energy,b.U,"source energy/U block $bid")
            require_private_source_buffer(source_energy,b.Q,"source energy/Q block $bid")
            b.rho_e_aux === nothing || require_private_source_buffer(
                source_energy,b.rho_e_aux,"source energy/aux block $bid")
        end
        if b.rho_e_aux !== nothing
            source_internal = get!(task.workspace.structured_source_internal_increments,bid) do
                similar(b.rho_e_aux)
            end
            require_private_source_buffer(source_internal,b.rho_e_aux,"source internal block $bid")
            require_private_source_buffer(source_internal,b.U,"source internal/U block $bid")
            require_private_source_buffer(source_internal,b.Q,"source internal/Q block $bid")
            b.E_pert === nothing || require_private_source_buffer(
                source_internal,b.E_pert,"source internal/Epert block $bid")
            source_energy === nothing || require_private_source_buffer(
                source_internal,source_energy,"source internal/energy block $bid")
        end
    end
    current_dt_local = state[:current_dt]
    active_time_local = LTS ? state[:active_time] : structured_rk_source_time(
        structured_rk_step_parameters(state), stage,
    )
    source_dt = LTS ? b.LTS_dt : current_dt_local
    if task.operations.structured_rk_source_active[bid]
        # Validate the entire source borrow before the first seed/fill. A bad
        # cached carrier or rate must not corrupt another private workspace.
        for reference in (source_u,b.U,b.Q,source_energy,source_internal)
            require_private_source_buffer(task.workspace.shared_dU_forced,
                reference,"source rate block $bid")
        end
        if source_energy !== nothing
            size(source_energy) == size(b.U)[1:3] || throw(ArgumentError(
                "RK source energy increment shape $(size(source_energy)) does not match cell grid $(size(b.U)[1:3]) for block $bid",
            ))
            require_private_source_buffer(source_energy,source_u,"source energy/candidate block $bid")
        end
        if source_internal !== nothing
            size(source_internal) == size(b.U)[1:3] || throw(ArgumentError(
                "RK source internal increment shape $(size(source_internal)) does not match cell grid $(size(b.U)[1:3]) for block $bid",
            ))
            require_private_source_buffer(source_internal,source_u,"source internal/candidate block $bid")
        end
        seed_source_candidate!(source_u,b.U,"block $bid")
        source_energy === nothing || fill!(source_energy,zero(FT))
        source_internal === nothing || fill!(source_internal,zero(FT))
        @static if !@isdefined(ENABLE_FLOW_CONTROL_MODULE) || ENABLE_FLOW_CONTROL_MODULE
            omega_x = !_rotating_frame_active ? zero(FT) :
                (isdefined((@__MODULE__), :Omega_x) ? FT((@__MODULE__).Omega_x) : zero(FT))
            precursor_only = isdefined((@__MODULE__), :cebl_forcing) && (@__MODULE__).cebl_forcing
            cebl_main_blocks = isdefined(@__MODULE__, :_cebl_main_block_count) ?
                _cebl_main_block_count(length(task.mesh.Block_Nprocs)) : 5
            f1_use, flowx_use = flow_forcing ? deschamps_block_parameters(
                b.id, precursor_only, state[:deschamps_f1_val],
                state[:deschamps_flowx_val], cebl_main_blocks,
            ) : (zero(FT),zero(FT))
            hit = test_case == "HIT" || test_case == "MHDHIT"
            forcing = (;enabled=flow_forcing, mode=flow_forcing ? forcing_mode : 0, omega_x,
                trip=isdefined((@__MODULE__), :trip_forcing) && Bool((@__MODULE__).trip_forcing),
                cebl=precursor_only, deschamps_f1=f1_use, deschamps_flowx=flowx_use,
                forcex=flow_forcing && forcing_mode == 1 ? state[:forcex] : zero(FT),
                flowx=flow_forcing && forcing_mode == 1 ? state[:flowx] : zero(FT),
                cmf_f1=flow_forcing && forcing_mode == 2 ? state[:cmf_f1_val] : zero(FT),
                fringe=_fringe_active && b.U_target_fringe !== nothing,
                fringe_target=b.U_target_fringe, fringe_lambda=b.fringe_lambda,
                hit, hit_amplitude=hit ? hit_forcing_A : zero(FT),
                hit_means=hit ? (state[:hit_u_mean],state[:hit_v_mean],state[:hit_w_mean],
                    state[:hit_Bx_mean],state[:hit_By_mean],state[:hit_Bz_mean]) : nothing)
            geometry = (;id=b.id,Nx=b.Nx,Ny=b.Ny,Nz=b.Nz,x=b.x,y=b.y,z=b.z,Vol=b.Vol)
            source = SourceContext(source_u,b.U; primitive=b.Q,geometry,
                interval=source_dt,time=active_time_local,stage,
                weight=structured_rk_weight(FT,stage),block=bid,phase=:rk,form=:rate,
                energy=source_energy,internal=source_internal)
            apply_structured_builtin_rk_sources!(source,forcing,
                (;light=task.workspace.threads_light,forcing=nthreads,
                    rate=task.workspace.shared_dU_forced))
        end
    end
    return nothing
end

function apply_structured_rk_cell_transport!(task, b, stage::Integer, bid::Integer, node)
    state = task.step
    if _ct_energy_budget_enabled
        # The native source builder runs before registered rk_source_after
        # providers. Sample the complete candidate at its real consumer,
        # after every source contribution and before any authority publication.
        source_u = b.U
        if task.operations.structured_rk_source_active[bid]
            source_u = get(task.workspace.structured_rk_source_buffers,bid,nothing)
            require_private_source_buffer(source_u,b.U,"block $bid")
        end
        gpu_sync()
        scratch = task.diagnostics.ct_energy_budget_scratch[bid]
        state[:ct_energy_budget_prediv][bid] = ct_energy_budget_state_sample!(
            scratch.state,source_u,b.Q,b.Vol,b.Nx,b.Ny,b.Nz,nthreads)
        ct_energy_budget_accumulate_flux!(
            scratch.flux,task.workspace.shared_Fx,task.workspace.shared_Fy,task.workspace.shared_Fz,
            task.workspace.shared_Fvx,task.workspace.shared_Fvy,task.workspace.shared_Fvz,
            state[:current_dt],structured_rk_weight(FT,stage),
            b.Nx,b.Ny,b.Nz,nthreads,Int32(2))
        # Block-boundary energy flux. MUST be read here, at the same
        # task-graph node as the mode-2 accumulation: shared_Fx holds
        # ONE block's applied flux at a time, so reading it at any other
        # node would pick up a different block's faces. The full physical
        # divergence already includes planes 1 and N+1. These F-only rates
        # are a decomposition, never an extra addition to total_flux_delta.
        # No fill! here: ct_boundary_energy_budget_store_kernel! writes
        # both slots unconditionally, so a zeroing pass bought nothing.
        # The partial buffer and the BC tuple are cached on the scratch
        # instead of being rebuilt per block per stage.
        ct_boundary_energy_budget_block!(
            scratch.boundary,scratch.boundary_partial,
            task.workspace.shared_Fx,task.workspace.shared_Fy,
            task.workspace.shared_Fz,scratch.boundary_face_bc,
            b.Nx,b.Ny,b.Nz,Int32(STRUCTURED_FLUX_TANGENTIAL_HALO))
    end
    @static if CT_SOLVER_HODGE_CAPTURE && CT_HODGE_RIEMANN_PAIRING && CT_EM_FLUX_CAPTURE
        ct_solver_hodge_flux_pairing_snapshot!(state,stage,bid,
            _ct_em_capture_total(task.workspace.shared_em_x),
            _ct_em_capture_total(task.workspace.shared_em_y),
            _ct_em_capture_total(task.workspace.shared_em_z);
            em_central_x=_structured_capture_component(task.workspace.shared_em_x,2),
            em_central_y=_structured_capture_component(task.workspace.shared_em_y,2),
            em_central_z=_structured_capture_component(task.workspace.shared_em_z,2),
            em_diss_x=_structured_capture_component(task.workspace.shared_em_x,3),
            em_diss_y=_structured_capture_component(task.workspace.shared_em_y,3),
            em_diss_z=_structured_capture_component(task.workspace.shared_em_z,3))
    end
    # Evaluate thermal transport from the immutable stage Q/energy,
    # before either source publication or the hydro RK commit.
    @static if !@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE
        @static if @isdefined(CT_CARRIER_FACE_DIAG) && CT_CARRIER_FACE_DIAG
            diag = get(task.diagnostics.ct_carrier_face_diag, bid, nothing)
            diag === nothing || ct_carrier_face_diag_capture_advection!(
                diag, b, task.workspace.shared_Fx, task.workspace.shared_Fy,
                task.workspace.shared_Fz, state[:current_dt],
                structured_rk_weight(FT,stage), state[:tt],
                task.mesh.world_rank,
            )
        end
        @static if CT_CARRIER_MIN_PROBE
            if !task.diagnostics.ct_carrier_min_probe_hit && b.rho_e_aux !== nothing
                advance_ct_internal_energy!(b,
                    get(task.workspace.structured_source_internal_increments,bid,nothing),
                    state[:current_dt],structured_rk_weight(FT,stage);
                    Fx=task.workspace.shared_Fx,Fy=task.workspace.shared_Fy,Fz=task.workspace.shared_Fz,
                    U=b.U,probe=task.diagnostics.ct_carrier_positivity_probe,
                    bid=Int32(bid),origin=(b.ox,b.oy,b.oz),publish=false)
                p = task.diagnostics.ct_carrier_min_probe[bid]
                ct_carrier_min_launch!(p, b.rho_e_aux_stage, b.Nx, b.Ny, b.Nz, nthreads)
                ct_carrier_context_capture!(
                    p, b.rho_e_aux_n, b.rho_e_aux, b.Q,
                    task.workspace.shared_Fx, task.workspace.shared_Fy, task.workspace.shared_Fz,
                    b.Vol, b.U, b.Nx, b.Ny, b.Nz, nthreads,
                    state[:current_dt], structured_rk_weight(FT,stage), γ)
                publish_ct_internal_energy!(b)
            else
                advance_ct_internal_energy!(b,
                    get(task.workspace.structured_source_internal_increments,bid,nothing),
                    state[:current_dt],structured_rk_weight(FT,stage);
                    Fx=task.workspace.shared_Fx,Fy=task.workspace.shared_Fy,Fz=task.workspace.shared_Fz,
                    U=b.U,probe=task.diagnostics.ct_carrier_positivity_probe,
                    bid=Int32(bid),origin=(b.ox,b.oy,b.oz))
            end
        else
            advance_ct_internal_energy!(b,
                get(task.workspace.structured_source_internal_increments,bid,nothing),
                state[:current_dt],structured_rk_weight(FT,stage);
                Fx=task.workspace.shared_Fx,Fy=task.workspace.shared_Fy,Fz=task.workspace.shared_Fz,
                U=b.U,probe=task.diagnostics.ct_carrier_positivity_probe,
                bid=Int32(bid),origin=(b.ox,b.oy,b.oz))
        end
    end
    # The probe REPORT is deliberately NOT called here. This callback
    # runs once per BLOCK per stage, and the report does a gpu_sync plus
    # a D2H copy of the whole payload, so calling it here cost
    # nblocks * nstages syncs per step and stalled the first stage of
    # job 123192100. It is called once per stage from :rk_stage_sync,
    # after every block's carrier update has landed.
    # F2 ownership barrier: source terms are accumulated in a private
    # candidate.  The divergence/RK callback is the only production
    # publisher back to the committed U buffer.
    if task.operations.structured_rk_source_active[bid]
        source_u = get(task.workspace.structured_rk_source_buffers, bid, nothing)
        publish_source_candidate!(b.U, source_u, "block $bid")
        if b.E_pert !== nothing
            b.E_pert .+= task.workspace.structured_source_energy_increments[bid]
        end
    end
    current_dt_local = state[:current_dt]
    rk_a = structured_rk_weight(FT,stage)
    div_threads = USE_CPU ? nthreads : (
        USE_ROCM ? (Int32(64), Int32(2), Int32(1)) :
        (b.Nz <= 1 ? (Int32(32), Int32(8), Int32(1)) : (Int32(32), Int32(4), Int32(2)))
    )
    nb_f = (
        cld(b.Nx, div_threads[1]),
        cld(b.Ny, div_threads[2]),
        cld(b.Nz, div_threads[3]),
    )
    reset_positivity_deferred = false
    multi_rank_strict = isdefined(@__MODULE__, :MPI) &&
        isdefined(MPI, :Initialized) && isdefined(MPI, :Comm_size) &&
        MPI.Initialized() && MPI.Comm_size(MPI.COMM_WORLD) > 1
    defer_positivity = !(equation_type == :MHD && ct_mode) &&
        !debug_nan && !CT_INTERFACE_TRACE_ENABLED && !_ct_energy_budget_enabled &&
        !(CT_EM_FLUX_CAPTURE && CT_PRODUCER_FLUX_CAPTURE &&
          (CT_EM_FINAL_WRITE_REPORT || task.diagnostics.ct_em_prod_cfg.enabled))
    if defer_positivity
        if multi_rank_strict
            if get(state, :rk_pos_reset_epoch, (-1, -1)) != (state[:tt], stage)
                reset_positivity_diagnostics!(task.workspace.shared_positivity_count)
                state[:rk_pos_reset_epoch] = (state[:tt], stage)
            end
        else
            if get(state, :rk_pos_reset_step, -1) != state[:tt]
                reset_positivity_diagnostics!(task.workspace.shared_positivity_count)
                state[:rk_pos_reset_step] = state[:tt]
            end
        end
        state[:rk_positivity_deferred] = true
        reset_positivity_deferred = true
    else
        reset_positivity_diagnostics!(task.workspace.shared_positivity_count)
    end
    if LTS
        nb_l = (
            Int32(cld(b.Nx+2*NG, task.workspace.threads_light[1])),
            Int32(cld(b.Ny+2*NG, task.workspace.threads_light[2])),
            Int32(cld(b.Nz+2*NG, task.workspace.threads_light[3])),
        )
        @gpu_launch threads=task.workspace.threads_light blocks=nb_l div_LTS(
            b.U, task.workspace.shared_Fx, task.workspace.shared_Fy, task.workspace.shared_Fz,
            task.workspace.shared_Fvx, task.workspace.shared_Fvy, task.workspace.shared_Fvz, b.LTS_dt, b.Vol,
            b.Nx, b.Ny, b.Nz,
        )
        @gpu_launch threads=task.workspace.threads_light blocks=nb_l linComb_clip_prim(
            b.U, b.Un, b.Q,
            task.workspace.shared_positivity_count,
            Ncell_cons, rk_a, one(FT)-rk_a,
            b.Nx, b.Ny, b.Nz,
        )
    else
        @static if equation_type == :MHD
            @gpu_launch threads=div_threads blocks=nb_f div_rk_clip_prim(
                b.U, b.Un, b.Q,
                task.workspace.shared_Fx, task.workspace.shared_Fy, task.workspace.shared_Fz,
                task.workspace.shared_Fvx, task.workspace.shared_Fvy, task.workspace.shared_Fvz,
                task.workspace.shared_positivity_count,
                current_dt_local, b.Vol, rk_a,
                b.Nx, b.Ny, b.Nz,
                b.B0_cell,
                (b.Bx_face, b.By_face, b.Bz_face),
                (b.Areai, b.nxi, b.nyi, b.nzi,
                 b.Areaj, b.nxj, b.nyj, b.nzj,
                 b.Areak, b.nxk, b.nyk, b.nzk),
                b.E_pert, b.rho_e_aux, b.E_pert_n,
            )
        else
            @gpu_launch threads=div_threads blocks=nb_f div_rk_clip_prim(
                b.U, b.Un, b.Q,
                task.workspace.shared_Fx, task.workspace.shared_Fy, task.workspace.shared_Fz,
                task.workspace.shared_Fvx, task.workspace.shared_Fvy, task.workspace.shared_Fvz,
                task.workspace.shared_positivity_count,
                current_dt_local, b.Vol, rk_a,
                b.Nx, b.Ny, b.Nz,
            )
        end
    end
    reset_positivity_deferred || gpu_sync()
    @static if CT_INTERFACE_TRACE_ENABLED
        if task.diagnostics.ct_interface_trace_scratch !== nothing &&
           ct_interface_trace_target_matches(
               task.diagnostics.ct_interface_trace_cfg, state[:tt], stage, bid,
           )
            # The divergence callback is the last consumer of the
            # shared applied flux for this block.
            ct_interface_trace_snapshot_final_flux!(
                task.diagnostics.ct_interface_trace_scratch.final_flux,
                task.workspace.shared_Fx, task.workspace.shared_Fy, task.workspace.shared_Fz,
                task.diagnostics.ct_interface_trace_cfg.lcell,
            )
        end
    end
    # EM final-write validation: after the divergence has ACTUALLY
    # written U from shared_Fx/Fy/Fz, verify at the same site that the
    # written total-energy flux exactly matches the captured applied
    # decomposition (G-A bitwise) and the EM EM scalar matches the EM
    # part of that decomposition (G-B roundoff). The report has its own
    # compile-time selection; both captures remain prerequisites. Required
    # stage saving below is independent of that observational selection.
    @static if CT_SPLIT_ENERGY_CLOSURE
        save_ct_stage_flux_capture!(task.workspace.ct_stage_flux_captures[bid],
            (task.workspace.shared_em_x,task.workspace.shared_em_y,task.workspace.shared_em_z),
            (task.workspace.shared_producer_flux_x,task.workspace.shared_producer_flux_y,task.workspace.shared_producer_flux_z))
    end
    @static if (!@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE) &&
               (!@isdefined(ENABLE_DIAGNOSTICS_MODULE) || ENABLE_DIAGNOSTICS_MODULE) &&
               CT_EM_FLUX_CAPTURE && CT_PRODUCER_FLUX_CAPTURE && CT_EM_FINAL_WRITE_REPORT
        if task.mesh.world_rank == 0 && state[:tt] == 1 && stage == 1
            _em_ledger = ct_em_validate_final_writes!(
                task.workspace.shared_Fx, task.workspace.shared_Fy, task.workspace.shared_Fz,
                task.workspace.shared_em_x, task.workspace.shared_em_y, task.workspace.shared_em_z,
                task.workspace.shared_producer_flux_x, task.workspace.shared_producer_flux_y, task.workspace.shared_producer_flux_z,
                b.Nx, b.Ny, b.Nz,
            )
            # Production G-A/G-B ledger (observational): the written
            # Fx/Fy/Fz[..,5] must bitwise match the captured applied total
            # and recompose central+diss to roundoff.  Report once at the
            # first stage of step 1 so the production smoke shows the
            # capture provenance holds on the real path.
            println(
                ">>> COMPATIBLE-GA block=$bid " *
                "total5_mismatch=$(_em_ledger.count_total5_mismatch) " *
                "by_direction=($(_em_ledger.count_total5_mismatch_x)," *
                "$(_em_ledger.count_total5_mismatch_y)," *
                "$(_em_ledger.count_total5_mismatch_z)) " *
                "max_total5_abs_err=$(_em_ledger.max_total5_abs_err) " *
                "max_total5_rel_err=$(_em_ledger.max_total5_rel_err) " *
                "em_mismatch=$(_em_ledger.count_em_mismatch) " *
                "nonfinite=$(_em_ledger.count_nonfinite) " *
                "max_em_rel_err=$(_em_ledger.max_em_rel_err)",
            )
        end
    end
    # EM production capture emission (default OFF): regenerate the
    # three-snapshot target/control `.dat` captures from the REAL
    # production run at this stage's final-write point.
    if CT_EM_FLUX_CAPTURE && CT_PRODUCER_FLUX_CAPTURE &&
       task.diagnostics.ct_em_prod_cfg.enabled &&
       task.diagnostics.ct_em_prod_cfg.block == bid &&
       task.diagnostics.ct_em_prod_cfg.lcell != (0, 0, 0) &&
       (task.diagnostics.ct_em_prod_cfg.step < 0 || task.diagnostics.ct_em_prod_cfg.step == state[:tt]) &&
       task.diagnostics.ct_em_prod_log !== nothing
        six = ct_em_production_face_records(
            b, task.diagnostics.ct_em_prod_cfg.lcell,
            task.workspace.shared_Fx, task.workspace.shared_Fy, task.workspace.shared_Fz,
            task.workspace.shared_em_x, task.workspace.shared_em_y, task.workspace.shared_em_z,
            task.workspace.shared_producer_flux_x, task.workspace.shared_producer_flux_y, task.workspace.shared_producer_flux_z,
            Int(STRUCTURED_FLUX_TANGENTIAL_HALO),
            stage, state[:tt],
        )
        ct_em_production_emit(
            task.diagnostics.ct_em_prod_log, six;
            cell_label=string(task.diagnostics.ct_em_prod_cfg.cell),
        )
        flush(task.diagnostics.ct_em_prod_log)
    end
    @static if !(equation_type == :MHD && ct_mode)
        if !reset_positivity_deferred
            if multi_rank_strict
                pos_report = positivity_report_or_throw!(
                    task.workspace.shared_positivity_count;
                    context="structured taskgraph rank=$(task.mesh.world_rank) " *
                            "block=$bid step=$(state[:tt]) RK=$stage",
                    defer_throw=true,
                )
                if pos_report.message !== nothing &&
                   get(state, :rk_positivity_violation, nothing) === nothing
                    state[:rk_positivity_violation] = pos_report.message
                end
            else
                positivity_report_or_throw!(
                    task.workspace.shared_positivity_count;
                    context="structured taskgraph rank=$(task.mesh.world_rank) " *
                            "block=$bid step=$(state[:tt]) RK=$stage",
                )
            end
        end
    end
    @check_nan(b.U, "U after task graph divergence/RK",
               b.id, task.mesh.world_rank, state[:tt], task.diagnostics)
    task.diagnostics._ct_local_audit_div!(state, stage, bid)
    task.diagnostics._ct_point6_pressure_audit_node!(
        state, node, :new_u_old_face_b_stale_q; bid=bid,
    )
    return nothing
end
