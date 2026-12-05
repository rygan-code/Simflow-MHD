if !@isdefined(CT_POSITIVITY_DIAGNOSTICS)
    Base.include(@__MODULE__, joinpath(@__DIR__, "..", "..", "core", "config", "reconstruction_config.jl"))
end

@inline function structured_interface_filter_stage_eligible(
    step::Integer, rk_stage::Integer;
    implicit_active::Bool=false,
    resistive_active::Bool=false,
    post_active::Bool=false,
)
    return step > 0 && 1 <= rk_stage <= 3 &&
           !implicit_active && !resistive_active && !post_active
end

function _structured_block_has_thin_physical_comm(
    bid::Integer, Block_Nprocs, Nx_b, Ny_b, Nz_b, face_bc, connectivity,
)
    dims_global = (Int(Nx_b[bid + 1]), Int(Ny_b[bid + 1]), Int(Nz_b[bid + 1]))
    np = Tuple(Int.(Block_Nprocs[bid + 1]))
    has_physical = any(
        f -> _ct_is_physical_boundary_type(Int32(get(face_bc, (bid, f), BC_INTERBLOCK))),
        1:6,
    )
    has_physical || return false
    has_comm = prod(np) > 1 || !isempty(connectivity)
    has_comm || return false
    return any(d -> fld(dims_global[d], np[d]) < NG, 1:3)
end

function _structured_thin_blocks(task)
    thin_refresh_supported = hasproperty(task.operations, :block_slot!) &&
        hasproperty(task.operations, :boundary_provider) &&
        hasproperty(task.communication, :block_comms) &&
        hasproperty(task.mesh, :Nx_b) &&
        hasproperty(task.mesh, :Ny_b) &&
        hasproperty(task.mesh, :Nz_b) &&
        isdefined(@__MODULE__, :exchange_ghost) &&
        isdefined(@__MODULE__, :c2Prim_ghost) &&
        isdefined(@__MODULE__, :apply_structured_fluid_boundary!)
    thin_refresh_supported || return Int[]
    return [
        bid for bid in 0:(length(task.mesh.Block_Nprocs)-1)
        if _structured_block_has_thin_physical_comm(
            bid, task.mesh.Block_Nprocs, task.mesh.Nx_b, task.mesh.Ny_b, task.mesh.Nz_b,
            task.mesh.face_bc, task.mesh.connectivity,
        )
    ]
end

function _exchange_thin_block_u!(task, thin_blocks)
    sync_state = task.step
    _run_thin_bid! = (bid, failure_domain) -> begin
        b = task.mesh.blocks[bid]
        exchange_ghost(
            b.U, Ncell_cons, task.communication.block_comms[bid], b.Nx, b.Ny, b.Nz,
            b.sbuf_hx, b.sbuf_dx, b.rbuf_hx, b.rbuf_dx,
            b.sbuf_hy, b.sbuf_dy, b.rbuf_hy, b.rbuf_dy,
            b.sbuf_hz, b.sbuf_dz, b.rbuf_hz, b.rbuf_dz;
            sbuf_hx2=b.sbuf_hx2, sbuf_dx2=b.sbuf_dx2,
            rbuf_hx2=b.rbuf_hx2, rbuf_dx2=b.rbuf_dx2,
            sbuf_hy2=b.sbuf_hy2, sbuf_dy2=b.sbuf_dy2,
            rbuf_hy2=b.rbuf_hy2, rbuf_dy2=b.rbuf_dy2,
            sbuf_hz2=b.sbuf_hz2, sbuf_dz2=b.sbuf_dz2,
            rbuf_hz2=b.rbuf_hz2, rbuf_dz2=b.rbuf_dz2,
            compute_fn=nothing,
            progress_trace=task.diagnostics.halo_progress_trace,
            failure_domain=failure_domain,
            periodic_faces=task.mesh._structured_periodic_face_mask(bid),
            rank_coords=(b.rx, b.ry, b.rz),
            rank_dims=Tuple(task.mesh.Block_Nprocs[bid + 1]),
        )
    end
    if hasproperty(task.operations, :block_wave_slot!) && hasproperty(task.operations, :block_waves)
        thin_set = Set(thin_blocks)
        for wave in task.operations.block_waves()
            subwave = Int[bid for bid in wave if bid in thin_set]
            isempty(subwave) && continue
            task.operations.block_wave_slot!(subwave;
                context=(stage=sync_state.rk_stage, step=sync_state.step)) do bid, failure_domain
                _run_thin_bid!(bid, failure_domain)
            end
        end
    else
        for bid in thin_blocks
            task.operations.block_slot!(bid;
                context=(stage=sync_state.rk_stage, step=sync_state.step)) do failure_domain
                _run_thin_bid!(bid, failure_domain)
            end
        end
    end
    gpu_sync()
    Simflow.mark_transport_synchronized!(;stream=:default)
    if !isempty(task.mesh.connectivity)
        copy_ghost_face!(
            task.mesh.blocks, task.mesh.connectivity, task.mesh.Block_Nprocs, task.mesh.rank_offsets,
            task.mesh.Nx_b, task.mesh.Ny_b, task.mesh.Nz_b, :U, Ncell_cons, task.communication.ghost_pool;
            full_range=true, delta_mode=false,
        )
    end
    return nothing
end

function initialize_structured_ghost_transactions!(run_state::StructuredSolverState)
    initialize_structured_boundary_provider!(run_state)
    # The task graph owns the complete two-pass ghost transaction, including
    # the pre-face-B CT bootstrap. No numerical work is hidden in MPI callbacks.
    # Opt-in until the target MPI/GPU combination demonstrates a benefit.
    # Hydro point fluxes have no tangential halo. The normal i/j/k stencil
    # reads [-3,+4], and mode=1 restricts it to committed physical cells.
    run_state.structured_overlap_enabled = isdefined(@__MODULE__, :structured_comm_overlap) &&
        Bool(getfield(@__MODULE__, :structured_comm_overlap)) &&
        equation_type == :compressible && !ct_mode &&
        !run_state.multi_block_mode && length(run_state.blocks) == 1 && isempty(run_state.connectivity) &&
        structured_face_quadrature != STRUCTURED_FACE_POINT6 &&
        STRUCTURED_FLUX_TANGENTIAL_HALO == 0 &&
        any(b -> max(b.Nx,b.Ny,b.Nz) >= 8, values(run_state.blocks))
    run_state.structured_interior_ready = Ref(false)
    run_state.halo_progress_trace = isdefined(@__MODULE__, :structured_halo_progress_trace) ?
        getfield(@__MODULE__, :structured_halo_progress_trace) : nothing

    run_state.structured_taskgraph_sync! = function(
        tt_val; step::Integer=0, rk_stage::Integer=0, compute_fn=nothing,
        interface_filter::Union{Nothing,Bool}=nothing,
    )
        run_state.structured_task_context === nothing && error(
            "structured ghost task graph requested before initialization",
        )

        # Boundary kernels must consume the dt belonging to the active
        # transaction. The outer loop can still hold the previous step's dt.
        sync_dt = run_state.current_dt
        for task_state_ref in (
            run_state.structured_rk_task_state,
            run_state.structured_post_task_state,
            run_state.structured_resistive_task_state,
            run_state.structured_implicit_task_state,
        )
            task_state = task_state_ref[]
            if task_state isa AbstractDict && haskey(task_state, :current_dt)
                sync_dt = task_state[:current_dt]
                break
            end
        end
        allow_interface_filter = interface_filter === nothing ?
            structured_interface_filter_stage_eligible(
                step, rk_stage;
                implicit_active=run_state.structured_implicit_task_state[] !== nothing,
                resistive_active=run_state.structured_resistive_task_state[] !== nothing,
                post_active=run_state.structured_post_task_state[] !== nothing,
            ) : interface_filter
        sync_state = (
            tt_val=tt_val,
            step=step,
            rk_stage=rk_stage,
            current_dt=sync_dt,
            compute_fn=compute_fn,
            allow_interface_filter=allow_interface_filter,
            interface_filter_mutated=Ref(true),
        )
        execution = structured_callback_execution(run_state, sync_state, Val(:ghost))
        run_state.structured_task_sync_state[] = sync_state
        try
            with_structured_task_execution!(run_state.structured_task_context, execution) do
                begin_structured_task_stage!(
                    run_state.structured_task_context,
                    StructuredTaskEpoch(step, rk_stage, 0);
                    seed_resources=[:U_ACTIVE, :FACE_B_HALO],
                )
                run_structured_task_graph!(run_state.structured_task_context.runtime)
            end
        finally
            run_state.structured_task_sync_state[] = nothing
        end
        for (_, b) in run_state.blocks
            @check_nan(
                b.Q, "Q after task graph ghost refresh",
                b.id, run_state.world_rank, tt_val, run_state.diagnostics,
            )
        end
        return nothing
    end

    run_state.sync_blocks! = function(
        tt_val; step::Integer=0, rk_stage::Integer=0, compute_fn=nothing,
        interface_filter::Union{Nothing,Bool}=nothing,
    )
        run_state.structured_taskgraph_sync!(
            tt_val; step=step, rk_stage=rk_stage, compute_fn=compute_fn,
            interface_filter=interface_filter,
        )
        return nothing
    end


    # Topology is fixed for this solve. All ranks select the same graph, even
    # when a rank has no local interface work; cache the component partition.
    run_state.interface_filter_active = structured_interface_filter_active(
        interface_filter_enabled,run_state.connectivity,MPI.COMM_WORLD)
    run_state.filter_components = run_state.interface_filter_active ?
        structured_interface_filter_components(length(run_state.Block_Nprocs),run_state.connectivity) : nothing
    run_state.structured_task_callbacks = Dict{Symbol,Function}()
    # A fresh POINT6 run first needs pointwise energy for the provisional
    # boundary pass, then converts the completed halo state to cell averages
    # exactly once before the first POINT6 derivation.
    run_state.ct_point6_initial_energy_closure_pending = Ref(false)
    run_state.ct_point6_rkl2_energy_closure_pending = Ref(false)
    run_state.ct_point6_physical_fluid_refresh_pending = Ref(false)
    run_state.structured_task_callbacks[:ct_provisional_state] =
        (ctx, rt, node) -> begin
            task = structured_task_execution(ctx)
            if task.operations.structured_task_ct_active && task.workspace.ct_face_state_ready[]
                state = task.step
                task.operations.finalize_ct_provisional_state!(
                    step=state.step, rk_stage=state.rk_stage,
                )
                for (bid, b) in task.mesh.blocks
                    task.diagnostics._structured_ghost_stage_nan_report!(
                        "after_ct_provisional_state", bid, b,
                    )
                end
            end
            StructuredTaskDone
        end
    return nothing
end

@inline function _skip_unmutated_filtered_halo(task)::Bool
    hasproperty(task.step, :interface_filter_mutated) || return false
    task.step.interface_filter_mutated[] && return false
    (!hasproperty(task.step, :compute_fn) || task.step.compute_fn === nothing) || return false
    (hasproperty(task.operations, :structured_task_ct_active) && task.operations.structured_task_ct_active) && return false
    (hasproperty(task.operations, :boundary_provider) && task.operations.boundary_provider.fluid_after !== nothing) && return false
    return true
end

function register_structured_ghost_callbacks!(run_state::StructuredSolverState)
    run_state.structured_task_callbacks[:u_interblock_face_copy] =
        (ctx, rt, node) -> begin
            task = structured_task_execution(ctx)
            _dp_h0 = isdefined(@__MODULE__, :_diag_prof_halo_enter) ?
                _diag_prof_halo_enter(hasproperty(task.step, :rk_stage) ? task.step.rk_stage : 0) : UInt64(0)
            try
                copy_ghost_face!(
                    task.mesh.blocks, task.mesh.connectivity, task.mesh.Block_Nprocs, task.mesh.rank_offsets,
                    task.mesh.Nx_b, task.mesh.Ny_b, task.mesh.Nz_b, :U, Ncell_cons, task.communication.ghost_pool;
                    full_range=false,
                )
            finally
                _dp_h0 != UInt64(0) && isdefined(@__MODULE__, :_diag_prof_halo_exit!) &&
                    _diag_prof_halo_exit!(:halo_face, _dp_h0)
            end
            StructuredTaskDone
        end
    run_state.structured_task_callbacks[:u_physical_boundary] =
        (ctx, rt, node) -> begin
            task = structured_task_execution(ctx)
            state = task.step
            _dp_h0 = isdefined(@__MODULE__, :_diag_prof_halo_enter) ?
                _diag_prof_halo_enter(hasproperty(state, :rk_stage) ? state.rk_stage : 0) : UInt64(0)
            try
            provider = task.operations.boundary_provider
            ct_ready = task.operations.structured_task_ct_active && task.workspace.ct_face_state_ready[]
            bootstrap_exchange = provider.bootstrap_q_exchange &&
                task.operations.structured_task_ct_active && !task.workspace.ct_face_state_ready[]
            bootstrap_exchange && task.operations.sync_ct_initial_q_ghosts!()
            task.operations.couple_cebl!(task.mesh.blocks, task.mesh.world_rank)
            if ct_ready
                for (bid, b) in task.mesh.blocks
                    b.Bx_face === nothing && continue
                    physical_faces, comm_faces, _ = _structured_face_ownership_masks(
                        bid, b, task.mesh.Block_Nprocs, task.mesh.face_bc,
                    )
                    any(physical_faces) || continue
                    Nprocs_b = task.mesh.Block_Nprocs[bid + 1]
                    ct_recover_cell_b_production!(b, b.Nx, b.Ny, b.Nz)
                    ct_recover_physical_ghost_b!(
                        b, b.Nx, b.Ny, b.Nz; physical_faces=physical_faces,
                    )
                    if b.B0_cell !== nothing
                        finalize_structured_ct_physical_ghost_magnetic!(
                            b.Q, Int(b.rx), Int(b.ry), Int(b.rz), b.id,
                            b.Nx, b.Ny, b.Nz, Nprocs_b, task.mesh.face_bc, task.mesh.bc_params,
                            b.B0_cell; comm_faces=comm_faces,
                        )
                    end
                    finalize_structured_ct_wall_ghost_magnetic!(
                        b.Q, Int(b.rx), Int(b.ry), Int(b.rz), b.id,
                        b.Nx, b.Ny, b.Nz, Nprocs_b, task.mesh.face_bc, task.mesh.bc_params,
                        b.nxi, b.nyi, b.nzi, b.nxj, b.nyj, b.nzj, b.nxk, b.nyk, b.nzk;
                        comm_faces=comm_faces,
                    )
                    local_periodic = ct_local_periodic_directions(
                        bid, task.mesh.face_bc, task.mesh.Block_Nprocs, BC_PERIODIC,
                    )
                    ct_fill_periodic_cell_state!(
                        b.Q, Nprim, b.Nx, b.Ny, b.Nz, local_periodic,
                    )
                end
                gpu_sync()
                Simflow.mark_transport_synchronized!(;stream=:default)
            end
            for (bid, b) in task.mesh.blocks
                boundary = structured_ghost_boundary_context(task, b, node, :fluid)
                _, comm_faces, _ = _structured_face_ownership_masks(
                    bid, b, task.mesh.Block_Nprocs, task.mesh.face_bc,
                )
                apply_structured_fluid_boundary!(
                    task.operations.boundary_provider, boundary,
                    @isdefined(dsrfg_params) ? dsrfg_params : default_dsrfg_params,
                    get(task.workspace.external_field_caches, bid, nothing);
                    clamp_comm_faces=comm_faces,
                )
            end
            gpu_sync()
            Simflow.mark_transport_synchronized!(;stream=:default)
            for (bid, b) in task.mesh.blocks
                task.diagnostics._structured_ghost_stage_nan_report!(
                    "after_u_physical_boundary", bid, b,
                )
            end
            if provider.fluid_after !== nothing && node.metadata.phase in provider.fluid_transactions
                for (_, b) in task.mesh.blocks
                    apply_structured_boundary_hook!(provider,
                        structured_ghost_boundary_context(task, b, node, :fluid_after))
                end
            end
            if ct_ready && !task.workspace.ct_point6_initial_energy_closure_pending[] &&
               !task.workspace.ct_point6_rkl2_energy_closure_pending[]
                for (bid, b) in task.mesh.blocks
                    b.Bx_face === nothing && continue
                    physical_faces, comm_faces, _ = _structured_face_ownership_masks(
                        bid, b, task.mesh.Block_Nprocs, task.mesh.face_bc,
                    )
                    any(physical_faces) || continue
                    Nprocs_b = task.mesh.Block_Nprocs[bid + 1]
                    finalize_structured_ct_physical_ghost_energy!(
                        b.U, b.Q, Int(b.rx), Int(b.ry), Int(b.rz), b.id,
                        b.Nx, b.Ny, b.Nz, Nprocs_b, task.mesh.face_bc, task.mesh.bc_params;
                        background_cell=b.B0_cell, comm_faces=comm_faces,
                    )
                end
                task.operations.fill_ct_energy_physical_halos!()
                gpu_sync()
                Simflow.mark_transport_synchronized!(;stream=:default)
            end
            bootstrap_exchange && task.operations.sync_ct_initial_q_ghosts!()
            finally
                _dp_h0 != UInt64(0) && isdefined(@__MODULE__, :_diag_prof_halo_exit!) &&
                    _diag_prof_halo_exit!(:halo_phys_bc, _dp_h0)
            end
            StructuredTaskDone
        end
    run_state.structured_task_callbacks[:u_rank_exchange] =
        (ctx, rt, node) -> begin
            task = structured_task_execution(ctx)
            sync_state = task.step
            _dp_h0 = isdefined(@__MODULE__, :_diag_prof_halo_enter) ?
                _diag_prof_halo_enter(hasproperty(sync_state, :rk_stage) ? sync_state.rk_stage : 0) : UInt64(0)
            try
            # Filtering owns a second U transaction. Launch only in the final
            # transaction, after every possible modification of physical U.
            interior_compute = !task.operations.interface_filter_active ||
                node.metadata.phase == :ghost_filtered ?
                task.step.compute_fn : nothing
            if interior_compute !== nothing && !task.operations.interface_filter_active
                # The skipped filter transaction used to refresh this shell.
                # Canonicalize physical Q after boundary writes, before the
                # reader stream starts; remote ghosts are completed below.
                @static if @isdefined(equation_type) && equation_type == :MHD && ct_mode &&
                           @isdefined(isothermal_mhd) && isothermal_mhd
                    reset_positivity_diagnostics!(
                        task.workspace.shared_positivity_count,
                    )
                end
                for (_, b) in task.mesh.blocks
                    nb = (cld(b.Nx+2*NG,nthreads[1]),cld(b.Ny+2*NG,nthreads[2]),
                          cld(b.Nz+2*NG,nthreads[3]))
                    @static if @isdefined(equation_type) && equation_type == :MHD && ct_mode &&
                               @isdefined(isothermal_mhd) && isothermal_mhd
                        @gpu_launch threads=nthreads blocks=nb c2Prim_ghost(
                            b.U,b.Q,b.Nx,b.Ny,b.Nz,(false,false,false,false,false,false),true,
                            task.workspace.ct_face_state_ready[] ? b.rho_e_aux : nothing,
                            task.workspace.shared_positivity_count,
                            task.workspace.ct_face_state_ready[] ? b.E_pert : nothing,
                            task.workspace.ct_face_state_ready[] ? b.B0_cell : nothing)
                    else
                        @gpu_launch threads=nthreads blocks=nb c2Prim_ghost(
                            b.U,b.Q,b.Nx,b.Ny,b.Nz,(false,false,false,false,false,false),true,
                            task.workspace.ct_face_state_ready[] ? b.rho_e_aux : nothing,
                            nothing,
                            task.workspace.ct_face_state_ready[] ? b.E_pert : nothing,
                            task.workspace.ct_face_state_ready[] ? b.B0_cell : nothing)
                    end
                end
                gpu_sync()
                @static if @isdefined(equation_type) && equation_type == :MHD && ct_mode &&
                           @isdefined(isothermal_mhd) && isothermal_mhd
                    pos_report = positivity_report_or_throw!(
                        task.workspace.shared_positivity_count;
                        context="structured c2Prim_ghost", defer_throw=true,
                    )
                    positivity_abort_collective!(
                        pos_report === nothing ? nothing : pos_report.message;
                        context="structured c2Prim_ghost", comm=MPI.COMM_WORLD,
                    )
                end
                Simflow.mark_transport_synchronized!(;stream=:default)
            end
            sync_state = task.step
            # Every case rank visits the same block waves (disjoint blocks run in parallel).
            _run_rank_exchange_bid! = (bid, failure_domain) -> begin
                b = task.mesh.blocks[bid]
                exchange_ghost(
                    b.U, Ncell_cons, task.communication.block_comms[bid], b.Nx, b.Ny, b.Nz,
                    b.sbuf_hx, b.sbuf_dx, b.rbuf_hx, b.rbuf_dx,
                    b.sbuf_hy, b.sbuf_dy, b.rbuf_hy, b.rbuf_dy,
                    b.sbuf_hz, b.sbuf_dz, b.rbuf_hz, b.rbuf_dz;
                    sbuf_hx2=b.sbuf_hx2, sbuf_dx2=b.sbuf_dx2,
                    rbuf_hx2=b.rbuf_hx2, rbuf_dx2=b.rbuf_dx2,
                    sbuf_hy2=b.sbuf_hy2, sbuf_dy2=b.sbuf_dy2,
                    rbuf_hy2=b.rbuf_hy2, rbuf_dy2=b.rbuf_dy2,
                    sbuf_hz2=b.sbuf_hz2, sbuf_dz2=b.sbuf_dz2,
                    rbuf_hz2=b.rbuf_hz2, rbuf_dz2=b.rbuf_dz2,
                    compute_fn=interior_compute,
                    progress_trace=task.diagnostics.halo_progress_trace,
                    failure_domain=failure_domain,
                    periodic_faces=task.mesh._structured_periodic_face_mask(bid),
                    rank_coords=(b.rx, b.ry, b.rz),
                    rank_dims=Tuple(task.mesh.Block_Nprocs[bid + 1]),
                )
            end
            if hasproperty(task.operations, :block_wave_slot!) && hasproperty(task.operations, :block_waves)
                for wave in task.operations.block_waves()
                    task.operations.block_wave_slot!(wave;
                        context=(stage=sync_state.rk_stage, step=sync_state.step)) do bid, failure_domain
                        _run_rank_exchange_bid!(bid, failure_domain)
                    end
                end
            else
                for bid in 0:(length(task.mesh.Block_Nprocs)-1)
                    task.operations.block_slot!(bid;
                        context=(stage=sync_state.rk_stage, step=sync_state.step)) do failure_domain
                        _run_rank_exchange_bid!(bid, failure_domain)
                    end
                end
            end
            gpu_sync()
            Simflow.mark_transport_synchronized!(;stream=:default)
            for (bid, b) in task.mesh.blocks
                task.diagnostics._structured_ghost_stage_nan_report!(
                    "after_u_rank_exchange", bid, b,
                )
            end
            finally
                _dp_h0 != UInt64(0) && isdefined(@__MODULE__, :_diag_prof_halo_exit!) &&
                    _diag_prof_halo_exit!(:halo_rank, _dp_h0)
            end
            StructuredTaskDone
        end
    run_state.structured_task_callbacks[:u_interblock_full_copy] =
        (ctx, rt, node) -> begin
            task = structured_task_execution(ctx)
            _dp_h0 = isdefined(@__MODULE__, :_diag_prof_halo_enter) ?
                _diag_prof_halo_enter(hasproperty(task.step, :rk_stage) ? task.step.rk_stage : 0) : UInt64(0)
            try
            copy_ghost_face!(
                task.mesh.blocks, task.mesh.connectivity, task.mesh.Block_Nprocs, task.mesh.rank_offsets,
                task.mesh.Nx_b, task.mesh.Ny_b, task.mesh.Nz_b, :U, Ncell_cons, task.communication.ghost_pool;
                full_range=true, delta_mode=true,
            )
            if !isempty(task.mesh.connectivity)
                copy_ghost_face!(
                    task.mesh.blocks, task.mesh.connectivity, task.mesh.Block_Nprocs, task.mesh.rank_offsets,
                    task.mesh.Nx_b, task.mesh.Ny_b, task.mesh.Nz_b, :U, Ncell_cons, task.communication.ghost_pool;
                    full_range=true, delta_mode=true,
                )
            end
            thin_blocks = _structured_thin_blocks(task)
            point6_active_ready = !isempty(thin_blocks) && @static if ct_primitive_recovery == CT_PRIMITIVE_POINT6
                hasproperty(task.operations, :structured_task_ct_active) &&
                task.operations.structured_task_ct_active && task.workspace.ct_face_state_ready[]
            else
                false
            end
            if !isempty(thin_blocks) && !point6_active_ready
                if hasproperty(task.communication, :structured_interior_ready) &&
                   task.communication.structured_interior_ready[]
                    stream = _structured_compute_stream(task.communication)
                    gpu_stream_sync(stream)
                    Simflow.mark_transport_synchronized!(; stream)
                end
                if !task.operations.structured_task_ct_active || task.workspace.ct_face_state_ready[]
                    ct_active_ready = task.operations.structured_task_ct_active &&
                        task.workspace.ct_face_state_ready[]
                    if ct_active_ready
                        task.operations.sync_ct_energy_carriers!()
                        for bid in thin_blocks
                            haskey(task.mesh.blocks, bid) || continue
                            b = task.mesh.blocks[bid]
                            b.Bx_face === nothing && continue
                            physical_faces, comm_faces, _ = _structured_face_ownership_masks(
                                bid, b, task.mesh.Block_Nprocs, task.mesh.face_bc,
                            )
                            Nprocs_b = task.mesh.Block_Nprocs[bid + 1]
                            ct_recover_cell_b_production!(
                                b, b.Nx, b.Ny, b.Nz; include_ghosts=true,
                            )
                            if any(physical_faces)
                                ct_recover_physical_ghost_b!(
                                    b, b.Nx, b.Ny, b.Nz; physical_faces=physical_faces,
                                )
                                if b.B0_cell !== nothing
                                    finalize_structured_ct_physical_ghost_magnetic!(
                                        b.Q, Int(b.rx), Int(b.ry), Int(b.rz), b.id,
                                        b.Nx, b.Ny, b.Nz, Nprocs_b, task.mesh.face_bc, task.mesh.bc_params,
                                        b.B0_cell; comm_faces=comm_faces,
                                    )
                                end
                                finalize_structured_ct_wall_ghost_magnetic!(
                                    b.Q, Int(b.rx), Int(b.ry), Int(b.rz), b.id,
                                    b.Nx, b.Ny, b.Nz, Nprocs_b, task.mesh.face_bc, task.mesh.bc_params,
                                    b.nxi, b.nyi, b.nzi, b.nxj, b.nyj, b.nzj, b.nxk, b.nyk, b.nzk;
                                    comm_faces=comm_faces,
                                )
                            end
                            local_periodic = ct_local_periodic_directions(
                                bid, task.mesh.face_bc, task.mesh.Block_Nprocs, BC_PERIODIC,
                            )
                            ct_fill_periodic_cell_state!(
                                b.Q, Nprim, b.Nx, b.Ny, b.Nz, local_periodic,
                            )
                        end
                        gpu_sync()
                        Simflow.mark_transport_synchronized!(; stream=:default)
                    end
                    @static if @isdefined(equation_type) && equation_type == :MHD && ct_mode &&
                               @isdefined(isothermal_mhd) && isothermal_mhd
                        reset_positivity_diagnostics!(
                            task.workspace.shared_positivity_count,
                        )
                    end
                    for bid in thin_blocks
                        haskey(task.mesh.blocks, bid) || continue
                        b = task.mesh.blocks[bid]
                        physical_faces, comm_faces, _ = ct_active_ready ?
                            _structured_face_ownership_masks(
                                bid, b, task.mesh.Block_Nprocs, task.mesh.face_bc,
                            ) :
                            (ntuple(_ -> false, Val(6)), ntuple(_ -> false, Val(6)), ntuple(_ -> false, Val(6)))
                        nb_loc = (
                            cld(b.Nx+2*NG, nthreads[1]),
                            cld(b.Ny+2*NG, nthreads[2]),
                            cld(b.Nz+2*NG, nthreads[3]),
                        )
                        @static if @isdefined(equation_type) && equation_type == :MHD && ct_mode &&
                                   @isdefined(isothermal_mhd) && isothermal_mhd
                            @gpu_launch threads=nthreads blocks=nb_loc c2Prim_ghost(
                                b.U, b.Q, b.Nx, b.Ny, b.Nz,
                                physical_faces, false,
                                task.workspace.ct_face_state_ready[] ? b.rho_e_aux : nothing,
                                task.workspace.shared_positivity_count,
                                task.workspace.ct_face_state_ready[] ? b.E_pert : nothing,
                                task.workspace.ct_face_state_ready[] ? b.B0_cell : nothing,
                                comm_faces,
                            )
                        else
                            @gpu_launch threads=nthreads blocks=nb_loc c2Prim_ghost(
                                b.U, b.Q, b.Nx, b.Ny, b.Nz,
                                physical_faces, false,
                                task.workspace.ct_face_state_ready[] ? b.rho_e_aux : nothing,
                                nothing,
                                task.workspace.ct_face_state_ready[] ? b.E_pert : nothing,
                                task.workspace.ct_face_state_ready[] ? b.B0_cell : nothing,
                                comm_faces,
                            )
                        end
                    end
                    @static if @isdefined(equation_type) && equation_type == :MHD && ct_mode &&
                               @isdefined(isothermal_mhd) && isothermal_mhd
                        gpu_sync()
                        pos_report = positivity_report_or_throw!(
                            task.workspace.shared_positivity_count;
                            context="structured c2Prim_ghost", defer_throw=true,
                        )
                        positivity_abort_collective!(
                            pos_report === nothing ? nothing : pos_report.message;
                            context="structured c2Prim_ghost", comm=MPI.COMM_WORLD,
                        )
                    end
                end
                for bid in thin_blocks
                    haskey(task.mesh.blocks, bid) || continue
                    b = task.mesh.blocks[bid]
                    boundary = structured_ghost_boundary_context(task, b, node, :fluid)
                    _, comm_faces, _ = _structured_face_ownership_masks(
                        bid, b, task.mesh.Block_Nprocs, task.mesh.face_bc,
                    )
                    apply_structured_fluid_boundary!(
                        task.operations.boundary_provider, boundary,
                        @isdefined(dsrfg_params) ? dsrfg_params : default_dsrfg_params,
                        get(task.workspace.external_field_caches, bid, nothing);
                        skip_comm_faces=comm_faces,
                    )
                end
                gpu_sync()
                Simflow.mark_transport_synchronized!(;stream=:default)
                provider = task.operations.boundary_provider
                if provider.fluid_after !== nothing && node.metadata.phase in provider.fluid_transactions
                    for bid in thin_blocks
                        haskey(task.mesh.blocks, bid) || continue
                        b = task.mesh.blocks[bid]
                        apply_structured_boundary_hook!(provider,
                            structured_ghost_boundary_context(task, b, node, :fluid_after))
                    end
                end
                if task.operations.structured_task_ct_active && task.workspace.ct_face_state_ready[]
                    for bid in thin_blocks
                        haskey(task.mesh.blocks, bid) || continue
                        b = task.mesh.blocks[bid]
                        b.Bx_face === nothing && continue
                        physical_faces, comm_faces, _ = _structured_face_ownership_masks(
                            bid, b, task.mesh.Block_Nprocs, task.mesh.face_bc,
                        )
                        any(physical_faces) || continue
                        Nprocs_b = task.mesh.Block_Nprocs[bid + 1]
                        finalize_structured_ct_physical_ghost_energy!(
                            b.U, b.Q, Int(b.rx), Int(b.ry), Int(b.rz), b.id,
                            b.Nx, b.Ny, b.Nz, Nprocs_b, task.mesh.face_bc, task.mesh.bc_params;
                            background_cell=nothing, comm_faces=comm_faces,
                        )
                        if isdefined(@__MODULE__, :fill_ct_physical_energy_ghosts!) &&
                           !(b.E_pert !== nothing && b.B0_cell === nothing)
                            fill_ct_physical_energy_ghosts!(b, physical_faces, comm_faces)
                        end
                    end
                    gpu_sync()
                    Simflow.mark_transport_synchronized!(;stream=:default)
                end
                _exchange_thin_block_u!(task, thin_blocks)
            end
            task.operations.sync_ct_energy_carriers!()
            @static if ct_primitive_recovery == CT_PRIMITIVE_POINT6
                # Before the first face construction, Q[B] is initial input.
                # Recover/close only from published face state; keep the U
                # transport completion below in both bootstrap and ready paths.
                point6_face_ready = task.workspace.ct_face_state_ready[]
                ran_any = false
                if point6_face_ready
                    rkl2_pending = task.workspace.ct_point6_rkl2_energy_closure_pending[]
                    init_pending = task.workspace.ct_point6_initial_energy_closure_pending[]
                    for (bid, b) in task.mesh.blocks
                        b.Bx_face === nothing && continue
                        Nprocs_b = task.mesh.Block_Nprocs[bid+1]
                        physical_faces, comm_faces, _ = _structured_face_ownership_masks(
                            bid, b, task.mesh.Block_Nprocs, task.mesh.face_bc,
                        )
                        if !any(physical_faces) && !rkl2_pending && !init_pending
                            continue
                        end
                        ran_any = true
                        ct_recover_cell_b_production!(
                            b,b.Nx,b.Ny,b.Nz; include_ghosts=true,
                        )
                        ct_recover_physical_ghost_b!(
                            b,b.Nx,b.Ny,b.Nz;
                            physical_faces=physical_faces,
                        )
                        finalize_structured_ct_wall_ghost_magnetic!(
                            b.Q,Int(b.rx),Int(b.ry),Int(b.rz),b.id,
                            b.Nx,b.Ny,b.Nz,Nprocs_b,task.mesh.face_bc,task.mesh.bc_params,
                            b.nxi,b.nyi,b.nzi,b.nxj,b.nyj,b.nzj,
                            b.nxk,b.nyk,b.nzk;
                            comm_faces=comm_faces,
                        )
                        local_periodic = ct_local_periodic_directions(
                            bid,task.mesh.face_bc,task.mesh.Block_Nprocs,BC_PERIODIC,
                        )
                        ct_fill_periodic_cell_state!(
                            b.Q,Nprim,b.Nx,b.Ny,b.Nz,local_periodic,
                        )
                        @static if !(@isdefined(isothermal_mhd) && isothermal_mhd)
                            if rkl2_pending
                                ct_close_point6_total_energy_from_internal!(
                                    b,resistive_rkl2_internal_padded(task.workspace, bid),
                                    b.Nx,b.Ny,b.Nz,FT(γ),
                                )
                            elseif init_pending
                                ct_bootstrap_point6_energy_averages!(
                                    b,b.Nx,b.Ny,b.Nz,FT(γ),
                                )
                            else
                                ct_close_point6_physical_ghost_energy!(
                                    b,b.Nx,b.Ny,b.Nz,FT(γ),physical_faces;
                                    comm_faces=comm_faces,
                                )
                            end
                        end
                    end
                end
                if !point6_face_ready || ran_any
                    gpu_sync()
                    Simflow.mark_transport_synchronized!(;stream=:default)
                end
                if point6_face_ready
                    @static if @isdefined(CT_LOWBETA_CONDITIONING) && CT_LOWBETA_CONDITIONING &&
                               @isdefined(external_magnetic_background_splitting) &&
                               external_magnetic_background_splitting
                        task.operations.sync_ct_energy_carriers!()
                    end
                    task.workspace.ct_point6_initial_energy_closure_pending[] = false
                    task.workspace.ct_point6_rkl2_energy_closure_pending[] = false
                end
            end
            for (bid, b) in task.mesh.blocks
                task.diagnostics._structured_ghost_stage_nan_report!(
                    "after_u_interblock_full_copy", bid, b,
                )
            end
            finally
                _dp_h0 != UInt64(0) && isdefined(@__MODULE__, :_diag_prof_halo_exit!) &&
                    _diag_prof_halo_exit!(:halo_full, _dp_h0)
            end
            StructuredTaskDone
        end
    interface_filter_workspaces = Dict{Int,Any}()
    interface_filter_comp_vols = Ref{Union{Nothing,Vector{Float64}}}(nothing)
    interface_filter_direct_delta_ok = Ref{Union{Nothing,Bool}}(nothing)
    if hasproperty(run_state, :runtime_scratch_dicts) && run_state.runtime_scratch_dicts !== nothing
        push!(run_state.runtime_scratch_dicts, interface_filter_workspaces)
    end
    run_state.structured_task_callbacks[:interface_filter] =
        (ctx, rt, node) -> begin
            task = structured_task_execution(ctx)
            state = task.step
            intf_interval = @isdefined(intf_filter_interval) ?
                intf_filter_interval : 1
            allow_filter = hasproperty(state, :allow_interface_filter) ?
                Bool(state.allow_interface_filter) :
                structured_interface_filter_stage_eligible(state.step, state.rk_stage)
            if task.operations.interface_filter_active && allow_filter &&
               intf_interval > 0 && state.step % intf_interval == 0
                hasproperty(state, :interface_filter_mutated) && (state.interface_filter_mutated[] = true)
                _dp_h0 = isdefined(@__MODULE__, :_diag_prof_halo_enter) ?
                    _diag_prof_halo_enter(hasproperty(state, :rk_stage) ? state.rk_stage : 0) : UInt64(0)
                try
                smax = FT(0.05)
                component_by_block, component_count = task.operations.filter_components
                filter_nvariables = isempty(task.mesh.blocks) ? Ncell_cons :
                    minimum(size(block.U, 4) for block in values(task.mesh.blocks))
                sorted_filter_bids = Int[]
                _cached_sorted_block_ids!(sorted_filter_bids, task.mesh.blocks)
                use_direct_delta = @static if !ct_mode && ((@isdefined(USE_CUDA) && USE_CUDA) || (@isdefined(USE_ROCM) && USE_ROCM))
                    if interface_filter_direct_delta_ok[] === nothing
                        local_ok = filter_nvariables == Ncell_cons &&
                            isdefined(@__MODULE__, :_structured_interface_filter_direct_delta_step!) &&
                            all(b -> !hasproperty(b, :E_pert) || b.E_pert === nothing, values(task.mesh.blocks))
                        interface_filter_direct_delta_ok[] =
                            MPI.Allreduce(local_ok ? Int32(1) : Int32(0), MPI.MIN, MPI.COMM_WORLD) == Int32(1)
                    end
                    interface_filter_direct_delta_ok[]::Bool
                else
                    false
                end
                if use_direct_delta
                    if interface_filter_comp_vols[] === nothing
                        interface_filter_comp_vols[] = _structured_interface_filter_component_volumes(
                            task.mesh.blocks, component_by_block, component_count, MPI.COMM_WORLD,
                        )
                    end
                    _structured_interface_filter_direct_delta_step!(
                        task.mesh.blocks, sorted_filter_bids,
                        task.mesh.connectivity, task.mesh.Block_Nprocs,
                        component_by_block, component_count, filter_nvariables,
                        smax, MPI.COMM_WORLD, nthreads,
                        interface_filter_comp_vols[],
                    )
                else
                target_totals = structured_interface_filter_conserved_totals(
                    task.mesh.blocks, component_by_block, component_count,
                    filter_nvariables, MPI.COMM_WORLD,
                )
                @static if ct_mode
                    snapshot_structured_interface_filter!(
                        interface_filter_workspaces, task.mesh.blocks,
                    )
                end
                for bid in sorted_filter_bids
                    b = task.mesh.blocks[bid]
                    for fid in 1:6
                        haskey(task.mesh.connectivity, (b.id, fid)) || continue
                        _ms_subdomain_touches_face(fid, b.rx, b.ry, b.rz, task.mesh.Block_Nprocs[b.id + 1]...) || continue
                        if fid == 1 || fid == 2
                            @static if ct_mode
                                @gpu_launch threads=(16, 16) blocks=(cld(b.Ny, 16), cld(b.Nz, 16)) ct_interface_filter_kernel!(
                                    b.U, b.Bx_face, b.By_face, b.Bz_face,
                                    b.Areai, b.nxi, b.nyi, b.nzi,
                                    b.Areaj, b.nxj, b.nyj, b.nzj,
                                    b.Areak, b.nxk, b.nyk, b.nzk,
                                    b.Nx, b.Ny, b.Nz, fid, 4,
                                    smax, b.intf_filter_i, task.operations.structured_task_gamma,
                                    FT(density_floor), FT(pressure_floor),
                                    b.B0x_face, b.B0y_face, b.B0z_face,
                                    b.E_pert)
                            else
                                @gpu_launch threads=(16, 16) blocks=(cld(b.Ny, 16), cld(b.Nz, 16)) interface_filter_kernel!(
                                    b.U, b.Nx, b.Ny, b.Nz, fid, 4,
                                    smax, b.intf_filter_i)
                            end
                        elseif fid == 3 || fid == 4
                            @static if ct_mode
                                @gpu_launch threads=(16, 16) blocks=(cld(b.Nx, 16), cld(b.Nz, 16)) ct_interface_filter_kernel!(
                                    b.U, b.Bx_face, b.By_face, b.Bz_face,
                                    b.Areai, b.nxi, b.nyi, b.nzi,
                                    b.Areaj, b.nxj, b.nyj, b.nzj,
                                    b.Areak, b.nxk, b.nyk, b.nzk,
                                    b.Nx, b.Ny, b.Nz, fid, 4,
                                    smax, b.intf_filter_j, task.operations.structured_task_gamma,
                                    FT(density_floor), FT(pressure_floor),
                                    b.B0x_face, b.B0y_face, b.B0z_face,
                                    b.E_pert)
                            else
                                @gpu_launch threads=(16, 16) blocks=(cld(b.Nx, 16), cld(b.Nz, 16)) interface_filter_kernel!(
                                    b.U, b.Nx, b.Ny, b.Nz, fid, 4,
                                    smax, b.intf_filter_j)
                            end
                        elseif fid == 5 || fid == 6
                            @static if ct_mode
                                @gpu_launch threads=(16, 16) blocks=(cld(b.Nx, 16), cld(b.Ny, 16)) ct_interface_filter_kernel!(
                                    b.U, b.Bx_face, b.By_face, b.Bz_face,
                                    b.Areai, b.nxi, b.nyi, b.nzi,
                                    b.Areaj, b.nxj, b.nyj, b.nzj,
                                    b.Areak, b.nxk, b.nyk, b.nzk,
                                    b.Nx, b.Ny, b.Nz, fid, 4,
                                    smax, b.intf_filter_k, task.operations.structured_task_gamma,
                                    FT(density_floor), FT(pressure_floor),
                                    b.B0x_face, b.B0y_face, b.B0z_face,
                                    b.E_pert)
                            else
                                @gpu_launch threads=(16, 16) blocks=(cld(b.Nx, 16), cld(b.Ny, 16)) interface_filter_kernel!(
                                    b.U, b.Nx, b.Ny, b.Nz, fid, 4,
                                    smax, b.intf_filter_k)
                            end
                        end
                    end
                end
                gpu_sync()
                Simflow.mark_transport_synchronized!(;stream=:default)
                enforce_structured_interface_filter_conservation!(
                    task.mesh.blocks, component_by_block, component_count,
                    filter_nvariables, target_totals, MPI.COMM_WORLD, nthreads,
                )
                @static if ct_mode
                    theta = limit_structured_interface_filter_projection!(
                        task.mesh.blocks, interface_filter_workspaces,
                        component_by_block, component_count, filter_nvariables,
                        MPI.COMM_WORLD, nthreads, task.operations.structured_task_gamma,
                        FT(density_floor), FT(pressure_floor),
                    )
                    if task.mesh.world_rank == 0 && state.step % 100 == 0 && minimum(theta) < one(FT)
                        println("CT_INTERFACE_FILTER_LIMIT step=$(state.step) rk=$(state.rk_stage) theta_min=$(minimum(theta))")
                    end
                end
                end
                finally
                    _dp_h0 != UInt64(0) && isdefined(@__MODULE__, :_diag_prof_halo_exit!) &&
                        _diag_prof_halo_exit!(:halo_intf_filter, _dp_h0)
                end
            else
                hasproperty(state, :interface_filter_mutated) && (state.interface_filter_mutated[] = false)
            end
            StructuredTaskDone
        end
    run_state.structured_task_callbacks[:ct_point6_state] =
        (ctx, rt, node) -> begin
            task = structured_task_execution(ctx)
            @static if ct_primitive_recovery != CT_PRIMITIVE_POINT6
                for (bid, b) in task.mesh.blocks
                    b.Bx_face === nothing && continue
                    ct_recover_cell_b_production!(
                        b, b.Nx, b.Ny, b.Nz; include_ghosts=true,
                    )
                    # A periodic normal face has a duplicated endpoint in the
                    # staggered storage.  Recovering a cell directly from that
                    # endpoint can differ from its periodic partner, so make
                    # the derived Q cache obey the same local periodic map as U
                    # before c2Prim reconstructs thermodynamics.
                    local_periodic = ct_local_periodic_directions(
                        bid, task.mesh.face_bc, task.mesh.Block_Nprocs, BC_PERIODIC,
                    )
                    ct_fill_periodic_cell_state!(
                        b.Q, Nprim, b.Nx, b.Ny, b.Nz, local_periodic,
                    )
                end
                gpu_sync()
                Simflow.mark_transport_synchronized!(;stream=:default)
                @static if @isdefined(equation_type) && equation_type == :MHD && ct_mode &&
                           @isdefined(isothermal_mhd) && isothermal_mhd
                    reset_positivity_diagnostics!(
                        task.workspace.shared_positivity_count,
                    )
                end
                for (bid, b) in task.mesh.blocks
                    b.Bx_face === nothing && continue
                    nb_loc = (
                        cld(b.Nx+2*NG, nthreads[1]),
                        cld(b.Ny+2*NG, nthreads[2]),
                        cld(b.Nz+2*NG, nthreads[3]),
                    )
                    physical_faces, comm_faces, _ = _structured_face_ownership_masks(
                        bid, b, task.mesh.Block_Nprocs, task.mesh.face_bc,
                    )
                    @static if @isdefined(equation_type) && equation_type == :MHD && ct_mode &&
                               @isdefined(isothermal_mhd) && isothermal_mhd
                        @gpu_launch threads=nthreads blocks=nb_loc c2Prim_ghost(
                            b.U, b.Q, b.Nx, b.Ny, b.Nz, physical_faces,
                            false,task.workspace.ct_face_state_ready[] ? b.rho_e_aux : nothing,
                            task.workspace.shared_positivity_count,
                            task.workspace.ct_face_state_ready[] ? b.E_pert : nothing,
                            task.workspace.ct_face_state_ready[] ? b.B0_cell : nothing,
                            comm_faces,
                        )
                    else
                        @gpu_launch threads=nthreads blocks=nb_loc c2Prim_ghost(
                            b.U, b.Q, b.Nx, b.Ny, b.Nz, physical_faces,
                            false,task.workspace.ct_face_state_ready[] ? b.rho_e_aux : nothing,
                            nothing,
                            task.workspace.ct_face_state_ready[] ? b.E_pert : nothing,
                            task.workspace.ct_face_state_ready[] ? b.B0_cell : nothing,
                            comm_faces,
                        )
                    end
                end
                gpu_sync()
                @static if @isdefined(equation_type) && equation_type == :MHD && ct_mode &&
                           @isdefined(isothermal_mhd) && isothermal_mhd
                    pos_report = positivity_report_or_throw!(
                        task.workspace.shared_positivity_count;
                        context="structured c2Prim_ghost", defer_throw=true,
                    )
                    positivity_abort_collective!(
                        pos_report === nothing ? nothing : pos_report.message;
                        context="structured c2Prim_ghost", comm=MPI.COMM_WORLD,
                    )
                end
                Simflow.mark_transport_synchronized!(;stream=:default)
            end
            state = task.step
            task.operations.finalize_ct_interior_state!(
                step=state.step, rk_stage=state.rk_stage,
            )
            for (bid,b) in task.mesh.blocks
                task.diagnostics._structured_ghost_stage_nan_report!(
                    "after_ct_point6_state", bid, b,
                )
            end
            StructuredTaskDone
        end
    run_state.structured_task_callbacks[:ct_direct_state] =
        run_state.structured_task_callbacks[:ct_point6_state]
    run_state.structured_task_callbacks[:primitive_halo] =
        (ctx, rt, node) -> begin
            task = structured_task_execution(ctx)
            # Before the staggered CT field exists, the physical-boundary pass
            # has already constructed the primitive ghost state directly from
            # the prescribed initial Q.  U[5] is still a transitional bootstrap
            # carrier, so interpreting it with c2Prim_ghost can manufacture
            # non-finite pressure on the paper grid.  The immediately following
            # sync_ct_initial_q_ghosts! transaction supplies rank/interblock Q.
            task.operations.structured_task_ct_active && !task.workspace.ct_face_state_ready[] &&
                return StructuredTaskDone
            _dp_h0 = isdefined(@__MODULE__, :_diag_prof_halo_enter) ?
                _diag_prof_halo_enter(hasproperty(task.step, :rk_stage) ? task.step.rk_stage : 0) : UInt64(0)
            try
                # c2Prim_ghost also rebuilds a four-cell physical shell. Join the
                # reader stream before that write, after MPI progress has finished.
                if task.communication.structured_interior_ready[]
                    stream=_structured_compute_stream(task.communication)
                    gpu_stream_sync(stream)
                    Simflow.mark_transport_synchronized!(;stream)
                end
                @static if @isdefined(equation_type) && equation_type == :MHD && ct_mode &&
                           @isdefined(isothermal_mhd) && isothermal_mhd
                    reset_positivity_diagnostics!(
                        task.workspace.shared_positivity_count,
                    )
                end
                for (_, b) in task.mesh.blocks
                    nb_loc = (
                        cld(b.Nx+2*NG, nthreads[1]),
                        cld(b.Ny+2*NG, nthreads[2]),
                        cld(b.Nz+2*NG, nthreads[3]),
                    )
                    @static if @isdefined(equation_type) && equation_type == :MHD && ct_mode &&
                               @isdefined(isothermal_mhd) && isothermal_mhd
                        @gpu_launch threads=nthreads blocks=nb_loc c2Prim_ghost(
                            b.U, b.Q, b.Nx, b.Ny, b.Nz,
                            (false,false,false,false,false,false),false,
                            task.workspace.ct_face_state_ready[] ? b.rho_e_aux : nothing,
                            task.workspace.shared_positivity_count,
                            task.workspace.ct_face_state_ready[] ? b.E_pert : nothing,
                            task.workspace.ct_face_state_ready[] ? b.B0_cell : nothing,
                        )
                    else
                        @gpu_launch threads=nthreads blocks=nb_loc c2Prim_ghost(
                            b.U, b.Q, b.Nx, b.Ny, b.Nz,
                            (false,false,false,false,false,false),false,
                            task.workspace.ct_face_state_ready[] ? b.rho_e_aux : nothing,
                            nothing,
                            task.workspace.ct_face_state_ready[] ? b.E_pert : nothing,
                            task.workspace.ct_face_state_ready[] ? b.B0_cell : nothing,
                        )
                    end
                end
                gpu_sync()
                @static if @isdefined(equation_type) && equation_type == :MHD && ct_mode &&
                           @isdefined(isothermal_mhd) && isothermal_mhd
                    pos_report = positivity_report_or_throw!(
                        task.workspace.shared_positivity_count;
                        context="structured c2Prim_ghost", defer_throw=true,
                    )
                    positivity_abort_collective!(
                        pos_report === nothing ? nothing : pos_report.message;
                        context="structured c2Prim_ghost", comm=MPI.COMM_WORLD,
                    )
                end
                Simflow.mark_transport_synchronized!(;stream=:default)
            finally
                _dp_h0 != UInt64(0) && isdefined(@__MODULE__, :_diag_prof_halo_exit!) &&
                    _diag_prof_halo_exit!(:halo_prim, _dp_h0)
            end
            StructuredTaskDone
        end
    run_state.structured_task_callbacks[:ct_physical_state] =
        (ctx, rt, node) -> begin
            task = structured_task_execution(ctx)
            state = task.step
            provider = task.operations.boundary_provider
            if provider.ct_physical_before !== nothing
                for (_, b) in task.mesh.blocks
                    apply_structured_boundary_hook!(provider,
                        structured_ghost_boundary_context(task, b, node, :ct_physical_before))
                end
            end
            thin_blocks = _structured_thin_blocks(task)
            point6_thin_refresh = @static if ct_primitive_recovery == CT_PRIMITIVE_POINT6
                !isempty(thin_blocks)
            else
                false
            end
            refresh_all_fluid = task.workspace.ct_point6_physical_fluid_refresh_pending[]
            if refresh_all_fluid || point6_thin_refresh
                # The provisional pass above intentionally uses the direct
                # pre-closure U5 representation.  After POINT6 has closed U5
                # and finalized the real-cell primitive, rebuild physical
                # hydro ghosts from that authoritative state before the final
                # magnetic/energy closure.  Interblock and periodic faces are
                # no-ops in fill_structured_ghost_cells!.
                for (bid,b) in task.mesh.blocks
                    refresh_all_fluid || (bid in thin_blocks) || continue
                    _, comm_faces, _ = _structured_face_ownership_masks(
                        bid, b, task.mesh.Block_Nprocs, task.mesh.face_bc,
                    )
                    boundary = structured_ghost_boundary_context(
                        task, b, node, :point6_fluid_refresh,
                    )
                    apply_structured_fluid_boundary!(
                        task.operations.boundary_provider, boundary,
                        @isdefined(dsrfg_params) ?
                            dsrfg_params : default_dsrfg_params,
                        get(task.workspace.external_field_caches,bid,nothing);
                        skip_comm_faces=comm_faces,
                    )
                end
                gpu_sync()
                Simflow.mark_transport_synchronized!(;stream=:default)
            end
            for (bid, b) in task.mesh.blocks
                b.Bx_face === nothing && continue
                Nprocs_b = task.mesh.Block_Nprocs[bid + 1]
                rx_b = Int(b.rx)
                ry_b = Int(b.ry)
                rz_b = Int(b.rz)
                physical_faces, comm_faces, _ = _structured_face_ownership_masks(
                    bid, b, task.mesh.Block_Nprocs, task.mesh.face_bc,
                )
                ct_recover_physical_ghost_b!(
                    b,b.Nx,b.Ny,b.Nz; physical_faces=physical_faces,
                )
                if b.B0_cell !== nothing
                    finalize_structured_ct_physical_ghost_magnetic!(
                        b.Q, rx_b, ry_b, rz_b, b.id,
                        b.Nx, b.Ny, b.Nz, Nprocs_b, task.mesh.face_bc, task.mesh.bc_params,
                        b.B0_cell; comm_faces=comm_faces,
                    )
                end
                finalize_structured_ct_wall_ghost_magnetic!(
                    b.Q, rx_b, ry_b, rz_b, b.id,
                    b.Nx, b.Ny, b.Nz, Nprocs_b, task.mesh.face_bc, task.mesh.bc_params,
                    b.nxi, b.nyi, b.nzi,
                    b.nxj, b.nyj, b.nzj,
                    b.nxk, b.nyk, b.nzk;
                    comm_faces=comm_faces,
                )
                # Complete the local periodic cell map before closing U[5].
                # Physical boundaries can intersect a thin periodic direction;
                # the final energy must use the same Q[B] value that remains
                # after this wrap.
                local_periodic = ct_local_periodic_directions(
                    bid, task.mesh.face_bc, task.mesh.Block_Nprocs, BC_PERIODIC,
                )
                ct_fill_periodic_cell_state!(
                    b.Q, Nprim, b.Nx, b.Ny, b.Nz, local_periodic,
                )
                finalize_structured_ct_physical_ghost_energy!(
                    b.U, b.Q, rx_b, ry_b, rz_b, b.id,
                    b.Nx, b.Ny, b.Nz, Nprocs_b, task.mesh.face_bc, task.mesh.bc_params;
                    background_cell=nothing, comm_faces=comm_faces,
                )
            end
            gpu_sync()
            Simflow.mark_transport_synchronized!(;stream=:default)
            if !isempty(thin_blocks)
                _exchange_thin_block_u!(task, thin_blocks)
            end
            for (bid, b) in task.mesh.blocks
                task.diagnostics._structured_ghost_stage_nan_report!(
                    "after_ct_physical_state", bid, b,
                )
            end
            task.operations.sync_ct_energy_carriers!()
            task.workspace.ct_point6_physical_fluid_refresh_pending[] = false
            StructuredTaskDone
        end
    run_state.structured_task_callbacks[:ct_positivity] =
        (ctx, rt, node) -> begin
            task = structured_task_execution(ctx)
            state = task.step
            task.operations.check_ct_sync_transition!(state.step, state.rk_stage)
            @static if CT_POSITIVITY_DIAGNOSTICS && ct_mode
                local_violation = nothing
                multi_rank_ct = isdefined(@__MODULE__, :MPI) &&
                    isdefined(MPI, :Initialized) &&
                    isdefined(MPI, :Comm_size) &&
                    MPI.Initialized() &&
                    MPI.Comm_size(MPI.COMM_WORLD) > 1 &&
                    @isdefined(ct_abort_collective_positivity!)
                for (bid, b) in task.mesh.blocks
                    ct_reset_positivity_violation!(
                        task.workspace.shared_ct_pos_meta, task.workspace.shared_ct_pos_values)
                    th_loc = isdefined(@__MODULE__, :_ct_coalesced_3d_threads) ?
                        _ct_coalesced_3d_threads(b.Nx+2*NG, b.Ny+2*NG, b.Nz+2*NG) : nthreads
                    nb_loc = (
                        cld(b.Nx+2*NG, th_loc[1]),
                        cld(b.Ny+2*NG, th_loc[2]),
                        cld(b.Nz+2*NG, th_loc[3]),
                    )
                    @static if ct_primitive_recovery == CT_PRIMITIVE_POINT6
                        @gpu_launch threads=th_loc blocks=nb_loc ct_check_point_primitive_positivity_kernel!(
                            task.workspace.shared_ct_pos_meta,task.workspace.shared_ct_pos_values,b.Q,
                            task.operations.structured_task_gamma,CT_POS_SITE_GHOST_REFRESH,
                            Int32(1),Int32(b.Nx),Int32(b.Ny),Int32(b.Nz),
                        )
                    else
                        e_pert = hasproperty(b, :E_pert) ? b.E_pert : nothing
                        bg_cell = hasproperty(b, :B0_cell) ? b.B0_cell : nothing
                        aux_e = hasproperty(b, :rho_e_aux) ? b.rho_e_aux : nothing
                        if e_pert === nothing && bg_cell === nothing && aux_e === nothing
                            @gpu_launch threads=th_loc blocks=nb_loc ct_check_cell_positivity_kernel!(
                                task.workspace.shared_ct_pos_meta,task.workspace.shared_ct_pos_values,b.U,b.Q,
                                task.operations.structured_task_gamma,CT_POS_SITE_GHOST_REFRESH,
                                Int32(1),Int32(b.Nx),Int32(b.Ny),Int32(b.Nz),
                            )
                        else
                            @gpu_launch threads=th_loc blocks=nb_loc ct_check_cell_positivity_kernel!(
                                task.workspace.shared_ct_pos_meta,task.workspace.shared_ct_pos_values,b.U,b.Q,
                                task.operations.structured_task_gamma,CT_POS_SITE_GHOST_REFRESH,
                                Int32(1),Int32(b.Nx),Int32(b.Ny),Int32(b.Nz),
                                e_pert,bg_cell,aux_e,
                            )
                        end
                    end
                    gpu_sync()
                    Simflow.mark_transport_synchronized!(;stream=:default)
                    msg = ct_check_positivity_or_abort!(
                        task.workspace.shared_ct_pos_meta, task.workspace.shared_ct_pos_values;
                        rank=task.mesh.world_rank, block=bid,
                        step=state.step, rk_stage=state.rk_stage,
                        defer_throw=multi_rank_ct,
                    )
                    if msg isa AbstractString && local_violation === nothing
                        local_violation = msg
                    end
                end
                if multi_rank_ct
                    ct_abort_collective_positivity!(
                        local_violation;
                        context="structured ct_positivity rank=$(task.mesh.world_rank) step=$(state.step) RK=$(state.rk_stage)",
                        comm=MPI.COMM_WORLD,
                    )
                end
            end
            StructuredTaskDone
        end

    # The interface filter mutates active U. Its second halo transaction is
    # represented explicitly in the graph, while reusing the same numerical
    # kernels and communication routines as the raw-U transaction.
    raw_face_copy = run_state.structured_task_callbacks[:u_interblock_face_copy]
    run_state.structured_task_callbacks[:filtered_u_interblock_face_copy] =
        (ctx, rt, node) -> _skip_unmutated_filtered_halo(structured_task_execution(ctx)) ?
            StructuredTaskDone : raw_face_copy(ctx, rt, node)
    raw_phys_boundary = run_state.structured_task_callbacks[:u_physical_boundary]
    run_state.structured_task_callbacks[:filtered_u_physical_boundary] =
        (ctx, rt, node) -> _skip_unmutated_filtered_halo(structured_task_execution(ctx)) ?
            StructuredTaskDone : raw_phys_boundary(ctx, rt, node)
    raw_rank_exchange = run_state.structured_task_callbacks[:u_rank_exchange]
    run_state.structured_task_callbacks[:filtered_u_rank_exchange] =
        (ctx, rt, node) -> _skip_unmutated_filtered_halo(structured_task_execution(ctx)) ?
            StructuredTaskDone : raw_rank_exchange(ctx, rt, node)
    raw_full_copy = run_state.structured_task_callbacks[:u_interblock_full_copy]
    run_state.structured_task_callbacks[:filtered_u_interblock_full_copy] =
        (ctx, rt, node) -> _skip_unmutated_filtered_halo(structured_task_execution(ctx)) ?
            StructuredTaskDone : raw_full_copy(ctx, rt, node)
    run_state.structured_task_callbacks[:filtered_ct_provisional_state] =
        (ctx, rt, node) -> begin
            task = structured_task_execution(ctx)
            _skip_unmutated_filtered_halo(task) && return StructuredTaskDone
            state = task.step
            if task.operations.structured_task_ct_active && task.workspace.ct_face_state_ready[]
                task.operations.finalize_ct_provisional_state!(
                    step=state.step, rk_stage=state.rk_stage,
                    filtered_pass=true,
                )
            else
                _dp_h0 = isdefined(@__MODULE__, :_diag_prof_halo_enter) ?
                    _diag_prof_halo_enter(hasproperty(state, :rk_stage) ? state.rk_stage : 0) : UInt64(0)
                try
                    @static if @isdefined(equation_type) && equation_type == :MHD && ct_mode &&
                               @isdefined(isothermal_mhd) && isothermal_mhd
                        reset_positivity_diagnostics!(
                            task.workspace.shared_positivity_count,
                        )
                    end
                    for (_, b) in task.mesh.blocks
                        nb_loc = (
                            cld(b.Nx+2*NG, nthreads[1]),
                            cld(b.Ny+2*NG, nthreads[2]),
                            cld(b.Nz+2*NG, nthreads[3]),
                        )
                        @static if @isdefined(equation_type) && equation_type == :MHD && ct_mode &&
                                   @isdefined(isothermal_mhd) && isothermal_mhd
                            @gpu_launch threads=nthreads blocks=nb_loc c2Prim_ghost(
                                b.U, b.Q, b.Nx, b.Ny, b.Nz,
                                (false,false,false,false,false,false),false,
                                task.workspace.ct_face_state_ready[] ? b.rho_e_aux : nothing,
                                task.workspace.shared_positivity_count,
                                task.workspace.ct_face_state_ready[] ? b.E_pert : nothing,
                                task.workspace.ct_face_state_ready[] ? b.B0_cell : nothing,
                            )
                        else
                            @gpu_launch threads=nthreads blocks=nb_loc c2Prim_ghost(
                                b.U, b.Q, b.Nx, b.Ny, b.Nz,
                                (false,false,false,false,false,false),false,
                                task.workspace.ct_face_state_ready[] ? b.rho_e_aux : nothing,
                                nothing,
                                task.workspace.ct_face_state_ready[] ? b.E_pert : nothing,
                                task.workspace.ct_face_state_ready[] ? b.B0_cell : nothing,
                            )
                        end
                    end
                    gpu_sync()
                    @static if @isdefined(equation_type) && equation_type == :MHD && ct_mode &&
                               @isdefined(isothermal_mhd) && isothermal_mhd
                        pos_report = positivity_report_or_throw!(
                            task.workspace.shared_positivity_count;
                            context="structured c2Prim_ghost", defer_throw=true,
                        )
                        positivity_abort_collective!(
                            pos_report === nothing ? nothing : pos_report.message;
                            context="structured c2Prim_ghost", comm=MPI.COMM_WORLD,
                        )
                    end
                    Simflow.mark_transport_synchronized!(;stream=:default)
                finally
                    _dp_h0 != UInt64(0) && isdefined(@__MODULE__, :_diag_prof_halo_exit!) &&
                        _diag_prof_halo_exit!(:halo_prim, _dp_h0)
                end
            end
            StructuredTaskDone
        end
    return nothing
end
