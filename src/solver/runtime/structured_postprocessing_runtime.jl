function _structured_fringe_local_residual_sums(block)
    block.U_target_fringe === nothing && return (0.0,0.0)
    block.ox >= 4 && return (0.0,0.0)
    first_cell = NG + 1
    last_cell = NG + min(4-block.ox,block.Nx)
    state = Array(@view block.U[first_cell:last_cell,
        first_cell:NG+block.Ny,first_cell:NG+block.Nz,1:Ncell_cons])
    target = Array(@view block.U_target_fringe[first_cell:last_cell,
        first_cell:NG+block.Ny,first_cell:NG+block.Nz,1:Ncell_cons])
    numerator, denominator = 0.0, 0.0
    for index in eachindex(state)
        delta = Float64(state[index])-Float64(target[index])
        numerator += delta*delta
        denominator += Float64(target[index])^2
    end
    return numerator,denominator
end

function initialize_structured_postprocessing!(run_state::StructuredSolverState)
    entropy_scratch = Dict{Int,Any}()
    nonlinear_filter_sc = Dict{Int,Any}()
    post_filter_u_scratch = Dict{Int,Any}()
    if hasproperty(run_state, :runtime_scratch_dicts) && run_state.runtime_scratch_dicts !== nothing
        push!(run_state.runtime_scratch_dicts, entropy_scratch, nonlinear_filter_sc, post_filter_u_scratch)
    end
    # ------------------------------------------------------------------
    # Committed-state post-processing task graph.
    # These callbacks deliberately reuse the existing filtering, averaging,
    # diagnostic, and I/O routines.  The graph owns their ordering and the
    # callbacks own the established numerical/file formats.
    # ------------------------------------------------------------------
    run_state.structured_post_task_callbacks = Dict{Symbol,Function}()

    function _structured_post_filter_axis!(task, axis::Int, post_time, step::Int)
        filtering_enabled = isdefined(@__MODULE__, :filtering) && filtering
        filtering_enabled || return nothing
        interval = isdefined(@__MODULE__, :filtering_interval) ?
            filtering_interval : 1
        step % interval == 0 || return nothing
        _dp_f0 = isdefined(@__MODULE__, :_diag_prof_enter) ? _diag_prof_enter() : UInt64(0)
        try
        use_nonlinear = isdefined(@__MODULE__, :filtering_nonlinear) && filtering_nonlinear
        rth = isdefined(@__MODULE__, :filtering_rth) ? FT(filtering_rth) : FT(1.0e-5)

        @static if (!@isdefined(equation_type) || !(equation_type == :MHD && ct_mode))
            reset_positivity_diagnostics!(task.workspace.shared_positivity_count)
        end
        for (bid, b) in task.mesh.blocks
            nb_l = (
                Int32(cld(b.Nx + 2*NG, task.workspace.threads_light[1])),
                Int32(cld(b.Ny + 2*NG, task.workspace.threads_light[2])),
                Int32(cld(b.Nz + 2*NG, task.workspace.threads_light[3])),
            )
            Nprocs_b = task.mesh.Block_Nprocs[bid + 1]
            rank_axis = (b.rx, b.ry, b.rz)[axis]
            lo, hi = structured_filter_limits(
                axis, b, task.mesh.face_bc, Nprocs_b, rank_axis,
            )
            # Preserve Un for BDF2 checkpoint history when dual_time is enabled.
            is_dual_time = isdefined(@__MODULE__, :_structured_config_value) ?
                Bool(_structured_config_value(:dual_time, false)) :
                (isdefined(@__MODULE__, :dual_time) && Bool(getfield(@__MODULE__, :dual_time)))
            u_snap = if is_dual_time
                snap = get!(post_filter_u_scratch, Int(bid)) do
                    similar(b.U)
                end
                copyto!(snap, b.U)
                snap
            else
                copyto!(b.Un, b.U)
                b.Un
            end
            if equation_type == :MHD && ct_mode
                internal_snap = if b.rho_e_aux !== nothing
                    if hasproperty(b, :rho_e_aux_n) && b.rho_e_aux_n !== nothing
                        copyto!(b.rho_e_aux_n, b.rho_e_aux)
                        b.rho_e_aux_n
                    else
                        copy(b.rho_e_aux)
                    end
                else
                    nothing
                end
                if b.E_pert !== nothing || b.rho_e_aux !== nothing
                    @gpu_launch threads=task.workspace.threads_light blocks=nb_l ct_post_filter_energy_snapshot_kernel!(
                        u_snap, b.E_pert, b.rho_e_aux,
                    )
                end
                if b.rho_e_aux !== nothing
                    (internal_snap !== nothing && internal_snap !== b.rho_e_aux) ||
                        error("ct_post_filter_kernel! requires an independent internal_snapshot when rho_e_aux is active")
                end
                @gpu_launch threads=task.workspace.threads_light blocks=nb_l ct_post_filter_kernel!(
                    b.U, u_snap, b.E_pert, b.rho_e_aux,
                    filtering_s0, b.Nx, b.Ny, b.Nz, lo, hi, Val(axis), internal_snap,
                )
            elseif use_nonlinear && axis in 1:3
                sc = get!(nonlinear_filter_sc, Int(bid)) do
                    similar(b.Vol)
                end
                fill!(sc, zero(FT))
                if axis == 1
                    @gpu_launch threads=task.workspace.threads_light blocks=nb_l pre_x(
                        b.Q, sc, rth, b.Nx, b.Ny, b.Nz,
                    )
                    @gpu_launch threads=task.workspace.threads_light blocks=nb_l filter_x(
                        b.U, u_snap, sc, filtering_s0, b.Nx, b.Ny, b.Nz, lo, hi,
                    )
                elseif axis == 2
                    @gpu_launch threads=task.workspace.threads_light blocks=nb_l pre_y(
                        b.Q, sc, rth, b.Nx, b.Ny, b.Nz,
                    )
                    @gpu_launch threads=task.workspace.threads_light blocks=nb_l filter_y(
                        b.U, u_snap, sc, filtering_s0, b.Nx, b.Ny, b.Nz, lo, hi,
                    )
                else
                    @gpu_launch threads=task.workspace.threads_light blocks=nb_l pre_z(
                        b.Q, sc, rth, b.Nx, b.Ny, b.Nz,
                    )
                    @gpu_launch threads=task.workspace.threads_light blocks=nb_l filter_z(
                        b.U, u_snap, sc, filtering_s0, b.Nx, b.Ny, b.Nz, lo, hi,
                    )
                end
            elseif axis == 1
                @gpu_launch threads=task.workspace.threads_light blocks=nb_l linearFilter_x(
                    b.U, u_snap, filtering_s0, b.Nx, b.Ny, b.Nz, lo, hi,
                )
            elseif axis == 2
                @gpu_launch threads=task.workspace.threads_light blocks=nb_l linearFilter_y(
                    b.U, u_snap, filtering_s0, b.Nx, b.Ny, b.Nz, lo, hi,
                )
            elseif axis == 3
                @gpu_launch threads=task.workspace.threads_light blocks=nb_l linearFilter_z(
                    b.U, u_snap, filtering_s0, b.Nx, b.Ny, b.Nz, lo, hi,
                )
            else
                throw(ArgumentError("structured post filter axis must be 1, 2, or 3"))
            end

            # CT keeps face-B authoritative.  The ordinary branches can
            # recover primitives immediately; CT recovery is performed by the
            # ordered ghost transaction below.
            if !(equation_type == :MHD && ct_mode)
                @gpu_launch threads=task.workspace.threads_light blocks=nb_l c2Prim(
                    b.U, b.Q, b.Nx, b.Ny, b.Nz,
                    task.workspace.shared_positivity_count,
                )
            end
        end
        gpu_sync()
        @static if (!@isdefined(equation_type) || !(equation_type == :MHD && ct_mode))
            pos_report = positivity_report_or_throw!(
                task.workspace.shared_positivity_count;
                context="post_filter c2Prim", defer_throw=true,
            )
            positivity_abort_collective!(
                pos_report === nothing ? nothing : pos_report.message;
                context="post_filter c2Prim", comm=MPI.COMM_WORLD,
            )
        end
        task.operations.sync_blocks!(post_time; step=step, rk_stage=4 + axis)
        finally
            _dp_f0 != UInt64(0) && isdefined(@__MODULE__, :_diag_prof_exit!) && _diag_prof_exit!(:filter, _dp_f0)
        end
        return nothing
    end

    run_state.structured_post_task_callbacks[:post_filter_x] =
        (ctx, rt, node) -> begin
            task = structured_task_execution(ctx)
            state = task.step
            _structured_post_filter_axis!(task, 1, state[:committed_time], state[:tt])
            StructuredTaskDone
        end
    run_state.structured_post_task_callbacks[:post_filter_y] =
        (ctx, rt, node) -> begin
            task = structured_task_execution(ctx)
            state = task.step
            _structured_post_filter_axis!(task, 2, state[:committed_time], state[:tt])
            StructuredTaskDone
        end
    run_state.structured_post_task_callbacks[:post_filter_z] =
        (ctx, rt, node) -> begin
            task = structured_task_execution(ctx)
            state = task.step
            _structured_post_filter_axis!(task, 3, state[:committed_time], state[:tt])
            StructuredTaskDone
        end

    run_state.structured_post_task_callbacks[:post_average_sample] =
        (ctx, rt, node) -> begin
            _dp_o0 = isdefined(@__MODULE__, :_diag_prof_enter) ? _diag_prof_enter() : UInt64(0)
            try
                @static if !@isdefined(ENABLE_DIAGNOSTICS_MODULE) || ENABLE_DIAGNOSTICS_MODULE
                    task = structured_task_execution(ctx)
                    state = task.step
                    step = state[:tt]
                    average_enabled = isdefined((@__MODULE__), :average) && (@__MODULE__).average
                    avg_interval = isdefined((@__MODULE__), :avg_step) ? (@__MODULE__).avg_step : 1
                    if average_enabled && step % avg_interval == 0
                        avg_count = (task.control.global_avg_count === nothing ? 0 : Int(task.control.global_avg_count)) + 1
                        task.control.global_avg_count = avg_count
                        favre = isdefined((@__MODULE__), :avg_density_weighted) &&
                                (@__MODULE__).avg_density_weighted
                        for (_, b) in task.mesh.blocks
                            b.Q_avg === nothing && continue
                            nb_avg = (
                                Int32(cld(b.Nx + 2*NG, task.workspace.threads_light[1])),
                                Int32(cld(b.Ny + 2*NG, task.workspace.threads_light[2])),
                                Int32(cld(b.Nz + 2*NG, task.workspace.threads_light[3])),
                            )
                            @gpu_launch threads=task.workspace.threads_light blocks=nb_avg accumulate_avg_kernel!(
                                b.Q_avg, b.Q, b.U, Int32(avg_count), Nprim,
                                b.Nx, b.Ny, b.Nz, NG, favre,
                            )
                        end
                        gpu_sync()
                        if step % (avg_interval * 10) == 0 && task.mesh.world_rank == 0
                            println(">>> Time-averaging sample $(avg_count) collected.")
                        end
                    end
                end
                StructuredTaskDone
            finally
                _dp_o0 != UInt64(0) && isdefined(@__MODULE__, :_diag_prof_exit!) && _diag_prof_exit!(:post_obs, _dp_o0)
            end
        end

    function _structured_update_outlet_control!(task, step::Int)
        _outlet_sponge_active || return nothing
        n_anchor = isdefined((@__MODULE__), :sponge_anchor_period) ?
            (@__MODULE__).sponge_anchor_period : 50
        n_update = isdefined((@__MODULE__), :sponge_target_period) ?
            (@__MODULE__).sponge_target_period : 20
        if step % n_anchor == 0
            use_fixed_p = isdefined((@__MODULE__), :p_back) && (@__MODULE__).p_back > 0
            if !use_fixed_p
                for bid in sort!(collect(keys(task.mesh.blocks)))
                    b = task.mesh.blocks[bid]
                    nprocs_b = task.mesh.Block_Nprocs[bid + 1]
                    rx_b = b.rx + 1
                    ry_b = b.ry + 1
                    rz_b = b.rz + 1
                    subcomm = get(task.communication.block_comms, bid, nothing)
                    for fid in 1:6
                        haskey(task.mesh.bc_params, (bid, fid)) || continue
                        bc = Int32(get(task.mesh.face_bc, (bid, fid), -1))
                        (bc == Int32(BC_NSCBC_OUTFLOW) || bc == Int32(BC_RIEMANN_OUTFLOW)) || continue
                        num_local = zero(FT)
                        den_local = zero(FT)
                        if fid == 1 && rx_b == 1
                            ix_out = NG + 1
                            p_slice = Array(@view b.Q[ix_out, NG+1:b.Ny+NG, NG+1:b.Nz+NG, 5])
                            a_slice = Array(@view b.Areai[ix_out, NG+1:b.Ny+NG, NG+1:b.Nz+NG])
                            num_local = sum(p_slice .* a_slice)
                            den_local = sum(a_slice)
                        elseif fid == 2 && rx_b == nprocs_b[1]
                            ix_out = b.Nx + NG
                            p_slice = Array(@view b.Q[ix_out, NG+1:b.Ny+NG, NG+1:b.Nz+NG, 5])
                            a_slice = Array(@view b.Areai[ix_out+1, NG+1:b.Ny+NG, NG+1:b.Nz+NG])
                            num_local = sum(p_slice .* a_slice)
                            den_local = sum(a_slice)
                        elseif fid == 3 && ry_b == 1
                            jy_out = NG + 1
                            p_slice = Array(@view b.Q[NG+1:b.Nx+NG, jy_out, NG+1:b.Nz+NG, 5])
                            a_slice = Array(@view b.Areaj[NG+1:b.Nx+NG, jy_out, NG+1:b.Nz+NG])
                            num_local = sum(p_slice .* a_slice)
                            den_local = sum(a_slice)
                        elseif fid == 4 && ry_b == nprocs_b[2]
                            jy_out = b.Ny + NG
                            p_slice = Array(@view b.Q[NG+1:b.Nx+NG, jy_out, NG+1:b.Nz+NG, 5])
                            a_slice = Array(@view b.Areaj[NG+1:b.Nx+NG, jy_out+1, NG+1:b.Nz+NG])
                            num_local = sum(p_slice .* a_slice)
                            den_local = sum(a_slice)
                        elseif fid == 5 && rz_b == 1
                            kz_out = NG + 1
                            p_slice = Array(@view b.Q[NG+1:b.Nx+NG, NG+1:b.Ny+NG, kz_out, 5])
                            a_slice = Array(@view b.Areak[NG+1:b.Nx+NG, NG+1:b.Ny+NG, kz_out])
                            num_local = sum(p_slice .* a_slice)
                            den_local = sum(a_slice)
                        elseif fid == 6 && rz_b == nprocs_b[3]
                            kz_out = b.Nz + NG
                            p_slice = Array(@view b.Q[NG+1:b.Nx+NG, NG+1:b.Ny+NG, kz_out, 5])
                            a_slice = Array(@view b.Areak[NG+1:b.Nx+NG, NG+1:b.Ny+NG, kz_out+1])
                            num_local = sum(p_slice .* a_slice)
                            den_local = sum(a_slice)
                        end
                        if subcomm === nothing
                            num_global = Float64(num_local)
                            den_global = Float64(den_local)
                        else
                            num_global = MPI.Allreduce(Float64(num_local), MPI.SUM, subcomm)
                            den_global = MPI.Allreduce(Float64(den_local), MPI.SUM, subcomm)
                        end
                        p_average = den_global > 0.0 ? FT(num_global / den_global) : zero(FT)
                        old_params = task.mesh.bc_params[(bid, fid)]
                        task.mesh.bc_params[(bid, fid)] = Base.setindex(
                            old_params, p_average, BCP_OUTLET_PAVG,
                        )
                    end
                end
            end
        end
        @static if !@isdefined(ENABLE_FLOW_CONTROL_MODULE) || ENABLE_FLOW_CONTROL_MODULE
            if step % n_update == 0
                for (_, b) in task.mesh.blocks
                    b.sponge_sigma === nothing && continue
                    nb_sp = (
                        cld(b.Nx + 2*NG, nthreads[1]),
                        cld(b.Ny + 2*NG, nthreads[2]),
                        cld(b.Nz + 2*NG, nthreads[3]),
                    )
                    alpha = isdefined((@__MODULE__), :sponge_target_alpha) ?
                        (@__MODULE__).sponge_target_alpha : FT(0.01)
                    @gpu_launch threads=nthreads blocks=nb_sp update_sponge_U_target_kernel!(
                        b.sponge_U_target, b.U, b.sponge_sigma, alpha,
                        b.Nx, b.Ny, b.Nz,
                    )
                end
                gpu_sync()
            end
        end
        return nothing
    end

    function _structured_fringe_residual!(task)
        _fringe_active || return -1.0
        _fr_num_local = 0.0
        _fr_den_local = 0.0
        for (_, b) in task.mesh.blocks
            numerator,denominator = _structured_fringe_local_residual_sums(b)
            _fr_num_local += numerator
            _fr_den_local += denominator
        end
        fr_num_global = MPI.Allreduce(
            Float64(_fr_num_local), MPI.SUM, MPI.COMM_WORLD,
        )
        fr_den_global = MPI.Allreduce(
            Float64(_fr_den_local), MPI.SUM, MPI.COMM_WORLD,
        )
        return fr_den_global > 0.0 ? sqrt(fr_num_global / fr_den_global) : 0.0
    end

    run_state.structured_post_task_callbacks[:post_diagnostic] =
        (ctx, rt, node) -> begin
            _dp_o0 = isdefined(@__MODULE__, :_diag_prof_enter) ? _diag_prof_enter() : UInt64(0)
            try
                task = structured_task_execution(ctx)
                state = task.step
                step = state[:tt]
                _structured_update_outlet_control!(task, step)
                if _fringe_active && (step % 100 == 0 || step <= 20)
                    state[:fringe_residual] = _structured_fringe_residual!(task)
                else
                    state[:fringe_residual] = -1.0
                end
                # Keep the existing cadence, but make the check a graph node so
                # output cannot observe a state that has not passed the global
                # finite-value reduction.
                if (!@isdefined(ENABLE_DIAGNOSTICS_MODULE) || ENABLE_DIAGNOSTICS_MODULE) &&
                   step_plt > 0 && step % step_plt == 0
                    local_nan = false
                    use_diag_buf = hasproperty(task, :diagnostics) && task.diagnostics !== nothing &&
                        hasproperty(task.diagnostics, :nan_flag_gpu) && task.diagnostics.nan_flag_gpu !== nothing
                    for (_, b) in task.mesh.blocks
                        nan_found, _ = use_diag_buf ?
                            _has_nan(b.U; flag_gpu=task.diagnostics.nan_flag_gpu, flag_cpu=task.diagnostics.nan_flag_cpu) :
                            _has_nan(b.U)
                        local_nan |= nan_found
                    end
                    nan_detected = MPI.Allreduce(local_nan, MPI.LOR, MPI.COMM_WORLD)
                    if nan_detected
                        if task.mesh.world_rank == 0
                            printstyled("Oops, NaN detected at step $step\n", color=:red)
                            flush(stdout)
                        end
                        return StructuredTaskFailed
                    end
                end

                entropy_enabled = (isdefined((@__MODULE__), :_entropy_diagnostic_enabled) ?
                    (@__MODULE__)._entropy_diagnostic_enabled :
                    ((!@isdefined(ENABLE_DIAGNOSTICS_MODULE) || ENABLE_DIAGNOSTICS_MODULE) &&
                     isdefined((@__MODULE__), :entropy) && (@__MODULE__).entropy === true)) &&
                    (step % 100 == 0 || step <= 20)
                if entropy_enabled
                    local_entropy = 0.0
                    for (_, b) in task.mesh.blocks
                        entropy_buffer = get!(entropy_scratch, b.id) do
                            similar(b.LTS_dt)
                        end
                        fill!(entropy_buffer, zero(FT))
                        threads_entropy = (Int32(8), Int32(8), Int32(4))
                        blocks_entropy = (
                            cld(Int32(b.Nx + 2*NG), threads_entropy[1]),
                            cld(Int32(b.Ny + 2*NG), threads_entropy[2]),
                            cld(Int32(b.Nz + 2*NG), threads_entropy[3]),
                        )
                        @gpu_launch threads=threads_entropy blocks=blocks_entropy entropy_total_kernel!(
                            entropy_buffer, b.U, b.Q, b.Vol, FT(γ),
                            FT(entropy_reference_density), Int32(NG),
                            Int32(b.Nx), Int32(b.Ny), Int32(b.Nz),
                            b.B0_cell, b.E_pert, b.rho_e_aux,
                        )
                        local_entropy += Float64(sum(entropy_buffer))
                    end
                    state[:entropy] = MPI.Allreduce(
                        local_entropy, MPI.SUM, MPI.COMM_WORLD,
                    )
                end
                StructuredTaskDone
            finally
                _dp_o0 != UInt64(0) && isdefined(@__MODULE__, :_diag_prof_exit!) && _diag_prof_exit!(:post_obs, _dp_o0)
            end
        end

    run_state.structured_post_task_callbacks[:post_plot_output] =
        (ctx, rt, node) -> begin
            task = structured_task_execution(ctx)
            state = task.step
            step = state[:tt]
            if get(state, :force_plot, false) ||
               (step_plt > 0 && step % step_plt == 0) || step == maxStep
                plotFile_multiblock(
                    step, state[:committed_time], task.mesh.blocks, task.mesh.world_rank,
                    task.mesh.Nblocks, task.mesh.Block_Nprocs, task.communication.block_comms,
                    force=get(state, :force_plot, false),
                )
            end
            StructuredTaskDone
        end
    run_state.structured_post_task_callbacks[:post_checkpoint_output] =
        (ctx, rt, node) -> begin
            task = structured_task_execution(ctx)
            state = task.step
            step = state[:tt]
            # Schedule only. Capture/publication belongs to the outer accepted
            # boundary, after average/in-situ/maintenance have also succeeded.
            state[:checkpoint_intent] = chk_out && (step % step_chk == 0 || step == maxStep)
            StructuredTaskDone
        end
    run_state.structured_post_task_callbacks[:post_average_output] =
        (ctx, rt, node) -> begin
            task = structured_task_execution(ctx)
            state = task.step
            step = state[:tt]
            if (!@isdefined(ENABLE_DIAGNOSTICS_MODULE) || ENABLE_DIAGNOSTICS_MODULE) &&
               (step % avg_total == 0 || step == maxStep)
                avg_count = task.control.global_avg_count === nothing ? 0 : Int(task.control.global_avg_count)
                averageFile(
                    step, task.mesh.blocks, task.mesh.world_rank, task.mesh.Block_Nprocs, task.communication.block_comms;
                    avg_count=avg_count,
                )
            end
            StructuredTaskDone
        end
    run_state.structured_post_task_callbacks[:post_in_situ] =
        (ctx, rt, node) -> begin
            _dp_o0 = isdefined(@__MODULE__, :_diag_prof_enter) ? _diag_prof_enter() : UInt64(0)
            try
                task = structured_task_execution(ctx)
                state = task.step
                if isdefined((@__MODULE__), :in_situ_post_process)
                    task.operations.observe!() do
                        _structured_in_situ_post!(run_state,state)
                    end
                end
                StructuredTaskDone
            finally
                _dp_o0 != UInt64(0) && isdefined(@__MODULE__, :_diag_prof_exit!) && _diag_prof_exit!(:post_obs, _dp_o0)
            end
        end
    return nothing
end
