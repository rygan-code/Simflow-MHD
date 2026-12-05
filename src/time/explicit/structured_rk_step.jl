# Explicit RK preparation owns base copies, timestep selection, pre-splits
# and existing controller/diagnostic seeds. It does not accept a physical step.
# Cell base copies include ghosts; CT face bases remain in rk_edge_emf.
function seed_structured_rk_base!(blocks; reset_fofc::Bool=false)
    for (_, b) in blocks
        snapshot_structured_rk_base!(b)
        if reset_fofc
            b.fofc_flag === nothing || fill!(b.fofc_flag, -one(FT))
        end
    end
    return nothing
end

const _DT_MIN_REDUCE_WORKSPACE = Dict{Any, Any}()

function _dt_min_root_array(a)
    root = a
    while root isa Union{SubArray, Base.ReshapedArray}
        root = parent(root)
    end
    return root
end

function _structured_dt_min_buffers(template, nworkers::Int, mid_len::Int)
    key = (Base.typename(typeof(_dt_min_root_array(template))), FT)
    entry = get(_DT_MIN_REDUCE_WORKSPACE, key, nothing)
    if entry !== nothing &&
       length(entry.partial) >= nworkers &&
       length(entry.mid) >= mid_len
        return entry.partial, entry.mid, entry.totals
    end
    new_workers = entry === nothing ? nworkers : max(nworkers, length(entry.partial))
    new_mid = entry === nothing ? mid_len : max(mid_len, length(entry.mid))
    partial = similar(template, FT, new_workers)
    mid = similar(template, FT, new_mid)
    totals = similar(template, FT, 1)
    _DT_MIN_REDUCE_WORKSPACE[key] = (; partial, mid, totals)
    return partial, mid, totals
end

function _structured_dt_min_partial_kernel!(
    partial, LTS_dt, nxp::Int32, nyp::Int32, nzp::Int32, nblocks_x::Int32,
)
    tid = threadIdx().x
    bx = blockIdx().x
    bdim = blockDim().x
    worker = (bx - Int32(1)) * bdim + tid
    n_jk = nyp * nzp
    ng = Int32(NG)
    acc = FT(Inf)
    jk = bx - Int32(1)
    @inbounds while jk < n_jk
        u_jk = jk % UInt32
        u_ny = nyp % UInt32
        k0 = Base.udiv_int(u_jk, u_ny)
        j = ((u_jk - k0 * u_ny) % Int32) + Int32(1)
        k = (k0 % Int32) + Int32(1)
        jj = j + ng
        kk = k + ng
        i = tid
        while i <= nxp
            raw = FT(LTS_dt[i + ng, jj, kk])
            val = ifelse(isfinite(raw) && raw > zero(FT), raw, FT(NaN))
            acc = ifelse(isnan(acc) || isnan(val), FT(NaN), ifelse(val < acc, val, acc))
            i += bdim
        end
        jk += nblocks_x
    end
    @inbounds partial[worker] = acc
    return
end

function _structured_dt_min_collapse_mid_kernel!(
    mid, partial, nworkers::Int32, mid_len::Int32,
)
    tid = threadIdx().x
    tid > mid_len && return
    acc = FT(Inf)
    worker = tid
    @inbounds while worker <= nworkers
        val = partial[worker]
        acc = ifelse(isnan(acc) || isnan(val), FT(NaN), ifelse(val < acc, val, acc))
        worker += mid_len
    end
    @inbounds mid[tid] = acc
    return
end

function _structured_dt_min_collapse_kernel!(
    totals, mid, mid_len::Int32,
)
    acc = FT(Inf)
    @inbounds for worker in Int32(1):mid_len
        val = mid[worker]
        acc = ifelse(isnan(acc) || isnan(val), FT(NaN), ifelse(val < acc, val, acc))
    end
    @inbounds totals[1] = acc
    return
end

function _structured_reduce_interior_dt_min(LTS_dt, nxp::Int, nyp::Int, nzp::Int)::FT
    if LTS_dt isa Array || (isdefined(@__MODULE__, :USE_CPU) && getfield(@__MODULE__, :USE_CPU))
        interior_dt = @view(LTS_dt[NG+1:NG+nxp, NG+1:NG+nyp, NG+1:NG+nzp])
        return FT(mapreduce(
            value -> ifelse(isfinite(value) && value > zero(FT), value, FT(NaN)),
            (a, b) -> ifelse(isnan(a) || isnan(b), FT(NaN), ifelse(a < b, a, b)),
            interior_dt; init=FT(Inf),
        ))
    end
    (nxp <= 0 || nyp <= 0 || nzp <= 0) && return FT(Inf)
    tpb = min(64, max(nxp, 1))
    nblocks_x = min(max(nyp * nzp, 1), 256)
    nworkers = tpb * nblocks_x
    mid_len = min(nworkers, 64)
    partial_d, mid_d, totals_d = _structured_dt_min_buffers(LTS_dt, nworkers, mid_len)
    @gpu_launch threads=(Int32(tpb), Int32(1), Int32(1)) blocks=(Int32(nblocks_x), Int32(1), Int32(1)) _structured_dt_min_partial_kernel!(
        partial_d, LTS_dt, Int32(nxp), Int32(nyp), Int32(nzp), Int32(nblocks_x),
    )
    @gpu_launch threads=(Int32(mid_len), Int32(1), Int32(1)) blocks=(Int32(1), Int32(1), Int32(1)) _structured_dt_min_collapse_mid_kernel!(
        mid_d, partial_d, Int32(nworkers), Int32(mid_len),
    )
    @gpu_launch threads=(Int32(1), Int32(1), Int32(1)) blocks=(Int32(1), Int32(1), Int32(1)) _structured_dt_min_collapse_kernel!(
        totals_d, mid_d, Int32(mid_len),
    )
    return FT(Array(totals_d)[1])
end

function prepare_structured_rk_step!(task)
    state = task.step
    tt_stage = state[:tt]
    fill!(state[:fofc_next_iteration],0)
    fill!(state[:fofc_last_iteration],0)
    @static if (!@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE) && CT_POSITIVITY_DIAGNOSTICS
        ct_reset_positivity!(task.workspace.shared_ct_pos_meta, task.workspace.shared_ct_pos_values)
    end
    seed_structured_rk_base!(task.mesh.blocks; reset_fofc=true)

    stage_start_dict = get(state, :ct_energy_budget_stage_start, nothing)
    if stage_start_dict isa Dict{Int,Vector{Float64}}
        empty!(stage_start_dict)
    else
        state[:ct_energy_budget_stage_start] = Dict{Int,Vector{Float64}}()
    end
    prediv_dict = get(state, :ct_energy_budget_prediv, nothing)
    if prediv_dict isa Dict{Int,Vector{Float64}}
        empty!(prediv_dict)
    else
        state[:ct_energy_budget_prediv] = Dict{Int,Vector{Float64}}()
    end

    ch_cfl = zero(FT)
    @static if !@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE
        if equation_type == :MHD && !ct_mode
            cf_max_local = zero(FT)
            for (_, block) in task.mesh.blocks
                block_cf = glm_max_signal_speed(block.Q, block.Nx, block.Ny, block.Nz)
                cf_max_local = (isnan(cf_max_local) || !isfinite(block_cf)) ? FT(NaN) : max(cf_max_local, block_cf)
            end
            ch_reduced = MPI.Allreduce(
                FT[!isfinite(cf_max_local) ? one(FT) : zero(FT),
                   isfinite(cf_max_local) ? cf_max_local : zero(FT)],
                MPI.MAX, MPI.COMM_WORLD,
            )
            ch_reduced[1] != zero(FT) && error("Non-finite GLM signal speed detected")
            ch_cfl = max(ch_reduced[2], FT(1.0e-10))
            task.control.ch_glm_current = ch_cfl
        end
    end
    task.control.current_dt = if adaptive_dt || LTS
        task.control.dt_min = FT(1e10)
        for (_, b) in task.mesh.blocks
            dt_threads = (b.LTS_dt isa Array || (isdefined(@__MODULE__, :USE_CPU) && getfield(@__MODULE__, :USE_CPU))) ?
                nthreads : (Int32(64), Int32(2), Int32(2))
            nb = (
                cld(b.Nx + 2 * NG, dt_threads[1]),
                cld(b.Ny + 2 * NG, dt_threads[2]),
                cld(b.Nz + 2 * NG, dt_threads[3]),
            )
            @gpu_launch threads=dt_threads blocks=nb compute_dt(
                b.LTS_dt, b.Q, b.Vol, b.Areai, b.Areaj, b.Areak,
                b.nxi, b.nyi, b.nzi, b.nxj, b.nyj, b.nzj,
                b.nxk, b.nyk, b.nzk, b.Nx, b.Ny, b.Nz, ch_cfl,
            )
            dt_local = _structured_reduce_interior_dt_min(b.LTS_dt, b.Nx, b.Ny, b.Nz)
            task.control.dt_min = (isnan(task.control.dt_min) || isnan(dt_local)) ?
                FT(NaN) : min(task.control.dt_min, dt_local)
        end
        dt_local_val = task.control.dt_min
        bad_dt_local = !isfinite(dt_local_val) || dt_local_val <= zero(FT)
        cfl_reduced = MPI.Allreduce(
            FT[bad_dt_local ? zero(FT) : one(FT),
               bad_dt_local ? FT(Inf) : dt_local_val],
            MPI.MIN, MPI.COMM_WORLD,
        )
        cfl_reduced[1] == zero(FT) && error("Invalid or non-finite adaptive dt detected in LTS_dt")
        cfl_dt = cfl_reduced[2]
        # Some comparison cases need to reproduce a reference code's
        # smaller adaptive step exactly.  Keep this opt-in: only an
        # entry script that defines adaptive_dt_max can request it.
        if isdefined(@__MODULE__, :adaptive_dt_max)
            min(cfl_dt, FT(getfield(@__MODULE__, :adaptive_dt_max)))
        else
            cfl_dt
        end
    else
        FT(dt)
    end
    # Physical-time methods land on the requested endpoint. LTS keeps
    # its steady-state pseudo-time interpretation and local CFL steps.
    if !LTS
        task.control.current_dt = min(task.control.current_dt,FT(task.control.max_time_limit-state[:active_time]))
    end
    state[:current_dt] = task.control.current_dt

    split_source_active = apply_structured_split_sources!(
        task.mesh.blocks, FT(0.5) * task.control.current_dt, nthreads;
        workspace=task.workspace.structured_split_source_buffers,time=state[:active_time],
        repair_count=hasproperty(task.workspace, :shared_positivity_count) ?
            task.workspace.shared_positivity_count : nothing,
        comm=isdefined(@__MODULE__, :MPI) ? MPI.COMM_WORLD : nothing,
        ch_glm=(hasproperty(task.control, :ch_glm_current) && task.control.ch_glm_current !== nothing ?
            FT(task.control.ch_glm_current) : zero(FT)),
    )
    state[:split_source_active] = split_source_active
    if split_source_active
        task.operations.sync_blocks!(state[:active_time]; step=tt_stage, rk_stage=0)
        seed_structured_rk_base!(task.mesh.blocks)
    end

    @static if ct_resistive_strang_active
        task.operations.run_structured_resistive_taskgraph_step!(
            tt_stage, state[:active_time], task.control.current_dt;
            phase=:pre,
            split_dt=FT(0.5) * task.control.current_dt,
            split_start_time=state[:active_time],
            split_half=1,
        )
        seed_structured_rk_base!(task.mesh.blocks)
    end
    if _ct_energy_budget_enabled
        for (bid, b) in task.mesh.blocks
            b.Bx_face === nothing && continue
            s = task.diagnostics.ct_energy_budget_scratch[bid]
            state[:ct_energy_budget_stage_start][bid] =
                ct_energy_budget_state_sample!(
                    s.state, b.U, b.Q, b.Vol,
                    b.Nx, b.Ny, b.Nz, nthreads,
                )
        end
    end

    state[:forcex] = task.control.forcex
    state[:flowx] = task.control.flowx
    state[:cmf_f1_val] = task.control.cmf_f1_val
    state[:deschamps_f1_val] = task.control.deschamps_f1_val
    state[:deschamps_flowx_val] = task.control.deschamps_flowx_val
    @static if !@isdefined(ENABLE_FLOW_CONTROL_MODULE) || ENABLE_FLOW_CONTROL_MODULE
        if flow_forcing
            if forcing_mode == 1
                state[:forcex], state[:flowx] = Update_bulk_force_params(
                    task.mesh.blocks, tt_stage, 1, MPI.COMM_WORLD, task.mesh.world_rank,
                )
            elseif forcing_mode == 2
                state[:cmf_f1_val] = Update_const_massflux_params(
                    task.mesh.blocks, tt_stage, 1, task.control.current_dt,
                    MPI.COMM_WORLD, task.mesh.world_rank,
                )
            elseif forcing_mode == 3 || forcing_mode == 4 ||
                   (isdefined((@__MODULE__), :cebl_forcing) && (@__MODULE__).cebl_forcing)
                cebl_main_blocks = isdefined(@__MODULE__, :_cebl_main_block_count) ?
                    _cebl_main_block_count(length(task.mesh.Block_Nprocs)) : 5
                forcing_blocks = (
                    isdefined((@__MODULE__), :cebl_forcing) && (@__MODULE__).cebl_forcing
                ) ? Dict{Int,Block}(
                    id => b for (id, b) in task.mesh.blocks if id >= cebl_main_blocks
                ) : task.mesh.blocks
                controller_update = forcing_mode == 4 ?
                    Update_selected_deschamps_pipe_params : Update_deschamps_pipe_params
                state[:deschamps_f1_val], state[:deschamps_flowx_val] =
                    controller_update(
                        forcing_blocks, tt_stage, 1, task.control.current_dt,
                        MPI.COMM_WORLD, task.mesh.world_rank,
                    )
            end
        end
        if test_case == "HIT" || test_case == "MHDHIT"
            hit_values = Update_HIT_forcing(
                task.mesh.blocks, hit_forcing_A, MPI.COMM_WORLD, task.mesh.world_rank,
                tt_stage, 1,
            )
            state[:hit_u_mean] = hit_values[1]
            state[:hit_v_mean] = hit_values[2]
            state[:hit_w_mean] = hit_values[3]
            state[:hit_Bx_mean] = hit_values[4]
            state[:hit_By_mean] = hit_values[5]
            state[:hit_Bz_mean] = hit_values[6]
        end
    end
    task.diagnostics._ct_local_audit_seed!(state, 1)
    state[:rk_stage] = 1
    isdefined(@__MODULE__, :_ct_fofc_stage_cache_reset!) && _ct_fofc_stage_cache_reset!(task, 1)
    return structured_rk_step_parameters(state)
end

function prepare_structured_rk_stage!(task, stage::Integer)
    state = task.step
    state[:fofc_next_iteration][stage] = 0
    state[:fofc_last_iteration][stage] = 0
    @static if (!@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE) && CT_POSITIVITY_DIAGNOSTICS
        ct_reset_positivity!(task.workspace.shared_ct_pos_meta, task.workspace.shared_ct_pos_values)
    end
    for (_,b) in task.mesh.blocks
        b.fofc_flag === nothing || fill!(b.fofc_flag,-one(FT))
    end
    if _ct_energy_budget_enabled
        for (bid, b) in task.mesh.blocks
            b.Bx_face === nothing && continue
            scratch = task.diagnostics.ct_energy_budget_scratch[bid]
            state[:ct_energy_budget_stage_start][bid] =
                ct_energy_budget_state_sample!(
                    scratch.state, b.U, b.Q, b.Vol,
                    b.Nx, b.Ny, b.Nz, nthreads,
                )
        end
    end
    task.diagnostics._ct_local_audit_seed!(state, stage)
    state[:rk_stage] = stage
    isdefined(@__MODULE__, :_ct_fofc_stage_cache_reset!) && _ct_fofc_stage_cache_reset!(task, stage)
    return nothing
end

if !@isdefined(recover_structured_rk_stage!)
    include(joinpath(@__DIR__, "structured_rk_stage_recovery.jl"))
end
