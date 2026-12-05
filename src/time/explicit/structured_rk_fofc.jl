# Original FOFC support proposal, same-source transport correction and closure.
# commit_structured_rk_fofc_flags! publishes selector channels only: no U,
# authoritative face-B or physical-clock commit. WORLD reductions/Abort stay here.

mutable struct _CTFOFCStageCache
    step::Int
    stage::Int
    blocks::Dict{Int, Any}
    valid::Dict{Int, Bool}
    clean_stage::Vector{Bool}
    edges_reusable::Vector{Bool}
    enabled::Bool
end

const _CT_FOFC_STAGE_CACHE = WeakKeyDict{Any, _CTFOFCStageCache}()
const _CT_FOFC_STAGE_CACHE_MAX_BYTES = 256 * 1024 * 1024

@inline function _ct_fofc_stage_cache_supported()::Bool
    @static if !@isdefined(equation_type) || equation_type != :MHD ||
               !@isdefined(ct_mode) || !ct_mode ||
               !@isdefined(ct_first_order_flux_correction) || !ct_first_order_flux_correction ||
               (@isdefined(CT_EM_FLUX_CAPTURE) && CT_EM_FLUX_CAPTURE) ||
               (@isdefined(CT_PRODUCER_FLUX_CAPTURE) && CT_PRODUCER_FLUX_CAPTURE) ||
               (@isdefined(CT_INTERFACE_TRACE_ENABLED) && CT_INTERFACE_TRACE_ENABLED) ||
               (@isdefined(CT_POINT6_PRESSURE_AUDIT) && CT_POINT6_PRESSURE_AUDIT)
        return false
    else
        return !(isdefined(@__MODULE__, :ot2d_debug_interface_flux) &&
                 Bool(getfield(@__MODULE__, :ot2d_debug_interface_flux)))
    end
end

@inline _ct_array_bytes(arr) = length(arr) * sizeof(eltype(arr))

function _ct_fofc_stage_cache_for(task)::Union{Nothing, _CTFOFCStageCache}
    _ct_fofc_stage_cache_supported() || return nothing
    ws = task.workspace
    isimmutable(ws) && return nothing
    hasproperty(ws, :shared_Fx) || return nothing
    ws.shared_Fx === nothing && return nothing
    hasproperty(ws, :shared_rho_sum_x) || return nothing
    ws.shared_rho_sum_x === nothing && return nothing
    if hasproperty(task, :diagnostics) && task.diagnostics !== nothing &&
       hasproperty(task.diagnostics, :_ct_local_audit_enabled) &&
       task.diagnostics._ct_local_audit_enabled
        return nothing
    end
    return get!(_CT_FOFC_STAGE_CACHE, ws) do
        nblocks = hasproperty(task, :mesh) && hasproperty(task.mesh, :blocks) ?
            max(length(task.mesh.blocks), 1) : 1
        per_block_bytes =
            _ct_array_bytes(ws.shared_Fx) +
            _ct_array_bytes(ws.shared_Fy) +
            _ct_array_bytes(ws.shared_Fz) +
            _ct_array_bytes(ws.shared_rho_sum_x) +
            _ct_array_bytes(ws.shared_rho_sum_y) +
            _ct_array_bytes(ws.shared_rho_sum_z)
        _CTFOFCStageCache(
            -1, -1, Dict{Int, Any}(), Dict{Int, Bool}(),
            fill(false, 3), fill(false, 3),
            nblocks * per_block_bytes <= _CT_FOFC_STAGE_CACHE_MAX_BYTES,
        )
    end
end

function _ct_fofc_stage_cache_reset!(task, stage::Integer)
    cache = _ct_fofc_stage_cache_for(task)
    cache === nothing && return nothing
    cache.step = Int(task.step[:tt])
    cache.stage = Int(stage)
    empty!(cache.valid)
    s_idx = Int(stage)
    if 1 <= s_idx <= length(cache.clean_stage)
        cache.clean_stage[s_idx] = false
        cache.edges_reusable[s_idx] = false
    end
    return nothing
end

@inline function _ct_fofc_stage_cache_is_valid(cache, state, stage::Integer, bid::Integer)::Bool
    cache === nothing && return false
    return cache.enabled && cache.step == Int(state[:tt]) &&
           cache.stage == Int(stage) && get(cache.valid, Int(bid), false)
end

@inline function _ct_fofc_stage_is_clean(cache, state, stage::Integer)::Bool
    cache === nothing && return false
    s_idx = Int(stage)
    return cache.enabled && cache.step == Int(state[:tt]) &&
           cache.stage == s_idx && 1 <= s_idx <= length(cache.clean_stage) &&
           cache.clean_stage[s_idx]
end

@inline function _ct_fofc_stage_edges_reusable(cache, state, stage::Integer)::Bool
    cache === nothing && return false
    s_idx = Int(stage)
    return cache.enabled && cache.step == Int(state[:tt]) &&
           cache.stage == s_idx && 1 <= s_idx <= length(cache.edges_reusable) &&
           cache.edges_reusable[s_idx]
end

function _ct_fofc_stage_cache_save!(cache::_CTFOFCStageCache, task, bid::Integer)
    ws = task.workspace
    entry = get!(cache.blocks, Int(bid)) do
        (
            similar(ws.shared_Fx), similar(ws.shared_Fy), similar(ws.shared_Fz),
            similar(ws.shared_rho_sum_x), similar(ws.shared_rho_sum_y), similar(ws.shared_rho_sum_z),
        )
    end
    copyto!(entry[1], ws.shared_Fx)
    copyto!(entry[2], ws.shared_Fy)
    copyto!(entry[3], ws.shared_Fz)
    copyto!(entry[4], ws.shared_rho_sum_x)
    copyto!(entry[5], ws.shared_rho_sum_y)
    copyto!(entry[6], ws.shared_rho_sum_z)
    cache.valid[Int(bid)] = true
    return nothing
end

function _ct_fofc_stage_cache_restore!(cache::_CTFOFCStageCache, task, bid::Integer)
    ws = task.workspace
    entry = cache.blocks[Int(bid)]
    copyto!(ws.shared_Fx, entry[1])
    copyto!(ws.shared_Fy, entry[2])
    copyto!(ws.shared_Fz, entry[3])
    copyto!(ws.shared_rho_sum_x, entry[4])
    copyto!(ws.shared_rho_sum_y, entry[5])
    copyto!(ws.shared_rho_sum_z, entry[6])
    return nothing
end

@inline function _ct_fofc_can_reuse_flux(cache, state, stage::Integer, bid::Integer, phase::Symbol)::Bool
    _ct_fofc_stage_cache_is_valid(cache, state, stage, bid) || return false
    phase === :fofc_detect && return true
    phase === :rk && _ct_fofc_stage_edges_reusable(cache, state, stage) && return true
    @static if @isdefined(ct_emf_scheme) && @isdefined(CT_EMF_WENO7_SG07) && ct_emf_scheme == CT_EMF_WENO7_SG07
        return false
    else
        return phase === :fofc_edge || phase === :rk
    end
end

function begin_structured_rk_fofc_iteration!(task)
    ct_reset_fofc_iteration!(
        task.workspace.shared_ct_pos_meta,task.workspace.shared_ct_pos_values,
    )
    return nothing
end

function finalize_structured_rk_fofc_iteration!(task, stage::Integer, iteration)
    state = task.step
    counts = ct_fofc_iteration_counts(task.workspace.shared_ct_pos_meta)
    global_counts = MPI.Allreduce(
        [counts.new_cells, counts.bad_cells, counts.reduced_cells, counts.unrecoverable_cells],
        MPI.SUM, MPI.COMM_WORLD,
    )
    global_new = global_counts[1]
    global_bad = global_counts[2]
    global_reduced = global_counts[3]
    global_unrecoverable = global_counts[4]
    state[:fofc_last_iteration][stage] = iteration
    if task.diagnostics._ct_fofc_anchor_diagnostic_enabled && counts.bad_cells > 0
        meta_h,values_h = ct_positivity_snapshot(
            task.workspace.shared_ct_pos_meta,task.workspace.shared_ct_pos_values,
        )
        if meta_h[1] != Int32(0)
            @printf(
                "CT_FOFC_CANDIDATE_DIAG step=%d rk=%d iter=%d rank=%d site=%d idx=(%d,%d,%d) lcell=(%d,%d,%d) rho=%.17e KE=%.17e ME=%.17e raw_ei=%.17e raw_p=%.17e B=(%.17e,%.17e,%.17e) U5=%.17e",
                state[:tt],stage,iteration,task.mesh.world_rank,meta_h[2],
                meta_h[5],meta_h[6],meta_h[7],
                Int(meta_h[5])-Int(NG),Int(meta_h[6])-Int(NG),
                Int(meta_h[7])-Int(NG),
                values_h[1],values_h[2],values_h[3],values_h[4],
                values_h[5],values_h[6],values_h[7],values_h[8],
                values_h[10],
            )
            # The deciding dual-energy representation, same-source with
            # the numbers above.  This printf is the ONLY FOFC output
            # proven to reach the log before the abort: the strict
            # message in ct_check_positivity_or_abort! returns early on
            # any rank that did not locally claim, and the unconditional
            # MPI.Abort that follows then kills the claiming rank before
            # it can print.  Without branch here, a negative carrier and
            # an unmeasured one are indistinguishable, because
            # raw_ei == U5 - KE - ME holds in BOTH representations by
            # construction of mhd_raw_thermo.
            if length(values_h) >= CT_POS_VALUE_LEN
                @printf(
                    " branch=%s raw_ei_primary=%.17e carrier_q=%.17e carrier_usable=%.17e",
                    ct_pos_branch_name(values_h[CT_POS_VAL_BRANCH]),
                    values_h[CT_POS_VAL_RAW_EI_PRIMARY],
                    values_h[CT_POS_VAL_CARRIER_Q],
                    values_h[CT_POS_VAL_CARRIER_USABLE],
                )
            end
            println()
            flush(stdout)
        end
    end
    if task.mesh.world_rank == 0 && global_bad > 0 &&
       task.diagnostics._ct_should_report_fallback(state[:tt])
        @printf(
            "CT_FOFC_CLOSURE step=%d rk=%d iter=%d new=%d reduced=%d bad=%d unrecoverable=%d\n",
            state[:tt],stage,iteration,global_new,global_reduced,
            global_bad,global_unrecoverable,
        )
    end
    if global_bad == 0
        state[:fofc_next_iteration][stage] = 0
        if iteration == 0
            cache = _ct_fofc_stage_cache_for(task)
            s_idx = Int(stage)
            if cache !== nothing && cache.enabled &&
               cache.step == Int(state[:tt]) && cache.stage == s_idx &&
               1 <= s_idx <= length(cache.clean_stage)
                cache.clean_stage[s_idx] = true
                jplan = hasproperty(task, :communication) && hasproperty(task.communication, :ct_junction_plan) ?
                    task.communication.ct_junction_plan : nothing
                cache.edges_reusable[s_idx] =
                    (jplan === nothing || isempty(jplan.topologies))
            end
        end
    elseif global_unrecoverable == 0 &&
           global_new+global_reduced > 0 &&
           iteration < Int(ct_fofc_max_iterations)
        state[:fofc_next_iteration][stage] = iteration+1
    else
        if task.mesh.world_rank == 0
            reason = global_unrecoverable > 0 ?
                "the no-transport RK anchor is inadmissible" :
                global_new+global_reduced == 0 ?
                "the local convex coefficient cannot be reduced " *
                "further" :
                "the troubled-cell set did not close within " *
                "ct_fofc_max_iterations=$(ct_fofc_max_iterations)"
            printstyled(
                "CT FOFC closure failed at step=$(state[:tt]) " *
                "RK=$stage iteration=$iteration: $reason " *
                "(new=$global_new reduced=$global_reduced " *
                "bad=$global_bad " *
                "unrecoverable=$global_unrecoverable)\n",
                color=:red,
            )
            flush(stdout)
        end
        if task.diagnostics._ct_fofc_anchor_diagnostic_enabled
            meta_h,_ = ct_positivity_snapshot(
                task.workspace.shared_ct_pos_meta,task.workspace.shared_ct_pos_values,
            )
            ii,jj,kk = Int(meta_h[5]),Int(meta_h[6]),Int(meta_h[7])
            for (bid,b) in task.mesh.blocks
                inside = 1 <= ii <= size(b.U,1) &&
                    1 <= jj <= size(b.U,2) && 1 <= kk <= size(b.U,3)
                inside || continue
                epert = b.E_pert === nothing ? NaN :
                    Array(b.E_pert[ii:ii,jj:jj,kk:kk])[1]
                epert_n = b.E_pert_n === nothing ? NaN :
                    Array(b.E_pert_n[ii:ii,jj:jj,kk:kk])[1]
                u = vec(Array(b.U[ii:ii,jj:jj,kk:kk,1:5]))
                un = vec(Array(b.Un[ii:ii,jj:jj,kk:kk,1:5]))
                q = vec(Array(b.Q[ii:ii,jj:jj,kk:kk,:]))
                b0_vec = b.B0_cell === nothing ? fill(NaN,3) :
                    vec(Array(b.B0_cell[ii:ii,jj:jj,kk:kk,1:3]))
                coeff = Float64(structured_rk_weight(FT,stage))
                anchor_epert = epert_n + coeff*(epert-epert_n)
                # Record the owning block and global cell coordinate at the
                # failing FOFC anchor.  The positivity callback itself only
                # receives the shared meta buffer, so reporting block=-1
                # loses the interface location needed to diagnose CT halo
                # corruption.  Also snapshot all six surrounding face fluxes
                # before the process aborts; this is diagnostic-only.
                gx,gy,gz = Int(b.ox) + ii - Int(NG),
                    Int(b.oy) + jj - Int(NG), Int(b.oz) + kk - Int(NG)
                fx = b.Bx_face === nothing ? fill(NaN,2) :
                    vec(Array(b.Bx_face[ii:ii+1,jj:jj,kk:kk]))
                fy = b.By_face === nothing ? fill(NaN,2) :
                    vec(Array(b.By_face[ii:ii,jj:jj+1,kk:kk]))
                fz = b.Bz_face === nothing ? fill(NaN,2) :
                    vec(Array(b.Bz_face[ii:ii,jj:jj,kk:kk+1]))
                @printf(
                    "CT_FOFC_ANCHOR_DIAG rank=%d block=%d idx=(%d,%d,%d) global=(%d,%d,%d) rk_a=%.17e Epert=%.17e Epert_n=%.17e anchor_Epert=%.17e U5=%.17e Un5=%.17e U5-Epert=%.17e Un5-Epert_n=%.17e Qp=%.17e Qr=%.17e QB=(%.17e,%.17e,%.17e) B0=(%.17e,%.17e,%.17e) faces_x=(%.17e,%.17e) faces_y=(%.17e,%.17e) faces_z=(%.17e,%.17e)\n",
                    task.mesh.world_rank,bid,ii,jj,kk,gx,gy,gz,coeff,epert,epert_n,
                    anchor_epert,u[5],un[5],u[5]-epert,
                    un[5]-epert_n,q[5],q[1],q[QBX],q[QBY],q[QBZ],
                    b0_vec[1],b0_vec[2],b0_vec[3],
                    fx[1],fx[2],fy[1],fy[2],fz[1],fz[2],
                )
                flush(stdout)
            end
        end
        ct_check_positivity_or_abort!(
            task.workspace.shared_ct_pos_meta,task.workspace.shared_ct_pos_values;
            rank=task.mesh.world_rank,block=-1,step=state[:tt],
            rk_stage=stage,
        )
        MPI.Abort(MPI.COMM_WORLD,86)
    end
    return nothing
end

function correct_structured_rk_fofc_fluxes!(task, b, bid::Integer, node)
    if node.metadata.phase === :rk
        stage = structured_task_stage(node)
        if _ct_fofc_stage_is_clean(_ct_fofc_stage_cache_for(task), task.step, stage)
            task.diagnostics._ct_point6_pressure_audit_node!(
                task.step, node, :unchanged_stage_input;
                bid=bid,
            )
            return nothing
        end
    end
    correct_structured_ct_fofc_face_fluxes!(
        b,task.workspace.shared_Fx,task.workspace.shared_Fy,task.workspace.shared_Fz,
        task.workspace.shared_rho_sum_x,task.workspace.shared_rho_sum_y,task.workspace.shared_rho_sum_z,
        task.workspace.shared_ct_pos_meta;
        record_faces=!structured_task_fofc_auxiliary(node),
        em_capture_x=task.workspace.shared_em_x, em_capture_y=task.workspace.shared_em_y,
        em_capture_z=task.workspace.shared_em_z,
        producer_flux_capture_x=task.workspace.shared_producer_flux_x, producer_flux_capture_y=task.workspace.shared_producer_flux_y,
        producer_flux_capture_z=task.workspace.shared_producer_flux_z,
        ch_glm=(hasproperty(task, :control) && hasproperty(task.control, :ch_glm_current) &&
            task.control.ch_glm_current !== nothing ? FT(task.control.ch_glm_current) : zero(FT)),
    )
    task.diagnostics._ct_point6_pressure_audit_node!(
        task.step, node, :unchanged_stage_input;
        bid=bid,
    )
    return nothing
end

function scale_structured_rk_fofc_transport!(task, bid::Integer, node)
    if node.metadata.phase === :rk
        stage = structured_task_stage(node)
        if _ct_fofc_stage_is_clean(_ct_fofc_stage_cache_for(task), task.step, stage)
            task.diagnostics._ct_point6_pressure_audit_node!(
                task.step, node, :unchanged_stage_input;
                bid=bid,
            )
            return nothing
        end
    end
    scale_structured_ct_fofc_transport!(
        task.mesh.blocks[bid],task.workspace.shared_Fx,task.workspace.shared_Fy,task.workspace.shared_Fz,
        task.workspace.shared_Fvx,task.workspace.shared_Fvy,task.workspace.shared_Fvz,
        task.workspace.shared_em_x,task.workspace.shared_em_y,task.workspace.shared_em_z,
        task.workspace.shared_producer_flux_x,task.workspace.shared_producer_flux_y,task.workspace.shared_producer_flux_z,
    )
    task.diagnostics._ct_point6_pressure_audit_node!(
        task.step, node, :unchanged_stage_input;
        bid=bid,
    )
    return nothing
end

function detect_structured_rk_fofc_candidate!(task, b, stage::Integer)
    state = task.step
    mark_structured_ct_fofc_candidate!(
        b,task.workspace.shared_Fx,task.workspace.shared_Fy,task.workspace.shared_Fz,
        task.workspace.shared_Fvx,task.workspace.shared_Fvy,task.workspace.shared_Fvz,
        state[:current_dt],structured_rk_weight(FT,stage),
        task.workspace.shared_ct_pos_meta,task.workspace.shared_ct_pos_values,
        task.workspace.shared_em_x,task.workspace.shared_em_y,task.workspace.shared_em_z,
        task.workspace.shared_producer_flux_x,task.workspace.shared_producer_flux_y,task.workspace.shared_producer_flux_z,
    )
    return nothing
end

function commit_structured_rk_fofc_flags!(task, bid::Integer)
    commit_structured_ct_fofc_candidate!(
        task.mesh.blocks[bid],task.workspace.shared_ct_pos_meta,
    )
    return nothing
end

function synchronize_structured_rk_fofc_flags!(task)
    task.operations.sync_ct_fofc_flags!()
    return nothing
end
