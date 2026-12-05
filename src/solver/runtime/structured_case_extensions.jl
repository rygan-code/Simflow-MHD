# Numerical owners install fixed invocation positions. Case configuration
# never receives this run-state or the mutable assembly dictionaries.
const _CASE_OBSERVATION_BLOCK_FIELDS = (
    :id,:rx,:ry,:rz,:Nx,:Ny,:Nz,:U,:Un,:Q,:x,:y,:z,:Vol,
    :Areai,:Areaj,:Areak,:nxi,:nyi,:nzi,:nxj,:nyj,:nzj,:nxk,:nyk,:nzk,
    :Bx_face,:By_face,:Bz_face,:Bx_face_n,:By_face_n,:Bz_face_n,
    :Ex_edge,:Ey_edge,:Ez_edge,:E_pert,:rho_e_aux,:fofc_flag,
)

function validate_structured_case_extensions!(prepared::Simflow.PreparedCaseExtensions)
    prepared.boundary === nothing || prepared.boundary isa StructuredBoundaryProvider ||
        throw(ArgumentError("registered case boundary must be a StructuredBoundaryProvider"))
    # Read the actual specialization choices, not the current step budget.
    # An implicit run may begin with RK, then switch after implicit_start_step.
    rk_entry = findfirst(entry -> entry.slot in (:rk_source_after, :rk_flux_applied), prepared.entries)
    if rk_entry !== nothing
        isdefined(@__MODULE__, :implicit) && implicit isa Bool || throw(ArgumentError(
            "registered RK case extensions require the runtime implicit selection"))
        entry = prepared.entries[rk_entry]
        implicit && throw(ArgumentError(
            "case extension $(entry.name) in slot $(entry.slot) requires explicit RK; " *
            "implicit=true, including delayed activation, does not consume this slot"))
    end
    boundary = prepared.boundary
    ct_entry = findfirst(entry -> entry.slot === :ghost_complete, prepared.entries)
    ct_hook = boundary === nothing ? nothing :
        boundary.ct_physical_before !== nothing ? :ct_physical_before :
        boundary.face_b_after !== nothing ? :face_b_after :
        boundary.bootstrap_q_exchange ? :bootstrap_q_exchange : nothing
    if ct_entry !== nothing || ct_hook !== nothing
        isdefined(@__MODULE__, :equation_type) && isdefined(@__MODULE__, :ct_mode) &&
            ct_mode isa Bool || throw(ArgumentError(
                "registered CT case extensions require runtime equation_type and ct_mode selections"))
        if !(equation_type === :MHD && ct_mode)
            responsibility = ct_entry === nothing ?
                "boundary provider $(boundary.name) hook $ct_hook" :
                "case extension $(prepared.entries[ct_entry].name) in slot :ghost_complete"
            throw(ArgumentError(
                "$responsibility requires active CT (equation_type=:MHD and ct_mode=true)"))
        end
    end
    return prepared
end

function _case_block_borrows(blocks)
    # A distinct topology container; no Block, callback, graph or stage Ref is
    # exposed. Array leaves remain shallow, read-only for observer slots.
    return Dict(bid => NamedTuple{_CASE_OBSERVATION_BLOCK_FIELDS}(Tuple(
        hasproperty(b,name) ? getproperty(b,name) : nothing
        for name in _CASE_OBSERVATION_BLOCK_FIELDS)) for (bid,b) in blocks)
end

function structured_case_observation_context(run,state,scope::Symbol; node=nothing,operation=:setup)
    ghost = scope === :ghost
    step = state === nothing ? run.tt : ghost ? state.step : state[:tt]
    stage = node === nothing || node.metadata.stage === nothing ?
        (ghost ? state.rk_stage : 0) : node.metadata.stage
    time = state === nothing ? run.activeTime : ghost ? state.tt_val :
        scope === :post ? state[:committed_time] : state[:active_time]
    dt = state === nothing ? run.current_dt : ghost ? state.current_dt : state[:current_dt]
    return (; blocks=_case_block_borrows(run.blocks),world_rank=run.world_rank,
        Block_Nprocs=Tuple(run.Block_Nprocs),face_bc=copy(run.face_bc),bc_params=copy(run.bc_params),
        step=Int(step),stage=Int(stage),time,dt,scope,operation,
        time_epoch=scope === :rk ? :step_start : ghost ? :transaction : scope === :post ? :committed : :initialized,
        block=node === nothing ? nothing : node.metadata.block,
        iteration=node === nothing ? nothing : node.metadata.iteration,
        phase=node === nothing ? :setup : node.metadata.phase,
        display_label=node === nothing ? "setup" : String(node.id),
        fofc_active=scope !== :rk || node === nothing || structured_task_fofc_active(node,state),
        shared_Fx=run.shared_Fx,shared_Fy=run.shared_Fy,shared_Fz=run.shared_Fz,
        shared_em_x=run.shared_em_x,shared_em_y=run.shared_em_y,shared_em_z=run.shared_em_z,
        carrier_face_diag=run.ct_carrier_face_diag)
end

function structured_case_source_context(task,node)
    bid,stage = structured_task_block(node),structured_task_stage(node)
    b = task.mesh.blocks[bid]
    state = task.step
    return SourceContext(task.workspace.structured_rk_source_buffers[bid],b.U;
        primitive=b.Q,geometry=(;id=b.id,Nx=b.Nx,Ny=b.Ny,Nz=b.Nz,x=b.x,y=b.y,z=b.z,Vol=b.Vol),
        interval=state[:current_dt], # legacy case increment uses physical scalar, including LTS
        time=LTS ? state[:active_time] : structured_rk_source_time(structured_rk_step_parameters(state),stage),
        stage,weight=structured_rk_weight(FT,stage),block=bid,phase=:rk,form=:increment,
        energy=get(task.workspace.structured_source_energy_increments,bid,nothing),
        internal=get(task.workspace.structured_source_internal_increments,bid,nothing))
end

Base.include(@__MODULE__, joinpath(@__DIR__, "structured_case_observers.jl"))

function _invoke_structured_case_extension!(entry,run,context; common=false,post_update=false)
    work = () -> begin
        Simflow._runtime_invoke(entry.callback,context)
        nothing
    end
    # Domain selection and failure capture need the same numeric owner as
    # the callback. Restore the prior task context only after dispatch ends.
    Simflow._with_case_observer_state!(@__MODULE__,run) do
        if entry.contract === :collective
            Simflow._case_observer_collective!(work,@__MODULE__,entry.name)
        elseif common
            _structured_case_local!(work,run,entry.name)
        else
            # Block-subset local hooks must not introduce a WORLD agreement.
            work()
        end
    end
    # Completion follows successful local agreement or declared communication;
    # never put the halo transaction inside a pure-local failure vote.
    post_update && run.sync_blocks!(context.time;step=context.step,rk_stage=0)
    return nothing
end

function _structured_case_entries(run,slot)
    return filter(entry -> entry.slot === slot,run.case_extensions.entries)
end

function _wrap_structured_case_slot!(run,callbacks,key,slot,scope;before=false,post_update=false)
    entries = _structured_case_entries(run,slot)
    isempty(entries) && return nothing
    native = callbacks[key]
    callbacks[key] = (context,runtime,node) -> begin
        task = structured_task_execution(context)
        function invoke_entries()
            if slot in (:ghost_complete,:rk_flux_applied,:post_observe,:operation_observe)
                for entry in entries
                    # Each invocation has its own finally-expiring lease. The
                    # original dispatch owns agreement, first cause and TLS.
                    with_structured_case_observer(run,task.step,scope;node,operation=key,
                            position=before ? :before_native : :after_native) do borrow
                        _invoke_structured_case_extension!(entry,run,borrow;common=scope !== :rk)
                    end
                end
                return nothing
            end
            if slot === :rk_source_after
                bid = structured_task_block(node)
                haskey(task.mesh.blocks,bid) || return nothing
                borrow = structured_case_source_context(task,node)
            else
                make_borrow = () -> structured_case_observation_context(run,task.step,scope;node,operation=key)
                borrow = scope === :rk ? make_borrow() :
                    _structured_case_local!(make_borrow,run,:case_extension_context)
            end
            for entry in entries
                _invoke_structured_case_extension!(entry,run,borrow;
                    common=scope !== :rk,post_update)
            end
            nothing
        end
        before && invoke_entries()
        result = native(context,runtime,node)
        !before && result == StructuredTaskDone && invoke_entries()
        return result
    end
    return nothing
end

function _freeze_structured_case_callbacks!(run)
    for name in (:structured_task_callbacks,:structured_rk_task_callbacks,:structured_post_task_callbacks)
        setproperty!(run,name,Simflow.FrozenCaseCallbacks(getproperty(run,name)))
    end
    return nothing
end

function prepare_structured_case_extensions!(run)
    _structured_case_local!(run,:case_extension_entry) do
        env = isdefined(@__MODULE__,:ENV) ? getfield(@__MODULE__,:ENV) : Base.ENV
        legacy_ok = get(env,"SIMFLOWPP_LEGACY_CASE_SOLVER_HOOK","0") == "1"
        !legacy_ok && isdefined(@__MODULE__,:configure_case_solver!) && throw(ArgumentError(
            "configure_case_solver!(run_state) is closed; use configure_case_extensions!(builder)"))
        nothing
    end
    prepared = if run.case_extensions !== nothing
        _structured_case_local!(run,:case_extension_preflight) do
            validate_structured_case_extensions!(run.case_extensions)
        end
    elseif isdefined(@__MODULE__,:CASE_EXTENSIONS)
        _structured_case_local!(run,:case_extension_preflight) do
            validate_structured_case_extensions!(CASE_EXTENSIONS)
        end
    else
        # Legacy include-based entry scripts share the same registration and
        # freeze contract; configuration is still a common pure-local slot.
        builder = Simflow.CaseExtensionBuilder()
        domain = _structured_case_domain!(run)
        contract = Simflow._case_hook_contract!(@__MODULE__,:configure_case_extensions!,domain)
        selection = _structured_case_local!(run,:case_extension_freeze) do
            declarations = isdefined(@__MODULE__,:CASE_HOOK_CONTRACTS) ? CASE_HOOK_CONTRACTS : Dict{Symbol,Symbol}()
            (contract === :collective || get(declarations,:configure_case_extensions!,:purelocal) !== :purelocal) &&
                throw(ArgumentError("configure_case_extensions! must be :purelocal"))
            contract === :absent || Simflow._runtime_call(@__MODULE__,:configure_case_extensions!,builder)
            validate_structured_case_extensions!(Simflow.freeze_case_extensions!(builder))
        end
        manifest = Simflow.case_extension_manifest(selection)
        expected = try
            domain.adapter.broadcast(manifest,0,domain.communicator)
        catch error
            _mark_mpi_unusable!(domain,error,catch_backtrace();context=(operation=:case_extension_manifest,))
            _structured_record_case_failure!(run,domain)
            rethrow()
        end
        _structured_case_local!(run,:case_extension_manifest) do
            manifest == expected || throw(ArgumentError("case extension registration differs across case ranks"))
            nothing
        end
        selection
    end
    run.case_extensions === nothing && (run.case_extensions = prepared)
    return prepared
end

function initialize_structured_case_extensions!(run)
    prepared = prepare_structured_case_extensions!(run)
    _structured_case_local!(run,:case_extension_install) do
        prepared.boundary === nothing || install_structured_boundary_provider!(run,prepared.boundary)
        if any(entry -> entry.slot === :rk_source_after,prepared.entries)
            for bid in keys(run.blocks); run.structured_rk_source_active[bid]=true; end
        end
        _wrap_structured_case_slot!(run,run.structured_rk_task_callbacks,:rk_source,:rk_source_after,:rk)
        _wrap_structured_case_slot!(run,run.structured_rk_task_callbacks,:rk_divergence,:rk_flux_applied,:rk;before=true)
        _wrap_structured_case_slot!(run,run.structured_task_callbacks,:ct_positivity,:ghost_complete,:ghost)
        _wrap_structured_case_slot!(run,run.structured_post_task_callbacks,:post_filter_x,:post_update_before,:post;before=true,post_update=true)
        _wrap_structured_case_slot!(run,run.structured_post_task_callbacks,:post_in_situ,:post_observe,:post)
        for (scope,callbacks) in ((:ghost,run.structured_task_callbacks),(:rk,run.structured_rk_task_callbacks))
            for key in keys(callbacks)
                _wrap_structured_case_slot!(run,callbacks,key,:operation_observe,scope)
            end
        end
        nothing
    end
    for entry in _structured_case_entries(run,:setup)
        borrow = _structured_case_local!(run,:case_extension_setup_context) do
            structured_case_observation_context(run,nothing,:setup)
        end
        _invoke_structured_case_extension!(entry,run,borrow;common=true)
    end
    env = isdefined(@__MODULE__,:ENV) ? getfield(@__MODULE__,:ENV) : Base.ENV
    if get(env,"SIMFLOWPP_LEGACY_CASE_SOLVER_HOOK","0") == "1" && isdefined(@__MODULE__,:configure_case_solver!)
        Simflow._runtime_call(@__MODULE__,:configure_case_solver!,run)
    end
    _structured_case_local!(run,:structured_callback_freeze) do
        _freeze_structured_case_callbacks!(run)
    end
    return nothing
end
