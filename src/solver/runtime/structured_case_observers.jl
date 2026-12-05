# Case observers borrow physical fields, never the run/controller or callback
# registry. Setup and post-update writers keep their separate legacy contexts.
struct StructuredCaseObserverContext{E}
    event::E
end
function Base.getproperty(context::StructuredCaseObserverContext, name::Symbol)
    event = getfield(context, :event)
    name === :event && return event
    name === :display_label && return String(event.metadata.display_label)
    hasproperty(event.metadata,name) && return getproperty(event.metadata,name)
    hasproperty(event.fields,name) && return getproperty(event.fields,name)
    throw(ArgumentError("observer context has no field $name"))
end
Base.propertynames(context::StructuredCaseObserverContext, private::Bool=false) =
    (:event, keys(getfield(context,:event).metadata)..., keys(getfield(context,:event).fields)...)

const _CASE_NATIVE_OBSERVER_BLOCK_FIELDS = (
    _CASE_OBSERVATION_BLOCK_FIELDS..., :ox,:oy,:oz,:ϕ,:LTS_dt,:U_nm1,
    :B0_cell,:B0x_face,:B0y_face,:B0z_face,:E_pert_n,
    :rho_e_aux_n,:rho_e_aux_stage,:sponge_U_target,
)
function _case_observer_blocks(blocks)
    return Dict(bid => NamedTuple{_CASE_NATIVE_OBSERVER_BLOCK_FIELDS}(Tuple(
        hasproperty(block,name) ? getproperty(block,name) : nothing
        for name in _CASE_NATIVE_OBSERVER_BLOCK_FIELDS)) for (bid,block) in blocks)
end

# Keep the original CT capture read API with immutable records. The event
# recursively wraps every array leaf; the numerical capture object is never
# lent to an observer and neither final nor diagnostic snapshots are copied.
_case_observer_em_parts(parts) =
    (; total=parts.total, central=parts.central, dissipative=parts.dissipative)
function _case_observer_em_capture(capture)
    capture === nothing && return nothing
    isdefined(@__MODULE__,:CTDisabledCapture) &&
        capture isa getfield(@__MODULE__,:CTDisabledCapture) && return nothing
    # Legacy consumers also accept CTFluxParts directly, without a final
    # wrapper. Keep that read shape instead of changing the numerical type.
    hasproperty(capture,:total) && hasproperty(capture,:central) &&
        hasproperty(capture,:dissipative) && return _case_observer_em_parts(capture)
    final = _case_observer_em_parts(ct_capture_final(capture))
    if hasproperty(capture,:before) && hasproperty(capture,:after)
        return (; final, before=_case_observer_em_parts(ct_capture_before(capture)),
            after=_case_observer_em_parts(ct_capture_after(capture)))
    end
    return (; final)
end
for names in ((:final,),(:final,:before,:after))
    @eval begin
        ct_capture_final(capture::NamedTuple{$names}) = capture.final
        ct_capture_total(capture::NamedTuple{$names}) = capture.final.total
        ct_capture_central(capture::NamedTuple{$names}) = capture.final.central
        ct_capture_dissipative(capture::NamedTuple{$names}) = capture.final.dissipative
    end
end
ct_capture_before(capture::NamedTuple{(:final,:before,:after)}) = capture.before
ct_capture_after(capture::NamedTuple{(:final,:before,:after)}) = capture.after
ct_capture_total(parts::NamedTuple{(:total,:central,:dissipative)}) = parts.total
ct_capture_central(parts::NamedTuple{(:total,:central,:dissipative)}) = parts.central
ct_capture_dissipative(parts::NamedTuple{(:total,:central,:dissipative)}) = parts.dissipative
ct_capture_arrays(parts::NamedTuple{(:total,:central,:dissipative)}) =
    (parts.total,parts.central,parts.dissipative)
ct_capture_arrays(capture::NamedTuple{(:final,)}) = capture.final.central === nothing ?
    (capture.final.total,) : ct_capture_arrays(capture.final)
ct_capture_arrays(capture::NamedTuple{(:final,:before,:after)}) =
    (ct_capture_arrays(capture.final)...,ct_capture_arrays(capture.before)...,
     ct_capture_arrays(capture.after)...)

function _case_observer_epochs(scope,operation,position,flux_live)
    ct = isdefined(@__MODULE__,:ct_mode) && ct_mode
    compatible = false
    if position === :before_native
        return (; U=:pre_transport_not_asserted,Q=:pre_transport_not_asserted,
            cell_B=:not_asserted,face_B=ct ? :stage_input : :absent,candidate_U=:not_borrowed,
            geometry=:fixed,ghost=:not_asserted,consistency=:not_asserted,
            sample=:before_native,backup=:not_asserted,carrier=:not_asserted,
            flux=flux_live ? :same_block_operation_scratch : :not_borrowed,edge=:not_asserted)
    elseif scope === :rk && operation in (:rk_flux,:rk_face_average,:rk_fofc_correct,
            :rk_fofc_scale,:rk_divergence,:rk_face_b_update,:rk_face_barrier,:rk_stage_sync)
        return merge(Simflow.structured_rk_observer_epochs(operation;ct,compatible),
            (; sample=:operation_completed, candidate_U=:not_borrowed,
               backup=:not_asserted, carrier=:not_asserted,
               flux=flux_live ? :same_block_operation_scratch : :not_borrowed, edge=:not_asserted))
    end
    state_epoch = scope === :initial ? :initialized : scope === :post ?
        :post_candidate : :operation_completed_not_asserted
    return (; U=state_epoch,Q=state_epoch,cell_B=state_epoch,
        face_B=ct ? state_epoch : :absent,candidate_U=:absent,
        geometry=:fixed,ghost=:not_asserted,consistency=:not_asserted,
        sample=state_epoch,backup=:not_asserted,carrier=:not_asserted,
        flux=flux_live ? :same_block_operation_scratch : :not_borrowed,edge=:not_asserted)
end

function with_structured_case_observer(observer,run,state,scope::Symbol;
        node=nothing,operation=:setup,position=:after_native)
    # Descriptor assembly remains in the original common local-failure window.
    prepared = Ref{Any}(nothing)
    assemble = () -> begin
        ghost = scope === :ghost
        step = state === nothing ? run.tt : ghost ? state.step : state[:tt]
        stage = node === nothing || node.metadata.stage === nothing ?
            (ghost ? state.rk_stage : 0) : node.metadata.stage
        step_time = state === nothing ? run.activeTime : ghost ? state.tt_val : state[:active_time]
        time = scope === :post ? state[:committed_time] : step_time
        dt = state === nothing ? run.current_dt : ghost ? state.current_dt : state[:current_dt]
        pseudo = scope === :rk && isdefined(@__MODULE__,:LTS) && LTS
        rhs_time = scope !== :rk || pseudo ? step_time :
            stage == 2 ? step_time + dt : stage == 3 ? step_time + dt/2 : step_time
        output_time = scope === :post ? time : scope !== :rk || pseudo ? step_time :
            stage == 2 ? step_time + dt/2 : step_time + dt
        metadata = (; step=Int(step),stage=Int(stage),time,dt,step_time,rhs_time,output_time,
            scope,operation,position,world_rank=run.world_rank,
            time_epoch=scope === :post ? :committed_target : scope === :rk ? :step_start :
                ghost ? :transaction : :initialized,
            time_kind=pseudo ? :pseudo_rk : scope === :rk ? :physical_rk : :sample_window,
            outer_step_accepted=false,
            block=node === nothing ? nothing : node.metadata.block,
            iteration=node === nothing ? nothing : node.metadata.iteration,
            phase=node === nothing ? scope : node.metadata.phase,
            display_label=node === nothing ? :initial : node.id,
            fofc_active=scope !== :rk || node === nothing || structured_task_fofc_active(node,state))
        # F is borrowed only at the existing same-block samplers. Recovery may
        # already be computing next-stage interior F; no post/recovery F loan.
        flux_live = scope === :rk && operation in (:rk_flux,:rk_fofc_detect,:rk_divergence)
        fields = (; blocks=_case_observer_blocks(run.blocks),Block_Nprocs=Tuple(run.Block_Nprocs),
            face_bc=run.face_bc,bc_params=run.bc_params,
            shared_Fx=flux_live ? run.shared_Fx : nothing,
            shared_Fy=flux_live ? run.shared_Fy : nothing,
            shared_Fz=flux_live ? run.shared_Fz : nothing,
            shared_em_x=flux_live ? _case_observer_em_capture(run.shared_em_x) : nothing,
            shared_em_y=flux_live ? _case_observer_em_capture(run.shared_em_y) : nothing,
            shared_em_z=flux_live ? _case_observer_em_capture(run.shared_em_z) : nothing,
            carrier_face_diag=operation === :rk_divergence ? run.ct_carrier_face_diag : nothing)
        prepared[] = Simflow._prepare_structured_observer_event(;
            metadata,epochs=merge(_case_observer_epochs(scope,operation,position,flux_live),
                (; domain=metadata.block === nothing ? :local_blocks : :metadata_block,
                   other_blocks=metadata.block === nothing ? :not_applicable : :not_asserted)),fields)
        return prepared[]
    end
    try
        event, active = scope === :rk ? assemble() :
            _structured_case_local!(assemble,run,:case_extension_context)
        return observer(StructuredCaseObserverContext(event))
    finally
        # Agreement may throw after this rank has already assembled its loan.
        prepared[] === nothing || (prepared[][2][] = false)
    end
end

# Internal synchronous legacy reader adapter. Native arrays are unwrapped only
# while the event is live, preserving device dispatch. This is trusted code,
# not a Julia reflection sandbox or a new asynchronous PLT/CHK writer.
function _structured_in_situ_initial!(run)
    return _structured_case_hook_operation!(run,:in_situ_initial_process;absent=nothing) do
        split = isdefined(@__MODULE__,:in_situ_initial_prepare) &&
            isdefined(@__MODULE__,:in_situ_initial_observe)
        split && Simflow._runtime_call(@__MODULE__,:in_situ_initial_prepare,
            run.activeTime,run.blocks,run.world_rank,run.Block_Nprocs,run.block_comms)
        with_structured_case_observer(run,nothing,:initial;operation=:in_situ_initial_process) do context
            fields = Simflow._observer_native_fields(context.event)
            Simflow._runtime_call(@__MODULE__,split ? :in_situ_initial_observe : :in_situ_initial_process,
                context.time,fields.blocks,context.world_rank,
                run.Block_Nprocs,run.block_comms)
        end
    end
end

function _structured_in_situ_post!(run,state)
    return with_structured_case_observer(run,state,:post;operation=:in_situ_post_process) do context
        fields = Simflow._observer_native_fields(context.event)
        Simflow._runtime_call(@__MODULE__,:in_situ_post_process,
            context.step,state[:active_time],context.dt,fields.blocks,
            context.world_rank,run.Block_Nprocs,run.block_comms)
    end
end
