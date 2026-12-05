# RMHD has separate state/recovery semantics; borrow its own dependencies rather
# than assigning classical U/Q owners to relativistic arrays.
struct RMHDTaskExecution{S,G,W,F,M,C,O} <: AbstractStructuredTaskExecution
    state::S
    geometry::G
    workspace::W
    transport::F
    model::M
    control::C
    operations::O
end

"""
    advance_rmhd_structured_rk3!(state, model, geometry, produce_transport!; dt, synchronize!, ...)

Execute one CPU single-block step through the existing structured SSP-RK3/CT
task graph. The producer fills area-integrated final fluxes and line-integrated
edge EMFs together. The synchronous boundary hook receives (candidate, geometry,
stage, time, phase), with :faces before recovery and :primitive afterwards.
Stage zero supplies initial ghosts. Only successful recovered candidates are
published; any step failure restores all original cell, primitive and face arrays.
With `commit_at_end=true`, `state` stays at its accepted epoch while the two
workspace states hold the current RK stage and its candidate.
"""
struct RMHDStructuredStepCache{T,Tr,Sr,Ctx}
    transport::Tr
    source_rate::Sr
    context::Ctx
    has_source::Bool
    active_stage::Base.RefValue{Int}
    maximum_iterations::Base.RefValue{Int}
    recovery_failure::Base.RefValue{Union{Nothing,RMHDStageRecoveryFailure{T}}}
    source_exchange::Base.RefValue{SVector{5,T}}
    epoch_counter::Base.RefValue{Int}
end

function _rmhd_rk_observe(operation,task,stage,at_time)
    T = eltype(task.state.U)
    task.operations.observe! === nothing || task.operations.observe!(operation,
        task.state,task.geometry,task.transport,operation===:flux ? nothing : task.operations.source_rate,
        stage,at_time,task.control.dt,structured_rk_weight(T,stage))
    return nothing
end

function _rmhd_rk3_callbacks(::Type{T}, has_source::Bool) where {T}
    local_phase(f,task,operation,stage) = task.operations.local_agreement === nothing ? f() :
        task.operations.local_agreement(f,operation,stage)
    callbacks = Dict{Symbol,Function}()
    prepare = function(context,runtime,node)
        task = structured_task_execution(context)
        stage = structured_task_stage(node)
        task.control.active_stage[] = stage
        _rmhd_reset_stage_transport!(task.transport)
        return StructuredTaskDone
    end
    callbacks[:rk_prepare] = prepare
    callbacks[:rk_stage_prepare] = prepare
    callbacks[:rk_flux] = function(context,runtime,node)
        task = structured_task_execution(context)
        stage = structured_task_stage(node)
        at_time = structured_rk_source_time(task.control.time,task.control.dt,stage)
        task.operations.produce_transport!(task.transport,task.state,stage,at_time)
        if task.operations.observe! === nothing && task.operations.local_agreement !== nothing
            _rmhd_validate_stage_transport(task.transport,task.geometry)
        else
            local_phase(task,:rmhd_stage_flux_ready,stage) do
                _rmhd_validate_stage_transport(task.transport,task.geometry)
                _rmhd_rk_observe(:flux,task,stage,at_time)
            end
        end
        return StructuredTaskDone
    end
    if has_source
        callbacks[:rk_source] = function(context,runtime,node)
            task = structured_task_execution(context); stage = structured_task_stage(node)
            local_phase(task,:rmhd_stage_source,stage) do
                rate = task.operations.source_rate; fill!(rate,zero(T))
                at_time = structured_rk_source_time(task.control.time,task.control.dt,stage)
                task.operations.source!(rate,task.state,task.geometry,stage,at_time,task.control.dt)
                all(isfinite,rate) || throw(ArgumentError("RMHD source produced a nonfinite D/S/tau rate"))
                _rmhd_rk_observe(:source,task,stage,at_time)
            end
            return StructuredTaskDone
        end
    else
        callbacks[:rk_source] = StructuredTaskNoop("this RMHD stage adapter is source-free")
    end
    callbacks[:rk_divergence] = function(context,runtime,node)
        task = structured_task_execution(context)
        stage = structured_task_stage(node)
        run_div = () -> begin
            _rmhd_stage_hydro!(task.workspace.candidate,task.state,task.workspace.base,
                task.transport,task.geometry,task.control.dt,
                structured_rk_weight(T,stage),task.operations.threads)
            if task.operations.source_rate !== nothing
                a = structured_rk_weight(T,stage); integral = zero(SVector{5,T})
                for cell in CartesianIndices(task.geometry.dimensions)
                    padded = cell + CartesianIndex(NG,NG,NG)
                    rate = SVector{5,T}(ntuple(c->task.operations.source_rate[cell,c],5))
                    @inbounds for c in 1:5
                        task.workspace.candidate.U[padded,c] += a*task.control.dt*rate[c]
                    end
                    integral += rate/task.geometry.inverse_volume[padded]
                end
                task.control.source_exchange[] = a*(task.control.source_exchange[]+task.control.dt*integral)
            end
            return nothing
        end
        if task.operations.local_agreement === nothing || (task.operations.source_rate === nothing && task.operations.observe! === nothing)
            run_div()
        else
            local_phase(run_div,task,:rmhd_stage_divergence,stage)
        end
        return StructuredTaskDone
    end
    callbacks[:rk_face_b_update] = function(context,runtime,node)
        task = structured_task_execution(context)
        _rmhd_stage_faces!(task.workspace.candidate,task.state,task.workspace.base,
            task.transport,task.geometry,task.control.dt,
            structured_rk_weight(T,structured_task_stage(node)),task.operations.threads)
        return StructuredTaskDone
    end
    callbacks[:rk_face_barrier] = function(context,runtime,node)
        task = structured_task_execution(context)
        stage = structured_task_stage(node)
        task.operations.synchronize!(task.workspace.candidate,task.geometry,stage,
            structured_rk_output_time(task.control.time,task.control.dt,stage),:faces)
        return StructuredTaskDone
    end
    callbacks[:rk_stage_sync] = function(context,runtime,node)
        task = structured_task_execution(context)
        stage = structured_task_stage(node)
        iterations = local_phase(task,:rmhd_stage_recovery,stage) do
            try
                iters = _rmhd_recover_stage!(task.workspace.candidate,task.model,task.geometry,stage;
                    rtol=task.operations.rtol,max_iterations=task.operations.max_iterations,
                    recovery_cells=task.operations.recovery_cells)
                if task.operations.local_agreement !== nothing
                    _rmhd_validate_initial_state(task.workspace.candidate,task.model,task.geometry,task.operations.rtol)
                end
                iters
            catch failure
                failure isa RMHDStageRecoveryFailure{T} && (task.control.recovery_failure[] = failure)
                rethrow()
            end
        end
        task.control.maximum_iterations[] = max(task.control.maximum_iterations[],iterations)
        task.operations.synchronize!(task.workspace.candidate,task.geometry,stage,
            structured_rk_output_time(task.control.time,task.control.dt,stage),:primitive)
        if task.operations.local_agreement === nothing
            _rmhd_validate_initial_state(task.workspace.candidate,task.model,task.geometry,task.operations.rtol)
        end
        _rmhd_copy_stage!(task.state,task.workspace.candidate)
        _rmhd_rk_observe(:stage,task,stage,structured_rk_output_time(task.control.time,task.control.dt,stage))
        return StructuredTaskDone
    end
    # This single-block inviscid/source-free adapter supplies final integrated
    # flux AND EMF in rk_flux. Keep the classic catalog's ordering slots without
    # pretending they are separate RMHD reconstruction/synchronization kernels.
    for (operation, reason) in (
        :rk_shock => "RMHD producer owns reconstruction; no classical shock sensor",
        :rk_shock_halo => "single-block RMHD producer needs no classical sensor halo",
        :rk_face_average => "RMHD producer already supplies area-integrated final flux",
        :rk_diffusive_flux => "ideal inviscid RMHD adapter has no viscous/resistive flux",
        :rk_edge_emf => "same-stage line-integrated EMF is produced with flux in rk_flux",
        :rk_edge_sync => "single-block adapter synchronizes candidate faces in rk_face_barrier",
        :rk_junction_solve => "single-block adapter has no multiblock junction ownership",
        :rk_positivity => "rk_stage_sync recovers and validates before publishing candidate",
        :rk_trailing_split_source => "ideal source-free RMHD has no classical split sources",
    )
        callbacks[operation] = StructuredTaskNoop(reason)
    end
    return callbacks
end

function RMHDStructuredStepCache(geometry::RMHDStructuredStageGeometry{T};has_source::Bool=false) where {T}
    transport = RMHDStageTransport(geometry)
    source_rate = has_source ? zeros(T,geometry.dimensions...,5) : nothing
    callbacks = _rmhd_rk3_callbacks(T, has_source)
    graph = build_structured_explicit_rk3_task_graph((1,);ct_mode=true,callbacks)
    context = StructuredTaskContext(graph)
    return RMHDStructuredStepCache{T,typeof(transport),typeof(source_rate),typeof(context)}(
        transport,source_rate,context,has_source,
        Ref(0),Ref(0),Ref{Union{Nothing,RMHDStageRecoveryFailure{T}}}(nothing),Ref(zero(SVector{5,T})),Ref(0))
end

function advance_rmhd_structured_rk3!(state::RMHDStructuredStageState{T},
    model::RelativisticHydro.GammaLawRMHD{T},geometry::RMHDStructuredStageGeometry{T},produce_transport!;
    dt::T,synchronize!,time::T=zero(T),step::Integer=1,threads::NTuple{3,Int}=(8,4,4),
    workspace::RMHDStageWorkspace{T}=RMHDStageWorkspace(state),
    rtol::T=T(32)*eps(T),max_iterations::Int=160,
    source! = nothing,observe! = nothing,commit_at_end::Bool=false,
    local_agreement=nothing,recovery_cells=CartesianIndices(geometry.dimensions),
    rk_cache::Union{Nothing,RMHDStructuredStepCache{T}}=nothing) where {T}
    local_phase(f,operation,stage) = local_agreement===nothing ? f() : local_agreement(f,operation,stage)
    cache = if rk_cache !== nothing && rk_cache.has_source == (source! !== nothing) &&
            size(rk_cache.transport.edges[1]) == geometry.dimensions .+ 1
        rk_cache
    else
        RMHDStructuredStepCache(geometry;has_source=source! !== nothing)
    end
    local_phase(:rmhd_step_preflight,0) do
        isfinite(dt) && dt > zero(T) && isfinite(time) && isfinite(time+dt) && time+dt > time ||
            throw(ArgumentError("RMHD step requires finite advancing physical time"))
        all(>(0),threads) || throw(ArgumentError("CPU kernel launch dimensions must be positive"))
        isfinite(rtol) && zero(T) < rtol < one(T) && max_iterations > 0 ||
            throw(ArgumentError("invalid RMHD recovery tolerance or iteration limit"))
        _rmhd_validate_stage_inputs(state,workspace,geometry)
        _rmhd_validate_initial_state(state,model,geometry,rtol)
        _rmhd_copy_stage!(workspace.base,state)
    end
    accepted = state
    if commit_at_end
        # The accepted arrays themselves are the read-only RK base. Reuse the
        # existing snapshot as the current stage without allocating a fourth state.
        state,workspace = workspace.base,RMHDStageWorkspace(accepted,workspace.candidate)
    end
    transport,source_rate = cache.transport,cache.source_rate
    cache.active_stage[] = 0
    cache.maximum_iterations[] = 0
    cache.recovery_failure[] = nothing
    cache.source_exchange[] = zero(SVector{5,T})
    context = cache.context
    attempt = (cache.epoch_counter[] += 1)
    begin_structured_task_epoch!(context.runtime,StructuredTaskEpoch(step,0,attempt))
    for resource in (:RK_Q_HALO_0,:RK_U_ACTIVE_0,:RK_FACE_B_0)
        mark_structured_resource_ready!(context.runtime,resource)
    end
    runtime = context.runtime
    execution = RMHDTaskExecution(state,geometry,workspace,transport,model,
        (;dt,time,active_stage=cache.active_stage,maximum_iterations=cache.maximum_iterations,
            recovery_failure=cache.recovery_failure,source_exchange=cache.source_exchange),
        (;produce_transport!,synchronize!,threads,rtol,max_iterations,source!,observe!,source_rate,
            local_agreement,recovery_cells))
    try
        _rmhd_copy_stage!(workspace.candidate,state)
        synchronize!(workspace.candidate,geometry,0,time,:faces)
        synchronize!(workspace.candidate,geometry,0,time,:primitive)
        local_phase(:rmhd_initial_sync,0) do
            _rmhd_validate_initial_sync(workspace.candidate,workspace.base,geometry)
            _rmhd_validate_initial_state(workspace.candidate,model,geometry,rtol)
            _rmhd_copy_stage!(state,workspace.candidate)
        end
        with_structured_task_execution!(context,execution) do
            run_structured_task_graph!(runtime)
        end
    catch failure
        commit_at_end || _rmhd_copy_stage!(state,workspace.base)
        cache.recovery_failure[] === nothing || throw(cache.recovery_failure[])
        rethrow()
    end
    data=(;time=time+dt,stages=cache.active_stage[],maximum_iterations=cache.maximum_iterations[],
        completed_tasks=runtime.completed_count)
    result = source! === nothing ? data : merge(data,(source_exchange=cache.source_exchange[],))
    commit_at_end && _rmhd_copy_stage!(accepted,state)
    return result
end

"""Advance a periodic 3D RMHD step and publish only its fully recovered result."""
function advance_rmhd_volume_step!(state::RMHDStructuredStageState{T},
    model::RelativisticHydro.GammaLawRMHD{T},geometry::RMHDStructuredStageGeometry{T},
    spacing::NTuple{3,T};dt::T,cfl::T,time::T=zero(T),step::Integer=1,
    workspace::RMHDStageWorkspace{T}=RMHDStageWorkspace(state),source! = nothing,
    observe! = nothing,rk_cache::Union{Nothing,RMHDStructuredStepCache{T}}=nothing,
    boundary=nothing,riemann::Symbol=:hll,velocity_reconstruction::Symbol=:velocity,stats=nothing,
    spatial_order::Int=2) where {T}
    all(>=(2),geometry.dimensions) || throw(ArgumentError("volume RMHD requires three nondegenerate axes"))
    zero(T) < cfl <= T(.5) || throw(ArgumentError("invalid volume RMHD CFL limit"))
    function produce!(transport,stage_state,stage,at_time)
        rate = rmhd_volume_transport!(transport,stage_state,model,geometry,spacing;
            boundary,stats,riemann,velocity_reconstruction,spatial_order)
        dt*rate <= cfl*(one(T)+T(64)*eps(T)) ||
            throw(RMHDPartitionCFLRejected(stage,rate,dt,cfl))
        return nothing
    end
    sync! = boundary === nothing ? rmhd_cartesian_periodic_stage_ghosts! :
        (cand,geom,stage,t,phase) -> rmhd_stage_boundary_ghosts!(cand,geom,stage,t,phase,boundary,model)
    recovery_cells = boundary === nothing ? CartesianIndices(geometry.dimensions) :
        _rmhd_boundary_recovery_cells(geometry,boundary)
    return advance_rmhd_structured_rk3!(state,model,geometry,produce!;dt,time,step,
        workspace,source!,observe!,synchronize! = sync!,commit_at_end=true,rk_cache,recovery_cells)
end

"""Advance one CPU Cartesian planar step and return its accepted time.

`source!` optionally fills an owned-cell rate buffer in normalized D/S/tau
units at the SSP-RK3 evaluation time. It borrows the stage input read-only.
Physical face seams are checked before each strict primitive recovery. Failure
before the step returns restores the original cell, face and primitive state.
"""
function advance_rmhd_planar_step!(state::RMHDStructuredStageState{T},
    model::RelativisticHydro.GammaLawRMHD{T},geometry::RMHDStructuredStageGeometry{T},
    spacing::NTuple{3,T};dt::T,time::T=zero(T),step::Integer=1,cfl::Union{Nothing,T}=nothing,
    workspace::RMHDStageWorkspace{T}=RMHDStageWorkspace(state),source! = nothing,
    observe! = nothing,rk_cache::Union{Nothing,RMHDStructuredStepCache{T}}=nothing,
    boundary=nothing,riemann::Symbol=:hll,velocity_reconstruction::Symbol=:velocity,stats=nothing,
    spatial_order::Int=2) where {T}
    nx, ny, nz = geometry.dimensions
    nx >= 2 && ny >= 2 && nz == 1 ||
        throw(ArgumentError("planar RMHD requires nondegenerate (Nx, Ny, 1) geometry"))
    cfl === nothing || zero(T) < cfl <= T(.5) || throw(ArgumentError("invalid planar RMHD CFL limit"))
    function produce!(transport,stage_state,stage,at_time)
        rate = rmhd_planar_transport!(transport,stage_state,model,geometry,spacing;
            boundary,stats,riemann,velocity_reconstruction,spatial_order)
        cfl === nothing || dt*rate <= cfl*(one(T)+T(64)*eps(T)) ||
            throw(RMHDPartitionCFLRejected(stage,rate,dt,cfl))
        return nothing
    end
    sync! = boundary === nothing ? rmhd_planar_periodic_stage_ghosts! :
        (cand,geom,stage,t,phase) -> rmhd_stage_boundary_ghosts!(cand,geom,stage,t,phase,boundary,model)
    recovery_cells = boundary === nothing ? CartesianIndices(geometry.dimensions) :
        _rmhd_boundary_recovery_cells(geometry,boundary)
    return advance_rmhd_structured_rk3!(state,model,geometry,produce!;
        dt,time,step,workspace,source!,observe!,synchronize! = sync!,rk_cache,recovery_cells)
end
