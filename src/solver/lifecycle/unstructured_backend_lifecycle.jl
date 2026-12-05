if !isdefined(@__MODULE__, :Simflow)
    import Simflow
end

Base.include(@__MODULE__,joinpath(@__DIR__, "..", "resources", "unstructured_execution_domain.jl"))

const UNSTRUCTURED_CASE_BC_MAP=Dict(
    :zero_gradient=>Int(BC_ZERO_GRADIENT),
    :periodic=>Int(BC_PERIODIC),
    :slip_wall=>Int(BC_SLIP_WALL),
    :no_slip_wall=>Int(BC_ISOTHERMAL_WALL),
    :symmetry=>Int(BC_SYMMETRY),
    :supersonic_outflow=>Int(BC_SUPERSONIC_OUTFLOW),
)

for snapshot_binding in (:PreparedCaseSnapshot,:prepare_case_snapshot,:case_snapshot_recorded_environment,
                         :AbstractConfiguredUnstructuredCaseState)
    if !isdefined(@__MODULE__,snapshot_binding)
        @eval import .Simflow: $snapshot_binding
    end
end

struct UnstructuredCaseState{C,B,M,Q} <: AbstractConfiguredUnstructuredCaseState
    config::C
    output_directory::String
    block::B
    riemann_id::Int32
    comm::M
    owns_mpi::Bool
    partition_quality::Q
    snapshot::Any
    lifecycle::CaseLifecycle
    adopted::Any
    run_state::Any
    checkpoint::Any
    function UnstructuredCaseState{C,B,M,Q}(
        config, directory, block, riemann, comm, owns_mpi, quality,
        snapshot=nothing, lifecycle=CaseLifecycle(), adopted=nothing,
        run_state=nothing, checkpoint=nothing,
    ) where {C,B,M,Q}
        return new{C,B,M,Q}(
            config, String(directory), block, Int32(riemann), comm, Bool(owns_mpi),
            quality, snapshot, lifecycle, adopted, run_state, checkpoint)
    end
end

function UnstructuredCaseState(
    config, directory, block, riemann, comm, owns_mpi, quality,
    snapshot=nothing, lifecycle=CaseLifecycle(), adopted=nothing,
    run_state=nothing, checkpoint=nothing,
)
    return UnstructuredCaseState{typeof(config),typeof(block),typeof(comm),typeof(quality)}(
        config, directory, block, riemann, comm, owns_mpi,
        quality, snapshot, lifecycle, adopted, run_state, checkpoint)
end

function _unstructured_boundary_ids(boundaries)
    return map(boundaries) do name
        get(UNSTRUCTURED_CASE_BC_MAP,name) do
            error("unsupported boundary name $name")
        end
    end
end

function _load_unstructured_case_mesh(config,project_root)
    mesh=config.mesh
    if mesh.kind==:openfoam
        mesh.path===nothing && error("OpenFOAM mesh requires mesh.path")
        return read_openfoam_mesh(abspath(joinpath(project_root,mesh.path)))
    end
    mesh.kind==:cartesian || error("unsupported unstructured mesh kind $(mesh.kind)")
    boundary_ids=_unstructured_boundary_ids(mesh.boundaries)
    return gen_cartesian_unstruct(
        mesh.cells...,
        FT(mesh.lower[1]),FT(mesh.upper[1]),
        FT(mesh.lower[2]),FT(mesh.upper[2]),
        FT(mesh.lower[3]),FT(mesh.upper[3]),boundary_ids...)
end

function _unstructured_riemann_id(config)
    return Simflow.algorithm_plan(config).selections.riemann_id
end

function _unstructured_parallel_context(config)
    MPI.Finalized() && throw(ArgumentError("MPI was already finalized"))
    owns_mpi=!MPI.Initialized()
    owns_mpi && MPI.Init()
    if !config.parallel.enabled
        MPI.Comm_size(MPI.COMM_WORLD)==1 || throw(ArgumentError(
            "parallel.enabled must be true for a multi-rank run"))
        return nothing,owns_mpi
    end
    return MPI.COMM_WORLD,owns_mpi
end

function prepare_backend_case(::UnstructuredBackend,config,project_root)
    # Native runners pass their already captured snapshot. Low-level callers
    # capture this case module's environment, never later process ENV changes.
    snapshot=config isa PreparedCaseSnapshot ? config :
        prepare_case_snapshot(config;project_root,environment=ENV)
    config=snapshot.config
    project_root=snapshot.project_root
    lifecycle=CaseLifecycle()
    comm,owns_mpi=_unstructured_parallel_context(config)
    _register_case_resource!(lifecycle.resources,:process_mpi,comm;phase=:created,ownership=:borrowed)
    try
        # Reserve before mesh acquisition and its common failure decision. A
        # healthy rank may return a block while a peer fails in the same segment.
        acquired_blocks=Any[]
        sizehint!(acquired_blocks,2)
        _register_case_resource!(lifecycle.resources,:block_device_completion,acquired_blocks;
            phase=:created,cleanup=handle -> begin
                if !isempty(handle)
                    Simflow.assert_execution_context!(lifecycle.execution_owner)
                    gpu_sync()
                    ledger=lifecycle.execution_owner.transport_ledger
                    ledger===nothing || Simflow.mark_transport_synchronized!(ledger;stream=:default)
                end
                lifecycle.device_completion=:complete
                # Discharge completion, without explicitly freeing Julia arrays.
                true
            end)
        if comm !== nothing && MPI.Comm_size(comm) > 1 && EFFECTIVE_DEVICE in (:cuda, :rocm)
            _case_local_mpi_operation!(MPI, comm, :unstructured_gpu_aware_mpi) do
                if config.parallel.gpu_aware
                    supported = EFFECTIVE_DEVICE == :cuda ?
                        (isdefined(MPI, :has_cuda) && MPI.has_cuda()) :
                        (isdefined(MPI, :has_rocm) && MPI.has_rocm())
                    supported || throw(ArgumentError(
                        "parallel.gpu_aware=true requires GPU-aware MPI support for $EFFECTIVE_DEVICE"))
                end
                Simflow.bind_mpi_device!(EFFECTIVE_DEVICE, @__MODULE__; environment=ENV)
                nothing
            end
        end
        block=_case_local_mpi_operation!(MPI,comm,:unstructured_mesh) do
            acquired=_load_unstructured_case_mesh(config,project_root)
            push!(acquired_blocks,acquired)
            acquired
        end
        # Each returned local block is published before halo validation too.
        quality=nothing
        if comm !== nothing && MPI.Comm_size(comm)>1
            block,_,quality=partition_unstruct_mesh(
                block,comm;
                order=config.numerics.order,
                viscous_enabled=config.physics.viscous,
                resistive_enabled=config.physics.resistive,
                mhd_enabled=config.physics.equations==:MHD,
                ct_enabled=config.physics.ct,
                compute_imbalance=config.parallel.compute_imbalance,
                memory_imbalance=config.parallel.memory_imbalance,
                max_ghost_ratio=config.parallel.max_ghost_ratio,
                periodic_edge_multiplier=config.parallel.periodic_edge_multiplier,
                seed=config.parallel.seed,
                on_local_block_acquired=local_block -> push!(acquired_blocks,local_block))
        end
        return _case_local_mpi_operation!(MPI,comm,:unstructured_state) do
            plan=Simflow.algorithm_plan(config)
            adopted=(algorithm=plan,device=EFFECTIVE_DEVICE,
                environment=case_snapshot_recorded_environment(snapshot;environment=ENV),
                initialization=Simflow._prepare_unstructured_initialization!(@__MODULE__,config,block))
            riemann_id=_unstructured_riemann_id(config)
            effective_gpu_aware=EFFECTIVE_DEVICE==:cpu ? false : config.parallel.gpu_aware
            run_state=UnstructuredRunState(block,FT(config.time.final_time),config.time.max_steps,
                FT(config.numerics.cfl),plan.selections.configured_order,riemann_id;
                comm_cart=comm,gpu_aware=effective_gpu_aware,lifecycle=lifecycle)
            Simflow._bind_execution_domain!(lifecycle.execution_owner,
                Simflow.ExecutionDevice(EFFECTIVE_DEVICE,gpu_device_id()),UnstructuredExecutionBinding(run_state))
            Simflow.assert_execution_context!(lifecycle.execution_owner)
            checkpoint=Simflow._checkpoint_requested(config.checkpoint) ?
                _new_unstructured_checkpoint_owner(config,snapshot) : nothing
            return UnstructuredCaseState(
                config,abspath(joinpath(project_root,config.output_directory)),
                block,riemann_id,comm,owns_mpi,quality,snapshot,lifecycle,adopted,run_state,checkpoint)
        end
    catch error
        lifecycle.primary_error=error
        lifecycle.failure=FailureEnvelope(:unstructured_factory,nothing,nothing,nothing,nothing,error,catch_backtrace())
        lifecycle.phase=:failed
        # No case state has returned yet. Close only this local acquisition scope;
        # process MPI stays borrowed and no collective is entered from cleanup.
        try
            _cleanup_case_resources!(lifecycle.resources)
        catch cleanup_error
            try
                @error "Unstructured factory cleanup failed" exception=(cleanup_error,catch_backtrace())
            catch
            end
        finally
            Simflow._close_execution_domain!(lifecycle.execution_owner)
        end
        rethrow()
    end
end

function validate_backend_case!(::UnstructuredBackend,state::UnstructuredCaseState)
    _require_case_phase(state,:validate,(:created,:prepared))
    state.lifecycle.phase===:prepared && return state
    return _case_operation!(state,:validate,(:created,),:preparing,:prepared) do
        _case_local_mpi_operation!(MPI,state.comm,:unstructured_boundary;state) do
            state.block.ncell>0 || error("unstructured case mesh has no cells")
            validate_unstruct_boundary_support(state.block)
        end
        state
    end
end

function initialize_backend_case!(::UnstructuredBackend,state::UnstructuredCaseState)
    _require_case_phase(state,:initialize,(:prepared,))
    state.run_state===nothing && throw(ArgumentError("configured unstructured case has no numeric state"))
    Simflow.assert_execution_context!(state.lifecycle.execution_owner)
    return _case_operation!(state,:initialize,(:prepared,),:initializing,:ready) do
        _initialize_unstructured_backend_case!(state)
    end
end

function _initialize_unstructured_backend_case!(state)
    config=state.config
    # All parallel ranks enter, including ranks with no requested checkpoint.
    # Agree the immutable publication/restart policy before any rank can take
    # a different initialize or after-observation branch.
    state.comm!==nothing && MPI.Comm_size(state.comm)>1 &&
        _unstructured_partition_checkpoint_start!(state)
    _case_local_mpi_operation!(MPI,state.comm,:unstructured_initial_output;state) do
        config.write_output && mkpath(_unstructured_output_directory(state))
        nothing
    end
    restarting=state.checkpoint!==nothing && config.checkpoint.restart!==nothing
    if restarting
        marker=abspath(joinpath(state.snapshot.project_root,config.checkpoint.restart))
        restore_unstructured_checkpoint!(state,marker)
        @info "Restored unstructured solver: step=$(state.run_state.accepted_steps), time=$(state.run_state.accepted_time)"
    else
        @info "Initializing unstructured solver: test_case=$(config.initializer), order=$(config.numerics.order)"
        _initialize_unstructured_run_state!(state.run_state,config.initializer;
            initialization=Simflow.prepared_initialization(state))
    end
    rank=state.comm===nothing ? 0 : MPI.Comm_rank(state.comm)
    _case_local_mpi_operation!(MPI,state.comm,:unstructured_effective;state) do
        if rank==0
            path=joinpath(state.output_directory,"effective_case.toml")
            write_effective_case_config(path,state.snapshot.config;
                device=state.adopted.device,environment=state.adopted.environment)
            record_path=joinpath(dirname(path),"initialization_provider.toml")
            if restarting
                open(record_path,"w") do output
                    TOML.print(output,Dict("mode"=>"checkpoint_restore",
                        "initial_provider_executed"=>false,"restart"=>marker,
                        "accepted_step"=>state.run_state.accepted_steps,
                        "accepted_time"=>state.run_state.accepted_time);sorted=true)
                end
            else
                Simflow.write_initialization_record(record_path,Simflow.prepared_initialization(state))
            end
            println("CASE_EFFECTIVE_CONFIG path=$(abspath(path))")
        end
        @info "Starting unstructured time loop: Time=$(FT(config.time.final_time)), maxStep=$(config.time.max_steps), CFL=$(FT(config.numerics.cfl))"
        @info "  ncell=$(state.block.ncell), nface=$(state.block.nface), nghost=$(state.block.nghost)"
    end
    return state
end

function advance_backend_case!(backend::UnstructuredBackend,state::UnstructuredCaseState;
                               until_time=state.config.time.final_time,
                               max_additional_steps=typemax(Int))
    _require_case_phase(state,:advance,(:ready,))
    state.run_state===nothing && throw(ArgumentError("configured unstructured case has no numeric state"))
    Simflow.assert_execution_context!(state.lifecycle.execution_owner)
    return advance_unstructured_solver!(state.run_state;until_time=until_time,
        max_additional_steps=max_additional_steps,after_step=run -> _observe_unstructured_case!(state,run),
        after_observation=state.checkpoint===nothing ? nothing :
            run -> _maybe_publish_unstructured_checkpoint!(state))
end

# Publication follows the successful observer ACK, never the stage candidate.
# CheckpointManager alone owns complete-group publication, input protection and retention.
function _maybe_publish_unstructured_checkpoint!(state;terminal::Bool=false)
    owner=state.checkpoint
    owner===nothing && return nothing
    options=state.config.checkpoint
    options.enabled || return nothing
    step=state.run_state.accepted_steps
    (terminal || step % options.interval==0) || return nothing
    owner.last_published_step==step && return nothing
    return write_unstructured_checkpoint!(state)
end

function _unstructured_output_directory(state)
    rank=state.comm===nothing ? 0 : MPI.Comm_rank(state.comm)
    return state.comm===nothing ? state.output_directory :
        joinpath(state.output_directory,"rank-$(lpad(rank,4,'0'))")
end

function _observe_unstructured_case!(state,run)
    return _case_local_mpi_operation!(MPI,state.comm,:unstructured_observer;state,
                                     step=run.accepted_steps) do
        _observe_unstructured_case_local!(state,run)
    end
end

function _observe_unstructured_case_local!(state,run)
    step=run.accepted_steps
    if step == 1 || step % state.config.time.output_interval == 0
        check_nan_unstruct(state.block) && error("NaN detected in unstructured state at step $step")
        rank=state.comm===nothing ? 0 : MPI.Comm_rank(state.comm)
        if rank == 0
            primitives=Array(state.block.Q)
            density_mean=sum(primitives[1:state.block.ncell,1])/state.block.ncell
            pressure_mean=sum(primitives[1:state.block.ncell,5])/state.block.ncell
            @info "Step $step: t=$(round(run.accepted_time,digits=6)), ρ_avg=$(round(density_mean,digits=6)), p_avg=$(round(pressure_mean,digits=6))"
        end
        state.config.write_output && write_vtu(state.block,
            joinpath(_unstructured_output_directory(state),"plt-$(step).vtu"),step)
    end
    return nothing
end

function finalize_backend_case!(::UnstructuredBackend,state::UnstructuredCaseState)
    return _case_finalize!(state) do
        if !any(entry -> entry.name===:block_device_completion,state.lifecycle.resources.entries)
            Simflow.assert_execution_context!(state.lifecycle.execution_owner)
            gpu_sync()
            ledger=state.lifecycle.execution_owner.transport_ledger
            ledger===nothing || Simflow.mark_transport_synchronized!(ledger;stream=:default)
        end
        # Registered configured acquisitions sync from their resource owner.
        # MPI belongs to the process, so subsequent cases may use it.
        nothing
    end
end

function write_backend_case!(::UnstructuredBackend,state::UnstructuredCaseState,result)
    _require_case_phase(state,:write,(:finished,))
    state.lifecycle.output_written && throw(ArgumentError("case final write was already invoked"))
    state.run_state===nothing && throw(ArgumentError("configured unstructured case has no numeric state"))
    Simflow.assert_execution_context!(state.lifecycle.execution_owner)
    expected=_unstructured_run_result(state.run_state,state.run_state.final_time)
    for field in (:steps,:time,:final_dt,:completed,:stop_reason,:reached_final_time,
                  :accepted_steps,:accepted_time,:last_dt)
        hasproperty(result,field) && getproperty(result,field)==getproperty(expected,field) ||
            throw(ArgumentError("final write requires the current unstructured result ($field)"))
    end
    hasproperty(result,:outcome) && result.outcome isa RunOutcome || throw(ArgumentError(
        "final write requires the current unstructured RunOutcome"))
    for field in (:stop_reason,:reached_final_time,:accepted_steps,:accepted_time,:last_dt)
        getproperty(result.outcome,field)==getproperty(expected.outcome,field) || throw(ArgumentError(
            "final write requires consistent unstructured outcome ($field)"))
    end
    return _case_operation!(state,:write,(:finished,),:writing,:finished) do
        step=state.run_state.accepted_steps
        _case_local_mpi_operation!(MPI,state.comm,:unstructured_final_output;state,step) do
            check_nan_unstruct(state.block) && error("NaN detected in final unstructured state at step $step")
            state.config.write_output && write_vtu(state.block,
                joinpath(_unstructured_output_directory(state),"plt-final.vtu"),step)
        end
        _maybe_publish_unstructured_checkpoint!(state;terminal=true)
        @info "Unstructured solver finished: $step steps, t=$(state.run_state.accepted_time)"
        state.lifecycle.output_written=true
        result
    end
end
