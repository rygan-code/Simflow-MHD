# CPU RMHD borrows the execution-domain contract and owns its numerical state.
struct RMHDExecutionBinding{R,C} <: AbstractExecutionDomainBinding
    run::R
    communicator::C
    ghost_width::Int
end

struct RMHDPartitionExecutionBinding{R,C,P} <: AbstractExecutionDomainBinding
    run::R
    communicator::C
    ghost_width::Int
    global_owned::P
end
_execution_stream(::RMHDPartitionExecutionBinding) = nothing
_execution_communicator_owner(::RMHDPartitionExecutionBinding) = nothing
function _execution_communicator(binding::RMHDPartitionExecutionBinding;role=:case,block=nothing)
    role===:case && block===nothing && return binding.communicator
    throw(ArgumentError("unavailable RMHD communicator role=$role block=$block"))
end
function _execution_owned_ranges(binding::RMHDPartitionExecutionBinding)
    local_ranges=_execution_owned_ranges(RMHDExecutionBinding(binding.run,binding.communicator,binding.ghost_width))
    return merge(local_ranges,(global_cells=binding.global_owned,faces=:cartesian_owner,edges=:cartesian_owner))
end
_execution_stream(::RMHDExecutionBinding) = nothing
_execution_communicator_owner(::RMHDExecutionBinding) = nothing
function _execution_communicator(binding::RMHDExecutionBinding;role=:case,block=nothing)
    role===:case && block===nothing && return binding.communicator
    throw(ArgumentError("unavailable RMHD communicator role=$role block=$block"))
end
function _execution_owned_ranges(binding::RMHDExecutionBinding)
    dims=binding.run.geometry.dimensions
    ng=binding.ghost_width
    return (cells=map(n -> (ng+1):(ng+n),dims),
        local_cells=map(n -> 1:(n+2ng),dims),ghost_width=ng,
        faces=:local_periodic_shared,edges=:local_periodic_shared)
end

struct RMHDMultiblockExecutionBinding{R,C} <: AbstractExecutionDomainBinding
    run::R
    communicator::C
    ghost_width::Int
    runtime::Module
    use_dev::Bool
end
_execution_context_identity(binding::RMHDMultiblockExecutionBinding) =
    _runtime_call(binding.runtime, :gpu_execution_context_identity)
_execution_stream(binding::RMHDMultiblockExecutionBinding) =
    binding.use_dev ? _runtime_call(binding.runtime, :_rmhd_dev_stream) : nothing
_execution_communicator_owner(::RMHDMultiblockExecutionBinding) = nothing
function _execution_communicator(binding::RMHDMultiblockExecutionBinding;role=:case,block=nothing)
    role===:case && block===nothing && return binding.communicator
    throw(ArgumentError("unavailable RMHD multiblock communicator role=$role block=$block"))
end
function _execution_owned_ranges(binding::RMHDMultiblockExecutionBinding)
    return (blocks=copy(binding.run.topology.local_blocks),
        ghost_width=binding.ghost_width,
        faces=:multiblock_canonical_phi,edges=:multiblock_valence_agnostic)
end

function prepare_rmhd_case_runtime!(state::ConfiguredStructuredCaseState)
    config=validate_rmhd_case_options(state.config)
    runtime=_new_structured_runtime(state.snapshot)
    state.runtime=runtime
    _bind_module_flags!(runtime,config.modules)
    _case_constant!(runtime,:CASE_RESOURCE_REGISTRY,state.lifecycle.resources)
    precision=config.structured.precision==:float32 ? Float32 : Float64
    for (name,value) in (:FT=>precision,:equation_type=>:RMHD,:ct_mode=>true,
        :Ncons=>5,:Nprim=>8,:Nhydro=>5,:NG=>config.structured.ghost_width,
        :STRUCTURED_FLUX_TANGENTIAL_HALO=>1)
        _case_constant!(runtime,name,value)
    end
    backend_path=joinpath(@__DIR__,"..","..","parallel","backend","gpu_backend.jl")
    Base.include(runtime,backend_path)
    cuda=config.backend.device===:cuda
    rocm=config.backend.device===:rocm
    if cuda || rocm
        load_rmhd_device_stage_adapter!(runtime)
    else
        load_relativistic_stage_adapter!(runtime)
    end
    wave_dim=_rmhd_dimension(config)
    init_paths=Tuple{Vararg{String}}[("physics","initialization","rmhd_periodic_wave.jl")]
    wave_dim==2 && push!(init_paths,("physics","initialization","rmhd_planar_wave.jl"))
    wave_dim==3 && push!(init_paths,("physics","initialization","rmhd_volume_wave.jl"))
    for path in (init_paths...,
        ("numerics","fluxes","rmhd_periodic_transport.jl"),
        ("core","relativistic","configured_case_state.jl"),
        ("solver","runtime","rmhd_case_adapters.jl"),
        ("solver","runtime","rmhd_configured_runtime.jl"),
        ("io","checkpoint_manager.jl"),
        ("io","rmhd_snapshot.jl"),
        ("io","rmhd_output.jl"))
        Base.include(runtime,joinpath(@__DIR__,"..","..",path...))
    end
    (cuda || rocm) && Base.include(runtime,joinpath(@__DIR__,"..","runtime","rmhd_device_configured.jl"))
    if config.mesh.kind === :hdf5
        mpi=_runtime_binding(runtime,:MPI)
        _mpi_call(mpi,:Finalized) && error("MPI was already finalized")
        state.owns_mpi=!_mpi_call(mpi,:Initialized)
        state.owns_mpi && _mpi_call(mpi,:Init)
        _register_structured_process_mpi!(state,mpi)
        return state
    end
    _runtime_call(state.runtime,:validate_rmhd_runtime_config,config)
    mpi=_runtime_binding(runtime,:MPI)
    _mpi_call(mpi,:Finalized) && error("MPI was already finalized")
    state.owns_mpi=!_mpi_call(mpi,:Initialized)
    state.owns_mpi && _mpi_call(mpi,:Init)
    world=_register_structured_process_mpi!(state,mpi)
    if config.parallel.enabled
        domain=MPIFailureDomain(world;adapter=MPIFailureAdapter(mpi),
            terminate_handler=_mpi_abort_handler(mpi,world,94))
        signature=_mpi_local_agreement!(domain;context=(operation=:rmhd_configured_mpi_layout,)) do
            sum(prod,config.structured.rank_layout)==domain.size ||
                throw(ArgumentError("RMHD rank_layout does not match MPI world size"))
            case_config_document(config)
        end
        canonical=try
            domain.adapter.broadcast(domain.rank==0 ? signature : nothing,0,world)
        catch error
            _mark_mpi_unusable!(domain,error,catch_backtrace();context=(operation=:rmhd_configured_mpi_signature,))
            rethrow()
        end
        _mpi_local_agreement!(domain;context=(operation=:rmhd_configured_mpi_signature,)) do
            signature==canonical || throw(ArgumentError("RMHD configured cases differ across ranks"))
            if cuda || rocm
                load_rmhd_device_partition_adapter!(runtime)
            else
                load_rmhd_partition_snapshot_adapter!(runtime)
            end
            Base.include(runtime,joinpath(@__DIR__,"..","runtime","rmhd_configured_partition.jl"))
        end
        if cuda || rocm
            operation=cuda ? :rmhd_cuda_mpi_capability : :rmhd_rocm_mpi_capability
            _mpi_local_agreement!(domain;context=(;operation)) do
                if config.parallel.gpu_aware
                    require_rmhd_native_device_transport!(cuda ? :cuda : :rocm,mpi;environment=_runtime_binding(runtime,:ENV))
                end
            end
            _runtime_invoke(bind_mpi_device!,cuda ? :cuda : :rocm,runtime;environment=_runtime_binding(runtime,:ENV))
        end
        _load_structured_case_extensions!(runtime,state,mpi,world)
        _runtime_call(runtime,:_prepare_rmhd_case_providers!,state,domain)
        return state
    end
    _mpi_call(mpi,:Comm_size,world)==1 ||
        throw(ArgumentError("RMHD configured execution currently supports exactly one MPI rank"))
    if rmhd_algorithm_plan(config).supports_extensions
        _load_structured_case_extensions!(runtime,state,mpi,_runtime_binding(mpi,:COMM_WORLD))
        _runtime_call(runtime,:_prepare_rmhd_case_providers!,state)
    end
    _runtime_invoke(_write_structured_case_mesh!,runtime,state)
    _runtime_invoke(_structured_case_mesh_constants!,runtime,state)
    return state
end

function initialize_rmhd_backend_case!(state::ConfiguredStructuredCaseState)
    runtime_config=copy_case_config(state.snapshot.config)
    merge!(runtime_config.structured.parameters,case_snapshot_parameters(state.snapshot))
    if runtime_config.mesh.kind === :hdf5
        use_dev = runtime_config.backend.device in (:cuda, :rocm)
        run_obj = use_dev ?
            _runtime_call(state.runtime,:initialize_rmhd_hdf5_device_configured!,state,runtime_config) :
            _runtime_call(state.runtime,:initialize_rmhd_hdf5_configured!,state,runtime_config)
        host_run = use_dev ? run_obj.host : run_obj
        state.run_state = run_obj
        dev_id = _runtime_call(state.runtime, use_dev ? :_rmhd_dev_device : :gpu_device_id)
        _bind_execution_domain!(state.lifecycle.execution_owner,
            ExecutionDevice(state.adopted.device, dev_id),
            RMHDMultiblockExecutionBinding(host_run,_runtime_binding(_runtime_binding(state.runtime,:MPI),:COMM_WORLD),
                _runtime_binding(state.runtime,:NG),state.runtime,use_dev))
        assert_execution_context!(state.lifecycle.execution_owner)
        if host_run.rank == 0
            path=joinpath(state.project_root,state.config.output_directory,"effective_case.toml")
            adopted=state.adopted
            write_effective_case_config(path,state.snapshot.config;parameters=adopted.parameters,
                device=adopted.device,environment=adopted.environment)
            println("CASE_EFFECTIVE_CONFIG path=$(abspath(path))")
        end
        return state
    end
    if runtime_config.parallel.enabled
        state.run_state=_runtime_call(state.runtime,:initialize_rmhd_configured_partition!,state,runtime_config)
        return state
    end
    if runtime_config.backend.device in (:cuda, :rocm)
        state.run_state=_runtime_call(state.runtime,:initialize_rmhd_device_configured!,state,runtime_config)
        return state
    end
    restart=runtime_config.checkpoint.restart
    initializer=restart===nothing ? :initialize_rmhd_configured_state : :allocate_rmhd_configured_state
    run=_runtime_call(state.runtime,initializer,runtime_config)
    run.checkpoint=_runtime_call(state.runtime,:_new_rmhd_checkpoint_owner,
        runtime_config,state.snapshot)
    if restart!==nothing
        marker=abspath(joinpath(state.project_root,restart))
        _runtime_call(state.runtime,:restore_rmhd_checkpoint!,state,marker;run)
    end
    state.run_state=run
    _bind_execution_domain!(state.lifecycle.execution_owner,
        ExecutionDevice(state.adopted.device,_runtime_call(state.runtime,:gpu_device_id)),
        RMHDExecutionBinding(state.run_state,_runtime_binding(_runtime_binding(state.runtime,:MPI),:COMM_WORLD),
            _runtime_binding(state.runtime,:NG)))
    if run.services!==nothing
        _runtime_call(state.runtime,:_rmhd_invoke_observers!,run,:setup,
            run.state,run.geometry,:initialized,0,run.time,run.last_dt,one(eltype(run.state.U));accepted=true)
    end
    _write_rmhd_case_metadata!(state,runtime_config,run)
    return state
end

function _write_rmhd_case_metadata!(state,runtime_config,run)
    path=joinpath(state.project_root,state.config.output_directory,"effective_case.toml")
    adopted=state.adopted
    write_effective_case_config(path,state.snapshot.config;parameters=adopted.parameters,
        device=adopted.device,environment=adopted.environment)
    println("CASE_EFFECTIVE_CONFIG path=$(abspath(path))")
    if run.services!==nothing
        plan_path=joinpath(dirname(path),"algorithm_plan.toml")
        document=rmhd_algorithm_plan_document(runtime_config)
        open(plan_path,"w") do io;TOML.print(io,document;sorted=true);end
    end
    return nothing
end

function advance_rmhd_backend_case!(state::ConfiguredStructuredCaseState)
    state.run_state===nothing && throw(ArgumentError("RMHD case must be initialized before advancement"))
    execution_domain(state) # require this case's live owner before borrowing its state
    if state.config.mesh.kind === :hdf5
        after_accept=if state.config.checkpoint.enabled
            run -> begin
                if state.config.checkpoint.interval > 0 && run.steps % state.config.checkpoint.interval == 0
                    chk_dir=abspath(joinpath(state.project_root,state.config.checkpoint.directory))
                    params=rmhd_case_parameter_values(state.config)
                    _runtime_call(state.runtime,:write_rmhd_multiblock_checkpoint!,run,chk_dir;
                        spatial_order=rmhd_algorithm_plan(state.config).spatial_order,
                        riemann=state.config.numerics.riemann,
                        velocity_reconstruction=Symbol(get(params,:rmhd_velocity_reconstruction,"velocity")))
                end
                nothing
            end
        else
            nothing
        end
        adv_fn = state.config.backend.device in (:cuda, :rocm) ?
            :advance_rmhd_hdf5_device_configured! : :advance_rmhd_hdf5_configured!
        result=_runtime_call(state.runtime,adv_fn,state.run_state,state.config;after_accept)
        return merge(result,(runtime=state.runtime,))
    end
    if state.config.parallel.enabled
        result=_runtime_call(state.runtime,:advance_rmhd_configured_partition!,state.run_state,state.config)
        return merge(result,(runtime=state.runtime,))
    end
    if state.config.backend.device in (:cuda,:rocm)
        checkpoint_writer=state.config.checkpoint.enabled ? (() -> write_rmhd_backend_checkpoint!(state)) : nothing
        result=_runtime_call(state.runtime,:advance_rmhd_device_configured!,state.run_state,state.config;checkpoint_writer)
        return merge(result,(runtime=state.runtime,))
    end
    after_accept=if state.config.checkpoint.enabled
        run -> begin
            run.steps % state.config.checkpoint.interval==0 &&
                _runtime_call(state.runtime,:write_rmhd_checkpoint!,state)
            nothing
        end
    else
        nothing
    end
    result=_runtime_call(state.runtime,:advance_rmhd_configured_state!,state.run_state,state.config;
        after_accept)
    return merge(result,(runtime=state.runtime,))
end

function write_rmhd_backend_checkpoint!(state::ConfiguredStructuredCaseState)
    state.config.checkpoint.enabled || return nothing
    if state.config.mesh.kind === :hdf5
        chk_dir=abspath(joinpath(state.project_root,state.config.checkpoint.directory))
        params=rmhd_case_parameter_values(state.config)
        host_run = state.config.backend.device in (:cuda, :rocm) ? state.run_state.host : state.run_state
        return _runtime_call(state.runtime,:write_rmhd_multiblock_checkpoint!,host_run,chk_dir;
            spatial_order=rmhd_algorithm_plan(state.config).spatial_order,
            riemann=state.config.numerics.riemann,
            velocity_reconstruction=Symbol(get(params,:rmhd_velocity_reconstruction,"velocity")))
    end
    if state.config.parallel.enabled
        return _runtime_call(state.runtime,:write_rmhd_configured_partition_checkpoint!,state.run_state,state.config)
    end
    if state.config.backend.device in (:cuda,:rocm)
        return _runtime_call(state.runtime,:write_rmhd_device_configured_checkpoint!,state)
    end
    run=state.run_state
    run.checkpoint.last_published_step==run.steps && return run.checkpoint.last_published_marker
    return _runtime_call(state.runtime,:write_rmhd_checkpoint!,state)
end

function write_rmhd_backend_fields!(state::ConfiguredStructuredCaseState)
    if state.config.mesh.kind === :hdf5
        out_dir=abspath(joinpath(state.project_root,state.config.output_directory))
        host_run = state.config.backend.device in (:cuda, :rocm) ? state.run_state.host : state.run_state
        return _runtime_call(state.runtime,:write_rmhd_multiblock_fields!,host_run,out_dir)
    end
    if state.config.parallel.enabled
        return _runtime_call(state.runtime,:write_rmhd_configured_partition_fields!,state,state.run_state)
    end
    if state.config.backend.device in (:cuda,:rocm)
        args=_runtime_call(state.runtime,:rmhd_device_kernel_parameters,state.run_state.workspace)
        _runtime_call(state.runtime,:_rmhd_device_copy_state!,state.run_state.host.state,args.state)
        return _runtime_call(state.runtime,:write_rmhd_fields!,state;run=state.run_state.host)
    end
    return _runtime_call(state.runtime,:write_rmhd_fields!,state)
end
