# Configuration-driven structured execution. Each solve owns an isolated
# specialization module so kernel constants never come from another case.

mutable struct ConfiguredStructuredCaseState{C}
    config::C
    project_root::String
    runtime::Union{Nothing,Module}
    mesh_directory::String
    temporary_mesh::Bool
    owns_mpi::Bool
    run_state::Any
    snapshot::Union{Nothing,PreparedCaseSnapshot}
    lifecycle::CaseLifecycle
    adopted::Any
end

function ConfiguredStructuredCaseState(config,root,runtime,mesh,temporary,owns_mpi,run_state)
    control=CaseLifecycle(run_state===nothing ? :created : :ready)
    return ConfiguredStructuredCaseState(config,String(root),runtime,String(mesh),temporary,
        owns_mpi,run_state,nothing,control,nothing)
end
case_lifecycle(state::ConfiguredStructuredCaseState)=state.lifecycle
function ConfiguredStructuredCaseState{C}(config,root,runtime,mesh,temporary,owns_mpi,run_state) where {C}
    return ConfiguredStructuredCaseState{C}(config,String(root),runtime,String(mesh),temporary,
        owns_mpi,run_state,nothing,CaseLifecycle(run_state===nothing ? :created : :ready),nothing)
end

function prepare_backend_case(::StructuredBackend, config, project_root)
    snapshot=config isa PreparedCaseSnapshot ? config :
        prepare_case_snapshot(config;project_root)
    state=ConfiguredStructuredCaseState(snapshot.config,snapshot.project_root,nothing,"",false,false,nothing)
    state.snapshot=snapshot
    return state
end

function validate_backend_case!(::StructuredBackend, state::ConfiguredStructuredCaseState)
    _require_case_phase(state,:validate,(:created,:prepared))
    state.lifecycle.phase===:prepared && return state
    return _case_operation!(state,:validate,(:created,),:preparing,:prepared) do
        _validate_structured_backend_case!(state)
    end
end

function _validate_structured_backend_case!(state)
    borrowed_mpi=_structured_borrowed_prepare_mpi()
    _structured_prepare_local!(state,:structured_prepare_inputs;mpi=borrowed_mpi) do
        _structured_case_input_preflight!(state)
    end
    _prepare_structured_runtime!(state)
    _validate_structured_case_hook!(state)
    return state
end

function _structured_case_input_preflight!(state)
    config=state.config
    if config.mesh.kind==:hdf5
        path=abspath(joinpath(state.project_root,config.mesh.path))
        (isdir(path) || isfile(path)) || throw(ArgumentError("structured mesh does not exist: $path"))
        if isdir(path)
            isfile(joinpath(path,"block_connectivity.h5")) || throw(ArgumentError(
                "structured mesh directory requires block_connectivity.h5: $path"))
        end
    end
    for extension in config.structured.extensions
        path=abspath(joinpath(state.project_root,extension))
        isfile(path) || throw(ArgumentError("case extension does not exist: $path"))
        Meta.parseall(read(path,String))
    end
    return nothing
end

# A caller may already own an initialized MPI before this case loads its runtime.
# Discover that existing package without importing or initializing MPI on the
# otherwise local configuration path. Package loading itself does not imply Init.
function _structured_borrowed_prepare_mpi(;loaded_modules=Base.loaded_modules)
    package=Base.PkgId(Base.UUID("da04e1cc-30fd-572f-bb4f-1f8673147195"),"MPI")
    mpi=get(loaded_modules,package,nothing)
    mpi===nothing && return nothing
    _mpi_call(mpi,:Finalized) && error("MPI was already finalized")
    return _mpi_call(mpi,:Initialized) ? mpi : nothing
end

function _register_structured_process_mpi!(state,mpi)
    world=_runtime_binding(mpi,:COMM_WORLD)
    any(entry -> entry.name===:process_mpi,state.lifecycle.resources.entries) ||
        _register_case_resource!(state.lifecycle.resources,:process_mpi,world;
            phase=:preparing,ownership=:borrowed)
    return world
end

# Only built-in local preparation and explicitly declared extension loading use
# this boundary. No whole initializer, MPI bootstrap or collective hook belongs
# inside it. Successful local resources stay attached to the case on peer failure.
function _structured_prepare_local!(operation,state,name::Symbol;
                                    mpi=_structured_borrowed_prepare_mpi())
    mpi===nothing && return operation()
    world=_runtime_binding(mpi,:COMM_WORLD)
    return _case_local_mpi_operation!(mpi,world,name;state) do
        state.owns_mpi=false
        _register_structured_process_mpi!(state,mpi)
        operation()
    end
end

function _load_structured_case_extensions!(runtime,state,mpi,world)
    domain=MPIFailureDomain(world;adapter=MPIFailureAdapter(mpi),
        terminate_handler=_mpi_abort_handler(mpi,world,99))
    inputs=try
        # This checks the leading loading declaration before executing any file;
        # declarations produced by the extension's body cannot justify its load.
        _case_extension_loading_contract!(state,domain)
    catch error
        if domain.failure!==nothing && state.lifecycle.primary_error===nothing
            state.lifecycle.primary_error=error
            state.lifecycle.failure=domain.failure
        end
        rethrow()
    end
    for (index,(extension,source)) in enumerate(inputs)
        _case_local_mpi_operation!(mpi,world,Symbol("structured_extension_load_",index);state) do
            path=abspath(joinpath(state.project_root,extension))
            # Execute the exact source that passed the common loading contract.
            # SOURCE_PATH also preserves bare include("child.jl") resolution;
            # include_string's filename supplies @__FILE__/DIR and backtraces.
            task_local_storage(:SOURCE_PATH,path) do
                Base.include_string(runtime,source,path)
            end
        end
    end
    return nothing
end

function _validate_structured_case_hook!(state)
    runtime=state.runtime
    mpi=_runtime_binding(runtime,:MPI)
    world=_runtime_binding(mpi,:COMM_WORLD)
    domain=MPIFailureDomain(world;adapter=MPIFailureAdapter(mpi),
        terminate_handler=_mpi_abort_handler(mpi,world,99))
    try
        contract=_case_hook_contract!(runtime,:validate_configured_case!,domain)
        contract===:absent && return nothing
        hook=_runtime_binding(runtime,:validate_configured_case!)
        if contract===:purelocal
            return _mpi_local_agreement!(domain;
                    context=(operation=:validate_configured_case!,),validate_boundary=false) do
                _runtime_invoke(hook)
            end
        end
        # A declared collective hook retains its internal protocol. No outer
        # local agreement can qualify an exception inside that communication.
        return _runtime_invoke(hook)
    catch error
        if domain.failure!==nothing && state.lifecycle.primary_error===nothing
            state.lifecycle.primary_error=error
            state.lifecycle.failure=domain.failure
        end
        rethrow()
    end
end

function _case_constant!(runtime::Module,name::Symbol,value)
    (name != :ENV && _case_isdefined(runtime,name)) && throw(ArgumentError("case constant $name was already bound"))
    Core.eval(runtime,Expr(:const,Expr(:(=),name,QuoteNode(value))))
end

function _new_structured_runtime(config,project_root)
    snapshot=prepare_case_snapshot(config;project_root)
    return _new_structured_runtime(snapshot)
end

function _new_structured_runtime(snapshot::PreparedCaseSnapshot)
    config=snapshot.config
    project_root=snapshot.project_root
    runtime=Module(gensym(:SimflowStructuredCase))
    Core.eval(runtime,:(include(path::AbstractString)=Base.include(@__MODULE__,path)))
    _case_constant!(runtime,:Simflow,Simflow)
    _case_constant!(runtime,:RunOutcome,RunOutcome)
    _case_constant!(runtime,:CASE_CONFIG,config)
    _case_constant!(runtime,:CASE_SNAPSHOT,snapshot)
    _case_constant!(runtime,:PROJECT_ROOT,project_root)
    # ENV is a per-case snapshot; extension and numerical config reads cannot
    # observe environment changes made after this runtime was constructed.
    environment=case_snapshot_environment(snapshot)
    _case_constant!(runtime,:ENV,environment)
    Core.eval(runtime,:(using HDF5, MPI, StaticArrays, Printf, LinearAlgebra, Random))
    effective_device=activate_requested_device!(config.backend.device;
        environment=environment,target=runtime)
    _case_constant!(runtime,:EFFECTIVE_DEVICE,effective_device)
    return runtime
end

function _structured_case_parameters!(runtime,state)
    config=state.config
    precision=config.structured.precision==:float32 ? Float32 : Float64
    values=state.snapshot===nothing ? structured_parameter_values(config) :
        case_snapshot_parameters(state.snapshot)
    environment=_case_binding(runtime,:ENV)
    _validate_structured_final_write_report_input!(state,values;environment)
    # No automatic report existed on the implicit path. Keep that actual
    # choice explicit in effective config even when both captures are present.
    if values[:implicit] && !haskey(values,:ct_em_final_write_report) &&
            isempty(strip(String(get(environment,"OPENCFD_CT_EM_FINAL_WRITE_REPORT",""))))
        values[:ct_em_final_write_report]=false
    end
    for (name,value) in collect(values)
        values[name] = name in STRUCTURED_INT32_PARAMETERS ? Int32(value) :
            _structured_option_kind(name)==:real ? precision(value) : value
    end
    for name in (:nthreads,:nthreads2)
        values[name]=Tuple(Int32.(values[name]))
    end
    for name in (:ct_point6_homogeneous_axes,:Iperiodic_cebl,:Iperiodic_main)
        haskey(values,name) && (values[name]=Tuple(values[name]))
    end
    haskey(values,:metric_ct_uniform_state) &&
        (values[:metric_ct_uniform_state]=Tuple(precision.(values[:metric_ct_uniform_state])))
    for (name,kind) in STRUCTURED_OPTION_KINDS
        haskey(values,name) && kind==:threshold_pair && (values[name]=Tuple(precision.(values[name])))
    end
    values[:checkpoint_dir]=abspath(joinpath(state.project_root,String(values[:checkpoint_dir])))
    values[:average_directory]=abspath(joinpath(state.project_root,String(values[:average_directory])))
    merge!(values,Dict{Symbol,Any}(
        :FT=>precision, :equation_type=>config.physics.equations,
        :ct_mode=>config.physics.ct, :viscous=>config.physics.viscous,
        :resistive=>config.physics.resistive, :η_mhd=>precision(config.physics.resistivity),
        :γ=>precision(config.physics.gamma), :Rg=>precision(config.physics.gas_constant),
        :Pr=>precision(config.physics.prandtl), :Tw=>precision(config.physics.wall_temperature),
        :density_floor=>precision(config.numerics.density_floor),
        :pressure_floor=>precision(config.numerics.pressure_floor),
        :CFL=>precision(config.numerics.cfl), :Time=>precision(config.time.final_time),
        :maxStep=>config.time.max_steps, :step_plt=>config.time.output_interval,
        :plt_out=>config.write_output,
        :plot_directory=>abspath(joinpath(state.project_root,config.output_directory)),
        :test_case=>config.initializer, :mesh_type=>:structured,
        :gpu_aware_mpi=>config.parallel.gpu_aware, :NG=>config.structured.ghost_width,
    ))
    values[:Cp]=config.physics.gamma==1 ? zero(precision) :
        precision(config.physics.gas_constant*config.physics.gamma/(config.physics.gamma-1))
    values[:splitMethodID]=_classic_riemann_id(:structured,config.physics.equations,config.numerics.riemann)
    values[:reconstruction] = Symbol(get(values, :reconstruction, :conservative))
    for (name,value) in values
        _case_constant!(runtime,name,value)
    end
    Core.eval(runtime,quote
        const UP7=SVector{7,FT}(-3/420,25/420,-101/420,319/420,214/420,-38/420,4/420)
        const CD6=SVector{7,FT}(0,1/60,-2/15,37/60,37/60,-2/15,1/60)
        const Linear=UP7*Linear_ϕ+CD6*(one(FT)-Linear_ϕ)
        const ΔLinear=UP7-CD6
    end)
    return values
end

# The specialization must validate the frozen environment as well as explicit
# parameters. Do this before bindings/mesh/stack/MPI initialization; explicit
# false wins even when the captured process environment asks for the report.
function _validate_structured_final_write_report_input!(state,values=
        state.snapshot===nothing ? structured_parameter_values(state.config) :
        case_snapshot_parameters(state.snapshot);
        environment=state.snapshot===nothing ? merge(Dict(Base.ENV),state.config.environment) :
            state.snapshot.environment)
    requested=get(values,:ct_em_final_write_report,
        lowercase(get(environment,"OPENCFD_CT_EM_FINAL_WRITE_REPORT","false")) in
            ("1","true","yes","on"))
    return _validate_structured_final_write_report_request(state.config,requested)
end

_case_h5open(f, runtime::Module, path, mode) = _runtime_call(runtime,:h5open,f,path,mode)

function _write_structured_case_mesh!(runtime,state)
    config=state.config
    h5open=_case_binding(runtime,:h5open)
    if config.mesh.kind==:hdf5
        input=abspath(joinpath(state.project_root,config.mesh.path))
        if isdir(input)
            state.mesh_directory=input
            return nothing
        end
        _validate_generated_structured_boundaries(config)
        state.mesh_directory=mktempdir(prefix="simflow-mesh-")
        state.temporary_mesh=true
        _register_structured_temporary_mesh!(state)
        cp(input,joinpath(state.mesh_directory,"mesh_b0.h5"))
        cells=_case_h5open(runtime,input,"r") do file
            Tuple(Int(read(file[name])) for name in ("Nx","Ny","Nz"))
        end
    else
        _validate_generated_structured_boundaries(config)
        state.mesh_directory=mktempdir(prefix="simflow-mesh-")
        state.temporary_mesh=true
        _register_structured_temporary_mesh!(state)
        cells=config.mesh.cells
        coordinates=Array{Float64}(undef,3,(cells.+1)...)
        for k in 0:cells[3],j in 0:cells[2],i in 0:cells[1]
            for (axis,index) in enumerate((i,j,k))
                coordinates[axis,i+1,j+1,k+1]=config.mesh.lower[axis]+
                    index*(config.mesh.upper[axis]-config.mesh.lower[axis])/cells[axis]
            end
        end
        _case_h5open(runtime,joinpath(state.mesh_directory,"mesh_b0.h5"),"w") do file
            for (name,n) in zip(("Nx","Ny","Nz"),cells)
                file[name]=Int32(n)
            end
            file["NG"]=Int32(config.structured.ghost_width)
            file["coords"]=coordinates
            for (axis, name) in enumerate(("x", "y", "z"))
                file[name]=coordinates[axis,:,:,:]
            end
        end
    end
    boundary_ids=Dict(Symbol(k)=>v for (k,v) in BC_NAME_MAP)
    boundary_ids[:no_slip_wall]=BC_ISOTHERMAL_WALL
    _case_h5open(runtime,joinpath(state.mesh_directory,"block_connectivity.h5"),"w") do file
        file["Nblocks"]=Int32(1)
        for (name,n) in zip(("Nx_b","Ny_b","Nz_b"),cells)
            file[name]=Int32[n]
        end
        file["face_bc"]=reshape(Int32[boundary_ids[b] for b in config.mesh.boundaries],1,6)
        parameters=zeros(Float64,1,6,20)
        parameters[:,:,1].=config.physics.wall_temperature
        file["bc_params"]=parameters
        file["connectivity"]=zeros(Int32,0,6)
    end
    return nothing
end

function _register_structured_temporary_mesh!(state)
    _register_case_resource!(state.lifecycle.resources,:temporary_mesh,state.mesh_directory;
        phase=:preparing,cleanup=path -> (isdir(path) && rm(path;recursive=true);nothing))
    return nothing
end

function _structured_case_mesh_constants!(runtime,state)
    metadata=_case_h5open(runtime,
        joinpath(state.mesh_directory,"block_connectivity.h5"),"r") do file
        (Int(read(file["Nblocks"])),Tuple(Int.(read(file["Nx_b"]))),
         Tuple(Int.(read(file["Ny_b"]))),Tuple(Int.(read(file["Nz_b"]))))
    end
    nblocks,nx,ny,nz=metadata
    nblocks>0 && all(v -> length(v)==nblocks && all(>(0),v),(nx,ny,nz)) ||
        throw(ArgumentError("connectivity metadata requires one positive dimension triple per block"))
    for (name,value) in (
        :Nblocks=>nblocks,:Nx_b=>nx,:Ny_b=>ny,:Nz_b=>nz,
        :Nx=>first(nx),:Ny=>first(ny),:Nz=>first(nz),
        :Nxp=>first(nx),:Nyp=>first(ny),:Nzp=>first(nz),
        :mesh_dir=>state.mesh_directory,
        :mesh=>joinpath(state.mesh_directory,"mesh_b0.h5"),
        :connectivity_file=>joinpath(state.mesh_directory,"block_connectivity.h5"),
        :Iperiodic=>state.config.structured.periodic,
    )
        _case_constant!(runtime,name,value)
    end
    return metadata
end

function _validate_structured_mesh!(runtime,state)
    metadata=_runtime_call(runtime,:load_multiblock_connectivity,
        joinpath(state.mesh_directory,"block_connectivity.h5");world_rank=-1)
    nblocks,_,_,_,nx,ny,nz=metadata
    for block in 0:nblocks-1
        path=joinpath(state.mesh_directory,"mesh_b$block.h5")
        isfile(path) || throw(ArgumentError("missing structured mesh block: $path"))
        _case_h5open(runtime,path,"r") do file
            dimensions=Tuple(Int(read(file[name])) for name in ("Nx","Ny","Nz"))
            dimensions==(nx[block+1],ny[block+1],nz[block+1]) ||
                throw(ArgumentError("block $block dimensions disagree with connectivity metadata"))
            size(file["coords"])==(3,(dimensions.+1)...) ||
                throw(ArgumentError("block $block coordinate dimensions are invalid"))
            stored_ghost=Int(read(file["NG"]))
            stored_ghost>0 || throw(ArgumentError("block $block has invalid stored ghost width NG=$stored_ghost"))
            # Coordinates are real-only. Stored NG is metadata, while the case
            # selects the active stencil width (which may be wider).
        end
    end
    return nothing
end

function prepare_structured_runtime!(state::ConfiguredStructuredCaseState)
    _require_case_phase(state,:prepare,(:created,:preparing,:prepared))
    state.lifecycle.phase===:prepared && return state
    if state.lifecycle.phase===:preparing
        return _prepare_structured_runtime!(state)
    end
    return validate_backend_case!(StructuredBackend(),state)
end

function _record_structured_adopted!(state; algorithm::Union{Nothing,AlgorithmPlan}=nothing)
    runtime=state.runtime
    if state.config.physics.equations===:RMHD
        values=case_snapshot_parameters(state.snapshot)
    else
        diag_enabled=:diagnostics_monitors in state.config.modules
        em_enabled=:electromagnetics in state.config.modules
        requested_params=state.config.structured.parameters
        values=Dict{Symbol,Any}()
        for name in STRUCTURED_PARAMETER_KEYS
            _case_isdefined(runtime,name) || continue
            val=_case_binding(runtime,name)
            val isa Function && continue
            values[name]=_copy_case_config_data(val)
        end
        if diag_enabled
            values[:ct_em_flux_capture]=_case_binding(runtime,:CT_EM_FLUX_CAPTURE)
            values[:ct_producer_flux_capture]=_case_binding(runtime,:CT_PRODUCER_FLUX_CAPTURE)
            values[:ct_em_final_write_report]=_case_binding(runtime,:CT_EM_FINAL_WRITE_REPORT)
        else
            for key in (:ct_em_flux_capture,:ct_producer_flux_capture,:ct_em_final_write_report)
                haskey(requested_params,key) || delete!(values,key)
            end
        end
        if !em_enabled
            for key in collect(keys(values))
                if _parameter_home_module(key)===:electromagnetics && !haskey(requested_params,key)
                    delete!(values,key)
                end
            end
        end
        if !(:resistive_mhd in state.config.modules)
            for key in collect(keys(values))
                if _parameter_home_module(key)===:resistive_mhd && !haskey(requested_params,key)
                    delete!(values,key)
                end
            end
        end
        if haskey(values,:ct_dual_energy_carrier)
            raw_carrier=lowercase(strip(string(values[:ct_dual_energy_carrier])))
            values[:ct_dual_energy_carrier]=if raw_carrier in ("internal_energy","entropy","entropy_density","q")
                raw_carrier
            elseif ClassicAlgorithmValidation.carrier_is_entropy(raw_carrier)
                "entropy"
            else
                "internal_energy"
            end
        end
    end
    environment=case_snapshot_recorded_environment(state.snapshot;
        environment=_case_binding(runtime,:ENV))
    if algorithm===nothing
        # Existing metadata-only callers may not have loaded equation defaults.
        state.adopted=(parameters=values,device=_case_binding(runtime,:EFFECTIVE_DEVICE),environment=environment)
    else
        plan=algorithm
        _case_constant!(runtime,:ALGORITHM_PLAN,plan)
        state.adopted=(parameters=values,device=_case_binding(runtime,:EFFECTIVE_DEVICE),environment=environment,algorithm=plan)
    end
    return state
end

function _prepare_structured_runtime!(state)
    _require_case_phase(state,:prepare,(:created,:preparing,:prepared))
    if state.runtime!==nothing
        state.lifecycle.phase===:prepared && return state
        throw(ArgumentError("partial case runtime cannot be reused; prepare a new case object"))
    end
    borrowed_mpi=_structured_borrowed_prepare_mpi()
    _structured_prepare_local!(state,:structured_prepare_snapshot;mpi=borrowed_mpi) do
        state.snapshot===nothing && (state.snapshot=prepare_case_snapshot(state.config;project_root=state.project_root))
        state.config=state.snapshot.config
        _validate_structured_final_write_report_input!(state)
        if state.config.physics.equations==:RMHD && !state.config.parallel.enabled && borrowed_mpi!==nothing
            world=_case_binding(borrowed_mpi,:COMM_WORLD)
            _mpi_call(borrowed_mpi,:Comm_size,world)==1 ||
                throw(ArgumentError("RMHD configured execution currently supports exactly one MPI rank"))
        end
    end
    if state.config.physics.equations==:RMHD
        prepare_rmhd_case_runtime!(state)
        return _record_structured_adopted!(state)
    end
    runtime=_structured_prepare_local!(state,:structured_prepare_runtime;mpi=borrowed_mpi) do
        runtime=_new_structured_runtime(state.snapshot)
        state.runtime=runtime
        _case_constant!(runtime,:CASE_RESOURCE_REGISTRY,state.lifecycle.resources)
        _structured_case_parameters!(runtime,state)
        load_equation_config!(runtime; modules=state.config.modules)
        runtime
    end
    nblocks,nx,ny,nz=_structured_prepare_local!(state,:structured_prepare_mesh;mpi=borrowed_mpi) do
        _runtime_invoke(_write_structured_case_mesh!,runtime,state)
        _runtime_invoke(_structured_case_mesh_constants!,runtime,state)
    end
    _structured_prepare_local!(state,:structured_prepare_stack;mpi=borrowed_mpi) do
        load_structured_solver_stack!(runtime; modules=state.config.modules)
        _runtime_invoke(_validate_structured_mesh!,runtime,state)
    end
    mpi=_case_binding(runtime,:MPI)
    world=_case_binding(mpi,:COMM_WORLD)
    _mpi_call(mpi,:Finalized) && error("MPI was already finalized")
    state.owns_mpi=!_mpi_call(mpi,:Initialized)
    state.owns_mpi && _mpi_call(mpi,:Init)
    _case_local_mpi_operation!(mpi,world,:structured_process_mpi_owner;state) do
        _register_structured_process_mpi!(state,mpi)
    end
    effective_device = _case_binding(runtime, :EFFECTIVE_DEVICE)
    if effective_device in (:cuda, :rocm)
        _runtime_invoke(bind_mpi_device!, effective_device, runtime;
            environment=_case_binding(runtime, :ENV))
    end
    # Loading contracts require an available case communicator. For a case that
    # owns Init, bootstrap now precedes user extension execution; numerical types
    # still exist first, and no physical state has been initialized yet.
    _load_structured_case_extensions!(runtime,state,mpi,world)
    _prepare_structured_case_extensions!(state,mpi,world)
    _prepare_structured_initialization!(state,mpi,world)
    nranks=_mpi_call(mpi,:Comm_size,world)
    rank=_mpi_call(mpi,:Comm_rank,world)
    partitions,owners=_case_local_mpi_operation!(mpi,world,:structured_rank_layout;state) do
    !state.config.parallel.enabled && nranks!=1 && throw(ArgumentError(
        "parallel.enabled must be true for a multi-rank run"))
    layouts=state.config.structured.rank_layout
    if isempty(layouts)
        Base.include(runtime,normpath(joinpath(@__DIR__,"..","..","..","src","parallel","partition","auto_partition.jl")))
        partitions,owners=_runtime_call(runtime,:auto_partition,nx,ny,nz,nranks;
            NG=_case_binding(runtime,:NG),Ncons=_case_binding(runtime,:Ncons),Nprim=_case_binding(runtime,:Nprim),
            verbose=rank==0,gpu_vram_gb=_case_binding(runtime,:gpu_vram_gb))
    else
        length(layouts)==nblocks || throw(ArgumentError("rank_layout needs one triple per mesh block"))
        sum(prod,layouts)==nranks || throw(ArgumentError("rank_layout does not match MPI size"))
        partitions=[_runtime_invoke(_case_binding(runtime,:SVector){3,Int},layout) for layout in layouts]
        owners=vcat(0,cumsum(prod.(layouts))[1:end-1])
    end
    (partitions,owners)
    end
    _case_local_mpi_operation!(mpi,world,:structured_prepared_validation;state) do
    _case_constant!(runtime,:Block_Nprocs,partitions)
    _case_constant!(runtime,:Block_to_rank,owners)
    configuration_state=_runtime_call(runtime,:StructuredSolverState;
        world_rank=rank,comm_cart=world,Block_Nprocs=partitions)
    _runtime_call(runtime,:validate_structured_solver!,configuration_state)
    _record_structured_adopted!(state;algorithm=algorithm_plan(state.config,runtime))
    end
    return state
end

function initialize_backend_case!(::StructuredBackend,state::ConfiguredStructuredCaseState)
    return _case_operation!(state,:initialize,(:prepared,),:initializing,:ready) do
        _initialize_structured_backend_case!(state)
    end
end

function _initialize_structured_backend_case!(state)
    state.config.physics.equations==:RMHD && return initialize_rmhd_backend_case!(state)
    runtime=state.runtime
    mpi=_case_binding(runtime,:MPI)
    world=_case_binding(mpi,:COMM_WORLD)
    rank=_mpi_call(mpi,:Comm_rank,world)
    partitions=_case_binding(runtime,:Block_Nprocs)
    state.run_state=_runtime_call(runtime,:StructuredSolverState;
        world_rank=rank,comm_cart=world,Block_Nprocs=partitions)
    state.run_state.execution_owner=state.lifecycle.execution_owner
    _register_case_resource!(state.lifecycle.resources,:structured_solver,state.run_state;
        phase=:initializing,cleanup=run -> _finalize_case_numeric_state!(state,run))
    try
        _runtime_call(runtime,:initialize_structured_solver!,rank,world,partitions;run_state=state.run_state)
    catch error
        _capture_structured_case_failure!(state,error,catch_backtrace())
        rethrow()
    end
    try
        _case_local_mpi_operation!(mpi,world,:structured_effective;state) do
            if rank==0
                path=joinpath(state.project_root,state.config.output_directory,"effective_case.toml")
                adopted=state.adopted
                write_effective_case_config(path,state.snapshot.config;parameters=adopted.parameters,
                    device=adopted.device,environment=adopted.environment)
                open(joinpath(dirname(path),"algorithm_plan.toml"),"w") do io
                    TOML.print(io,algorithm_plan_document(adopted.algorithm);sorted=true)
                end
                write_initialization_record(joinpath(dirname(path),"initialization_provider.toml"),
                    prepared_initialization(state))
                println("CASE_EFFECTIVE_CONFIG path=$(abspath(path))")
            end
        end
    catch
        # Only this existing WORLD agreement can establish common completion on
        # failure. A local return from the numerical initializer cannot do so.
        failure=state.lifecycle.failure
        failure!==nothing && failure.communication===:available &&
            _communicators_completed!(state.run_state.communicator_resources)
        rethrow()
    end
    _communicators_completed!(state.run_state.communicator_resources)
    return state
end

function advance_backend_case!(::StructuredBackend,state::ConfiguredStructuredCaseState)
    _require_case_phase(state,:advance,(:ready,))
    Simflow.assert_execution_context!(state.lifecycle.execution_owner)
    return _case_operation!(state,:advance,(:ready,),:advancing,:finished) do
        _advance_structured_backend_case!(state)
    end
end

function _advance_structured_backend_case!(state)
    state.config.physics.equations==:RMHD && return advance_rmhd_backend_case!(state)
    initial_steps=state.run_state.tt
    blocks,time,steps=try
        _runtime_call(state.runtime,:advance_structured_solver!,state.run_state)
    catch error
        _capture_structured_case_failure!(state,error,catch_backtrace())
        rethrow()
    end
    outcome=run_outcome(;accepted_time=time,accepted_steps=steps,
        last_dt=steps>initial_steps ? state.run_state.current_dt : zero(time),
        final_time=_case_binding(state.runtime,:Time),max_steps=state.config.time.max_steps,
        time_limit=state.run_state.max_time_limit)
    return with_run_outcome((blocks=blocks,time=time,steps=steps,
        completed=time>=state.config.time.final_time || steps>=state.config.time.max_steps,
        runtime=state.runtime),outcome)
end

# Copy the numerical protocol's metadata, without performing communication from
# an arbitrary catch site or replacing the original exception. Task cleanup is
# supplementary evidence; it never becomes a new primary failure.
function _capture_structured_case_failure!(state,error,backtrace)
    run=state.run_state
    control=state.lifecycle
    control.primary_error===nothing || return nothing
    envelope=run.case_failure
    contexts=(:structured_task_context,:structured_rk_task_context,
        :structured_post_task_context,:structured_final_plot_task_context,
        :structured_implicit_task_context,:structured_resistive_task_context)
    for name in contexts
        context=getproperty(run,name)
        context===nothing && continue
        runtime=context.runtime
        record=runtime.failure
        record===nothing && continue
        if envelope===nothing && record.error===error
            epoch=runtime.epoch
            envelope=FailureEnvelope(record.task_id,run.world_rank,epoch.stage,nothing,
                epoch.step,error,record.backtrace)
        end
        envelope===nothing && continue
        for cleanup in runtime.cleanup_failures
            resource=Symbol("task_cleanup_",cleanup.task_id)
            any(item -> item.resource===resource && item.error===cleanup.error,
                envelope.cleanup_failures) || push!(envelope.cleanup_failures,
                CleanupFailure(resource,cleanup.error,cleanup.backtrace))
        end
    end
    envelope===nothing && (envelope=FailureEnvelope(:structured_operation,
        run.world_rank,nothing,nothing,run.tt,error,backtrace))
    control.primary_error=error
    control.failure=envelope
    return nothing
end

function finalize_backend_case!(::StructuredBackend,state::ConfiguredStructuredCaseState)
    return _case_finalize!(state) do
        _finalize_structured_backend_case!(state)
    end
end

function _finalize_structured_backend_case!(state)
    errors=CleanupFailure[]
    compute_stream = state.run_state !== nothing && state.config.physics.equations != :RMHD &&
        hasproperty(state.run_state, :compute_stream) ? state.run_state.compute_stream : nothing
    if state.runtime!==nothing && _case_isdefined(state.runtime,:gpu_sync)
        complete=_attempt_cleanup!(errors,:device_completion,() -> begin
                Simflow.assert_execution_context!(state.lifecycle.execution_owner)
                if state.config.physics.equations===:RMHD && state.config.backend.device in (:cuda,:rocm)
                    owner=state.lifecycle.execution_owner
                    if owner.domain!==nothing
                        stream=execution_stream(execution_domain(owner))
                        _runtime_call(state.runtime,:gpu_stream_sync,stream)
                    end
                    _case_isdefined(state.runtime, :gpu_comm_stream_sync) &&
                        _runtime_call(state.runtime,:gpu_comm_stream_sync)
                else
                    compute_stream !== nothing && _case_isdefined(state.runtime, :gpu_stream_sync) &&
                        _runtime_call(state.runtime,:gpu_stream_sync,compute_stream)
                    _case_isdefined(state.runtime, :gpu_comm_stream_sync) &&
                        _runtime_call(state.runtime,:gpu_comm_stream_sync)
                    _runtime_call(state.runtime,:gpu_sync)
                end
        end)
        if complete && state.lifecycle.execution_owner.transport_ledger!==nothing
            complete=_attempt_cleanup!(errors,:transport_device_completion,() -> begin
                ledger = state.lifecycle.execution_owner.transport_ledger
                compute_stream === nothing || mark_transport_synchronized!(ledger;stream=compute_stream)
                mark_transport_synchronized!(ledger;stream=:default)
            end)
        end
        state.lifecycle.device_completion=complete ? :complete : :unknown
    end
    resources=state.lifecycle.resources
    # Legacy constructed states have no registered handles. Keep their cleanup
    # behavior, while configured acquisition paths use the registry exactly once.
    if !any(entry -> entry.name===:structured_solver,resources.entries) &&
       state.run_state!==nothing && state.config.physics.equations!=:RMHD &&
       state.runtime!==nothing && _case_isdefined(state.runtime,:finalize_structured_solver!)
        _attempt_cleanup!(errors,:structured_solver,() -> _finalize_case_numeric_state!(state,state.run_state))
    end
    if !any(entry -> entry.name===:temporary_mesh,resources.entries) && state.temporary_mesh
        _attempt_cleanup!(errors,:temporary_mesh,() -> begin
            isdir(state.mesh_directory) && rm(state.mesh_directory;recursive=true)
            nothing
        end)
    end
    _throw_cleanup_failures(errors)
    return nothing
end

function _finalize_case_numeric_state!(state,run)
    finalize=_case_binding(state.runtime,:finalize_structured_solver!)
    complete=state.lifecycle.device_completion===:complete
    try
        if complete
            _runtime_invoke(finalize,run)
        else
            # A failed sync cannot authorize freeing a buffer a device may still use.
            _runtime_invoke(finalize,run;device_completed=false)
        end
    catch error
        if hasproperty(run,:cleanup_failures) && !isempty(run.cleanup_failures)
            throw(CleanupFailures(CleanupFailure[run.cleanup_failures...]))
        end
        rethrow()
    end
    owner=hasproperty(run,:communicator_resources) ? run.communicator_resources : nothing
    resources_completed=hasproperty(run,:resources_completed) ? run.resources_completed :
        (owner===nothing || all(item -> item.released,owner.entries))
    return complete && resources_completed
end

function write_backend_case!(::StructuredBackend,state::ConfiguredStructuredCaseState,result)
    _require_case_phase(state,:write,(:finished,))
    state.lifecycle.output_written && throw(ArgumentError("case final write was already invoked"))
    Simflow.assert_execution_context!(state.lifecycle.execution_owner)
    return _case_operation!(state,:write,(:finished,),:writing,:finished) do
        state.config.physics.equations==:RMHD && write_rmhd_backend_checkpoint!(state)
        if state.config.physics.equations==:RMHD && state.config.write_output
            write_rmhd_backend_fields!(state)
        end
        if _case_isdefined(state.runtime,:configured_case_diagnostics!)
            # An arbitrary extension may communicate. Its local return does not
            # authorize collective teardown; keep its completion unconfirmed.
            owner=hasproperty(state.run_state,:communicator_resources) ?
                state.run_state.communicator_resources : nothing
            owner===nothing || _communicators_in_use!(owner)
            _runtime_call(state.runtime,:configured_case_diagnostics!,result)
        end
        state.lifecycle.output_written=true
        result
    end
end
