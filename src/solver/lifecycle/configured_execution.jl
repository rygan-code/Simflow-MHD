# Public configured execution. Executables parse arguments; backends receive
# case data and never inspect or mutate process-global ARGS.

function prepare_case(config::CaseConfig;project_root::AbstractString=pwd())
    validate_case_config(config)
    config.backend.mesh_type==:unstructured && return _prepare_unstructured_case(config,project_root)
    state=prepare_backend_case(StructuredBackend(),config,project_root)
    try
        validate_backend_case!(StructuredBackend(),state)
        prepare_structured_runtime!(state)
    catch error
        _finalize_after_failure!(() -> finalize_backend_case!(StructuredBackend(),state),state,error)
        rethrow()
    end
    return state
end

function run_case!(config::CaseConfig;project_root::AbstractString=pwd(),validate_only::Bool=false)
    validate_case_config(config)
    if config.backend.mesh_type==:structured
        return run_backend_case!(StructuredBackend(),config;
            project_root=project_root,validate_only=validate_only)
    end
    snapshot=prepare_case_snapshot(config;project_root)
    runtime=_new_unstructured_runtime(snapshot)
    return _runtime_call(runtime,:run_backend_case!,
        _runtime_call(runtime,:UnstructuredBackend),snapshot;
        project_root=snapshot.project_root,validate_only=validate_only)
end

function _new_unstructured_runtime(snapshot::PreparedCaseSnapshot)
    config=snapshot.config
    runtime=_new_structured_runtime(snapshot)
    # Unstructured U carries all MHD components, also with edge CT enabled.
    for (name,value) in (
        :FT=>Float64,:equation_type=>config.physics.equations,
        :Ncons=>(config.physics.equations==:MHD ? 9 : 5),
        :Nprim=>(config.physics.equations==:MHD ? 10 : 6),
        :Nhydro=>(config.physics.equations==:MHD ? 9 : 5),
        :γ=>config.physics.gamma,:Rg=>config.physics.gas_constant,
        :Pr=>config.physics.prandtl,:Tw=>config.physics.wall_temperature,
        :viscous=>config.physics.viscous,:resistive=>config.physics.resistive,
        :η_mhd=>config.physics.resistivity,:ct_mode=>config.physics.ct,
        :density_floor=>config.numerics.density_floor,:pressure_floor=>config.numerics.pressure_floor,
        :cr_glm=>0.18,:write_effective_case_config=>write_effective_case_config,
    )
        _case_constant!(runtime,name,value)
    end
    if config.physics.sutherland_constant!==nothing
        _case_constant!(runtime,:C_s,config.physics.sutherland_constant)
        _case_constant!(runtime,:T_s,config.physics.sutherland_temperature)
    end
    if config.physics.viscous
        _case_constant!(runtime,:Cp,config.physics.gamma*config.physics.gas_constant/(config.physics.gamma-1))
    end
    load_unstructured_solver_stack!(runtime; modules=config.modules)
    return runtime
end

function _prepare_structured_unstructured_backend_call end

function _prepare_unstructured_case(config,project_root)
    snapshot=prepare_case_snapshot(config;project_root)
    runtime=_new_unstructured_runtime(snapshot)
    backend=_runtime_call(runtime,:UnstructuredBackend)
    state=_runtime_call(runtime,:prepare_backend_case,backend,snapshot,snapshot.project_root)
    try
        _runtime_call(runtime,:validate_backend_case!,backend,state)
    catch error
        _finalize_after_failure!(() -> _runtime_call(runtime,:finalize_backend_case!,backend,state),state,error)
        rethrow()
    end
    return state
end

function _configured_unstructured_operation(name,state::AbstractConfiguredUnstructuredCaseState,args...;kwargs...)
    runtime=parentmodule(typeof(state))
    backend=_runtime_call(runtime,:UnstructuredBackend)
    return _runtime_call(runtime,name,backend,state,args...;kwargs...)
end

# The public backend and each include-built runtime have distinct method
# families. Bridge only the configured-state contract, never an arbitrary Any.
validate_backend_case!(::UnstructuredBackend,state::AbstractConfiguredUnstructuredCaseState) =
    _configured_unstructured_operation(:validate_backend_case!,state)
initialize_backend_case!(::UnstructuredBackend,state::AbstractConfiguredUnstructuredCaseState) =
    _configured_unstructured_operation(:initialize_backend_case!,state)
advance_backend_case!(::UnstructuredBackend,state::AbstractConfiguredUnstructuredCaseState;kwargs...) =
    _configured_unstructured_operation(:advance_backend_case!,state;kwargs...)
write_backend_case!(::UnstructuredBackend,state::AbstractConfiguredUnstructuredCaseState,result) =
    _configured_unstructured_operation(:write_backend_case!,state,result)
finalize_backend_case!(::UnstructuredBackend,state::AbstractConfiguredUnstructuredCaseState) =
    _configured_unstructured_operation(:finalize_backend_case!,state)

_wrong_unstructured_backend() = throw(ArgumentError("configured unstructured state requires Simflow.UnstructuredBackend"))
validate_backend_case!(backend,state::AbstractConfiguredUnstructuredCaseState) = _wrong_unstructured_backend()
initialize_backend_case!(backend,state::AbstractConfiguredUnstructuredCaseState) = _wrong_unstructured_backend()
advance_backend_case!(backend,state::AbstractConfiguredUnstructuredCaseState;kwargs...) = _wrong_unstructured_backend()
write_backend_case!(backend,state::AbstractConfiguredUnstructuredCaseState,result) = _wrong_unstructured_backend()
finalize_backend_case!(backend,state::AbstractConfiguredUnstructuredCaseState) = _wrong_unstructured_backend()

# Parsing is a cold configuration boundary, separate from runtime preparation.
function _parse_case_cli(arguments::AbstractVector{<:AbstractString})
    isempty(arguments) && throw(ArgumentError(
        "usage: run_case.jl <case_dir> [--validate-only] [--set section.key=value]"))
    _raw_target = abspath(arguments[1])
    isdir(_raw_target) || throw(ArgumentError(
        "case target must be a case directory containing case.toml, got: $(arguments[1])"))
    _cli_overrides = Pair{String,String}[]
    validate_only=false
    index=2
    while index<=length(arguments)
        argument=arguments[index]
        if argument=="--validate-only"
            validate_only=true
        elseif argument=="--set"
            index+=1
            index<=length(arguments) || throw(ArgumentError("--set requires section.key=value"))
            pair=split(arguments[index],'=';limit=2)
            length(pair)==2 || throw(ArgumentError("--set requires section.key=value"))
            push!(_cli_overrides, String(pair[1]) => String(pair[2]))
        else
            throw(ArgumentError("unknown argument: $argument"))
        end
        index+=1
    end
    _loaded = load_case_directory_document(_raw_target; overrides=_cli_overrides)
    config = validate_case_config(case_config_from_document(_loaded.document;
        default_name=basename(normpath(_loaded.directory))))
    return (config=config,validate_only=validate_only)
end

function run_case_cli(arguments::AbstractVector{<:AbstractString};project_root::AbstractString=pwd())
    !isempty(arguments) && first(arguments)=="--rmhd-capabilities" && return _run_rmhd_capability_cli(arguments)
    !isempty(arguments) && first(arguments)=="--modules" && return _run_solver_modules_cli(arguments)
    !isempty(arguments) && first(arguments)=="--capabilities" && return _run_algorithm_capability_cli(arguments)
    config,validate_only=_parse_case_cli(arguments)
    result=run_case!(config;project_root=project_root,validate_only=validate_only)
    if validate_only
        println("CASE_CONFIG_VALID name=$(config.name) backend=$(config.backend.mesh_type) modules=$(join(config.modules, ",")) explicit_modules=$(config.explicit_modules)")
    else
        println("CASE_STOP name=$(config.name) stop_reason=$(result.stop_reason) reached_final_time=$(result.reached_final_time) accepted_steps=$(result.accepted_steps) accepted_time=$(result.accepted_time) last_dt=$(result.last_dt)")
        # Keep the desktop-compatible legacy line: it means the command returned
        # normally. Goal completion is reported by CASE_STOP/reached_final_time.
        println("CASE_COMPLETE name=$(config.name) steps=$(result.steps) time=$(result.time)")
    end
    return result
end
