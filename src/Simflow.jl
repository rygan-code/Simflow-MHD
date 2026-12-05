module Simflow
export RMHDAlgorithmPlan,rmhd_algorithm_plan,rmhd_algorithm_plan_document
export rmhd_capability_document,render_rmhd_capabilities

import Printf

include(joinpath(@__DIR__, "solver", "lifecycle", "runtime_bridge.jl"))
include(joinpath(@__DIR__, "core", "config", "case_config.jl"))
include(joinpath(@__DIR__, "core", "config", "algorithm_plan.jl"))
include(joinpath(@__DIR__, "core", "config", "algorithm_capabilities.jl"))
include(joinpath(@__DIR__, "core", "config", "rmhd_capability_publication.jl"))
include(joinpath(@__DIR__, "parallel", "backend", "device_selection.jl"))
include(joinpath(@__DIR__, "parallel", "backend", "mpi_device_binding.jl"))
include(joinpath(@__DIR__, "solver", "lifecycle", "run_outcome.jl"))
include(joinpath(@__DIR__, "io", "snapshot_manifest.jl"))
include(joinpath(@__DIR__, "solver", "lifecycle", "failure_records.jl"))
include(joinpath(@__DIR__, "parallel", "execution_domain.jl"))
include(joinpath(@__DIR__, "parallel", "transport_completion.jl"))
include(joinpath(@__DIR__, "mesh", "topology", "structured_cartesian_partition.jl"))
include(joinpath(@__DIR__, "core", "relativistic", "rmhd_stage_layout.jl"))
include(joinpath(@__DIR__, "parallel", "halo", "rmhd_halo_plan.jl"))
include(joinpath(@__DIR__, "solver", "lifecycle", "case_lifecycle.jl"))
include(joinpath(@__DIR__, "parallel", "mpi_failure_protocol.jl"))
include(joinpath(@__DIR__, "parallel", "communicator_resources.jl"))
include(joinpath(@__DIR__, "solver", "lifecycle", "case_hook_contracts.jl"))
include(joinpath(@__DIR__, "solver", "lifecycle", "initialization_providers.jl"))
include(joinpath(@__DIR__, "solver", "lifecycle", "case_extension_registry.jl"))
include(joinpath(@__DIR__, "solver", "lifecycle", "case_initialization_adapters.jl"))
include(joinpath(@__DIR__, "solver", "lifecycle", "case_extension_adapters.jl"))
include(joinpath(@__DIR__, "solver", "lifecycle", "backend_interface.jl"))
include(joinpath(@__DIR__, "solver", "resources", "structured_state_interface.jl"))
include(joinpath(@__DIR__, "solver", "resources", "structured_step_interface.jl"))
include(joinpath(@__DIR__, "solver", "runtime", "structured_observer_events.jl"))
include(joinpath(@__DIR__, "solver", "runtime", "structured_observer_payloads.jl"))
include(joinpath(@__DIR__, "solver", "lifecycle", "structured_backend_lifecycle.jl"))
include(joinpath(@__DIR__, "solver", "lifecycle", "configured_execution.jl"))
include(joinpath(@__DIR__, "solver", "lifecycle", "relativistic_loader.jl"))
include(joinpath(@__DIR__, "solver", "lifecycle", "rmhd_backend_lifecycle.jl"))

export CaseConfig,ParallelCaseConfig,CheckpointCaseConfig,load_case_config,validate_case_config
export SolverModuleSpec,solver_module_catalog,solver_module_spec,expand_module_dependencies
export infer_case_modules,resolve_case_modules,validate_module_graph,validate_case_modules
export solver_modules_document,render_solver_modules
export desktop_contract_document,render_desktop_contract
export default_module_control_document,split_case_directory_documents,merge_case_directory_documents
export load_case_directory,save_case_directory
export AlgorithmPlan,algorithm_plan,algorithm_plan_document,configured_algorithm_plan
export algorithm_capability_document,render_algorithm_capabilities
export case_config_document,write_effective_case_config
export resolve_requested_device,activate_requested_device!
export load_backend_api!,load_equation_config!
export load_structured_solver_stack!,load_unstructured_solver_stack!
export load_relativistic_solver_stack!,load_relativistic_flux_adapter!
export load_relativistic_stage_adapter!
export RMHDDeviceLayout,load_rmhd_device_workspace_adapter!,load_rmhd_device_recovery_adapter!
export load_rmhd_device_stage_adapter!,load_rmhd_device_partition_adapter!
export load_rmhd_cuda_workspace_adapter!,load_rmhd_cuda_recovery_adapter!
export load_rmhd_rocm_workspace_adapter!,load_rmhd_rocm_recovery_adapter!
export load_rmhd_rocm_stage_adapter!
export load_rmhd_rocm_partition_adapter!
export load_rmhd_cuda_stage_adapter!,load_rmhd_cuda_partition_adapter!
export case_config_from_document,run_case!,run_case_cli,StructuredCaseConfig
export RunOutcome,run_outcome,with_run_outcome
export SnapshotManifest,SnapshotRecoveryContract,SnapshotRecoveryPlan
export snapshot_manifest_document,assess_snapshot_recovery
export CaseLifecycle,case_phase,case_lifecycle
export ExecutionDevice,ExecutionDomain,ExecutionDomainOwner
export execution_domain,execution_device,execution_stream,execution_communicator
export execution_communicator_owner,execution_owned_ranges
export acquire_case_resource!
export declare_case_hook!
export InitializationRegistry, PreparedInitializationRegistry, CellRegion, CellInitializer
export InitializerContext, register_region!, register_initializer!, freeze_initialization_registry!
export select_region, prepared_initialization, initialization_manifest
export CaseExtensionBuilder, PreparedCaseExtensions, register_case_extension!
export register_case_boundary!, freeze_case_extensions!, case_extension_manifest
export PreparedCaseSnapshot,copy_case_config,prepare_case_snapshot
export case_snapshot_environment,case_snapshot_parameters,case_snapshot_recorded_environment
export prepare_case,initialize_backend_case!,advance_backend_case!,write_backend_case!,finalize_backend_case!,StructuredBackend,UnstructuredBackend

const _loaded_stacks=WeakKeyDict{Module,Set{Symbol}}()

function _load_once!(target::Module,key::Symbol,paths)
    loaded=get!(_loaded_stacks,target,Set{Symbol}())
    key in loaded && return target
    for path in paths
        Base.include(target,path)
    end
    push!(loaded,key)
    return target
end

function load_backend_api!(target::Module=Main)
    return _load_once!(target,:backend_api,(
        joinpath(@__DIR__, "solver", "lifecycle", "backend_interface.jl"),
    ))
end

function load_equation_config!(target::Module=Main; modules=nothing)
    _ensure_compatible_module_stack!(target, modules)
    _bind_module_flags!(target, modules)
    return _load_once!(target,:equation_config,(
        joinpath(@__DIR__, "core", "config", "equation_config.jl"),
    ))
end

function _bind_module_flags!(target::Module, modules)
    modules === nothing && return target
    modset = Set(Symbol(m) for m in modules)
    bindings = (
        :ENABLED_SOLVER_MODULES => Tuple(Symbol(m) for m in modules),
        :ENABLE_HYDRO_MODULE => :hydro in modset,
        :ENABLE_VISCOUS_MODULE => :viscous_turbulence in modset,
        :ENABLE_EM_MODULE => :electromagnetics in modset,
        :ENABLE_RESISTIVE_MODULE => :resistive_mhd in modset,
        :ENABLE_RMHD_MODULE => :relativistic_mhd in modset,
        :ENABLE_IMPLICIT_MODULE => :implicit_solver in modset,
        :ENABLE_FLOW_CONTROL_MODULE => :flow_control_sources in modset,
        :ENABLE_DIAGNOSTICS_MODULE => :diagnostics_monitors in modset,
    )
    for (name, value) in bindings
        _runtime_isdefined(target, name) ||
            Base.eval(target, :(const $name = $(QuoteNode(value))))
    end
    return target
end

function _ensure_compatible_module_stack!(target::Module, modules)
    loaded = get(_loaded_stacks, target, nothing)
    loaded === nothing && return nothing
    any(k -> k in loaded, (:equation_config, :structured_solver, :unstructured_solver)) || return nothing
    requested = modules === nothing ? nothing : Tuple(Symbol(m) for m in modules)
    existing = _runtime_get(target, :ENABLED_SOLVER_MODULES, nothing)
    requested == existing || throw(ArgumentError(
        "cannot reload solver stack into $target with conflicting modules=$requested (already loaded with $existing)"))
    return nothing
end

_ensure_compatible_module_stack!(target::Module, ::Symbol, modules) =
    _ensure_compatible_module_stack!(target, modules)

function load_structured_solver_stack!(target::Module=Main; modules=nothing)
    _ensure_compatible_module_stack!(target, modules)
    _bind_module_flags!(target, modules)
    load_backend_api!(target)
    load_equation_config!(target; modules=modules)
    return _load_once!(target,:structured_solver,(
        joinpath(@__DIR__, "solver", "lifecycle", "structured_solver.jl"),
    ))
end

function load_unstructured_solver_stack!(target::Module=Main; modules=nothing)
    _ensure_compatible_module_stack!(target, modules)
    _bind_module_flags!(target, modules)
    load_backend_api!(target)
    modset = modules === nothing ? nothing : Set(Symbol(m) for m in modules)
    em_enabled = modset === nothing || (:electromagnetics in modset)
    visc_enabled = modset === nothing || (:viscous_turbulence in modset) || (:resistive_mhd in modset)
    paths = String[
        joinpath(@__DIR__, "parallel", "backend", "gpu_backend.jl"),
        joinpath(@__DIR__, "physics", "boundary_conditions", "boundary_types.jl"),
        joinpath(@__DIR__, "physics", "equations", "euler_flux.jl"),
    ]
    em_enabled && push!(paths, joinpath(@__DIR__, "physics", "equations", "mhd_flux.jl"))
    push!(paths,
        joinpath(@__DIR__, "mesh", "unstructured", "unstructured_mesh.jl"),
        joinpath(@__DIR__, "parallel", "partition", "unstructured_partition.jl"),
    )
    em_enabled && push!(paths, joinpath(@__DIR__, "numerics", "ct", "magnetic", "unstructured_ct.jl"))
    push!(paths,
        joinpath(@__DIR__, "numerics", "reconstruction", "unstructured_reconstruction.jl"),
        joinpath(@__DIR__, "numerics", "operators", "unstructured_divergence.jl"),
        joinpath(@__DIR__, "physics", "boundary_conditions", "unstructured_boundary.jl"),
        joinpath(@__DIR__, "numerics", "operators", "unstructured_gradients.jl"),
        joinpath(@__DIR__, "parallel", "halo", "unstructured_mpi.jl"),
    )
    visc_enabled && push!(paths, joinpath(@__DIR__, "numerics", "fluxes", "unstructured_viscous_flux.jl"))
    push!(paths,
        joinpath(@__DIR__,"io","unstructured_io.jl"),
        joinpath(@__DIR__, "solver", "lifecycle", "unstructured_rk3_solver.jl"),
        joinpath(@__DIR__, "io", "checkpoint_manager.jl"),
        joinpath(@__DIR__, "io", "unstructured_snapshot.jl"),
        joinpath(@__DIR__, "solver", "lifecycle", "unstructured_backend_lifecycle.jl"),
    )
    return _load_once!(target,:unstructured_solver,Tuple(paths))
end

end
