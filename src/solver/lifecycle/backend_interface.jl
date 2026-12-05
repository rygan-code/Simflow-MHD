if !isdefined(@__MODULE__, :Simflow)
    import Simflow
end
if !isdefined(@__MODULE__, :RunOutcome)
    import .Simflow: RunOutcome
end
if !isdefined(@__MODULE__, :run_outcome)
    import .Simflow: run_outcome
end
if !isdefined(@__MODULE__, :with_run_outcome)
    import .Simflow: with_run_outcome
end
for lifecycle_binding in (:CaseLifecycle,:AbstractConfiguredUnstructuredCaseState,:case_phase,:case_lifecycle,:_require_case_phase,
                          :_case_operation!,:_case_finalize!,:_mark_case_failed!,:_finalize_after_failure!,
                          :FailureEnvelope,:CleanupFailure,:CleanupFailures,:CaseResourceRegistry,
                          :_attempt_cleanup!,:_throw_cleanup_failures,:_register_case_resource!,
                          :_cleanup_case_resources!,:MPIFailureAdapter,:MPIFailureDomain,
                          :_mpi_local_agreement!,:_complete_mpi_overlap!,
                          :_case_local_mpi_operation!)
    if !isdefined(@__MODULE__,lifecycle_binding)
        @eval import .Simflow: $lifecycle_binding
    end
end

abstract type AbstractSpatialBackend end

struct StructuredBackend <: AbstractSpatialBackend end
struct UnstructuredBackend <: AbstractSpatialBackend end

function select_spatial_backend(mesh_type::Symbol)
    mesh_type == :structured && return StructuredBackend()
    mesh_type == :unstructured && return UnstructuredBackend()
    throw(ArgumentError(
        "mesh_type must be :structured or :unstructured, got $mesh_type",
    ))
end

spatial_backend_name(::StructuredBackend) = :structured
spatial_backend_name(::UnstructuredBackend) = :unstructured

function run_solver_backend!(::StructuredBackend, args...; kwargs...)
    return time_step(args...; kwargs...)
end

function run_solver_backend!(::UnstructuredBackend, args...; kwargs...)
    return unstruct_time_step(args...; kwargs...)
end

function prepare_backend_case end
function validate_backend_case! end
initialize_backend_case!(backend,state)=state
function advance_backend_case! end
write_backend_case!(backend,state,result)=result
finalize_backend_case!(backend,state)=nothing

function run_backend_case!(backend::AbstractSpatialBackend,config;
                           project_root::AbstractString,
                           validate_only::Bool=false)
    state=prepare_backend_case(backend,config,project_root)
    primary_failure=false
    try
        validate_backend_case!(backend,state)
        validate_only && return (validated=true,state=state)
        initialize_backend_case!(backend,state)
        result=advance_backend_case!(backend,state)
        write_backend_case!(backend,state,result)
        return result
    catch error
        primary_failure=true
        _finalize_after_failure!(() -> finalize_backend_case!(backend,state),state,error)
        rethrow()
    finally
        primary_failure || finalize_backend_case!(backend,state)
    end
end
