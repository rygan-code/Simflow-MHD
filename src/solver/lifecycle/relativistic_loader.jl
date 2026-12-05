"""
    load_relativistic_solver_stack!(target::Module=Main)

Load the experimental relativistic physics and CPU reference solvers into
`target.RelativisticHydro` once. This does not select a case equation system,
load the structured backend, or change classic MHD globals or units.
"""
function load_relativistic_solver_stack!(target::Module=Main)
    _load_relativistic_core!(target)
    hydro=_runtime_binding(target,:RelativisticHydro)
    _runtime_isdefined(hydro,:evolve_reference_2d) && return target
    _load_once!(hydro,:relativistic_reference,(
        joinpath(@__DIR__,"..","..","relativistic_reference_stack.jl"),
    ))
    return target
end

function _load_relativistic_core!(target::Module)
    _runtime_isdefined(target,:RelativisticHydro) && return target
    return _load_once!(target,:relativistic_core,(
        joinpath(@__DIR__,"..","..","RelativisticHydroCore.jl"),
    ))
end

"""
    load_relativistic_flux_adapter!(target::Module=Main)

Load RMHD face-flux adapters using the target module's existing MHD flux
bookkeeping types and CT geometry. No classic case equation is selected or changed.
"""
function load_relativistic_flux_adapter!(target::Module=Main)
    _load_relativistic_core!(target)
    return _load_once!(target,:relativistic_flux_adapter,(
        joinpath(@__DIR__,"..","..","numerics","fluxes","relativistic_flux_adapter.jl"),
    ))
end

"""
    load_relativistic_stage_adapter!(target::Module=Main)

Load the CPU RMHD stage adapter into a runtime with the existing CPU backend,
NG and STRUCTURED_FLUX_TANGENTIAL_HALO already configured. This does not
register a case equation, initialize MPI, or enable a GPU recovery fallback.
"""
function load_relativistic_stage_adapter!(target::Module=Main)
    _runtime_isdefined(target,:USE_CPU) && _runtime_binding(target,:USE_CPU) === true &&
        _runtime_isdefined(target,Symbol("@gpu_launch")) ||
        throw(ArgumentError("RMHD stage adapter currently requires an initialized CPU backend"))
    return _load_relativistic_stage_common!(target)
end

function _load_relativistic_stage_common!(target::Module)
    for name in (:NG,:STRUCTURED_FLUX_TANGENTIAL_HALO)
        _runtime_isdefined(target,name) && _runtime_binding(target,name) isa Integer &&
            _runtime_binding(target,name) >= 0 ||
            throw(ArgumentError("RMHD stage adapter requires a nonnegative $name"))
    end
    load_relativistic_flux_adapter!(target)
    return _load_once!(target,:relativistic_stage_adapter,(
        joinpath(@__DIR__,"relativistic_stage_stack.jl"),
    ))
end

"""Load the CPU RMHD partition checkpoint adapter into a prepared stage runtime."""
function load_rmhd_partition_snapshot_adapter!(target::Module=Main)
    load_relativistic_stage_adapter!(target)
    return _load_once!(target,:rmhd_partition_snapshot_adapter,(
        joinpath(@__DIR__,"rmhd_partition_snapshot_stack.jl"),
    ))
end

function _assert_rmhd_device_active(target::Module,mode::Symbol)
    if mode===:cuda
        _runtime_isdefined(target,:USE_CUDA) && _runtime_binding(target,:USE_CUDA)===true &&
            _runtime_isdefined(target,:gpu_execution_context_identity) ||
            throw(ArgumentError("RMHD device storage requires an explicitly activated CUDA backend"))
    elseif mode===:rocm
        enabled=_runtime_isdefined(target,:USE_ROCM) &&
            _runtime_binding(target,:USE_ROCM)===true
        for other in (:USE_CUDA,:USE_CPU)
            enabled &= !(_runtime_isdefined(target,other) &&
                _runtime_binding(target,other)===true)
        end
        enabled && _runtime_isdefined(target,:gpu_execution_context_identity) ||
            throw(ArgumentError("RMHD device storage requires an explicitly activated ROCm backend"))
    elseif mode===:device
        cuda=_runtime_isdefined(target,:USE_CUDA) && _runtime_binding(target,:USE_CUDA)===true
        rocm=_runtime_isdefined(target,:USE_ROCM) && _runtime_binding(target,:USE_ROCM)===true
        cpu=_runtime_isdefined(target,:USE_CPU) && _runtime_binding(target,:USE_CPU)===true
        (xor(cuda,rocm) && !cpu && _runtime_isdefined(target,:gpu_execution_context_identity)) ||
            throw(ArgumentError("RMHD device storage requires one explicitly activated CUDA or ROCm backend"))
    end
    return nothing
end

"""Load backend-agnostic RMHD device workspace into an explicitly activated GPU runtime."""
function load_rmhd_device_workspace_adapter!(target::Module=Main)
    _assert_rmhd_device_active(target,:device)
    return _load_once!(target,:rmhd_device_workspace_adapter,(
        joinpath(@__DIR__,"..","..","parallel","backend","rmhd_device_workspace.jl"),
    ))
end

"""Load backend-agnostic bounded RMHD recovery into an active GPU workspace runtime."""
function load_rmhd_device_recovery_adapter!(target::Module=Main)
    load_rmhd_device_workspace_adapter!(target)
    load_relativistic_flux_adapter!(target)
    numeric=joinpath(@__DIR__,"..","..","numerics","ct","magnetic")
    return _load_once!(target,:rmhd_device_recovery_adapter,(
        joinpath(numeric,"ct_cell_lsq_geometry.jl"),
        joinpath(numeric,"rmhd_cell_magnetic.jl"),
        joinpath(@__DIR__,"..","runtime","rmhd_device_recovery.jl"),
    ))
end

"""Load backend-agnostic WORLD1 RMHD stage path into an active GPU runtime."""
function load_rmhd_device_stage_adapter!(target::Module=Main)
    load_rmhd_device_recovery_adapter!(target)
    _load_relativistic_stage_common!(target)
    return _load_once!(target,:rmhd_device_stage_adapter,(
        joinpath(@__DIR__,"..","..","numerics","fluxes","rmhd_device_transport.jl"),
        joinpath(@__DIR__,"..","..","numerics","fluxes","rmhd_device_weno5_transport.jl"),
        joinpath(@__DIR__,"..","runtime","rmhd_device_step.jl"),
        joinpath(@__DIR__,"..","..","numerics","fluxes","rmhd_device_curvilinear_transport.jl"),
    ))
end

"""Load backend-agnostic RMHD halo and same-partition snapshot adapters in an active GPU runtime."""
function load_rmhd_device_partition_adapter!(target::Module=Main)
    load_rmhd_device_stage_adapter!(target)
    return _load_once!(target,:rmhd_device_partition_adapter,(
        joinpath(@__DIR__,"..","..","parallel","halo","rmhd_device_halo.jl"),
        joinpath(@__DIR__,"rmhd_partition_snapshot_stack.jl"),
        joinpath(@__DIR__,"..","runtime","rmhd_device_partition_snapshot.jl"),
    ))
end

"""Load the RMHD CUDA storage adapter into an explicitly activated CUDA runtime."""
function load_rmhd_cuda_workspace_adapter!(target::Module=Main)
    _assert_rmhd_device_active(target,:cuda)
    return load_rmhd_device_workspace_adapter!(target)
end

"""Load bounded RMHD CUDA primitive recovery into the device workspace runtime."""
function load_rmhd_cuda_recovery_adapter!(target::Module=Main)
    _assert_rmhd_device_active(target,:cuda)
    return load_rmhd_device_recovery_adapter!(target)
end

"""Load the CUDA WORLD1 stage path and the shared scalar RMHD operators."""
function load_rmhd_cuda_stage_adapter!(target::Module=Main)
    _assert_rmhd_device_active(target,:cuda)
    return load_rmhd_device_stage_adapter!(target)
end

"""Load CUDA RMHD halo and same-partition snapshot adapters in an active runtime."""
function load_rmhd_cuda_partition_adapter!(target::Module=Main)
    _assert_rmhd_device_active(target,:cuda)
    return load_rmhd_device_partition_adapter!(target)
end

"""Load RMHD ROCm storage only in an explicitly activated ROCm runtime."""
function load_rmhd_rocm_workspace_adapter!(target::Module=Main)
    _assert_rmhd_device_active(target,:rocm)
    return load_rmhd_device_workspace_adapter!(target)
end

"""Load bounded strict RMHD recovery into an explicitly active ROCm workspace runtime."""
function load_rmhd_rocm_recovery_adapter!(target::Module=Main)
    _assert_rmhd_device_active(target,:rocm)
    return load_rmhd_device_recovery_adapter!(target)
end

"""Load the WORLD1 ROCm full-stage path using the original shared scalar operators."""
function load_rmhd_rocm_stage_adapter!(target::Module=Main)
    _assert_rmhd_device_active(target,:rocm)
    return load_rmhd_device_stage_adapter!(target)
end

"""Load ROCm halo and same-partition snapshot adapters in an active runtime."""
function load_rmhd_rocm_partition_adapter!(target::Module=Main)
    _assert_rmhd_device_active(target,:rocm)
    return load_rmhd_device_partition_adapter!(target)
end
