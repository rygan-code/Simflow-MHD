const _RMHD_DEV_MODE = (@isdefined(USE_CUDA) && USE_CUDA) ? :cuda :
    ((@isdefined(USE_ROCM) ? USE_ROCM : @isdefined(AMDGPU)) ? :rocm : :cpu)
const _RMHD_DEV_LABEL = _RMHD_DEV_MODE === :cuda ? "CUDA" :
    (_RMHD_DEV_MODE === :rocm ? "ROCm" : "CPU")

@inline function _rmhd_dev_array_base()
    @static if _RMHD_DEV_MODE === :cuda
        return CUDA.CuArray
    elseif _RMHD_DEV_MODE === :rocm
        return AMDGPU.ROCArray
    else
        return Array
    end
end

@inline function _rmhd_dev_event_type()
    @static if _RMHD_DEV_MODE === :cuda
        return CUDA.CuEvent
    elseif _RMHD_DEV_MODE === :rocm
        return AMDGPU.HIP.HIPEvent
    else
        return Any
    end
end

@inline function _rmhd_dev_alloc(::Type{T}, dims) where {T}
    @static if _RMHD_DEV_MODE === :cuda
        return CUDA.CuArray{T}(undef, dims)
    elseif _RMHD_DEV_MODE === :rocm
        return AMDGPU.ROCArray{T}(undef, dims)
    else
        return Array{T}(undef, dims)
    end
end

@inline function _rmhd_dev_check_functional!()
    @static if _RMHD_DEV_MODE === :rocm
        AMDGPU.functional() || throw(ArgumentError("RMHD ROCm workspace requires a functional native AMDGPU runtime"))
    end
    return nothing
end

@inline function _rmhd_dev_device()
    @static if _RMHD_DEV_MODE === :cuda
        return CUDA.device()
    elseif _RMHD_DEV_MODE === :rocm
        return AMDGPU.device()
    else
        return gpu_device_id()
    end
end

@inline function _rmhd_dev_array_device(array)
    @static if _RMHD_DEV_MODE === :cuda
        return CUDA.device(array)
    elseif _RMHD_DEV_MODE === :rocm
        return AMDGPU.device(array)
    else
        return gpu_array_device(array)
    end
end

@inline function _rmhd_dev_stream()
    @static if _RMHD_DEV_MODE === :cuda
        return CUDA.stream()
    elseif _RMHD_DEV_MODE === :rocm
        return AMDGPU.stream()
    else
        return gpu_stream()
    end
end

@inline function _rmhd_dev_stream_sync!()
    @static if _RMHD_DEV_MODE === :cuda
        CUDA.synchronize(CUDA.stream())
    elseif _RMHD_DEV_MODE === :rocm
        AMDGPU.synchronize(AMDGPU.stream())
    else
        gpu_sync()
    end
    return nothing
end

@inline function _rmhd_dev_unsafe_free!(array)
    @static if _RMHD_DEV_MODE === :cuda
        CUDA.unsafe_free!(array)
    elseif _RMHD_DEV_MODE === :rocm
        AMDGPU.unsafe_free!(array)
    else
        gpu_unsafe_free!(array)
    end
    return nothing
end

@inline function _rmhd_dev_event_create()
    @static if _RMHD_DEV_MODE === :cuda
        return CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING)
    elseif _RMHD_DEV_MODE === :rocm
        return AMDGPU.HIP.HIPEvent(AMDGPU.stream(); do_record=false)
    else
        return gpu_event_create()
    end
end

@inline function _rmhd_dev_event_fence!(event)
    @static if _RMHD_DEV_MODE === :cuda
        CUDA.record(event, CUDA.stream())
        CUDA.synchronize(event)
    elseif _RMHD_DEV_MODE === :rocm
        gpu_event_record!(event)
        AMDGPU.HIP.synchronize(event)
    else
        gpu_event_record!(event)
        gpu_event_sync!(event)
    end
    return nothing
end

@inline function _rmhd_dev_op(suffix::Symbol)
    @static if _RMHD_DEV_MODE === :cuda
        return Symbol(:rmhd_cuda_, suffix)
    elseif _RMHD_DEV_MODE === :rocm
        return Symbol(:rmhd_rocm_, suffix)
    else
        return Symbol(:rmhd_device_, suffix)
    end
end

@inline function _rmhd_dev_op(lane::Symbol, suffix::Symbol)
    @static if _RMHD_DEV_MODE === :cuda
        return Symbol(:rmhd_cuda_, lane, suffix)
    elseif _RMHD_DEV_MODE === :rocm
        return Symbol(:rmhd_rocm_, lane, suffix)
    else
        return Symbol(:rmhd_device_, lane, suffix)
    end
end

struct RMHDDeviceState{A4,A3}
    U::A4
    primitive::A4
    faces::NTuple{3,A3}
end
const RMHDROCmDeviceState = RMHDDeviceState

struct RMHDDeviceWorkspaceBinding{L,C,P} <: Simflow.AbstractExecutionDomainBinding
    layout::L
    communicator::C
    global_owned::P
end
const RMHDCUDAWorkspaceBinding = RMHDDeviceWorkspaceBinding
const RMHDROCmWorkspaceBinding = RMHDDeviceWorkspaceBinding

Simflow._execution_context_identity(::RMHDDeviceWorkspaceBinding) = gpu_execution_context_identity()
Simflow._execution_stream(::RMHDDeviceWorkspaceBinding) = _rmhd_dev_stream()
Simflow._execution_communicator_owner(::RMHDDeviceWorkspaceBinding) = nothing
function Simflow._execution_communicator(binding::RMHDDeviceWorkspaceBinding;role=:case,block=nothing)
    role===:case && block===nothing && binding.communicator!==nothing && return binding.communicator
    throw(ArgumentError("unavailable RMHD $_RMHD_DEV_LABEL communicator role=$role block=$block"))
end
function Simflow._execution_owned_ranges(binding::RMHDDeviceWorkspaceBinding)
    layout=binding.layout
    ghost=Int(layout.ghost)
    cells=Int.(layout.cells)
    ranges=(cells=map(n -> ghost+1:ghost+n,cells),local_cells=map(n -> 1:n,Simflow._rmhd_padded_cells(cells,ghost)),
        ghost_width=ghost,faces=:local_padded_phi,edges=:local_stage_emf)
    return binding.global_owned===nothing ? ranges : merge(ranges,(global_cells=binding.global_owned,
        faces=:cartesian_owner,edges=:cartesian_owner))
end

mutable struct RMHDDeviceWorkspaceLease{A,E}
    owner::Simflow.ExecutionDomainOwner
    allocations::Vector{A}
    events::Vector{E}
    live::Bool
end
const RMHDCUDAWorkspaceLease = RMHDDeviceWorkspaceLease
const RMHDROCmWorkspaceLease = RMHDDeviceWorkspaceLease

mutable struct RMHDDeviceWorkspace{L,S,G,F,E,LL}
    layout::L
    state::S
    base::S
    candidate::S
    geometry::G
    fluxes::F
    edges::E
    lease::LL
end
const RMHDCUDAWorkspace = RMHDDeviceWorkspace
const RMHDROCmWorkspace = RMHDDeviceWorkspace

function _rmhd_release_device_workspace!(lease)
    owner=lease.owner
    Simflow.assert_transport_owner_reusable!(owner;context=_rmhd_dev_op(:workspace_close))
    ledger=owner.transport_ledger
    (ledger===nothing || isempty(ledger.active)) || throw(ArgumentError("RMHD $_RMHD_DEV_LABEL workspace has outstanding transport"))
    _rmhd_dev_stream_sync!()
    while !isempty(lease.events)
        event = pop!(lease.events)
        finalize(event)
    end
    while !isempty(lease.allocations)
        allocation = pop!(lease.allocations)
        _rmhd_dev_unsafe_free!(allocation)
    end
    lease.live=false
    return nothing
end
const _rmhd_release_cuda_workspace! = _rmhd_release_device_workspace!
const _rmhd_release_rocm_workspace! = _rmhd_release_device_workspace!

function _rmhd_device_buffer!(lease,::Type{T},dims) where {T}
    data=_rmhd_dev_alloc(T,dims)
    push!(lease.allocations,data)
    return data
end

function _rmhd_device_upload!(lease,input::Array{T}) where {T}
    output=_rmhd_device_buffer!(lease,T,size(input))
    copyto!(output,input)
    return output
end

function _rmhd_device_state!(lease,state)
    return RMHDDeviceState(_rmhd_device_upload!(lease,state.U),_rmhd_device_upload!(lease,state.primitive),
        map(face -> _rmhd_device_upload!(lease,face),state.faces))
end

"""Install one case-owned device workspace from detached host state and Cartesian metrics."""
function allocate_rmhd_device_workspace!(control::Simflow.CaseLifecycle,layout::Simflow.RMHDDeviceLayout,
    host,geometry;communicator=nothing,global_owned=nothing)
    control.phase===:initializing || throw(ArgumentError("RMHD $_RMHD_DEV_LABEL workspace allocation requires the initializing phase"))
    cells,ghost,halo=Int.(layout.cells),Int(layout.ghost),Int(layout.tangential_halo)
    padded=Simflow._rmhd_padded_cells(cells,ghost)
    face_shape=Simflow._rmhd_padded_faces(cells,ghost)
    T=eltype(host.U)
    T in (Float32,Float64) && host.U isa Array{T,4} && host.primitive isa Array{T,4} &&
        host.faces isa NTuple{3,Array{T,3}} && geometry.inverse_volume isa Array{T,3} &&
        geometry.metrics isa NTuple{12,Array{T,3}} ||
        throw(ArgumentError("RMHD $_RMHD_DEV_LABEL upload requires one explicit host Float32 or Float64 precision"))
    geometry.dimensions==cells && size(host.U)==(padded...,5) && size(host.primitive)==(padded...,8) &&
        all(a -> size(a)==face_shape,host.faces) && size(geometry.inverse_volume)==padded &&
        all(a -> size(a)==face_shape,geometry.metrics) || throw(DimensionMismatch("invalid RMHD $_RMHD_DEV_LABEL host layout"))

    _rmhd_dev_check_functional!()

    owner=control.execution_owner
    Simflow._bind_execution_domain!(owner,Simflow.ExecutionDevice(_RMHD_DEV_MODE,_rmhd_dev_device()),
        RMHDDeviceWorkspaceBinding(layout,communicator,global_owned))
    Simflow.assert_execution_context!(owner)
    lease=Simflow.acquire_case_resource!(control.resources,_rmhd_dev_op(:workspace);
        phase=control.phase,cleanup=_rmhd_release_device_workspace!) do
        RMHDDeviceWorkspaceLease(owner,_rmhd_dev_array_base()[],_rmhd_dev_event_type()[],true)
    end
    state=_rmhd_device_state!(lease,host)
    base=_rmhd_device_state!(lease,host)
    candidate=_rmhd_device_state!(lease,host)
    is_axis_aligned =
        all(v -> isfinite(v) && v > zero(T), geometry.metrics[1]) &&
        all(==(one(T)), geometry.metrics[2]) && all(==(zero(T)), geometry.metrics[3]) && all(==(zero(T)), geometry.metrics[4]) &&
        all(v -> isfinite(v) && v > zero(T), geometry.metrics[5]) &&
        all(==(zero(T)), geometry.metrics[6]) && all(==(one(T)), geometry.metrics[7]) && all(==(zero(T)), geometry.metrics[8]) &&
        all(v -> isfinite(v) && v > zero(T), geometry.metrics[9]) &&
        all(==(zero(T)), geometry.metrics[10]) && all(==(zero(T)), geometry.metrics[11]) && all(==(one(T)), geometry.metrics[12])
    device_geometry=(inverse_volume=_rmhd_device_upload!(lease,geometry.inverse_volume),
        metrics=map(metric -> _rmhd_device_upload!(lease,metric),geometry.metrics),
        axis_aligned=is_axis_aligned)
    fluxes=ntuple(3) do axis
        fill!(_rmhd_device_buffer!(lease,T,(Simflow._rmhd_flux_backing(cells,axis,halo)...,9)),T(NaN))
    end
    edges=ntuple(_ -> fill!(_rmhd_device_buffer!(lease,T,Simflow._rmhd_edge_backing(cells)),T(NaN)),3)
    return RMHDDeviceWorkspace(layout,state,base,candidate,device_geometry,fluxes,edges,lease)
end

const allocate_rmhd_cuda_workspace! = allocate_rmhd_device_workspace!
const allocate_rmhd_rocm_workspace! = allocate_rmhd_device_workspace!

_rmhd_device_state_parameters(state) = (;state.U,state.primitive,state.faces)
const _rmhd_cuda_state_parameters = _rmhd_device_state_parameters
const _rmhd_rocm_state_parameters = _rmhd_device_state_parameters

"""Borrow typed launch arguments on the case's bound Task, device and stream."""
function rmhd_device_kernel_parameters(workspace::RMHDDeviceWorkspace)
    lease=workspace.lease
    lease.live || throw(ArgumentError("RMHD $_RMHD_DEV_LABEL workspace is released"))
    Simflow.execution_domain(lease.owner)
    Simflow.assert_transport_owner_reusable!(lease.owner;context=_rmhd_dev_op(:workspace_launch))
    return (;workspace.layout,state=_rmhd_device_state_parameters(workspace.state),
        base=_rmhd_device_state_parameters(workspace.base),candidate=_rmhd_device_state_parameters(workspace.candidate),
        workspace.geometry,workspace.fluxes,workspace.edges)
end
const rmhd_cuda_kernel_parameters = rmhd_device_kernel_parameters
const rmhd_rocm_kernel_parameters = rmhd_device_kernel_parameters
