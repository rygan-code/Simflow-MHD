struct RMHDDeviceDiagnostic{T}
    conservative::SVector{8,T}
    result::RelativisticHydro.MagneticPrimitiveRecovery{T}
end
const RMHDCUDADiagnostic = RMHDDeviceDiagnostic
const RMHDROCmDiagnostic = RMHDDeviceDiagnostic

struct RMHDDeviceRecoveryFailure{T} <: Exception
    step::Int
    stage::Int
    cell::CartesianIndex{3}
    diagnostic::RMHDDeviceDiagnostic{T}
end
const RMHDCUDARecoveryFailure = RMHDDeviceRecoveryFailure
const RMHDROCmRecoveryFailure = RMHDDeviceRecoveryFailure

function Base.showerror(io::IO,error::RMHDDeviceRecoveryFailure)
    result=error.diagnostic.result
    print(io,"RMHD ",_RMHD_DEV_LABEL," recovery failed at step ",error.step," stage ",error.stage," cell ",Tuple(error.cell),
        ": ",result.status,", iterations=",result.iterations,", residual=",result.residual,
        ", roundtrip=",result.roundtrip_error,", pressure_roundoff=",result.pressure_roundoff)
end

struct RMHDDeviceRecoveryBuffers{I,P,L}
    marks::I
    packet::P
    lease::L
end
const RMHDCUDARecoveryBuffers = RMHDDeviceRecoveryBuffers
const RMHDROCmRecoveryBuffers = RMHDDeviceRecoveryBuffers

const _RMHD_RECOVERY_ITER_SLOTS = 128

function _rmhd_device_recovery_threads(extent)
    extent[2]==1 && extent[3]==1 && return (256,1,1)
    return _RMHD_DEV_MODE === :rocm ? (64,2,1) : (32,4,1)
end

function allocate_rmhd_device_recovery!(workspace::RMHDDeviceWorkspace)
    rmhd_device_kernel_parameters(workspace)
    lease=workspace.lease
    T=eltype(workspace.state.U)
    marks=_rmhd_device_buffer!(lease,Int32,(1+_RMHD_RECOVERY_ITER_SLOTS,))
    packet=_rmhd_device_buffer!(lease,RMHDDeviceDiagnostic{T},(1,))
    return RMHDDeviceRecoveryBuffers(marks,packet,lease)
end
const allocate_rmhd_cuda_recovery! = allocate_rmhd_device_recovery!
const allocate_rmhd_rocm_recovery! = allocate_rmhd_device_recovery!

function _rmhd_device_reset_recovery!(marks)
    tid=threadIdx().x
    if tid==Int32(1)
        @inbounds marks[1]=typemax(Int32)
    end
    stride=blockDim().x
    i=Int32(1)+tid
    n=Int32(length(marks))
    while i<=n
        @inbounds marks[i]=Int32(0)
        i+=stride
    end
    return
end

@inline function _rmhd_device_evaluate_recovery(state,geometry,model,index,rtol,max_iterations)
    conservative=_rmhd_stage_conservative(state,geometry,index)
    result=RelativisticHydro._recover_rmhd_primitive(model,conservative,rtol,max_iterations)
    return RMHDDeviceDiagnostic(conservative,result)
end

@inline function _rmhd_device_mark_first!(marks,id::Int32)
    old=marks[1]
    while id<old
        observed=gpu_atomic_cas!(marks,1,old,id)
        observed==old && return nothing
        old=observed
    end
    return nothing
end
const _rmhd_cuda_mark_first! = _rmhd_device_mark_first!
const _rmhd_rocm_mark_first! = _rmhd_device_mark_first!

function _rmhd_device_recover_cells!(state,geometry,model,marks,lower,extent,rtol,max_iterations,collect_iterations::Bool,
    grid_x::Int32,grid_y::Int32,zstride::Int32)
    x=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    y=(blockIdx().y-Int32(1))*blockDim().y+threadIdx().y
    (x>extent[1] || y>extent[2]) && return
    z0=(blockIdx().z-Int32(1))*blockDim().z+threadIdx().z
    z0>extent[3] && return
    local_max=Int32(0)
    first_bad=typemax(Int32)
    z=z0
    @inbounds while z<=extent[3]
        index=CartesianIndex(lower[1]+x-1,lower[2]+y-1,lower[3]+z-1)
        conservative=_rmhd_stage_conservative(state,geometry,index)
        result=RelativisticHydro._recover_rmhd_primitive(model,conservative,rtol,max_iterations)
        collect_iterations && (local_max=max(local_max,unsafe_trunc(Int32,result.iterations)))
        if result.status==RelativisticHydro.RecoverySuccess
            prim=result.primitive
            state.primitive[index,1]=prim[1]
            state.primitive[index,2]=prim[2]
            state.primitive[index,3]=prim[3]
            state.primitive[index,4]=prim[4]
            state.primitive[index,5]=prim[5]
            state.primitive[index,6]=prim[6]
            state.primitive[index,7]=prim[7]
            state.primitive[index,8]=prim[8]
        else
            # The earliest logical cell wins, independent of block scheduling.
            id=x+extent[1]*((y-Int32(1))+extent[2]*(z-Int32(1)))
            first_bad=min(first_bad,id)
        end
        z+=zstride
    end
    first_bad!=typemax(Int32) && _rmhd_device_mark_first!(marks,first_bad)
    if collect_iterations && local_max>Int32(0)
        block_linear=(blockIdx().x-Int32(1))+grid_x*((blockIdx().y-Int32(1))+grid_y*(blockIdx().z-Int32(1)))
        slot=Int32(2)+(block_linear & Int32(length(marks)-2))
        if local_max>@inbounds marks[slot]
            gpu_atomic_max!(marks,slot,local_max)
        end
    end
    return
end

function _rmhd_device_recover_cells_cartesian!(U,primitive,phi1,phi2,phi3,m1,m5,m9,
    model::RelativisticHydro.GammaLawRMHD{T},marks,lower,extent,rtol::T,max_iterations::Int,
    collect_iterations::Bool,grid_x::Int32,grid_y::Int32,zstride::Int32) where {T}
    x=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    y=(blockIdx().y-Int32(1))*blockDim().y+threadIdx().y
    (x>extent[1] || y>extent[2]) && return
    z0=(blockIdx().z-Int32(1))*blockDim().z+threadIdx().z
    z0>extent[3] && return
    local_max=Int32(0)
    first_bad=typemax(Int32)
    z=z0
    @inbounds while z<=extent[3]
        ix=lower[1]+x-Int32(1)
        iy=lower[2]+y-Int32(1)
        iz=lower[3]+z-Int32(1)
        index=CartesianIndex(ix,iy,iz)
        ip1=CartesianIndex(ix+Int32(1),iy,iz)
        jp1=CartesianIndex(ix,iy+Int32(1),iz)
        kp1=CartesianIndex(ix,iy,iz+Int32(1))
        ax=m1[index]+m1[ip1]
        ay=m5[index]+m5[jp1]
        az=m9[index]+m9[kp1]
        bx=phi1[index]/ax+phi1[ip1]/ax
        by=phi2[index]/ay+phi2[jp1]/ay
        bz=phi3[index]/az+phi3[kp1]/az
        conservative=SVector{8,T}(U[index,1],U[index,2],U[index,3],U[index,4],U[index,5],bx,by,bz)
        result=RelativisticHydro._recover_rmhd_primitive(model,conservative,rtol,max_iterations)
        collect_iterations && (local_max=max(local_max,unsafe_trunc(Int32,result.iterations)))
        if result.status==RelativisticHydro.RecoverySuccess
            prim=result.primitive
            primitive[index,1]=prim[1]
            primitive[index,2]=prim[2]
            primitive[index,3]=prim[3]
            primitive[index,4]=prim[4]
            primitive[index,5]=prim[5]
            primitive[index,6]=prim[6]
            primitive[index,7]=prim[7]
            primitive[index,8]=prim[8]
        else
            id=x+extent[1]*((y-Int32(1))+extent[2]*(z-Int32(1)))
            first_bad=min(first_bad,id)
        end
        z+=zstride
    end
    first_bad!=typemax(Int32) && _rmhd_device_mark_first!(marks,first_bad)
    if collect_iterations && local_max>Int32(0)
        block_linear=(blockIdx().x-Int32(1))+grid_x*((blockIdx().y-Int32(1))+grid_y*(blockIdx().z-Int32(1)))
        slot=Int32(2)+(block_linear & Int32(length(marks)-2))
        if local_max>@inbounds marks[slot]
            gpu_atomic_max!(marks,slot,local_max)
        end
    end
    return
end

function _rmhd_device_recovery_packet!(output,state,geometry,model,index,rtol,max_iterations)
    output[1]=_rmhd_device_evaluate_recovery(state,geometry,model,index,rtol,max_iterations)
    return
end

"""Recover a detached device candidate and report the earliest failed cell of the requested stage."""
function recover_rmhd_device_candidate!(workspace::RMHDDeviceWorkspace,buffers::RMHDDeviceRecoveryBuffers,
    model::RelativisticHydro.GammaLawRMHD{T};step::Integer,stage::Integer,include_ghosts::Bool=false,
    recovery_bounds::Union{Nothing,Tuple{NTuple{3,Int},NTuple{3,Int}}}=nothing,
    rtol::T=T(32)*eps(T),max_iterations::Int=160,collect_iterations::Bool=true) where {T}
    buffers.lease===workspace.lease && eltype(workspace.state.U)===T ||
        throw(ArgumentError("RMHD $_RMHD_DEV_LABEL recovery requires its workspace and selected precision"))
    0<=step<=typemax(Int) && 0<=stage<=3 || throw(ArgumentError("invalid RMHD $_RMHD_DEV_LABEL recovery epoch"))
    isfinite(rtol) && zero(T)<rtol<one(T) && 1<=max_iterations<=typemax(Int32) ||
        throw(ArgumentError("invalid RMHD $_RMHD_DEV_LABEL recovery limits"))
    args=rmhd_device_kernel_parameters(workspace)
    ghost=Int(args.layout.ghost)
    lower,extent=if recovery_bounds!==nothing
        recovery_bounds
    else
        (ntuple(_ -> include_ghosts ? 1 : ghost+1,3),
         include_ghosts ? size(args.candidate.U)[1:3] : Int.(args.layout.cells))
    end
    prod(Int128.(extent))<typemax(Int32) || throw(ArgumentError("RMHD $_RMHD_DEV_LABEL recovery domain exceeds device index range"))
    threads=_rmhd_device_recovery_threads(extent)
    z_blocks=extent[3]>1 ? cld(extent[3],threads[3]*4) : 1
    blocks=(cld(extent[1],threads[1]),cld(extent[2],threads[2]),z_blocks)
    @gpu_launch threads=min(length(buffers.marks),256) blocks=1 _rmhd_device_reset_recovery!(buffers.marks)
    is_cartesian=hasproperty(args.geometry,:axis_aligned) && args.geometry.axis_aligned
    if is_cartesian
        @gpu_launch threads=threads blocks=blocks _rmhd_device_recover_cells_cartesian!(
            args.candidate.U,args.candidate.primitive,
            args.candidate.faces[1],args.candidate.faces[2],args.candidate.faces[3],
            args.geometry.metrics[1],args.geometry.metrics[5],args.geometry.metrics[9],
            model,buffers.marks,Int32.(lower),Int32.(extent),rtol,max_iterations,collect_iterations,
            Int32(blocks[1]),Int32(blocks[2]),Int32(blocks[3]*threads[3]))
    else
        @gpu_launch threads=threads blocks=blocks _rmhd_device_recover_cells!(args.candidate,args.geometry,model,
            buffers.marks,Int32.(lower),Int32.(extent),rtol,max_iterations,collect_iterations,
            Int32(blocks[1]),Int32(blocks[2]),Int32(blocks[3]*threads[3]))
    end
    _rmhd_dev_stream_sync!()
    host_marks=Array(buffers.marks)
    first_failure=host_marks[1]
    iterations=collect_iterations ? maximum(@view(host_marks[2:end]);init=Int32(0)) : Int32(0)
    if first_failure!=typemax(Int32)
        local_index=Tuple(CartesianIndices(extent)[first_failure])
        index=CartesianIndex(lower .+ local_index .- 1)
        @gpu_launch threads=1 blocks=1 _rmhd_device_recovery_packet!(buffers.packet,args.candidate,args.geometry,model,
            index,rtol,max_iterations)
        _rmhd_dev_stream_sync!()
        diagnostic=only(Array(buffers.packet))
        diagnostic.result.status!=RelativisticHydro.RecoverySuccess ||
            error("RMHD $_RMHD_DEV_LABEL recovery diagnostic disagrees with failure mark")
        throw(RMHDDeviceRecoveryFailure(Int(step),Int(stage),index-CartesianIndex(ghost,ghost,ghost),diagnostic))
    end
    return Int(iterations)
end
const recover_rmhd_cuda_candidate! = recover_rmhd_device_candidate!
const recover_rmhd_rocm_candidate! = recover_rmhd_device_candidate!
