# Owning device-array wrapper for MPI.Buffer on GPU backends.
# Keeps `array` GC-rooted inside `MPI.Request.buffer` across nonblocking
# Isend/Irecv! -> Waitall while resolving the raw device pointer via `pointer(array)`
# (bypasses older MPI.jl ROCm extensions that access removed `X.buf.ptr` on
# AMDGPU v0.9.x `DataRef` buffers, and works uniformly on CUDA `CuPtr` and ROCm `Ptr`).
struct _StructuredDeviceMPIArrayRef{A}
    array::A
end
Base.parent(ref::_StructuredDeviceMPIArrayRef) = ref.array

if isdefined(@__MODULE__, :MPI) && isdefined(MPI, :API) && isdefined(MPI.API, :MPIPtr)
    @inline Base.cconvert(::Type{MPI.API.MPIPtr}, ref::_StructuredDeviceMPIArrayRef) = ref
    @inline function Base.unsafe_convert(::Type{MPI.API.MPIPtr}, ref::_StructuredDeviceMPIArrayRef)
        return reinterpret(MPI.API.MPIPtr, pointer(ref.array))
    end
end

@inline function _structured_device_mpi_buffer(buffer, count::Integer)
    return MPI.Buffer(_StructuredDeviceMPIArrayRef(buffer), Cint(count), MPI.Datatype(eltype(buffer)))
end

# Components occupy the last dimension, so the active MPI prefix is contiguous.
@inline function _structured_mpi_buffer(buffer, count::Integer)
    buffer === nothing && return nothing
    c = Int(count)
    if buffer isa Array || !(isdefined(@__MODULE__, :MPI) && isdefined(MPI, :Buffer))
        return c == length(buffer) ? buffer : @view buffer[1:c]
    end
    return _structured_device_mpi_buffer(buffer, c)
end

@inline function structured_active_halo_buffer(buffer, nv)
    buffer === nothing && return nothing
    1 <= nv <= size(buffer,4) || throw(DimensionMismatch("invalid halo component count $nv"))
    if buffer isa Array || !(isdefined(@__MODULE__, :MPI) && isdefined(MPI, :Buffer))
        return nv == size(buffer,4) ? buffer : view(buffer, :, :, :, 1:nv)
    end
    count = size(buffer, 1) * size(buffer, 2) * size(buffer, 3) * Int(nv)
    return _structured_device_mpi_buffer(buffer, count)
end

@inline function structured_copy_halo!(destination, source, nv)
    1 <= nv <= size(source,4) || throw(DimensionMismatch("invalid halo component count $nv"))
    count = size(source,1)*size(source,2)*size(source,3)*nv
    # Keep the owning arrays here. CUDA supports the counted Array/CuArray
    # copy, whereas copying a CuArray into a host SubArray falls back to scalar
    # iteration. MPI may still use the contiguous view above.
    copyto!(destination,1,source,1,count)
    return nothing
end

@inline function structured_copy_halo_d2h_async!(destination, source, nv; stream=gpu_comm_stream())
    1 <= nv <= size(source,4) || throw(DimensionMismatch("invalid halo component count $nv"))
    count = size(source,1)*size(source,2)*size(source,3)*nv
    gpu_copy_d2h_async!(destination, 1, source, 1, count; stream=stream)
    return nothing
end

@inline function structured_copy_halo_h2d_async!(destination, source, nv; stream=gpu_comm_stream())
    1 <= nv <= size(source,4) || throw(DimensionMismatch("invalid halo component count $nv"))
    count = size(source,1)*size(source,2)*size(source,3)*nv
    gpu_copy_h2d_async!(destination, 1, source, 1, count; stream=stream)
    return nothing
end

# Each launch writes only the two ghost bands of one local periodic axis.
# Sources always belong to that axis's physical cells, including ncell < NG.
# x -> y -> z ordering retains the normal MPI edge/corner propagation rule.
function structured_local_periodic_axis_kernel!(Q, nv, nxp, nyp, nzp, ::Val{D}) where {D}
    i = (blockIdx().x - Int32(1))*blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1))*blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1))*blockDim().z + threadIdx().z
    slot = D == 1 ? i : D == 2 ? j : k
    slot > Int32(2)*Int32(NG) && return
    extent = D == 1 ? nxp : D == 2 ? nyp : nzp
    index = slot <= NG ? slot : extent + slot
    source = Int32(NG)+Int32(1) + mod(index-Int32(NG)-Int32(1),extent)
    ii, jj, kk = D == 1 ? index : i, D == 2 ? index : j, D == 3 ? index : k
    if ii > nxp+2*NG || jj > nyp+2*NG || kk > nzp+2*NG
        return
    end
    si, sj, sk = D == 1 ? source : i, D == 2 ? source : j, D == 3 ? source : k
    @inbounds for n in 1:nv
        Q[ii,jj,kk,n] = Q[si,sj,sk,n]
    end
    return nothing
end

function structured_local_periodic_axis!(Q, nv, nxp, nyp, nzp, direction::Val{D}) where {D}
    threads = (8,4,4)
    extents = (D == 1 ? 2*NG : nxp+2*NG,
               D == 2 ? 2*NG : nyp+2*NG,
               D == 3 ? 2*NG : nzp+2*NG)
    blocks = ntuple(axis -> cld(extents[axis],threads[axis]), Val(3))
    @gpu_launch threads=threads blocks=blocks structured_local_periodic_axis_kernel!(
        Q,Int32(nv),Int32(nxp),Int32(nyp),Int32(nzp),direction)
    return nothing
end
