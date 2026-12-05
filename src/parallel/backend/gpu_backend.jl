# gpu_backend.jl — Unified Compute Backend Abstraction
# Supports CUDA (NVIDIA), AMDGPU (AMD DCU/ROCm), and CPU multi-threaded
# 
# Usage: include this file BEFORE any kernel code
# It provides: @gpu_launch, GPUArray, gpu_sync(), gpu_allowscalar(), etc.
#
# Backend selection: EFFECTIVE_DEVICE from activation takes precedence over imports.
# Standalone includes without EFFECTIVE_DEVICE retain package-based detection:
#   - If `CUDA` is defined  → NVIDIA GPU backend
#   - If `AMDGPU` is defined → AMD/ROCm GPU backend
#   - If neither is defined  → CPU multi-threaded backend (auto)

# ── Backend Detection ──
const USE_CUDA  = @isdefined(EFFECTIVE_DEVICE) ? EFFECTIVE_DEVICE === :cuda : @isdefined(CUDA)
const USE_ROCM  = @isdefined(EFFECTIVE_DEVICE) ? EFFECTIVE_DEVICE === :rocm : @isdefined(AMDGPU)
const USE_CPU   = !USE_CUDA && !USE_ROCM
const WARP_SIZE = USE_ROCM ? 64 : (USE_CUDA ? 32 : 1)

@inline _gpu_elem_sizeof(::Type{T}) where {T} =
    isdefined(Base, :aligned_sizeof) ? Base.aligned_sizeof(T) : sizeof(T)

if USE_CPU
    @info "No GPU backend detected. Using CPU multi-threaded backend ($(Threads.nthreads()) threads)."
end

# ═══════════════════════════════════════════════════════
# CUDA Backend
# ═══════════════════════════════════════════════════════
if USE_CUDA

const GPUArray{T, N} = CuArray{T, N, CUDA.DeviceMemory}
const GPUVector{T}   = CuArray{T, 1, CUDA.DeviceMemory}
(::Type{GPUArray})(A::AbstractArray{T, N}) where {T, N} =
    CuArray{T, N, CUDA.DeviceMemory}(A)
(::Type{GPUArray{T}})(A::AbstractArray{S, N}) where {T, S, N} =
    CuArray{T, N, CUDA.DeviceMemory}(A)
(::Type{GPUArray{T}})(::UndefInitializer, dims::NTuple{N, Integer}) where {T, N} =
    CuArray{T, N, CUDA.DeviceMemory}(undef, dims)
(::Type{GPUArray{T}})(::UndefInitializer, dims::Vararg{Integer, N}) where {T, N} =
    CuArray{T, N, CUDA.DeviceMemory}(undef, dims)
(::Type{GPUVector})(A::AbstractVector{T}) where {T} =
    CuArray{T, 1, CUDA.DeviceMemory}(A)

"""
    @gpu_launch threads=t blocks=b kernel(args...)

Launch a GPU kernel. Dispatches to @cuda or @roc depending on backend.
"""
macro gpu_launch(ex...)
    # Parse keyword arguments and the kernel call
    kwargs = []
    call = nothing
    for e in ex
        if e isa Expr && e.head == :(=)
            push!(kwargs, e)
        else
            call = e
        end
    end
    # Build @cuda call
    cuda_expr = Expr(:macrocall, Symbol("@cuda"), __source__, kwargs..., call)
    return esc(cuda_expr)
end

gpu_sync()              = CUDA.synchronize()
gpu_allowscalar(b::Bool) = CUDA.allowscalar(b)
macro gpu_static_shmem(T, dims)
    return :(CUDA.CuStaticSharedArray($(esc(T)), $(esc(dims))))
end
@inline gpu_sync_threads() = CUDA.sync_threads()
gpu_stream_create()      = CUDA.CuStream(; flags=CUDA.STREAM_NON_BLOCKING)
gpu_comm_stream_create() = CUDA.CuStream(; flags=CUDA.STREAM_NON_BLOCKING)
gpu_stream_sync(s)       = (s === nothing && return nothing; CUDA.synchronize(s))
gpu_stream()             = CUDA.stream()
gpu_unsafe_free!(a)      = CUDA.unsafe_free!(a)
gpu_event_create()       = CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING)
gpu_event_record!(ev)    = (ev === nothing && return nothing; CUDA.record(ev, CUDA.stream()))
gpu_event_record!(ev, s) = (ev === nothing && return nothing; CUDA.record(ev, s === nothing ? CUDA.stream() : s))
gpu_event_sync!(ev)      = (ev === nothing && return nothing; CUDA.synchronize(ev))
gpu_event_isdone(ev)     = (ev === nothing ? true : CUDA.isdone(ev))
function gpu_stream_wait_event!(s, ev)
    ev === nothing && return nothing
    CUDA.wait(ev, s === nothing ? CUDA.stream() : s)
    return nothing
end
gpu_array_device(a)      = CUDA.device(a)
gpu_concurrent_device_view(a::CuArray) = CUDA.cudaconvert(a)
gpu_concurrent_device_view(a) = a

const _CUDA_COMM_STATE_LOCK = ReentrantLock()
const _CUDA_COMM_STREAMS = Dict{UInt, CUDA.CuStream}()
const _CUDA_COMM_EVENTS = Dict{UInt, Tuple{CUDA.CuEvent, CUDA.CuEvent}}()
const _CUDA_COMM_H2D_EVENTS = Dict{UInt, CUDA.CuEvent}()

function gpu_comm_stream()
    key = UInt(CUDA.context().handle)
    Base.@lock _CUDA_COMM_STATE_LOCK begin
        return get!(_CUDA_COMM_STREAMS, key) do
            CUDA.CuStream(; flags=CUDA.STREAM_NON_BLOCKING)
        end
    end
end

function gpu_comm_events()
    key = UInt(CUDA.context().handle)
    Base.@lock _CUDA_COMM_STATE_LOCK begin
        return get!(_CUDA_COMM_EVENTS, key) do
            (CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING), CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING))
        end
    end
end

function gpu_comm_h2d_event()
    key = UInt(CUDA.context().handle)
    Base.@lock _CUDA_COMM_STATE_LOCK begin
        return get!(_CUDA_COMM_H2D_EVENTS, key) do
            CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING)
        end
    end
end

function gpu_comm_stream_sync()
    key = UInt(CUDA.context().handle)
    s = Base.@lock _CUDA_COMM_STATE_LOCK get(_CUDA_COMM_STREAMS, key, nothing)
    s === nothing || CUDA.synchronize(s)
    return nothing
end

function _gpu_pinned_alloc_raw(::Type{T}, dims::NTuple{N, Int}) where {T, N}
    backing = CuArray{T, N, CUDA.HostMemory}(undef, dims)
    arr = Base.unsafe_wrap(Array, backing)
    return arr, backing
end

_gpu_pinned_release_backing!(backing) = (CUDA.unsafe_free!(backing); nothing)

function _gpu_backend_is_pinned(arr::Array)
    isempty(arr) && return false
    return isdefined(CUDA, :is_pinned) ? CUDA.is_pinned(pointer(arr)) : false
end

function gpu_copy_d2h_async!(
    dst_host::Array{T}, doffs::Integer, src_dev::CuArray{T}, soffs::Integer, count::Integer;
    stream=gpu_comm_stream(),
) where {T}
    count == 0 && return dst_host
    count > 0 || throw(ArgumentError("copy element count must be non-negative, got $count"))
    (1 <= doffs && doffs + count - 1 <= length(dst_host)) || throw(BoundsError(dst_host, doffs + count - 1))
    (1 <= soffs && soffs + count - 1 <= length(src_dev)) || throw(BoundsError(src_dev, soffs + count - 1))
    s = stream === nothing ? CUDA.stream() : stream
    elem_bytes = _gpu_elem_sizeof(T)
    CUDA.context!(CUDA.context(src_dev)) do
        GC.@preserve dst_host src_dev begin
            src_ptr = convert(CUDA.CuPtr{T}, src_dev.data[].mem) + src_dev.offset + (Int(soffs) - 1) * elem_bytes
            dst_ptr = pointer(dst_host, doffs)
            Base.unsafe_copyto!(dst_ptr, src_ptr, Int(count); stream=s, async=true)
        end
    end
    return dst_host
end

function gpu_copy_h2d_async!(
    dst_dev::CuArray{T}, doffs::Integer, src_host::Array{T}, soffs::Integer, count::Integer;
    stream=gpu_comm_stream(),
) where {T}
    count == 0 && return dst_dev
    count > 0 || throw(ArgumentError("copy element count must be non-negative, got $count"))
    (1 <= doffs && doffs + count - 1 <= length(dst_dev)) || throw(BoundsError(dst_dev, doffs + count - 1))
    (1 <= soffs && soffs + count - 1 <= length(src_host)) || throw(BoundsError(src_host, soffs + count - 1))
    s = stream === nothing ? CUDA.stream() : stream
    elem_bytes = _gpu_elem_sizeof(T)
    CUDA.context!(CUDA.context(dst_dev)) do
        GC.@preserve dst_dev src_host begin
            dst_ptr = convert(CUDA.CuPtr{T}, dst_dev.data[].mem) + dst_dev.offset + (Int(doffs) - 1) * elem_bytes
            src_ptr = pointer(src_host, soffs)
            Base.unsafe_copyto!(dst_ptr, src_ptr, Int(count); stream=s, async=true)
        end
    end
    return dst_dev
end

"""
    @gpu_launch_stream stream threads=(...) blocks=(...) kernel!(args...)

Launch a GPU kernel on a specific CUDA stream for async execution.
"""
macro gpu_launch_stream(stream_expr, ex...)
    kwargs = [Expr(:(=), :stream, stream_expr)]
    call = nothing
    for e in ex
        if e isa Expr && e.head == :(=)
            push!(kwargs, e)
        else
            call = e
        end
    end
    cuda_expr = Expr(:macrocall, Symbol("@cuda"), __source__, kwargs..., call)
    return esc(cuda_expr)
end

function gpu_zeros(T::Type, dims...)
    return CUDA.zeros(T, dims...)
end

function gpu_device_id()
    return CUDA.device()
end

"""Return `(free_bytes, total_bytes)` of active device memory."""
function gpu_memory_info()
    if isdefined(CUDA, :free_memory) && isdefined(CUDA, :total_memory)
        return (UInt64(CUDA.free_memory()), UInt64(CUDA.total_memory()))
    elseif isdefined(CUDA, :available_memory) && isdefined(CUDA, :total_memory)
        return (UInt64(CUDA.available_memory()), UInt64(CUDA.total_memory()))
    elseif isdefined(CUDA, :Mem) && isdefined(CUDA.Mem, :info)
        f, t = CUDA.Mem.info()
        return (UInt64(f), UInt64(t))
    elseif isdefined(CUDA, :MemoryInfo)
        mi = CUDA.MemoryInfo()
        return (UInt64(mi.free_bytes), UInt64(mi.total_bytes))
    end
    return (UInt64(0), UInt64(0))
end

gpu_configure_memory_pool!() = nothing

function gpu_reclaim!(; keep_bytes::Integer=0)
    CUDA.synchronize()
    if keep_bytes <= 0 && isdefined(CUDA, :reclaim)
        CUDA.reclaim()
    end
    return nothing
end

gpu_memory_pool_stats() = (UInt64(0), UInt64(0))

# The runtime may lazily materialize its task-local default stream on the first
# lookup. No explicit stream creation, activation or wait is added here.
function gpu_execution_context_identity()
    context=CUDA.context()
    return (device=CUDA.device(),context=(UInt(context.handle),context.id),
        stream=UInt(CUDA.stream().handle))
end

# ═══════════════════════════════════════════════════════
# AMDGPU (ROCm) Backend
# ═══════════════════════════════════════════════════════
elseif USE_ROCM

@eval const GPUArray{T, N} = ROCArray{T, N, AMDGPU.Mem.HIPBuffer}
@eval const GPUVector{T}   = ROCArray{T, 1, AMDGPU.Mem.HIPBuffer}
@eval begin
    # AMDGPU v0.9.x only defines (::UndefInitializer, dims::NTuple{N,Int}) on the
    # concrete 3-parameter ROCArray{T, N, HIPBuffer}. Install the AbstractArray
    # constructor once when absent so GPUArray(A), GPUVector{T}(A), and struct-field
    # convert(GPUArray{T, N}, A) work uniformly across AMDGPU v0.9.x and v2.x without
    # method-overwrite warnings across isolated runtime modules.
    if !hasmethod(ROCArray{Float64, 1, AMDGPU.Mem.HIPBuffer}, Tuple{Vector{Float64}})
        function (::Type{ROCArray{T, N, AMDGPU.Mem.HIPBuffer}})(A::AbstractArray{S, N}) where {T, S, N}
            dst = ROCArray{T, N, AMDGPU.Mem.HIPBuffer}(undef, Int.(size(A)))
            if !isempty(A)
                src = (A isa Array{T, N} || A isa ROCArray{T, N}) ? A : Array{T, N}(A)
                copyto!(dst, src)
            end
            return dst
        end
    end
    if !hasmethod(Base.convert, Tuple{Type{ROCArray{Float64, 1, AMDGPU.Mem.HIPBuffer}}, Vector{Float64}})
        Base.convert(::Type{ROCArray{T, N, AMDGPU.Mem.HIPBuffer}}, A::AbstractArray{S, N}) where {T, S, N} =
            ROCArray{T, N, AMDGPU.Mem.HIPBuffer}(A)
        Base.convert(::Type{ROCArray{T, N, AMDGPU.Mem.HIPBuffer}}, A::ROCArray{T, N, AMDGPU.Mem.HIPBuffer}) where {T, N} =
            A
    end
    if !hasmethod(GPUArray, Tuple{Vector{Float64}})
        (::Type{GPUArray})(A::AbstractArray{T, N}) where {T, N} =
            ROCArray{T, N, AMDGPU.Mem.HIPBuffer}(A)
        (::Type{GPUArray})(A::ROCArray{T, N, AMDGPU.Mem.HIPBuffer}) where {T, N} =
            copy(A)
    end
    if !hasmethod(GPUArray{Float64}, Tuple{Vector{Float64}})
        (::Type{GPUArray{T}})(A::AbstractArray{S, N}) where {T, S, N} =
            ROCArray{T, N, AMDGPU.Mem.HIPBuffer}(A)
        (::Type{GPUArray{T}})(::UndefInitializer, dims::NTuple{N, Integer}) where {T, N} =
            ROCArray{T, N, AMDGPU.Mem.HIPBuffer}(undef, Int.(dims))
        (::Type{GPUArray{T}})(::UndefInitializer, dims::Vararg{Integer, N}) where {T, N} =
            ROCArray{T, N, AMDGPU.Mem.HIPBuffer}(undef, Int.(dims))
    end
    if !hasmethod(GPUVector, Tuple{Vector{Float64}})
        (::Type{GPUVector})(A::AbstractVector{T}) where {T} =
            ROCArray{T, 1, AMDGPU.Mem.HIPBuffer}(A)
    end
end

# CUDA-compatible thread indexing aliases for AMDGPU
# This allows all kernels to use blockIdx()/blockDim()/threadIdx() on both backends
# CUDA indices are signed Int32. AMDGPU exposes unsigned dimensions;
# normalize here so typed diagnostic helpers and negative halo offsets retain
# the same dispatch and arithmetic on both GPU backends.
@eval @inline _gpu_signed_dims(d) = (x=Int32(d.x), y=Int32(d.y), z=Int32(d.z))
@eval @inline gridDim() = _gpu_signed_dims(gridGroupDim())
@eval @inline blockIdx() = _gpu_signed_dims(workgroupIdx())
@eval @inline blockDim() = _gpu_signed_dims(workgroupDim())
@eval @inline threadIdx() = _gpu_signed_dims(workitemIdx())

@eval begin

"""
    @gpu_launch threads=t blocks=b kernel(args...)

Launch a GPU kernel on AMD GPU via @roc.
"""
macro gpu_launch(ex...)
    kwargs = []
    call = nothing
    for e in ex
        if e isa Expr && e.head == :(=)
            # Translate CUDA keywords to AMDGPU keywords
            if e.args[1] == :threads
                push!(kwargs, Expr(:(=), :groupsize, e.args[2]))
            elseif e.args[1] == :blocks
                push!(kwargs, Expr(:(=), :gridsize, e.args[2]))
            else
                push!(kwargs, e)
            end
        else
            call = e
        end
    end
    roc_expr = Expr(:macrocall, Symbol("@roc"), __source__, kwargs..., call)
    return esc(roc_expr)
end

"""
    @gpu_launch_stream stream threads=(...) blocks=(...) kernel!(args...)

Launch a GPU kernel on a specific HIPStream for async execution.
"""
macro gpu_launch_stream(stream_expr, ex...)
    kwargs = [Expr(:(=), :stream, stream_expr)]
    call = nothing
    for e in ex
        if e isa Expr && e.head == :(=)
            if e.args[1] == :threads
                push!(kwargs, Expr(:(=), :groupsize, e.args[2]))
            elseif e.args[1] == :blocks
                push!(kwargs, Expr(:(=), :gridsize, e.args[2]))
            else
                push!(kwargs, e)
            end
        else
            call = e
        end
    end
    roc_expr = Expr(:macrocall, Symbol("@roc"), __source__, kwargs..., call)
    return esc(roc_expr)
end

const _ROCM_STATIC_LOCAL_SUPPORTS_ZEROINIT =
    isdefined(AMDGPU, Symbol("@ROCStaticLocalArray")) &&
    hasmethod(getfield(AMDGPU, Symbol("@ROCStaticLocalArray")), Tuple{LineNumberNode, Module, Any, Any, Bool})

macro gpu_static_shmem(T, dims)
    isdefined(AMDGPU, Symbol("@ROCStaticLocalArray")) ||
        return :(Array{$(esc(T))}(undef, $(esc(dims))))
    ref = GlobalRef(AMDGPU, Symbol("@ROCStaticLocalArray"))
    if _ROCM_STATIC_LOCAL_SUPPORTS_ZEROINIT
        return esc(Expr(:macrocall, ref, __source__, T, dims, false))
    else
        return esc(Expr(:macrocall, ref, __source__, T, dims))
    end
end
@inline gpu_sync_threads() = AMDGPU.Device.sync_workgroup()

end  # @eval

if isdefined(AMDGPU.HIP, :hipError_t) && isdefined(AMDGPU.HIP, :check)
    @inline _rocm_hip_check(res::AMDGPU.HIP.hipError_t) = (AMDGPU.HIP.check(res); nothing)
    @inline _rocm_hip_check(::Any) = nothing
else
    @inline _rocm_hip_check(::Any) = nothing
end
@inline _rocm_new_stream() = AMDGPU.HIPStream()
@inline function _rocm_raw_device_ptr(arr)
    holder = arr.buf[]
    if hasproperty(holder, :mem)
        buf = holder.mem
        base = hasproperty(buf, :ptr) ? buf.ptr : convert(Ptr{Cvoid}, buf)
        return Ptr{Cvoid}(base) + arr.offset
    end
    if arr.offset != 0 && hasmethod(Base.unsafe_convert, Tuple{Type{Ptr{eltype(arr)}}, typeof(arr)})
        return Ptr{Cvoid}(pointer(arr))
    end
    base = hasproperty(holder, :ptr) ? holder.ptr : convert(Ptr{Cvoid}, holder)
    return Ptr{Cvoid}(base) + arr.offset
end

const _ROCM_LIBHIP = let lib =
        isdefined(AMDGPU.HIP, :libhip) ? AMDGPU.HIP.libhip :
        (isdefined(AMDGPU, :libhip) ? AMDGPU.libhip : nothing)
    lib isa Function ? lib() : lib
end

if isdefined(AMDGPU.HIP, :hipStreamWaitEvent)
    @inline function _rocm_stream_wait_event!(stream, ev)
        _rocm_hip_check(AMDGPU.HIP.hipStreamWaitEvent(stream, ev, Cuint(0)))
        return nothing
    end
elseif _ROCM_LIBHIP isa AbstractString && !isempty(_ROCM_LIBHIP) &&
       isdefined(AMDGPU.HIP, :hipStream_t) && isdefined(AMDGPU.HIP, :hipEvent_t) &&
       isdefined(AMDGPU.HIP, :hipError_t)
    @eval @inline function _rocm_stream_wait_event!(stream, ev)
        err = ccall((:hipStreamWaitEvent, $(String(_ROCM_LIBHIP))), AMDGPU.HIP.hipError_t,
            (AMDGPU.HIP.hipStream_t, AMDGPU.HIP.hipEvent_t, Cuint), stream, ev, Cuint(0))
        _rocm_hip_check(err)
        return nothing
    end
else
    @inline function _rocm_stream_wait_event!(stream, ev)
        AMDGPU.HIP.synchronize(ev)
        return nothing
    end
end

gpu_sync()               = AMDGPU.synchronize()
gpu_allowscalar(b::Bool) = AMDGPU.allowscalar(b)
gpu_stream_create()      = _rocm_new_stream()
gpu_comm_stream_create() = _rocm_new_stream()
gpu_stream_sync(s)       = (s === nothing && return nothing; AMDGPU.synchronize(s))
gpu_stream()             = AMDGPU.stream()
gpu_unsafe_free!(a)      = AMDGPU.unsafe_free!(a)
gpu_event_create()       = AMDGPU.HIP.HIPEvent(AMDGPU.stream(); do_record=false)
function gpu_event_record!(ev, s=AMDGPU.stream())
    ev === nothing && return nothing
    stream = s === nothing ? AMDGPU.stream() : s
    if isdefined(AMDGPU.HIP, :record) && applicable(AMDGPU.HIP.record, ev, stream)
        return AMDGPU.HIP.record(ev, stream)
    elseif isdefined(AMDGPU.HIP, :hipEventRecord)
        _rocm_hip_check(AMDGPU.HIP.hipEventRecord(ev, stream))
        return ev
    else
        if ismutable(ev) && hasproperty(ev, :stream)
            raw = hasproperty(stream, :stream) && !(fieldtype(typeof(ev), :stream) <: AMDGPU.HIPStream) ?
                stream.stream : stream
            ev.stream = raw
        end
        return AMDGPU.HIP.record(ev)
    end
end
gpu_event_sync!(ev)      = (ev === nothing && return nothing; AMDGPU.HIP.synchronize(ev))
gpu_event_isdone(ev)     = (ev === nothing ? true : (isdefined(AMDGPU.HIP, :isdone) ? AMDGPU.HIP.isdone(ev) : true))
function gpu_stream_wait_event!(s, ev)
    ev === nothing && return nothing
    stream = s === nothing ? AMDGPU.stream() : s
    return _rocm_stream_wait_event!(stream, ev)
end
gpu_array_device(a)      = AMDGPU.device(a)
function gpu_concurrent_device_view(a)
    if !(a isa Array) && isdefined(AMDGPU, :ROCArray) && a isa AMDGPU.ROCArray && isdefined(AMDGPU, :rocconvert)
        return AMDGPU.rocconvert(a)
    end
    return a
end

function _rocm_env_flag(name::AbstractString, default::Bool=false)::Bool
    env = isdefined(@__MODULE__, :ENV) ? getfield(@__MODULE__, :ENV) : Base.ENV
    raw = lowercase(strip(String(get(env, name, default ? "true" : "false"))))
    return raw in ("1", "true", "yes", "on")
end
_rocm_async_comm_enabled() = _rocm_env_flag("OPENCFD_ROCM_ASYNC_COMM", false)
_rocm_pinned_host_enabled() = _rocm_env_flag("OPENCFD_ROCM_PINNED_HOST", true)

const _ROCM_COMM_STATE_LOCK = ReentrantLock()
const _ROCM_COMM_STREAMS = Dict{UInt, Any}()
const _ROCM_COMM_EVENTS = Dict{UInt, Tuple{Any, Any}}()
const _ROCM_COMM_H2D_EVENTS = Dict{UInt, Any}()

function _rocm_comm_context_key()
    ctx = AMDGPU.context()
    return hasproperty(ctx, :context) ? UInt(ctx.context) : objectid(ctx)
end

function gpu_comm_stream()
    _rocm_async_comm_enabled() || return nothing
    key = _rocm_comm_context_key()
    Base.@lock _ROCM_COMM_STATE_LOCK begin
        return get!(_ROCM_COMM_STREAMS, key) do
            _rocm_new_stream()
        end
    end
end

function gpu_comm_events()
    _rocm_async_comm_enabled() || return (nothing, nothing)
    key = _rocm_comm_context_key()
    Base.@lock _ROCM_COMM_STATE_LOCK begin
        return get!(_ROCM_COMM_EVENTS, key) do
            (gpu_event_create(), gpu_event_create())
        end
    end
end

function gpu_comm_h2d_event()
    _rocm_async_comm_enabled() || return nothing
    key = _rocm_comm_context_key()
    Base.@lock _ROCM_COMM_STATE_LOCK begin
        return get!(_ROCM_COMM_H2D_EVENTS, key) do
            gpu_event_create()
        end
    end
end

function gpu_comm_stream_sync()
    _rocm_async_comm_enabled() || return nothing
    key = _rocm_comm_context_key()
    s = Base.@lock _ROCM_COMM_STATE_LOCK get(_ROCM_COMM_STREAMS, key, nothing)
    s === nothing || AMDGPU.synchronize(s)
    return nothing
end

function _gpu_pinned_alloc_raw(::Type{T}, dims::NTuple{N, Int}) where {T, N}
    if _rocm_pinned_host_enabled() && isdefined(AMDGPU, :Mem) && isdefined(AMDGPU.Mem, :HostBuffer)
        nbytes = prod(dims) * _gpu_elem_sizeof(T)
        backing = if applicable(AMDGPU.Mem.HostBuffer, nbytes)
            AMDGPU.Mem.HostBuffer(nbytes)
        elseif isdefined(AMDGPU.HIP, :hipHostAllocDefault) && isdefined(AMDGPU.Mem, :free) &&
               applicable(AMDGPU.Mem.HostBuffer, nbytes, AMDGPU.HIP.hipHostAllocDefault)
            AMDGPU.Mem.HostBuffer(nbytes, AMDGPU.HIP.hipHostAllocDefault)
        else
            nothing
        end
        if backing !== nothing
            ptr = hasproperty(backing, :ptr) ? Ptr{T}(backing.ptr) : convert(Ptr{T}, backing)
            arr = Base.unsafe_wrap(Array, ptr, dims; own=false)
            return arr, backing
        elseif isdefined(AMDGPU, :ROCArray) && AMDGPU.ROCArray !== Array
            backing = AMDGPU.ROCArray{T, N, AMDGPU.Mem.HostBuffer}(undef, dims)
            arr = Base.unsafe_wrap(Array, backing)
            return arr, backing
        end
    end
    return Array{T, N}(undef, dims), nothing
end

function _gpu_pinned_release_backing!(backing)
    backing === nothing && return nothing
    if isdefined(AMDGPU, :Mem) && isdefined(AMDGPU.Mem, :HostBuffer) &&
       backing isa AMDGPU.Mem.HostBuffer && isdefined(AMDGPU.Mem, :free)
        AMDGPU.Mem.free(backing)
    else
        AMDGPU.unsafe_free!(backing)
    end
    return nothing
end

function _gpu_backend_is_pinned(arr::Array)
    isempty(arr) && return false
    if isdefined(AMDGPU, :Mem) && isdefined(AMDGPU.Mem, :is_pinned)
        return AMDGPU.Mem.is_pinned(pointer(arr))
    end
    return false
end

@eval function gpu_copy_d2h_async!(
    dst_host::Array{T}, doffs::Integer, src_dev::ROCArray{T}, soffs::Integer, count::Integer;
    stream=gpu_comm_stream(),
) where {T}
    count == 0 && return dst_host
    count > 0 || throw(ArgumentError("copy element count must be non-negative, got $count"))
    (1 <= doffs && doffs + count - 1 <= length(dst_host)) || throw(BoundsError(dst_host, doffs + count - 1))
    (1 <= soffs && soffs + count - 1 <= length(src_dev)) || throw(BoundsError(src_dev, soffs + count - 1))
    if !(src_dev isa Array) && hasfield(typeof(src_dev), :buf) &&
       (isdefined(AMDGPU.HIP, :hipMemcpyDtoHAsync) || isdefined(AMDGPU.HIP, :hipMemcpyAsync) ||
        isdefined(AMDGPU.HIP, :hipMemcpyWithStream))
        s = stream === nothing ? AMDGPU.stream() : stream
        elem_bytes = _gpu_elem_sizeof(T)
        nbytes = Int(count) * elem_bytes
        GC.@preserve dst_host src_dev begin
            src_ptr = _rocm_raw_device_ptr(src_dev) + (Int(soffs) - 1) * elem_bytes
            dst_ptr = Ptr{Cvoid}(pointer(dst_host, doffs))
            if isdefined(AMDGPU.HIP, :hipMemcpyDtoHAsync)
                _rocm_hip_check(AMDGPU.HIP.hipMemcpyDtoHAsync(dst_ptr, src_ptr, Csize_t(nbytes), s))
            elseif isdefined(AMDGPU.HIP, :hipMemcpyAsync)
                _rocm_hip_check(AMDGPU.HIP.hipMemcpyAsync(dst_ptr, src_ptr, Csize_t(nbytes), AMDGPU.HIP.hipMemcpyDeviceToHost, s))
            else
                _rocm_hip_check(AMDGPU.HIP.hipMemcpyWithStream(dst_ptr, src_ptr, Csize_t(nbytes), AMDGPU.HIP.hipMemcpyDeviceToHost, s))
            end
        end
    else
        copyto!(dst_host, doffs, src_dev, soffs, count)
    end
    return dst_host
end

@eval function gpu_copy_h2d_async!(
    dst_dev::ROCArray{T}, doffs::Integer, src_host::Array{T}, soffs::Integer, count::Integer;
    stream=gpu_comm_stream(),
) where {T}
    count == 0 && return dst_dev
    count > 0 || throw(ArgumentError("copy element count must be non-negative, got $count"))
    (1 <= doffs && doffs + count - 1 <= length(dst_dev)) || throw(BoundsError(dst_dev, doffs + count - 1))
    (1 <= soffs && soffs + count - 1 <= length(src_host)) || throw(BoundsError(src_host, soffs + count - 1))
    if !(dst_dev isa Array) && hasfield(typeof(dst_dev), :buf) &&
       (isdefined(AMDGPU.HIP, :hipMemcpyHtoDAsync) || isdefined(AMDGPU.HIP, :hipMemcpyAsync) ||
        isdefined(AMDGPU.HIP, :hipMemcpyWithStream))
        s = stream === nothing ? AMDGPU.stream() : stream
        elem_bytes = _gpu_elem_sizeof(T)
        nbytes = Int(count) * elem_bytes
        GC.@preserve dst_dev src_host begin
            dst_ptr = _rocm_raw_device_ptr(dst_dev) + (Int(doffs) - 1) * elem_bytes
            src_ptr = Ptr{Cvoid}(pointer(src_host, soffs))
            if isdefined(AMDGPU.HIP, :hipMemcpyHtoDAsync)
                _rocm_hip_check(AMDGPU.HIP.hipMemcpyHtoDAsync(dst_ptr, src_ptr, Csize_t(nbytes), s))
            elseif isdefined(AMDGPU.HIP, :hipMemcpyAsync)
                _rocm_hip_check(AMDGPU.HIP.hipMemcpyAsync(dst_ptr, src_ptr, Csize_t(nbytes), AMDGPU.HIP.hipMemcpyHostToDevice, s))
            else
                _rocm_hip_check(AMDGPU.HIP.hipMemcpyWithStream(dst_ptr, src_ptr, Csize_t(nbytes), AMDGPU.HIP.hipMemcpyHostToDevice, s))
            end
        end
    else
        copyto!(dst_dev, doffs, src_host, soffs, count)
    end
    return dst_dev
end


function gpu_zeros(T::Type, dims...)
    return AMDGPU.zeros(T, dims...)
end

function gpu_device_id()
    return AMDGPU.device()
end

"""Return `(free_bytes, total_bytes)` of active ROCm device memory."""
function gpu_memory_info()
    if isdefined(AMDGPU, :HIP) && isdefined(AMDGPU.HIP, :hipMemGetInfo)
        free_ref = Ref{Csize_t}(0)
        total_ref = Ref{Csize_t}(0)
        _rocm_hip_check(AMDGPU.HIP.hipMemGetInfo(free_ref, total_ref))
        return (UInt64(free_ref[]), UInt64(total_ref[]))
    elseif isdefined(AMDGPU, :Mem) && isdefined(AMDGPU.Mem, :info)
        f, t = AMDGPU.Mem.info()
        return (UInt64(f), UInt64(t))
    end
    return (UInt64(0), UInt64(0))
end

gpu_configure_memory_pool!() = _rocm_configure_memory_pool_impl!(AMDGPU)
gpu_reclaim!(; keep_bytes::Integer=0) =
    _rocm_reclaim_impl!(AMDGPU, keep_bytes; sync_fn=gpu_sync, check_fn=_rocm_hip_check)
gpu_memory_pool_stats() = _rocm_memory_pool_stats_impl(AMDGPU)

function gpu_execution_context_identity()
    context=AMDGPU.context()
    return (device=AMDGPU.device(),context=UInt(context.context),
        stream=UInt(Base.unsafe_convert(Ptr{Cvoid},AMDGPU.stream())))
end

# ═══════════════════════════════════════════════════════
# CPU Multi-Threaded Backend
# ═══════════════════════════════════════════════════════
else  # USE_CPU

const GPUArray = Array
const GPUVector{T} = Vector{T}

# ── Thread-safe kernel context via task_local_storage ──
# Each Julia thread maintains its own blockIdx/blockDim/threadIdx,
# enabling safe parallel execution of GPU-style kernels on CPU.
const _CPU_CTX_ZERO = (x=Int32(1), y=Int32(1), z=Int32(1))

# Pad each thread's context past one 64-byte cache line to prevent false sharing
# when concurrent CPU worker threads update `threadIdx` inside `@gpu_launch`.
mutable struct _CPUKernelContext
    active::Bool
    gridDim::NamedTuple{(:x,:y,:z), Tuple{Int32,Int32,Int32}}
    blockIdx::NamedTuple{(:x,:y,:z), Tuple{Int32,Int32,Int32}}
    blockDim::NamedTuple{(:x,:y,:z), Tuple{Int32,Int32,Int32}}
    threadIdx::NamedTuple{(:x,:y,:z), Tuple{Int32,Int32,Int32}}
    _pad::NTuple{8, Int64}
end
_CPUKernelContext() = _CPUKernelContext(
    false, _CPU_CTX_ZERO, _CPU_CTX_ZERO, _CPU_CTX_ZERO, _CPU_CTX_ZERO,
    (0, 0, 0, 0, 0, 0, 0, 0),
)

const _CPU_KERNEL_CTXS = [_CPUKernelContext() for _ in 1:max(128, Threads.maxthreadid() * 2)]
const _CPU_KERNEL_CTXS_LOCK = ReentrantLock()

@inline function _cpu_kernel_ctx()::Union{Nothing, _CPUKernelContext}
    tid = Threads.threadid()
    ctxs = _CPU_KERNEL_CTXS
    tid <= length(ctxs) || return nothing
    ctx = @inbounds ctxs[tid]
    return ctx.active ? ctx : nothing
end

function _ensure_cpu_kernel_ctx!()::_CPUKernelContext
    tid = Threads.threadid()
    ctxs = _CPU_KERNEL_CTXS
    if tid > length(ctxs)
        lock(_CPU_KERNEL_CTXS_LOCK) do
            while length(ctxs) < tid
                push!(ctxs, _CPUKernelContext())
            end
        end
    end
    return @inbounds ctxs[tid]
end

@inline function gridDim()
    ctx = _cpu_kernel_ctx()
    ctx !== nothing && return ctx.gridDim
    return task_local_storage(:_cpu_gridDim)::NamedTuple{(:x,:y,:z), Tuple{Int32,Int32,Int32}}
end
@inline function blockIdx()
    ctx = _cpu_kernel_ctx()
    ctx !== nothing && return ctx.blockIdx
    return task_local_storage(:_cpu_blockIdx)::NamedTuple{(:x,:y,:z), Tuple{Int32,Int32,Int32}}
end
@inline function blockDim()
    ctx = _cpu_kernel_ctx()
    ctx !== nothing && return ctx.blockDim
    return task_local_storage(:_cpu_blockDim)::NamedTuple{(:x,:y,:z), Tuple{Int32,Int32,Int32}}
end
@inline function threadIdx()
    ctx = _cpu_kernel_ctx()
    ctx !== nothing && return ctx.threadIdx
    return task_local_storage(:_cpu_threadIdx)::NamedTuple{(:x,:y,:z), Tuple{Int32,Int32,Int32}}
end

"""
    @gpu_launch threads=t blocks=b kernel(args...)

CPU backend: distributes GPU blocks across CPU threads via Threads.@threads.
Threads within each block run serially (mirrors GPU warp-sequential semantics).
Thread context (blockIdx, blockDim, threadIdx) is stored per-task for safety.

Supports both 3D tuple and scalar thread/block specifications:
  @gpu_launch threads=(8,4,4) blocks=(17,50,10) my_kernel(args...)
  @gpu_launch threads=256 blocks=100 my_1d_kernel(args...)
"""
macro gpu_launch(ex...)
    threads_expr = nothing
    blocks_expr = nothing
    call = nothing
    for e in ex
        if e isa Expr && e.head == :(=)
            if e.args[1] in (:threads, :groupsize)
                threads_expr = e.args[2]
            elseif e.args[1] in (:blocks, :gridsize)
                blocks_expr = e.args[2]
            end
        else
            call = e
        end
    end
    kernel_func = call.args[1]
    kernel_args = call.args[2:end]

    ensure_sym = GlobalRef(@__MODULE__, :_ensure_cpu_kernel_ctx!)
    th_s = gensym(:th); bl_s = gensym(:bl)
    tx_s = gensym(:tx); ty_s = gensym(:ty); tz_s = gensym(:tz)
    bx_s = gensym(:bx); by_s = gensym(:by); bz_s = gensym(:bz)
    bdim_s = gensym(:bdim); gdim_s = gensym(:gdim)
    tb_s = gensym(:total_blocks); nynz_s = gensym(:ny_nz); nz_s = gensym(:nz_int)
    fn_s = gensym(:kernel_fn); runner_s = gensym(:cpu_launch_runner)

    p_fn = gensym(:p_fn)
    p_tx = gensym(:p_tx); p_ty = gensym(:p_ty); p_tz = gensym(:p_tz)
    p_bdim = gensym(:p_bdim); p_gdim = gensym(:p_gdim)
    p_tb = gensym(:p_tb); p_nynz = gensym(:p_nynz); p_nz = gensym(:p_nz)

    # Use distinct lexical symbols per branch so `Threads.@threads` never captures
    # outer mutable bindings into a shared `Core.Box` across worker tasks.
    ctx1 = gensym(:cpu_ctx1); pa1 = gensym(:prev_active1)
    pg1 = gensym(:prev_gdim1); pb1 = gensym(:prev_bdim1)
    pbi1 = gensym(:prev_bidx1); pti1 = gensym(:prev_tidx1)
    fl1 = gensym(:flat1); bi1 = gensym(:bi1); bj1 = gensym(:bj1); bk1 = gensym(:bk1)
    ti1 = gensym(:ti1); tj1 = gensym(:tj1); tk1 = gensym(:tk1)

    ctx2 = gensym(:cpu_ctx2); pa2 = gensym(:prev_active2)
    pg2 = gensym(:prev_gdim2); pb2 = gensym(:prev_bdim2)
    pbi2 = gensym(:prev_bidx2); pti2 = gensym(:prev_tidx2)
    fl2 = gensym(:flat2); bi2 = gensym(:bi2); bj2 = gensym(:bj2); bk2 = gensym(:bk2)
    ti2 = gensym(:ti2); tj2 = gensym(:tj2); tk2 = gensym(:tk2)

    has_kw_or_params = any(a -> a isa Expr && (a.head === :parameters || a.head === :kw), kernel_args)
    has_splat = any(a -> a isa Expr && a.head === :..., kernel_args)
    if has_kw_or_params
        arg_let_bindings = Expr[]
        runner_extra_params = Symbol[]
        runner_extra_args = Symbol[]
        inner_call = :($p_fn($(kernel_args...)))
    elseif has_splat
        arg_tup_s = gensym(:kernel_args_tup)
        p_tup = gensym(:p_args_tup)
        arg_let_bindings = [:($arg_tup_s = ($(kernel_args...),))]
        runner_extra_params = [p_tup]
        runner_extra_args = [arg_tup_s]
        inner_call = :($p_fn($p_tup...))
    else
        # Evaluate each kernel argument once at launch and pass positionally into
        # `runner_s` so untyped caller fields trigger at most one dispatch per launch.
        val_syms = [gensym(Symbol(:karg_, idx)) for idx in eachindex(kernel_args)]
        param_syms = [gensym(Symbol(:p_karg_, idx)) for idx in eachindex(kernel_args)]
        arg_let_bindings = [:($(val_syms[idx]) = $(kernel_args[idx])) for idx in eachindex(kernel_args)]
        runner_extra_params = param_syms
        runner_extra_args = val_syms
        inner_call = :($p_fn($(param_syms...)))
    end

    return esc(quote
        let $th_s = $(threads_expr), $bl_s = $(blocks_expr),
            $fn_s = $(kernel_func),
            $(arg_let_bindings...)
            # Normalize scalar -> 3-tuple (handles 1D kernels like LU-SGS plane sweeps)
            $tx_s = Int32($th_s isa Integer ? $th_s : $th_s[1])
            $ty_s = Int32($th_s isa Integer ? 1     : (length($th_s) >= 2 ? $th_s[2] : 1))
            $tz_s = Int32($th_s isa Integer ? 1     : (length($th_s) >= 3 ? $th_s[3] : 1))
            $bx_s = Int32($bl_s isa Integer ? $bl_s : $bl_s[1])
            $by_s = Int32($bl_s isa Integer ? 1     : (length($bl_s) >= 2 ? $bl_s[2] : 1))
            $bz_s = Int32($bl_s isa Integer ? 1     : (length($bl_s) >= 3 ? $bl_s[3] : 1))

            $bdim_s = (x=$tx_s, y=$ty_s, z=$tz_s)
            $gdim_s = (x=$bx_s, y=$by_s, z=$bz_s)
            $tb_s = Int($bx_s) * Int($by_s) * Int($bz_s)
            $nynz_s = Int($by_s) * Int($bz_s)
            $nz_s = Int($bz_s)

            function $runner_s($p_fn, $p_tx::Int32, $p_ty::Int32, $p_tz::Int32,
                               $p_bdim, $p_gdim, $p_tb::Int, $p_nynz::Int, $p_nz::Int,
                               $(runner_extra_params...))
                # Distribute blocks across CPU threads; threads within block run
                # with `_ti` innermost for contiguous column-major memory & SIMD.
                if $p_tb <= 1 || Threads.nthreads() == 1
                    if $p_tb > 0
                        let $ctx1 = $ensure_sym(),
                            $pa1 = $ctx1.active,
                            $pg1 = $ctx1.gridDim,
                            $pb1 = $ctx1.blockDim,
                            $pbi1 = $ctx1.blockIdx,
                            $pti1 = $ctx1.threadIdx
                            $ctx1.active = true
                            $ctx1.gridDim = $p_gdim
                            $ctx1.blockDim = $p_bdim
                            try
                                for $fl1 in 1:$p_tb
                                    $bi1 = Int32(Base.div($fl1 - 1, $p_nynz) + 1)
                                    $bj1 = Int32(Base.div(($fl1 - 1) % $p_nynz, $p_nz) + 1)
                                    $bk1 = Int32(($fl1 - 1) % $p_nz + 1)
                                    $ctx1.blockIdx = (x=$bi1, y=$bj1, z=$bk1)
                                    for $tk1 = Int32(1):$p_tz
                                        for $tj1 = Int32(1):$p_ty
                                            for $ti1 = Int32(1):$p_tx
                                                $ctx1.threadIdx = (x=$ti1, y=$tj1, z=$tk1)
                                                $inner_call
                                            end
                                        end
                                    end
                                end
                            finally
                                $ctx1.active = $pa1
                                $ctx1.gridDim = $pg1
                                $ctx1.blockDim = $pb1
                                $ctx1.blockIdx = $pbi1
                                $ctx1.threadIdx = $pti1
                            end
                        end
                    end
                else
                    Threads.@threads :static for $fl2 in 1:$p_tb
                        let $ctx2 = $ensure_sym(),
                            $pa2 = $ctx2.active,
                            $pg2 = $ctx2.gridDim,
                            $pb2 = $ctx2.blockDim,
                            $pbi2 = $ctx2.blockIdx,
                            $pti2 = $ctx2.threadIdx,
                            $bi2 = Int32(Base.div($fl2 - 1, $p_nynz) + 1),
                            $bj2 = Int32(Base.div(($fl2 - 1) % $p_nynz, $p_nz) + 1),
                            $bk2 = Int32(($fl2 - 1) % $p_nz + 1)
                            $ctx2.active = true
                            $ctx2.gridDim = $p_gdim
                            $ctx2.blockDim = $p_bdim
                            $ctx2.blockIdx = (x=$bi2, y=$bj2, z=$bk2)
                            try
                                for $tk2 = Int32(1):$p_tz
                                    for $tj2 = Int32(1):$p_ty
                                        for $ti2 = Int32(1):$p_tx
                                            $ctx2.threadIdx = (x=$ti2, y=$tj2, z=$tk2)
                                            $inner_call
                                        end
                                    end
                                end
                            finally
                                $ctx2.active = $pa2
                                $ctx2.gridDim = $pg2
                                $ctx2.blockDim = $pb2
                                $ctx2.blockIdx = $pbi2
                                $ctx2.threadIdx = $pti2
                            end
                        end
                    end
                end
                return nothing
            end
            $runner_s($fn_s, $tx_s, $ty_s, $tz_s, $bdim_s, $gdim_s, $tb_s, $nynz_s, $nz_s,
                      $(runner_extra_args...))
        end
    end)
end

macro gpu_launch_stream(stream_expr, ex...)
    return esc(Expr(:macrocall, Symbol("@gpu_launch"), __source__, ex...))
end

gpu_sync()               = nothing
gpu_allowscalar(b::Bool) = nothing
gpu_stream_create()      = nothing
gpu_comm_stream_create() = nothing
gpu_comm_stream()        = nothing
gpu_comm_events()        = (nothing, nothing)
gpu_comm_h2d_event()     = nothing
gpu_comm_stream_sync()   = nothing
gpu_stream_sync(s)       = nothing
gpu_stream()             = nothing
gpu_unsafe_free!(a)      = nothing
gpu_event_create()       = nothing
gpu_event_record!(ev)    = nothing
gpu_event_record!(ev, s) = nothing
gpu_event_sync!(ev)      = nothing
gpu_event_isdone(ev)     = true
gpu_stream_wait_event!(s, ev) = nothing
gpu_array_device(a)      = "CPU"
gpu_concurrent_device_view(a) = a

_gpu_pinned_alloc_raw(::Type{T}, dims::NTuple{N, Int}) where {T, N} =
    (Array{T, N}(undef, dims), nothing)
_gpu_pinned_release_backing!(backing) = nothing
_gpu_backend_is_pinned(arr::Array) = false

function gpu_zeros(T::Type, dims...)
    return zeros(T, dims...)
end

function gpu_device_id()
    return "CPU"
end

"""Return `(0, 0)` on CPU backend."""
gpu_memory_info() = (UInt64(0), UInt64(0))
gpu_configure_memory_pool!() = nothing
gpu_reclaim!(; keep_bytes::Integer=0) = nothing
gpu_memory_pool_stats() = (UInt64(0), UInt64(0))

macro gpu_static_shmem(T, dims)
    return :(Array{$(esc(T))}(undef, $(esc(dims))))
end
@inline gpu_sync_threads() = nothing

gpu_execution_context_identity()=nothing

end  # if USE_CUDA / USE_ROCM / USE_CPU

function _gpu_env_string(name::AbstractString, default::AbstractString)::String
    env = isdefined(@__MODULE__, :ENV) ? getfield(@__MODULE__, :ENV) : Base.ENV
    return String(get(env, name, default))
end

function _rocm_eager_gc_enabled()::Bool
    raw = lowercase(strip(_gpu_env_string("OPENCFD_ROCM_EAGER_GC", "0")))
    return raw in ("1", "true", "yes", "on")
end

function _rocm_pool_release_threshold_mb()::Int
    raw = lowercase(strip(_gpu_env_string("OPENCFD_ROCM_POOL_RELEASE_THRESHOLD_MB", "256")))
    raw in ("off", "none", "false", "disabled") && return -1
    parsed = tryparse(Int, raw)
    return parsed === nothing ? 256 : (parsed < 0 ? -1 : parsed)
end

function _rocm_reclaim_interval()::Int
    raw = lowercase(strip(_gpu_env_string("OPENCFD_ROCM_RECLAIM_INTERVAL", "1")))
    raw in ("0", "off", "none", "false", "disabled") && return 0
    parsed = tryparse(Int, raw)
    return parsed === nothing ? 1 : max(0, parsed)
end

function _rocm_reclaim_low_water_mb()::Int
    raw = lowercase(strip(_gpu_env_string("OPENCFD_ROCM_RECLAIM_LOW_WATER_MB", "1536")))
    raw in ("0", "off", "none", "false", "disabled") && return 0
    parsed = tryparse(Int, raw)
    return parsed === nothing ? 1536 : max(0, parsed)
end

function _rocm_reclaim_critical_mb()::Int
    raw = lowercase(strip(_gpu_env_string("OPENCFD_ROCM_RECLAIM_CRITICAL_MB", "1024")))
    raw in ("0", "off", "none", "false", "disabled") && return 0
    parsed = tryparse(Int, raw)
    return parsed === nothing ? 1024 : max(0, parsed)
end

function _rocm_reclaim_full_gc_cooldown()::Int
    raw = strip(_gpu_env_string("OPENCFD_ROCM_RECLAIM_FULL_GC_COOLDOWN", "5"))
    parsed = tryparse(Int, raw)
    return parsed === nothing ? 5 : max(1, parsed)
end

function _rocm_configure_memory_pool_impl!(amdgpu_mod)
    eager_gc = _rocm_eager_gc_enabled()
    if isdefined(amdgpu_mod, :EAGER_GC)
        ref = getfield(amdgpu_mod, :EAGER_GC)
        if ref isa Base.RefValue{Bool}
            ref[] = eager_gc
        end
    end
    dev = amdgpu_mod.device()
    pool = if isdefined(amdgpu_mod, :Mem) && isdefined(amdgpu_mod.Mem, :pool_create)
        amdgpu_mod.Mem.pool_create(dev)
    elseif isdefined(amdgpu_mod, :HIP) && isdefined(amdgpu_mod.HIP, :memory_pool)
        amdgpu_mod.HIP.memory_pool(dev)
    else
        nothing
    end
    threshold_mb = _rocm_pool_release_threshold_mb()
    if pool !== nothing && threshold_mb >= 0 &&
       isdefined(amdgpu_mod, :HIP) &&
       isdefined(amdgpu_mod.HIP, :attribute!) &&
       isdefined(amdgpu_mod.HIP, :hipMemPoolAttrReleaseThreshold)
        try
            amdgpu_mod.HIP.attribute!(
                pool,
                amdgpu_mod.HIP.hipMemPoolAttrReleaseThreshold,
                UInt64(threshold_mb) * UInt64(1_048_576),
            )
        catch err
            @warn "Unable to set ROCm HIP memory pool release threshold" threshold_mb exception=(err, catch_backtrace()) maxlog=1
        end
    end
    return pool
end

function _rocm_reclaim_impl!(amdgpu_mod, keep_bytes::Integer=0;
        sync_fn=gpu_sync, check_fn=(_ -> nothing))
    keep_u64 = UInt64(max(Int64(0), Int64(keep_bytes)))
    if isdefined(amdgpu_mod, :HIP) && isdefined(amdgpu_mod.HIP, :hipDeviceSynchronize)
        check_fn(amdgpu_mod.HIP.hipDeviceSynchronize())
    else
        sync_fn()
    end
    if isdefined(amdgpu_mod, :HIP) &&
       isdefined(amdgpu_mod.HIP, :memory_pool) &&
       isdefined(amdgpu_mod.HIP, :trim)
        pool = amdgpu_mod.HIP.memory_pool(amdgpu_mod.device())
        amdgpu_mod.HIP.trim(pool, keep_u64)
    elseif isdefined(amdgpu_mod, :HIP) && isdefined(amdgpu_mod.HIP, :reclaim)
        amdgpu_mod.HIP.reclaim(keep_u64)
    end
    return nothing
end

function _rocm_memory_pool_stats_impl(amdgpu_mod)
    if isdefined(amdgpu_mod, :HIP) &&
       isdefined(amdgpu_mod.HIP, :memory_pool) &&
       isdefined(amdgpu_mod.HIP, :used_memory) &&
       isdefined(amdgpu_mod.HIP, :reserved_memory)
        try
            pool = amdgpu_mod.HIP.memory_pool(amdgpu_mod.device())
            return (
                UInt64(amdgpu_mod.HIP.used_memory(pool)),
                UInt64(amdgpu_mod.HIP.reserved_memory(pool)),
            )
        catch
        end
    end
    return (UInt64(0), UInt64(0))
end

# Device-side atomics used by diagnostic kernels.  Keep these behind the
# backend layer so CT code does not depend directly on CUDA intrinsics.
@inline function _rocm_atomic_cas_ptr(ptr::Core.LLVMPtr{T,AS}, compare::T, value::T) where {T<:Base.IEEEFloat,AS}
    U = sizeof(T) == 4 ? UInt32 : UInt64
    old_bits = AMDGPU.Device.llvm_atomic_cas(
        reinterpret(Core.LLVMPtr{U,AS}, ptr),
        reinterpret(U, compare),
        reinterpret(U, value),
    )
    return reinterpret(T, old_bits)
end
@inline function _rocm_atomic_cas_ptr(ptr, compare::T, value::T) where {T}
    return AMDGPU.Device.llvm_atomic_cas(ptr, compare, value)
end

@inline function gpu_atomic_cas!(array, index::Integer, compare::T, value::T) where {T}
    @static if USE_CUDA
        return CUDA.atomic_cas!(pointer(array, index), compare, value)
    elseif USE_ROCM
        return _rocm_atomic_cas_ptr(
            pointer(array, index), compare, value,
        )
    else
        return Core.Intrinsics.atomic_pointerreplace(
            pointer(array, index), compare, value,
            :acquire_release, :acquire,
        ).old
    end
end

@inline function gpu_atomic_add!(array, index::Integer, increment::T) where {T}
    pointer_value = pointer(array, index)
    @static if USE_CUDA
        return CUDA.atomic_add!(pointer_value, increment)
    else
        old = @inbounds array[index]
        while true
            observed = gpu_atomic_cas!(array, index, old, old + increment)
            observed === old && return old
            old = observed
        end
    end
end

@inline function gpu_atomic_max!(array, index::Integer, candidate::T) where {T}
    # CUDA provides no floating-point atomic_max primitive, so both backends
    # use the same CAS-based compare-exchange loop (gpu_atomic_cas! is
    # backend-agnostic).  Integer and float payloads both work.
    old = @inbounds array[index]
    while candidate > old
        observed = gpu_atomic_cas!(array, index, old, max(old, candidate))
        observed === old && return old
        old = observed
    end
    return old
end

# ═══════════════════════════════════════════════════════
# Backend-agnostic pinned host memory, async DMA & utilities
# ═══════════════════════════════════════════════════════

mutable struct _PinnedHostLease
    backing::Any
    nbytes::Int
    Base.@atomic released::Bool
end

const _PINNED_HOST_LOCK = ReentrantLock()
# Key by `objectid(arr)` + `WeakRef(arr)` rather than `WeakKeyDict`: `WeakKeyDict`
# hashes mutable `Array`s by element contents, so mutating buffer values before
# `gpu_pinned_free!` would break lookup and leak the pinned backing until GC.
const _PINNED_HOST_LEASES = Dict{UInt, Tuple{WeakRef, _PinnedHostLease}}()

function _prune_dead_pinned_leases_locked!()
    length(_PINNED_HOST_LEASES) > 256 || return nothing
    for (k, entry) in collect(_PINNED_HOST_LEASES)
        if entry[1].value === nothing || (Base.@atomic entry[2].released)
            delete!(_PINNED_HOST_LEASES, k)
        end
    end
    return nothing
end

function _register_pinned_host!(arr::Array, backing, nbytes::Int)
    backing === nothing && return arr
    lease = _PinnedHostLease(backing, nbytes, false)
    key = objectid(arr)
    Base.@lock _PINNED_HOST_LOCK begin
        _prune_dead_pinned_leases_locked!()
        _PINNED_HOST_LEASES[key] = (WeakRef(arr), lease)
    end
    finalizer(arr) do _
        # Lock-free atomic release so GC finalization can never deadlock.
        _, ok = Base.@atomicreplace lease.released false => true
        ok || return nothing
        b = lease.backing
        lease.backing = nothing
        b === nothing || _gpu_pinned_release_backing!(b)
        return nothing
    end
    return arr
end

"""
    gpu_pinned_alloc(::Type{T}, dims...) -> Array{T, N}

Allocate an `Array{T, N}` backed by page-locked (pinned) host memory on CUDA
and ROCm so async H2D/D2H DMA engines can transfer directly without driver
bounce buffers. Returns a regular `Array{T, N}` with zero overhead on CPU.
"""
function gpu_pinned_alloc(::Type{T}, dims::NTuple{N, Integer}) where {T, N}
    isbitstype(T) || throw(ArgumentError("gpu_pinned_alloc requires an isbits element type, got $T"))
    dims_int = Int.(dims)
    all(>=(0), dims_int) || throw(ArgumentError("gpu_pinned_alloc dimensions must be non-negative, got $dims_int"))
    nelems = prod(dims_int)
    (USE_CPU || nelems == 0) && return Array{T, N}(undef, dims_int)
    arr, backing = _gpu_pinned_alloc_raw(T, dims_int)
    return _register_pinned_host!(arr, backing, nelems * _gpu_elem_sizeof(T))
end
gpu_pinned_alloc(::Type{T}, dims::Vararg{Integer, N}) where {T, N} =
    gpu_pinned_alloc(T, dims)

"""
    gpu_pinned_zeros(::Type{T}, dims...) -> Array{T, N}

Zero-initialized page-locked host array (regular `zeros(T, dims...)` on CPU).
"""
function gpu_pinned_zeros(::Type{T}, dims::NTuple{N, Integer}) where {T, N}
    arr = gpu_pinned_alloc(T, dims)
    fill!(arr, zero(T))
    return arr
end
gpu_pinned_zeros(::Type{T}, dims::Vararg{Integer, N}) where {T, N} =
    gpu_pinned_zeros(T, dims)

"""
    gpu_pinned_free!(arr) -> Bool

Explicitly release the page-locked host backing for `arr` if registered.
Returns `true` if a pinned backing was released, `false` otherwise (safe no-op
on CPU or non-pinned arrays). Caller must not access `arr` after freeing.
"""
function gpu_pinned_free!(arr)
    USE_CPU && return false
    arr isa Array || return false
    key = objectid(arr)
    lease = Base.@lock _PINNED_HOST_LOCK begin
        entry = get(_PINNED_HOST_LEASES, key, nothing)
        if entry !== nothing && entry[1].value === arr
            delete!(_PINNED_HOST_LEASES, key)
            entry[2]
        else
            nothing
        end
    end
    lease === nothing && return false
    _, ok = Base.@atomicreplace lease.released false => true
    ok || return false
    b = lease.backing
    lease.backing = nothing
    b === nothing || _gpu_pinned_release_backing!(b)
    return true
end

"""Return `true` when `arr` is backed by active GPU page-locked host memory."""
function gpu_is_pinned(arr)
    USE_CPU && return false
    arr isa Array || return false
    isempty(arr) && return false
    key = objectid(arr)
    entry = Base.@lock _PINNED_HOST_LOCK get(_PINNED_HOST_LEASES, key, nothing)
    if entry !== nothing && entry[1].value === arr && !(Base.@atomic entry[2].released)
        return true
    end
    return _gpu_backend_is_pinned(arr)
end

"""
    PinnedHostPool(; max_cached_per_bucket::Int=32)

Thread-safe reuse pool for flat 1D page-locked host staging buffers (`Vector{T}`),
avoiding repeated `cuMemHostAlloc`/`hipHostMalloc` syscalls across halo exchanges.
"""
mutable struct PinnedHostPool
    lock::ReentrantLock
    buckets::Dict{Tuple{DataType, Int}, Vector{Any}}
    max_cached_per_bucket::Int
    alloc_count::Int
    reuse_count::Int
end
PinnedHostPool(; max_cached_per_bucket::Int=32) =
    PinnedHostPool(ReentrantLock(), Dict{Tuple{DataType, Int}, Vector{Any}}(),
                   max(1, max_cached_per_bucket), 0, 0)

function gpu_pinned_acquire!(pool::PinnedHostPool, ::Type{T}, n::Integer) where {T}
    n_int = Int(n)
    n_int >= 0 || throw(ArgumentError("buffer length must be non-negative, got $n_int"))
    key = (T, n_int)
    buf = Base.@lock pool.lock begin
        bucket = get(pool.buckets, key, nothing)
        if bucket !== nothing && !isempty(bucket)
            pool.reuse_count += 1
            pop!(bucket)
        else
            nothing
        end
    end
    buf !== nothing && return buf::Vector{T}
    fresh = gpu_pinned_alloc(T, n_int)
    Base.@lock pool.lock begin
        pool.alloc_count += 1
    end
    return fresh
end

function gpu_pinned_release!(pool::PinnedHostPool, buf::Vector{T}) where {T}
    key = (T, length(buf))
    stored = Base.@lock pool.lock begin
        bucket = get!(pool.buckets, key) do
            Any[]
        end
        if length(bucket) < pool.max_cached_per_bucket
            push!(bucket, buf)
            true
        else
            false
        end
    end
    stored || gpu_pinned_free!(buf)
    return stored
end

function gpu_pinned_pool_clear!(pool::PinnedHostPool)
    to_free = Any[]
    Base.@lock pool.lock begin
        for bucket in values(pool.buckets)
            append!(to_free, bucket)
        end
        empty!(pool.buckets)
    end
    for buf in to_free
        gpu_pinned_free!(buf)
    end
    return length(to_free)
end

function gpu_pinned_pool_stats(pool::PinnedHostPool)
    Base.@lock pool.lock begin
        cached = sum(length, values(pool.buckets); init=0)
        return (alloc_count=pool.alloc_count, reuse_count=pool.reuse_count, cached_buffers=cached)
    end
end

function gpu_copy_d2h_async!(
    dst_host::AbstractArray{T}, doffs::Integer, src_dev::AbstractArray{T}, soffs::Integer, count::Integer;
    stream=gpu_comm_stream(),
) where {T}
    count == 0 && return dst_host
    count > 0 || throw(ArgumentError("copy element count must be non-negative, got $count"))
    (1 <= doffs && doffs + count - 1 <= length(dst_host)) || throw(BoundsError(dst_host, doffs + count - 1))
    (1 <= soffs && soffs + count - 1 <= length(src_dev)) || throw(BoundsError(src_dev, soffs + count - 1))
    copyto!(dst_host, doffs, src_dev, soffs, count)
    return dst_host
end

function gpu_copy_h2d_async!(
    dst_dev::AbstractArray{T}, doffs::Integer, src_host::AbstractArray{T}, soffs::Integer, count::Integer;
    stream=gpu_comm_stream(),
) where {T}
    count == 0 && return dst_dev
    count > 0 || throw(ArgumentError("copy element count must be non-negative, got $count"))
    (1 <= doffs && doffs + count - 1 <= length(dst_dev)) || throw(BoundsError(dst_dev, doffs + count - 1))
    (1 <= soffs && soffs + count - 1 <= length(src_host)) || throw(BoundsError(src_host, soffs + count - 1))
    copyto!(dst_dev, doffs, src_host, soffs, count)
    return dst_dev
end

function gpu_copy_d2h_async!(dst_host::AbstractArray{T}, src_dev::AbstractArray{T}; stream=gpu_comm_stream()) where {T}
    length(dst_host) == length(src_dev) || throw(DimensionMismatch("destination length $(length(dst_host)) != source length $(length(src_dev))"))
    return gpu_copy_d2h_async!(dst_host, 1, src_dev, 1, length(src_dev); stream=stream)
end

function gpu_copy_h2d_async!(dst_dev::AbstractArray{T}, src_host::AbstractArray{T}; stream=gpu_comm_stream()) where {T}
    length(dst_dev) == length(src_host) || throw(DimensionMismatch("destination length $(length(dst_dev)) != source length $(length(src_host))"))
    return gpu_copy_h2d_async!(dst_dev, 1, src_host, 1, length(src_host); stream=stream)
end

"""Convert GPU array to host Array (works for CuArray, ROCArray, and plain Array)"""
to_host(x::AbstractArray) = Array(x)
to_host(x) = x

"""
    @_rocm_nounroll loop_expr

Attach LLVM loop metadata disabling loop unrolling when compiling for AMDGPU/ROCm (`USE_ROCM === true`),
preserving unmodified loops on CUDA and CPU backends.
"""
macro _rocm_nounroll(ex)
    if isdefined(__module__, :USE_ROCM) && getfield(__module__, :USE_ROCM) === true
        if Meta.isexpr(ex, (:for, :while)) && Meta.isexpr(ex.args[2], :block)
            body = Expr(:block, ex.args[2].args..., Expr(:loopinfo, (Symbol("llvm.loop.unroll.disable"),)))
            return esc(Expr(ex.head, ex.args[1], body))
        end
    end
    return esc(ex)
end

"""Print detected backend info"""
function print_gpu_backend_info()
    if USE_CUDA
        dev = CUDA.device()
        println("  GPU Backend: CUDA (NVIDIA)")
        println("  Device: $(CUDA.name(dev))")
        println("  VRAM: $(round(CUDA.totalmem(dev) / 1024^3, digits=1)) GB")
        println("  Warp size: $WARP_SIZE")
    elseif USE_ROCM
        println("  GPU Backend: ROCm (AMDGPU)")
        try
            println("  Device: $(AMDGPU.device())")
        catch
            println("  Device: (query unavailable)")
        end
        println("  Wavefront size: $WARP_SIZE")
    else
        println("  Backend: CPU Multi-Threaded")
        println("  Threads: $(Threads.nthreads())")
        println("  CPU: $(Sys.cpu_info()[1].model)")
    end
end
