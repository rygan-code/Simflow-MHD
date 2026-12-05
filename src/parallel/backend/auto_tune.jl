# auto_tune.jl — Adaptive Kernel Launch Configuration
# Supports CUDA (NVIDIA), AMDGPU (AMD DCU/ROCm), and CPU backends
# Features:
#   - Per-kernel optimal thread block decomposition via occupancy API (GPU)
#   - Adaptive maxregs: tries multiple register limits, picks best occupancy vs spill trade-off
#   - CPU: returns fixed thread/block config, skips compilation/benchmarking

using Printf
if !USE_CPU
    using Libdl
end

"""
    find_best_3d_block(max_threads, nxp, nyp, nzp; regs=0, pad_ghost=true)

Find the best 3D thread block decomposition for a given max thread count,
balancing occupancy (`regs`), stride-1 coalescing, and grid-fit efficiency.
"""
function find_best_3d_block(
    max_threads::Int, nxp::Int, nyp::Int, nzp::Int;
    regs::Int=0, pad_ghost::Bool=true,
)
    effective_max = max(max_threads, 1)
    best_threads = (1, 1, 1)
    best_score = -Inf
    
    x_candidates = [4, 8, 16, 32, 64]
    y_candidates = [1, 2, 4, 8, 16, 32]
    z_candidates = [1, 2, 4, 8, 16, 32]
    
    nx_tot = pad_ghost ? (nxp + 2*NG) : max(nxp, 1)
    ny_tot = pad_ghost ? (nyp + 2*NG) : max(nyp, 1)
    nz_tot = pad_ghost ? (nzp + 2*NG) : max(nzp, 1)
    coalesce_target = min(WARP_SIZE, max(nx_tot, 1))
    total_cells = nx_tot * ny_tot * nz_tot

    for tx in x_candidates, ty in y_candidates, tz in z_candidates
        total = tx * ty * tz
        if total > effective_max || total < WARP_SIZE
            continue
        end
        
        bx = cld(nx_tot, tx)
        by = cld(ny_tot, ty)
        bz = cld(nz_tot, tz)
        total_blocks = bx * by * bz
        
        total_threads_launched = total_blocks * total
        efficiency = total_cells / total_threads_launched
        
        warp_aligned = (total % WARP_SIZE == 0) ? 0.5 : 0.0
        coalesce_ratio = min(tx, coalesce_target) / coalesce_target
        coalesce_bonus = 2.5 * coalesce_ratio
        yz_tile_bonus = (ty >= 2 && tz >= 2 && ny_tot >= 2 && nz_tot >= 2) ? 0.05 : 0.0
        occ_bonus = (regs > 0 && !USE_CPU) ? (6.0 * compute_occupancy(regs, total)) : 0.0
        score = efficiency * log(total) + (total >= 128 ? 1.0 : 0.0) +
                warp_aligned + coalesce_bonus + yz_tile_bonus + occ_bonus
        
        if score > best_score
            best_score = score
            best_threads = (tx, ty, tz)
        end
    end

    if best_score == -Inf
        for tx in (1, 2, 4, 8, 16, 32, 64), ty in (1, 2, 4, 8, 16, 32), tz in (1, 2, 4, 8, 16, 32)
            total = tx * ty * tz
            total <= effective_max || continue
            bx = cld(nx_tot, tx)
            by = cld(ny_tot, ty)
            bz = cld(nz_tot, tz)
            total_threads_launched = bx * by * bz * total
            efficiency = total_cells / total_threads_launched
            score = efficiency * log(total + 1.0) + total
            if score > best_score
                best_score = score
                best_threads = (tx, ty, tz)
            end
        end
    end
    
    return best_threads
end

function _select_bounded_3d_block(
    optimal::Integer, max_threads::Integer, regs::Integer,
    nxp::Integer, nyp::Integer, nzp::Integer,
)
    hard_limit = max(min(Int(optimal), Int(max_threads)), 1)
    if Int(regs) >= 96 && hard_limit > 256
        hard_limit = 256
    end
    nx_i, ny_i, nz_i = Int(nxp), Int(nyp), Int(nzp)
    regs_i = Int(regs)
    block_3d = find_best_3d_block(hard_limit, nx_i, ny_i, nz_i; regs=regs_i, pad_ghost=USE_CPU)
    while prod(block_3d) > hard_limit && hard_limit > 1
        next_limit = max(1, hard_limit ÷ 2)
        next_limit == hard_limit && break
        hard_limit = next_limit
        block_3d = find_best_3d_block(hard_limit, nx_i, ny_i, nz_i; regs=regs_i, pad_ghost=USE_CPU)
    end
    return hard_limit, block_3d
end

struct KernelConfig
    name::String
    threads::Tuple{Int32, Int32, Int32}
    blocks::Tuple{Int32, Int32, Int32}
    registers::Int
    max_threads::Int
    occupancy::Float64
    maxregs::Int           # 0 = no limit, >0 = register cap applied
    base_registers::Int    # registers without maxregs limit (for spill estimation)
    compiled_kern::Any     # pre-compiled kernel object (for functional launch API)
end

# ═══════════════════════════════════════════════════════
# Backend-specific: compile kernel + query properties
# ═══════════════════════════════════════════════════════

if USE_CUDA
    @eval begin
    """Compile kernel with optional maxregs limit, return (kern, regs, max_threads, optimal_1d)"""
    function _compile_and_query(kernel_func, args...; maxregs::Int=0)
        if maxregs > 0
            kern = @cuda launch=false maxregs=maxregs kernel_func(args...)
        else
            kern = @cuda launch=false kernel_func(args...)
        end
        regs = Int(CUDA.registers(kern))
        max_threads_hw = Int(CUDA.maxthreads(kern))
        # Also cap by register-based limit (65536 regs / SM)
        max_threads_by_regs = regs > 0 ? (65536 ÷ regs) : 1024
        # Round down to warp boundary
        max_threads_by_regs = (max_threads_by_regs ÷ WARP_SIZE) * WARP_SIZE
        max_limit = max(min(max_threads_hw, max_threads_by_regs > 0 ? max_threads_by_regs : max_threads_hw), 1)
        config = launch_configuration(kern.fun)
        optimal = min(Int(config.threads), max_limit, 512)
        if optimal >= WARP_SIZE
            while optimal > WARP_SIZE
                ab = CUDA.active_blocks(kern.fun, optimal)
                if ab > 0; break; end
                next_optimal = max(WARP_SIZE, ((optimal ÷ 2) ÷ WARP_SIZE) * WARP_SIZE)
                next_optimal == optimal && break
                optimal = next_optimal
            end
        else
            optimal = max(optimal, 1)
        end
        return kern, regs, max_limit, optimal, 0
    end
    gpu_device_name() = CUDA.name(CUDA.device())
    end  # @eval

elseif USE_ROCM
    @eval begin
        const _ROCM_HIP_LIB_HANDLE = Ref{Any}(nothing)
        const _ROCM_HIP_FUNC_GET_ATTRIBUTE = Ref{Ptr{Cvoid}}(C_NULL)
        const _ROCM_HIP_FUNC_CHECKED = Ref{Bool}(false)

        function _rocm_hip_func_get_attribute()
            _ROCM_HIP_FUNC_CHECKED[] && return _ROCM_HIP_FUNC_GET_ATTRIBUTE[]
            _ROCM_HIP_FUNC_CHECKED[] = true
            try
                hip_lib = nothing
                for lib_name in ("libamdhip64", "libamdhip64.so", "libamdhip64.so.5")
                    try
                        hip_lib = Libdl.dlopen(lib_name; throw_error=false)
                        if hip_lib !== nothing
                            break
                        end
                    catch
                    end
                end
                if hip_lib === nothing
                    try
                        hip_lib = AMDGPU.HIP.libhip
                    catch
                    end
                end
                if hip_lib !== nothing
                    _ROCM_HIP_LIB_HANDLE[] = hip_lib
                    ptr = Libdl.dlsym(hip_lib, :hipFuncGetAttribute; throw_error=false)
                    if ptr !== nothing
                        _ROCM_HIP_FUNC_GET_ATTRIBUTE[] = ptr
                    end
                end
            catch
                # HIP API query unavailable - continue with C_NULL fallback
            end
            return _ROCM_HIP_FUNC_GET_ATTRIBUTE[]
        end

        function _compile_and_query(kernel_func, args...; maxregs::Int=0)
            kern = @roc launch=false kernel_func(args...)
            
            regs = 0           # VGPRs
            scratch_size = 0   # private segment (spill) size in bytes
            max_threads_hw = 1024
            optimal = 256      # fallback
            
            # ── Query kernel properties via HIP C API ──
            # hipFuncGetAttribute(int* value, hipFunction_attribute attrib, hipFunction_t func)
            # Attributes: NUM_REGS=4, LOCAL_SIZE_BYTES=3, MAX_THREADS_PER_BLOCK=0
            try
                func_handle = kern.fun.handle
                func_get_attr = _rocm_hip_func_get_attribute()
                if func_get_attr !== C_NULL
                    value = Ref{Int32}(0)
                    
                    # Query NUM_REGS (attribute 4)
                    status = ccall(func_get_attr, Int32,
                                   (Ptr{Int32}, Int32, Ptr{Cvoid}),
                                   value, Int32(4), func_handle)
                    if status == 0 && value[] > 0
                        regs = Int(value[])
                    end
                    
                    # Query LOCAL_SIZE_BYTES / scratch (attribute 3)
                    value[] = Int32(0)
                    status = ccall(func_get_attr, Int32,
                                   (Ptr{Int32}, Int32, Ptr{Cvoid}),
                                   value, Int32(3), func_handle)
                    if status == 0 && value[] >= 0
                        scratch_size = Int(value[])
                    end
                    
                    # Query MAX_THREADS_PER_BLOCK (attribute 0)
                    value[] = Int32(0)
                    status = ccall(func_get_attr, Int32,
                                   (Ptr{Int32}, Int32, Ptr{Cvoid}),
                                   value, Int32(0), func_handle)
                    if status == 0 && value[] > 0
                        max_threads_hw = Int(value[])
                    end
                end
            catch e
                # HIP API query failed - continue with defaults
            end

            # ── Compute occupancy for gfx906 ──
            if regs > 0
                # VGPRs allocated in blocks of 4 on gfx906
                vgpr_alloc = cld(regs, 4) * 4
                # 256 VGPRs per SIMD → max waves per SIMD
                waves_per_simd = min(256 ÷ vgpr_alloc, 10)
                waves_per_cu = waves_per_simd * 4  # 4 SIMDs per CU
                max_threads_by_vgpr = waves_per_cu * 64
                max_threads_hw = min(max_threads_hw, max_threads_by_vgpr)
                optimal = min(waves_per_simd * 64, 512)
            end
            
            # Ensure wavefront alignment
            optimal = (optimal ÷ WARP_SIZE) * WARP_SIZE
            if optimal < WARP_SIZE; optimal = WARP_SIZE; end
            
            return kern, regs, max_threads_hw, optimal, scratch_size
        end
        gpu_device_name() = string(AMDGPU.device())
    end

else  # CPU backend
    _compile_and_query(kernel_func, args...; maxregs::Int=0) = (nothing, 0, 1024, 128, 0)
    gpu_device_name() = "CPU ($(Threads.nthreads()) threads)"

end

# ═══════════════════════════════════════════════════════
# Adaptive maxregs search
# ═══════════════════════════════════════════════════════

"""
    compute_occupancy(regs, threads_per_block) → Float64

Estimate SM/CU occupancy (0.0-1.0) from register count and block size.
"""
function _rocm_occupancy(regs::Int, threads_per_block::Int)::Float64
    max_waves_per_simd = 10
    simds_per_cu = 4
    max_waves_per_cu = max_waves_per_simd * simds_per_cu
    max_blocks_per_cu = 16
    waves_in_block = max(cld(threads_per_block, WARP_SIZE), 1)
    if regs > 0
        vgpr_alloc = cld(regs, 4) * 4
        waves_per_simd = min(256 ÷ vgpr_alloc, max_waves_per_simd)
        waves_cap = waves_per_simd * simds_per_cu
        max_blocks = min(waves_cap ÷ waves_in_block, max_blocks_per_cu)
    else
        max_blocks = min(max_waves_per_cu ÷ waves_in_block, max_blocks_per_cu)
    end
    return clamp((max_blocks * waves_in_block) / max_waves_per_cu, 0.0, 1.0)
end

function compute_occupancy(regs, threads_per_block)
    USE_ROCM && return _rocm_occupancy(Int(regs), Int(threads_per_block))
    warps_per_block = cld(threads_per_block, WARP_SIZE)
    max_warps_per_cu = 48
    regs_per_sm = 65536
    @static if USE_CUDA
        try
            dev = CUDA.device()
            max_threads_per_sm = Int(CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR))
            max_warps_per_cu = max(max_threads_per_sm ÷ WARP_SIZE, 1)
            regs_per_sm = Int(CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR))
        catch
        end
    end
    
    if regs <= 0
        return warps_per_block / max_warps_per_cu
    end
    
    # How many blocks fit based on registers?
    regs_per_block = regs * threads_per_block
    blocks_by_regs = regs_per_sm ÷ regs_per_block
    blocks_by_warps = max_warps_per_cu ÷ warps_per_block
    blocks_per_sm = min(blocks_by_regs, blocks_by_warps)
    
    active_warps = blocks_per_sm * warps_per_block
    return min(active_warps / max_warps_per_cu, 1.0)
end

@generated function _rebuild_immutable_struct(::Type{T}, values::Tuple) where {T}
    field_exprs = [:(values[$i]) for i in 1:fieldcount(T)]
    return Expr(:new, T, field_exprs...)
end

function _auto_tune_copy_argument(argument, copies::IdDict)
    isbitstype(typeof(argument)) && return argument
    haskey(copies, argument) && return copies[argument]
    copied = if argument isa Union{Tuple,NamedTuple}
        map(value -> _auto_tune_copy_argument(value, copies), argument)
    elseif argument isa SubArray
        view(_auto_tune_copy_argument(parent(argument), copies),
             map(index -> _auto_tune_copy_argument(index, copies), parentindices(argument))...)
    elseif argument isa Base.ReshapedArray
        reshape(_auto_tune_copy_argument(parent(argument), copies), size(argument))
    elseif argument isa AbstractArray && isbitstype(eltype(argument))
        copy(argument)
    elseif isimmutable(argument) && fieldcount(typeof(argument)) > 0
        T = typeof(argument)
        values = ntuple(i -> _auto_tune_copy_argument(getfield(argument, i), copies), Val(fieldcount(T)))
        _rebuild_immutable_struct(T, values)
    else
        throw(ArgumentError("runtime auto-tuning requires arrays of bits values, tuples, or bits arguments; got $(typeof(argument))"))
    end
    copies[argument] = copied
    return copied
end

function _auto_tune_benchmark_arguments(arguments)
    copies = IdDict{Any,Any}()
    benchmark_arguments = _auto_tune_copy_argument(arguments, copies)
    array_copies = [(original, copied) for (original, copied) in copies if original isa AbstractArray]
    for (original, copied) in array_copies
        Base.mightalias(original, copied) && throw(ArgumentError("runtime auto-tuning requires independent array copies"))
        for (other, other_copy) in array_copies
            if Base.mightalias(original, other) && !Base.mightalias(copied, other_copy)
                throw(ArgumentError("runtime auto-tuning cannot preserve the aliasing of $(typeof(original)) and $(typeof(other))"))
            end
        end
    end
    return benchmark_arguments, array_copies
end

function _auto_tune_reset_arguments!(array_copies)
    for (original, copied) in array_copies
        copyto!(copied, original)
    end
    gpu_sync()
    return nothing
end

function _auto_tune_free_copies!(array_copies)
    isdefined(@__MODULE__, :gpu_unsafe_free!) || return nothing
    try
        gpu_sync()
    catch
    end
    freed = IdDict{Any,Bool}()
    for (_, copied) in array_copies
        root = copied
        while root isa Union{SubArray, Base.ReshapedArray}
            root = parent(root)
        end
        haskey(freed, root) && continue
        freed[root] = true
        try
            gpu_unsafe_free!(root)
        catch
        end
    end
    return nothing
end

"""
    auto_tune_kernel(name, kernel_func, args...; nxp, nyp, nzp)

Adaptive auto-tuning: tries multiple maxregs values, picks the one with
best occupancy-to-spill ratio. Spill cost is estimated as extra registers
that had to be evicted to local memory.

Strategy:
  1. Compile with no limit → get base_regs, base_occupancy
  2. If occupancy < 50%, try lower maxregs candidates
  3. Score = occupancy_gain - spill_penalty
  4. Pick highest scoring config

ROCm benchmarks use isolated array copies, preserving repeated arguments and
parent-backed views. Each launch starts from the caller's original values;
reset copies are excluded from timing. Unsupported alias layouts fail before
any benchmark launch rather than changing the kernel's semantics.
"""
function _auto_tune_env_flag(name::AbstractString, default::Bool=false)::Bool
    env = isdefined(@__MODULE__, :ENV) ? getfield(@__MODULE__, :ENV) : Base.ENV
    raw = lowercase(strip(String(get(env, name, default ? "true" : "false"))))
    return raw in ("1", "true", "yes", "on")
end

_auto_tune_disabled() =
    _auto_tune_env_flag("OPENCFD_DISABLE_AUTO_TUNE", false) ||
    _auto_tune_env_flag("SIMFLOWPP_DISABLE_AUTO_TUNE", false)

_rocm_benchmark_tune_enabled() =
    !_auto_tune_disabled() && _auto_tune_env_flag("OPENCFD_ROCM_BENCHMARK_TUNE", false)

function _select_rocm_analytic_1d_threads(regs::Int, max_threads::Int)
    limit = max(max_threads, 1)
    if regs >= 96 && limit > 256
        limit = 256
    end
    preferred = regs >= 96 ? (128, 64, 256) : (256, 128, 64)
    best_tpb = 0
    best_occ = -1.0
    for tpb in preferred
        tpb <= limit || continue
        occ = _rocm_occupancy(regs, tpb)
        if occ > best_occ + 1e-12
            best_occ = occ
            best_tpb = tpb
        end
    end
    if best_tpb == 0
        best_tpb = limit >= WARP_SIZE ? (limit ÷ WARP_SIZE) * WARP_SIZE : limit
        best_tpb = max(best_tpb, 1)
    end
    return (best_tpb, 1, 1), _rocm_occupancy(regs, best_tpb)
end

function auto_tune_kernel(name::String, kernel_func, args...;
                          nxp::Int, nyp::Int, nzp::Int, verbose::Bool=true,
                          linear_1d::Bool=false)
    # ── CPU: skip compilation and benchmarking, return fixed config ──
    if USE_CPU
        threads = (Int32(8), Int32(4), Int32(4))
        blocks = (Int32(cld(nxp + 2*NG, 8)),
                  Int32(cld(nyp + 2*NG, 4)),
                  Int32(cld(nzp + 2*NG, 4)))
        if verbose
            t_str = @sprintf("(%d,%d,%d)", threads[1], threads[2], threads[3])
            b_str = @sprintf("(%d,%d,%d)", blocks[1], blocks[2], blocks[3])
            @printf("║  %-22s  %-6s  %-12s  %-14s  %5.1f%%  %8s  ║\n",
                    name, "CPU", t_str, b_str, 100.0, "n/a")
        end
        return KernelConfig(name, threads, blocks, 0, 1024, 100.0, 0, 0, nothing)
    end

    # Step 1: baseline (no maxregs limit)
    _query_result = _compile_and_query(kernel_func, args...)
    base_kern, base_regs, base_max_threads, base_optimal =
        _query_result[1], _query_result[2], _query_result[3], _query_result[4]
    base_scratch = length(_query_result) >= 5 ? _query_result[5] : 0
    if linear_1d
        if USE_ROCM
            base_3d, base_occ = _select_rocm_analytic_1d_threads(base_regs, base_max_threads)
            base_optimal = base_3d[1]
        else
            tpb = min(max(base_optimal, min(WARP_SIZE, base_max_threads)), max(base_max_threads, 1))
            base_3d = (tpb, 1, 1)
            base_optimal = tpb
            base_occ = compute_occupancy(base_regs, tpb)
        end
    else
        base_optimal, base_3d = _select_bounded_3d_block(
            base_optimal, base_max_threads, base_regs, nxp, nyp, nzp,
        )
        base_occ = compute_occupancy(base_regs, prod(base_3d))
    end
    
    # Best config so far
    best_kern = base_kern
    best_regs = base_regs
    best_3d = base_3d
    best_occ = base_occ
    best_maxregs = 0  # 0 = no limit
    best_optimal = base_optimal

    if USE_ROCM
        # Print kernel resource info if available
        if verbose
            @printf("║  %-22s  VGPRs=%3d  Scratch=%5d B  maxThreads=%d\n",
                    name, base_regs, base_scratch, base_max_threads)
        end

        if _rocm_benchmark_tune_enabled()
            benchmark_args, array_copies = _auto_tune_benchmark_arguments(args)
            try
                candidate_configs = linear_1d ?
                    [(64, 1, 1), (128, 1, 1), (256, 1, 1)] :
                    [
                        # 128 threads = 2 wavefronts
                        (64, 2, 1),
                        (32, 4, 1),
                        (4, 4, 8),
                        (8, 4, 4),
                        # 256 threads = 4 wavefronts
                        (64, 4, 1),
                        (64, 2, 2),
                        (32, 8, 1),
                        (32, 4, 2),
                        (4, 8, 8),
                        (8, 4, 8),
                        (8, 8, 4),
                        (4, 4, 16),
                        # 512 threads = 8 wavefronts
                        (64, 8, 1),
                        (64, 4, 2),
                        (32, 8, 2),
                        (8, 8, 8),
                        (16, 4, 8),
                        (16, 8, 4),
                        (8, 16, 4),
                        # 1024 threads = 16 wavefronts (if registers allow)
                        (64, 8, 2),
                        (16, 8, 8),
                        (8, 8, 16),
                        (16, 16, 4),
                        (32, 8, 4),
                    ]

                best_time = Inf
                nwarmup = linear_1d ? 2 : 5
                nruns = linear_1d ? 5 : 20
                total_1d = max(nxp, 1) * max(nyp, 1) * max(nzp, 1)

                for cfg in candidate_configs
                    tx, ty, tz = cfg
                    total = tx * ty * tz
                    if total > base_max_threads; continue; end

                    # ── Occupancy floor: skip configs with <25% occupancy ──
                    if !linear_1d && base_regs > 0 && _rocm_occupancy(base_regs, total) < 0.25
                        continue  # skip low-occupancy configs
                    end

                    bx, by, bz = linear_1d ?
                        (cld(total_1d, tx), 1, 1) :
                        (cld(nxp + 2*NG, tx), cld(nyp + 2*NG, ty), cld(nzp + 2*NG, tz))

                    try
                        for _ in 1:nwarmup
                            _auto_tune_reset_arguments!(array_copies)
                            @gpu_launch threads=(Int32(tx), Int32(ty), Int32(tz)) blocks=(bx, by, bz) kernel_func(benchmark_args...)
                            gpu_sync()
                        end

                        elapsed = 0.0
                        for _ in 1:nruns
                            _auto_tune_reset_arguments!(array_copies)
                            t0 = time_ns()
                            @gpu_launch threads=(Int32(tx), Int32(ty), Int32(tz)) blocks=(bx, by, bz) kernel_func(benchmark_args...)
                            gpu_sync()
                            elapsed += time_ns() - t0
                        end
                        elapsed /= nruns

                        if elapsed < best_time
                            best_time = elapsed
                            best_3d = cfg
                            best_occ = _rocm_occupancy(base_regs, total)
                        end
                    catch
                        continue
                    end
                end
            finally
                _auto_tune_free_copies!(array_copies)
            end
        end
    end
    
    threads = (Int32(best_3d[1]), Int32(best_3d[2]), Int32(best_3d[3]))
    blocks = linear_1d ?
        (Int32(cld(max(nxp, 1) * max(nyp, 1) * max(nzp, 1), best_3d[1])), Int32(1), Int32(1)) :
        (Int32(cld(nxp + 2*NG, best_3d[1])),
         Int32(cld(nyp + 2*NG, best_3d[2])),
         Int32(cld(nzp + 2*NG, best_3d[3])))
    
    occ_val = best_occ * 100.0
    return KernelConfig(name, threads, blocks, best_regs, base_max_threads,
                        occ_val, best_maxregs, base_regs, best_kern)
end

# ═══════════════════════════════════════════════════════
# Report
# ═══════════════════════════════════════════════════════

function print_tune_report(configs::Vector{KernelConfig}, gpu_name::String)
    backend = USE_CPU ? "CPU" : USE_ROCM ? "ROCm/AMDGPU" : "CUDA"
    warp_label = USE_CPU ? "lane" : USE_ROCM ? "wavefront" : "warp"
    println()
    println("╔════════════════════════════════════════════════════════════════════════════════════╗")
    println("║  Kernel Auto-Tune ($backend, $warp_label=$WARP_SIZE)")
    println("║  Device: $gpu_name")
    println("╠════════════════════════════════════════════════════════════════════════════════════╣")
    @printf("║  %-22s  %-6s  %-12s  %-14s  %6s  %8s  ║\n",
            "Kernel", "VGPRs", "Threads", "Blocks", "Occup.", "maxregs")
    println("║────────────────────────────────────────────────────────────────────────────────────║")
    for c in configs
        t_str = @sprintf("(%d,%d,%d)", c.threads[1], c.threads[2], c.threads[3])
        b_str = @sprintf("(%d,%d,%d)", c.blocks[1], c.blocks[2], c.blocks[3])
        mr_str = c.maxregs > 0 ? string(c.maxregs) : "auto"
        vgpr_str = c.registers > 0 ? string(c.registers) : "n/a"
        @printf("║  %-22s  %-6s  %-12s  %-14s  %5.1f%%  %8s  ║\n",
                c.name, vgpr_str, t_str, b_str, c.occupancy, mr_str)
    end
    println("╚════════════════════════════════════════════════════════════════════════════════════╝")
    println()
end
