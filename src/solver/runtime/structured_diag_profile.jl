# Lightweight opt-in runtime diagnostic profiler for GPU memory headroom and phase timings.
# Inactive unless OPENCFD_DIAG_PROFILE=1/true; stage syncs activate only from step >= OPENCFD_DIAG_TIMING_START_STEP.

const _DIAG_PROF_ENABLED = Ref{Bool}(false)
const _DIAG_PROF_TIMING_START = Ref{Int}(11)
const _DIAG_PROF_STEP = Ref{Int}(0)
const _DIAG_PROF_STEP_T0 = Ref{UInt64}(0)
const _DIAG_PROF_BUCKETS = Dict{Symbol, Float64}()
const _DIAG_PROF_HALO_BUCKETS = Dict{Symbol, Float64}()

const _DIAG_PROF_BUCKET_ORDER = (
    :prepare,
    :shock,
    :recon_smooth,
    :recon_shock,
    :p2a,
    :visc_gg,
    :visc,
    :wlsq_grad,
    :wlsq_patch,
    :source,
    :div,
    :mpi_halo,
    :filter,
    :post_obs,
)

const _DIAG_PROF_HALO_BUCKET_ORDER = (
    :halo_face,
    :halo_phys_bc,
    :halo_rank,
    :halo_full,
    :halo_intf_filter,
    :halo_prim,
)

function _diag_prof_env(name::AbstractString, default::AbstractString)::String
    env = isdefined(@__MODULE__, :ENV) ? getfield(@__MODULE__, :ENV) : Base.ENV
    return String(get(env, name, default))
end

function _diag_prof_env_flag(name::AbstractString, default::Bool=false)::Bool
    raw = lowercase(strip(_diag_prof_env(name, default ? "true" : "false")))
    return raw in ("1", "true", "yes", "on")
end

function _diag_prof_mem_mb(world_rank::Int)
    free_b, total_b = isdefined(@__MODULE__, :gpu_memory_info) ? gpu_memory_info() : (UInt64(0), UInt64(0))
    free_mb = Float64(free_b) / 1048576.0
    total_mb = Float64(total_b) / 1048576.0
    mpi_ready = isdefined(@__MODULE__, :MPI) && isdefined(MPI, :Initialized) && MPI.Initialized()
    if mpi_ready
        min_free_mb = MPI.Allreduce(free_mb, MPI.MIN, MPI.COMM_WORLD)
        max_free_mb = MPI.Allreduce(free_mb, MPI.MAX, MPI.COMM_WORLD)
    else
        min_free_mb = free_mb
        max_free_mb = free_mb
    end
    return free_mb, min_free_mb, max_free_mb, total_mb
end

function _diag_prof_init!(world_rank::Int)
    enabled = _diag_prof_env_flag("OPENCFD_DIAG_PROFILE", false)
    _DIAG_PROF_ENABLED[] = enabled
    enabled || return nothing

    start_raw = strip(_diag_prof_env("OPENCFD_DIAG_TIMING_START_STEP", "11"))
    parsed_start = tryparse(Int, start_raw)
    _DIAG_PROF_TIMING_START[] = parsed_start === nothing ? 11 : max(parsed_start, 1)
    _DIAG_PROF_STEP[] = 0
    empty!(_DIAG_PROF_BUCKETS)
    empty!(_DIAG_PROF_HALO_BUCKETS)

    fused_disabled = isdefined(@__MODULE__, :_structured_fused_p2a_disabled) ? _structured_fused_p2a_disabled() : false
    rocm_async = isdefined(@__MODULE__, :_rocm_async_comm_enabled) ? _rocm_async_comm_enabled() : false
    rocm_pinned = isdefined(@__MODULE__, :_rocm_pinned_host_enabled) ? _rocm_pinned_host_enabled() : false
    auto_disabled = isdefined(@__MODULE__, :_auto_tune_disabled) ? _auto_tune_disabled() : false
    p6_geom_cache_mode = isdefined(@__MODULE__, :_structured_point6_geom_cache_mode) ? _structured_point6_geom_cache_mode() : :auto
    visc_gg_mode = isdefined(@__MODULE__, :_viscous_gg_workspace_mode) ? _viscous_gg_workspace_mode() : :auto
    visc_gg_dtype = isdefined(@__MODULE__, :_viscous_gg_dtype_mode) ? _viscous_gg_dtype_mode() : :fp64
    visc_mcache = isdefined(@__MODULE__, :_viscous_metric_cache_mode) ? _viscous_metric_cache_mode() : :off
    rocm_eager_gc = isdefined(@__MODULE__, :_rocm_eager_gc_enabled) ? _rocm_eager_gc_enabled() : true
    rocm_pool_threshold_mb = isdefined(@__MODULE__, :_rocm_pool_release_threshold_mb) ? _rocm_pool_release_threshold_mb() : -1
    rocm_reclaim_interval = isdefined(@__MODULE__, :_rocm_reclaim_interval) ? _rocm_reclaim_interval() : 0
    rocm_reclaim_low_water_mb = isdefined(@__MODULE__, :_rocm_reclaim_low_water_mb) ? _rocm_reclaim_low_water_mb() : 0

    free_mb, min_free_mb, max_free_mb, total_mb = _diag_prof_mem_mb(world_rank)
    if world_rank == 0
        @printf(
            "DIAG_CONFIG fused_p2a_disabled=%s rocm_async_comm=%s rocm_pinned_host=%s auto_tune_disabled=%s p6_geom_cache_mode=%s visc_gg_mode=%s visc_gg_dtype=%s visc_metric_cache=%s rocm_eager_gc=%s rocm_pool_threshold_mb=%d rocm_reclaim_interval=%d rocm_reclaim_low_water_mb=%d timing_start_step=%d\n",
            string(fused_disabled), string(rocm_async), string(rocm_pinned),
            string(auto_disabled), string(p6_geom_cache_mode), string(visc_gg_mode), string(visc_gg_dtype), string(visc_mcache),
            string(rocm_eager_gc), rocm_pool_threshold_mb, rocm_reclaim_interval,
            rocm_reclaim_low_water_mb, _DIAG_PROF_TIMING_START[],
        )
        @printf(
            "DIAG_MEM step=0 wall_s=0.0000 rank0_free_MB=%.2f min_free_MB=%.2f max_free_MB=%.2f total_MB=%.2f\n",
            free_mb, min_free_mb, max_free_mb, total_mb,
        )
        flush(stdout)
    end
    return nothing
end

function _diag_prof_begin_step!(step::Int)
    _DIAG_PROF_ENABLED[] || return nothing
    _DIAG_PROF_STEP[] = step
    empty!(_DIAG_PROF_BUCKETS)
    empty!(_DIAG_PROF_HALO_BUCKETS)
    _DIAG_PROF_STEP_T0[] = time_ns()
    return nothing
end

@inline _diag_prof_timed() = _DIAG_PROF_ENABLED[] && _DIAG_PROF_STEP[] >= _DIAG_PROF_TIMING_START[]

@inline function _diag_prof_enter()::UInt64
    _diag_prof_timed() || return UInt64(0)
    gpu_sync()
    return time_ns()
end

@inline function _diag_prof_exit!(bucket::Symbol, t0::UInt64)
    t0 == UInt64(0) && return nothing
    gpu_sync()
    _DIAG_PROF_BUCKETS[bucket] = get(_DIAG_PROF_BUCKETS, bucket, 0.0) + Float64(time_ns() - t0) * 1e-9
    return nothing
end

@inline function _diag_prof_halo_enter(rk_stage::Integer)::UInt64
    (_diag_prof_timed() && 1 <= Int(rk_stage) <= 3) || return UInt64(0)
    gpu_sync()
    return time_ns()
end

@inline function _diag_prof_halo_exit!(bucket::Symbol, t0::UInt64)
    t0 == UInt64(0) && return nothing
    gpu_sync()
    _DIAG_PROF_HALO_BUCKETS[bucket] = get(_DIAG_PROF_HALO_BUCKETS, bucket, 0.0) + Float64(time_ns() - t0) * 1e-9
    return nothing
end

function _diag_prof_end_step!(world_rank::Int, step::Int)
    _DIAG_PROF_ENABLED[] || return nothing
    gpu_sync()
    wall_s = Float64(time_ns() - _DIAG_PROF_STEP_T0[]) * 1e-9
    free_mb, min_free_mb, max_free_mb, total_mb = _diag_prof_mem_mb(world_rank)
    if world_rank == 0
        @printf(
            "DIAG_MEM step=%d wall_s=%.4f rank0_free_MB=%.2f min_free_MB=%.2f max_free_MB=%.2f total_MB=%.2f\n",
            step, wall_s, free_mb, min_free_mb, max_free_mb, total_mb,
        )
        if step >= _DIAG_PROF_TIMING_START[]
            sum_buckets = 0.0
            for key in _DIAG_PROF_BUCKET_ORDER
                sum_buckets += get(_DIAG_PROF_BUCKETS, key, 0.0)
            end
            other_s = wall_s - sum_buckets
            @printf(
                "DIAG_BREAKDOWN step=%d wall_s=%.6f prepare=%.6f shock=%.6f recon_smooth=%.6f recon_shock=%.6f p2a=%.6f visc_gg=%.6f visc=%.6f wlsq_grad=%.6f wlsq_patch=%.6f source=%.6f div=%.6f mpi_halo=%.6f filter=%.6f post_obs=%.6f other=%.6f\n",
                step, wall_s,
                get(_DIAG_PROF_BUCKETS, :prepare, 0.0),
                get(_DIAG_PROF_BUCKETS, :shock, 0.0),
                get(_DIAG_PROF_BUCKETS, :recon_smooth, 0.0),
                get(_DIAG_PROF_BUCKETS, :recon_shock, 0.0),
                get(_DIAG_PROF_BUCKETS, :p2a, 0.0),
                get(_DIAG_PROF_BUCKETS, :visc_gg, 0.0),
                get(_DIAG_PROF_BUCKETS, :visc, 0.0),
                get(_DIAG_PROF_BUCKETS, :wlsq_grad, 0.0),
                get(_DIAG_PROF_BUCKETS, :wlsq_patch, 0.0),
                get(_DIAG_PROF_BUCKETS, :source, 0.0),
                get(_DIAG_PROF_BUCKETS, :div, 0.0),
                get(_DIAG_PROF_BUCKETS, :mpi_halo, 0.0),
                get(_DIAG_PROF_BUCKETS, :filter, 0.0),
                get(_DIAG_PROF_BUCKETS, :post_obs, 0.0),
                other_s,
            )
            @printf(
                "DIAG_HALO step=%d halo_face=%.6f halo_phys_bc=%.6f halo_rank=%.6f halo_full=%.6f halo_intf_filter=%.6f halo_prim=%.6f\n",
                step,
                get(_DIAG_PROF_HALO_BUCKETS, :halo_face, 0.0),
                get(_DIAG_PROF_HALO_BUCKETS, :halo_phys_bc, 0.0),
                get(_DIAG_PROF_HALO_BUCKETS, :halo_rank, 0.0),
                get(_DIAG_PROF_HALO_BUCKETS, :halo_full, 0.0),
                get(_DIAG_PROF_HALO_BUCKETS, :halo_intf_filter, 0.0),
                get(_DIAG_PROF_HALO_BUCKETS, :halo_prim, 0.0),
            )
        end
        flush(stdout)
    end
    return nothing
end
