# Structured explicit and implicit solver stack and lifecycle.

using MPI
using StaticArrays
using HDF5, DelimitedFiles
using Dates, Printf

include(joinpath(@__DIR__, "..", "taskgraph", "structured_task_graph.jl"))
include(joinpath(@__DIR__, "..", "taskgraph", "structured_task_context.jl"))
include(joinpath(@__DIR__, "..", "taskgraph", "structured_task_catalog.jl"))

# GPU backend: loads CUDA or AMDGPU depending on what's available
include(joinpath(@__DIR__, "..", "..", "parallel", "backend", "gpu_backend.jl"))
if !isdefined(@__MODULE__, :AbstractSpatialBackend)
    include(joinpath(@__DIR__, "backend_interface.jl"))
end
if !isdefined(@__MODULE__, :Simflow)
    import Simflow
end
for cleanup_binding in (:_attempt_cleanup!, :_throw_cleanup_failures,
                        :_finalize_after_failure!)
    if !isdefined(@__MODULE__, cleanup_binding)
        @eval import .Simflow: $cleanup_binding
    end
end
gpu_allowscalar(false)

include(joinpath(@__DIR__, "..", "..", "physics", "boundary_conditions", "boundary_types.jl"))
include(joinpath(@__DIR__, "..", "..", "numerics", "operators", "structured_numerics.jl"))
if !@isdefined(structured_fv_required)
    include(joinpath(@__DIR__, "..", "resources", "structured_buffer_requirements.jl"))
end
include(joinpath(@__DIR__, "..", "..", "mesh", "topology", "structured_interface_transform.jl"))
include(joinpath(@__DIR__, "..", "..", "physics", "equations", "euler_flux.jl"))
@static if !@isdefined(ENABLE_VISCOUS_MODULE) || ENABLE_VISCOUS_MODULE ||
           !@isdefined(ENABLE_RESISTIVE_MODULE) || ENABLE_RESISTIVE_MODULE
    include(joinpath(@__DIR__, "..", "..", "numerics", "fluxes", "viscous_flux.jl"))
    include(joinpath(@__DIR__, "..", "..", "numerics", "fluxes", "viscous_metric_cache.jl"))
end
include(joinpath(@__DIR__, "..", "..", "physics", "boundary_conditions", "structured_boundary.jl"))
include(joinpath(@__DIR__, "..", "..", "physics", "initial_conditions", "initial_conditions.jl"))
const default_dsrfg_params = create_dummy_dsrfg_params(FT)
include(joinpath(@__DIR__, "..", "..", "time", "explicit", "structured_state_kernels.jl"))
include(joinpath(@__DIR__, "..", "..", "numerics", "stabilization", "structured_filter_step.jl"))
include(joinpath(@__DIR__, "..", "..", "diagnostics", "diagnostics_module.jl"))
@diagnostics_phase :postprocessing

include(joinpath(@__DIR__, "..", "..", "core", "config", "structured_solver_config.jl"))
include(joinpath(@__DIR__, "..", "..", "numerics", "stabilization", "structured_interface_protection.jl"))

const _EM_STATIC_ACTIVE = !@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE

@static if _EM_STATIC_ACTIVE
    # CANONICAL_RECOVERY canonical R_p(Phi) representation wraps primitives defined
    # in ct_state / ct_cell_recovery (resolved at compile time) and must be defined
    # BEFORE consumers using `@static if @isdefined(...)` (structured_divergence,
    # ct_positivity, structured_reconstruction, filter_interface, EM audits).
    include(joinpath(@__DIR__, "..", "..", "numerics", "ct", "magnetic", "ct_canonical_rp.jl"))
end

include(joinpath(@__DIR__, "..", "resources", "ct_stage_flux_capture.jl"))
include(joinpath(@__DIR__, "..", "..", "numerics", "operators", "structured_divergence.jl"))
@static if _EM_STATIC_ACTIVE
    @diagnostics_phase :em_early
end
include(joinpath(@__DIR__, "..", "..", "parallel", "halo", "structured_mpi.jl"))
include(joinpath(@__DIR__, "..", "..", "parallel", "structured_case_failure.jl"))
@static if _EM_STATIC_ACTIVE
    include(joinpath(@__DIR__, "..", "..", "parallel", "halo", "ct_energy_halo.jl"))
end
include(joinpath(@__DIR__, "..", "..", "io", "structured_io.jl"))
@static if _EM_STATIC_ACTIVE
    include(joinpath(@__DIR__, "..", "..", "parallel", "halo", "ct_derivation_halo.jl"))
    include(joinpath(@__DIR__, "..", "..", "numerics", "ct", "magnetic", "ct_state.jl"))
end
include(joinpath(@__DIR__, "..", "..", "numerics", "operators", "structured_face_quadrature.jl"))
include(joinpath(@__DIR__, "..", "..", "numerics", "operators", "structured_initial_quadrature.jl"))
@static if _EM_STATIC_ACTIVE
    include(joinpath(@__DIR__, "..", "..", "numerics", "ct", "magnetic", "ct_positivity.jl"))
end
include(joinpath(@__DIR__, "..", "..", "numerics", "fluxes", "riemann_solvers.jl"))
@diagnostics_phase :em_validate_and_emit


# Topology-based multi-block edge singularity detection + adaptive WENO5
# ϕ boost. See docs/superpowers/specs/2026-06-20-topology-singularity-protection.md.

include(joinpath(@__DIR__, "..", "..", "numerics", "reconstruction", "weno7_reconstruction.jl"))
@static if _EM_STATIC_ACTIVE
    include(joinpath(@__DIR__, "..", "..", "numerics", "ct", "magnetic", "ct_weno7.jl"))
end
include(joinpath(@__DIR__, "..", "..", "numerics", "reconstruction", "structured_reconstruction.jl"))
@static if _EM_STATIC_ACTIVE
    @diagnostics_phase :em_interface_trace
end
@static if _EM_STATIC_ACTIVE
    if !@isdefined(GLM_SOURCES_LOADED)
        include(joinpath(@__DIR__, "..", "..", "physics", "sources", "glm_sources.jl"))
    end
else
    include(joinpath(@__DIR__, "structured_em_disabled_stubs.jl"))
end
@static if !@isdefined(ENABLE_FLOW_CONTROL_MODULE) || ENABLE_FLOW_CONTROL_MODULE
    include(joinpath(@__DIR__, "..", "..", "physics", "sources", "volume_sources.jl"))
end


include(joinpath(@__DIR__, "..", "..", "mesh", "structured", "structured_ghost_coordinates.jl"))
include(joinpath(@__DIR__, "..", "..", "parallel", "backend", "auto_tune.jl"))
include(joinpath(@__DIR__, "..", "..", "numerics", "stabilization", "filter_interface.jl"))
@static if !@isdefined(ENABLE_FLOW_CONTROL_MODULE) || ENABLE_FLOW_CONTROL_MODULE
    include(joinpath(@__DIR__, "..", "..", "physics", "sources", "fringe_source.jl"))
    include(joinpath(@__DIR__, "..", "..", "physics", "sources", "sponge_source.jl"))
end
include(joinpath(@__DIR__, "..", "..", "time", "explicit", "rk_source_candidate.jl"))
include(joinpath(@__DIR__, "..", "..", "time", "explicit", "structured_rk_state.jl"))
include(joinpath(@__DIR__, "..", "..", "time", "explicit", "split_source_integration.jl"))
@static if !@isdefined(ENABLE_RESISTIVE_MODULE) || ENABLE_RESISTIVE_MODULE
    include(joinpath(@__DIR__, "..", "..", "time", "resistive", "ct_rkl2.jl"))
end
@static if _EM_STATIC_ACTIVE
    include(joinpath(@__DIR__, "..", "..", "numerics", "ct", "magnetic", "constrained_transport.jl"))
end
# Default background-split CT energy closure.  This is a separate production
# contract from the opt-in COMPATIBLE/STOKES_ADJOINT experiments and is inert unless the case
# enables CT_SPLIT_ENERGY_CLOSURE before loading equation_config.
@static if _EM_STATIC_ACTIVE && ((@isdefined(CT_SPLIT_ENERGY_CLOSURE) && CT_SPLIT_ENERGY_CLOSURE) ||
                                 (CT_EM_FLUX_CAPTURE && CT_PRODUCER_FLUX_CAPTURE))
    include(joinpath(@__DIR__, "..", "..", "numerics", "ct", "energy", "ct_split_energy_closure.jl"))
end
@static if _EM_STATIC_ACTIVE
    # Production face-power geometry is independent of diagnostic capture.
    include(joinpath(@__DIR__, "..", "..", "numerics", "ct", "magnetic", "ct_solver_hodge_geometry.jl"))
end
@diagnostics_phase :em_audits
@static if _EM_STATIC_ACTIVE
    include(joinpath(@__DIR__, "..", "..", "physics", "initial_conditions", "external_magnetic_field.jl"))
    include(joinpath(@__DIR__, "..", "..", "physics", "boundary_conditions", "external_magnetic_boundary.jl"))
    include(joinpath(@__DIR__, "..", "..", "numerics", "ct", "magnetic", "ct_external_field.jl"))
    include(joinpath(@__DIR__, "..", "runtime", "external_magnetic_field_runtime.jl"))
    include(joinpath(@__DIR__, "..", "..", "parallel", "synchronization", "ct_sync.jl"))
    include(joinpath(@__DIR__, "..", "..", "parallel", "halo", "ct_derivation_halo_runtime.jl"))
    include(joinpath(@__DIR__, "..", "..", "parallel", "halo", "ct_resistive_hodge_halo.jl"))
else
    if !isdefined(@__MODULE__, :_structured_masked_cart_shift)
        include(joinpath(@__DIR__, "..", "..", "parallel", "halo", "structured_rank_halo.jl"))
    end
    include(joinpath(@__DIR__, "..", "..", "parallel", "synchronization", "ct_sync_types.jl"))
    include(joinpath(@__DIR__, "..", "..", "mesh", "topology", "ct_junction_topology.jl"))
    include(joinpath(@__DIR__, "..", "..", "parallel", "synchronization", "structured_metric_sync.jl"))
    include(joinpath(@__DIR__, "..", "..", "mesh", "structured", "structured_metric_closure.jl"))
    include(joinpath(@__DIR__, "..", "..", "parallel", "halo", "structured_periodic_state.jl"))
end
@static if _EM_STATIC_ACTIVE
    include(joinpath(@__DIR__, "..", "resources", "structured_external_field_cache.jl"))
end
@diagnostics_phase :core_kernels
include(joinpath(@__DIR__, "..", "..", "mesh", "topology", "structured_multiblock_topology.jl"))
include(joinpath(@__DIR__, "..", "..", "mesh", "topology", "structured_connectivity.jl"))
@static if !@isdefined(ENABLE_IMPLICIT_MODULE) || ENABLE_IMPLICIT_MODULE
    include(joinpath(@__DIR__, "..", "..", "time", "implicit", "restarted_gmres.jl"))
end

include(joinpath(@__DIR__, "..", "..", "core", "state", "structured_block.jl"))
@static if !@isdefined(ENABLE_IMPLICIT_MODULE) || ENABLE_IMPLICIT_MODULE
    include(joinpath(@__DIR__, "..", "..", "time", "implicit", "implicit_solver.jl"))
end

include(joinpath(@__DIR__, "..", "..", "mesh", "structured", "structured_block_loading.jl"))
include(joinpath(@__DIR__, "..", "runtime", "structured_diag_profile.jl"))
include(joinpath(@__DIR__, "..", "..", "numerics", "fluxes", "structured_face_fluxes.jl"))
@static if _EM_STATIC_ACTIVE
    include(joinpath(@__DIR__, "..", "..", "parallel", "halo", "ct_troubled_mask_halo.jl"))
end

include(joinpath(@__DIR__, "..", "resources", "structured_solver_state.jl"))
include(joinpath(@__DIR__, "..", "resources", "structured_execution_domain.jl"))
include(joinpath(@__DIR__, "structured_solver_validation.jl"))
include(joinpath(@__DIR__, "..", "..", "numerics", "stabilization", "structured_wlsq_patch_plan.jl"))
include(joinpath(@__DIR__, "..", "..", "numerics", "stabilization", "structured_wlsq_patch_kernels.jl"))
include(joinpath(@__DIR__, "structured_solver_mesh.jl"))
include(joinpath(@__DIR__, "..", "resources", "structured_solver_resources.jl"))
@static if _EM_STATIC_ACTIVE
    @diagnostics_phase :ghost_init
end
include(joinpath(@__DIR__, "..", "runtime", "structured_cebl_coupling.jl"))
include(joinpath(@__DIR__, "..", "..", "io", "structured_restart.jl"))
include(joinpath(@__DIR__, "..", "..", "parallel", "halo", "structured_solver_halo_plans.jl"))
include(joinpath(@__DIR__, "..", "..", "parallel", "backend", "structured_solver_tuning.jl"))
@static if _EM_STATIC_ACTIVE
    @diagnostics_phase :runtime_init
end
include(joinpath(@__DIR__, "..", "runtime", "structured_boundary_runtime.jl"))
@static if _EM_STATIC_ACTIVE
    include(joinpath(@__DIR__, "..", "runtime", "structured_ct_state.jl"))
    @static if !@isdefined(ENABLE_RESISTIVE_MODULE) || ENABLE_RESISTIVE_MODULE
        include(joinpath(@__DIR__, "..", "runtime", "structured_resistive_flux.jl"))
    else
        function initialize_structured_resistive_flux_operations!(run_state)
            run_state.compute_resistive_ct_edge_emf! = (args...; kwargs...) -> nothing
            run_state.finalize_local_ct_edge_emf! = (args...; kwargs...) -> nothing
            run_state.set_resistive_ct_face_energy! = (args...; kwargs...) -> nothing
            return nothing
        end
    end
end
include(joinpath(@__DIR__, "..", "runtime", "structured_ghost_runtime.jl"))
# Preparation's GLM global declaration follows the typed external-field binding.
include(joinpath(@__DIR__, "..", "..", "time", "explicit", "structured_rk_step.jl"))
include(joinpath(@__DIR__, "..", "..", "time", "explicit", "structured_rk_transport.jl"))
@static if _EM_STATIC_ACTIVE
    include(joinpath(@__DIR__, "..", "..", "time", "explicit", "structured_rk_fofc.jl"))
end
include(joinpath(@__DIR__, "..", "..", "time", "explicit", "structured_rk_candidates.jl"))
@static if _EM_STATIC_ACTIVE
    include(joinpath(@__DIR__, "..", "..", "time", "explicit", "structured_rk_ct.jl"))
end
include(joinpath(@__DIR__, "..", "runtime", "structured_rk_callbacks.jl"))
@static if _EM_STATIC_ACTIVE
    @diagnostics_phase :stage_audits
end
include(joinpath(@__DIR__, "..", "runtime", "structured_postprocessing_runtime.jl"))
@diagnostics_phase :evolution_witness
include(joinpath(@__DIR__, "..", "taskgraph", "structured_graph_drivers.jl"))
include(joinpath(@__DIR__, "structured_initial_state.jl"))
@static if !@isdefined(ENABLE_RESISTIVE_MODULE) || ENABLE_RESISTIVE_MODULE
    include(joinpath(@__DIR__, "..", "runtime", "structured_resistive_runtime.jl"))
else
    initialize_structured_resistive_steps!(run_state) = nothing
end
@static if !@isdefined(ENABLE_IMPLICIT_MODULE) || ENABLE_IMPLICIT_MODULE
    include(joinpath(@__DIR__, "..", "runtime", "structured_implicit_runtime.jl"))
else
    initialize_structured_implicit_steps!(run_state) = nothing
end
include(joinpath(@__DIR__, "structured_step_completion.jl"))
include(joinpath(@__DIR__, "..", "runtime", "structured_case_extensions.jl"))

const _ROCM_RECLAIM_LAST_FULL_GC_STEP = Ref{Int}(0)
const _ROCM_RECLAIM_LAST_FULL_GC_FREE_B = Ref{UInt64}(UInt64(0))
const _ROCM_RECLAIM_STEP_COUNT = Ref{Int}(0)

function _structured_collective_min_u64(val::UInt64)::UInt64
    if isdefined(@__MODULE__, :MPI) && isdefined(MPI, :Initialized) && MPI.Initialized()
        return UInt64(MPI.Allreduce(val, MPI.MIN, MPI.COMM_WORLD))
    end
    return val
end

function _structured_rocm_reclaim_plan(
    step::Integer,
    interval::Integer,
    filtering_due::Bool,
    next_filtering_due::Bool,
    pool_threshold_mb::Integer,
    min_free_b::UInt64,
    total_b::UInt64,
    low_water_mb::Integer,
    critical_mb::Integer,
    last_full_gc_step::Integer,
    last_full_gc_free_b::UInt64,
    cooldown::Integer,
)
    step_i = Int(step)
    interval_i = Int(interval)
    interval_i <= 0 && return (do_reclaim=false, do_full_gc=false, trim_keep_bytes=UInt64(0))

    low_b = low_water_mb > 0 ? UInt64(low_water_mb) * UInt64(1_048_576) : UInt64(0)
    crit_b = critical_mb > 0 ? UInt64(critical_mb) * UInt64(1_048_576) : UInt64(0)
    if total_b > UInt64(0)
        low_b = min(low_b, total_b ÷ UInt64(3))
        crit_b = min(crit_b, low_b)
    end
    has_mem = total_b > UInt64(0)
    below_low = has_mem && low_b > UInt64(0) && min_free_b < low_b
    below_crit = has_mem && crit_b > UInt64(0) && min_free_b < crit_b

    scheduled = (step_i == 1) || (step_i % interval_i == 0) || filtering_due || next_filtering_due
    do_reclaim = scheduled || below_low || below_crit
    do_reclaim || return (do_reclaim=false, do_full_gc=false, trim_keep_bytes=UInt64(0))

    cooldown_i = max(Int(cooldown), 1)
    dropped_since_last = last_full_gc_free_b > UInt64(0) &&
        min_free_b + UInt64(128 * 1_048_576) < last_full_gc_free_b
    cooldown_elapsed = last_full_gc_step <= 0 || (step_i - Int(last_full_gc_step) >= cooldown_i)
    do_full_gc = (step_i == 1) || below_crit || (below_low && (dropped_since_last || cooldown_elapsed))

    keep_b = if do_full_gc || filtering_due || next_filtering_due || pool_threshold_mb <= 0
        UInt64(0)
    else
        UInt64(pool_threshold_mb) * UInt64(1_048_576)
    end
    return (do_reclaim=true, do_full_gc=do_full_gc, trim_keep_bytes=keep_b)
end

function _structured_gpu_reclaim_init!()
    _ROCM_RECLAIM_LAST_FULL_GC_STEP[] = 0
    _ROCM_RECLAIM_LAST_FULL_GC_FREE_B[] = UInt64(0)
    _ROCM_RECLAIM_STEP_COUNT[] = 0
    (isdefined(@__MODULE__, :USE_ROCM) && USE_ROCM) || return nothing
    isdefined(@__MODULE__, :gpu_configure_memory_pool!) && gpu_configure_memory_pool!()
    interval = isdefined(@__MODULE__, :_rocm_reclaim_interval) ? _rocm_reclaim_interval() : 0
    interval > 0 || return nothing
    gpu_sync()
    GC.gc(true)
    isdefined(@__MODULE__, :gpu_reclaim!) && gpu_reclaim!(; keep_bytes=0)
    return nothing
end

function _structured_gpu_reclaim_step!(run_state::StructuredSolverState)
    (isdefined(@__MODULE__, :USE_ROCM) && USE_ROCM) || return nothing
    interval = isdefined(@__MODULE__, :_rocm_reclaim_interval) ? _rocm_reclaim_interval() : 0
    interval > 0 || return nothing

    _ROCM_RECLAIM_STEP_COUNT[] += 1
    filt_on = isdefined(@__MODULE__, :filtering) && Bool(filtering) &&
              isdefined(@__MODULE__, :filtering_interval) && Int(filtering_interval) > 0
    filt_int = filt_on ? Int(filtering_interval) : 0
    step = Int(run_state.tt)
    first_active_step = (step == 1) || (_ROCM_RECLAIM_STEP_COUNT[] == 1)
    filtering_due = filt_on && (step % filt_int == 0)
    next_filtering_due = filt_on && ((step + 1) % filt_int == 0)

    threshold_mb = isdefined(@__MODULE__, :_rocm_pool_release_threshold_mb) ? _rocm_pool_release_threshold_mb() : 256
    low_water_mb = isdefined(@__MODULE__, :_rocm_reclaim_low_water_mb) ? _rocm_reclaim_low_water_mb() : 1536
    critical_mb = isdefined(@__MODULE__, :_rocm_reclaim_critical_mb) ? _rocm_reclaim_critical_mb() : 1024
    cooldown = isdefined(@__MODULE__, :_rocm_reclaim_full_gc_cooldown) ? _rocm_reclaim_full_gc_cooldown() : 5

    free_pre_b, total_b = isdefined(@__MODULE__, :gpu_memory_info) ? gpu_memory_info() : (UInt64(0), UInt64(0))
    min_free_pre_b = _structured_collective_min_u64(free_pre_b)

    plan = _structured_rocm_reclaim_plan(
        first_active_step ? 1 : step, interval, filtering_due, next_filtering_due, threshold_mb,
        min_free_pre_b, total_b, low_water_mb, critical_mb,
        _ROCM_RECLAIM_LAST_FULL_GC_STEP[], _ROCM_RECLAIM_LAST_FULL_GC_FREE_B[], cooldown,
    )
    plan.do_reclaim || return nothing

    t0 = time_ns()
    gpu_sync()
    mode_str = "inc"
    min_free_inc_b = min_free_pre_b
    min_free_post_b = min_free_pre_b
    if first_active_step
        GC.gc(true)
        isdefined(@__MODULE__, :gpu_reclaim!) && gpu_reclaim!(; keep_bytes=0)
        free_post_b, _ = isdefined(@__MODULE__, :gpu_memory_info) ? gpu_memory_info() : (UInt64(0), UInt64(0))
        min_free_post_b = _structured_collective_min_u64(free_post_b)
        min_free_inc_b = min_free_post_b
        _ROCM_RECLAIM_LAST_FULL_GC_STEP[] = step
        _ROCM_RECLAIM_LAST_FULL_GC_FREE_B[] = min_free_post_b
        mode_str = "full_init"
    else
        inc_keep_b = (filtering_due || next_filtering_due || threshold_mb <= 0) ?
            UInt64(0) : UInt64(threshold_mb) * UInt64(1_048_576)
        GC.gc(false)
        isdefined(@__MODULE__, :gpu_reclaim!) && gpu_reclaim!(; keep_bytes=inc_keep_b)
        free_inc_b, total_inc_b = isdefined(@__MODULE__, :gpu_memory_info) ? gpu_memory_info() : (UInt64(0), UInt64(0))
        min_free_inc_b = _structured_collective_min_u64(free_inc_b)
        # Flush any retained pool cushion (keep_bytes=0) before deciding whether
        # a full GC is genuinely required, preventing false low-water triggers.
        eff_low_b = (total_inc_b > UInt64(0) && low_water_mb > 0) ?
            min(UInt64(low_water_mb) * UInt64(1_048_576), total_inc_b ÷ UInt64(3)) : UInt64(0)
        if inc_keep_b > UInt64(0) && eff_low_b > UInt64(0) && min_free_inc_b < eff_low_b
            isdefined(@__MODULE__, :gpu_reclaim!) && gpu_reclaim!(; keep_bytes=0)
            free_inc_b, total_inc_b = isdefined(@__MODULE__, :gpu_memory_info) ? gpu_memory_info() : (UInt64(0), UInt64(0))
            min_free_inc_b = _structured_collective_min_u64(free_inc_b)
        end
        min_free_post_b = min_free_inc_b
        mode_str = filtering_due ? "inc_postfilter" : (next_filtering_due ? "inc_prefilter" : "inc")
        plan_after = _structured_rocm_reclaim_plan(
            step, interval, filtering_due, next_filtering_due, threshold_mb,
            min_free_inc_b, total_inc_b, low_water_mb, critical_mb,
            _ROCM_RECLAIM_LAST_FULL_GC_STEP[], _ROCM_RECLAIM_LAST_FULL_GC_FREE_B[], cooldown,
        )
        if plan_after.do_full_gc
            GC.gc(true)
            isdefined(@__MODULE__, :gpu_reclaim!) && gpu_reclaim!(; keep_bytes=0)
            free_full_b, _ = isdefined(@__MODULE__, :gpu_memory_info) ? gpu_memory_info() : (UInt64(0), UInt64(0))
            min_free_post_b = _structured_collective_min_u64(free_full_b)
            _ROCM_RECLAIM_LAST_FULL_GC_STEP[] = step
            _ROCM_RECLAIM_LAST_FULL_GC_FREE_B[] = min_free_post_b
            mode_str = "full_low_water"
        end
    end
    if isdefined(@__MODULE__, :_DIAG_PROF_ENABLED) && _DIAG_PROF_ENABLED[] &&
       run_state.world_rank == 0 &&
       (first_active_step || filtering_due || next_filtering_due || startswith(mode_str, "full"))
        elapsed_ms = Float64(time_ns() - t0) * 1e-6
        pool_used_b, pool_res_b = isdefined(@__MODULE__, :gpu_memory_pool_stats) ?
            gpu_memory_pool_stats() : (UInt64(0), UInt64(0))
        @printf(
            "DIAG_RECLAIM step=%d mode=%s elapsed_ms=%.2f pre_min_MB=%.2f inc_min_MB=%.2f post_min_MB=%.2f pool_used_MB=%.2f pool_res_MB=%.2f\n",
            step, mode_str, elapsed_ms,
            Float64(min_free_pre_b) / 1048576.0,
            Float64(min_free_inc_b) / 1048576.0,
            Float64(min_free_post_b) / 1048576.0,
            Float64(pool_used_b) / 1048576.0,
            Float64(pool_res_b) / 1048576.0,
        )
        flush(stdout)
    end
    return nothing
end

function initialize_structured_solver!(world_rank, comm_cart, Block_Nprocs;
        run_state=StructuredSolverState(; world_rank=Int(world_rank), comm_cart, Block_Nprocs))
    run_state.communicator_resources === nothing &&
        (run_state.communicator_resources=Simflow.CommunicatorResources())
    _structured_case_local!(run_state, :structured_solver_validation) do
        initialize_structured_execution_domain!(run_state)
        validate_structured_solver!(run_state)
    end
    isdefined(@__MODULE__, :gpu_configure_memory_pool!) && gpu_configure_memory_pool!()
    prepare_structured_case_extensions!(run_state)
    initialize_structured_mesh!(run_state)
    _structured_gpu_reclaim_init!()
    synchronize_initial_structured_metrics!(run_state)
    allocate_structured_flux_resources!(run_state)
    initialize_structured_ghost_diagnostics!(run_state)
    allocate_structured_transport_resources!(run_state)
    initialize_structured_run_control!(run_state)
    initialize_structured_cebl_coupling!(run_state)
    initialize_structured_restart!(run_state)
    initialize_structured_halo_plans!(run_state)
    tune_structured_solver_kernels!(run_state)
    initialize_structured_runtime_diagnostics!(run_state)
    initialize_structured_task_resources!(run_state)
    initialize_structured_ct_state_operations!(run_state)
    initialize_structured_resistive_flux_operations!(run_state)
    initialize_structured_ghost_transactions!(run_state)
    initialize_structured_rk_node_accessors!(run_state)
    initialize_structured_stage_audits!(run_state)
    register_structured_rk_callbacks!(run_state)
    register_structured_ghost_callbacks!(run_state)
    initialize_structured_postprocessing!(run_state)
    initialize_structured_evolution_witness!(run_state)
    # Case declarations are frozen; only the numerical layer installs their
    # fixed invocation slots before graphs capture immutable callback bindings.
    initialize_structured_case_extensions!(run_state)
    initialize_structured_graph_drivers!(run_state)
    initialize_structured_committed_state!(run_state)
    initialize_structured_resistive_steps!(run_state)
    initialize_structured_implicit_steps!(run_state)
    _structured_in_situ_initial!(run_state)
    _structured_gpu_reclaim_init!()
    return run_state
end

function time_step(world_rank, comm_cart, Block_Nprocs)
    run_state=StructuredSolverState(;world_rank=Int(world_rank),comm_cart,Block_Nprocs)
    primary_failure=false
    try
        initialize_structured_solver!(world_rank,comm_cart,Block_Nprocs;run_state)
        return advance_structured_solver!(run_state)
    catch error
        primary_failure=true
        _finalize_after_failure!(() -> _finalize_structured_solver_resources!(run_state),run_state,error)
        rethrow()
    finally
        primary_failure || _finalize_structured_solver_resources!(run_state)
    end
end

function advance_structured_solver!(run_state::StructuredSolverState)
    run_state.finalized && throw(ArgumentError("cannot advance a finalized solver"))
    run_state.execution_owner===nothing || Simflow.assert_execution_context!(run_state.execution_owner)
    Simflow._communicators_in_use!(run_state.communicator_resources)
    _diag_prof_init!(run_state.world_rank)
    while run_state.activeTime < run_state.max_time_limit && run_state.tt < maxStep
        run_state.tt = run_state.tt + 1
        _diag_prof_begin_step!(run_state.tt)

      @static if !@isdefined(ENABLE_IMPLICIT_MODULE) || ENABLE_IMPLICIT_MODULE
          # Determine whether to use implicit path this step
          # The optional activation step is bound in this case's runtime module.
          _implicit_start = isdefined(@__MODULE__, :implicit_start_step) ? implicit_start_step : 0
          use_implicit = isdefined(@__MODULE__, :ALGORITHM_PLAN) ?
              Simflow.algorithm_uses_implicit(ALGORITHM_PLAN,run_state.tt) :
              implicit && (run_state.tt > _implicit_start)

          if use_implicit
              implicit_state = run_state.run_structured_implicit_taskgraph_step!(
                  run_state.tt, run_state.activeTime, run_state.current_dt,
              )
              run_state.current_dt = implicit_state[:current_dt]
              run_state.forcex = implicit_state[:forcex]
              run_state.flowx = implicit_state[:flowx]
              run_state.cmf_f1_val = implicit_state[:cmf_f1_val]
              run_state.deschamps_f1_val = implicit_state[:deschamps_f1_val]
              run_state.deschamps_flowx_val = implicit_state[:deschamps_flowx_val]
              run_state.hit_u_mean = implicit_state[:hit_u_mean]
              run_state.hit_v_mean = implicit_state[:hit_v_mean]
              run_state.hit_w_mean = implicit_state[:hit_w_mean]
          else

            explicit_state = run_state.run_structured_explicit_taskgraph_step!(
                run_state.tt, run_state.activeTime,
            )
            run_state.current_dt = explicit_state[:current_dt]
            run_structured_explicit_resistive_tail!(run_state)

          end  # if implicit/else
      else
          explicit_state = run_state.run_structured_explicit_taskgraph_step!(
              run_state.tt, run_state.activeTime,
          )
          run_state.current_dt = explicit_state[:current_dt]
          run_structured_explicit_resistive_tail!(run_state)
      end

        # ══════════════════════════════════════════════════════════════
        complete_structured_physical_step!(run_state)
        _structured_gpu_reclaim_step!(run_state)
        _diag_prof_end_step!(run_state.world_rank, run_state.tt)
        if run_state.world_rank == 0 && (run_state.tt == 1 || (step_plt > 0 && run_state.tt % step_plt == 0) ||
                run_state.activeTime >= run_state.max_time_limit || run_state.tt >= maxStep)
            @printf("Step: %d Time: %.6e dt: %.6e\n", run_state.tt, run_state.activeTime, run_state.current_dt)
            flush(stdout)
        end
    end
    if run_state.world_rank == 0
        @printf(">>> Loop exited: activeTime=%.6e (limit=%.2f), tt=%d (maxStep=%d)\n", run_state.activeTime, run_state.max_time_limit, run_state.tt, maxStep)
        printstyled("Done!\n", color=:green)
        flush(stdout)
    end
    if run_state.init_rpo_mode
        saveRpoFile((@__MODULE__).save_rpo_path, run_state.activeTime, run_state.blocks, run_state.world_rank, run_state.Block_Nprocs, run_state.block_comms; run_state=run_state)
    else
        # A time-limit exit can occur between cadence points.  Use the isolated
        # output graph so the committed state is not filtered or sampled twice.
        if run_state.tt > 0 && run_state.tt != maxStep && (step_plt <= 0 || run_state.tt % step_plt != 0)
            run_state.run_structured_final_plot_taskgraph!(run_state.tt, run_state.activeTime)
        end
    end
    MPI.Barrier(MPI.COMM_WORLD)
    Simflow._communicators_completed!(run_state.communicator_resources)
    return run_state.blocks, run_state.activeTime, run_state.tt
end


# The direct driver owns device completion as well as host teardown. A failed
# sync must not authorize device-buffer release, but must not skip host close.
function _finalize_structured_solver_resources!(run_state::StructuredSolverState)
    run_state.finalized && return nothing
    errors=Any[]
    stream = hasproperty(run_state, :compute_stream) ? run_state.compute_stream : nothing
    device_completed=_attempt_cleanup!(errors,:gpu_sync,() -> begin
        run_state.execution_owner===nothing || Simflow.assert_execution_context!(run_state.execution_owner)
        stream !== nothing && isdefined(@__MODULE__, :gpu_stream_sync) && gpu_stream_sync(stream)
        isdefined(@__MODULE__, :gpu_comm_stream_sync) && gpu_comm_stream_sync()
        gpu_sync()
    end)
    if device_completed && run_state.execution_owner!==nothing &&
       run_state.execution_owner.transport_ledger!==nothing
        device_completed=_attempt_cleanup!(errors,:transport_device_completion,() -> begin
            ledger = run_state.execution_owner.transport_ledger
            stream === nothing || Simflow.mark_transport_synchronized!(ledger;stream=stream)
            Simflow.mark_transport_synchronized!(ledger;stream=:default)
        end)
    end
    failures_before=length(errors)
    _attempt_cleanup!(errors,:structured_solver,
        () -> finalize_structured_solver!(run_state;device_completed))
    # A single thrown cleanup error keeps its identity; retain the finalizer's
    # resource detail instead of replacing it with a generic wrapper label.
    if length(errors)==failures_before+1 && !isempty(run_state.cleanup_failures) &&
       errors[end].resource===:structured_solver &&
       errors[end].error===first(run_state.cleanup_failures).error
        pop!(errors)
        append!(errors,run_state.cleanup_failures)
    end
    run_state.cleanup_failures=errors
    _throw_cleanup_failures(errors)
    return nothing
end

# Idempotent teardown also covers initialization or advancement failures.
function finalize_structured_solver!(run_state::StructuredSolverState;device_completed::Bool=true)
    run_state.finalized && return nothing
    errors=Any[]
    run_state.cleanup_failures=errors
    if device_completed && run_state.execution_owner!==nothing
        # Reject a foreign execution context without skipping host teardown or
        # authorizing device-buffer release from the caller's completion claim.
        device_completed=_attempt_cleanup!(errors,:execution_context,
            () -> Simflow.assert_execution_context!(run_state.execution_owner))
    end
    owner=run_state.communicator_resources
    buffers_completed=device_completed && !Simflow._communicator_has_pending(run_state.comm_cart) &&
        (run_state.execution_owner===nothing || run_state.execution_owner.transport_ledger===nothing ||
         isempty(run_state.execution_owner.transport_ledger.active)) &&
        (owner===nothing || Simflow._communicator_consumers_completed(owner))
    try
        _attempt_cleanup!(errors,:fallback_statistics,() -> begin
            if @isdefined(_DIAGNOSTICS_STATIC_ACTIVE) && _DIAGNOSTICS_STATIC_ACTIVE &&
               @isdefined(_EM_STATIC_ACTIVE) && _EM_STATIC_ACTIVE &&
               run_state.world_rank == 0 &&
               lowercase(get(ENV, "OPENCFD_CT_FALLBACK_COUNTS", "false")) in
               ("1", "true", "yes", "on") &&
               run_state.shared_ct_pos_meta !== nothing
                run_state.execution_owner===nothing || Simflow.assert_execution_context!(run_state.execution_owner)
                fallback = ct_fallback_counts(run_state.shared_ct_pos_meta)
                iteration = ct_fofc_iteration_counts(run_state.shared_ct_pos_meta)
                println(
                    "CT_FALLBACK_COUNTS " *
                    "weno_to_plm=$(fallback.weno_to_plm) " *
                    "plm_to_first=$(fallback.plm_to_first) " *
                    "hlld_to_hlle=$(fallback.hlld_to_hlle) " *
                    "characteristic_limited=$(fallback.characteristic_limited) " *
                    "point6_to_ao=$(fallback.point6_to_ao) " *
                    "point6_limited=$(fallback.point6_limited) " *
                    "face_p2a_to_ao=$(fallback.face_p2a_to_ao) " *
                    "face_p2a_to_midpoint=$(fallback.face_p2a_to_midpoint) " *
                    "fofc_cells=$(fallback.fofc_cells) " *
                    "fofc_faces=$(fallback.fofc_faces) " *
                    "fofc_limited=$(fallback.fofc_limited) " *
                    "fofc_new_cells=$(iteration.new_cells) " *
                    "fofc_bad_cells=$(iteration.bad_cells) " *
                    "fofc_reduced_cells=$(iteration.reduced_cells) " *
                    "fofc_unrecoverable_cells=$(iteration.unrecoverable_cells)",
                )
            end
        end)
        _attempt_cleanup!(errors, :observer_resources) do
            run_state.observer_resources === nothing ||
                Simflow._cleanup_case_resources!(run_state.observer_resources)
        end
        for name in (:ct_energy_budget_log,:split_energy_audit_log,:ct_energy_audit_log,
            :ct_local_audit_log,:ct_resistive_local_audit_log,:ct_point6_pressure_audit_log,
            :ct_interface_trace_capture_log,:ct_em_prod_log,:global_mass_audit_log)
            output=getproperty(run_state,name)
            output===nothing && continue
            _attempt_cleanup!(errors,name,() -> begin
                isopen(output) && close(output)
                # A failed close retains the handle for inspection; no automatic
                # retry is allowed after the finalization attempt has ended.
                setproperty!(run_state,name,nothing)
            end)
        end
        witness=run_state._evolution_witness_io
        if witness!==nothing && witness[]!==nothing
            _attempt_cleanup!(errors,:evolution_witness,() -> begin
                isopen(witness[]) && close(witness[])
                witness[]=nothing
            end)
        end
        if buffers_completed
            _attempt_cleanup!(errors,:startup_block_geometry,() -> begin
                run_state.startup_block_geometry === nothing || empty!(run_state.startup_block_geometry)
            end)
            _attempt_cleanup!(errors,:runtime_buffer_bindings,
                () -> _detach_structured_buffer_bindings!(run_state))
            _attempt_cleanup!(errors,:runtime_scratch_dicts,
                () -> isdefined((@__MODULE__), :_release_structured_scratch_dicts!) &&
                      _release_structured_scratch_dicts!(run_state))
        end
        run_state.communicator_resources === nothing ||
            _attempt_cleanup!(errors,:communicator_resources,
                () -> Simflow._close_communicators!(run_state.communicator_resources,MPI))
    finally
        run_state.finalized=true
        run_state.execution_owner===nothing || Simflow._close_execution_domain!(run_state.execution_owner)
        run_state.resources_completed=buffers_completed && isempty(errors) &&
            (owner===nothing || all(item -> item.released,owner.entries))
        if !buffers_completed || !isempty(errors) ||
           (owner!==nothing && any(item -> !item.released,owner.entries))
            Simflow._retain_case_resource_owner!(run_state)
        end
    end
    _throw_cleanup_failures(errors)
    return nothing
end

function _release_structured_scratch_value!(value, gpu_active::Bool, freed::Base.IdSet{Any})
    value === nothing && return nothing
    if ismutable(value)
        value in freed && return nothing
        push!(freed, value)
    end
    if value isa AbstractDict
        for nested in values(value)
            _release_structured_scratch_value!(nested, gpu_active, freed)
        end
        empty!(value)
    elseif value isa NamedTuple || value isa Tuple
        for nested in value
            _release_structured_scratch_value!(nested, gpu_active, freed)
        end
    elseif value isa Base.RefValue
        _release_structured_scratch_value!(value[], gpu_active, freed)
    elseif value isa AbstractArray
        if gpu_active && isdefined(@__MODULE__, :GPUArray) && value isa GPUArray
            gpu_unsafe_free!(value)
        elseif !(eltype(value) <: Number)
            for nested in value
                _release_structured_scratch_value!(nested, gpu_active, freed)
            end
        end
    elseif !(value isa Number || value isa AbstractString || value isa Symbol ||
             value isa Type || value isa Module || value isa Function) &&
           fieldcount(typeof(value)) > 0
        for index in 1:fieldcount(typeof(value))
            isdefined(value, index) || continue
            _release_structured_scratch_value!(getfield(value, index), gpu_active, freed)
        end
    end
    return nothing
end

function _release_structured_scratch_dicts!(run_state)
    isdefined(@__MODULE__, :_STRUCTURED_BLOCK_WAVES_CACHE) &&
        delete!(_STRUCTURED_BLOCK_WAVES_CACHE, run_state)
    hasproperty(run_state, :runtime_scratch_dicts) || return nothing
    dicts = run_state.runtime_scratch_dicts
    dicts === nothing && return nothing
    gpu_active = ((@isdefined(USE_CUDA) && USE_CUDA) || (@isdefined(USE_ROCM) && USE_ROCM)) &&
        isdefined(@__MODULE__, :gpu_unsafe_free!)
    gpu_active && isdefined(@__MODULE__, :gpu_sync) && gpu_sync()
    freed = Base.IdSet{Any}()
    for dict in dicts
        _release_structured_scratch_value!(dict, gpu_active, freed)
        dict isa AbstractDict && empty!(dict)
    end
    empty!(dicts)
    return nothing
end

function _detach_structured_buffer_bindings!(run_state)
    if hasproperty(run_state, :nan_flag_gpu) && run_state.nan_flag_gpu !== nothing
        flag = run_state.nan_flag_gpu
        gpu_active = ((@isdefined(USE_CUDA) && USE_CUDA) || (@isdefined(USE_ROCM) && USE_ROCM)) &&
            isdefined(@__MODULE__, :gpu_unsafe_free!) &&
            isdefined(@__MODULE__, :GPUArray) && flag isa GPUArray
        gpu_active && gpu_unsafe_free!(flag)
        run_state.nan_flag_gpu = nothing
    end
    if hasproperty(run_state, :nan_flag_cpu) && run_state.nan_flag_cpu !== nothing
        run_state.nan_flag_cpu = nothing
    end
    if hasproperty(run_state, :checkpoint_manager) && run_state.checkpoint_manager !== nothing
        run_state.checkpoint_manager = nothing
    end
    if hasproperty(run_state, :checkpoint_run_id) && run_state.checkpoint_run_id !== nothing
        run_state.checkpoint_run_id = nothing
    end
    if hasproperty(run_state, :ghost_pool) && run_state.ghost_pool !== nothing
        if isdefined(@__MODULE__, :GhostBufferPool) && run_state.ghost_pool isa GhostBufferPool &&
           isdefined(@__MODULE__, :free_ghost_buffer_pool!)
            free_ghost_buffer_pool!(run_state.ghost_pool)
        end
        run_state.ghost_pool = nothing
    end
    if hasproperty(run_state, :communication) && hasproperty(run_state.communication, :wlsq_patch_plan) &&
       run_state.communication.wlsq_patch_plan !== nothing
        if isdefined(@__MODULE__, :StructuredWLSQPatchPlan) &&
           run_state.communication.wlsq_patch_plan isa StructuredWLSQPatchPlan &&
           isdefined(@__MODULE__, :free_structured_wlsq_patch_plan!)
            free_structured_wlsq_patch_plan!(run_state.communication.wlsq_patch_plan)
        end
        run_state.communication.wlsq_patch_plan = nothing
    end
    if isdefined(@__MODULE__, :clear_viscous_metric_cache!) && hasproperty(run_state, :blocks) &&
       run_state.blocks !== nothing
        clear_viscous_metric_cache!(run_state.blocks)
    end
    if isdefined(@__MODULE__, :clear_point6_face_geom_cache!) && hasproperty(run_state, :blocks) &&
       run_state.blocks !== nothing
        clear_point6_face_geom_cache!(run_state.blocks)
    end
    return nothing
end
