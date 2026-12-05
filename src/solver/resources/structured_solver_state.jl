# Per-solve shared state for initialization and task callbacks.
# Fields replace lexical captures from the former monolithic driver.
# Initialization order is explicit in time_step; scratch arrays keep their
# original backend, element type, ownership and lifetime.
if !isdefined(@__MODULE__, :Simflow)
    import Simflow
end
if !@isdefined(RunControl)
    include(joinpath(@__DIR__, "structured_run_control.jl"))
end
if !@isdefined(StructuredStepState)
    include(joinpath(@__DIR__, "structured_step_state.jl"))
end
include(joinpath(@__DIR__, "structured_resource_state.jl"))
mutable struct StructuredSolverState <: Simflow.AbstractStructuredSolverState
    run_control::RunControl
    finalized::Bool
    # Finalized records that teardown was attempted, not that every resource
    # was released. Preserve failed handles and all ordered cleanup failures.
    cleanup_failures
    resources_completed
    case_failure
    restored_ct_epert
    restored_ct_face_b
    restored_ct_point6_anchor_payloads
    restored_ct_rho_e_aux
    restored_implicit_history
    restored_implicit_steps
    couple_cebl!
    init_rpo_mode
    structured_final_plot_task_context::Union{Nothing,StructuredTaskContext}
    structured_implicit_task_context::Union{Nothing,StructuredTaskContext}
    structured_implicit_task_state
    structured_post_task_context::Union{Nothing,StructuredTaskContext}
    structured_post_task_state
    structured_resistive_task_context::Union{Nothing,StructuredTaskContext}
    structured_resistive_task_state
    structured_rk_source_active
    structured_rk_task_context::Union{Nothing,StructuredTaskContext}
    structured_rk_task_state
    structured_task_context::Union{Nothing,StructuredTaskContext}
    structured_task_ct_active
    structured_task_gamma
    boundary_provider
    case_extensions
    structured_taskgraph_sync!
    activate_ct_background_split!
    apply_external_ct_face_b_boundaries!
    apply_insulating_ct_face_b_boundaries!
    check_ct_sync_transition!
    external_ct_boundary_active
    fill_ct_energy_physical_halos!
    finalize_ct_face_b_stage!
    finalize_ct_interior_state!
    finalize_ct_provisional_state!
    sync_ct_background_face_halos!
    sync_ct_energy_carriers!
    sync_ct_face_b_halos!
    sync_ct_fofc_flags!
    sync_ct_initial_q_ghosts!
    compute_resistive_ct_edge_emf!
    finalize_local_ct_edge_emf!
    set_resistive_ct_face_energy!
    filter_components
    interface_filter_active
    structured_task_callbacks::Union{Nothing,AbstractDict{Symbol,Function}}
    sync_blocks!
    _structured_rk_a
    _structured_rk_block_from_node
    _structured_rk_fofc_iteration
    _structured_rk_fofc_task_active
    _structured_rk_is_fofc_auxiliary
    _structured_rk_junction_epoch
    _structured_rk_stage_from_node
    run_structured_resistive_taskgraph_step!
    structured_rk_task_callbacks::Union{Nothing,AbstractDict{Symbol,Function}}
    structured_post_task_callbacks::Union{Nothing,AbstractDict{Symbol,Function}}
    initialize_structured_task_context!
    run_structured_explicit_taskgraph_step!
    run_structured_final_plot_taskgraph!
    run_structured_post_taskgraph_step!
    run_structured_implicit_taskgraph_step!
    mesh::StructuredMeshResources
    workspace::StructuredNumericalWorkspace
    communication::StructuredCommunicationResources
    diagnostics::StructuredDiagnosticsState
end

function _cached_sorted_block_ids!(cache::Vector{Int}, blocks::AbstractDict)
    if length(cache) != length(blocks) || any(bid -> !haskey(blocks, bid), cache)
        empty!(cache)
        sizehint!(cache, length(blocks))
        for bid in keys(blocks)
            push!(cache, Int(bid))
        end
        sort!(cache)
    end
    return cache
end

function StructuredSolverState(; world_rank, comm_cart, Block_Nprocs, kwargs...)
    # Named defaults make the sole positional construction auditable.
    defaults = (
        run_control = RunControl(),
        finalized = false,
        cleanup_failures = Any[],
        resources_completed = false,
        case_failure = nothing,
        restored_ct_epert = nothing,
        restored_ct_face_b = nothing,
        restored_ct_point6_anchor_payloads = nothing,
        restored_ct_rho_e_aux = nothing,
        restored_implicit_history = nothing,
        restored_implicit_steps = nothing,
        couple_cebl! = nothing,
        init_rpo_mode = nothing,
        structured_final_plot_task_context = nothing,
        structured_implicit_task_context = nothing,
        structured_implicit_task_state = nothing,
        structured_post_task_context = nothing,
        structured_post_task_state = nothing,
        structured_resistive_task_context = nothing,
        structured_resistive_task_state = nothing,
        structured_rk_source_active = nothing,
        structured_rk_task_context = nothing,
        structured_rk_task_state = nothing,
        structured_task_context = nothing,
        structured_task_ct_active = nothing,
        structured_task_gamma = nothing,
        boundary_provider = nothing,
        case_extensions = nothing,
        structured_taskgraph_sync! = nothing,
        activate_ct_background_split! = nothing,
        apply_external_ct_face_b_boundaries! = nothing,
        apply_insulating_ct_face_b_boundaries! = nothing,
        check_ct_sync_transition! = nothing,
        external_ct_boundary_active = nothing,
        fill_ct_energy_physical_halos! = nothing,
        finalize_ct_face_b_stage! = nothing,
        finalize_ct_interior_state! = nothing,
        finalize_ct_provisional_state! = nothing,
        sync_ct_background_face_halos! = nothing,
        sync_ct_energy_carriers! = nothing,
        sync_ct_face_b_halos! = nothing,
        sync_ct_fofc_flags! = nothing,
        sync_ct_initial_q_ghosts! = nothing,
        compute_resistive_ct_edge_emf! = nothing,
        finalize_local_ct_edge_emf! = nothing,
        set_resistive_ct_face_energy! = nothing,
        filter_components = nothing,
        interface_filter_active = nothing,
        structured_task_callbacks = nothing,
        sync_blocks! = nothing,
        _structured_rk_a = nothing,
        _structured_rk_block_from_node = nothing,
        _structured_rk_fofc_iteration = nothing,
        _structured_rk_fofc_task_active = nothing,
        _structured_rk_is_fofc_auxiliary = nothing,
        _structured_rk_junction_epoch = nothing,
        _structured_rk_stage_from_node = nothing,
        run_structured_resistive_taskgraph_step! = nothing,
        structured_rk_task_callbacks = nothing,
        structured_post_task_callbacks = nothing,
        initialize_structured_task_context! = nothing,
        run_structured_explicit_taskgraph_step! = nothing,
        run_structured_final_plot_taskgraph! = nothing,
        run_structured_post_taskgraph_step! = nothing,
        run_structured_implicit_taskgraph_step! = nothing,
        mesh = StructuredMeshResources(;world_rank, Block_Nprocs),
        workspace = StructuredNumericalWorkspace(),
        communication = StructuredCommunicationResources(;comm_cart),
        diagnostics = StructuredDiagnosticsState(),
    )
    state = StructuredSolverState(values(defaults)...)
    for (name, value) in kwargs
        name in Simflow._STRUCTURED_RESOURCE_OWNERS && throw(ArgumentError(
            "resource owner $name is constructed by StructuredSolverState; seed its leaf fields instead",
        ))
        # Control aliases were not constructor fields after A.2. Keep that
        # boundary; run_control itself remains an optional original keyword.
        (name in fieldnames(typeof(state)) ||
         Simflow._structured_resource_owner_name(name) !== nothing) ||
            throw(ArgumentError("unknown StructuredSolverState keyword $name"))
        setproperty!(state, name, value)
    end
    return state
end

function initialize_structured_run_control!(run_state::StructuredSolverState)
    run_state.forcex = zero(FT)
    run_state.flowx  = zero(FT)

    run_state.activeTime = zero(FT)
    run_state.tt = 0
    run_state.current_dt = dt
    run_state.bdf2_previous_dt = nothing # last accepted physical interval, never a candidate
    run_state.bdf2_growth_limit = FT(isdefined(@__MODULE__, :dual_time_dt_growth_limit) ?
        dual_time_dt_growth_limit : 1.5)
    run_state.restored_ct_face_b = Set{Int}()
    run_state.restored_ct_epert = Set{Int}()
    run_state.restored_ct_rho_e_aux = Set{Int}()
    run_state.restored_ct_point6_anchor_payloads = Dict{Int,Any}()
    run_state.restored_implicit_history = Set{Int}()
    run_state.restored_implicit_steps = FT[]
    run_state.ch_glm_current = (!@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE) ? one(FT) : zero(FT)
    run_state.global_avg_count = 0
    return nothing
end

@inline _structured_ch_glm(control) = control.ch_glm_current === nothing ? zero(FT) : FT(control.ch_glm_current)

# Bind only the dependencies consumed by this path, after all case providers
# have been registered/decorated. These are borrowed owners, never a solver-root
# proxy. The explicit services retain existing failure/diagnostic boundaries.
function structured_callback_execution(run, state, path::Val)
    return StructuredTaskExecution(state, run.mesh, run.workspace, run.communication,
        run.diagnostics, run.run_control, _structured_callback_operations(run, path))
end
function _structured_callback_operations(run, ::Val{:rk})
    return (; run.boundary_provider, run.compute_resistive_ct_edge_emf!, run.finalize_ct_face_b_stage!,
        run.finalize_local_ct_edge_emf!, run.run_structured_resistive_taskgraph_step!,
        run.set_resistive_ct_face_energy!, run.structured_rk_source_active,
        run.sync_blocks!, run.sync_ct_fofc_flags!,
        block_slot! = (operation, bid; keywords...) ->
            _structured_block_slot!(operation, run, bid; keywords...),
        block_wave_slot! = (operation, wave_bids; keywords...) ->
            _structured_block_wave_slot!(operation, run, wave_bids; keywords...),
        block_waves = () -> _structured_block_waves!(run),
        replay_before_update! = (arguments...) -> ct_local_audit_replay_before_update!(run, arguments...))
end
function _structured_callback_operations(run, ::Val{:ghost})
    return (; run.boundary_provider, run.sync_ct_initial_q_ghosts!, run.check_ct_sync_transition!, run.couple_cebl!,
        run.fill_ct_energy_physical_halos!, run.filter_components,
        run.finalize_ct_interior_state!, run.finalize_ct_provisional_state!,
        run.interface_filter_active, run.structured_task_ct_active,
        run.structured_task_gamma, run.sync_ct_energy_carriers!,
        block_slot! = (operation, bid; keywords...) ->
            _structured_block_slot!(operation, run, bid; keywords...),
        block_wave_slot! = (operation, wave_bids; keywords...) ->
            _structured_block_wave_slot!(operation, run, wave_bids; keywords...),
        block_waves = () -> _structured_block_waves!(run))
end
_structured_callback_operations(run, ::Val{:post}) =
    (; run.sync_blocks!, observe! = operation ->
        Simflow._with_case_observer_state!(operation, @__MODULE__, run))
_structured_callback_operations(run, ::Val{:implicit}) = (; run.sync_blocks!)
_structured_callback_operations(run, ::Val{:resistive}) =
    (; run.compute_resistive_ct_edge_emf!, run.finalize_local_ct_edge_emf!,
       run.set_resistive_ct_face_energy!, run.finalize_ct_face_b_stage!,
       run.sync_blocks!, run.structured_task_gamma)
