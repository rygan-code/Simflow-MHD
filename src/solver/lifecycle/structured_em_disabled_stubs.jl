# Lightweight stubs when the electromagnetics solver module is disabled at compile time
# (`ENABLE_EM_MODULE == false`). Preserves shared non-EM solver compatibility without
# compiling CT, external-field, GLM, FOFC, or CT-audit kernels.

if !@isdefined(CT_POS_META_LEN)
    const CT_POS_META_LEN = 23
end
if !@isdefined(CT_POS_VALUE_LEN)
    const CT_POS_VALUE_LEN = 21
end
if !@isdefined(_ct_energy_budget_enabled)
    const _ct_energy_budget_enabled = false
end

"""Zero-field fallback for prescribed magnetic BCs when EM is statically disabled."""
@inline boundary_external_magnetic_field_components(args...) =
    (zero(FT), zero(FT), zero(FT))

"""No-op external magnetic BC canonicalizer when EM is statically disabled."""
canonicalize_external_magnetic_bc_parameters!(host_module::Module, face_bc, bc_params) = 0

"""No-op external magnetic field initializer when EM is statically disabled."""
_run_configured_external_magnetic_field_process!(
    host_module::Module, blocks; kwargs...
) = false

"""Return an empty cache map when EM is statically disabled."""
build_structured_external_field_caches(
    host_module::Module, blocks, face_bc, bc_params, Block_Nprocs, world_rank::Integer
) = Dict{Int,Any}()

build_ct_sync_plan(args...; kwargs...) = nothing
ct_lowbeta_diagnostic_snapshot(args...; kwargs...) = nothing
ct_initial_relative_face_divergence(args...; kwargs...) = zero(FT)
ct_validate_weno7_configuration(args...; kwargs...) = nothing

function ct_fallback_counts(args...)
    return (
        weno_to_plm=0, plm_to_first=0, hlld_to_hlle=0,
        characteristic_limited=0, point6_to_ao=0, point6_limited=0,
        face_p2a_to_ao=0, face_p2a_to_midpoint=0,
        fofc_cells=0, fofc_faces=0, fofc_limited=0,
    )
end

function ct_fofc_iteration_counts(args...)
    return (new_cells=0, bad_cells=0, reduced_cells=0, unrecoverable_cells=0)
end

ct_fill_zerograd_face_b!(args...; kwargs...) = nothing
ct_fill_periodic_face_b!(args...; kwargs...) = nothing
ct_fill_reflecting_wall_face_b!(args...; kwargs...) = nothing
ct_fill_insulating_wall_face_b!(args...; kwargs...) = nothing
ct_fill_external_field_face_b!(args...; kwargs...) = nothing
ct_enforce_physical_edge_emf!(args...; kwargs...) = nothing
ct_local_audit_replay_before_update!(args...; kwargs...) = nothing
ct_reset_positivity!(args...; kwargs...) = nothing
ct_check_positivity_or_abort!(args...; kwargs...) = nothing
ct_em_validate_final_writes!(args...; kwargs...) = nothing

"""Initialize non-EM ghost diagnostics (retaining host NaN stage reporting)."""
function initialize_structured_ghost_diagnostics!(run_state)
    _structured_ghost_stage_nan_diag =
        (!@isdefined(ENABLE_DIAGNOSTICS_MODULE) || ENABLE_DIAGNOSTICS_MODULE) &&
        lowercase(get(
            ENV, "OPENCFD_STRUCTURED_GHOST_STAGE_NAN_DIAG", "false",
        )) in ("1", "true", "yes", "on")
    run_state._ct_should_report_fallback = (_::Integer) -> false
    run_state._structured_ghost_stage_nan_report! = function(label, bid, b)
        _structured_ghost_stage_nan_diag || return nothing
        gpu_sync()
        q_host = Array(b.Q)
        nan_indices = findall(isnan, q_host)
        nonfinite_indices = findall(value -> !isfinite(value), q_host)
        counts = ntuple(
            n -> count(index -> index[4] == n, nonfinite_indices),
            size(q_host, 4),
        )
        sample = Tuple(q_host[3, 3, 3, :])
        first_nonfinite = isempty(nonfinite_indices) ?
            nothing : first(nonfinite_indices)
        println(
            "STRUCTURED_GHOST_STAGE_NAN stage=$(label) rank=$(run_state.world_rank) " *
            "block=$(bid) first_nonfinite=$(first_nonfinite) nonfinite=" *
            "$(length(nonfinite_indices)) nan=$(length(nan_indices)) " *
            "by_component=$(counts) q_3_3_3=$(sample)",
        )
        flush(stdout)
        return nothing
    end
    return nothing
end

"""Initialize disabled EM/CT runtime diagnostic state for non-EM structured runs."""
function initialize_structured_runtime_diagnostics!(run_state)
    run_state._split_energy_audit_enabled = false
    run_state._ct_energy_audit_enabled = false
    run_state._ct_local_audit_enabled = false
    run_state._ct_resistive_local_audit_enabled = false
    run_state._ct_local_rusanov_enabled = false
    run_state.ct_em_prod_cfg = (
        enabled=false, block=-1, cell=(0, 0, 0), lcell=(0, 0, 0), path="", step=-1,
    )
    run_state.ct_carrier_min_probe = Dict{Int,Any}()
    run_state.ct_carrier_face_diag = Dict{Int,Any}()
    run_state.ct_point6_pressure_audit_max_step = 0
    return nothing
end

"""Bind no-op CT state operations when EM is statically disabled."""
function initialize_structured_ct_state_operations!(run_state)
    run_state.activate_ct_background_split! = () -> nothing
    run_state.sync_ct_background_face_halos! = () -> nothing
    run_state.fill_ct_energy_physical_halos! = () -> nothing
    run_state.sync_ct_energy_carriers! = () -> nothing
    run_state.sync_ct_fofc_flags! = () -> nothing
    run_state.sync_ct_initial_q_ghosts! = () -> nothing
    run_state.finalize_ct_provisional_state! = (; kwargs...) -> nothing
    run_state.finalize_ct_interior_state! = (; kwargs...) -> nothing
    run_state.external_ct_boundary_active = () -> false
    run_state.apply_external_ct_face_b_boundaries! = (; kwargs...) -> nothing
    run_state.apply_insulating_ct_face_b_boundaries! = (; kwargs...) -> nothing
    run_state.sync_ct_face_b_halos! = (; kwargs...) -> nothing
    run_state.check_ct_sync_transition! = (_step::Integer, _rk_stage::Integer) -> nothing
    run_state.finalize_ct_face_b_stage! = (; kwargs...) -> nothing
    return nothing
end

"""Bind no-op resistive CT operations when EM is statically disabled."""
function initialize_structured_resistive_flux_operations!(run_state)
    run_state.compute_resistive_ct_edge_emf! = (args...; kwargs...) -> nothing
    run_state.finalize_local_ct_edge_emf! = (args...; kwargs...) -> nothing
    run_state.set_resistive_ct_face_energy! = (args...; kwargs...) -> nothing
    return nothing
end

"""Bind no-op CT stage audit callbacks when EM is statically disabled."""
function initialize_structured_stage_audits!(run_state)
    run_state._ct_point6_pressure_audit_node! = (args...; kwargs...) -> nothing
    run_state._ct_local_audit_seed! = (_state, _stage::Int) -> nothing
    run_state._ct_local_audit_div! = (_state, _stage::Int, _bid::Int; kwargs...) -> nothing
    run_state._ct_local_audit_split_correction! = (args...) -> nothing
    run_state._ct_local_audit_faceb! = (args...) -> nothing
    run_state._capture_solver_hodge_stage! = (args...) -> false
    run_state._ct_local_audit_after_face_update! = (_state, _stage::Int) -> nothing
    run_state._ct_local_audit_after_recovery! = (_state, _stage::Int) -> nothing
    run_state._ct_local_audit_after_positivity! = (_state, _stage::Int) -> nothing
    run_state._ct_local_audit_stage_close! = (args...) -> nothing
    run_state._ct_fofc_anchor_diagnostic_enabled = false
    run_state._ct_first_violation_locate! = (_state) -> nothing
    return nothing
end

structured_task_fofc_auxiliary(_node)::Bool = false
structured_task_fofc_active(_node, _state)::Bool = true
begin_structured_rk_fofc_iteration!(_task) = nothing
finalize_structured_rk_fofc_iteration!(_task, _stage, _iteration) = nothing
apply_structured_rk_ct_face_update!(args...; kwargs...) = nothing
apply_structured_rk_glm_update!(args...; kwargs...) = nothing

function finalize_structured_rk_stage!(task, stage::Integer, _node)
    recover_structured_rk_stage!(task, stage)
    return nothing
end

function report_structured_rk_positivity!(task, stage::Integer)
    task.diagnostics._ct_local_audit_after_positivity!(task.step, stage)
    return nothing
end
