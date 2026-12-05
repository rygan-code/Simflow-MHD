# Resource owners for one classical solve. Leaf declarations/defaults retain
# their original types and values; construction allocates no physical buffer.
# Block still owns geometry AND evolution arrays. Module Refs borrow them.

Base.@kwdef mutable struct StructuredMeshResources
    world_rank::Int
    Block_Nprocs
    Nblocks = nothing
    Nx_b = nothing
    Ny_b = nothing
    Nz_b = nothing
    _rank_offsets_setup = nothing
    _structured_periodic_face_mask = nothing
    bc_params = nothing
    blocks::Union{Nothing,Dict{Int,Block}} = nothing
    # Local acquisition candidates remain owned while peers vote. They are
    # neither committed evolution state nor a second source of Block geometry.
    startup_block_geometry = nothing
    connectivity = nothing
    end_bound = nothing
    face_bc = nothing
    metric_mode = nothing
    multi_block_mode = nothing
    nxp = nothing
    nyp = nothing
    nzp = nothing
    rank_offsets = nothing
    rankx = nothing
    ranky = nothing
    rankz = nothing
    temp_metric_auxiliary_h = nothing
    temp_metric_auxiliary_pre_h = nothing
    temp_metrics_h = nothing
    temp_metrics_pre_h = nothing
    was_computed_h = nothing
    was_computed_pre_h = nothing
    b0 = nothing
    first_bid = nothing
    initial_metric_coordinates_h = nothing
    singularity_info = nothing
end

Base.@kwdef mutable struct StructuredNumericalWorkspace
    _g = nothing
    ct_stage_flux_captures = nothing
    max_nxp = nothing
    max_nyp = nothing
    max_nzp = nothing
    shared_Fx = nothing
    shared_Fy = nothing
    shared_Fz = nothing
    shared_em_scratch_x = nothing
    shared_em_scratch_y = nothing
    shared_em_scratch_z = nothing
    shared_em_x = nothing
    shared_em_y = nothing
    shared_em_z = nothing
    shared_producer_flux_scratch_x = nothing
    shared_producer_flux_scratch_y = nothing
    shared_producer_flux_scratch_z = nothing
    shared_producer_flux_x = nothing
    shared_producer_flux_y = nothing
    shared_producer_flux_z = nothing
    split_energy_rhs5 = nothing
    split_face_before = nothing
    cache_i = nothing
    cache_j = nothing
    cache_k = nothing
    point_scratch = nothing
    resistive_edge_buffers = nothing
    resistive_hodge_buffers = nothing
    rkl2_buffers = nothing
    shared_Fvx = nothing
    shared_Fvy = nothing
    shared_Fvz = nothing
    shared_cc_ex = nothing
    shared_cc_ey = nothing
    shared_cc_ez = nothing
    shared_ct_pos_meta = nothing
    shared_ct_pos_values = nothing
    shared_dU_forced = nothing
    shared_positivity_count = nothing
    shared_shock_flag = nothing
    shared_shock_flag_host = nothing
    shared_resistive_q = nothing
    shared_rho_sum_x = nothing
    shared_rho_sum_y = nothing
    shared_rho_sum_z = nothing
    weno7_fail_meta = nothing
    weno7_fail_value = nothing
    external_field_caches = nothing
    threads_light = nothing
    threads_recon_i = nothing
    threads_recon_j = nothing
    threads_recon_k = nothing
    threads_visc_i = nothing
    threads_visc_j = nothing
    threads_visc_k = nothing
    ct_background_ready = nothing
    ct_background_split_enabled = nothing
    ct_face_state_ready = nothing
    ct_point6_temporal_anchors = nothing
    structured_rk_source_buffers = nothing
    structured_source_energy_increments = nothing
    structured_source_internal_increments = nothing
    # Full-value split candidates. These are workspace, never restart state.
    structured_split_source_buffers = nothing
    ct_point6_initial_energy_closure_pending = nothing
    ct_point6_physical_fluid_refresh_pending = nothing
    ct_point6_rkl2_energy_closure_pending = nothing
    runtime_scratch_dicts = nothing
end

Base.@kwdef mutable struct StructuredCommunicationResources
    # Runtime modules bridge this field to Simflow.CommunicatorResources before
    # mesh construction. `nothing` keeps low-level fixture states loadable.
    communicator_resources = nothing
    case_failure_domain = nothing
    comm_cart
    block_comms::Union{Nothing,Dict{Int,MPI.Comm}} = nothing
    ct_derivation_halo_plan = nothing
    resistive_hodge_halo_plan = nothing
    ct_junction_plan = nothing
    ct_sync_plan = nothing
    wlsq_patch_plan = nothing
    ghost_pool = nothing
    structured_task_sync_state = nothing
    structured_interior_ready = nothing
    structured_overlap_enabled = nothing
    compute_stream = nothing
    execution_owner = nothing
end

Base.@kwdef mutable struct StructuredDiagnosticsState
    # Published only after successful input restoration, not a continuation or
    # bitwise certificate. The preflight report remains private until then.
    checkpoint_recovery_report = nothing
    # Persistent observer logs are acquired before their headers, and closed
    # independently of device/communicator completion by this numeric owner.
    observer_resources = nothing
    _ct_should_report_fallback = nothing
    _structured_ghost_stage_nan_report! = nothing
    _ct_energy_audit_enabled = nothing
    _ct_local_audit_enabled = nothing
    _ct_local_rusanov_enabled = nothing
    _ct_resistive_local_audit_enabled = nothing
    _split_energy_audit_enabled = nothing
    ct_em_prod_cfg = nothing
    ct_em_prod_log = nothing
    ct_energy_audit_cfg = nothing
    ct_energy_audit_log = nothing
    ct_energy_audit_scratch = nothing
    ct_energy_budget_log = nothing
    ct_energy_budget_scratch = nothing
    ct_interface_trace_capture_log = nothing
    ct_interface_trace_cfg = nothing
    ct_interface_trace_inv_volume = nothing
    ct_interface_trace_scratch = nothing
    ct_local_audit_cfg = nothing
    ct_local_audit_log = nothing
    ct_local_audit_scratch = nothing
    ct_point6_pressure_audit_log = nothing
    ct_point6_pressure_audit_max_step = nothing
    ct_point6_pressure_audit_scratch = nothing
    ct_resistive_local_audit_cfg = nothing
    ct_resistive_local_audit_log = nothing
    ct_resistive_local_audit_scratch = nothing
    split_energy_audit_log = nothing
    halo_progress_trace = nothing
    _capture_solver_hodge_stage! = nothing
    _ct_first_violation_locate! = nothing
    _ct_fofc_anchor_diagnostic_enabled = nothing
    # Read-only carrier positivity probe buffer; `nothing` when disabled.
    ct_carrier_positivity_probe = nothing
    # Targeted per-face q advection/cooling diagnostics; `nothing` when off.
    ct_carrier_face_diag = nothing
    # Whole-array min(q) reduction + single-cell context capture for the
    # entropy carrier. `nothing` when disabled: no allocation, no launch.
    ct_carrier_min_probe = nothing
    ct_carrier_min_probe_hit = false
    # Compatibility spare after P4-A.4: active Moll clip scalars are owned by
    # the registered case closure. Keep this diagnostics Dict and its legacy
    # root alias; builtin migrated cases no longer populate it.
    _moll_carrier_clip = Dict{Int,Any}()
    _ct_local_audit_after_face_update! = nothing
    _ct_local_audit_after_positivity! = nothing
    _ct_local_audit_after_recovery! = nothing
    _ct_local_audit_div! = nothing
    _ct_local_audit_faceb! = nothing
    _ct_local_audit_seed! = nothing
    _ct_local_audit_split_correction! = nothing
    _ct_local_audit_stage_close! = nothing
    _ct_point6_pressure_audit_node! = nothing
    global_mass_audit_log = nothing
    _evolution_witness_base = nothing
    _evolution_witness_enabled = nothing
    _evolution_witness_io = nothing
    _evolution_witness_path = nothing
    checkpoint_manager = nothing
    checkpoint_run_id = nothing
    nan_flag_gpu = nothing
    nan_flag_cpu = nothing
end
