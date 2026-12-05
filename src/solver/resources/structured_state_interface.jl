# Load before public lifecycle methods. Concrete case state and RunControl are
# created later in runtime modules; these property methods must be visible to
# already compiled callers without depending on methods from a newer world.
abstract type AbstractStructuredSolverState end

const _STRUCTURED_CONTROL_PROPERTIES = (
    :activeTime, :tt, :current_dt, :dt_min, :max_time_limit,
    :bdf2_previous_dt, :bdf2_growth_limit, :forcex, :flowx,
    :cmf_f1_val, :deschamps_f1_val, :deschamps_flowx_val,
    :hit_u_mean, :hit_v_mean, :hit_w_mean,
    :ch_glm_current, :global_avg_count,
)


const _STRUCTURED_RESOURCE_OWNERS = (:mesh, :workspace, :communication, :diagnostics)

const _STRUCTURED_MESH_PROPERTIES = (
    :world_rank, :Block_Nprocs, :Nblocks, :Nx_b,
    :Ny_b, :Nz_b, :_rank_offsets_setup, :_structured_periodic_face_mask,
    :bc_params, :blocks, :startup_block_geometry, :connectivity,
    :end_bound, :face_bc, :metric_mode, :multi_block_mode,
    :nxp, :nyp, :nzp, :rank_offsets,
    :rankx, :ranky, :rankz, :temp_metric_auxiliary_h,
    :temp_metric_auxiliary_pre_h, :temp_metrics_h, :temp_metrics_pre_h, :was_computed_h,
    :was_computed_pre_h, :b0, :first_bid, :initial_metric_coordinates_h,
    :singularity_info,
)

const _STRUCTURED_WORKSPACE_PROPERTIES = (
    :_g,
    :ct_stage_flux_captures, :max_nxp, :max_nyp, :max_nzp,
    :shared_Fx, :shared_Fy, :shared_Fz, :shared_em_scratch_x,
    :shared_em_scratch_y, :shared_em_scratch_z, :shared_em_x, :shared_em_y,
    :shared_em_z, :shared_producer_flux_scratch_x, :shared_producer_flux_scratch_y, :shared_producer_flux_scratch_z,
    :shared_producer_flux_x, :shared_producer_flux_y, :shared_producer_flux_z, :split_energy_rhs5,
    :split_face_before, :cache_i, :cache_j, :cache_k,
    :point_scratch, :resistive_edge_buffers, :resistive_hodge_buffers, :rkl2_buffers, :shared_Fvx,
    :shared_Fvy, :shared_Fvz, :shared_cc_ex, :shared_cc_ey,
    :shared_cc_ez, :shared_ct_pos_meta, :shared_ct_pos_values,
    :shared_dU_forced, :shared_positivity_count, :shared_shock_flag, :shared_shock_flag_host, :shared_resistive_q, :shared_rho_sum_x,
    :shared_rho_sum_y, :shared_rho_sum_z, :weno7_fail_meta, :weno7_fail_value,
    :external_field_caches, :threads_light, :threads_recon_i, :threads_recon_j,
    :threads_recon_k, :threads_visc_i, :threads_visc_j, :threads_visc_k,
    :ct_background_ready, :ct_background_split_enabled, :ct_face_state_ready, :ct_point6_temporal_anchors,
    :structured_rk_source_buffers, :structured_source_energy_increments, :structured_source_internal_increments, :structured_split_source_buffers, :ct_point6_initial_energy_closure_pending,
    :ct_point6_physical_fluid_refresh_pending, :ct_point6_rkl2_energy_closure_pending, :runtime_scratch_dicts,
)

const _STRUCTURED_COMMUNICATION_PROPERTIES = (
    :communicator_resources, :case_failure_domain, :comm_cart, :block_comms,
    :ct_derivation_halo_plan, :resistive_hodge_halo_plan, :ct_junction_plan, :ct_sync_plan,
    :wlsq_patch_plan,
    :ghost_pool, :structured_task_sync_state, :structured_interior_ready, :structured_overlap_enabled,
    :compute_stream, :execution_owner,
)

const _STRUCTURED_DIAGNOSTICS_PROPERTIES = (
    :checkpoint_recovery_report,
    :observer_resources,
    :_ct_should_report_fallback, :_structured_ghost_stage_nan_report!, :_ct_energy_audit_enabled,
    :_ct_local_audit_enabled, :_ct_local_rusanov_enabled, :_ct_resistive_local_audit_enabled, :_split_energy_audit_enabled,
    :ct_em_prod_cfg, :ct_em_prod_log, :ct_energy_audit_cfg, :ct_energy_audit_log,
    :ct_energy_audit_scratch, :ct_energy_budget_log, :ct_energy_budget_scratch, :ct_interface_trace_capture_log,
    :ct_interface_trace_cfg, :ct_interface_trace_inv_volume, :ct_interface_trace_scratch, :ct_local_audit_cfg,
    :ct_local_audit_log, :ct_local_audit_scratch, :ct_point6_pressure_audit_log, :ct_point6_pressure_audit_max_step,
    :ct_point6_pressure_audit_scratch, :ct_resistive_local_audit_cfg, :ct_resistive_local_audit_log, :ct_resistive_local_audit_scratch,
    :split_energy_audit_log, :halo_progress_trace, :_capture_solver_hodge_stage!, :_ct_first_violation_locate!,
    :_ct_fofc_anchor_diagnostic_enabled, :ct_carrier_positivity_probe, :ct_carrier_face_diag, :ct_carrier_min_probe,
    :ct_carrier_min_probe_hit, :_moll_carrier_clip, :_ct_local_audit_after_face_update!,
    :_ct_local_audit_after_positivity!, :_ct_local_audit_after_recovery!, :_ct_local_audit_div!, :_ct_local_audit_faceb!,
    :_ct_local_audit_seed!, :_ct_local_audit_split_correction!, :_ct_local_audit_stage_close!, :_ct_point6_pressure_audit_node!,
    :global_mass_audit_log, :_evolution_witness_base, :_evolution_witness_enabled, :_evolution_witness_io,
    :_evolution_witness_path, :checkpoint_manager, :checkpoint_run_id, :nan_flag_gpu, :nan_flag_cpu,
)

const _STRUCTURED_RESOURCE_PROPERTIES = (
    _STRUCTURED_MESH_PROPERTIES..., _STRUCTURED_WORKSPACE_PROPERTIES...,
    _STRUCTURED_COMMUNICATION_PROPERTIES..., _STRUCTURED_DIAGNOSTICS_PROPERTIES...,
)

@inline function _structured_resource_owner_name(name::Symbol)
    name in _STRUCTURED_MESH_PROPERTIES && return :mesh
    name in _STRUCTURED_WORKSPACE_PROPERTIES && return :workspace
    name in _STRUCTURED_COMMUNICATION_PROPERTIES && return :communication
    name in _STRUCTURED_DIAGNOSTICS_PROPERTIES && return :diagnostics
    return nothing
end

execution_domain(state::AbstractStructuredSolverState) = execution_domain(state.execution_owner)

@inline function Base.getproperty(state::AbstractStructuredSolverState, name::Symbol)
    name in _STRUCTURED_CONTROL_PROPERTIES &&
        return getfield(getfield(state, :run_control), name)
    owner = _structured_resource_owner_name(name)
    owner === nothing && return getfield(state, name)
    return getfield(getfield(state, owner), name)
end

@inline function Base.setproperty!(state::AbstractStructuredSolverState, name::Symbol, value)
    if name in (:structured_task_callbacks,:structured_rk_task_callbacks,:structured_post_task_callbacks)
        getfield(state,name) isa FrozenCaseCallbacks && throw(ArgumentError(
            "case callback bindings are frozen; use registered case extension slots"))
    elseif name === :case_extensions
        getfield(state,name) === nothing || throw(ArgumentError("case extensions are already installed"))
    elseif name === :boundary_provider && getfield(state,:case_extensions) !== nothing &&
            getfield(state,:structured_task_callbacks) isa FrozenCaseCallbacks
        throw(ArgumentError("case boundary selection is frozen"))
    end
    name in _STRUCTURED_RESOURCE_OWNERS && throw(ArgumentError(
        "cannot replace resource owner $name; update its declared leaf fields",
    ))
    resource = _structured_resource_owner_name(name)
    owner = name in _STRUCTURED_CONTROL_PROPERTIES ? getfield(state, :run_control) :
        resource === nothing ? state : getfield(state, resource)
    return setfield!(owner, name, convert(fieldtype(typeof(owner), name), value))
end

Base.propertynames(state::AbstractStructuredSolverState, private::Bool=false) =
    (fieldnames(typeof(state))..., _STRUCTURED_CONTROL_PROPERTIES...,
     _STRUCTURED_RESOURCE_PROPERTIES...)

# A shallow borrow view: bindings are read-only, returned arrays/dicts/Refs
# retain their original identities and may be mutable under writer contracts.
struct StructuredResourceView{R}
    resource::R
end

@inline Base.getproperty(view::StructuredResourceView, name::Symbol) =
    getfield(getfield(view, :resource), name)
Base.propertynames(view::StructuredResourceView, private::Bool=false) =
    fieldnames(typeof(getfield(view, :resource)))
Base.setproperty!(view::StructuredResourceView, name::Symbol, value) =
    throw(ArgumentError("resource borrow view is read-only; use the owning writer interface"))

function structured_resource_view(state::AbstractStructuredSolverState, role::Symbol)
    role in _STRUCTURED_RESOURCE_OWNERS || throw(ArgumentError(
        "unknown structured resource role $role",
    ))
    return StructuredResourceView(getfield(state, role))
end

abstract type AbstractStructuredBlock end

const _STRUCTURED_BLOCK_LEGACY_PROPERTY_NAMES = (
    :id, :Nx, :Ny, :Nz, :rx, :ry, :rz, :ox, :oy, :oz,
    :Q, :U, :ϕ, :Areai, :Areaj, :Areak, :nxi, :nyi, :nzi,
    :nxj, :nyj, :nzj, :nxk, :nyk, :nzk, :Vol, :x, :y, :z, :LTS_dt, :Un,
    :Bx_face, :By_face, :Bz_face,
    :Bx_face_n, :By_face_n, :Bz_face_n,
    :B0x_face, :B0y_face, :B0z_face,
    :B0_cell, :E_pert, :E_pert_n,
    :rho_e_aux, :rho_e_aux_n, :rho_e_aux_stage,
    :Ex_edge, :Ey_edge, :Ez_edge, :fofc_flag,
    :sbuf_hx, :sbuf_dx, :rbuf_hx, :rbuf_dx, :sbuf_hx2, :sbuf_dx2, :rbuf_hx2, :rbuf_dx2,
    :sbuf_hy, :sbuf_dy, :rbuf_hy, :rbuf_dy, :sbuf_hz, :sbuf_dz, :rbuf_hz, :rbuf_dz,
    :sbuf_hy2, :sbuf_dy2, :rbuf_hy2, :rbuf_dy2, :sbuf_hz2, :sbuf_dz2, :rbuf_hz2, :rbuf_dz2,
    :nb,
    :dU_rhs, :ΔU, :D_inv, :σ_i, :σ_j, :σ_k, :U_nm1, :V_krylov, :R_base, :gmres_workspace,
    :stencil_i, :Δstencil_i, :lin_phi_i,
    :stencil_j, :Δstencil_j, :lin_phi_j,
    :stencil_k, :Δstencil_k, :lin_phi_k,
    :stencil_R_i, :Δstencil_R_i, :stencil_R_j, :Δstencil_R_j, :stencil_R_k, :Δstencil_R_k,
    :intf_filter_i, :intf_filter_j, :intf_filter_k,
    :filter_σ,
    :Q_avg,
    :is_interblock,
    :fringe_lambda, :U_target_fringe, :sponge_sigma, :sponge_U_target,
)

@inline function _structured_block_addons_tuple(em, imp, fc, diag)
    pairs = Pair{Symbol,Any}[]
    em !== nothing && push!(pairs, :electromagnetics => em)
    imp !== nothing && push!(pairs, :implicit_solver => imp)
    fc !== nothing && push!(pairs, :flow_control => fc)
    diag !== nothing && push!(pairs, :diagnostics => diag)
    return NamedTuple{Tuple(first.(pairs))}(Tuple(last.(pairs)))
end

Base.propertynames(::AbstractStructuredBlock, private::Bool=false) =
    _STRUCTURED_BLOCK_LEGACY_PROPERTY_NAMES

@inline function Base.getproperty(b::AbstractStructuredBlock, s::Symbol)
    if s === :addons
        return _structured_block_addons_tuple(
            getfield(b, :electromagnetics),
            getfield(b, :implicit_solver),
            getfield(b, :flow_control),
            getfield(b, :diagnostics),
        )
    elseif s === :Bx_face || s === :By_face || s === :Bz_face ||
           s === :Bx_face_n || s === :By_face_n || s === :Bz_face_n ||
           s === :B0x_face || s === :B0y_face || s === :B0z_face ||
           s === :B0_cell || s === :E_pert || s === :E_pert_n ||
           s === :rho_e_aux || s === :rho_e_aux_n || s === :rho_e_aux_stage ||
           s === :Ex_edge || s === :Ey_edge || s === :Ez_edge || s === :fofc_flag
        ws = getfield(b, :electromagnetics)
        return ws === nothing ? nothing : getfield(ws, s)
    elseif s === :dU_rhs || s === :ΔU || s === :D_inv ||
           s === :σ_i || s === :σ_j || s === :σ_k ||
           s === :U_nm1 || s === :V_krylov || s === :R_base || s === :gmres_workspace
        ws = getfield(b, :implicit_solver)
        return ws === nothing ? nothing : getfield(ws, s)
    elseif s === :fringe_lambda || s === :U_target_fringe ||
           s === :sponge_sigma || s === :sponge_U_target
        ws = getfield(b, :flow_control)
        return ws === nothing ? nothing : getfield(ws, s)
    elseif s === :Q_avg
        ws = getfield(b, :diagnostics)
        return ws === nothing ? nothing : getfield(ws, :Q_avg)
    else
        return getfield(b, s)
    end
end

@inline function Base.setproperty!(b::AbstractStructuredBlock, s::Symbol, v)
    if s === :Bx_face || s === :By_face || s === :Bz_face ||
       s === :Bx_face_n || s === :By_face_n || s === :Bz_face_n ||
       s === :B0x_face || s === :B0y_face || s === :B0z_face ||
       s === :B0_cell || s === :E_pert || s === :E_pert_n ||
       s === :rho_e_aux || s === :rho_e_aux_n || s === :rho_e_aux_stage ||
       s === :Ex_edge || s === :Ey_edge || s === :Ez_edge || s === :fofc_flag
        ws = getfield(b, :electromagnetics)
        ws === nothing && throw(ArgumentError("cannot assign Block.$s when electromagnetics workspace is disabled"))
        return setfield!(ws, s, v)
    elseif s === :dU_rhs || s === :ΔU || s === :D_inv ||
           s === :σ_i || s === :σ_j || s === :σ_k ||
           s === :U_nm1 || s === :V_krylov || s === :R_base || s === :gmres_workspace
        ws = getfield(b, :implicit_solver)
        ws === nothing && throw(ArgumentError("cannot assign Block.$s when implicit_solver workspace is disabled"))
        return setfield!(ws, s, v)
    elseif s === :fringe_lambda || s === :U_target_fringe ||
           s === :sponge_sigma || s === :sponge_U_target
        ws = getfield(b, :flow_control)
        ws === nothing && throw(ArgumentError("cannot assign Block.$s when flow_control workspace is disabled"))
        return setfield!(ws, s, v)
    elseif s === :Q_avg
        ws = getfield(b, :diagnostics)
        ws === nothing && throw(ArgumentError("cannot assign Block.$s when diagnostics workspace is disabled"))
        return setfield!(ws, :Q_avg, v)
    else
        return setfield!(b, s, v)
    end
end
