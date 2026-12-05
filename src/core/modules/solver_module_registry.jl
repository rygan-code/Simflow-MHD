"""Canonical registry, dependency resolution, and TOML/Markdown export for SolverModule plugins."""

const _SOLVER_MODULE_CATALOG = (
    SolverModuleSpec(
        :hydro,
        :core_fluid,
        "Hydrodynamics & Compressible Base",
        "Conservative Euler transport, Riemann fluxes, reconstruction, and structured/unstructured base state.",
        (),
        (:relativistic_mhd,),
        (:structured, :unstructured),
        (:cpu, :cuda, :rocm),
        (),
        nothing,
        ("physics.equations", "physics.gamma", "physics.wall_temperature", "numerics.order", "numerics.riemann", "numerics.cfl"),
    ),
    SolverModuleSpec(
        :viscous_turbulence,
        :fluid_transport,
        "Navier-Stokes Viscous & SGS Turbulence",
        "Viscous shear/heat fluxes, Sutherland viscosity, and LES SGS models.",
        (:hydro,),
        (:relativistic_mhd,),
        (:structured, :unstructured),
        (:cpu, :cuda, :rocm),
        (:ENABLE_VISCOUS_MODULE,),
        nothing,
        ("physics.viscous", "physics.prandtl", "physics.sutherland_constant", "structured.parameters.viscous_order"),
    ),
    SolverModuleSpec(
        :electromagnetics,
        :mhd,
        "Ideal MHD, GLM & Constrained Transport",
        "Magnetohydrodynamic fluxes, GLM divergence cleaning, and staggered Constrained Transport face magnetic workspaces.",
        (:hydro,),
        (:relativistic_mhd,),
        (:structured, :unstructured),
        (:cpu, :cuda, :rocm),
        (:ENABLE_EM_MODULE,),
        :electromagnetics,
        ("physics.equations", "physics.ct", "structured.parameters.ct_emf_scheme", "structured.parameters.cr_glm"),
    ),
    SolverModuleSpec(
        :resistive_mhd,
        :mhd,
        "Resistive MHD & RKL2 Super-Time-Stepping",
        "Ohmic resistive EMF/diffusion fluxes, RKL2-Strang sub-stepping, and internal-energy resistive heating ledgers.",
        (:hydro, :electromagnetics),
        (:relativistic_mhd,),
        (:structured, :unstructured),
        (:cpu, :cuda, :rocm),
        (:ENABLE_RESISTIVE_MODULE,),
        nothing,
        ("physics.resistive", "physics.resistivity", "structured.parameters.ct_resistive_integrator"),
    ),
    SolverModuleSpec(
        :relativistic_mhd,
        :relativistic,
        "Special-Relativistic Ideal MHD (c = 1)",
        "Special-relativistic ideal MHD with exact light speed c = 1, MUSCL-MC/HLL/UCT, and strict three-buffer root-finding rollback.",
        (),
        (:hydro, :viscous_turbulence, :electromagnetics, :resistive_mhd, :implicit_solver, :flow_control_sources),
        (:structured,),
        (:cpu, :cuda, :rocm),
        (:ENABLE_RMHD_MODULE,),
        :relativistic,
        ("physics.equations", "structured.block_grid", "structured.parameters.rmhd_density", "structured.parameters.rmhd_pressure"),
        "config/modules/relativistic_mhd.toml",
    ),
    SolverModuleSpec(
        :implicit_solver,
        :time_integration,
        "Implicit LU-SGS & BDF2-GMRES",
        "Dual-time BDF2, LU-SGS preconditioning, and matrix-free restarted GMRES workspaces on structured blocks.",
        (:hydro,),
        (:relativistic_mhd,),
        (:structured,),
        (:cpu, :cuda, :rocm),
        (:ENABLE_IMPLICIT_MODULE,),
        :implicit_solver,
        ("structured.parameters.implicit", "structured.parameters.implicit_solver", "structured.parameters.dual_time", "structured.parameters.gmres_m"),
        "config/modules/implicit_solver.toml",
    ),
    SolverModuleSpec(
        :flow_control_sources,
        :sources_control,
        "Flow Control, Fringe/Sponge & Sources",
        "Inlet fringe buffers, outlet sponge damping layers, body-force controllers, and case extension source hooks.",
        (),
        (:relativistic_mhd,),
        (:structured, :unstructured),
        (:cpu, :cuda, :rocm),
        (:ENABLE_FLOW_CONTROL_MODULE,),
        :flow_control,
        ("structured.parameters.flow_forcing", "structured.parameters.fringe_enabled", "structured.parameters.diffrot_enabled", "structured.parameters.rotating_frame_enabled"),
        "config/modules/flow_control_sources.toml",
    ),
    SolverModuleSpec(
        :diagnostics_monitors,
        :diagnostics,
        "Time-Averaging, Audits & Monitors",
        "Running time-average buffers, NaN/positivity diagnostics, CT energy-budget audits, and observer event hooks.",
        (),
        (),
        (:structured, :unstructured),
        (:cpu, :cuda, :rocm),
        (:ENABLE_DIAGNOSTICS_MODULE,),
        :diagnostics,
        ("structured.parameters.average", "structured.parameters.debug_nan", "structured.parameters.entropy", "structured.extensions"),
    ),
)

const _SOLVER_MODULE_BY_ID = Dict{Symbol,SolverModuleSpec}(spec.id => spec for spec in _SOLVER_MODULE_CATALOG)
const _SOLVER_MODULE_ORDER = Tuple(spec.id for spec in _SOLVER_MODULE_CATALOG)

"""Return the canonical tuple of registered `SolverModuleSpec` descriptors."""
solver_module_catalog() = _SOLVER_MODULE_CATALOG

"""Look up a registered `SolverModuleSpec` by symbol or string identifier."""
function solver_module_spec(id::Union{Symbol,AbstractString})
    key = Symbol(lowercase(String(id)))
    spec = get(_SOLVER_MODULE_BY_ID, key, nothing)
    spec === nothing && throw(ArgumentError(
        "unknown solver module :$key; available modules: $(join(_SOLVER_MODULE_ORDER, ", "))"))
    return spec
end

function _ordered_module_list(selected::AbstractSet{Symbol})
    return Symbol[id for id in _SOLVER_MODULE_ORDER if id in selected]
end

"""Return the topologically ordered transitive closure of `modules`."""
function expand_module_dependencies(modules)
    closure = Set{Symbol}()
    queue = Symbol[]
    for item in modules
        spec = solver_module_spec(item)
        if !(spec.id in closure)
            push!(closure, spec.id)
            push!(queue, spec.id)
        end
    end
    while !isempty(queue)
        current = popfirst!(queue)
        spec = _SOLVER_MODULE_BY_ID[current]
        for dep in spec.depends_on
            if !(dep in closure)
                push!(closure, dep)
                push!(queue, dep)
            end
        end
    end
    return _ordered_module_list(closure)
end

function _flow_control_requested(structured::StructuredCaseConfig, initializer::AbstractString, mesh_type::Symbol)
    p = structured.parameters
    for flag in (:flow_forcing, :trip_forcing, :fringe_enabled, :outlet_sponge, :cebl_forcing, :diffrot_enabled, :rotating_frame_enabled)
        get(p, flag, false) === true && return true
    end
    outlet_bc_val = get(p, :outlet_bc, nothing)
    if outlet_bc_val isa Union{Symbol,AbstractString} &&
       Symbol(lowercase(String(outlet_bc_val))) === :nscbc &&
       get(p, :outlet_sponge, true) !== false
        return true
    end
    hit_amp = get(p, :hit_forcing_A, 0.0)
    hit_amp isa Real && hit_amp != 0 && return true
    mesh_type === :structured && initializer in ("HIT", "MHDHIT") && return true
    return false
end

const _DIAGNOSTICS_SUBSECTIONS = (
    "time_average" => (:average, :avg_density_weighted, :avg_step, :avg_total, :average_directory),
    "flow_monitors" => (
        :entropy, :entropy_reference_density, :diagnostic_interval, :diagnostic_file,
        :spectrum_interval, :snapshot_checkpoints, :snapshot_times,
    ),
    "runtime_checks" => (
        :debug_nan, :debug_sync, :global_mass_audit, :evolution_witness,
    ),
    "ct_audits" => (
        :ct_lowbeta_diagnostics, :ct_positivity_diagnostics,
        :ct_energy_budget, :ct_energy_audit, :ct_local_energy_audit, :ct_local_energy_audit_rusanov,
        :ct_point6_pressure_audit, :ct_carrier_positivity_probe,
        :ct_carrier_min_probe, :ct_carrier_face_diag,
    ),
    "ct_capture" => (
        :ct_em_flux_capture, :ct_em_final_write_report,
        :ct_producer_flux_capture, :ct_em_production_capture,
        :ct_interface_trace, :metric_ct_interface_stats_file,
    ),
)

const _DIAGNOSTICS_PARAM_TO_SUBSECTION = Dict{Symbol,String}(
    key => section for (section, keys) in _DIAGNOSTICS_SUBSECTIONS for key in keys
)

const _DIAGNOSTICS_PASSIVE_PARAMS = Set((
    :avg_density_weighted, :avg_step, :avg_total, :average_directory,
    :entropy_reference_density, :diagnostic_interval,
))

@inline function _is_active_diagnostic_value(sym::Symbol, v)
    sym in _DIAGNOSTICS_PASSIVE_PARAMS && return false
    (v === nothing || v === false) && return false
    v isa AbstractString && return !isempty(strip(v))
    v isa AbstractArray && return !isempty(v)
    v isa Tuple && return !isempty(v)
    v isa Number && return v > 0
    return v === true
end

const _CT_DIAGNOSTIC_KEYS = let d = Dict(_DIAGNOSTICS_SUBSECTIONS)
    union(Set(d["ct_audits"]), Set(d["ct_capture"]))
end

const _DIAGNOSTICS_TRIGGER_KEYS = setdiff(
    Set(keys(_DIAGNOSTICS_PARAM_TO_SUBSECTION)), _DIAGNOSTICS_PASSIVE_PARAMS,
)

const _EM_ACTIVE_BOOL_PARAMS = (
    :ct_split_energy_closure,
    :ct_lowbeta_conditioning,
    :ct_dual_internal_energy,
    :ct_dual_energy_bootstrap_restart,
    :ct_dual_energy_interface_state,
    :ct_first_order_flux_correction,
    :external_magnetic_field,
    :external_magnetic_background_splitting,
    :isothermal_mhd,
)

function _em_parameters_requested(structured::StructuredCaseConfig)
    p = structured.parameters
    for flag in _EM_ACTIVE_BOOL_PARAMS
        get(p, flag, false) === true && return true
    end
    for mag in (:B0, :B_rms_init, :B_rms_physical)
        val = get(p, mag, 0.0)
        val isa Real && val != 0 && return true
    end
    for (k, v) in p
        s = String(k)
        if startswith(s, "magnetic_nozzle_")
            if v === true || (v isa Real && v != 0) || (v isa AbstractString && !isempty(strip(v)))
                return true
            end
        end
    end
    get(p, :ct_emf_scheme, 2) != 2 && return true
    get(p, :ct_characteristic_reconstruction, 2) != 2 && return true
    get(p, :ct_cell_b_recovery, 2) != 2 && return true
    get(p, :ct_primitive_recovery, 2) != 2 && return true
    carrier = get(p, :ct_dual_energy_carrier, "internal_energy")
    lowercase(strip(string(carrier))) != "internal_energy" && return true
    return false
end

function _ct_diagnostics_requested(structured::StructuredCaseConfig)
    p = structured.parameters
    return any(k -> haskey(p, k) && _is_active_diagnostic_value(k, p[k]), _CT_DIAGNOSTIC_KEYS)
end

const _DIAGNOSTICS_ENV_PATH_KEYS = (
    "OPENCFD_CT_GLOBAL_MASS_AUDIT_FILE",
    "OPENCFD_CT_EVOLUTION_WITNESS_FILE",
    "OPENCFD_CT_SPLIT_ENERGY_AUDIT_FILE",
    "OPENCFD_CT_CARRIER_MIN_PROBE_FILE",
    "OPENCFD_CT_EM_CAPTURE_FILE",
    "OPENCFD_CT_ENERGY_AUDIT_FILE",
    "OPENCFD_CT_ENERGY_BUDGET_FILE",
    "OPENCFD_CT_INTERFACE_TRACE_FILE",
    "OPENCFD_CT_LOCAL_ENERGY_AUDIT_FILE",
    "OPENCFD_CT_LOCAL_ENERGY_AUDIT_STALE_DUMP_FILE",
    "OPENCFD_CT_POINT6_PRESSURE_AUDIT_FILE",
    "OPENCFD_CT_RESISTIVE_ENERGY_AUDIT_FILE",
)

const _DIAGNOSTICS_ENV_BOOL_KEYS = (
    "CT_DEBUG_METRIC_CLOSURE",
    "OPENCFD_ENTROPY_DIAGNOSTIC",
    "OPENCFD_CT_POSITIVITY_DIAGNOSTICS",
    "OPENCFD_CT_CARRIER_FACE_DIAG",
    "OPENCFD_CT_CARRIER_MIN_PROBE",
    "OPENCFD_CT_CARRIER_POSITIVITY_PROBE",
    "OPENCFD_CT_EM_FINAL_WRITE_REPORT",
    "OPENCFD_CT_EM_FLUX_CAPTURE",
    "OPENCFD_CT_EM_PRODUCTION_CAPTURE",
    "OPENCFD_CT_ENERGY_AUDIT",
    "OPENCFD_CT_ENERGY_BUDGET",
    "OPENCFD_CT_FALLBACK_COUNTS",
    "OPENCFD_CT_FIRST_VIOLATION",
    "OPENCFD_CT_FOFC_ANCHOR_DIAGNOSTIC",
    "OPENCFD_CT_INTERFACE_TRACE",
    "OPENCFD_CT_LOCAL_ENERGY_AUDIT",
    "OPENCFD_CT_LOCAL_ENERGY_AUDIT_RUSANOV",
    "OPENCFD_CT_LOCAL_ENERGY_AUDIT_STALE_DUMP",
    "OPENCFD_CT_LOWBETA_DIAGNOSTICS",
    "OPENCFD_CT_POINT6_PRESSURE_AUDIT",
    "OPENCFD_CT_RESISTIVE_ENERGY_AUDIT",
    "OPENCFD_STRUCTURED_GHOST_STAGE_NAN_DIAG",
)

const _DIAGNOSTICS_ENV_TO_PARAM = Dict{String,Symbol}(
    "OPENCFD_ENTROPY_DIAGNOSTIC" => :entropy,
    "OPENCFD_CT_POSITIVITY_DIAGNOSTICS" => :ct_positivity_diagnostics,
    "OPENCFD_CT_CARRIER_FACE_DIAG" => :ct_carrier_face_diag,
    "OPENCFD_CT_CARRIER_MIN_PROBE" => :ct_carrier_min_probe,
    "OPENCFD_CT_CARRIER_POSITIVITY_PROBE" => :ct_carrier_positivity_probe,
    "OPENCFD_CT_EM_FINAL_WRITE_REPORT" => :ct_em_final_write_report,
    "OPENCFD_CT_EM_FLUX_CAPTURE" => :ct_em_flux_capture,
    "OPENCFD_CT_EM_PRODUCTION_CAPTURE" => :ct_em_production_capture,
    "OPENCFD_CT_ENERGY_AUDIT" => :ct_energy_audit,
    "OPENCFD_CT_ENERGY_BUDGET" => :ct_energy_budget,
    "OPENCFD_CT_INTERFACE_TRACE" => :ct_interface_trace,
    "OPENCFD_CT_LOCAL_ENERGY_AUDIT" => :ct_local_energy_audit,
    "OPENCFD_CT_LOCAL_ENERGY_AUDIT_RUSANOV" => :ct_local_energy_audit_rusanov,
    "OPENCFD_CT_LOWBETA_DIAGNOSTICS" => :ct_lowbeta_diagnostics,
    "OPENCFD_CT_POINT6_PRESSURE_AUDIT" => :ct_point6_pressure_audit,
)

function _diagnostics_env_requested(environment::AbstractDict;
        parameters::AbstractDict=Dict{Symbol,Any}())
    isempty(environment) && return false
    for key in _DIAGNOSTICS_ENV_PATH_KEYS
        val = get(environment, key, nothing)
        val isa AbstractString && !isempty(strip(val)) && return true
    end
    for key in _DIAGNOSTICS_ENV_BOOL_KEYS
        if haskey(_DIAGNOSTICS_ENV_TO_PARAM, key) &&
           get(parameters, _DIAGNOSTICS_ENV_TO_PARAM[key], nothing) === false
            continue
        end
        val = get(environment, key, nothing)
        val isa AbstractString && lowercase(strip(val)) in ("1", "true", "yes", "on") && return true
    end
    return false
end

const _EM_ENV_BOOL_KEYS = (
    "OPENCFD_CT_SPLIT_ENERGY_CLOSURE",
    "OPENCFD_CT_LOWBETA_CONDITIONING",
    "OPENCFD_CT_DUAL_INTERNAL_ENERGY",
    "OPENCFD_CT_DUAL_ENERGY_BOOTSTRAP_RESTART",
    "OPENCFD_CT_DUAL_ENERGY_INTERFACE_STATE",
    "CT_DEBUG_METRIC_CLOSURE",
    Tuple(key for key in _DIAGNOSTICS_ENV_BOOL_KEYS if startswith(key, "OPENCFD_CT_"))...,
)

const _EM_ENV_PATH_KEYS = Tuple(
    key for key in _DIAGNOSTICS_ENV_PATH_KEYS if !(
        key in ("OPENCFD_CT_GLOBAL_MASS_AUDIT_FILE", "OPENCFD_CT_EVOLUTION_WITNESS_FILE")
    )
)

const _EM_ENV_TO_PARAM = merge(
    Dict{String,Symbol}(
        "OPENCFD_CT_SPLIT_ENERGY_CLOSURE" => :ct_split_energy_closure,
        "OPENCFD_CT_LOWBETA_CONDITIONING" => :ct_lowbeta_conditioning,
        "OPENCFD_CT_DUAL_INTERNAL_ENERGY" => :ct_dual_internal_energy,
        "OPENCFD_CT_DUAL_ENERGY_BOOTSTRAP_RESTART" => :ct_dual_energy_bootstrap_restart,
        "OPENCFD_CT_DUAL_ENERGY_INTERFACE_STATE" => :ct_dual_energy_interface_state,
    ),
    Dict{String,Symbol}(
        key => sym for (key, sym) in _DIAGNOSTICS_ENV_TO_PARAM if startswith(key, "OPENCFD_CT_")
    ),
)

function _em_env_requested(environment::AbstractDict;
        parameters::AbstractDict=Dict{Symbol,Any}())
    isempty(environment) && return false
    for key in _EM_ENV_PATH_KEYS
        val = get(environment, key, nothing)
        val isa AbstractString && !isempty(strip(val)) && return true
    end
    for key in _EM_ENV_BOOL_KEYS
        param = get(_EM_ENV_TO_PARAM, key, nothing)
        if param !== nothing && get(parameters, param, nothing) === false
            continue
        end
        val = get(environment, key, nothing)
        val isa AbstractString && lowercase(strip(val)) in ("1", "true", "yes", "on") && return true
    end
    if !haskey(parameters, :ct_dual_energy_carrier)
        val = get(environment, "OPENCFD_CT_DUAL_ENERGY_CARRIER", nothing)
        val isa AbstractString && !(lowercase(strip(val)) in ("", "internal_energy", "false", "off", "0")) && return true
    end
    val = get(environment, "OPENCFD_CT_CARRIER_ENTROPY_SOURCE", nothing)
    val isa AbstractString && !(lowercase(strip(val)) in ("", "off")) && return true
    val = get(environment, "OPENCFD_CT_CARRIER_RATIO_FLOOR", nothing)
    if val isa AbstractString
        v = lowercase(strip(val))
        !(v in ("", "off", "false")) && tryparse(Float64, v) != 0.0 && return true
    end
    if !haskey(parameters, :ct_split_primitive_magnetic_reconstruction)
        val = get(environment, "OPENCFD_CT_SPLIT_PRIMITIVE_MAGNETIC_RECONSTRUCTION", nothing)
        val isa AbstractString && !(lowercase(strip(val)) in ("", "plm")) && return true
    end
    if !haskey(parameters, :ct_axis_inlet_dielectric_zero_tangential_emf)
        val = get(environment, "OPENCFD_CT_AXIS_INLET_DIELECTRIC_ZERO_TANGENTIAL_EMF", nothing)
        val isa AbstractString && !isempty(strip(val)) && !(lowercase(strip(val)) in ("1", "true", "yes", "on")) && return true
    end
    if !haskey(parameters, :ct_dual_e_condition_enter)
        val = get(environment, "OPENCFD_CT_DUAL_E_CONDITION_ENTER", nothing)
        val isa AbstractString && !isempty(strip(val)) && tryparse(Float64, strip(val)) != 0.05 && return true
    end
    return false
end

function _diagnostics_requested(structured::StructuredCaseConfig)
    p = structured.parameters
    any(k -> haskey(p, k) && _is_active_diagnostic_value(k, p[k]), _DIAGNOSTICS_TRIGGER_KEYS) && return true
    !isempty(structured.extensions) && return true
    return false
end

"""Infer the minimal required set of `SolverModule` IDs from flat `CaseConfig` fields."""
function infer_case_modules(backend::BackendCaseConfig, physics::PhysicsCaseConfig,
        numerics::NumericsCaseConfig, structured::StructuredCaseConfig;
        initializer::AbstractString="",
        environment::AbstractDict=Dict{String,String}())
    selected = Set{Symbol}()
    if physics.equations === :RMHD
        push!(selected, :relativistic_mhd)
        (_diagnostics_requested(structured) ||
         _diagnostics_env_requested(environment; parameters=structured.parameters)) &&
            push!(selected, :diagnostics_monitors)
    else
        push!(selected, :hydro)
        physics.viscous && push!(selected, :viscous_turbulence)
        (physics.equations === :MHD || physics.ct ||
         _em_parameters_requested(structured) || _ct_diagnostics_requested(structured) ||
         _em_env_requested(environment; parameters=structured.parameters)) &&
            push!(selected, :electromagnetics)
        if physics.resistive
            push!(selected, :electromagnetics)
            push!(selected, :resistive_mhd)
        end
        get(structured.parameters, :implicit, false) === true && push!(selected, :implicit_solver)
        _flow_control_requested(structured, initializer, backend.mesh_type) &&
            push!(selected, :flow_control_sources)
        (_diagnostics_requested(structured) ||
         _diagnostics_env_requested(environment; parameters=structured.parameters)) &&
            push!(selected, :diagnostics_monitors)
        for (sym, val) in structured.parameters
            owner = _parameter_home_module(sym)
            (owner === nothing || owner === :diagnostics_monitors || owner === :relativistic_mhd) && continue
            _is_inert_disabled_module_parameter(owner, sym, val) || push!(selected, owner)
        end
    end
    return expand_module_dependencies(selected)
end

"""Parse a TOML `[modules]` table into validated, ordered module symbols."""
function parse_modules_table(table::AbstractDict)
    allowed_keys = Set(["enabled", (String(id) for id in _SOLVER_MODULE_ORDER)...])
    unknown = setdiff(Set(String.(keys(table))), allowed_keys)
    isempty(unknown) || throw(ArgumentError(
        "unknown modules keys: $(join(sort!(collect(unknown)), ", "))"))

    explicit_disabled = Set{Symbol}()
    requested = Set{Symbol}()
    used_enabled = haskey(table, "enabled")

    if used_enabled
        enabled_val = table["enabled"]
        enabled_val isa AbstractVector || throw(ArgumentError("modules.enabled must be an array of module names"))
        for entry in enabled_val
            entry isa AbstractString || throw(ArgumentError("modules.enabled entries must be strings"))
            push!(requested, solver_module_spec(entry).id)
        end
    end

    for id in _SOLVER_MODULE_ORDER
        key = String(id)
        haskey(table, key) || continue
        val = table[key]
        val isa Bool || throw(ArgumentError("modules.$key must be a Boolean"))
        if val
            push!(requested, id)
        else
            push!(explicit_disabled, id)
            delete!(requested, id)
        end
    end

    # When only boolean toggles are provided (without `enabled`), expand dependencies
    # while rejecting contradictory explicit disables (e.g., resistive_mhd=true, electromagnetics=false).
    if used_enabled
        ordered = _ordered_module_list(requested)
    else
        expanded = expand_module_dependencies(requested)
        for id in expanded
            id in explicit_disabled && throw(ArgumentError(
                "module :$id is required as a dependency but was explicitly set to false"))
        end
        ordered = expanded
    end
    isempty(ordered) && throw(ArgumentError("modules configuration must enable at least one base physics module"))
    return ordered
end

"""Validate dependency closure, mutual exclusions, mesh topology, and backend support for `modules`."""
function validate_module_graph(modules::AbstractVector{Symbol};
        mesh_type::Union{Nothing,Symbol}=nothing,
        device::Union{Nothing,Symbol}=nothing)
    isempty(modules) && throw(ArgumentError("at least one solver module must be enabled"))
    present = Set{Symbol}()
    for raw_id in modules
        spec = solver_module_spec(raw_id)
        push!(present, spec.id)
    end
    for id in present
        spec = _SOLVER_MODULE_BY_ID[id]
        for dep in spec.depends_on
            dep in present || throw(ArgumentError(
                "module :$id requires dependency module :$dep"))
        end
        for conflict in spec.conflicts_with
            conflict in present && throw(ArgumentError(
                "module :$id conflicts with enabled module :$conflict"))
        end
        if mesh_type !== nothing && !(mesh_type in spec.supported_topologies)
            throw(ArgumentError(
                "module :$id is not supported on mesh_type=$mesh_type " *
                "(supported: $(join(spec.supported_topologies, ", ")))"))
        end
        if device !== nothing && device !== :auto && !(device in spec.supported_backends)
            throw(ArgumentError(
                "module :$id is not supported on device=$device"))
        end
    end
    return _ordered_module_list(present)
end

"""Resolve effective module list from either raw `[modules]` TOML or inferred case physics/numerics."""
function resolve_case_modules(backend::BackendCaseConfig, physics::PhysicsCaseConfig,
        numerics::NumericsCaseConfig, structured::StructuredCaseConfig;
        initializer::AbstractString="",
        environment::AbstractDict=Dict{String,String}(),
        modules_table::Union{Nothing,AbstractDict}=nothing)
    inferred = infer_case_modules(backend, physics, numerics, structured; initializer, environment)
    if modules_table === nothing || isempty(modules_table)
        validated = validate_module_graph(inferred; mesh_type=backend.mesh_type, device=backend.device)
        return validated, false
    end
    parsed = parse_modules_table(modules_table)
    validated = validate_module_graph(parsed; mesh_type=backend.mesh_type, device=backend.device)
    return validated, true
end

function validate_case_modules(config)
    validated = validate_module_graph(config.modules;
        mesh_type=config.backend.mesh_type, device=config.backend.device)
    present = Set(validated)
    if config.physics.equations === :RMHD
        :relativistic_mhd in present || throw(ArgumentError(
            "physics.equations=RMHD requires module :relativistic_mhd"))
    else
        :hydro in present || throw(ArgumentError(
            "classical equations=$(config.physics.equations) require module :hydro"))
        config.physics.viscous && !(:viscous_turbulence in present) && throw(ArgumentError(
            "physics.viscous=true requires module :viscous_turbulence"))
        (config.physics.equations === :MHD || config.physics.ct) && !(:electromagnetics in present) &&
            throw(ArgumentError("MHD/CT configuration requires module :electromagnetics"))
        config.physics.resistive && !(:resistive_mhd in present) && throw(ArgumentError(
            "physics.resistive=true requires module :resistive_mhd"))
        get(config.structured.parameters, :implicit, false) === true && !(:implicit_solver in present) &&
            throw(ArgumentError("structured.parameters.implicit=true requires module :implicit_solver"))
        _flow_control_requested(config.structured, config.initializer, config.backend.mesh_type) &&
            !(:flow_control_sources in present) && throw(ArgumentError(
                "active fringe/sponge/forcing options require module :flow_control_sources"))
    end
    if !isempty(config.structured.extensions) && !(:diagnostics_monitors in present)
        throw(ArgumentError("non-empty structured.extensions requires module :diagnostics_monitors"))
    end
    if _diagnostics_requested(config.structured) && !(:diagnostics_monitors in present)
        throw(ArgumentError("active diagnostics/monitoring options (e.g. average, debug_nan, audits) require module :diagnostics_monitors"))
    end
    if _diagnostics_env_requested(config.environment; parameters=config.structured.parameters) &&
       !(:diagnostics_monitors in present)
        throw(ArgumentError("active diagnostic environment overrides require module :diagnostics_monitors"))
    end
    if _ct_diagnostics_requested(config.structured) && !(:electromagnetics in present)
        throw(ArgumentError("active CT diagnostic options require module :electromagnetics"))
    end
    if _em_parameters_requested(config.structured) && !(:electromagnetics in present)
        throw(ArgumentError("active EM/CT numerical parameters require module :electromagnetics"))
    end
    em_param_active = _em_parameters_requested(config.structured) || any(
        kv -> _parameter_home_module(kv[1]) === :electromagnetics &&
              !_is_inert_disabled_module_parameter(:electromagnetics, kv[1], kv[2]),
        config.structured.parameters,
    )
    if (_ct_diagnostics_requested(config.structured) || em_param_active) &&
       !(config.physics.equations in (:MHD, :RMHD))
        throw(ArgumentError("active EM/CT parameters or diagnostics require equations=MHD or RMHD"))
    end
    if _em_env_requested(config.environment; parameters=config.structured.parameters)
        :electromagnetics in present || throw(ArgumentError(
            "active EM/CT environment overrides require module :electromagnetics"))
        config.physics.equations in (:MHD, :RMHD) || throw(ArgumentError(
            "active EM/CT parameters, diagnostics, or environment overrides require equations=MHD or RMHD"))
    end
    for (sym, val) in config.structured.parameters
        owner = _parameter_home_module(sym)
        owner === nothing && continue
        owner === :diagnostics_monitors && continue
        if !(owner in present) && !_is_inert_disabled_module_parameter(owner, sym, val)
            throw(ArgumentError("structured.parameters.$sym belongs to disabled module :$owner"))
        end
    end
    return validated
end

"""Return structured metadata document for all registered `SolverModule` plugins."""
function solver_modules_document()
    return Dict{String,Any}(
        "schema_version" => 1,
        "modules" => [
            Dict{String,Any}(
                "id" => String(spec.id),
                "category" => String(spec.category),
                "display_name" => spec.display_name,
                "summary" => spec.summary,
                "depends_on" => [String(d) for d in spec.depends_on],
                "conflicts_with" => [String(c) for c in spec.conflicts_with],
                "supported_topologies" => [String(t) for t in spec.supported_topologies],
                "supported_backends" => [String(b) for b in spec.supported_backends],
                "compile_flags" => [String(f) for f in spec.compile_flags],
                "workspace_key" => spec.workspace_key === nothing ? "" : String(spec.workspace_key),
                "config_sections" => collect(spec.config_sections),
                "control_file" => spec.control_file,
            ) for spec in _SOLVER_MODULE_CATALOG
        ],
    )
end

function _write_modules_json(io::IO, value, indent::Int=0)
    if value === nothing
        print(io, "null")
    elseif value isa Bool
        print(io, value ? "true" : "false")
    elseif value isa Integer
        print(io, Int64(value))
    elseif value isa AbstractFloat
        isfinite(value) ? print(io, Float64(value)) : print(io, "null")
    elseif value isa AbstractString || value isa Symbol
        escaped = replace(String(value), "\\" => "\\\\", "\"" => "\\\"",
            "\n" => "\\n", "\r" => "\\r", "\t" => "\\t")
        print(io, '"', escaped, '"')
    elseif value isa AbstractVector || value isa Tuple
        print(io, '[')
        items = collect(value)
        for (i, item) in enumerate(items)
            i > 1 && print(io, ", ")
            _write_modules_json(io, item, indent)
        end
        print(io, ']')
    elseif value isa AbstractDict
        if isempty(value)
            print(io, "{}")
        else
            println(io, '{')
            ks = sort!(collect(keys(value)); by=string)
            pad = "  "^(indent + 1)
            for (i, key) in enumerate(ks)
                print(io, pad)
                _write_modules_json(io, string(key), indent + 1)
                print(io, ": ")
                _write_modules_json(io, value[key], indent + 1)
                println(io, i < length(ks) ? "," : "")
            end
            print(io, "  "^indent, '}')
        end
    else
        _write_modules_json(io, string(value), indent)
    end
end

"""Render `solver_modules_document()` in `:markdown`, `:toml`, or `:json` format."""
function render_solver_modules(io::IO, doc::AbstractDict=solver_modules_document(); format::Symbol=:markdown)
    if format === :toml
        TOML.print(io, doc; sorted=true)
        return nothing
    elseif format === :json
        _write_modules_json(io, doc)
        println(io)
        return nothing
    elseif format !== :markdown && format !== :text
        throw(ArgumentError("unsupported solver module format :$format"))
    end
    println(io, "# Simflow SolverModule Catalog\n")
    println(io, "Fluent-style on-demand module architecture for structured, unstructured, and RMHD solvers.\n")
    println(io, "| Module | Category | Depends On | Conflicts | Topologies | Backends | Workspace Key |")
    println(io, "| --- | --- | --- | --- | --- | --- | --- |")
    for m in doc["modules"]
        deps = isempty(m["depends_on"]) ? "-" : join(m["depends_on"], ", ")
        confs = isempty(m["conflicts_with"]) ? "-" : join(m["conflicts_with"], ", ")
        topo = join(m["supported_topologies"], ", ")
        bks = join(m["supported_backends"], ", ")
        ws = isempty(m["workspace_key"]) ? "-" : m["workspace_key"]
        println(io, "| `$(m["id"])` | $(m["category"]) | $deps | $confs | $topo | $bks | $ws |")
    end
    println(io, "\n## Details\n")
    for m in doc["modules"]
        println(io, "### `$(m["id"])` — $(m["display_name"])")
        println(io, "- $(m["summary"])")
        println(io, "- Control file: `$(m["control_file"])`")
        println(io, "- Config keys: `$(join(m["config_sections"], "`, `"))`\n")
    end
    return nothing
end

function _run_solver_modules_cli(arguments)
    format = :markdown
    seen = Set{String}()
    index = 2
    while index <= length(arguments)
        option = arguments[index]
        option == "--format" || throw(ArgumentError("unknown module query argument: $option"))
        option in seen && throw(ArgumentError("duplicate module query argument: $option"))
        push!(seen, option)
        index += 1
        index <= length(arguments) || throw(ArgumentError("--format requires a value"))
        format = Symbol(lowercase(arguments[index]))
        format in (:markdown, :text, :toml, :json) || throw(ArgumentError("unknown solver module format :$format"))
        index += 1
    end
    document = solver_modules_document()
    render_solver_modules(stdout, document; format)
    return document
end
