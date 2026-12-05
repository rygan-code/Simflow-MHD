# Two-level module control files and multi-file case directory serialization.
#
# Level 1 (master case file): `<case_dir>/case.toml` selects active modules via `[modules]`
# alongside global run, mesh, parallel, time, and output metadata.
# Level 2 (per-module files): `<case_dir>/<module_id>.toml` controls module-specific physics,
# numerics, and sub-features (e.g. `[time_average]`, `[flow_monitors]`, `[runtime_checks]`,
# `[ct_audits]`, `[ct_capture]` inside `diagnostics_monitors.toml`).
#
# Disabled `<module_id>.toml` files parked on disk are ignored and left untouched on save.

const _MODULE_CONTROL_REPO_ROOT = normpath(joinpath(@__DIR__, "..", "..", ".."))

const _VISCOUS_PHYSICS_KEYS = Set(("viscous", "prandtl", "sutherland_constant", "sutherland_temperature"))
const _RESISTIVE_PHYSICS_KEYS = Set(("resistive", "resistivity"))
const _EM_PHYSICS_KEYS = Set(("ct",))

const _VISCOUS_PARAM_KEYS = Set((
    :viscous_order, :C_s, :T_s, :wall_perturbation, :wall_perturbation_type,
    :dsrfg_C_sra, :dsrfg_Lt, :dsrfg_N_modes, :dsrfg_TI, :dsrfg_seed,
))
const _RESISTIVE_PARAM_KEYS = Set((
    :ct_resistive_integrator, :ct_resistive_internal_energy_ledger,
    :ct_resistive_hodge_compatible,
    :ct_rkl2_max_stages, :ct_rkl2_safety,
))
const _IMPLICIT_PARAM_KEYS = Set((
    :implicit, :implicit_solver, :implicit_start_step, :implicit_CFL, :implicit_CFL_max,
    :implicit_CFL_ramp_steps, :implicit_lusgs_sweeps,
    :implicit_w_LU, :dual_time, :dual_time_sub_iters, :dual_time_tol,
    :dual_time_dt_growth_limit, :dual_time_start_step, :gmres_m, :gmres_max_restarts, :gmres_tol,
))
const _FLOW_CONTROL_PARAM_KEYS = Set((
    :flow_forcing, :forcing_mode, :trip_forcing, :hit_forcing_A, :precursor_mean_path,
    :cebl_forcing, :cebl_Lx, :cebl_Nx, :Iperiodic_main, :Iperiodic_cebl,
    :fringe_enabled, :fringe_lambda_max, :fringe_rise_fraction,
    :diffrot_enabled, :rotating_frame_enabled, :Omega_x, :Omega_x_min, :Omega_x_max,
    :x_rot_start, :x_rot_end, :L_phys, :L_total,
    :outlet_bc, :outlet_sponge, :p_back, :sponge_anchor_period, :sponge_target_period,
    :sponge_rise_fraction, :sponge_sigma_max, :sponge_target_alpha,
    :sponge_x_phys_start, :sponge_x_total, :wave_amp, :wave_inflow_override, :wave_m, :wave_omega,
))
const _HYDRO_PARAM_KEYS = Set((
    :reconstruction, :weno_z, :gg_blend, :Linear_ϕ, :hybrid_ϕ1, :hybrid_ϕ2, :hybrid_ϕ3,
    :filtering, :filtering_interval, :filtering_nonlinear, :filtering_rth, :filtering_s0,
    :interface_filter_enabled, :intf_filter_interval, :initial_state_mode,
    :structured_face_quadrature, :structured_metric_mode, :metric_ct_uniform_state,
    :slip_wall_override,
))
const _EM_PARAM_KEYS = Set((
    :cr_glm, :external_magnetic_field, :external_magnetic_background_splitting,
    :B0, :B_rms_init, :B_rms_physical,
    :axis_inlet_dielectric_zero_gradient_velocity, :isothermal_mhd, :isothermal_temperature,
))

function _parameter_home_module(key::Symbol)
    haskey(_DIAGNOSTICS_PARAM_TO_SUBSECTION, key) && return :diagnostics_monitors
    key in _VISCOUS_PARAM_KEYS && return :viscous_turbulence
    key in _RESISTIVE_PARAM_KEYS && return :resistive_mhd
    key in _IMPLICIT_PARAM_KEYS && return :implicit_solver
    key in _FLOW_CONTROL_PARAM_KEYS && return :flow_control_sources
    key in _HYDRO_PARAM_KEYS && return :hydro
    s = String(key)
    startswith(s, "rmhd_") && return :relativistic_mhd
    if key in _EM_PARAM_KEYS || startswith(s, "ct_") || startswith(s, "magnetic_nozzle_")
        return :electromagnetics
    end
    return nothing
end

function _physics_home_module(key::AbstractString, active::AbstractSet{Symbol}, physics_table::AbstractDict)
    key in _VISCOUS_PHYSICS_KEYS && return :viscous_turbulence
    key in _RESISTIVE_PHYSICS_KEYS && return :resistive_mhd
    eq = uppercase(string(get(physics_table, "equations", "compressible")))
    is_rmhd = (:relativistic_mhd in active) || eq == "RMHD"
    if key == "equations"
        eq == "RMHD" && return :relativistic_mhd
        eq == "MHD" && return :electromagnetics
        is_rmhd && return :relativistic_mhd
        return :hydro
    end
    is_rmhd && return :relativistic_mhd
    key in _EM_PHYSICS_KEYS && return :electromagnetics
    return :hydro
end

function _is_inert_disabled_physics_key(owner::Symbol, key::AbstractString, v)
    if owner === :viscous_turbulence
        key == "viscous" && return v === false
        key == "prandtl" && return true
        key in ("sutherland_constant", "sutherland_temperature") && return v === nothing
    elseif owner === :resistive_mhd
        key == "resistive" && return v === false
        key == "resistivity" && return v isa Real && !(v isa Bool) && v == 0
    elseif owner === :electromagnetics
        key == "ct" && return v === false
    end
    return false
end

"""Return the parsed TOML control template document for module `id`."""
function default_module_control_document(id::Union{Symbol,AbstractString})
    spec = solver_module_spec(id)
    path = joinpath(_MODULE_CONTROL_REPO_ROOT, spec.control_file)
    isfile(path) || throw(ArgumentError("missing canonical control template $(spec.control_file)"))
    return TOML.parsefile(path)
end

function _seeded_module_control_document(id::Symbol; unstructured::Bool=false)
    doc = default_module_control_document(id)
    if id === :diagnostics_monitors
        # Preserve empty section headers so ENV overrides remain effective unless toggled.
        return Dict{String,Any}(section => Dict{String,Any}() for (section, _) in _DIAGNOSTICS_SUBSECTIONS)
    end
    if unstructured
        delete!(doc, "structured")
        if id === :hydro
            # Unstructured Euler/MHD expects classic order=2/rusanov defaults unless configured.
            delete!(doc, "numerics")
        end
    end
    return doc
end

function _validate_module_file_document(mod_id::Symbol, doc::AbstractDict)
    if mod_id === :diagnostics_monitors
        allowed_sections = Set(first.(collect(_DIAGNOSTICS_SUBSECTIONS)))
        for (k, v) in doc
            k in allowed_sections || throw(ArgumentError(
                "unknown section '$k' in diagnostics_monitors control file"))
            v isa AbstractDict || throw(ArgumentError(
                "diagnostics_monitors.$k must be a table"))
            allowed_keys = Dict(_DIAGNOSTICS_SUBSECTIONS)[k]
            for pk in keys(v)
                Symbol(pk) in allowed_keys || throw(ArgumentError(
                    "unknown key '$pk' in diagnostics_monitors.$k"))
            end
        end
        return nothing
    end
    for k in keys(doc)
        k in ("physics", "numerics", "structured") || throw(ArgumentError(
            "unknown top-level section '$k' in $(mod_id) control file"))
        doc[k] isa AbstractDict || throw(ArgumentError("$(mod_id).$k must be a table"))
    end
    if haskey(doc, "numerics")
        mod_id in (:hydro, :relativistic_mhd) || throw(ArgumentError(
            "module :$(mod_id) control file cannot define [numerics]"))
    end
    if haskey(doc, "physics")
        mod_id in (:hydro, :electromagnetics, :viscous_turbulence, :resistive_mhd, :relativistic_mhd) ||
            throw(ArgumentError("module :$(mod_id) control file cannot define [physics]"))
        for (pk, pv) in doc["physics"]
            pks = String(pk)
            if mod_id === :relativistic_mhd
                if pks == "equations" && uppercase(string(pv)) != "RMHD"
                    throw(ArgumentError("relativistic_mhd.physics.equations must be \"RMHD\""))
                end
            elseif pks in _VISCOUS_PHYSICS_KEYS
                mod_id === :viscous_turbulence || throw(ArgumentError(
                    "physics key '$pks' belongs to :viscous_turbulence, not :$mod_id"))
            elseif pks in _RESISTIVE_PHYSICS_KEYS
                mod_id === :resistive_mhd || throw(ArgumentError(
                    "physics key '$pks' belongs to :resistive_mhd, not :$mod_id"))
            elseif pks in _EM_PHYSICS_KEYS
                mod_id === :electromagnetics || throw(ArgumentError(
                    "physics key '$pks' belongs to :electromagnetics, not :$mod_id"))
            elseif pks == "equations"
                eq = uppercase(string(pv))
                ((mod_id === :hydro && eq != "RMHD") || (mod_id === :electromagnetics && eq == "MHD")) ||
                    throw(ArgumentError("physics.equations=\"$pv\" does not belong in module :$mod_id"))
            else
                mod_id === :hydro || throw(ArgumentError(
                    "physics key '$pks' belongs to :hydro, not :$mod_id"))
            end
        end
    end
    if haskey(doc, "structured")
        st = doc["structured"]
        for (sk, sv) in st
            String(sk) == "parameters" || throw(ArgumentError(
                "module :$(mod_id) control file cannot define structured.$sk"))
            sv isa AbstractDict || throw(ArgumentError(
                "$(mod_id).structured.parameters must be a table"))
            for pk in keys(sv)
                home = _parameter_home_module(Symbol(pk))
                (home === nothing || home === mod_id) || throw(ArgumentError(
                    "structured.parameters.$pk belongs to :$home, not :$mod_id"))
            end
        end
    end
    return nothing
end

function _deep_merge_toml_table!(dest::Dict{String,Any}, src::AbstractDict)
    for (k, v) in src
        ks = String(k)
        if v isa AbstractDict && haskey(dest, ks) && dest[ks] isa AbstractDict
            _deep_merge_toml_table!(dest[ks], v)
        else
            dest[ks] = _copy_case_config_data(v)
        end
    end
    return dest
end

"""Merge `case.toml` master document with active per-module control documents."""
function merge_case_directory_documents(case_doc::AbstractDict, module_docs::AbstractDict;
        default_name::AbstractString="case")
    merged = _copy_case_config_data(Dict{String,Any}(String(k) => v for (k, v) in case_doc))
    haskey(merged, "name") || (merged["name"] = String(default_name))
    modules_table = get(merged, "modules", nothing)
    modules_table isa AbstractDict && !isempty(modules_table) || throw(ArgumentError(
        "directory case.toml must define a non-empty [modules] table"))
    active_modules = parse_modules_table(modules_table)
    backend = get(merged, "backend", Dict{String,Any}())
    is_unstructured = backend isa AbstractDict &&
        lowercase(string(get(backend, "mesh_type", "unstructured"))) == "unstructured"
    is_rmhd = :relativistic_mhd in active_modules

    for mod_id in active_modules
        mdoc = get(module_docs, mod_id, nothing)
        mdoc === nothing && (mdoc = get(module_docs, String(mod_id), nothing))
        mdoc === nothing && continue
        _validate_module_file_document(mod_id, mdoc)
        if mod_id === :diagnostics_monitors
            if is_unstructured || is_rmhd
                # Unstructured and RMHD runtimes reject inert structured.parameters; forward only active toggles/files.
                explicit_diag = Dict{String,Any}()
                for (section, allowed_keys) in _DIAGNOSTICS_SUBSECTIONS
                    sub = get(mdoc, section, nothing)
                    sub isa AbstractDict || continue
                    for (k, v) in sub
                        sym = Symbol(k)
                        if _is_active_diagnostic_value(sym, v)
                            explicit_diag[String(sym)] = _copy_case_config_data(v)
                        end
                    end
                end
                if !isempty(explicit_diag)
                    st = get!(merged, "structured", Dict{String,Any}())
                    params = get!(st, "parameters", Dict{String,Any}())
                    _deep_merge_toml_table!(params, explicit_diag)
                end
            else
                st = get!(merged, "structured", Dict{String,Any}())
                params = get!(st, "parameters", Dict{String,Any}())
                for (section, _) in _DIAGNOSTICS_SUBSECTIONS
                    sub = get(mdoc, section, nothing)
                    sub isa AbstractDict || continue
                    _deep_merge_toml_table!(params, sub)
                end
            end
        else
            for section in ("physics", "numerics", "structured")
                sub = get(mdoc, section, nothing)
                sub === nothing && continue
                dest = get!(merged, section, Dict{String,Any}())
                _deep_merge_toml_table!(dest, sub)
            end
        end
    end
    return merged
end

@inline function _approx_float_default(v::Real, def::Real)
    v isa Bool && return false
    fv = Float64(v)
    return isapprox(fv, Float64(def); rtol=0.0, atol=1e-12) ||
           isapprox(fv, Float64(Float32(def)); rtol=0.0, atol=1e-12)
end

const _EM_INT_DEFAULT_2_PARAMS = (
    :ct_emf_scheme,
    :ct_characteristic_reconstruction,
    :ct_cell_b_recovery,
    :ct_primitive_recovery,
    :ct_face_geometry,
    :ct_face_bn_recovery,
)

const _EM_DEFAULT_TRUE_BOOL_PARAMS = (
    :ct_initial_projection,
    :ct_weno7_sg07_selective_only,
    :ct_point6_adaptive_recovery,
    :ct_axis_inlet_dielectric_zero_tangential_emf,
)

"""Split a canonical case document dict into `case.toml` and enabled `<module>.toml` documents."""
function _is_inert_disabled_module_parameter(owner::Symbol, sym::Symbol, v)
    if haskey(STRUCTURED_DEFAULT_PARAMETERS, sym)
        def = STRUCTURED_DEFAULT_PARAMETERS[sym]
        if (v isa Bool) == (def isa Bool) && v == def
            return true
        elseif def isa Symbol && (v isa Symbol || v isa AbstractString) && Symbol(string(v)) === def
            return true
        elseif def isa AbstractFloat && v isa Real && !(v isa Bool) && _approx_float_default(v, def)
            return true
        end
    end
    if owner === :electromagnetics
        sym in _EM_ACTIVE_BOOL_PARAMS && return v === false
        if sym in (:B0, :B_rms_init, :B_rms_physical)
            return v isa Real && !(v isa Bool) && v == 0
        elseif sym in _EM_INT_DEFAULT_2_PARAMS
            return v isa Integer && !(v isa Bool) && Int(v) == 2
        elseif sym === :ct_dual_energy_carrier
            return v isa Union{Symbol,AbstractString} && lowercase(strip(string(v))) == "internal_energy"
        elseif sym === :ct_split_primitive_magnetic_reconstruction
            return (v isa Symbol || v isa AbstractString) && Symbol(string(v)) === :plm
        elseif sym in _EM_DEFAULT_TRUE_BOOL_PARAMS
            return v === true
        elseif haskey(STRUCTURED_OPTION_KINDS, sym) && STRUCTURED_OPTION_KINDS[sym] === :boolean
            return v === false
        end
    elseif owner === :resistive_mhd
        if sym === :ct_resistive_integrator
            return (v isa Symbol || v isa AbstractString) && Symbol(string(v)) === :explicit
        elseif sym === :ct_rkl2_max_stages
            return v isa Integer && !(v isa Bool) && Int(v) == 64
        elseif sym === :ct_rkl2_safety
            return v isa Real && _approx_float_default(v, 0.9)
        elseif sym in (:ct_resistive_internal_energy_ledger, :ct_resistive_hodge_compatible)
            return v === false
        end
    elseif owner === :implicit_solver
        if sym in (:implicit, :dual_time)
            return v === false
        elseif sym === :implicit_solver
            return (v isa Symbol || v isa AbstractString) && Symbol(string(v)) === :lusgs
        end
    elseif owner === :flow_control_sources
        if sym in (:flow_forcing, :trip_forcing, :cebl_forcing, :fringe_enabled, :diffrot_enabled,
                   :rotating_frame_enabled, :outlet_sponge, :wave_inflow_override)
            return v === false
        elseif sym in (:forcing_mode, :Omega_x, :hit_forcing_A, :wave_amp)
            return v isa Real && !(v isa Bool) && v == 0
        elseif sym === :precursor_mean_path
            return v isa AbstractString && isempty(strip(v))
        end
    elseif owner === :viscous_turbulence
        if sym === :wall_perturbation
            return v === false
        elseif sym === :wall_perturbation_type
            return v isa Integer && !(v isa Bool) && Int(v) == 0
        end
    end
    return false
end

function split_case_directory_documents(document::AbstractDict; default_name::AbstractString="case")
    doc = _copy_case_config_data(Dict{String,Any}(String(k) => v for (k, v) in document))
    mods = if haskey(doc, "modules")
        parse_modules_table(doc["modules"])
    else
        case_config_from_document(doc; default_name).modules
    end
    active = Set(mods)
    case_doc = Dict{String,Any}()
    for key in ("name", "initializer", "backend", "mesh", "time", "parallel", "output", "checkpoint")
        haskey(doc, key) && (case_doc[key] = _copy_case_config_data(doc[key]))
    end
    env = get(doc, "environment", nothing)
    env isa AbstractDict && !isempty(env) && (case_doc["environment"] = _copy_case_config_data(env))
    case_doc["modules"] = Dict{String,Any}("enabled" => String.(mods))

    module_docs = Dict{Symbol,Dict{String,Any}}()
    ensure_mod(m) = get!(module_docs, m) do
        m === :diagnostics_monitors ?
            Dict{String,Any}(section => Dict{String,Any}() for (section, _) in _DIAGNOSTICS_SUBSECTIONS) :
            Dict{String,Any}()
    end
    for m in mods
        ensure_mod(m)
    end

    phys = get(doc, "physics", nothing)
    if phys isa AbstractDict
        for (k, v) in phys
            ks = String(k)
            owner = _physics_home_module(ks, active, phys)
            if owner in active
                pdest = get!(ensure_mod(owner), "physics", Dict{String,Any}())
                pdest[ks] = _copy_case_config_data(v)
            elseif _is_inert_disabled_physics_key(owner, ks, v)
                # Omit inert disabled-module defaults (e.g. viscous=false, prandtl, resistivity=0, ct=false).
            else
                throw(ArgumentError("physics.$ks belongs to disabled module :$owner"))
            end
        end
    end

    num = get(doc, "numerics", nothing)
    if num isa AbstractDict && !isempty(num)
        num_owner = :relativistic_mhd in active ? :relativistic_mhd : (:hydro in active ? :hydro : nothing)
        if num_owner !== nothing
            module_docs[num_owner]["numerics"] = _copy_case_config_data(num)
        else
            case_doc["numerics"] = _copy_case_config_data(num)
        end
    end

    st = get(doc, "structured", nothing)
    if st isa AbstractDict
        case_st = Dict{String,Any}()
        for key in ("precision", "ghost_width", "periodic", "rank_layout", "extensions", "block_grid")
            haskey(st, key) && (case_st[key] = _copy_case_config_data(st[key]))
        end
        params = get(st, "parameters", nothing)
        if params isa AbstractDict
            case_params = Dict{String,Any}()
            for (k, v) in params
                ks = String(k)
                sym = Symbol(ks)
                owner = _parameter_home_module(sym)
                if owner === :diagnostics_monitors
                    if :diagnostics_monitors in active
                        subsec = _DIAGNOSTICS_PARAM_TO_SUBSECTION[sym]
                        sdest = ensure_mod(:diagnostics_monitors)[subsec]
                        sdest[ks] = _copy_case_config_data(v)
                    elseif _is_active_diagnostic_value(sym, v)
                        throw(ArgumentError("structured.parameters.$ks belongs to disabled module :diagnostics_monitors"))
                    end
                    # Omit inert disabled diagnostic keys from case.toml when diagnostics_monitors is off.
                elseif owner !== nothing && (owner in active)
                    mst = get!(ensure_mod(owner), "structured", Dict{String,Any}())
                    mparams = get!(mst, "parameters", Dict{String,Any}())
                    mparams[ks] = _copy_case_config_data(v)
                elseif owner === nothing
                    case_params[ks] = _copy_case_config_data(v)
                elseif _is_inert_disabled_module_parameter(owner, sym, v)
                    # Omit inert default values belonging to disabled modules so full CaseConfig / effective_case.toml round-trips succeed.
                else
                    throw(ArgumentError("structured.parameters.$ks belongs to disabled module :$owner"))
                end
            end
            isempty(case_params) || (case_st["parameters"] = case_params)
        end
        isempty(case_st) || (case_doc["structured"] = case_st)
    end
    return (case_doc=case_doc, module_docs=module_docs, modules=mods)
end

split_case_directory_documents(config::CaseConfig; default_name::AbstractString=config.name) =
    split_case_directory_documents(case_config_document(config); default_name=default_name)

function _parse_override_value(raw::AbstractString)
    return try
        TOML.parse("value = " * raw)["value"]
    catch
        String(raw)
    end
end

"""Load a multi-file case directory (`case.toml` + active `<module>.toml`), optionally applying CLI overrides."""
function load_case_directory_document(path::AbstractString; overrides::AbstractVector{<:Pair{String,String}}=Pair{String,String}[])
    isdir(path) || throw(ArgumentError(
        "expected case directory containing case.toml, got: $path"))
    dir = abspath(path)
    master_path = joinpath(dir, "case.toml")
    isfile(master_path) || throw(ArgumentError("missing master case.toml in directory $dir"))
    case_doc = TOML.parsefile(master_path)

    # Apply `modules.*` and `backend.*` CLI overrides before deciding active modules and seeding defaults.
    remaining_overrides = Pair{String,String}[]
    for (k, v) in overrides
        parts = split(k, '.')
        (length(parts) >= 2 && all(!isempty, parts)) ||
            throw(ArgumentError("override must name non-empty section.key segments: $k"))
        if parts[1] == "modules" || parts[1] == "backend"
            table = case_doc
            for part in parts[1:end-1]
                table = get!(table, String(part), Dict{String,Any}())
                table isa AbstractDict || throw(ArgumentError("override traverses a non-table: $k"))
            end
            table[String(parts[end])] = _parse_override_value(v)
        else
            push!(remaining_overrides, k => v)
        end
    end

    haskey(case_doc, "modules") || throw(ArgumentError(
        "multi-file case $master_path must define a [modules] section"))
    active_modules = parse_modules_table(case_doc["modules"])
    backend = get(case_doc, "backend", Dict{String,Any}())
    is_unstructured = backend isa AbstractDict &&
        lowercase(string(get(backend, "mesh_type", "unstructured"))) == "unstructured"
    is_rmhd = :relativistic_mhd in active_modules

    module_docs = Dict{Symbol,Dict{String,Any}}()
    for mod_id in active_modules
        mod_path = joinpath(dir, "$(mod_id).toml")
        module_docs[mod_id] = isfile(mod_path) ? TOML.parsefile(mod_path) :
            _seeded_module_control_document(mod_id; unstructured=is_unstructured)
    end

    merged = merge_case_directory_documents(case_doc, module_docs; default_name=basename(dir))

    diag_sections = Dict(_DIAGNOSTICS_SUBSECTIONS)
    for (k, v) in remaining_overrides
        parts = split(k, '.')
        (length(parts) >= 2 && all(!isempty, parts)) ||
            throw(ArgumentError("override must name non-empty section.key segments: $k"))
        if parts[1] == "diagnostics_monitors"
            length(parts) == 3 || throw(ArgumentError(
                "diagnostics_monitors override must have form diagnostics_monitors.<subsection>.<key>: $k"))
            subsec = String(parts[2])
            haskey(diag_sections, subsec) || throw(ArgumentError(
                "unknown section '$subsec' in diagnostics_monitors override: $k"))
            key_name = String(parts[3])
            sym = Symbol(key_name)
            sym in diag_sections[subsec] || throw(ArgumentError(
                "unknown key '$key_name' in diagnostics_monitors.$subsec override: $k"))
            :diagnostics_monitors in active_modules || throw(ArgumentError(
                "override $k requires module :diagnostics_monitors to be enabled"))
            parsed_val = _parse_override_value(v)
            if (is_unstructured || is_rmhd) && !_is_active_diagnostic_value(sym, parsed_val)
                st = get(merged, "structured", nothing)
                if st isa AbstractDict
                    params = get(st, "parameters", nothing)
                    if params isa AbstractDict
                        delete!(params, key_name)
                        isempty(params) && delete!(st, "parameters")
                    end
                    isempty(st) && delete!(merged, "structured")
                end
            else
                st = get!(merged, "structured", Dict{String,Any}())
                params = get!(st, "parameters", Dict{String,Any}())
                params[key_name] = parsed_val
            end
            continue
        end
        if parts[1] == "environment"
            length(parts) == 2 || throw(ArgumentError(
                "environment override must have form environment.<KEY>: $k"))
        end
        table = merged
        for part in parts[1:end-1]
            table = get!(table, String(part), Dict{String,Any}())
            table isa AbstractDict || throw(ArgumentError("override traverses a non-table: $k"))
        end
        override_val = if parts[1] == "environment"
            s = String(v)
            if !isempty(s) && (s[1] == '"' || s[1] == '\'')
                parsed = TOML.tryparse("v = " * s)
                parsed isa AbstractDict && haskey(parsed, "v") && parsed["v"] isa AbstractString ?
                    String(parsed["v"]) : s
            else
                s
            end
        else
            _parse_override_value(v)
        end
        table[String(parts[end])] = override_val
    end
    return (document=merged, directory=dir)
end

function load_case_directory(path::AbstractString)
    loaded = load_case_directory_document(path)
    return case_config_from_document(loaded.document; default_name=basename(loaded.directory))
end

"""Write `case.toml` and active `<module>.toml` files into `dir`; parked disabled module files on disk are preserved untouched."""
function save_case_directory(dir::AbstractString, input::Union{CaseConfig,AbstractDict};
        default_name::AbstractString=basename(normpath(abspath(dir))))
    target_dir = abspath(dir)
    mkpath(target_dir)
    split_result = split_case_directory_documents(input; default_name)
    open(joinpath(target_dir, "case.toml"), "w") do io
        TOML.print(io, split_result.case_doc; sorted=true)
    end
    for mod_id in split_result.modules
        mdoc = get(split_result.module_docs, mod_id, Dict{String,Any}())
        open(joinpath(target_dir, "$(mod_id).toml"), "w") do io
            TOML.print(io, mdoc; sorted=true)
        end
    end
    return target_dir
end
