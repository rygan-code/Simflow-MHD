"""Single-source-of-truth contract export consumed by the Desktop workbench (Rust & TypeScript)."""

function _sorted_string_keys(items)
    return sort!(String[String(item) for item in items])
end

function _contract_parameter_value(value)
    if value isa Symbol
        return String(value)
    elseif value isa AbstractVector
        return [_contract_parameter_value(item) for item in value]
    elseif value isa Tuple
        return [_contract_parameter_value(item) for item in value]
    end
    return value
end

"""Return the canonical config/module/validation contract document for the Desktop workbench."""
function desktop_contract_document()
    modules_doc = solver_modules_document()
    return Dict{String,Any}(
        "schema_version" => 1,
        "case_master_file" => "case.toml",
        "modules" => modules_doc["modules"],
        "module_order" => String[String(id) for id in _SOLVER_MODULE_ORDER],
        "module_dependencies" => Dict{String,Any}(
            String(spec.id) => String[String(d) for d in spec.depends_on]
            for spec in _SOLVER_MODULE_CATALOG
        ),
        "initializers" => Dict{String,Any}(
            "structured_allowed" => collect(_STRUCTURED_ALLOWED_INITIALIZERS),
            "unstructured_allowed" => collect(_UNSTRUCTURED_ALLOWED_INITIALIZERS),
            "mhd_only" => collect(_MHD_ONLY_INITIALIZERS),
            "rmhd_1d" => collect(_RMHD_1D_INITIALIZERS),
            "rmhd_allowed" => collect(_RMHD_ALLOWED_INITIALIZERS),
        ),
        "riemann_solvers" => Dict{String,Any}(
            "structured_hydro" => String[String(r) for r in _STRUCTURED_HYDRO_RIEMANN],
            "structured_mhd" => String[String(r) for r in _STRUCTURED_MHD_RIEMANN],
            "unstructured_hydro" => String[String(r) for r in _UNSTRUCTURED_HYDRO_RIEMANN],
            "unstructured_mhd" => String[String(r) for r in _UNSTRUCTURED_MHD_RIEMANN],
            "rmhd" => String[String(r) for r in _RMHD_RIEMANN],
        ),
        "diagnostics_subsections" => [
            Dict{String,Any}(
                "name" => section,
                "keys" => String[String(k) for k in keys_list],
            ) for (section, keys_list) in _DIAGNOSTICS_SUBSECTIONS
        ],
        "diagnostics_passive_params" => _sorted_string_keys(_DIAGNOSTICS_PASSIVE_PARAMS),
        "diagnostics_env_bool_keys" => collect(_DIAGNOSTICS_ENV_BOOL_KEYS),
        "diagnostics_env_file_keys" => collect(_DIAGNOSTICS_ENV_PATH_KEYS),
        "diagnostics_env_to_param" => Dict{String,Any}(
            key => String(sym) for (key, sym) in _DIAGNOSTICS_ENV_TO_PARAM
        ),
        "em_env_bool_keys" => collect(_EM_ENV_BOOL_KEYS),
        "em_env_file_keys" => collect(_EM_ENV_PATH_KEYS),
        "em_env_to_param" => Dict{String,Any}(
            key => String(sym) for (key, sym) in _EM_ENV_TO_PARAM
        ),
        "parameter_home_keys" => Dict{String,Any}(
            "viscous_turbulence" => _sorted_string_keys(_VISCOUS_PARAM_KEYS),
            "resistive_mhd" => _sorted_string_keys(_RESISTIVE_PARAM_KEYS),
            "implicit_solver" => _sorted_string_keys(_IMPLICIT_PARAM_KEYS),
            "flow_control_sources" => _sorted_string_keys(_FLOW_CONTROL_PARAM_KEYS),
            "hydro" => _sorted_string_keys(_HYDRO_PARAM_KEYS),
            "electromagnetics" => _sorted_string_keys(_EM_PARAM_KEYS),
        ),
        "em_active_bool_params" => String[String(k) for k in _EM_ACTIVE_BOOL_PARAMS],
        "em_default_true_bool_params" => String[String(k) for k in _EM_DEFAULT_TRUE_BOOL_PARAMS],
        "em_int_default_2_params" => String[String(k) for k in _EM_INT_DEFAULT_2_PARAMS],
        "rmhd_parameter_keys" => String[String(k) for k in _RMHD_PARAMETER_KEYS],
        "structured_default_parameters" => Dict{String,Any}(
            String(k) => _contract_parameter_value(v) for (k, v) in STRUCTURED_DEFAULT_PARAMETERS
        ),
        "case_template_defaults" => _desktop_case_template_defaults(),
        "module_file_defaults" => _desktop_module_file_defaults(),
        "module_view_defaults" => _desktop_module_view_defaults(),
    )
end

function _desktop_case_template_defaults()
    return Dict{String,Any}(
        "initializer" => "Sod",
        "modules" => Dict{String,Any}("enabled" => String["hydro"]),
        "backend" => Dict{String,Any}("mesh_type" => "unstructured", "device" => "cpu"),
        "mesh" => Dict{String,Any}(
            "kind" => "cartesian",
            "cells" => Int[64, 2, 2],
            "lower" => Int[0, 0, 0],
            "upper" => Float64[1.0, 0.02, 0.02],
            "boundaries" => Dict{String,Any}(
                "xlo" => "zero_gradient",
                "xhi" => "zero_gradient",
                "ylo" => "zero_gradient",
                "yhi" => "zero_gradient",
                "zlo" => "zero_gradient",
                "zhi" => "zero_gradient",
            ),
        ),
        "output" => Dict{String,Any}("directory_prefix" => "PLT/", "write" => true),
        "time" => Dict{String,Any}(
            "final_time" => 0.1,
            "max_steps" => 10000,
            "output_interval" => 100,
        ),
    )
end

function _desktop_module_file_defaults()
    rmhd_file = Dict{String,Any}(
        "physics" => Dict{String,Any}(
            "equations" => "RMHD",
            "gamma" => 4.0 / 3.0,
            "ct" => true,
        ),
        "numerics" => Dict{String,Any}(
            "order" => 2,
            "riemann" => "hll",
            "cfl" => 0.2,
            "density_floor" => 0.0,
            "pressure_floor" => 0.0,
        ),
        "structured" => Dict{String,Any}(
            "parameters" => Dict{String,Any}(
                "rmhd_density" => 1.0,
                "rmhd_pressure" => 1.0,
                "rmhd_bx" => 1.0,
            ),
        ),
    )
    implicit_file = Dict{String,Any}(
        "structured" => Dict{String,Any}(
            "parameters" => Dict{String,Any}(
                "implicit" => true,
                "implicit_solver" => "lusgs",
                "implicit_CFL" => 10.0,
                "implicit_lusgs_sweeps" => 1,
            ),
        ),
    )
    return Dict{String,Any}(
        "hydro" => Dict{String,Any}(
            "unstructured" => Dict{String,Any}(
                "physics" => Dict{String,Any}(
                    "equations" => "compressible",
                    "gamma" => 1.4,
                    "gas_constant" => 1.0,
                ),
                "numerics" => Dict{String,Any}(
                    "order" => 2,
                    "riemann" => "rusanov",
                    "cfl" => 0.3,
                    "density_floor" => 0.0,
                    "pressure_floor" => 0.0,
                ),
            ),
            "structured" => Dict{String,Any}(
                "physics" => Dict{String,Any}(
                    "equations" => "compressible",
                    "gamma" => 1.4,
                    "gas_constant" => 1.0,
                    "wall_temperature" => 0.0,
                ),
                "numerics" => Dict{String,Any}(
                    "order" => 7,
                    "riemann" => "hllc",
                    "cfl" => 0.3,
                    "density_floor" => 0.0,
                    "pressure_floor" => 0.0,
                ),
            ),
        ),
        "viscous_turbulence" => Dict{String,Any}(
            "unstructured" => Dict{String,Any}(
                "physics" => Dict{String,Any}("viscous" => true, "prandtl" => 0.72),
            ),
            "structured" => Dict{String,Any}(
                "physics" => Dict{String,Any}("viscous" => true, "prandtl" => 0.72),
                "structured" => Dict{String,Any}(
                    "parameters" => Dict{String,Any}(
                        "viscous_order" => 2,
                        "C_s" => 0.0,
                        "T_s" => 1.0,
                    ),
                ),
            ),
        ),
        "electromagnetics" => Dict{String,Any}(
            "unstructured" => Dict{String,Any}(
                "physics" => Dict{String,Any}("equations" => "MHD", "ct" => true),
            ),
            "structured" => Dict{String,Any}(
                "physics" => Dict{String,Any}("equations" => "MHD", "ct" => true),
                "structured" => Dict{String,Any}(
                    "parameters" => Dict{String,Any}(
                        "cr_glm" => 0.18,
                        "ct_emf_scheme" => 2,
                    ),
                ),
            ),
        ),
        "resistive_mhd" => Dict{String,Any}(
            "unstructured" => Dict{String,Any}(
                "physics" => Dict{String,Any}("resistive" => true, "resistivity" => 1e-3),
            ),
            "structured" => Dict{String,Any}(
                "physics" => Dict{String,Any}("resistive" => true, "resistivity" => 1e-3),
                "structured" => Dict{String,Any}(
                    "parameters" => Dict{String,Any}(
                        "ct_resistive_integrator" => "explicit",
                    ),
                ),
            ),
        ),
        "relativistic_mhd" => Dict{String,Any}(
            "unstructured" => deepcopy(rmhd_file),
            "structured" => deepcopy(rmhd_file),
        ),
        "implicit_solver" => Dict{String,Any}(
            "unstructured" => deepcopy(implicit_file),
            "structured" => deepcopy(implicit_file),
        ),
        "flow_control_sources" => Dict{String,Any}(
            "unstructured" => nothing,
            "structured" => Dict{String,Any}(
                "structured" => Dict{String,Any}(
                    "parameters" => Dict{String,Any}(
                        "flow_forcing" => false,
                        "fringe_enabled" => false,
                        "diffrot_enabled" => false,
                    ),
                ),
            ),
        ),
        "diagnostics_monitors" => Dict{String,Any}(
            "unstructured" => nothing,
            "structured" => nothing,
        ),
    )
end

function _desktop_module_view_defaults()
    rmhd_view = Dict{String,Any}(
        "physics" => Dict{String,Any}(
            "equations" => "RMHD",
            "gamma" => 4.0 / 3.0,
            "ct" => true,
            "viscous" => false,
            "resistive" => false,
            "resistivity" => 0.0,
        ),
        "numerics" => Dict{String,Any}(
            "order" => 2,
            "riemann" => "hll",
            "cfl" => 0.2,
            "density_floor" => 0.0,
            "pressure_floor" => 0.0,
        ),
        "structured" => Dict{String,Any}(
            "parameters" => Dict{String,Any}(
                "rmhd_density" => 1.0,
                "rmhd_pressure" => 1.0,
                "rmhd_bx" => 1.0,
            ),
        ),
    )
    return Dict{String,Any}(
        "hydro" => Dict{String,Any}(
            "unstructured" => Dict{String,Any}(
                "physics" => Dict{String,Any}(
                    "equations" => "compressible",
                    "gamma" => 1.4,
                    "gas_constant" => 1.0,
                    "wall_temperature" => 0.0,
                ),
                "numerics" => Dict{String,Any}(
                    "order" => 2,
                    "riemann" => "rusanov",
                    "cfl" => 0.3,
                    "density_floor" => 0.0,
                    "pressure_floor" => 0.0,
                ),
            ),
            "structured" => Dict{String,Any}(
                "physics" => Dict{String,Any}(
                    "equations" => "compressible",
                    "gamma" => 1.4,
                    "gas_constant" => 1.0,
                    "wall_temperature" => 0.0,
                ),
                "numerics" => Dict{String,Any}(
                    "order" => 7,
                    "riemann" => "hllc",
                    "cfl" => 0.3,
                    "density_floor" => 0.0,
                    "pressure_floor" => 0.0,
                ),
                "structured" => Dict{String,Any}(
                    "parameters" => Dict{String,Any}(
                        "reconstruction" => "conservative",
                        "weno_z" => true,
                        "filtering" => false,
                        "filtering_interval" => 100,
                        "interface_filter_enabled" => false,
                        "structured_face_quadrature" => 2,
                    ),
                ),
            ),
        ),
        "viscous_turbulence" => Dict{String,Any}(
            "unstructured" => Dict{String,Any}(
                "physics" => Dict{String,Any}("viscous" => true, "prandtl" => 0.72),
            ),
            "structured" => Dict{String,Any}(
                "physics" => Dict{String,Any}("viscous" => true, "prandtl" => 0.72),
                "structured" => Dict{String,Any}(
                    "parameters" => Dict{String,Any}(
                        "viscous_order" => 2,
                        "C_s" => 0.0,
                        "T_s" => 1.0,
                        "wall_perturbation" => false,
                        "wall_perturbation_type" => 0,
                    ),
                ),
            ),
        ),
        "electromagnetics" => Dict{String,Any}(
            "unstructured" => Dict{String,Any}(
                "physics" => Dict{String,Any}("equations" => "MHD", "ct" => true),
            ),
            "structured" => Dict{String,Any}(
                "physics" => Dict{String,Any}("equations" => "MHD", "ct" => true),
                "structured" => Dict{String,Any}(
                    "parameters" => Dict{String,Any}(
                        "cr_glm" => 0.18,
                        "ct_emf_scheme" => 2,
                        "ct_characteristic_reconstruction" => 2,
                        "ct_first_order_flux_correction" => false,
                        "external_magnetic_field" => false,
                        "external_magnetic_background_splitting" => false,
                    ),
                ),
            ),
        ),
        "resistive_mhd" => Dict{String,Any}(
            "unstructured" => Dict{String,Any}(
                "physics" => Dict{String,Any}("resistive" => true, "resistivity" => 1e-3),
            ),
            "structured" => Dict{String,Any}(
                "physics" => Dict{String,Any}("resistive" => true, "resistivity" => 1e-3),
                "structured" => Dict{String,Any}(
                    "parameters" => Dict{String,Any}(
                        "ct_resistive_integrator" => "explicit",
                        "ct_resistive_internal_energy_ledger" => false,
                        "ct_resistive_hodge_compatible" => false,
                    ),
                ),
            ),
        ),
        "relativistic_mhd" => Dict{String,Any}(
            "unstructured" => deepcopy(rmhd_view),
            "structured" => deepcopy(rmhd_view),
        ),
        "implicit_solver" => Dict{String,Any}(
            "unstructured" => nothing,
            "structured" => Dict{String,Any}(
                "structured" => Dict{String,Any}(
                    "parameters" => Dict{String,Any}(
                        "implicit" => true,
                        "implicit_solver" => "lusgs",
                        "implicit_CFL" => 10.0,
                        "implicit_lusgs_sweeps" => 1,
                        "dual_time" => false,
                        "dual_time_sub_iters" => 5,
                        "dual_time_tol" => 1e-3,
                        "gmres_m" => 10,
                        "gmres_max_restarts" => 2,
                        "gmres_tol" => 1e-3,
                    ),
                ),
            ),
        ),
        "flow_control_sources" => Dict{String,Any}(
            "unstructured" => nothing,
            "structured" => Dict{String,Any}(
                "structured" => Dict{String,Any}(
                    "parameters" => Dict{String,Any}(
                        "flow_forcing" => false,
                        "forcing_mode" => 0,
                        "trip_forcing" => false,
                        "fringe_enabled" => false,
                        "diffrot_enabled" => false,
                        "rotating_frame_enabled" => false,
                        "outlet_sponge" => false,
                        "cebl_forcing" => false,
                    ),
                ),
            ),
        ),
    )
end

"""Render `desktop_contract_document()` as formatted JSON with LF newlines."""
function render_desktop_contract(io::IO, doc::AbstractDict=desktop_contract_document())
    _write_modules_json(io, doc)
    println(io)
    return nothing
end

function render_desktop_contract(doc::AbstractDict=desktop_contract_document())
    return replace(sprint(io -> render_desktop_contract(io, doc)), "\r\n" => "\n")
end
