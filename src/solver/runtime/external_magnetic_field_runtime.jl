# Apply configured external-field models to mesh boundaries and CT initialization.

"""
Make the fixed background model the single source of magnetic boundary data.

This is deliberately limited to background-field splitting. In that mode the
same discrete field must define both `B0` and every prescribed external-field
ghost; otherwise a boundary refresh creates a nonzero evolved perturbation.
Hydrodynamic and profile parameters in each boundary tuple are left unchanged.
"""
function canonicalize_external_magnetic_bc_parameters!(
    host_module::Module, face_bc, bc_params,
)
    enabled = isdefined(host_module, :external_magnetic_field) &&
        Bool(getfield(host_module, :external_magnetic_field))
    splitting = isdefined(host_module, :external_magnetic_background_splitting) &&
        Bool(getfield(host_module, :external_magnetic_background_splitting))
    enabled && splitting || return 0
    isdefined(host_module, :external_magnetic_field_model) || throw(ArgumentError(
        "background-field splitting requires external_magnetic_field_model",
    ))
    model = getfield(host_module, :external_magnetic_field_model)

    changed = 0
    for endpoint in sort!(collect(keys(face_bc)))
        is_prescribed_external_magnetic_field_bc(face_bc[endpoint]) || continue
        haskey(bc_params, endpoint) || throw(ArgumentError(
            "missing external magnetic-field parameters for boundary $endpoint",
        ))
        previous = bc_params[endpoint]
        canonical = external_magnetic_bc_parameters(model, previous)
        changed += canonical == previous ? 0 : 1
        bc_params[endpoint] = canonical
    end
    return changed
end

function _run_configured_external_magnetic_field_process!(
    host_module::Module, blocks;
    junction_masks=Dict{Int,UInt16}(), metric_coordinates=nothing,
)
    enabled = isdefined(host_module, :external_magnetic_field) &&
        Bool(getfield(host_module, :external_magnetic_field))
    enabled || return false

    equation_type == :MHD && ct_mode || throw(ArgumentError(
        "external_magnetic_field currently requires structured CT-MHD",
    ))
    isdefined(host_module, :external_magnetic_field_model) || throw(ArgumentError(
        "external_magnetic_field=true requires " *
        "external_magnetic_field_model",
    ))
    model = getfield(host_module, :external_magnetic_field_model)
    applicable(model, zero(FT), zero(FT), zero(FT), zero(FT)) ||
        throw(ArgumentError(
            "external_magnetic_field_model must be callable as " *
            "(x, y, z, time)",
        ))

    for block in values(blocks)
        block.Bx_face === nothing && throw(ArgumentError(
            "external magnetic field initialization requires CT face arrays",
        ))
        coordinates = metric_coordinates === nothing ? nothing :
            get(metric_coordinates, block.id, nothing)
        ct_initial_edge_line_integrals_from_vector_potential!(
            block, model;
            time=zero(FT),
            junction_edge_mask=get(junction_masks, block.id, UInt16(0)),
            coordinates=coordinates,
            junction_fallback=(
                structured_metric_mode_setting() !=
                STRUCTURED_METRIC_LOCAL_CHART
            ),
        )
    end
    return true
end
