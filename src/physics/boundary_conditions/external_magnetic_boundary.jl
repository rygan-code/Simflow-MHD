# Prescribed magnetic boundary models and background/perturbation policy.

@inline function is_prescribed_external_magnetic_field_bc(bc_type)
    return bc_type == Int32(BC_MHD_EXTERNAL_FIELD) ||
           bc_type == Int32(BC_MHD_RESERVOIR_INFLOW) ||
           bc_type == Int32(BC_MHD_PROFILED_INFLOW) ||
           bc_type == Int32(BC_MHD_AXIS_INLET_DIELECTRIC) ||
           bc_type == Int32(BC_MHD_FIXED_EXTERNAL_FIELD) ||
           bc_type == Int32(BC_MHD_OUTFLOW_EXTERNAL_FIELD)
end

@inline function external_magnetic_split_preserves_perturbation(bc_type)
    # In the Sheth split-field model these boundary types prescribe the
    # fluid state and the time-independent B0, while the CT-owned
    # perturbation remains free. The preceding zero-gradient face fill
    # supplies tangential ghost fluxes and leaves the evolved normal face.
    return bc_type == Int32(BC_MHD_PROFILED_INFLOW) ||
           bc_type == Int32(BC_MHD_AXIS_INLET_DIELECTRIC) ||
           bc_type == Int32(BC_MHD_FIXED_EXTERNAL_FIELD) ||
           bc_type == Int32(BC_MHD_OUTFLOW_EXTERNAL_FIELD)
end

function external_magnetic_bc_parameters(
    field::BesselMagneticNozzleField, parameters,
)
    updated = Base.setindex(
        parameters, convert(typeof(parameters[BCP_MN_B0]), field.B0),
        BCP_MN_B0,
    )
    updated = Base.setindex(
        updated, convert(typeof(parameters[BCP_MN_XC]), field.x0),
        BCP_MN_XC,
    )
    updated = Base.setindex(
        updated, convert(typeof(parameters[BCP_MN_LB]), field.length),
        BCP_MN_LB,
    )
    updated = Base.setindex(
        updated, one(parameters[BCP_MN_MODEL]), BCP_MN_MODEL,
    )
    return Base.setindex(
        updated, convert(typeof(parameters[BCP_MN_ALPHA]), field.alpha),
        BCP_MN_ALPHA,
    )
end

function external_magnetic_bc_parameters(
    field::FiniteSolenoidMagneticField, parameters,
)
    updated = Base.setindex(
        parameters, convert(typeof(parameters[BCP_MN_B0]), field.B0),
        BCP_MN_B0,
    )
    updated = Base.setindex(
        updated, convert(typeof(parameters[BCP_MN_XC]), field.x_center),
        BCP_MN_XC,
    )
    updated = Base.setindex(
        updated, convert(typeof(parameters[BCP_MN_RB]), field.coil_radius),
        BCP_MN_RB,
    )
    updated = Base.setindex(
        updated, convert(typeof(parameters[BCP_MN_LB]), field.coil_length),
        BCP_MN_LB,
    )
    updated = Base.setindex(
        updated, convert(typeof(parameters[BCP_MN_TURNS]), field.turns),
        BCP_MN_TURNS,
    )
    return Base.setindex(
        updated, zero(parameters[BCP_MN_MODEL]), BCP_MN_MODEL,
    )
end

function external_magnetic_bc_parameters(
    ::AxisymmetricMagneticNozzleField, parameters,
)
    throw(ArgumentError(
        "AxisymmetricMagneticNozzleField cannot be encoded by the current " *
        "prescribed external-field boundary parameters",
    ))
end

@inline function external_magnetic_field_components_from_bc(bcp, x, y, z)
    model = bcp[BCP_MN_MODEL]
    if model >= typeof(model)(0.5)
        return bessel_magnetic_nozzle_field_components(
            bcp[BCP_MN_B0], bcp[BCP_MN_XC], bcp[BCP_MN_LB],
            bcp[BCP_MN_ALPHA], x, y, z,
        )
    end
    return finite_solenoid_external_field_components(
        bcp[BCP_MN_B0], bcp[BCP_MN_XC], bcp[BCP_MN_RB],
        bcp[BCP_MN_LB], Int32(round(bcp[BCP_MN_TURNS])), x, y, z,
    )
end

@inline function external_magnetic_vector_potential_from_bc(bcp, x, y, z)
    model = bcp[BCP_MN_MODEL]
    if model >= typeof(model)(0.5)
        return bessel_magnetic_nozzle_vector_potential(
            bcp[BCP_MN_B0], bcp[BCP_MN_XC], bcp[BCP_MN_LB],
            bcp[BCP_MN_ALPHA], x, y, z,
        )
    end
    return finite_solenoid_external_vector_potential(
        bcp[BCP_MN_B0], bcp[BCP_MN_XC], bcp[BCP_MN_RB],
        bcp[BCP_MN_LB], Int32(round(bcp[BCP_MN_TURNS])), x, y, z,
    )
end

@inline function structured_external_field_cache_required(
    boundary_types, rx, ry, rz, nprocs,
)
    return (rx == 0 && is_prescribed_external_magnetic_field_bc(boundary_types[1])) ||
           (rx == nprocs[1]-1 && is_prescribed_external_magnetic_field_bc(boundary_types[2])) ||
           (ry == 0 && is_prescribed_external_magnetic_field_bc(boundary_types[3])) ||
           (ry == nprocs[2]-1 && is_prescribed_external_magnetic_field_bc(boundary_types[4])) ||
           (rz == 0 && is_prescribed_external_magnetic_field_bc(boundary_types[5])) ||
           (rz == nprocs[3]-1 && is_prescribed_external_magnetic_field_bc(boundary_types[6]))
end

@inline function boundary_external_magnetic_field_components(
    ::Nothing, B0, x_center, coil_radius, coil_length, turns,
    x, y, z, i, j, k,
)
    center = external_field_cell_center_coordinates(x, y, z, i, j, k)
    return finite_solenoid_external_field_components(
        B0, x_center, coil_radius, coil_length, turns,
        center[1], center[2], center[3],
    )
end

@inline function boundary_external_magnetic_field_components(
    ::Nothing, bcp, x, y, z, i, j, k,
)
    center = external_field_cell_center_coordinates(x, y, z, i, j, k)
    return external_magnetic_field_components_from_bc(
        bcp, center[1], center[2], center[3],
    )
end


@inline function boundary_external_magnetic_field_components(
    cache, B0, x_center, coil_radius, coil_length, turns,
    x, y, z, i, j, k,
)
    return cache[i,j,k,1], cache[i,j,k,2], cache[i,j,k,3]
end

@inline function boundary_external_magnetic_field_components(
    cache, bcp, x, y, z, i, j, k,
)
    return cache[i,j,k,1], cache[i,j,k,2], cache[i,j,k,3]
end


