# Structured external-field sampling, discrete Stokes fluxes and CT boundary kernels.

if !isdefined(@__MODULE__, :structured_cell_center_coordinates)
    include(joinpath(@__DIR__, "..", "..", "..", "mesh", "structured", "structured_coordinates.jl"))
end


# Structured coordinates are node coordinates.  Keep the sampling locations
# explicit here so the Q ghost field and the CT face flux use the same
# geometric convention on Cartesian and curvilinear meshes.
@inline function external_field_cell_center_coordinates(x, y, z, i, j, k)
    center = structured_cell_center_coordinates(x, y, z, i, j, k)
    return center[1], center[2], center[3]
end

@inline function external_field_i_face_center(x, y, z, i, j, k)
    return (
        (x[i,j,k] + x[i,j+1,k] + x[i,j,k+1] + x[i,j+1,k+1]) / 4,
        (y[i,j,k] + y[i,j+1,k] + y[i,j,k+1] + y[i,j+1,k+1]) / 4,
        (z[i,j,k] + z[i,j+1,k] + z[i,j,k+1] + z[i,j+1,k+1]) / 4,
    )
end

@inline function external_field_j_face_center(x, y, z, i, j, k)
    return (
        (x[i,j,k] + x[i+1,j,k] + x[i,j,k+1] + x[i+1,j,k+1]) / 4,
        (y[i,j,k] + y[i+1,j,k] + y[i,j,k+1] + y[i+1,j,k+1]) / 4,
        (z[i,j,k] + z[i+1,j,k] + z[i,j,k+1] + z[i+1,j,k+1]) / 4,
    )
end

@inline function external_field_k_face_center(x, y, z, i, j, k)
    return (
        (x[i,j,k] + x[i+1,j,k] + x[i,j+1,k] + x[i+1,j+1,k]) / 4,
        (y[i,j,k] + y[i+1,j,k] + y[i,j+1,k] + y[i+1,j+1,k]) / 4,
        (z[i,j,k] + z[i+1,j,k] + z[i,j+1,k] + z[i+1,j+1,k]) / 4,
    )
end

@inline function external_magnetic_face_flux(
    bx, by, bz, area, normal_x, normal_y, normal_z,
)
    return area * (bx*normal_x + by*normal_y + bz*normal_z)
end

@inline function _external_field_edge_integral(bcp, x0, y0, z0, x1, y1, z1)
    a0 = external_magnetic_vector_potential_from_bc(bcp, x0, y0, z0)
    a1 = external_magnetic_vector_potential_from_bc(bcp, x1, y1, z1)
    return (a0[1] + a1[1]) * (x1 - x0) / 2 +
           (a0[2] + a1[2]) * (y1 - y0) / 2 +
           (a0[3] + a1[3]) * (z1 - z0) / 2
end

@inline function external_magnetic_face_flux_from_vector_potential(
    bcp, x, y, z, i, j, k, face_kind,
)
    if face_kind == Int32(1)
        return _external_field_edge_integral(
            bcp, x[i,j,k], y[i,j,k], z[i,j,k],
            x[i,j+1,k], y[i,j+1,k], z[i,j+1,k],
        ) + _external_field_edge_integral(
            bcp, x[i,j+1,k], y[i,j+1,k], z[i,j+1,k],
            x[i,j+1,k+1], y[i,j+1,k+1], z[i,j+1,k+1],
        ) - _external_field_edge_integral(
            bcp, x[i,j,k+1], y[i,j,k+1], z[i,j,k+1],
            x[i,j+1,k+1], y[i,j+1,k+1], z[i,j+1,k+1],
        ) - _external_field_edge_integral(
            bcp, x[i,j,k], y[i,j,k], z[i,j,k],
            x[i,j,k+1], y[i,j,k+1], z[i,j,k+1],
        )
    elseif face_kind == Int32(2)
        return _external_field_edge_integral(
            bcp, x[i,j,k], y[i,j,k], z[i,j,k],
            x[i,j,k+1], y[i,j,k+1], z[i,j,k+1],
        ) + _external_field_edge_integral(
            bcp, x[i,j,k+1], y[i,j,k+1], z[i,j,k+1],
            x[i+1,j,k+1], y[i+1,j,k+1], z[i+1,j,k+1],
        ) - _external_field_edge_integral(
            bcp, x[i+1,j,k], y[i+1,j,k], z[i+1,j,k],
            x[i+1,j,k+1], y[i+1,j,k+1], z[i+1,j,k+1],
        ) - _external_field_edge_integral(
            bcp, x[i,j,k], y[i,j,k], z[i,j,k],
            x[i+1,j,k], y[i+1,j,k], z[i+1,j,k],
        )
    end
    return _external_field_edge_integral(
        bcp, x[i,j,k], y[i,j,k], z[i,j,k],
        x[i+1,j,k], y[i+1,j,k], z[i+1,j,k],
    ) + _external_field_edge_integral(
        bcp, x[i+1,j,k], y[i+1,j,k], z[i+1,j,k],
        x[i+1,j+1,k], y[i+1,j+1,k], z[i+1,j+1,k],
    ) - _external_field_edge_integral(
        bcp, x[i,j+1,k], y[i,j+1,k], z[i,j+1,k],
        x[i+1,j+1,k], y[i+1,j+1,k], z[i+1,j+1,k],
    ) - _external_field_edge_integral(
        bcp, x[i,j,k], y[i,j,k], z[i,j,k],
        x[i,j+1,k], y[i,j+1,k], z[i,j+1,k],
    )
end

function precompute_finite_solenoid_external_field_cache_kernel!(
    cache, x, y, z,
    rx, ry, rz, nxp, nyp, nzp, nprocs,
    bc_x_lo, bc_x_hi, bc_y_lo, bc_y_hi, bc_z_lo, bc_z_hi,
    bcp_x_lo, bcp_x_hi, bcp_y_lo, bcp_y_hi, bcp_z_lo, bcp_z_hi,
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if i > nxp+2*NG || j > nyp+2*NG || k > nzp+2*NG ||
       i < Int32(1) || j < Int32(1) || k < Int32(1)
        return
    end

    # Match fill_x -> fill_y -> fill_z overwrite order at edges and corners.
    active = false
    bcp = bcp_x_lo
    if rx == Int32(0) && i <= NG &&
       is_prescribed_external_magnetic_field_bc(bc_x_lo)
        active = true
        bcp = bcp_x_lo
    elseif rx == nprocs[1]-Int32(1) && i > nxp+NG &&
           is_prescribed_external_magnetic_field_bc(bc_x_hi)
        active = true
        bcp = bcp_x_hi
    end
    if ry == Int32(0) && j <= NG &&
       is_prescribed_external_magnetic_field_bc(bc_y_lo)
        active = true
        bcp = bcp_y_lo
    elseif ry == nprocs[2]-Int32(1) && j > nyp+NG &&
           is_prescribed_external_magnetic_field_bc(bc_y_hi)
        active = true
        bcp = bcp_y_hi
    end
    if rz == Int32(0) && k <= NG &&
       is_prescribed_external_magnetic_field_bc(bc_z_lo)
        active = true
        bcp = bcp_z_lo
    elseif rz == nprocs[3]-Int32(1) && k > nzp+NG &&
           is_prescribed_external_magnetic_field_bc(bc_z_hi)
        active = true
        bcp = bcp_z_hi
    end

    if active
        center = external_field_cell_center_coordinates(x, y, z, i, j, k)
        Bx, By, Bz = external_magnetic_field_components_from_bc(
            bcp, center[1], center[2], center[3],
        )
        @inbounds begin
            cache[i,j,k,1] = Bx
            cache[i,j,k,2] = By
            cache[i,j,k,3] = Bz
        end
    end
    return
end

@inline function _external_field_face_metric_extent(
    nxp, nyp, nzp, ng, face_kind,
)
    return (
        nxp + Int32(2)*ng + (face_kind == Int32(1) ? Int32(1) : Int32(0)),
        nyp + Int32(2)*ng + (face_kind == Int32(2) ? Int32(1) : Int32(0)),
        nzp + Int32(2)*ng + (face_kind == Int32(3) ? Int32(1) : Int32(0)),
    )
end

@inline function _external_field_boundary_face_active(
    index, ncell, ng, boundary_axis, side, face_kind, include_normal_face,
)
    normal_component = boundary_axis == face_kind
    lower = side == Int32(0)
    if normal_component
        if !include_normal_face
            # The upper physical normal face is at ncell+ng+1.  In
            # ghost-only mode it must remain untouched, just like the lower
            # physical face at ng+1.
            return lower ? index <= ng : index > ncell + ng + Int32(1)
        end
        return lower ? index <= ng + Int32(1) : index >= ncell + ng + Int32(1)
    end
    return lower ? index <= ng : index > ncell + ng
end

# Fill one Cartesian component of the staggered CT face state from the
# analytic external field.  `Bface` stores oriented face flux, so the kernel
# evaluates the field at the face center and projects it with the local CT
# metric before writing the array.
function ct_fill_external_field_face_b_kernel!(
    Bface, Area, normal_x, normal_y, normal_z, x, y, z,
    boundary_axis, side, face_kind,
    nxp, nyp, nzp, bcp, include_normal_face, background_splitting,
    preserve_perturbation, background_face=nothing,
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    ng = Int32(NG)
    metric_n1, metric_n2, metric_n3 = _external_field_face_metric_extent(
        nxp, nyp, nzp, ng, face_kind,
    )
    if i < Int32(1) || j < Int32(1) || k < Int32(1) ||
       i > metric_n1 || j > metric_n2 || k > metric_n3
        return
    end

    boundary_index = boundary_axis == Int32(1) ? i :
                     (boundary_axis == Int32(2) ? j : k)
    boundary_cells = boundary_axis == Int32(1) ? nxp :
                     (boundary_axis == Int32(2) ? nyp : nzp)
    _external_field_boundary_face_active(
        boundary_index, boundary_cells, ng,
        boundary_axis, side, face_kind, include_normal_face,
    ) || return

    if background_splitting
        # B0_face is the authoritative prescribed background field. A free
        # perturbation boundary retains the metric-aware zero-gradient ghost
        # flux prepared by ct_fill_zerograd_face_b! and the evolved physical
        # normal face. Other prescribed-total-field boundaries impose b=0.
        preserve_perturbation && return
        @inbounds Bface[i,j,k] = zero(bcp[BCP_MN_B0])
        return
    end

    # Use the same discrete Stokes construction as CT initialization. The
    # point-value projection differs by O(h^2), which is fatal in low-beta
    # total-energy arithmetic.
    analytic_flux = external_magnetic_face_flux_from_vector_potential(
        bcp, x, y, z, i, j, k, face_kind,
    )
    @inbounds Bface[i,j,k] = analytic_flux
    return
end

