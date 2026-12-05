# =============================================================================
# ξ-direction BCs — GPU kernel
# =============================================================================
# Keep boundary kinds constant in GPU IR. Compiling every _apply_bc! branch
# into one CT kernel exceeds gfx906's signed 16-bit branch displacement.
# Integer inputs remain supported for direct kernel callers and test harnesses.
@inline _structured_boundary_value(::Val{B}) where {B} = B
@inline _structured_boundary_value(b::Integer) = b

@inline function _structured_skip_comm_ghost(i, j, k, nxp, nyp, nzp, skip_comm_faces)
    return (skip_comm_faces[1] && i <= NG) ||
           (skip_comm_faces[2] && i > nxp + NG) ||
           (skip_comm_faces[3] && j <= NG) ||
           (skip_comm_faces[4] && j > nyp + NG) ||
           (skip_comm_faces[5] && k <= NG) ||
           (skip_comm_faces[6] && k > nzp + NG)
end

function fill_x(Q, U, rx, n_x, n_y, n_z, Area, Vol, dt_bc, x, y, z,
                bc_x_lo, bc_x_hi, bcp_x_lo, bcp_x_hi,
                nxp, nyp, nzp, Nprocs_block, tt, dsrfg_params,
                external_field_cache, ghost_layer::Int32=Int32(0),
                skip_comm_faces::NTuple{6,Bool}=(false,false,false,false,false,false),
                clamp_comm_faces::NTuple{6,Bool}=(false,false,false,false,false,false))
    slot = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    slot > Int32(2)*Int32(NG) && return
    ghost_layer > 0 && slot != NG+1-ghost_layer && slot != NG+ghost_layer && return
    i = slot <= NG ? slot : nxp + slot
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if i > nxp+2*NG || j > nyp+2*NG || k > nzp+2*NG || i < 1 || j < 1 || k < 1; return; end
    _structured_skip_comm_ghost(i, j, k, nxp, nyp, nzp, skip_comm_faces) && return

    # ξ- ghost cells
    if rx == 0 && i <= NG
        _apply_bc!(Q, U, i, j, k, bc_x_lo, Int32(1), Int32(0),
                   n_x, n_y, n_z, Area, Vol, dt_bc, x, y, z, nxp, nyp, nzp, bcp_x_lo, tt, dsrfg_params,
                   external_field_cache, clamp_comm_faces[2])
    # ξ+ ghost cells
    elseif rx == Nprocs_block[1]-1 && i > nxp+NG
        _apply_bc!(Q, U, i, j, k, bc_x_hi, Int32(1), Int32(1),
                   n_x, n_y, n_z, Area, Vol, dt_bc, x, y, z, nxp, nyp, nzp, bcp_x_hi, tt, dsrfg_params,
                   external_field_cache, clamp_comm_faces[1])
    end
    return
end

# =============================================================================
# η-direction BCs — GPU kernel
# =============================================================================
function fill_y(Q, U, rx, ry, rz, n_x_j, n_y_j, n_z_j, Area, Vol, dt_bc, x, y, z,
                bc_y_lo, bc_y_hi, bcp_y_lo, bcp_y_hi,
                nxp, nyp, nzp, Nprocs_block, tt, dsrfg_params,
                external_field_cache, ghost_layer::Int32=Int32(0),
                skip_comm_faces::NTuple{6,Bool}=(false,false,false,false,false,false),
                clamp_comm_faces::NTuple{6,Bool}=(false,false,false,false,false,false))
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    slot = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    slot > Int32(2)*Int32(NG) && return
    ghost_layer > 0 && slot != NG+1-ghost_layer && slot != NG+ghost_layer && return
    j = slot <= NG ? slot : nyp + slot
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if i > nxp+2*NG || j > nyp+2*NG || k > nzp+2*NG || i < 1 || j < 1 || k < 1; return; end
    _structured_skip_comm_ghost(i, j, k, nxp, nyp, nzp, skip_comm_faces) && return

    # η- ghost
    if ry == 0 && j <= NG
        _apply_bc!(Q, U, i, j, k, bc_y_lo, Int32(2), Int32(0),
                   n_x_j, n_y_j, n_z_j, Area, Vol, dt_bc, x, y, z, nxp, nyp, nzp, bcp_y_lo, tt, dsrfg_params,
                   external_field_cache, clamp_comm_faces[4])
    # η+ ghost
    elseif ry == Nprocs_block[2]-1 && j > nyp+NG
        _apply_bc!(Q, U, i, j, k, bc_y_hi, Int32(2), Int32(1),
                   n_x_j, n_y_j, n_z_j, Area, Vol, dt_bc, x, y, z, nxp, nyp, nzp, bcp_y_hi, tt, dsrfg_params,
                   external_field_cache, clamp_comm_faces[3])
    end
    return
end

# =============================================================================
# ζ-direction BCs — GPU kernel
# =============================================================================
function fill_z(Q, U, rx, ry, rz, n_x_k, n_y_k, n_z_k, Area, Vol, dt_bc, x, y, z,
                bc_z_lo, bc_z_hi, bcp_z_lo, bcp_z_hi,
                nxp, nyp, nzp, Nprocs_block, tt, dsrfg_params,
                external_field_cache, ghost_layer::Int32=Int32(0),
                skip_comm_faces::NTuple{6,Bool}=(false,false,false,false,false,false),
                clamp_comm_faces::NTuple{6,Bool}=(false,false,false,false,false,false))
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    slot = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    slot > Int32(2)*Int32(NG) && return
    ghost_layer > 0 && slot != NG+1-ghost_layer && slot != NG+ghost_layer && return
    k = slot <= NG ? slot : nzp + slot
    if i > nxp+2*NG || j > nyp+2*NG || k > nzp+2*NG || i < 1 || j < 1 || k < 1; return; end
    _structured_skip_comm_ghost(i, j, k, nxp, nyp, nzp, skip_comm_faces) && return

    # ζ- ghost
    if rz == 0 && k <= NG
        _apply_bc!(Q, U, i, j, k, bc_z_lo, Int32(3), Int32(0),
                   n_x_k, n_y_k, n_z_k, Area, Vol, dt_bc, x, y, z, nxp, nyp, nzp, bcp_z_lo, tt, dsrfg_params,
                   external_field_cache, clamp_comm_faces[6])
    # ζ+ ghost
    elseif rz == Nprocs_block[3]-1 && k > nzp+NG
        _apply_bc!(Q, U, i, j, k, bc_z_hi, Int32(3), Int32(1),
                   n_x_k, n_y_k, n_z_k, Area, Vol, dt_bc, x, y, z, nxp, nyp, nzp, bcp_z_hi, tt, dsrfg_params,
                   external_field_cache, clamp_comm_faces[5])
    end
    return
end

@inline function _ct_is_physical_boundary_type(boundary_type)
    return boundary_type != Int32(BC_INTERBLOCK) &&
           boundary_type != Int32(BC_PERIODIC)
end

@inline function _ct_is_fixed_background_boundary_type(boundary_type)
    return boundary_type == Int32(BC_MHD_EXTERNAL_FIELD) ||
           boundary_type == Int32(BC_MHD_RESERVOIR_INFLOW) ||
           boundary_type == Int32(BC_MHD_PROFILED_INFLOW) ||
           boundary_type == Int32(BC_MHD_FIXED_EXTERNAL_FIELD)
end

@inline function _ct_is_open_background_boundary_type(boundary_type)
    # The composite Mishra inlet/dielectric face prescribes the frozen B0 but
    # the paper gives zero normal gradient for the evolved magnetic field on
    # the dielectric segment.  Its CT face halos already preserve the induced
    # perturbation (external_magnetic_split_preserves_perturbation); the cell
    # ghost consumed by WENO must use the same contract.  Treating this face as
    # fixed previously reset b=0 in Q while face-B retained b, creating a
    # representation jump in every boundary reconstruction stencil.
    return boundary_type == Int32(BC_MHD_OUTFLOW_EXTERNAL_FIELD) ||
           boundary_type == Int32(BC_MHD_AXIS_INLET_DIELECTRIC)
end

@inline function _ct_wall_magnetic_parity(boundary_type)
    if boundary_type == Int32(BC_ISOTHERMAL_WALL) ||
       boundary_type == Int32(BC_ADIABATIC_WALL) ||
       boundary_type == Int32(BC_MHD_WALL) ||
       boundary_type == Int32(BC_SLIP_WALL) ||
       boundary_type == Int32(BC_SYMMETRY) ||
       boundary_type == Int32(BC_DIFFROT_WALL)
        return Int32(1)
    elseif boundary_type == Int32(BC_MHD_INSULATING_WALL)
        return Int32(2)
    end
    return Int32(0)
end

@inline function _ct_reflected_cell_source(index, ncell, ng, lower)
    return lower ? Int32(2)*ng + Int32(1) - index :
                   Int32(2)*(ng + ncell) + Int32(1) - index
end

@inline function _ct_wall_reflection_source(
    index, ncell, ng, lower_parity, upper_parity, face_offset,
)
    source_index = index
    reflection_count = Int32(0)
    last_side = Int32(0)
    while true
        if source_index <= ng && lower_parity != Int32(0)
            source_index = Int32(2)*ng + Int32(1) + face_offset - source_index
            last_side = Int32(0)
        elseif source_index > ng+ncell+face_offset && upper_parity != Int32(0)
            source_index = Int32(2)*(ng+ncell) + Int32(1) + face_offset - source_index
            last_side = Int32(1)
        else
            break
        end
        reflection_count += Int32(1)
    end
    return source_index, reflection_count, last_side
end

@inline function _ct_wall_reflection_map(indices, counts, wall_parities, face_kind)
    mappings = ntuple(Val(3)) do axis
        _ct_wall_reflection_source(
            indices[axis], counts[axis], Int32(NG),
            wall_parities[2axis-1], wall_parities[2axis],
            Int32(axis == face_kind),
        )
    end
    return ntuple(axis -> mappings[axis][1], Val(3)),
           ntuple(axis -> mappings[axis][2], Val(3)),
           ntuple(axis -> mappings[axis][3], Val(3))
end

@inline function _ct_reflect_mapped_wall_field(
    magnetic_x, magnetic_y, magnetic_z, source, reflection_counts, last_sides,
    counts, wall_parities, nxi, nyi, nzi, nxj, nyj, nzj, nxk, nyk, nzk,
)
    wall_tangent_source = ntuple(axis ->
        min(source[axis],counts[axis]+Int32(2)*Int32(NG)), Val(3))
    for axis in 1:3
        side = last_sides[axis]
        for reflection in Int32(1):reflection_counts[axis]
            wall_index = side == Int32(0) ? Int32(NG)+Int32(1) :
                Int32(NG)+counts[axis]+Int32(1)
            wall_i = axis == 1 ? wall_index : wall_tangent_source[1]
            wall_j = axis == 2 ? wall_index : wall_tangent_source[2]
            wall_k = axis == 3 ? wall_index : wall_tangent_source[3]
            normal_x = axis == 1 ? nxi : (axis == 2 ? nxj : nxk)
            normal_y = axis == 1 ? nyi : (axis == 2 ? nyj : nyk)
            normal_z = axis == 1 ? nzi : (axis == 2 ? nzj : nzk)
            @inbounds magnetic_x, magnetic_y, magnetic_z = mhd_reflect_wall_field(
                magnetic_x, magnetic_y, magnetic_z,
                normal_x[wall_i,wall_j,wall_k],
                normal_y[wall_i,wall_j,wall_k],
                normal_z[wall_i,wall_j,wall_k],
                wall_parities[2axis-1+side] == Int32(2),
            )
            side = Int32(1)-side
        end
    end
    return magnetic_x, magnetic_y, magnetic_z
end

# Face-B remains authoritative in CT, but Riemann reconstruction consumes a
# cell-centered physical ghost state. LSQ recovery from the six mirrored faces
# does not, in general, preserve the exact wall parity on mapped meshes. Close
# that derived cache explicitly after the final face transaction.
function finalize_ct_wall_ghost_magnetic_kernel!(
    Q, rx, ry, rz,
    bc_x_lo, bc_x_hi, bc_y_lo, bc_y_hi, bc_z_lo, bc_z_hi,
    nxp, nyp, nzp, Nprocs_block,
    nxi, nyi, nzi, nxj, nyj, nzj, nxk, nyk, nzk,
    comm_faces=(false, false, false, false, false, false),
)
    i = (blockIdx().x - Int32(1))*blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1))*blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1))*blockDim().z + threadIdx().z
    ng = Int32(NG)
    if i > nxp + Int32(2)*ng || j > nyp + Int32(2)*ng ||
       k > nzp + Int32(2)*ng
        return
    end
    comm =
        (comm_faces[1] && i <= ng) ||
        (comm_faces[2] && i > nxp + ng) ||
        (comm_faces[3] && j <= ng) ||
        (comm_faces[4] && j > nyp + ng) ||
        (comm_faces[5] && k <= ng) ||
        (comm_faces[6] && k > nzp + ng)
    comm && return

    wall_parities = (
        rx == 0 ? _ct_wall_magnetic_parity(bc_x_lo) : Int32(0),
        rx == Nprocs_block[1]-1 ? _ct_wall_magnetic_parity(bc_x_hi) : Int32(0),
        ry == 0 ? _ct_wall_magnetic_parity(bc_y_lo) : Int32(0),
        ry == Nprocs_block[2]-1 ? _ct_wall_magnetic_parity(bc_y_hi) : Int32(0),
        rz == 0 ? _ct_wall_magnetic_parity(bc_z_lo) : Int32(0),
        rz == Nprocs_block[3]-1 ? _ct_wall_magnetic_parity(bc_z_hi) : Int32(0),
    )
    counts = (nxp, nyp, nzp)
    source, reflection_counts, last_sides = _ct_wall_reflection_map(
        (i,j,k), counts, wall_parities, Int32(0),
    )
    all(iszero, reflection_counts) && return
    @inbounds begin
        magnetic_x, magnetic_y, magnetic_z = _ct_reflect_mapped_wall_field(
            Q[source...,QBX], Q[source...,QBY], Q[source...,QBZ],
            source, reflection_counts, last_sides, counts, wall_parities,
            nxi, nyi, nzi, nxj, nyj, nzj, nxk, nyk, nzk,
        )
        Q[i,j,k,QBX] = magnetic_x
        Q[i,j,k,QBY] = magnetic_y
        Q[i,j,k,QBZ] = magnetic_z
        Q[i,j,k,QPSI] = zero(FT)
    end
    return
end

function finalize_structured_ct_wall_ghost_magnetic!(
    Q, rx, ry, rz, block_id, nxp, nyp, nzp, Nprocs_block,
    face_bc, bc_params,
    nxi, nyi, nzi, nxj, nyj, nzj, nxk, nyk, nzk;
    comm_faces=(false, false, false, false, false, false),
)
    boundary_types, _ = _structured_face_boundary_data(
        face_bc, bc_params, block_id,
    )
    nb = (
        cld(nxp+2*NG, nthreads[1]), cld(nyp+2*NG, nthreads[2]),
        cld(nzp+2*NG, nthreads[3]),
    )
    @gpu_launch threads=nthreads blocks=nb finalize_ct_wall_ghost_magnetic_kernel!(
        Q, rx, ry, rz, boundary_types...,
        Int32(nxp), Int32(nyp), Int32(nzp), Nprocs_block,
        nxi, nyi, nzi, nxj, nyj, nzj, nxk, nyk, nzk,
        comm_faces,
    )
    return nothing
end

# Physical boundary kernels construct gas states before staggered face-B halos
# are final. Close U[5] only after Q[B] has been recovered from that face field.
# Interface and MPI ghosts retain the conservative value received from peers.
# Pass 1: finalize ghost cell magnetic fields in Q from background_cell and
# active perturbation before Pass 2 computes POINT6 energy across 5x5x5 stencils.
function finalize_ct_physical_ghost_magnetic_kernel!(
    Q, rx, ry, rz,
    bc_x_lo, bc_x_hi, bc_y_lo, bc_y_hi, bc_z_lo, bc_z_hi,
    nxp, nyp, nzp, Nprocs_block, background_cell,
    comm_faces=(false, false, false, false, false, false),
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    ng = Int32(NG)
    if i > nxp + ng + ng || j > nyp + ng + ng || k > nzp + ng + ng
        return
    end

    physical_x_lo = rx == 0 && i <= ng &&
                    _ct_is_physical_boundary_type(bc_x_lo)
    physical_x_hi = rx == Nprocs_block[1]-1 && i > nxp+ng &&
                    _ct_is_physical_boundary_type(bc_x_hi)
    physical_y_lo = ry == 0 && j <= ng &&
                    _ct_is_physical_boundary_type(bc_y_lo)
    physical_y_hi = ry == Nprocs_block[2]-1 && j > nyp+ng &&
                    _ct_is_physical_boundary_type(bc_y_hi)
    physical_z_lo = rz == 0 && k <= ng &&
                    _ct_is_physical_boundary_type(bc_z_lo)
    physical_z_hi = rz == Nprocs_block[3]-1 && k > nzp+ng &&
                    _ct_is_physical_boundary_type(bc_z_hi)
    physical_x = physical_x_lo || physical_x_hi
    physical_y = physical_y_lo || physical_y_hi
    physical_z = physical_z_lo || physical_z_hi
    comm =
        (comm_faces[1] && i <= ng) ||
        (comm_faces[2] && i > nxp + ng) ||
        (comm_faces[3] && j <= ng) ||
        (comm_faces[4] && j > nyp + ng) ||
        (comm_faces[5] && k <= ng) ||
        (comm_faces[6] && k > nzp + ng)
    (!(physical_x || physical_y || physical_z) || comm) && return

    wall_ghost =
        (physical_x_lo && _ct_wall_magnetic_parity(bc_x_lo) != Int32(0)) ||
        (physical_x_hi && _ct_wall_magnetic_parity(bc_x_hi) != Int32(0)) ||
        (physical_y_lo && _ct_wall_magnetic_parity(bc_y_lo) != Int32(0)) ||
        (physical_y_hi && _ct_wall_magnetic_parity(bc_y_hi) != Int32(0)) ||
        (physical_z_lo && _ct_wall_magnetic_parity(bc_z_lo) != Int32(0)) ||
        (physical_z_hi && _ct_wall_magnetic_parity(bc_z_hi) != Int32(0))
    wall_ghost && return

    fixed_background =
        (physical_x_lo && _ct_is_fixed_background_boundary_type(bc_x_lo)) ||
        (physical_x_hi && _ct_is_fixed_background_boundary_type(bc_x_hi)) ||
        (physical_y_lo && _ct_is_fixed_background_boundary_type(bc_y_lo)) ||
        (physical_y_hi && _ct_is_fixed_background_boundary_type(bc_y_hi)) ||
        (physical_z_lo && _ct_is_fixed_background_boundary_type(bc_z_lo)) ||
        (physical_z_hi && _ct_is_fixed_background_boundary_type(bc_z_hi))
    open_background =
        (physical_x_lo && _ct_is_open_background_boundary_type(bc_x_lo)) ||
        (physical_x_hi && _ct_is_open_background_boundary_type(bc_x_hi)) ||
        (physical_y_lo && _ct_is_open_background_boundary_type(bc_y_lo)) ||
        (physical_y_hi && _ct_is_open_background_boundary_type(bc_y_hi)) ||
        (physical_z_lo && _ct_is_open_background_boundary_type(bc_z_lo)) ||
        (physical_z_hi && _ct_is_open_background_boundary_type(bc_z_hi))

    if fixed_background || open_background
        perturbation_x = zero(FT)
        perturbation_y = zero(FT)
        perturbation_z = zero(FT)
        if open_background && !fixed_background
            source_i = physical_x_lo ? ng + Int32(1) :
                       (physical_x_hi ? nxp + ng : i)
            source_j = physical_y_lo ? ng + Int32(1) :
                       (physical_y_hi ? nyp + ng : j)
            source_k = physical_z_lo ? ng + Int32(1) :
                       (physical_z_hi ? nzp + ng : k)
            # Boundary-only cache read: with canonical R_p ON, Q[B] and
            # B0_cell share the same operator, so this equals R_p(phi).
            # It is used solely to construct open/fixed ghost Q[B], not as
            # an independent thermodynamic or energy representation.
            @inbounds begin
                perturbation_x = Q[source_i,source_j,source_k,QBX] -
                                 background_cell[source_i,source_j,source_k,1]
                perturbation_y = Q[source_i,source_j,source_k,QBY] -
                                 background_cell[source_i,source_j,source_k,2]
                perturbation_z = Q[source_i,source_j,source_k,QBZ] -
                                 background_cell[source_i,source_j,source_k,3]
            end
        end
        @inbounds begin
            Q[i,j,k,QBX] = background_cell[i,j,k,1] + perturbation_x
            Q[i,j,k,QBY] = background_cell[i,j,k,2] + perturbation_y
            Q[i,j,k,QBZ] = background_cell[i,j,k,3] + perturbation_z
            Q[i,j,k,QPSI] = zero(FT)
        end
    end
    return
end

# Pass 2: close U[5] from finalized Q across physical ghosts without inter-block RAW races.
function finalize_ct_physical_ghost_energy_kernel!(
    U, Q, rx, ry, rz,
    bc_x_lo, bc_x_hi, bc_y_lo, bc_y_hi, bc_z_lo, bc_z_hi,
    nxp, nyp, nzp, Nprocs_block,
    comm_faces=(false, false, false, false, false, false),
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    ng = Int32(NG)
    if i > nxp + ng + ng || j > nyp + ng + ng || k > nzp + ng + ng
        return
    end

    physical_x_lo = rx == 0 && i <= ng &&
                    _ct_is_physical_boundary_type(bc_x_lo)
    physical_x_hi = rx == Nprocs_block[1]-1 && i > nxp+ng &&
                    _ct_is_physical_boundary_type(bc_x_hi)
    physical_y_lo = ry == 0 && j <= ng &&
                    _ct_is_physical_boundary_type(bc_y_lo)
    physical_y_hi = ry == Nprocs_block[2]-1 && j > nyp+ng &&
                    _ct_is_physical_boundary_type(bc_y_hi)
    physical_z_lo = rz == 0 && k <= ng &&
                    _ct_is_physical_boundary_type(bc_z_lo)
    physical_z_hi = rz == Nprocs_block[3]-1 && k > nzp+ng &&
                    _ct_is_physical_boundary_type(bc_z_hi)
    physical_x = physical_x_lo || physical_x_hi
    physical_y = physical_y_lo || physical_y_hi
    physical_z = physical_z_lo || physical_z_hi
    comm =
        (comm_faces[1] && i <= ng) ||
        (comm_faces[2] && i > nxp + ng) ||
        (comm_faces[3] && j <= ng) ||
        (comm_faces[4] && j > nyp + ng) ||
        (comm_faces[5] && k <= ng) ||
        (comm_faces[6] && k > nzp + ng)
    (!(physical_x || physical_y || physical_z) || comm) && return

    @static if @isdefined(ct_primitive_recovery) &&
               @isdefined(CT_PRIMITIVE_POINT6) &&
               ct_primitive_recovery == CT_PRIMITIVE_POINT6
        total_i = nxp + ng + ng
        total_j = nyp + ng + ng
        total_k = nzp + ng + ng
        if i >= Int32(3) && i <= total_i-Int32(2) &&
           j >= Int32(3) && j <= total_j-Int32(2) &&
           k >= Int32(3) && k <= total_k-Int32(2)
            @inbounds U[i,j,k,5] = ct_point6_primitive_energy_to_average(
                Q, i, j, k, FT(γ),
            )
        else
            @inbounds U[i,j,k,5] = mhd_energy_density_from_primitive(
                Q[i,j,k,1], Q[i,j,k,2], Q[i,j,k,3], Q[i,j,k,4],
                Q[i,j,k,5], Q[i,j,k,QBX], Q[i,j,k,QBY], Q[i,j,k,QBZ],
            )
        end
    else
        @inbounds U[i,j,k,5] = mhd_energy_density_from_primitive(
            Q[i,j,k,1], Q[i,j,k,2], Q[i,j,k,3], Q[i,j,k,4],
            Q[i,j,k,5], Q[i,j,k,QBX], Q[i,j,k,QBY], Q[i,j,k,QBZ],
        )
    end
    return
end

@inline function _structured_face_ownership_masks(bid, b, Block_Nprocs, face_bc)
    coords = (Int(b.rx), Int(b.ry), Int(b.rz))
    dims = Tuple(Int.(Block_Nprocs[bid + 1]))
    physical_faces = ntuple(Val(6)) do face_id
        axis = fld(face_id + 1, 2)
        owns_side = isodd(face_id) ? coords[axis] == 0 : coords[axis] == dims[axis] - 1
        bc = Int32(get(face_bc, (bid, face_id), BC_INTERBLOCK))
        owns_side && _ct_is_physical_boundary_type(bc)
    end
    local_periodic_faces = ntuple(Val(6)) do face_id
        axis = fld(face_id + 1, 2)
        bc = Int32(get(face_bc, (bid, face_id), BC_INTERBLOCK))
        dims[axis] == 1 && bc == Int32(BC_PERIODIC)
    end
    comm_faces = ntuple(Val(6)) do face_id
        !physical_faces[face_id] && !local_periodic_faces[face_id]
    end
    return physical_faces, comm_faces, local_periodic_faces
end

function finalize_structured_ct_physical_ghost_magnetic!(
    Q, rx, ry, rz, block_id, nxp, nyp, nzp, Nprocs_block,
    face_bc, bc_params, background_cell;
    comm_faces=(false, false, false, false, false, false),
)
    boundary_types, _ = _structured_face_boundary_data(
        face_bc, bc_params, block_id,
    )
    nb = (
        cld(nxp+2*NG, nthreads[1]), cld(nyp+2*NG, nthreads[2]),
        cld(nzp+2*NG, nthreads[3]),
    )
    @gpu_launch threads=nthreads blocks=nb finalize_ct_physical_ghost_magnetic_kernel!(
        Q, rx, ry, rz, boundary_types...,
        Int32(nxp), Int32(nyp), Int32(nzp), Nprocs_block,
        background_cell, comm_faces,
    )
    return nothing
end

function finalize_structured_ct_physical_ghost_energy!(
    U, Q, rx, ry, rz, block_id, nxp, nyp, nzp, Nprocs_block,
    face_bc, bc_params;
    background_cell=nothing,
    comm_faces=(false, false, false, false, false, false),
)
    boundary_types, _ = _structured_face_boundary_data(
        face_bc, bc_params, block_id,
    )
    nb = (
        cld(nxp+2*NG, nthreads[1]), cld(nyp+2*NG, nthreads[2]),
        cld(nzp+2*NG, nthreads[3]),
    )
    if background_cell !== nothing
        @gpu_launch threads=nthreads blocks=nb finalize_ct_physical_ghost_magnetic_kernel!(
            Q, rx, ry, rz, boundary_types...,
            Int32(nxp), Int32(nyp), Int32(nzp), Nprocs_block,
            background_cell, comm_faces,
        )
    end
    @gpu_launch threads=nthreads blocks=nb finalize_ct_physical_ghost_energy_kernel!(
        U, Q, rx, ry, rz, boundary_types...,
        Int32(nxp), Int32(nyp), Int32(nzp), Nprocs_block,
        comm_faces,
    )
    return nothing
end

# =============================================================================
# Structured ghost-cell launch orchestration
# =============================================================================
function _structured_face_boundary_data(face_bc,bc_params,block_id)
    boundary_types=ntuple(6) do face_id
        Int32(get(face_bc,(block_id,face_id),BC_INTERBLOCK))
    end
    empty_parameters=ntuple(_ -> zero(FT),Val(N_BC_PARAMS))
    boundary_parameters=ntuple(6) do face_id
        get(bc_params,(block_id,face_id),empty_parameters)
    end
    return boundary_types,boundary_parameters
end

@inline function _structured_axis_has_physical_boundary(rank, nranks, bc_lo, bc_hi)
    return (rank == 0 && _ct_is_physical_boundary_type(bc_lo)) ||
           (rank == nranks - 1 && _ct_is_physical_boundary_type(bc_hi))
end

function fill_structured_ghost_cells!(Q, U, rx, ry, rz,
                   n_x_i, n_y_i, n_z_i,
                   n_x_j, n_y_j, n_z_j,
                   n_x_k, n_y_k, n_z_k,
                   Area_i, Area_j, Area_k, Vol, dt_bc,
                   x, y, z, block_id, nxp, nyp, nzp, Nprocs_block, tt, face_bc, bc_params,
                   dsrfg_params, external_field_cache=nothing;
                   skip_comm_faces::NTuple{6,Bool}=ntuple(_ -> false, Val(6)),
                   clamp_comm_faces::NTuple{6,Bool}=ntuple(_ -> false, Val(6)))
    # Launch only the two ghost bands normal to each boundary. Tangential
    # extents retain the entire shell for the ordered edge/corner completion.
    nb_x = (cld(2*NG, nthreads[1]), cld(nyp+2*NG, nthreads[2]), cld(nzp+2*NG, nthreads[3]))
    nb_y = (cld(nxp+2*NG, nthreads[1]), cld(2*NG, nthreads[2]), cld(nzp+2*NG, nthreads[3]))
    nb_z = (cld(nxp+2*NG, nthreads[1]), cld(nyp+2*NG, nthreads[2]), cld(2*NG, nthreads[3]))

    boundary_types,boundary_parameters=
        _structured_face_boundary_data(face_bc,bc_params,block_id)
    bc_x_lo,bc_x_hi,bc_y_lo,bc_y_hi,bc_z_lo,bc_z_hi=boundary_types
    bcp_x_lo,bcp_x_hi,bcp_y_lo,bcp_y_hi,bcp_z_lo,bcp_z_hi=boundary_parameters

    ran_x = _structured_axis_has_physical_boundary(rx,Nprocs_block[1],bc_x_lo,bc_x_hi)
    ran_y = _structured_axis_has_physical_boundary(ry,Nprocs_block[2],bc_y_lo,bc_y_hi)
    ran_z = _structured_axis_has_physical_boundary(rz,Nprocs_block[3],bc_z_lo,bc_z_hi)

    if ran_x
        for ghost_layer in (nxp < NG ? (1:NG) : (0:0))
            @gpu_launch threads=nthreads blocks=nb_x fill_x(Q, U, rx, n_x_i, n_y_i, n_z_i,
                Area_i, Vol, dt_bc, x, y, z, Val(bc_x_lo), Val(bc_x_hi), bcp_x_lo, bcp_x_hi, nxp, nyp, nzp, Nprocs_block, tt, dsrfg_params,
                external_field_cache, Int32(ghost_layer), skip_comm_faces, clamp_comm_faces)
            ghost_layer > 0 && gpu_sync()
        end
    end
    # Edge/corner ghosts are completed directionally: fill_y reads x-ghost
    # owners and fill_z reads the completed x-y shell.  Kernel launches are
    # asynchronous on GPU backends, so make those data dependencies explicit.
    if ran_x && ran_y
        gpu_sync()
    end
    if ran_y
        for ghost_layer in (nyp < NG ? (1:NG) : (0:0))
            @gpu_launch threads=nthreads blocks=nb_y fill_y(Q, U, rx, ry, rz, n_x_j, n_y_j, n_z_j,
                Area_j, Vol, dt_bc, x, y, z, Val(bc_y_lo), Val(bc_y_hi), bcp_y_lo, bcp_y_hi, nxp, nyp, nzp, Nprocs_block, tt, dsrfg_params,
                external_field_cache, Int32(ghost_layer), skip_comm_faces, clamp_comm_faces)
            ghost_layer > 0 && gpu_sync()
        end
    end
    if (ran_x || ran_y) && ran_z
        gpu_sync()
    end
    if ran_z
        for ghost_layer in (nzp < NG ? (1:NG) : (0:0))
            @gpu_launch threads=nthreads blocks=nb_z fill_z(Q, U, rx, ry, rz, n_x_k, n_y_k, n_z_k,
                Area_k, Vol, dt_bc, x, y, z, Val(bc_z_lo), Val(bc_z_hi), bcp_z_lo, bcp_z_hi, nxp, nyp, nzp, Nprocs_block, tt, dsrfg_params,
                external_field_cache, Int32(ghost_layer), skip_comm_faces, clamp_comm_faces)
            ghost_layer > 0 && gpu_sync()
        end
    end
    return nothing
end
