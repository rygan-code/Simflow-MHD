# unstructured_mesh.jl — Unstructured mesh data structure and I/O
# Part of the second-order unstructured FVM branch (OpenFOAM-style)
#
# Shared infrastructure (must be included BEFORE this file):
#   gpu_backend.jl  (GPUArray, @gpu_launch, gpu_zeros, etc.)
#   boundary_types.jl     (BC_INTERBLOCK, BC_SYMMETRY, ...)
#   case-module physics constants      (FT, Ncons, Nprim, γ, Rg, Tw, ...)
#
# This file defines:
#   - UnstructBlock: cell-major unstructured mesh container
#   - load_unstruct_block: read OpenFOAM mesh (points/faces/owner/neighbour/boundary)
#   - gen_cartesian_unstruct: generate simple Cartesian unstructured mesh (for testing)
#   - build_csr: build cell→face and cell→neighbor CSR connectivity

using HDF5
using StaticArrays

function _checked_int32_vec(values::Vector{Int32})
    return values
end

function _checked_int32_vec(values::AbstractVector{<:Integer})
    min_i32 = Int(typemin(Int32))
    max_i32 = Int(typemax(Int32))
    out = Vector{Int32}(undef, length(values))
    @inbounds for idx in eachindex(values)
        value = Int(values[idx])
        min_i32 <= value <= max_i32 ||
            throw(OverflowError("unstructured index $value exceeds Int32 bounds"))
        out[idx] = Int32(value)
    end
    return out
end

@inline _to_gpu_int32(x::GPUArray{Int32,1}) = x
@inline function _to_gpu_int32(x::AbstractVector{<:Integer})
    host = x isa Array ? x : Array(x)
    return GPUArray(_checked_int32_vec(host))
end

mutable struct UnstructCTData
    nedge::Int
    edge_node_start::GPUArray{Int32,1}
    edge_node_end::GPUArray{Int32,1}
    edge_tx::GPUArray{FT,1}
    edge_ty::GPUArray{FT,1}
    edge_tz::GPUArray{FT,1}
    edge_length::GPUArray{FT,1}
    face_edge_offset::GPUArray{Int32,1}
    face_edge_list::GPUArray{Int32,1}
    face_edge_sign::GPUArray{Int8,1}
    edge_face_offset::GPUArray{Int32,1}
    edge_face_list::GPUArray{Int32,1}
    edge_cell_offset::GPUArray{Int32,1}
    edge_cell_list::GPUArray{Int32,1}
    phi_faces::GPUArray{FT,1}
    phi_backup::GPUArray{FT,1}
    edge_emf::GPUArray{FT,1}
    periodic_edge_group_offset::GPUArray{Int32,1}
    periodic_edge_group_list::GPUArray{Int32,1}
    periodic_edge_group_sign::GPUArray{Int8,1}

    function UnstructCTData(
        nedge::Int,
        edge_node_start::GPUArray{Int32,1}, edge_node_end::GPUArray{Int32,1},
        edge_tx::GPUArray{FT,1}, edge_ty::GPUArray{FT,1}, edge_tz::GPUArray{FT,1},
        edge_length::GPUArray{FT,1},
        face_edge_offset::GPUArray{Int32,1}, face_edge_list::GPUArray{Int32,1},
        face_edge_sign::GPUArray{Int8,1},
        edge_face_offset::GPUArray{Int32,1}, edge_face_list::GPUArray{Int32,1},
        edge_cell_offset::GPUArray{Int32,1}, edge_cell_list::GPUArray{Int32,1},
        phi_faces::GPUArray{FT,1}, phi_backup::GPUArray{FT,1}, edge_emf::GPUArray{FT,1},
        periodic_edge_group_offset::GPUArray{Int32,1},
        periodic_edge_group_list::GPUArray{Int32,1},
        periodic_edge_group_sign::GPUArray{Int8,1},
    )
        return new(
            nedge, edge_node_start, edge_node_end, edge_tx, edge_ty, edge_tz, edge_length,
            face_edge_offset, face_edge_list, face_edge_sign,
            edge_face_offset, edge_face_list, edge_cell_offset, edge_cell_list,
            phi_faces, phi_backup, edge_emf,
            periodic_edge_group_offset, periodic_edge_group_list, periodic_edge_group_sign,
        )
    end
end

function UnstructCTData(
    nedge, edge_node_start, edge_node_end, edge_tx, edge_ty, edge_tz, edge_length,
    face_edge_offset, face_edge_list, face_edge_sign,
    edge_face_offset, edge_face_list, edge_cell_offset, edge_cell_list,
    phi_faces, phi_backup, edge_emf,
    periodic_edge_group_offset, periodic_edge_group_list, periodic_edge_group_sign,
)
    idx_fields = (edge_node_start, edge_node_end, face_edge_offset, face_edge_list,
                  edge_face_offset, edge_face_list, edge_cell_offset, edge_cell_list,
                  periodic_edge_group_offset, periodic_edge_group_list)
    if all(x -> x isa GPUArray{Int32,1}, idx_fields)
        throw(MethodError(UnstructCTData, (
            nedge, edge_node_start, edge_node_end, edge_tx, edge_ty, edge_tz, edge_length,
            face_edge_offset, face_edge_list, face_edge_sign,
            edge_face_offset, edge_face_list, edge_cell_offset, edge_cell_list,
            phi_faces, phi_backup, edge_emf,
            periodic_edge_group_offset, periodic_edge_group_list, periodic_edge_group_sign,
        )))
    end
    return UnstructCTData(
        Int(nedge),
        _to_gpu_int32(edge_node_start), _to_gpu_int32(edge_node_end),
        edge_tx, edge_ty, edge_tz, edge_length,
        _to_gpu_int32(face_edge_offset), _to_gpu_int32(face_edge_list), face_edge_sign,
        _to_gpu_int32(edge_face_offset), _to_gpu_int32(edge_face_list),
        _to_gpu_int32(edge_cell_offset), _to_gpu_int32(edge_cell_list),
        phi_faces, phi_backup, edge_emf,
        _to_gpu_int32(periodic_edge_group_offset),
        _to_gpu_int32(periodic_edge_group_list),
        periodic_edge_group_sign,
    )
end

struct UnstructCTMPISegment
    neighbor::Int
    faces::Vector{Int}
    face_signs::Vector{Int8}
    edges::Vector{Int}
    edge_signs::Vector{Int8}
end

struct UnstructCTMPIRoute
    peer::Int
    send_indices::GPUArray{Int,1}
    send_signs::GPUArray{Int8,1}
    recv_indices::GPUArray{Int,1}
    recv_signs::GPUArray{Int8,1}
    send_device::GPUArray{FT,1}
    recv_device::GPUArray{FT,1}
    send_host::Vector{FT}
    recv_host::Vector{FT}
end

# Same-stage scalar face contributions travel directly to the shared-edge owner.
# The fixed setup plan selects one contributor per global incident face.
struct UnstructCTIdealContributionRoute
    peer::Int
    send_faces::GPUArray{Int,1}
    send_edges::GPUArray{Int,1}
    send_signs::GPUArray{Int8,1}
    send_slots::GPUArray{Int,1}
    recv_slots::GPUArray{Int,1}
    send_device::GPUArray{FT,1}
    recv_device::GPUArray{FT,1}
    send_host::Vector{FT}
    recv_host::Vector{FT}
end

struct UnstructCTIdealContributionPlan
    routes::Vector{UnstructCTIdealContributionRoute}
    local_faces::GPUArray{Int,1}
    local_edges::GPUArray{Int,1}
    local_signs::GPUArray{Int8,1}
    local_slots::GPUArray{Int,1}
    owner_edges::GPUArray{Int,1}
    owner_signs::GPUArray{Int8,1}
    owner_offsets::GPUArray{Int,1}
    contributions::GPUArray{FT,1}
    owner_base::GPUArray{FT,1}
    periodic_publish::Bool
end

mutable struct UnstructCTMPIPlan{R,C}
    segments::Vector{UnstructCTMPISegment}
    edge_routes::Vector{UnstructCTMPIRoute}
    face_routes::Vector{UnstructCTMPIRoute}
    requests::R
    ideal_contributions::Union{UnstructCTIdealContributionPlan,Nothing}
    # Borrowed exact communicator object: peer/owner indices use its rank space.
    communicator::C
    resistive_buffers::Any
    periodic_edge_plan::Any
end

# Cached plans require an explicit communicator binding.
UnstructCTMPIPlan(segments,edge_routes,face_routes,requests,ideal_contributions,communicator) =
    UnstructCTMPIPlan(segments,edge_routes,face_routes,requests,ideal_contributions,communicator,nothing,nothing)
UnstructCTMPIPlan(segments,edge_routes,face_routes,requests,ideal_contributions,communicator,resistive_buffers) =
    UnstructCTMPIPlan(segments,edge_routes,face_routes,requests,ideal_contributions,communicator,resistive_buffers,nothing)

"""Host-side ownership and global-index metadata for a partitioned mesh."""
struct UnstructPartitionMetadata
    rank::Int
    nparts::Int
    cell_global_ids::Vector{Int64}
    face_global_ids::Vector{Int64}
    node_global_ids::Vector{Int64}
    mpi_ghost_count::Int
    mpi_send_global_ids::Vector{Int64}
    mpi_recv_global_ids::Vector{Int64}
    mpi_face_offsets::Vector{Int}
    mpi_face_list::Vector{Int}
    mpi_face_keys::Vector{Int64}
    mpi_face_signs::Vector{Int8}
end

# ═════════════════════════════════════════════════════════════
# UnstructBlock data structure
# ═════════════════════════════════════════════════════════════
# Cell-major layout: Q[cell, var], U[cell, var]
# CSR connectivity: cell_face_offset[cell] .. cell_face_offset[cell+1]-1
#
# Indexing convention:
#   Internal cells:   1 .. ncell
#   Ghost cells:      ncell+1 .. ncell+nghost
#   Total cells:      ncell_tot = ncell + nghost
#   Faces:            1 .. nface (all local faces; partition order may interleave types)
#   face_L[f] = owner cell,  face_R[f] = neighbour cell (or ghost for boundary)

mutable struct UnstructBlock
    id::Int
    ncell::Int                          # internal cell count
    nface::Int                          # total face count (internal + boundary)
    nnode::Int
    nghost::Int                         # ghost cell count
    ncell_tot::Int                      # ncell + nghost

    # ── State variables (cell-major, includes ghost) ──
    Q::GPUArray{FT,2}                   # (ncell_tot, Nprim)  primitive
    U::GPUArray{FT,2}                   # (ncell_tot, Ncons)  conservative
    Un::GPUArray{FT,2}                  # (ncell_tot, Ncons)  RK backup
    dt_arr::GPUArray{FT,1}              # (ncell,) per-cell dt (temp, not Un!)
    grad::GPUArray{FT,3}               # (ncell_tot, Nprim, 3)  LSQ gradient
    reconstruction_limiter::GPUArray{FT,2} # (ncell_tot, Nprim)
    Fv_faces::GPUArray{FT,2}            # (nface, Ncons) viscous flux times area
    F_faces::GPUArray{FT,2}            # (nface, Ncons)  face fluxes (× area)

    # ── Geometry ──
    cell_vol::GPUArray{FT,1}            # (ncell_tot,) cell volume
    cell_cx::GPUArray{FT,1}             # (ncell_tot,) cell center x
    cell_cy::GPUArray{FT,1}
    cell_cz::GPUArray{FT,1}
    face_area::GPUArray{FT,1}           # (nface,) face area
    face_nx::GPUArray{FT,1}             # (nface,) face normal x (L→R)
    face_ny::GPUArray{FT,1}
    face_nz::GPUArray{FT,1}
    face_cx::GPUArray{FT,1}             # (nface,) face center x
    face_cy::GPUArray{FT,1}
    face_cz::GPUArray{FT,1}

    # ── Topology (CSR) ──
    face_L::GPUArray{Int32,1}           # (nface,) left/owner cell index
    face_R::GPUArray{Int32,1}           # (nface,) right/neighbour cell index (ghost for bnd)
    cell_face_offset::GPUArray{Int32,1} # (ncell_tot+1,) CSR offsets for cell→face
    cell_face_list::GPUArray{Int32,1}   # (total_entries,) face indices per cell
    cell_face_sign::GPUArray{Int8,1}    # (total_entries,) +1 or -1 sign per face

    # ── LSQ gradient connectivity (cell→neighbor) ──
    cn_offset::GPUArray{Int32,1}        # (ncell_tot+1,) CSR offsets
    cn_list::GPUArray{Int32,1}          # neighbor cell indices
    cn_dx::GPUArray{FT,1}              # (n_entries,) Δx to neighbor
    cn_dy::GPUArray{FT,1}
    cn_dz::GPUArray{FT,1}
    cn_w::GPUArray{FT,1}               # (n_entries,) LSQ weight = 1/|Δr|²

    # ── Boundary ──
    face_bc_id::GPUArray{Int32,1}       # (nface,) BC type ID (0=internal)
    face_bc_params::GPUArray{FT,2}      # (nface, N_BC_PARAMS)
    periodic_ghost_cells::GPUArray{Int32,1}
    periodic_source_cells::GPUArray{Int32,1}
    periodic_face_primary::GPUArray{Int32,1}
    periodic_face_partner::GPUArray{Int32,1}

    # ── Node data (for VTK output) ──
    node_x::GPUArray{FT,1}
    node_y::GPUArray{FT,1}
    node_z::GPUArray{FT,1}
    face_node_offset::GPUArray{Int32,1} # (nface+1,) CSR offsets
    face_node_list::GPUArray{Int32,1}   # node indices per face
    n_face_nodes::Int                   # total entries in face_node_list
    ct::Union{Nothing,UnstructCTData}   # edge topology and face magnetic fluxes
    ct_mpi_plan::Union{Nothing,UnstructCTMPIPlan}
    partition::Union{Nothing,UnstructPartitionMetadata}

    # ── MPI buffers (partition boundaries) ──
    mpi_neighbors::Vector{Int}           # peer ranks, one entry per exchange segment
    mpi_send_offsets::Vector{Int}        # 1-based offsets into mpi_send_list
    mpi_recv_offsets::Vector{Int}        # 1-based offsets into mpi_recv_list
    mpi_send_list::Vector{Int}          # cell indices to send to neighbors
    mpi_recv_list::Vector{Int}          # ghost cell indices to receive
    mpi_send_list_d::GPUArray{Int32,1}   # device copy used by GPU halo kernels
    mpi_recv_list_d::GPUArray{Int32,1}   # device copy used by GPU halo kernels
    sbuf_h::Vector{FT}                  # host send buffer
    rbuf_h::Vector{FT}                  # host recv buffer
    sbuf_d::GPUArray{FT,1}             # device send buffer
    rbuf_d::GPUArray{FT,1}             # device recv buffer

    # ── Launch config ──
    nb_cell::Int                        # GPU grid size for cell kernels
    nb_face::Int                        # GPU grid size for face kernels
    nthreads_cell::Int                  # threads per block for cell kernels
    nthreads_face::Int                  # threads per block for face kernels

    # ── Preallocated positivity diagnostics ──
    positivity_count::GPUArray{Int32,1}

    function UnstructBlock(
        id::Int, ncell::Int, nface::Int, nnode::Int, nghost::Int, ncell_tot::Int,
        Q::GPUArray{FT,2}, U::GPUArray{FT,2}, Un::GPUArray{FT,2}, dt_arr::GPUArray{FT,1},
        grad::GPUArray{FT,3}, reconstruction_limiter::GPUArray{FT,2},
        Fv_faces::GPUArray{FT,2}, F_faces::GPUArray{FT,2},
        cell_vol::GPUArray{FT,1}, cell_cx::GPUArray{FT,1}, cell_cy::GPUArray{FT,1}, cell_cz::GPUArray{FT,1},
        face_area::GPUArray{FT,1}, face_nx::GPUArray{FT,1}, face_ny::GPUArray{FT,1}, face_nz::GPUArray{FT,1},
        face_cx::GPUArray{FT,1}, face_cy::GPUArray{FT,1}, face_cz::GPUArray{FT,1},
        face_L::GPUArray{Int32,1}, face_R::GPUArray{Int32,1},
        cell_face_offset::GPUArray{Int32,1}, cell_face_list::GPUArray{Int32,1}, cell_face_sign::GPUArray{Int8,1},
        cn_offset::GPUArray{Int32,1}, cn_list::GPUArray{Int32,1},
        cn_dx::GPUArray{FT,1}, cn_dy::GPUArray{FT,1}, cn_dz::GPUArray{FT,1}, cn_w::GPUArray{FT,1},
        face_bc_id::GPUArray{Int32,1}, face_bc_params::GPUArray{FT,2},
        periodic_ghost_cells::GPUArray{Int32,1}, periodic_source_cells::GPUArray{Int32,1},
        periodic_face_primary::GPUArray{Int32,1}, periodic_face_partner::GPUArray{Int32,1},
        node_x::GPUArray{FT,1}, node_y::GPUArray{FT,1}, node_z::GPUArray{FT,1},
        face_node_offset::GPUArray{Int32,1}, face_node_list::GPUArray{Int32,1}, n_face_nodes::Int,
        ct::Union{Nothing,UnstructCTData}, ct_mpi_plan::Union{Nothing,UnstructCTMPIPlan},
        partition::Union{Nothing,UnstructPartitionMetadata},
        mpi_neighbors::Vector{Int}, mpi_send_offsets::Vector{Int}, mpi_recv_offsets::Vector{Int},
        mpi_send_list::Vector{Int}, mpi_recv_list::Vector{Int},
        mpi_send_list_d::GPUArray{Int32,1}, mpi_recv_list_d::GPUArray{Int32,1},
        sbuf_h::Vector{FT}, rbuf_h::Vector{FT}, sbuf_d::GPUArray{FT,1}, rbuf_d::GPUArray{FT,1},
        nb_cell::Int, nb_face::Int, nthreads_cell::Int, nthreads_face::Int,
        positivity_count::GPUArray{Int32,1},
    )
        return new(
            id, ncell, nface, nnode, nghost, ncell_tot,
            Q, U, Un, dt_arr, grad, reconstruction_limiter, Fv_faces, F_faces,
            cell_vol, cell_cx, cell_cy, cell_cz,
            face_area, face_nx, face_ny, face_nz, face_cx, face_cy, face_cz,
            face_L, face_R, cell_face_offset, cell_face_list, cell_face_sign,
            cn_offset, cn_list, cn_dx, cn_dy, cn_dz, cn_w,
            face_bc_id, face_bc_params,
            periodic_ghost_cells, periodic_source_cells, periodic_face_primary, periodic_face_partner,
            node_x, node_y, node_z, face_node_offset, face_node_list, n_face_nodes,
            ct, ct_mpi_plan, partition,
            mpi_neighbors, mpi_send_offsets, mpi_recv_offsets, mpi_send_list, mpi_recv_list,
            mpi_send_list_d, mpi_recv_list_d, sbuf_h, rbuf_h, sbuf_d, rbuf_d,
            nb_cell, nb_face, nthreads_cell, nthreads_face, positivity_count,
        )
    end
end

function UnstructBlock(
    id, ncell, nface, nnode, nghost, ncell_tot,
    Q, U, Un, dt_arr, grad, reconstruction_limiter, Fv_faces, F_faces,
    cell_vol, cell_cx, cell_cy, cell_cz,
    face_area, face_nx, face_ny, face_nz, face_cx, face_cy, face_cz,
    face_L, face_R, cell_face_offset, cell_face_list, cell_face_sign,
    cn_offset, cn_list, cn_dx, cn_dy, cn_dz, cn_w,
    face_bc_id, face_bc_params,
    periodic_ghost_cells, periodic_source_cells, periodic_face_primary, periodic_face_partner,
    node_x, node_y, node_z, face_node_offset, face_node_list, n_face_nodes,
    ct, ct_mpi_plan, partition,
    mpi_neighbors, mpi_send_offsets, mpi_recv_offsets, mpi_send_list, mpi_recv_list,
    mpi_send_list_d, mpi_recv_list_d, sbuf_h, rbuf_h, sbuf_d, rbuf_d,
    nb_cell, nb_face, nthreads_cell, nthreads_face, positivity_count,
)
    idx_fields = (face_L, face_R, cell_face_offset, cell_face_list,
                  cn_offset, cn_list, face_bc_id,
                  periodic_ghost_cells, periodic_source_cells,
                  periodic_face_primary, periodic_face_partner,
                  face_node_offset, face_node_list,
                  mpi_send_list_d, mpi_recv_list_d)
    if all(x -> x isa GPUArray{Int32,1}, idx_fields)
        throw(MethodError(UnstructBlock, (
            id, ncell, nface, nnode, nghost, ncell_tot,
            Q, U, Un, dt_arr, grad, reconstruction_limiter, Fv_faces, F_faces,
            cell_vol, cell_cx, cell_cy, cell_cz,
            face_area, face_nx, face_ny, face_nz, face_cx, face_cy, face_cz,
            face_L, face_R, cell_face_offset, cell_face_list, cell_face_sign,
            cn_offset, cn_list, cn_dx, cn_dy, cn_dz, cn_w,
            face_bc_id, face_bc_params,
            periodic_ghost_cells, periodic_source_cells, periodic_face_primary, periodic_face_partner,
            node_x, node_y, node_z, face_node_offset, face_node_list, n_face_nodes,
            ct, ct_mpi_plan, partition,
            mpi_neighbors, mpi_send_offsets, mpi_recv_offsets, mpi_send_list, mpi_recv_list,
            mpi_send_list_d, mpi_recv_list_d, sbuf_h, rbuf_h, sbuf_d, rbuf_d,
            nb_cell, nb_face, nthreads_cell, nthreads_face, positivity_count,
        )))
    end
    return UnstructBlock(
        Int(id), Int(ncell), Int(nface), Int(nnode), Int(nghost), Int(ncell_tot),
        Q, U, Un, dt_arr, grad, reconstruction_limiter, Fv_faces, F_faces,
        cell_vol, cell_cx, cell_cy, cell_cz,
        face_area, face_nx, face_ny, face_nz, face_cx, face_cy, face_cz,
        _to_gpu_int32(face_L), _to_gpu_int32(face_R),
        _to_gpu_int32(cell_face_offset), _to_gpu_int32(cell_face_list), cell_face_sign,
        _to_gpu_int32(cn_offset), _to_gpu_int32(cn_list), cn_dx, cn_dy, cn_dz, cn_w,
        _to_gpu_int32(face_bc_id), face_bc_params,
        _to_gpu_int32(periodic_ghost_cells), _to_gpu_int32(periodic_source_cells),
        _to_gpu_int32(periodic_face_primary), _to_gpu_int32(periodic_face_partner),
        node_x, node_y, node_z,
        _to_gpu_int32(face_node_offset), _to_gpu_int32(face_node_list), Int(n_face_nodes),
        ct, ct_mpi_plan, partition,
        mpi_neighbors, mpi_send_offsets, mpi_recv_offsets, mpi_send_list, mpi_recv_list,
        _to_gpu_int32(mpi_send_list_d), _to_gpu_int32(mpi_recv_list_d),
        sbuf_h, rbuf_h, sbuf_d, rbuf_d,
        Int(nb_cell), Int(nb_face), Int(nthreads_cell), Int(nthreads_face),
        _to_gpu_int32(positivity_count),
    )
end

function build_cartesian_periodic_pairs(
    face_L, face_R, face_bc_id, face_nx, face_ny, face_nz,
    face_cx, face_cy, face_cz,
)
    ghost_cells = Int[]
    source_cells = Int[]
    primary_faces = Int[]
    partner_faces = Int[]
    normals = (face_nx, face_ny, face_nz)
    centers = (face_cx, face_cy, face_cz)

    for direction in 1:3
        normal = normals[direction]
        transverse = direction == 1 ? (2, 3) :
            (direction == 2 ? (1, 3) : (1, 2))
        low_faces = findall(face ->
            face_bc_id[face] == Int(BC_PERIODIC) && normal[face] < -FT(0.5),
            eachindex(face_bc_id),
        )
        high_faces = findall(face ->
            face_bc_id[face] == Int(BC_PERIODIC) && normal[face] > FT(0.5),
            eachindex(face_bc_id),
        )
        isempty(low_faces) && isempty(high_faces) && continue
        length(low_faces) == length(high_faces) || throw(ArgumentError(
            "periodic direction $direction requires paired low/high faces",
        ))
        sort!(low_faces; by=face -> (
            centers[transverse[1]][face], centers[transverse[2]][face],
        ))
        sort!(high_faces; by=face -> (
            centers[transverse[1]][face], centers[transverse[2]][face],
        ))
        for (low_face, high_face) in zip(low_faces, high_faces)
            push!(ghost_cells, face_R[low_face])
            push!(source_cells, face_L[high_face])
            push!(ghost_cells, face_R[high_face])
            push!(source_cells, face_L[low_face])
            push!(primary_faces, low_face)
            push!(partner_faces, high_face)
        end
    end
    return ghost_cells, source_cells, primary_faces, partner_faces
end

# ═════════════════════════════════════════════════════════════
# Build CSR connectivity from face_L / face_R arrays
# ═════════════════════════════════════════════════════════════

"""
    build_cell_face_csr(face_L, face_R, ncell_tot) → (offsets, list, sign)

Build cell→face CSR connectivity. For each face f with (L, R):
  - cell L has face f with sign +1 (normal points outward from L)
  - cell R has face f with sign -1 (normal points into R, i.e. outward from R is -n)
Returns CSR offsets, face list, and sign array.
"""
function build_cell_face_csr(face_L::Vector{Int}, face_R::Vector{Int}, ncell_tot::Int)
    nface = length(face_L)
    # Count faces per cell
    counts = zeros(Int, ncell_tot)
    @inbounds for f in 1:nface
        L = face_L[f]; R = face_R[f]
        if L > 0; counts[L] += 1; end
        if R > 0; counts[R] += 1; end
    end
    # Build offsets (1-based, Julia convention)
    offsets = Vector{Int}(undef, ncell_tot + 1)
    offsets[1] = 1
    @inbounds for c in 1:ncell_tot
        offsets[c+1] = offsets[c] + counts[c]
    end
    total = offsets[end] - 1
    list = Vector{Int}(undef, total)
    sign = Vector{Int8}(undef, total)
    # Fill (use a running cursor)
    cursor = copy(offsets[1:ncell_tot])
    @inbounds for f in 1:nface
        L = face_L[f]; R = face_R[f]
        if L > 0
            pos = cursor[L]
            list[pos] = f
            sign[pos] = Int8(1)    # outward from L
            cursor[L] += 1
        end
        if R > 0
            pos = cursor[R]
            list[pos] = f
            sign[pos] = Int8(-1)   # outward from R is -normal
            cursor[R] += 1
        end
    end
    return offsets, list, sign
end

"""
    build_cell_neighbor_csr(face_L, face_R, cell_cx, cell_cy, cell_cz, ncell_tot)

Build cell→neighbor CSR for LSQ gradient. Only internal faces contribute
real neighbors; boundary faces connect to ghost cells (which also get neighbors).
Returns (cn_offset, cn_list, cn_dx, cn_dy, cn_dz, cn_w).
"""
function build_cell_neighbor_csr(face_L::Vector{Int}, face_R::Vector{Int},
                                  cell_cx::Vector{FT}, cell_cy::Vector{FT}, cell_cz::Vector{FT},
                                  ncell_tot::Int)
    nface = length(face_L)
    # Count neighbors per cell (one per face that has both L and R valid)
    counts = zeros(Int, ncell_tot)
    @inbounds for f in 1:nface
        L = face_L[f]; R = face_R[f]
        if L > 0 && R > 0
            counts[L] += 1
            counts[R] += 1
        end
    end
    cn_offset = Vector{Int}(undef, ncell_tot + 1)
    cn_offset[1] = 1
    @inbounds for c in 1:ncell_tot
        cn_offset[c+1] = cn_offset[c] + counts[c]
    end
    total = cn_offset[end] - 1
    cn_list = Vector{Int}(undef, total)
    cn_dx = Vector{FT}(undef, total)
    cn_dy = Vector{FT}(undef, total)
    cn_dz = Vector{FT}(undef, total)
    cn_w = Vector{FT}(undef, total)
    cursor = copy(cn_offset[1:ncell_tot])
    @inbounds for f in 1:nface
        L = face_L[f]; R = face_R[f]
        if L > 0 && R > 0
            # L's neighbor is R
            pos = cursor[L]
            cn_list[pos] = R
            dx = cell_cx[R] - cell_cx[L]
            dy = cell_cy[R] - cell_cy[L]
            dz = cell_cz[R] - cell_cz[L]
            sd = max(abs(dx), max(abs(dy), abs(dz)))
            distance = isfinite(sd) && sd > zero(FT) ?
                sd * sqrt((dx / sd)^2 + (dy / sd)^2 + (dz / sd)^2) : zero(FT)
            w = isfinite(distance) && distance > zero(FT) ?
                (one(FT) / distance) / distance : zero(FT)
            isfinite(w) && w > zero(FT) ||
                throw(DomainError(
                    w,
                    "face $f connects cells $L and $R with coincident or invalid centers",
                ))
            cn_dx[pos] = dx; cn_dy[pos] = dy; cn_dz[pos] = dz
            cn_w[pos] = w
            cursor[L] += 1
            # R's neighbor is L (opposite direction)
            pos = cursor[R]
            cn_list[pos] = L
            cn_dx[pos] = -dx; cn_dy[pos] = -dy; cn_dz[pos] = -dz
            cn_w[pos] = w
            cursor[R] += 1
        end
    end
    return cn_offset, cn_list, cn_dx, cn_dy, cn_dz, cn_w
end

# ═════════════════════════════════════════════════════════════
# Cartesian mesh generator (for testing — Sod, TGV)
# ═════════════════════════════════════════════════════════════

"""
    gen_cartesian_unstruct(nx, ny, nz, x0, x1, y0, y1, z0, z1, bc_x, bc_y, bc_z)

Generate a Cartesian hexahedral unstructured mesh on [x0,x1]×[y0,y1]×[z0,z1].
bc_x/y/z are BC type IDs for the 6 faces: (xlo, xhi, ylo, yhi, zlo, zhi).
Returns an UnstructBlock ready for simulation (single-block, no MPI).
"""
const _UNSTRUCT_BC_PARAM_SLOTS = (
    (:tw, BCP_TW),
    (:p_target, BCP_P_TARGET),
    (:rho_inf, BCP_RHO_INF),
    (:u_inf, BCP_U_INF),
    (:v_inf, BCP_V_INF),
    (:w_inf, BCP_W_INF),
    (:p_inf, BCP_P_INF),
    (:sigma, BCP_SIGMA),
    (:lref, BCP_LREF),
)

function _populate_unstruct_bc_param_row!(face_bc_params::AbstractMatrix{FT}, f::Int, spec)
    ncols = size(face_bc_params, 2)
    if spec isa AbstractVector || spec isa Tuple
        for col in 1:min(length(spec), ncols)
            face_bc_params[f, col] = FT(spec[col])
        end
    elseif spec isa NamedTuple
        for (key, col) in _UNSTRUCT_BC_PARAM_SLOTS
            if haskey(spec, key) && col <= ncols
                val = spec[key]
                val === nothing || (face_bc_params[f, col] = FT(val))
            end
        end
    elseif spec isa AbstractDict
        for (key, col) in _UNSTRUCT_BC_PARAM_SLOTS
            col <= ncols || continue
            raw = get(spec, key, get(spec, String(key), nothing))
            raw === nothing || (face_bc_params[f, col] = FT(raw))
        end
        for (key, raw) in spec
            if key isa Integer && 1 <= key <= ncols && raw !== nothing
                face_bc_params[f, Int(key)] = FT(raw)
            end
        end
    else
        throw(ArgumentError("unsupported bc_params specification $(typeof(spec))"))
    end
    return face_bc_params
end

function set_unstruct_bc_params!(block::UnstructBlock, target::Union{Integer,AbstractVector{<:Integer}};
                                 rho_inf=nothing, u_inf=nothing, v_inf=nothing, w_inf=nothing,
                                 p_inf=nothing, tw=nothing, p_target=nothing, sigma=nothing, lref=nothing)
    spec = (; tw, p_target, rho_inf, u_inf, v_inf, w_inf, p_inf, sigma, lref)
    params = Array(block.face_bc_params)
    bc_ids = Array(block.face_bc_id)
    if target isa Integer
        tid = Int(target)
        for f in eachindex(bc_ids)
            bc_ids[f] == tid && _populate_unstruct_bc_param_row!(params, f, spec)
        end
    else
        for f in target
            _populate_unstruct_bc_param_row!(params, Int(f), spec)
        end
    end
    copyto!(block.face_bc_params, params)
    return block
end

function gen_cartesian_unstruct(nx::Int, ny::Int, nz::Int,
                                 x0::FT, x1::FT, y0::FT, y1::FT, z0::FT, z1::FT,
                                 bc_xlo::Int, bc_xhi::Int,
                                 bc_ylo::Int, bc_yhi::Int,
                                 bc_zlo::Int, bc_zhi::Int;
                                 bc_params::Union{Nothing,AbstractDict}=nothing)
    ncell = nx * ny * nz
    nnode = (nx+1) * (ny+1) * (nz+1)

    # Internal faces: 3 directions
    nface_xi = (nx-1) * ny * nz      # i-direction internal (between i and i+1)
    nface_eta = nx * (ny-1) * nz     # j-direction internal
    nface_zeta = nx * ny * (nz-1)    # k-direction internal
    # Boundary faces: 2 per direction
    nface_bnd_x = ny * nz * 2
    nface_bnd_y = nx * nz * 2
    nface_bnd_z = nx * ny * 2
    nface = nface_xi + nface_eta + nface_zeta + nface_bnd_x + nface_bnd_y + nface_bnd_z

    # Ghost cells: one layer per boundary face
    nghost = nface_bnd_x + nface_bnd_y + nface_bnd_z
    ncell_tot = ncell + nghost

    dx = (x1 - x0) / nx
    dy = (y1 - y0) / ny
    dz = (z1 - z0) / nz

    # ── Cell centers ──
    cell_cx = Vector{FT}(undef, ncell_tot)
    cell_cy = Vector{FT}(undef, ncell_tot)
    cell_cz = Vector{FT}(undef, ncell_tot)
    cell_vol = Vector{FT}(undef, ncell_tot)
    @inbounds for k in 1:nz, j in 1:ny, i in 1:nx
        c = i + (j-1)*nx + (k-1)*nx*ny
        cell_cx[c] = x0 + (i - FT(0.5)) * dx
        cell_cy[c] = y0 + (j - FT(0.5)) * dy
        cell_cz[c] = z0 + (k - FT(0.5)) * dz
        cell_vol[c] = dx * dy * dz
    end

    # ── Node coordinates ──
    node_x = Vector{FT}(undef, nnode)
    node_y = Vector{FT}(undef, nnode)
    node_z = Vector{FT}(undef, nnode)
    @inbounds for k in 1:(nz+1), j in 1:(ny+1), i in 1:(nx+1)
        n = i + (j-1)*(nx+1) + (k-1)*(nx+1)*(ny+1)
        node_x[n] = i == 1 ? x0 : (i == nx + 1 ? x1 : x0 + (i - 1) * dx)
        node_y[n] = j == 1 ? y0 : (j == ny + 1 ? y1 : y0 + (j - 1) * dy)
        node_z[n] = k == 1 ? z0 : (k == nz + 1 ? z1 : z0 + (k - 1) * dz)
    end

    # ── Build faces ──
    face_L = Vector{Int}(undef, nface)
    face_R = Vector{Int}(undef, nface)
    face_area = Vector{FT}(undef, nface)
    face_nx = zeros(FT, nface)
    face_ny = zeros(FT, nface)
    face_nz = zeros(FT, nface)
    face_cx = Vector{FT}(undef, nface)
    face_cy = Vector{FT}(undef, nface)
    face_cz = Vector{FT}(undef, nface)
    face_bc_id = zeros(Int, nface)
    face_bc_params = zeros(FT, nface, N_BC_PARAMS)

    # Face node connectivity (each hex face = 4 nodes)
    face_node_offset = Vector{Int}(undef, nface + 1)
    face_node_list = Vector{Int}(undef, nface * 4)
    @inbounds for f in 1:nface
        face_node_offset[f] = (f-1)*4 + 1
    end
    face_node_offset[nface+1] = nface*4 + 1

    ghost_idx = ncell  # running ghost cell counter
    fidx = 0

    # Helper: linear cell index
    cell_idx(i, j, k) = i + (j-1)*nx + (k-1)*nx*ny
    # Helper: linear node index
    node_idx(i, j, k) = i + (j-1)*(nx+1) + (k-1)*(nx+1)*(ny+1)

    # ── i-direction internal faces (between cell i and i+1) ──
    @inbounds for k in 1:nz, j in 1:ny, i in 1:(nx-1)
        fidx += 1
        cL = cell_idx(i, j, k)
        cR = cell_idx(i+1, j, k)
        face_L[fidx] = cL
        face_R[fidx] = cR
        face_nx[fidx] = 1.0; face_ny[fidx] = 0.0; face_nz[fidx] = 0.0
        face_area[fidx] = dy * dz
        face_cx[fidx] = x0 + i * dx
        face_cy[fidx] = y0 + (j - FT(0.5)) * dy
        face_cz[fidx] = z0 + (k - FT(0.5)) * dz
        # face nodes (counterclockwise viewed from +x)
        face_node_list[(fidx-1)*4+1] = node_idx(i+1, j,   k)
        face_node_list[(fidx-1)*4+2] = node_idx(i+1, j+1, k)
        face_node_list[(fidx-1)*4+3] = node_idx(i+1, j+1, k+1)
        face_node_list[(fidx-1)*4+4] = node_idx(i+1, j,   k+1)
    end

    # ── j-direction internal faces ──
    @inbounds for k in 1:nz, j in 1:(ny-1), i in 1:nx
        fidx += 1
        cL = cell_idx(i, j, k)
        cR = cell_idx(i, j+1, k)
        face_L[fidx] = cL
        face_R[fidx] = cR
        face_nx[fidx] = 0.0; face_ny[fidx] = 1.0; face_nz[fidx] = 0.0
        face_area[fidx] = dx * dz
        face_cx[fidx] = x0 + (i - FT(0.5)) * dx
        face_cy[fidx] = y0 + j * dy
        face_cz[fidx] = z0 + (k - FT(0.5)) * dz
        face_node_list[(fidx-1)*4+1] = node_idx(i,   j+1, k)
        face_node_list[(fidx-1)*4+2] = node_idx(i,   j+1, k+1)
        face_node_list[(fidx-1)*4+3] = node_idx(i+1, j+1, k+1)
        face_node_list[(fidx-1)*4+4] = node_idx(i+1, j+1, k)
    end

    # ── k-direction internal faces ──
    @inbounds for k in 1:(nz-1), j in 1:ny, i in 1:nx
        fidx += 1
        cL = cell_idx(i, j, k)
        cR = cell_idx(i, j, k+1)
        face_L[fidx] = cL
        face_R[fidx] = cR
        face_nx[fidx] = 0.0; face_ny[fidx] = 0.0; face_nz[fidx] = 1.0
        face_area[fidx] = dx * dy
        face_cx[fidx] = x0 + (i - FT(0.5)) * dx
        face_cy[fidx] = y0 + (j - FT(0.5)) * dy
        face_cz[fidx] = z0 + k * dz
        face_node_list[(fidx-1)*4+1] = node_idx(i,   j,   k+1)
        face_node_list[(fidx-1)*4+2] = node_idx(i+1, j,   k+1)
        face_node_list[(fidx-1)*4+3] = node_idx(i+1, j+1, k+1)
        face_node_list[(fidx-1)*4+4] = node_idx(i,   j+1, k+1)
    end

    # ── Boundary faces: x-low ──
    @inbounds for k in 1:nz, j in 1:ny
        fidx += 1
        cL = cell_idx(1, j, k)
        ghost_idx += 1
        cR = ghost_idx
        face_L[fidx] = cL
        face_R[fidx] = cR
        face_nx[fidx] = -1.0; face_ny[fidx] = 0.0; face_nz[fidx] = 0.0
        face_area[fidx] = dy * dz
        face_cx[fidx] = x0
        face_cy[fidx] = y0 + (j - FT(0.5)) * dy
        face_cz[fidx] = z0 + (k - FT(0.5)) * dz
        face_bc_id[fidx] = bc_xlo
        cell_cx[cR] = x0 - FT(0.5) * dx
        cell_cy[cR] = cell_cy[cL]
        cell_cz[cR] = cell_cz[cL]
        cell_vol[cR] = cell_vol[cL]
        face_node_list[(fidx-1)*4+1] = node_idx(1, j,   k)
        face_node_list[(fidx-1)*4+2] = node_idx(1, j,   k+1)
        face_node_list[(fidx-1)*4+3] = node_idx(1, j+1, k+1)
        face_node_list[(fidx-1)*4+4] = node_idx(1, j+1, k)
    end

    # ── Boundary faces: x-high ──
    @inbounds for k in 1:nz, j in 1:ny
        fidx += 1
        cL = cell_idx(nx, j, k)
        ghost_idx += 1
        cR = ghost_idx
        face_L[fidx] = cL
        face_R[fidx] = cR
        face_nx[fidx] = 1.0; face_ny[fidx] = 0.0; face_nz[fidx] = 0.0
        face_area[fidx] = dy * dz
        face_cx[fidx] = x1
        face_cy[fidx] = y0 + (j - FT(0.5)) * dy
        face_cz[fidx] = z0 + (k - FT(0.5)) * dz
        face_bc_id[fidx] = bc_xhi
        cell_cx[cR] = x1 + FT(0.5) * dx
        cell_cy[cR] = cell_cy[cL]
        cell_cz[cR] = cell_cz[cL]
        cell_vol[cR] = cell_vol[cL]
        face_node_list[(fidx-1)*4+1] = node_idx(nx+1, j,   k)
        face_node_list[(fidx-1)*4+2] = node_idx(nx+1, j+1, k)
        face_node_list[(fidx-1)*4+3] = node_idx(nx+1, j+1, k+1)
        face_node_list[(fidx-1)*4+4] = node_idx(nx+1, j,   k+1)
    end

    # ── Boundary faces: y-low ──
    @inbounds for k in 1:nz, i in 1:nx
        fidx += 1
        cL = cell_idx(i, 1, k)
        ghost_idx += 1
        cR = ghost_idx
        face_L[fidx] = cL
        face_R[fidx] = cR
        face_nx[fidx] = 0.0; face_ny[fidx] = -1.0; face_nz[fidx] = 0.0
        face_area[fidx] = dx * dz
        face_cx[fidx] = x0 + (i - FT(0.5)) * dx
        face_cy[fidx] = y0
        face_cz[fidx] = z0 + (k - FT(0.5)) * dz
        face_bc_id[fidx] = bc_ylo
        cell_cx[cR] = cell_cx[cL]
        cell_cy[cR] = y0 - FT(0.5) * dy
        cell_cz[cR] = cell_cz[cL]
        cell_vol[cR] = cell_vol[cL]
        face_node_list[(fidx-1)*4+1] = node_idx(i,   1, k)
        face_node_list[(fidx-1)*4+2] = node_idx(i+1, 1, k)
        face_node_list[(fidx-1)*4+3] = node_idx(i+1, 1, k+1)
        face_node_list[(fidx-1)*4+4] = node_idx(i,   1, k+1)
    end

    # ── Boundary faces: y-high ──
    @inbounds for k in 1:nz, i in 1:nx
        fidx += 1
        cL = cell_idx(i, ny, k)
        ghost_idx += 1
        cR = ghost_idx
        face_L[fidx] = cL
        face_R[fidx] = cR
        face_nx[fidx] = 0.0; face_ny[fidx] = 1.0; face_nz[fidx] = 0.0
        face_area[fidx] = dx * dz
        face_cx[fidx] = x0 + (i - FT(0.5)) * dx
        face_cy[fidx] = y1
        face_cz[fidx] = z0 + (k - FT(0.5)) * dz
        face_bc_id[fidx] = bc_yhi
        cell_cx[cR] = cell_cx[cL]
        cell_cy[cR] = y1 + FT(0.5) * dy
        cell_cz[cR] = cell_cz[cL]
        cell_vol[cR] = cell_vol[cL]
        face_node_list[(fidx-1)*4+1] = node_idx(i,   ny+1, k)
        face_node_list[(fidx-1)*4+2] = node_idx(i,   ny+1, k+1)
        face_node_list[(fidx-1)*4+3] = node_idx(i+1, ny+1, k+1)
        face_node_list[(fidx-1)*4+4] = node_idx(i+1, ny+1, k)
    end

    # ── Boundary faces: z-low ──
    @inbounds for j in 1:ny, i in 1:nx
        fidx += 1
        cL = cell_idx(i, j, 1)
        ghost_idx += 1
        cR = ghost_idx
        face_L[fidx] = cL
        face_R[fidx] = cR
        face_nx[fidx] = 0.0; face_ny[fidx] = 0.0; face_nz[fidx] = -1.0
        face_area[fidx] = dx * dy
        face_cx[fidx] = x0 + (i - FT(0.5)) * dx
        face_cy[fidx] = y0 + (j - FT(0.5)) * dy
        face_cz[fidx] = z0
        face_bc_id[fidx] = bc_zlo
        cell_cx[cR] = cell_cx[cL]
        cell_cy[cR] = cell_cy[cL]
        cell_cz[cR] = z0 - FT(0.5) * dz
        cell_vol[cR] = cell_vol[cL]
        face_node_list[(fidx-1)*4+1] = node_idx(i,   j,   1)
        face_node_list[(fidx-1)*4+2] = node_idx(i,   j+1, 1)
        face_node_list[(fidx-1)*4+3] = node_idx(i+1, j+1, 1)
        face_node_list[(fidx-1)*4+4] = node_idx(i+1, j,   1)
    end

    # ── Boundary faces: z-high ──
    @inbounds for j in 1:ny, i in 1:nx
        fidx += 1
        cL = cell_idx(i, j, nz)
        ghost_idx += 1
        cR = ghost_idx
        face_L[fidx] = cL
        face_R[fidx] = cR
        face_nx[fidx] = 0.0; face_ny[fidx] = 0.0; face_nz[fidx] = 1.0
        face_area[fidx] = dx * dy
        face_cx[fidx] = x0 + (i - FT(0.5)) * dx
        face_cy[fidx] = y0 + (j - FT(0.5)) * dy
        face_cz[fidx] = z1
        face_bc_id[fidx] = bc_zhi
        cell_cx[cR] = cell_cx[cL]
        cell_cy[cR] = cell_cy[cL]
        cell_cz[cR] = z1 + FT(0.5) * dz
        cell_vol[cR] = cell_vol[cL]
        face_node_list[(fidx-1)*4+1] = node_idx(i,   j,   nz+1)
        face_node_list[(fidx-1)*4+2] = node_idx(i+1, j,   nz+1)
        face_node_list[(fidx-1)*4+3] = node_idx(i+1, j+1, nz+1)
        face_node_list[(fidx-1)*4+4] = node_idx(i,   j+1, nz+1)
    end

    @assert fidx == nface "Face count mismatch: $fidx != $nface"
    @assert ghost_idx == ncell_tot "Ghost count mismatch: $ghost_idx != $ncell_tot"

    if bc_params !== nothing
        n_int = nface_xi + nface_eta + nface_zeta
        counts = (
            (:xlo, bc_xlo, ny * nz),
            (:xhi, bc_xhi, ny * nz),
            (:ylo, bc_ylo, nx * nz),
            (:yhi, bc_yhi, nx * nz),
            (:zlo, bc_zlo, nx * ny),
            (:zhi, bc_zhi, nx * ny),
        )
        offset = n_int
        for (side_sym, side_bc, cnt) in counts
            spec = get(bc_params, side_sym, get(bc_params, String(side_sym),
                   get(bc_params, Int(side_bc), nothing)))
            if spec !== nothing
                for f in (offset + 1):(offset + cnt)
                    _populate_unstruct_bc_param_row!(face_bc_params, f, spec)
                end
            end
            offset += cnt
        end
    end

    periodic_ghost_cells, periodic_source_cells,
    periodic_face_primary, periodic_face_partner = build_cartesian_periodic_pairs(
        face_L, face_R, face_bc_id, face_nx, face_ny, face_nz,
        face_cx, face_cy, face_cz,
    )

    # ── Build CSR connectivity ──
    cell_face_offset, cell_face_list, cell_face_sign = build_cell_face_csr(face_L, face_R, ncell_tot)
    cn_offset, cn_list, cn_dx, cn_dy, cn_dz, cn_w = build_cell_neighbor_csr(
        face_L, face_R, cell_cx, cell_cy, cell_cz, ncell_tot)

    # ── Upload to GPU ──
    nthreads_cell = 256
    nthreads_face = 256
    nb_cell = cld(ncell, nthreads_cell)
    nb_face = cld(nface, nthreads_face)

    return UnstructBlock(
        1,                              # id
        ncell, nface, nnode, nghost, ncell_tot,
        # Variables (allocated as zeros, filled by initializer)
        gpu_zeros(FT, ncell_tot, Nprim),
        gpu_zeros(FT, ncell_tot, Ncons),
        gpu_zeros(FT, ncell_tot, Ncons),
        gpu_zeros(FT, ncell),               # dt_arr (internal cells only)
        gpu_zeros(FT, ncell_tot, Nprim, 3),
        gpu_zeros(FT, ncell_tot, Nprim),
        gpu_zeros(FT, nface, Ncons),
        gpu_zeros(FT, nface, Ncons),
        # Geometry
        GPUArray(cell_vol),
        GPUArray(cell_cx), GPUArray(cell_cy), GPUArray(cell_cz),
        GPUArray(face_area),
        GPUArray(face_nx), GPUArray(face_ny), GPUArray(face_nz),
        GPUArray(face_cx), GPUArray(face_cy), GPUArray(face_cz),
        # Topology
        _to_gpu_int32(face_L), _to_gpu_int32(face_R),
        _to_gpu_int32(cell_face_offset), _to_gpu_int32(cell_face_list), GPUArray(cell_face_sign),
        # LSQ neighbor
        _to_gpu_int32(cn_offset), _to_gpu_int32(cn_list),
        GPUArray(cn_dx), GPUArray(cn_dy), GPUArray(cn_dz), GPUArray(cn_w),
        # Boundary
        _to_gpu_int32(face_bc_id), GPUArray(face_bc_params),
        _to_gpu_int32(periodic_ghost_cells), _to_gpu_int32(periodic_source_cells),
        _to_gpu_int32(periodic_face_primary), _to_gpu_int32(periodic_face_partner),
        # Nodes
        GPUArray(node_x), GPUArray(node_y), GPUArray(node_z),
        _to_gpu_int32(face_node_offset), _to_gpu_int32(face_node_list),
        nface * 4,
        nothing, nothing, nothing,
        # MPI (empty for single-block)
        Int[], Int[1], Int[1], Int[], Int[], gpu_zeros(Int32, 0), gpu_zeros(Int32, 0), FT[], FT[],
        gpu_zeros(FT, 0), gpu_zeros(FT, 0),
        # Launch config
        nb_cell, nb_face, nthreads_cell, nthreads_face,
        gpu_zeros(Int32, 1),
    )
end

# ═════════════════════════════════════════════════════════════
# OpenFOAM mesh reader
# ═════════════════════════════════════════════════════════════

"""
    read_openfoam_mesh(mesh_dir) → UnstructBlock

Read an OpenFOAM mesh from `mesh_dir` (e.g. "case/constant/polyMesh").
Expects files: points, faces, owner, neighbour, boundary.
"""
function read_openfoam_mesh(mesh_dir::String; bc_params::Union{Nothing,AbstractDict}=nothing)
    @info "Reading OpenFOAM mesh from $mesh_dir"

    # ── Read points ──
    points = read_openfoam_points(joinpath(mesh_dir, "points"))
    nnode = size(points, 1)
    node_x = points[:, 1]
    node_y = points[:, 2]
    node_z = points[:, 3]

    # ── Read faces ──
    face_nodes = read_openfoam_faces(joinpath(mesh_dir, "faces"))
    nface = length(face_nodes)
    (nnode > 0 && nface > 0) || throw(ArgumentError(
        "OpenFOAM mesh in '$mesh_dir' must contain positive points and faces",
    ))

    # ── Read owner and neighbour ──
    owner = read_openfoam_label_list(joinpath(mesh_dir, "owner"))
    neighbour = read_openfoam_label_list(joinpath(mesh_dir, "neighbour"))
    length(owner) == nface || throw(ArgumentError(
        "OpenFOAM owner length ($(length(owner))) does not match face count ($nface)",
    ))
    n_internal_faces = length(neighbour)
    n_internal_faces <= nface || throw(ArgumentError(
        "OpenFOAM neighbour length ($n_internal_faces) exceeds face count ($nface)",
    ))
    for f in 1:nface
        nodes = face_nodes[f]
        length(nodes) >= 3 || throw(ArgumentError(
            "OpenFOAM face $f has fewer than 3 nodes (got $(length(nodes)))",
        ))
        for node in nodes
            1 <= node <= nnode || throw(ArgumentError(
                "OpenFOAM face $f references out-of-range node index $(node - 1) (nnode=$nnode)",
            ))
        end
        allunique(nodes) || throw(ArgumentError(
            "OpenFOAM face $f contains duplicate node indices",
        ))
    end

    # ── Read boundary ──
    boundary_patches = read_openfoam_boundary(joinpath(mesh_dir, "boundary"))

    # ── Determine ncell ──
    # owner/neighbour are already 1-based (converted in read_openfoam_label_list)
    ncell = 0
    for f in 1:nface
        o = owner[f]
        o >= 1 || throw(ArgumentError("OpenFOAM owner[$f] must be non-negative"))
        ncell = max(ncell, o)
    end
    for f in 1:n_internal_faces
        n = neighbour[f]
        n >= 1 || throw(ArgumentError("OpenFOAM neighbour[$f] must be non-negative"))
        owner[f] != n || throw(ArgumentError(
            "OpenFOAM internal face $f has identical owner and neighbour cell $(n - 1)",
        ))
        ncell = max(ncell, n)
    end
    ncell > 0 || throw(ArgumentError("OpenFOAM mesh in '$mesh_dir' has no cells"))
    # ncell = max cell index (1-based), no +1 needed

    # ── Count boundary faces and ghosts ──
    n_boundary_faces = nface - n_internal_faces
    nghost = n_boundary_faces
    ncell_tot = ncell + nghost

    # ── Build face_L, face_R (owner/neighbour already 1-based) ──
    face_L = Vector{Int}(undef, nface)
    face_R = Vector{Int}(undef, nface)
    # Internal faces: L = owner, R = neighbour (already 1-based)
    for f in 1:n_internal_faces
        face_L[f] = owner[f]
        face_R[f] = neighbour[f]
    end
    # Boundary faces: L = owner, R = ghost cell
    ghost_counter = ncell
    for f in (n_internal_faces+1):nface
        face_L[f] = owner[f]
        ghost_counter += 1
        face_R[f] = ghost_counter
    end
    @assert ghost_counter == ncell_tot

    # ── Build BC IDs for boundary faces ──
    face_bc_id = zeros(Int, nface)
    face_bc_params = zeros(FT, nface, N_BC_PARAMS)
    assigned_boundary_faces = falses(nface)
    for patch in boundary_patches
        patch_type = lowercase(patch["type"])
        normalized_type = replace(patch_type,"_"=>"")
        if normalized_type in ("periodic", "cyclic", "cyclicami", "cyclicacmi", "interblock")
            throw(ArgumentError(
                "unsupported OpenFOAM boundary type '$patch_type' " *
                "for patch '$(patch["name"])'",
            ))
        end
        matching_name = nothing
        if normalized_type in ("symmetryplane", "empty")
            matching_name = "symmetry"
        else
            for name in keys(BC_NAME_MAP)
                if replace(lowercase(name),"_"=>"") == normalized_type
                    matching_name = name
                    break
                end
            end
        end
        matching_name === nothing && throw(ArgumentError(
            "unsupported OpenFOAM boundary type '$patch_type' " *
            "for patch '$(patch["name"])'",
        ))
        bc_type = BC_NAME_MAP[matching_name]
        n_patch_faces = patch["nFaces"]::Int
        start_face = patch["startFace"]::Int
        (n_patch_faces >= 0 && start_face >= 0) || throw(ArgumentError(
            "OpenFOAM boundary patch '$(patch["name"])' has negative count or startFace",
        ))
        if n_patch_faces > 0
            (start_face >= n_internal_faces && start_face + n_patch_faces <= nface) || throw(ArgumentError(
                "OpenFOAM boundary patch '$(patch["name"])' range [$start_face, $(start_face + n_patch_faces)) " *
                "exceeds boundary face range [$n_internal_faces, $nface)",
            ))
            for f in (start_face + 1):(start_face + n_patch_faces)
                assigned_boundary_faces[f] && throw(ArgumentError(
                    "OpenFOAM boundary patch '$(patch["name"])' overlaps face $(f - 1)",
                ))
                assigned_boundary_faces[f] = true
                face_bc_id[f] = bc_type
                if bc_params !== nothing
                    spec = get(bc_params, patch["name"], get(bc_params, Symbol(patch["name"]),
                           get(bc_params, Int(bc_type), nothing)))
                    spec === nothing || _populate_unstruct_bc_param_row!(face_bc_params, f, spec)
                end
            end
        end
    end
    for f in (n_internal_faces + 1):nface
        assigned_boundary_faces[f] || throw(ArgumentError(
            "OpenFOAM boundary face $(f - 1) is not covered by any patch in boundary",
        ))
    end

    # ── Compute geometry (face area, normal, center; cell center, volume) ──
    cell_cx, cell_cy, cell_cz, cell_vol = Vector{FT}(undef, ncell_tot), Vector{FT}(undef, ncell_tot),
                                          Vector{FT}(undef, ncell_tot), Vector{FT}(undef, ncell_tot)
    face_area, face_nx, face_ny, face_nz = Vector{FT}(undef, nface), Vector{FT}(undef, nface),
                                           Vector{FT}(undef, nface), Vector{FT}(undef, nface)
    face_cx, face_cy, face_cz = Vector{FT}(undef, nface), Vector{FT}(undef, nface), Vector{FT}(undef, nface)

    # Face geometry from node coordinates (exact area-weighted polygon centroid)
    face_p0_x = Vector{Float64}(undef, nface)
    face_p0_y = Vector{Float64}(undef, nface)
    face_p0_z = Vector{Float64}(undef, nface)
    for f in 1:nface
        nodes = face_nodes[f]
        npts = length(nodes)
        npts >= 3 || throw(DomainError(
            npts, "OpenFOAM face $f must contain at least three nodes",
        ))
        # Pivot at average of face vertices for triangular fan decomposition.
        p0x = 0.0; p0y = 0.0; p0z = 0.0
        for node_id in nodes
            p0x += Float64(node_x[node_id])
            p0y += Float64(node_y[node_id])
            p0z += Float64(node_z[node_id])
        end
        p0x /= npts; p0y /= npts; p0z /= npts
        face_p0_x[f] = p0x; face_p0_y[f] = p0y; face_p0_z[f] = p0z
        Sx = 0.0; Sy = 0.0; Sz = 0.0
        for i in 1:npts
            n1 = nodes[i]
            n2 = nodes[mod1(i + 1, npts)]
            x1 = Float64(node_x[n1]) - p0x
            y1 = Float64(node_y[n1]) - p0y
            z1 = Float64(node_z[n1]) - p0z
            x2 = Float64(node_x[n2]) - p0x
            y2 = Float64(node_y[n2]) - p0y
            z2 = Float64(node_z[n2]) - p0z
            Sx += 0.5 * (y1 * z2 - z1 * y2)
            Sy += 0.5 * (z1 * x2 - x1 * z2)
            Sz += 0.5 * (x1 * y2 - y1 * x2)
        end
        area = sqrt(Sx * Sx + Sy * Sy + Sz * Sz)
        isfinite(area) && area > 0.0 || throw(DomainError(
            area, "OpenFOAM face $f has zero or invalid area",
        ))
        nx = Sx / area; ny = Sy / area; nz = Sz / area
        face_area[f] = FT(area)
        face_nx[f] = FT(nx)
        face_ny[f] = FT(ny)
        face_nz[f] = FT(nz)
        cx_w = 0.0; cy_w = 0.0; cz_w = 0.0
        for i in 1:npts
            n1 = nodes[i]
            n2 = nodes[mod1(i + 1, npts)]
            x1 = Float64(node_x[n1]) - p0x
            y1 = Float64(node_y[n1]) - p0y
            z1 = Float64(node_z[n1]) - p0z
            x2 = Float64(node_x[n2]) - p0x
            y2 = Float64(node_y[n2]) - p0y
            z2 = Float64(node_z[n2]) - p0z
            tx = 0.5 * (y1 * z2 - z1 * y2)
            ty = 0.5 * (z1 * x2 - x1 * z2)
            tz = 0.5 * (x1 * y2 - y1 * x2)
            weight = tx * nx + ty * ny + tz * nz
            cx_w += weight * ((x1 + x2) / 3.0)
            cy_w += weight * ((y1 + y2) / 3.0)
            cz_w += weight * ((z1 + z2) / 3.0)
        end
        face_cx[f] = FT(p0x + cx_w / area)
        face_cy[f] = FT(p0y + cy_w / area)
        face_cz[f] = FT(p0z + cz_w / area)
    end

    # Exact polyhedral cell volume and centroid by tetrahedralizing each face fan
    # around a local interior reference point ref_c = average of incident face centroids.
    ref_x = zeros(Float64, ncell); ref_y = zeros(Float64, ncell); ref_z = zeros(Float64, ncell)
    face_count_per_cell = zeros(Int, ncell_tot)
    for f in 1:nface
        L = face_L[f]; R = face_R[f]
        ref_x[L] += Float64(face_cx[f]); ref_y[L] += Float64(face_cy[f]); ref_z[L] += Float64(face_cz[f])
        face_count_per_cell[L] += 1
        if R <= ncell  # internal face
            ref_x[R] += Float64(face_cx[f]); ref_y[R] += Float64(face_cy[f]); ref_z[R] += Float64(face_cz[f])
            face_count_per_cell[R] += 1
        end
    end
    for c in 1:ncell
        nfc = face_count_per_cell[c]
        nfc > 0 || throw(DomainError(
            nfc, "OpenFOAM cell $c has no incident faces",
        ))
        ref_x[c] /= nfc; ref_y[c] /= nfc; ref_z[c] /= nfc
    end
    vol_acc = zeros(Float64, ncell)
    mom_x = zeros(Float64, ncell); mom_y = zeros(Float64, ncell); mom_z = zeros(Float64, ncell)
    for f in 1:nface
        nodes = face_nodes[f]
        npts = length(nodes)
        p0x = face_p0_x[f]; p0y = face_p0_y[f]; p0z = face_p0_z[f]
        L = face_L[f]; R = face_R[f]
        for i in 1:npts
            n1 = nodes[i]
            n2 = nodes[mod1(i + 1, npts)]
            p1x = Float64(node_x[n1]); p1y = Float64(node_y[n1]); p1z = Float64(node_z[n1])
            p2x = Float64(node_x[n2]); p2y = Float64(node_y[n2]); p2z = Float64(node_z[n2])
            x1 = p1x - p0x; y1 = p1y - p0y; z1 = p1z - p0z
            x2 = p2x - p0x; y2 = p2y - p0y; z2 = p2z - p0z
            tx = 0.5 * (y1 * z2 - z1 * y2)
            ty = 0.5 * (z1 * x2 - x1 * z2)
            tz = 0.5 * (x1 * y2 - y1 * x2)
            r0Lx = p0x - ref_x[L]; r0Ly = p0y - ref_y[L]; r0Lz = p0z - ref_z[L]
            v_tet_L = (r0Lx * tx + r0Ly * ty + r0Lz * tz) / 3.0
            vol_acc[L] += v_tet_L
            mom_x[L] += v_tet_L * 0.25 * (r0Lx + (p1x - ref_x[L]) + (p2x - ref_x[L]))
            mom_y[L] += v_tet_L * 0.25 * (r0Ly + (p1y - ref_y[L]) + (p2y - ref_y[L]))
            mom_z[L] += v_tet_L * 0.25 * (r0Lz + (p1z - ref_z[L]) + (p2z - ref_z[L]))
            if R <= ncell
                r0Rx = p0x - ref_x[R]; r0Ry = p0y - ref_y[R]; r0Rz = p0z - ref_z[R]
                v_tet_R = -(r0Rx * tx + r0Ry * ty + r0Rz * tz) / 3.0
                vol_acc[R] += v_tet_R
                mom_x[R] += v_tet_R * 0.25 * (r0Rx + (p1x - ref_x[R]) + (p2x - ref_x[R]))
                mom_y[R] += v_tet_R * 0.25 * (r0Ry + (p1y - ref_y[R]) + (p2y - ref_y[R]))
                mom_z[R] += v_tet_R * 0.25 * (r0Rz + (p1z - ref_z[R]) + (p2z - ref_z[R]))
            end
        end
    end
    for c in 1:ncell
        v = vol_acc[c]
        isfinite(v) && v > 0.0 || throw(DomainError(
            FT(v), "OpenFOAM cell $c has non-positive or invalid signed volume",
        ))
        cell_vol[c] = FT(v)
        cell_cx[c] = FT(ref_x[c] + mom_x[c] / v)
        cell_cy[c] = FT(ref_y[c] + mom_y[c] / v)
        cell_cz[c] = FT(ref_z[c] + mom_z[c] / v)
    end
    surf_x = zeros(Float64, ncell)
    surf_y = zeros(Float64, ncell)
    surf_z = zeros(Float64, ncell)
    surf_area_sum = zeros(Float64, ncell)
    for face_index in 1:nface
        left_cell = face_L[face_index]
        right_cell = face_R[face_index]
        area_val = Float64(face_area[face_index])
        nx_val = Float64(face_nx[face_index])
        ny_val = Float64(face_ny[face_index])
        nz_val = Float64(face_nz[face_index])
        area_x = nx_val * area_val
        area_y = ny_val * area_val
        area_z = nz_val * area_val
        if right_cell <= ncell
            dx_lr = Float64(cell_cx[right_cell]) - Float64(cell_cx[left_cell])
            dy_lr = Float64(cell_cy[right_cell]) - Float64(cell_cy[left_cell])
            dz_lr = Float64(cell_cz[right_cell]) - Float64(cell_cz[left_cell])
            dx_lr * nx_val + dy_lr * ny_val + dz_lr * nz_val > 0.0 || throw(DomainError(
                face_index,
                "OpenFOAM internal face $face_index has inward or degenerate normal between owner $(left_cell - 1) and neighbour $(right_cell - 1)",
            ))
        else
            dx_lf = Float64(face_cx[face_index]) - Float64(cell_cx[left_cell])
            dy_lf = Float64(face_cy[face_index]) - Float64(cell_cy[left_cell])
            dz_lf = Float64(face_cz[face_index]) - Float64(cell_cz[left_cell])
            dx_lf * nx_val + dy_lf * ny_val + dz_lf * nz_val > 0.0 || throw(DomainError(
                face_index,
                "OpenFOAM boundary face $face_index has inward or degenerate normal for owner cell $(left_cell - 1)",
            ))
        end
        surf_x[left_cell] += area_x
        surf_y[left_cell] += area_y
        surf_z[left_cell] += area_z
        surf_area_sum[left_cell] += area_val
        if right_cell <= ncell
            surf_x[right_cell] -= area_x
            surf_y[right_cell] -= area_y
            surf_z[right_cell] -= area_z
            surf_area_sum[right_cell] += area_val
        end
    end
    for cell_index in 1:ncell
        closure_err = sqrt(surf_x[cell_index]^2 + surf_y[cell_index]^2 + surf_z[cell_index]^2)
        closure_tol = max(1.0e-6, 1000.0 * Float64(eps(FT))) * surf_area_sum[cell_index]
        isfinite(closure_err) && closure_err <= closure_tol || throw(DomainError(
            closure_err,
            "OpenFOAM cell $cell_index surface is not closed (residual=$closure_err, tol=$closure_tol)",
        ))
    end
    # Ghost cell centers: plane-mirror across boundary face along outward normal
    for f in (n_internal_faces+1):nface
        g = face_R[f]
        L = face_L[f]
        nx_f = Float64(face_nx[f]); ny_f = Float64(face_ny[f]); nz_f = Float64(face_nz[f])
        dn64 = (Float64(face_cx[f]) - Float64(cell_cx[L])) * nx_f +
               (Float64(face_cy[f]) - Float64(cell_cy[L])) * ny_f +
               (Float64(face_cz[f]) - Float64(cell_cz[L])) * nz_f
        isfinite(dn64) && dn64 > 0.0 || throw(DomainError(
            dn64,
            "OpenFOAM boundary face $f has non-positive mirror normal distance $dn64 for cell $L",
        ))
        cell_cx[g] = FT(Float64(cell_cx[L]) + 2.0 * dn64 * nx_f)
        cell_cy[g] = FT(Float64(cell_cy[L]) + 2.0 * dn64 * ny_f)
        cell_cz[g] = FT(Float64(cell_cz[L]) + 2.0 * dn64 * nz_f)
        cell_vol[g] = cell_vol[L]
    end

    # ── Build CSR ──
    cell_face_offset, cell_face_list, cell_face_sign = build_cell_face_csr(face_L, face_R, ncell_tot)
    cn_offset, cn_list, cn_dx, cn_dy, cn_dz, cn_w = build_cell_neighbor_csr(
        face_L, face_R, cell_cx, cell_cy, cell_cz, ncell_tot)

    # ── Build face_node CSR for VTK output ──
    face_node_offset = Vector{Int}(undef, nface + 1)
    face_node_offset[1] = 1
    total_fn = 0
    for f in 1:nface
        total_fn += length(face_nodes[f])
        face_node_offset[f+1] = total_fn + 1
    end
    face_node_flat = Vector{Int}(undef, total_fn)
    pos = 1
    for f in 1:nface
        for n in face_nodes[f]
            face_node_flat[pos] = n
            pos += 1
        end
    end

    # ── Upload to GPU ──
    nthreads_cell = 256
    nthreads_face = 256
    nb_cell = cld(ncell, nthreads_cell)
    nb_face = cld(nface, nthreads_face)

    @info "  OpenFOAM mesh loaded: ncell=$ncell, nface=$nface, nnode=$nnode, nghost=$nghost"

    return UnstructBlock(
        1, ncell, nface, nnode, nghost, ncell_tot,
        gpu_zeros(FT, ncell_tot, Nprim),
        gpu_zeros(FT, ncell_tot, Ncons),
        gpu_zeros(FT, ncell_tot, Ncons),
        gpu_zeros(FT, ncell),               # dt_arr
        gpu_zeros(FT, ncell_tot, Nprim, 3),
        gpu_zeros(FT, ncell_tot, Nprim),
        gpu_zeros(FT, nface, Ncons),
        gpu_zeros(FT, nface, Ncons),
        GPUArray(cell_vol),
        GPUArray(cell_cx), GPUArray(cell_cy), GPUArray(cell_cz),
        GPUArray(face_area),
        GPUArray(face_nx), GPUArray(face_ny), GPUArray(face_nz),
        GPUArray(face_cx), GPUArray(face_cy), GPUArray(face_cz),
        _to_gpu_int32(face_L), _to_gpu_int32(face_R),
        _to_gpu_int32(cell_face_offset), _to_gpu_int32(cell_face_list), GPUArray(cell_face_sign),
        _to_gpu_int32(cn_offset), _to_gpu_int32(cn_list),
        GPUArray(cn_dx), GPUArray(cn_dy), GPUArray(cn_dz), GPUArray(cn_w),
        _to_gpu_int32(face_bc_id), GPUArray(face_bc_params),
        gpu_zeros(Int32, 0), gpu_zeros(Int32, 0),
        gpu_zeros(Int32, 0), gpu_zeros(Int32, 0),
        GPUArray(node_x), GPUArray(node_y), GPUArray(node_z),
        _to_gpu_int32(face_node_offset), _to_gpu_int32(face_node_flat),
        total_fn,
        nothing, nothing, nothing,
        Int[], Int[1], Int[1], Int[], Int[], gpu_zeros(Int32, 0), gpu_zeros(Int32, 0), FT[], FT[],
        gpu_zeros(FT, 0), gpu_zeros(FT, 0),
        nb_cell, nb_face, nthreads_cell, nthreads_face,
        gpu_zeros(Int32, 1),
    )
end

# ═════════════════════════════════════════════════════════════
# OpenFOAM file format parsers
# ═════════════════════════════════════════════════════════════

function _validate_openfoam_header_format(header_str::String, filepath::String)
    stmt = IOBuffer()
    depth = 0
    in_string = false
    escaped = false
    i = firstindex(header_str)
    last_i = lastindex(header_str)
    function _check_stmt!()
        raw = strip(String(take!(stmt)))
        isempty(raw) && return
        m = match(r"^format(?:\s+|(?=\"))(.*)$"is, raw)
        if m !== nothing
            rest = strip(m.captures[1])
            token = if isempty(rest)
                ""
            elseif startswith(rest, '"')
                end_q = findnext('"', rest, nextind(rest, firstindex(rest)))
                end_q === nothing ? String(rest) : String(rest[firstindex(rest):end_q])
            else
                String(first(split(rest)))
            end
            fmt = lowercase(strip(token, ['"', ' ', '\t']))
            fmt == "ascii" || throw(ArgumentError(
                "unsupported OpenFOAM format '$token' in '$filepath': only ascii format is supported",
            ))
        end
    end
    while i <= last_i
        ch = header_str[i]
        if in_string
            write(stmt, ch)
            if escaped
                escaped = false
            elseif ch == '\\'
                escaped = true
            elseif ch == '"'
                in_string = false
            end
        elseif ch == '"'
            in_string = true
            write(stmt, ch)
        elseif ch == '{'
            depth += 1
            take!(stmt)
        elseif ch == '}'
            depth = max(0, depth - 1)
            take!(stmt)
        elseif ch == ';' && depth == 0
            _check_stmt!()
        elseif depth == 0
            write(stmt, ch)
        end
        i = nextind(header_str, i)
    end
    _check_stmt!()
    return nothing
end

@inline _is_foam_ident_byte(b::UInt8) =
    (UInt8('0') <= b <= UInt8('9')) ||
    (UInt8('A') <= b <= UInt8('Z')) ||
    (UInt8('a') <= b <= UInt8('z')) ||
    b == UInt8('_')

function _matches_foamfile_keyword(text::String, i::Int)
    n = ncodeunits(text)
    i + 7 <= n || return false
    bytes = codeunits(text)
    if i > 1 && _is_foam_ident_byte(bytes[i - 1])
        return false
    end
    if bytes[i] == UInt8('F') && bytes[i + 1] == UInt8('o') &&
       bytes[i + 2] == UInt8('a') && bytes[i + 3] == UInt8('m') &&
       bytes[i + 4] == UInt8('F') && bytes[i + 5] == UInt8('i') &&
       bytes[i + 6] == UInt8('l') && bytes[i + 7] == UInt8('e')
        i + 8 > n || !_is_foam_ident_byte(bytes[i + 8]) || return false
        return true
    end
    return false
end

function _openfoam_clean_body(filepath::String)
    text = read(filepath, String)
    body = IOBuffer()
    header = IOBuffer()
    i = firstindex(text)
    last_i = lastindex(text)
    in_header = false
    seen_header = false
    pending_foamfile = false
    brace_depth = 0
    paren_depth = 0
    body_brace_depth = 0
    in_string = false
    escaped = false
    while i <= last_i
        ch = text[i]
        ch == '\0' && throw(ArgumentError(
            "OpenFOAM file '$filepath' contains embedded NUL bytes",
        ))
        next_i = nextind(text, i)
        if in_string
            write(in_header ? header : body, ch)
            if escaped
                escaped = false
            elseif ch == '\\'
                escaped = true
            elseif ch == '"'
                in_string = false
            end
            i = next_i
            continue
        end
        if ch == '/' && next_i <= last_i
            nxt = text[next_i]
            if nxt == '/'
                nl = findnext(c -> c == '\n' || c == '\r', text, nextind(text, next_i))
                i = nl === nothing ? nextind(text, last_i) : nextind(text, nl)
                write(in_header ? header : body, ' ')
                continue
            elseif nxt == '*'
                close_pos = findnext("*/", text, nextind(text, next_i))
                close_pos === nothing && throw(ArgumentError(
                    "unterminated block comment in OpenFOAM file '$filepath'",
                ))
                i = nextind(text, last(close_pos))
                write(in_header ? header : body, ' ')
                continue
            end
        end
        if in_header
            if ch == '"'
                in_string = true
                write(header, ch)
            elseif ch == '{'
                brace_depth += 1
                write(header, ch)
            elseif ch == '}'
                brace_depth -= 1
                if brace_depth <= 0
                    in_header = false
                    seen_header = true
                    brace_depth = 0
                    header_str = String(take!(header))
                    isempty(header_str) || _validate_openfoam_header_format(header_str, filepath)
                else
                    write(header, ch)
                end
            else
                write(header, ch)
            end
            i = next_i
            continue
        end
        if pending_foamfile
            if isspace(ch)
                i = next_i
                continue
            elseif ch == '{'
                in_header = true
                pending_foamfile = false
                brace_depth = 1
                i = next_i
                continue
            else
                write(body, "FoamFile ")
                pending_foamfile = false
            end
        end
        if ch == '"'
            in_string = true
            write(body, ch)
            i = next_i
            continue
        elseif !seen_header && paren_depth == 0 && body_brace_depth == 0 &&
               ch == 'F' && _matches_foamfile_keyword(text, i)
            pending_foamfile = true
            i = i + 8
            continue
        end
        if ch == '('
            paren_depth += 1
        elseif ch == ')'
            paren_depth = max(0, paren_depth - 1)
        elseif ch == '{'
            body_brace_depth += 1
        elseif ch == '}'
            body_brace_depth = max(0, body_brace_depth - 1)
        end
        write(body, ch)
        i = next_i
    end
    in_string && throw(ArgumentError("unterminated string literal in OpenFOAM file '$filepath'"))
    in_header && throw(ArgumentError("unterminated FoamFile header in OpenFOAM file '$filepath'"))
    pending_foamfile && write(body, "FoamFile")
    return String(take!(body))
end

function _openfoam_extract_list(cleaned::AbstractString, filepath::String, kind::AbstractString)
    open_idx = nothing
    in_string = false
    escaped = false
    i = firstindex(cleaned)
    last_i = lastindex(cleaned)
    while i <= last_i
        ch = cleaned[i]
        if in_string
            if escaped
                escaped = false
            elseif ch == '\\'
                escaped = true
            elseif ch == '"'
                in_string = false
            end
        elseif ch == '"'
            in_string = true
        elseif ch == '('
            open_idx = i
            break
        elseif ch == ')'
            throw(ArgumentError("unexpected ')' before list body in OpenFOAM $kind file '$filepath'"))
        end
        i = nextind(cleaned, i)
    end
    open_idx === nothing && throw(ArgumentError(
        "invalid OpenFOAM $kind in '$filepath': missing '(' ... ')' list body",
    ))
    depth = 1
    close_idx = nothing
    i = nextind(cleaned, open_idx)
    while i <= last_i
        ch = cleaned[i]
        if in_string
            if escaped
                escaped = false
            elseif ch == '\\'
                escaped = true
            elseif ch == '"'
                in_string = false
            end
        elseif ch == '"'
            in_string = true
        elseif ch == '('
            depth += 1
        elseif ch == ')'
            depth -= 1
            if depth == 0
                close_idx = i
                break
            end
        end
        i = nextind(cleaned, i)
    end
    close_idx === nothing && throw(ArgumentError(
        "unterminated OpenFOAM $kind list body in '$filepath'",
    ))
    prefix = strip(SubString(cleaned, firstindex(cleaned), prevind(cleaned, open_idx)))
    declared_count = nothing
    if !isempty(prefix)
        parsed = tryparse(Int, prefix)
        (parsed !== nothing && parsed >= 0) || throw(ArgumentError(
            "invalid OpenFOAM $kind count '$prefix' in '$filepath'",
        ))
        declared_count = parsed
    end
    suffix = strip(SubString(cleaned, nextind(cleaned, close_idx), last_i))
    isempty(suffix) || throw(ArgumentError(
        "unexpected trailing content after OpenFOAM $kind list in '$filepath'",
    ))
    inner = SubString(cleaned, nextind(cleaned, open_idx), prevind(cleaned, close_idx))
    return declared_count, inner
end

"""Read OpenFOAM `points` file -> Matrix{FT}(nnode, 3)"""
function read_openfoam_points(filepath::String)
    cleaned = _openfoam_clean_body(filepath)
    declared_count, inner = _openfoam_extract_list(cleaned, filepath, "points")
    points = FT[]
    i = firstindex(inner)
    last_i = lastindex(inner)
    while i <= last_i
        while i <= last_i && isspace(inner[i])
            i = nextind(inner, i)
        end
        i <= last_i || break
        inner[i] == '(' || throw(ArgumentError(
            "expected '(' starting point coordinate tuple in OpenFOAM points file '$filepath'",
        ))
        tuple_start = nextind(inner, i)
        tuple_end = nothing
        j = tuple_start
        while j <= last_i
            ch = inner[j]
            if ch == ')'
                tuple_end = j
                break
            elseif ch == '('
                throw(ArgumentError(
                    "unexpected nested '(' in OpenFOAM points file '$filepath'",
                ))
            end
            j = nextind(inner, j)
        end
        tuple_end === nothing && throw(ArgumentError(
            "unterminated point tuple in OpenFOAM points file '$filepath'",
        ))
        vals = split(SubString(inner, tuple_start, prevind(inner, tuple_end)))
        length(vals) == 3 || throw(ArgumentError(
            "OpenFOAM point entry must contain 3 coordinates in '$filepath', got $(length(vals))",
        ))
        for tok in vals
            val = tryparse(Float64, tok)
            (val !== nothing && isfinite(val)) || throw(ArgumentError(
                "invalid coordinate value '$tok' in OpenFOAM points file '$filepath'",
            ))
            push!(points, FT(val))
        end
        i = nextind(inner, tuple_end)
    end
    nnode = length(points) ÷ 3
    if declared_count !== nothing && nnode != declared_count
        throw(ArgumentError(
            "OpenFOAM points count mismatch in '$filepath': declared $declared_count, parsed $nnode",
        ))
    end
    matrix = Matrix{FT}(undef, nnode, 3)
    @inbounds for k in 1:nnode
        matrix[k, 1] = points[3*k - 2]
        matrix[k, 2] = points[3*k - 1]
        matrix[k, 3] = points[3*k]
    end
    return matrix
end

"""Read OpenFOAM `faces` file -> Vector{Vector{Int}} (1-based node indices)"""
function read_openfoam_faces(filepath::String)
    cleaned = _openfoam_clean_body(filepath)
    declared_count, inner = _openfoam_extract_list(cleaned, filepath, "faces")
    faces = Vector{Vector{Int}}()
    i = firstindex(inner)
    last_i = lastindex(inner)
    while i <= last_i
        while i <= last_i && isspace(inner[i])
            i = nextind(inner, i)
        end
        i <= last_i || break
        open_idx = findnext('(', inner, i)
        open_idx === nothing && throw(ArgumentError(
            "invalid OpenFOAM face entry in '$filepath': missing '('",
        ))
        count_str = strip(SubString(inner, i, prevind(inner, open_idx)))
        n = tryparse(Int, count_str)
        (n !== nothing && n >= 3) || throw(ArgumentError(
            "invalid OpenFOAM face vertex count '$count_str' in '$filepath' (must be >= 3)",
        ))
        close_idx = nothing
        j = nextind(inner, open_idx)
        while j <= last_i
            ch = inner[j]
            if ch == ')'
                close_idx = j
                break
            elseif ch == '('
                throw(ArgumentError(
                    "unexpected nested '(' in OpenFOAM faces file '$filepath'",
                ))
            end
            j = nextind(inner, j)
        end
        close_idx === nothing && throw(ArgumentError(
            "unterminated face node list in OpenFOAM faces file '$filepath'",
        ))
        tokens = split(SubString(inner, nextind(inner, open_idx), prevind(inner, close_idx)))
        length(tokens) == n || throw(ArgumentError(
            "OpenFOAM face vertex count mismatch in '$filepath': declared $n, got $(length(tokens))",
        ))
        nodes = Vector{Int}(undef, n)
        for k in 1:n
            val = tryparse(Int, tokens[k])
            (val !== nothing && val >= 0) || throw(ArgumentError(
                "invalid node label '$(tokens[k])' in OpenFOAM faces file '$filepath'",
            ))
            nodes[k] = val + 1
        end
        push!(faces, nodes)
        i = nextind(inner, close_idx)
    end
    if declared_count !== nothing && length(faces) != declared_count
        throw(ArgumentError(
            "OpenFOAM faces count mismatch in '$filepath': declared $declared_count, parsed $(length(faces))",
        ))
    end
    return faces
end

"""Read OpenFOAM label list (owner/neighbour) -> Vector{Int} (1-based)"""
function read_openfoam_label_list(filepath::String)
    cleaned = _openfoam_clean_body(filepath)
    declared_count, inner = _openfoam_extract_list(cleaned, filepath, "labelList")
    tokens = split(inner)
    if declared_count !== nothing && length(tokens) != declared_count
        throw(ArgumentError(
            "OpenFOAM labelList count mismatch in '$filepath': declared $declared_count, parsed $(length(tokens))",
        ))
    end
    labels = Vector{Int}(undef, length(tokens))
    for k in eachindex(tokens)
        val = tryparse(Int, tokens[k])
        (val !== nothing && val >= 0) || throw(ArgumentError(
            "invalid OpenFOAM label '$(tokens[k])' in '$filepath'",
        ))
        labels[k] = val + 1
    end
    return labels
end

"""Read OpenFOAM `boundary` file -> Vector{Dict} with keys: name, type, nFaces, startFace"""
function read_openfoam_boundary(filepath::String)
    cleaned = _openfoam_clean_body(filepath)
    declared_count, inner = _openfoam_extract_list(cleaned, filepath, "boundary")
    patches = Vector{Dict{String, Any}}()
    i = firstindex(inner)
    last_i = lastindex(inner)
    while i <= last_i
        while i <= last_i && isspace(inner[i])
            i = nextind(inner, i)
        end
        i <= last_i || break
        patch_name = ""
        if inner[i] == '"'
            i = nextind(inner, i)
            name_buf = IOBuffer()
            escaped = false
            closed = false
            while i <= last_i
                ch = inner[i]
                i = nextind(inner, i)
                if escaped
                    write(name_buf, ch)
                    escaped = false
                elseif ch == '\\'
                    escaped = true
                elseif ch == '"'
                    closed = true
                    break
                else
                    write(name_buf, ch)
                end
            end
            closed || throw(ArgumentError(
                "unterminated patch name string in OpenFOAM boundary file '$filepath'",
            ))
            patch_name = String(take!(name_buf))
        else
            name_start = i
            while i <= last_i && !isspace(inner[i]) && inner[i] != '{' && inner[i] != '}'
                i = nextind(inner, i)
            end
            patch_name = String(SubString(inner, name_start, prevind(inner, i)))
        end
        isempty(patch_name) && throw(ArgumentError(
            "expected patch name in OpenFOAM boundary file '$filepath'",
        ))
        while i <= last_i && isspace(inner[i])
            i = nextind(inner, i)
        end
        (i <= last_i && inner[i] == '{') || throw(ArgumentError(
            "expected '{' for OpenFOAM boundary patch '$patch_name' in '$filepath'",
        ))
        i = nextind(inner, i)
        depth = 1
        patch = Dict{String, Any}("name" => patch_name)
        stmt = IOBuffer()
        in_string = false
        escaped = false
        while i <= last_i && depth > 0
            ch = inner[i]
            i = nextind(inner, i)
            if in_string
                depth == 1 && write(stmt, ch)
                if escaped
                    escaped = false
                elseif ch == '\\'
                    escaped = true
                elseif ch == '"'
                    in_string = false
                end
                continue
            elseif ch == '"'
                in_string = true
                depth == 1 && write(stmt, ch)
            elseif ch == '{'
                depth += 1
                take!(stmt)
            elseif ch == '}'
                depth -= 1
                if depth <= 1
                    take!(stmt)
                end
            elseif ch == ';' && depth == 1
                s = strip(String(take!(stmt)))
                if !isempty(s)
                    parts = split(s)
                    if length(parts) >= 2
                        key = String(parts[1])
                        val = strip(String(parts[2]), ['"'])
                        patch[key] = val
                    end
                end
            elseif depth == 1
                write(stmt, ch)
            end
        end
        depth == 0 || throw(ArgumentError(
            "unterminated block for OpenFOAM boundary patch '$patch_name' in '$filepath'",
        ))
        for required_key in ("type", "nFaces", "startFace")
            haskey(patch, required_key) || throw(ArgumentError(
                "OpenFOAM boundary patch '$patch_name' in '$filepath' is missing '$required_key'",
            ))
        end
        n_faces = tryparse(Int, string(patch["nFaces"]))
        start_face = tryparse(Int, string(patch["startFace"]))
        (n_faces !== nothing && n_faces >= 0) || throw(ArgumentError(
            "invalid nFaces '$(patch["nFaces"])' in OpenFOAM boundary patch '$patch_name'",
        ))
        (start_face !== nothing && start_face >= 0) || throw(ArgumentError(
            "invalid startFace '$(patch["startFace"])' in OpenFOAM boundary patch '$patch_name'",
        ))
        patch["nFaces"] = n_faces
        patch["startFace"] = start_face
        push!(patches, patch)
    end
    if declared_count !== nothing && length(patches) != declared_count
        throw(ArgumentError(
            "OpenFOAM boundary patch count mismatch in '$filepath': declared $declared_count, parsed $(length(patches))",
        ))
    end
    return patches
end
