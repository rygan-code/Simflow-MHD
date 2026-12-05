# Short-lived, shallow borrows for the unstructured SSP-RK3 stage.
# The block remains the owner; no array, topology, clock or epoch is copied.

"""
    UnstructuredFieldBorrow

Describe a borrowed array's spatial site and mathematical representation.
`values` is the original array, including its original ghost/cache entries.
The immutable binding does not prevent the existing numerical writer from
modifying that array. Component-dependent units are named contracts, not a
claim that every component has one unit or that every entry is current.
"""
struct UnstructuredFieldBorrow{A}
    values::A
    site::Symbol
    representation::Symbol
    units::Symbol
    orientation::Symbol
    authority::Symbol
end

"""
    UnstructuredEntityRanges

Owned cells and all ghost cells use the current block's contiguous layout.
MPI and periodic subsets are borrowed explicit maps: MPI ghosts need not be
the first or last part of the ghost interval. In particular, the Cartesian
partition path can have a physical x-low ghost before an MPI x-high ghost.
All local faces/edges are participating entities, not exclusive-rank ranges.
`periodic_ghosts`/`periodic_sources` retain the backend's original index arrays;
constructing this borrow neither reads device entries nor stages them to host.
"""
struct UnstructuredEntityRanges{M,P,S}
    owned_cells::UnitRange{Int}
    ghost_cells::UnitRange{Int}
    local_cells::UnitRange{Int}
    local_faces::UnitRange{Int}
    local_edges::UnitRange{Int}
    mpi_ghosts::M
    periodic_ghosts::P
    periodic_sources::S
end

function unstructured_entity_ranges(block)
    edge_count = block.ct === nothing ? 0 : block.ct.nedge
    return UnstructuredEntityRanges(
        1:block.ncell, (block.ncell + 1):block.ncell_tot,
        1:block.ncell_tot, 1:block.nface, 1:edge_count,
        block.mpi_recv_list, block.periodic_ghost_cells, block.periodic_source_cells,
    )
end

# This predicate uses the existing host MPI receive-index plan. Physical and
# periodic boundary entities remain defined by their BC/periodic maps, not by
# assuming a second contiguous ghost interval or inspecting device entries.
is_unstructured_mpi_ghost(ranges::UnstructuredEntityRanges, cell::Int) =
    cell in ranges.mpi_ghosts

"""
    unstructured_field_borrows(block)

Borrow cell, face and optional CT fields at their native sites. U is the FV
cell-average carrier; Q is a recovered central primitive representative.
With CT, U's magnetic slots are derived from the authoritative oriented face
flux, and the compatibility GLM slot is zeroed by recovery. F/Fv include area
but no dt/RK weight; phi includes area, EMF includes edge length but no dt.
`cell_vol` is actual volume, unlike the structured inverse-volume field.

These declarations do not establish runtime array epochs, numerical accuracy,
exclusive ownership of shared faces/edges or a failure rollback guarantee.
"""
function unstructured_field_borrows(block)
    cell_authority = block.ct === nothing ? :owned_conservative :
        :owned_fluid_with_derived_ct_magnetic
    cells = (
        conservative = UnstructuredFieldBorrow(block.U, :cell, :cell_average,
            :conservative_component_units, :cartesian_components, cell_authority),
        primitive = UnstructuredFieldBorrow(block.Q, :cell, :central_representative,
            :primitive_component_units, :cartesian_components, :derived_or_ghost_cache),
        rk_base = UnstructuredFieldBorrow(block.Un, :cell, :rk_base_cell_average,
            :conservative_component_units, :cartesian_components, :step_base),
        gradient = UnstructuredFieldBorrow(block.grad, :cell, :primitive_gradient,
            :primitive_component_per_length, :cartesian_derivative_axes, :workspace),
        limiter = UnstructuredFieldBorrow(block.reconstruction_limiter, :cell,
            :reconstruction_multiplier, :dimensionless, :componentwise, :workspace),
        stability_scratch = UnstructuredFieldBorrow(block.dt_arr, :cell,
            :speed_then_cfl_interval, :phase_dependent_speed_or_time, :none, :workspace),
        volume = UnstructuredFieldBorrow(block.cell_vol, :cell, :volume_integral,
            :length_cubed, :none, :geometry),
    )
    faces = (
        inviscid_flux = UnstructuredFieldBorrow(block.F_faces, :face,
            :normal_flux_times_area, :conservative_component_volume_per_time,
            :local_left_to_right, :stage_transport),
        dissipative_flux = UnstructuredFieldBorrow(block.Fv_faces, :face,
            :normal_flux_times_area, :conservative_component_volume_per_time,
            :local_left_to_right, :stage_transport),
    )
    ct = block.ct
    magnetic = ct === nothing ? nothing : (
        face_flux = UnstructuredFieldBorrow(ct.phi_faces, :face,
            :magnetic_flux_integral, :tesla_length_squared, :local_left_to_right,
            :magnetic_evolution),
        face_base = UnstructuredFieldBorrow(ct.phi_backup, :face,
            :rk_base_magnetic_flux_integral, :tesla_length_squared,
            :local_left_to_right, :step_base),
        edge_emf = UnstructuredFieldBorrow(ct.edge_emf, :edge,
            :electric_line_integral, :tesla_length_squared_per_time,
            :local_node_start_to_end, :stage_transport),
    )
    return (; cells, faces, magnetic)
end

"""
    UnstructuredStageContext

An immutable, operation-local view created after the original step seed.
Scalars are the already selected dt, GLM speed and original RK coefficient;
`stage` is the SSP-RK stage index, not a physical clock or an accepted epoch.
Block, communicator, arrays and explicit index plans are borrowed by identity.
The outer UnstructuredRunState continues to own accepted control and lifecycle.
"""
struct UnstructuredStageContext{B,C,R,F}
    block::B
    step::Int
    stage::Int
    dt::FT
    rk_a::FT
    ch_glm::FT
    order::Int
    riemann_id::Int32
    comm::C
    gpu_aware::Bool
    ranges::R
    fields::F
end

function unstructured_stage_context(block;
                                    step::Int, stage::Int, dt::FT, rk_a::FT,
                                    ch_glm::FT, order::Int, riemann_id::Int32,
                                    comm=nothing, gpu_aware::Bool=false)
    return UnstructuredStageContext(block, step, stage, dt, rk_a, ch_glm,
        order, riemann_id, comm, gpu_aware, unstructured_entity_ranges(block),
        unstructured_field_borrows(block))
end
