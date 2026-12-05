# === Structured resistive magnetic, energy and workspace borrows ===
# These shallow immutable bindings refer to existing Block/resource-owner
# arrays. They neither allocate numerical storage nor publish/restore a state.
# Call only inside the original branch/lookup window; disabled paths do not
# acquire RKL2, ledger, POINT6 or Hodge resources.

"""Borrow evolved face fluxes, the existing _n template, line EMF and fixed B0."""
@inline resistive_magnetic_state(block) = (
    current=(x=block.Bx_face, y=block.By_face, z=block.Bz_face),
    base=(x=block.Bx_face_n, y=block.By_face_n, z=block.Bz_face_n),
    emf=(x=block.Ex_edge, y=block.Ey_edge, z=block.Ez_edge),
    background=(x=block.B0x_face, y=block.B0y_face, z=block.B0z_face),
    background_cell=block.B0_cell,
)

"""Borrow the same cell energy candidate, existing template and optional carriers."""
@inline resistive_energy_state(block) = (
    conserved=block.U, step_base=block.Un,
    perturbation=block.E_pert, auxiliary=block.rho_e_aux,
)

"""Borrow shared Fv; only the current block's prepared values are valid."""
@inline resistive_face_flux_workspace(workspace) = (
    x=workspace.shared_Fvx, y=workspace.shared_Fvy, z=workspace.shared_Fvz,
)

"""Borrow shared cell EMF; Hodge does not give these buffers a valid new value."""
@inline resistive_cell_emf_workspace(workspace) = (
    x=workspace.shared_cc_ex, y=workspace.shared_cc_ey, z=workspace.shared_cc_ez,
)

"""Borrow split-field Q scratch only when the original split branch needs it."""
@inline resistive_perturbation_scratch(workspace) = workspace.shared_resistive_q

"""Keep the original per-block Hodge lookup and its NamedTuple array identities."""
@inline resistive_hodge_workspace(workspace, block_id) =
    workspace.resistive_hodge_buffers[block_id]

"""Borrow dedicated pure resistive edge-EMF buffer when allocated, else fall back to block EMFs."""
@inline function resistive_explicit_edge_emf(workspace, block_id, block)
    buffers = hasproperty(workspace, :resistive_edge_buffers) ?
        workspace.resistive_edge_buffers : nothing
    if buffers !== nothing && haskey(buffers, Int(block_id))
        buf = buffers[Int(block_id)]
        return (x=buf.ex, y=buf.ey, z=buf.ez)
    end
    return resistive_magnetic_state(block).emf
end

"""Borrow optional 1-layer Hodge halo communication plan if present."""
@inline resistive_hodge_halo_plan(communication) =
    hasproperty(communication, :resistive_hodge_halo_plan) ?
        communication.resistive_hodge_halo_plan : nothing

"""Keep the original RKL2 lookup; this is not an owner or a copied history."""
@inline resistive_rkl2_buffers(workspace, block_id) = workspace.rkl2_buffers[block_id]

"""RKL2 magnetic history: previous2 and the complete first-stage face value."""
@inline resistive_rkl2_magnetic_history(buffers) = (
    previous2=(x=buffers.bx_previous2, y=buffers.by_previous2, z=buffers.bz_previous2),
    first_value=(x=buffers.bx_first, y=buffers.by_first, z=buffers.bz_first),
)

"""
RKL2 energy history. first_increment is the weighted first RHS increment,
not the complete first-stage value. With E_pert, previous2 stores E_pert,
step_base=Un[5] remains total energy, and perturbation_base is separate.
"""
@inline resistive_rkl2_energy_history(buffers) = (
    previous2=buffers.energy_previous2, first_increment=buffers.energy_first,
    perturbation_base=buffers.perturbation_base,
)

"""Borrow interior internal-energy ledger; first_value is a complete value."""
@inline resistive_rkl2_internal_ledger(buffers) = (
    current=buffers.internal_current, base=buffers.internal_base,
    previous2=buffers.internal_previous2, first_value=buffers.internal_first,
    joule_rate=buffers.joule_rate,
)

# Leaf borrows preserve the earlier Joule-only and later POINT6-only guards.
@inline resistive_rkl2_joule_rate(buffers) = buffers.joule_rate
@inline resistive_rkl2_joule_rate(workspace, block_id) =
    workspace.rkl2_buffers[block_id].joule_rate
@inline resistive_rkl2_internal_padded(buffers) = buffers.internal_padded
@inline resistive_rkl2_internal_padded(workspace, block_id) =
    workspace.rkl2_buffers[block_id].internal_padded
