# Constrained transport operator stack. Implementation files are grouped by physical responsibility.

include(joinpath(@__DIR__, "ct_face_initialization.jl"))
include(joinpath(@__DIR__, "ct_ideal_emf.jl"))
include(joinpath(@__DIR__, "ct_resistive_fluxes.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "parallel", "halo", "ct_periodic_halo.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "physics", "boundary_conditions", "ct_edge_boundary.jl"))
include(joinpath(@__DIR__, "ct_face_evolution.jl"))
include(joinpath(@__DIR__, "ct_cell_recovery.jl"))
include(joinpath(@__DIR__, "..", "energy", "ct_energy_closure.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "physics", "boundary_conditions", "ct_face_boundary.jl"))
