using StaticArrays, LinearAlgebra

include(joinpath(@__DIR__, "core", "relativistic", "units.jl"))

include(joinpath(@__DIR__, "physics", "relativistic", "equation_of_state.jl"))
include(joinpath(@__DIR__, "physics", "relativistic", "spacetime.jl"))
include(joinpath(@__DIR__, "physics", "relativistic", "model.jl"))
include(joinpath(@__DIR__, "physics", "relativistic", "state_conversion.jl"))
include(joinpath(@__DIR__, "physics", "relativistic", "physical_flux.jl"))
include(joinpath(@__DIR__, "physics", "relativistic", "rmhd_model.jl"))
include(joinpath(@__DIR__, "physics", "relativistic", "rmhd_state.jl"))
include(joinpath(@__DIR__, "physics", "relativistic", "rmhd_flux.jl"))
include(joinpath(@__DIR__, "physics", "relativistic", "rmhd_wave_bounds.jl"))
include(joinpath(@__DIR__, "core", "relativistic", "magnetic_ct_state_2d.jl"))
include(joinpath(@__DIR__, "numerics", "relativistic", "primitive_recovery.jl"))
include(joinpath(@__DIR__, "numerics", "relativistic", "rmhd_recovery_state.jl"))
include(joinpath(@__DIR__, "numerics", "relativistic", "rmhd_primitive_recovery.jl"))
include(joinpath(@__DIR__, "numerics", "relativistic", "hll_flux.jl"))
include(joinpath(@__DIR__, "numerics", "relativistic", "rmhd_hll_flux.jl"))
include(joinpath(@__DIR__, "numerics", "relativistic", "rmhd_hlld_flux.jl"))
include(joinpath(@__DIR__, "numerics", "relativistic", "muscl_reconstruction.jl"))
include(joinpath(@__DIR__, "numerics", "relativistic", "rmhd_muscl_reconstruction.jl"))
include(joinpath(@__DIR__, "numerics", "relativistic", "rmhd_weno5_reconstruction.jl"))
include(joinpath(@__DIR__, "numerics", "ct", "magnetic", "ct_stokes_update.jl"))
include(joinpath(@__DIR__, "numerics", "relativistic", "ct_operators_2d.jl"))
include(joinpath(@__DIR__, "numerics", "relativistic", "ct_reconstruction_2d.jl"))
include(joinpath(@__DIR__, "numerics", "relativistic", "uct_hll_2d.jl"))
include(joinpath(@__DIR__, "time", "relativistic", "ssprk3.jl"))
include(joinpath(@__DIR__, "time", "relativistic", "rmhd_combination.jl"))
include(joinpath(@__DIR__, "time", "relativistic", "ct_combination_2d.jl"))
include(joinpath(@__DIR__, "solver", "relativistic", "rmhd_spatial_operator_2d.jl"))
include(joinpath(@__DIR__, "solver", "relativistic", "rmhd_ct_initialization.jl"))

export GammaLawEOS, MinkowskiCartesian, IdealHydro, spacetime_metric
export RelativisticUnits, rmhd_primitive_from_si, rmhd_primitive_to_si
export primitive_is_admissible, conservative_is_admissible, lorentz_factor
export primitive_to_conservative, recover_primitive, conservative_to_primitive
export RecoverySuccess, RecoveryInvalidState, RecoveryNoConvergence
export RecoveryPrecisionLoss
export physical_flux, characteristic_speeds, hll_flux, hlld_flux
export reconstruct_muscl, reconstruct_weno5
export IdealMagnetofluid, electromagnetic_state
export signal_speed_bounds
export MagneticCTState2D, magnetic_ct_state, ct_divergence, ct_curl_2d, ct_fluxes_from_potential
