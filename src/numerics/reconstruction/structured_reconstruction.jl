# Structured face reconstruction stack, ordered by helper dependencies.

include(joinpath(@__DIR__, "..", "..", "core", "config", "ct_flux_capture_config.jl"))
if !@isdefined(CT_DIAGNOSTIC_FLAGS_LOADED)
    include(joinpath(@__DIR__, "..", "..", "core", "config", "ct_diagnostic_flags.jl"))
end
@static if (!@isdefined(ENABLE_DIAGNOSTICS_MODULE) || ENABLE_DIAGNOSTICS_MODULE) && CT_INTERFACE_TRACE_ENABLED
    include(joinpath(@__DIR__, "..", "..", "diagnostics", "ct", "capture", "ct_interface_trace_capture.jl"))
end
include(joinpath(@__DIR__, "..", "ct", "energy", "ct_dual_energy_interface.jl"))
include(joinpath(@__DIR__, "..", "ct", "ct_flux_capture.jl"))
@static if !@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE
    include(joinpath(@__DIR__, "..", "ct", "magnetic", "ct_background_reconstruction.jl"))
else
    if !@isdefined(ct_cell_state_component) && @isdefined(equation_type) &&
       @isdefined(ct_mode) && @isdefined(Nhydro)
        include(joinpath(@__DIR__, "..", "..", "core", "state", "state_conversion.jl"))
    end
    @inline _structured_state_component(U, Q, i, j, k, n) =
        ct_cell_state_component(U, Q, i, j, k, n)
end
include(joinpath(@__DIR__, "..", "fluxes", "structured_flux_blending.jl"))
include(joinpath(@__DIR__, "weno_zq_blend.jl"))
@static if !@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE
    include(joinpath(@__DIR__, "..", "ct", "magnetic", "ct_characteristic_reconstruction.jl"))
    include(joinpath(@__DIR__, "..", "ct", "magnetic", "ct_fofc_flux.jl"))
end
include(joinpath(@__DIR__, "structured_characteristic_reconstruction.jl"))
include(joinpath(@__DIR__, "structured_conservative_reconstruction.jl"))
include(joinpath(@__DIR__, "..", "stabilization", "structured_topology_protection.jl"))
