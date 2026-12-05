# Structured state evolution kernel stack.

include(joinpath(@__DIR__, "..", "..", "core", "state", "state_conversion.jl"))
include(joinpath(@__DIR__, "structured_state_updates.jl"))
include(joinpath(@__DIR__, "structured_cfl.jl"))
include(joinpath(@__DIR__, "..", "..", "numerics", "stabilization", "structured_filters.jl"))
include(joinpath(@__DIR__, "source_updates.jl"))
@static if !@isdefined(ENABLE_DIAGNOSTICS_MODULE) || ENABLE_DIAGNOSTICS_MODULE
    include(joinpath(@__DIR__, "..", "..", "diagnostics", "flow", "time_average.jl"))
end
