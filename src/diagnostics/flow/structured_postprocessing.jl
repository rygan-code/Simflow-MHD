# Structured flow statistics, probes and interface diagnostics.

include(joinpath(@__DIR__, "flow_statistics.jl"))
include(joinpath(@__DIR__, "..", "..", "io", "probes.jl"))
include(joinpath(@__DIR__, "..", "checks", "checkerboard_diagnostic.jl"))
