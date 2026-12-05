# Lorzel-Mikellides / Sheth convenience entry over the native configuration API.
using Simflow
include(joinpath(@__DIR__,"..","case_builders","magnetic_nozzle_case.jl"))
if abspath(PROGRAM_FILE)==@__FILE__
    project_root=abspath(joinpath(@__DIR__,"..",".."))
    config=build_magnetic_nozzle_case(ARGS;project_root)
    Simflow.run_case!(config;project_root,validate_only="--validate-only" in ARGS)
end
