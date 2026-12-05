# Mishra & Gurugubelli reproduction. Generate the mesh with gen_mesh.jl first.
using Simflow
include(joinpath(@__DIR__,"..","..","run","case_builders","magnetic_nozzle_case.jl"))
if abspath(PROGRAM_FILE)==@__FILE__
    project_root=abspath(joinpath(@__DIR__,"..",".."))
    config=build_mishra_nozzle_case(ARGS;project_root)
    Simflow.run_case!(config;project_root,validate_only="--validate-only" in ARGS)
end
