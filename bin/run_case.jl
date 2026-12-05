#!/usr/bin/env julia
using Simflow

if abspath(PROGRAM_FILE)==@__FILE__
    Simflow.run_case_cli(ARGS;project_root=abspath(joinpath(@__DIR__,"..")))
end
