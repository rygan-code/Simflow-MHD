# Native structured pipe launcher; settings live in config/cases/pipe_baseline/.
include(joinpath(@__DIR__, "..", "case_builders", "pipe_case.jl"))
run_pipe_case(:pipe_baseline; project_root=abspath(joinpath(@__DIR__, "..", "..")))
