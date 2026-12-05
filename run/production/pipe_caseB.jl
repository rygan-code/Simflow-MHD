# Native structured pipe launcher; settings live in config/cases/pipe_caseB/.
include(joinpath(@__DIR__, "..", "case_builders", "pipe_case.jl"))
run_pipe_case(:pipe_caseB; project_root=abspath(joinpath(@__DIR__, "..", "..")))
