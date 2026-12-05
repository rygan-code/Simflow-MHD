# Native structured pipe launcher; settings live in config/cases/pipe_no_cebl/.
include(joinpath(@__DIR__, "..", "case_builders", "pipe_case.jl"))
run_pipe_case(:pipe_no_cebl; project_root=abspath(joinpath(@__DIR__, "..", "..")))
