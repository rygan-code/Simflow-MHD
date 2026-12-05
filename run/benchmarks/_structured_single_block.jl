@isdefined(BENCHMARK_CASE) || error("BENCHMARK_CASE must be defined before loading the runner")
include(joinpath(@__DIR__, "_structured_case_config.jl"))
const _benchmark_project_root = abspath(joinpath(@__DIR__, "..", ".."))
const _benchmark_config = build_benchmark_case(BENCHMARK_CASE; project_root=_benchmark_project_root)
const _benchmark_validate_only = "--validate-only" in ARGS
const _benchmark_run = Simflow.run_case!(_benchmark_config;
    project_root=_benchmark_project_root, validate_only=_benchmark_validate_only)
if _benchmark_validate_only
    println("BENCHMARK_CONFIG_VALID name=$(_benchmark_config.name) " *
        "cells=$(join(_benchmark_config.mesh.cells, 'x')) device=$(_benchmark_config.backend.device)")
else
    global _structured_single_block_result = (
        _benchmark_run.blocks, _benchmark_run.time, _benchmark_run.steps)
end
