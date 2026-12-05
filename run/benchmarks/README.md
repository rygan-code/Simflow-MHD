# Structured benchmark runners

The single-block launchers describe a `BENCHMARK_CASE` and pass it through
`build_benchmark_case` in `_structured_case_config.jl`. The resulting `CaseConfig`
runs through `Simflow.run_case!`, which owns solver initialization and cleanup.
The wrapper accepts a positional step count, `--validate-only`,
`OPENCFD_DEVICE`, and `OPENCFD_WRITE_OUTPUT`.

Physics, time limits, output, mesh boundaries, and numerical choices become the
corresponding case sections. Additional structured model settings belong in an
explicit `parameters` named tuple or dictionary with canonical parameter names.
Custom initializers and diagnostic hooks belong in `extensions`, a list of Julia
files resolved relative to the project root. The native runtime includes those
files after loading the solver and before initializing the flow state.

Validation checks configuration without creating solver globals in the including
module. Tests that need a loaded runtime should include `_structured_case_config.jl`,
build a configuration, and call `Simflow.prepare_case(config; project_root=ROOT)`.
Runtime-specific functions and constants belong to the prepared state's `runtime`
module. A completed `run_case!` result exposes `blocks`, `time`, `steps`, and `runtime`.
