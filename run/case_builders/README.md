# Native pipe case launchers

`pipe_case.jl` loads complete case directories under `config/cases/pipe_*/`.
The baseline, production and verification scripts select a document and call
`Simflow.run_case!`. Edit the case document to change physical and numerical
settings; each document also runs directly through `bin/run_case.jl`.

All launchers accept a positional step limit, `--mesh_dir`, `--cfl`,
`--step_plt`, `--step_chk`, `--restart`, `--device`, and `--validate-only`.
Options with values accept either `--name=value` or `--name value`.
`OPENCFD_DEVICE` and `OPENCFD_WRITE_OUTPUT` provide explicit wrapper overrides.
RPO execution requires `--init_rpo`, `--save_rpo`, and `--run_time` together.

The baseline's configured default is a 100-unit physical-time run with a
50,000,000-step ceiling; a positional step count limits it directly. The three
production cases default to 1000 steps and restart `500000`; use `--restart=none`
for a fresh run. Case B uses constant rotation, Case C disables differential
rotation, and the differential-rotation case increases the rotation from zero.
The verification case disables CEBL and uses streamwise periodicity.

The baseline DSRFG extension initializes its physical inflow spectrum inside
the native case runtime from the declared numeric parameters. MPI ownership,
device selection, mesh loading and partitioning belong to the native lifecycle.
