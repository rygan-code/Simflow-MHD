# Mishra & Gurugubelli (2025) — Magnetic-Nozzle Minimal Reproduction

Minimal runnable reproduction of

> A. Mishra and G. P. S. Gurugubelli, *Development of an OpenFOAM-based
> Magnetohydrodynamic Solver for Magnetic Nozzle Simulations*, AIAA Aviation
> Forum and ASCEND 2025, Las Vegas, NV, 10.2514/6.2025-3807.

in **Simflow** (Julia/CUDA structured FVM) — **not** OpenFOAM. The
target is the paper's 2.5D axisymmetric, time-accurate, single-fluid
resistive-MHD magnetic-nozzle configuration, attached-acceleration phase only
(no detachment studies).

> ⚠️ **Fidelity statement.** Only the quantities printed in the paper are
> used as given (domain 0.00125×0.00125 m, inlet radius 6.25e-5 m, T=5 eV,
> U=5268 m/s, B0 ∈ {0.0125, 0.025, 0.05, 0.1} T, initial dt=1e-7 s, adaptive
> time stepping, Spitzer/uniform-σ=1e5 S/m resistivity models, 110/220/440
> cells per side meshes). Every missing quantity (inlet pressure/density,
> domain background state, coil geometry/current, gas species, viscosity) is
> a **reproduction assumption** collected in
> [docs/reproduction_notes.md](docs/reproduction_notes.md) and marked
> `ASSUMPTION` in the sources. Nothing not reported by the paper is claimed
> to be paper data.

## Status

The isolated case and its physics/config are implemented. The periodic CT
corner failure and several distinct low-beta split-field inconsistencies have
been resolved. A historical low-order paper-grid control with a uniform
`u=5268 m/s` domain reached 10000 CUDA steps, but only `5.16e-9 s` of physical
time. A later high-order audit showed that interpreting the inlet-exterior
patch as an impermeable reflected-normal-velocity wall is incompatible with
the locked uniform moving-domain initial state. The paper instead states
`dU/dn=0` on that dielectric patch. The reproduction now uses that reported
zero-gradient velocity condition while retaining the established uniform
`u=5268 m/s` initial state and `xc=0` coil assumption. On the 100x100x2 CUDA
diagnostic grid, the `B0=0.1 T` WENO7/HLLD/POINT6/CT7 path with sixth-order
resistive spatial discretization completed 1000 strict no-floor steps with an
essentially constant CFL time step. This is a numerical stability gate, not a
paper steady-state or cross-code validation claim.

## Quick start (CPU)

```bash
cd cases/mishra2025_magnetic_nozzle

# 1) build a smoke mesh (default = 110/side; --tiny = 100/side;
#    --paper = 220/side; --wedge selects the r-z wedge variant)
julia gen_mesh.jl --tiny

# 2) run a short uniform-resistive smoke
julia run_case.jl 30 --tiny --resistive --b0 0.1 \
  --time 1e-7 --dt 1e-11 --hlld-plm

# 3) validate the generated output
julia check_results.jl 30 --b0 0.1
```

The `JULIA_LOAD_PATH` invocation is required because the package is the repo
root itself and the committed `Manifest.toml` is stale for this depot; see
`smoke.sh` for the exact environment line.
`OPENCFD_DEVICE=cuda` runs on GPU when available.

Options of `run_case.jl`:

| option | meaning |
|---|---|
| `<nsteps>` | number of time steps (positional integer) |
| `--b0 <T>` | external coil-field normalization, 0.0125/0.025/0.05/0.1 |
| `--resistive` | uniform-resistive MHD (σ=1e5 S/m, η_diff=1/(σμ₀)≈7.956 m²/s, RKL2 Strang split integration); default = ideal MHD |
| `--paper` | use the 220/side mesh (`gen_mesh.jl --paper` first) |
| `--tiny` | use the 100/side mesh |
| `--time <s>` | physical stop time |
| `--dt <s>` | CFL-safe first time step (explicit solver; §5.8) |
| `--cfl <value>` | adaptive explicit CFL (default 0.25; audited high-order run used 0.1) |
| `--high-order` | WENO7 + HLLD + POINT6 + CT7 and sixth-order resistive spatial operator |

The paper does not report the domain initial velocity or numerical coil
geometry. The locked reproduction defaults use
`OPENCFD_MISHRA_INITIAL_VELOCITY=5268` and
`OPENCFD_MISHRA_COIL_CENTER=0`. These may be overridden for explicitly
labelled A/B audits, but a run with changed initial field does not satisfy the
stability gate. Set
`OPENCFD_MISHRA_DIELECTRIC_ZERO_GRADIENT_VELOCITY=false` only to reproduce the
non-paper reflected-normal-velocity negative control.

Outputs land in `PLT/` (XDMF + HDF5, ParaView-ready) inside this directory.

## Files

| file | purpose |
|---|---|
| `gen_mesh.jl` | single-block mesh generator (2.5-D Cartesian slab default; `--wedge` faithful r-z wedge) with geometry self-tests |
| `run_case.jl` | solver entry point (ideal / uniform-resistive, B0 sweep) |
| `check_results.jl` | post-run probe: positivity, jet, induced B, divB, mass conservation |
| `smoke.sh` | end-to-end mesh and short time-march smoke |
| `docs/reproduction_notes.md` | detailed assumption table, numerical closure and physical gaps |

Core edits (additive only, reported):
- `src/physics/initial_conditions/initial_conditions.jl` — `Mishra2025MagneticNozzle` initial-state branch (configurable interior u + ρ,T; locked case default u=5268 m/s)
- `src/physics/boundary_conditions/boundary_types.jl` — `BC_MHD_AXIS_INLET_DIELECTRIC` + `BCP_MN_RIN` slot
- `src/physics/boundary_conditions/structured_boundary.jl` — hybrid inlet+dielectric-wall BC branch + CT fixed-background classification
- `src/physics/initial_conditions/external_magnetic_field.jl` — the new BC in the prescribed/gap-preserving external-field family

## Physics in one paragraph

Plasma (fully ionized argon assumed) enters at T=5 eV, U=5268 m/s through a
circular duct of radius 6.25e-5 m at the bottom-left corner of a 0.00125 m
square r-z domain; the axis (r=0) is symmetry, the left wall above the inlet
uses the paper's zero-normal-gradient velocity/B dielectric condition, while
top and right are zero-gradient outlets. A steady single
coil (assumed finite solenoid normalized to B0 at the inlet center) provides
the guiding field; the induction equation evolves only the induced field with
the coil field frozen (background splitting), with Lorentz force and Joule
heating in the momentum/energy equations, resistive diffusion per the paper's
uniform-σ model. The azimuth is resolved as a 2-cell periodic wedge, the
structured-code analogue of the paper's OpenFOAM wedge front/back conditions.
