# WP2.2 Mishra owner-cell Hodge comparison

Date: 2026-08-20
Case: `Mishra2025MagneticNozzle`, tiny Cartesian slab, CPU, `B0=0.0125 T`
Target: global/local cell `(1,10,1)` / `(1,10,1)`
Run: one-step short-window audit with
`OPENCFD_CT_LOCAL_ENERGY_AUDIT=true` and `--time 1e-8 --dt 2e-9`.

The new read-only owner-cell adapter sampled the production six face fluxes,
metric face vectors, and frozen background face fluxes. The reported Hodge
quantity is magnetic-energy density, so it is directly comparable to the
legacy LSQ2 density audit.

| RK stage | legacy LSQ2 ΔME (perturbation only) | Hodge ΔME (total B) | Hodge quadratic residual |
|---:|---:|---:|---:|
| 1 | `+7.77574961e-01` | `+3.16355416e+01` | `+2.84217094e-14` |
| 2 | `-6.12913328e-01` | `-1.79594378e+01` | `-4.83169060e-13` |
| 3 | `+4.99499964e-01` | `+1.42731599e+01` | `-2.84217094e-14` |

The Hodge endpoint densities were:

```text
stage 1: 2085.95206 -> 2117.58760 J/m^3
stage 2: 2117.58760 -> 2099.62816 J/m^3
stage 3: 2099.62816 -> 2113.90132 J/m^3
```

The quadratic residual is at floating-point roundoff, confirming that the
local Hodge operator and midpoint increment are internally consistent. The
large difference from the legacy increment is therefore not a failure of the
Hodge algebra. It is a representation mismatch: the old local audit uses
`b`-only magnetic energy, while the total-energy/pressure path includes
`|B0|^2 + 2 B0·b + |b|^2`.

This is diagnostic evidence only. No `U5` flux, pressure, positivity, CT
writer, or task-graph ordering was changed by this run.

## Re-run verification (2026-08-23, WP2 formal gate audit)

The authoritative production six-face comparison was re-run read-only on the
current working tree (CPU, same one-step window) with:

```bash
cd cases/mishra2025_magnetic_nozzle
OPENCFD_DEVICE=cpu \
OPENCFD_CT_LOCAL_ENERGY_AUDIT=on \
OPENCFD_CT_LOCAL_ENERGY_AUDIT_CELL=1,10,1 \
OPENCFD_CT_LOCAL_ENERGY_AUDIT_FILE=phase1e/wp22_mishra_cell1101_v3_recheck.dat \
julia +1.12.1 --project=<repo> run_case.jl 1 --time 1e-8 --dt 2e-9
```

The re-run data (`wp22_mishra_cell1101_v3_recheck.dat`) is **bit-identical** to
the original `wp22_mishra_cell1101_v2.dat` for all three RK stages
(non-comment lines diff cleanly). The Hodge `ΔME` total-B values are
`+31.6355 / -17.9594 / +14.2732 J/m^3` vs legacy perturbation-only LSQ2
`+0.7776 / -0.6129 / +0.4995 J/m^3`, with the Hodge quadratic residual at
roundoff (`<= 5e-13`). The difference is the split-field representation
mismatch (`B0·b` and `|B0|²` omitted by the old b-only audit), not a Hodge
operator inconsistency.

This closes the WP2.2 owner-cell comparison gate with reproducible evidence.
The comparison is **read-only / observational**: the compatible
`ct_magnetic_energy_mode = :compatible_hodge` remains a contract marker, and
the production `U5` flux, pressure/positivity, CT writer, and task-graph order
were not altered.

## Consequence for WP2.3

The compatible production path must choose one total-energy convention and use
it consistently. For split-field runs, the candidate energy correction must
be based on the same total face flux tuple `Phi_b + Phi_0` used by the Hodge
operator. Replacing the old perturbation-only increment with a total-B
increment is not yet authorized: the paired Riemann electromagnetic flux and
shared-face power ledger still have to be wired and checked first.
