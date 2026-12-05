# Reproduction Notes — Mishra & Gurugubelli (2025) Magnetic Nozzle

Companion to `run_case.jl` / `gen_mesh.jl` in this directory. Every
REPRODUCTION ASSUMPTION below corresponds to a quantity the paper does **not**
report; these are engineering choices for a minimal runnable case, never
paper data.

## 1. Paper → solver equation mapping

Paper equations (arts. III, V) — compressible Navier–Stokes + induction:

```
∂ρ/∂t + ∇·(ρU) = 0
∂(ρU)/∂t + ∇·(ρU⊗U) = −∇p + ∇·τ + ρg + J×(B+B0),   τ viscous stress
∂(ρE)/∂t + ∇·[U(ρE+p)] = ∇·(α∇T) + S_H + ηJ²
p = ρRT
∂B/∂t = ∇×(u×(B+B0)) + (η/μB)ΔB
```

Implementing solver (Simflow): conservative finite-volume CT-MHD
(HLLD + edge EMF), SI units, B in Tesla, MU0 = 4πe-7; the external coil field
is a **frozen background** (`external_magnetic_background_splitting = true`):
B0 is supplied from a divergence-free vector potential at t=0 and kept
time-independent, while the CT face field evolves the *induced* B. This
matches the paper's use of B0 as an externally applied constant field in the
induction/momentum equations. Total-energy closure uses B_total = B0 + B_ind
(background field energy included in the initial total energy).

Differences vs the paper's numerics (PIMPLE/rhoPimpleFoam): this solver is
explicit SSP-RK3 with adaptive CFL time stepping; resistive diffusion uses
the existing constant-diffusivity CT integrators (`:explicit`, `:sts`,
`:rkl2_strang`). The paper's implicit PIMPLE is not re-implemented.

## 2. Reported vs assumed parameters

| quantity | paper | this case | status |
|---|---|---|---|
| domain | 0.00125 × 0.00125 m | same (axial x radial, x=L·θ representation) | reported |
| inlet radius | 0.0000625 m | 6.25e-5 m | reported |
| inlet T | 5 eV | 5×11604.51812 K | reported |
| inlet axial U | 5268 m/s | 5268 m/s on the inlet patch; interior initial velocity is separate | reported inlet value |
| B0 scan | 0.0125 / 0.025 / 0.05 / 0.1 T | same, `--b0` | reported |
| initial dt | 1e-7 s, adaptive | dt0=1e-7 s, `adaptive_dt=true`, CFL=0.25 | reported (CFL value assumed) |
| grid | 220/side base, 110/440 convergence | 100 (--tiny) / 110 (default) / 220 (--paper), 2 cells azimuthal | reported sizes honored; small grids for diagnostics |
| σ (uniform model) | 1e5 S/m | η_diff = 1/(σμ₀) = 7.95576 m²/s | reported |
| μB | 1.257e-6 (H/m) | 4πe-7 | reported |
| Spitzer params | n_e=3.204e-6?, lnΛ=15, C=1 | not used in v0 (gap §5) | reported text ambiguous |
| inlet pressure/density | **not reported** | n_e=3.1e20 m^-3, argon m=6.6335e-26 kg → ρ0=2.0564e-5 kg/m³, p0=ρRT | ASSUMPTION |
| domain background state | **not reported** | uniform ρ0, T0, u=(5268,0,0) m/s, B=B0(t=0) | locked reproduction assumption; alternate initial fields are diagnostic only |
| coil geometry / current | **not reported** ("coil wound around the inlet", current out of plane) | finite solenoid: center x=0, radius 2·r_inlet=1.25e-4 m, length 2e-5 m, 1 turn, normalized to B0 at center | locked reproduction assumption; the idealized current region intersects the domain |
| gas species / Rg, γ | **not reported** ("fully ionized plasma", argon-referenced literature) | argon Rg = k_B/m_Ar = 208.13 J/(kg·K), γ=5/3 | ASSUMPTION |
| viscosity / thermal conduction | NS form given, no coefficients | inviscid (viscous=false), α=0 | ASSUMPTION |
| sponge/damping | none | none | — |

## 3. Geometry: 2.5D r-z (two mesh variants)

- x = axial (paper's z), y = radial r, z-direction = azimuthal/thickness.
- **Runnable default — 2.5-D Cartesian slab:** single block N×N×2, uniform
  hex cells (y = r, small z thickness), front/back `BC_PERIODIC`. The
  equations are Cartesian, so the r-weighted volumes of a true axisymmetric
  computation are NOT captured; this is the documented 2.5-D approximation
  used because the faithful wedge is CT-blocked.  The current finite-solenoid
  vector potential is nevertheless sampled with its full Cartesian `(y,z)`
  dependence.  Consequently the two thin periodic layers do not carry an
  exactly translation-invariant background field; this additional limitation
  is quantified in §5 item 8 and must not be hidden by calling the slab strictly
  two-dimensional.
- **Faithful variant — `--wedge`:** single block r-z wedge with r-weighted
  volumes (x axial, y=r cosθ, z=r sinθ, 2 cells across a 15° sector,
  `BC_PERIODIC` front/back). The singular edge at r=0 is regularized by a
  one-cell pilot cut r0 = L/N (the metric pipeline requires strictly positive
  face areas). This is the physically exact "axisymmetric path", but the
  structured CT scheme currently produces a NaN at the axis/inlet corner on
  step 1 (blocker, §5.7).
- The CT scheme requires single-block (conforming) topology here: a radial
  two-block split (inlet duct vs outer wall region) is rejected because CT
  demands equal normal cell counts on inter-block faces. The
  inlet/wall-vs-inlet split is therefore realized on the single axial face by
  `BC_MHD_AXIS_INLET_DIELECTRIC` (radially-aware, §4).

## 4. Boundary conditions

| paper patch | this case |
|---|---|
| inlet (bottom-left duct, r≤6.25e-5 m) | x-lo face, r≤RIN: fixed-state jet (ρ=ρ_in, T=5 eV, u=5268 m/s, v=w=0), foreign-coil B0 ghost + preserved perturbation |
| left dielectric patch above inlet (r>RIN) | x-lo face, r>RIN: the paper's stated zero-normal-gradient velocity, B, p and T condition |
| top & right outlets | y-hi, x-hi = `BC_MHD_OUTFLOW_EXTERNAL_FIELD` (zero-gradient ρ,U,T,p + zero-gradient induced-B ghost over frozen B0) |
| axis r=0 | y-lo = `BC_SYMMETRY` |
| front/back (wedge/slab) | z-lo/z-hi = `BC_PERIODIC` (Iperiodic=(false,false,true)) |

The inlet and wall both live on the single axial face; `BC_MHD_AXIS_INLET_DIELECTRIC`
branches on each ghost cell's radius r ≤/&gt; RIN. It is registered in the
prescribed external-field family with perturbation-preserving split, so the
ghost total B is zero-gradient (B0 + copied induced) on both sub-patches,
approximating the paper's zero-gradient B on inlet and wall. The default CT
path does not impose the stronger perfectly-conducting condition Et=0; that
legacy closure is retained only as
`OPENCFD_MISHRA_CONDUCTING_WALL_EMF=true` for controlled diagnostics.

## 5. Physical gaps (unresolved in this minimal v0)

1. **Spitzer resistivity not implemented.** The paper runs both uniform
   (σ=1e5 S/m) and Spitzer (η = C lnΛ / T_e^{3/2}) models; the solver's
   resistive CT path currently supports only constant magnetic diffusivity.
   v0 reproduces the **uniform** model and the ideal-MHD branch. A
   T-dependent η would require extending the resistive flux/EMF/dt kernels
   (touches `src/numerics/fluxes/viscous_flux.jl`, CT EMF and stability paths) —
   deferred, formula documented.
2. **Explicit-time-step reach.** With the (assumed) density, the
   fast-magnetosonic speed is large, forcing a small CFL dt; the paper reaches
   t=1e-5 s with implicit PIMPLE. This minimal case targets short physical
   times and, even then, the first step must be CFL-clamped (see §5.8): the
   paper's reported initial dt = 1e-7 s is far above the explicit stability
   limit, which is why the default `dt0=1e-7` is unstable and `--dt` exposes a
   CFL-safe first step.
3. **Inlet density/pressure and background state are assumed.** Trends vs
   B0 shift with n_e; we adopt n_e=3.1e20 m^-3 (laboratory argon plume) so
   that β ~ 1 at the paper's reference B0=0.025 T — this is required to keep
   the explicit total-energy CT scheme away from catastrophic
   (B0²/2μ₀ vs p) cancellation in pressure recovery (a genuine low-β
   stiffness of the conservative formulation). The paper prints
   "n_e=3.204e-6" (units/superscript ambiguous in the PDF) and no p/ρ.
4. **Coil field geometry is assumed.** The schematic places the coil outside
   the fluid domain but gives no center, radius, length, turn count or raw
   field data. The default finite-solenoid center is therefore an explicit
   external-coil assumption; only the on-axis normalization B0 matches the
   paper's sweep values.
5. **Inviscid/adiabatic closure** assumed (paper gives NS with τ, α∇T but no
   μ, α, Pr values for the nozzle studies).
6. **Wedge angle & axis treatment.** The slim-wedge r-z form forces Θ~0 thin
   near-axis cells; the faithful `--wedge` mesh is exact but CT-blocked (see
   §5.7). Belt-and-braces, the default mesh is a 2.5-D Cartesian slab
   (uniform hex cells, r=y): the equations are Cartesian so the r-weighted
   volumes are NOT captured — this is an additional documented approximation
   for the runnable v0.
7. **CT NaN at the inlet corner (RESOLVED — root cause = periodic(thickness)
   ghost, not the CT face-B fill).** This checkout previously aborted on step 1,
   RK stage 1, in the *post-CT-state reconciliation* at cell `(i,j,k)=(5,5,5)`
   (first interior cell: inlet face ∩ axis ring ∩ wedge/thickness face) with
   `B=(NaN,NaN,NaN)`, reproduced on the wedge and the Cartesian slab, across wedge
   angles and a CFL-safe dt sweep. Root cause (traced with kernel-level probes):
   1. The periodic azimuthal/thickness direction is a **single-block, MPI-cart
      self-wrap**: `block_connectivity.h5` has no self-loop, so the U/Q ghost
      states in the periodic-z layers are filled *only* by the MPI `exchange_ghost`
      self-exchange, which does not produce valid states here.
   2. As a result the periodic-z ghost layer — and in particular the corner ghost
      cell `(5,5,4)` (first interior x,y with z-ghost) — holds an **invalid
      primitive state (ρ,U,E ≈ 0)**.
   3. The SG07 edge-EMF at the corner evaluates the cell-centered EMF from those
      zero/NaN ghost states (`cell (5,5,4)` feeds `Ey_edge[1,1,1]`), producing NaN
      edge EMF → NaN face B → NaN recovered cell B at `(5,5,5)`.
   Fix (additive, minimal): a **local, authoritative periodic-cell-state ghost
   fill** (`ct_fill_periodic_cell_state!` + kernel in
   `src/numerics/ct/magnetic/constrained_transport.jl`) mirrors the existing
   `ct_fill_periodic_face_b!` pattern for the *cell-centered* state: for each
   periodic direction it maps the ghost layer to the physical cells on the
   opposite side of the block (`index → index ± ncell`). It runs after the MPI
   exchange in the U-ghost task (`u_rank_exchange`) and the Q-ghost sync
   (`sync_ct_q_components!` in `src/solver/runtime/structured_ghost_runtime.jl`). This is the
   unique, physically-consistent **corner/trace ghost rule** for the
   inlet∩axis∩periodic(wedge) interface: every periodic(thickness) ghost —
   including the corner-adjacent `(5,5,4)` — carries a valid copy of the physical
   state, so the corner edge-EMF, face B and recovered cell B stay finite. After
   the fix the first RK step completes with finite B/ρ/U/p on **both** the
   Cartesian slab and the faithful r-z wedge (divB ≈ 1e-26). This resolves the
   declared step-1 blocker.

   **Second (distinct) blocker — low-β background-field energy cancellation.**
   With the declared assumptions the frozen coil field near the coil wire is
   strong (`|B|≈0.146 T`, magnetic energy ≈ 8500 J/m³ vs plasma pressure ≈ 248 Pa
   at β≈1 on axis). Recovering `B_total` from faces makes the total-energy
   pressure closure `p=(γ-1)(E−KE−|B|²/2μ₀)` a difference of comparable large
   terms; a few-percent recovery overshoot, aggravated by the near-wire
   acceleration, drives `p<0` near the coil radius (cells at `(5,14,5)` …) by
   step 3 (slab) / step 2 (wedge), tripping the strict positivity check. This is
   the low-β stiffness of the conservative total-energy form (§5.3), orthogonal to
   the corner NaN fix. Raising the assumed background density (β↑) postpones but
   does not eliminate it (9 clean steps at 5×ρ vs 2 at nominal). Robustly closing
   it needs either (a) a split-field energy closure that recovers `p` from the
   frozen analytic `B0` (removing the background-`ME` cancellation), or (b) a
   re-assumed smoother coil / higher-β configuration — a scoped decision.

   **Athena++ comparison initialization correction (2026-08-29).** The
   Athena-compatible vector-potential path now uses the same finite-length
   on-axis normalization as `mishra_athena.cpp`,
   `R²/[2(R²+(L/2)²)^(3/2)]`. The production multi-turn finite-solenoid model
   is unchanged. Before this correction the comparison path used the
   multi-turn helper for a one-turn source, understating the initial face
   field by about 0.95%; the corrected Cartesian face curl reproduces the
   Athena++ initial face flux and cell-centered `B` to the printed precision.

   **Athena-compatible total-energy closure (2026-08-29).** The signed CT
   magnetic-energy residual is retained for diagnostics, but the production
   comparison commit transfers only its positive part,
   `max(ΔM_CT − ΔE_EM,Riemann, 0)`. A negative residual would subtract magnetic
   energy already released through the Riemann total-energy flux a second time
   and was the direct cause of the old step-2 low-β failure. With this gated
   one-sided transfer, the `B0=0.1 T`, `100×100×2` Cartesian-slab path passes a
   strict 200-step CPU smoke (`activeTime≈1.95e-9 s`); the no-correction
   control still fails at step 2. This is a positivity/stability result, not a
   proof of long-time or bitwise Athena++ equivalence.

   **Default split-field signed closure (2026-08-29).** The normal reproduction
   path now uses a separate CT/U5 stage closure and does not reuse the Athena,
   WP7/WP8, M3, or M5 gates. It applies the full signed residual between the
   authoritative total-field magnetic-energy increment and the production
   Riemann electromagnetic-energy divergence. The commit writes only `U5`;
   there is no pressure/density floor, `max`, `clamp`, repair, or one-sided
   limiter in this closure. At `B0=0.1 T`, the CPU and CUDA paths both complete
   200 adaptive steps (`activeTime=1.338749e-9 s`) and their mass, momentum,
   energy, and state-evolution witnesses agree to floating-point roundoff. A
   `B0=0` 25-step closure-on/off control is byte-identical. Disabling the
   closure at `B0=0.1 T` still reproduces the step-2 RK1 positivity failure with
   zero conservative repair delta.

   The optional `OPENCFD_CT_SPLIT_ENERGY_AUDIT_FILE` records the actual signed
   correction written at every RK stage. In a 25-step CPU audit, all 75 records
   were finite; positive/negative and signed/absolute volume-integral identities
   closed to about `2.2e-26 J`. The raw stage-write sums were `-9.98e-13 J`
   signed and `5.48e-11 J` absolute. This accounts for the local residual
   injection explicitly, but does not by itself prove strict global energy
   conservation across SSP-RK carries and physical boundary fluxes.

8. **Cartesian-slab background field is not invariant across its periodic
   thickness (open physical-alignment issue).**  The default slab declares
   ordinary `z` periodicity, while `FiniteSolenoidMagneticField` evaluates the
   coil with the three-dimensional radius and source distance at each positive
   slab `z`.  The frozen `B0_cell` in the two physical layers therefore differs
   by as much as `(9.86545e-3, 4.41674e-3, 2.20971e-2) T` in the formal
   `B0=0.1 T`, `220×220×2` run.  By step 1750 the corresponding layer-to-layer
   differences in density, pressure and a velocity component reach
   `5.45825e-4 kg/m^3`, `2.96806e5 Pa` and `1.09653e4 m/s`; the growing peak is
   concentrated in the first two cells next to the `r=0` symmetry boundary.
   The periodic face traces themselves close to roundoff, so this is not a
   missing ghost exchange.  It is a geometry/field representation mismatch:
   a translational Cartesian slab should use a meridional, thickness-invariant
   coil potential, whereas a true wedge needs rotationally mapped periodic
   traces.  The ongoing 5000-step trajectory is deliberately not altered or
   restarted, because doing so would change its locked discrete initial field.
   Its result is therefore a numerical high-order stability test under the
   stated slab approximation, not evidence that this open physical-alignment
   issue has been repaired.

## 5.8 First-step time-step clamp

The paper reports an initial dt = 1e-7 s *for their implicit solver*, far
above the explicit fast-wave CFL limit. In this checkout the adaptive path
computes its own CFL-safe dt each step (step 1 ~3e-11 s for the resistive
RKL2 log; explicit_dt ~3e-12 s), so a large `dt0` is overridden internally.
A consistent CFL-safe first-step value is still exposed via `--dt <s>`.
The step-1 NaN (blocker §5.7) is **independent of dt** (reproduced across a
dt sweep), so it is not a time-stepping issue.

## 5.9 High-order start-up boundary audit (2026-09-04)

The original implementation combined two unreported/incorrect assumptions
that are individually questionable and jointly incompatible with the paper's
boundary statement:

1. every interior cell started with axial velocity 5268 m/s even though the
   x-low face outside the inlet is an impermeable slip wall;
2. the finite-solenoid center was placed at x=0, so the idealized current
   region intersected the fluid boundary, while the paper schematic places
   the coil outside the computational domain.

After the split-field WENO and adaptive normal-B consistency fixes, moving the
coil outside the domain removed the strong-field velocity growth, but the
uniform moving-domain initial state still depleted pressure at the first axial
cell near the inlet lip. At step 50, the paper-style free-Et diagnostic had
`p_min=1.91e-7 Pa` at `(x,y,z)=(1,10,1)` even though its time step had not yet
collapsed. A one-step local energy audit showed that Et=0 and free-Et start
from nearly identical pressure after compatible energy reconciliation; the
large difference develops through repeated interaction with the incompatible
wall start-up wave rather than a single erroneous first-step energy write.

The 2026-09-04 locked-IC audit retained the uniform 5268 m/s interior and
`xc=0` coil, but replaced the reflected-normal-velocity wall with the paper's
explicit `dU/dn=0` condition. On the 100x100x2 diagnostic grid with `B0=0.1 T`,
CFL 0.1, WENO7/HLLD/POINT6/CT7 and uniform resistivity, that configuration
completed 1000 strict no-floor CUDA steps at `t=2.1300126e-9 s` with
`dt=2.1302551e-12 s`, `rho_min=1.2792e-5 kg/m^3`,
`v_max=6.9408e3 m/s`, and `B_max=0.73901 T`. The reflected-wall negative
control became catastrophically invalid by step 856; its ghost magnetic field
reached O(1e26 T). An ideal-MHD negative control had already collapsed to
`dt=2.54e-21 s` by step 700. These controls establish the boundary mismatch as
the dominant instability trigger without modifying the initial field.

An earlier diagnostic changed both unreported assumptions (quiescent interior
and externalized coil) and obtained the following short-window results; these
are retained only as historical A/B evidence and do not satisfy the locked-IC
stability gate:

| resistive spatial operator | step | physical time / s | dt / s | p range / Pa | rho range / kg m^-3 | max speed / m s^-1 |
|---|---:|---:|---:|---:|---:|---:|
| Hodge/LSQ2 control | 75 | 1.01304e-9 | 1.35768e-11 | 222.54--494.78 | 2.0328e-5--2.5767e-5 | 2727.8 |
| sixth-order high-order path | 75 | 1.01288e-9 | 1.35672e-11 | 221.75--476.35 | 2.0320e-5--2.5821e-5 | 2700.5 |

Both historical runs stayed finite and used no FOFC cell correction, but they
changed the initial field and are not acceptance evidence. The current default
preserves the locked initial state and reported velocity boundary; environment
overrides remain available only for labelled controls. The assumed coil still
intersects the fluid domain and is reported explicitly because its geometry is
absent from the paper.

## 6. Validation performed (see smoke.sh / check_results.jl)

- **Mesh/geometry (passes):** single-block build for both variants; positive
  cell volumes (slab constant; wedge trilinear-vs-analytic agreement <5%);
  positive axis face; boundary table and bc_params written and read back with
  the correct types (inlet+dielectric face, axis symmetry, outlets, periodic
  thickness faces).
- **Solver load/init (passes):** the case loads, auto-partitions, expands
  ghost coordinates, computes metrics (CT metric-closure gate ~1e-17), fills
  the external-field ghost cache, initializes the coil field from the
  vector-potential with relative divB ~1e-27, and enters the time loop.
- **Time march:** the periodic-ghost NaN blocker is cleared. The paper-grid
  split-field path now combines the signed CT/Riemann ideal-stage closure with
  an LSQ2/Hodge-compatible resistive edge operator, edge-Hodge Joule heating
  and an RKL2 internal-energy recurrence. With the original uniform
  `u=5268 m/s` initial condition, `B0=0.1 T`, uniform resistivity, HLLD/fluid
  PLM/magnetic WENO, CFL `0.25` and strict positivity, CUDA completes steps
  1--5000 and a checkpoint continuation through step 10000. The logs contain
  no fallback, FOFC, clamp or repair. Independently reconstructed checkpoint
  pressure remains positive (`min p=24.63 Pa` at step 10000), with relative
  face-divB about `3.3e-14`. Full evidence is in
  `docs/reports/2026-08-31-mishra-low-beta-resistive-stability.md`.
- **Full high-order start-up (passes, bounded claim):** on the 100x100x2
  diagnostic grid, the quiescent-interior/external-coil configuration completed
  75 CUDA steps with WENO7, HLLD, POINT6, CT7, sixth-order resistive spatial
  derivatives and RKL2 Strang integration. At step 75, `dt=1.3567e-11 s`,
  `p=221.75--476.35 Pa`, and all primitive values were finite. This is not a
  paper-grid or long-time validation result.
- **Physics/BC correctness by construction (documented):** inlet injects at
  T=5 eV, U=5268 m/s for r≤6.25e-5, slip wall above; top/right zero-gradient
  with frozen-B0 ghost (split-field); axis symmetry; induced B evolves with
  B0 frozen; single-fluid uniform-resistive closure (σ=1e5 S/m) and ideal
  branch.

Expected qualitative behavior (paper §V: attached acceleration along
diverging B0 lines; induced field growing downstream and weaker/diffused
earlier under resistivity) remains a physical-time validation target. The
strict 10000-step result establishes numerical stability through
`5.16e-9 s`; it is not sufficient to claim the paper steady state or global
Athena++/OpenFOAM agreement.

## 7. How to extend

- Spitzer: add η(T) to the CT resistive kernels and a `:spitzer` model flag.
- Full sweep: run `--paper` mesh + `--b0 0.025/0.05/0.1` with GPU
  (`OPENCFD_DEVICE=cuda`) and/or the implicit path, then compare Fig. 7/9/11
  metrics (induced-Bmax, outlet radius at x=1e-3).
- Detachment studies are explicitly out of scope (this case is attached
  acceleration only).
