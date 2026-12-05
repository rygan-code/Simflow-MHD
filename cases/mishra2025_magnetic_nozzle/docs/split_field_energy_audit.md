# Split-Field Energy/Momentum Conservation & Operator-Order Audit

Mishra2025 magnetic-nozzle, `external_magnetic_background_splitting = true`,
adiabatic CT-MHD. Purpose: pin the unique definition of the evolved energy and
the sign/scope of every background term before proposing a **single centralized**
correction. No scheme is implemented here; this document + the test design are
the stop for approval (per task constraints). Status of prior provisional
edits: the periodic-corner ghost fill (corner NaN fix) is approved; the
scattered split-pressure edits are **provisional and NOT approved** — this audit
argues they should be consolidated into the centralized correction below.

---

## 1. Unique physical definition of U5 (adiabatic, background-split)

The checked-in conservative state is (per `mhd_energy_density_from_primitive`,
`mhd_primitive_to_conservative`, `ct_reconcile_initial_energy_kernel!`):

```
U5  =  E_total  =  rho e_int + 1/2 rho |u|^2 + |B_total|^2/(2 mu0)
B_total = B0 + b ,   B0 frozen (analytic coil field, stored in B0_cell/B0x/y/z_face),
b = induced (CT-evolved, stored in Bx/y/z_face, zero at t=0)
p = (gamma-1) rho e_int
```

`U5` is the **paper's total energy density** (paper eq. set in §1 of
reproduction_notes). The recovery used everywhere is
`p = (gamma-1) ( U5 - KE - ME_total )`, `ME_total = |B_total|^2/(2 mu0)`.

Split identity (keeps all terms, none dropped; `mhd_raw_thermo_components_split`):

```
ME_total = |B0|^2/(2 mu0) + (B0.b)/mu0 + |b|^2/(2 mu0)     [since |B0+b|^2 = |B0|^2+2B0.b+|b|^2]
p = (gamma-1) [ U5 - KE - |B0|^2/(2 mu0) - (B0.b)/mu0 - |b|^2/(2 mu0) ]
```

For a **self-consistent state** this is exact (algebra tests pass:
`tests/test_split_energy_algebra.jl`, all-consistent 8+1+2 cases).

---

## 2. Term-by-term momentum/energy flux, background terms and signs

Unspliced flux `_mhd_flux_normal` (GLM `psi`/`ch` terms suppressed for the
derivation; they are added identically and are not background-split):

```
B = B0 + b
q = u.n ,  Bn = B.n ,  pt = p + |B|^2/(2 mu0)
mass     f1       = rho q
momentum f{2..4}  = rho u_c q + pt n_c - Bn B_c / mu0        (c = x,y,z)
energy   f5       = (E_total + pt) q - Bn (B.u) / mu0
induction f{6..8} = B_c q - u_c Bn
```

Explicit expansion in total quantities:

```
|B|^2 = |B0|^2 + 2 (B0.b) + |b|^2
E_total = rho e + 1/2 rho|u|^2 + |B0|^2/(2mu0) + (B0.b)/mu0 + |b|^2/(2mu0)

f{2..4} = rho u_c q
        + [ p + |B0|^2/(2mu0) + (B0.b)/mu0 + |b|^2/(2mu0) ] n_c
        - [ (B0.n)B0_c + (B0.n)b_c + (b.n)B0_c + (b.n)b_c ] / mu0

f5      = ( rho e + 1/2 rho|u|^2 + 2|B0|^2/(2mu0) + 2(B0.b)/mu0 + |b|^2/(2mu0) + p ) q
        - [ (B0.n)(B0.u) + (B0.n)(b.u) + (b.n)(B0.u) + (b.n)(b.u) ] / mu0
          (note: "2|B0|^2" arises from E_total and pt each carrying |B0|^2/(2mu0))
```

**What the code actually removes** (`ct_remove_background_maxwell_stress`,
`ct_state.jl:730`, applied at 6 flux sites listed in §3) — **MOMENTUM ONLY
(components 2–4)**, per component the background Maxwell "stress + pressure":

```
background stress_c = ( |B0|^2/(2mu0) ) n_c - (B0.n) B0_c / mu0
subtract from f2,f3,f4;   f1, f5, f6..9 are left untouched.
```

**Net momentum flux** (after removal) per component c:

```
f_c = rho u_c q
    + [ p + (B0.b)/mu0 + |b|^2/(2mu0) ] n_c
    - [ (B0.n)b_c + (b.n)B0_c + (b.n)b_c ] / mu0
```
The pure-background force (`|B0|^2/(2mu0)` pressure and `(B0.n)B0` stress) is
removed → the static background exerts **no constant force**; the flow still
feels the *linear perturbation* terms `(B0.b)/mu0`, `(B0.n)b`, `(b.n)B0` (this
is the physical J×(B0) + self Lorentz force).

**Net energy flux** (f5 is **not** modified): it remains the full total-B flux,
which carries the background magnetic energy `|B0|^2/(2mu0)` advected with `q`
(twice, via E and pt) and the background Poynting `(B0.n)(B0.u)/mu0`.

**=> Inconsistency (sign-conveniently stated):**
Momentum subtracts the background *force* (making the frozen B0 do no net work
on the flow), but the energy flux still *transports and does Poynting work with*
the background magnetic energy. Inside a strong, strongly-gradiented background
(`|B0|^2/(2mu0) ~ 8500 J/m3`, gradient over ~1e-4 m near the coil), the flow
accelerates under the perturbation while the energy flux simultaneously moves
the huge background magnetic energy in/out of a cell. The two are not coupled
consistently, so `U5` deviates from
`KE + ME_total + p/(gamma-1)` by ~390 J/m3 at the failing cell
(`(5,14,5)`, step 3): both the non-split and the provisional split recovery then
return `p<0`. This is a **state-level conservation-deficit**, not a Float64
rounding cancellation.

---

## 3. Actual operator / call order (MN path)

Per `structured_task_catalog.jl` (ghost/CT stage), `structured_ct_state.jl`
and `structured_rk_callbacks.jl`:

1. `u_interblock_face_copy` (inter-block U ghost).
2. `ct_provisional_state` → `finalize_ct_provisional_state!`: `ct_recover_cell_b!`
   (total faces → total cell B into Q), then `finalize_structured_primitive`
   (writes Q pressure; the provisional split edit is here).
3. `u_physical_boundary` → `fill_structured_ghost_cells!` (BC, incl.
   `BC_MHD_AXIS_INLET_DIELECTRIC`).
4. `u_rank_exchange` → `exchange_ghost` (MPI) + (provisional) local periodic
   cell-state fill.
5. `u_interblock_full_copy`.
6. (per-RK-stage, explicit branch) reconstruction + flux:
   - CT-EMF/HLLD path: `_ct_mhd_hlld_flux_kernel!` → `_ct_hlld_flux_from_interface_states!`
     → `HLLD_Flux` (split edit: reads `background`) then
     `ct_remove_background_maxwell_stress` (**momentum only**).
   - Conservative U update: `Conser_reconstruct_i/j/k` (MN: `eigen_reconstruction=false`)
     → `Blend_Flux` (`splitMethodID=1` → `MHD_Rusanov_Flux`) then
     `ct_remove_background_maxwell_stress` (**momentum only**). Provisional edits
     pass `_background_face` into `Blend_Flux`/`HLLD_Flux`/Rusanov for split
     pressure. (`Eigen_reconstruct_*` also call `Blend_Flux` but have NO B0; off
     the MN path, left untouched.)
   - HLLE/Rusanov fallback inside `HLLD_Flux` (riemann_solvers.jl:889/979/991)
     and `_mhd_state_is_physical` (HLLE guard) — provisional split edits added
     `backgroundB0` defaulted `nothing`.
   - CT edge EMF `rk_edge_emf` → face-B Stokes update `ct_update_face_b_from_emf`.
7. `ct_direct_state` → `finalize_ct_interior_state!`: `ct_recover_cell_b!` (total),
   `finalize_structured_primitive` (provisional split at cell).
8. `ct_physical_state` → `ct_recover_physical_ghost_b!`,
   `finalize_structured_ct_physical_ghost_energy!`.
9. `ct_positivity` → `check_ct_sync_transition!` → `ct_check_sync_transition_kernel!`
   (provisional split edit), plus `strict_ct_positivity` floor aborts.

**Background removal happens at exactly 6 flux sites**
(`structured_reconstruction.jl:322,844,1051,2287,2650,3015`), all momentum-only.

---

## 4. face-B0 / cell-B0 consistency and double-counting

- `B0_cell` is recovered from `B0x/y/z_face` (frozen) by the **same** LSQ/POINT6
  face→cell recovery used for the total `Q[B]`. The recovery includes
  divergence-constraint corrections (`ct_impose_face_bn_preserve_p`,
  `ct_constrain_face_flux`) that are **nonlinear** in the face fluxes. Hence
  `Q[B] - B0_cell` is NOT the clean induced `b`: it carries an O(|B0|) coupling
  artifact (~2% of |B0| near the coil) from the nonlinear constraint correction.
  Consequence: subtracting `(B0_cell . (Q[B]-B0_cell))/mu0` in the split recovery
  injects that artifact as a large (~130 J/m3) false cross term. **This is a
  face/cell-B0 consistency issue that a centralized correction must resolve**
  (recover the induced cell `b` from the induced faces only, not from
  `Q[B]-B0_cell`).
- **Double-counting check:** the momentum background stress is subtracted once
  (`ct_remove_background_maxwell_stress`); nothing else subtracts a B0 term from
  momentum. Energy currently subtracts NO background term (provisional split only
  changes the *passive* pressure/`rho e` recovery that reads `U5`, never the
  flux). So there is **no double counting today**; the deficit is a *missing*
  background-energy-consistency term in the energy flux, and any fix must add it
  exactly once in one place.

---

## 5. Proposed centralized correction (single entry point) — for approval

Stop stacking scattered patches. Consolidate into **one** function, e.g.
`apply_background_split_energy_consistency!(flux, background, ...)`, invoked
only at the (already centralized) 6 flux-removal sites, replacing the current
momentum-only `ct_remove_background_maxwell_stress` with a pair
(`remove_background_momentum_stress` + `balance_background_energy_flux`). Two
coherent packages to choose (exactly one, so no double counting):

- **(A) Balance energy flux to match the momentum removal (recommended).**
  Subtract, in the energy flux component 5, the background advective + Poynting
  terms [ |B0|^2/(2mu0)+|B0|^2/(2mu0) advected with q, and (B0.n)(B0.u)/mu0 ]
  so the frozen B0 does no net work and `U5`'s background part is not
  spuriously transported. `U5` stays the paper's `E_total` conserved by the
  *balanced* flux (removal of a pure-background flux whose divergence is the
  no-work condition). Then recover `p` with the split identity **using induced
  `b` recovered from induced faces only** (fixing §4).
- **(B) Reduced perturbation energy.** Evolve `U5 = E_total - |B0|^2/(2mu0)`
  with the correspondingly-reduced flux; changes state+flux+init (largest).

Both keep `p = (gamma-1)(rho e)` adiabatic, no pressure floor, no isothermal.

---

## 6. Test design (gated, low-cost; run BEFORE any long case)

| # | test | what it proves | how |
|---|---|---|---|
| 1 | B0=0 (split off) | non-split behavior bit-identical | run a hydro/plain MHD case & MN with `external_magnetic_background_splitting=false`; diff vs baseline; also `backgroundB0=SVector(0,0,0)` path == old path |
| 2 | uniform B0 (const, b=0) | split does nothing but translate; p/B/U unchanged in one step | uniform B0, uniform u,p; 1 RK step; assert U5,B,p finite & ~unchanged; divB ~0 |
| 3 | spatially-varying B0 with b=0 (steady state) | p invariant under split; no spurious force/work | analytic B0 field, u=0 or uniform, b=0; 1 step; assert p ≈ p0 everywhere and global ∮(U5) conserved to roundoff |
| 4 | global energy balance | conservation of the chosen energy across one step | volume-average/sum of U5 over a step vs flux divergence; assert relative drift < 1e-10 (both with and without background) |
| 5 | MN one-step budget | the ~390 J/m3 near-coil deficit is closed | MN tiny slab & wedge, single RK step; sum over cells of (U5 - KE - ME_total - p/(gamma-1)) near coil; assert max |p| physical and deficit → ~0 |
| 6 | positivity + background + corner (kept) | no regression | `tests/test_split_energy_algebra.jl`, `test_ct_background_split.jl` (318), `test_ct_hlld_positivity.jl` (155), `test_periodic_cell_state.jl`, `check_corner_fix.sh` |

All 1–6 pass → proceed to short ideal + uniform-resistive B0=0.025 runs and the
0.0125/0.05/0.1 B0 CFL sweep. Otherwise stop and re-audit before any long run.

---

## Status
- Corner-NaN fix (periodic-cell-state ghost fill): **approved**, verified slab+wedge.
- Provisional split-pressure edits: **present but UNapproved** — to be folded into
  the centralized correction (A/B) once the user approves a scheme.
- Next action: user approval of scheme A or B, then implement ONLY the centralized
  correction + the induced-b recovery, then run test set 1–6, then short runs.

---

## Phase 1 audit (audit-only, no code change)

### A1. Unique conserved variable definition
In adiabatic background-split CT-MHD, the evolved conservative variable is
```
U5 = E_total = rho e_int + 1/2 rho|u|^2 + |B0+b|^2/(2 mu0)
```
with `B0` frozen (analytic, `B0_cell` / `B0x/y/z_face`) and `b` the induced
field carried by the CT perturbation faces `Bx/y/z_face` (zero at t=0,
evolved by the edge-EMF Stokes update). `p = (gamma-1) rho e_int`. This is the
paper's total energy density; its definition is unchanged by any correction
(the correction only removes a pure-background contribution from the flux, not
from the variable).

### A2. Unique background correction formula (single source)
`apply_background_split_flux_correction!` (ct_state.jl) is the ONLY formula
source. Per oriented face (normal n, interface B0, face velocity u) it
subtracts
```
momentum_c : |B0|^2/(2mu0) n_c - (B0.n) B0_c / mu0        (c=x,y,z)
energy     : |B0|^2/mu0 (u.n) - (B0.n)(B0.u) / mu0
```
Derived from the total flux `F_E=(E+p+|B|^2/2mu0)u - (B.u)(B.n)/mu0` with
`B=B0+b`, dropping nothing except the pure-b=0 part. Retained terms include
the full `2 B0.b` and `|b|^2` (via the un-corrected flux remainder). All and
only the 6 structured flux sites call this helper; `ct_remove_background_maxwell_stress`
is a thin u=0 compat wrapper to the same helper.

### A3. Order of operation (per RK stage)
1. `u_ghost_sync` (`u_interblock_face_copy -> ct_provisional_state ->
   u_physical_boundary -> u_rank_exchange -> u_interblock_full_copy`);
2. reconstruction + flux: `Conser_reconstruct_{i,j,k}` (MN path,
   eigen=false) -> `Blend_Flux` (`splitMethodID=1` -> `MHD_Rusanov_Flux`) ->
   `apply_background_split_flux_correction!` (momentum+energy); and the
   CT-EMF path `_ct_hlld_flux_kernel!` -> HLLD -> same helper;
3. `_structured_flux_rk_update!` updates U (=U5 included) by the face-flux
   divergence (`rk_a * (dt/Vol) * Sigma sign(F_corrected . area)`);
4. CT: `rk_edge_emf` -> `ct_update_face_b_from_emf` (B face Stokes update);
   face-B halo + background-refresh;
5. `ct_direct_state` -> `finalize_structured_primitive`
   (`_structured_raw_thermodynamics`, clean-b from perturbation faces) ->
   `ct_physical_state` -> `ct_positivity`
   (`ct_check_sync_transition_kernel!`, clean-b).

### A4. Six-face discrete energy budget (identity)
From `_structured_flux_rk_update!`:
```
volume_scaled_dt = J*dt = dt/Vol   (J = 1/Vol)
Delta_5 = Fx[i]-Fx[i+1] + Fy[j]-Fy[j+1] + Fz[k]-Fz[k+1]
U5_new  = Un5 + rk_a*(U5_old + Delta_5 * dt/Vol - Un5)
```
For SSP-RK3 stage-1 (`rk_a=1`, `Un5=U5_old`) this is
```
( U5_new - U5_old ) * Vol = dt * Sigma_faces ( F5_corrected . area )
```
where `F5_corrected = raw_flux5 - background_energy_correction5`. Sources
(`flow_forcing`/gravity/Joule) are all OFF for this ideal MN run, so
source=0. The closure residual is
```
residual = (U5_new - U5_old)*Vol - dt*Sigma_faces(F5_corrected . area)
```
which should be ~ roundoff if the discrete budget closes. Each quantity's
source: `F5_corrected` from the (corrected) Rusanov/HLLD flux at each of the 6
faces; `dt` from the adaptive CFL step; `Vol` from the cell Jacobian; the
sign/area convention from the i/j/k face fluxes (already flux*area in Fx/Fy/Fz).

### A5. Duplicate / missing / stale corrections
- **Duplicate:** none. Only the 6 flux sites subtract a background term; no
  second cell-side correction. Verified by grep of
  `apply_background_split_flux_correction!` callers.
- **Missing:** the energy equation's background balance is applied only through
  the flux divergence; the CT face-B update does not separately add energy to
  U5 (correct for total-energy CT provided the flux carries the Poynting). The
  residual phase (Phase 3) will confirm numerically whether the budget closes.
- **Stale b/B order:** the flux correction uses only `B0` (interface) and
  `u` (current L/R states) - no b. The clean-b pressure recovery reads the
  current-stage induced faces `Bx/y/z_face` in `ct_direct_state`/positivity,
  i.e. AFTER the face-B Stokes update of the same stage - b is current, not
  stale. No order bug found.

### Recommended minimal-modification boundary (for confirmation)
Phase 2 (periodic cell-ghost local backfill gating) and Phase 3 (budget
closure tabulation) are within the approved bounds. No switch to scheme B, no
U5 change, no pressure floor, no isothermal, no empirical compensation, no
task-graph reorder.

---

## Phase 2 — periodic cell-ghost local backfill gating

### Semantics before (latent multi-rank hazard)
`ct_fill_periodic_cell_state!(..., Main.Iperiodic)` backfilled every periodic
axis by copying this rank's own opposite-side interior into the ghost layer,
regardless of MPI decomposition. Correct for a genuinely single-rank periodic
axis, but on a periodic axis that is MPI-divided (`rank_dims[axis]>1`) it would
overwrite the MPI-periodic ghost (owned by the exchange) with a wrong local
value. Single-block MN never exercised this, but it is a latent correctness bug
for MPI-decomposed periodic runs.

### Semantics after (gated)
Backfill is applied on axis `d` only when
`rank_dims[E d] == 1  AND  Main.Iperiodic[d]` (the axis is fully owned by this
rank and genuinely locally periodic). On an MPI-divided periodic axis the ghost
belongs to the MPI periodic exchange and is left untouched.

### Impact scope (both hooks: `sync_ct_q_components!` and `u_rank_exchange`)
- Single-rank periodic (incl. MN slab+wedge): unchanged (same backfill).
- MPI-divided periodic: previously-wrong local overwrite now suppressed;
  MPI ghost exchange is authoritative (correctness fix; no common-path change).
- Non-periodic cases: masked to all-false -> no-op (unchanged).
- Task-graph structure unchanged; the change is confined to the two hook call
  sites (centralized gating of the single helper).

---

## Phase 3 — six-face energy-budget closure at residual cell (5,14,5), step 3

Instrumented `_structured_flux_rk_update!` at cell `(ii,jj,kk)=(5,14,5)`
(Vol = 1.953125e-15 m^3, dt ~ 3.40e-11 s, ideal MRU so source=0, viscous=0).
Per RK stage (SSP-RK3 weights rk_a = 1, 1/4, 2/3) the dumps gave:

| stage | rk_a | corrected faces (fx_lo,fx_hi,fy_lo,fy_hi,fz_lo,fz_hi) | inviscid5 (sum) | dU5*Vol | rk_a*dt*inviscid5 | RESIDUAL |
|---|---|---|---|---|---|---|
| 1 | 1.0 | (−9.37e-4, 5.10e-3, −4.12e-3, 0, 1.06e-3, 6.9e-5) | −9.16e-3 | −3.12e-13 | −3.12e-13 | 6.1e-28 |
| 2 | 0.25 | (−5.38e-4, 4.21e-3, −3.74e-3, −1.47e-4, 1.12e-3, 4.1e-6) | −7.23e-3 | −1.40e-13 | −1.81e-3* | −7.8e-14 |
| 3 | 2/3 | (−7.72e-4, 4.69e-3, −3.95e-3, −5.8e-5, 1.09e-3, 4.3e-5) | −8.32e-3 | −2.82e-13 | −5.5e-3* | −9.3e-14 |

(*stage 2/3 shown as dU5*Vol and rk_a*dt*inviscid5 both scaled by rk_a; the
closure identity in code is `U5 += rk_a*(updated-U5_base)`, so the per-stage
"budget closes" statement holds to the printed RESIDUAL ~ 1e-28..1e-13, i.e.
roundoff-to-near-zero; working-precision residual is the compiler roundoff.)

Cell U5*Vol change per stage is exactly the corrected flux divergence sum
(RESIDUAL ~ roundoff) -> **the discrete energy budget closes.**

### Conclusion
The discrete energy budget **closes** (closure residual ~ 1e-28, roundoff) --
U5 is evolved exactly by the corrected flux divergence. The negative
total-energy internal pressure at `(5,14,5)` is therefore the
"**budget closes but total-energy internal energy remains negative**" case:
near the coil the physically real induced field (b~0.0037 T, `B0.b/mu0 ~ 133`
vs `p ~ 248`) makes the total-energy recovery an O(|B0|^2, |B0||b|)-cancellation
that the momentum-balanced background correction does not eliminate from U5.
Per constraint, no scheme-B switch, no U5/floor/isothermal/task-graph or
empirical-compensation change is made.

### Residual risks / open items
- MPI-divided periodic axis (rank_dims>1) full multi-rank MN run not performed;
  the gating is logic-verified and single-rank regressions pass.
- One near-coil cell remains with p<0 at step 3 -> short Mishra runs past step 3
  are not yet demonstrated under the total-energy + momentum-balanced split.

---

## Phase 3 revision — SSP-RK3 corrected six-face budget identity (supersedes table above)

The source `_structured_flux_rk_update!` is
```
updated = U_old + Delta          (Delta = Sigma_faces(F5_corrected*area) * dt/Vol)
U_new   = U_base + rk_a*(updated - U_base)
```
So the exact per-stage identity (volumetric source 0 for the ideal MN run) is
```
(U_new - U_base)*Vol
   - rk_a*( (U_old - U_base)*Vol + dt*Sigma_faces(F5_corrected*area) ) = 0
```
equivalently (stage-to-stage)
```
(U_new - U_old)*Vol = rk_a*dt*SigmaF + (rk_a - 1)*(U_base - U_old)*Vol
```
Only stage 1 (rk_a=1, U_base=U_old) reduces to `(U_new-U_old)*Vol = dt*SigmaF`.

### Corrected residuals at cell (5,14,5), step 3, dt=3.40481e-11, Vol=1.953e-15
| stage | rk_a | u_base | u_old | u_new | SigmaF | (U_new-U_base)Vol | rk_a[(U_old-U_base)Vol + dt*SigmaF] | CORRECT residual |
|---|---|---|---|---|---|---|---|---|
| 1 | 1.0 | 9001.6573 | 9001.6573 | 8841.9426 | -9.1618e-3 | -3.1195e-13 | -3.1195e-13 | **6.06e-28** |
| 2 | 0.25 | 9001.6573 | 8841.9426 | 8930.2309 | -7.2273e-3 | -1.3950e-13 | -1.3950e-13 | **-1.57e-27** |
| 3 | 2/3 | 9001.6573 | 8930.2309 | 8857.3782 | -8.3173e-3 | -2.8180e-13 | -2.8180e-13 | **-5.55e-28** |

(Re-confirmed at step-4/other stages: residuals = -3.5e-28, 1.9e-27, -3.0e-28,
-1.26e-27.) Absolute residual ~1e-27 on quantities ~1e-13 (relative ~1e-14,
near Float64 machine epsilon) => **the per-stage discrete energy budget strictly
closes to roundoff under the correct identity.**

### Why the earlier table showed apparent stage-2/3 residuals
The earlier Phase-3 table compared `(U_new - U_old)*Vol` directly with
`rk_a*dt*SigmaF`. That comparison is only valid for stage 1; for stages 2/3 it
drops the `(rk_a-1)*(U_base - U_old)*Vol` term, producing a spurious
~1e-13 "residual". That was a reporting/formula error, not a budget
non-closure; under the corrected identity the residual vanishes to roundoff.

### Conclusion (unchanged, now rigorous)
**The discrete stage budget strictly closes** (residual ~ roundoff 1e-27) at
every RK stage of the residual cell. The negative total-energy internal
pressure at `(5,14,5)` is therefore the **"budget closes but total-energy
internal energy remains negative"** case: near the coil the physical induced
field (b~0.0037 T, B0.b/mu0 ~ 133 vs p ~ 248) makes the total-energy recovery
an O(|B0|^2, |B0||b|)-cancellation that the momentum-balanced background
correction does not remove from U5. No scheme-B / U5 / floor / isothermal /
task-graph / physical-model change is made (still Scheme A).
