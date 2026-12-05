# Moll 2009 spherical-domain implementation

Status: documented geometry and boundary prescription implemented; NOT a fully verified reproduction.

## Run

From the repository root:

```powershell
julia --threads=4 --project=. cases/agn_moll_spherical/run.jl --r0=5 --tau-k=2 --rotation=false
julia --threads=4 --project=. cases/agn_moll_spherical/run.jl --r0=5 --tau-k=2 --rotation=true
julia --project=. cases/agn_moll_spherical/run.jl --profile=paper --r0=5 --tau-k=2 --prepare-only
julia --project=. cases/agn_moll_spherical/test_boundary.jl
```

**R0=5 is a provisional project value. tau_K=2 is from Moll et al. 2008, not verified for Moll 2009.**
They are required explicit arguments; omission is an error. The launcher never silently supplies paper values.
`check` uses 64x24x24 cells over the FULL domain, and four steps dt=0.001.
`paper` prepares 768x128x128 cells. Its time target is 1055 paper units; only mesh/configuration preparation
has been performed at this resolution. The CPU/single-rank implementation is not a production resource plan.

## MPI device binding

`run_parallel.jl case.toml` initializes MPI and binds devices before creating solver arrays.
It preserves distinct node-local bindings, including launcher masks exposing one GPU per rank.
When ranks share a visible pool and collide, it assigns distinct physical devices using CUDA
UUIDs or ROCm PCI bus identities, not process-local device indices. Insufficient devices,
inventory failures, and selection failures are reported collectively before the solve.
Set `OPENCFD_DEVICE_BINDING=preserve` to validate existing bindings without reassignment;
the default is `auto`. CPU runs do not bind GPUs. This shared helper is currently used by
the Moll parallel launcher, not automatically by every solver entry point.

Regression coverage includes synthetic physical inventories under actual two-rank CPU MPI,
global observer reductions, empty ranks, root-only output, and collective invalid-state errors.
These tests do not certify physical multi-GPU CUDA/ROCm execution.

## Geometry and initial data

- Standard spherical map x=r sin(theta) cos(phi), y=r sin(theta) sin(phi), z=r cos(theta).
- r in [5,1005]; theta and phi both centered on pi/2 with full extent 33.8 degrees.
- r_i=5*(1005/5)^(i/Nr); both angular coordinates are uniform. Jet axis is +y.
- rho=(5/r)^3, p=(5/r)^4, velocity zero, gamma=5/3, GM=20. No imposed seed perturbation.
- Monopole + paraboloidal vector potential, beta=1/9 and Bmono/Bpara=30 at the bottom axis.
- About +y: R=sqrt(x^2+z^2), A=(z*f,0,-x*f),
  f=C/[r(r+y)]+D/[sqrt(R^2+(y+R0)^2)+y+R0],
  C=sqrt(mu0)*sqrt(18)*(30/31)*25, D=sqrt(mu0)*sqrt(18)*(1/31)*(5+R0).
- CT initializes face fluxes by the discrete curl. The solver evolves Cartesian components on this
  curvilinear mesh; it does not use a rectangular physical domain or a polar-axis singularity.
- Native runtime extends mesh ghost coordinates and computes conservative metric areas/volumes;
  its geometric discretization is not identical to the original spherical-coordinate code.

## Boundaries

The TOML zero_gradient labels are bootstrap placeholders overridden by case callbacks.
Logical xlo/xhi mean inner/outer r, ylo/yhi mean theta faces, zlo/zhi mean phi faces.

- Top and sides: mirror corresponding interior layers, rather than copy the nearest layer.
  rho,p and spherical velocity components are even extended; no velocity sign reversal or outflow-only clipping.
- Inner sphere: analytic initial rho,p in all ghost layers; prescribed rotation around +y within R<=0.5,
  v=Omega*(z,0,-x), zero elsewhere. Omega=0.1*vA(rim)/0.5, with local total initial field at r=5,R=0.5.
- Magnetic: mirror face-normal field component values (flux/metric area) to obtain transverse ghost data;
  recursively solve the discrete divergence equation for each outward normal ghost face. Preserve all
  physical-domain face fluxes, including the boundary interface. Corner ownership is r, then theta, then phi.
- Native CT edge EMFs follow the Riemann flux. No additional wall or imposed line-tied EMF is installed.

## Temperature control and numerics

Moll et al. 2008 Eq.(11): delta_p=-p_initial*(T/T_initial-1)*dt/tau_K, applied once after each full step,
before diagnostics and output. Add delta_p/(gamma-1) to total energy; reject nonpositive updated pressure.
Code time uses sqrt(p_b/rho_b); paper time = code time*sqrt(gamma), including the tau_K conversion.
The 2009 text states roughly factor-100 temperature control but does not supply its tau_K numerically.
This implementation does not claim factor-100 regulation has been calibrated.

HLLE, RK3, CT, native seventh-order reconstruction, local first-order positivity flux correction.
The paper used MP5/HLL/RK3 and a thermal-energy fallback; these numerical methods are not identical.
Floors rho=1e-14,p=1e-16 are below the full-domain initial atmosphere; positivity mode remains strict.

## Evidence

Moll 2009: sections 2.1--2.3, equations (3)--(7), Table 1.
https://arxiv.org/abs/0907.3362
Moll et al. 2008: sections 3.1--3.3; Eq.(11) cooling, section 4 tau_K=2;
section 3.3 mirrored open boundaries and solenoidal normal field.
https://arxiv.org/pdf/0809.3165

Each output directory has its extension/boundary copies, requested/effective config, mesh audit,
mesh HDF5, and (if run) diagnostics and 3D XMF/HDF5. A completed.txt denotes only reaching the selected time.

## GPU adaptation (2026-09-09)

### Backend contract (2026-09-10)

`--device=cpu|cuda|rocm` selects execution hardware only. Every backend uses
CT, strict positivity, CT first-order flux correction and Float64 by default.
Use `--precision=float32` explicitly when lower precision is intended.
ROCm compilation and performance of this common configuration remain unverified;
an unavailable or unsupported backend must fail instead of changing the scheme.
For non-CT configurations supplied outside this launcher, `relative_divb=NaN`
means the face-based divergence diagnostic is unavailable, not zero divergence.
Previously generated ROCm runs with CT disabled, repair positivity or Float32
defaults are different numerical experiments and cannot establish backend parity.

Use --device=cuda for a single NVIDIA GPU; --device=cpu remains available. Production source, cooling and physical-boundary operations now use backend kernels in backend_kernels.jl. boundary.jl retains the CPU reference for comparison. Initialization and recorded diagnostics explicitly transfer to host; no scalar GPU fallback is allowed. The CPU kernel version matched all recorded four-step diagnostics exactly against the previous CPU implementation. Actual CUDA validation is scheduled separately; this is not yet a speedup or GPU correctness claim.
