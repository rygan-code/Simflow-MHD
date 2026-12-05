# Moll-inspired open MHD pilot

This is a **short-domain mechanism test**, not a reproduction of Moll (2009).
Run from the repository root:

```powershell
julia --project=. cases/agn_moll/run.jl --smoke
julia --project=. cases/agn_moll/run.jl --control
julia --project=. cases/agn_moll/run.jl
```

The implementation is CPU-only, one rank / one block. Each run preserves its extension,
options, requested configuration, diagnostics, slices and volume output in a timestamped
`outputs` directory. It does not modify the solver or the older Borse cases.

## Equations and normalization

Ideal nonrelativistic MHD, gamma=5/3; rho_b=p_b=1, r_b=5, disk radius R_b=0.5.
Time is in code units L/sqrt(p_b/rho_b); multiply by sqrt(5/3) to obtain the
paper's t/(2 R_b/c_s,b). Initial rho=(5/r)^3, p=(5/r)^4, velocity zero.
Gravity g=-20 (x,y,z)/r^3 follows exactly from dp/dr=-rho GM/r^2.
The source adds dt*rho*g to momentum and dt*(rho*v).g to total energy in the
private Euler source candidate, before the solver's normal SSP-RK combination.

Define s=z+5, q=sqrt(x^2+y^2+s^2), r=sqrt(x^2+y^2+z^2):
C=sqrt(mu0)*sqrt(18)*(30/31)*25, D=sqrt(mu0)*sqrt(18)*(1/31)*10.
The vector potential A=(-y*f,x*f,0), f=C/[r(r+z)]+D/(q+s), gives a monopole plus
paraboloidal current-free field. At (0,0,5), beta=1/9 and Bmono/Bpara=30.
R0=5 is an explicit pilot choice. CT face fluxes use a discrete curl of A.
Magnetic components inside the solver carry sqrt(mu0); saved slice bphi removes it.

Bottom ghost atmosphere follows the analytic radial profiles. The imposed velocity
is (-Omega*y,Omega*x,0), Omega=0.1*sqrt(18)/0.5, within cylindrical radius 0.5,
and zero outside. Thus MA=0.1 uses the on-axis base Alfvén speed (an approximation
to an exactly rim-evaluated Mach number). Magnetic ghost data follow native CT
extrapolation. Edge electric fields are computed by the native numerical flux
from these states; no extra analytic line-tied edge EMF is imposed.

## Deliberate differences and interpretation limits

- Cartesian box [-1,1] x [-1,1] x [5,9], 16x16x32 cells; only four cells per disk radius.
- Top and side boundaries use native zero-gradient, not the paper's near-force-free treatment.
- No temperature relaxation, explicit resistivity, or prescribed nonaxisymmetric perturbation.
- Fixed dt=0.001, pilot final time 0.2; smoke final time 0.004.
- The discretization is not a well-balanced gravity scheme. The no-rotation control
  is essential: zero-gradient side/top ghosts do not maintain the analytic atmosphere.
- No claim of a resolved long jet, kink growth rate, convergence, or toroidal-field decay.

Diagnostics contain positivity minima, mass, toroidal magnetic energy, axial kinetic
energy, signed vertical velocity extrema, and relative staggered-field divergence.
Slices at y=+0.0625 supplement full XMF/HDF5 output. Compare both runs at equal time.

The final launcher explicitly enables native CT first-order flux correction. Initial runs without it failed strict positivity at steps 145 (rotation) and 166 (control); those failed outputs are retained. The high-order/low-order conservative flux blend is distinct from clipping negative cell pressure.
