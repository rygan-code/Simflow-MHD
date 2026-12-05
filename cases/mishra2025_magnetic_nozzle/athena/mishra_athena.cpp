//========================================================================================
// Local comparison problem for the Mishra magnetic-nozzle reproduction.
//
// This is a total-field Athena++ comparison case.  It uses the same SI
// density/pressure/velocity scales and Cartesian slab as the Simflow
// reproduction, but Athena++ evolves the initialized magnetic field instead
// of freezing an analytic background field.  Uniform Ohmic diffusivity is
// enabled through problem/eta_ohm in the input file.
//========================================================================================

#include <cmath>
#include <algorithm>

#include "../athena.hpp"
#include "../athena_arrays.hpp"
#include "../bvals/bvals.hpp"
#include "../coordinates/coordinates.hpp"
#include "../eos/eos.hpp"
#include "../field/field.hpp"
#include "../hydro/hydro.hpp"
#include "../mesh/mesh.hpp"
#include "../parameter_input.hpp"

#if !MAGNETIC_FIELDS_ENABLED
#error "mishra_athena requires magnetic fields"
#endif

namespace {
Real rho0, p0, ujet, rin;
Real b0_code, coil_center, coil_radius, coil_length;
Real gm1;
const int nseg = 128;

// Athena++ uses magnetic pressure B^2/2 (mu0=1).  The input B0 is supplied in
// Tesla and converted to the corresponding SI-energy unit here.
const Real mu0 = 4.0 * PI * 1.0e-7;

inline Real current_scale() {
  // The one-turn Simflow model places its filament at coil_center.  Its
  // on-axis center field per unit current is therefore 1/(2R).
  const Real center_per_current = 1.0 / (2.0 * coil_radius);
  return b0_code / center_per_current;
}

// Rotationally covariant meridional-plane vector potential used by Simflow's
// production finite-solenoid model.  The returned pair is (A_y,A_z) in Athena
// code units; A_x is zero.
inline void vector_potential(Real x, Real y, Real z, Real &ay, Real &az) {
  const Real radius = std::sqrt(y*y + z*z);
  const Real dphi = 2.0 * PI / static_cast<Real>(nseg);
  const Real half = 0.5 * coil_length;
  const Real scale = current_scale() / (4.0 * PI);
  Real aphi = 0.0;
  // The comparison case uses one turn.  Keep the loop general for input
  // compatibility with the finite-solenoid normalization.
  const int turns = 1;
  for (int turn = 0; turn < turns; ++turn) {
    const Real xt = coil_center - half +
        (static_cast<Real>(turn) + 0.5) * coil_length / turns;
    for (int s = 0; s < nseg; ++s) {
      const Real phi = (static_cast<Real>(s) + 0.5) * dphi;
      const Real sy = coil_radius * std::cos(phi);
      const Real sz = coil_radius * std::sin(phi);
      const Real dx = x - xt;
      const Real dy = radius - sy;
      const Real dz = -sz;
      const Real inv_r = 1.0 / std::sqrt(dx*dx + dy*dy + dz*dz + 1.0e-18);
      const Real dlz =  coil_radius * std::cos(phi) * dphi;
      aphi += dlz * inv_r;
    }
  }
  const Real azimuthal_scale = (radius > 0.0) ? scale*aphi/radius : 0.0;
  ay = -azimuthal_scale*z;
  az =  azimuthal_scale*y;
}

// Discrete curl of the edge-centered vector potential.  Using the same edge
// values in all three face loops makes the initial face field divergence-free
// to roundoff, which is the relevant CT invariant for this comparison.
inline Real ax1(const Coordinates *pco, int i) { return pco->x1f(i); }
inline Real ax2(const Coordinates *pco, int j) { return pco->x2f(j); }
inline Real ax3(const Coordinates *pco, int k) { return pco->x3f(k); }

inline Real az_edge(const Coordinates *pco, int i, int j, int k) {
  Real ay, az;
  vector_potential(ax1(pco, i), ax2(pco, j), ax3(pco, k), ay, az);
  return az;
}
inline Real ay_edge(const Coordinates *pco, int i, int j, int k) {
  Real ay, az;
  vector_potential(ax1(pco, i), ax2(pco, j), ax3(pco, k), ay, az);
  return ay;
}

inline Real edge_integral(const Coordinates *pco,
                          int i0, int j0, int k0,
                          int i1, int j1, int k1) {
  Real ay0, az0, ay1, az1;
  vector_potential(ax1(pco, i0), ax2(pco, j0), ax3(pco, k0), ay0, az0);
  vector_potential(ax1(pco, i1), ax2(pco, j1), ax3(pco, k1), ay1, az1);
  const Real dx = ax1(pco, i1) - ax1(pco, i0);
  const Real dy = ax2(pco, j1) - ax2(pco, j0);
  const Real dz = ax3(pco, k1) - ax3(pco, k0);
  return 0.5*(ay0 + ay1)*dy + 0.5*(az0 + az1)*dz + 0.0*dx;
}

} // namespace

void MishraInnerX1(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim,
                   FaceField &b, Real time, Real dt,
                   int il, int iu, int jl, int ju, int kl, int ku, int ngh);

void Mesh::InitUserMeshData(ParameterInput *pin) {
  rho0 = pin->GetReal("problem", "rho0");
  p0 = pin->GetReal("problem", "p0");
  ujet = pin->GetReal("problem", "ujet");
  rin = pin->GetReal("problem", "rin");
  const Real b0_si = pin->GetReal("problem", "b0_si");
  b0_code = b0_si / std::sqrt(mu0);
  coil_center = pin->GetReal("problem", "coil_center");
  coil_radius = pin->GetReal("problem", "coil_radius");
  coil_length = pin->GetReal("problem", "coil_length");
  gm1 = pin->GetReal("hydro", "gamma") - 1.0;
  EnrollUserBoundaryFunction(BoundaryFace::inner_x1, MishraInnerX1);
}

void MeshBlock::ProblemGenerator(ParameterInput *pin) {
  // Hydrodynamic state: uniform paper inlet state throughout the initial
  // domain, matching the Simflow Mishra reproduction.  The x1 boundary still
  // applies the inlet only for r <= rin and the dielectric wall above it.
  for (int k = ks; k <= ke; ++k) {
    for (int j = js; j <= je; ++j) {
      for (int i = is; i <= ie; ++i) {
        const Real vx = ujet;
        phydro->u(IDN,k,j,i) = rho0;
        phydro->u(IM1,k,j,i) = rho0 * vx;
        phydro->u(IM2,k,j,i) = 0.0;
        phydro->u(IM3,k,j,i) = 0.0;
      }
    }
  }

  // Initialize all face fields as the discrete curl of the vector potential.
  for (int k = ks; k <= ke; ++k) {
    for (int j = js; j <= je; ++j) {
      for (int i = is; i <= ie+1; ++i) {
        const Real dz = pcoord->x3f(k+1) - pcoord->x3f(k);
        const Real dy = pcoord->x2f(j+1) - pcoord->x2f(j);
        const Real flux =
            edge_integral(pcoord, i,j,k,   i,j+1,k)
          + edge_integral(pcoord, i,j+1,k, i,j+1,k+1)
          - edge_integral(pcoord, i,j,k+1, i,j+1,k+1)
          - edge_integral(pcoord, i,j,k,   i,j,k+1);
        pfield->b.x1f(k,j,i) = flux/(dy*dz);
      }
    }
  }
  for (int k = ks; k <= ke; ++k) {
    for (int j = js; j <= je+1; ++j) {
      for (int i = is; i <= ie; ++i) {
        const Real dx = pcoord->x1f(i+1) - pcoord->x1f(i);
        const Real dz = pcoord->x3f(k+1) - pcoord->x3f(k);
        const Real flux =
            edge_integral(pcoord, i,j,k,     i,j,k+1)
          + edge_integral(pcoord, i,j,k+1,   i+1,j,k+1)
          - edge_integral(pcoord, i+1,j,k,   i+1,j,k+1)
          - edge_integral(pcoord, i,j,k,     i+1,j,k);
        pfield->b.x2f(k,j,i) = flux/(dx*dz);
      }
    }
  }
  for (int k = ks; k <= ke+1; ++k) {
    for (int j = js; j <= je; ++j) {
      for (int i = is; i <= ie; ++i) {
        const Real dx = pcoord->x1f(i+1) - pcoord->x1f(i);
        const Real dy = pcoord->x2f(j+1) - pcoord->x2f(j);
        const Real flux =
            edge_integral(pcoord, i,j,k,     i+1,j,k)
          + edge_integral(pcoord, i+1,j,k,   i+1,j+1,k)
          - edge_integral(pcoord, i,j+1,k,   i+1,j+1,k)
          - edge_integral(pcoord, i,j,k,     i,j+1,k);
        pfield->b.x3f(k,j,i) = flux/(dx*dy);
      }
    }
  }

  if (NON_BAROTROPIC_EOS) {
    for (int k = ks; k <= ke; ++k) {
      for (int j = js; j <= je; ++j) {
        for (int i = is; i <= ie; ++i) {
          const Real vx = phydro->u(IM1,k,j,i) / rho0;
          const Real bx = 0.5*(pfield->b.x1f(k,j,i) + pfield->b.x1f(k,j,i+1));
          const Real by = 0.5*(pfield->b.x2f(k,j,i) + pfield->b.x2f(k,j+1,i));
          const Real bz = 0.5*(pfield->b.x3f(k,j,i) + pfield->b.x3f(k+1,j,i));
          phydro->u(IEN,k,j,i) = p0/gm1 + 0.5*rho0*vx*vx
              + 0.5*(bx*bx + by*by + bz*bz);
        }
      }
    }
  }
}

void MishraInnerX1(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim,
                   FaceField &b, Real time, Real dt,
                   int il, int iu, int jl, int ju, int kl, int ku, int ngh) {
  for (int k = kl; k <= ku; ++k) {
    for (int j = jl; j <= ju; ++j) {
      const Real y = pco->x2v(j);
      const Real z = pco->x3v(k);
      const Real r = std::sqrt(y*y + z*z);
      for (int n = 1; n <= ngh; ++n) {
        const int ig = il - n;
        if (r <= rin) {
          prim(IDN,k,j,ig) = rho0;
          prim(IVX,k,j,ig) = ujet;
          prim(IVY,k,j,ig) = 0.0;
          prim(IVZ,k,j,ig) = 0.0;
          prim(IPR,k,j,ig) = p0;
        } else {
          prim(IDN,k,j,ig) = prim(IDN,k,j,il);
          prim(IVX,k,j,ig) = -prim(IVX,k,j,il);
          prim(IVY,k,j,ig) = prim(IVY,k,j,il);
          prim(IVZ,k,j,ig) = prim(IVZ,k,j,il);
          prim(IPR,k,j,ig) = prim(IPR,k,j,il);
        }
      }
    }
  }
  // Copy the initialized total field through the boundary.  This is a simple
  // total-field analogue; it is deliberately different from Simflow's frozen
  // analytic B0 + evolved-perturbation ghost rule.
  for (int k = kl; k <= ku; ++k) {
    for (int j = jl; j <= ju; ++j) {
      for (int n = 1; n <= ngh; ++n) {
        const int ig = il - n;
        b.x1f(k,j,ig) = b.x1f(k,j,il);
      }
    }
  }
  for (int k = kl; k <= ku+1; ++k) {
    for (int j = jl; j <= ju+1; ++j) {
      for (int n = 1; n <= ngh; ++n) {
        const int ig = il - n;
        b.x2f(k,j,ig) = b.x2f(k,j,il);
        b.x3f(k,j,ig) = b.x3f(k,j,il);
      }
    }
  }
}
