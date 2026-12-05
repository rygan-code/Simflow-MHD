# Modal coefficient format

The online Julia writer stores normalized Fourier coefficients:
`u_hat[m] = sum(u(theta) * exp(-im * theta)) / ntheta`.
All radii use this normalization, including the axis cutoff. Modes above
the cutoff's retained zero mode are set to zero there.

Julia arrays have `(mode, radius, x)` axes. Their HDF5 datasets have
`(x, radius, mode)` axes when read by h5py. New files record
`coefficient_axis_order = "x,radius,mode"` and
`fourier_normalization = "forward"` as root attributes.
`load_coefficients` returns `(time, mode, radius, x, component)`.
Files without axis metadata are interpreted as legacy Julia output.
Their historical amplitudes are retained: old snapshots used inconsistent
normalization across the axis cutoff and should be regenerated before
quantitative comparison with normalized snapshots.

Axial helical spectra transform the physical x samples with a normalized
FFT, then average instantaneous projected energies. The zero wavevector
has no preferred helicity and its energy is split equally. As before,
the projection is local in radius and excludes longitudinal energy for
nonzero wavevectors; it is not a full radial eigenfunction decomposition.

`energy_budget_x(E_profile, F_profile, dt, x_grid)` requires physical
axial coordinates, including for nonuniform grids.

## Integrated Modal Budgets

For forward-normalized real one-sided coefficients, let `w_m = 2*pi`
for DC and the even-grid Nyquist bin, and `w_m = 4*pi` for other retained
modes (the positive and negative partners combined). Then
`E_m(x) = w_m/2 * sum_r |u_hat_m|^2 r dr` and
`H_m = w_m * sum_rx Re(conj(u_hat_m) . omega_hat_m) r dr dx`.
Radial quadrature retains `dr = gradient(r)`; axial spectral routines assume
a uniform periodic x grid. The factors do not depend on angular resolution.
The helical polarization routine still reports local radial sums of projected
coefficient energies, not this volume-integrated kinetic-energy budget.

The transfer matrix now uses receiver rows and donor columns:
`T_ij = -<u_i, (u . D) u_j>`, averaged over snapshots after the cubic product.
`D` is the cylindrical covariant derivative. For advector `a` and donor `b`,
the curvature terms are `-a_theta*b_theta/r` in the radial component and
`+a_theta*b_r/r` in the azimuthal component. The advector is the full field,
even when the requested receiver/donor list is a subset.

For each retained receiver bin `p` and signed donor bin `q`, only advecting
bin `p-q` contributes. Both donor signs are reconstructed by conjugation;
DC and Nyquist occur once. This is the real DFT collocation budget: indices
wrap modulo `ntheta`, and even-grid Nyquist first derivatives vanish at the
sample nodes. It agrees with independent real-space collocation products,
including Nyquist. Grid translations preserve all transfers. Arbitrary
angular-origin shifts preserve resolved, unaliased triads; aliased products
and the self-conjugate Nyquist bin have only the discrete-grid translation
symmetry. Refine the angular grid for continuous-origin-invariant budgets.

Positive `T_ij` means energy gained by i from j. Row sums are net advective
modal energy rates; neither rows nor columns must individually sum to zero.
Total zero transfer additionally requires a solenoidal advector, no boundary
energy flux, resolved nonlinear products and sufficient spatial quadrature.
No antisymmetrization or conservation correction is applied to measured data.

SPOD retains weak and exactly zero modes without an absolute amplitude cutoff.
An entirely zero input yields a zero spectrum on its normal frequency grid.
Comparison transport results retain each case's own `x_grid`; different
radial or axial grids are integrated independently, without implicit remapping.

Focused regressions:

```powershell
python post/modal/tests/test_review_post.py
python post/modal/tests/test_review2_post.py
$env:REVIEW_POST_PYTHON = (Get-Command python).Source
julia --project=. --startup-file=no tests/test_review_post.jl
julia --project=. --startup-file=no tests/test_review2_post.jl
```

The Julia test exercises the real online writer on CPU arrays. Setting
`REVIEW_POST_PYTHON` also checks its output through the Python reader.
