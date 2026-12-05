"""Instantaneous cylindrical modal advection, averaged after projection.

T[i,j] is the energy rate received by real modal group i from advected
(donor) group j: T[i,j] = -<u_i, (u . D) u_j>_V,t, with D the cylindrical
covariant derivative. The full velocity supplies the advecting mode.
Rows are net modal gains, not zero constraints. Total conservation needs
a solenoidal advector, no boundary energy flux, adequate quadrature and
resolved nonlinear products.
"""

import numpy as np
from fourier import modal_weights, signed_members


def compute_transfer_matrix(u_hat, r_grid, x_grid, theta_grid, modes=None):
    """Return (T, modes) for forward-normalized real one-sided Fourier data.

    Input axes are (time, mode, radius, x, component); components are (x,r,theta).
    For receiver p and donor q, the advector has wave number p-q (DFT indices).
    Both signs of each real donor are included. DC and even-grid Nyquist are
    single DFT bins; the Nyquist theta derivative is zero at the sample nodes.
    The theta operation is collocation convolution, including wrapped bins.
    Radial quadrature is r*gradient(r), axial quadrature dx; x is uniform/periodic.
    Default modes selects the first eight real modal groups.
    """
    velocity = np.asarray(u_hat)
    radial, axial = np.asarray(r_grid), np.asarray(x_grid)
    time_count, mode_count, radial_count, axial_count, component_count = velocity.shape
    angular_count = len(theta_grid)
    angular_weights = modal_weights(mode_count, theta_grid)
    if time_count < 1 or component_count != 3 or radial.shape != (radial_count,) or axial.shape != (axial_count,):
        raise ValueError("velocity dimensions must match the cylindrical grid and three components")
    if radial_count < 2 or np.any(np.diff(radial) <= 0) or np.any(radial < 0):
        raise ValueError("radial grid must have at least two increasing nonnegative points")
    if axial_count < 2 or np.any(np.diff(axial) <= 0) or not np.allclose(np.diff(axial), axial[1] - axial[0]):
        raise ValueError("spectral x differentiation requires a uniform increasing grid")
    selected = list(range(min(mode_count, 8))) if modes is None else list(modes)
    if len(set(selected)) != len(selected) or any(not isinstance(mode, (int, np.integer)) or not 0 <= mode < mode_count for mode in selected):
        raise ValueError("modes must be distinct retained nonnegative mode indices")

    axial_spacing = axial[1] - axial[0]
    wave_numbers = 2 * np.pi * np.fft.fftfreq(axial_count, d=axial_spacing)
    if axial_count % 2 == 0:
        wave_numbers[axial_count // 2] = 0
    volume = radial * np.gradient(radial) * axial_spacing
    inverse_radius = np.divide(1., radial, out=np.zeros_like(radial, dtype=float), where=radial != 0)

    def coefficient(mode):
        wrapped = mode % angular_count
        signed = wrapped if wrapped <= angular_count // 2 else wrapped - angular_count
        if abs(signed) >= mode_count:
            return None
        values = velocity[:, abs(signed)]
        return values.conj() if signed < 0 else values

    transfer = np.zeros((len(selected), len(selected)))
    for donor_index, donor in enumerate(selected):
        for signed_donor in signed_members(donor, angular_count):
            advected = coefficient(signed_donor)
            derivative_x = np.fft.ifft(np.fft.fft(advected, axis=2) *
                                      (1j * wave_numbers[None, None, :, None]), axis=2)
            derivative_r = np.gradient(advected, radial, axis=1, edge_order=min(2, radial_count - 1))
            angular_wave = signed_donor if len(signed_members(donor, angular_count)) == 2 else 0
            for receiver_index, receiver in enumerate(selected):
                advector = coefficient(receiver - signed_donor)
                if advector is None:
                    continue
                angular_advector = advector[..., 2] * inverse_radius[None, :, None]
                nonlinear = (advector[..., 0, None] * derivative_x +
                             advector[..., 1, None] * derivative_r +
                             angular_advector[..., None] * (1j * angular_wave) * advected)
                nonlinear[..., 1] -= angular_advector * advected[..., 2]
                nonlinear[..., 2] += angular_advector * advected[..., 1]
                projection = np.sum(velocity[:, receiver].conj() * nonlinear, axis=-1)
                transfer[receiver_index, donor_index] -= angular_weights[receiver] * np.sum(
                    projection.real.mean(axis=0) * volume[:, None])
    return transfer, selected


def verify_conservation(T, modes, tol=0.1, verbose=True):
    """Check total transfer only for a closed, resolved, solenoidal budget.

    Individual row/column sums are net modal gains/losses, not zero constraints.
    Truncated donor/receiver subsets need not form a closed energy budget.
    """
    total = np.sum(T)
    scale = np.abs(T).sum() + 1e-30
    relative_error = abs(total) / scale
    if verbose:
        print(f"[G6] sum(T)={total:.6e}, sum(abs(T))={scale:.6e}, relative error={relative_error:.3%}")
        print(f"  net modal gains={np.sum(T, axis=1)}")
        print(f"  {'PASS' if relative_error < tol else 'FAIL'} (tolerance={tol:.1%})")
    return relative_error < tol, relative_error


def classify_chirality_channels(T, E_plus, E_minus, modes):
    """Sum absolute off-diagonal transfer by the sign of modal helicity."""
    chirality = np.sign(E_plus[modes] - E_minus[modes])
    same, cross = 0.0, 0.0
    for receiver in range(len(modes)):
        for donor in range(len(modes)):
            if receiver == donor:
                continue
            if chirality[receiver] == chirality[donor] and chirality[receiver] != 0:
                same += abs(T[receiver, donor])
            else:
                cross += abs(T[receiver, donor])
    return same, cross
