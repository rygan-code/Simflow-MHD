"""Quadrature for forward-normalized, one-sided real Fourier coefficients."""

import numpy as np


def modal_weights(nmodes, theta_grid):
    """Full-circle Parseval weights: 2*pi at DC/Nyquist, 4*pi otherwise."""
    theta = np.asarray(theta_grid)
    if theta.ndim != 1 or len(theta) < 2 or not np.all(np.isfinite(theta)):
        raise ValueError("theta_grid must contain at least two finite angles")
    if not np.allclose(np.diff(theta), 2 * np.pi / len(theta), rtol=1e-10, atol=1e-12):
        raise ValueError("theta_grid must sample one full circle uniformly without its endpoint")
    if not 1 <= nmodes <= len(theta) // 2 + 1:
        raise ValueError("mode count exceeds the one-sided Fourier grid")
    weights = np.full(nmodes, 4 * np.pi)
    weights[0] = 2 * np.pi
    if len(theta) % 2 == 0 and nmodes == len(theta) // 2 + 1:
        weights[-1] = 2 * np.pi
    return weights


def signed_members(mode, angular_count):
    """DFT members of a real modal group; DC and Nyquist occur only once."""
    if mode == 0 or (angular_count % 2 == 0 and mode == angular_count // 2):
        return (mode,)
    return (mode, -mode)
