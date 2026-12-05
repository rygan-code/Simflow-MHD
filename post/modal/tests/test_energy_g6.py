"""G6: modal energy exchange in a closed, solenoidal manufactured flow."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from energy_transfer import compute_transfer_matrix, verify_conservation


def make_turbulent_field(nrad=96, nx=16, ntheta=32, nt=2, dt=1e-5, seed=42):
    """Use a cross-plane streamfunction with zero normal wall velocity.

    u_r = (1/r)*d_theta(psi), u_theta = -d_r(psi), so cylindrical
    divergence vanishes. Axial velocity has no x dependence. Both psi and
    its radial derivative vanish at the two radial boundaries.
    Coefficients use the online writer's forward normalization.
    """
    radial = np.linspace(0.05, 0.5, nrad)
    axial = np.arange(nx) * 15 / nx
    theta = np.arange(ntheta) * 2 * np.pi / ntheta
    times = np.arange(nt) * dt
    lower = radial - radial[0]
    upper = radial[-1] - radial
    first = lower**2 * upper**2
    first_derivative = 2 * lower * upper * (upper - lower)
    second = lower**3 * upper**2
    second_derivative = 3 * lower**2 * upper**2 - 2 * lower**3 * upper
    velocity = np.zeros((nt, ntheta // 2 + 1, nrad, nx, 3), dtype=complex)
    velocity[:, 0, ..., 0] = (1 + 0.1 * radial)[:, None]
    velocity[:, 1, ..., 0] = (0.2j * first)[:, None]
    velocity[:, 1, ..., 1] = (0.5j * first / radial)[:, None]
    velocity[:, 1, ..., 2] = (-0.5 * first_derivative)[:, None]
    velocity[:, 2, ..., 1] = (second / radial)[:, None]
    velocity[:, 2, ..., 2] = (0.5j * second_derivative)[:, None]
    return velocity, times, radial, axial, theta


def test_g6():
    errors = []
    for radial_count in (48, 96):
        velocity, times, radial, axial, theta = make_turbulent_field(nrad=radial_count)
        transfer, modes = compute_transfer_matrix(velocity, radial, axial, theta, modes=[0, 1, 2, 3])
        assert np.abs(transfer).sum() > 1e-9
        ok, relative_error = verify_conservation(transfer, modes, tol=0.003)
        errors.append(relative_error)
        assert ok, f"nonconservative transfer at nrad={radial_count}: {relative_error}"
    assert errors[1] < errors[0] / 3, errors
    print(f"PASS G6: relative closure errors {errors}")
    return True


if __name__ == "__main__":
    test_g6()
