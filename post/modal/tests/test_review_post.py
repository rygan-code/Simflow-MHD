"""Focused modal regressions; run directly with Python, no test dependency."""

import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from io_coeff import load_coefficients
from helicity import compute_vorticity_spectral, helical_decomposition
from energy_transfer import compute_transfer_matrix
from transport import energy_budget_x
from spod import spod_single_mode
from compare_cases import analyze_single_case


def grids():
    return np.linspace(0.25, 1.0, 4), np.arange(8) * 0.25, np.arange(16) * np.pi / 8


def test_julia_axes():
    radial, axial, theta = grids()
    coefficients = np.arange(3 * 4 * 8).reshape(3, 4, 8).astype(complex)
    with tempfile.TemporaryDirectory() as directory:
        with h5py.File(Path(directory) / "coeff-1.h5", "w") as output:
            output.attrs.update(time=0.1, step=1)
            for name, values in zip(("r_grid", "x_grid", "theta_grid"), (radial, axial, theta)):
                output[name] = values
            for name in ("u_hat", "ur_hat", "uth_hat"):
                output[name] = coefficients.transpose(2, 1, 0)
        velocity, times, grid, steps = load_coefficients(directory, verbose=False)
    assert velocity.shape == (1, 3, 4, 8, 3)
    np.testing.assert_array_equal(velocity[0, ..., 0], coefficients)


def test_full_curl():
    radial, axial, theta = grids()
    velocity = np.zeros((1, 3, 4, 8, 3), dtype=complex)
    velocity[:, 1, ..., 0] = 1
    velocity[:, 2, ..., 1] = 1
    vorticity = compute_vorticity_spectral(velocity, radial, axial)
    np.testing.assert_allclose(vorticity[0, 1, ..., 1], np.broadcast_to(1j / radial[:, None], (4, 8)))
    np.testing.assert_allclose(vorticity[0, 2, ..., 0], np.broadcast_to(-2j / radial[:, None], (4, 8)))
    radial = np.array([0.0, 0.15, 0.4, 1.0])
    velocity[:] = 0
    velocity[0, 0, ..., 2] = radial[:, None]
    vorticity = compute_vorticity_spectral(velocity, radial, axial)
    np.testing.assert_allclose(vorticity[0, 0, ..., 0], 2, atol=1e-12)


def test_helical_axial_fft():
    radial, axial, theta = grids()
    velocity = np.zeros((2, 2, 4, 8, 3), dtype=complex)
    velocity[0, 1, ..., 1] = 1
    velocity[1] = -velocity[0]
    steady_positive, steady_negative = helical_decomposition(velocity[:1], radial, axial, theta)
    np.testing.assert_allclose(steady_positive[:, 1:] + steady_negative[:, 1:], 0, atol=1e-28)
    positive, negative = helical_decomposition(velocity, radial, axial, theta)
    np.testing.assert_allclose(positive[:, 1:], 0, atol=1e-28)
    np.testing.assert_allclose(negative[:, 1:], 0, atol=1e-28)
    np.testing.assert_allclose(positive[1, 0] + negative[1, 0], 4.0)
    repeated = np.repeat(velocity, 2, axis=3)
    refined, _ = helical_decomposition(repeated, radial, np.arange(16) * 0.125, theta)
    np.testing.assert_allclose(refined[1, 0], positive[1, 0])


def test_instantaneous_transfer_average():
    radial, axial, theta = grids()
    random = np.random.default_rng(81)
    snapshot = random.normal(size=(1, 3, 4, 8, 3)).astype(complex)
    single, modes = compute_transfer_matrix(snapshot, radial, axial, theta)
    combined, _ = compute_transfer_matrix(np.concatenate((snapshot, 3 * snapshot)), radial, axial, theta)
    assert np.linalg.norm(single) > 0.1
    np.testing.assert_allclose(combined, 14 * single, atol=1e-11)


def test_physical_axial_derivative():
    axial = np.array([0.0, 0.1, 0.4, 0.9])
    energy = np.broadcast_to(np.arange(4)[:, None, None] * 0.2, (4, 2, 4)).copy()
    flux = np.broadcast_to(axial, energy.shape).copy()
    rate, divergence, residual = energy_budget_x(energy, flux, 0.2, axial)
    np.testing.assert_allclose(rate, 1)
    np.testing.assert_allclose(divergence, -1)
    np.testing.assert_allclose(residual, 2)


def test_reduced_spod_rank():
    random = np.random.default_rng(91)
    snapshots = random.normal(size=(2, 64)) + 1j * random.normal(size=(2, 64))
    result = spod_single_mode(snapshots, 0.1, n_fft=8)
    assert result["n_blk"] == 15
    assert result["energy"].shape == (8, 2)
    assert result["modes"].shape == (8, 2, 2)
    for vectors in result["modes"]:
        np.testing.assert_allclose(vectors.conj().T @ vectors, np.eye(2), atol=1e-12)


def test_comparison_plot_contract():
    radial, axial, theta = grids()
    random = np.random.default_rng(19)
    velocity = random.normal(size=(16, 3, 4, 8, 3)).astype(complex)
    times = np.arange(16) * 0.1
    grid = dict(r_grid=radial, x_grid=axial, theta_grid=theta)
    from visualize import plot_helicity_spectrum
    with tempfile.TemporaryDirectory() as directory:
        with patch("compare_cases.prepare_for_spod", return_value=(velocity, times, 0.1, grid, {})), \
                patch("compare_cases.plot_helicity_spectrum", wraps=plot_helicity_spectrum) as plot:
            result = analyze_single_case(directory, "review", directory, verbose=False)
        modes, frequencies, spectrum, positive, negative = plot.call_args.args[:5]
        assert spectrum.shape == (len(modes), len(frequencies))
        assert positive.shape == negative.shape == (len(modes),)
        assert np.all(frequencies >= 0)
        assert result["H"].shape == (16, 3)
        assert (Path(directory) / "helicity_review.png").stat().st_size > 1000


if __name__ == "__main__":
    failures = []
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            try:
                test()
                print(f"PASS {name}")
            except Exception as error:
                failures.append(name)
                print(f"FAIL {name}: {type(error).__name__}: {error}")
    assert not failures, failures
