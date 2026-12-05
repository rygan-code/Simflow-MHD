"""Round-two numerical regressions, runnable directly without a test framework."""

import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from energy_transfer import compute_transfer_matrix
from helicity import modal_helicity
from transport import axial_energy_profile, compare_axial_transport
from spod import spod_all_modes, spod_spectrum
from visualize import plot_spod_spectrum, plot_axial_transport
from compare_cases import compare_three_cases
import matplotlib.pyplot as plt


def grid(angular_count=16):
    return np.array([0.25, 0.5, 0.75, 1.0]), np.arange(8) * 0.25, np.arange(angular_count) * 2 * np.pi / angular_count


def test_parseval_full_real_spectrum():
    for angular_count in (16, 17):
        radial, axial, theta = grid(angular_count)
        random = np.random.default_rng(81)
        physical = random.normal(size=(2, angular_count, 4, 8, 3))
        omega = random.normal(size=physical.shape)
        velocity = np.fft.rfft(physical, axis=1, norm="forward")
        vorticity = np.fft.rfft(omega, axis=1, norm="forward")
        energy, flux = axial_energy_profile(velocity, radial, axial, theta)
        weight = radial * np.gradient(radial) * (2 * np.pi / angular_count)
        kinetic = 0.5 * np.sum(physical**2, axis=-1)
        expected_energy = np.sum(kinetic * weight[None, None, :, None], axis=(1, 2))
        mean_axial = physical[..., 0].mean(axis=(0, 1))
        expected_flux = np.sum(kinetic * mean_axial[None, None] * weight[None, None, :, None], axis=(1, 2))
        np.testing.assert_allclose(energy.sum(axis=1), expected_energy, atol=1e-12)
        np.testing.assert_allclose(flux.sum(axis=1), expected_flux, atol=1e-12)
        _, helicity = modal_helicity(velocity, vorticity, radial, axial, theta)
        expected_helicity = np.sum(np.sum(physical * omega, axis=-1) * weight[None, None, :, None], axis=(1, 2, 3)) * (axial[1] - axial[0])
        np.testing.assert_allclose(helicity.sum(axis=1), expected_helicity, atol=1e-12)


def test_angular_resolution_does_not_change_integrals():
    results = []
    for angular_count in (16, 32):
        radial, axial, theta = grid(angular_count)
        velocity = np.zeros((2, 3, 4, 8, 3), dtype=complex)
        velocity[:, 0, ..., 0] = 1
        velocity[:, 2, ..., 2] = 0.5
        energy, _ = axial_energy_profile(velocity, radial, axial, theta)
        _, helicity = modal_helicity(velocity, velocity, radial, axial, theta)
        results.append((energy, helicity))
        np.testing.assert_allclose(energy[0, 0], np.pi * np.sum(radial * np.gradient(radial)))
        np.testing.assert_allclose(energy[0, 2], 0.5 * energy[0, 0])
    for coarse, fine in zip(*results):
        np.testing.assert_allclose(coarse, fine)


def test_signed_modes_and_donor_curvature_exchange():
    radial, axial, theta = grid()
    velocity = np.zeros((2, 2, 4, 8, 3), dtype=complex)
    velocity[:, 0, ..., 1] = 1
    velocity[:, 1, ..., 2] = 0.5
    transfer, modes = compute_transfer_matrix(velocity, radial, axial, theta)
    exchanged = np.pi * np.sum(np.gradient(radial)) * len(axial) * (axial[1] - axial[0])
    np.testing.assert_allclose(transfer, [[0, exchanged], [-exchanged, 0]], atol=1e-12)
    assert modes == [0, 1]
    np.testing.assert_allclose(transfer.sum(), 0, atol=1e-12)


def test_transfer_origin_invariance_subset_and_time_average():
    radial, axial, theta = grid(32)
    random = np.random.default_rng(912)
    velocity = random.normal(size=(2, 4, 4, 8, 3)) + 1j * random.normal(size=(2, 4, 4, 8, 3))
    velocity[:, 0] = velocity[:, 0].real
    transfer, _ = compute_transfer_matrix(velocity, radial, axial, theta)
    rotated = velocity * np.exp(1j * np.arange(4) * 0.73)[None, :, None, None, None]
    rotation, _ = compute_transfer_matrix(rotated, radial, axial, theta)
    translation, _ = compute_transfer_matrix(np.roll(velocity, 3, axis=3), radial, axial, theta)
    np.testing.assert_allclose(rotation, transfer, atol=1e-11)
    np.testing.assert_allclose(translation, transfer, atol=1e-11)
    subset, modes = compute_transfer_matrix(velocity, radial, axial, theta, modes=[3, 1])
    np.testing.assert_allclose(subset, transfer[np.ix_([3, 1], [3, 1])], atol=1e-11)
    single, _ = compute_transfer_matrix(velocity[:1], radial, axial, theta)
    combined, _ = compute_transfer_matrix(np.concatenate((velocity[:1], 3 * velocity[:1])), radial, axial, theta)
    np.testing.assert_allclose(combined, 14 * single, atol=1e-10)


def real_space_transfer(velocity, radial, axial, theta, modes):
    angular_count = len(theta)
    physical = np.fft.irfft(velocity, n=angular_count, axis=1, norm="forward")
    groups = []
    for mode in modes:
        isolated = np.zeros_like(velocity)
        isolated[:, mode] = velocity[:, mode]
        groups.append(np.fft.irfft(isolated, n=angular_count, axis=1, norm="forward"))
    axial_wave = 2 * np.pi * np.fft.fftfreq(len(axial), d=axial[1] - axial[0])
    axial_wave[len(axial) // 2] = 0
    angular_wave = np.arange(angular_count // 2 + 1, dtype=float)
    if angular_count % 2 == 0:
        angular_wave[-1] = 0
    volume = radial * np.gradient(radial) * (axial[1] - axial[0]) * 2 * np.pi / angular_count
    expected = np.zeros((len(modes), len(modes)))
    for donor, advected in enumerate(groups):
        derivative_x = np.fft.ifft(np.fft.fft(advected, axis=3) * (1j * axial_wave[None, None, None, :, None]), axis=3).real
        derivative_r = np.gradient(advected, radial, axis=2, edge_order=2)
        derivative_theta = np.fft.irfft(np.fft.rfft(advected, axis=1, norm="forward") *
                                       (1j * angular_wave[None, :, None, None, None]), n=angular_count, axis=1, norm="forward")
        angular_advection = physical[..., 2] / radial[None, None, :, None]
        nonlinear = physical[..., 0, None] * derivative_x + physical[..., 1, None] * derivative_r + angular_advection[..., None] * derivative_theta
        nonlinear[..., 1] -= angular_advection * advected[..., 2]
        nonlinear[..., 2] += angular_advection * advected[..., 1]
        for receiver, projected in enumerate(groups):
            dot = np.sum(projected * nonlinear, axis=-1)
            expected[receiver, donor] = -np.sum(dot.mean(axis=0) * volume[None, :, None])
    return expected


def test_transfer_matches_independent_physical_space_including_nyquist():
    for angular_count in (16, 17):
        radial, axial, theta = grid(angular_count)
        physical = np.random.default_rng(75).normal(size=(2, angular_count, 4, 8, 3))
        velocity = np.fft.rfft(physical, axis=1, norm="forward")
        modes = [0, 1, 2, angular_count // 2]
        actual, _ = compute_transfer_matrix(velocity, radial, axial, theta, modes=modes)
        expected = real_space_transfer(velocity, radial, axial, theta, modes)
        np.testing.assert_allclose(actual, expected, atol=1e-11)
        shifted = np.fft.rfft(np.roll(physical, 1, axis=1), axis=1, norm="forward")
        translated, _ = compute_transfer_matrix(shifted, radial, axial, theta, modes=modes)
        np.testing.assert_allclose(translated, actual, atol=1e-11)


def test_spod_preserves_small_and_zero_modes():
    times = np.arange(16, dtype=float)
    velocity = np.zeros((16, 2, 1, 1, 1), dtype=complex)
    velocity[:, 1, 0, 0, 0] = np.sin(2 * np.pi * times / 8)
    reference = spod_all_modes(velocity, times, 1.0, n_fft=8)
    small = spod_all_modes(velocity * 1e-12, times, 1.0, n_fft=8)
    for mode in (0, 1):
        np.testing.assert_allclose(small[mode]["energy"], reference[mode]["energy"] * 1e-24, rtol=1e-12, atol=1e-52)
    modes, frequencies, spectrum = spod_spectrum(small)
    np.testing.assert_array_equal(modes, [0, 1])
    assert spectrum[1].max() > 0
    zeros = spod_all_modes(np.zeros_like(velocity), times, 1.0, n_fft=8)
    assert np.all(spod_spectrum(zeros)[2] == 0)
    try:
        spod_spectrum({0: None})
    except ValueError as error:
        assert "at least one" in str(error)
    else:
        raise AssertionError("empty legacy results must produce a diagnostic")


def test_sparse_spectrum_and_zero_limit_plot():
    with tempfile.TemporaryDirectory() as directory:
        figure, axis = plt.subplots()
        with patch("visualize.plt.subplots", return_value=(figure, axis)):
            plot_spod_spectrum(np.array([8]), np.array([-1., 0., 1.]), np.array([[2., 3., 4.]]), Path(directory) / "sparse.png")
        np.testing.assert_allclose(np.asarray(axis.collections[0].get_array()).reshape(1, 3), np.log10([[2., 3., 4.]]))
        assert (Path(directory) / "sparse.png").stat().st_size > 1000
        figure, axis = plt.subplots()
        with patch("visualize.plt.subplots", return_value=(figure, axis)):
            plot_spod_spectrum(np.array([0, 8]), np.array([-1., 0., 1.]), np.ones((2, 3)), Path(directory) / "dc.png", m_max=0, f_max=0)
        assert axis.collections[0].get_array().size == 1


def test_each_comparison_case_keeps_its_grid():
    radial, axial, theta = grid()
    cases = {}
    for name, radius, locations, angles in (("caseA", radial, axial, theta), ("caseB", radial * 2, axial[:6] + 10, theta)):
        velocity = np.zeros((2, 2, len(radius), len(locations), 3), dtype=complex)
        velocity[:, 0, ..., 0] = 1
        cases[name] = {"u_hat": velocity, "grid": {"r_grid": radius, "x_grid": locations, "theta_grid": angles},
                       "m_arr": np.array([0, 1]), "f_arr": np.array([-1., 0., 1.]), "spectrum": np.ones((2, 3))}
    results = compare_axial_transport(cases)
    np.testing.assert_allclose(results["caseB"]["E_profile"][0], 4 * results["caseA"]["E_profile"][0, 0])
    with tempfile.TemporaryDirectory() as directory:
        figure, axis = plt.subplots()
        with patch("visualize.plt.subplots", return_value=(figure, axis)):
            plot_axial_transport(results, None, Path(directory) / "transport.png", m_show=[0])
        np.testing.assert_array_equal(axis.lines[0].get_xdata(), axial)
        np.testing.assert_array_equal(axis.lines[1].get_xdata(), axial[:6] + 10)
        with patch("compare_cases.analyze_single_case", side_effect=lambda path, label, out: cases[label]), \
                patch("compare_cases.compare_axial_transport", wraps=compare_axial_transport) as comparison:
            compare_three_cases(directory, directory, None, directory)
        assert comparison.call_args.args[0]["caseB"]["grid"] is cases["caseB"]["grid"]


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
