#!/usr/bin/env python3
"""Compare the Mishra paper profile with matched Athena++ and Simflow runs."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import h5py
import numpy as np


MU0 = 4.0 * np.pi * 1.0e-7
TARGET_X = 1.0e-3
PAPER_U_LIMITS = (-2000.0, 10000.0)
PAPER_Y_LIMITS = (-2.0e-4, 1.4e-3)


def _vtk_array(blob: bytes, marker: bytes, count: int, *, lookup: bool = False):
    start = blob.find(marker)
    if start < 0:
        raise ValueError(f"missing VTK marker {marker!r}")
    if lookup:
        offset = blob.find(b"\n", blob.find(b"LOOKUP_TABLE", start)) + 1
    else:
        offset = blob.find(b"\n", start) + 1
    end = offset + 4 * count
    if offset <= 0 or end > len(blob):
        raise ValueError(f"invalid VTK payload after {marker!r}")
    return np.frombuffer(blob, dtype=">f4", count=count, offset=offset).copy()


def read_athena(path: Path):
    blob = path.read_bytes()
    dims = re.search(rb"DIMENSIONS\s+(\d+)\s+(\d+)\s+(\d+)", blob[:2000])
    time = re.search(rb"time=([^ ]+)", blob[:400])
    if dims is None or time is None:
        raise ValueError(f"invalid Athena VTK header: {path}")
    nx, ny, nz = (int(value) - 1 for value in dims.groups())
    ncells = nx * ny * nz
    x = _vtk_array(blob, f"X_COORDINATES {nx + 1} float".encode(), nx + 1)
    y = _vtk_array(blob, f"Y_COORDINATES {ny + 1} float".encode(), ny + 1)
    z = _vtk_array(blob, f"Z_COORDINATES {nz + 1} float".encode(), nz + 1)
    rho = _vtk_array(blob, b"SCALARS rho float", ncells, lookup=True)
    pressure = _vtk_array(blob, b"SCALARS press float", ncells, lookup=True)
    velocity = _vtk_array(blob, b"VECTORS vel float", 3 * ncells)
    magnetic_code = _vtk_array(blob, b"VECTORS Bcc float", 3 * ncells)
    shape = (nz, ny, nx)
    return {
        "path": str(path),
        "time": float(time.group(1)),
        "x": 0.5 * (x[:-1] + x[1:]),
        "y": 0.5 * (y[:-1] + y[1:]),
        "z": 0.5 * (z[:-1] + z[1:]),
        "rho": rho.reshape(shape).astype(float),
        "pressure": pressure.reshape(shape).astype(float),
        "velocity": velocity.reshape((*shape, 3)).astype(float),
        "magnetic": magnetic_code.reshape((*shape, 3)).astype(float) * np.sqrt(MU0),
    }


def _mesh_geometry(mesh_path: Path, shape):
    nz, ny, nx = shape
    with h5py.File(mesh_path, "r") as mesh:
        x_node = np.asarray(mesh["x"], dtype=float)[0, 0, : nx + 1]
        y_node = np.asarray(mesh["y"], dtype=float)[0, : ny + 1, 0]
        z_node = np.asarray(mesh["z"], dtype=float)[: nz + 1, 0, 0]
    dx, dy, dz = np.diff(x_node), np.diff(y_node), np.diff(z_node)
    volume = dz[:, None, None] * dy[None, :, None] * dx[None, None, :]
    return x_node, y_node, z_node, dx, dy, dz, volume


def read_opencfd(path: Path, mesh_path: Path):
    with h5py.File(path, "r") as checkpoint:
        q = np.asarray(checkpoint["Q"], dtype=float)
        if int(checkpoint["ct_background_split"][()]) != 1:
            raise ValueError("expected a background-split Simflow checkpoint")
        x_node, y_node, z_node, dx, dy, dz, volume = _mesh_geometry(
            mesh_path, q.shape[1:]
        )
        b0x_flux = np.asarray(checkpoint["B0x_face"], dtype=float)
        b0y_flux = np.asarray(checkpoint["B0y_face"], dtype=float)
        b0z_flux = np.asarray(checkpoint["B0z_face"], dtype=float)
        b0x = 0.5 * (b0x_flux[..., :-1] + b0x_flux[..., 1:]) / (
            dz[:, None, None] * dy[None, :, None]
        )
        b0y = 0.5 * (b0y_flux[:, :-1, :] + b0y_flux[:, 1:, :]) / (
            dz[:, None, None] * dx[None, None, :]
        )
        b0z = 0.5 * (b0z_flux[:-1, ...] + b0z_flux[1:, ...]) / (
            dy[None, :, None] * dx[None, None, :]
        )
        return {
            "path": str(path),
            "time": float(checkpoint["time"][()]),
            "step": int(checkpoint["step"][()]),
            "x": 0.5 * (x_node[:-1] + x_node[1:]),
            "y": 0.5 * (y_node[:-1] + y_node[1:]),
            "z": 0.5 * (z_node[:-1] + z_node[1:]),
            "volume": volume,
            "rho": q[0],
            "pressure": q[4],
            "velocity": np.moveaxis(q[1:4], 0, -1),
            "magnetic": np.moveaxis(q[6:9], 0, -1),
            "background_magnetic": np.stack((b0x, b0y, b0z), axis=-1),
        }


def read_opencfd_history(checkpoint_dir: Path, mesh_path: Path):
    rows = []
    paths = sorted(
        checkpoint_dir.glob("chk-*-b0.h5"),
        key=lambda path: int(re.search(r"chk-(\d+)-b0", path.name).group(1)),
    )
    for path in paths:
        with h5py.File(path, "r") as checkpoint:
            conserved = np.asarray(checkpoint["U"], dtype=float)
            _, _, _, _, _, _, volume = _mesh_geometry(mesh_path, conserved.shape[1:])
            totals = np.sum(conserved * volume[None, ...], axis=(1, 2, 3))
            rows.append(
                [
                    float(checkpoint["time"][()]),
                    int(checkpoint["step"][()]),
                    *[float(value) for value in totals],
                ]
            )
    if not rows:
        raise ValueError(f"no Simflow checkpoints found in {checkpoint_dir}")
    return np.asarray(rows, dtype=float)


def read_numeric_rows(path: Path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            rows.append([float(value) for value in stripped.split()])
    if not rows:
        raise ValueError(f"no numeric rows in {path}")
    return np.asarray(rows, dtype=float)


def digitize_paper(path: Path):
    from PIL import Image

    image = np.asarray(Image.open(path).convert("RGB"))
    black = np.max(image, axis=2) < 40
    x_frame = np.where(black.sum(axis=0) > image.shape[0] * 0.55)[0]
    y_frame = np.where(black.sum(axis=1) > image.shape[1] * 0.55)[0]
    if len(x_frame) == 0 or len(y_frame) == 0:
        raise ValueError(f"could not find the Fig. 11 frame in {path}")
    x_left, x_right = float(x_frame.min()), float(x_frame.max())
    y_top, y_bottom = float(y_frame.min()), float(y_frame.max())

    def u_value(pixel):
        return PAPER_U_LIMITS[0] + (pixel - x_left) * (
            PAPER_U_LIMITS[1] - PAPER_U_LIMITS[0]
        ) / (x_right - x_left)

    def y_value(pixel):
        return PAPER_Y_LIMITS[1] - (pixel - y_top) * (
            PAPER_Y_LIMITS[1] - PAPER_Y_LIMITS[0]
        ) / (y_bottom - y_top)

    red, green, blue = np.moveaxis(image, -1, 0)
    masks = {
        "uniform": (green > 150) & (red < 80) & (blue < 80),
        "spitzer": (red > 150) & (green < 80) & (blue < 80),
    }
    traces = {}
    for name, mask in masks.items():
        mask[: int(y_top), :] = False
        mask[int(y_bottom) + 1 :, :] = False
        mask[:, : int(x_left)] = False
        mask[:, int(x_right) + 1 :] = False
        pixel_y, pixel_x = np.where(mask)
        rows = {}
        for py, px in zip(pixel_y, pixel_x):
            rows.setdefault(int(py), []).append(float(px))
        points = np.asarray(
            [
                (y_value(py), u_value(float(np.median(px))))
                for py, px in sorted(rows.items())
            ],
            dtype=float,
        )
        traces[name] = points[np.argsort(points[:, 0])]
    return traces


def field_metrics(reference, candidate):
    reference = np.asarray(reference, dtype=float)
    candidate = np.asarray(candidate, dtype=float)
    difference = candidate - reference
    norm = max(float(np.linalg.norm(reference.ravel())), np.finfo(float).tiny)
    peak = max(float(np.max(np.abs(reference))), np.finfo(float).tiny)
    return {
        "relative_l2": float(np.linalg.norm(difference.ravel()) / norm),
        "rmse": float(np.sqrt(np.mean(difference * difference))),
        "l_inf": float(np.max(np.abs(difference))),
        "peak_normalized_l_inf": float(np.max(np.abs(difference)) / peak),
    }


def scalar_metric(reference, candidate):
    reference = float(reference)
    candidate = float(candidate)
    denominator = max(abs(reference), np.finfo(float).tiny)
    return {
        "athena": reference,
        "opencfd": candidate,
        "relative_difference": (candidate - reference) / denominator,
    }


def verify_matched_coordinates(athena, opencfd):
    for axis in ("x", "y", "z"):
        if not np.allclose(athena[axis], opencfd[axis], rtol=0.0, atol=2.0e-10):
            raise ValueError(f"Athena and Simflow {axis} coordinates do not match")
    if not np.isclose(athena["time"], opencfd["time"], rtol=0.0, atol=2.0e-15):
        raise ValueError(
            f"output times do not match: {athena['time']} vs {opencfd['time']}"
        )


def plot_velocity(path: Path, y, athena_u, opencfd_u, paper):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7.2, 6.2), constrained_layout=True)
    axis.plot(paper["uniform"][:, 1], paper["uniform"][:, 0], color="#17823b", linewidth=2.0, label="Paper uniform resistivity (digitized)")
    axis.plot(paper["spitzer"][:, 1], paper["spitzer"][:, 0], color="#bb2e2e", linewidth=1.2, alpha=0.75, label="Paper Spitzer (digitized context)")
    axis.plot(athena_u, y, color="#2457a6", linewidth=1.8, label="Athena++ uniform resistivity")
    axis.plot(opencfd_u, y, color="#d67a12", linestyle="--", linewidth=1.8, label="Simflow uniform resistivity")
    axis.set_xlabel(r"$U_x$ (m/s)")
    axis.set_ylabel("Y (m)")
    axis.set_title("Mishra Fig. 11 profile at X=0.001 m, B0=0.1 T")
    axis.grid(alpha=0.22)
    axis.legend(fontsize=8.5, loc="best")
    figure.savefig(path, dpi=220, facecolor="white")
    plt.close(figure)


def plot_matched_profiles(path: Path, y, profiles, metrics, time):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = (
        ("velocity_x", r"$U_x - U_0$ (m/s)", 5268.0),
        ("rho", r"$\rho - \rho_0$ (kg/m$^3$)", 2.0563912e-5),
        ("pressure", r"$p - p_0$ (Pa)", 248.33737823682816),
        ("magnetic_magnitude", r"$|B|$ (T)", 0.0),
    )
    figure, axes = plt.subplots(2, 2, figsize=(10.4, 7.8), constrained_layout=True)
    for axis, (name, xlabel, offset) in zip(axes.ravel(), labels):
        axis.plot(
            profiles[name]["athena"] - offset,
            y,
            linewidth=1.7,
            label="Athena++",
        )
        axis.plot(
            profiles[name]["opencfd"] - offset,
            y,
            "--",
            linewidth=1.6,
            label="Simflow",
        )
        axis.set_xlabel(xlabel)
        axis.set_ylabel("Y (m)")
        axis.ticklabel_format(axis="x", style="sci", scilimits=(-3, 3), useOffset=False)
        axis.grid(alpha=0.2)
        axis.set_title(f"relative L2 = {metrics[name]['relative_l2']:.3e}", fontsize=10)
    axes[0, 0].legend(fontsize=8.5)
    figure.suptitle(f"Matched uniform-resistive fields at t={time:.7e} s")
    figure.savefig(path, dpi=220, facecolor="white")
    plt.close(figure)


def plot_history(path: Path, athena_history, opencfd_history):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = (
        (2, 2, "Mass", "Slab integral (kg)"),
        (3, 3, "Axial momentum", "Slab integral (kg m/s)"),
        (9, 6, "Total energy", "Slab integral (J)"),
    )
    figure, axes = plt.subplots(3, 1, figsize=(8.4, 8.2), sharex=True, constrained_layout=True)
    for axis, (athena_col, open_col, title, ylabel) in zip(axes, labels):
        a = athena_history[:, athena_col]
        o = opencfd_history[:, open_col]
        axis.plot(athena_history[:, 0] * 1.0e9, a, label="Athena++")
        axis.plot(opencfd_history[:, 0] * 1.0e9, o, "--", label="Simflow")
        axis.set_ylabel(ylabel)
        axis.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3), useOffset=False)
        axis.set_title(title, fontsize=10)
        axis.grid(alpha=0.2)
    axes[0].legend(fontsize=8.5)
    axes[-1].set_xlabel("Time (ns)")
    figure.suptitle("Global slab integrals; Simflow checkpoints begin at step 5000")
    figure.savefig(path, dpi=220, facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--athena-final-vtk", type=Path, required=True)
    parser.add_argument("--athena-initial-vtk", type=Path, required=True)
    parser.add_argument("--athena-uncorrected-initial-vtk", type=Path)
    parser.add_argument("--athena-history", type=Path, required=True)
    parser.add_argument("--opencfd-checkpoint-dir", type=Path, required=True)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--paper-image", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    athena = read_athena(args.athena_final_vtk)
    athena_initial = read_athena(args.athena_initial_vtk)
    athena_uncorrected_initial = (
        read_athena(args.athena_uncorrected_initial_vtk)
        if args.athena_uncorrected_initial_vtk is not None
        else None
    )
    opencfd_history = read_opencfd_history(args.opencfd_checkpoint_dir, args.mesh)
    final_checkpoint = args.opencfd_checkpoint_dir / f"chk-{int(opencfd_history[-1, 1])}-b0.h5"
    opencfd = read_opencfd(final_checkpoint, args.mesh)
    athena_history = read_numeric_rows(args.athena_history)
    paper = digitize_paper(args.paper_image)
    verify_matched_coordinates(athena, opencfd)

    ix = int(np.argmin(np.abs(opencfd["x"] - TARGET_X)))
    iz = 0
    fields = {
        "rho": (athena["rho"], opencfd["rho"]),
        "pressure": (athena["pressure"], opencfd["pressure"]),
        "velocity_x": (athena["velocity"][..., 0], opencfd["velocity"][..., 0]),
        "magnetic_magnitude": (
            np.linalg.norm(athena["magnetic"], axis=-1),
            np.linalg.norm(opencfd["magnetic"], axis=-1),
        ),
    }
    profiles = {
        name: {"athena": reference[iz, :, ix], "opencfd": candidate[iz, :, ix]}
        for name, (reference, candidate) in fields.items()
    }
    full_metrics = {
        name: field_metrics(reference, candidate)
        for name, (reference, candidate) in fields.items()
    }
    profile_metrics = {
        name: field_metrics(values["athena"], values["opencfd"])
        for name, values in profiles.items()
    }

    paper_metrics = {}
    for source, values in (
        ("athena", profiles["velocity_x"]["athena"]),
        ("opencfd", profiles["velocity_x"]["opencfd"]),
    ):
        trace = paper["uniform"]
        mask = (opencfd["y"] >= trace[:, 0].min()) & (opencfd["y"] <= trace[:, 0].max())
        paper_u = np.interp(opencfd["y"][mask], trace[:, 0], trace[:, 1])
        paper_metrics[source] = field_metrics(paper_u, values[mask])

    initial_metrics = {
        "magnetic_magnitude": field_metrics(
            np.linalg.norm(athena_initial["magnetic"], axis=-1),
            np.linalg.norm(opencfd["background_magnetic"], axis=-1),
        )
    }
    uncorrected_initial_metrics = None
    if athena_uncorrected_initial is not None:
        uncorrected_initial_metrics = {
            "magnetic_magnitude": field_metrics(
                np.linalg.norm(athena_uncorrected_initial["magnetic"], axis=-1),
                np.linalg.norm(opencfd["background_magnetic"], axis=-1),
            )
        }
    global_metrics = {
        "mass": scalar_metric(athena_history[-1, 2], opencfd_history[-1, 2]),
        "momentum_x": scalar_metric(
            athena_history[-1, 3], opencfd_history[-1, 3]
        ),
        "total_energy": scalar_metric(
            athena_history[-1, 9], opencfd_history[-1, 6]
        ),
    }
    metadata = {
        "material_passport": {
            "origin_skill": "experiment-agent",
            "origin_mode": "validate",
            "origin_date": "2026-08-31",
            "verification_status": "ANALYZED",
            "version_label": "mishra_three_way_v1",
        },
        "grid_nx_ny_nz": list(opencfd["rho"].shape[::-1]),
        "b0_t": 0.1,
        "eta_m2_s": 7.957747154594767,
        "numerical_time_s": opencfd["time"],
        "paper_time_s": None,
        "sample_x_m": float(opencfd["x"][ix]),
        "sample_z_m": float(opencfd["z"][iz]),
        "full_field_metrics_athena_reference": full_metrics,
        "profile_metrics_athena_reference": profile_metrics,
        "paper_uniform_profile_metrics_paper_reference": paper_metrics,
        "initial_magnetic_field_metrics_athena_reference": initial_metrics,
        "uncorrected_initial_magnetic_field_metrics_athena_reference": (
            uncorrected_initial_metrics
        ),
        "final_global_integral_metrics_athena_reference": global_metrics,
        "claim_limits": [
            "Mishra Fig. 11 does not report its output time; paper comparisons are digitized shape comparisons, not same-time validation.",
            "The common numerical mesh is the documented Cartesian-slab approximation, not the paper's axisymmetric wedge.",
            "The paper does not report inlet density, pressure, gas species, coil geometry, or raw data; shared values are reproduction assumptions.",
            "Athena++ evolves and Ohmically diffuses the total field; Simflow freezes the analytic background and diffuses the induced field.",
        ],
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "three_way_metrics.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8"
    )
    with (args.out_dir / "three_way_velocity_profile.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(("y_m", "athena_ux_m_s", "opencfd_ux_m_s", "paper_uniform_ux_m_s", "paper_spitzer_ux_m_s"))
        for index, y_value in enumerate(opencfd["y"]):
            writer.writerow((
                y_value,
                profiles["velocity_x"]["athena"][index],
                profiles["velocity_x"]["opencfd"][index],
                np.interp(y_value, paper["uniform"][:, 0], paper["uniform"][:, 1]),
                np.interp(y_value, paper["spitzer"][:, 0], paper["spitzer"][:, 1]),
            ))
    with (args.out_dir / "global_history.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(("source", "time_s", "step", "mass", "momentum_x", "momentum_y", "momentum_z", "energy"))
        for row in athena_history:
            writer.writerow(("athena", row[0], "", row[2], row[3], row[4], row[5], row[9]))
        for row in opencfd_history:
            writer.writerow(("opencfd", *row[:7]))

    plot_velocity(
        args.out_dir / "three_way_velocity_profile.png", opencfd["y"],
        profiles["velocity_x"]["athena"], profiles["velocity_x"]["opencfd"], paper,
    )
    plot_matched_profiles(
        args.out_dir / "athena_opencfd_profiles.png", opencfd["y"], profiles,
        profile_metrics, opencfd["time"],
    )
    plot_history(args.out_dir / "global_history.png", athena_history, opencfd_history)
    print(json.dumps(metadata, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
