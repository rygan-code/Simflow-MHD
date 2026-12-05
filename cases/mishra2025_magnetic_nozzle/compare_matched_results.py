#!/usr/bin/env python3
"""Compare matched Athena++ and Simflow Mishra magnetic-nozzle states."""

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
        raise ValueError(f"invalid binary payload after {marker!r}")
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
        "time": float(time.group(1)),
        "x": 0.5 * (x[:-1] + x[1:]),
        "y": 0.5 * (y[:-1] + y[1:]),
        "z": 0.5 * (z[:-1] + z[1:]),
        "rho": rho.reshape(shape).astype(float),
        "pressure": pressure.reshape(shape).astype(float),
        "velocity": velocity.reshape((*shape, 3)).astype(float),
        "magnetic": magnetic_code.reshape((*shape, 3)).astype(float) * np.sqrt(MU0),
    }


def read_opencfd(path: Path, mesh_path: Path):
    with h5py.File(path, "r") as checkpoint, h5py.File(mesh_path, "r") as mesh:
        q = np.asarray(checkpoint["Q"], dtype=float)
        if int(checkpoint["ct_background_split"][()]) != 1:
            raise ValueError("expected a background-split Simflow checkpoint")
        x_node = np.asarray(mesh["x"], dtype=float)[0, 0, : q.shape[3] + 1]
        y_node = np.asarray(mesh["y"], dtype=float)[0, : q.shape[2] + 1, 0]
        z_node = np.asarray(mesh["z"], dtype=float)[: q.shape[1] + 1, 0, 0]
        dx = np.diff(x_node)
        dy = np.diff(y_node)
        dz = np.diff(z_node)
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
            "time": float(checkpoint["time"][()]),
            "step": int(checkpoint["step"][()]),
            "x": 0.5 * (x_node[:-1] + x_node[1:]),
            "y": 0.5 * (y_node[:-1] + y_node[1:]),
            "z": 0.5 * (z_node[:-1] + z_node[1:]),
            "rho": q[0],
            "pressure": q[4],
            "velocity": np.moveaxis(q[1:4], 0, -1),
            "magnetic": np.moveaxis(q[6:9], 0, -1),
            "background_magnetic": np.stack((b0x, b0y, b0z), axis=-1),
        }


def field_metrics(reference, candidate):
    reference = np.asarray(reference, dtype=float)
    candidate = np.asarray(candidate, dtype=float)
    difference = candidate - reference
    reference_norm = np.linalg.norm(reference.ravel())
    reference_peak = max(float(np.max(np.abs(reference))), np.finfo(float).tiny)
    return {
        "l_inf": float(np.max(np.abs(difference))),
        "rmse": float(np.sqrt(np.mean(difference * difference))),
        "relative_l2": float(np.linalg.norm(difference.ravel()) / reference_norm),
        "peak_normalized_l_inf": float(np.max(np.abs(difference)) / reference_peak),
    }


def read_numeric_rows(path: Path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            rows.append([float(value) for value in stripped.split()])
    if not rows:
        raise ValueError(f"no numeric rows in {path}")
    return np.asarray(rows, dtype=float)


def global_metrics(athena_history: Path, opencfd_witness: Path):
    athena = read_numeric_rows(athena_history)[-1]
    opencfd = read_numeric_rows(opencfd_witness)[-1]
    names = ("mass", "momentum_x", "momentum_y", "momentum_z", "energy")
    athena_values = (athena[2], athena[3], athena[4], athena[5], athena[9])
    opencfd_values = (opencfd[3], opencfd[4], opencfd[5], opencfd[6], opencfd[7])
    result = {}
    for name, reference, candidate in zip(names, athena_values, opencfd_values):
        result[name] = {
            "athena": reference,
            "opencfd": candidate,
            "absolute_difference": candidate - reference,
            "relative_difference": (
                (candidate - reference) / reference if reference != 0.0 else None
            ),
        }
    result["time"] = {"athena": athena[0], "opencfd": opencfd[12]}
    result["opencfd_max_relative_divb"] = opencfd[11]
    return result


def history_comparison(athena_history: Path, opencfd_witness: Path):
    athena = read_numeric_rows(athena_history)
    opencfd = read_numeric_rows(opencfd_witness)
    athena_time = athena[:, 0]
    opencfd_time = opencfd[:, 12]
    columns = {
        "mass": (2, 3),
        "momentum_x": (3, 4),
        "energy": (9, 7),
    }
    result = {
        "athena_time": athena_time,
        "opencfd_time": opencfd_time,
        "series": {},
    }
    for name, (athena_column, opencfd_column) in columns.items():
        reference = athena[:, athena_column]
        candidate = opencfd[:, opencfd_column]
        interpolated = np.interp(opencfd_time, athena_time, reference)
        relative = (candidate - interpolated) / interpolated
        result["series"][name] = {
            "athena": reference,
            "opencfd": candidate,
            "athena_at_opencfd_time": interpolated,
            "relative_difference": relative,
            "max_absolute_relative_difference": float(np.max(np.abs(relative))),
        }
    return result


def field_extremum(reference, candidate, x, y, z):
    difference = candidate - reference
    index = np.unravel_index(np.argmax(np.abs(difference)), difference.shape)
    iz, iy, ix = (int(value) for value in index)
    return {
        "index_zyx": [iz, iy, ix],
        "x_m": float(x[ix]),
        "y_m": float(y[iy]),
        "z_m": float(z[iz]),
        "athena": float(reference[index]),
        "opencfd": float(candidate[index]),
        "difference": float(difference[index]),
    }


def verify_coordinates(athena, opencfd):
    for axis in ("x", "y", "z"):
        if not np.allclose(athena[axis], opencfd[axis], rtol=0.0, atol=2.0e-10):
            raise ValueError(f"{axis} cell-center coordinates do not match")
    if not np.isclose(athena["time"], opencfd["time"], rtol=0.0, atol=1.0e-13):
        raise ValueError("Athena and Simflow output times do not match")


def plot_profiles(path: Path, y, profiles, metrics, x_actual, time):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = (
        ("velocity_x", r"$U_x$ (m/s)"),
        ("rho", r"$\rho$ (kg/m$^3$)"),
        ("pressure", r"$p$ (Pa)"),
        ("magnetic_magnitude", r"$|B|$ (T)"),
    )
    figure, axes = plt.subplots(2, 2, figsize=(10.8, 8.0), constrained_layout=True)
    for axis, (name, x_label) in zip(axes.ravel(), labels):
        axis.plot(profiles[name]["athena"], y, linewidth=1.8, label="Athena++")
        axis.plot(
            profiles[name]["opencfd"], y, "--", linewidth=1.6,
            label="Simflow split/WENO",
        )
        item = metrics["profile"][name]
        axis.text(
            0.02, 0.02,
            f"rel. L2 = {item['relative_l2']:.3e}\n"
            f"L_inf = {item['l_inf']:.3e}",
            transform=axis.transAxes, va="bottom", fontsize=8,
        )
        axis.set_xlabel(x_label)
        axis.set_ylabel("Y (m)")
        axis.ticklabel_format(axis="y", style="sci", scilimits=(-3, -3))
        axis.grid(True, linewidth=0.6, alpha=0.35)
        axis.legend(frameon=False, fontsize=8)
    figure.suptitle(
        "Matched Mishra result at "
        f"X={x_actual:.7f} m, Z=3.125e-6 m, B0=0.0125 T, t={time:.7e} s"
    )
    figure.savefig(path, dpi=220, facecolor="white")
    plt.close(figure)


def plot_history(path: Path, history):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = {
        "mass": "Mass / initial mass",
        "momentum_x": "X momentum / initial X momentum",
        "energy": "Total energy / initial total energy",
    }
    figure, axes = plt.subplots(2, 2, figsize=(10.8, 7.5), constrained_layout=True)
    athena_time_ns = history["athena_time"] * 1.0e9
    opencfd_time_ns = history["opencfd_time"] * 1.0e9
    for axis, name in zip(axes.ravel()[:3], labels):
        series = history["series"][name]
        scale = series["athena"][0]
        axis.plot(athena_time_ns, series["athena"] / scale, label="Athena++")
        axis.plot(
            opencfd_time_ns, series["opencfd"] / scale, "--",
            label="Simflow split/WENO",
        )
        axis.set_xlabel("Time (ns)")
        axis.set_ylabel(labels[name])
        axis.grid(True, linewidth=0.6, alpha=0.35)
        axis.legend(frameon=False, fontsize=8)
    relative_axis = axes.ravel()[3]
    for name in labels:
        relative_axis.plot(
            opencfd_time_ns,
            100.0 * history["series"][name]["relative_difference"],
            label=name.replace("_", " "),
        )
    relative_axis.axhline(0.0, linewidth=0.7, color="0.45")
    relative_axis.set_xlabel("Time (ns)")
    relative_axis.set_ylabel("Simflow - Athena++ (%)")
    relative_axis.grid(True, linewidth=0.6, alpha=0.35)
    relative_axis.legend(frameon=False, fontsize=8)
    figure.suptitle("Matched Mishra global evolution, B0=0.0125 T")
    figure.savefig(path, dpi=220, facecolor="white")
    plt.close(figure)


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument("--athena-vtk", type=Path, required=True)
    parser.add_argument("--athena-initial-vtk", type=Path, required=True)
    parser.add_argument("--athena-history", type=Path, required=True)
    parser.add_argument("--opencfd-checkpoint", type=Path, required=True)
    parser.add_argument("--opencfd-witness", type=Path, required=True)
    parser.add_argument(
        "--mesh", type=Path,
        default=root / "cases" / "mishra2025_magnetic_nozzle" / "mesh" / "mesh_b0.h5",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    athena = read_athena(args.athena_vtk)
    athena_initial = read_athena(args.athena_initial_vtk)
    opencfd = read_opencfd(args.opencfd_checkpoint, args.mesh)
    verify_coordinates(athena, opencfd)
    ix = int(np.argmin(np.abs(opencfd["x"] - TARGET_X)))
    iz = 0
    fields = {
        "rho": (athena["rho"], opencfd["rho"]),
        "pressure": (athena["pressure"], opencfd["pressure"]),
        "velocity_x": (athena["velocity"][..., 0], opencfd["velocity"][..., 0]),
        "velocity_y": (athena["velocity"][..., 1], opencfd["velocity"][..., 1]),
        "velocity_z": (athena["velocity"][..., 2], opencfd["velocity"][..., 2]),
        "magnetic_x": (athena["magnetic"][..., 0], opencfd["magnetic"][..., 0]),
        "magnetic_y": (athena["magnetic"][..., 1], opencfd["magnetic"][..., 1]),
        "magnetic_z": (athena["magnetic"][..., 2], opencfd["magnetic"][..., 2]),
        "magnetic_magnitude": (
            np.linalg.norm(athena["magnetic"], axis=-1),
            np.linalg.norm(opencfd["magnetic"], axis=-1),
        ),
    }
    profiles = {
        name: {
            "athena": reference[iz, :, ix],
            "opencfd": candidate[iz, :, ix],
        }
        for name, (reference, candidate) in fields.items()
    }
    metrics = {
        "full_field": {
            name: field_metrics(reference, candidate)
            for name, (reference, candidate) in fields.items()
        },
        "profile": {
            name: field_metrics(values["athena"], values["opencfd"])
            for name, values in profiles.items()
        },
        "downstream_regions": {
            f"x_ge_{threshold_m:.6g}_m": {
                name: field_metrics(
                    reference[..., opencfd["x"] >= threshold_m],
                    candidate[..., opencfd["x"] >= threshold_m],
                )
                for name, (reference, candidate) in fields.items()
                if name in ("rho", "pressure", "velocity_x", "magnetic_magnitude")
            }
            for threshold_m in (2.5e-4, 5.0e-4, 7.5e-4)
        },
        "global": global_metrics(args.athena_history, args.opencfd_witness),
    }
    extrema = {
        name: field_extremum(
            reference, candidate, opencfd["x"], opencfd["y"], opencfd["z"]
        )
        for name, (reference, candidate) in fields.items()
    }
    history = history_comparison(args.athena_history, args.opencfd_witness)
    metadata = {
        "athena_time_s": athena["time"],
        "opencfd_time_s": opencfd["time"],
        "opencfd_step": opencfd["step"],
        "sample_x_m": float(opencfd["x"][ix]),
        "sample_z_m": float(opencfd["z"][iz]),
        "grid": list(opencfd["rho"].shape[::-1]),
        "b0_t": 0.0125,
        "metrics": metrics,
        "initial_magnetic_field_metrics": {
            "magnetic_x": field_metrics(
                athena_initial["magnetic"][..., 0],
                opencfd["background_magnetic"][..., 0],
            ),
            "magnetic_y": field_metrics(
                athena_initial["magnetic"][..., 1],
                opencfd["background_magnetic"][..., 1],
            ),
            "magnetic_z": field_metrics(
                athena_initial["magnetic"][..., 2],
                opencfd["background_magnetic"][..., 2],
            ),
            "magnetic_magnitude": field_metrics(
                np.linalg.norm(athena_initial["magnetic"], axis=-1),
                np.linalg.norm(opencfd["background_magnetic"], axis=-1),
            ),
        },
        "full_field_error_extrema": extrema,
        "history_max_absolute_relative_difference": {
            name: values["max_absolute_relative_difference"]
            for name, values in history["series"].items()
        },
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "matched_metrics.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8"
    )
    with (args.out_dir / "matched_profiles.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow((
            "y_m", "athena_rho", "opencfd_rho", "athena_p_pa", "opencfd_p_pa",
            "athena_ux_m_s", "opencfd_ux_m_s", "athena_b_t", "opencfd_b_t",
        ))
        for index, y_value in enumerate(opencfd["y"]):
            writer.writerow((
                y_value,
                profiles["rho"]["athena"][index], profiles["rho"]["opencfd"][index],
                profiles["pressure"]["athena"][index], profiles["pressure"]["opencfd"][index],
                profiles["velocity_x"]["athena"][index], profiles["velocity_x"]["opencfd"][index],
                profiles["magnetic_magnitude"]["athena"][index],
                profiles["magnetic_magnitude"]["opencfd"][index],
            ))
    plot_profiles(
        args.out_dir / "matched_profiles.png", opencfd["y"], profiles, metrics,
        float(opencfd["x"][ix]), opencfd["time"],
    )
    with (args.out_dir / "matched_history.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow((
            "time_s", "athena_mass", "opencfd_mass", "mass_relative_difference",
            "athena_momentum_x", "opencfd_momentum_x", "momentum_x_relative_difference",
            "athena_energy", "opencfd_energy", "energy_relative_difference",
        ))
        for index, time_value in enumerate(history["opencfd_time"]):
            row = [time_value]
            for name in ("mass", "momentum_x", "energy"):
                series = history["series"][name]
                row.extend((
                    series["athena_at_opencfd_time"][index],
                    series["opencfd"][index],
                    series["relative_difference"][index],
                ))
            writer.writerow(row)
    plot_history(args.out_dir / "matched_history.png", history)
    print(json.dumps(metadata, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
