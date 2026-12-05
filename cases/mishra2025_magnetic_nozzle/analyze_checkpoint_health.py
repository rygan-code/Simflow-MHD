#!/usr/bin/env python3
"""Audit Mishra CT checkpoints without modifying solver state.

The checkpoint stores arrays in HDF5/C order as ``(variable, k, j, i)`` and
the legacy CT face fields as oriented magnetic fluxes, not Cartesian magnetic
field samples.  This script reports primitive extrema, finite/positivity
checks, and both flux-form and volume-normalized discrete divergence.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np


def _scalar(group: h5py.Group, name: str) -> Any:
    value = np.asarray(group[name])[()]
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return value.item() if hasattr(value, "item") else value


def _cell_centers(mesh_path: Path | None) -> tuple[np.ndarray, ...] | None:
    if mesh_path is None:
        return None
    with h5py.File(mesh_path, "r") as mesh:
        nodes = tuple(np.asarray(mesh[name], dtype=np.float64) for name in "xyz")
    return tuple(
        sum(
            node[dk : node.shape[0] - 1 + dk,
                 dj : node.shape[1] - 1 + dj,
                 di : node.shape[2] - 1 + di]
            for dk in (0, 1)
            for dj in (0, 1)
            for di in (0, 1)
        )
        / 8.0
        for node in nodes
    )


def _location(
    values: np.ndarray,
    flat_index: int,
    centers: tuple[np.ndarray, ...] | None,
    ijk_offset: tuple[int, int, int] = (0, 0, 0),
) -> dict[str, Any]:
    k, j, i = (int(index) for index in np.unravel_index(flat_index, values.shape))
    result: dict[str, Any] = {
        "ijk": [
            i + 1 + ijk_offset[0],
            j + 1 + ijk_offset[1],
            k + 1 + ijk_offset[2],
        ]
    }
    if centers is not None:
        result["xyz_m"] = [float(center[k, j, i]) for center in centers]
    return result


def _extreme(
    values: np.ndarray,
    mode: str,
    centers: tuple[np.ndarray, ...] | None,
    ijk_offset: tuple[int, int, int] = (0, 0, 0),
) -> dict[str, Any]:
    flat_index = int(np.argmin(values) if mode == "min" else np.argmax(values))
    result = {"value": float(values.flat[flat_index])}
    result.update(_location(values, flat_index, centers, ijk_offset))
    return result


def _masked_extreme(
    values: np.ndarray,
    mask: np.ndarray,
    mode: str,
    centers: tuple[np.ndarray, ...] | None,
) -> dict[str, Any]:
    """Return an extreme over a physical-region mask in full-cell indices."""
    flat_indices = np.flatnonzero(mask)
    if flat_indices.size == 0:
        raise ValueError("boundary-region mask contains no cells")
    selected = values.ravel()[flat_indices]
    selected_index = int(
        np.argmin(selected) if mode == "min" else np.argmax(selected)
    )
    flat_index = int(flat_indices[selected_index])
    result = {"value": float(values.ravel()[flat_index])}
    result.update(_location(values, flat_index, centers))
    return result


def _mishra_boundary_region_audit(
    rho: np.ndarray,
    pressure: np.ndarray,
    velocity_magnitude: np.ndarray,
    magnetic_magnitude: np.ndarray,
    centers: tuple[np.ndarray, ...],
    inlet_radius: float,
) -> dict[str, Any]:
    """Separate the x-low aperture from its nominal dielectric-wall segment."""
    radius = np.hypot(centers[1], centers[2])
    x_low = np.zeros(rho.shape, dtype=bool)
    x_low[..., 0] = True
    masks = {
        "inlet_aperture_x_low": x_low & (radius <= inlet_radius),
        "dielectric_segment_x_low": x_low & (radius > inlet_radius),
        "domain_excluding_x_low_layer": ~x_low,
    }
    return {
        "inlet_radius_m": float(inlet_radius),
        "regions": {
            name: {
                "cell_count": int(np.count_nonzero(mask)),
                "density_min": _masked_extreme(rho, mask, "min", centers),
                "density_max": _masked_extreme(rho, mask, "max", centers),
                "pressure_min": _masked_extreme(
                    pressure, mask, "min", centers,
                ),
                "pressure_max": _masked_extreme(
                    pressure, mask, "max", centers,
                ),
                "velocity_max": _masked_extreme(
                    velocity_magnitude, mask, "max", centers,
                ),
                "magnetic_max": _masked_extreme(
                    magnetic_magnitude, mask, "max", centers,
                ),
            }
            for name, mask in masks.items()
        },
    }


def _point6_average_with_interior_support(values: np.ndarray) -> np.ndarray:
    """Sixth-order point-to-average map away from x/y physical boundaries.

    Mishra's two-cell azimuthal direction is periodic, so its five-point
    support is reconstructed with a periodic roll.  The physical x/y ghost
    values are not stored in a checkpoint; excluding two cells on those sides
    keeps this diagnostic exact instead of inventing boundary data.
    """
    if values.ndim != 3 or values.shape[1] < 5 or values.shape[2] < 5:
        raise ValueError(f"POINT6 diagnostic requires a 3-D 5-point support: {values.shape}")
    weights = np.asarray(
        [-17.0 / 5760.0, 77.0 / 1440.0, 863.0 / 960.0,
         77.0 / 1440.0, -17.0 / 5760.0],
        dtype=np.float64,
    )
    result = np.zeros(
        (values.shape[0], values.shape[1] - 4, values.shape[2] - 4),
        dtype=np.float64,
    )
    for k_offset, k_weight in zip(range(-2, 3), weights):
        periodic_k = np.roll(values, -k_offset, axis=0)
        for j_offset, j_weight in zip(range(-2, 3), weights):
            for i_offset, i_weight in zip(range(-2, 3), weights):
                result += (
                    k_weight
                    * j_weight
                    * i_weight
                    * periodic_k[
                        :,
                        2 + j_offset : values.shape[1] - 2 + j_offset,
                        2 + i_offset : values.shape[2] - 2 + i_offset,
                    ]
                )
    return result


def _compact_cell_field_from_faces(
    face_fluxes: tuple[np.ndarray, np.ndarray, np.ndarray],
    metrics_path: Path,
    ng: int,
    shape_ijk: tuple[int, int, int],
) -> np.ndarray:
    """Reproduce ``ct_recover_cell_b`` on the committed six face fluxes."""
    nx, ny, nz = shape_ijk
    sk = slice(ng, ng + nz)
    sj = slice(ng, ng + ny)
    si = slice(ng, ng + nx)
    sip = slice(ng, ng + nx + 1)
    sjp = slice(ng, ng + ny + 1)
    skp = slice(ng, ng + nz + 1)

    with h5py.File(metrics_path, "r") as metrics:
        area_i = np.stack(
            [
                np.asarray(metrics["Areai"])[sk, sj, sip]
                * np.asarray(metrics[name])[sk, sj, sip]
                for name in ("nxi", "nyi", "nzi")
            ],
            axis=-1,
        )
        area_j = np.stack(
            [
                np.asarray(metrics["Areaj"])[sk, sjp, si]
                * np.asarray(metrics[name])[sk, sjp, si]
                for name in ("nxj", "nyj", "nzj")
            ],
            axis=-1,
        )
        area_k = np.stack(
            [
                np.asarray(metrics["Areak"])[skp, sj, si]
                * np.asarray(metrics[name])[skp, sj, si]
                for name in ("nxk", "nyk", "nzk")
            ],
            axis=-1,
        )

    flux_i = face_fluxes[0][sk, sj, sip]
    flux_j = face_fluxes[1][sk, sjp, si]
    flux_k = face_fluxes[2][skp, sj, si]
    areas = (
        area_i[:, :, :-1], area_i[:, :, 1:],
        area_j[:, :-1], area_j[:, 1:],
        area_k[:-1], area_k[1:],
    )
    fluxes = (
        flux_i[:, :, :-1], flux_i[:, :, 1:],
        flux_j[:, :-1], flux_j[:, 1:],
        flux_k[:-1], flux_k[1:],
    )
    normal_matrix = sum(
        area[..., :, None] * area[..., None, :] for area in areas
    )
    right_hand_side = sum(
        area * flux[..., None] for area, flux in zip(areas, fluxes)
    )
    return np.linalg.solve(normal_matrix, right_hand_side[..., None])[..., 0]


def _fofc_split_anchor_audit(
    anchor_path: Path,
    metrics_path: Path,
    centers: tuple[np.ndarray, ...] | None,
    gamma: float,
) -> dict[str, Any]:
    """Audit the exact committed low-beta energy anchor used by CT FOFC.

    Unlike a linear average of primitive pressure, this uses the saved
    finite-volume carriers, POINT6 background cache, and compact six-face
    magnetic recovery consumed by ``ct_fofc_lowbeta_internal_anchor``.
    """
    with h5py.File(anchor_path, "r") as anchor:
        ng = int(_scalar(anchor, "ng"))
        nx, ny, nz = (int(value) for value in np.asarray(anchor["local_dims"]))
        sk = slice(ng, ng + nz)
        sj = slice(ng, ng + ny)
        si = slice(ng, ng + nx)
        conserved = np.asarray(anchor["U_committed"], dtype=np.float64)[
            :, sk, sj, si
        ]
        primitive_full = np.asarray(
            anchor["Q_committed"], dtype=np.float64,
        )
        point_pressure = primitive_full[4, sk, sj, si]
        perturbation_energy = np.asarray(
            anchor["E_pert_committed"], dtype=np.float64,
        )[sk, sj, si]
        background = np.moveaxis(
            np.asarray(anchor["B0_cell_committed"], dtype=np.float64)[
                :, sk, sj, si
            ],
            0,
            -1,
        )
        total_faces = tuple(
            np.asarray(anchor[evolved], dtype=np.float64)
            + np.asarray(anchor[frozen], dtype=np.float64)
            for evolved, frozen in (
                ("Bx_face_committed", "B0x_face_committed"),
                ("By_face_committed", "B0y_face_committed"),
                ("Bz_face_committed", "B0z_face_committed"),
            )
        )

    magnetic = _compact_cell_field_from_faces(
        total_faces, metrics_path, ng, (nx, ny, nz),
    )
    density = conserved[0]
    kinetic = 0.5 * np.sum(conserved[1:4] ** 2, axis=0) / density
    induced = magnetic - background
    split_magnetic = (
        np.sum(background * induced, axis=-1)
        + 0.5 * np.sum(induced * induced, axis=-1)
    ) / (4.0 * np.pi * 1.0e-7)
    internal = perturbation_energy - kinetic - split_magnetic
    conditioned_pressure = (gamma - 1.0) * internal

    # Reproduce ct_point6_primitive_internal_to_average on the committed
    # halo-complete primitive cache.  The production selector uses the raw
    # conditioned value only when it is admissible, then tries this inverse
    # POINT6 value, the already validated point pressure, and finally the
    # compact conservative value.  Reporting only the first raw probe would
    # incorrectly label an intentionally discarded representation mismatch as
    # the committed FOFC anchor.
    weights = np.asarray(
        [-17.0 / 5760.0, 77.0 / 1440.0, 863.0 / 960.0,
         77.0 / 1440.0, -17.0 / 5760.0],
        dtype=np.float64,
    )
    point6_internal = np.zeros((nz, ny, nx), dtype=np.float64)
    for k_offset, k_weight in zip(range(-2, 3), weights):
        for j_offset, j_weight in zip(range(-2, 3), weights):
            for i_offset, i_weight in zip(range(-2, 3), weights):
                point6_internal += (
                    k_weight * j_weight * i_weight
                    * primitive_full[
                        4,
                        ng + k_offset : ng + nz + k_offset,
                        ng + j_offset : ng + ny + j_offset,
                        ng + i_offset : ng + nx + i_offset,
                    ]
                    / (gamma - 1.0)
                )
    point6_pressure = (gamma - 1.0) * point6_internal
    compact_internal = (
        conserved[4] - kinetic
        - 0.5 * np.sum(magnetic * magnetic, axis=-1)
        / (4.0 * np.pi * 1.0e-7)
    )
    compact_pressure = (gamma - 1.0) * compact_internal

    conditioned_valid = np.isfinite(internal) & (internal > 0.0)
    point6_valid = np.isfinite(point6_internal) & (point6_internal > 0.0)
    point_valid = np.isfinite(point_pressure) & (point_pressure > 0.0)
    compact_valid = np.isfinite(compact_internal) & (compact_internal > 0.0)
    selected_internal = np.where(
        conditioned_valid,
        internal,
        np.where(
            point6_valid,
            point6_internal,
            np.where(point_valid, point_pressure / (gamma - 1.0), compact_internal),
        ),
    )
    selected_pressure = (gamma - 1.0) * selected_internal
    source = np.full((nz, ny, nx), 3, dtype=np.int8)
    source[point_valid] = 2
    source[point6_valid] = 1
    source[conditioned_valid] = 0
    selected_finite = np.isfinite(selected_pressure)
    result = {
        "anchor": str(anchor_path),
        "raw_conditioned_definition": (
            "(gamma-1)*(E_pert-K-[B0 dot b + |b|^2/2]/mu0), "
            "with compact six-face total B and POINT6 B0_cell"
        ),
        "raw_conditioned_pressure_equivalent": {
            "min": _extreme(conditioned_pressure, "min", centers),
            "max": _extreme(conditioned_pressure, "max", centers),
            "nonpositive_count": int(np.count_nonzero(conditioned_pressure <= 0.0)),
        },
        "raw_point6_pressure_average": {
            "min": _extreme(point6_pressure, "min", centers),
            "nonpositive_count": int(np.count_nonzero(point6_pressure <= 0.0)),
        },
        "raw_compact_conservative_pressure_equivalent": {
            "min": _extreme(compact_pressure, "min", centers),
            "nonpositive_count": int(np.count_nonzero(compact_pressure <= 0.0)),
        },
        "selected_pressure_equivalent": {
            "min": _extreme(selected_pressure, "min", centers),
            "max": _extreme(selected_pressure, "max", centers),
            "nonfinite_count": int(
                np.size(selected_finite) - np.count_nonzero(selected_finite)
            ),
            "nonpositive_count": int(np.count_nonzero(selected_pressure <= 0.0)),
            "all_positive": bool(np.all(selected_pressure > 0.0)),
            "source_counts": {
                "conditioned_split": int(np.count_nonzero(source == 0)),
                "point6_inverse": int(np.count_nonzero(source == 1)),
                "committed_point": int(np.count_nonzero(source == 2)),
                "compact_conservative": int(np.count_nonzero(source == 3)),
            },
            "selection_order": [
                "conditioned_split", "point6_inverse", "committed_point",
                "compact_conservative",
            ],
        },
    }
    if nz == 2:
        result["background_two_plane_variation"] = {
            component: {
                "max_abs": float(np.max(np.abs(background[1, ..., index]
                                                   - background[0, ..., index]))),
                "relative_l2": float(
                    np.linalg.norm(
                        background[1, ..., index] - background[0, ..., index]
                    )
                    / max(np.linalg.norm(background[..., index]),
                          np.finfo(np.float64).tiny)
                ),
            }
            for index, component in enumerate(("Bx", "By", "Bz"))
        }
    return result


def analyze_checkpoint(
    checkpoint_path: Path,
    metrics_path: Path,
    centers: tuple[np.ndarray, ...] | None,
    ghost_layers: int,
    anchor_path: Path | None = None,
    inlet_radius: float | None = None,
) -> dict[str, Any]:
    with h5py.File(checkpoint_path, "r") as checkpoint:
        q = np.asarray(checkpoint["Q"], dtype=np.float64)
        u_cons = np.asarray(checkpoint["U"], dtype=np.float64)
        e_pert = np.asarray(checkpoint["E_pert"], dtype=np.float64)
        if q.ndim != 4 or q.shape[0] < 10:
            raise ValueError(f"unexpected Q layout {q.shape} in {checkpoint_path}")
        if u_cons.ndim != 4 or u_cons.shape[0] < 5:
            raise ValueError(f"unexpected U layout {u_cons.shape} in {checkpoint_path}")

        rho, pressure, temperature = q[0], q[4], q[5]
        velocity_magnitude = np.sqrt(np.sum(q[1:4] ** 2, axis=0))
        magnetic_magnitude = np.sqrt(np.sum(q[6:9] ** 2, axis=0))
        pressure_average_interior = _point6_average_with_interior_support(pressure)

        bx = np.asarray(checkpoint["Bx_face"], dtype=np.float64)
        by = np.asarray(checkpoint["By_face"], dtype=np.float64)
        bz = np.asarray(checkpoint["Bz_face"], dtype=np.float64)
        b0x = np.asarray(checkpoint["B0x_face"], dtype=np.float64)
        b0y = np.asarray(checkpoint["B0y_face"], dtype=np.float64)
        b0z = np.asarray(checkpoint["B0z_face"], dtype=np.float64)

        total_faces = (bx + b0x, by + b0y, bz + b0z)
        net_flux = (
            np.diff(total_faces[0], axis=2)
            + np.diff(total_faces[1], axis=1)
            + np.diff(total_faces[2], axis=0)
        )
        face_norm = np.sqrt(sum(np.linalg.norm(face.ravel()) ** 2 for face in total_faces))

        metadata = {
            name: _scalar(checkpoint, name)
            for name in ("step", "time", "current_dt")
        }
        metadata.update(
            {
                "ct_dual_internal_energy": bool(
                    _scalar(checkpoint, "ct_dual_internal_energy")
                ),
                "ct_lowbeta_conditioning": bool(
                    _scalar(checkpoint, "ct_lowbeta_conditioning")
                ),
                "structured_metric_algorithm_version": int(
                    _scalar(checkpoint, "structured_metric_algorithm_version")
                ),
            }
        )
        gamma = float(_scalar(checkpoint, "ct_gamma"))

    nz, ny, nx = rho.shape
    with h5py.File(metrics_path, "r") as metrics:
        inverse_volume_full = np.asarray(metrics["Vol"], dtype=np.float64)
    interior = (
        slice(ghost_layers, ghost_layers + nz),
        slice(ghost_layers, ghost_layers + ny),
        slice(ghost_layers, ghost_layers + nx),
    )
    inverse_volume = inverse_volume_full[interior]
    if inverse_volume.shape != net_flux.shape:
        raise ValueError(
            f"metric/checkpoint shape mismatch: {inverse_volume.shape} != {net_flux.shape}"
        )
    divergence = inverse_volume * net_flux
    interior_centers = (
        None
        if centers is None
        else tuple(center[:, 2:-2, 2:-2] for center in centers)
    )

    arrays = {
        "Q": q,
        "U": u_cons,
        "E_pert": e_pert,
        "Bx_face": bx,
        "By_face": by,
        "Bz_face": bz,
        "B0x_face": b0x,
        "B0y_face": b0y,
        "B0z_face": b0z,
    }
    nonfinite = {
        name: int(np.size(values) - np.count_nonzero(np.isfinite(values)))
        for name, values in arrays.items()
    }

    result = {
        "checkpoint": str(checkpoint_path),
        **metadata,
        "shape_ijk": [nx, ny, nz],
        "nonfinite": nonfinite,
        "all_finite": all(count == 0 for count in nonfinite.values()),
        "density": {
            "min": _extreme(rho, "min", centers),
            "max": _extreme(rho, "max", centers),
        },
        "pressure": {
            "min": _extreme(pressure, "min", centers),
            "max": _extreme(pressure, "max", centers),
        },
        "point6_pressure_average_interior": {
            "min": _extreme(
                pressure_average_interior, "min", interior_centers, (2, 2, 0),
            ),
            "max": _extreme(
                pressure_average_interior, "max", interior_centers, (2, 2, 0),
            ),
            "all_positive": bool(np.all(pressure_average_interior > 0.0)),
            "excluded_xy_boundary_layers": 2,
            "periodic_z_support": True,
            "interpretation": (
                "linear POINT6 quadrature of committed primitive point "
                "pressure; diagnostic only, not the conserved energy carrier"
            ),
        },
        "temperature": {
            "min": _extreme(temperature, "min", centers),
            "max": _extreme(temperature, "max", centers),
        },
        "velocity_magnitude": {
            "max": _extreme(velocity_magnitude, "max", centers),
        },
        "magnetic_magnitude": {
            "max": _extreme(magnetic_magnitude, "max", centers),
        },
        "positive_density": bool(np.all(rho > 0.0)),
        "positive_pressure": bool(np.all(pressure > 0.0)),
        "positive_temperature": bool(np.all(temperature > 0.0)),
        "total_face_flux_divergence": {
            "l2": float(np.linalg.norm(net_flux.ravel())),
            "linf": float(np.max(np.abs(net_flux))),
            "relative_l2": float(np.linalg.norm(net_flux.ravel()) / face_norm),
            "physical_rms": float(np.sqrt(np.mean(divergence ** 2))),
            "physical_linf": float(np.max(np.abs(divergence))),
        },
    }
    if nz == 2:
        plane_fields = {
            "density": rho,
            "velocity_x": q[1],
            "velocity_y": q[2],
            "velocity_z": q[3],
            "pressure": pressure,
            "magnetic_x": q[6],
            "magnetic_y": q[7],
            "magnetic_z": q[8],
        }
        result["two_periodic_plane_variation"] = {
            name: {
                "max_abs": float(np.max(np.abs(values[1] - values[0]))),
                "relative_l2": float(
                    np.linalg.norm(values[1] - values[0])
                    / max(np.linalg.norm(values), np.finfo(np.float64).tiny)
                ),
            }
            for name, values in plane_fields.items()
        }
    if centers is not None and inlet_radius is not None:
        result["mishra_boundary_regions"] = _mishra_boundary_region_audit(
            rho, pressure, velocity_magnitude, magnetic_magnitude,
            centers, inlet_radius,
        )
    if anchor_path is not None:
        result["fofc_split_anchor"] = _fofc_split_anchor_audit(
            anchor_path, metrics_path, centers, gamma,
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--metrics", required=True, type=Path)
    parser.add_argument("--mesh", type=Path)
    parser.add_argument(
        "--anchor", type=Path,
        help="rank-local CT anchor file; inferred for a single checkpoint",
    )
    parser.add_argument("--ghost-layers", type=int, default=4)
    parser.add_argument(
        "--inlet-radius", type=float,
        help="Mishra inlet radius in metres for x-low boundary-region audit",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    centers = _cell_centers(args.mesh)
    if args.anchor is not None and len(args.checkpoints) != 1:
        parser.error("--anchor requires exactly one checkpoint")
    results = []
    for path in args.checkpoints:
        inferred_anchor = path.with_name(path.stem + "-r0-ctanchor.h5")
        anchor_path = args.anchor or (
            inferred_anchor if inferred_anchor.is_file() else None
        )
        results.append(analyze_checkpoint(
            path, args.metrics, centers, args.ghost_layers, anchor_path,
            args.inlet_radius,
        ))
    payload: Any = results[0] if len(results) == 1 else results
    rendered = json.dumps(payload, indent=2, ensure_ascii=False)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
