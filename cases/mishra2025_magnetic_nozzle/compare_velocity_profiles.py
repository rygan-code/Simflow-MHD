#!/usr/bin/env python3
"""Extract a like-labeled axial velocity comparison for the Mishra case.

The Athena++ and Simflow traces are ideal-MHD total-field runs.  The two
paper traces are digitized from Fig. 11 and are intentionally kept in a
separate panel because that figure compares uniform and Spitzer resistivity.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import h5py
import numpy as np


TARGET_X = 1.0e-3
PAPER_X_TICKS = (-2000.0, 0.0, 5000.0, 10000.0)
PAPER_Y_LIMITS = (-2.0e-4, 1.4e-3)


def _vtk_array(blob: bytes, marker: bytes, count: int, *, lookup: bool = False):
    start = blob.find(marker)
    if start < 0:
        raise ValueError(f"missing VTK marker {marker!r}")
    if lookup:
        offset = blob.find(b"\n", blob.find(b"LOOKUP_TABLE", start)) + 1
    else:
        offset = blob.find(b"\n", start) + 1
    if offset <= 0:
        raise ValueError(f"missing binary payload after {marker!r}")
    end = offset + 4 * count
    if end > len(blob):
        raise ValueError(f"short VTK payload after {marker!r}")
    return np.frombuffer(blob, dtype=">f4", count=count, offset=offset).copy()


def read_athena_vtk(path: Path):
    blob = path.read_bytes()
    dims_match = re.search(rb"DIMENSIONS\s+(\d+)\s+(\d+)\s+(\d+)", blob[:2000])
    time_match = re.search(rb"time=([^ ]+)", blob[:400])
    if dims_match is None or time_match is None:
        raise ValueError(f"invalid Athena VTK header: {path}")
    nx, ny, nz = (int(v) for v in dims_match.groups())
    nx -= 1
    ny -= 1
    nz -= 1
    x = _vtk_array(blob, f"X_COORDINATES {nx + 1} float".encode(), nx + 1)
    y = _vtk_array(blob, f"Y_COORDINATES {ny + 1} float".encode(), ny + 1)
    z = _vtk_array(blob, f"Z_COORDINATES {nz + 1} float".encode(), nz + 1)
    rho = _vtk_array(blob, b"SCALARS rho float", nx * ny * nz, lookup=True)
    vel = _vtk_array(blob, b"VECTORS vel float", 3 * nx * ny * nz)
    vel = vel.reshape((nz, ny, nx, 3))
    rho = rho.reshape((nz, ny, nx))
    x_cells = 0.5 * (x[:-1] + x[1:])
    y_cells = 0.5 * (y[:-1] + y[1:])
    z_cells = 0.5 * (z[:-1] + z[1:])
    ix = int(np.argmin(np.abs(x_cells - TARGET_X)))
    return {
        "time": float(time_match.group(1)),
        "x_actual": float(x_cells[ix]),
        "z_actual": float(z_cells[0]),
        "y": y_cells.astype(float),
        "u": vel[0, :, ix, 0].astype(float),
        "rho": rho[0, :, ix].astype(float),
        "path": str(path),
    }


def read_open_profile(path: Path, mesh_path: Path):
    xmf = path.parent / path.name.replace("-b0.h5", ".xmf")
    time_match = re.search(r'<Time Value="([^"]+)"', xmf.read_text(encoding="utf-8"))
    if time_match is None:
        raise ValueError(f"missing XDMF time for {path}")
    with h5py.File(path, "r") as h5, h5py.File(mesh_path, "r") as mesh:
        u = np.asarray(h5["u"])
        x_edge = np.asarray(mesh["x"])[0, 0, : u.shape[2] + 1]
        y_edge = np.asarray(mesh["y"])[0, : u.shape[1] + 1, 0]
        z_edge = np.asarray(mesh["z"])[: u.shape[0] + 1, 0, 0]
    x_cells = 0.5 * (x_edge[:-1] + x_edge[1:])
    y_cells = 0.5 * (y_edge[:-1] + y_edge[1:])
    z_cells = 0.5 * (z_edge[:-1] + z_edge[1:])
    ix = int(np.argmin(np.abs(x_cells - TARGET_X)))
    return {
        "time": float(time_match.group(1)),
        "x_actual": float(x_cells[ix]),
        "z_actual": float(z_cells[0]),
        "y": y_cells.astype(float),
        "u": u[0, :, ix].astype(float),
        "path": str(path),
    }


def interpolate_athena(records, time):
    records = sorted(records, key=lambda record: record["time"])
    times = np.asarray([record["time"] for record in records])
    if time <= times[0]:
        return records[0]["y"], records[0]["u"], records[0]["time"]
    if time >= times[-1]:
        return records[-1]["y"], records[-1]["u"], records[-1]["time"]
    hi = int(np.searchsorted(times, time))
    lo = hi - 1
    alpha = (time - times[lo]) / (times[hi] - times[lo])
    y = records[lo]["y"]
    u = (1.0 - alpha) * records[lo]["u"] + alpha * records[hi]["u"]
    return y, u, time


def digitize_paper(path: Path):
    from PIL import Image

    image = np.asarray(Image.open(path).convert("RGB"))
    black = np.max(image, axis=2) < 40
    x_counts = black.sum(axis=0)
    y_counts = black.sum(axis=1)
    x_frame = np.where(x_counts > 500)[0]
    y_frame = np.where(y_counts > 500)[0]
    if len(x_frame) == 0 or len(y_frame) == 0:
        raise ValueError(f"could not find plot frame in {path}")
    x_left, x_right = float(x_frame.min()), float(x_frame.max())
    y_top, y_bottom = float(y_frame.min()), float(y_frame.max())
    # The embedded plot has major ticks at x=0, 5000, 10000.  Calibrating
    # against those ticks avoids treating the frame's left edge as x=0.
    x0, x5000, x10000 = 290.0, 600.0, 911.0

    def x_value(pixel):
        return (pixel - x0) * 5000.0 / (x5000 - x0)

    def y_value(pixel):
        return PAPER_Y_LIMITS[1] - (pixel - y_top) * (
            PAPER_Y_LIMITS[1] - PAPER_Y_LIMITS[0]
        ) / (y_bottom - y_top)

    traces = {}
    for name, rgb in (("paper_uniform", (0, 210, 0)), ("paper_spitzer", (210, 0, 0))):
        mask = np.all(image == np.asarray(rgb, dtype=np.uint8), axis=2)
        mask[: int(y_top), :] = False
        mask[int(y_bottom) + 1 :, :] = False
        mask[:, : int(x_left)] = False
        mask[:, int(x_right) + 1 :] = False
        ys, xs = np.where(mask)
        by_y = {}
        for pixel_y, pixel_x in zip(ys, xs):
            by_y.setdefault(int(pixel_y), []).append(float(pixel_x))
        points = [
            {"y": y_value(pixel_y), "u": x_value(float(np.median(pixels)))}
            for pixel_y, pixels in sorted(by_y.items())
        ]
        points.sort(key=lambda point: point["y"])
        traces[name] = points
    return traces


def compact_points(y, u, max_points=180):
    if len(y) <= max_points:
        return [{"y": float(a), "u": float(b)} for a, b in zip(y, u)]
    idx = np.linspace(0, len(y) - 1, max_points).round().astype(int)
    return [{"y": float(y[i]), "u": float(u[i])} for i in idx]


def comparison_metrics(reference, candidate):
    reference = np.asarray(reference, dtype=float)
    candidate = np.asarray(candidate, dtype=float)
    difference = candidate - reference
    rmse = float(np.sqrt(np.mean(difference * difference)))
    peak = float(max(np.max(np.abs(reference)), 1.0))
    reference_l2 = float(np.linalg.norm(reference))
    return {
        "l_inf_m_s": float(np.max(np.abs(difference))),
        "rmse_m_s": rmse,
        "peak_normalized_rmse": rmse / peak,
        "relative_l2": float(np.linalg.norm(difference) / reference_l2),
    }


def padded_domain(values, fraction=0.04):
    low = float(np.min(values))
    high = float(np.max(values))
    span = high - low
    padding = fraction * span if span > 0.0 else max(abs(low), 1.0) * fraction
    return [low - padding, high + padding]


def write_png(path: Path, payload):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series = payload["series"]
    meta = payload["meta"]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.2), constrained_layout=True)

    for key, color, linestyle in (
        ("athena", "#1769aa", "-"),
        ("opencfd", "#b04a00", "--"),
    ):
        points = series[key]["values"]
        axes[0].plot(
            [point["u"] for point in points],
            [point["y"] for point in points],
            color=color, linestyle=linestyle, linewidth=1.8,
            label=series[key]["label"],
        )
    metrics = meta["metrics"]
    axes[0].text(
        0.02, 0.02,
        (
            f"L_inf = {metrics['l_inf_m_s']:.3g} m/s\n"
            f"RMSE = {metrics['rmse_m_s']:.3g} m/s\n"
            f"peak-normalized RMSE = {metrics['peak_normalized_rmse']:.3e}\n"
            f"relative L2 = {metrics['relative_l2']:.3e}"
        ),
        transform=axes[0].transAxes, va="bottom", ha="left", fontsize=8.5,
        bbox={"facecolor": "white", "edgecolor": "0.75", "alpha": 0.9},
    )
    axes[0].set_title("Ideal MHD numerical comparison")

    for key, color, linestyle in (
        ("paper_uniform", "#13795b", "-"),
        ("paper_spitzer", "#a62945", "--"),
    ):
        points = series[key]["values"]
        axes[1].plot(
            [point["u"] for point in points],
            [point["y"] for point in points],
            color=color, linestyle=linestyle, linewidth=1.8,
            label=series[key]["label"],
        )
    axes[1].set_title("Paper Fig. 11 reference (digitized)")

    for axis in axes:
        axis.set_xlabel(r"$U_X$ (m/s)")
        axis.set_ylabel(r"$Y$ (m)")
        axis.grid(True, color="0.88", linewidth=0.7)
        axis.ticklabel_format(axis="y", style="sci", scilimits=(-3, -3))
        axis.legend(loc="upper right", fontsize=8.2, frameon=False)
    axes[0].set_xlim(meta["panel_domains"]["ideal"]["u"])
    axes[1].set_xlim(meta["panel_domains"]["paper"]["u"])
    axes[0].set_ylim(meta["y_domain"])
    axes[1].set_ylim(meta["y_domain"])

    fig.suptitle(
        "Mishra magnetic nozzle axial velocity"
        f" at X={meta['open_x_actual_m']:.7f} m, Z={meta['open_z_actual_m']:.7g} m,"
        f" B0=0.1 T, t={meta['open_time_s']:.4e} s",
        fontsize=12,
    )
    fig.savefig(path, dpi=220, facecolor="white")
    plt.close(fig)


def write_html(path: Path, payload):
    data_json = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    html = r'''<!doctype html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Mishra magnetic nozzle velocity comparison</title>
<style>
:root {
  color-scheme: light dark;
  --background: light-dark(#ffffff, #111417);
  --foreground: light-dark(#202428, #eef2f3);
  --muted-foreground: light-dark(#5d666d, #aeb8bd);
  --border: light-dark(#b8c1c6, #58646a);
  --viz-series-1: light-dark(#1769aa, #68b5ff);
  --viz-series-2: light-dark(#b04a00, #ff9c61);
  --viz-series-3: light-dark(#13795b, #59d6ad);
  --viz-series-4: light-dark(#a62945, #ff8fa7);
  --popover: light-dark(#ffffff, #1b2227);
  --popover-foreground: var(--foreground);
  --font-size-base: 14px;
}
* { box-sizing: border-box; }
body { margin: 0; padding: 16px; background: var(--background); color: var(--foreground); font: 400 var(--font-size-base)/1.4 system-ui, sans-serif; }
main { width: min(100%, 1024px); margin: 0 auto; }
h1 { margin: 0 0 4px; font-size: 20px; font-weight: 500; }
.meta { margin: 0 0 16px; color: var(--muted-foreground); font-size: 12px; }
.plots { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 20px; }
.panel h2 { margin: 0 0 4px; font-size: 15px; font-weight: 500; }
.panel p { margin: 0 0 4px; color: var(--muted-foreground); font-size: 12px; }
.chart-wrap { width: 100%; min-height: 320px; }
svg.chart { display: block; width: 100%; height: auto; overflow: visible; }
svg.chart text { fill: var(--foreground); font-size: 12px; }
svg.chart .tick text { fill: var(--muted-foreground); }
svg.chart .axis path, svg.chart .axis line { stroke: var(--border); shape-rendering: crispEdges; }
svg.chart rect[data-chart-frame] { fill: none; stroke: var(--border); stroke-width: 1; }
svg.chart .series-line { fill: none; stroke-width: 1.7; }
svg.chart .hover-guide { stroke: var(--border); stroke-dasharray: 3 3; pointer-events: none; }
.legend { display: flex; flex-wrap: wrap; gap: 2px 12px; margin: 4px 0 0; }
.legend button { border: 0; padding: 3px 0; margin: 0; background: transparent; color: var(--foreground); font: inherit; font-size: 12px; cursor: pointer; }
.legend button:focus-visible { outline: 2px solid var(--border); outline-offset: 2px; }
.swatch { display: inline-block; width: 18px; margin-right: 5px; vertical-align: middle; border-top: 2px solid currentColor; }
.tooltip { position: fixed; display: none; pointer-events: none; padding: 6px 8px; background: var(--popover); color: var(--popover-foreground); border: 1px solid var(--border); font-size: 12px; white-space: normal; max-width: min(320px, calc(100vw - 16px)); z-index: 2; }
.tooltip-row { display: block; }
.metrics { margin: 6px 0 0; color: var(--muted-foreground); font-size: 12px; font-variant-numeric: tabular-nums; }
.note { margin: 16px 0 0; color: var(--muted-foreground); font-size: 12px; }
@media (max-width: 680px) { .plots { grid-template-columns: 1fr; gap: 16px; } .chart-wrap { min-height: 300px; } }
</style>
<main id="comparison-root">
  <h1>Mishra magnetic nozzle: axial velocity profile</h1>
  <p class="meta" data-context></p>
  <section class="plots">
    <article class="panel" data-panel="ideal">
      <h2>Ideal MHD numerical comparison</h2>
      <p>Athena++ total-field reference and Simflow total-field compatibility path</p>
      <div class="chart-wrap"><svg class="chart" role="img" aria-label="Ideal MHD axial velocity comparison"></svg></div>
      <div class="legend"></div>
      <p class="metrics" data-metrics></p>
    </article>
    <article class="panel" data-panel="paper">
      <h2>Paper Fig. 11 reference</h2>
      <p>Uniform and Spitzer resistivity traces digitized from the published figure</p>
      <div class="chart-wrap"><svg class="chart" role="img" aria-label="Digitized paper resistivity traces"></svg></div>
      <div class="legend"></div>
    </article>
  </section>
  <p class="note">The paper panel is a physical reference, not an error baseline: those curves include resistivity, while both numerical traces are ideal MHD. Paper values are approximate digitization from Fig. 11.</p>
</main>
<div class="tooltip" role="tooltip" aria-live="polite"></div>
<script src="https://cdn.jsdelivr.net/npm/d3@7.9.0/dist/d3.min.js"></script>
<script>
const DATA = __DATA__;
const COLORS = ["var(--viz-series-1)", "var(--viz-series-2)", "var(--viz-series-3)", "var(--viz-series-4)"];
const panelSeries = {
  ideal: [DATA.series.athena, DATA.series.opencfd],
  paper: [DATA.series.paper_uniform, DATA.series.paper_spitzer]
};
const active = new Map(Object.values(panelSeries).flat().map(s => [s.id, true]));
const tooltip = document.querySelector(".tooltip");
const METRICS = DATA.meta.metrics;
document.querySelector("[data-context]").textContent =
  `UX (m/s) versus Y (m), B0 = 0.1 T, X = ${DATA.meta.open_x_actual_m.toPrecision(7)} m, ` +
  `Z = ${DATA.meta.open_z_actual_m.toPrecision(5)} m, t = ${DATA.meta.open_time_s.toExponential(4)} s.`;
document.querySelector("[data-metrics]").textContent =
  `L_inf ${METRICS.l_inf_m_s.toPrecision(3)} m/s; RMSE ${METRICS.rmse_m_s.toPrecision(3)} m/s; ` +
  `peak-normalized RMSE ${METRICS.peak_normalized_rmse.toExponential(2)}; relative L2 ${METRICS.relative_l2.toExponential(2)}`;

function interpolateAt(values, yValue) {
  const index = d3.bisector(d => d.y).left(values, yValue);
  if (index <= 0) return values[0];
  if (index >= values.length) return values[values.length - 1];
  const lo = values[index - 1], hi = values[index];
  const alpha = (yValue - lo.y) / (hi.y - lo.y);
  return {y: yValue, u: lo.u + alpha * (hi.u - lo.u)};
}

function drawPanel(panel) {
  const key = panel.dataset.panel;
  const series = panelSeries[key];
  const wrap = panel.querySelector(".chart-wrap");
  const svg = d3.select(panel.querySelector("svg.chart"));
  const width = Math.max(300, wrap.clientWidth);
  const height = width < 420 ? 300 : 340;
  const margin = {top: 20, right: 12, bottom: 50, left: 62};
  const innerW = width - margin.left - margin.right;
  const innerH = height - margin.top - margin.bottom;
  const x = d3.scaleLinear().domain(DATA.meta.panel_domains[key].u).nice().range([margin.left, width - margin.right]);
  const y = d3.scaleLinear().domain(DATA.meta.y_domain).nice().range([height - margin.bottom, margin.top]);
  svg.attr("viewBox", `0 0 ${width} ${height}`).attr("height", height).selectAll("*").remove();
  const g = svg.append("g");
  g.append("rect").attr("data-chart-frame", true).attr("x", margin.left).attr("y", margin.top).attr("width", innerW).attr("height", innerH);
  g.append("g").attr("class", "axis").attr("transform", `translate(0,${height - margin.bottom})`).call(d3.axisBottom(x).ticks(width < 420 ? 4 : 6));
  g.append("g").attr("class", "axis").attr("transform", `translate(${margin.left},0)`).call(d3.axisLeft(y).ticks(width < 420 ? 5 : 7).tickFormat(d3.format(".2e")));
  g.append("text").attr("class", "axis-title").attr("data-axis", "x").attr("x", margin.left + innerW / 2).attr("y", height - 10).attr("text-anchor", "middle").text("UX (m/s)");
  g.append("text").attr("class", "axis-title").attr("data-axis", "y").attr("transform", `translate(15,${margin.top + innerH / 2}) rotate(-90)`).attr("text-anchor", "middle").text("Y (m)");
  const line = d3.line().x(d => x(d.u)).y(d => y(d.y));
  series.forEach((s, index) => {
    g.append("path").datum(s.values).attr("class", "series-line").attr("data-series", s.id).attr("stroke", COLORS[index + (key === "paper" ? 2 : 0)]).attr("stroke-dasharray", index === 1 ? "6 3" : null).attr("d", line).style("display", active.get(s.id) ? null : "none");
  });
  const guide = g.append("line").attr("class", "hover-guide").attr("x1", margin.left).attr("x2", width - margin.right).style("display", "none");
  const markers = series.map((s, index) => g.append("circle").attr("data-chart-hover-marker", s.id).attr("r", 3.5).attr("fill", COLORS[index + (key === "paper" ? 2 : 0)]).style("display", "none"));
  const overlay = g.append("rect").attr("data-chart-hit", true).attr("data-chart-hover-overlay", "cross-series").attr("x", margin.left).attr("y", margin.top).attr("width", innerW).attr("height", innerH).attr("fill", "transparent");
  overlay.on("pointermove", function(event) {
    const [, py] = d3.pointer(event, this);
    const yValue = Math.max(DATA.meta.y_domain[0], Math.min(DATA.meta.y_domain[1], y.invert(py)));
    guide.attr("y1", y(yValue)).attr("y2", y(yValue)).style("display", null);
    const rows = [];
    series.forEach((s, index) => {
      if (!active.get(s.id)) { markers[index].style("display", "none"); return; }
      const point = interpolateAt(s.values, yValue);
      markers[index].attr("cx", x(point.u)).attr("cy", y(yValue)).style("display", null);
      rows.push(`<span class="tooltip-row" style="color:${COLORS[indexFor(s, key)]}">${s.label}: ${d3.format(".0f")(point.u)} m/s</span>`);
    });
    tooltip.innerHTML = `<span class="tooltip-row">Y = ${d3.format(".4e")(yValue)} m</span>${rows.join("")}`;
    tooltip.style.display = "block";
    const left = Math.max(8, Math.min(window.innerWidth - tooltip.offsetWidth - 8, event.clientX + 12));
    const top = Math.max(8, Math.min(window.innerHeight - tooltip.offsetHeight - 8, event.clientY - tooltip.offsetHeight - 8));
    tooltip.style.left = `${left}px`; tooltip.style.top = `${top}px`;
  }).on("pointerleave", function() { guide.style("display", "none"); markers.forEach(marker => marker.style("display", "none")); tooltip.style.display = "none"; });
  const legend = panel.querySelector(".legend");
  legend.innerHTML = "";
  series.forEach((s, index) => {
    const button = document.createElement("button");
    button.type = "button"; button.setAttribute("aria-pressed", active.get(s.id));
    button.style.opacity = active.get(s.id) ? "1" : "0.45";
    button.innerHTML = `<span class="swatch" style="color:${COLORS[index + (key === "paper" ? 2 : 0)]}"></span>${s.label}`;
    button.addEventListener("click", () => { active.set(s.id, !active.get(s.id)); drawAll(); });
    legend.appendChild(button);
  });
}
function indexFor(s, key) { return panelSeries[key].indexOf(s) + (key === "paper" ? 2 : 0); }
function drawAll() {
  // A resize can leave the pointer over the old SVG, so discard stale
  // cross-series details before rebuilding responsive chart geometry.
  tooltip.style.display = "none";
  document.querySelectorAll(".hover-guide, [data-chart-hover-marker]").forEach(node => node.style.display = "none");
  document.querySelectorAll(".panel").forEach(drawPanel);
}
new ResizeObserver(drawAll).observe(document.getElementById("comparison-root"));
drawAll();
</script>
'''.replace("__DATA__", data_json)
    path.write_text(html, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[2]
    parser.add_argument("--athena-dir", type=Path, default=root / "tmp" / "athena_ref_b01")
    parser.add_argument("--opencfd-dir", type=Path, default=root / "runs" / "athena_centered_200_gpu")
    parser.add_argument("--paper-image", type=Path, default=root / "tmp" / "pdfs" / "m11-004.png")
    parser.add_argument("--out-dir", type=Path, default=root / "runs" / "athena_centered_200_gpu" / "comparison")
    args = parser.parse_args()

    athena_files = sorted(args.athena_dir.glob("*.vtk"))
    if not athena_files:
        raise SystemExit(f"no Athena VTK files found in {args.athena_dir}")
    athena = [read_athena_vtk(path) for path in athena_files]
    open_files = sorted(
        args.opencfd_dir.glob("PLT/plt-*-b0.h5"),
        key=lambda path: int(re.search(r"plt-(\d+)-b0", path.name).group(1)),
    )
    if not open_files:
        raise SystemExit(f"no Simflow HDF5 outputs found in {args.opencfd_dir / 'PLT'}")
    mesh_path = args.opencfd_dir.parent.parent / "cases" / "mishra2025_magnetic_nozzle" / "mesh" / "mesh_b0.h5"
    if not mesh_path.exists():
        mesh_path = root / "cases" / "mishra2025_magnetic_nozzle" / "mesh" / "mesh_b0.h5"
    opencfd = [read_open_profile(path, mesh_path) for path in open_files]
    final_open = opencfd[-1]
    athena_y, athena_u, _ = interpolate_athena(athena, final_open["time"])
    if not np.allclose(athena_y, final_open["y"], rtol=0, atol=2e-8):
        raise SystemExit("Athena and Simflow Y grids do not align")
    if not np.isclose(athena[0]["x_actual"], final_open["x_actual"], rtol=0, atol=2e-8):
        raise SystemExit("Athena and Simflow X samples do not align")
    if not np.isclose(athena[0]["z_actual"], final_open["z_actual"], rtol=0, atol=2e-8):
        raise SystemExit("Athena and Simflow Z samples do not align")
    paper = digitize_paper(args.paper_image)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    series = {
        "athena": {"id": "athena", "label": f"Athena++ ideal (t={final_open['time']:.3e} s)", "values": compact_points(final_open["y"], athena_u)},
        "opencfd": {"id": "opencfd", "label": f"Simflow ideal (t={final_open['time']:.3e} s)", "values": compact_points(final_open["y"], final_open["u"])},
        "paper_uniform": {"id": "paper_uniform", "label": "Paper uniform resistivity", "values": paper["paper_uniform"]},
        "paper_spitzer": {"id": "paper_spitzer", "label": "Paper Spitzer resistivity", "values": paper["paper_spitzer"]},
    }
    ideal_points = [point for key in ("athena", "opencfd") for point in series[key]["values"]]
    paper_points = [point for key in ("paper_uniform", "paper_spitzer") for point in series[key]["values"]]
    all_points = ideal_points + paper_points
    y_values = [point["y"] for point in all_points]
    metrics = comparison_metrics(athena_u, final_open["u"])
    payload = {
        "meta": {
            "target_x_m": TARGET_X,
            "open_time_s": final_open["time"],
            "open_x_actual_m": final_open["x_actual"],
            "open_z_actual_m": final_open["z_actual"],
            "athena_x_actual_m": athena[0]["x_actual"],
            "athena_z_actual_m": athena[0]["z_actual"],
            "grid": {"nx": 100, "ny": 100, "nz": 2},
            "output_count": len(open_files),
            "metrics": metrics,
            "panel_domains": {
                "ideal": {"u": padded_domain([point["u"] for point in ideal_points])},
                "paper": {"u": padded_domain([point["u"] for point in paper_points])},
            },
            "y_domain": padded_domain(y_values, fraction=0.01),
            "numerical_model": "ideal MHD total-field short-time comparison",
            "paper_model": "resistive MHD; approximate digitization of Fig. 11",
            "athena_source": str(args.athena_dir),
            "opencfd_source": str(args.opencfd_dir),
            "paper_source": str(args.paper_image),
        },
        "series": series,
    }
    with (args.out_dir / "profile_data.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("source", "model", "time_s", "x_m", "y_m", "u_x_m_s"))
        for key, item in series.items():
            for point in item["values"]:
                writer.writerow((key, item["label"], final_open["time"] if key in ("athena", "opencfd") else "", TARGET_X, point["y"], point["u"]))
    (args.out_dir / "metadata.json").write_text(json.dumps(payload["meta"], indent=2), encoding="utf-8")
    write_html(args.out_dir / "mishra-velocity-profile.html", payload)
    write_png(args.out_dir / "mishra-velocity-profile.png", payload)
    print(json.dumps({"open_time_s": final_open["time"], "open_x_actual_m": final_open["x_actual"], "open_z_actual_m": final_open["z_actual"], "outputs": len(open_files), "metrics": metrics, "out_dir": str(args.out_dir)}, indent=2))


if __name__ == "__main__":
    main()
