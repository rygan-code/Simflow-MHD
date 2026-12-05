import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { afterEach, expect, it, vi } from "vitest";
import { applyBundleEdits, mergeBundleForView, parseCaseBundle, stringifyCase } from "../lib/caseConfig";
import type { CaseBundle, CaseSection } from "../types";
import { CaseEditor } from "./CaseEditor";
import { Field, SelectField } from "./FormControls";

afterEach(cleanup);

function makeBundle(files: Record<string, string>): CaseBundle {
  return { files };
}

function renderEditorFromBundle(bundle: CaseBundle, section: CaseSection, activeSourceFile = "case.toml") {
  const parsed = parseCaseBundle(bundle);
  const document = mergeBundleForView(parsed.docs);
  const onFileEdits = vi.fn();
  const onActiveSourceFileChange = vi.fn();
  const onFileSourceChange = vi.fn();
  render(
    <CaseEditor
      bundle={bundle}
      document={document}
      activeSourceFile={activeSourceFile}
      fileErrors={parsed.errors}
      sourceError={null}
      section={section}
      onSectionChange={vi.fn()}
      onActiveSourceFileChange={onActiveSourceFileChange}
      onFileEdits={onFileEdits}
      onFileSourceChange={onFileSourceChange}
    />,
  );
  return { onFileEdits, onActiveSourceFileChange, onFileSourceChange };
}

const structuredMhdBundle = makeBundle({
  "case.toml": stringifyCase({
    backend: { mesh_type: "structured", device: "cpu" },
    mesh: { kind: "hdf5", path: "mesh" },
    modules: { enabled: ["hydro", "electromagnetics"] },
  }),
  "hydro.toml": stringifyCase({
    physics: { equations: "compressible" },
    numerics: { order: 7, riemann: "hlld" },
  }),
  "electromagnetics.toml": stringifyCase({
    physics: { equations: "MHD", ct: true },
  }),
});

it("offers the formal backend controls without legacy entry fields", () => {
  renderEditorFromBundle(structuredMhdBundle, "setup");
  expect(screen.getByLabelText("网格后端")).toHaveValue("structured");
  expect(screen.queryByLabelText("执行模式")).not.toBeInTheDocument();
  expect(screen.queryByLabelText("入口脚本")).not.toBeInTheDocument();
});

it("edits structured HDF5 settings, periodicity, and offers all 10 canonical structured boundaries", async () => {
  const { onFileEdits } = renderEditorFromBundle(structuredMhdBundle, "mesh");
  expect(screen.getByLabelText("网格路径")).toHaveValue("mesh");
  expect(screen.queryByText("单元数")).not.toBeInTheDocument();
  expect(screen.getByLabelText("幽灵层宽度")).toHaveValue(4);
  await userEvent.click(screen.getByLabelText("X 周期方向"));
  expect(onFileEdits).toHaveBeenCalledWith([
    { file: "case.toml", path: ["structured", "periodic"], value: [true, false, false] },
  ]);

  cleanup();
  const cartBundle = makeBundle({
    "case.toml": stringifyCase({
      backend: { mesh_type: "structured", device: "cpu" },
      mesh: { kind: "cartesian", cells: [4, 2, 2], lower: [0, 0, 0], upper: [1, 1, 1] },
      modules: { enabled: ["hydro"] },
    }),
    "hydro.toml": stringifyCase({ physics: { equations: "compressible" } }),
  });
  renderEditorFromBundle(cartBundle, "mesh");
  const values = Array.from(
    (screen.getByLabelText("XLO") as HTMLSelectElement).options,
    (o) => o.value,
  );
  expect(values).toContain("isothermal_wall");
  expect(values).toContain("mhd_insulating_wall");
  expect(values).not.toContain("no_slip_wall");
  expect(values).toHaveLength(10);
});

it("shows structured seventh-order and MHD flux choices", () => {
  renderEditorFromBundle(structuredMhdBundle, "numerics");
  expect(screen.getByLabelText("阶数")).toHaveValue("7");
  expect(screen.getByLabelText("Riemann")).toHaveValue("hlld");
  expect(within(screen.getByLabelText("Riemann")).getAllByRole("option").map((o) => o.getAttribute("value")))
    .toEqual(["rusanov", "hlld", "hlle", "kep"]);
});

it("renders the five diagnostics_monitors sub-feature sections directly to diagnostics_monitors.toml when electromagnetics is enabled", async () => {
  const diagBundle = makeBundle({
    "case.toml": stringifyCase({
      backend: { mesh_type: "structured", device: "cpu" },
      modules: { enabled: ["hydro", "electromagnetics", "diagnostics_monitors"] },
    }),
    "electromagnetics.toml": stringifyCase({ physics: { equations: "MHD", ct: true } }),
    "diagnostics_monitors.toml": "[runtime_checks]\ndebug_nan = true\n\n[time_average]\naverage = true\n",
  });
  const { onFileEdits } = renderEditorFromBundle(diagBundle, "diagnostics");
  expect(screen.getByText("1. 时间平均 ([time_average])")).toBeInTheDocument();
  expect(screen.getByText("2. 流场与能谱监控 ([flow_monitors])")).toBeInTheDocument();
  expect(screen.getByText("3. 运行时稳定性检查 ([runtime_checks])")).toBeInTheDocument();
  expect(screen.getByText("4. CT 能量与正定审计 ([ct_audits])")).toBeInTheDocument();
  expect(screen.getByText("5. CT 通量捕获与观测扩展 ([ct_capture] & extensions)")).toBeInTheDocument();
  expect(screen.getByLabelText("CT 能量收支审计")).toBeInTheDocument();
  expect(screen.getByLabelText("CT 电磁通量捕获")).toBeInTheDocument();
  expect(screen.getByLabelText("NaN / Inf 检查")).toBeChecked();
  expect(screen.queryByLabelText("性能计时分析")).not.toBeInTheDocument();
  expect(screen.queryByLabelText("奇偶失稳诊断")).not.toBeInTheDocument();

  await userEvent.click(screen.getByLabelText("步间演化见证"));
  expect(onFileEdits).toHaveBeenCalledWith([
    expect.objectContaining({
      file: "diagnostics_monitors.toml",
      path: ["runtime_checks", "evolution_witness"],
      value: true,
    }),
  ]);
});

it("hides CT audit and CT capture controls in diagnostics when electromagnetics is disabled", () => {
  const hydroDiag = makeBundle({
    "case.toml": stringifyCase({
      backend: { mesh_type: "structured", device: "cpu" },
      modules: { enabled: ["hydro", "diagnostics_monitors"] },
    }),
    "hydro.toml": stringifyCase({ physics: { equations: "compressible" } }),
    "diagnostics_monitors.toml": "[runtime_checks]\ndebug_nan = true\n",
  });
  renderEditorFromBundle(hydroDiag, "diagnostics");
  expect(screen.getByText("1. 时间平均 ([time_average])")).toBeInTheDocument();
  expect(screen.getByText("2. 流场与能谱监控 ([flow_monitors])")).toBeInTheDocument();
  expect(screen.getByText("3. 运行时稳定性检查 ([runtime_checks])")).toBeInTheDocument();
  expect(screen.getByText("4. 观测扩展 (extensions)")).toBeInTheDocument();
  expect(screen.getByLabelText("扩展脚本 (逗号分隔)")).toBeInTheDocument();
  expect(screen.queryByText("4. CT 能量与正定审计 ([ct_audits])")).not.toBeInTheDocument();
  expect(screen.queryByLabelText("CT 能量收支审计")).not.toBeInTheDocument();
  expect(screen.queryByLabelText("CT 电磁通量捕获")).not.toBeInTheDocument();
});

it("gates diagnostics_monitors controls cleanly for unstructured and RMHD cases and preserves commas in extensions", async () => {
  const unstructDiag = makeBundle({
    "case.toml": stringifyCase({
      backend: { mesh_type: "unstructured", device: "cpu" },
      modules: { enabled: ["hydro", "diagnostics_monitors"] },
    }),
  });
  renderEditorFromBundle(unstructDiag, "diagnostics");
  expect(screen.queryByLabelText("NaN / Inf 检查")).not.toBeInTheDocument();
  expect(screen.queryByLabelText("扩展脚本 (逗号分隔)")).not.toBeInTheDocument();

  cleanup();
  const rmhdDiag = makeBundle({
    "case.toml": stringifyCase({
      backend: { mesh_type: "structured", device: "cpu" },
      modules: { enabled: ["relativistic_mhd", "diagnostics_monitors"] },
    }),
    "relativistic_mhd.toml": stringifyCase({ physics: { equations: "RMHD", ct: true } }),
  });
  renderEditorFromBundle(rmhdDiag, "diagnostics");
  expect(screen.queryByLabelText("NaN / Inf 检查")).not.toBeInTheDocument();
  expect(screen.getByLabelText("扩展脚本 (逗号分隔)")).toBeInTheDocument();

  cleanup();
  const structuredDiag = makeBundle({
    "case.toml": stringifyCase({
      backend: { mesh_type: "structured", device: "cpu" },
      modules: { enabled: ["hydro", "diagnostics_monitors"] },
      structured: { extensions: ["ext1.jl"] },
    }),
    "diagnostics_monitors.toml": "[runtime_checks]\n",
  });
  const { onFileEdits } = renderEditorFromBundle(structuredDiag, "diagnostics");
  const extInput = screen.getByLabelText("扩展脚本 (逗号分隔)") as HTMLInputElement;
  await userEvent.click(extInput);
  await userEvent.type(extInput, ", ext2.jl");
  expect(extInput.value).toBe("ext1.jl, ext2.jl");
  expect(onFileEdits).toHaveBeenLastCalledWith([
    { file: "case.toml", path: ["structured", "extensions"], value: ["ext1.jl", "ext2.jl"] },
  ]);
});

it("shows Sutherland fields on viscous unstructured cases and routes source file tabs", async () => {
  const user = userEvent.setup();
  const viscousUnstruct = makeBundle({
    "case.toml": stringifyCase({
      backend: { mesh_type: "unstructured", device: "cpu" },
      modules: { enabled: ["hydro", "viscous_turbulence"] },
    }),
    "hydro.toml": stringifyCase({ physics: { equations: "compressible" } }),
    "viscous_turbulence.toml": stringifyCase({ physics: { viscous: true, prandtl: 0.72 } }),
  });
  const { onFileEdits } = renderEditorFromBundle(viscousUnstruct, "physics");
  const csInput = screen.getByLabelText("Sutherland 常数 (C_s)") as HTMLInputElement;
  const tsInput = screen.getByLabelText("Sutherland 参考温度 (T_s)") as HTMLInputElement;
  expect(csInput.value).toBe("");
  expect(tsInput.value).toBe("");
  expect(csInput.placeholder).toContain("Pa·s/K^1/2");
  expect(tsInput.placeholder).toContain("(K)");
  expect(screen.getByText(/不会静默回填/)).toBeInTheDocument();

  await user.click(screen.getByRole("button", { name: "填入标准空气 (SI)" }));
  expect(onFileEdits).toHaveBeenCalledWith([
    { file: "viscous_turbulence.toml", path: ["physics", "sutherland_constant"], value: 1.458e-6, ensureContent: expect.any(String) },
    { file: "viscous_turbulence.toml", path: ["physics", "sutherland_temperature"], value: 110.4, ensureContent: expect.any(String) },
  ]);

  cleanup();
  const filledUnstruct = makeBundle({
    "case.toml": stringifyCase({
      backend: { mesh_type: "unstructured", device: "cpu" },
      modules: { enabled: ["hydro", "viscous_turbulence"] },
    }),
    "hydro.toml": stringifyCase({ physics: { equations: "compressible" } }),
    "viscous_turbulence.toml": stringifyCase({
      physics: { viscous: true, prandtl: 0.72, sutherland_constant: 1.458e-6, sutherland_temperature: 110.4 },
    }),
  });
  const { onFileEdits: clearEdits } = renderEditorFromBundle(filledUnstruct, "physics");
  await user.clear(screen.getByLabelText("Sutherland 常数 (C_s)"));
  expect(clearEdits).toHaveBeenCalledWith([
    { file: "viscous_turbulence.toml", path: ["physics", "sutherland_constant"], value: undefined, ensureContent: expect.any(String) },
  ]);

  cleanup();
  const { onActiveSourceFileChange, onFileSourceChange } = renderEditorFromBundle(
    structuredMhdBundle,
    "source",
    "case.toml",
  );
  await userEvent.click(screen.getByRole("tab", { name: /hydro\.toml/ }));
  expect(onActiveSourceFileChange).toHaveBeenCalledWith("hydro.toml");
  fireEvent.change(screen.getByLabelText("TOML 源码"), { target: { value: "name = 'x'" } });
  expect(onFileSourceChange).toHaveBeenCalledWith("case.toml", "name = 'x'");
});

it("hides RMHD equations on unstructured backend and shows RMHD HLL order=1/2 on structured", () => {
  const unstruct = makeBundle({
    "case.toml": stringifyCase({ backend: { mesh_type: "unstructured" }, modules: { enabled: ["hydro"] } }),
    "hydro.toml": stringifyCase({ physics: { equations: "compressible" } }),
  });
  renderEditorFromBundle(unstruct, "physics");
  expect(within(screen.getByLabelText("方程")).getAllByRole("option").map((o) => o.getAttribute("value")))
    .toEqual(["compressible", "MHD"]);

  cleanup();
  const rmhd = makeBundle({
    "case.toml": stringifyCase({ backend: { mesh_type: "structured" }, modules: { enabled: ["relativistic_mhd"] } }),
    "relativistic_mhd.toml": stringifyCase({ physics: { equations: "RMHD" }, numerics: { order: 2, riemann: "hll" } }),
  });
  renderEditorFromBundle(rmhd, "numerics");
  expect(within(screen.getByLabelText("阶数")).getAllByRole("option").map((o) => o.getAttribute("value")))
    .toEqual(["1", "2"]);
  expect(within(screen.getByLabelText("Riemann")).getAllByRole("option").map((o) => o.getAttribute("value")))
    .toEqual(["hll"]);
});

it("supports clearing, negative/scientific numbers, integer rounding, and out-of-list SelectField options", async () => {
  const onChange = vi.fn();
  render(<Field label="CFL" type="number" step="any" value={0.3} onChange={onChange} />);
  const input = screen.getByLabelText("CFL") as HTMLInputElement;
  fireEvent.focus(input);
  fireEvent.change(input, { target: { value: "" } });
  expect(input.value).toBe("");
  fireEvent.change(input, { target: { value: "-1e-5" } });
  expect(onChange).toHaveBeenLastCalledWith(-1e-5);
  fireEvent.blur(input);

  cleanup();
  const onInt = vi.fn();
  render(<Field label="步数" type="number" step="1" value={10} onChange={onInt} />);
  const intInput = screen.getByLabelText("步数");
  fireEvent.change(intInput, { target: { value: "12.7" } });
  expect(onInt).toHaveBeenLastCalledWith(13);

  cleanup();
  render(
    <SelectField
      label="边界"
      value="mystery_bc"
      options={[["periodic", "Periodic"]]}
      onChange={vi.fn()}
    />,
  );
  expect(screen.getByLabelText("边界")).toHaveValue("mystery_bc");
});

it("gates PhysicsSection fields, preserves parked files on toggle-off, and reconciles EM/MHD Riemann on enable", async () => {
  const user = userEvent.setup();
  const structuredComp = makeBundle({
    "case.toml": stringifyCase({
      backend: { mesh_type: "structured", device: "cpu" },
      modules: { enabled: ["hydro"] },
    }),
    "hydro.toml": stringifyCase({
      physics: { equations: "compressible" },
      numerics: { order: 7, riemann: "hllc" },
    }),
  });
  const { onFileEdits } = renderEditorFromBundle(structuredComp, "physics");
  expect(screen.queryByLabelText("Prandtl")).not.toBeInTheDocument();
  expect(screen.queryByLabelText("电阻率")).not.toBeInTheDocument();

  await user.click(screen.getByLabelText("电阻项"));
  expect(onFileEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "case.toml", path: ["modules"], value: { enabled: ["hydro", "electromagnetics", "resistive_mhd"] } },
      expect.objectContaining({ file: "electromagnetics.toml" }),
      expect.objectContaining({ file: "resistive_mhd.toml" }),
      { file: "hydro.toml", path: ["numerics", "riemann"], value: "hlld", ensureContent: expect.any(String) },
    ]),
  );

  onFileEdits.mockClear();
  await user.click(screen.getByLabelText("约束输运 CT"));
  expect(onFileEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "case.toml", path: ["modules"], value: { enabled: ["hydro", "electromagnetics"] } },
      { file: "electromagnetics.toml", path: ["physics", "ct"], value: true, ensureContent: expect.any(String) },
      { file: "hydro.toml", path: ["numerics", "riemann"], value: "hlld", ensureContent: expect.any(String) },
    ]),
  );

  cleanup();
  const activeViscRes = makeBundle({
    "case.toml": stringifyCase({
      backend: { mesh_type: "structured", device: "cpu" },
      modules: { enabled: ["hydro", "viscous_turbulence", "electromagnetics", "resistive_mhd"] },
    }),
    "hydro.toml": stringifyCase({ physics: { equations: "compressible" }, numerics: { order: 7, riemann: "hlld" } }),
    "viscous_turbulence.toml": stringifyCase({ physics: { viscous: true, prandtl: 0.72 } }),
    "electromagnetics.toml": stringifyCase({ physics: { equations: "MHD", ct: true } }),
    "resistive_mhd.toml": stringifyCase({ physics: { resistive: true, resistivity: 1e-3 } }),
  });
  const { onFileEdits: edits2 } = renderEditorFromBundle(activeViscRes, "physics");
  expect(screen.getByLabelText("Prandtl")).toBeInTheDocument();
  expect(screen.getByLabelText("电阻率")).toBeInTheDocument();

  await user.click(screen.getByLabelText("粘性项"));
  expect(edits2).toHaveBeenCalledWith([
    { file: "case.toml", path: ["modules"], value: { enabled: ["hydro", "electromagnetics", "resistive_mhd"] } },
  ]);

  edits2.mockClear();
  await user.click(screen.getByLabelText("电阻项"));
  expect(edits2).toHaveBeenCalledWith([
    { file: "case.toml", path: ["modules"], value: { enabled: ["hydro", "viscous_turbulence", "electromagnetics"] } },
  ]);

  cleanup();
  const rmhdPhysics = makeBundle({
    "case.toml": stringifyCase({
      backend: { mesh_type: "structured", device: "cpu" },
      modules: { enabled: ["relativistic_mhd"] },
    }),
    "relativistic_mhd.toml": stringifyCase({ physics: { equations: "RMHD", gamma: 5 / 3, ct: true } }),
  });
  renderEditorFromBundle(rmhdPhysics, "physics");
  expect(screen.queryByLabelText("粘性项")).not.toBeInTheDocument();
  expect(screen.queryByLabelText("电阻项")).not.toBeInTheDocument();
  expect(screen.queryByLabelText("壁温")).not.toBeInTheDocument();
  expect(screen.queryByLabelText("气体常数")).not.toBeInTheDocument();
  expect(screen.getByLabelText(/^约束输运 CT/)).toBeDisabled();
});

it("reconciles incompatible keys cleanly when switching backend.mesh_type in both directions", async () => {
  const user = userEvent.setup();
  const structToUnstruct = makeBundle({
    "case.toml": stringifyCase({
      backend: { mesh_type: "structured", device: "cpu" },
      modules: { enabled: ["hydro", "viscous_turbulence", "implicit_solver"] },
      mesh: {
        kind: "hdf5",
        path: "grids/blk.h5",
        boundaries: {
          xlo: "isothermal_wall",
          xhi: "adiabatic_wall",
          ylo: "mhd_outflow",
          yhi: "periodic",
          zlo: "periodic",
          zhi: "periodic",
        },
      },
      parallel: { partitioner: "auto" },
      structured: { precision: "float64", ghost_width: 4, periodic: [false, false, false] },
    }),
    "hydro.toml": stringifyCase({
      physics: { equations: "compressible" },
      numerics: { order: 7, riemann: "hllc" },
      structured: { parameters: { reconstruction: "weno7" } },
    }),
    "viscous_turbulence.toml": stringifyCase({
      physics: { viscous: true, prandtl: 0.72 },
      structured: { parameters: { viscous_order: 2 } },
    }),
  });
  const { onFileEdits } = renderEditorFromBundle(structToUnstruct, "setup");
  await user.selectOptions(screen.getByLabelText("网格后端"), "unstructured");
  expect(onFileEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "case.toml", path: ["backend", "mesh_type"], value: "unstructured" },
      { file: "case.toml", path: ["modules"], value: { enabled: ["hydro", "viscous_turbulence"] } },
      { file: "case.toml", path: ["structured"], value: undefined },
      { file: "hydro.toml", path: ["structured"], value: undefined },
      { file: "viscous_turbulence.toml", path: ["structured"], value: undefined },
      { file: "case.toml", path: ["parallel", "partitioner"], value: "metis" },
      { file: "case.toml", path: ["mesh", "kind"], value: "cartesian" },
      { file: "case.toml", path: ["mesh", "path"], value: undefined },
      { file: "hydro.toml", path: ["numerics", "order"], value: 2, ensureContent: expect.any(String) },
    ]),
  );
  const structToUnstructCalls = onFileEdits.mock.calls[0][0] as Array<{ file: string; path?: string[] }>;
  expect(structToUnstructCalls.some((e) => e.path?.includes("sutherland_constant") || e.path?.includes("sutherland_temperature"))).toBe(false);

  cleanup();
  const unstructToStruct = makeBundle({
    "case.toml": stringifyCase({
      backend: { mesh_type: "unstructured", device: "cpu" },
      modules: { enabled: ["hydro", "viscous_turbulence"] },
      mesh: {
        kind: "cartesian",
        cells: [8, 2, 2],
        lower: [0, 0, 0],
        upper: [1, 1, 1],
        boundaries: {
          xlo: "no_slip_wall",
          xhi: "zero_gradient",
          ylo: "periodic",
          yhi: "periodic",
          zlo: "zero_gradient",
          zhi: "zero_gradient",
        },
      },
      parallel: { partitioner: "metis" },
      checkpoint: { enabled: false, directory: "CHK" },
    }),
    "hydro.toml": stringifyCase({
      physics: { equations: "compressible" },
      numerics: { order: 2, riemann: "rusanov" },
    }),
    "viscous_turbulence.toml": stringifyCase({
      physics: { viscous: true, prandtl: 0.72, sutherland_constant: 110.4, sutherland_temperature: 273.15 },
    }),
  });
  const { onFileEdits: edits2 } = renderEditorFromBundle(unstructToStruct, "setup");
  await user.selectOptions(screen.getByLabelText("网格后端"), "structured");
  expect(edits2).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "case.toml", path: ["backend", "mesh_type"], value: "structured" },
      { file: "case.toml", path: ["parallel", "partitioner"], value: "auto" },
      { file: "case.toml", path: ["checkpoint"], value: undefined },
      { file: "case.toml", path: ["mesh", "boundaries", "xlo"], value: "isothermal_wall" },
      { file: "case.toml", path: ["structured", "precision"], value: "float64" },
      { file: "case.toml", path: ["structured", "ghost_width"], value: 4 },
      { file: "case.toml", path: ["structured", "periodic"], value: [false, true, false] },
      { file: "viscous_turbulence.toml", path: ["physics", "sutherland_constant"], value: undefined },
      { file: "viscous_turbulence.toml", path: ["physics", "sutherland_temperature"], value: undefined },
      { file: "hydro.toml", path: ["numerics", "order"], value: 7, ensureContent: expect.any(String) },
      { file: "hydro.toml", path: ["numerics", "riemann"], value: "hllc", ensureContent: expect.any(String) },
    ]),
  );
});

it("preserves commas in RMHD extensions, respects parked RMHD order=1, uses RMHD numerics defaults, and guards malformed arrays", async () => {
  const user = userEvent.setup();
  const rmhdDiag = makeBundle({
    "case.toml": stringifyCase({
      backend: { mesh_type: "structured", device: "cpu" },
      modules: { enabled: ["relativistic_mhd", "diagnostics_monitors"] },
      structured: { extensions: ["ext1.jl"] },
    }),
    "relativistic_mhd.toml": stringifyCase({ physics: { equations: "RMHD", ct: true } }),
  });
  const { onFileEdits: extEdits } = renderEditorFromBundle(rmhdDiag, "diagnostics");
  const rmhdExtInput = screen.getByLabelText("扩展脚本 (逗号分隔)") as HTMLInputElement;
  await user.click(rmhdExtInput);
  await user.type(rmhdExtInput, ", ");
  expect(rmhdExtInput.value).toBe("ext1.jl, ");
  await user.type(rmhdExtInput, "ext2.jl");
  expect(rmhdExtInput.value).toBe("ext1.jl, ext2.jl");
  expect(extEdits).toHaveBeenLastCalledWith([
    { file: "case.toml", path: ["structured", "extensions"], value: ["ext1.jl", "ext2.jl"] },
  ]);

  cleanup();
  const parkedRmhdBundle = makeBundle({
    "case.toml": stringifyCase({
      backend: { mesh_type: "structured", device: "cpu" },
      modules: { enabled: ["hydro"] },
      mesh: {
        kind: "cartesian",
        cells: [8, 1, 1],
        lower: [0, 0, 0],
        upper: [1, 1, 1],
        boundaries: {
          xlo: "zero_gradient",
          xhi: "zero_gradient",
          ylo: "zero_gradient",
          yhi: "zero_gradient",
          zlo: "zero_gradient",
          zhi: "zero_gradient",
        },
      },
    }),
    "hydro.toml": stringifyCase({ physics: { equations: "compressible" }, numerics: { order: 7, riemann: "hllc" } }),
    "relativistic_mhd.toml": stringifyCase({
      physics: { equations: "RMHD", gamma: 5 / 3, ct: true },
      numerics: { order: 1, riemann: "hll", cfl: 0.2, density_floor: 0, pressure_floor: 0 },
    }),
  });
  const { onFileEdits: eqEdits } = renderEditorFromBundle(parkedRmhdBundle, "physics");
  await user.selectOptions(screen.getByLabelText("方程"), "RMHD");
  expect(eqEdits).toHaveBeenCalledWith([
    { file: "case.toml", path: ["modules"], value: { enabled: ["relativistic_mhd"] } },
    { file: "case.toml", path: ["initializer"], value: "RMHDUniform" },
    { file: "case.toml", path: ["output", "write"], value: false },
    { file: "case.toml", path: ["structured", "ghost_width"], value: 2 },
    { file: "case.toml", path: ["structured", "periodic"], value: [true, true, true] },
    {
      file: "case.toml",
      path: ["mesh", "boundaries"],
      value: {
        xlo: "periodic",
        xhi: "periodic",
        ylo: "periodic",
        yhi: "periodic",
        zlo: "periodic",
        zhi: "periodic",
      },
    },
  ]);

  cleanup();
  const rmhdOmittedNum = makeBundle({
    "case.toml": stringifyCase({
      backend: { mesh_type: "structured", device: "cpu" },
      modules: { enabled: ["relativistic_mhd"] },
    }),
    "relativistic_mhd.toml": stringifyCase({ physics: { equations: "RMHD", ct: true } }),
  });
  renderEditorFromBundle(rmhdOmittedNum, "numerics");
  expect(screen.getByLabelText("阶数")).toHaveValue("1");
  expect(screen.queryByLabelText("正值策略")).not.toBeInTheDocument();
  expect(screen.getByLabelText("密度下限")).toHaveValue(0);
  expect(screen.getByLabelText("压力下限")).toHaveValue(0);

  cleanup();
  const malformedBundle = makeBundle({
    "case.toml": "backend = { mesh_type = 'structured', device = 'cpu' }\n[modules]\nenabled = ['hydro', 'diagnostics_monitors']\n[structured]\nextensions = 'ext1.jl'\nperiodic = true\n",
    "hydro.toml": stringifyCase({ physics: { equations: "compressible" } }),
  });
  renderEditorFromBundle(malformedBundle, "diagnostics");
  expect(screen.getByLabelText("扩展脚本 (逗号分隔)")).toHaveValue("");
  cleanup();
  const { onFileEdits: periodicEdits } = renderEditorFromBundle(malformedBundle, "mesh");
  await user.click(screen.getByLabelText("X 周期方向"));
  expect(periodicEdits).toHaveBeenCalledWith([
    { file: "case.toml", path: ["structured", "periodic"], value: [true, false, false] },
    { file: "case.toml", path: ["mesh", "boundaries", "xlo"], value: "periodic" },
    { file: "case.toml", path: ["mesh", "boundaries", "xhi"], value: "periodic" },
  ]);
});

it("handles R1-#10/R2-#25/R2-#39a/R2-#47 cleanup on mesh/backend/physics/diagnostics switches and spaces in average_directory", async () => {
  const user = userEvent.setup();
  const structParkedBundle = makeBundle({
    "case.toml": stringifyCase({
      initializer: "OrszagTang",
      backend: { mesh_type: "structured", device: "cpu" },
      modules: { enabled: ["hydro", "diagnostics_monitors"] },
      structured: { precision: "float64", ghost_width: 4, periodic: [true, true, true] },
    }),
    "hydro.toml": stringifyCase({
      physics: { equations: "compressible" },
      numerics: { order: 7, riemann: "hllc", density_floor: 0, pressure_floor: 0 },
    }),
    "viscous_turbulence.toml": stringifyCase({
      physics: { viscous: true },
      structured: { parameters: { viscous_order: 2 } },
    }),
    "diagnostics_monitors.toml": "[runtime_checks]\ndebug_nan = true\n",
  });
  const { onFileEdits: toUnstructEdits } = renderEditorFromBundle(structParkedBundle, "setup");
  await user.selectOptions(screen.getByLabelText("网格后端"), "unstructured");
  expect(toUnstructEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "diagnostics_monitors.toml", path: ["runtime_checks"], value: {} },
      { file: "case.toml", path: ["initializer"], value: "Sod" },
    ]),
  );
  expect(toUnstructEdits.mock.calls[0][0].some((e: { file: string; path: string[] }) => e.file === "hydro.toml" && (e.path[1] === "density_floor" || e.path[1] === "pressure_floor"))).toBe(false);
  // Decision 1 (High #20): parked viscous_turbulence.toml must NOT be mutated on mesh_type switch
  expect(toUnstructEdits.mock.calls[0][0].some((e: { file: string }) => e.file === "viscous_turbulence.toml")).toBe(false);

  cleanup();
  const structActiveViscBundle = makeBundle({
    "case.toml": stringifyCase({
      backend: { mesh_type: "structured", device: "cpu" },
      modules: { enabled: ["hydro", "viscous_turbulence"] },
    }),
    "hydro.toml": stringifyCase({ physics: { equations: "compressible", gamma: 0.9 }, numerics: { order: 7, riemann: "hllc" } }),
    "viscous_turbulence.toml": stringifyCase({
      physics: { viscous: true },
      structured: { parameters: { viscous_order: 2 } },
    }),
  });
  const { onFileEdits: activeToUnstructEdits } = renderEditorFromBundle(structActiveViscBundle, "setup");
  await user.selectOptions(screen.getByLabelText("网格后端"), "unstructured");
  expect(activeToUnstructEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "viscous_turbulence.toml", path: ["structured"], value: undefined },
      { file: "hydro.toml", path: ["physics", "gamma"], value: 1.4, ensureContent: expect.any(String) },
    ]),
  );
  const activeToUnstructCalls = activeToUnstructEdits.mock.calls[0][0] as Array<{ file: string; path?: string[] }>;
  expect(activeToUnstructCalls.some((e) => e.path?.includes("sutherland_constant") || e.path?.includes("sutherland_temperature"))).toBe(false);

  cleanup();
  const unstructParkedBundle = makeBundle({
    "case.toml": stringifyCase({
      backend: { mesh_type: "unstructured", device: "cpu" },
      modules: { enabled: ["hydro"] },
      mesh: { kind: "cartesian", cells: [8, 2, 2], lower: [0, 0, 0], upper: [1, 1, 1] },
    }),
    "hydro.toml": stringifyCase({ physics: { equations: "compressible" }, numerics: { order: 2, riemann: "rusanov" } }),
    "viscous_turbulence.toml": stringifyCase({
      physics: { viscous: true, sutherland_constant: 110.4, sutherland_temperature: 273.15 },
    }),
  });
  const { onFileEdits: toStructEdits } = renderEditorFromBundle(unstructParkedBundle, "setup");
  await user.selectOptions(screen.getByLabelText("网格后端"), "structured");
  expect(toStructEdits.mock.calls[0][0].some((e: { file: string }) => e.file === "viscous_turbulence.toml")).toBe(false);

  cleanup();
  const unstructActiveViscBundle = makeBundle({
    "case.toml": stringifyCase({
      backend: { mesh_type: "unstructured", device: "cpu" },
      modules: { enabled: ["hydro", "viscous_turbulence"] },
      mesh: { kind: "cartesian", cells: [8, 2, 2], lower: [0, 0, 0], upper: [1, 1, 1] },
    }),
    "hydro.toml": stringifyCase({ physics: { equations: "compressible" }, numerics: { order: 2, riemann: "rusanov" } }),
    "viscous_turbulence.toml": stringifyCase({
      physics: { viscous: true, sutherland_constant: 110.4, sutherland_temperature: 273.15 },
    }),
  });
  const { onFileEdits: activeToStructEdits } = renderEditorFromBundle(unstructActiveViscBundle, "setup");
  await user.selectOptions(screen.getByLabelText("网格后端"), "structured");
  expect(activeToStructEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "viscous_turbulence.toml", path: ["physics", "sutherland_constant"], value: undefined },
      { file: "viscous_turbulence.toml", path: ["physics", "sutherland_temperature"], value: undefined },
    ]),
  );

  cleanup();
  const diagSpaceBundle = makeBundle({
    "case.toml": stringifyCase({
      backend: { mesh_type: "structured", device: "cpu" },
      modules: { enabled: ["hydro", "diagnostics_monitors"] },
      structured: { extensions: ["hook.jl"] },
    }),
    "diagnostics_monitors.toml": "[time_average]\naverage = true\naverage_directory = \"AVG\"\n",
  });
  const { onFileEdits: diagEdits } = renderEditorFromBundle(diagSpaceBundle, "diagnostics");
  const avgDirInput = screen.getByLabelText("平均输出目录") as HTMLInputElement;
  fireEvent.change(avgDirInput, { target: { value: "AVG run 1 " } });
  expect(diagEdits).toHaveBeenLastCalledWith([
    expect.objectContaining({
      file: "diagnostics_monitors.toml",
      path: ["time_average", "average_directory"],
      value: "AVG run 1 ",
    }),
  ]);
  await user.click(screen.getByLabelText(/^启用 diagnostics_monitors 模块/));
  expect(diagEdits).toHaveBeenLastCalledWith(
    expect.arrayContaining([
      { file: "case.toml", path: ["modules"], value: { enabled: ["hydro"] } },
      { file: "case.toml", path: ["structured", "extensions"], value: undefined },
    ]),
  );

  cleanup();
  const hdf5Bundle = makeBundle({
    "case.toml": stringifyCase({
      backend: { mesh_type: "structured", device: "cpu" },
      modules: { enabled: ["hydro"] },
      mesh: {
        kind: "hdf5",
        path: "MESH/grid",
        boundaries: {
          xlo: "periodic",
          xhi: "periodic",
          ylo: "zero_gradient",
          yhi: "zero_gradient",
          zlo: "zero_gradient",
          zhi: "zero_gradient",
        },
      },
      structured: { periodic: [false, false, false] },
    }),
  });
  const { onFileEdits: meshEdits } = renderEditorFromBundle(hdf5Bundle, "mesh");
  await user.selectOptions(screen.getByLabelText("类型"), "cartesian");
  expect(meshEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "case.toml", path: ["mesh", "kind"], value: "cartesian" },
      { file: "case.toml", path: ["mesh", "path"], value: undefined },
      { file: "case.toml", path: ["structured", "periodic"], value: [true, false, false] },
    ]),
  );

  cleanup();
  const rmhdToHydro = makeBundle({
    "case.toml": stringifyCase({
      initializer: "RMHDUniform",
      backend: { mesh_type: "structured", device: "cpu" },
      modules: { enabled: ["relativistic_mhd"] },
      structured: { ghost_width: 2, periodic: [true, true, true], block_grid: [2, 1, 1] },
      checkpoint: { enabled: true, directory: "CHK", interval: 100 },
    }),
    "relativistic_mhd.toml": stringifyCase({ physics: { equations: "RMHD", ct: true } }),
  });
  const { onFileEdits: leaveRmhdEdits } = renderEditorFromBundle(rmhdToHydro, "physics");
  await user.selectOptions(screen.getByLabelText("方程"), "compressible");
  expect(leaveRmhdEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "case.toml", path: ["modules"], value: { enabled: ["hydro"] } },
      { file: "case.toml", path: ["structured", "ghost_width"], value: 4 },
      { file: "case.toml", path: ["structured", "block_grid"], value: undefined },
      { file: "case.toml", path: ["checkpoint"], value: undefined },
      { file: "case.toml", path: ["initializer"], value: "Sod" },
    ]),
  );
});

it("handles R2-#19/#28/#30 CT/implicit mutual exclusion, isothermal wall temperature mapping, omitted hydro MHD switch, and RMHD form gates", async () => {
  const user = userEvent.setup();

  // #28: structured -> unstructured with wall_temperature = 0 maps isothermal_wall -> slip_wall
  // AND omitted hydro.toml with active electromagnetics still sanitizes MHD boundaries
  const isoZeroWallBundle = makeBundle({
    "case.toml": stringifyCase({
      backend: { mesh_type: "structured", device: "cpu" },
      modules: { enabled: ["hydro"] },
      mesh: {
        kind: "cartesian",
        cells: [8, 2, 2],
        boundaries: {
          xlo: "isothermal_wall",
          xhi: "zero_gradient",
          ylo: "zero_gradient",
          yhi: "zero_gradient",
          zlo: "zero_gradient",
          zhi: "zero_gradient",
        },
      },
    }),
    "hydro.toml": stringifyCase({ physics: { equations: "compressible", wall_temperature: 0 } }),
  });
  const { onFileEdits: wallEdits } = renderEditorFromBundle(isoZeroWallBundle, "setup");
  await user.selectOptions(screen.getByLabelText("网格后端"), "unstructured");
  expect(wallEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "case.toml", path: ["mesh", "boundaries", "xlo"], value: "slip_wall" },
    ]),
  );

  cleanup();
  const omittedHydroMhdBundle = makeBundle({
    "case.toml": stringifyCase({
      backend: { mesh_type: "structured", device: "cpu" },
      modules: { enabled: ["hydro", "electromagnetics"] },
      mesh: {
        kind: "cartesian",
        boundaries: {
          xlo: "isothermal_wall",
          xhi: "zero_gradient",
          ylo: "zero_gradient",
          yhi: "zero_gradient",
          zlo: "zero_gradient",
          zhi: "zero_gradient",
        },
      },
    }),
    "electromagnetics.toml": stringifyCase({ physics: { equations: "MHD", ct: true } }),
  });
  const { onFileEdits: omittedHydroEdits } = renderEditorFromBundle(omittedHydroMhdBundle, "setup");
  await user.selectOptions(screen.getByLabelText("网格后端"), "unstructured");
  expect(omittedHydroEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "case.toml", path: ["mesh", "boundaries", "xlo"], value: "zero_gradient" },
    ]),
  );

  cleanup();
  // #19: enabling CT removes active implicit_solver and clears implicit/dual_time; turning CT off cleans FOFC & primitive recon
  const implicitMhdBundle = makeBundle({
    "case.toml": stringifyCase({
      backend: { mesh_type: "structured", device: "cpu" },
      modules: { enabled: ["hydro", "electromagnetics", "implicit_solver"] },
      structured: { parameters: { implicit: true, dual_time: true } },
    }),
    "hydro.toml": stringifyCase({ physics: { equations: "compressible" }, numerics: { order: 7, riemann: "hlld" } }),
    "electromagnetics.toml": stringifyCase({ physics: { equations: "MHD", ct: false } }),
  });
  const { onFileEdits: ctOnEdits } = renderEditorFromBundle(implicitMhdBundle, "physics");
  await user.click(screen.getByLabelText("约束输运 CT"));
  expect(ctOnEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "case.toml", path: ["modules"], value: { enabled: ["hydro", "electromagnetics"] } },
      { file: "electromagnetics.toml", path: ["physics", "ct"], value: true, ensureContent: expect.any(String) },
      { file: "case.toml", path: ["structured", "parameters", "implicit"], value: undefined },
      { file: "case.toml", path: ["structured", "parameters", "dual_time"], value: undefined },
    ]),
  );

  cleanup();
  const ctParamsBundle = makeBundle({
    "case.toml": stringifyCase({
      backend: { mesh_type: "structured", device: "cpu" },
      modules: { enabled: ["hydro", "electromagnetics", "diagnostics_monitors"] },
      structured: { parameters: { ct_first_order_flux_correction: true, reconstruction: "primitive" } },
    }),
    "electromagnetics.toml": stringifyCase({ physics: { equations: "MHD", ct: true } }),
    "diagnostics_monitors.toml": "[ct_audits]\nct_energy_budget = true\n",
  });
  const { onFileEdits: ctOffEdits } = renderEditorFromBundle(ctParamsBundle, "physics");
  await user.click(screen.getByLabelText("约束输运 CT"));
  expect(ctOffEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "electromagnetics.toml", path: ["physics", "ct"], value: false },
      { file: "case.toml", path: ["structured", "parameters", "ct_first_order_flux_correction"], value: undefined },
      { file: "case.toml", path: ["structured", "parameters", "reconstruction"], value: "conservative" },
      { file: "diagnostics_monitors.toml", path: ["ct_audits"], value: {} },
    ]),
  );

  cleanup();
  // #30: RMHD form gates (hide 'auto' device, restrict 2D order=2, disable floors) & sync device to cuda
  const rmhd2dBundle = makeBundle({
    "case.toml": stringifyCase({
      initializer: "RMHDPlanarAlfven",
      backend: { mesh_type: "structured", device: "cpu" },
      mesh: { kind: "cartesian", cells: [8, 8, 1] },
      modules: { enabled: ["relativistic_mhd", "diagnostics_monitors"] },
      structured: { extensions: ["hook.jl"], ghost_width: 2, periodic: [true, true, true] },
    }),
    "relativistic_mhd.toml": stringifyCase({
      physics: { equations: "RMHD", gamma: 4 / 3, ct: true },
      numerics: { order: 2, riemann: "hll", density_floor: 0, pressure_floor: 0 },
    }),
  });
  const { onFileEdits: rmhdSetupEdits } = renderEditorFromBundle(rmhd2dBundle, "setup");
  expect(within(screen.getByLabelText("设备")).getAllByRole("option").map((o) => o.getAttribute("value")))
    .toEqual(["cpu", "cuda", "rocm"]);
  await user.selectOptions(screen.getByLabelText("设备"), "cuda");
  expect(rmhdSetupEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "case.toml", path: ["backend", "device"], value: "cuda" },
      { file: "case.toml", path: ["structured", "extensions"], value: undefined },
    ]),
  );

  cleanup();
  renderEditorFromBundle(rmhd2dBundle, "numerics");
  expect(within(screen.getByLabelText("阶数")).getAllByRole("option").map((o) => o.getAttribute("value")))
    .toEqual(["2"]);
  expect(screen.getByLabelText("密度下限")).toBeDisabled();
  expect(screen.getByLabelText("压力下限")).toBeDisabled();
});

it("handles R4 validation gates: RMHD CPU gpu_aware, unstruct checkpoint device, producer capture sync, Nyquist & dim cleanup, CT-MHD HLLD, no_slip_wall Tw, and repair floors", async () => {
  const user = userEvent.setup();

  // High #15: RMHD CPU disables gpu_aware; RMHD order=1 blocks extensions and locks output.write
  const rmhdCpuParallel = makeBundle({
    "case.toml": stringifyCase({
      initializer: "RMHDUniform",
      backend: { mesh_type: "structured", device: "cuda" },
      parallel: { enabled: true, gpu_aware: true },
      mesh: { kind: "cartesian", cells: [8, 1, 1] },
      modules: { enabled: ["relativistic_mhd", "diagnostics_monitors"] },
      structured: { precision: "float32", ghost_width: 2, periodic: [true, true, true] },
      checkpoint: { enabled: true, directory: "CHK", interval: 10 },
    }),
    "relativistic_mhd.toml": stringifyCase({ physics: { equations: "RMHD", ct: true }, numerics: { order: 1, riemann: "hll" } }),
  });
  const { onFileEdits: cpuEdits } = renderEditorFromBundle(rmhdCpuParallel, "setup");
  expect((screen.getByLabelText(/^写出结果/) as HTMLInputElement)).toBeDisabled();
  await user.selectOptions(screen.getByLabelText("设备"), "cpu");
  expect(cpuEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "case.toml", path: ["backend", "device"], value: "cpu" },
      { file: "case.toml", path: ["parallel", "gpu_aware"], value: false },
    ]),
  );

  cleanup();
  renderEditorFromBundle(rmhdCpuParallel, "diagnostics");
  expect(screen.queryByLabelText("扩展脚本 (逗号分隔)")).not.toBeInTheDocument();

  cleanup();
  renderEditorFromBundle(rmhdCpuParallel, "mesh");
  expect(screen.queryByRole("option", { name: "Float32" })).not.toBeInTheDocument();
  expect(screen.getByRole("option", { name: "Float64" })).toBeInTheDocument();

  cleanup();
  // High #15: unstructured + checkpoint hides "auto" device
  const unstructChk = makeBundle({
    "case.toml": stringifyCase({
      backend: { mesh_type: "unstructured", device: "cpu" },
      checkpoint: { enabled: true, directory: "CHK", interval: 50 },
      modules: { enabled: ["hydro"] },
    }),
  });
  renderEditorFromBundle(unstructChk, "setup");
  expect(within(screen.getByLabelText("设备")).getAllByRole("option").map((o) => o.getAttribute("value")))
    .toEqual(["cpu", "cuda", "rocm"]);

  cleanup();
  // Medium #14: ct_producer_flux_capture toggle & ct_em_production_capture synchronization
  const diagCapBundle = makeBundle({
    "case.toml": stringifyCase({
      backend: { mesh_type: "structured", device: "cpu" },
      modules: { enabled: ["hydro", "electromagnetics", "diagnostics_monitors"] },
    }),
    "electromagnetics.toml": stringifyCase({ physics: { equations: "MHD", ct: true } }),
    "diagnostics_monitors.toml": "[ct_capture]\nct_em_flux_capture = false\nct_producer_flux_capture = false\nct_em_production_capture = false\n",
  });
  const { onFileEdits: capEdits } = renderEditorFromBundle(diagCapBundle, "diagnostics");
  await user.click(screen.getByLabelText("CT 生产路径能量捕获"));
  expect(capEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      expect.objectContaining({ path: ["ct_capture", "ct_em_production_capture"], value: true }),
      expect.objectContaining({ path: ["ct_capture", "ct_em_flux_capture"], value: true }),
      expect.objectContaining({ path: ["ct_capture", "ct_producer_flux_capture"], value: true }),
    ]),
  );

  cleanup();
  // High #21: unstructured no_slip_wall ensures wall_temperature = 1.0 when <= 0
  const unstructWall = makeBundle({
    "case.toml": stringifyCase({
      backend: { mesh_type: "unstructured", device: "cpu" },
      mesh: { kind: "cartesian", cells: [8, 2, 2], boundaries: { xlo: "slip_wall", xhi: "zero_gradient", ylo: "zero_gradient", yhi: "zero_gradient", zlo: "zero_gradient", zhi: "zero_gradient" } },
      modules: { enabled: ["hydro"] },
    }),
    "hydro.toml": stringifyCase({ physics: { equations: "compressible", wall_temperature: 0 }, numerics: { order: 2, riemann: "rusanov" } }),
  });
  const { onFileEdits: wallTwEdits } = renderEditorFromBundle(unstructWall, "mesh");
  await user.selectOptions(screen.getByLabelText("XLO"), "no_slip_wall");
  expect(wallTwEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "case.toml", path: ["mesh", "boundaries", "xlo"], value: "no_slip_wall" },
      { file: "hydro.toml", path: ["physics", "wall_temperature"], value: 1.0, ensureContent: expect.any(String) },
    ]),
  );

  cleanup();
  // High #17: CT-MHD eigen reconstruction restricts Riemann to hlld; strict-only positivity removes positivity_mode
  const ctEigenBundle = makeBundle({
    "case.toml": stringifyCase({
      backend: { mesh_type: "structured", device: "cpu" },
      modules: { enabled: ["hydro", "electromagnetics"] },
      structured: { parameters: { reconstruction: "eigen" } },
    }),
    "hydro.toml": stringifyCase({
      physics: { equations: "compressible" },
      numerics: { order: 7, riemann: "hlld", density_floor: 0, pressure_floor: 0 },
    }),
    "electromagnetics.toml": stringifyCase({ physics: { equations: "MHD", ct: true } }),
  });
  renderEditorFromBundle(ctEigenBundle, "numerics");
  expect(within(screen.getByLabelText("Riemann")).getAllByRole("option").map((o) => o.getAttribute("value")))
    .toEqual(["hlld"]);
  expect(screen.queryByLabelText("正值策略")).not.toBeInTheDocument();

  cleanup();
  // High #19: enabling CT clears LTS and bumps ghost_width = 6 when ct_emf_scheme = 7
  const ctLtsBundle = makeBundle({
    "case.toml": stringifyCase({
      backend: { mesh_type: "structured", device: "cpu" },
      modules: { enabled: ["hydro", "electromagnetics"] },
      structured: { ghost_width: 4, parameters: { LTS: true, ct_emf_scheme: 7 } },
    }),
    "electromagnetics.toml": stringifyCase({ physics: { equations: "MHD", ct: false } }),
  });
  const { onFileEdits: ctEnableEdits } = renderEditorFromBundle(ctLtsBundle, "physics");
  await user.click(screen.getByLabelText("约束输运 CT"));
  expect(ctEnableEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "case.toml", path: ["structured", "parameters", "LTS"], value: false },
      { file: "case.toml", path: ["structured", "ghost_width"], value: 6 },
    ]),
  );

  cleanup();
  // High #16: RMHD mesh cells change enforces Nyquist modes and cleans parallel layout
  const rmhdCellsBundle = makeBundle({
    "case.toml": stringifyCase({
      initializer: "RMHDPlanarAlfven",
      backend: { mesh_type: "structured", device: "cpu" },
      parallel: { enabled: true },
      mesh: { kind: "cartesian", cells: [8, 8, 1] },
      modules: { enabled: ["relativistic_mhd"] },
      structured: {
        ghost_width: 2,
        periodic: [true, true, true],
        rank_layout: [[1, 1, 1]],
        parameters: { rmhd_planar_modes: [1, 1], rmhd_contact_speed: 0.2 },
      },
    }),
    "relativistic_mhd.toml": stringifyCase({ physics: { equations: "RMHD", ct: true }, numerics: { order: 2, riemann: "hll" } }),
  });
  const { onFileEdits: cellEdits } = renderEditorFromBundle(rmhdCellsBundle, "mesh");
  const zInput = screen.getAllByRole("spinbutton").find((el) => (el as HTMLInputElement).value === "1")!;
  await user.clear(zInput);
  await user.type(zInput, "6");
  expect(cellEdits).toHaveBeenLastCalledWith(
    expect.arrayContaining([
      { file: "case.toml", path: ["initializer"], value: "RMHDVolumeAlfven" },
      { file: "case.toml", path: ["structured", "parameters", "rmhd_planar_modes"], value: undefined },
      { file: "case.toml", path: ["structured", "parameters", "rmhd_contact_speed"], value: undefined },
      { file: "case.toml", path: ["structured", "rank_layout"], value: undefined },
      { file: "case.toml", path: ["parallel", "enabled"], value: false },
    ]),
  );

  cleanup();
  // R5 M1: disabling viscous clears forcing_mode (canonical key, not flow_forcing_mode)
  const viscForcingBundle = makeBundle({
    "case.toml": stringifyCase({
      backend: { mesh_type: "structured", device: "cpu" },
      modules: { enabled: ["hydro", "viscous_turbulence", "flow_control_sources"] },
      structured: { parameters: { flow_forcing: true, forcing_mode: 2 } },
    }),
    "viscous_turbulence.toml": stringifyCase({ physics: { viscous: true, prandtl: 0.72 } }),
  });
  const { onFileEdits: viscForcingEdits } = renderEditorFromBundle(viscForcingBundle, "physics");
  await user.click(screen.getByLabelText("粘性项"));
  expect(viscForcingEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "case.toml", path: ["structured", "parameters", "forcing_mode"], value: undefined },
      { file: "case.toml", path: ["structured", "parameters", "flow_forcing"], value: false },
    ]),
  );

  cleanup();
  // R5 M2 & M3: enabling MHD uses targetModules to reconcile parked reconstruction="eigen" riemann & clears LTS/bumps ghost_width=6
  const mhdTargetBundle = makeBundle({
    "case.toml": stringifyCase({
      backend: { mesh_type: "structured", device: "cpu" },
      modules: { enabled: ["hydro"] },
      structured: { ghost_width: 4, parameters: { LTS: true, ct_emf_scheme: 7 } },
    }),
    "hydro.toml": stringifyCase({ physics: { equations: "compressible" }, numerics: { order: 7, riemann: "kep" } }),
    "electromagnetics.toml": stringifyCase({
      physics: { equations: "MHD", ct: true },
      structured: { parameters: { reconstruction: "eigen" } },
    }),
  });
  const { onFileEdits: mhdEnableEdits } = renderEditorFromBundle(mhdTargetBundle, "physics");
  await user.selectOptions(screen.getByLabelText("方程"), "MHD");
  expect(mhdEnableEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "hydro.toml", path: ["numerics", "riemann"], value: "hlld", ensureContent: expect.any(String) },
      { file: "case.toml", path: ["structured", "parameters", "LTS"], value: false },
      { file: "case.toml", path: ["structured", "ghost_width"], value: 6 },
    ]),
  );

  cleanup();
  // R5 M4 updated by High #8: structured -> unstructured preserves valid cuda device with checkpoint.enabled, while auto switches to cpu
  const unstructCheckpointBundle = makeBundle({
    "case.toml": stringifyCase({
      backend: { mesh_type: "structured", device: "cuda" },
      modules: { enabled: ["hydro"] },
      checkpoint: { enabled: true },
    }),
  });
  const { onFileEdits: meshSwitchEdits } = renderEditorFromBundle(unstructCheckpointBundle, "setup");
  await user.selectOptions(screen.getByLabelText("网格后端"), "unstructured");
  expect(meshSwitchEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "case.toml", path: ["backend", "mesh_type"], value: "unstructured" },
    ]),
  );
  expect(meshSwitchEdits).not.toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "case.toml", path: ["backend", "device"], value: "cpu" },
    ]),
  );

  cleanup();
  const unstructAutoCheckpointBundle = makeBundle({
    "case.toml": stringifyCase({
      backend: { mesh_type: "structured", device: "auto" },
      modules: { enabled: ["hydro"] },
      checkpoint: { enabled: true },
    }),
  });
  const { onFileEdits: meshAutoSwitchEdits } = renderEditorFromBundle(unstructAutoCheckpointBundle, "setup");
  await user.selectOptions(screen.getByLabelText("网格后端"), "unstructured");
  expect(meshAutoSwitchEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "case.toml", path: ["backend", "mesh_type"], value: "unstructured" },
      { file: "case.toml", path: ["backend", "device"], value: "cpu" },
    ]),
  );

  cleanup();
  // Phase D: structured -> unstructured with checkpoint.restart + device=auto switches to cpu, RMHD+diag adds hydro
  const restartAutoBundle = makeBundle({
    "case.toml": stringifyCase({
      backend: { mesh_type: "structured", device: "auto" },
      modules: { enabled: ["relativistic_mhd", "diagnostics_monitors"] },
      checkpoint: { enabled: false, restart: "CHK/step_10" } as unknown as { enabled?: boolean },
    }),
  });
  const { onFileEdits: restartAutoEdits } = renderEditorFromBundle(restartAutoBundle, "setup");
  await user.selectOptions(screen.getByLabelText("网格后端"), "unstructured");
  expect(restartAutoEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "case.toml", path: ["backend", "device"], value: "cpu" },
      { file: "case.toml", path: ["modules"], value: { enabled: ["hydro", "diagnostics_monitors"] } },
    ]),
  );

  cleanup();
  // Turning off ct_em_flux_capture clears ct_em_final_write_report and capture env keys
  const capOffBundle = makeBundle({
    "case.toml": stringifyCase({
      backend: { mesh_type: "structured", device: "cpu" },
      modules: { enabled: ["hydro", "electromagnetics", "diagnostics_monitors"] },
      environment: {
        OPENCFD_CT_EM_PRODUCTION_CAPTURE: "true",
        OPENCFD_CT_EM_FINAL_WRITE_REPORT: "1",
      },
    }),
    "electromagnetics.toml": stringifyCase({ physics: { equations: "MHD", ct: true } }),
    "diagnostics_monitors.toml": stringifyCase({
      ct_capture: {
        ct_em_flux_capture: true,
        ct_em_production_capture: true,
        ct_em_final_write_report: true,
      },
    }),
  });
  const { onFileEdits: capOffEdits } = renderEditorFromBundle(capOffBundle, "diagnostics");
  await user.click(screen.getByLabelText("CT 电磁通量捕获"));
  expect(capOffEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "diagnostics_monitors.toml", path: ["ct_capture", "ct_em_flux_capture"], value: false, ensureContent: expect.any(String) },
      { file: "diagnostics_monitors.toml", path: ["ct_capture", "ct_em_final_write_report"], value: false, ensureContent: expect.any(String) },
      { file: "case.toml", path: ["environment", "OPENCFD_CT_EM_PRODUCTION_CAPTURE"], value: undefined },
      { file: "case.toml", path: ["environment", "OPENCFD_CT_EM_FINAL_WRITE_REPORT"], value: undefined },
    ]),
  );

  cleanup();
  // Enabling resistive_mhd when ct=false resets ct_resistive_integrator to "explicit"
  const resNoCtBundle = makeBundle({
    "case.toml": stringifyCase({
      backend: { mesh_type: "structured", device: "cpu" },
      modules: { enabled: ["hydro", "electromagnetics"] },
      structured: { parameters: { ct_resistive_integrator: "rkl2_strang" } },
    }),
    "electromagnetics.toml": stringifyCase({ physics: { equations: "MHD", ct: false } }),
  });
  const { onFileEdits: resNoCtEdits } = renderEditorFromBundle(resNoCtBundle, "physics");
  await user.click(screen.getByLabelText("电阻项"));
  expect(resNoCtEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "case.toml", path: ["structured", "parameters", "ct_resistive_integrator"], value: "explicit" },
    ]),
  );

  cleanup();
  // RMHD order=1 option is disallowed for RMHDRiemann
  const rmhdRiemBundle = makeBundle({
    "case.toml": stringifyCase({
      initializer: "RMHDRiemann",
      backend: { mesh_type: "structured", device: "cpu" },
      mesh: { kind: "cartesian", cells: [32, 1, 1] },
      modules: { enabled: ["relativistic_mhd"] },
    }),
    "relativistic_mhd.toml": stringifyCase({ physics: { equations: "RMHD", ct: true }, numerics: { order: 2, riemann: "hll" } }),
  });
  renderEditorFromBundle(rmhdRiemBundle, "numerics");
  const orderSelect = screen.getByLabelText("阶数");
  expect(within(orderSelect).queryByRole("option", { name: "一阶" })).toBeNull();
});

it("cleans active disabled module params when toggling viscous, resistive, or CT replacing implicit (#11)", async () => {
  const user = userEvent.setup();
  const bundle = makeBundle({
    "case.toml": stringifyCase({
      initializer: "Sod",
      backend: { mesh_type: "structured", device: "cpu" },
      mesh: { kind: "cartesian", cells: [16, 16, 1] },
      modules: { enabled: ["hydro", "viscous_turbulence", "electromagnetics", "resistive_mhd", "implicit_solver"] },
      structured: {
        ghost_width: 4,
        parameters: {
          wall_perturbation: true,
          ct_resistive_integrator: "rkl2",
          ct_rkl2_safety: 0.5,
          implicit: true,
        },
      },
    }),
    "hydro.toml": stringifyCase({ physics: { equations: "MHD" } }),
    "viscous_turbulence.toml": stringifyCase({ physics: { viscous: true } }),
    "electromagnetics.toml": stringifyCase({ physics: { ct: false } }),
    "resistive_mhd.toml": stringifyCase({ physics: { resistive: true } }),
    "implicit_solver.toml": stringifyCase({ structured: { parameters: { implicit: true } } }),
  });

  const { onFileEdits: viscEdits } = renderEditorFromBundle(bundle, "physics");
  await user.click(screen.getByLabelText("粘性项"));
  expect(viscEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "case.toml", path: ["structured", "parameters", "wall_perturbation"], value: undefined },
    ]),
  );

  cleanup();
  const { onFileEdits: resEdits } = renderEditorFromBundle(bundle, "physics");
  await user.click(screen.getByLabelText("电阻项"));
  expect(resEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "case.toml", path: ["structured", "parameters", "ct_resistive_integrator"], value: "explicit" },
      { file: "case.toml", path: ["structured", "parameters", "ct_rkl2_safety"], value: undefined },
    ]),
  );

  cleanup();
  const { onFileEdits: ctEdits } = renderEditorFromBundle(bundle, "physics");
  await user.click(screen.getByLabelText("约束输运 CT"));
  expect(ctEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "case.toml", path: ["structured", "parameters", "implicit"], value: undefined },
    ]),
  );
});

it("covers Stage 4 fixes: RMHD multi-digit cell typing & parallel gpu_aware cleanup (#1/#2), FlatPlate toggle (#4), wall/outflow aliases (#15), structured viscous fields (#16), and number Field onBlur (#21a)", async () => {
  const user = userEvent.setup();

  // Bug #1: controlled state wrapper verifying typing "16" and "128" into RMHD X cells is not corrupted by intermediate clamping
  function ControlledRmhdMesh() {
    const [b, setB] = useState<CaseBundle>(() =>
      makeBundle({
        "case.toml": stringifyCase({
          initializer: "RMHDUniform",
          backend: { mesh_type: "structured", device: "cpu" },
          mesh: { kind: "cartesian", cells: [8, 1, 1] },
          modules: { enabled: ["relativistic_mhd"] },
          structured: { ghost_width: 2, periodic: [true, true, true] },
        }),
        "relativistic_mhd.toml": stringifyCase({ physics: { equations: "RMHD", ct: true }, numerics: { order: 2, riemann: "hll" } }),
      }),
    );
    const parsed = parseCaseBundle(b);
    return (
      <CaseEditor
        bundle={b}
        document={mergeBundleForView(parsed.docs)}
        activeSourceFile="case.toml"
        fileErrors={{}}
        sourceError={null}
        section="mesh"
        onSectionChange={vi.fn()}
        onActiveSourceFileChange={vi.fn()}
        onFileEdits={(edits) => setB((prev) => applyBundleEdits(prev, edits))}
        onFileSourceChange={vi.fn()}
      />
    );
  }
  render(<ControlledRmhdMesh />);
  const xInput = screen.getAllByRole("spinbutton").find((el) => (el as HTMLInputElement).value === "8") as HTMLInputElement;
  await user.clear(xInput);
  await user.type(xInput, "16");
  expect(xInput.value).toBe("16");
  await user.clear(xInput);
  await user.type(xInput, "128");
  expect(xInput.value).toBe("128");
  await user.clear(xInput);
  await user.type(xInput, "2");
  expect(xInput.value).toBe("2");
  fireEvent.blur(xInput);
  expect(xInput.value).toBe("4");

  // Bug #2: RMHD dimension change clears parallel.gpu_aware = false
  cleanup();
  const rmhdGpuAwareBundle = makeBundle({
    "case.toml": stringifyCase({
      initializer: "RMHDPlanarAlfven",
      backend: { mesh_type: "structured", device: "cuda" },
      parallel: { enabled: true, gpu_aware: true },
      mesh: { kind: "cartesian", cells: [8, 8, 1] },
      modules: { enabled: ["relativistic_mhd"] },
      structured: { ghost_width: 2, precision: "float64", periodic: [true, true, true], rank_layout: [[1, 2, 1]] },
    }),
    "relativistic_mhd.toml": stringifyCase({ physics: { equations: "RMHD", ct: true }, numerics: { order: 2, riemann: "hll" } }),
  });
  const { onFileEdits: dimEdits } = renderEditorFromBundle(rmhdGpuAwareBundle, "mesh");
  const zInput = screen.getAllByRole("spinbutton").find((el) => (el as HTMLInputElement).value === "1")!;
  await user.clear(zInput);
  await user.type(zInput, "6");
  expect(dimEdits).toHaveBeenLastCalledWith(
    expect.arrayContaining([
      { file: "case.toml", path: ["parallel", "enabled"], value: false },
      { file: "case.toml", path: ["parallel", "gpu_aware"], value: false },
      { file: "case.toml", path: ["structured", "rank_layout"], value: undefined },
    ]),
  );

  // Bug #4: disabling viscous switches FlatPlate -> Sod
  cleanup();
  const flatPlateBundle = makeBundle({
    "case.toml": stringifyCase({
      initializer: "FlatPlate",
      backend: { mesh_type: "structured", device: "cpu" },
      modules: { enabled: ["hydro", "viscous_turbulence"] },
    }),
    "hydro.toml": stringifyCase({ physics: { equations: "compressible" } }),
    "viscous_turbulence.toml": stringifyCase({ physics: { viscous: true }, structured: { parameters: { C_s: 1.0 } } }),
  });
  const { onFileEdits: flatEdits } = renderEditorFromBundle(flatPlateBundle, "physics");
  await user.click(screen.getByLabelText("粘性项"));
  expect(flatEdits).toHaveBeenCalledWith(
    expect.arrayContaining([{ file: "case.toml", path: ["initializer"], value: "Sod" }]),
  );

  // Bug #15: structured -> unstructured maps "wall" & "outflow" aliases
  cleanup();
  const aliasBundle = makeBundle({
    "case.toml": stringifyCase({
      backend: { mesh_type: "structured", device: "cpu" },
      modules: { enabled: ["hydro"] },
      mesh: {
        kind: "cartesian",
        cells: [8, 2, 2],
        boundaries: {
          xlo: "wall",
          xhi: "outflow",
          ylo: "zero_gradient",
          yhi: "zero_gradient",
          zlo: "zero_gradient",
          zhi: "zero_gradient",
        },
      },
    }),
    "hydro.toml": stringifyCase({ physics: { equations: "compressible", wall_temperature: 0 } }),
  });
  const { onFileEdits: aliasEdits } = renderEditorFromBundle(aliasBundle, "setup");
  await user.selectOptions(screen.getByLabelText("网格后端"), "unstructured");
  expect(aliasEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "case.toml", path: ["mesh", "boundaries", "xlo"], value: "slip_wall" },
      { file: "case.toml", path: ["mesh", "boundaries", "xhi"], value: "supersonic_outflow" },
    ]),
  );

  // Bug #16: structured viscous Physics tab exposes viscous_order, C_s, and T_s
  cleanup();
  const structViscBundle = makeBundle({
    "case.toml": stringifyCase({
      backend: { mesh_type: "structured", device: "cpu" },
      modules: { enabled: ["hydro", "viscous_turbulence"] },
    }),
    "hydro.toml": stringifyCase({ physics: { equations: "compressible" } }),
    "viscous_turbulence.toml": stringifyCase({
      physics: { viscous: true, prandtl: 0.72 },
      structured: { parameters: { viscous_order: 2, C_s: 0.0, T_s: 1.0 } },
    }),
  });
  const { onFileEdits: svEdits } = renderEditorFromBundle(structViscBundle, "physics");
  await user.selectOptions(screen.getByLabelText("粘性通量阶数 (viscous_order)"), "6");
  expect(svEdits).toHaveBeenLastCalledWith([
    {
      file: "viscous_turbulence.toml",
      path: ["structured", "parameters", "viscous_order"],
      value: 6,
      ensureContent: expect.any(String),
    },
  ]);
  const csInput = screen.getByLabelText("Sutherland 常数 (C_s)") as HTMLInputElement;
  await user.clear(csInput);
  await user.type(csInput, "0.001");
  expect(svEdits).toHaveBeenLastCalledWith([
    {
      file: "viscous_turbulence.toml",
      path: ["structured", "parameters", "C_s"],
      value: 0.001,
      ensureContent: expect.any(String),
    },
  ]);

  // Low #21a: Field type="number" forwards onBlur
  cleanup();
  const onBlur = vi.fn();
  render(<Field label="数值检查" type="number" step="any" value={1} onChange={vi.fn()} onBlur={onBlur} />);
  const numInput = screen.getByLabelText("数值检查");
  fireEvent.focus(numInput);
  fireEvent.blur(numInput);
  expect(onBlur).toHaveBeenCalledTimes(1);
});

it("clears EM/CT [environment] overrides while preserving OPENCFD_DEVICE when switching MHD back to compressible (R10-M20)", async () => {
  const user = userEvent.setup();
  const bundle = makeBundle({
    "case.toml": stringifyCase({
      backend: { mesh_type: "structured", device: "cpu" },
      modules: { enabled: ["hydro", "electromagnetics"] },
      environment: {
        OPENCFD_DEVICE: "cpu",
        OPENCFD_CT_LOWBETA_CONDITIONING: "true",
        OPENCFD_CT_CARRIER_ENTROPY_SOURCE: "ratio",
      },
    }),
    "hydro.toml": stringifyCase({ physics: { equations: "compressible" }, numerics: { order: 7, riemann: "hlld" } }),
    "electromagnetics.toml": stringifyCase({ physics: { equations: "MHD", ct: true } }),
  });
  const { onFileEdits } = renderEditorFromBundle(bundle, "physics");
  await user.selectOptions(screen.getByLabelText("方程"), "compressible");
  expect(onFileEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "case.toml", path: ["environment", "OPENCFD_CT_LOWBETA_CONDITIONING"], value: undefined },
      { file: "case.toml", path: ["environment", "OPENCFD_CT_CARRIER_ENTROPY_SOURCE"], value: undefined },
    ]),
  );
  const allEdits = onFileEdits.mock.calls.flatMap((call) => call[0]) as Array<{ file: string; path?: string[]; value?: unknown }>;
  expect(allEdits.some((e) => e.path?.join(".") === "environment" || e.path?.join(".") === "environment.OPENCFD_DEVICE")).toBe(false);
});
