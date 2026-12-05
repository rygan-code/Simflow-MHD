import { cleanup, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { invoke } from "@tauri-apps/api/core";
import { mergeBundleForView, parseCaseBundle, stringifyCase } from "../lib/caseConfig";
import type { CaseBundle } from "../types";
import { CaseEditor } from "./CaseEditor";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn() }));

const previousTauri = Object.getOwnPropertyDescriptor(window, "__TAURI_INTERNALS__");

afterEach(() => {
  if (previousTauri) Object.defineProperty(window, "__TAURI_INTERNALS__", previousTauri);
  else Reflect.deleteProperty(window, "__TAURI_INTERNALS__");
  cleanup();
  vi.restoreAllMocks();
});

function renderModulesTab(bundle: CaseBundle) {
  const parsed = parseCaseBundle(bundle);
  const doc = mergeBundleForView(parsed.docs);
  const onFileEdits = vi.fn();
  const utils = render(
    <CaseEditor
      bundle={bundle}
      document={doc}
      activeSourceFile="case.toml"
      fileErrors={{}}
      sourceError={null}
      section="modules"
      onSectionChange={vi.fn()}
      onActiveSourceFileChange={vi.fn()}
      onFileEdits={onFileEdits}
      onFileSourceChange={vi.fn()}
    />,
  );
  return { onFileEdits, ...utils };
}

it("displays automatic inference for legacy cases, protects sole hydro, and writes explicit [modules] with file stubs", async () => {
  const user = userEvent.setup();
  const bundle: CaseBundle = {
    files: {
      "case.toml": stringifyCase({
        backend: { mesh_type: "structured", device: "cpu" },
      }),
      "hydro.toml": stringifyCase({ physics: { equations: "compressible" } }),
      "electromagnetics.toml": stringifyCase({ physics: { equations: "MHD", ct: true } }),
    },
  };
  const { onFileEdits } = renderModulesTab(bundle);

  expect(screen.getByText(/当前为兼容旧配置的自动推断（hydro, electromagnetics）/)).toBeInTheDocument();
  const hydroBox = screen.getByLabelText(/^hydro /) as HTMLInputElement;
  const emBox = screen.getByLabelText(/^electromagnetics /) as HTMLInputElement;
  const viscousBox = screen.getByLabelText(/^viscous_turbulence /) as HTMLInputElement;
  expect(hydroBox.checked).toBe(true);
  expect(hydroBox).toBeDisabled();
  expect(emBox.checked).toBe(true);
  expect(viscousBox.checked).toBe(false);

  await user.click(screen.getByLabelText(/显式配置 \[modules\]/));
  expect(onFileEdits).toHaveBeenCalledWith([
    { file: "case.toml", path: ["modules"], value: { enabled: ["hydro", "electromagnetics"] } },
  ]);
});

it("normalizes boolean-key [modules] tables cleanly when toggled", async () => {
  const user = userEvent.setup();
  const bundle: CaseBundle = {
    files: {
      "case.toml": "backend = { mesh_type = 'structured', device = 'cpu' }\n[modules]\nhydro = true\ndiagnostics_monitors = false\n",
      "hydro.toml": "[physics]\nequations = 'compressible'\n",
    },
  };
  const { onFileEdits } = renderModulesTab(bundle);
  expect(screen.getByLabelText(/^hydro /)).toBeChecked();
  expect(screen.getByLabelText(/^diagnostics_monitors /)).not.toBeChecked();

  await user.click(screen.getByLabelText(/^diagnostics_monitors /));
  expect(onFileEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "case.toml", path: ["modules"], value: { enabled: ["hydro", "diagnostics_monitors"] } },
      expect.objectContaining({ file: "diagnostics_monitors.toml" }),
    ]),
  );
});

it("auto-expands transitive depends_on when enabling resistive_mhd in explicit mode", async () => {
  const user = userEvent.setup();
  const bundle: CaseBundle = {
    files: {
      "case.toml": stringifyCase({
        backend: { mesh_type: "structured", device: "cpu" },
        modules: { enabled: ["hydro"] },
      }),
      "hydro.toml": stringifyCase({ physics: { equations: "compressible" } }),
    },
  };
  const { onFileEdits } = renderModulesTab(bundle);

  await user.click(screen.getByLabelText(/^resistive_mhd /));
  expect(onFileEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      {
        file: "case.toml",
        path: ["modules"],
        value: { enabled: ["hydro", "electromagnetics", "resistive_mhd"] },
      },
      expect.objectContaining({ file: "electromagnetics.toml" }),
      expect.objectContaining({ file: "resistive_mhd.toml" }),
    ]),
  );
});

it("resolves conflicts when enabling relativistic_mhd, syncs RMHD settings, and locks structured-only modules on unstructured", async () => {
  const user = userEvent.setup();
  const structuredBundle: CaseBundle = {
    files: {
      "case.toml": stringifyCase({
        backend: { mesh_type: "structured", device: "cpu" },
        modules: { enabled: ["hydro", "viscous_turbulence", "diagnostics_monitors"] },
      }),
      "viscous_turbulence.toml": stringifyCase({ physics: { viscous: true } }),
    },
  };
  const { onFileEdits, rerender } = renderModulesTab(structuredBundle);

  await user.click(screen.getByLabelText(/^relativistic_mhd /));
  expect(onFileEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "case.toml", path: ["modules"], value: { enabled: ["relativistic_mhd", "diagnostics_monitors"] } },
      expect.objectContaining({ file: "relativistic_mhd.toml", path: ["physics", "equations"], value: "RMHD" }),
      expect.objectContaining({ file: "relativistic_mhd.toml", path: ["numerics", "riemann"], value: "hll" }),
      { file: "case.toml", path: ["structured", "ghost_width"], value: 2 },
    ]),
  );

  const unstructBundle: CaseBundle = {
    files: {
      "case.toml": stringifyCase({ backend: { mesh_type: "unstructured", device: "cpu" } }),
      "hydro.toml": stringifyCase({ physics: { equations: "compressible" } }),
    },
  };
  const parsedU = parseCaseBundle(unstructBundle);
  rerender(
    <CaseEditor
      bundle={unstructBundle}
      document={mergeBundleForView(parsedU.docs)}
      activeSourceFile="case.toml"
      fileErrors={{}}
      sourceError={null}
      section="modules"
      onSectionChange={vi.fn()}
      onActiveSourceFileChange={vi.fn()}
      onFileEdits={onFileEdits}
      onFileSourceChange={vi.fn()}
    />,
  );
  expect(screen.getByLabelText(/^relativistic_mhd /)).toBeDisabled();
  expect(screen.getByLabelText(/^implicit_solver /)).toBeDisabled();
});

it("queries backend solver modules via Tauri IPC when desktop runtime is active", async () => {
  Object.defineProperty(window, "__TAURI_INTERNALS__", { value: {}, configurable: true });
  vi.mocked(invoke).mockResolvedValue({
    ok: true,
    stdout: JSON.stringify({
      schema_version: 1,
      modules: [
        {
          id: "hydro",
          category: "core_fluid",
          display_name: "IPC Hydro Base",
          summary: "Loaded via Tauri query_modules",
          depends_on: [],
          conflicts_with: ["relativistic_mhd"],
          supported_topologies: ["structured", "unstructured"],
          supported_backends: ["cpu", "cuda", "rocm"],
          workspace_key: "",
          config_sections: ["physics.equations"],
        },
      ],
    }),
    stderr: "",
    exitCode: 0,
  });
  renderModulesTab({
    files: {
      "case.toml": stringifyCase({ backend: { mesh_type: "structured", device: "cpu" } }),
      "hydro.toml": stringifyCase({ physics: { equations: "compressible" } }),
    },
  });

  await waitFor(() => expect(invoke).toHaveBeenCalledWith("query_modules"));
  expect(await screen.findByText("IPC Hydro Base")).toBeInTheDocument();
});

it("keeps explicit [modules] non-removable and expands boolean dependencies with normalization button", async () => {
  const user = userEvent.setup();
  const explicitBundle: CaseBundle = {
    files: {
      "case.toml": stringifyCase({
        backend: { mesh_type: "structured", device: "cpu" },
        modules: { enabled: ["hydro"] },
      }),
      "hydro.toml": stringifyCase({ physics: { equations: "compressible" } }),
    },
  };
  const { onFileEdits } = renderModulesTab(explicitBundle);
  const modeToggle = screen.getByLabelText(/显式配置 \[modules\]/) as HTMLInputElement;
  expect(modeToggle).toBeChecked();
  expect(modeToggle).toBeDisabled();
  await user.click(modeToggle);
  expect(onFileEdits).not.toHaveBeenCalled();

  cleanup();
  const boolOnlyBundle: CaseBundle = {
    files: {
      "case.toml": "backend = { mesh_type = 'structured', device = 'cpu' }\n[modules]\nresistive_mhd = true\n",
    },
  };
  const { onFileEdits: edits2 } = renderModulesTab(boolOnlyBundle);
  expect(screen.getByLabelText(/^hydro /)).toBeChecked();
  expect(screen.getByLabelText(/^electromagnetics /)).toBeChecked();
  expect(screen.getByLabelText(/^resistive_mhd /)).toBeChecked();

  await user.click(screen.getByRole("button", { name: "规范化为 enabled 列表" }));
  expect(edits2).toHaveBeenCalledWith(
    expect.arrayContaining([
      {
        file: "case.toml",
        path: ["modules"],
        value: { enabled: ["hydro", "electromagnetics", "resistive_mhd"] },
      },
    ]),
  );

  cleanup();
  const upperBoolBundle: CaseBundle = {
    files: {
      "case.toml": "backend = { mesh_type = 'structured', device = 'cpu' }\n[modules]\nRESISTIVE_MHD = true\n",
    },
  };
  renderModulesTab(upperBoolBundle);
  expect(screen.getByRole("alert").textContent).toContain("RESISTIVE_MHD");

  // R10-M20: disabling electromagnetics clears EM/CT [environment] keys while preserving non-EM keys
  cleanup();
  const emEnvBundle: CaseBundle = {
    files: {
      "case.toml": stringifyCase({
        backend: { mesh_type: "structured", device: "cpu" },
        modules: { enabled: ["hydro", "electromagnetics"] },
        environment: {
          OPENCFD_DEVICE: "cpu",
          OPENCFD_CT_SPLIT_ENERGY_CLOSURE: "true",
          OPENCFD_CT_CARRIER_RATIO_FLOOR: "1e-6",
        },
      }),
      "hydro.toml": stringifyCase({ physics: { equations: "compressible" }, numerics: { order: 7, riemann: "hlld" } }),
      "electromagnetics.toml": stringifyCase({ physics: { equations: "MHD", ct: true } }),
    },
  };
  const { onFileEdits: disableEmEdits } = renderModulesTab(emEnvBundle);
  await user.click(screen.getByLabelText(/^electromagnetics /));
  expect(disableEmEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "case.toml", path: ["environment", "OPENCFD_CT_SPLIT_ENERGY_CLOSURE"], value: undefined },
      { file: "case.toml", path: ["environment", "OPENCFD_CT_CARRIER_RATIO_FLOOR"], value: undefined },
    ]),
  );
  const emSent = disableEmEdits.mock.calls.flatMap((c) => c[0]) as Array<{ path?: string[] }>;
  expect(emSent.some((e) => e.path?.join(".") === "environment.OPENCFD_DEVICE")).toBe(false);
});

it("preserves parked relativistic_mhd.toml order=1 and syncs Cartesian boundaries when enabling RMHD", async () => {
  const user = userEvent.setup();
  const bundle: CaseBundle = {
    files: {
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
      "hydro.toml": stringifyCase({
        physics: { equations: "compressible" },
        numerics: { order: 7, riemann: "hllc" },
      }),
      "relativistic_mhd.toml": stringifyCase({
        physics: { equations: "RMHD", gamma: 5 / 3, ct: true },
        numerics: { order: 1, riemann: "hll", cfl: 0.2, density_floor: 0, pressure_floor: 0 },
      }),
    },
  };
  const { onFileEdits } = renderModulesTab(bundle);
  await user.click(screen.getByLabelText(/^relativistic_mhd /));
  expect(onFileEdits).toHaveBeenCalledWith([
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
});

it("reconciles hydro.toml riemann solver when toggling electromagnetics in the module tree", async () => {
  const user = userEvent.setup();
  const enableEmBundle: CaseBundle = {
    files: {
      "case.toml": stringifyCase({
        backend: { mesh_type: "structured", device: "cpu" },
        modules: { enabled: ["hydro"] },
      }),
      "hydro.toml": stringifyCase({
        physics: { equations: "compressible" },
        numerics: { order: 7, riemann: "hllc" },
      }),
    },
  };
  const { onFileEdits, rerender } = renderModulesTab(enableEmBundle);
  await user.click(screen.getByLabelText(/^electromagnetics /));
  expect(onFileEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "case.toml", path: ["modules"], value: { enabled: ["hydro", "electromagnetics"] } },
      { file: "hydro.toml", path: ["numerics", "riemann"], value: "hlld", ensureContent: expect.any(String) },
    ]),
  );

  onFileEdits.mockClear();
  const disableEmBundle: CaseBundle = {
    files: {
      "case.toml": stringifyCase({
        backend: { mesh_type: "structured", device: "cpu" },
        modules: { enabled: ["hydro", "electromagnetics"] },
      }),
      "hydro.toml": stringifyCase({
        physics: { equations: "compressible" },
        numerics: { order: 7, riemann: "hlld" },
      }),
      "electromagnetics.toml": stringifyCase({ physics: { equations: "MHD", ct: true } }),
    },
  };
  const parsedMhd = parseCaseBundle(disableEmBundle);
  rerender(
    <CaseEditor
      bundle={disableEmBundle}
      document={mergeBundleForView(parsedMhd.docs)}
      activeSourceFile="case.toml"
      fileErrors={{}}
      sourceError={null}
      section="modules"
      onSectionChange={vi.fn()}
      onActiveSourceFileChange={vi.fn()}
      onFileEdits={onFileEdits}
      onFileSourceChange={vi.fn()}
    />,
  );
  await user.click(screen.getByLabelText(/^electromagnetics /));
  expect(onFileEdits).toHaveBeenCalledWith([
    { file: "case.toml", path: ["modules"], value: { enabled: ["hydro"] } },
    { file: "hydro.toml", path: ["numerics", "riemann"], value: "hllc", ensureContent: expect.any(String) },
  ]);
});

it("auto-enables hydro when toggling flow_control_sources on RMHD, cleans CT/hydro/extensions on disable, and requeries on workspace change", async () => {
  const user = userEvent.setup();
  const rmhdBundle: CaseBundle = {
    files: {
      "case.toml": stringifyCase({
        initializer: "RMHDUniform",
        backend: { mesh_type: "structured", device: "cpu" },
        modules: { enabled: ["relativistic_mhd"] },
        structured: { ghost_width: 2, periodic: [true, true, true], block_grid: [2, 1, 1] },
        checkpoint: { enabled: true, directory: "CHK", interval: 100 },
      }),
      "relativistic_mhd.toml": stringifyCase({ physics: { equations: "RMHD", ct: true }, numerics: { order: 2, riemann: "hll" } }),
      "hydro.toml": stringifyCase({ physics: { equations: "RMHD" }, numerics: { order: 2, riemann: "hll" } }),
    },
  };
  const { onFileEdits } = renderModulesTab(rmhdBundle);
  await user.click(screen.getByLabelText(/^flow_control_sources /));
  expect(onFileEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "case.toml", path: ["modules"], value: { enabled: ["hydro", "flow_control_sources"] } },
      { file: "case.toml", path: ["structured", "ghost_width"], value: 4 },
      { file: "case.toml", path: ["structured", "block_grid"], value: undefined },
      { file: "case.toml", path: ["checkpoint"], value: undefined },
      { file: "case.toml", path: ["initializer"], value: "Sod" },
      { file: "hydro.toml", path: ["physics", "equations"], value: "compressible", ensureContent: expect.any(String) },
      { file: "hydro.toml", path: ["numerics", "order"], value: 7, ensureContent: expect.any(String) },
    ]),
  );

  cleanup();
  const emDiagBundle: CaseBundle = {
    files: {
      "case.toml": stringifyCase({
        initializer: "OrszagTang",
        backend: { mesh_type: "structured", device: "cpu" },
        modules: { enabled: ["hydro", "electromagnetics", "diagnostics_monitors"] },
        structured: { extensions: ["custom.jl"] },
      }),
      "hydro.toml": stringifyCase({ physics: { equations: "MHD" }, numerics: { order: 2, riemann: "hlld" } }),
      "electromagnetics.toml": stringifyCase({ physics: { equations: "MHD", ct: true } }),
      "diagnostics_monitors.toml": "[ct_audits]\nct_energy_budget = true\n[ct_capture]\nct_em_flux_capture = true\n",
    },
  };
  const { onFileEdits: emOffEdits } = renderModulesTab(emDiagBundle);
  await user.click(screen.getByLabelText(/^electromagnetics /));
  expect(emOffEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "case.toml", path: ["modules"], value: { enabled: ["hydro", "diagnostics_monitors"] } },
      { file: "hydro.toml", path: ["physics", "equations"], value: "compressible", ensureContent: expect.any(String) },
      { file: "hydro.toml", path: ["numerics", "order"], value: 7, ensureContent: expect.any(String) },
      { file: "case.toml", path: ["initializer"], value: "Sod" },
      { file: "diagnostics_monitors.toml", path: ["ct_audits"], value: {} },
      { file: "diagnostics_monitors.toml", path: ["ct_capture"], value: {} },
    ]),
  );

  const { onFileEdits: diagOffEdits } = renderModulesTab(emDiagBundle);
  await user.click(screen.getAllByLabelText(/^diagnostics_monitors /).at(-1)!);
  expect(diagOffEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "case.toml", path: ["structured", "extensions"], value: undefined },
    ]),
  );

  cleanup();
  Object.defineProperty(window, "__TAURI_INTERNALS__", { value: {}, configurable: true });
  vi.mocked(invoke).mockClear();
  vi.mocked(invoke).mockResolvedValue({
    ok: true,
    stdout: JSON.stringify({
      schema_version: 1,
      modules: [
        {
          id: "hydro",
          category: "core_fluid",
          display_name: "Workspace Hydro",
          summary: "Queried per workspace",
          depends_on: [],
          conflicts_with: ["relativistic_mhd"],
          supported_topologies: ["structured", "unstructured"],
          supported_backends: ["cpu", "cuda", "rocm"],
          workspace_key: "",
          config_sections: [],
        },
      ],
    }),
    stderr: "",
    exitCode: 0,
  });
  const wsDoc = mergeBundleForView(parseCaseBundle(emDiagBundle).docs);
  const { rerender } = render(
    <CaseEditor
      workspace="E:/ws-1"
      bundle={emDiagBundle}
      document={wsDoc}
      activeSourceFile="case.toml"
      fileErrors={{}}
      sourceError={null}
      section="modules"
      onSectionChange={vi.fn()}
      onActiveSourceFileChange={vi.fn()}
      onFileEdits={vi.fn()}
      onFileSourceChange={vi.fn()}
    />,
  );
  await waitFor(() => expect(invoke).toHaveBeenCalledTimes(1));
  rerender(
    <CaseEditor
      workspace="E:/ws-2"
      bundle={emDiagBundle}
      document={wsDoc}
      activeSourceFile="case.toml"
      fileErrors={{}}
      sourceError={null}
      section="modules"
      onSectionChange={vi.fn()}
      onActiveSourceFileChange={vi.fn()}
      onFileEdits={vi.fn()}
      onFileSourceChange={vi.fn()}
    />,
  );
  await waitFor(() => expect(invoke).toHaveBeenCalledTimes(2));
});

it("handles R2-#18/#19/#28/#30 for RMHD diagnostics uncheck, implicit-CT mutual exclusion, CT cleanup, unstructured MHD boundaries, and parked resistivity", async () => {
  const user = userEvent.setup();

  // #18: unchecking diagnostics_monitors in RMHD clears structured.extensions without wiping RMHD parallel config
  const rmhdDiagBundle: CaseBundle = {
    files: {
      "case.toml": stringifyCase({
        initializer: "RMHDAlfven",
        backend: { mesh_type: "structured", device: "cpu" },
        modules: { enabled: ["relativistic_mhd", "diagnostics_monitors"] },
        parallel: { enabled: true, partitioner: "auto" },
        structured: { ghost_width: 2, periodic: [true, true, true], extensions: ["hook.jl"] },
      }),
      "relativistic_mhd.toml": stringifyCase({ physics: { equations: "RMHD", ct: true }, numerics: { order: 2, riemann: "hll" } }),
    },
  };
  const { onFileEdits: rmhdDiagOff } = renderModulesTab(rmhdDiagBundle);
  await user.click(screen.getByLabelText(/^diagnostics_monitors /));
  expect(rmhdDiagOff).toHaveBeenCalledWith([
    { file: "case.toml", path: ["modules"], value: { enabled: ["relativistic_mhd"] } },
    { file: "case.toml", path: ["structured", "extensions"], value: undefined },
  ]);

  cleanup();
  // #19: enabling implicit_solver alongside CT automatically disables CT & cleans CT-only parameters;
  // disabling electromagnetics cleans CT-only parameters;
  // #30: re-enabling parked resistive_mhd with resistivity=0 restores 1e-3
  const mhdImplicitBundle: CaseBundle = {
    files: {
      "case.toml": stringifyCase({
        backend: { mesh_type: "structured", device: "cpu" },
        modules: { enabled: ["hydro", "electromagnetics"] },
        structured: {
          parameters: {
            ct_first_order_flux_correction: true,
            ct_resistive_integrator: "rkl2_strang",
            ct_resistive_internal_energy_ledger: true,
            reconstruction: "primitive",
          },
        },
      }),
      "hydro.toml": stringifyCase({ physics: { equations: "compressible" }, numerics: { order: 7, riemann: "hlld" } }),
      "electromagnetics.toml": stringifyCase({ physics: { equations: "MHD", ct: true } }),
      "resistive_mhd.toml": stringifyCase({ physics: { resistive: false, resistivity: 0 } }),
    },
  };
  const { onFileEdits: impEdits } = renderModulesTab(mhdImplicitBundle);
  await user.click(screen.getByLabelText(/^implicit_solver /));
  expect(impEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "case.toml", path: ["modules"], value: { enabled: ["hydro", "electromagnetics", "implicit_solver"] } },
      { file: "electromagnetics.toml", path: ["physics", "ct"], value: false, ensureContent: expect.any(String) },
      { file: "case.toml", path: ["structured", "parameters", "ct_first_order_flux_correction"], value: undefined },
      { file: "case.toml", path: ["structured", "parameters", "ct_resistive_integrator"], value: "explicit" },
      { file: "case.toml", path: ["structured", "parameters", "ct_resistive_internal_energy_ledger"], value: undefined },
      { file: "case.toml", path: ["structured", "parameters", "reconstruction"], value: "conservative" },
    ]),
  );

  impEdits.mockClear();
  await user.click(screen.getByLabelText(/^electromagnetics /));
  expect(impEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "case.toml", path: ["modules"], value: { enabled: ["hydro"] } },
      { file: "case.toml", path: ["structured", "parameters", "ct_first_order_flux_correction"], value: undefined },
      { file: "case.toml", path: ["structured", "parameters", "reconstruction"], value: "conservative" },
    ]),
  );

  impEdits.mockClear();
  await user.click(screen.getByLabelText(/^resistive_mhd /));
  expect(impEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "resistive_mhd.toml", path: ["physics", "resistive"], value: true, ensureContent: expect.any(String) },
      { file: "resistive_mhd.toml", path: ["physics", "resistivity"], value: 1e-3, ensureContent: expect.any(String) },
    ]),
  );

  cleanup();
  // #28: enabling electromagnetics on unstructured sanitizes incompatible Cartesian boundaries
  const unstructBundle: CaseBundle = {
    files: {
      "case.toml": stringifyCase({
        backend: { mesh_type: "unstructured", device: "cpu" },
        modules: { enabled: ["hydro"] },
        mesh: {
          kind: "cartesian",
          boundaries: {
            xlo: "slip_wall",
            xhi: "no_slip_wall",
            ylo: "periodic",
            yhi: "periodic",
            zlo: "zero_gradient",
            zhi: "zero_gradient",
          },
        },
      }),
      "hydro.toml": stringifyCase({ physics: { equations: "compressible" }, numerics: { order: 2, riemann: "rusanov" } }),
    },
  };
  const { onFileEdits: uMhdEdits } = renderModulesTab(unstructBundle);
  await user.click(screen.getByLabelText(/^electromagnetics /));
  expect(uMhdEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "case.toml", path: ["mesh", "boundaries", "xlo"], value: "zero_gradient" },
      { file: "case.toml", path: ["mesh", "boundaries", "xhi"], value: "zero_gradient" },
    ]),
  );
});

it("handles R4 Decision 1 parked-file preservation and Medium #15 cross-module guards", async () => {
  const user = userEvent.setup();

  // Decision 1 (High #20): disabling resistive_mhd never mutates parked resistive_mhd.toml
  const resDisableBundle: CaseBundle = {
    files: {
      "case.toml": stringifyCase({
        backend: { mesh_type: "structured", device: "cpu" },
        modules: { enabled: ["hydro", "electromagnetics", "resistive_mhd"] },
        structured: { parameters: { ct_resistive_integrator: "rkl2_strang" } },
      }),
      "electromagnetics.toml": stringifyCase({ physics: { equations: "MHD", ct: true } }),
      "resistive_mhd.toml": stringifyCase({
        physics: { resistive: true, resistivity: 1e-3 },
        structured: { parameters: { ct_resistive_integrator: "rkl2_strang", ct_resistive_internal_energy_ledger: true } },
      }),
    },
  };
  const { onFileEdits: resOffEdits } = renderModulesTab(resDisableBundle);
  await user.click(screen.getByLabelText(/^resistive_mhd /));
  const edits = resOffEdits.mock.calls[0][0] as Array<{ file: string; path?: string[]; value?: unknown }>;
  expect(edits.some((e) => e.file === "resistive_mhd.toml")).toBe(false);
  expect(edits).toEqual(
    expect.arrayContaining([
      { file: "case.toml", path: ["modules"], value: { enabled: ["hydro", "electromagnetics"] } },
      { file: "case.toml", path: ["structured", "parameters", "ct_resistive_integrator"], value: "explicit" },
    ]),
  );

  cleanup();
  // Disabling viscous_turbulence switches PipeFlow -> Sod and clears forcing_mode without mutating parked viscous_turbulence.toml
  const pipeBundle: CaseBundle = {
    files: {
      "case.toml": stringifyCase({
        initializer: "PipeFlow",
        backend: { mesh_type: "structured", device: "cpu" },
        modules: { enabled: ["hydro", "viscous_turbulence", "flow_control_sources"] },
        structured: { parameters: { flow_forcing: true, forcing_mode: 2 } },
      }),
      "viscous_turbulence.toml": stringifyCase({ physics: { viscous: true, prandtl: 0.72 } }),
      "flow_control_sources.toml": stringifyCase({ structured: { parameters: { flow_forcing: true } } }),
    },
  };
  const { onFileEdits: viscOffEdits } = renderModulesTab(pipeBundle);
  await user.click(screen.getByLabelText(/^viscous_turbulence /));
  const vEdits = viscOffEdits.mock.calls[0][0] as Array<{ file: string; path?: string[]; value?: unknown }>;
  expect(vEdits.some((e) => e.file === "viscous_turbulence.toml")).toBe(false);
  expect(vEdits).toEqual(
    expect.arrayContaining([
      { file: "case.toml", path: ["initializer"], value: "Sod" },
      { file: "case.toml", path: ["structured", "parameters", "forcing_mode"], value: undefined },
    ]),
  );

  cleanup();
  // R5 M3: enabling electromagnetics in ModuleTreePanel reconciles LTS & ghost_width=6 for ct_emf_scheme=7
  const modCtEnableBundle: CaseBundle = {
    files: {
      "case.toml": stringifyCase({
        backend: { mesh_type: "structured", device: "cpu" },
        modules: { enabled: ["hydro"] },
        structured: { ghost_width: 4, parameters: { LTS: true, ct_emf_scheme: 7 } },
      }),
      "hydro.toml": stringifyCase({ physics: { equations: "compressible" } }),
    },
  };
  const { onFileEdits: modCtEdits } = renderModulesTab(modCtEnableBundle);
  await user.click(screen.getByLabelText(/^electromagnetics /));
  expect(modCtEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "case.toml", path: ["structured", "parameters", "LTS"], value: false },
      { file: "case.toml", path: ["structured", "ghost_width"], value: 6 },
    ]),
  );

  cleanup();
  // Enabling implicit_solver clears LTS
  const impLtsBundle: CaseBundle = {
    files: {
      "case.toml": stringifyCase({
        backend: { mesh_type: "structured", device: "cpu" },
        modules: { enabled: ["hydro"] },
        structured: { parameters: { LTS: true } },
      }),
      "hydro.toml": stringifyCase({ physics: { equations: "compressible" } }),
    },
  };
  const { onFileEdits: impOnEdits } = renderModulesTab(impLtsBundle);
  await user.click(screen.getByLabelText(/^implicit_solver /));
  expect(impOnEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "case.toml", path: ["structured", "parameters", "LTS"], value: false },
    ]),
  );

  cleanup();
  // Phase D: disabling flow_control_sources resets MHDHIT -> OrszagTang; enabling implicit_solver on MHD clears ct_em_final_write_report
  const fcOffBundle: CaseBundle = {
    files: {
      "case.toml": stringifyCase({
        initializer: "MHDHIT",
        backend: { mesh_type: "structured", device: "cpu" },
        modules: { enabled: ["hydro", "electromagnetics", "flow_control_sources"] },
        structured: { parameters: { sponge_sigma_max: 1.5 } },
      }),
    },
  };
  const { onFileEdits: fcOffEdits } = renderModulesTab(fcOffBundle);
  await user.click(screen.getByLabelText(/^flow_control_sources /));
  expect(fcOffEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "case.toml", path: ["initializer"], value: "OrszagTang" },
      { file: "case.toml", path: ["structured", "parameters", "sponge_sigma_max"], value: undefined },
    ]),
  );

  cleanup();
  const impMhdFinalRepBundle: CaseBundle = {
    files: {
      "case.toml": stringifyCase({
        backend: { mesh_type: "structured", device: "cpu" },
        modules: { enabled: ["hydro", "electromagnetics", "diagnostics_monitors"] },
        structured: { parameters: { ct_em_final_write_report: true } },
        environment: { OPENCFD_CT_EM_FINAL_WRITE_REPORT: "true" },
      }),
      "electromagnetics.toml": stringifyCase({ physics: { equations: "MHD", ct: false } }),
      "diagnostics_monitors.toml": stringifyCase({ ct_capture: { ct_em_final_write_report: true } }),
    },
  };
  const { onFileEdits: impFinalEdits } = renderModulesTab(impMhdFinalRepBundle);
  await user.click(screen.getByLabelText(/^implicit_solver /));
  expect(impFinalEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "diagnostics_monitors.toml", path: ["ct_capture", "ct_em_final_write_report"], value: undefined },
      { file: "case.toml", path: ["structured", "parameters", "ct_em_final_write_report"], value: undefined },
      { file: "case.toml", path: ["environment", "OPENCFD_CT_EM_FINAL_WRITE_REPORT"], value: undefined },
    ]),
  );
});

it("handles R6 #12/#29: avoids re-creating diagnostics_monitors.toml when disabling CT while inactive, and cleans resistive keys using updated activeModules", async () => {
  const user = userEvent.setup();

  // #12: diagnostics_monitors is NOT enabled, disabling electromagnetics must not emit diagnostics_monitors.toml edits
  const noDiagBundle: CaseBundle = {
    files: {
      "case.toml": stringifyCase({
        backend: { mesh_type: "structured", device: "cpu" },
        mesh: { kind: "cartesian", cells: [16, 16, 1] },
        modules: { enabled: ["hydro", "electromagnetics"] },
      }),
      "hydro.toml": stringifyCase({ physics: { equations: "MHD" } }),
      "electromagnetics.toml": stringifyCase({ physics: { ct: true } }),
    },
  };
  const { onFileEdits: noDiagEdits } = renderModulesTab(noDiagBundle);
  await user.click(screen.getByLabelText(/^electromagnetics /));
  const emittedNoDiag = noDiagEdits.mock.calls.flatMap((call) => call[0]);
  expect(emittedNoDiag.some((e: { file: string }) => e.file === "diagnostics_monitors.toml")).toBe(false);

  // #29: disabling electromagnetics while resistive_mhd was enabled cleans up parked/active resistive params cleanly
  cleanup();
  const resWithEmBundle: CaseBundle = {
    files: {
      "case.toml": stringifyCase({
        backend: { mesh_type: "structured", device: "cpu" },
        mesh: { kind: "cartesian", cells: [16, 16, 1] },
        modules: { enabled: ["hydro", "electromagnetics", "resistive_mhd"] },
        structured: { parameters: { ct_resistive_integrator: "rkl2", ct_rkl2_safety: 0.5 } },
      }),
      "hydro.toml": stringifyCase({ physics: { equations: "MHD" } }),
      "electromagnetics.toml": stringifyCase({ physics: { ct: true } }),
      "resistive_mhd.toml": stringifyCase({ physics: { resistive: true } }),
    },
  };
  const { onFileEdits: resEmEdits } = renderModulesTab(resWithEmBundle);
  await user.click(screen.getByLabelText(/^electromagnetics /));
  expect(resEmEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "case.toml", path: ["structured", "parameters", "ct_resistive_integrator"], value: "explicit" },
      { file: "case.toml", path: ["structured", "parameters", "ct_rkl2_safety"], value: undefined },
    ]),
  );

  // Also test exact #29 trigger: enabling resistive_mhd when resistive_mhd.toml is absent and parked electromagnetics.toml has ct=false
  cleanup();
  const enableResParkedCtOff: CaseBundle = {
    files: {
      "case.toml": stringifyCase({
        backend: { mesh_type: "structured", device: "cpu" },
        mesh: { kind: "cartesian", cells: [16, 16, 1] },
        modules: { enabled: ["hydro"] },
        structured: { parameters: { ct_resistive_integrator: "rkl2", ct_rkl2_safety: 0.5 } },
      }),
      "hydro.toml": stringifyCase({ physics: { equations: "compressible" } }),
      "electromagnetics.toml": stringifyCase({ physics: { ct: false } }),
    },
  };
  const { onFileEdits: enableResEdits } = renderModulesTab(enableResParkedCtOff);
  await user.click(screen.getByLabelText(/^resistive_mhd /));
  expect(enableResEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "case.toml", path: ["structured", "parameters", "ct_resistive_integrator"], value: "explicit" },
    ]),
  );
});

it("covers Stage 4 ModuleTreePanel fixes: FlatPlate viscous off (#4), contradictory [modules] normalization (#8), pure hydro implicit final_write_report (#14), and implicit KEP riemann (#21e)", async () => {
  const user = userEvent.setup();

  // Bug #4: disabling viscous_turbulence switches FlatPlate -> Sod
  const flatPlateBundle: CaseBundle = {
    files: {
      "case.toml": stringifyCase({
        initializer: "FlatPlate",
        backend: { mesh_type: "structured", device: "cpu" },
        modules: { enabled: ["hydro", "viscous_turbulence"] },
      }),
      "viscous_turbulence.toml": stringifyCase({ physics: { viscous: true }, structured: { parameters: { C_s: 1.0 } } }),
    },
  };
  const { onFileEdits: flatOffEdits } = renderModulesTab(flatPlateBundle);
  await user.click(screen.getByLabelText(/^viscous_turbulence /));
  expect(flatOffEdits).toHaveBeenCalledWith(
    expect.arrayContaining([{ file: "case.toml", path: ["initializer"], value: "Sod" }]),
  );

  // Bug #8: contradictory boolean [modules] displays alert and normalizing closes dependencies
  cleanup();
  const badBoolBundle: CaseBundle = {
    files: {
      "case.toml": "backend = { mesh_type = 'structured', device = 'cpu' }\n[modules]\nresistive_mhd = true\nelectromagnetics = false\n",
    },
  };
  const { onFileEdits: normEdits } = renderModulesTab(badBoolBundle);
  expect(screen.getByRole("alert")).toHaveTextContent("electromagnetics");
  await user.click(screen.getByRole("button", { name: "规范化为 enabled 列表" }));
  expect(normEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      {
        file: "case.toml",
        path: ["modules"],
        value: { enabled: ["hydro", "electromagnetics", "resistive_mhd"] },
      },
    ]),
  );

  // Bug #14: enabling implicit_solver on pure hydro cleans ct_em_final_write_report & env
  cleanup();
  const pureHydroFinalRep: CaseBundle = {
    files: {
      "case.toml": stringifyCase({
        backend: { mesh_type: "structured", device: "cpu" },
        modules: { enabled: ["hydro", "diagnostics_monitors"] },
        structured: { parameters: { ct_em_final_write_report: true } },
        environment: { OPENCFD_CT_EM_FINAL_WRITE_REPORT: "1" },
      }),
      "hydro.toml": stringifyCase({ physics: { equations: "compressible" }, numerics: { order: 7, riemann: "hllc" } }),
      "diagnostics_monitors.toml": stringifyCase({ ct_capture: { ct_em_final_write_report: true } }),
    },
  };
  const { onFileEdits: hydroImpEdits } = renderModulesTab(pureHydroFinalRep);
  await user.click(screen.getByLabelText(/^implicit_solver /));
  expect(hydroImpEdits).toHaveBeenCalledWith(
    expect.arrayContaining([
      { file: "diagnostics_monitors.toml", path: ["ct_capture", "ct_em_final_write_report"], value: undefined },
      { file: "case.toml", path: ["structured", "parameters", "ct_em_final_write_report"], value: undefined },
      { file: "case.toml", path: ["environment", "OPENCFD_CT_EM_FINAL_WRITE_REPORT"], value: undefined },
    ]),
  );

  // Low #21e: enabling implicit_solver alongside MHD with riemann=kep & reconstruction=eigen does NOT overwrite riemann to hlld
  cleanup();
  const mhdKepEigen: CaseBundle = {
    files: {
      "case.toml": stringifyCase({
        backend: { mesh_type: "structured", device: "cpu" },
        modules: { enabled: ["hydro", "electromagnetics"] },
        structured: { parameters: { reconstruction: "eigen" } },
      }),
      "hydro.toml": stringifyCase({ physics: { equations: "compressible" }, numerics: { order: 7, riemann: "kep" } }),
      "electromagnetics.toml": stringifyCase({ physics: { equations: "MHD", ct: true } }),
    },
  };
  const { onFileEdits: kepEdits } = renderModulesTab(mhdKepEigen);
  await user.click(screen.getByLabelText(/^implicit_solver /));
  const emitted = kepEdits.mock.calls.flatMap((call) => call[0]) as Array<{ file: string; path?: string[]; value?: unknown }>;
  expect(emitted.some((e) => e.file === "hydro.toml" && e.path?.join(".") === "numerics.riemann" && e.value === "hlld")).toBe(false);
});
