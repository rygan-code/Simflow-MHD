import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import { open } from "@tauri-apps/plugin-dialog";
import type {
  CaseBundle,
  CaseDocument,
  CaseFile,
  CommandResult,
  EnvironmentStatus,
  ResultFile,
  RunOutputEvent,
  RunSnapshot,
  SolverModuleInfo,
} from "../types";
import {
  DIAGNOSTIC_ENV_BOOL_KEYS,
  DIAGNOSTIC_ENV_FILE_KEYS,
  DIAGNOSTIC_ENV_TO_PARAM,
  DIAGNOSTICS_PASSIVE_PARAMS,
  DIAGNOSTICS_SUBSECTIONS,
  MODULE_DEPENDENCIES,
  isActiveDiagnosticValue,
  isEmEnvRequested,
  isInertDisabledModuleParameter,
  isTruthyEnvValue,
  normalizeCaseName,
  parameterHomeModule,
  parseCaseSource,
} from "./caseConfig";
import { SOLVER_MODULE_CATALOG } from "./desktopContract";
import { mockBundles, mockCases, mockEnvironment, mockResults } from "./mockData";

type OutputHandler = (event: RunOutputEvent) => void;
type StatusHandler = (status: RunSnapshot) => void;

const outputHandlers = new Set<OutputHandler>();
const statusHandlers = new Set<StatusHandler>();
let mockRunning = false;
let mockTimer: number | null = null;
let mockRunId = 0;

export function isDesktopRuntime(): boolean {
  return "__TAURI_INTERNALS__" in window;
}

export async function workspaceStatus(): Promise<EnvironmentStatus> {
  return isDesktopRuntime()
    ? invoke<EnvironmentStatus>("workspace_status")
    : mockEnvironment;
}

export async function chooseWorkspace(): Promise<EnvironmentStatus | null> {
  if (!isDesktopRuntime()) return mockEnvironment;
  const selected = await open({ directory: true, multiple: false });
  return typeof selected === "string"
    ? invoke<EnvironmentStatus>("set_workspace", { path: selected })
    : null;
}

export async function listCases(): Promise<CaseFile[]> {
  return isDesktopRuntime() ? invoke<CaseFile[]>("list_cases") : [...mockCases];
}

export async function readCase(fileName: string): Promise<CaseBundle> {
  if (isDesktopRuntime()) return invoke<CaseBundle>("read_case", { fileName });
  const existing = mockBundles.get(fileName);
  return existing ? { files: { ...existing.files } } : { files: { "case.toml": "" } };
}

export async function createCase(fileName: string, bundle: CaseBundle): Promise<CaseFile> {
  if (isDesktopRuntime()) return invoke<CaseFile>("create_case", { fileName, bundle });
  if (mockBundles.has(fileName) || mockCases.some((item) => item.fileName === fileName)) {
    throw new Error(`Case already exists: ${fileName}`);
  }
  return saveCase(fileName, bundle);
}

export async function saveCase(fileName: string, bundle: CaseBundle): Promise<CaseFile> {
  if (isDesktopRuntime()) {
    return invoke<CaseFile>("save_case", { fileName, bundle });
  }
  const stem = normalizeCaseName(fileName);
  mockBundles.set(stem, { files: { ...bundle.files } });
  const existing = mockCases.find((item) => item.fileName === stem || item.fileName === fileName);
  if (existing) return existing;
  const created = {
    name: stem,
    fileName: stem,
    relativePath: `config/cases/${stem}`,
    modified: Math.floor(Date.now() / 1000),
  };
  mockCases.push(created);
  return created;
}

export async function validateCase(bundle: CaseBundle): Promise<CommandResult> {
  if (isDesktopRuntime()) return invoke<CommandResult>("validate_case", { bundle });
  await delay(260);
  const master = bundle.files["case.toml"] ?? "";
  let ok = false;
  let errorMessage = "ArgumentError: missing required backend or time section";
  try {
    const parsed = parseCaseSource(master);
    ok = !!parsed.backend && !!parsed.time;
  } catch (error) {
    errorMessage = String(error);
  }
  return {
    ok,
    stdout: ok ? "CASE_CONFIG_VALID name=browser_preview mode=native device=cpu" : "",
    stderr: ok ? "" : errorMessage,
    exitCode: ok ? 0 : 1,
  };
}

export const FALLBACK_SOLVER_MODULES: SolverModuleInfo[] = SOLVER_MODULE_CATALOG.map((spec) =>
  structuredClone(spec),
);

export async function algorithmCapabilities(): Promise<CommandResult> {
  if (!isDesktopRuntime()) {
    throw new Error("浏览器预览未执行 Julia 能力查询；请在桌面连接工作区读取。");
  }
  return invoke<CommandResult>("algorithm_capabilities");
}

export async function queryModules(): Promise<SolverModuleInfo[]> {
  if (!isDesktopRuntime()) {
    return FALLBACK_SOLVER_MODULES;
  }
  const result = await invoke<CommandResult>("query_modules");
  if (!result.ok) {
    throw new Error(result.stderr || "求解器模块目录查询失败");
  }
  const parsed = JSON.parse(result.stdout) as { modules?: SolverModuleInfo[] };
  return parsed.modules && parsed.modules.length > 0 ? parsed.modules : FALLBACK_SOLVER_MODULES;
}

const CT_DIAGNOSTIC_KEY_SET = new Set<string>(
  DIAGNOSTICS_SUBSECTIONS.filter(([sec]) => sec === "ct_audits" || sec === "ct_capture").flatMap(
    ([, keys]) => [...keys],
  ),
);

const DIAGNOSTIC_TRIGGER_KEY_SET = new Set<string>(
  DIAGNOSTICS_SUBSECTIONS.flatMap(([, keys]) => [...keys]).filter((k) => !DIAGNOSTICS_PASSIVE_PARAMS.has(k)),
);

export function inferCaseModules(doc: CaseDocument): string[] {
  const eq = String(doc.physics?.equations ?? "compressible").toUpperCase();
  const params = (doc.structured?.parameters ?? {}) as Record<string, unknown>;
  const envMap = (doc.environment ?? {}) as Record<string, unknown>;
  const extensions = Array.isArray(doc.structured?.extensions) ? doc.structured!.extensions : [];
  const meshType = doc.backend?.mesh_type ?? "unstructured";
  const initializer = doc.initializer ?? "";
  const active = new Set<string>();
  const hasDiagBoolEnv = DIAGNOSTIC_ENV_BOOL_KEYS.some((key) => {
    const paramKey = DIAGNOSTIC_ENV_TO_PARAM[key];
    if (paramKey && params[paramKey] === false) return false;
    return isTruthyEnvValue(envMap[key]);
  });
  const hasDiagFileEnv = DIAGNOSTIC_ENV_FILE_KEYS.some(
    (key) => typeof envMap[key] === "string" && String(envMap[key]).trim().length > 0,
  );
  const hasDiagParam = Object.entries(params).some(
    ([key, val]) => DIAGNOSTIC_TRIGGER_KEY_SET.has(key) && isActiveDiagnosticValue(key, val),
  );
  const hasDiagRequested =
    extensions.length > 0 ||
    hasDiagParam ||
    hasDiagBoolEnv ||
    hasDiagFileEnv;
  if (eq === "RMHD") {
    active.add("relativistic_mhd");
    if (hasDiagRequested) active.add("diagnostics_monitors");
  } else {
    active.add("hydro");
    if (doc.physics?.viscous) active.add("viscous_turbulence");
    const hasCtDiagParam = Object.entries(params).some(
      ([key, val]) => CT_DIAGNOSTIC_KEY_SET.has(key) && isActiveDiagnosticValue(key, val),
    );
    if (eq === "MHD" || doc.physics?.ct || hasCtDiagParam || isEmEnvRequested(envMap, params)) {
      active.add("electromagnetics");
    }
    if (doc.physics?.resistive) {
      active.add("electromagnetics");
      active.add("resistive_mhd");
    }
    if (params.implicit === true) {
      active.add("implicit_solver");
    }
    if (
      params.flow_forcing === true ||
      params.trip_forcing === true ||
      params.fringe_enabled === true ||
      params.diffrot_enabled === true ||
      params.rotating_frame_enabled === true ||
      params.outlet_sponge === true ||
      (typeof params.outlet_bc === "string" &&
        params.outlet_bc.trim().toLowerCase() === "nscbc" &&
        params.outlet_sponge !== false) ||
      params.cebl_forcing === true ||
      (typeof params.hit_forcing_A === "number" && params.hit_forcing_A !== 0) ||
      (meshType === "structured" && (initializer === "HIT" || initializer === "MHDHIT"))
    ) {
      active.add("flow_control_sources");
    }
    if (hasDiagRequested) {
      active.add("diagnostics_monitors");
    }
    for (const [sym, val] of Object.entries(params)) {
      const owner = parameterHomeModule(sym);
      if (!owner || owner === "hydro" || owner === "diagnostics_monitors" || owner === "relativistic_mhd") continue;
      if (!isInertDisabledModuleParameter(owner, sym, val)) {
        active.add(owner);
      }
    }
    const queue = Array.from(active);
    while (queue.length > 0) {
      const modId = queue.shift()!;
      for (const dep of MODULE_DEPENDENCIES[modId] ?? []) {
        if (!active.has(dep)) {
          active.add(dep);
          queue.push(dep);
        }
      }
    }
  }
  return FALLBACK_SOLVER_MODULES.map((m) => m.id).filter((id) => active.has(id));
}

export async function startRun(
  fileName: string,
  mpiRanks: number,
  juliaThreads: number,
): Promise<RunSnapshot> {
  if (isDesktopRuntime()) {
    return invoke<RunSnapshot>("start_run", { fileName, mpiRanks, juliaThreads });
  }
  if (mockRunning) throw new Error("a solver process is already running");
  mockRunning = true;
  mockRunId += 1;
  const runId = mockRunId;
  const startedAt = Math.floor(Date.now() / 1000);
  const snapshot: RunSnapshot = {
    running: true,
    stopping: false,
    runId,
    pid: 24816,
    caseName: normalizeCaseName(fileName),
    startedAt,
    exitCode: null,
  };
  statusHandlers.forEach((handler) => handler(snapshot));
  runMockSequence(snapshot);
  return snapshot;
}

export async function stopRun(): Promise<RunSnapshot> {
  if (isDesktopRuntime()) return invoke<RunSnapshot>("stop_run");
  const runId = mockRunId;
  finishMockRun(-1);
  return { running: false, stopping: false, runId, pid: 24816, caseName: null, startedAt: null, exitCode: -1 };
}

export async function runStatus(): Promise<RunSnapshot> {
  if (isDesktopRuntime()) return invoke<RunSnapshot>("run_status");
  return {
    running: mockRunning,
    stopping: false,
    runId: mockRunning ? mockRunId : null,
    pid: mockRunning ? 24816 : null,
    caseName: mockRunning ? "unstructured_smoke" : null,
    startedAt: null,
    exitCode: null,
  };
}

export async function listResults(fileName?: string): Promise<ResultFile[]> {
  return isDesktopRuntime() ? invoke<ResultFile[]>("list_results", { fileName }) : mockResults;
}

export async function openResult(relativePath: string, application: string): Promise<void> {
  if (isDesktopRuntime()) {
    await invoke("open_result", { relativePath, application });
  }
}

export async function onRunOutput(handler: OutputHandler): Promise<UnlistenFn> {
  if (isDesktopRuntime()) {
    return listen<RunOutputEvent>("run-output", (event) => handler(event.payload));
  }
  outputHandlers.add(handler);
  return () => outputHandlers.delete(handler);
}

export async function onRunStatus(handler: StatusHandler): Promise<UnlistenFn> {
  if (isDesktopRuntime()) {
    return listen<RunSnapshot>("run-status", (event) => handler(event.payload));
  }
  statusHandlers.add(handler);
  return () => statusHandlers.delete(handler);
}

function runMockSequence(snapshot: RunSnapshot): void {
  const lines = [
    "CASE_DEVICE requested=cuda effective=cuda",
    "[ Info: Initializing unstructured solver: test_case=Sod, order=2",
    "Step 1: t=0.000125, ρ_avg=0.562500, p_avg=0.550000",
    "Step 8: t=0.001000, ρ_avg=0.562500, p_avg=0.549998",
    "Step 16: t=0.002000, ρ_avg=0.562500, p_avg=0.549996",
    `CASE_STOP name=${snapshot.caseName} stop_reason=max_steps reached_final_time=false accepted_steps=16 accepted_time=0.002 last_dt=0.000125`,
  ];
  let index = 0;
  mockTimer = window.setInterval(() => {
    const line = lines[index++];
    outputHandlers.forEach((handler) =>
      handler({
        runId: snapshot.runId ?? undefined,
        stream: "stdout",
        line,
        timestamp: Math.floor(Date.now() / 1000),
      }),
    );
    if (index === lines.length) finishMockRun(0);
  }, 420);
}

function finishMockRun(exitCode: number): void {
  if (mockTimer !== null) window.clearInterval(mockTimer);
  mockTimer = null;
  mockRunning = false;
  statusHandlers.forEach((handler) =>
    handler({ running: false, stopping: false, runId: mockRunId, pid: 24816, caseName: null, startedAt: null, exitCode }),
  );
}

function delay(milliseconds: number): Promise<void> {
  return new Promise((resolve) => window.setTimeout(resolve, milliseconds));
}
