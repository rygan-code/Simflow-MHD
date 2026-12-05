import type { CaseBundle, CaseDocument, FileFieldEdit } from "../../types";
import { CASE_MASTER_FILE, RIEMANN_SOLVERS, RMHD_PARAMETER_KEYS } from "../desktopContract";
import {
  isCheckpointRequested,
  isModuleFileActive,
  isPlainRecord,
  parseBundleFileDoc,
} from "./bundle";
import { buildClearDiagnosticsEdits } from "./diagnostics";
import { defaultModuleFileContent } from "./templates";

const EXTRA_CT_ONLY_BOOL_KEYS = [
  "ct_first_order_flux_correction",
  "ct_resistive_internal_energy_ledger",
  "ct_face_p2a_adaptive",
  "ct_troubled_state_enabled",
  "ct_troubled_face_reconstruction_enabled",
  "ct_troubled_face_p2a_enabled",
  "ct_troubled_edge_emf_enabled",
] as const;

export function buildDisableCtEdits(
  bundle: CaseBundle | null | undefined,
  options?: { clearCtDiagnostics?: boolean; activeModules?: readonly string[] },
): FileFieldEdit[] {
  const edits: FileFieldEdit[] = [];
  const masterDoc = parseBundleFileDoc(bundle, CASE_MASTER_FILE);
  const isStructuredCase = (masterDoc.backend?.mesh_type ?? "unstructured") === "structured";
  let effectiveGhostWidth: unknown = undefined;
  for (const file of [CASE_MASTER_FILE, "hydro.toml", "electromagnetics.toml", "resistive_mhd.toml"]) {
    if (!isModuleFileActive(file, options?.activeModules)) continue;
    if (bundle?.files[file] === undefined) continue;
    const doc = parseBundleFileDoc(bundle, file);
    if (doc.structured?.ghost_width !== undefined) {
      effectiveGhostWidth = doc.structured.ghost_width;
    }
    const params = doc.structured?.parameters;
    if (!isPlainRecord(params)) continue;
    for (const key of EXTRA_CT_ONLY_BOOL_KEYS) {
      if (params[key] === true) {
        edits.push({ file, path: ["structured", "parameters", key], value: undefined });
      }
    }
    if (params.ct_resistive_integrator !== undefined && String(params.ct_resistive_integrator) !== "explicit") {
      edits.push({ file, path: ["structured", "parameters", "ct_resistive_integrator"], value: "explicit" });
    }
    if (params.reconstruction === "primitive") {
      edits.push({ file, path: ["structured", "parameters", "reconstruction"], value: "conservative" });
    }
  }
  if (isStructuredCase && effectiveGhostWidth !== undefined && Number(effectiveGhostWidth) < 4) {
    edits.push({ file: CASE_MASTER_FILE, path: ["structured", "ghost_width"], value: 4 });
  }
  if (options?.clearCtDiagnostics) {
    edits.push(...buildClearDiagnosticsEdits(bundle, "ct_only"));
  }
  return edits;
}

export function buildEnableCtReconciliationEdits(
  bundle: CaseBundle | null | undefined,
  document: CaseDocument | null | undefined,
  activeModules: readonly string[],
  meshType: string,
  options?: { forceCt?: boolean },
): { edits: FileFieldEdit[]; notices: string[] } {
  if (meshType !== "structured") {
    return { edits: [], notices: [] };
  }
  const emDoc = parseBundleFileDoc(bundle, "electromagnetics.toml");
  const ctEnabled =
    options?.forceCt === true ||
    (activeModules.includes("electromagnetics") &&
      !activeModules.includes("implicit_solver") &&
      (bundle?.files["electromagnetics.toml"] === undefined || emDoc.physics?.ct !== false));
  if (!ctEnabled) {
    return { edits: [], notices: [] };
  }
  const edits: FileFieldEdit[] = [];
  const notices: string[] = [];
  let clearedLts = false;
  for (const file of [CASE_MASTER_FILE, "hydro.toml"]) {
    if (!isModuleFileActive(file, activeModules)) continue;
    if (bundle?.files[file] === undefined) continue;
    const doc = parseBundleFileDoc(bundle, file);
    const params = doc.structured?.parameters;
    if (isPlainRecord(params) && params.LTS === true) {
      edits.push({ file, path: ["structured", "parameters", "LTS"], value: false });
      clearedLts = true;
    }
  }
  if (!clearedLts && isPlainRecord(document?.structured?.parameters) && document.structured.parameters.LTS === true) {
    edits.push({ file: CASE_MASTER_FILE, path: ["structured", "parameters", "LTS"], value: false });
    clearedLts = true;
  }
  if (clearedLts) {
    notices.push("启用 CT 后已关闭互斥的 LTS 标志");
  }
  let effectiveScheme: unknown = document?.structured?.parameters?.ct_emf_scheme;
  let effectiveChar: unknown = document?.structured?.parameters?.ct_characteristic_reconstruction;
  let ghostWidth: unknown = document?.structured?.ghost_width;
  for (const file of [CASE_MASTER_FILE, "hydro.toml", "electromagnetics.toml"]) {
    if (!isModuleFileActive(file, activeModules)) continue;
    if (bundle?.files[file] === undefined) continue;
    const doc = parseBundleFileDoc(bundle, file);
    if (doc.structured?.ghost_width !== undefined) {
      ghostWidth = doc.structured.ghost_width;
    }
    const params = doc.structured?.parameters;
    if (isPlainRecord(params)) {
      if (params.ct_emf_scheme !== undefined) {
        effectiveScheme = params.ct_emf_scheme;
      }
      if (params.ct_characteristic_reconstruction !== undefined) {
        effectiveChar = params.ct_characteristic_reconstruction;
      }
    }
  }
  const effEmf = Number(effectiveScheme ?? 2);
  const effChar = Number(effectiveChar ?? (effEmf === 7 ? 7 : 2));
  if (effEmf === 7 && Number(ghostWidth ?? 4) < 6) {
    edits.push({ file: CASE_MASTER_FILE, path: ["structured", "ghost_width"], value: 6 });
    notices.push("ct_emf_scheme=7 需要 ghost_width >= 6，已自动调整");
  }
  if (effEmf !== 7 || effChar !== 7) {
    let adjustedQuad = false;
    let adjustedGeom = false;
    let adjustedBn = false;
    for (const file of [CASE_MASTER_FILE, "hydro.toml", "electromagnetics.toml"]) {
      if (!isModuleFileActive(file, activeModules)) continue;
      if (bundle?.files[file] === undefined) continue;
      const doc = parseBundleFileDoc(bundle, file);
      const params = doc.structured?.parameters;
      if (!isPlainRecord(params)) continue;
      if (Number(params.structured_face_quadrature) === 6) {
        edits.push({ file, path: ["structured", "parameters", "structured_face_quadrature"], value: 2 });
        adjustedQuad = true;
      }
      if (effChar !== 7) {
        if (Number(params.ct_face_geometry) === 6) {
          edits.push({ file, path: ["structured", "parameters", "ct_face_geometry"], value: 2 });
          adjustedGeom = true;
        }
        if (params.ct_face_bn_recovery !== undefined && Number(params.ct_face_bn_recovery) !== 2) {
          edits.push({ file, path: ["structured", "parameters", "ct_face_bn_recovery"], value: 2 });
          adjustedBn = true;
        }
      }
    }
    if (adjustedQuad) {
      notices.push("CT-SG07 需要 structured_face_quadrature = 2，已自动调整");
    }
    if (adjustedGeom || adjustedBn) {
      notices.push("当前特性重构阶数下已将 ct_face_geometry/ct_face_bn_recovery 对齐为 2");
    }
  }
  return { edits, notices };
}

export function buildDisableResistiveEdits(
  bundle: CaseBundle | null | undefined,
  options?: { activeModules?: readonly string[] },
): FileFieldEdit[] {
  const edits: FileFieldEdit[] = [];
  for (const file of [CASE_MASTER_FILE, "hydro.toml", "electromagnetics.toml", "resistive_mhd.toml"]) {
    if (!isModuleFileActive(file, options?.activeModules)) continue;
    if (bundle?.files[file] === undefined) continue;
    const doc = parseBundleFileDoc(bundle, file);
    const params = doc.structured?.parameters;
    if (!isPlainRecord(params)) continue;
    if (params.ct_resistive_integrator !== undefined && String(params.ct_resistive_integrator) !== "explicit") {
      edits.push({ file, path: ["structured", "parameters", "ct_resistive_integrator"], value: "explicit" });
    }
    if (params.ct_resistive_internal_energy_ledger === true) {
      edits.push({ file, path: ["structured", "parameters", "ct_resistive_internal_energy_ledger"], value: undefined });
    }
  }
  return edits;
}

export function buildDisableImplicitEdits(
  bundle: CaseBundle | null | undefined,
  options?: { activeModules?: readonly string[] },
): FileFieldEdit[] {
  const edits: FileFieldEdit[] = [];
  for (const file of [CASE_MASTER_FILE, "hydro.toml"]) {
    if (!isModuleFileActive(file, options?.activeModules)) continue;
    if (bundle?.files[file] === undefined) continue;
    const doc = parseBundleFileDoc(bundle, file);
    const params = doc.structured?.parameters;
    if (!isPlainRecord(params)) continue;
    if (params.implicit === true) {
      edits.push({ file, path: ["structured", "parameters", "implicit"], value: undefined });
    }
    if (params.dual_time === true) {
      edits.push({ file, path: ["structured", "parameters", "dual_time"], value: undefined });
    }
  }
  return edits;
}

export function buildUnstructuredMhdBoundaryEdits(
  bundle: CaseBundle | null | undefined,
  document: CaseDocument,
): FileFieldEdit[] {
  const masterDoc = parseBundleFileDoc(bundle, CASE_MASTER_FILE);
  const meshKind = masterDoc.mesh?.kind ?? document.mesh?.kind ?? "cartesian";
  if (meshKind !== "cartesian") {
    return [];
  }
  const curBoundaries = masterDoc.mesh?.boundaries ?? document.mesh?.boundaries ?? {};
  const mhdAllowed = new Set(["zero_gradient", "periodic", "supersonic_outflow"]);
  const edits: FileFieldEdit[] = [];
  for (const face of ["xlo", "xhi", "ylo", "yhi", "zlo", "zhi"] as const) {
    const cur = curBoundaries[face];
    if (cur && !mhdAllowed.has(cur)) {
      edits.push({
        file: CASE_MASTER_FILE,
        path: ["mesh", "boundaries", face],
        value: "zero_gradient",
      });
    }
  }
  return edits;
}

export function validRmhdModes(value: unknown, dim: number, cells: number[]): boolean {
  if (!Array.isArray(value) || value.length !== dim) return false;
  let anyNonZero = false;
  for (let i = 0; i < dim; i += 1) {
    const mode = value[i];
    if (typeof mode !== "number" || !Number.isInteger(mode)) return false;
    const nyquist = Math.ceil((cells[i] ?? 1) / 2);
    if (Math.abs(mode) >= nyquist) return false;
    if (mode !== 0) anyNonZero = true;
  }
  return anyNonZero;
}

export function defaultValidRmhdModes(dim: number, cells: number[]): number[] {
  const modes = Array.from({ length: dim }, (_, i) => ((cells[i] ?? 1) >= 3 ? 1 : 0));
  if (!modes.some((m) => m !== 0) && dim > 0) {
    modes[0] = 1;
  }
  return modes;
}

export function buildEnableRmhdEdits(
  bundle: CaseBundle | null | undefined,
  document: CaseDocument,
  meshType: string,
  nextModules: string[],
): FileFieldEdit[] {
  const rmhdFile = "relativistic_mhd.toml";
  const rmhdEnsure = defaultModuleFileContent("relativistic_mhd", meshType);
  const rmhdExists = bundle?.files[rmhdFile] !== undefined;
  const parkedRmhd = parseBundleFileDoc(bundle, rmhdFile);
  const masterFromBundle = parseBundleFileDoc(bundle, CASE_MASTER_FILE);
  const masterDoc =
    bundle?.files[CASE_MASTER_FILE] !== undefined ? masterFromBundle : document;

  const edits: FileFieldEdit[] = [
    { file: CASE_MASTER_FILE, path: ["modules"], value: { enabled: nextModules } },
  ];

  if (isPlainRecord(masterDoc.environment) && Object.keys(masterDoc.environment).length > 0) {
    edits.push({ file: CASE_MASTER_FILE, path: ["environment"], value: undefined });
  }

  const parallel = (masterDoc as Record<string, unknown>).parallel;
  if (isPlainRecord(parallel)) {
    if (parallel.enabled === true) {
      edits.push({ file: CASE_MASTER_FILE, path: ["parallel", "enabled"], value: false });
    }
    if (parallel.gpu_aware === true) {
      edits.push({ file: CASE_MASTER_FILE, path: ["parallel", "gpu_aware"], value: false });
    }
    if (parallel.partitioner !== undefined && String(parallel.partitioner).toLowerCase() !== "auto") {
      edits.push({ file: CASE_MASTER_FILE, path: ["parallel", "partitioner"], value: "auto" });
    }
  }
  if (masterDoc.structured?.rank_layout !== undefined) {
    edits.push({ file: CASE_MASTER_FILE, path: ["structured", "rank_layout"], value: undefined });
  }
  if (masterDoc.structured?.block_grid !== undefined) {
    edits.push({ file: CASE_MASTER_FILE, path: ["structured", "block_grid"], value: undefined });
  }

  const curDevice = String(masterDoc.backend?.device ?? document.backend?.device ?? "").toLowerCase();
  const effDevice = ["cpu", "cuda", "rocm"].includes(curDevice) ? curDevice : "cpu";
  if (effDevice !== curDevice) {
    edits.push({ file: CASE_MASTER_FILE, path: ["backend", "device"], value: effDevice });
  }

  const meshKind = masterDoc.mesh?.kind ?? document.mesh?.kind ?? "cartesian";
  if (meshKind !== "cartesian") {
    edits.push({ file: CASE_MASTER_FILE, path: ["mesh", "kind"], value: "cartesian" });
    if (masterDoc.mesh?.path !== undefined || document.mesh?.path !== undefined) {
      edits.push({ file: CASE_MASTER_FILE, path: ["mesh", "path"], value: undefined });
    }
    if (masterDoc.mesh?.lower === undefined) {
      edits.push({ file: CASE_MASTER_FILE, path: ["mesh", "lower"], value: [0, 0, 0] });
    }
    if (masterDoc.mesh?.upper === undefined) {
      edits.push({ file: CASE_MASTER_FILE, path: ["mesh", "upper"], value: [1, 1, 1] });
    }
  }

  const rawCells = masterDoc.mesh?.cells ?? document.mesh?.cells;
  const effCells = Array.isArray(rawCells) && rawCells.length === 3
    ? [...rawCells]
    : meshKind !== "cartesian"
      ? [16, 1, 1]
      : [1, 1, 1];
  let cellsChanged = meshKind !== "cartesian" && (!Array.isArray(rawCells) || rawCells.length !== 3);
  const dim = (effCells[2] ?? 1) > 1 ? 3 : (effCells[1] ?? 1) > 1 ? 2 : 1;
  if (dim >= 2) {
    for (let i = 0; i < dim; i += 1) {
      if ((effCells[i] ?? 1) < 3) {
        effCells[i] = 4;
        cellsChanged = true;
      }
    }
  }

  const rawExtensions = masterDoc.structured?.extensions;
  if (rawExtensions !== undefined) {
    edits.push({ file: CASE_MASTER_FILE, path: ["structured", "extensions"], value: undefined });
  }

  const mergedParams = {
    ...(isPlainRecord(parkedRmhd.structured?.parameters) ? parkedRmhd.structured!.parameters : {}),
    ...(isPlainRecord(masterDoc.structured?.parameters) ? masterDoc.structured!.parameters : {}),
  } as Record<string, unknown>;
  const hasContactParams =
    typeof mergedParams.rmhd_contact_speed === "number" &&
    typeof mergedParams.rmhd_contact_amplitude === "number";
  const hasRiemannParams =
    Array.isArray(mergedParams.rmhd_riemann_left) &&
    Array.isArray(mergedParams.rmhd_riemann_right);

  const curInit = String(masterDoc.initializer ?? document.initializer ?? "").trim();
  const valid1dContact = curInit === "RMHDContact" && hasContactParams;
  const valid1dRiemann = curInit === "RMHDRiemann" && hasRiemannParams;
  const valid1dOther = curInit === "RMHDUniform" || curInit === "RMHDAlfven";
  const desiredInit =
    dim === 3
      ? "RMHDVolumeAlfven"
      : dim === 2
        ? "RMHDPlanarAlfven"
        : (valid1dContact || valid1dRiemann || valid1dOther)
          ? curInit
          : "RMHDUniform";

  const hasCheckpoint = (masterDoc as Record<string, unknown>).checkpoint;
  const checkpointEnabled = isCheckpointRequested(hasCheckpoint as Record<string, unknown> | undefined);
  const allowOrder1 =
    dim === 1 &&
    effDevice === "cpu" &&
    !checkpointEnabled &&
    (desiredInit === "RMHDUniform" || desiredInit === "RMHDAlfven");

  const parkedOrder = rmhdExists ? parkedRmhd.numerics?.order : undefined;
  const effOrder = allowOrder1 && parkedOrder === 1 ? 1 : 2;

  if (dim === 1 && (effOrder === 2 || effDevice === "cuda" || effDevice === "rocm" || desiredInit !== "RMHDUniform")) {
    if ((effCells[0] ?? 1) < 4) {
      effCells[0] = 4;
      cellsChanged = true;
    }
  }
  if (cellsChanged) {
    edits.push({ file: CASE_MASTER_FILE, path: ["mesh", "cells"], value: effCells });
  }

  if (curInit !== desiredInit) {
    edits.push({ file: CASE_MASTER_FILE, path: ["initializer"], value: desiredInit });
  }

  for (const id of nextModules) {
    if (id === "relativistic_mhd") continue;
    const file = `${id}.toml`;
    if (bundle?.files[file] === undefined) {
      edits.push({
        file,
        ensureContent: defaultModuleFileContent(id, meshType),
      });
    }
  }

  if (!rmhdExists) {
    edits.push(
      { file: rmhdFile, path: ["physics", "equations"], value: "RMHD", ensureContent: rmhdEnsure },
      { file: rmhdFile, path: ["physics", "ct"], value: true, ensureContent: rmhdEnsure },
      { file: rmhdFile, path: ["numerics", "order"], value: 2, ensureContent: rmhdEnsure },
      { file: rmhdFile, path: ["numerics", "riemann"], value: "hll", ensureContent: rmhdEnsure },
      { file: rmhdFile, path: ["numerics", "density_floor"], value: 0, ensureContent: rmhdEnsure },
      { file: rmhdFile, path: ["numerics", "pressure_floor"], value: 0, ensureContent: rmhdEnsure },
    );
  } else {
    if (String(parkedRmhd.physics?.equations ?? "").toUpperCase() !== "RMHD") {
      edits.push({ file: rmhdFile, path: ["physics", "equations"], value: "RMHD", ensureContent: rmhdEnsure });
    }
    if (parkedRmhd.physics?.ct !== true) {
      edits.push({ file: rmhdFile, path: ["physics", "ct"], value: true, ensureContent: rmhdEnsure });
    }
    if (parkedRmhd.physics?.viscous === true) {
      edits.push({ file: rmhdFile, path: ["physics", "viscous"], value: false, ensureContent: rmhdEnsure });
    }
    if (parkedRmhd.physics?.resistive === true) {
      edits.push({ file: rmhdFile, path: ["physics", "resistive"], value: false, ensureContent: rmhdEnsure });
    }
    if (typeof parkedRmhd.physics?.resistivity === "number" && parkedRmhd.physics.resistivity !== 0) {
      edits.push({ file: rmhdFile, path: ["physics", "resistivity"], value: 0, ensureContent: rmhdEnsure });
    }
    const parkedGamma = parkedRmhd.physics?.gamma;
    if (parkedGamma !== undefined && (typeof parkedGamma !== "number" || parkedGamma <= 1 || parkedGamma > 2)) {
      edits.push({ file: rmhdFile, path: ["physics", "gamma"], value: 4 / 3, ensureContent: rmhdEnsure });
    }
    if (parkedOrder !== effOrder) {
      edits.push({ file: rmhdFile, path: ["numerics", "order"], value: effOrder, ensureContent: rmhdEnsure });
    }
    const parkedCfl = parkedRmhd.numerics?.cfl;
    if (parkedCfl !== undefined && (typeof parkedCfl !== "number" || parkedCfl <= 0 || parkedCfl > 0.5)) {
      edits.push({ file: rmhdFile, path: ["numerics", "cfl"], value: 0.2, ensureContent: rmhdEnsure });
    }
    if (parkedRmhd.numerics?.riemann !== "hll") {
      edits.push({ file: rmhdFile, path: ["numerics", "riemann"], value: "hll", ensureContent: rmhdEnsure });
    }
    if (parkedRmhd.numerics?.density_floor !== 0) {
      edits.push({ file: rmhdFile, path: ["numerics", "density_floor"], value: 0, ensureContent: rmhdEnsure });
    }
    if (parkedRmhd.numerics?.pressure_floor !== 0) {
      edits.push({ file: rmhdFile, path: ["numerics", "pressure_floor"], value: 0, ensureContent: rmhdEnsure });
    }
  }

  if (effOrder === 1 && masterDoc.output?.write !== false) {
    edits.push({ file: CASE_MASTER_FILE, path: ["output", "write"], value: false });
  }
  if (typeof masterDoc.output?.directory === "string" && masterDoc.output.directory.trim() === "") {
    edits.push({ file: CASE_MASTER_FILE, path: ["output", "directory"], value: "PLT" });
  }

  const curGhost = masterDoc.structured?.ghost_width;
  if (curGhost === undefined || Number(curGhost) < 2) {
    edits.push({ file: CASE_MASTER_FILE, path: ["structured", "ghost_width"], value: 2 });
  }
  const rmhdForceFloat64 =
    dim >= 2 ||
    effDevice === "rocm" ||
    checkpointEnabled;
  if (rmhdForceFloat64 && masterDoc.structured?.precision === "float32") {
    edits.push({ file: CASE_MASTER_FILE, path: ["structured", "precision"], value: "float64" });
  }
  const curPeriodic = Array.isArray(masterDoc.structured?.periodic)
    ? masterDoc.structured!.periodic
    : null;
  if (!curPeriodic || curPeriodic.length !== 3 || !curPeriodic.every((v) => v === true)) {
    edits.push({ file: CASE_MASTER_FILE, path: ["structured", "periodic"], value: [true, true, true] });
  }
  const boundaries = masterDoc.mesh?.boundaries ?? {};
  const faces = ["xlo", "xhi", "ylo", "yhi", "zlo", "zhi"] as const;
  if (meshKind !== "cartesian" || faces.some((face) => boundaries[face] !== "periodic")) {
    edits.push({
      file: CASE_MASTER_FILE,
      path: ["mesh", "boundaries"],
      value: {
        xlo: "periodic",
        xhi: "periodic",
        ylo: "periodic",
        yhi: "periodic",
        zlo: "periodic",
        zhi: "periodic",
      },
    });
  }

  const isAlfvenInit =
    desiredInit === "RMHDAlfven" ||
    desiredInit === "RMHDPlanarAlfven" ||
    desiredInit === "RMHDVolumeAlfven";

  const sanitizeParamMap = (file: string, rawParams: unknown) => {
    if (!isPlainRecord(rawParams)) return;
    const keys = Object.keys(rawParams);
    const editsForFile: FileFieldEdit[] = [];
    let removedCount = 0;
    for (const key of keys) {
      const val = rawParams[key];
      if (!RMHD_PARAMETER_KEYS.has(key)) {
        editsForFile.push({ file, path: ["structured", "parameters", key], value: undefined });
        removedCount += 1;
        continue;
      }
      if (key === "rmhd_planar_modes") {
        if (dim !== 2) {
          editsForFile.push({ file, path: ["structured", "parameters", key], value: undefined });
          removedCount += 1;
        } else if (!validRmhdModes(val, 2, effCells)) {
          editsForFile.push({
            file,
            path: ["structured", "parameters", key],
            value: defaultValidRmhdModes(2, effCells),
          });
        }
      } else if (key === "rmhd_volume_modes") {
        if (dim !== 3) {
          editsForFile.push({ file, path: ["structured", "parameters", key], value: undefined });
          removedCount += 1;
        } else if (!validRmhdModes(val, 3, effCells)) {
          editsForFile.push({
            file,
            path: ["structured", "parameters", key],
            value: defaultValidRmhdModes(3, effCells),
          });
        }
      } else if (key === "rmhd_contact_speed" || key === "rmhd_contact_amplitude") {
        if (desiredInit !== "RMHDContact" || effOrder !== 2) {
          editsForFile.push({ file, path: ["structured", "parameters", key], value: undefined });
          removedCount += 1;
        }
      } else if (key === "rmhd_riemann_left" || key === "rmhd_riemann_right") {
        if (desiredInit !== "RMHDRiemann" || effOrder !== 2) {
          editsForFile.push({ file, path: ["structured", "parameters", key], value: undefined });
          removedCount += 1;
        }
      } else if (key === "rmhd_wave_amplitude" && !isAlfvenInit && val !== 0) {
        editsForFile.push({
          file,
          path: ["structured", "parameters", key],
          value: file === CASE_MASTER_FILE ? undefined : 0.0,
        });
        if (file === CASE_MASTER_FILE) removedCount += 1;
      } else if (
        (key === "rmhd_density" || key === "rmhd_pressure" || key === "rmhd_bx") &&
        (typeof val !== "number" || val <= 0)
      ) {
        editsForFile.push({ file, path: ["structured", "parameters", key], value: 1.0 });
      }
    }
    if (file === CASE_MASTER_FILE && keys.length > 0 && removedCount === keys.length) {
      edits.push({ file: CASE_MASTER_FILE, path: ["structured", "parameters"], value: undefined });
    } else {
      edits.push(...editsForFile);
    }
  };

  sanitizeParamMap(CASE_MASTER_FILE, masterDoc.structured?.parameters);
  if (rmhdExists) {
    sanitizeParamMap(rmhdFile, parkedRmhd.structured?.parameters);
  }

  if (nextModules.includes("diagnostics_monitors")) {
    edits.push(...buildClearDiagnosticsEdits(bundle, "all"));
  }

  return edits;
}

export function buildLeaveRmhdEdits(
  bundle: CaseBundle | null | undefined,
  document: CaseDocument,
  meshType: string,
  nextModules: string[],
): FileFieldEdit[] {
  const masterFromBundle = parseBundleFileDoc(bundle, CASE_MASTER_FILE);
  const masterDoc =
    bundle?.files[CASE_MASTER_FILE] !== undefined ? masterFromBundle : document;
  const edits: FileFieldEdit[] = [];

  if (meshType === "structured") {
    if (masterDoc.structured?.ghost_width !== undefined && Number(masterDoc.structured.ghost_width) < 4) {
      edits.push({ file: CASE_MASTER_FILE, path: ["structured", "ghost_width"], value: 4 });
    }
    const masterStructured = masterDoc.structured as Record<string, unknown> | undefined;
    if (masterStructured?.rank_layout !== undefined) {
      edits.push({ file: CASE_MASTER_FILE, path: ["structured", "rank_layout"], value: undefined });
    }
    if (masterStructured?.block_grid !== undefined) {
      edits.push({ file: CASE_MASTER_FILE, path: ["structured", "block_grid"], value: undefined });
    }
    const rawMasterParams = masterDoc.structured?.parameters;
    if (isPlainRecord(rawMasterParams)) {
      const keys = Object.keys(rawMasterParams);
      const rmhdKeys = keys.filter((k) => RMHD_PARAMETER_KEYS.has(k) || k.startsWith("rmhd_"));
      if (rmhdKeys.length > 0 && rmhdKeys.length === keys.length) {
        edits.push({ file: CASE_MASTER_FILE, path: ["structured", "parameters"], value: undefined });
      } else {
        for (const k of rmhdKeys) {
          edits.push({ file: CASE_MASTER_FILE, path: ["structured", "parameters", k], value: undefined });
        }
      }
    }
    if (masterDoc.checkpoint !== undefined) {
      edits.push({ file: CASE_MASTER_FILE, path: ["checkpoint"], value: undefined });
    }
  }

  const curInit = String(masterDoc.initializer ?? document.initializer ?? "").trim();
  if (curInit.startsWith("RMHD")) {
    edits.push({ file: CASE_MASTER_FILE, path: ["initializer"], value: "Sod" });
  }

  const hydroExists = bundle?.files["hydro.toml"] !== undefined;
  const parkedHydro = parseBundleFileDoc(bundle, "hydro.toml");
  const hydroEnsure = defaultModuleFileContent("hydro", meshType);
  const hydroEq = String(parkedHydro.physics?.equations ?? "").toUpperCase();
  const expectCompressible = !nextModules.includes("electromagnetics");
  if (!hydroExists || hydroEq === "RMHD" || (expectCompressible && hydroEq === "MHD")) {
    edits.push({
      file: "hydro.toml",
      path: ["physics", "equations"],
      value: "compressible",
      ensureContent: hydroEnsure,
    });
  }
  const validOrders = meshType === "structured" ? [7] : [1, 2];
  const hydroOrder = parkedHydro.numerics?.order;
  if (hydroExists && (hydroOrder === undefined || !validOrders.includes(hydroOrder))) {
    edits.push({
      file: "hydro.toml",
      path: ["numerics", "order"],
      value: meshType === "structured" ? 7 : 2,
      ensureContent: hydroEnsure,
    });
  }

  return edits;
}

export function validHydroRiemannSolvers(
  meshType: string,
  isMhd: boolean,
  options?: { ctEnabled?: boolean; reconstruction?: string },
): string[] {
  if (meshType === "structured") {
    if (
      isMhd &&
      options?.ctEnabled !== false &&
      (options?.reconstruction === "eigen" || options?.reconstruction === "primitive")
    ) {
      return ["hlld"];
    }
    return isMhd ? [...RIEMANN_SOLVERS.structured_mhd] : [...RIEMANN_SOLVERS.structured_hydro];
  }
  return isMhd ? [...RIEMANN_SOLVERS.unstructured_mhd] : [...RIEMANN_SOLVERS.unstructured_hydro];
}

export function resolveActiveCtMhdState(
  bundle: CaseBundle | null | undefined,
  activeModules: readonly string[],
): { ctEnabled: boolean; reconstruction: string } {
  const emDoc = activeModules.includes("electromagnetics")
    ? parseBundleFileDoc(bundle, "electromagnetics.toml")
    : {};
  const ctEnabled =
    activeModules.includes("electromagnetics") &&
    !activeModules.includes("implicit_solver") &&
    (bundle?.files["electromagnetics.toml"] === undefined || emDoc.physics?.ct !== false);
  let reconstruction = "";
  for (const file of [CASE_MASTER_FILE, "hydro.toml", "electromagnetics.toml"]) {
    if (!isModuleFileActive(file, activeModules)) continue;
    const doc = parseBundleFileDoc(bundle, file);
    const rec = (doc.structured?.parameters as Record<string, unknown> | undefined)?.reconstruction;
    if (typeof rec === "string" && rec.trim().length > 0) {
      reconstruction = rec.trim().toLowerCase();
    }
  }
  return { ctEnabled, reconstruction };
}

export function reconcileHydroRiemannForModules(
  bundle: CaseBundle | null | undefined,
  meshType: string,
  nextModules: string[],
  previousModules?: string[],
): FileFieldEdit[] {
  if (nextModules.includes("relativistic_mhd")) return [];
  const isMhd = nextModules.includes("electromagnetics");
  const ctState = resolveActiveCtMhdState(bundle, nextModules);
  const validRiemann = validHydroRiemannSolvers(meshType, isMhd, ctState);
  const hydroDoc = parseBundleFileDoc(bundle, "hydro.toml");
  const currentRiemann = hydroDoc.numerics?.riemann;
  const fallback = meshType === "structured" ? (isMhd ? "hlld" : "hllc") : "rusanov";

  if (currentRiemann !== undefined) {
    if (validRiemann.includes(currentRiemann)) {
      return [];
    }
  } else {
    const hydroExists = bundle?.files["hydro.toml"] !== undefined;
    const mhdOrRmhdChanged =
      previousModules !== undefined &&
      (previousModules.includes("electromagnetics") !== isMhd ||
        previousModules.includes("relativistic_mhd"));
    if (hydroExists && !mhdOrRmhdChanged) {
      return [];
    }
  }

  return [
    {
      file: "hydro.toml",
      path: ["numerics", "riemann"],
      value: fallback,
      ensureContent: defaultModuleFileContent("hydro", meshType),
    },
  ];
}
