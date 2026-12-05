import type { CaseBundle, FileFieldEdit } from "../../types";
import {
  CASE_MASTER_FILE,
  DIAGNOSTIC_ENV_BOOL_KEYS,
  DIAGNOSTIC_ENV_FILE_KEYS,
  DIAGNOSTICS_PASSIVE_PARAMS,
  DIAGNOSTICS_SUBSECTIONS,
  EM_ACTIVE_BOOL_PARAMS,
  EM_DEFAULT_TRUE_BOOL_PARAMS,
  EM_ENV_BOOL_KEYS,
  EM_ENV_FILE_KEYS,
  EM_ENV_TO_PARAM,
  EM_INT_DEFAULT_2_PARAMS,
  EM_PARAM_KEYS,
  FLOW_CONTROL_PARAM_KEYS,
  HYDRO_PARAM_KEYS,
  IMPLICIT_PARAM_KEYS,
  RESISTIVE_PARAM_KEYS,
  STRUCTURED_DEFAULT_VALUES,
  VISCOUS_PARAM_KEYS,
} from "../desktopContract";
import { isPlainRecord, parseBundleFileDoc } from "./bundle";

export const CT_DIAG_PARAM_KEYS = new Set<string>(
  DIAGNOSTICS_SUBSECTIONS.filter(([sec]) => sec === "ct_audits" || sec === "ct_capture").flatMap(([, keys]) => [
    ...keys,
  ]),
);

export const DIAG_PARAM_KEYS = new Set<string>(DIAGNOSTICS_SUBSECTIONS.flatMap(([, keys]) => [...keys]));

export function isInertDiagnosticParameter(val: unknown): boolean {
  if (val === false) return true;
  if (typeof val === "string" && val.trim().length === 0) return true;
  if (Array.isArray(val) && val.length === 0) return true;
  return false;
}

export function buildClearDiagnosticsEdits(
  bundle: CaseBundle | null | undefined,
  scope: "ct_only" | "all",
): FileFieldEdit[] {
  const edits: FileFieldEdit[] = [];
  if (bundle?.files["diagnostics_monitors.toml"] !== undefined) {
    const diagDoc = parseBundleFileDoc(bundle, "diagnostics_monitors.toml") as Record<string, unknown>;
    const targetSections =
      scope === "ct_only"
        ? ["ct_audits", "ct_capture"]
        : DIAGNOSTICS_SUBSECTIONS.map(([sectionName]) => sectionName);
    for (const sectionName of targetSections) {
      const sub = diagDoc[sectionName];
      if (isPlainRecord(sub) && Object.keys(sub).length > 0) {
        edits.push({
          file: "diagnostics_monitors.toml",
          path: [sectionName],
          value: {},
        });
      }
    }
  }
  if (bundle?.files[CASE_MASTER_FILE] !== undefined) {
    const masterDoc = parseBundleFileDoc(bundle, CASE_MASTER_FILE);
    const params = masterDoc.structured?.parameters;
    if (isPlainRecord(params)) {
      const targetKeys = scope === "ct_only" ? CT_DIAG_PARAM_KEYS : DIAG_PARAM_KEYS;
      for (const [key, val] of Object.entries(params)) {
        if (targetKeys.has(key) && !isInertDiagnosticParameter(val)) {
          edits.push({
            file: CASE_MASTER_FILE,
            path: ["structured", "parameters", key],
            value: undefined,
          });
        }
      }
    }
  }
  return edits;
}

export function isTruthyEnvValue(value: unknown): boolean {
  if (typeof value === "boolean") return value;
  if (typeof value === "number") return value !== 0;
  if (typeof value !== "string") return false;
  return ["1", "true", "yes", "on"].includes(value.trim().toLowerCase());
}

export function isActiveDiagnosticValue(key: string, v: unknown): boolean {
  if (DIAGNOSTICS_PASSIVE_PARAMS.has(key)) return false;
  if (v === null || v === undefined || v === false) return false;
  if (typeof v === "string") return v.trim().length > 0;
  if (Array.isArray(v)) return v.length > 0;
  if (typeof v === "number") return v > 0;
  return v === true;
}

export function isEmEnvRequested(
  envMap: Record<string, unknown>,
  params: Record<string, unknown>,
): boolean {
  if (!envMap || Object.keys(envMap).length === 0) return false;
  for (const key of EM_ENV_FILE_KEYS) {
    const val = envMap[key];
    if (typeof val === "string" && val.trim().length > 0) return true;
  }
  for (const key of EM_ENV_BOOL_KEYS) {
    const paramKey = EM_ENV_TO_PARAM[key];
    if (paramKey && params[paramKey] === false) continue;
    if (isTruthyEnvValue(envMap[key])) return true;
  }
  const hasParam = (k: string) => Object.prototype.hasOwnProperty.call(params, k);
  if (!hasParam("ct_dual_energy_carrier")) {
    const val = envMap.OPENCFD_CT_DUAL_ENERGY_CARRIER;
    if (
      typeof val === "string" &&
      !["", "internal_energy", "false", "off", "0"].includes(val.trim().toLowerCase())
    ) {
      return true;
    }
  }
  {
    const val = envMap.OPENCFD_CT_CARRIER_ENTROPY_SOURCE;
    if (typeof val === "string" && !["", "off"].includes(val.trim().toLowerCase())) {
      return true;
    }
  }
  {
    const val = envMap.OPENCFD_CT_CARRIER_RATIO_FLOOR;
    if (typeof val === "string") {
      const v = val.trim().toLowerCase();
      if (!["", "off", "false"].includes(v) && Number(v) !== 0) {
        return true;
      }
    }
  }
  if (!hasParam("ct_split_primitive_magnetic_reconstruction")) {
    const val = envMap.OPENCFD_CT_SPLIT_PRIMITIVE_MAGNETIC_RECONSTRUCTION;
    if (typeof val === "string" && !["", "plm"].includes(val.trim().toLowerCase())) {
      return true;
    }
  }
  if (!hasParam("ct_axis_inlet_dielectric_zero_tangential_emf")) {
    const val = envMap.OPENCFD_CT_AXIS_INLET_DIELECTRIC_ZERO_TANGENTIAL_EMF;
    if (typeof val === "string") {
      const v = val.trim().toLowerCase();
      if (v.length > 0 && !["1", "true", "yes", "on"].includes(v)) return true;
    }
  }
  if (!hasParam("ct_dual_e_condition_enter")) {
    const val = envMap.OPENCFD_CT_DUAL_E_CONDITION_ENTER;
    if (typeof val === "string") {
      const v = val.trim();
      if (v.length > 0 && Number(v) !== 0.05) return true;
    }
  }
  return false;
}

export function parameterHomeModule(key: string): string | null {
  if (DIAG_PARAM_KEYS.has(key)) return "diagnostics_monitors";
  if (VISCOUS_PARAM_KEYS.has(key)) return "viscous_turbulence";
  if (RESISTIVE_PARAM_KEYS.has(key)) return "resistive_mhd";
  if (IMPLICIT_PARAM_KEYS.has(key)) return "implicit_solver";
  if (FLOW_CONTROL_PARAM_KEYS.has(key)) return "flow_control_sources";
  if (HYDRO_PARAM_KEYS.has(key)) return "hydro";
  if (key.startsWith("rmhd_")) return "relativistic_mhd";
  if (EM_PARAM_KEYS.has(key) || key.startsWith("ct_") || key.startsWith("magnetic_nozzle_")) {
    return "electromagnetics";
  }
  return null;
}

function approxDefaultNumber(v: unknown, def: number): boolean {
  return (
    typeof v === "number" &&
    Number.isFinite(v) &&
    (Math.abs(v - def) <= 1e-12 || Math.abs(v - Math.fround(def)) <= 1e-12)
  );
}

export function isInertDisabledModuleParameter(owner: string, sym: string, v: unknown): boolean {
  if (Object.prototype.hasOwnProperty.call(STRUCTURED_DEFAULT_VALUES, sym)) {
    const def = STRUCTURED_DEFAULT_VALUES[sym];
    if (typeof def === "boolean" && v === def) return true;
    if (typeof def === "string" && typeof v === "string" && v === def) return true;
    if (typeof def === "number" && approxDefaultNumber(v, def)) return true;
    if (
      Array.isArray(def) &&
      Array.isArray(v) &&
      v.length === def.length &&
      def.every((item, idx) =>
        typeof item === "number" ? approxDefaultNumber(v[idx], item) : v[idx] === item,
      )
    ) {
      return true;
    }
  }
  if (owner === "electromagnetics") {
    if (EM_ACTIVE_BOOL_PARAMS.has(sym)) return v === false;
    if (["B0", "B_rms_init", "B_rms_physical"].includes(sym)) {
      return typeof v === "number" && v === 0;
    }
    if (EM_INT_DEFAULT_2_PARAMS.has(sym)) return typeof v === "number" && Number.isInteger(v) && v === 2;
    if (sym === "ct_dual_energy_carrier") return typeof v === "string" && v.trim().toLowerCase() === "internal_energy";
    if (sym === "ct_split_primitive_magnetic_reconstruction") return typeof v === "string" && v === "plm";
    if (EM_DEFAULT_TRUE_BOOL_PARAMS.has(sym)) return v === true;
    return v === false;
  }
  if (owner === "resistive_mhd") {
    if (sym === "ct_resistive_integrator") return typeof v === "string" && v === "explicit";
    if (sym === "ct_rkl2_max_stages") return typeof v === "number" && v === 64;
    if (sym === "ct_rkl2_safety") return approxDefaultNumber(v, 0.9);
    if (sym === "ct_resistive_internal_energy_ledger" || sym === "ct_resistive_hodge_compatible") return v === false;
    return false;
  }
  if (owner === "implicit_solver") {
    if (["implicit", "dual_time"].includes(sym)) return v === false;
    if (sym === "implicit_solver") return typeof v === "string" && v === "lusgs";
    return false;
  }
  if (owner === "flow_control_sources") {
    if (
      [
        "flow_forcing",
        "trip_forcing",
        "cebl_forcing",
        "fringe_enabled",
        "diffrot_enabled",
        "rotating_frame_enabled",
        "outlet_sponge",
        "wave_inflow_override",
      ].includes(sym)
    ) {
      return v === false;
    }
    if (["forcing_mode", "Omega_x", "hit_forcing_A", "wave_amp"].includes(sym)) {
      return typeof v === "number" && v === 0;
    }
    if (sym === "precursor_mean_path") return typeof v === "string" && v.trim().length === 0;
    return false;
  }
  if (owner === "viscous_turbulence") {
    if (sym === "wall_perturbation") return v === false;
    if (sym === "wall_perturbation_type") return typeof v === "number" && v === 0;
    return false;
  }
  return false;
}

export function buildCleanDisabledModuleParamsEdits(
  bundle: CaseBundle | null | undefined,
  activeModules: readonly string[],
  equations?: string,
): FileFieldEdit[] {
  const masterDoc = parseBundleFileDoc(bundle, CASE_MASTER_FILE);
  const params = masterDoc.structured?.parameters;
  if (!isPlainRecord(params)) return [];
  const activeSet = new Set(activeModules);
  const nonMhdEq = equations !== undefined && equations !== "MHD" && equations !== "RMHD";
  const emInactive = !activeSet.has("electromagnetics") || nonMhdEq;
  const edits: FileFieldEdit[] = [];
  for (const [key, val] of Object.entries(params)) {
    if (CT_DIAG_PARAM_KEYS.has(key)) {
      if (emInactive && !isInertDiagnosticParameter(val)) {
        edits.push({ file: CASE_MASTER_FILE, path: ["structured", "parameters", key], value: undefined });
      }
      continue;
    }
    const owner = parameterHomeModule(key);
    if (!owner || owner === "diagnostics_monitors" || owner === "hydro") continue;
    const ownerInactive = !activeSet.has(owner) || (nonMhdEq && owner === "electromagnetics");
    if (ownerInactive && !isInertDisabledModuleParameter(owner, key, val)) {
      edits.push({ file: CASE_MASTER_FILE, path: ["structured", "parameters", key], value: undefined });
    }
  }
  return edits;
}

export function buildDisableDiagnosticsEdits(bundle: CaseBundle | null | undefined): FileFieldEdit[] {
  const masterDoc = parseBundleFileDoc(bundle, CASE_MASTER_FILE);
  const edits: FileFieldEdit[] = [];
  const initVal = String(masterDoc.initializer ?? "").trim();
  if (initVal === "Custom") {
    edits.push({ file: CASE_MASTER_FILE, path: ["initializer"], value: "Sod" });
  } else if (initVal === "RMHDCustom") {
    edits.push({ file: CASE_MASTER_FILE, path: ["initializer"], value: "RMHDAlfven" });
  }
  if (masterDoc.structured?.extensions !== undefined) {
    edits.push({ file: CASE_MASTER_FILE, path: ["structured", "extensions"], value: undefined });
  }
  const params = masterDoc.structured?.parameters;
  if (isPlainRecord(params)) {
    for (const key of Object.keys(params)) {
      if (DIAG_PARAM_KEYS.has(key)) {
        edits.push({ file: CASE_MASTER_FILE, path: ["structured", "parameters", key], value: undefined });
      }
    }
  }
  const envMap = masterDoc.environment;
  if (isPlainRecord(envMap)) {
    const boolSet = new Set<string>(DIAGNOSTIC_ENV_BOOL_KEYS);
    const fileSet = new Set<string>(DIAGNOSTIC_ENV_FILE_KEYS);
    for (const [key, rawVal] of Object.entries(envMap)) {
      const val = rawVal as unknown;
      const isTruthyBool =
        boolSet.has(key) &&
        (val === true ||
          (typeof val === "number" && val !== 0) ||
          (typeof val === "string" && ["1", "true", "yes", "on"].includes(val.trim().toLowerCase())));
      const isNonEmptyFile = fileSet.has(key) && typeof val === "string" && val.trim().length > 0;
      if (isTruthyBool || isNonEmptyFile) {
        edits.push({ file: CASE_MASTER_FILE, path: ["environment", key], value: undefined });
      }
    }
  }
  return edits;
}

export function buildClearEmEnvEdits(bundle: CaseBundle | null | undefined): FileFieldEdit[] {
  const masterDoc = parseBundleFileDoc(bundle, CASE_MASTER_FILE);
  const envMap = masterDoc.environment;
  if (!isPlainRecord(envMap)) return [];
  const boolSet = new Set<string>(EM_ENV_BOOL_KEYS);
  const fileSet = new Set<string>(EM_ENV_FILE_KEYS);
  const allKeys = Object.keys(envMap);
  const keysToRemove: string[] = [];
  for (const key of allKeys) {
    const val = envMap[key] as unknown;
    const isActiveFile = fileSet.has(key) && typeof val === "string" && val.trim().length > 0;
    const isActiveBool = boolSet.has(key) && isTruthyEnvValue(val);
    const isCarrier =
      key === "OPENCFD_CT_DUAL_ENERGY_CARRIER" &&
      typeof val === "string" &&
      !["", "internal_energy", "false", "off", "0"].includes(val.trim().toLowerCase());
    const isEntropySource =
      key === "OPENCFD_CT_CARRIER_ENTROPY_SOURCE" &&
      typeof val === "string" &&
      !["", "off"].includes(val.trim().toLowerCase());
    const isRatioFloor =
      key === "OPENCFD_CT_CARRIER_RATIO_FLOOR" &&
      typeof val === "string" &&
      !["", "off", "false"].includes(val.trim().toLowerCase()) &&
      Number(val.trim()) !== 0;
    const isSplitPrimRec =
      key === "OPENCFD_CT_SPLIT_PRIMITIVE_MAGNETIC_RECONSTRUCTION" &&
      typeof val === "string" &&
      !["", "plm"].includes(val.trim().toLowerCase());
    const isAxisDielectric =
      key === "OPENCFD_CT_AXIS_INLET_DIELECTRIC_ZERO_TANGENTIAL_EMF" &&
      typeof val === "string" &&
      val.trim().length > 0 &&
      !["1", "true", "yes", "on"].includes(val.trim().toLowerCase());
    const isDualECondEnter =
      key === "OPENCFD_CT_DUAL_E_CONDITION_ENTER" &&
      typeof val === "string" &&
      val.trim().length > 0 &&
      Number(val.trim()) !== 0.05;
    if (
      isActiveFile ||
      isActiveBool ||
      isCarrier ||
      isEntropySource ||
      isRatioFloor ||
      isSplitPrimRec ||
      isAxisDielectric ||
      isDualECondEnter
    ) {
      keysToRemove.push(key);
    }
  }
  if (keysToRemove.length === 0) return [];
  if (allKeys.length > 0 && keysToRemove.length === allKeys.length) {
    return [{ file: CASE_MASTER_FILE, path: ["environment"], value: undefined }];
  }
  return keysToRemove.map((key) => ({
    file: CASE_MASTER_FILE,
    path: ["environment", key],
    value: undefined,
  }));
}
