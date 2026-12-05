import type { CaseBundle, CaseDocument } from "../../types";
import {
  CASE_MASTER_FILE,
  CASE_TEMPLATE_DEFAULTS,
  DIAGNOSTICS_SUBSECTIONS,
  MODULE_FILE_DEFAULTS,
  MODULE_ORDER,
  MODULE_VIEW_DEFAULTS,
} from "../desktopContract";
import { deepMergeInto, isPlainRecord, parseModulesFromCaseDoc, stringifyCase } from "./bundle";
import { isActiveDiagnosticValue } from "./diagnostics";

export function mergeBundleForView(docs: Record<string, Record<string, unknown>>): CaseDocument {
  const master = isPlainRecord(docs[CASE_MASTER_FILE])
    ? structuredClone(docs[CASE_MASTER_FILE])
    : {};
  const parsedModules = parseModulesFromCaseDoc(master);
  const activeList = parsedModules.explicit
    ? (parsedModules.active ?? [])
    : MODULE_ORDER.filter((id) => `${id}.toml` in docs);
  const activeSet = new Set(activeList);
  const backendDoc = isPlainRecord(master.backend) ? master.backend : undefined;
  const meshType = typeof backendDoc?.mesh_type === "string" ? backendDoc.mesh_type : "unstructured";

  for (const id of activeList) {
    if (id === "diagnostics_monitors") continue;
    const fileName = `${id}.toml`;
    const modDoc = fileName in docs
      ? docs[fileName]
      : seededModuleViewDefaults(id, meshType);
    if (isPlainRecord(modDoc)) {
      const allowedDoc: Record<string, unknown> = {};
      for (const section of ["physics", "numerics", "structured"] as const) {
        if (section in modDoc) {
          allowedDoc[section] = modDoc[section];
        }
      }
      if (Object.keys(allowedDoc).length > 0) {
        deepMergeInto(master, allowedDoc);
      }
    }
  }

  if (activeSet.has("diagnostics_monitors")) {
    const diagDoc = docs["diagnostics_monitors.toml"];
    if (isPlainRecord(diagDoc)) {
      const filterActiveOnly = meshType === "unstructured" || activeSet.has("relativistic_mhd");
      const activeEntries: Record<string, unknown> = {};
      for (const [sectionName] of DIAGNOSTICS_SUBSECTIONS) {
        const sub = diagDoc[sectionName];
        if (!isPlainRecord(sub)) continue;
        if (!filterActiveOnly) {
          deepMergeInto(activeEntries, sub);
        } else {
          for (const [key, val] of Object.entries(sub)) {
            if (isActiveDiagnosticValue(key, val)) {
              activeEntries[key] = structuredClone(val);
            }
          }
        }
      }
      if (!filterActiveOnly || Object.keys(activeEntries).length > 0) {
        if (!isPlainRecord(master.structured)) master.structured = {};
        const st = master.structured as Record<string, unknown>;
        if (!isPlainRecord(st.parameters)) st.parameters = {};
        deepMergeInto(st.parameters as Record<string, unknown>, activeEntries);
      }
    }
  }

  return master as CaseDocument;
}

export function createCaseTemplate(name: string): string {
  const document: CaseDocument = {
    name,
    initializer: CASE_TEMPLATE_DEFAULTS.initializer,
    modules: structuredClone(CASE_TEMPLATE_DEFAULTS.modules),
    backend: structuredClone(CASE_TEMPLATE_DEFAULTS.backend),
    mesh: structuredClone(CASE_TEMPLATE_DEFAULTS.mesh),
    output: {
      directory: `${CASE_TEMPLATE_DEFAULTS.output.directory_prefix}${name}`,
      write: CASE_TEMPLATE_DEFAULTS.output.write,
    },
    time: structuredClone(CASE_TEMPLATE_DEFAULTS.time),
  };
  return stringifyCase(document);
}

export function createCaseBundleTemplate(name: string): CaseBundle {
  return {
    files: {
      [CASE_MASTER_FILE]: createCaseTemplate(name),
      "hydro.toml": defaultModuleFileContent("hydro", CASE_TEMPLATE_DEFAULTS.backend.mesh_type),
    },
  };
}

export function defaultModuleFileContent(moduleId: string, meshType: string): string {
  if (moduleId === "diagnostics_monitors") {
    return `${DIAGNOSTICS_SUBSECTIONS.map(([name]) => `[${name}]`).join("\n\n")}\n`;
  }
  const meshKey = meshType === "unstructured" ? "unstructured" : "structured";
  const defaults = MODULE_FILE_DEFAULTS[moduleId]?.[meshKey] ?? null;
  return defaults ? stringifyCase(structuredClone(defaults)) : "";
}

export function seededModuleViewDefaults(
  moduleId: string,
  meshType: string,
): Record<string, unknown> | undefined {
  const meshKey = meshType === "unstructured" ? "unstructured" : "structured";
  const defaults = MODULE_VIEW_DEFAULTS[moduleId]?.[meshKey] ?? null;
  return defaults ? structuredClone(defaults) : undefined;
}
