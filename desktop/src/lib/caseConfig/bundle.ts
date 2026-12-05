import { parse, stringify } from "smol-toml";
import type { CaseBundle, CaseDocument, FileFieldEdit, ProgressPoint } from "../../types";
import { CASE_MASTER_FILE, MODULE_DEPENDENCIES, MODULE_ORDER } from "../desktopContract";

export const MAX_PROGRESS_POINTS = 2000;
export const STANDARD_AIR_SUTHERLAND = {
  sutherland_constant: 1.458e-6,
  sutherland_temperature: 110.4,
} as const;

export function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === "object" && !Array.isArray(value);
}

export function deepMergeInto(dest: Record<string, unknown>, src: Record<string, unknown>): void {
  for (const [key, value] of Object.entries(src)) {
    if (isPlainRecord(value) && isPlainRecord(dest[key])) {
      deepMergeInto(dest[key] as Record<string, unknown>, value);
    } else {
      dest[key] = structuredClone(value);
    }
  }
}

export function normalizeCaseName(raw: string): string {
  return raw.replace(/(?:\.toml)+$/, "");
}

export function parseCaseSource(source: string): CaseDocument {
  return parse(source) as unknown as CaseDocument;
}

export function stringifyCase(document: CaseDocument): string {
  const serialized = stringify(document as never).trim();
  return serialized ? `${serialized}\n` : "";
}

export function updateCaseValue(
  document: CaseDocument,
  path: string[],
  value: unknown,
): CaseDocument {
  const copy = structuredClone(document) as Record<string, unknown>;
  let current = copy;
  path.slice(0, -1).forEach((segment) => {
    if (!current[segment] || typeof current[segment] !== "object" || Array.isArray(current[segment])) {
      current[segment] = {};
    }
    current = current[segment] as Record<string, unknown>;
  });
  const leaf = path.at(-1)!;
  if (value === undefined) {
    delete current[leaf];
  } else {
    current[leaf] = value;
  }
  return copy as CaseDocument;
}

export function parseCaseBundle(bundle: CaseBundle): {
  docs: Record<string, Record<string, unknown>>;
  errors: Record<string, string>;
} {
  const docs: Record<string, Record<string, unknown>> = {};
  const errors: Record<string, string> = {};
  for (const [name, content] of Object.entries(bundle.files)) {
    try {
      docs[name] = parse(content) as unknown as Record<string, unknown>;
    } catch (error) {
      errors[name] = String(error);
    }
  }
  return { docs, errors };
}

export function hasLegacyBooleanModuleKeys(caseDoc: Record<string, unknown>): boolean {
  const raw = caseDoc.modules;
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    return false;
  }
  return Object.keys(raw as Record<string, unknown>).some((key) => key !== "enabled");
}

const KNOWN_MODULE_SET = new Set<string>(MODULE_ORDER);

export function expandModuleDependencies(modules: readonly string[]): string[] {
  const closure = new Set<string>();
  const queue: string[] = [];
  for (const item of modules) {
    const id = item.trim().toLowerCase();
    if (KNOWN_MODULE_SET.has(id) && !closure.has(id)) {
      closure.add(id);
      queue.push(id);
    }
  }
  while (queue.length > 0) {
    const current = queue.shift()!;
    for (const dep of MODULE_DEPENDENCIES[current] ?? []) {
      if (!closure.has(dep)) {
        closure.add(dep);
        queue.push(dep);
      }
    }
  }
  return MODULE_ORDER.filter((id) => closure.has(id));
}

export function parseModulesFromCaseDoc(caseDoc: Record<string, unknown>): {
  active: string[] | null;
  explicit: boolean;
  error?: string;
} {
  const raw = caseDoc.modules;
  if (raw === undefined) {
    return { active: null, explicit: false };
  }
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    return { active: [], explicit: true, error: "modules 必须是 TOML 表" };
  }
  const table = raw as Record<string, unknown>;
  const keys = Object.keys(table);
  if (keys.length === 0) {
    return { active: null, explicit: false };
  }

  let error: string | undefined;
  const set = new Set<string>();
  const hasEnabledKey = Object.prototype.hasOwnProperty.call(table, "enabled");
  let usedEnabled = false;

  if (hasEnabledKey) {
    if (!Array.isArray(table.enabled)) {
      return {
        active: [],
        explicit: true,
        error: "modules.enabled 必须是模块名字符串数组",
      };
    }
    usedEnabled = true;
    for (const item of table.enabled) {
      if (typeof item !== "string") {
        return {
          active: [],
          explicit: true,
          error: "modules.enabled 条目必须是字符串",
        };
      }
      const id = item.trim().toLowerCase();
      if (!KNOWN_MODULE_SET.has(id)) {
        error ??= `未知模块名称: ${item}`;
      } else {
        set.add(id);
      }
    }
  }

  const explicitDisabled = new Set<string>();
  for (const [rawKey, value] of Object.entries(table)) {
    if (rawKey === "enabled") continue;
    if (!KNOWN_MODULE_SET.has(rawKey)) {
      error ??= `未知模块开关: ${rawKey}`;
      continue;
    }
    if (typeof value !== "boolean") {
      error ??= `modules.${rawKey} 必须是布尔值`;
      continue;
    }
    if (value) {
      set.add(rawKey);
      explicitDisabled.delete(rawKey);
    } else {
      set.delete(rawKey);
      explicitDisabled.add(rawKey);
    }
  }

  if (!usedEnabled) {
    const queue = Array.from(set);
    while (queue.length > 0) {
      const id = queue.shift()!;
      for (const dep of MODULE_DEPENDENCIES[id] ?? []) {
        if (explicitDisabled.has(dep)) {
          error ??= `模块 ${dep} 是必填依赖，但被显式设为 false`;
          continue;
        }
        if (!set.has(dep)) {
          set.add(dep);
          queue.push(dep);
        }
      }
    }
  }

  if (set.size === 0 && !error) {
    error = "modules 配置至少需要启用一个基础物理模块";
  }

  const ordered = MODULE_ORDER.filter((id) => set.has(id));
  for (const id of set) {
    if (!MODULE_ORDER.includes(id)) {
      ordered.push(id);
    }
  }
  return error ? { active: ordered, explicit: true, error } : { active: ordered, explicit: true };
}

export function getActiveBundleFiles(
  bundle: CaseBundle | null | undefined,
  parsedDocs: Record<string, Record<string, unknown>>,
): Set<string> {
  const masterDoc = parsedDocs[CASE_MASTER_FILE];
  if (!masterDoc) {
    return new Set([CASE_MASTER_FILE]);
  }
  const parsedModules = parseModulesFromCaseDoc(masterDoc);
  if (parsedModules.explicit) {
    const active = new Set([CASE_MASTER_FILE]);
    for (const id of parsedModules.active ?? []) {
      active.add(`${id}.toml`);
    }
    return active;
  }
  return new Set(Object.keys(bundle?.files ?? { [CASE_MASTER_FILE]: "" }));
}

export function parseBundleFileDoc(
  bundle: CaseBundle | null | undefined,
  fileName: string,
): CaseDocument {
  const source = bundle?.files[fileName];
  if (source === undefined || source.trim().length === 0) {
    return {};
  }
  try {
    return parseCaseSource(source);
  } catch {
    return {};
  }
}

export function isCheckpointRequested(checkpoint: Record<string, unknown> | null | undefined): boolean {
  if (!checkpoint) return false;
  if (checkpoint.enabled === true) return true;
  return typeof checkpoint.restart === "string" && checkpoint.restart.trim().length > 0;
}

export function isModuleFileActive(file: string, activeModules?: readonly string[]): boolean {
  if (!activeModules || file === CASE_MASTER_FILE) return true;
  const modId = file.replace(/\.toml$/, "");
  return activeModules.includes(modId);
}

export function applyBundleEdits(bundle: CaseBundle, edits: FileFieldEdit[]): CaseBundle {
  const nextFiles = { ...bundle.files };
  for (const edit of edits) {
    if (nextFiles[edit.file] === undefined) {
      if (edit.ensureContent !== undefined) {
        nextFiles[edit.file] = edit.ensureContent;
      } else if (edit.path && edit.path.length > 0 && edit.value !== undefined) {
        nextFiles[edit.file] = "";
      } else {
        continue;
      }
    }
    if (edit.path && edit.path.length > 0) {
      let currentDoc: CaseDocument = {};
      if (nextFiles[edit.file].trim()) {
        try {
          currentDoc = parseCaseSource(nextFiles[edit.file]);
        } catch {
          // Preserve unparseable source (e.g., corrupted parked module) rather than crashing or wiping it.
          continue;
        }
      }
      const updated = updateCaseValue(currentDoc, edit.path, edit.value);
      nextFiles[edit.file] = stringifyCase(updated);
    }
  }
  return { files: nextFiles };
}

export function orderedBundleFiles(files: Record<string, string>): string[] {
  const names = new Set(Object.keys(files));
  const ordered: string[] = [];
  if (names.delete(CASE_MASTER_FILE)) ordered.push(CASE_MASTER_FILE);
  for (const id of MODULE_ORDER) {
    const file = `${id}.toml`;
    if (names.delete(file)) ordered.push(file);
  }
  for (const file of Array.from(names).sort()) {
    ordered.push(file);
  }
  return ordered;
}

export function parseProgressLine(line: string): ProgressPoint | null {
  const structured = line.match(
    /Step:\s*(\d+)\s+Time:\s*([\d.eE+-]+)\s+dt:\s*([\d.eE+-]+)/,
  );
  if (structured) {
    return {
      step: Number(structured[1]),
      time: Number(structured[2]),
      dt: Number(structured[3]),
    };
  }
  const unstructured = line.match(/Step\s+(\d+):\s+t=([\d.eE+-]+)/);
  if (unstructured) {
    return {
      step: Number(unstructured[1]),
      time: Number(unstructured[2]),
      dt: null,
    };
  }
  const caseStop = line.match(
    /CASE_STOP\b.*?\baccepted_steps=(\d+)\s+accepted_time=([\d.eE+-]+)(?:\s+last_dt=([^\s]+))?/,
  );
  if (caseStop) {
    const rawDt = caseStop[3];
    const parsedDt = rawDt !== undefined ? Number(rawDt) : Number.NaN;
    return {
      step: Number(caseStop[1]),
      time: Number(caseStop[2]),
      dt: Number.isFinite(parsedDt) && parsedDt > 0 ? parsedDt : null,
    };
  }
  const completed = line.match(/CASE_COMPLETE.*steps=(\d+)\s+time=([\d.eE+-]+)/);
  return completed
    ? { step: Number(completed[1]), time: Number(completed[2]), dt: null }
    : null;
}

export function appendProgressPoint(
  current: ProgressPoint[],
  point: ProgressPoint,
  maxPoints = MAX_PROGRESS_POINTS,
): ProgressPoint[] {
  const next =
    current.length > 0 && current[current.length - 1].step === point.step
      ? [
          ...current.slice(0, -1),
          {
            step: point.step,
            time: point.time,
            dt: point.dt ?? current[current.length - 1].dt,
          },
        ]
      : [...current, point];
  return maxPoints > 0 && next.length > maxPoints ? next.slice(-maxPoints) : next;
}
