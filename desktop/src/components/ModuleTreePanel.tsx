import { useEffect, useState } from "react";
import {
  buildCleanDisabledModuleParamsEdits,
  buildClearDiagnosticsEdits,
  buildClearEmEnvEdits,
  buildDisableCtEdits,
  buildDisableDiagnosticsEdits,
  buildDisableImplicitEdits,
  buildDisableResistiveEdits,
  buildEnableCtReconciliationEdits,
  buildEnableRmhdEdits,
  buildLeaveRmhdEdits,
  buildUnstructuredMhdBoundaryEdits,
  CASE_MASTER_FILE,
  defaultModuleFileContent,
  expandModuleDependencies,
  hasLegacyBooleanModuleKeys,
  MHD_ONLY_INITIALIZERS,
  parseBundleFileDoc,
  parseCaseSource,
  parseModulesFromCaseDoc,
  reconcileHydroRiemannForModules,
  UNSTRUCTURED_ALLOWED_INITIALIZERS,
} from "../lib/caseConfig";
import * as api from "../lib/workbenchApi";
import type { CaseBundle, CaseDocument, FileFieldEdit, SolverModuleInfo } from "../types";
import { FieldGroup, ToggleField } from "./FormControls";

interface ModuleTreePanelProps {
  workspace?: string;
  bundle: CaseBundle | null;
  document: CaseDocument;
  onFileEdits: (edits: FileFieldEdit[]) => void;
  onNotice?: (message: string) => void;
}

const categoryLabels: Record<string, string> = {
  core_fluid: "核心流体",
  fluid_transport: "粘性与湍流",
  mhd: "电磁与 MHD",
  relativistic: "狭义相对论 RMHD",
  time_integration: "隐式时间推进",
  sources_control: "源项与流动控制",
  diagnostics: "监控与诊断",
};

function resolveSelection(
  catalog: SolverModuleInfo[],
  current: Set<string>,
  target: SolverModuleInfo,
  enable: boolean,
): string[] {
  const byId = new Map(catalog.map((m) => [m.id, m]));
  const next = new Set(current);

  if (enable) {
    for (const conflict of target.conflicts_with) next.delete(conflict);
    for (const m of catalog) {
      if (m.conflicts_with.includes(target.id)) next.delete(m.id);
    }
    const queue = [target.id];
    while (queue.length > 0) {
      const id = queue.shift()!;
      if (next.has(id)) continue;
      next.add(id);
      const spec = byId.get(id);
      if (spec) {
        for (const dep of spec.depends_on) queue.push(dep);
      }
    }
    if (
      target.id !== "relativistic_mhd" &&
      next.size > 0 &&
      !next.has("hydro") &&
      !next.has("relativistic_mhd")
    ) {
      next.add("hydro");
    }
  } else {
    const queue = [target.id];
    while (queue.length > 0) {
      const id = queue.shift()!;
      if (!next.delete(id)) continue;
      for (const m of catalog) {
        if (next.has(m.id) && m.depends_on.includes(id)) queue.push(m.id);
      }
    }
  }

  return catalog.map((m) => m.id).filter((id) => next.has(id));
}

export function ModuleTreePanel({ workspace, bundle, document, onFileEdits, onNotice }: ModuleTreePanelProps) {
  const [catalog, setCatalog] = useState<SolverModuleInfo[]>(api.FALLBACK_SOLVER_MODULES);
  const [loadError, setLoadError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    setLoadError(null);
    void api
      .queryModules()
      .then((modules) => {
        if (active) setCatalog(modules);
      })
      .catch((cause: unknown) => {
        if (active) {
          setCatalog(api.FALLBACK_SOLVER_MODULES);
          setLoadError(String(cause));
        }
      });
    return () => {
      active = false;
    };
  }, [workspace]);

  const meshType = document.backend?.mesh_type ?? "unstructured";
  let masterDoc: Record<string, unknown> = document as Record<string, unknown>;
  const masterSource = bundle?.files[CASE_MASTER_FILE];
  if (masterSource !== undefined && masterSource.trim().length > 0) {
    try {
      masterDoc = parseCaseSource(masterSource) as Record<string, unknown>;
    } catch {
      masterDoc = document as Record<string, unknown>;
    }
  }
  const parsedModules = parseModulesFromCaseDoc(masterDoc);
  const isExplicit = parsedModules.explicit;
  const hasLegacyKeys = hasLegacyBooleanModuleKeys(masterDoc);
  const inferred = api.inferCaseModules(document);
  const activeList = isExplicit ? (parsedModules.active ?? []) : inferred;
  const activeSet = new Set(activeList);

  const ensureEditsForModules = (moduleIds: string[]): FileFieldEdit[] => {
    const edits: FileFieldEdit[] = [];
    for (const id of moduleIds) {
      const file = `${id}.toml`;
      if (bundle?.files[file] === undefined) {
        edits.push({
          file,
          ensureContent: defaultModuleFileContent(id, meshType),
        });
      }
    }
    return edits;
  };

  const handleModeToggle = (explicit: boolean) => {
    if (!explicit) return;
    onFileEdits([
      { file: CASE_MASTER_FILE, path: ["modules"], value: { enabled: [...inferred] } },
      ...ensureEditsForModules(inferred),
    ]);
  };

  const handleNormalizeModules = () => {
    const normalized = expandModuleDependencies(activeList);
    onFileEdits([
      { file: CASE_MASTER_FILE, path: ["modules"], value: { enabled: normalized } },
      ...ensureEditsForModules(normalized),
    ]);
  };

  const handleModuleToggle = (mod: SolverModuleInfo, enable: boolean) => {
    const baseSet = new Set(activeList);
    const updated = resolveSelection(catalog, baseSet, mod, enable);
    if (updated.length === 0) return;

    const wasRmhd =
      activeList.includes("relativistic_mhd") ||
      String(document.physics?.equations ?? "").toUpperCase() === "RMHD";
    const wasEm = activeList.includes("electromagnetics");
    const wasCt =
      wasEm &&
      !activeList.includes("implicit_solver") &&
      (bundle?.files["electromagnetics.toml"] === undefined ||
        parseBundleFileDoc(bundle, "electromagnetics.toml").physics?.ct !== false);
    const wasRes = activeList.includes("resistive_mhd");
    const wasDiag = activeList.includes("diagnostics_monitors");

    if (updated.includes("relativistic_mhd")) {
      if (!wasRmhd) {
        onFileEdits(buildEnableRmhdEdits(bundle, document, meshType, updated));
        onNotice?.("已切换至 RMHD 并自动对齐不兼容配置");
        return;
      }
      const rmhdDiagEdits: FileFieldEdit[] = [
        { file: CASE_MASTER_FILE, path: ["modules"], value: { enabled: updated } },
      ];
      if (wasDiag && !updated.includes("diagnostics_monitors")) {
        rmhdDiagEdits.push(...buildDisableDiagnosticsEdits(bundle));
      } else if (!wasDiag && updated.includes("diagnostics_monitors")) {
        if (bundle?.files["diagnostics_monitors.toml"] === undefined) {
          rmhdDiagEdits.push({
            file: "diagnostics_monitors.toml",
            ensureContent: defaultModuleFileContent("diagnostics_monitors", meshType),
          });
        } else {
          rmhdDiagEdits.push(...buildClearDiagnosticsEdits(bundle, "all"));
        }
      }
      onFileEdits(rmhdDiagEdits);
      return;
    }

    const edits: FileFieldEdit[] = [
      { file: CASE_MASTER_FILE, path: ["modules"], value: { enabled: updated } },
      ...ensureEditsForModules(updated),
      ...reconcileHydroRiemannForModules(bundle, meshType, updated, activeList),
    ];

    if (wasRmhd) {
      edits.push(...buildLeaveRmhdEdits(bundle, document, meshType, updated));
    } else if (wasEm && !updated.includes("electromagnetics")) {
      if (bundle?.files["hydro.toml"] !== undefined) {
        const parkedHydro = parseBundleFileDoc(bundle, "hydro.toml");
        const hydroEq = String(parkedHydro.physics?.equations ?? "").toUpperCase();
        if (hydroEq === "MHD" || hydroEq === "RMHD") {
          edits.push({
            file: "hydro.toml",
            path: ["physics", "equations"],
            value: "compressible",
            ensureContent: defaultModuleFileContent("hydro", meshType),
          });
        }
        const validOrders = meshType === "structured" ? [7] : [1, 2];
        const hydroOrder = parkedHydro.numerics?.order;
        if (hydroOrder !== undefined && !validOrders.includes(hydroOrder)) {
          edits.push({
            file: "hydro.toml",
            path: ["numerics", "order"],
            value: meshType === "structured" ? 7 : 2,
            ensureContent: defaultModuleFileContent("hydro", meshType),
          });
        }
        if (typeof parkedHydro.physics?.gamma === "number" && parkedHydro.physics.gamma <= 1) {
          edits.push({
            file: "hydro.toml",
            path: ["physics", "gamma"],
            value: 1.4,
            ensureContent: defaultModuleFileContent("hydro", meshType),
          });
          onNotice?.("离开 MHD 后，γ <= 1 已自动恢复为 1.4");
        }
      }
      const curInit = String(masterDoc.initializer ?? document.initializer ?? "").trim();
      if (MHD_ONLY_INITIALIZERS.has(curInit)) {
        edits.push({ file: CASE_MASTER_FILE, path: ["initializer"], value: "Sod" });
      }
      edits.push(
        ...buildDisableCtEdits(bundle, {
          clearCtDiagnostics: updated.includes("diagnostics_monitors"),
          activeModules: updated,
        }),
        ...buildClearEmEnvEdits(bundle),
      );
    } else if (wasRes && !updated.includes("resistive_mhd")) {
      edits.push(...buildDisableResistiveEdits(bundle, { activeModules: updated }));
    }

    if (activeList.includes("flow_control_sources") && !updated.includes("flow_control_sources")) {
      const curInit = String(masterDoc.initializer ?? document.initializer ?? "").trim();
      if (meshType === "structured" && (curInit === "HIT" || curInit === "MHDHIT")) {
        const nextInit = updated.includes("electromagnetics") ? "OrszagTang" : "Sod";
        edits.push({ file: CASE_MASTER_FILE, path: ["initializer"], value: nextInit });
        onNotice?.(`关闭 flow_control_sources 后已将 ${curInit} 初始化器切换为 ${nextInit}`);
      }
    }

    if (activeList.includes("viscous_turbulence") && !updated.includes("viscous_turbulence")) {
      const curInit = String(masterDoc.initializer ?? document.initializer ?? "").trim();
      if (curInit === "PipeFlow" || curInit === "FlatPlate") {
        edits.push({ file: CASE_MASTER_FILE, path: ["initializer"], value: "Sod" });
        onNotice?.(`关闭 viscous_turbulence 后已将 ${curInit} 初始化器切换为 Sod`);
      }
      for (const file of [CASE_MASTER_FILE, ...(updated.includes("flow_control_sources") ? ["flow_control_sources.toml"] : [])]) {
        if (bundle?.files[file] === undefined) continue;
        const fParams = parseBundleFileDoc(bundle, file).structured?.parameters as Record<string, unknown> | undefined;
        if (fParams && [1, 2, 3].includes(Number(fParams.forcing_mode))) {
          edits.push({ file, path: ["structured", "parameters", "forcing_mode"], value: undefined });
          if (fParams.flow_forcing === true) {
            edits.push({ file, path: ["structured", "parameters", "flow_forcing"], value: false });
          }
          onNotice?.("关闭 viscous_turbulence 后已清理粘性强迫模式参数");
        }
      }
    }

    if (!activeList.includes("implicit_solver") && updated.includes("implicit_solver")) {
      for (const file of [CASE_MASTER_FILE, "hydro.toml"]) {
        if (bundle?.files[file] === undefined) continue;
        const fParams = parseBundleFileDoc(bundle, file).structured?.parameters as Record<string, unknown> | undefined;
        if (fParams?.LTS === true) {
          edits.push({ file, path: ["structured", "parameters", "LTS"], value: false });
          onNotice?.("启用 implicit_solver 后已关闭互斥的 LTS 标志");
        }
      }
    } else if (activeList.includes("implicit_solver") && !updated.includes("implicit_solver")) {
      edits.push(...buildDisableImplicitEdits(bundle, { activeModules: updated }));
    }

    if (wasDiag && !updated.includes("diagnostics_monitors")) {
      edits.push(...buildDisableDiagnosticsEdits(bundle));
    } else if (!wasDiag && updated.includes("diagnostics_monitors")) {
      if (meshType === "unstructured") {
        edits.push(...buildClearDiagnosticsEdits(bundle, "all"));
      } else if (!updated.includes("electromagnetics")) {
        edits.push(...buildClearDiagnosticsEdits(bundle, "ct_only"));
      }
    }

    if (updated.includes("implicit_solver")) {
      if (updated.includes("diagnostics_monitors") && bundle?.files["diagnostics_monitors.toml"] !== undefined) {
        const diagDoc = parseBundleFileDoc(bundle, "diagnostics_monitors.toml") as Record<string, Record<string, unknown>>;
        if (diagDoc.ct_capture?.ct_em_final_write_report !== undefined) {
          edits.push({ file: "diagnostics_monitors.toml", path: ["ct_capture", "ct_em_final_write_report"], value: undefined });
        }
      }
      const mStructured = (masterDoc as CaseDocument).structured;
      const mParams = mStructured?.parameters as Record<string, unknown> | undefined;
      if (mParams?.ct_em_final_write_report !== undefined) {
        edits.push({ file: CASE_MASTER_FILE, path: ["structured", "parameters", "ct_em_final_write_report"], value: undefined });
      }
      const mEnv = (masterDoc as CaseDocument).environment as Record<string, unknown> | undefined;
      if (mEnv?.OPENCFD_CT_EM_FINAL_WRITE_REPORT !== undefined) {
        edits.push({ file: CASE_MASTER_FILE, path: ["environment", "OPENCFD_CT_EM_FINAL_WRITE_REPORT"], value: undefined });
      }
    }

    if (updated.includes("electromagnetics")) {
      if (bundle?.files["electromagnetics.toml"] !== undefined) {
        const parkedEm = parseBundleFileDoc(bundle, "electromagnetics.toml");
        if (parkedEm.physics?.equations !== "MHD") {
          edits.push({
            file: "electromagnetics.toml",
            path: ["physics", "equations"],
            value: "MHD",
            ensureContent: defaultModuleFileContent("electromagnetics", meshType),
          });
        }
      }
      if (!wasEm && meshType === "unstructured") {
        edits.push(...buildUnstructuredMhdBoundaryEdits(bundle, document));
        const curInit = String(masterDoc.initializer ?? document.initializer ?? "").trim();
        if (curInit.length > 0 && !UNSTRUCTURED_ALLOWED_INITIALIZERS.has(curInit)) {
          edits.push({ file: CASE_MASTER_FILE, path: ["initializer"], value: "Sod" });
        }
      }
      if (updated.includes("implicit_solver")) {
        const parkedEm = parseBundleFileDoc(bundle, "electromagnetics.toml");
        const ctEffective =
          bundle?.files["electromagnetics.toml"] === undefined ||
          parkedEm.physics?.ct !== false;
        if (ctEffective) {
          edits.push({
            file: "electromagnetics.toml",
            path: ["physics", "ct"],
            value: false,
            ensureContent: defaultModuleFileContent("electromagnetics", meshType),
          });
          edits.push(
            ...buildDisableCtEdits(bundle, {
              clearCtDiagnostics: updated.includes("diagnostics_monitors"),
              activeModules: updated,
            }),
          );
          onNotice?.("implicit_solver 与 CT 互斥：已自动关闭约束输运 CT 并清理相关参数");
        }
      }
      const nextEmDoc = parseBundleFileDoc(bundle, "electromagnetics.toml");
      const nextCt =
        !updated.includes("implicit_solver") &&
        (bundle?.files["electromagnetics.toml"] === undefined || nextEmDoc.physics?.ct !== false);
      if (!wasCt && nextCt) {
        const ctRecon = buildEnableCtReconciliationEdits(bundle, document, updated, meshType, { forceCt: true });
        edits.push(...ctRecon.edits);
        ctRecon.notices.forEach((msg) => onNotice?.(msg));
      }
    }

    const handledMasterParams = new Set(
      edits
        .filter((e) => e.file === CASE_MASTER_FILE && e.path?.length === 3 && e.path[0] === "structured" && e.path[1] === "parameters")
        .map((e) => e.path![2]),
    );
    for (const edit of buildCleanDisabledModuleParamsEdits(
      bundle,
      updated,
      wasEm && !updated.includes("electromagnetics") ? "compressible" : undefined,
    )) {
      if (edit.path?.[2] && !handledMasterParams.has(edit.path[2])) {
        edits.push(edit);
      }
    }

    for (const modId of [
      "hydro",
      "viscous_turbulence",
      "electromagnetics",
      "resistive_mhd",
      "flow_control_sources",
    ]) {
      if (activeList.includes(modId) || !updated.includes(modId)) continue;
      if (modId === "resistive_mhd") {
        const parkedEm = parseBundleFileDoc(bundle, "electromagnetics.toml");
        if (parkedEm.physics?.ct === false) {
          edits.push(...buildDisableResistiveEdits(bundle, { activeModules: updated }));
        }
      }
      const fileName = `${modId}.toml`;
      if (bundle?.files[fileName] === undefined) continue;
      const modDoc = parseBundleFileDoc(bundle, fileName);
      if (meshType === "unstructured" && modDoc.structured !== undefined) {
        edits.push({ file: fileName, path: ["structured"], value: undefined });
      }
      if (modId === "electromagnetics" && modDoc.physics?.ct === false) {
        edits.push(...buildDisableCtEdits(bundle, { activeModules: updated }));
      }
      if (modId === "resistive_mhd") {
        const resEnsure = defaultModuleFileContent("resistive_mhd", meshType);
        if (modDoc.physics?.resistive !== true) {
          edits.push({
            file: fileName,
            path: ["physics", "resistive"],
            value: true,
            ensureContent: resEnsure,
          });
        }
        if (typeof modDoc.physics?.resistivity !== "number" || modDoc.physics.resistivity <= 0) {
          edits.push({
            file: fileName,
            path: ["physics", "resistivity"],
            value: 1e-3,
            ensureContent: resEnsure,
          });
        }
      }
      if (modId === "viscous_turbulence") {
        const viscEnsure = defaultModuleFileContent("viscous_turbulence", meshType);
        if (modDoc.physics?.viscous !== true) {
          edits.push({
            file: fileName,
            path: ["physics", "viscous"],
            value: true,
            ensureContent: viscEnsure,
          });
        }
        if (meshType !== "unstructured") {
          if (modDoc.physics?.sutherland_constant !== undefined) {
            edits.push({ file: fileName, path: ["physics", "sutherland_constant"], value: undefined });
          }
          if (modDoc.physics?.sutherland_temperature !== undefined) {
            edits.push({ file: fileName, path: ["physics", "sutherland_temperature"], value: undefined });
          }
        }
      }
    }

    onFileEdits(edits);
  };

  return (
    <>
      <FieldGroup
        title="按需模块加载（Fluent 风格插件架构）"
        caption="仅解析与分配已启用模块；关闭未用模块可使非活动工作区保持 0-byte Nothing，停用模块文件保留在目录中。"
      >
        <ToggleField
          checked={isExplicit}
          disabled={isExplicit}
          label="显式配置 [modules]"
          detail={
            isExplicit
              ? `当前显式启用 ${activeList.length} 个模块（目录算例必须保留显式 [modules]）`
              : `当前为兼容旧配置的自动推断（${inferred.join(", ")}）`
          }
          onChange={handleModeToggle}
        />
        {parsedModules.error && (
          <p className="module-tree-warning" role="alert">
            [modules] 配置错误：{parsedModules.error}
          </p>
        )}
        {isExplicit && hasLegacyKeys && (
          <div className="form-field">
            <span>检测到布尔格式 [modules]</span>
            <button type="button" onClick={handleNormalizeModules}>
              规范化为 enabled 列表
            </button>
          </div>
        )}
      </FieldGroup>

      {loadError && (
        <p className="module-tree-warning" role="status">
          已回退内置模块清单（{loadError}）
        </p>
      )}

      <div className="module-tree-grid" role="group" aria-label="求解器模块列表">
        {catalog.map((mod) => {
          const checked = activeSet.has(mod.id);
          const topologyOk = mod.supported_topologies.includes(meshType);
          const soleCore = checked && (mod.id === "hydro" || mod.id === "relativistic_mhd");
          const disabled = (!topologyOk && !checked) || soleCore;
          return (
            <label
              key={mod.id}
              className={`module-card ${checked ? "active" : ""} ${!topologyOk ? "unsupported" : ""}`}
            >
              <div className="module-card-head">
                <input
                  type="checkbox"
                  aria-label={`${mod.id} ${mod.display_name}`}
                  checked={checked}
                  disabled={disabled}
                  onChange={(e) => handleModuleToggle(mod, e.target.checked)}
                />
                <span className="module-card-title">
                  <strong>{mod.display_name}</strong>
                  <code>{mod.id}</code>
                </span>
                <span className="module-badge">
                  {categoryLabels[mod.category] ?? mod.category}
                </span>
              </div>
              <p className="module-card-summary">{mod.summary}</p>
              <div className="module-card-meta">
                <span>
                  工作区: {mod.workspace_key ? (checked ? mod.workspace_key : "Nothing (0 B)") : "核心状态"}
                </span>
                {mod.depends_on.length > 0 && (
                  <span>依赖: {mod.depends_on.join(", ")}</span>
                )}
                {mod.conflicts_with.length > 0 && (
                  <span>互斥: {mod.conflicts_with.join(", ")}</span>
                )}
                {!topologyOk && (
                  <span className="module-topology-warn">当前 {meshType} 后端不支持</span>
                )}
              </div>
            </label>
          );
        })}
      </div>
    </>
  );
}
