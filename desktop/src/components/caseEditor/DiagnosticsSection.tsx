import { useEffect, useRef, useState } from "react";
import {
  buildClearDiagnosticsEdits,
  buildDisableDiagnosticsEdits,
  CASE_MASTER_FILE,
  defaultModuleFileContent,
  parseBundleFileDoc,
  parseCaseSource,
} from "../../lib/caseConfig";
import type { FileFieldEdit } from "../../types";
import { Field, FieldGroup, ToggleField } from "../FormControls";
import { type CaseEditorProps, getActiveModuleList, orderModules } from "./shared";

function ExtensionsInput({
  extensions,
  onChangeItems,
}: {
  extensions: string[];
  onChangeItems: (items: string[]) => void;
}) {
  const [extDraft, setExtDraft] = useState(() => extensions.join(", "));
  const extFocusedRef = useRef(false);
  const extPropKey = extensions.join("\0");

  useEffect(() => {
    if (!extFocusedRef.current) {
      setExtDraft(extPropKey ? extPropKey.split("\0").join(", ") : "");
    }
  }, [extPropKey]);

  return (
    <label className="form-field">
      <span>扩展脚本 (逗号分隔)</span>
      <input
        onBlur={() => {
          extFocusedRef.current = false;
          setExtDraft(extensions.join(", "));
        }}
        onChange={(event) => {
          const raw = event.target.value;
          setExtDraft(raw);
          const items = raw.split(",").map((s) => s.trim()).filter(Boolean);
          onChangeItems(items);
        }}
        onFocus={() => {
          extFocusedRef.current = true;
        }}
        type="text"
        value={extDraft}
      />
    </label>
  );
}

export function DiagnosticsSection({ bundle, document, onFileEdits }: CaseEditorProps) {
  const meshType = document!.backend?.mesh_type ?? "unstructured";
  const structured = meshType === "structured";
  const rmhd = document!.physics?.equations === "RMHD";
  const { list: activeModules } = getActiveModuleList(bundle, document!);
  const diagEnabled = activeModules.includes("diagnostics_monitors");
  const emEnabled = activeModules.includes("electromagnetics");
  const params = (document!.structured?.parameters ?? {}) as Record<string, unknown>;
  const rawExtensions = document!.structured?.extensions;
  const extensions = Array.isArray(rawExtensions) ? rawExtensions.map((item) => String(item)) : [];

  let diagDoc: Record<string, Record<string, unknown>> = {};
  const diagSource = bundle?.files["diagnostics_monitors.toml"];
  if (diagSource !== undefined && diagSource.trim().length > 0) {
    try {
      diagDoc = parseCaseSource(diagSource) as Record<string, Record<string, unknown>>;
    } catch {
      diagDoc = {};
    }
  }

  const readDiag = (section: string, key: string, fallback: unknown): unknown => {
    const subVal = diagDoc[section]?.[key];
    if (subVal !== undefined) return subVal;
    const paramVal = params[key];
    return paramVal !== undefined ? paramVal : fallback;
  };

  const toggleModule = (enable: boolean) => {
    const base = new Set(activeModules);
    if (enable) base.add("diagnostics_monitors");
    else base.delete("diagnostics_monitors");
    const next = orderModules(base);
    if (next.length === 0) return;
    const edits: FileFieldEdit[] = [
      { file: CASE_MASTER_FILE, path: ["modules"], value: { enabled: next } },
    ];
    if (enable) {
      if (bundle?.files["diagnostics_monitors.toml"] === undefined) {
        edits.push({
          file: "diagnostics_monitors.toml",
          ensureContent: defaultModuleFileContent("diagnostics_monitors", meshType),
        });
      } else if (!structured || rmhd) {
        edits.push(...buildClearDiagnosticsEdits(bundle, "all"));
      } else if (!emEnabled) {
        edits.push(...buildClearDiagnosticsEdits(bundle, "ct_only"));
      } else if (next.includes("implicit_solver")) {
        if (diagDoc.ct_capture?.ct_em_final_write_report !== undefined) {
          edits.push({ file: "diagnostics_monitors.toml", path: ["ct_capture", "ct_em_final_write_report"], value: undefined });
        }
      }
      if (next.includes("implicit_solver")) {
        if (params.ct_em_final_write_report !== undefined) {
          edits.push({ file: CASE_MASTER_FILE, path: ["structured", "parameters", "ct_em_final_write_report"], value: undefined });
        }
        const envMap = document!.environment as Record<string, unknown> | undefined;
        if (envMap?.OPENCFD_CT_EM_FINAL_WRITE_REPORT !== undefined) {
          edits.push({ file: CASE_MASTER_FILE, path: ["environment", "OPENCFD_CT_EM_FINAL_WRITE_REPORT"], value: undefined });
        }
      }
    } else {
      edits.push(...buildDisableDiagnosticsEdits(bundle));
    }
    onFileEdits(edits);
  };

  const setDiag = (section: string, key: string, value: unknown) =>
    onFileEdits([
      {
        file: "diagnostics_monitors.toml",
        path: [section, key],
        value,
        ensureContent: defaultModuleFileContent("diagnostics_monitors", meshType),
      },
    ]);
  const setDiagPairs = (pairs: Array<[string, string, unknown]>) =>
    onFileEdits(
      pairs.map(([section, key, value]) => ({
        file: "diagnostics_monitors.toml",
        path: [section, key],
        value,
        ensureContent: defaultModuleFileContent("diagnostics_monitors", meshType),
      })),
    );
  const toggleCtFluxCapture = (
    key: "ct_em_flux_capture" | "ct_producer_flux_capture",
    enabled: boolean,
  ) => {
    const diagEnsure = defaultModuleFileContent("diagnostics_monitors", meshType);
    const edits: FileFieldEdit[] = [
      {
        file: "diagnostics_monitors.toml",
        path: ["ct_capture", key],
        value: enabled,
        ensureContent: diagEnsure,
      },
    ];
    if (!enabled) {
      for (const depKey of ["ct_em_production_capture", "ct_em_final_write_report"] as const) {
        if (readDiag("ct_capture", depKey, false) === true) {
          edits.push({
            file: "diagnostics_monitors.toml",
            path: ["ct_capture", depKey],
            value: false,
            ensureContent: diagEnsure,
          });
        }
      }
      const envMap = parseBundleFileDoc(bundle, CASE_MASTER_FILE).environment as Record<string, unknown> | undefined;
      for (const envKey of ["OPENCFD_CT_EM_PRODUCTION_CAPTURE", "OPENCFD_CT_EM_FINAL_WRITE_REPORT"] as const) {
        if (envMap?.[envKey] !== undefined) {
          edits.push({ file: CASE_MASTER_FILE, path: ["environment", envKey], value: undefined });
        }
      }
    }
    onFileEdits(edits);
  };

  const device = String(document!.backend?.device ?? "").toLowerCase();
  const rmhdExtBlocked = document!.numerics?.order === 1 || device === "cuda" || device === "rocm";

  return (
    <>
      <FieldGroup
        title="诊断与监控模块 (diagnostics_monitors.toml)"
        caption="仅在启用后加载子功能配置与平均/审计缓冲区，关闭时不分配运行期监控内存。"
      >
        <ToggleField
          checked={diagEnabled}
          label="启用 diagnostics_monitors 模块"
          detail={diagEnabled ? "已启用：下方参数直接写入 diagnostics_monitors.toml" : "未启用：启用后可按求解器拓扑编辑监控子功能"}
          onChange={toggleModule}
        />
      </FieldGroup>
      {diagEnabled && !structured && (
        <FieldGroup
          title="非结构求解器说明"
          caption="diagnostics_monitors 下的时间平均、流场/CT 审计子段及 structured.extensions 仅适用于结构网格；当前为非结构算例。"
        >
          <p className="field-hint">
            当前算例使用非结构后端，不可写入结构化 diagnostics_monitors 子段或 structured.extensions。
          </p>
        </FieldGroup>
      )}
      {diagEnabled && structured && rmhd && (
        <FieldGroup
          title="RMHD 观测扩展 (case.toml)"
          caption="狭义相对论 RMHD 仅支持通过 case.toml 的 structured.extensions 注册扩展回调，不支持经典结构化平均或 CT 审计子开关。"
        >
          {rmhdExtBlocked ? (
            <p className="field-hint">
              当前 RMHD 一阶模式或 CUDA/ROCm GPU 后端不支持 structured.extensions 扩展脚本。
            </p>
          ) : (
            <ExtensionsInput
              extensions={extensions}
              onChangeItems={(items) =>
                onFileEdits([{ file: CASE_MASTER_FILE, path: ["structured", "extensions"], value: items }])
              }
            />
          )}
        </FieldGroup>
      )}
      {diagEnabled && structured && !rmhd && (
        <>
          <FieldGroup title="1. 时间平均 ([time_average])">
            <ToggleField
              checked={readDiag("time_average", "average", false) === true}
              label="启用时间平均"
              onChange={(v) => setDiag("time_average", "average", v)}
            />
            <ToggleField
              checked={readDiag("time_average", "avg_density_weighted", false) === true}
              label="密度加权 Favre 平均"
              onChange={(v) => setDiag("time_average", "avg_density_weighted", v)}
            />
            <Field
              label="平均累加间隔"
              type="number"
              step="1"
              value={Number(readDiag("time_average", "avg_step", 10))}
              onChange={(v) => setDiag("time_average", "avg_step", v)}
            />
            <Field
              label="平均归零周期"
              type="number"
              step="1"
              value={Number(readDiag("time_average", "avg_total", 1000))}
              onChange={(v) => setDiag("time_average", "avg_total", v)}
            />
            <Field
              label="平均输出目录"
              value={String(readDiag("time_average", "average_directory", ""))}
              onBlur={() => {
                const cur = String(readDiag("time_average", "average_directory", ""));
                const trimmed = cur.trim();
                if (trimmed !== cur) {
                  setDiag("time_average", "average_directory", trimmed ? trimmed : undefined);
                }
              }}
              onChange={(v) => {
                const raw = String(v);
                setDiag("time_average", "average_directory", raw.length > 0 ? raw : undefined);
              }}
            />
          </FieldGroup>
          <FieldGroup title="2. 流场与能谱监控 ([flow_monitors])">
            <ToggleField
              checked={readDiag("flow_monitors", "entropy", false) === true}
              label="熵监控"
              onChange={(v) => setDiag("flow_monitors", "entropy", v)}
            />
            <Field
              label="诊断步间隔"
              type="number"
              step="1"
              value={Number(readDiag("flow_monitors", "diagnostic_interval", 100))}
              onChange={(v) => setDiag("flow_monitors", "diagnostic_interval", v)}
            />
            <Field
              label="能谱计算间隔"
              type="number"
              step="1"
              value={Number(readDiag("flow_monitors", "spectrum_interval", 0))}
              onChange={(v) => setDiag("flow_monitors", "spectrum_interval", v)}
            />
          </FieldGroup>
          <FieldGroup title="3. 运行时稳定性检查 ([runtime_checks])">
            <ToggleField
              checked={readDiag("runtime_checks", "debug_nan", false) === true}
              label="NaN / Inf 检查"
              onChange={(v) => setDiag("runtime_checks", "debug_nan", v)}
            />
            <ToggleField
              checked={readDiag("runtime_checks", "debug_sync", false) === true}
              label="强制内核同步检查"
              onChange={(v) => setDiag("runtime_checks", "debug_sync", v)}
            />
            <ToggleField
              checked={readDiag("runtime_checks", "global_mass_audit", false) === true}
              label="全局质量守恒审计"
              onChange={(v) => setDiag("runtime_checks", "global_mass_audit", v)}
            />
            <ToggleField
              checked={readDiag("runtime_checks", "evolution_witness", false) === true}
              label="步间演化见证"
              onChange={(v) => setDiag("runtime_checks", "evolution_witness", v)}
            />
          </FieldGroup>
          {emEnabled && (
            <FieldGroup title="4. CT 能量与正定审计 ([ct_audits])">
              <ToggleField
                checked={readDiag("ct_audits", "ct_energy_budget", false) === true}
                label="CT 能量收支审计"
                onChange={(v) => setDiag("ct_audits", "ct_energy_budget", v)}
              />
              <ToggleField
                checked={readDiag("ct_audits", "ct_energy_audit", false) === true}
                label="CT 步间能量审计"
                onChange={(v) => setDiag("ct_audits", "ct_energy_audit", v)}
              />
              <ToggleField
                checked={readDiag("ct_audits", "ct_positivity_diagnostics", false) === true}
                label="CT 正定修正诊断"
                onChange={(v) => setDiag("ct_audits", "ct_positivity_diagnostics", v)}
              />
              <ToggleField
                checked={readDiag("ct_audits", "ct_lowbeta_diagnostics", false) === true}
                label="CT 低 β 双能量诊断"
                onChange={(v) => setDiag("ct_audits", "ct_lowbeta_diagnostics", v)}
              />
            </FieldGroup>
          )}
          <FieldGroup
            title={
              emEnabled
                ? "5. CT 通量捕获与观测扩展 ([ct_capture] & extensions)"
                : "4. 观测扩展 (extensions)"
            }
          >
            {emEnabled && (
              <>
                <ToggleField
                  checked={readDiag("ct_capture", "ct_em_flux_capture", false) === true}
                  label="CT 电磁通量捕获"
                  onChange={(v) => toggleCtFluxCapture("ct_em_flux_capture", v)}
                />
                <ToggleField
                  checked={readDiag("ct_capture", "ct_producer_flux_capture", false) === true}
                  label="CT 生产通量捕获"
                  onChange={(v) => toggleCtFluxCapture("ct_producer_flux_capture", v)}
                />
                <ToggleField
                  checked={readDiag("ct_capture", "ct_em_production_capture", false) === true}
                  label="CT 生产路径能量捕获"
                  onChange={(v) => {
                    if (v) {
                      setDiagPairs([
                        ["ct_capture", "ct_em_production_capture", true],
                        ["ct_capture", "ct_em_flux_capture", true],
                        ["ct_capture", "ct_producer_flux_capture", true],
                      ]);
                    } else {
                      setDiag("ct_capture", "ct_em_production_capture", false);
                    }
                  }}
                />
                <ToggleField
                  checked={readDiag("ct_capture", "ct_interface_trace", false) === true}
                  label="CT 界面状态追踪"
                  onChange={(v) => setDiag("ct_capture", "ct_interface_trace", v)}
                />
              </>
            )}
            <ExtensionsInput
              extensions={extensions}
              onChangeItems={(items) =>
                onFileEdits([{ file: CASE_MASTER_FILE, path: ["structured", "extensions"], value: items }])
              }
            />
          </FieldGroup>
        </>
      )}
    </>
  );
}
