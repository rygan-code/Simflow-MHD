import {
  CASE_MASTER_FILE,
  defaultModuleFileContent,
  isCheckpointRequested,
  resolveActiveCtMhdState,
  validHydroRiemannSolvers,
} from "../../lib/caseConfig";
import type { FileFieldEdit } from "../../types";
import { Field, FieldGroup, SelectField } from "../FormControls";
import { type CaseEditorProps, getActiveModuleList } from "./shared";

export function NumericsSection({ bundle, document, onFileEdits, onNotice }: CaseEditorProps) {
  const numerics = document!.numerics ?? {};
  const time = document!.time ?? {};
  const meshType = document!.backend?.mesh_type ?? "unstructured";
  const structured = meshType === "structured";
  const mhd = document!.physics?.equations === "MHD";
  const rmhd = document!.physics?.equations === "RMHD";
  const { list: activeModules } = getActiveModuleList(bundle, document!);
  const baseFile = rmhd ? "relativistic_mhd.toml" : "hydro.toml";
  const baseDefault = defaultModuleFileContent(rmhd ? "relativistic_mhd" : "hydro", meshType);
  const cells = document!.mesh?.cells ?? [1, 1, 1];
  const dim = (cells[2] ?? 1) > 1 ? 3 : (cells[1] ?? 1) > 1 ? 2 : 1;
  const device = String(document!.backend?.device ?? "").toLowerCase();
  const rawExtensions = document!.structured?.extensions;
  const hasExtensions = Array.isArray(rawExtensions) && rawExtensions.length > 0;
  const hasParallel = Boolean((document!.parallel as Record<string, unknown> | undefined)?.enabled);
  const hasCheckpoint = isCheckpointRequested(document!.checkpoint as Record<string, unknown> | undefined);
  const desiredInit = String(document!.initializer ?? "").trim();
  const rmhdAllowOrder1 =
    dim === 1 &&
    device !== "cuda" &&
    device !== "rocm" &&
    !hasExtensions &&
    !hasParallel &&
    !hasCheckpoint &&
    (desiredInit === "" || desiredInit === "RMHDUniform" || desiredInit === "RMHDAlfven");

  const orders: Array<[string, string]> = rmhd
    ? (rmhdAllowOrder1 ? [["1", "一阶"], ["2", "二阶 (MUSCL-MC)"]] : [["2", "二阶 (MUSCL-MC)"]])
    : structured
      ? [["7", "配置 order=7"]]
      : [["1", "一阶"], ["2", "二阶"]];
  const ctMhdState = resolveActiveCtMhdState(bundle, activeModules);
  const fluxNames = rmhd
    ? ["hll"]
    : validHydroRiemannSolvers(meshType, mhd, {
        ctEnabled: ctMhdState.ctEnabled,
        reconstruction: ctMhdState.reconstruction,
      });
  const fluxOptions: Array<[string, string]> = fluxNames.map((name) => [
    name,
    name === "rusanov" ? "Rusanov" : name.toUpperCase(),
  ]);

  const setNum = (key: string, value: unknown) =>
    onFileEdits([{ file: baseFile, path: ["numerics", key], value, ensureContent: baseDefault }]);
  const setTime = (key: string, value: unknown) =>
    onFileEdits([{ file: CASE_MASTER_FILE, path: ["time", key], value }]);

  const handleOrderChange = (v: string) => {
    const nextOrder = Number(v);
    const edits: FileFieldEdit[] = [
      { file: baseFile, path: ["numerics", "order"], value: nextOrder, ensureContent: baseDefault },
    ];
    if (rmhd && nextOrder === 1) {
      if (document!.output?.write !== false) {
        edits.push({ file: CASE_MASTER_FILE, path: ["output", "write"], value: false });
      }
      if (rawExtensions !== undefined) {
        edits.push({ file: CASE_MASTER_FILE, path: ["structured", "extensions"], value: undefined });
      }
      const checkpointDoc = document!.checkpoint as Record<string, unknown> | undefined;
      if (hasCheckpoint) {
        edits.push({ file: CASE_MASTER_FILE, path: ["checkpoint", "enabled"], value: false });
        if (checkpointDoc?.restart !== undefined) {
          edits.push({ file: CASE_MASTER_FILE, path: ["checkpoint", "restart"], value: undefined });
        }
      }
      const parallelDoc = document!.parallel as Record<string, unknown> | undefined;
      if (hasParallel || parallelDoc?.gpu_aware === true) {
        if (hasParallel) {
          edits.push({ file: CASE_MASTER_FILE, path: ["parallel", "enabled"], value: false });
        }
        if (parallelDoc?.gpu_aware === true) {
          edits.push({ file: CASE_MASTER_FILE, path: ["parallel", "gpu_aware"], value: false });
        }
        if (document!.structured?.rank_layout !== undefined) {
          edits.push({ file: CASE_MASTER_FILE, path: ["structured", "rank_layout"], value: undefined });
        }
        if ((document!.structured as Record<string, unknown> | undefined)?.block_grid !== undefined) {
          edits.push({ file: CASE_MASTER_FILE, path: ["structured", "block_grid"], value: undefined });
        }
      }
      if (edits.length > 1) {
        onNotice?.("RMHD 一阶兼容配置要求关闭字段输出/扩展/并行与断点");
      }
    }
    onFileEdits(edits);
  };

  return (
    <>
      <FieldGroup title="空间离散" caption="选项是配置选择，具名验证范围见“能力”；order不等于整体观测阶数。">
        <SelectField
          label="阶数"
          value={String(numerics.order ?? (rmhd ? (rmhdAllowOrder1 ? 1 : 2) : structured ? 7 : 2))}
          options={orders}
          onChange={handleOrderChange}
        />
        <SelectField
          label="Riemann"
          value={numerics.riemann ?? fluxNames[0]}
          options={fluxOptions}
          onChange={(v) => setNum("riemann", v)}
        />
        <Field label="CFL" type="number" step="any" value={numerics.cfl ?? 0.3} onChange={(v) => setNum("cfl", v)} />
        <Field
          label="密度下限"
          type="number"
          step="any"
          disabled={rmhd}
          value={numerics.density_floor ?? 0}
          onChange={(v) => setNum("density_floor", v)}
        />
        <Field
          label="压力下限"
          type="number"
          step="any"
          disabled={rmhd}
          value={numerics.pressure_floor ?? 0}
          onChange={(v) => setNum("pressure_floor", v)}
        />
      </FieldGroup>
      <FieldGroup title="时间与输出节奏 (case.toml)">
        <Field label="终止时间" type="number" step="any" value={time.final_time ?? 0.1} onChange={(v) => setTime("final_time", v)} />
        <Field label="最大步数" type="number" step="1" value={time.max_steps ?? 10000} onChange={(v) => setTime("max_steps", v)} />
        <Field label="输出间隔" type="number" step="1" value={time.output_interval ?? 100} onChange={(v) => setTime("output_interval", v)} />
      </FieldGroup>
    </>
  );
}
