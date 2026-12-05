import {
  buildClearDiagnosticsEdits,
  CASE_MASTER_FILE,
  defaultModuleFileContent,
  isCheckpointRequested,
  parseBundleFileDoc,
  resolveActiveCtMhdState,
  UNSTRUCTURED_ALLOWED_INITIALIZERS,
  validHydroRiemannSolvers,
} from "../../lib/caseConfig";
import type { CaseDocument, FileFieldEdit } from "../../types";
import { Field, FieldGroup, SelectField, ToggleField } from "../FormControls";
import { type CaseEditorProps, getActiveModuleList, orderModules } from "./shared";

function OutputFields({
  document,
  onFileEdits,
}: {
  document: CaseDocument;
  onFileEdits: (edits: FileFieldEdit[]) => void;
}) {
  const output = document.output ?? {};
  const rmhdOrder1 = document.physics?.equations === "RMHD" && document.numerics?.order === 1;
  return (
    <FieldGroup title="输出">
      <Field
        label="目录"
        value={output.directory ?? "PLT"}
        onChange={(v) => onFileEdits([{ file: CASE_MASTER_FILE, path: ["output", "directory"], value: v }])}
      />
      <ToggleField
        checked={rmhdOrder1 ? false : (output.write ?? true)}
        disabled={rmhdOrder1}
        detail={rmhdOrder1 ? "RMHD 一阶兼容模式要求关闭字段输出" : undefined}
        label="写出结果"
        onChange={(v) => onFileEdits([{ file: CASE_MASTER_FILE, path: ["output", "write"], value: v }])}
      />
    </FieldGroup>
  );
}

export function SetupSection({ bundle, document, onFileEdits, onNotice }: CaseEditorProps) {
  const backend = document!.backend ?? {};
  const rmhd = document!.physics?.equations === "RMHD";
  const setCase = (path: string[], value: unknown) =>
    onFileEdits([{ file: CASE_MASTER_FILE, path, value }]);

  const handleMeshTypeChange = (nextMeshType: string) => {
    const edits: FileFieldEdit[] = [
      { file: CASE_MASTER_FILE, path: ["backend", "mesh_type"], value: nextMeshType },
    ];
    const masterDoc = parseBundleFileDoc(bundle, CASE_MASTER_FILE);
    const { list, explicit } = getActiveModuleList(bundle, document!);
    const parallel = masterDoc.parallel as Record<string, unknown> | undefined;
    const rawBoundaries = masterDoc.mesh?.boundaries ?? document!.mesh?.boundaries ?? {};

    if (nextMeshType === "unstructured") {
      const checkpoint = (masterDoc.checkpoint ?? document!.checkpoint) as Record<string, unknown> | undefined;
      if (isCheckpointRequested(checkpoint) && String(backend.device ?? "auto").toLowerCase() === "auto") {
        edits.push({ file: CASE_MASTER_FILE, path: ["backend", "device"], value: "cpu" });
        onNotice?.("非结构网格启用 checkpoint/restart 时不支持 auto 设备，已将 backend.device 切换为 cpu");
      }
      const nextSet = new Set(list.filter((id) => id !== "implicit_solver" && id !== "relativistic_mhd"));
      if (!nextSet.has("hydro")) nextSet.add("hydro");
      if (explicit || list.includes("implicit_solver") || list.includes("relativistic_mhd") || !list.includes("hydro")) {
        edits.push({
          file: CASE_MASTER_FILE,
          path: ["modules"],
          value: { enabled: orderModules(nextSet) },
        });
      }
      if (masterDoc.structured !== undefined || document!.structured !== undefined) {
        edits.push({ file: CASE_MASTER_FILE, path: ["structured"], value: undefined });
      }
      for (const modId of [
        "hydro",
        "viscous_turbulence",
        "electromagnetics",
        "resistive_mhd",
        "flow_control_sources",
      ]) {
        if (!nextSet.has(modId)) continue;
        const fileName = `${modId}.toml`;
        if (bundle?.files[fileName] !== undefined) {
          const modDoc = parseBundleFileDoc(bundle, fileName);
          if (modDoc.structured !== undefined) {
            edits.push({ file: fileName, path: ["structured"], value: undefined });
          }
        }
      }
      if (nextSet.has("diagnostics_monitors") && bundle?.files["diagnostics_monitors.toml"] !== undefined) {
        edits.push(...buildClearDiagnosticsEdits(bundle, "all"));
      }
      if (
        parallel?.partitioner !== undefined &&
        String(parallel.partitioner).toLowerCase() !== "metis"
      ) {
        edits.push({ file: CASE_MASTER_FILE, path: ["parallel", "partitioner"], value: "metis" });
      }
      const nextKind = document!.mesh?.kind === "hdf5" ? "cartesian" : (document!.mesh?.kind ?? "cartesian");
      if (document!.mesh?.kind === "hdf5") {
        edits.push({ file: CASE_MASTER_FILE, path: ["mesh", "kind"], value: "cartesian" });
        if (masterDoc.mesh?.path !== undefined || document!.mesh?.path !== undefined) {
          edits.push({ file: CASE_MASTER_FILE, path: ["mesh", "path"], value: undefined });
        }
      }
      const hydroDoc = parseBundleFileDoc(bundle, "hydro.toml");
      const emDoc = parseBundleFileDoc(bundle, "electromagnetics.toml");
      const wasRmhd =
        list.includes("relativistic_mhd") ||
        document!.physics?.equations === "RMHD" ||
        String(hydroDoc.physics?.equations ?? "").toUpperCase() === "RMHD";
      const nextUnstructuredMhd =
        !wasRmhd &&
        nextSet.has("electromagnetics") &&
        (document!.physics?.equations === "MHD" ||
          emDoc.physics?.equations === "MHD" ||
          bundle?.files["electromagnetics.toml"] === undefined);
      const willResetToCompressible =
        wasRmhd ||
        bundle?.files["hydro.toml"] === undefined;
      const curInit = String(masterDoc.initializer ?? document!.initializer ?? "").trim();
      const allowedInits = nextUnstructuredMhd
        ? Array.from(UNSTRUCTURED_ALLOWED_INITIALIZERS)
        : ["Sod", "TGV"];
      if (curInit.length > 0 && !allowedInits.includes(curInit)) {
        edits.push({ file: CASE_MASTER_FILE, path: ["initializer"], value: "Sod" });
      }
      if (nextKind === "cartesian") {
        const wallTemp = Number(hydroDoc.physics?.wall_temperature ?? document!.physics?.wall_temperature ?? 0);
        const boundaryMap: Record<string, string> = {
          isothermal_wall: wallTemp > 0 ? "no_slip_wall" : "slip_wall",
          wall: wallTemp > 0 ? "no_slip_wall" : "slip_wall",
          adiabatic_wall: "slip_wall",
          outflow: "supersonic_outflow",
          mhd_wall: "slip_wall",
          mhd_insulating_wall: "slip_wall",
          mhd_outflow: "zero_gradient",
        };
        const mhdAllowed = new Set(["zero_gradient", "periodic", "supersonic_outflow"]);
        for (const face of ["xlo", "xhi", "ylo", "yhi", "zlo", "zhi"] as const) {
          const cur = rawBoundaries[face];
          if (nextUnstructuredMhd) {
            if (cur && !mhdAllowed.has(cur)) {
              edits.push({
                file: CASE_MASTER_FILE,
                path: ["mesh", "boundaries", face],
                value: "zero_gradient",
              });
            }
          } else if (cur && boundaryMap[cur]) {
            edits.push({
              file: CASE_MASTER_FILE,
              path: ["mesh", "boundaries", face],
              value: boundaryMap[cur],
            });
          }
        }
      }
      const hydroEnsure = defaultModuleFileContent("hydro", "unstructured");
      if (willResetToCompressible) {
        edits.push({
          file: "hydro.toml",
          path: ["physics", "equations"],
          value: "compressible",
          ensureContent: hydroEnsure,
        });
      }
      const hydroOrder = hydroDoc.numerics?.order;
      if (hydroOrder !== 1 && hydroOrder !== 2) {
        edits.push({
          file: "hydro.toml",
          path: ["numerics", "order"],
          value: 2,
          ensureContent: hydroEnsure,
        });
      }
      const validRiemann = validHydroRiemannSolvers("unstructured", nextUnstructuredMhd);
      if (!hydroDoc.numerics?.riemann || !validRiemann.includes(hydroDoc.numerics.riemann)) {
        edits.push({
          file: "hydro.toml",
          path: ["numerics", "riemann"],
          value: "rusanov",
          ensureContent: hydroEnsure,
        });
      }
      if (typeof hydroDoc.physics?.gamma === "number" && hydroDoc.physics.gamma <= 1) {
        edits.push({
          file: "hydro.toml",
          path: ["physics", "gamma"],
          value: 1.4,
          ensureContent: hydroEnsure,
        });
      }
    } else if (nextMeshType === "structured") {
      const nextKind =
        document!.mesh?.kind === "openfoam" ? "cartesian" : (document!.mesh?.kind ?? "cartesian");
      if (document!.mesh?.kind === "openfoam") {
        edits.push({ file: CASE_MASTER_FILE, path: ["mesh", "kind"], value: "cartesian" });
        if (masterDoc.mesh?.path !== undefined || document!.mesh?.path !== undefined) {
          edits.push({ file: CASE_MASTER_FILE, path: ["mesh", "path"], value: undefined });
        }
      }
      if (
        parallel?.partitioner !== undefined &&
        !["auto", "manual"].includes(String(parallel.partitioner).toLowerCase())
      ) {
        edits.push({ file: CASE_MASTER_FILE, path: ["parallel", "partitioner"], value: "auto" });
      }
      if (masterDoc.checkpoint !== undefined && !list.includes("relativistic_mhd")) {
        edits.push({ file: CASE_MASTER_FILE, path: ["checkpoint"], value: undefined });
      }
      const nextBoundaries = { ...rawBoundaries };
      if (nextKind === "cartesian") {
        for (const face of ["xlo", "xhi", "ylo", "yhi", "zlo", "zhi"] as const) {
          if (nextBoundaries[face] === "no_slip_wall") {
            nextBoundaries[face] = "isothermal_wall";
            edits.push({
              file: CASE_MASTER_FILE,
              path: ["mesh", "boundaries", face],
              value: "isothermal_wall",
            });
          }
        }
      }
      if (masterDoc.structured?.precision === undefined) {
        edits.push({ file: CASE_MASTER_FILE, path: ["structured", "precision"], value: "float64" });
      }
      if (masterDoc.structured?.ghost_width === undefined) {
        edits.push({ file: CASE_MASTER_FILE, path: ["structured", "ghost_width"], value: 4 });
      }
      if (masterDoc.structured?.periodic === undefined) {
        edits.push({
          file: CASE_MASTER_FILE,
          path: ["structured", "periodic"],
          value: [
            nextBoundaries.xlo === "periodic" && nextBoundaries.xhi === "periodic",
            nextBoundaries.ylo === "periodic" && nextBoundaries.yhi === "periodic",
            nextBoundaries.zlo === "periodic" && nextBoundaries.zhi === "periodic",
          ],
        });
      }
      if (list.includes("viscous_turbulence") && bundle?.files["viscous_turbulence.toml"] !== undefined) {
        const viscDoc = parseBundleFileDoc(bundle, "viscous_turbulence.toml");
        if (viscDoc.physics?.sutherland_constant !== undefined) {
          edits.push({
            file: "viscous_turbulence.toml",
            path: ["physics", "sutherland_constant"],
            value: undefined,
          });
        }
        if (viscDoc.physics?.sutherland_temperature !== undefined) {
          edits.push({
            file: "viscous_turbulence.toml",
            path: ["physics", "sutherland_temperature"],
            value: undefined,
          });
        }
      }
      if (!list.includes("relativistic_mhd")) {
        const hydroDoc = parseBundleFileDoc(bundle, "hydro.toml");
        const hydroEnsure = defaultModuleFileContent("hydro", "structured");
        if (hydroDoc.numerics?.order !== 7) {
          edits.push({
            file: "hydro.toml",
            path: ["numerics", "order"],
            value: 7,
            ensureContent: hydroEnsure,
          });
        }
        const isMhd = list.includes("electromagnetics");
        const ctState = resolveActiveCtMhdState(bundle, list);
        const validRiemann = validHydroRiemannSolvers("structured", isMhd, ctState);
        if (!hydroDoc.numerics?.riemann || !validRiemann.includes(hydroDoc.numerics.riemann)) {
          edits.push({
            file: "hydro.toml",
            path: ["numerics", "riemann"],
            value: isMhd ? "hlld" : "hllc",
            ensureContent: hydroEnsure,
          });
        }
      }
    }
    if (edits.length > 1) {
      onNotice?.(`已切换至 ${nextMeshType} 后端并自动对齐不兼容配置`);
    }
    onFileEdits(edits);
  };

  const handleDeviceChange = (v: string) => {
    const edits: FileFieldEdit[] = [{ file: CASE_MASTER_FILE, path: ["backend", "device"], value: v }];
    const parallel = document!.parallel as Record<string, unknown> | undefined;
    if (rmhd && v === "cpu" && parallel?.gpu_aware === true) {
      edits.push({ file: CASE_MASTER_FILE, path: ["parallel", "gpu_aware"], value: false });
      onNotice?.("切换至 CPU 设备后已自动关闭 gpu_aware");
    }
    if (rmhd && (v === "cuda" || v === "rocm")) {
      const rmhdEnsure = defaultModuleFileContent("relativistic_mhd", "structured");
      const rmhdDoc = parseBundleFileDoc(bundle, "relativistic_mhd.toml");
      if (rmhdDoc.numerics?.order !== 2) {
        edits.push({ file: "relativistic_mhd.toml", path: ["numerics", "order"], value: 2, ensureContent: rmhdEnsure });
      }
      if (document!.structured?.ghost_width === undefined || Number(document!.structured.ghost_width) < 2) {
        edits.push({ file: CASE_MASTER_FILE, path: ["structured", "ghost_width"], value: 2 });
      }
      const rawExt = document!.structured?.extensions;
      if (Array.isArray(rawExt) && rawExt.length > 0) {
        edits.push({ file: CASE_MASTER_FILE, path: ["structured", "extensions"], value: undefined });
      }
      if (v === "rocm" && document!.structured?.precision === "float32") {
        edits.push({ file: CASE_MASTER_FILE, path: ["structured", "precision"], value: "float64" });
      }
      const curCells = document!.mesh?.cells ?? [1, 1, 1];
      const dim = (curCells[2] ?? 1) > 1 ? 3 : (curCells[1] ?? 1) > 1 ? 2 : 1;
      if (dim === 1 && (curCells[0] ?? 1) < 4) {
        edits.push({ file: CASE_MASTER_FILE, path: ["mesh", "cells"], value: [4, curCells[1] ?? 1, curCells[2] ?? 1] });
      }
      if (String(document!.initializer ?? "") === "RMHDCustom") {
        edits.push({ file: CASE_MASTER_FILE, path: ["initializer"], value: "RMHDUniform" });
      }
      if (edits.length > 1) {
        onNotice?.("已根据 RMHD GPU 设备限制自动调整阶数/精度/扩展/单元数");
      }
    }
    onFileEdits(edits);
  };

  const unstructCheckpoint =
    !rmhd &&
    (backend.mesh_type ?? "unstructured") === "unstructured" &&
    isCheckpointRequested(document!.checkpoint as Record<string, unknown> | undefined);
  const deviceOptions: Array<[string, string]> = rmhd || unstructCheckpoint
    ? [["cpu", "CPU"], ["cuda", "CUDA"], ["rocm", "ROCm"]]
    : [["auto", "自动"], ["cpu", "CPU"], ["cuda", "CUDA"], ["rocm", "ROCm"]];

  return (
    <>
      <FieldGroup title="算例标识" caption="写入 case.toml：运行记录与输出目录使用这些名称">
        <Field label="名称" value={document!.name ?? ""} onChange={(v) => setCase(["name"], v)} />
        <Field label="初始化器" value={document!.initializer ?? ""} onChange={(v) => setCase(["initializer"], v)} />
      </FieldGroup>
      <FieldGroup title="计算后端">
        <SelectField
          label="网格后端"
          value={backend.mesh_type ?? "unstructured"}
          options={[["unstructured", "非结构"], ["structured", "结构"]]}
          onChange={handleMeshTypeChange}
        />
        <SelectField
          label="设备"
          value={backend.device ?? (rmhd ? "cpu" : "auto")}
          options={deviceOptions}
          onChange={handleDeviceChange}
        />
      </FieldGroup>
      <OutputFields document={document!} onFileEdits={onFileEdits} />
    </>
  );
}
