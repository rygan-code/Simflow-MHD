import {
  CASE_MASTER_FILE,
  defaultModuleFileContent,
  defaultValidRmhdModes,
  isCheckpointRequested,
  parseBundleFileDoc,
  validRmhdModes,
} from "../../lib/caseConfig";
import type { FileFieldEdit } from "../../types";
import { Field, FieldGroup, SelectField, ToggleField, VectorField } from "../FormControls";
import type { CaseEditorProps } from "./shared";

const unstructuredBoundaryOptions: Array<[string, string]> = [
  ["zero_gradient", "Zero gradient"],
  ["periodic", "Periodic"],
  ["slip_wall", "Slip wall"],
  ["no_slip_wall", "No-slip isothermal wall"],
  ["symmetry", "Symmetry"],
  ["supersonic_outflow", "Supersonic outflow"],
];

const unstructuredMhdBoundaryOptions: Array<[string, string]> = [
  ["zero_gradient", "Zero gradient"],
  ["periodic", "Periodic"],
  ["supersonic_outflow", "Supersonic outflow"],
];

const structuredBoundaryOptions: Array<[string, string]> = [
  ...unstructuredBoundaryOptions.filter(([value]) => value !== "no_slip_wall"),
  ["isothermal_wall", "Isothermal wall"],
  ["adiabatic_wall", "Adiabatic wall"],
  ["mhd_wall", "MHD wall"],
  ["mhd_outflow", "MHD outflow"],
  ["mhd_insulating_wall", "MHD insulating wall"],
];

export function MeshSection({ bundle, document, onFileEdits, onNotice }: CaseEditorProps) {
  const mesh = document!.mesh ?? {};
  const boundaries = mesh.boundaries ?? {};
  const structured = document!.backend?.mesh_type === "structured";
  const rmhd = structured && document!.physics?.equations === "RMHD";
  const isUnstructuredMhd = !structured && document!.physics?.equations === "MHD";
  const kind = mesh.kind ?? "cartesian";
  const cells = mesh.cells ?? [1, 1, 1];
  const dim = (cells[2] ?? 1) > 1 ? 3 : (cells[1] ?? 1) > 1 ? 2 : 1;
  const device = String(document!.backend?.device ?? "").toLowerCase();
  const meshOptions: Array<[string, string]> = rmhd
    ? [["cartesian", "Cartesian"]]
    : structured
      ? [["cartesian", "Cartesian"], ["hdf5", "HDF5 多块网格"]]
      : [["cartesian", "Cartesian"], ["openfoam", "OpenFOAM"]];
  const boundaryChoices = rmhd
    ? ([["periodic", "Periodic"]] as Array<[string, string]>)
    : structured
      ? structuredBoundaryOptions
      : isUnstructuredMhd
        ? unstructuredMhdBoundaryOptions
        : unstructuredBoundaryOptions;
  const hasParallel = Boolean((document!.parallel as Record<string, unknown> | undefined)?.enabled);
  const hasCheckpoint = isCheckpointRequested(document!.checkpoint as Record<string, unknown> | undefined);
  const precisionOptions: Array<[string, string]> =
    rmhd && (dim >= 2 || device === "rocm" || hasParallel || hasCheckpoint)
      ? [["float64", "Float64"]]
      : [["float64", "Float64"], ["float32", "Float32"]];
  const setCase = (path: string[], value: unknown) =>
    onFileEdits([{ file: CASE_MASTER_FILE, path, value }]);

  const handleCellsChange = (v: number[]) => {
    if (!rmhd) {
      setCase(["mesh", "cells"], v);
      return;
    }
    const nextCells = [...v];
    const nextDim = (nextCells[2] ?? 1) > 1 ? 3 : (nextCells[1] ?? 1) > 1 ? 2 : 1;
    if (nextDim >= 2) {
      for (let i = 0; i < nextDim; i += 1) {
        if ((nextCells[i] ?? 1) < 3) {
          nextCells[i] = 4;
        }
      }
    } else if ((nextCells[0] ?? 1) < 4) {
      nextCells[0] = 4;
    }
    const edits: FileFieldEdit[] = [{ file: CASE_MASTER_FILE, path: ["mesh", "cells"], value: nextCells }];
    const nextInit =
      nextDim === 3
        ? "RMHDVolumeAlfven"
        : nextDim === 2
          ? "RMHDPlanarAlfven"
          : (nextDim !== dim ? "RMHDUniform" : (document!.initializer ?? "RMHDUniform"));
    if (nextDim !== dim && document!.initializer !== nextInit) {
      edits.push({ file: CASE_MASTER_FILE, path: ["initializer"], value: nextInit });
    }
    for (const file of [CASE_MASTER_FILE, "relativistic_mhd.toml"]) {
      if (bundle?.files[file] === undefined) continue;
      const fDoc = parseBundleFileDoc(bundle, file);
      const fParams = fDoc.structured?.parameters as Record<string, unknown> | undefined;
      if (!fParams) continue;
      if (nextDim !== 2 && fParams.rmhd_planar_modes !== undefined) {
        edits.push({ file, path: ["structured", "parameters", "rmhd_planar_modes"], value: undefined });
      } else if (nextDim === 2 && fParams.rmhd_planar_modes !== undefined && !validRmhdModes(fParams.rmhd_planar_modes, 2, nextCells)) {
        edits.push({ file, path: ["structured", "parameters", "rmhd_planar_modes"], value: defaultValidRmhdModes(2, nextCells) });
      }
      if (nextDim !== 3 && fParams.rmhd_volume_modes !== undefined) {
        edits.push({ file, path: ["structured", "parameters", "rmhd_volume_modes"], value: undefined });
      } else if (nextDim === 3 && fParams.rmhd_volume_modes !== undefined && !validRmhdModes(fParams.rmhd_volume_modes, 3, nextCells)) {
        edits.push({ file, path: ["structured", "parameters", "rmhd_volume_modes"], value: defaultValidRmhdModes(3, nextCells) });
      }
      if (nextDim >= 2) {
        for (const key of ["rmhd_contact_speed", "rmhd_contact_amplitude", "rmhd_riemann_left", "rmhd_riemann_right"] as const) {
          if (fParams[key] !== undefined) {
            edits.push({ file, path: ["structured", "parameters", key], value: undefined });
          }
        }
      } else if (nextDim === 1 && nextInit === "RMHDUniform" && fParams.rmhd_wave_amplitude !== undefined && fParams.rmhd_wave_amplitude !== 0) {
        edits.push({
          file,
          path: ["structured", "parameters", "rmhd_wave_amplitude"],
          value: file === CASE_MASTER_FILE ? undefined : 0.0,
        });
      }
    }
    if (nextDim !== dim) {
      if (nextDim >= 2) {
        const rmhdDoc = parseBundleFileDoc(bundle, "relativistic_mhd.toml");
        if (rmhdDoc.numerics?.order !== 2) {
          edits.push({
            file: "relativistic_mhd.toml",
            path: ["numerics", "order"],
            value: 2,
            ensureContent: defaultModuleFileContent("relativistic_mhd", "structured"),
          });
        }
        if (document!.structured?.precision === "float32") {
          edits.push({ file: CASE_MASTER_FILE, path: ["structured", "precision"], value: "float64" });
        }
      }
      const parallel = document!.parallel as Record<string, unknown> | undefined;
      if (hasParallel || parallel?.gpu_aware === true) {
        if (document!.structured?.rank_layout !== undefined) {
          edits.push({ file: CASE_MASTER_FILE, path: ["structured", "rank_layout"], value: undefined });
        }
        if ((document!.structured as Record<string, unknown> | undefined)?.block_grid !== undefined) {
          edits.push({ file: CASE_MASTER_FILE, path: ["structured", "block_grid"], value: undefined });
        }
        if (hasParallel) {
          edits.push({ file: CASE_MASTER_FILE, path: ["parallel", "enabled"], value: false });
        }
        if (parallel?.gpu_aware === true) {
          edits.push({ file: CASE_MASTER_FILE, path: ["parallel", "gpu_aware"], value: false });
        }
      }
      if (edits.length > 1) {
        onNotice?.("RMHD 网格维度变化，已同步初始化器与阶数/精度");
      }
    } else if (edits.length > 1) {
      onNotice?.("RMHD 网格单元数变化，已自动调整波长模态或参数");
    }
    onFileEdits(edits);
  };

  const rawPeriodic = document!.structured?.periodic;
  const periodicTuple: [boolean, boolean, boolean] = Array.isArray(rawPeriodic)
    ? [Boolean(rawPeriodic[0]), Boolean(rawPeriodic[1]), Boolean(rawPeriodic[2])]
    : [false, false, false];
  const axisPairs: ReadonlyArray<readonly [string, string]> = [
    ["xlo", "xhi"],
    ["ylo", "yhi"],
    ["zlo", "zhi"],
  ];

  const handleKindChange = (nextKind: string) => {
    const edits: FileFieldEdit[] = [{ file: CASE_MASTER_FILE, path: ["mesh", "kind"], value: nextKind }];
    if (nextKind === "cartesian") {
      if (mesh.path !== undefined) {
        edits.push({ file: CASE_MASTER_FILE, path: ["mesh", "path"], value: undefined });
      }
      if (structured) {
        const hasBoundaries = Object.keys(boundaries).length > 0;
        if (hasBoundaries) {
          const syncedPeriodic: [boolean, boolean, boolean] = [false, false, false];
          axisPairs.forEach(([lo, hi], idx) => {
            const loPer = boundaries[lo] === "periodic";
            const hiPer = boundaries[hi] === "periodic";
            if (loPer !== hiPer) {
              edits.push({
                file: CASE_MASTER_FILE,
                path: ["mesh", "boundaries", loPer ? hi : lo],
                value: "periodic",
              });
              syncedPeriodic[idx] = true;
            } else {
              syncedPeriodic[idx] = loPer && hiPer;
            }
          });
          if (
            syncedPeriodic[0] !== periodicTuple[0] ||
            syncedPeriodic[1] !== periodicTuple[1] ||
            syncedPeriodic[2] !== periodicTuple[2]
          ) {
            edits.push({ file: CASE_MASTER_FILE, path: ["structured", "periodic"], value: syncedPeriodic });
          }
        } else if (periodicTuple.some(Boolean)) {
          edits.push({
            file: CASE_MASTER_FILE,
            path: ["mesh", "boundaries"],
            value: {
              xlo: periodicTuple[0] ? "periodic" : "zero_gradient",
              xhi: periodicTuple[0] ? "periodic" : "zero_gradient",
              ylo: periodicTuple[1] ? "periodic" : "zero_gradient",
              yhi: periodicTuple[1] ? "periodic" : "zero_gradient",
              zlo: periodicTuple[2] ? "periodic" : "zero_gradient",
              zhi: periodicTuple[2] ? "periodic" : "zero_gradient",
            },
          });
        }
      }
    }
    onFileEdits(edits);
  };

  const handleBoundaryChange = (face: string, value: string) => {
    const edits: FileFieldEdit[] = [{ file: CASE_MASTER_FILE, path: ["mesh", "boundaries", face], value }];
    if (kind === "cartesian") {
      const nextBounds: Record<string, string> = { ...boundaries, [face]: value };
      const axisIndex = face.startsWith("x") ? 0 : face.startsWith("y") ? 1 : 2;
      const [lo, hi] = axisPairs[axisIndex];
      const opp = face === lo ? hi : lo;
      if (value === "periodic" && nextBounds[opp] !== "periodic") {
        nextBounds[opp] = "periodic";
        edits.push({ file: CASE_MASTER_FILE, path: ["mesh", "boundaries", opp], value: "periodic" });
      } else if (value !== "periodic" && boundaries[face] === "periodic" && nextBounds[opp] === "periodic") {
        nextBounds[opp] = "zero_gradient";
        edits.push({ file: CASE_MASTER_FILE, path: ["mesh", "boundaries", opp], value: "zero_gradient" });
      }
      if (structured) {
        const nextPeriodic: [boolean, boolean, boolean] = [
          nextBounds.xlo === "periodic" && nextBounds.xhi === "periodic",
          nextBounds.ylo === "periodic" && nextBounds.yhi === "periodic",
          nextBounds.zlo === "periodic" && nextBounds.zhi === "periodic",
        ];
        if (
          nextPeriodic[0] !== periodicTuple[0] ||
          nextPeriodic[1] !== periodicTuple[1] ||
          nextPeriodic[2] !== periodicTuple[2]
        ) {
          edits.push({ file: CASE_MASTER_FILE, path: ["structured", "periodic"], value: nextPeriodic });
        }
      } else if (
        value === "no_slip_wall" &&
        !(typeof document!.physics?.wall_temperature === "number" && document!.physics.wall_temperature > 0)
      ) {
        edits.push({
          file: "hydro.toml",
          path: ["physics", "wall_temperature"],
          value: 1.0,
          ensureContent: defaultModuleFileContent("hydro", "unstructured"),
        });
        onNotice?.("非结构 no_slip_wall 需要壁温 > 0，已自动设置 hydro.toml wall_temperature = 1.0");
      }
    }
    onFileEdits(edits);
  };

  return (
    <>
      <FieldGroup title="网格定义 (case.toml)">
        <SelectField label="类型" value={kind} options={meshOptions} onChange={handleKindChange} />
        {kind !== "cartesian" && (
          <Field label="网格路径" value={mesh.path ?? ""} onChange={(v) => setCase(["mesh", "path"], v)} />
        )}
        {kind === "cartesian" && (
          <>
            <VectorField label="单元数" integer value={cells} onChange={handleCellsChange} />
            <VectorField label="下界" value={mesh.lower ?? [0, 0, 0]} onChange={(v) => setCase(["mesh", "lower"], v)} />
            <VectorField label="上界" value={mesh.upper ?? [1, 1, 1]} onChange={(v) => setCase(["mesh", "upper"], v)} />
          </>
        )}
      </FieldGroup>
      {kind === "cartesian" && (
        <FieldGroup title="边界条件" caption="六个外边界面">
          {(["xlo", "xhi", "ylo", "yhi", "zlo", "zhi"] as const).map((face) => (
            <SelectField
              key={face}
              label={face.toUpperCase()}
              value={boundaries[face] ?? "zero_gradient"}
              options={boundaryChoices}
              onChange={(v) => handleBoundaryChange(face, v)}
            />
          ))}
        </FieldGroup>
      )}
      {structured && (
        <FieldGroup title="结构网格设置">
          <SelectField
            label="精度"
            value={document!.structured?.precision ?? "float64"}
            options={precisionOptions}
            onChange={(v) => setCase(["structured", "precision"], v)}
          />
          <Field
            label="幽灵层宽度"
            type="number"
            step="1"
            value={document!.structured?.ghost_width ?? 4}
            onChange={(v) => setCase(["structured", "ghost_width"], v)}
          />
          {["X", "Y", "Z"].map((axis, index) => (
            <ToggleField
              key={axis}
              label={`${axis} 周期方向`}
              checked={periodicTuple[index]}
              disabled={rmhd}
              detail={rmhd ? "RMHD 当前强制三轴周期边界" : undefined}
              onChange={(v) => {
                const periodic = [...periodicTuple];
                periodic[index] = v;
                const edits: FileFieldEdit[] = [
                  { file: CASE_MASTER_FILE, path: ["structured", "periodic"], value: periodic },
                ];
                if (kind === "cartesian") {
                  const [lo, hi] = axisPairs[index];
                  if (v) {
                    if (boundaries[lo] !== "periodic") {
                      edits.push({ file: CASE_MASTER_FILE, path: ["mesh", "boundaries", lo], value: "periodic" });
                    }
                    if (boundaries[hi] !== "periodic") {
                      edits.push({ file: CASE_MASTER_FILE, path: ["mesh", "boundaries", hi], value: "periodic" });
                    }
                  } else {
                    if (boundaries[lo] === "periodic") {
                      edits.push({ file: CASE_MASTER_FILE, path: ["mesh", "boundaries", lo], value: "zero_gradient" });
                    }
                    if (boundaries[hi] === "periodic") {
                      edits.push({ file: CASE_MASTER_FILE, path: ["mesh", "boundaries", hi], value: "zero_gradient" });
                    }
                  }
                }
                onFileEdits(edits);
              }}
            />
          ))}
        </FieldGroup>
      )}
    </>
  );
}
