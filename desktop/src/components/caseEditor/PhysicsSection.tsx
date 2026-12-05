import {
  buildCleanDisabledModuleParamsEdits,
  buildClearDiagnosticsEdits,
  buildClearEmEnvEdits,
  buildDisableCtEdits,
  buildDisableImplicitEdits,
  buildDisableResistiveEdits,
  buildEnableCtReconciliationEdits,
  buildEnableRmhdEdits,
  buildLeaveRmhdEdits,
  buildUnstructuredMhdBoundaryEdits,
  CASE_MASTER_FILE,
  defaultModuleFileContent,
  MHD_ONLY_INITIALIZERS,
  parseBundleFileDoc,
  resolveActiveCtMhdState,
  STANDARD_AIR_SUTHERLAND,
  UNSTRUCTURED_ALLOWED_INITIALIZERS,
  validHydroRiemannSolvers,
} from "../../lib/caseConfig";
import type { FileFieldEdit } from "../../types";
import { Field, FieldGroup, SelectField, ToggleField } from "../FormControls";
import { type CaseEditorProps, getActiveModuleList, orderModules } from "./shared";

export function PhysicsSection({ bundle, document, onFileEdits, onNotice }: CaseEditorProps) {
  const physics = document!.physics ?? {};
  const meshType = document!.backend?.mesh_type ?? "unstructured";
  const structured = meshType === "structured";
  const eq = physics.equations ?? "compressible";
  const rmhd = eq === "RMHD";
  const { list: activeModules } = getActiveModuleList(bundle, document!);
  const viscousActive = !rmhd && activeModules.includes("viscous_turbulence") && (physics.viscous ?? false);
  const resistiveActive = !rmhd && activeModules.includes("resistive_mhd") && (physics.resistive ?? false);
  const emActive = !rmhd && activeModules.includes("electromagnetics");
  const baseFile = rmhd ? "relativistic_mhd.toml" : "hydro.toml";
  const baseDefault = defaultModuleFileContent(rmhd ? "relativistic_mhd" : "hydro", meshType);

  const eqOptions: Array<[string, string]> = structured
    ? [["compressible", "可压缩 NS / Euler"], ["MHD", "MHD"], ["RMHD", "狭义相对论 MHD (c=1)"]]
    : [["compressible", "可压缩 NS / Euler"], ["MHD", "MHD"]];

  const reconcileHydroMhdRiemann = (
    edits: FileFieldEdit[],
    hydroEnsure: string,
    ctEnabled = true,
    targetModules: readonly string[] = activeModules,
  ) => {
    const hydroDoc = parseBundleFileDoc(bundle, "hydro.toml");
    const ctState = resolveActiveCtMhdState(bundle, targetModules);
    const validMhdRiemann = validHydroRiemannSolvers(meshType, true, {
      ctEnabled,
      reconstruction: ctState.reconstruction,
    });
    if (!hydroDoc.numerics?.riemann || !validMhdRiemann.includes(hydroDoc.numerics.riemann)) {
      edits.push({
        file: "hydro.toml",
        path: ["numerics", "riemann"],
        value: structured ? "hlld" : "rusanov",
        ensureContent: hydroEnsure,
      });
    }
  };

  const handleEqChange = (nextEq: string) => {
    const nextSet = new Set(activeModules);

    if (nextEq === "RMHD") {
      nextSet.clear();
      nextSet.add("relativistic_mhd");
      if (activeModules.includes("diagnostics_monitors")) nextSet.add("diagnostics_monitors");
      onFileEdits(buildEnableRmhdEdits(bundle, document!, meshType, orderModules(nextSet)));
      onNotice?.("已切换至 RMHD 并自动对齐不兼容配置");
      return;
    }

    const edits: FileFieldEdit[] = [];
    const hydroEnsure = defaultModuleFileContent("hydro", meshType);
    const hydroDoc = parseBundleFileDoc(bundle, "hydro.toml");
    const expectedOrder = structured ? 7 : 2;
    const validOrders = structured ? [7] : [1, 2];

    if (nextEq === "MHD") {
      nextSet.delete("relativistic_mhd");
      nextSet.add("hydro");
      nextSet.add("electromagnetics");
      const ordered = orderModules(nextSet);
      const emEnsure = defaultModuleFileContent("electromagnetics", meshType);
      const emDoc = parseBundleFileDoc(bundle, "electromagnetics.toml");
      edits.push({ file: CASE_MASTER_FILE, path: ["modules"], value: { enabled: ordered } });
      if (rmhd) {
        edits.push(
          ...buildLeaveRmhdEdits(bundle, document!, meshType, ordered).filter((e) => e.file !== "hydro.toml"),
        );
      }
      edits.push({ file: "hydro.toml", path: ["physics", "equations"], value: "compressible", ensureContent: hydroEnsure });
      if (bundle?.files["electromagnetics.toml"] === undefined || emDoc.physics?.equations !== "MHD") {
        edits.push({ file: "electromagnetics.toml", path: ["physics", "equations"], value: "MHD", ensureContent: emEnsure });
      }
      if (!structured && bundle?.files["electromagnetics.toml"] !== undefined && emDoc.structured !== undefined) {
        edits.push({ file: "electromagnetics.toml", path: ["structured"], value: undefined });
      }
      if (hydroDoc.numerics?.order === undefined || !validOrders.includes(hydroDoc.numerics.order)) {
        edits.push({ file: "hydro.toml", path: ["numerics", "order"], value: expectedOrder, ensureContent: hydroEnsure });
      }
      const nextCtEnabled =
        !nextSet.has("implicit_solver") &&
        (bundle?.files["electromagnetics.toml"] === undefined || emDoc.physics?.ct !== false);
      reconcileHydroMhdRiemann(edits, hydroEnsure, nextCtEnabled, ordered);
      if (nextCtEnabled) {
        const ctRecon = buildEnableCtReconciliationEdits(bundle, document!, ordered, meshType, { forceCt: true });
        edits.push(...ctRecon.edits);
        ctRecon.notices.forEach((msg) => onNotice?.(msg));
      }
      if (!structured) {
        edits.push(...buildUnstructuredMhdBoundaryEdits(bundle, document!));
        const curInit = String(document!.initializer ?? "").trim();
        if (curInit.length > 0 && !UNSTRUCTURED_ALLOWED_INITIALIZERS.has(curInit)) {
          edits.push({ file: CASE_MASTER_FILE, path: ["initializer"], value: "Sod" });
        }
      } else if (nextSet.has("implicit_solver")) {
        const ctEffective =
          bundle?.files["electromagnetics.toml"] === undefined || emDoc.physics?.ct !== false;
        if (ctEffective) {
          edits.push({ file: "electromagnetics.toml", path: ["physics", "ct"], value: false, ensureContent: emEnsure });
          edits.push(
            ...buildDisableCtEdits(bundle, {
              clearCtDiagnostics: nextSet.has("diagnostics_monitors"),
              activeModules: ordered,
            }),
          );
          onNotice?.("implicit_solver 与 CT 互斥：已自动关闭约束输运 CT 并清理相关参数");
        }
      } else if (!nextCtEnabled) {
        edits.push(
          ...buildDisableCtEdits(bundle, {
            clearCtDiagnostics: ordered.includes("diagnostics_monitors"),
            activeModules: ordered,
          }),
        );
      }
    } else {
      nextSet.delete("relativistic_mhd");
      nextSet.delete("electromagnetics");
      nextSet.delete("resistive_mhd");
      nextSet.add("hydro");
      const ordered = orderModules(nextSet);
      edits.push({ file: CASE_MASTER_FILE, path: ["modules"], value: { enabled: ordered } });
      if (rmhd) {
        edits.push(
          ...buildLeaveRmhdEdits(bundle, document!, meshType, ordered).filter((e) => e.file !== "hydro.toml"),
        );
      }
      if (nextSet.has("diagnostics_monitors")) {
        edits.push(...buildClearDiagnosticsEdits(bundle, "ct_only"));
      }
      edits.push(...buildDisableCtEdits(bundle, { activeModules: ordered }));
      edits.push(...buildCleanDisabledModuleParamsEdits(bundle, ordered, "compressible"));
      edits.push(...buildClearEmEnvEdits(bundle));
      const curInit = String(document!.initializer ?? "").trim();
      if (MHD_ONLY_INITIALIZERS.has(curInit)) {
        edits.push({ file: CASE_MASTER_FILE, path: ["initializer"], value: "Sod" });
      }
      edits.push({ file: "hydro.toml", path: ["physics", "equations"], value: "compressible", ensureContent: hydroEnsure });
      if (typeof hydroDoc.physics?.gamma === "number" && hydroDoc.physics.gamma <= 1) {
        edits.push({ file: "hydro.toml", path: ["physics", "gamma"], value: 1.4, ensureContent: hydroEnsure });
        onNotice?.("离开 MHD 后，γ <= 1 已自动恢复为 1.4");
      }
      if (hydroDoc.numerics?.order === undefined || !validOrders.includes(hydroDoc.numerics.order)) {
        edits.push({ file: "hydro.toml", path: ["numerics", "order"], value: expectedOrder, ensureContent: hydroEnsure });
      }
      const validCompRiemann = validHydroRiemannSolvers(meshType, false);
      if (!hydroDoc.numerics?.riemann || !validCompRiemann.includes(hydroDoc.numerics.riemann)) {
        edits.push({ file: "hydro.toml", path: ["numerics", "riemann"], value: validCompRiemann[0], ensureContent: hydroEnsure });
      }
    }
    onFileEdits(edits);
  };

  const appendDisabledModuleParamEdits = (
    edits: FileFieldEdit[],
    ordered: readonly string[],
    equations?: string,
  ) => {
    const handledMasterParams = new Set(
      edits
        .filter(
          (e) =>
            e.file === CASE_MASTER_FILE &&
            e.path?.length === 3 &&
            e.path[0] === "structured" &&
            e.path[1] === "parameters",
        )
        .map((e) => e.path![2]),
    );
    for (const edit of buildCleanDisabledModuleParamsEdits(bundle, ordered, equations)) {
      if (edit.path?.[2] && !handledMasterParams.has(edit.path[2])) {
        edits.push(edit);
      }
    }
  };

  const handleViscousToggle = (enable: boolean) => {
    if (rmhd) return;
    const nextSet = new Set(activeModules);
    if (!enable) {
      nextSet.delete("viscous_turbulence");
      const ordered = orderModules(nextSet);
      const edits: FileFieldEdit[] = [
        { file: CASE_MASTER_FILE, path: ["modules"], value: { enabled: ordered } },
      ];
      const curInit = String(document!.initializer ?? "").trim();
      if (curInit === "PipeFlow" || curInit === "FlatPlate") {
        edits.push({ file: CASE_MASTER_FILE, path: ["initializer"], value: "Sod" });
        onNotice?.(`关闭粘性项后已将 ${curInit} 初始化器切换为 Sod`);
      }
      for (const file of [CASE_MASTER_FILE, ...(nextSet.has("flow_control_sources") ? ["flow_control_sources.toml"] : [])]) {
        if (bundle?.files[file] === undefined) continue;
        const fParams = parseBundleFileDoc(bundle, file).structured?.parameters as Record<string, unknown> | undefined;
        if (fParams && [1, 2, 3].includes(Number(fParams.forcing_mode))) {
          edits.push({ file, path: ["structured", "parameters", "forcing_mode"], value: undefined });
          if (fParams.flow_forcing === true) {
            edits.push({ file, path: ["structured", "parameters", "flow_forcing"], value: false });
          }
          onNotice?.("关闭粘性项后已清理粘性强迫模式参数");
        }
      }
      appendDisabledModuleParamEdits(edits, ordered);
      onFileEdits(edits);
      return;
    }
    nextSet.add("hydro");
    nextSet.add("viscous_turbulence");
    const viscEnsure = defaultModuleFileContent("viscous_turbulence", meshType);
    const viscExists = bundle?.files["viscous_turbulence.toml"] !== undefined;
    const parkedVisc = parseBundleFileDoc(bundle, "viscous_turbulence.toml");
    const edits: FileFieldEdit[] = [
      { file: CASE_MASTER_FILE, path: ["modules"], value: { enabled: orderModules(nextSet) } },
    ];
    if (!viscExists) {
      edits.push({ file: "viscous_turbulence.toml", ensureContent: viscEnsure });
    } else if (parkedVisc.physics?.viscous !== true) {
      edits.push({ file: "viscous_turbulence.toml", path: ["physics", "viscous"], value: true, ensureContent: viscEnsure });
    }
    if (!structured) {
      if (viscExists && parkedVisc.structured !== undefined) {
        edits.push({ file: "viscous_turbulence.toml", path: ["structured"], value: undefined });
      }
    } else if (viscExists) {
      if (parkedVisc.physics?.sutherland_constant !== undefined) {
        edits.push({ file: "viscous_turbulence.toml", path: ["physics", "sutherland_constant"], value: undefined });
      }
      if (parkedVisc.physics?.sutherland_temperature !== undefined) {
        edits.push({ file: "viscous_turbulence.toml", path: ["physics", "sutherland_temperature"], value: undefined });
      }
    }
    onFileEdits(edits);
  };

  const handleResistiveToggle = (enable: boolean) => {
    if (rmhd) return;
    const nextSet = new Set(activeModules);
    if (!enable) {
      nextSet.delete("resistive_mhd");
      const ordered = orderModules(nextSet);
      const edits: FileFieldEdit[] = [
        { file: CASE_MASTER_FILE, path: ["modules"], value: { enabled: ordered } },
        ...buildDisableResistiveEdits(bundle, { activeModules: ordered }),
      ];
      appendDisabledModuleParamEdits(edits, ordered);
      onFileEdits(edits);
      return;
    }
    const hydroEnsure = defaultModuleFileContent("hydro", meshType);
    const emEnsure = defaultModuleFileContent("electromagnetics", meshType);
    const resEnsure = defaultModuleFileContent("resistive_mhd", meshType);
    nextSet.add("hydro");
    nextSet.add("electromagnetics");
    nextSet.add("resistive_mhd");
    const ordered = orderModules(nextSet);
    const emExists = bundle?.files["electromagnetics.toml"] !== undefined;
    const parkedEm = parseBundleFileDoc(bundle, "electromagnetics.toml");
    const resExists = bundle?.files["resistive_mhd.toml"] !== undefined;
    const parkedRes = parseBundleFileDoc(bundle, "resistive_mhd.toml");
    const edits: FileFieldEdit[] = [
      { file: CASE_MASTER_FILE, path: ["modules"], value: { enabled: ordered } },
    ];
    if (!emExists) {
      edits.push({ file: "electromagnetics.toml", ensureContent: emEnsure });
    } else {
      if (parkedEm.physics?.equations !== "MHD") {
        edits.push({ file: "electromagnetics.toml", path: ["physics", "equations"], value: "MHD", ensureContent: emEnsure });
      }
      if (!structured && parkedEm.structured !== undefined) {
        edits.push({ file: "electromagnetics.toml", path: ["structured"], value: undefined });
      }
    }
    if (!resExists) {
      edits.push({ file: "resistive_mhd.toml", ensureContent: resEnsure });
    } else {
      if (parkedRes.physics?.resistive !== true) {
        edits.push({ file: "resistive_mhd.toml", path: ["physics", "resistive"], value: true, ensureContent: resEnsure });
      }
      if (typeof parkedRes.physics?.resistivity !== "number" || parkedRes.physics.resistivity <= 0) {
        edits.push({ file: "resistive_mhd.toml", path: ["physics", "resistivity"], value: 1e-3, ensureContent: resEnsure });
      }
      if (!structured && parkedRes.structured !== undefined) {
        edits.push({ file: "resistive_mhd.toml", path: ["structured"], value: undefined });
      }
    }
    if (!structured) {
      edits.push(...buildUnstructuredMhdBoundaryEdits(bundle, document!));
      const curInit = String(document!.initializer ?? "").trim();
      if (curInit.length > 0 && !UNSTRUCTURED_ALLOWED_INITIALIZERS.has(curInit)) {
        edits.push({ file: CASE_MASTER_FILE, path: ["initializer"], value: "Sod" });
      }
    } else if (nextSet.has("implicit_solver")) {
      const ctEffective = !emExists || parkedEm.physics?.ct !== false;
      if (ctEffective) {
        edits.push({ file: "electromagnetics.toml", path: ["physics", "ct"], value: false, ensureContent: emEnsure });
        edits.push(
          ...buildDisableCtEdits(bundle, {
            clearCtDiagnostics: nextSet.has("diagnostics_monitors"),
            activeModules: ordered,
          }),
        );
        onNotice?.("implicit_solver 与 CT 互斥：已自动关闭约束输运 CT 并清理相关参数");
      }
    }
    const nextCtEnabled = !nextSet.has("implicit_solver") && (!emExists || parkedEm.physics?.ct !== false);
    reconcileHydroMhdRiemann(edits, hydroEnsure, nextCtEnabled, ordered);
    if (nextCtEnabled) {
      const ctRecon = buildEnableCtReconciliationEdits(bundle, document!, ordered, meshType, { forceCt: true });
      edits.push(...ctRecon.edits);
      ctRecon.notices.forEach((msg) => onNotice?.(msg));
    } else {
      edits.push(...buildDisableResistiveEdits(bundle, { activeModules: ordered }));
    }
    onFileEdits(edits);
  };

  const handleCtToggle = (enable: boolean) => {
    if (rmhd) return;
    if (!enable) {
      if (!emActive) return;
      const emEdit: FileFieldEdit =
        bundle?.files["electromagnetics.toml"] === undefined
          ? {
              file: "electromagnetics.toml",
              path: ["physics", "ct"],
              value: false,
              ensureContent: defaultModuleFileContent("electromagnetics", meshType),
            }
          : { file: "electromagnetics.toml", path: ["physics", "ct"], value: false };
      onFileEdits([
        emEdit,
        ...buildDisableCtEdits(bundle, {
          clearCtDiagnostics: activeModules.includes("diagnostics_monitors"),
          activeModules,
        }),
      ]);
      return;
    }
    const nextSet = new Set(activeModules);
    nextSet.add("hydro");
    nextSet.add("electromagnetics");
    const hadImplicit = nextSet.delete("implicit_solver");
    const ordered = orderModules(nextSet);
    const hydroEnsure = defaultModuleFileContent("hydro", meshType);
    const emEnsure = defaultModuleFileContent("electromagnetics", meshType);
    const parkedEm = parseBundleFileDoc(bundle, "electromagnetics.toml");
    const edits: FileFieldEdit[] = [
      { file: CASE_MASTER_FILE, path: ["modules"], value: { enabled: ordered } },
    ];
    if (bundle?.files["electromagnetics.toml"] === undefined) {
      edits.push({ file: "electromagnetics.toml", path: ["physics", "ct"], value: true, ensureContent: emEnsure });
    } else {
      if (parkedEm.physics?.equations !== "MHD") {
        edits.push({ file: "electromagnetics.toml", path: ["physics", "equations"], value: "MHD", ensureContent: emEnsure });
      }
      if (!structured && parkedEm.structured !== undefined) {
        edits.push({ file: "electromagnetics.toml", path: ["structured"], value: undefined });
      }
      edits.push({ file: "electromagnetics.toml", path: ["physics", "ct"], value: true, ensureContent: emEnsure });
    }
    if (hadImplicit) {
      edits.push(...buildDisableImplicitEdits(bundle, { activeModules: ordered }));
      appendDisabledModuleParamEdits(edits, ordered);
      onNotice?.("已启用 CT 并自动关闭互斥的 implicit_solver 模块");
    }
    const ctRecon = buildEnableCtReconciliationEdits(bundle, document!, ordered, meshType, { forceCt: true });
    edits.push(...ctRecon.edits);
    ctRecon.notices.forEach((msg) => onNotice?.(msg));
    if (!structured) {
      edits.push(...buildUnstructuredMhdBoundaryEdits(bundle, document!));
      const curInit = String(document!.initializer ?? "").trim();
      if (curInit.length > 0 && !UNSTRUCTURED_ALLOWED_INITIALIZERS.has(curInit)) {
        edits.push({ file: CASE_MASTER_FILE, path: ["initializer"], value: "Sod" });
      }
    }
    reconcileHydroMhdRiemann(edits, hydroEnsure, true, ordered);
    onFileEdits(edits);
  };

  const viscEnsure = defaultModuleFileContent("viscous_turbulence", meshType);
  const resEnsure = defaultModuleFileContent("resistive_mhd", meshType);

  return (
    <>
      <FieldGroup title="方程组与输运">
        <SelectField label="方程" value={eq} options={eqOptions} onChange={handleEqChange} />
        <Field
          label="γ"
          type="number"
          step="any"
          value={physics.gamma ?? 1.4}
          onChange={(v) => onFileEdits([{ file: baseFile, path: ["physics", "gamma"], value: v, ensureContent: baseDefault }])}
        />
        {!rmhd && (
          <Field
            label="气体常数"
            type="number"
            step="any"
            value={physics.gas_constant ?? 1}
            onChange={(v) => onFileEdits([{ file: "hydro.toml", path: ["physics", "gas_constant"], value: v, ensureContent: defaultModuleFileContent("hydro", meshType) }])}
          />
        )}
        {viscousActive && (
          <Field
            label="Prandtl"
            type="number"
            step="any"
            value={physics.prandtl ?? 0.72}
            onChange={(v) => onFileEdits([{ file: "viscous_turbulence.toml", path: ["physics", "prandtl"], value: v, ensureContent: viscEnsure }])}
          />
        )}
        {!rmhd && (
          <Field
            label="壁温"
            type="number"
            step="any"
            value={physics.wall_temperature ?? 0}
            onChange={(v) => onFileEdits([{ file: "hydro.toml", path: ["physics", "wall_temperature"], value: v, ensureContent: defaultModuleFileContent("hydro", meshType) }])}
          />
        )}
      </FieldGroup>
      <FieldGroup title="物理开关">
        {!rmhd && (
          <ToggleField checked={viscousActive} label="粘性项" onChange={handleViscousToggle} />
        )}
        {structured && viscousActive && (
          <>
            <SelectField
              label="粘性通量阶数 (viscous_order)"
              value={String(
                (document!.structured?.parameters as Record<string, unknown> | undefined)?.viscous_order ?? 2,
              )}
              options={[["2", "2 阶"], ["4", "4 阶"], ["6", "6 阶"]]}
              onChange={(v) =>
                onFileEdits([
                  {
                    file: "viscous_turbulence.toml",
                    path: ["structured", "parameters", "viscous_order"],
                    value: Number(v),
                    ensureContent: viscEnsure,
                  },
                ])
              }
            />
            <Field
              label="Sutherland 常数 (C_s)"
              step="any"
              type="number"
              value={
                typeof (document!.structured?.parameters as Record<string, unknown> | undefined)?.C_s === "number"
                  ? ((document!.structured?.parameters as Record<string, unknown>).C_s as number)
                  : 0
              }
              onChange={(v) =>
                onFileEdits([
                  {
                    file: "viscous_turbulence.toml",
                    path: ["structured", "parameters", "C_s"],
                    value: v ?? 0,
                    ensureContent: viscEnsure,
                  },
                ])
              }
            />
            <Field
              label="Sutherland 参考温度 (T_s)"
              step="any"
              type="number"
              value={
                typeof (document!.structured?.parameters as Record<string, unknown> | undefined)?.T_s === "number"
                  ? ((document!.structured?.parameters as Record<string, unknown>).T_s as number)
                  : 1.0
              }
              onChange={(v) =>
                onFileEdits([
                  {
                    file: "viscous_turbulence.toml",
                    path: ["structured", "parameters", "T_s"],
                    value: v ?? 1.0,
                    ensureContent: viscEnsure,
                  },
                ])
              }
            />
          </>
        )}
        {!structured && viscousActive && (
          <>
            <Field
              allowEmpty
              label="Sutherland 常数 (C_s)"
              placeholder="必填，标准空气 1.458e-6 (Pa·s/K^1/2)"
              step="any"
              type="number"
              value={physics.sutherland_constant}
              onChange={(v) =>
                onFileEdits([{ file: "viscous_turbulence.toml", path: ["physics", "sutherland_constant"], value: v, ensureContent: viscEnsure }])
              }
            />
            <Field
              allowEmpty
              label="Sutherland 参考温度 (T_s)"
              placeholder="必填，标准空气 110.4 (K)"
              step="any"
              type="number"
              value={physics.sutherland_temperature}
              onChange={(v) =>
                onFileEdits([{ file: "viscous_turbulence.toml", path: ["physics", "sutherland_temperature"], value: v, ensureContent: viscEnsure }])
              }
            />
            <div style={{ gridColumn: "1 / -1", display: "flex", alignItems: "center", gap: "12px", flexWrap: "wrap" }}>
              <button
                type="button"
                onClick={() =>
                  onFileEdits([
                    {
                      file: "viscous_turbulence.toml",
                      path: ["physics", "sutherland_constant"],
                      value: STANDARD_AIR_SUTHERLAND.sutherland_constant,
                      ensureContent: viscEnsure,
                    },
                    {
                      file: "viscous_turbulence.toml",
                      path: ["physics", "sutherland_temperature"],
                      value: STANDARD_AIR_SUTHERLAND.sutherland_temperature,
                      ensureContent: viscEnsure,
                    },
                  ])
                }
              >
                填入标准空气 (SI)
              </button>
              <span className="field-hint" style={{ margin: 0 }}>
                {physics.sutherland_constant === undefined || physics.sutherland_temperature === undefined
                  ? "必填：非结构粘性算例需显式填写 C_s (Pa·s/K^1/2) 与 T_s (K)，不会静默回填。"
                  : "SI 单位：C_s (Pa·s/K^1/2)，T_s (K)。"}
              </span>
            </div>
          </>
        )}
        {!rmhd && (
          <ToggleField checked={resistiveActive} label="电阻项" onChange={handleResistiveToggle} />
        )}
        <ToggleField
          checked={rmhd ? (physics.ct ?? true) : (emActive && (physics.ct ?? false))}
          disabled={rmhd}
          detail={rmhd ? "RMHD 当前强制启用约束输运 CT" : undefined}
          label="约束输运 CT"
          onChange={handleCtToggle}
        />
        {resistiveActive && (
          <Field
            label="电阻率"
            type="number"
            step="any"
            value={physics.resistivity ?? 0}
            onChange={(v) =>
              onFileEdits([{ file: "resistive_mhd.toml", path: ["physics", "resistivity"], value: v, ensureContent: resEnsure }])
            }
          />
        )}
      </FieldGroup>
    </>
  );
}
