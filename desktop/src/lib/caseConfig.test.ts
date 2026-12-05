import { describe, expect, it } from "vitest";
import {
  appendProgressPoint,
  applyBundleEdits,
  buildDisableCtEdits,
  buildDisableDiagnosticsEdits,
  buildClearEmEnvEdits,
  buildDisableImplicitEdits,
  buildDisableResistiveEdits,
  buildEnableCtReconciliationEdits,
  buildEnableRmhdEdits,
  buildLeaveRmhdEdits,
  buildCleanDisabledModuleParamsEdits,
  buildClearDiagnosticsEdits,
  DIAGNOSTIC_ENV_BOOL_KEYS,
  expandModuleDependencies,
  isInertDisabledModuleParameter,
  createCaseBundleTemplate,
  createCaseTemplate,
  defaultModuleFileContent,
  DIAGNOSTICS_SUBSECTIONS,
  isCheckpointRequested,
  MAX_PROGRESS_POINTS,
  mergeBundleForView,
  normalizeCaseName,
  orderedBundleFiles,
  parameterHomeModule,
  parseCaseBundle,
  parseCaseSource,
  parseModulesFromCaseDoc,
  parseProgressLine,
  reconcileHydroRiemannForModules,
  resolveActiveCtMhdState,
  stringifyCase,
  updateCaseValue,
} from "./caseConfig";
import { inferCaseModules } from "./workbenchApi";

describe("case configuration", () => {
  it("round-trips a native case and updates nested values", () => {
    const source = createCaseTemplate("shock_tube");
    const parsed = parseCaseSource(source);
    const updated = updateCaseValue(parsed, ["output", "directory"], "PLT/custom");
    const reparsed = parseCaseSource(stringifyCase(updated));

    expect(reparsed.name).toBe("shock_tube");
    expect(reparsed.mesh?.cells).toEqual([64, 2, 2]);
    expect(reparsed.output?.directory).toBe("PLT/custom");
    expect(reparsed.modules?.enabled).toEqual(["hydro"]);
    expect(reparsed.backend).toEqual({ mesh_type: "unstructured", device: "cpu" });
    expect(reparsed).not.toHaveProperty("arguments");
  });

  it("edits multi-file bundles in place without modifying untouched or parked files", () => {
    const template = createCaseBundleTemplate("two_file_case");
    const initialCaseToml = template.files["case.toml"];
    const parkedText = "# parked disabled file\n[physics]\nviscous = true\nprandtl = 0.85\n";
    const withParked = {
      files: {
        ...template.files,
        "viscous_turbulence.toml": parkedText,
      },
    };

    const edited = applyBundleEdits(withParked, [
      { file: "hydro.toml", path: ["numerics", "cfl"], value: 0.42 },
      {
        file: "diagnostics_monitors.toml",
        path: ["runtime_checks", "debug_nan"],
        value: true,
        ensureContent: "[runtime_checks]\n",
      },
    ]);

    expect(edited.files["case.toml"]).toBe(initialCaseToml);
    expect(edited.files["viscous_turbulence.toml"]).toBe(parkedText);
    expect(parseCaseSource(edited.files["hydro.toml"]).numerics?.cfl).toBe(0.42);
    expect(
      (parseCaseSource(edited.files["diagnostics_monitors.toml"]).runtime_checks as Record<string, unknown>)?.debug_nan,
    ).toBe(true);
    expect(orderedBundleFiles(edited.files)).toEqual([
      "case.toml",
      "hydro.toml",
      "viscous_turbulence.toml",
      "diagnostics_monitors.toml",
    ]);
  });

  it("parses boolean-key [modules] tables and excludes parked files from merged view", () => {
    const parsed = parseModulesFromCaseDoc({
      modules: {
        enabled: ["hydro", "diagnostics_monitors"],
        viscous_turbulence: true,
        diagnostics_monitors: false,
      },
    });
    expect(parsed.explicit).toBe(true);
    expect(parsed.active).toEqual(["hydro", "viscous_turbulence"]);

    const { docs, errors } = parseCaseBundle({
      files: {
        "case.toml": "name = 'x'\n[modules]\nenabled = ['hydro', 'diagnostics_monitors']\n",
        "hydro.toml": "[physics]\nequations = 'compressible'\n",
        "viscous_turbulence.toml": "[physics]\nviscous = true\nprandtl = 0.9\n",
        "diagnostics_monitors.toml": "[runtime_checks]\ndebug_nan = true\n",
      },
    });
    expect(errors).toEqual({});
    const view = mergeBundleForView(docs);
    expect(view.physics?.viscous).toBeUndefined();
    expect(view.structured?.parameters?.debug_nan).toBe(true);
  });

  it("parses structured, unstructured and completion progress lines", () => {
    expect(parseProgressLine("Step: 12 Time: 2.50e-03 dt: 1.25e-04 [RK3]")).toEqual({
      step: 12,
      time: 0.0025,
      dt: 0.000125,
    });
    expect(parseProgressLine("[ Info: Step 8: t=0.001, ρ_avg=0.5")).toEqual({
      step: 8,
      time: 0.001,
      dt: null,
    });
    expect(parseProgressLine("CASE_STOP name=sod stop_reason=final_time reached_final_time=true accepted_steps=690 accepted_time=0.2 last_dt=0.0005")).toEqual({
      step: 690,
      time: 0.2,
      dt: 0.0005,
    });
    expect(parseProgressLine("CASE_STOP name=sod stop_reason=max_steps reached_final_time=false accepted_steps=10 accepted_time=0.1 last_dt=nothing")).toEqual({
      step: 10,
      time: 0.1,
      dt: null,
    });
    expect(parseProgressLine("CASE_COMPLETE name=sod steps=690 time=0.2")).toEqual({
      step: 690,
      time: 0.2,
      dt: null,
    });
  });

  it("enforces exact lowercase boolean module keys and expands enabled case-insensitively (R10-M19)", () => {
    const lowercaseOk = parseModulesFromCaseDoc({
      modules: {
        resistive_mhd: true,
      },
    });
    expect(lowercaseOk.explicit).toBe(true);
    expect(lowercaseOk.active).toEqual(["hydro", "electromagnetics", "resistive_mhd"]);
    expect(lowercaseOk.error).toBeUndefined();

    const enabledUpperOk = parseModulesFromCaseDoc({
      modules: {
        enabled: ["RESISTIVE_MHD"],
      },
    });
    expect(enabledUpperOk.explicit).toBe(true);
    expect(enabledUpperOk.active).toEqual(["resistive_mhd"]);
    expect(enabledUpperOk.error).toBeUndefined();

    const uppercaseKeyRejected = parseModulesFromCaseDoc({
      modules: {
        RESISTIVE_MHD: true,
      },
    });
    expect(uppercaseKeyRejected.explicit).toBe(true);
    expect(uppercaseKeyRejected.error).toContain("RESISTIVE_MHD");

    const overridden = parseModulesFromCaseDoc({
      modules: {
        resistive_mhd: true,
        electromagnetics: false,
      },
    });
    expect(overridden.active).toEqual(["hydro", "resistive_mhd"]);
    expect(overridden.error).toContain("electromagnetics");
    expect(expandModuleDependencies(overridden.active ?? [])).toEqual([
      "hydro",
      "electromagnetics",
      "resistive_mhd",
    ]);

    const nonArrayEnabled = parseModulesFromCaseDoc({
      modules: { enabled: "hydro" },
    });
    expect(nonArrayEnabled.explicit).toBe(true);
    expect(nonArrayEnabled.active).toEqual([]);
    expect(nonArrayEnabled.error).toContain("enabled");

    const flowKeys = DIAGNOSTICS_SUBSECTIONS.find(([name]) => name === "flow_monitors")?.[1] ?? [];
    const ctAuditKeys = DIAGNOSTICS_SUBSECTIONS.find(([name]) => name === "ct_audits")?.[1] ?? [];
    expect(flowKeys).toContain("snapshot_checkpoints");
    expect(flowKeys).toContain("snapshot_times");
    expect(flowKeys).not.toContain("ot2d_debug_initial_field");
    expect(ctAuditKeys).not.toContain("ct_preserve_p_audit");
    expect(DIAGNOSTIC_ENV_BOOL_KEYS).not.toContain("OPENCFD_CT_ATHENA_ENERGY_DIAG");

    expect(
      inferCaseModules({
        backend: { mesh_type: "structured", device: "cpu" },
        structured: { parameters: { outlet_bc: "NSCBC", spectrum_interval: 50 } },
      }),
    ).toEqual(["hydro", "flow_control_sources", "diagnostics_monitors"]);

    expect(parameterHomeModule("reconstruction")).toBe("hydro");
    expect(parameterHomeModule("resistivity_model")).toBeNull();
    expect(parameterHomeModule("trip_forcing")).toBe("flow_control_sources");
    expect(
      inferCaseModules({
        backend: { mesh_type: "structured", device: "cpu" },
        structured: { parameters: { trip_forcing: true } },
        environment: { OPENCFD_CT_DUAL_INTERNAL_ENERGY: "1" },
      }),
    ).toEqual(["hydro", "electromagnetics", "flow_control_sources"]);
  });

  it("reconciles hydro.toml riemann solver when toggling electromagnetics without touching valid kep or unrelated toggles", () => {
    const structHydro = {
      files: {
        "case.toml": stringifyCase({
          backend: { mesh_type: "structured", device: "cpu" },
          modules: { enabled: ["hydro"] },
        }),
        "hydro.toml": stringifyCase({
          physics: { equations: "compressible" },
          numerics: { order: 7, riemann: "hllc" },
        }),
      },
    };
    expect(
      reconcileHydroRiemannForModules(structHydro, "structured", ["hydro", "electromagnetics"], ["hydro"]),
    ).toEqual([
      {
        file: "hydro.toml",
        path: ["numerics", "riemann"],
        value: "hlld",
        ensureContent: expect.any(String),
      },
    ]);

    const structMhd = {
      files: {
        "case.toml": stringifyCase({
          backend: { mesh_type: "structured", device: "cpu" },
          modules: { enabled: ["hydro", "electromagnetics"] },
        }),
        "hydro.toml": stringifyCase({
          physics: { equations: "compressible" },
          numerics: { order: 7, riemann: "hlld" },
        }),
      },
    };
    expect(
      reconcileHydroRiemannForModules(structMhd, "structured", ["hydro"], ["hydro", "electromagnetics"]),
    ).toEqual([
      {
        file: "hydro.toml",
        path: ["numerics", "riemann"],
        value: "hllc",
        ensureContent: expect.any(String),
      },
    ]);

    const unstructHydro = {
      files: {
        "case.toml": stringifyCase({
          backend: { mesh_type: "unstructured", device: "cpu" },
          modules: { enabled: ["hydro"] },
        }),
        "hydro.toml": stringifyCase({
          physics: { equations: "compressible" },
          numerics: { order: 2, riemann: "hllc" },
        }),
      },
    };
    expect(
      reconcileHydroRiemannForModules(unstructHydro, "unstructured", ["hydro", "electromagnetics"], ["hydro"]),
    ).toEqual([
      {
        file: "hydro.toml",
        path: ["numerics", "riemann"],
        value: "rusanov",
        ensureContent: expect.any(String),
      },
    ]);

    const structKep = {
      files: {
        "case.toml": stringifyCase({
          backend: { mesh_type: "structured", device: "cpu" },
          modules: { enabled: ["hydro", "electromagnetics"] },
        }),
        "hydro.toml": stringifyCase({
          physics: { equations: "compressible" },
          numerics: { order: 7, riemann: "kep" },
        }),
      },
    };
    expect(
      reconcileHydroRiemannForModules(structKep, "structured", ["hydro"], ["hydro", "electromagnetics"]),
    ).toEqual([]);

    const omitRiemann = {
      files: {
        "case.toml": stringifyCase({
          backend: { mesh_type: "structured", device: "cpu" },
          modules: { enabled: ["hydro"] },
        }),
        "hydro.toml": stringifyCase({
          physics: { equations: "compressible" },
        }),
      },
    };
    expect(
      reconcileHydroRiemannForModules(omitRiemann, "structured", ["hydro", "diagnostics_monitors"], ["hydro"]),
    ).toEqual([]);
  });

  it("merges CASE_COMPLETE onto matching final step without overwriting dt", () => {
    const stepLine = parseProgressLine("Step: 10 Time: 1.0 dt: 0.01")!;
    const doneLine = parseProgressLine("CASE_COMPLETE name=x steps=10 time=1.0")!;
    let next = appendProgressPoint([], stepLine);
    next = appendProgressPoint(next, doneLine);
    expect(next).toEqual([{ step: 10, time: 1.0, dt: 0.01 }]);
  });

  it("seeds omitted enabled module templates in mergeBundleForView, caps progress, and normalizes case stems", () => {
    const parsedMhd = parseCaseBundle({
      files: {
        "case.toml": stringifyCase({
          backend: { mesh_type: "structured", device: "cpu" },
          modules: { enabled: ["hydro", "electromagnetics"] },
        }),
      },
    });
    const mergedMhd = mergeBundleForView(parsedMhd.docs);
    expect(mergedMhd.physics?.equations).toBe("MHD");
    expect(mergedMhd.physics?.ct).toBe(true);
    expect(mergedMhd.numerics?.order).toBe(7);

    const parsedRmhd = parseCaseBundle({
      files: {
        "case.toml": stringifyCase({
          backend: { mesh_type: "structured", device: "cpu" },
          modules: { enabled: ["relativistic_mhd"] },
        }),
      },
    });
    const mergedRmhd = mergeBundleForView(parsedRmhd.docs);
    expect(mergedRmhd.physics?.equations).toBe("RMHD");

    let series = [] as ReturnType<typeof appendProgressPoint>;
    for (let s = 1; s <= MAX_PROGRESS_POINTS + 25; s += 1) {
      series = appendProgressPoint(series, { step: s, time: s * 0.1, dt: 0.1 });
    }
    expect(series).toHaveLength(MAX_PROGRESS_POINTS);
    expect(series[0].step).toBe(26);
    expect(series.at(-1)?.step).toBe(MAX_PROGRESS_POINTS + 25);

    expect(normalizeCaseName("demo.toml.toml")).toBe("demo");
    expect(normalizeCaseName("demo.toml")).toBe("demo");
    expect(normalizeCaseName("case_v1.2")).toBe("case_v1.2");
  });

  it("cleans RMHD fields cleanly when entering and leaving relativistic_mhd", () => {
    const enterBundle = {
      files: {
        "case.toml": stringifyCase({
          name: "ot2d",
          initializer: "OrszagTang",
          backend: { mesh_type: "structured", device: "auto" },
          mesh: { kind: "hdf5", path: "MESH/ot2d", cells: [16, 16, 1] },
          modules: { enabled: ["hydro", "electromagnetics", "diagnostics_monitors"] },
          structured: {
            precision: "float32",
            ghost_width: 4,
            periodic: [true, true, true],
            parameters: { cr_glm: 0.18 },
          },
        }),
        "diagnostics_monitors.toml": "[ct_audits]\nct_energy_budget = true\n[runtime_checks]\ndebug_nan = true\n",
      },
    };
    const enterEdits = buildEnableRmhdEdits(
      enterBundle,
      mergeBundleForView(parseCaseBundle(enterBundle).docs),
      "structured",
      ["relativistic_mhd", "diagnostics_monitors"],
    );
    const entered = applyBundleEdits(enterBundle, enterEdits);
    const enteredMaster = parseCaseSource(entered.files["case.toml"]);
    expect(enteredMaster.backend?.device).toBe("cpu");
    expect(enteredMaster.initializer).toBe("RMHDPlanarAlfven");
    expect(enteredMaster.structured?.precision).toBe("float64");
    expect(enteredMaster.mesh?.kind).toBe("cartesian");
    expect(enteredMaster.mesh?.path).toBeUndefined();
    expect(enteredMaster.structured?.parameters).toBeUndefined();
    const enteredDiag = parseCaseSource(entered.files["diagnostics_monitors.toml"]) as Record<string, unknown>;
    expect(enteredDiag.ct_audits).toEqual({});
    expect(enteredDiag.runtime_checks).toEqual({});

    const leaveBundle = {
      files: {
        "case.toml": stringifyCase({
          name: "rmhd_case",
          initializer: "RMHDUniform",
          backend: { mesh_type: "structured", device: "cpu" },
          modules: { enabled: ["hydro"] },
          structured: { ghost_width: 2, periodic: [true, true, true], block_grid: [2, 1, 1] },
          checkpoint: { enabled: true, directory: "CHK", interval: 100 },
        }),
        "hydro.toml": stringifyCase({ physics: { equations: "RMHD" }, numerics: { order: 2, riemann: "hll" } }),
      },
    };
    const leaveEdits = buildLeaveRmhdEdits(
      leaveBundle,
      mergeBundleForView(parseCaseBundle(leaveBundle).docs),
      "structured",
      ["hydro"],
    );
    const left = applyBundleEdits(leaveBundle, leaveEdits);
    const leftMaster = parseCaseSource(left.files["case.toml"]) as Record<string, unknown>;
    expect((leftMaster.structured as Record<string, unknown>).ghost_width).toBe(4);
    expect((leftMaster.structured as Record<string, unknown>).block_grid).toBeUndefined();
    expect(leftMaster.checkpoint).toBeUndefined();
    expect(leftMaster.initializer).toBe("Sod");
    const leftHydro = parseCaseSource(left.files["hydro.toml"]);
    expect(leftHydro.physics?.equations).toBe("compressible");
    expect(leftHydro.numerics?.order).toBe(7);
  });

  it("matches Julia omitted-module view defaults (#29) and sanitizes full RMHD profile (#4)", () => {
    const omittedUnstruct = parseCaseBundle({
      files: {
        "case.toml": stringifyCase({
          backend: { mesh_type: "unstructured", device: "cpu" },
          modules: { enabled: ["hydro", "viscous_turbulence"] },
        }),
      },
    });
    const mergedUnstruct = mergeBundleForView(omittedUnstruct.docs);
    expect(mergedUnstruct.numerics?.density_floor).toBe(0);
    expect(mergedUnstruct.numerics?.pressure_floor).toBe(0);
    expect(mergedUnstruct.physics?.sutherland_constant).toBeUndefined();
    expect(mergedUnstruct.physics?.sutherland_temperature).toBeUndefined();

    const rmhdTpl = parseCaseSource(defaultModuleFileContent("relativistic_mhd", "structured"));
    expect(rmhdTpl.physics?.gamma).toBeCloseTo(4 / 3, 12);

    const dirtyClassic = {
      files: {
        "case.toml": stringifyCase({
          name: "dirty_classic",
          initializer: "Sod",
          backend: { mesh_type: "structured", device: "cuda" },
          mesh: { kind: "hdf5", path: "MESH/m" },
          modules: { enabled: ["hydro", "viscous_turbulence", "diagnostics_monitors"] },
          parallel: { enabled: true, gpu_aware: true, partitioner: "metis" },
          environment: { OPENCFD_FOO: "bar" },
          structured: {
            ghost_width: 1,
            precision: "float64",
            periodic: [false, false, false],
            extensions: ["ext.jl"],
            rank_layout: [[1, 1, 1]],
            block_grid: [2, 1, 1],
            parameters: { rmhd_wave_amplitude: 0.5, rmhd_planar_modes: [1, 1] },
          },
        }),
        "relativistic_mhd.toml": stringifyCase({
          physics: { equations: "RMHD", gamma: 5.0, viscous: true, resistive: true, resistivity: 0.1, ct: false },
          numerics: { order: 7, cfl: 0.9, riemann: "hll", density_floor: 0, pressure_floor: 0 },
        }),
      },
    };
    const rmhdEdits = buildEnableRmhdEdits(
      dirtyClassic,
      mergeBundleForView(parseCaseBundle(dirtyClassic).docs),
      "structured",
      ["relativistic_mhd", "diagnostics_monitors"],
    );
    const cleaned = applyBundleEdits(dirtyClassic, rmhdEdits);
    const master = parseCaseSource(cleaned.files["case.toml"]) as Record<string, unknown>;
    const rmhdMod = parseCaseSource(cleaned.files["relativistic_mhd.toml"]);
    expect(master.environment).toBeUndefined();
    expect((master.parallel as Record<string, unknown>).enabled).toBe(false);
    expect((master.parallel as Record<string, unknown>).gpu_aware).toBe(false);
    expect((master.parallel as Record<string, unknown>).partitioner).toBe("auto");
    expect((master.structured as Record<string, unknown>).rank_layout).toBeUndefined();
    expect((master.structured as Record<string, unknown>).block_grid).toBeUndefined();
    expect((master.structured as Record<string, unknown>).extensions).toBeUndefined();
    expect((master.structured as Record<string, unknown>).ghost_width).toBe(2);
    expect((master.mesh as Record<string, unknown>).cells).toEqual([16, 1, 1]);
    expect((master.structured as Record<string, unknown>).parameters).toBeUndefined();
    expect(rmhdMod.physics?.gamma).toBeCloseTo(4 / 3, 12);
    expect(rmhdMod.physics?.viscous).toBe(false);
    expect(rmhdMod.physics?.resistive).toBe(false);
    expect(rmhdMod.physics?.resistivity).toBe(0);
    expect(rmhdMod.numerics?.order).toBe(2);
    expect(rmhdMod.numerics?.cfl).toBe(0.2);
  });

  it("enforces R4 Decision 1 activeModules filtering, RMHD gates, leave-RMHD cleanup, CT-MHD HLLD, and env module inference", () => {
    // High #19 & #20: buildDisableCtEdits clears troubled/adaptive keys on active files only
    const ctBundle = {
      files: {
        "case.toml": stringifyCase({
          modules: { enabled: ["hydro"] },
          structured: {
            parameters: {
              ct_face_p2a_adaptive: true,
              ct_troubled_state_enabled: true,
              ct_troubled_face_reconstruction_enabled: true,
              ct_troubled_face_p2a_enabled: true,
              ct_troubled_edge_emf_enabled: true,
            },
          },
        }),
        "electromagnetics.toml": stringifyCase({
          physics: { equations: "MHD", ct: true },
          structured: { parameters: { ct_troubled_state_enabled: true } },
        }),
        "resistive_mhd.toml": stringifyCase({
          physics: { resistive: true },
          structured: { parameters: { ct_resistive_integrator: "rkl2_strang" } },
        }),
        "hydro.toml": stringifyCase({
          structured: { parameters: { implicit: true } },
        }),
      },
    };
    const ctDisableEdits = buildDisableCtEdits(ctBundle, { activeModules: ["hydro"] });
    expect(ctDisableEdits.some((e) => e.file === "electromagnetics.toml" || e.file === "resistive_mhd.toml")).toBe(false);
    expect(ctDisableEdits.map((e) => e.path?.at(-1))).toEqual([
      "ct_face_p2a_adaptive",
      "ct_troubled_state_enabled",
      "ct_troubled_face_reconstruction_enabled",
      "ct_troubled_face_p2a_enabled",
      "ct_troubled_edge_emf_enabled",
    ]);
    expect(buildDisableResistiveEdits(ctBundle, { activeModules: ["hydro"] })).toEqual([]);
    expect(buildDisableImplicitEdits(ctBundle, { activeModules: ["relativistic_mhd", "diagnostics_monitors"] })).toEqual([]);
    expect(buildDisableImplicitEdits(ctBundle, { activeModules: ["hydro"] })).toEqual([
      { file: "hydro.toml", path: ["structured", "parameters", "implicit"], value: undefined },
    ]);

    // High #14: RMHD enable forces extensions=undefined even on CPU+diagnostics and float64 on checkpoint/parallel
    const cpuExtCase = {
      files: {
        "case.toml": stringifyCase({
          backend: { mesh_type: "structured", device: "cpu" },
          modules: { enabled: ["hydro", "diagnostics_monitors"] },
          checkpoint: { enabled: true },
          output: { directory: "   ", write: true },
          structured: { precision: "float32", extensions: ["hook.jl"] },
        }),
        "relativistic_mhd.toml": stringifyCase({
          physics: { equations: "RMHD", ct: true },
          numerics: { order: 1, riemann: "hll" },
        }),
      },
    };
    const appliedRmhd = applyBundleEdits(
      cpuExtCase,
      buildEnableRmhdEdits(
        cpuExtCase,
        mergeBundleForView(parseCaseBundle(cpuExtCase).docs),
        "structured",
        ["relativistic_mhd", "diagnostics_monitors"],
      ),
    );
    const mDoc = parseCaseSource(appliedRmhd.files["case.toml"]);
    const rDoc = parseCaseSource(appliedRmhd.files["relativistic_mhd.toml"]);
    expect(mDoc.structured?.extensions).toBeUndefined();
    expect(mDoc.structured?.precision).toBe("float64");
    expect(mDoc.output?.directory).toBe("PLT");
    expect(rDoc.numerics?.order).toBe(2);

    // High #18: leaving RMHD cleans rank_layout and rmhd_* keys
    const rmhdDirtyLeave = {
      files: {
        "case.toml": stringifyCase({
          backend: { mesh_type: "structured", device: "cpu" },
          modules: { enabled: ["relativistic_mhd"] },
          structured: {
            ghost_width: 2,
            rank_layout: [[1, 1, 1]],
            parameters: { rmhd_density: 1.0, rmhd_planar_modes: [1, 1], cfl_keep: 0.3 },
          },
        }),
      },
    };
    const leftDoc = parseCaseSource(
      applyBundleEdits(
        rmhdDirtyLeave,
        buildLeaveRmhdEdits(
          rmhdDirtyLeave,
          mergeBundleForView(parseCaseBundle(rmhdDirtyLeave).docs),
          "structured",
          ["hydro"],
        ),
      ).files["case.toml"],
    );
    expect(leftDoc.structured?.rank_layout).toBeUndefined();
    expect(leftDoc.structured?.parameters).toEqual({ cfl_keep: 0.3 });

    // High #17: CT-MHD eigen/primitive forces hlld
    const ctEigen = {
      files: {
        "case.toml": stringifyCase({
          modules: { enabled: ["hydro", "electromagnetics"] },
          structured: { parameters: { reconstruction: "eigen" } },
        }),
        "hydro.toml": stringifyCase({ numerics: { order: 7, riemann: "kep" } }),
        "electromagnetics.toml": stringifyCase({ physics: { equations: "MHD", ct: true } }),
      },
    };
    expect(reconcileHydroRiemannForModules(ctEigen, "structured", ["hydro", "electromagnetics"], ["hydro"])).toEqual([
      {
        file: "hydro.toml",
        path: ["numerics", "riemann"],
        value: "hlld",
        ensureContent: expect.any(String),
      },
    ]);

    // Medium #14 + R3 Decision 5 + R5 L3: inferCaseModules infers diagnostics & electromagnetics from [environment] and ct_* params
    expect(
      inferCaseModules({
        environment: { OPENCFD_CT_EM_PRODUCTION_CAPTURE: "true" },
      }),
    ).toEqual(["hydro", "electromagnetics", "diagnostics_monitors"]);
    expect(
      inferCaseModules({
        environment: { OPENCFD_CT_LOCAL_ENERGY_AUDIT_RUSANOV: "1" },
      }),
    ).toEqual(["hydro", "electromagnetics", "diagnostics_monitors"]);
    expect(
      inferCaseModules({
        environment: { OPENCFD_CT_ENERGY_BUDGET_FILE: "budget.tsv" },
      }),
    ).toEqual(["hydro", "electromagnetics", "diagnostics_monitors"]);
    expect(
      inferCaseModules({
        structured: { parameters: { ct_split_energy_closure: true } },
      }),
    ).toEqual(["hydro", "electromagnetics"]);

    // Phase D: inferCaseModules parity with Julia + cleanup helpers
    expect(
      DIAGNOSTICS_SUBSECTIONS.find(([sec]) => sec === "ct_audits")?.[1],
    ).toContain("ct_local_energy_audit_rusanov");
    expect(
      inferCaseModules({
        environment: {
          OPENCFD_CT_GLOBAL_MASS_AUDIT_FILE: "mass.dat",
          OPENCFD_CT_EVOLUTION_WITNESS_FILE: "witness.dat",
        },
      }),
    ).toEqual(["hydro", "diagnostics_monitors"]);
    expect(
      inferCaseModules({
        structured: {
          parameters: {
            ct_emf_scheme: 2,
            ct_rkl2_max_stages: 64,
            ct_rkl2_safety: 0.9,
            ct_initial_projection: true,
            ct_energy_budget: false,
          },
        },
        environment: { OPENCFD_CT_ENERGY_BUDGET: "true" },
      }),
    ).toEqual(["hydro"]);
    expect(
      inferCaseModules({
        physics: { equations: "RMHD" },
        structured: { parameters: { debug_nan: true } },
      }),
    ).toEqual(["relativistic_mhd", "diagnostics_monitors"]);
    expect(
      inferCaseModules({
        structured: { parameters: { B0: 1.5, wall_perturbation: true, gmres_m: 20 } },
      }),
    ).toEqual(["hydro", "viscous_turbulence", "electromagnetics", "implicit_solver"]);
    expect(
      inferCaseModules({
        structured: { parameters: { implicit_solver: "gmres", sponge_sigma_max: 2.0, ct_rkl2_max_stages: 16 } },
      }),
    ).toEqual(["hydro", "electromagnetics", "resistive_mhd", "implicit_solver", "flow_control_sources"]);
    expect(isCheckpointRequested({ enabled: false, restart: "CHK/step_10" })).toBe(true);
    expect(isCheckpointRequested({ enabled: false, restart: "   " })).toBe(false);

    const disableDiagEdits = buildDisableDiagnosticsEdits({
      files: {
        "case.toml": stringifyCase({
          initializer: "Custom",
          modules: { enabled: ["hydro", "diagnostics_monitors"] },
          structured: { parameters: { debug_nan: true } },
          environment: {
            OPENCFD_CT_ENERGY_BUDGET: "true",
            OPENCFD_CT_ENERGY_BUDGET_FILE: "eb.dat",
            KEEP_ENV: "1",
          },
        }),
      },
    });
    expect(disableDiagEdits).toEqual(
      expect.arrayContaining([
        { file: "case.toml", path: ["initializer"], value: "Sod" },
        { file: "case.toml", path: ["environment", "OPENCFD_CT_ENERGY_BUDGET"], value: undefined },
        { file: "case.toml", path: ["environment", "OPENCFD_CT_ENERGY_BUDGET_FILE"], value: undefined },
      ]),
    );
  });

  it("handles R6 #10/#9/#28/#30/#36 for tolerance, diffrot polarity, active diag cleanup, RMHD empty output dir, and CT disable ghost_width", () => {
    // #10: near-default number tolerance 1e-12 vs non-inert slight drift
    expect(isInertDisabledModuleParameter("implicit_solver", "implicit_CFL", 10.0)).toBe(true);
    expect(isInertDisabledModuleParameter("implicit_solver", "implicit_CFL", 10.0 + 1e-5)).toBe(false);
    // Float32 rounding representation of Re_target=1000.0 etc. or 0.9 stays inert
    expect(isInertDisabledModuleParameter("resistive_mhd", "ct_rkl2_safety", Math.fround(0.9))).toBe(true);

    // #9: rotating_frame_enabled inert polarity is false
    expect(isInertDisabledModuleParameter("flow_control_sources", "rotating_frame_enabled", false)).toBe(true);
    expect(isInertDisabledModuleParameter("flow_control_sources", "rotating_frame_enabled", true)).toBe(false);

    // #28: buildClearDiagnosticsEdits & buildCleanDisabledModuleParamsEdits remove active diag keys from case.toml [structured.parameters]
    const diagBundle = {
      files: {
        "case.toml": [
          "[structured.parameters]",
          "ct_positivity_diagnostics = true",
          "ct_em_flux_capture = true",
          "implicit = true",
        ].join("\n"),
      },
    };
    const clearDiag = buildClearDiagnosticsEdits(diagBundle, "all");
    expect(clearDiag).toEqual(
      expect.arrayContaining([
        { file: "case.toml", path: ["structured", "parameters", "ct_positivity_diagnostics"], value: undefined },
        { file: "case.toml", path: ["structured", "parameters", "ct_em_flux_capture"], value: undefined },
      ]),
    );
    const cleanDisabled = buildCleanDisabledModuleParamsEdits(diagBundle, ["hydro"]);
    expect(cleanDisabled).toEqual(
      expect.arrayContaining([
        { file: "case.toml", path: ["structured", "parameters", "ct_positivity_diagnostics"], value: undefined },
        { file: "case.toml", path: ["structured", "parameters", "ct_em_flux_capture"], value: undefined },
        { file: "case.toml", path: ["structured", "parameters", "implicit"], value: undefined },
      ]),
    );

    // #30: buildEnableRmhdEdits sets output.directory = "PLT" when empty regardless of whether RMHD file existed
    const emptyOutBundle = {
      files: {
        "case.toml": [
          "[backend]",
          'mesh_type = "structured"',
          "[output]",
          'directory = ""',
          "[modules]",
          'enabled = ["hydro"]',
        ].join("\n"),
        "hydro.toml": '[physics]\nequations = "compressible"\n',
        "relativistic_mhd.toml": '[physics]\nequations = "RMHD"\nct = true\n',
      },
    };
    const rmhdEdits = buildEnableRmhdEdits(emptyOutBundle, {}, "structured", ["hydro", "relativistic_mhd"]);
    expect(rmhdEdits).toEqual(
      expect.arrayContaining([
        { file: "case.toml", path: ["output", "directory"], value: "PLT" },
      ]),
    );

    // #36: buildDisableCtEdits bumps structured.ghost_width < 4 to 4
    const ctGhostBundle = {
      files: {
        "case.toml": [
          "[backend]",
          'mesh_type = "structured"',
          "[structured]",
          "ghost_width = 2",
          "[modules]",
          'enabled = ["hydro", "electromagnetics"]',
        ].join("\n"),
        "hydro.toml": '[physics]\nequations = "MHD"\n',
        "electromagnetics.toml": "[physics]\nct = true\n",
      },
    };
    const ctOffEdits = buildDisableCtEdits(ctGhostBundle, { activeModules: ["hydro", "electromagnetics"] });
    expect(ctOffEdits).toEqual(
      expect.arrayContaining([
        { file: "case.toml", path: ["structured", "ghost_width"], value: 4 },
      ]),
    );
  });

  it("covers Stage 4 desktop-Julia parity fixes (#3 RMHD cells, #10 CT disable default topology, #11 point6 quad, #12 mergeBundleForView, #13 hydro params, #21e implicit CT)", () => {
    // Bug #3: 1D CPU RMHDUniform with omitted/1x1x1 cells and order=2 bumps cells[0] to 4
    const rmhdCpuOneCell = {
      files: {
        "case.toml": stringifyCase({
          initializer: "Sod",
          backend: { mesh_type: "structured", device: "cpu" },
          mesh: { kind: "cartesian", cells: [1, 1, 1] },
          modules: { enabled: ["hydro"] },
        }),
      },
    };
    const rmhdEdits = buildEnableRmhdEdits(
      rmhdCpuOneCell,
      mergeBundleForView(parseCaseBundle(rmhdCpuOneCell).docs),
      "structured",
      ["relativistic_mhd"],
    );
    expect(rmhdEdits).toEqual(
      expect.arrayContaining([
        { file: "case.toml", path: ["mesh", "cells"], value: [4, 1, 1] },
        { file: "case.toml", path: ["initializer"], value: "RMHDUniform" },
      ]),
    );

    // Bug #10: omitted backend.mesh_type defaults to unstructured, so buildDisableCtEdits must not inject structured.ghost_width
    const omittedMeshTypeCt = {
      files: {
        "case.toml": stringifyCase({
          modules: { enabled: ["hydro", "electromagnetics"] },
          structured: { ghost_width: 2 },
        }),
      },
    };
    expect(buildDisableCtEdits(omittedMeshTypeCt, { activeModules: ["hydro", "electromagnetics"] })).toEqual([]);

    // Bug #11: enabling CT with ct_emf_scheme=2 resets explicit structured_face_quadrature=6 -> 2
    const quad6Bundle = {
      files: {
        "case.toml": stringifyCase({
          backend: { mesh_type: "structured", device: "cpu" },
          modules: { enabled: ["hydro", "electromagnetics"] },
        }),
        "hydro.toml": stringifyCase({
          physics: { equations: "compressible" },
          structured: { parameters: { structured_face_quadrature: 6, reconstruction: "eigen" } },
        }),
        "electromagnetics.toml": stringifyCase({
          physics: { equations: "MHD", ct: true },
          structured: { parameters: { ct_emf_scheme: 2 } },
        }),
      },
    };
    const ctRecon = buildEnableCtReconciliationEdits(
      quad6Bundle,
      mergeBundleForView(parseCaseBundle(quad6Bundle).docs),
      ["hydro", "electromagnetics"],
      "structured",
      { forceCt: true },
    );
    expect(ctRecon.edits).toEqual(
      expect.arrayContaining([
        { file: "hydro.toml", path: ["structured", "parameters", "structured_face_quadrature"], value: 2 },
      ]),
    );
    expect(ctRecon.notices.some((n) => n.includes("structured_face_quadrature = 2"))).toBe(true);

    // Bug #12: mergeBundleForView ignores non-canonical sections and omits inert diagnostics on unstructured/RMHD
    const unstructPassiveDiag = parseCaseBundle({
      files: {
        "case.toml": stringifyCase({
          backend: { mesh_type: "unstructured", device: "cpu" },
          modules: { enabled: ["hydro", "diagnostics_monitors"] },
        }),
        "hydro.toml": "[physics]\nequations = 'compressible'\n[extra_ignored]\nfoo = 1\n",
        "diagnostics_monitors.toml": "[time_average]\naverage = false\navg_step = 10\n",
      },
    });
    const mergedPassive = mergeBundleForView(unstructPassiveDiag.docs) as Record<string, unknown>;
    expect(mergedPassive.extra_ignored).toBeUndefined();
    expect(mergedPassive.structured).toBeUndefined();

    // Seeded structured defaults expose hydro structured.parameters
    const seededStruct = parseCaseBundle({
      files: {
        "case.toml": stringifyCase({
          backend: { mesh_type: "structured", device: "cpu" },
          modules: { enabled: ["hydro", "viscous_turbulence"] },
        }),
      },
    });
    const mergedSeeded = mergeBundleForView(seededStruct.docs);
    expect(mergedSeeded.structured?.parameters?.structured_face_quadrature).toBe(2);
    expect(mergedSeeded.structured?.parameters?.viscous_order).toBe(2);

    // Low #21e: resolveActiveCtMhdState treats implicit_solver as CT disabled
    expect(
      resolveActiveCtMhdState(quad6Bundle, ["hydro", "electromagnetics", "implicit_solver"]).ctEnabled,
    ).toBe(false);

    // R10-H13: applyBundleEdits skips corrupted module TOML without throwing or clobbering it
    const brokenParked = {
      files: {
        "case.toml": stringifyCase({ modules: { enabled: ["hydro"] } }),
        "viscous_turbulence.toml": "[broken_toml",
      },
    };
    const editedBroken = applyBundleEdits(brokenParked, [
      { file: "case.toml", path: ["modules"], value: { enabled: ["hydro", "viscous_turbulence"] } },
      { file: "viscous_turbulence.toml", path: ["physics", "viscous"], value: true },
    ]);
    expect(parseCaseSource(editedBroken.files["case.toml"]).modules?.enabled).toEqual([
      "hydro",
      "viscous_turbulence",
    ]);
    expect(editedBroken.files["viscous_turbulence.toml"]).toBe("[broken_toml");

    // R10-M20: buildClearEmEnvEdits removes active EM/CT env keys while keeping device & non-CT diagnostic env
    const emEnvCase = {
      files: {
        "case.toml": stringifyCase({
          modules: { enabled: ["hydro", "diagnostics_monitors"] },
          environment: {
            OPENCFD_DEVICE: "cpu",
            OPENCFD_ENTROPY_DIAGNOSTIC: "true",
            OPENCFD_CT_LOWBETA_CONDITIONING: "true",
            OPENCFD_CT_CARRIER_RATIO_FLOOR: "1e-6",
            OPENCFD_CT_DUAL_E_CONDITION_ENTER: "0.1",
            OPENCFD_CT_EM_FLUX_CAPTURE: "on",
          },
        }),
      },
    };
    const clearEmEdits = buildClearEmEnvEdits(emEnvCase);
    expect(clearEmEdits).toEqual([
      { file: "case.toml", path: ["environment", "OPENCFD_CT_LOWBETA_CONDITIONING"], value: undefined },
      { file: "case.toml", path: ["environment", "OPENCFD_CT_CARRIER_RATIO_FLOOR"], value: undefined },
      { file: "case.toml", path: ["environment", "OPENCFD_CT_DUAL_E_CONDITION_ENTER"], value: undefined },
      { file: "case.toml", path: ["environment", "OPENCFD_CT_EM_FLUX_CAPTURE"], value: undefined },
    ]);
  });
});
