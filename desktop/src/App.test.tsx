import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { ResultsBrowser } from "./components/ResultsBrowser";
import { RunConsole } from "./components/RunConsole";
import * as api from "./lib/workbenchApi";
import type { RunSnapshot } from "./types";

describe("Simflow workbench", () => {
  afterEach(async () => {
    const status = await api.runStatus();
    if (status.running) await api.stopRun();
    cleanup();
    vi.restoreAllMocks();
  });

  it("loads a case, validates it, and controls a solver run without re-subscribing listeners on case switch", async () => {
    const onOutSpy = vi.spyOn(api, "onRunOutput");
    const onStatSpy = vi.spyOn(api, "onRunStatus");
    const user = userEvent.setup();
    render(<App />);

    expect(screen.getByText("Simflow Workbench")).toBeInTheDocument();
    expect(screen.queryByText("OpenCFD Workbench")).not.toBeInTheDocument();
    expect((await screen.findAllByText("unstructured_smoke")).length).toBeGreaterThan(0);
    await user.click(screen.getByRole("button", { name: "校验" }));
    expect(await screen.findByText("配置有效")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "运行算例" }));
    expect(await screen.findByText("unstructured_smoke 已启动", {}, { timeout: 3000 })).toBeInTheDocument();
    expect((await api.runStatus()).running).toBe(true);
    expect(screen.getByRole("log", { name: "求解器日志" })).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /unstructured_sod/ }));
    expect(onOutSpy).toHaveBeenCalledTimes(1);
    expect(onStatSpy).toHaveBeenCalledTimes(1);

    await user.click(screen.getByRole("button", { name: "停止" }));
    await waitFor(() => expect(screen.getByText("READY")).toBeInTheDocument());
  });

  it("creates a new case (including dotted stems) from the native template", async () => {
    const user = userEvent.setup();
    render(<App />);
    await screen.findAllByText("unstructured_smoke");
    await user.click(screen.getByTitle("新建算例"));
    const input = screen.getByLabelText("算例名称");
    await user.clear(input);
    await user.type(input, "ui_generated_v1.2");
    await user.click(screen.getByRole("button", { name: "创建" }));
    expect((await screen.findAllByText("ui_generated_v1.2")).length).toBeGreaterThan(0);
  });

  it("opens the read-only capability report without starting or changing a case", async () => {
    const report = "# 工作区具名能力\n默认不是实例参数\n未验证范围仍保留";
    const query = vi.spyOn(api, "algorithmCapabilities").mockResolvedValue({ ok: true, stdout: report, stderr: "", exitCode: 0 });
    const user = userEvent.setup();
    render(<App />);
    await screen.findAllByText("unstructured_smoke");
    await user.click(screen.getByRole("button", { name: "能力" }));
    await waitFor(() => expect(screen.getByLabelText("同源能力报告").textContent).toBe(report));
    expect(query).toHaveBeenCalledTimes(1);
    expect((await api.runStatus()).running).toBe(false);
  });

  it("only offers boundary names accepted by the active backend", async () => {
    const user = userEvent.setup();
    render(<App />);
    await screen.findAllByText("unstructured_smoke");
    await user.click(screen.getByRole("button", { name: "网格" }));
    const values = Array.from(
      (screen.getByLabelText("XLO") as HTMLSelectElement).options,
      (option) => option.value,
    );
    expect(values).toEqual([
      "zero_gradient",
      "periodic",
      "slip_wall",
      "no_slip_wall",
      "symmetry",
      "supersonic_outflow",
    ]);
  });

  it("shows ParaView action for .pvtu/.pvd, validates RunConsole counts, and reports openResult errors", async () => {
    const onOpen = vi.fn();
    render(
      <ResultsBrowser
        results={[
          { name: "mesh.pvtu", relativePath: "PLT/mesh.pvtu", kind: "PLT", extension: "pvtu", size: 120, modified: 100 },
          { name: "series.pvd", relativePath: "PLT/series.pvd", kind: "PLT", extension: "pvd", size: 220, modified: 100 },
          { name: "chk-1.h5", relativePath: "CHK/chk-1.h5", kind: "CHK", extension: "h5", size: 300, modified: 100 },
        ]}
        onRefresh={vi.fn()}
        onOpen={onOpen}
      />,
    );
    const rows = screen.getAllByRole("row");
    expect(within(rows[1]).getByTitle("使用 ParaView 打开")).toBeInTheDocument();
    expect(within(rows[2]).getByTitle("使用 ParaView 打开")).toBeInTheDocument();

    cleanup();
    const onRanks = vi.fn();
    render(
      <RunConsole
        snapshot={{ running: false, pid: null, caseName: null, startedAt: null, exitCode: null }}
        logs={[]}
        progress={[]}
        mpiRanks={2}
        juliaThreads={1}
        onMpiRanksChange={onRanks}
        onJuliaThreadsChange={vi.fn()}
        onStart={vi.fn()}
        onStop={vi.fn()}
        onClear={vi.fn()}
      />,
    );
    const ranksInput = screen.getByLabelText("MPI ranks") as HTMLInputElement;
    fireEvent.focus(ranksInput);
    fireEvent.change(ranksInput, { target: { value: "0" } });
    expect(onRanks).not.toHaveBeenCalled();
    fireEvent.blur(ranksInput);
    expect(ranksInput.value).toBe("2");

    cleanup();
    vi.spyOn(api, "openResult").mockRejectedValue(new Error("paraview not found"));
    vi.spyOn(api, "listResults").mockResolvedValue([
      { name: "mesh.pvtu", relativePath: "PLT/mesh.pvtu", kind: "PLT", extension: "pvtu", size: 120, modified: 100 },
    ]);
    const user = userEvent.setup();
    render(<App />);
    await screen.findAllByText("unstructured_smoke");
    await user.click(screen.getByRole("button", { name: "结果" }));
    await user.click(await screen.findByTitle("使用 ParaView 打开"));
    expect(await screen.findByText(/paraview not found/)).toBeInTheDocument();

    cleanup();
    // R5 M5: RunConsole displays STARTING/STOPPING states and disables duplicate stop clicks
    render(
      <RunConsole
        snapshot={{ running: true, stopping: false, pid: null, caseName: "smoke", startedAt: 1, exitCode: null }}
        logs={[]}
        progress={[]}
        mpiRanks={1}
        juliaThreads={1}
        onMpiRanksChange={vi.fn()}
        onJuliaThreadsChange={vi.fn()}
        onStart={vi.fn()}
        onStop={vi.fn()}
        onClear={vi.fn()}
      />,
    );
    expect(screen.getByText("STARTING...")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "停止" })).toBeEnabled();

    cleanup();
    render(
      <RunConsole
        snapshot={{ running: true, stopping: true, pid: 4321, caseName: "smoke", startedAt: 1, exitCode: null }}
        logs={[]}
        progress={[]}
        mpiRanks={1}
        juliaThreads={1}
        onMpiRanksChange={vi.fn()}
        onJuliaThreadsChange={vi.fn()}
        onStart={vi.fn()}
        onStop={vi.fn()}
        onClear={vi.fn()}
      />,
    );
    expect(screen.getByText("PID 4321 (STOPPING)")).toBeInTheDocument();
    expect(screen.getByText("STOPPING")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "停止中..." })).toBeDisabled();
  });

  it("reconciles stopped status in stop() when stopRun fails after child exit", async () => {
    vi.spyOn(api, "startRun").mockResolvedValue({
      running: true,
      stopping: false,
      runId: 101,
      pid: 9999,
      caseName: "unstructured_smoke",
      startedAt: 1,
      exitCode: null,
    });
    const user2 = userEvent.setup();
    render(<App />);
    await screen.findAllByText("unstructured_smoke");
    await user2.click(screen.getByRole("button", { name: "运行算例" }));
    await screen.findByText(/已启动/);

    vi.spyOn(api, "stopRun").mockRejectedValueOnce(new Error("process already exited"));
    const getStatusSpy = vi.spyOn(api, "runStatus").mockResolvedValueOnce({
      running: false,
      stopping: false,
      runId: 101,
      pid: 9999,
      caseName: "unstructured_smoke",
      startedAt: 1,
      exitCode: 0,
    });
    await user2.click(screen.getByRole("button", { name: "停止" }));
    await waitFor(() => expect(getStatusSpy).toHaveBeenCalled());
    await waitFor(() => expect(screen.getByRole("button", { name: "启动" })).toBeEnabled());
    expect(screen.getByText("READY")).toBeInTheDocument();
  });

  it("ignores delayed running=true status snapshots once a runId has finished (#35)", async () => {
    let statusHandler: ((s: RunSnapshot) => void) | undefined;
    vi.spyOn(api, "onRunStatus").mockImplementation(async (handler) => {
      statusHandler = handler;
      return () => {
        statusHandler = undefined;
      };
    });
    vi.spyOn(api, "startRun").mockResolvedValue({
      running: true,
      stopping: false,
      runId: 201,
      pid: 8888,
      caseName: "unstructured_smoke",
      startedAt: 1,
      exitCode: null,
    });

    const user = userEvent.setup();
    render(<App />);
    await screen.findAllByText("unstructured_smoke");
    await user.click(screen.getByRole("button", { name: "启动" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "停止" })).toBeEnabled());

    statusHandler?.({
      running: false,
      stopping: false,
      runId: 201,
      pid: 8888,
      caseName: "unstructured_smoke",
      startedAt: 1,
      exitCode: 0,
    });
    await waitFor(() => expect(screen.getByRole("button", { name: "启动" })).toBeEnabled());

    // Deliver a stale out-of-order running=true snapshot for the finished runId
    statusHandler?.({
      running: true,
      stopping: false,
      runId: 201,
      pid: 8888,
      caseName: "unstructured_smoke",
      startedAt: 1,
      exitCode: null,
    });
    await waitFor(() => expect(screen.getByRole("button", { name: "启动" })).toBeEnabled());
    expect(screen.queryByRole("button", { name: "停止" })).toBeNull();
    vi.restoreAllMocks();
  });

  it("does not clobber finished run state when stopRun fails concurrently (#13)", async () => {
    try {
      let statusHandler: ((s: RunSnapshot) => void) | undefined;
      vi.spyOn(api, "onRunStatus").mockImplementation(async (handler) => {
        statusHandler = handler;
        return () => {
          statusHandler = undefined;
        };
      });
      vi.spyOn(api, "startRun").mockResolvedValue({
        running: true,
        stopping: false,
        runId: 301,
        pid: 7777,
        caseName: "unstructured_smoke",
        startedAt: 1,
        exitCode: null,
      });
      let rejectStop!: (err: Error) => void;
      vi.spyOn(api, "stopRun").mockImplementationOnce(
        () =>
          new Promise<RunSnapshot>((_resolve, reject) => {
            rejectStop = reject;
          }),
      );
      const runStatusSpy = vi.spyOn(api, "runStatus");
      let resolveStatus!: (snap: RunSnapshot) => void;
      runStatusSpy.mockImplementationOnce(async () => ({
        running: false,
        stopping: false,
        runId: null,
        pid: null,
        caseName: null,
        startedAt: null,
        exitCode: null,
      }));

      const user = userEvent.setup();
      render(<App />);
      await screen.findAllByText("unstructured_smoke");
      await user.click(screen.getByRole("button", { name: "启动" }));
      await waitFor(() => expect(screen.getByRole("button", { name: "停止" })).toBeEnabled());

      // When stopRun rejects while runStatus() is in flight, a concurrent terminal snapshot arrives before runStatus resolves
      runStatusSpy.mockImplementationOnce(
        () =>
          new Promise<RunSnapshot>((resolve) => {
            resolveStatus = resolve;
          }),
      );

      await user.click(screen.getByRole("button", { name: "停止" }));
      rejectStop(new Error("already exited"));
      await waitFor(() => expect(resolveStatus).toBeDefined());

      // Terminal run-status arrives while await api.runStatus() inside catch is still pending
      statusHandler?.({
        running: false,
        stopping: false,
        runId: 301,
        pid: 7777,
        caseName: "unstructured_smoke",
        startedAt: 1,
        exitCode: 0,
      });
      await waitFor(() => expect(screen.getByRole("button", { name: "启动" })).toBeEnabled());

      // Now stale runStatus() resolves with running=true; stop() catch must NOT overwrite finished state or status!
      resolveStatus({
        running: true,
        stopping: false,
        runId: 301,
        pid: 7777,
        caseName: "unstructured_smoke",
        startedAt: 1,
        exitCode: null,
      });
      await waitFor(() => expect(screen.getByRole("button", { name: "启动" })).toBeEnabled());
      expect(screen.queryByRole("button", { name: "停止" })).toBeNull();
      expect(screen.queryByText(/already exited/)).toBeNull();
    } finally {
      vi.restoreAllMocks();
    }
  });

  it("ignores syntax errors in parked disabled module files and allows opening/repairing broken case.toml (#6)", async () => {
    const user = userEvent.setup();
    vi.spyOn(api, "readCase").mockResolvedValueOnce({
      files: {
        "case.toml": 'name = "parked_bad"\n[modules]\nenabled = ["hydro"]\n[backend]\nmesh_type = "structured"\ndevice = "cpu"\n',
        "hydro.toml": '[physics]\nequations = "compressible"\n[numerics]\norder = 7\nriemann = "hllc"\n',
        "viscous_turbulence.toml": "[broken_parked_toml",
      },
    });
    render(<App />);
    await screen.findAllByText("unstructured_smoke");
    expect(screen.getByRole("button", { name: "基本" })).toBeEnabled();
    expect(screen.getByRole("button", { name: "校验" })).toBeEnabled();
    expect(screen.getByRole("button", { name: "运行算例" })).toBeEnabled();
    await user.click(screen.getByRole("button", { name: "TOML" }));
    await user.click(screen.getByRole("tab", { name: /viscous_turbulence\.toml/ }));
    expect(screen.getByLabelText("TOML 源码")).toHaveAttribute("readonly");
    expect(screen.getByRole("button", { name: "物理" })).toBeEnabled();

    // Selecting a case with broken case.toml opens directly to TOML tab for repair
    vi.spyOn(api, "readCase").mockResolvedValueOnce({
      files: {
        "case.toml": "[unfinished_case",
        "hydro.toml": '[physics]\nequations = "compressible"\n',
      },
    });
    await user.click(screen.getByRole("button", { name: /unstructured_sod/ }));
    const editor = await screen.findByLabelText("TOML 源码");
    expect(editor).toHaveValue("[unfinished_case");
    expect(editor).not.toHaveAttribute("readonly");
    expect(screen.getByRole("button", { name: "基本" })).toBeDisabled();
    fireEvent.change(editor, {
      target: { value: 'name = "repaired"\n[modules]\nenabled = ["hydro"]\n' },
    });
    expect(screen.getByRole("button", { name: "基本" })).toBeEnabled();
  });

  it("does not overwrite terminal error status when concurrent stopRun resolves after finish (#18), and resets NewCaseDialog (#21b)", async () => {
    let statusHandler: ((s: RunSnapshot) => void) | undefined;
    vi.spyOn(api, "onRunStatus").mockImplementation(async (h) => {
      statusHandler = h;
      return () => {};
    });
    vi.spyOn(api, "startRun").mockResolvedValueOnce({
      running: true,
      stopping: false,
      runId: 501,
      pid: 5555,
      caseName: "unstructured_smoke",
      startedAt: 1,
      exitCode: null,
    });
    let resolveStop!: (s: RunSnapshot) => void;
    vi.spyOn(api, "stopRun").mockImplementationOnce(
      () => new Promise<RunSnapshot>((resolve) => { resolveStop = resolve; }),
    );
    const user = userEvent.setup();
    render(<App />);
    await screen.findAllByText("unstructured_smoke");
    await user.click(screen.getByRole("button", { name: "运行算例" }));
    await screen.findByText(/已启动/);

    await user.click(screen.getByRole("button", { name: "停止" }));
    statusHandler?.({
      running: false,
      stopping: false,
      runId: 501,
      pid: 5555,
      caseName: "unstructured_smoke",
      startedAt: 1,
      exitCode: 2,
    });
    expect(await screen.findByText("计算异常结束，退出码 2")).toBeInTheDocument();

    resolveStop({
      running: false,
      stopping: false,
      runId: 501,
      pid: null,
      caseName: null,
      startedAt: null,
      exitCode: null,
    });
    await waitFor(() => expect(screen.getByRole("button", { name: "启动" })).toBeEnabled());
    expect(screen.getByText("计算异常结束，退出码 2")).toBeInTheDocument();

    // NewCaseDialog resets on reopen and supports Escape / Enter (#21b)
    await user.click(screen.getByTitle("新建算例"));
    const input1 = screen.getByLabelText("算例名称") as HTMLInputElement;
    await user.clear(input1);
    await user.type(input1, "temp_name");
    fireEvent.keyDown(screen.getByRole("dialog"), { key: "Escape" });
    expect(screen.queryByRole("dialog")).toBeNull();

    await user.click(screen.getByTitle("新建算例"));
    const input2 = screen.getByLabelText("算例名称") as HTMLInputElement;
    expect(input2.value).toBe("new_case");
    const createSpy = vi.spyOn(api, "createCase").mockResolvedValueOnce({
      name: "enter_case",
      fileName: "enter_case",
      relativePath: "config/cases/enter_case",
      modified: 0,
    });
    await user.clear(input2);
    await user.type(input2, "enter_case");
    fireEvent.keyDown(screen.getByRole("dialog"), { key: "Enter" });
    await waitFor(() => expect(createSpy).toHaveBeenCalledWith("enter_case", expect.any(Object)));
  });

  it("handles corrupted newly unparked module TOML without crashing (R10-H13) and restores logs/runId state when startRun fails", async () => {
    const user = userEvent.setup();
    vi.spyOn(api, "readCase").mockResolvedValueOnce({
      files: {
        "case.toml": 'name = "broken_parked_unpark"\n[modules]\nenabled = ["hydro"]\n[backend]\nmesh_type = "structured"\ndevice = "cpu"\n',
        "hydro.toml": '[physics]\nequations = "compressible"\n[numerics]\norder = 7\nriemann = "hllc"\n',
        "viscous_turbulence.toml": "[broken_parked_toml",
      },
    });
    render(<App />);
    await screen.findAllByText("unstructured_smoke");
    await user.click(screen.getByRole("button", { name: "物理" }));
    await user.click(screen.getByLabelText("粘性项"));
    const sourceBox = await screen.findByLabelText("TOML 源码");
    expect(sourceBox).toHaveValue("[broken_parked_toml");
    expect(sourceBox).not.toHaveAttribute("readonly");
    expect(screen.getByRole("tab", { name: /viscous_turbulence\.toml/ })).toHaveAttribute("aria-selected", "true");

    cleanup();
    let outHandler: ((e: { runId: number; stream: "stdout" | "stderr"; line: string; timestamp: number }) => void) | undefined;
    let statusHandler: ((s: RunSnapshot) => void) | undefined;
    vi.spyOn(api, "onRunOutput").mockImplementation(async (h) => {
      outHandler = h;
      return () => {};
    });
    vi.spyOn(api, "onRunStatus").mockImplementation(async (h) => {
      statusHandler = h;
      return () => {};
    });
    vi.spyOn(api, "startRun")
      .mockResolvedValueOnce({
        running: true,
        stopping: false,
        runId: 701,
        pid: 1111,
        caseName: "unstructured_smoke",
        startedAt: 1,
        exitCode: null,
      })
      .mockRejectedValueOnce(new Error("spawn failed"));

    render(<App />);
    await screen.findAllByText("unstructured_smoke");
    await user.click(screen.getByRole("button", { name: "运行算例" }));
    await screen.findByText(/已启动/);
    outHandler?.({ runId: 701, stream: "stdout", line: "Step 1: t=0.01, ρ_avg=1.0", timestamp: 1 });
    statusHandler?.({
      running: false,
      stopping: false,
      runId: 701,
      pid: 1111,
      caseName: "unstructured_smoke",
      startedAt: 1,
      exitCode: 0,
    });
    expect(await screen.findByText(/Step 1: t=0\.01/)).toBeInTheDocument();

    // Return to case view & attempt second run that fails to spawn
    await user.click(screen.getByRole("button", { name: "算例" }));
    await user.click(screen.getByRole("button", { name: "运行算例" }));
    expect(await screen.findByText(/spawn failed/)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "运行" }));
    expect(screen.getByText(/Step 1: t=0\.01/)).toBeInTheDocument();

    // Stale running=true for already finished runId=701 must still be ignored after startRun failure
    statusHandler?.({
      running: true,
      stopping: false,
      runId: 701,
      pid: 1111,
      caseName: "unstructured_smoke",
      startedAt: 1,
      exitCode: null,
    });
    expect(screen.queryByRole("button", { name: "停止" })).toBeNull();
  });
});
