import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import App from "./App";
import * as api from "./lib/workbenchApi";
import type { CaseBundle, CaseFile, CommandResult } from "./types";

const first: CaseFile = { name: "first", fileName: "first", relativePath: "config/cases/first", modified: 0 };
const second: CaseFile = { name: "second", fileName: "second", relativePath: "config/cases/second", modified: 0 };
const environment = { workspace: "E:/workspace-first", julia: "Julia", mpi: null, cuda: null, paraview: null };
const idle = { running: false, pid: null, caseName: null, startedAt: null, exitCode: null };
const valid: CommandResult = { ok: true, stdout: "valid", stderr: "", exitCode: 0 };

function deferred<Value>() {
  let resolve!: (value: Value) => void;
  const promise = new Promise<Value>((complete) => {
    resolve = complete;
  });
  return { promise, resolve };
}

function makeBundle(name: string): CaseBundle {
  return {
    files: {
      "case.toml": `name = "${name.replace(".toml", "")}"`,
      "hydro.toml": '[physics]\nequations = "compressible"',
    },
  };
}

beforeEach(() => {
  vi.spyOn(api, "workspaceStatus").mockResolvedValue(environment);
  vi.spyOn(api, "listCases").mockResolvedValue([first, second]);
  vi.spyOn(api, "readCase").mockImplementation(async (name) => makeBundle(name));
  vi.spyOn(api, "saveCase").mockResolvedValue(first);
  vi.spyOn(api, "runStatus").mockResolvedValue(idle);
  vi.spyOn(api, "listResults").mockResolvedValue([]);
  vi.spyOn(api, "validateCase").mockResolvedValue(valid);
  vi.spyOn(api, "startRun").mockResolvedValue({ ...idle, running: true, pid: 123 });
  vi.spyOn(api, "onRunOutput").mockResolvedValue(() => {});
  vi.spyOn(api, "onRunStatus").mockResolvedValue(() => {});
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

async function openSource() {
  render(<App />);
  await screen.findByText("工作区已就绪");
  fireEvent.click(screen.getByRole("button", { name: "TOML" }));
  return screen.getByLabelText("TOML 源码");
}

it("keeps edits made during a delayed save dirty and saves them before navigation", async () => {
  const pending = deferred<CaseFile>();
  vi.mocked(api.saveCase).mockImplementationOnce(() => pending.promise);
  const source = await openSource();
  fireEvent.change(source, { target: { value: 'name = "version_A"' } });
  fireEvent.click(screen.getByRole("button", { name: "保存" }));
  fireEvent.change(source, { target: { value: 'name = "version_B"' } });
  await act(async () => {
    pending.resolve(first);
  });
  expect(source).toHaveValue('name = "version_B"');
  expect(screen.getByRole("button", { name: "保存" })).toBeEnabled();
  fireEvent.click(screen.getByRole("button", { name: /second/ }));
  await waitFor(() =>
    expect(api.saveCase).toHaveBeenLastCalledWith("first", {
      files: {
        "case.toml": 'name = "version_B"',
        "hydro.toml": '[physics]\nequations = "compressible"',
      },
    }),
  );
  await waitFor(() => expect(screen.getByRole("button", { name: /second/ })).toHaveClass("active"));
});

it("aborts an in-flight navigation if its autosave no longer covers current edits", async () => {
  const pending = deferred<CaseFile>();
  vi.mocked(api.saveCase).mockImplementationOnce(() => pending.promise);
  const source = await openSource();
  fireEvent.change(source, { target: { value: 'name = "version_A"' } });
  fireEvent.click(screen.getByRole("button", { name: /second/ }));
  fireEvent.change(source, { target: { value: 'name = "version_B"' } });
  await act(async () => {
    pending.resolve(first);
  });
  expect(source).toHaveValue('name = "version_B"');
  expect(api.readCase).not.toHaveBeenCalledWith("second");
  expect(screen.getByRole("button", { name: /^first / })).toHaveClass("active");
});

it.each(["empty", "unreadable"])("clears the old editor when a new workspace is %s", async (state) => {
  await openSource();
  const next = { ...environment, workspace: "E:/workspace-next" };
  vi.spyOn(api, "chooseWorkspace").mockResolvedValue(next);
  vi.mocked(api.workspaceStatus).mockResolvedValue(next);
  vi.mocked(api.listCases).mockResolvedValue(state === "empty" ? [] : [first]);
  if (state === "unreadable") vi.mocked(api.readCase).mockRejectedValue(new Error("read denied"));
  fireEvent.click(screen.getByRole("button", { name: "workspace-first" }));
  await screen.findByText("选择或新建一个算例");
  expect(screen.queryByLabelText("TOML 源码")).toBeNull();
  expect(screen.getByRole("button", { name: "保存" })).toBeDisabled();
  expect(screen.getByRole("button", { name: "运行算例" })).toBeDisabled();
  expect(await screen.findByRole("button", { name: "启动" })).toBeDisabled();
  expect(api.saveCase).not.toHaveBeenCalled();
});

it("opens a workspace with broken case.toml directly in the TOML editor for repair while keeping Save/Run/forms locked", async () => {
  await openSource();
  const next = { ...environment, workspace: "E:/workspace-broken-toml" };
  vi.spyOn(api, "chooseWorkspace").mockResolvedValue(next);
  vi.mocked(api.workspaceStatus).mockResolvedValue(next);
  vi.mocked(api.listCases).mockResolvedValue([first]);
  vi.mocked(api.readCase).mockResolvedValue({ files: { "case.toml": "[invalid" } });
  fireEvent.click(screen.getByRole("button", { name: "workspace-first" }));
  await waitFor(() => expect(screen.getByLabelText("TOML 源码")).toHaveValue("[invalid"));
  expect(screen.getByRole("button", { name: "基本" })).toBeDisabled();
  expect(screen.getByRole("button", { name: "保存" })).toBeDisabled();
  expect(screen.getByRole("button", { name: "运行算例" })).toBeDisabled();
  expect(await screen.findByRole("button", { name: "启动" })).toBeDisabled();
  expect(api.saveCase).not.toHaveBeenCalled();
});

it("locks editing during workspace selection and preserves the editor on cancellation", async () => {
  const source = await openSource();
  const pending = deferred<null>();
  vi.spyOn(api, "chooseWorkspace").mockImplementation(() => pending.promise);
  fireEvent.click(screen.getByRole("button", { name: "workspace-first" }));
  expect(source).toBeDisabled();
  await act(async () => {
    pending.resolve(null);
  });
  expect(source).toBeEnabled();
  expect(source).toHaveValue('name = "first"');
});

it("blocks reentrant starts and discards a validation response for stale source", async () => {
  const pending = deferred<CommandResult>();
  vi.mocked(api.validateCase).mockImplementation(() => pending.promise);
  const source = await openSource();
  const start = await screen.findByRole("button", { name: "启动" });
  fireEvent.click(start);
  fireEvent.click(start);
  expect(api.validateCase).toHaveBeenCalledTimes(1);
  fireEvent.change(source, { target: { value: 'name = "newer"' } });
  await act(async () => {
    pending.resolve(valid);
  });
  expect(api.startRun).not.toHaveBeenCalled();
  expect(screen.queryByText("配置有效")).toBeNull();
  expect(source).toHaveValue('name = "newer"');
});

it("retains invalid source and blocks stale form edits until source is repaired", async () => {
  const source = await openSource();
  const invalid = 'name = "important_name"\n[unfinished';
  fireEvent.change(source, { target: { value: invalid } });
  const setup = screen.getByRole("button", { name: "基本" });
  expect(setup).toBeDisabled();
  fireEvent.click(setup);
  expect(source).toHaveValue(invalid);
  fireEvent.change(source, { target: { value: 'name = "important_name"' } });
  expect(setup).toBeEnabled();
  fireEvent.click(setup);
  expect(screen.getByLabelText("名称")).toHaveValue("important_name");
});

it("surfaces sourceError on blocked navigation, refreshes results on save, normalizes double .toml names, filters stale runIds, and serializes initialize vs createCase", async () => {
  // 1. sourceError surfaces explicit feedback & save refreshes results
  const source = await openSource();
  const listCallsBeforeSave = vi.mocked(api.listResults).mock.calls.length;
  fireEvent.change(source, { target: { value: 'name = "saved_ok"' } });
  fireEvent.click(screen.getByRole("button", { name: "保存" }));
  await waitFor(() =>
    expect(vi.mocked(api.listResults).mock.calls.length).toBeGreaterThan(listCallsBeforeSave),
  );

  fireEvent.change(source, { target: { value: "[broken" } });
  fireEvent.click(screen.getByRole("button", { name: /second/ }));
  expect(await screen.findByText(/保存失败：存在 TOML 语法错误/)).toBeInTheDocument();

  // Fix source and create a *.toml.toml case
  fireEvent.change(source, { target: { value: 'name = "first"' } });
  const createSpy = vi
    .spyOn(api, "createCase")
    .mockResolvedValue({ name: "demo", fileName: "demo", relativePath: "config/cases/demo", modified: 0 });
  fireEvent.click(screen.getByTitle("新建算例"));
  fireEvent.change(screen.getByLabelText("算例名称"), { target: { value: "demo.toml.toml" } });
  fireEvent.click(screen.getByRole("button", { name: "创建" }));
  await waitFor(() => expect(createSpy).toHaveBeenCalledWith("demo", expect.any(Object)));

  // 2. Stale runId events from prior run are ignored after starting a new run
  cleanup();
  let emitOut: ((e: import("./types").RunOutputEvent) => void) | null = null;
  let emitStat: ((s: import("./types").RunSnapshot) => void) | null = null;
  vi.spyOn(api, "onRunOutput").mockImplementation(async (h) => {
    emitOut = h;
    return () => {};
  });
  vi.spyOn(api, "onRunStatus").mockImplementation(async (h) => {
    emitStat = h;
    return () => {};
  });
  vi.mocked(api.startRun)
    .mockResolvedValueOnce({ running: true, runId: 1, pid: 101, caseName: "first", startedAt: 1, exitCode: null })
    .mockResolvedValueOnce({ running: true, runId: 2, pid: 102, caseName: "first", startedAt: 2, exitCode: null });

  render(<App />);
  await screen.findByText("工作区已就绪");
  fireEvent.click(screen.getByRole("button", { name: "运行算例" }));
  await screen.findByText("first 已启动");
  await act(async () => {
    emitOut?.({ runId: 1, stream: "stdout", line: "OLD_RUN_LINE", timestamp: 1 });
    emitStat?.({ running: false, runId: 1, pid: 101, caseName: "first", startedAt: 1, exitCode: 0 });
  });
  expect(screen.getByText("OLD_RUN_LINE")).toBeInTheDocument();

  fireEvent.click(screen.getByRole("button", { name: "启动" }));
  await waitFor(() => expect(api.startRun).toHaveBeenCalledTimes(2));
  await act(async () => {
    emitOut?.({ runId: 1, stream: "stdout", line: "STALE_LATE_LINE", timestamp: 2 });
    emitOut?.({ runId: 2, stream: "stdout", line: "FRESH_RUN_LINE", timestamp: 3 });
  });
  expect(screen.queryByText("STALE_LATE_LINE")).toBeNull();
  expect(screen.getByText("FRESH_RUN_LINE")).toBeInTheDocument();

  // 3. Delayed initialize() holds operation lock until finished (blocks overlapping createCase race)
  cleanup();
  const delayedWs = deferred<typeof environment>();
  vi.mocked(api.workspaceStatus).mockImplementationOnce(() => delayedWs.promise);
  const raceCreateSpy = vi.spyOn(api, "createCase");
  raceCreateSpy.mockClear();
  render(<App />);
  fireEvent.click(screen.getByTitle("新建算例"));
  fireEvent.click(screen.getByRole("button", { name: "创建" }));
  expect(raceCreateSpy).not.toHaveBeenCalled();
  await act(async () => {
    delayedWs.resolve(environment);
  });
  await screen.findByText("工作区已就绪");
});

it("keeps minRunIdRef monotonic across workspace switches (#17) and prevents fast-exit runStatus clobber / restores activeRunId on startRun error (#30)", async () => {
  let emitOut: ((e: import("./types").RunOutputEvent) => void) | null = null;
  let emitStat: ((s: import("./types").RunSnapshot) => void) | null = null;
  vi.spyOn(api, "onRunOutput").mockImplementation(async (h) => {
    emitOut = h;
    return () => {};
  });
  vi.spyOn(api, "onRunStatus").mockImplementation(async (h) => {
    emitStat = h;
    return () => {};
  });

  // 1. Start runId=3, finish it, switch workspace (runStatus returns runId=null), verify stale runId=3 logs are still ignored
  vi.mocked(api.startRun).mockResolvedValueOnce({
    running: true,
    runId: 3,
    pid: 303,
    caseName: "first",
    startedAt: 10,
    exitCode: null,
  });
  render(<App />);
  await screen.findByText("工作区已就绪");
  fireEvent.click(screen.getByRole("button", { name: "运行算例" }));
  await screen.findByText("first 已启动");
  await act(async () => {
    emitStat?.({ running: false, runId: 3, pid: 303, caseName: "first", startedAt: 10, exitCode: 0 });
  });

  const nextWs = { ...environment, workspace: "E:/workspace-second" };
  vi.spyOn(api, "chooseWorkspace").mockResolvedValueOnce(nextWs);
  vi.mocked(api.workspaceStatus).mockResolvedValueOnce(nextWs);
  vi.mocked(api.runStatus).mockResolvedValueOnce(idle);
  fireEvent.click(screen.getByRole("button", { name: "workspace-first" }));
  await screen.findByText("工作区已就绪");

  await act(async () => {
    emitOut?.({ runId: 3, stream: "stdout", line: "STALE_WORKSPACE_LINE", timestamp: 11 });
    emitStat?.({ running: true, runId: 3, pid: 303, caseName: "first", startedAt: 10, exitCode: null });
  });
  expect(screen.queryByText("STALE_WORKSPACE_LINE")).toBeNull();
  expect(screen.getByText("READY")).toBeInTheDocument();

  // 2. Fast-exit race: onRunStatus(running:false) arrives while startRun is in-flight; later resolution must NOT revert to running:true
  const pendingStart = deferred<import("./types").RunSnapshot>();
  vi.mocked(api.startRun).mockImplementationOnce(() => pendingStart.promise);
  fireEvent.click(screen.getByRole("button", { name: "启动" }));
  await waitFor(() => expect(api.startRun).toHaveBeenCalledTimes(2));
  await act(async () => {
    emitStat?.({ running: false, runId: 4, pid: 404, caseName: "first", startedAt: 12, exitCode: 0 });
  });
  await act(async () => {
    pendingStart.resolve({ running: true, runId: 4, pid: 404, caseName: "first", startedAt: 12, exitCode: null });
  });
  expect(screen.getByText("计算完成，退出码 0")).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "启动" })).toBeEnabled();

  // 3. Failed startRun restores activeRunIdRef so previous run events still aren't misfiltered and next run works cleanly
  vi.mocked(api.startRun).mockRejectedValueOnce(new Error("spawn failed"));
  fireEvent.click(screen.getByRole("button", { name: "启动" }));
  await waitFor(() => expect(screen.getByText(/spawn failed/)).toBeInTheDocument());
});
