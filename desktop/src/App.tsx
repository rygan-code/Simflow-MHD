import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AppStatus } from "./components/AppStatus";
import { AlgorithmCapabilities } from "./components/AlgorithmCapabilities";
import { CaseEditor } from "./components/CaseEditor";
import { CaseRail } from "./components/CaseRail";
import { CaseToolbar } from "./components/CaseToolbar";
import { HeaderBar } from "./components/HeaderBar";
import { NewCaseDialog } from "./components/NewCaseDialog";
import { ResultsBrowser } from "./components/ResultsBrowser";
import {
  appendProgressPoint,
  applyBundleEdits,
  CASE_MASTER_FILE,
  createCaseBundleTemplate,
  getActiveBundleFiles,
  mergeBundleForView,
  normalizeCaseName,
  parseCaseBundle,
  parseProgressLine,
} from "./lib/caseConfig";
import * as api from "./lib/workbenchApi";
import type {
  CaseBundle,
  CaseFile,
  CaseSection,
  CommandResult,
  EnvironmentStatus,
  FileFieldEdit,
  ProgressPoint,
  ResultFile,
  RunOutputEvent,
  RunSnapshot,
  WorkspaceView,
} from "./types";

const idleRun: RunSnapshot = { running: false, stopping: false, pid: null, caseName: null, startedAt: null, exitCode: null };
type StatusKind = "idle" | "busy" | "success" | "error";
const RunConsole = lazy(() =>
  import("./components/RunConsole").then((module) => ({ default: module.RunConsole })),
);

export default function App() {
  const [view, setView] = useState<WorkspaceView>("case");
  const [section, setSection] = useState<CaseSection>("setup");
  const [environment, setEnvironment] = useState<EnvironmentStatus | null>(null);
  const [cases, setCases] = useState<CaseFile[]>([]);
  const [selected, setSelected] = useState<CaseFile | null>(null);
  const [bundle, setBundle] = useState<CaseBundle | null>(null);
  const [activeSourceFile, setActiveSourceFile] = useState<string>(CASE_MASTER_FILE);
  const [dirty, setDirty] = useState(false);
  const [validation, setValidation] = useState<CommandResult | null>(null);
  const [results, setResults] = useState<ResultFile[]>([]);
  const [run, setRun] = useState<RunSnapshot>(idleRun);
  const [logs, setLogs] = useState<RunOutputEvent[]>([]);
  const [progress, setProgress] = useState<ProgressPoint[]>([]);
  const [mpiRanks, setMpiRanks] = useState(1);
  const [juliaThreads, setJuliaThreads] = useState(1);
  const [busy, setBusy] = useState(false);
  const operationActive = useRef(false);
  const editorLocked = useRef(false);
  const bundleRef = useRef<CaseBundle | null>(null);
  const revision = useRef(0);
  const workspaceEpoch = useRef(0);
  const resultRequest = useRef(0);
  const activeRunIdRef = useRef<number | null>(null);
  const minRunIdRef = useRef<number>(0);
  const lastFinishedRunIdRef = useRef<number | null>(null);
  const logsRef = useRef<RunOutputEvent[]>(logs);
  logsRef.current = logs;
  const progressRef = useRef<ProgressPoint[]>(progress);
  progressRef.current = progress;
  const [transitioning, setTransitioning] = useState(false);
  const [newDialog, setNewDialog] = useState(false);
  const [status, setStatus] = useState<{ message: string; kind: StatusKind }>({
    message: "正在连接工作区",
    kind: "busy",
  });

  const parsedBundle = useMemo(() => (bundle ? parseCaseBundle(bundle) : null), [bundle]);
  const allFileErrors = useMemo(() => parsedBundle?.errors ?? {}, [parsedBundle]);
  const activeBundleFiles = useMemo(
    () => (bundle && parsedBundle ? getActiveBundleFiles(bundle, parsedBundle.docs) : new Set<string>()),
    [bundle, parsedBundle],
  );
  const activeFileErrors = useMemo(() => {
    if (allFileErrors[CASE_MASTER_FILE]) {
      return { [CASE_MASTER_FILE]: allFileErrors[CASE_MASTER_FILE] };
    }
    const active: Record<string, string> = {};
    for (const [name, err] of Object.entries(allFileErrors)) {
      if (activeBundleFiles.has(name)) {
        active[name] = err;
      }
    }
    return active;
  }, [activeBundleFiles, allFileErrors]);
  const document = useMemo(
    () => (parsedBundle ? mergeBundleForView(parsedBundle.docs) : null),
    [parsedBundle],
  );
  const sourceError = useMemo(() => {
    const entries = Object.entries(activeFileErrors);
    if (entries.length === 0) return null;
    if (activeFileErrors[activeSourceFile]) {
      return `${activeSourceFile}: ${activeFileErrors[activeSourceFile]}`;
    }
    return `${entries[0][0]}: ${entries[0][1]}`;
  }, [activeFileErrors, activeSourceFile]);

  const lockEditor = useCallback(() => {
    editorLocked.current = true;
    setTransitioning(true);
  }, []);

  const withOperation = useCallback(async <Result,>(operation: () => Promise<Result>) => {
    if (operationActive.current) return null;
    operationActive.current = true;
    setBusy(true);
    try {
      return await operation();
    } catch (error) {
      setStatus({ message: String(error), kind: "error" });
      return null;
    } finally {
      operationActive.current = false;
      editorLocked.current = false;
      setBusy(false);
      setTransitioning(false);
    }
  }, []);

  const loadCase = useCallback(async (caseFile: CaseFile, epoch = workspaceEpoch.current): Promise<string | null> => {
    const nextBundle = await api.readCase(caseFile.fileName);
    if (epoch !== workspaceEpoch.current) return null;
    const parsed = parseCaseBundle(nextBundle);
    const activeFiles = getActiveBundleFiles(nextBundle, parsed.docs);
    let firstActiveErrorFile: string | null = null;
    if (parsed.errors[CASE_MASTER_FILE]) {
      firstActiveErrorFile = CASE_MASTER_FILE;
    } else {
      for (const name of Object.keys(parsed.errors)) {
        if (activeFiles.has(name)) {
          firstActiveErrorFile = name;
          break;
        }
      }
    }
    revision.current += 1;
    bundleRef.current = nextBundle;
    setSelected(caseFile);
    setBundle(nextBundle);
    setActiveSourceFile(firstActiveErrorFile ?? CASE_MASTER_FILE);
    if (firstActiveErrorFile) {
      setSection("source");
    }
    setDirty(false);
    setValidation(null);
    return firstActiveErrorFile ? `${firstActiveErrorFile}: ${parsed.errors[firstActiveErrorFile]}` : null;
  }, []);

  const refreshResults = useCallback(async () => {
    const request = ++resultRequest.current;
    const epoch = workspaceEpoch.current;
    try {
      const files = await api.listResults(selected?.fileName);
      if (epoch === workspaceEpoch.current && request === resultRequest.current) setResults(files);
    } catch (error) {
      if (epoch === workspaceEpoch.current && request === resultRequest.current) {
        setStatus({ message: String(error), kind: "error" });
      }
    }
  }, [selected?.fileName, environment?.workspace]);

  const refreshResultsRef = useRef(refreshResults);
  refreshResultsRef.current = refreshResults;

  useEffect(() => {
    void refreshResults();
  }, [refreshResults]);

  const runInitialize = useCallback(async () => {
    const epoch = ++workspaceEpoch.current;
    resultRequest.current += 1;
    revision.current += 1;
    bundleRef.current = null;
    setSelected(null);
    setBundle(null);
    setActiveSourceFile(CASE_MASTER_FILE);
    setDirty(false);
    setValidation(null);
    setCases([]);
    setResults([]);
    try {
      const [nextEnvironment, nextCases, nextRun, nextResults] = await Promise.all([
        api.workspaceStatus(), api.listCases(), api.runStatus(), api.listResults(),
      ]);
      if (epoch !== workspaceEpoch.current) return;
      const floorRunId =
        nextRun.runId ??
        (activeRunIdRef.current !== null ? activeRunIdRef.current + 1 : 0);
      minRunIdRef.current = Math.max(minRunIdRef.current, floorRunId);
      activeRunIdRef.current = nextRun.runId ?? null;
      if (!nextRun.running) {
        setLogs([]);
        setProgress([]);
      }
      setEnvironment(nextEnvironment);
      setCases(nextCases);
      setRun(nextRun);
      setResults(nextResults);
      let loadError: string | null = null;
      if (nextCases[0]) loadError = await loadCase(nextCases[0], epoch);
      if (epoch !== workspaceEpoch.current) return;
      if (loadError) {
        setStatus({ message: `存在 TOML 语法错误，请在 TOML 标签中修复（${loadError}）`, kind: "error" });
      } else {
        setStatus({ message: "工作区已就绪", kind: "success" });
      }
    } catch (error) {
      if (epoch === workspaceEpoch.current) setStatus({ message: String(error), kind: "error" });
    }
  }, [loadCase]);

  useEffect(() => {
    void withOperation(runInitialize);
  }, [runInitialize, withOperation]);

  useRunSubscriptions(
    setLogs,
    setProgress,
    setRun,
    setStatus,
    refreshResultsRef,
    activeRunIdRef,
    minRunIdRef,
    lastFinishedRunIdRef,
  );

  const saveCurrent = useCallback(async () => {
    if (!selected || !bundle) return null;
    if (sourceError) {
      setStatus({ message: `保存失败：存在 TOML 语法错误（${sourceError}）`, kind: "error" });
      return null;
    }
    const version = revision.current;
    setStatus({ message: "正在保存算例", kind: "busy" });
    try {
      const saved = await api.saveCase(selected.fileName, bundle);
      if (version !== revision.current) {
        setStatus({ message: "当前编辑尚未保存", kind: "idle" });
        return null;
      }
      setDirty(false);
      setCases((previous) =>
        previous.map((item) => (item.fileName === saved.fileName ? saved : item)),
      );
      setStatus({ message: `${saved.fileName} 已保存`, kind: "success" });
      void refreshResultsRef.current();
      return saved;
    } catch (error) {
      setStatus({ message: String(error), kind: "error" });
      return null;
    }
  }, [bundle, selected, sourceError]);

  const save = useCallback(() => withOperation(saveCurrent), [saveCurrent, withOperation]);

  const validateCurrent = useCallback(async () => {
    if (!selected || !bundle) return null;
    if (sourceError) {
      setStatus({ message: `校验失败：存在 TOML 语法错误（${sourceError}）`, kind: "error" });
      return null;
    }
    const version = revision.current;
    setStatus({ message: "Julia 正在校验配置", kind: "busy" });
    try {
      const result = await api.validateCase(bundle);
      if (version !== revision.current) {
        setStatus({ message: "配置已更改，校验结果已过期", kind: "idle" });
        return null;
      }
      setValidation(result);
      setStatus({
        message: result.ok ? "Julia 配置校验通过" : firstErrorLine(result),
        kind: result.ok ? "success" : "error",
      });
      return result;
    } catch (error) {
      setStatus({ message: String(error), kind: "error" });
      return null;
    }
  }, [bundle, selected, sourceError]);

  const validate = useCallback(() => withOperation(validateCurrent), [validateCurrent, withOperation]);

  const start = useCallback(() => withOperation(async () => {
    if (!selected || !bundle || run.running) return;
    if (sourceError) {
      setStatus({ message: `无法启动：存在 TOML 语法错误（${sourceError}）`, kind: "error" });
      return;
    }
    const saved = dirty ? await saveCurrent() : selected;
    if (!saved) return;
    const valid = await validateCurrent();
    if (!valid?.ok) return;
    lockEditor();
    const prevMin = minRunIdRef.current;
    const prevActive = activeRunIdRef.current;
    const prevLastFinished = lastFinishedRunIdRef.current;
    const prevLogs = logsRef.current;
    const prevProgress = progressRef.current;
    const nextMin = Math.max(prevMin, (prevActive ?? 0) + 1);
    minRunIdRef.current = nextMin;
    activeRunIdRef.current = null;
    lastFinishedRunIdRef.current = null;
    try {
      setLogs([]);
      setProgress([]);
      const snapshot = await api.startRun(saved.fileName, mpiRanks, juliaThreads);
      if (snapshot.runId != null) {
        activeRunIdRef.current = snapshot.runId;
        minRunIdRef.current = Math.max(minRunIdRef.current, snapshot.runId);
      }
      const alreadyFinished =
        snapshot.runId != null && lastFinishedRunIdRef.current === snapshot.runId;
      if (!alreadyFinished) {
        setRun((current) =>
          snapshot.runId != null && current.runId === snapshot.runId && !current.running
            ? current
            : snapshot,
        );
        setStatus({ message: `${saved.name} 已启动`, kind: "success" });
      }
      setView("run");
    } catch (error) {
      minRunIdRef.current = prevMin;
      activeRunIdRef.current = prevActive;
      lastFinishedRunIdRef.current = prevLastFinished;
      setLogs(prevLogs);
      setProgress(prevProgress);
      setStatus({ message: String(error), kind: "error" });
    }
  }), [bundle, dirty, juliaThreads, lockEditor, mpiRanks, run.running, saveCurrent, selected, sourceError, validateCurrent, withOperation]);

  const stop = useCallback(async () => {
    const targetRunId = activeRunIdRef.current;
    setRun((prev) => (prev.running && prev.runId === targetRunId ? { ...prev, stopping: true } : prev));
    try {
      const snapshot = await api.stopRun();
      const alreadyFinished =
        targetRunId !== null && lastFinishedRunIdRef.current === targetRunId;
      if (activeRunIdRef.current === targetRunId && !alreadyFinished) {
        setRun(snapshot);
        setStatus({ message: "已发送停止请求", kind: "success" });
      }
    } catch (error) {
      const stillTargetAndUnfinished = () =>
        activeRunIdRef.current === targetRunId &&
        !(targetRunId !== null && lastFinishedRunIdRef.current === targetRunId);
      if (stillTargetAndUnfinished()) {
        setRun((prev) => (prev.running && prev.runId === targetRunId ? { ...prev, stopping: false } : prev));
        try {
          const current = await api.runStatus();
          if (stillTargetAndUnfinished()) {
            setRun(current);
          }
        } catch {
          // keep fallback state when status reconciliation fails
        }
        if (stillTargetAndUnfinished()) {
          setStatus({ message: String(error), kind: "error" });
        }
      }
    }
  }, []);

  const chooseWorkspace = useCallback(() => withOperation(async () => {
    if (dirty && !(await saveCurrent())) return;
    lockEditor();
    try {
      const next = await api.chooseWorkspace();
      if (!next) return;
      setEnvironment(next);
      await runInitialize();
    } catch (error) {
      setStatus({ message: String(error), kind: "error" });
    }
  }), [dirty, lockEditor, runInitialize, saveCurrent, withOperation]);

  const selectCase = useCallback((caseFile: CaseFile) => withOperation(async () => {
    if (dirty && !(await saveCurrent())) return;
    lockEditor();
    try {
      const loadError = await loadCase(caseFile);
      if (loadError) {
        setStatus({ message: `存在 TOML 语法错误，请在 TOML 标签中修复（${loadError}）`, kind: "error" });
      }
    } catch (error) {
      setStatus({ message: String(error), kind: "error" });
    }
  }), [dirty, loadCase, lockEditor, saveCurrent, withOperation]);

  const createCase = useCallback((name: string) => withOperation(async () => {
    if (dirty && !(await saveCurrent())) return;
    const epoch = workspaceEpoch.current;
    lockEditor();
    try {
      const fileName = normalizeCaseName(name);
      const created = await api.createCase(fileName, createCaseBundleTemplate(fileName));
      if (epoch !== workspaceEpoch.current) return;
      const nextCases = await api.listCases();
      if (epoch !== workspaceEpoch.current) return;
      setCases(nextCases);
      setNewDialog(false);
      await loadCase(created, epoch);
      if (epoch !== workspaceEpoch.current) return;
      setStatus({ message: `${created.fileName} 已创建`, kind: "success" });
    } catch (error) {
      if (epoch === workspaceEpoch.current) setStatus({ message: String(error), kind: "error" });
    }
  }), [dirty, loadCase, lockEditor, saveCurrent, withOperation]);

  const applyFileEdits = useCallback((edits: FileFieldEdit[]) => {
    const current = bundleRef.current;
    if (!current || sourceError || editorLocked.current) return;
    revision.current += 1;
    const next = applyBundleEdits(current, edits);
    bundleRef.current = next;
    setBundle(next);
    setDirty(true);
    setValidation(null);
    const parsed = parseCaseBundle(next);
    const activeFiles = getActiveBundleFiles(next, parsed.docs);
    let firstActiveErrorFile: string | null = null;
    if (parsed.errors[CASE_MASTER_FILE]) {
      firstActiveErrorFile = CASE_MASTER_FILE;
    } else {
      for (const name of Object.keys(parsed.errors)) {
        if (activeFiles.has(name)) {
          firstActiveErrorFile = name;
          break;
        }
      }
    }
    if (firstActiveErrorFile) {
      setActiveSourceFile(firstActiveErrorFile);
      setSection("source");
      setStatus({
        message: `存在 TOML 语法错误，请在 TOML 标签中修复（${firstActiveErrorFile}: ${parsed.errors[firstActiveErrorFile]}）`,
        kind: "error",
      });
    }
  }, [sourceError]);

  const updateFileSource = useCallback((fileName: string, nextSource: string) => {
    const current = bundleRef.current;
    if (!current || editorLocked.current) return;
    revision.current += 1;
    const next: CaseBundle = { files: { ...current.files, [fileName]: nextSource } };
    bundleRef.current = next;
    setBundle(next);
    setDirty(true);
    setValidation(null);
  }, []);

  const editorView = useMemo(() => (
    <>
      <CaseToolbar
        name={selected?.name ?? ""}
        dirty={dirty}
        busy={busy || !selected || !!sourceError}
        running={run.running}
        validation={validation}
        onSave={() => void save()}
        onValidate={() => void validate()}
        onRun={() => void start()}
      />
      <div className="case-workspace">
        <CaseEditor
          workspace={environment?.workspace ?? ""}
          disabled={transitioning}
          bundle={bundle}
          document={document}
          activeSourceFile={activeSourceFile}
          fileErrors={allFileErrors}
          sourceError={sourceError}
          section={section}
          onSectionChange={setSection}
          onActiveSourceFileChange={setActiveSourceFile}
          onFileEdits={applyFileEdits}
          onFileSourceChange={updateFileSource}
          onNotice={(message) => setStatus({ message, kind: "idle" })}
        />
        <Suspense fallback={<div className="panel-loading">正在加载监控组件</div>}>
          <RunConsole
            compact
            startDisabled={busy || !selected || !!sourceError}
            snapshot={run}
            logs={logs}
            progress={progress}
            mpiRanks={mpiRanks}
            juliaThreads={juliaThreads}
            onMpiRanksChange={setMpiRanks}
            onJuliaThreadsChange={setJuliaThreads}
            onStart={() => void start()}
            onStop={() => void stop()}
            onClear={() => setLogs([])}
          />
        </Suspense>
      </div>
    </>
  ), [
    activeSourceFile,
    allFileErrors,
    applyFileEdits,
    bundle,
    busy,
    dirty,
    document,
    environment?.workspace,
    juliaThreads,
    logs,
    mpiRanks,
    progress,
    run,
    save,
    section,
    selected,
    sourceError,
    start,
    stop,
    transitioning,
    updateFileSource,
    validate,
    validation,
  ]);

  return (
    <div className="app-shell">
      <HeaderBar
        environment={environment}
        view={view}
        running={run.running}
        onViewChange={setView}
        onChooseWorkspace={() => void chooseWorkspace()}
      />
      <div className="app-body">
        <CaseRail
          cases={cases}
          selected={selected?.fileName ?? null}
          onSelect={(file) => void selectCase(file)}
          onCreate={() => setNewDialog(true)}
        />
        <main className="main-workspace">
          {view === "case" && editorView}
          {view === "run" && (
            <Suspense fallback={<div className="panel-loading">正在加载监控组件</div>}>
              <RunConsole
                startDisabled={busy || !selected || !!sourceError}
                snapshot={run}
                logs={logs}
                progress={progress}
                mpiRanks={mpiRanks}
                juliaThreads={juliaThreads}
                onMpiRanksChange={setMpiRanks}
                onJuliaThreadsChange={setJuliaThreads}
                onStart={() => void start()}
                onStop={() => void stop()}
                onClear={() => setLogs([])}
              />
            </Suspense>
          )}
          {view === "results" && (
            <ResultsBrowser
              results={results}
              onRefresh={() => void refreshResults()}
              onOpen={(file, app) => {
                void api
                  .openResult(file.relativePath, app)
                  .catch((error: unknown) => setStatus({ message: String(error), kind: "error" }));
              }}
            />
          )}
          {view === "capabilities" && (
            <AlgorithmCapabilities
              key={environment?.workspace ?? ""}
              workspace={environment?.workspace ?? ""}
            />
          )}
        </main>
      </div>
      <AppStatus message={status.message} kind={status.kind} />
      <NewCaseDialog open={newDialog} onClose={() => setNewDialog(false)} onCreate={(name) => void createCase(name)} />
    </div>
  );
}

function useRunSubscriptions(
  setLogs: React.Dispatch<React.SetStateAction<RunOutputEvent[]>>,
  setProgress: React.Dispatch<React.SetStateAction<ProgressPoint[]>>,
  setRun: React.Dispatch<React.SetStateAction<RunSnapshot>>,
  setStatus: React.Dispatch<React.SetStateAction<{ message: string; kind: StatusKind }>>,
  refreshResultsRef: React.MutableRefObject<() => Promise<void>>,
  activeRunIdRef: React.MutableRefObject<number | null>,
  minRunIdRef: React.MutableRefObject<number>,
  lastFinishedRunIdRef: React.MutableRefObject<number | null>,
) {
  useEffect(() => {
    const cleanups: Array<() => void> = [];
    let disposed = false;
    const retainCleanup = (cleanup: () => void) => {
      if (disposed) cleanup();
      else cleanups.push(cleanup);
    };
    void api
      .onRunOutput((entry) => {
        if (entry.runId !== undefined) {
          if (
            entry.runId < minRunIdRef.current ||
            (activeRunIdRef.current !== null && entry.runId < activeRunIdRef.current)
          ) {
            return;
          }
          activeRunIdRef.current = entry.runId;
        }
        setLogs((current) => [...current.slice(-1499), entry]);
        const point = parseProgressLine(entry.line);
        if (point) setProgress((current) => appendProgressPoint(current, point));
      })
      .then(retainCleanup)
      .catch((error: unknown) => {
        if (!disposed) setStatus({ message: String(error), kind: "error" });
      });
    void api
      .onRunStatus((snapshot) => {
        if (snapshot.runId != null) {
          if (
            snapshot.runId < minRunIdRef.current ||
            (activeRunIdRef.current !== null && snapshot.runId < activeRunIdRef.current)
          ) {
            return;
          }
          if (snapshot.running && lastFinishedRunIdRef.current === snapshot.runId) {
            return;
          }
          activeRunIdRef.current = snapshot.runId;
          if (snapshot.running) {
            minRunIdRef.current = Math.max(minRunIdRef.current, snapshot.runId);
          } else {
            lastFinishedRunIdRef.current = snapshot.runId;
          }
        }
        setRun(snapshot);
        if (!snapshot.running) {
          setStatus(runCompletionStatus(snapshot));
          void refreshResultsRef.current();
        }
      })
      .then(retainCleanup)
      .catch((error: unknown) => {
        if (!disposed) setStatus({ message: String(error), kind: "error" });
      });
    return () => {
      disposed = true;
      cleanups.forEach((cleanup) => cleanup());
    };
  }, [activeRunIdRef, lastFinishedRunIdRef, minRunIdRef, refreshResultsRef, setLogs, setProgress, setRun, setStatus]);
}

function runCompletionStatus(snapshot: RunSnapshot): { message: string; kind: StatusKind } {
  if (snapshot.exitCode === 0) return { message: "计算完成，退出码 0", kind: "success" };
  if (snapshot.exitCode == null || snapshot.exitCode === -1) {
    return { message: "计算已停止", kind: "success" };
  }
  return { message: `计算异常结束，退出码 ${snapshot.exitCode}`, kind: "error" };
}

function firstErrorLine(result: CommandResult): string {
  const line = `${result.stderr}\n${result.stdout}`.split("\n").find((item) => item.trim());
  return line?.trim() ?? "配置校验失败";
}
