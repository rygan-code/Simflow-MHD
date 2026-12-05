import { Eraser, Octagon, Play, TerminalSquare } from "lucide-react";
import { useEffect, useRef, useState, type ChangeEvent } from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { ProgressPoint, RunOutputEvent, RunSnapshot } from "../types";

interface RunConsoleProps {
  snapshot: RunSnapshot;
  logs: RunOutputEvent[];
  progress: ProgressPoint[];
  mpiRanks: number;
  juliaThreads: number;
  compact?: boolean;
  startDisabled?: boolean;
  onMpiRanksChange: (value: number) => void;
  onJuliaThreadsChange: (value: number) => void;
  onStart: () => void;
  onStop: () => void;
  onClear: () => void;
}

function BoundedIntInput({
  value,
  onCommit,
}: {
  value: number;
  onCommit: (next: number) => void;
}) {
  const [draft, setDraft] = useState(() => String(value));
  const focusedRef = useRef(false);
  const prevRef = useRef(value);

  useEffect(() => {
    const changed = prevRef.current !== value;
    prevRef.current = value;
    if (!focusedRef.current || (changed && Number(draft) !== value)) {
      setDraft(String(value));
    }
  }, [value, draft]);

  const handleChange = (event: ChangeEvent<HTMLInputElement>) => {
    const raw = event.target.value;
    setDraft(raw);
    const trimmed = raw.trim();
    if (trimmed === "") return;
    const parsed = Number(trimmed);
    if (!Number.isFinite(parsed)) return;
    const rounded = Math.round(parsed);
    if (rounded < 1 || rounded > 256) return;
    prevRef.current = rounded;
    onCommit(rounded);
  };

  const handleBlur = () => {
    focusedRef.current = false;
    const parsed = Number(draft.trim());
    if (!Number.isFinite(parsed) || parsed < 1) {
      setDraft(String(value));
      return;
    }
    const clamped = Math.min(256, Math.max(1, Math.round(parsed)));
    setDraft(String(clamped));
    if (clamped !== value) {
      prevRef.current = clamped;
      onCommit(clamped);
    }
  };

  return (
    <input
      max="256"
      min="1"
      onBlur={handleBlur}
      onChange={handleChange}
      onFocus={() => {
        focusedRef.current = true;
      }}
      step="1"
      type="number"
      value={draft}
    />
  );
}

export function RunConsole(props: RunConsoleProps) {
  const logEnd = useRef<HTMLDivElement>(null);
  useEffect(() => {
    logEnd.current?.scrollIntoView({ block: "end" });
  }, [props.logs]);
  const latest = props.progress.at(-1);
  const isStopping = Boolean(props.snapshot.running && props.snapshot.stopping);

  return (
    <section className={props.compact ? "run-console compact" : "run-console"}>
      <header className="panel-header">
        <div>
          <TerminalSquare size={17} />
          <span>
            <strong>求解监控</strong>
            <small>
              {props.snapshot.running
                ? props.snapshot.pid !== null
                  ? isStopping
                    ? `PID ${props.snapshot.pid} (STOPPING)`
                    : `PID ${props.snapshot.pid}`
                  : "STARTING..."
                : "IDLE"}
            </small>
          </span>
        </div>
        <span className={props.snapshot.running ? "run-state running" : "run-state"}>
          {isStopping ? "STOPPING" : props.snapshot.running ? "RUNNING" : "READY"}
        </span>
      </header>

      <div className="run-metrics">
        <Metric label="STEP" value={latest?.step ?? 0} />
        <Metric label="PHYSICAL TIME" value={formatNumber(latest?.time ?? 0)} />
        <Metric label="ΔT" value={latest?.dt == null ? "adaptive" : formatNumber(latest.dt)} />
      </div>

      {!props.compact && <ProgressChart progress={props.progress} />}

      <div className="run-controls">
        <label>
          <span>MPI ranks</span>
          <BoundedIntInput value={props.mpiRanks} onCommit={props.onMpiRanksChange} />
        </label>
        <label>
          <span>Julia threads</span>
          <BoundedIntInput value={props.juliaThreads} onCommit={props.onJuliaThreadsChange} />
        </label>
        {props.snapshot.running ? (
          <button className="danger" disabled={isStopping} onClick={props.onStop} type="button">
            <Octagon size={15} />
            {isStopping ? "停止中..." : "停止"}
          </button>
        ) : (
          <button className="primary" disabled={props.startDisabled} onClick={props.onStart} type="button"><Play size={15} fill="currentColor" />启动</button>
        )}
        <button className="icon-button" onClick={props.onClear} title="清空日志" type="button"><Eraser size={16} /></button>
      </div>

      <div className="log-window" role="log" aria-label="求解器日志">
        {props.logs.length === 0 && <div className="log-placeholder">等待求解器输出</div>}
        {props.logs.map((entry, index) => (
          <div className={entry.stream === "stderr" ? "log-line stderr" : "log-line"} key={`${entry.timestamp}-${index}`}>
            <time>{formatTime(entry.timestamp)}</time>
            <span>{entry.line}</span>
          </div>
        ))}
        <div ref={logEnd} />
      </div>
    </section>
  );
}

function Metric({ label, value }: { label: string; value: string | number }) {
  return <div><span>{label}</span><strong>{value}</strong></div>;
}

function ProgressChart({ progress }: { progress: ProgressPoint[] }) {
  return (
    <div className="progress-chart">
      <ResponsiveContainer height="100%" width="100%">
        <LineChart data={progress} margin={{ top: 8, right: 12, bottom: 2, left: -12 }}>
          <CartesianGrid stroke="#e1e6e8" strokeDasharray="3 3" vertical={false} />
          <XAxis dataKey="step" stroke="#718087" tick={{ fontSize: 11 }} />
          <YAxis dataKey="time" stroke="#718087" tick={{ fontSize: 11 }} />
          <Tooltip contentStyle={{ borderRadius: 6, borderColor: "#c9d2d5", fontSize: 12 }} />
          <Line dataKey="time" dot={false} isAnimationActive={false} stroke="#007f78" strokeWidth={2} type="monotone" />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

function formatNumber(value: number): string {
  if (value === 0) return "0";
  return value < 0.001 || value >= 1000 ? value.toExponential(3) : value.toPrecision(5);
}

function formatTime(seconds: number): string {
  return new Date(seconds * 1000).toLocaleTimeString("zh-CN", { hour12: false });
}
