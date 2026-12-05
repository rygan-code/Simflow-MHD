import { Activity, Database, FolderOpen, Settings2 } from "lucide-react";
import type { EnvironmentStatus, WorkspaceView } from "../types";

interface HeaderBarProps {
  environment: EnvironmentStatus | null;
  view: WorkspaceView;
  running: boolean;
  onViewChange: (view: WorkspaceView) => void;
  onChooseWorkspace: () => void;
}

const views: Array<[WorkspaceView, typeof Settings2, string]> = [
  ["case", Settings2, "算例"],
  ["run", Activity, "运行"],
  ["results", Database, "结果"],
  ["capabilities", Database, "能力"],
];

export function HeaderBar({
  environment,
  view,
  running,
  onViewChange,
  onChooseWorkspace,
}: HeaderBarProps) {
  return (
    <header className="app-header">
      <div className="brand-block">
        <div className="brand-mark" aria-hidden="true">
          <span />
          <span />
          <span />
        </div>
        <div>
          <strong>Simflow Workbench</strong>
          <small>Structured + Unstructured</small>
        </div>
      </div>

      <nav className="view-switcher" aria-label="工作区">
        {views.map(([value, Icon, label]) => (
          <button
            className={view === value ? "active" : ""}
            key={value}
            onClick={() => onViewChange(value)}
            type="button"
          >
            <Icon size={16} />
            {label}
            {value === "run" && running && <span className="run-pulse" />}
          </button>
        ))}
      </nav>

      <div className="environment-strip">
        <div className="environment-item" title={environment?.julia ?? "Julia 未检测"}>
          <span className={environment?.julia ? "status-dot ok" : "status-dot"} />
          Julia
        </div>
        <div className="environment-item" title={environment?.cuda ?? "CUDA 未检测"}>
          <span className={environment?.cuda ? "status-dot gpu" : "status-dot"} />
          GPU
        </div>
        <button
          className="workspace-button"
          onClick={onChooseWorkspace}
          title={environment?.workspace ?? "选择工作区"}
          type="button"
        >
          <FolderOpen size={16} />
          <span>{shortWorkspace(environment?.workspace)}</span>
        </button>
      </div>
    </header>
  );
}

function shortWorkspace(path?: string): string {
  if (!path) return "选择工作区";
  const segments = path.replaceAll("\\", "/").split("/");
  return segments.at(-1) || path;
}
