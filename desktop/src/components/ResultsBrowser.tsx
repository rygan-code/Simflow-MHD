import { Box, ExternalLink, FileArchive, FolderOpen, RefreshCw } from "lucide-react";
import { useMemo, useState } from "react";
import type { ResultFile } from "../types";

interface ResultsBrowserProps {
  results: ResultFile[];
  onRefresh: () => void;
  onOpen: (file: ResultFile, application: "reveal" | "paraview") => void;
}

export function ResultsBrowser({ results, onRefresh, onOpen }: ResultsBrowserProps) {
  const [filter, setFilter] = useState<"ALL" | "PLT" | "CHK" | "AVG">("ALL");
  const visible = useMemo(
    () => results.filter((file) => filter === "ALL" || file.kind === filter),
    [filter, results],
  );
  return (
    <section className="results-browser">
      <header className="results-toolbar">
        <div>
          <strong>计算结果</strong>
          <span>{visible.length} 个文件</span>
        </div>
        <div className="segmented-control">
          {(["ALL", "PLT", "CHK", "AVG"] as const).map((value) => (
            <button className={filter === value ? "active" : ""} key={value} onClick={() => setFilter(value)} type="button">{value}</button>
          ))}
        </div>
        <button className="icon-button" onClick={onRefresh} title="刷新结果" type="button"><RefreshCw size={17} /></button>
      </header>
      <div className="result-table" role="table">
        <div className="result-row header" role="row">
          <span>文件</span><span>类型</span><span>大小</span><span>修改时间</span><span>操作</span>
        </div>
        {visible.map((file) => (
          <div className="result-row" key={file.relativePath} role="row">
            <div className="result-name">
              {file.kind === "CHK" ? <FileArchive size={17} /> : <Box size={17} />}
              <span><strong>{file.name}</strong><small>{file.relativePath}</small></span>
            </div>
            <span className={`file-kind ${file.kind.toLowerCase()}`}>{file.kind}</span>
            <span>{formatBytes(file.size)}</span>
            <span>{formatDate(file.modified)}</span>
            <div className="result-actions">
              <button className="icon-button" onClick={() => onOpen(file, "reveal")} title="在文件夹中显示" type="button"><FolderOpen size={16} /></button>
              {isVisualizable(file) && <button className="icon-button" onClick={() => onOpen(file, "paraview")} title="使用 ParaView 打开" type="button"><ExternalLink size={16} /></button>}
            </div>
          </div>
        ))}
        {visible.length === 0 && <div className="results-empty">当前工作区没有匹配的结果文件</div>}
      </div>
    </section>
  );
}

function isVisualizable(file: ResultFile): boolean {
  return ["xdmf", "xmf", "vtu", "pvtu", "vtk", "vts", "vtm", "pvd"].includes(file.extension);
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 ** 2) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
}

function formatDate(seconds: number): string {
  return new Intl.DateTimeFormat("zh-CN", { month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit" }).format(seconds * 1000);
}
