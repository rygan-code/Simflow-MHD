import { CASE_MASTER_FILE, MODULE_ORDER, orderedBundleFiles } from "../../lib/caseConfig";
import { type CaseEditorProps, getActiveModuleList } from "./shared";

export function SourceSection({
  bundle,
  document,
  activeSourceFile,
  fileErrors,
  sourceError,
  onActiveSourceFileChange,
  onFileSourceChange,
}: CaseEditorProps) {
  const files = bundle?.files ?? { [CASE_MASTER_FILE]: "" };
  const tabs = orderedBundleFiles(files);
  const currentFile = tabs.includes(activeSourceFile) ? activeSourceFile : (tabs[0] ?? CASE_MASTER_FILE);
  const { list: activeModules } = document ? getActiveModuleList(bundle, document) : { list: [] as string[] };
  const activeSet = new Set(activeModules);

  const currentModId = currentFile.replace(/\.toml$/, "");
  const currentParked =
    currentFile !== CASE_MASTER_FILE &&
    MODULE_ORDER.includes(currentModId) &&
    !activeSet.has(currentModId);
  const currentError = fileErrors[currentFile];
  const statusInvalid = Boolean(currentError || (!currentParked && sourceError));
  const statusMessage = currentParked
    ? currentError
      ? `${currentFile}（已停用/只读，保存与校验时忽略）: ${currentError}`
      : `${currentFile} 语法有效（已停用/只读：Julia 忽略且保存时保持磁盘原样）`
    : (currentError ?? sourceError ?? `${currentFile} 语法有效`);

  return (
    <div className="source-editor">
      <div className="source-file-tabs" role="tablist" aria-label="算例目录 TOML 文件">
        {tabs.map((fileName) => {
          const modId = fileName.replace(/\.toml$/, "");
          const parked = fileName !== CASE_MASTER_FILE && MODULE_ORDER.includes(modId) && !activeSet.has(modId);
          const hasError = !!fileErrors[fileName];
          const classes = [
            "source-file-tab",
            currentFile === fileName ? "active" : "",
            parked ? "parked" : "",
            hasError ? "invalid" : "",
          ].filter(Boolean).join(" ");
          return (
            <button
              aria-selected={currentFile === fileName}
              className={classes}
              key={fileName}
              onClick={() => onActiveSourceFileChange(fileName)}
              role="tab"
              type="button"
            >
              <span>{fileName}</span>
              {parked && <span className="source-file-badge">未启用</span>}
              {hasError && <span className="source-file-badge">错误</span>}
            </button>
          );
        })}
      </div>
      <div className={statusInvalid ? "source-status invalid" : "source-status"}>
        {statusMessage}
      </div>
      <textarea
        aria-label="TOML 源码"
        onChange={(event) => onFileSourceChange(currentFile, event.target.value)}
        readOnly={currentParked}
        spellCheck={false}
        value={files[currentFile] ?? ""}
      />
    </div>
  );
}
