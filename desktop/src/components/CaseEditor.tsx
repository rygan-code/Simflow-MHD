import { Activity, Box, Braces, Gauge, Layers, Magnet, SlidersHorizontal } from "lucide-react";
import type { CaseSection } from "../types";
import { ModuleTreePanel } from "./ModuleTreePanel";
import { DiagnosticsSection } from "./caseEditor/DiagnosticsSection";
import { MeshSection } from "./caseEditor/MeshSection";
import { NumericsSection } from "./caseEditor/NumericsSection";
import { PhysicsSection } from "./caseEditor/PhysicsSection";
import { SetupSection } from "./caseEditor/SetupSection";
import type { CaseEditorProps } from "./caseEditor/shared";
import { SourceSection } from "./caseEditor/SourceSection";

export type { CaseEditorProps } from "./caseEditor/shared";

const sections: Array<[CaseSection, typeof Box, string]> = [
  ["setup", SlidersHorizontal, "基本"],
  ["modules", Layers, "模块"],
  ["diagnostics", Activity, "诊断"],
  ["mesh", Box, "网格"],
  ["physics", Magnet, "物理"],
  ["numerics", Gauge, "数值"],
  ["source", Braces, "TOML"],
];

export function CaseEditor(props: CaseEditorProps) {
  const { document, section, onSectionChange } = props;
  if (!document) return <div className="editor-empty">选择或新建一个算例</div>;
  return (
    <fieldset
      className="case-editor"
      disabled={props.disabled}
      style={{ border: 0, margin: 0, padding: 0, minWidth: 0 }}
    >
      <nav className="section-tabs" aria-label="算例配置分区">
        {sections.map(([value, Icon, label]) => (
          <button
            className={section === value ? "active" : ""}
            key={value}
            disabled={!!props.sourceError && value !== "source"}
            onClick={() => onSectionChange(value)}
            type="button"
          >
            <Icon size={15} />
            {label}
          </button>
        ))}
      </nav>
      <div className="editor-scroll">{renderSection(props)}</div>
    </fieldset>
  );
}

function renderSection(props: CaseEditorProps) {
  if (props.sourceError) return <SourceSection {...props} />;
  switch (props.section) {
    case "setup":
      return <SetupSection {...props} />;
    case "modules":
      return (
        <ModuleTreePanel
          workspace={props.workspace}
          bundle={props.bundle}
          document={props.document!}
          onFileEdits={props.onFileEdits}
          onNotice={props.onNotice}
        />
      );
    case "diagnostics":
      return <DiagnosticsSection {...props} />;
    case "mesh":
      return <MeshSection {...props} />;
    case "physics":
      return <PhysicsSection {...props} />;
    case "numerics":
      return <NumericsSection {...props} />;
    case "source":
      return <SourceSection {...props} />;
  }
}
