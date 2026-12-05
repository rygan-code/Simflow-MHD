import { CheckCircle2, Play, Save } from "lucide-react";
import type { CommandResult } from "../types";

interface CaseToolbarProps {
  name: string;
  dirty: boolean;
  busy: boolean;
  running: boolean;
  validation: CommandResult | null;
  onSave: () => void;
  onValidate: () => void;
  onRun: () => void;
}

export function CaseToolbar(props: CaseToolbarProps) {
  return (
    <div className="case-toolbar">
      <div className="case-title">
        <span>ACTIVE CASE</span>
        <strong>{props.name || "未选择"}</strong>
        {props.dirty && <small>未保存</small>}
      </div>
      <div className="validation-state" aria-live="polite">
        {props.validation && (
          <span className={props.validation.ok ? "valid" : "invalid"}>
            <CheckCircle2 size={15} />
            {props.validation.ok ? "配置有效" : "配置无效"}
          </span>
        )}
      </div>
      <div className="toolbar-actions">
        <button disabled={!props.dirty || props.busy} onClick={props.onSave} type="button">
          <Save size={16} />保存
        </button>
        <button disabled={props.busy} onClick={props.onValidate} type="button">
          <CheckCircle2 size={16} />校验
        </button>
        <button className="primary" disabled={props.busy || props.running} onClick={props.onRun} type="button">
          <Play size={16} fill="currentColor" />运行算例
        </button>
      </div>
    </div>
  );
}
