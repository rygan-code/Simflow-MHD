import { CopyPlus, X } from "lucide-react";
import { useEffect, useState } from "react";
import { normalizeCaseName } from "../lib/caseConfig";

interface NewCaseDialogProps {
  open: boolean;
  onClose: () => void;
  onCreate: (name: string) => void;
}

export function NewCaseDialog({ open, onClose, onCreate }: NewCaseDialogProps) {
  const [name, setName] = useState("new_case");
  useEffect(() => {
    if (open) {
      setName("new_case");
    }
  }, [open]);
  if (!open) return null;
  const stem = normalizeCaseName(name);
  const valid =
    stem.length > 0 &&
    /^[A-Za-z0-9._-]+$/.test(name) &&
    !name.startsWith(".") &&
    !name.endsWith(".") &&
    !stem.endsWith(".") &&
    !name.includes("..");
  return (
    <div className="modal-backdrop" role="presentation">
      <div
        aria-labelledby="new-case-title"
        aria-modal="true"
        className="modal"
        onKeyDown={(event) => {
          if (event.key === "Escape") {
            event.preventDefault();
            onClose();
          } else if (event.key === "Enter" && valid) {
            event.preventDefault();
            onCreate(name);
          }
        }}
        role="dialog"
      >
        <header>
          <div><CopyPlus size={18} /><strong id="new-case-title">新建算例</strong></div>
          <button className="icon-button" onClick={onClose} title="关闭" type="button"><X size={18} /></button>
        </header>
        <label className="form-field">
          <span>算例名称</span>
          <input autoFocus onChange={(event) => setName(event.target.value)} value={name} />
        </label>
        <footer>
          <button onClick={onClose} type="button">取消</button>
          <button className="primary" disabled={!valid} onClick={() => onCreate(name)} type="button"><CopyPlus size={16} />创建</button>
        </footer>
      </div>
    </div>
  );
}
