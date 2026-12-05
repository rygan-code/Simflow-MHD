import { MODULE_ORDER } from "../../lib/caseConfig";
import * as api from "../../lib/workbenchApi";
import { CASE_MASTER_FILE, parseCaseSource, parseModulesFromCaseDoc } from "../../lib/caseConfig";
import type { CaseBundle, CaseDocument, CaseSection, FileFieldEdit } from "../../types";

export interface CaseEditorProps {
  workspace?: string;
  disabled?: boolean;
  bundle: CaseBundle | null;
  document: CaseDocument | null;
  activeSourceFile: string;
  fileErrors: Record<string, string>;
  sourceError: string | null;
  section: CaseSection;
  onSectionChange: (section: CaseSection) => void;
  onActiveSourceFileChange: (fileName: string) => void;
  onFileEdits: (edits: FileFieldEdit[]) => void;
  onFileSourceChange: (fileName: string, source: string) => void;
  onNotice?: (message: string) => void;
}

export function getActiveModuleList(bundle: CaseBundle | null, document: CaseDocument): {
  list: string[];
  explicit: boolean;
} {
  let masterDoc: Record<string, unknown> = document as Record<string, unknown>;
  const masterSource = bundle?.files[CASE_MASTER_FILE];
  if (masterSource !== undefined && masterSource.trim().length > 0) {
    try {
      masterDoc = parseCaseSource(masterSource) as Record<string, unknown>;
    } catch {
      masterDoc = document as Record<string, unknown>;
    }
  }
  const parsed = parseModulesFromCaseDoc(masterDoc);
  return {
    list: parsed.explicit ? (parsed.active ?? []) : api.inferCaseModules(document),
    explicit: parsed.explicit,
  };
}

export function orderModules(ids: Set<string>): string[] {
  const ordered = MODULE_ORDER.filter((id) => ids.has(id));
  return [...ordered];
}
