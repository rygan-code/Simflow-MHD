import { FileCode2, Plus, Search } from "lucide-react";
import { useMemo, useState } from "react";
import type { CaseFile } from "../types";

interface CaseRailProps {
  cases: CaseFile[];
  selected: string | null;
  onSelect: (file: CaseFile) => void;
  onCreate: () => void;
}

export function CaseRail({ cases, selected, onSelect, onCreate }: CaseRailProps) {
  const [query, setQuery] = useState("");
  const filtered = useMemo(
    () => cases.filter((item) => item.name.toLowerCase().includes(query.toLowerCase())),
    [cases, query],
  );

  return (
    <aside className="case-rail">
      <div className="rail-heading">
        <div>
          <span>CASE LIBRARY</span>
          <strong>{cases.length} 个算例</strong>
        </div>
        <button className="icon-button" onClick={onCreate} title="新建算例" type="button">
          <Plus size={18} />
        </button>
      </div>
      <label className="search-box">
        <Search size={15} />
        <input
          aria-label="搜索算例"
          onChange={(event) => setQuery(event.target.value)}
          placeholder="筛选算例"
          value={query}
        />
      </label>
      <div className="case-list">
        {filtered.map((caseFile) => (
          <button
            className={selected === caseFile.fileName ? "case-item active" : "case-item"}
            key={caseFile.fileName}
            onClick={() => onSelect(caseFile)}
            type="button"
          >
            <FileCode2 size={17} />
            <span>
              <strong>{caseFile.name}</strong>
              <small>{formatModified(caseFile.modified)}</small>
            </span>
          </button>
        ))}
        {filtered.length === 0 && <div className="empty-rail">没有匹配的算例</div>}
      </div>
    </aside>
  );
}

function formatModified(seconds: number): string {
  return new Intl.DateTimeFormat("zh-CN", {
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  }).format(seconds * 1000);
}
