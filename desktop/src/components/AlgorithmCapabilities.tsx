import { useEffect, useState } from "react";
import * as api from "../lib/workbenchApi";

export function AlgorithmCapabilities({ workspace }: { workspace: string }) {
  const [revision, setRevision] = useState(0);
  const [loading, setLoading] = useState(true);
  const [report, setReport] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let active = true;
    setLoading(true);
    setReport(null);
    setError(null);
    void api.algorithmCapabilities().then((result) => {
      if (!result.ok) throw new Error(result.stderr || "工作区能力查询失败");
      if (active) setReport(result.stdout);
    }).catch((cause: unknown) => {
      if (active) setError(String(cause));
    }).finally(() => {
      if (active) setLoading(false);
    });
    return () => { active = false; };
  }, [workspace, revision]);
  return <section className="algorithm-capabilities" aria-label="算法能力范围">
    <div className="capability-heading">
      <div><h2>算法组合与验证范围</h2><p>读取当前工作区的同源报告；具名实例资格不自动适用于当前算例。</p></div>
      <button type="button" disabled={loading} onClick={() => setRevision((value) => value + 1)}>刷新能力</button>
    </div>
    {loading && <p role="status">正在读取工作区能力</p>}
    {error && <p role="alert">{error}</p>}
    {report && <pre aria-label="同源能力报告">{report}</pre>}
  </section>;
}
