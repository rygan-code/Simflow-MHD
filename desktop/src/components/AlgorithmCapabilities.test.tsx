import { cleanup, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import * as api from "../lib/workbenchApi";
import { AlgorithmCapabilities } from "./AlgorithmCapabilities";

afterEach(() => { cleanup(); vi.restoreAllMocks(); });

it("displays the CLI report verbatim without inventing availability or defaults", async () => {
  const report = "# 同源报告\n具名实例仅有限验证\n未验证：GPU\n配置默认来自原解析器";
  vi.spyOn(api, "algorithmCapabilities").mockResolvedValue({ ok: true, stdout: report, stderr: "", exitCode: 0 });
  render(<AlgorithmCapabilities workspace="one" />);
  await waitFor(() => expect(screen.getByLabelText("同源能力报告").textContent).toBe(report));
});

it("shows a failed query instead of a stale or mock verified list", async () => {
  vi.spyOn(api, "algorithmCapabilities").mockResolvedValue({ ok: false, stdout: "partial", stderr: "missing catalog", exitCode: 1 });
  render(<AlgorithmCapabilities workspace="one" />);
  expect(await screen.findByRole("alert")).toHaveTextContent("missing catalog");
  expect(screen.queryByLabelText("同源能力报告")).not.toBeInTheDocument();
});

it("does not carry a late report across workspace changes", async () => {
  let finish: ((value: Awaited<ReturnType<typeof api.algorithmCapabilities>>) => void) | undefined;
  vi.spyOn(api, "algorithmCapabilities").mockImplementationOnce(() => new Promise((resolve) => { finish = resolve; }))
    .mockResolvedValueOnce({ ok: true, stdout: "workspace two", stderr: "", exitCode: 0 });
  const view = render(<AlgorithmCapabilities workspace="one" />);
  view.rerender(<AlgorithmCapabilities workspace="two" />);
  await screen.findByText("workspace two");
  finish?.({ ok: true, stdout: "old workspace", stderr: "", exitCode: 0 });
  await waitFor(() => expect(screen.getByLabelText("同源能力报告")).toHaveTextContent("workspace two"));
});

it("does not synthesize a browser preview qualification", async () => {
  await expect(api.algorithmCapabilities()).rejects.toThrow("浏览器预览未执行 Julia 能力查询");
});
