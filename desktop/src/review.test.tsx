import { cleanup, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import App from "./App";
import { CaseEditor } from "./components/CaseEditor";
import * as api from "./lib/workbenchApi";

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

it("preserves an existing case when New Case reuses its name", async () => {
  const original = await api.readCase("unstructured_smoke");
  const user = userEvent.setup();
  render(<App />);
  await screen.findAllByText("unstructured_smoke");
  await user.click(screen.getByTitle("新建算例"));
  await user.clear(screen.getByLabelText("算例名称"));
  await user.type(screen.getByLabelText("算例名称"), "unstructured_smoke");
  await user.click(screen.getByRole("button", { name: "创建" }));
  expect(screen.getByRole("dialog")).toBeInTheDocument();
  expect(await api.readCase("unstructured_smoke")).toEqual(original);
});

it.each([false, true])("keeps unsaved text after failed navigation (invalid=%s)", async (invalid) => {
  const user = userEvent.setup();
  render(<App />);
  await screen.findAllByText("unstructured_smoke");
  await user.click(screen.getByRole("button", { name: /TOML/ }));
  const source = screen.getByLabelText("TOML 源码");
  const edited = invalid ? "[invalid" : 'name = "retained_edit"';
  await user.clear(source);
  await user.type(source, edited.replaceAll("[", "[["));
  vi.spyOn(api, "saveCase").mockRejectedValue(new Error("disk full"));
  await user.click(screen.getByRole("button", { name: /unstructured_sod/ }));
  expect(source).toHaveValue(edited);
  expect(screen.getByRole("button", { name: /unstructured_smoke/ })).toHaveClass("active");
});

it("shows the backend defaults for omitted positivity settings", () => {
  render(
    <CaseEditor
      bundle={{ files: { "case.toml": "", "hydro.toml": "" } }}
      document={{}}
      activeSourceFile="case.toml"
      fileErrors={{}}
      sourceError={null}
      section="numerics"
      onSectionChange={vi.fn()}
      onActiveSourceFileChange={vi.fn()}
      onFileEdits={vi.fn()}
      onFileSourceChange={vi.fn()}
    />,
  );
  expect(screen.queryByLabelText("正值策略")).not.toBeInTheDocument();
  expect(screen.getByLabelText("密度下限")).toHaveValue(0);
  expect(screen.getByLabelText("压力下限")).toHaveValue(0);
});
