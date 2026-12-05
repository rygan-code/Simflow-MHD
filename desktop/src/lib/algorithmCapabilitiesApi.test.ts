import { afterEach, expect, it, vi } from "vitest";
import { invoke } from "@tauri-apps/api/core";
import { algorithmCapabilities } from "./workbenchApi";
vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn() }));
const previous = Object.getOwnPropertyDescriptor(window, "__TAURI_INTERNALS__");
afterEach(() => {
  if (previous) Object.defineProperty(window, "__TAURI_INTERNALS__", previous);
  else Reflect.deleteProperty(window, "__TAURI_INTERNALS__");
  vi.resetAllMocks();
});
it("uses the registered native read-only command without case or run arguments", async () => {
  Object.defineProperty(window, "__TAURI_INTERNALS__", { value: {}, configurable: true });
  const result = { ok: true, stdout: "native CLI report", stderr: "", exitCode: 0 };
  vi.mocked(invoke).mockResolvedValue(result);
  expect(await algorithmCapabilities()).toBe(result);
  expect(invoke).toHaveBeenCalledWith("algorithm_capabilities");
});
it("propagates a native query failure instead of returning mock qualifications", async () => {
  Object.defineProperty(window, "__TAURI_INTERNALS__", { value: {}, configurable: true });
  vi.mocked(invoke).mockRejectedValue(new Error("query failed"));
  await expect(algorithmCapabilities()).rejects.toThrow("query failed");
});
