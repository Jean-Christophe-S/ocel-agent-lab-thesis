// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { SnapshotAttributesExport } from "./SnapshotAttributesExport";
import { ArtifactInspector } from "./ArtifactInspector";
import type { WorkflowRunState } from "../types";

describe("untimed snapshot export discovery", () => {
  let container: HTMLDivElement;
  let root: Root;
  const fetchMock = vi.fn<typeof fetch>();

  beforeEach(() => {
    vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
    vi.stubGlobal("fetch", fetchMock);
    container = document.createElement("div");
    document.body.append(container);
    root = createRoot(container);
  });
  afterEach(async () => {
    await act(async () => root.unmount());
    container.remove();
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
    vi.resetAllMocks();
  });

  async function render() {
    await act(async () => root.render(
      <SnapshotAttributesExport runId="source/run" path="ocel/snapshot_attributes.json" />
    ));
  }

  it("explains untimed values without fetching or inferring a change timestamp", async () => {
    await render();
    expect(fetchMock).not.toHaveBeenCalled();
    expect(container.textContent).toContain("no established attribute-change time");
    expect(container.textContent).toContain("outside the OCEL SQLite");
    expect(container.textContent).toContain("not loaded into this inspector automatically");
    expect(container.textContent).toContain("snapshot_attributes.json");
  });

  it("opens the inspector tab without requesting the potentially huge snapshot JSON", async () => {
    fetchMock.mockImplementation(async () => new Response(JSON.stringify({ value: {} }), {
      status: 200, headers: { "Content-Type": "application/json" },
    }));
    const run = { run_id: "saved-run", output_paths: {
      ocel_snapshot_attributes_json: "ocel/snapshot_attributes.json",
    } } as unknown as WorkflowRunState;
    await act(async () => root.render(<ArtifactInspector run={run} />));
    const initialCalls = fetchMock.mock.calls.length;
    const tab = [...container.querySelectorAll<HTMLButtonElement>('[role="tab"]')]
      .find((button) => button.textContent === "Untimed snapshots")!;
    await act(async () => tab.click());
    expect(fetchMock).toHaveBeenCalledTimes(initialCalls);
    expect(fetchMock.mock.calls[0][0]).toBe("/workflow/runs/saved-run/artifacts/metadata");
    expect(container.textContent).toContain("Download run bundle including snapshots");
    expect(container.querySelector(".artifact-code-viewer")).toBeNull();
  });

  it("downloads the existing full bundle on demand and prevents duplicate clicks", async () => {
    let resolve!: (response: Response) => void;
    fetchMock.mockImplementationOnce(() => new Promise((done) => { resolve = done; }));
    const create = vi.fn(() => "blob:snapshots");
    const revoke = vi.fn();
    Object.defineProperty(URL, "createObjectURL", { value: create, configurable: true });
    Object.defineProperty(URL, "revokeObjectURL", { value: revoke, configurable: true });
    const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});
    await render();
    const button = container.querySelector("button")!;
    await act(async () => button.click());
    expect(button.disabled).toBe(true);
    expect(fetchMock.mock.calls[0][0]).toBe("/workflow/runs/source%2Frun/download");
    await act(async () => resolve(new Response(new Blob(["bundle"]), { status: 200 })));
    expect(click).toHaveBeenCalledOnce();
    expect(create).toHaveBeenCalledOnce();
    expect(revoke).toHaveBeenCalledWith("blob:snapshots");
    expect(button.disabled).toBe(false);
  });

  it("keeps download errors visible and allows a retry", async () => {
    fetchMock.mockRejectedValueOnce(new Error("Download unavailable"));
    await render();
    const button = container.querySelector("button")!;
    await act(async () => button.click());
    expect(container.querySelector('[role="alert"]')?.textContent).toBe("Download unavailable");
    expect(button.disabled).toBe(false);
  });
});
