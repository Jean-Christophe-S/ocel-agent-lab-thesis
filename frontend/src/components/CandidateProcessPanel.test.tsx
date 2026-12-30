// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { ProcessCandidate } from "../types";
import { CandidateProcessPanel } from "./CandidateProcessPanel";

const candidate: ProcessCandidate = {
  candidate_id: "order-to-cash", name: "Order to cash", description: "Order lifecycle",
  confidence: 0.9, relevant_tables: ["orders"], main_object_types: ["Order"],
  possible_event_types: ["Created"], assumptions: [], risks: [], event_hints: [],
  timestamp_dispositions: [],
};

function artifact(candidates: unknown = [candidate]) {
  return new Response(JSON.stringify({ artifact_id: "process_candidates", value: { candidates } }),
    { status: 200, headers: { "Content-Type": "application/json" } });
}

describe("CandidateProcessPanel", () => {
  let container: HTMLDivElement;
  let root: Root;
  const fetchMock = vi.fn<typeof fetch>();
  const onSelect = vi.fn();
  const props = {
    runId: "run-a", artifactAvailable: true, inlineCandidates: null,
    selectedCandidateId: "", selectable: false, onSelectCandidate: onSelect,
  };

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
    vi.resetAllMocks();
  });

  async function render(overrides: Partial<React.ComponentProps<typeof CandidateProcessPanel>> = {}) {
    await act(async () => root.render(<CandidateProcessPanel {...props} {...overrides} />));
  }
  async function click() {
    const button = container.querySelector("button");
    expect(button).not.toBeNull();
    await act(async () => button!.click());
  }

  it("does not fetch until clicked, loads only the candidate artifact and caches across polling", async () => {
    fetchMock.mockResolvedValueOnce(artifact());
    await render();
    expect(fetchMock).not.toHaveBeenCalled();
    expect(container.textContent).toContain("Load candidates");
    await click();
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(fetchMock.mock.calls[0][0]).toBe("/workflow/runs/run-a/artifacts/process_candidates");
    expect(container.textContent).toContain("Order to cash");
    await render();
    expect(container.textContent).toContain("Order to cash");
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("disables duplicate requests during loading", async () => {
    let resolve!: (response: Response) => void;
    fetchMock.mockImplementationOnce(() => new Promise((done) => { resolve = done; }));
    await render();
    await click();
    expect(container.querySelector("button")?.disabled).toBe(true);
    expect(container.querySelector('[role="status"]')?.textContent).toContain("Loading");
    await click();
    expect(fetchMock).toHaveBeenCalledTimes(1);
    await act(async () => resolve(artifact()));
    expect(container.textContent).toContain("Order to cash");
  });

  it("shows a local error and allows retry", async () => {
    fetchMock.mockResolvedValueOnce(new Response(JSON.stringify({ detail: "Artifact unavailable" }), { status: 404 }));
    fetchMock.mockResolvedValueOnce(artifact());
    await render();
    await click();
    expect(container.querySelector('[role="alert"]')?.textContent).toBe("Artifact unavailable");
    expect(container.textContent).toContain("Retry loading candidates");
    await click();
    expect(container.querySelector('[role="alert"]')).toBeNull();
    expect(container.textContent).toContain("Order to cash");
  });

  it("aborts a switched-away run and ignores its late response", async () => {
    let resolve!: (response: Response) => void;
    fetchMock.mockImplementationOnce(() => new Promise((done) => { resolve = done; }));
    await render();
    await click();
    const signal = fetchMock.mock.calls[0][1]?.signal;
    await render({ runId: "run-b" });
    expect(signal?.aborted).toBe(true);
    await act(async () => resolve(artifact()));
    expect(container.textContent).not.toContain("Order to cash");
    fetchMock.mockResolvedValueOnce(artifact([{ ...candidate, name: "Run B process" }]));
    await click();
    expect(fetchMock.mock.calls[1][0]).toBe("/workflow/runs/run-b/artifacts/process_candidates");
    expect(container.textContent).toContain("Run B process");
  });

  it("clears loaded candidates when selecting another run", async () => {
    fetchMock.mockResolvedValueOnce(artifact());
    await render();
    await click();
    await render({ runId: "run-b" });
    expect(container.textContent).not.toContain("Order to cash");
    expect(container.textContent).toContain("Load candidates");
  });

  it("uses inline manual-selection candidates without fetching and preserves selection", async () => {
    await render({ inlineCandidates: { candidates: [candidate] }, selectable: true });
    expect(container.textContent).toContain("Order to cash");
    expect(container.textContent).not.toContain("Load candidates");
    await click();
    expect(onSelect).toHaveBeenCalledWith("order-to-cash");
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("explains absent runs and not-yet-available artifacts without a request", async () => {
    await render({ runId: null });
    expect(container.textContent).toContain("Select a run");
    expect(container.querySelector("button")).toBeNull();
    await render({ artifactAvailable: false });
    expect(container.textContent).toContain("No candidate process artifact is available");
    expect(container.querySelector("button")).toBeNull();
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("distinguishes an empty artifact from unloaded candidates and supports refresh", async () => {
    fetchMock.mockResolvedValueOnce(artifact([]));
    fetchMock.mockResolvedValueOnce(artifact());
    await render();
    await click();
    expect(container.textContent).toContain("contains no process candidates");
    expect(container.textContent).toContain("Refresh candidates");
    await click();
    expect(container.textContent).toContain("Order to cash");
  });

  it("rejects malformed candidate fields without crashing the cards", async () => {
    fetchMock.mockResolvedValueOnce(artifact([{ ...candidate, risks: null }]));
    await render();
    await click();
    expect(container.querySelector('[role="alert"]')?.textContent).toContain("invalid format");
    expect(container.textContent).toContain("Retry loading candidates");
  });
});
