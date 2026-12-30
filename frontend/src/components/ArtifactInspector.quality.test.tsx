// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { WorkflowRunState } from "../types";
import { ArtifactInspector } from "./ArtifactInspector";

describe("quality inspector neutral relation measure", () => {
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
    vi.resetAllMocks();
  });

  async function openReport(structural: Record<string, unknown>) {
    fetchMock.mockImplementation(async (input) => new Response(JSON.stringify({
      value: String(input).endsWith("/ocel_quality_report")
        ? { structural, counts: { total_o2o: 99 } }
        : {},
    }), { status: 200, headers: { "Content-Type": "application/json" } }));
    const run = {
      run_id: "saved-run",
      output_paths: { ocel_quality_report: "quality.json" },
    } as unknown as WorkflowRunState;
    await act(async () => root.render(<ArtifactInspector run={run} />));
    const tab = [...container.querySelectorAll<HTMLButtonElement>('[role="tab"]')]
      .find((button) => button.textContent === "Quality Report")!;
    await act(async () => tab.click());
  }

  it("shows the serialized neutral count separately from business quality", async () => {
    await openReport({ neutral_json_o2o_relation_count: 24 });
    const note = container.querySelector('[role="note"]')?.textContent;
    expect(note).toContain("Neutral JSON O2O relations: 24.");
    expect(note).toContain("observed same-row co-reference");
    expect(note).toContain("do not establish a verified business direction or predicate");
    expect(note).toContain("not a semantic accuracy score");
    expect(note).not.toContain("99");
    expect(container.querySelector(".artifact-code-viewer")?.textContent)
      .toContain('"neutral_json_o2o_relation_count": 24');
  });

  it("exposes the separate readable uncertainty file", async () => {
    fetchMock.mockImplementation(async () => new Response(JSON.stringify({
      value: "Interpretations and uncertainties\nStatus: model_inferred\nUncertainty: role needs review.",
    }), { status: 200, headers: { "Content-Type": "application/json" } }));
    const run = {
      run_id: "interpreted-run",
      output_paths: { semantic_uncertainties_text: "semantic_uncertainties.txt" },
    } as unknown as WorkflowRunState;
    await act(async () => root.render(<ArtifactInspector run={run} />));
    const tab = [...container.querySelectorAll<HTMLButtonElement>('[role="tab"]')]
      .find((button) => button.textContent === "Interpretations & uncertainty")!;
    expect(tab).toBeDefined();
    await act(async () => tab.click());
    expect(container.querySelector(".artifact-code-viewer")?.textContent)
      .toContain("Uncertainty: role needs review.");
    expect(String(fetchMock.mock.calls[fetchMock.mock.calls.length - 1]?.[0]))
      .toContain("/artifacts/semantic_uncertainties_text");
  });

  it("shows an explicit zero without inventing a missing measure", async () => {
    await openReport({ neutral_json_o2o_relation_count: 0 });
    expect(container.querySelector('[role="note"]')?.textContent)
      .toContain("Neutral JSON O2O relations: 0.");
  });

  it("keeps legacy reports usable and does not relabel all O2O as neutral", async () => {
    await openReport({ qualifier_relation_count: 99 });
    expect(container.querySelector('[role="note"]')).toBeNull();
    expect(container.querySelector(".artifact-code-viewer")?.textContent)
      .toContain('"qualifier_relation_count": 99');
  });

  it("does not present a malformed negative count as a valid measure", async () => {
    await openReport({ neutral_json_o2o_relation_count: -1 });
    expect(container.querySelector('[role="note"]')).toBeNull();
    expect(container.querySelector(".artifact-code-viewer")?.textContent)
      .toContain('"neutral_json_o2o_relation_count": -1');
  });
});
