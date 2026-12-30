// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { getWorkflowDefaults, listWorkflowRunPage } from "../api";
import type { DatasetSummary } from "../types";
import { FALLBACK_WORKFLOW_DEFAULTS, type WorkflowRunDraft } from "../workflowRunConfiguration";
import { WORKFLOW_RUN_DRAFT_KEY } from "../workflowRunDraftStorage";
import { WorkflowDashboard } from "./WorkflowDashboard";

vi.mock("../api");
vi.mock("../llmSessionSettings", () => ({ useLLMSessionSettings: () => ({
  agent1Provider: "mock", agent3Provider: "mock", agent1Model: "mock", agent3Model: "mock",
  externalLlmEnabled: false, status: null,
}) }));
vi.mock("./WorkflowRunConfiguration", () => ({ WorkflowRunConfiguration: ({ draft, onChange, onReset }: {
  draft: WorkflowRunDraft; onChange: (patch: Partial<WorkflowRunDraft>) => void; onReset: () => void;
}) => <>
  <pre data-testid="draft">{JSON.stringify(draft)}</pre>
  <button onClick={() => onChange({ datasetId: "forgeflow", sampleLimitInput: "17", enableEvidence: true,
    enableAdaptiveEvidence: true, enableCandidateRepair: true, maxRepairAttemptsInput: "7",
    blueprintRepairStrategy: "hybrid", manualProcessSelection: false, agent3ModeOverride: "llm" })}>Edit settings</button>
  <button onClick={onReset}>Reset settings</button>
</> }));
vi.mock("./RunList", () => ({ RunList: () => null }));
vi.mock("./WorkflowExecutionOverlay", () => ({ WorkflowExecutionOverlay: () => null }));

const datasets: DatasetSummary[] = ["mock_order_to_cash", "forgeflow"].map((id) => ({
  id, name: id, description: "test", source_type: "sqlite", development_only: true,
  tags: [], availability: { available: true },
}));
const noop = () => {};

describe("workflow laboratory draft survives tab remount", () => {
  let container: HTMLDivElement;
  let root: Root;
  beforeEach(() => {
    vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
    sessionStorage.clear();
    vi.mocked(getWorkflowDefaults).mockResolvedValue(FALLBACK_WORKFLOW_DEFAULTS);
    vi.mocked(listWorkflowRunPage).mockResolvedValue({ items: [], page: 1, page_size: 5, total_items: 0, total_pages: 1 });
    container = document.createElement("div");
    document.body.append(container);
    root = createRoot(container);
  });
  afterEach(async () => {
    await act(async () => root.unmount());
    container.remove();
    vi.unstubAllGlobals();
    vi.clearAllMocks();
  });
  const readDraft = () => JSON.parse(container.querySelector('[data-testid="draft"]')!.textContent!) as WorkflowRunDraft;
  async function render(available = datasets) {
    await act(async () => root.render(<WorkflowDashboard datasets={available} selectedDatasetId="mock_order_to_cash"
      selectedRun={null} onSelectRun={noop} onSelectDataset={noop} onOpenSettings={noop} />));
  }
  async function click(text: string) {
    await act(async () => [...container.querySelectorAll("button")].find((b) => b.textContent === text)!.click());
  }
  async function switchTabs(available = datasets) {
    await act(async () => root.render(<p>Another tab</p>));
    await render(available);
  }

  it("restores all edited settings even after fresh backend defaults arrive", async () => {
    await render();
    await click("Edit settings");
    const edited = readDraft();
    vi.mocked(getWorkflowDefaults).mockResolvedValue({ ...FALLBACK_WORKFLOW_DEFAULTS, sample_limit: 2 });
    await switchTabs();
    expect(readDraft()).toEqual(edited);
    expect(readDraft().datasetId).toBe("forgeflow");
    await click("Reset settings");
    expect(readDraft().sampleLimitInput).toBe("2");
    expect(readDraft().enableEvidence).toBe(FALLBACK_WORKFLOW_DEFAULTS.enable_evidence);
    const reset = readDraft();
    await switchTabs();
    expect(readDraft()).toEqual(reset);
  });

  it("replaces an unavailable cached dataset but keeps the other settings", async () => {
    await render();
    await click("Edit settings");
    await switchTabs(datasets.filter((d) => d.id !== "forgeflow"));
    expect(readDraft().datasetId).toBe("mock_order_to_cash");
    expect(readDraft().sampleLimitInput).toBe("17");
    expect(readDraft().enableAdaptiveEvidence).toBe(true);
  });

  it("does not overwrite the cache while backend defaults are loading", async () => {
    await render();
    await click("Edit settings");
    const saved = sessionStorage.getItem(WORKFLOW_RUN_DRAFT_KEY);
    vi.mocked(getWorkflowDefaults).mockReturnValue(new Promise(() => {}));
    await switchTabs();
    expect(sessionStorage.getItem(WORKFLOW_RUN_DRAFT_KEY)).toBe(saved);
    expect(readDraft().sampleLimitInput).toBe("17");
  });
});
