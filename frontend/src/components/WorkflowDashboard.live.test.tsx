// @vitest-environment jsdom
import { act, useState } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { WorkflowRunState } from "../types";
import { FALLBACK_WORKFLOW_DEFAULTS } from "../workflowRunConfiguration";
import { WorkflowDashboard } from "./WorkflowDashboard";

vi.mock("../llmSessionSettings", () => ({ useLLMSessionSettings: () => ({
  agent1Provider: "mock", agent3Provider: "mock", agent1Model: "mock", agent3Model: "mock",
  externalLlmEnabled: false, status: null,
}) }));
vi.mock("./WorkflowRunConfiguration", () => ({
  WorkflowRunConfiguration: ({ onStart }: { onStart: () => void }) =>
    <button onClick={onStart}>Start run</button>,
}));
vi.mock("./EvidenceRoundsPanel", () => ({ EvidenceRoundsPanel: () => null }));
vi.mock("./ArtifactInspector", () => ({ ArtifactInspector: () => null }));
vi.mock("./CandidateProcessPanel", () => ({ CandidateProcessPanel: () => null }));
vi.mock("./RunList", () => ({ RunList: () => null }));
vi.mock("./WorkflowStepper", () => ({ WorkflowStepper: ({ run }: { run: WorkflowRunState }) =>
  <p data-testid="step">{run?.run_id}:{run?.current_step}</p> }));
vi.mock("./WorkflowExecutionOverlay", () => ({ WorkflowExecutionOverlay: ({ open }: { open: boolean }) =>
  open ? <p data-testid="live">Live execution</p> : null }));

const noop = () => {};
function Harness({ initial }: { initial: WorkflowRunState }) {
  const [run, setRun] = useState<WorkflowRunState | null>(initial);
  return <WorkflowDashboard datasets={[]} selectedDatasetId="test" selectedRun={run}
    onSelectRun={setRun} onSelectDataset={noop} onOpenSettings={noop} />;
}

function run(overrides: Partial<WorkflowRunState> = {}): WorkflowRunState {
  return { run_id: "parent", dataset_id: "test", status: "waiting_for_process_selection",
    current_step: "waiting_for_process_selection", config: {}, config_snapshot: {},
    output_paths: { process_selection: "selection.json" }, manual_process_selection_consumed: false,
    created_at: "2026-09-29T10:00:00Z", updated_at: "2026-09-29T10:00:00Z",
    process_candidates: { candidates: [{ candidate_id: "candidate", name: "Process" }] },
    ...overrides } as WorkflowRunState;
}

describe("workflow live continuation and recovery", () => {
  let container: HTMLDivElement;
  let root: Root;
  const fetchMock = vi.fn<typeof fetch>();
  const json = (value: unknown) => new Response(JSON.stringify(value), {
    status: 200, headers: { "Content-Type": "application/json" },
  });
  beforeEach(() => {
    vi.useFakeTimers();
    vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
    vi.stubGlobal("fetch", fetchMock);
    container = document.createElement("div");
    document.body.append(container);
    root = createRoot(container);
  });
  afterEach(async () => {
    await act(async () => root.unmount());
    container.remove();
    vi.useRealTimers();
    vi.unstubAllGlobals();
    vi.resetAllMocks();
  });
  function common(url: string): Response | undefined {
    if (url.endsWith("/defaults")) return json(FALLBACK_WORKFLOW_DEFAULTS);
    if (url.includes("/runs/page")) return json({ items: [], page: 1, total_items: 0, total_pages: 1 });
  }
  async function click(label: string) {
    const button = [...container.querySelectorAll("button")].find((b) => b.textContent === label);
    expect(button).toBeDefined();
    await act(async () => button!.click());
  }

  it("lets a new job register its run before polling live status", async () => {
    let polls = 0;
    let jobId = "";
    fetchMock.mockImplementation(async (input, init) => {
      const url = String(input);
      const shared = common(url);
      if (shared) return shared;
      if (url.endsWith("/workflow/jobs")) {
        jobId = JSON.parse(String(init?.body)).run_id;
        return json({ job_id: "job", run_id: jobId, status: "queued" });
      }
      if (url.endsWith("/jobs/job")) {
        return json({ job_id: "job", run_id: jobId, status: "running" });
      }
      const state = run({ run_id: jobId, status: "running" });
      if (url.endsWith("/status")) {
        polls += 1;
        return json(state);
      }
      if (url.includes("/runs/")) return json(state);
      throw new Error('Unexpected request ' + url);
    });
    await act(async () => root.render(
      <WorkflowDashboard
        datasets={[{
          id: "test", name: "test", description: "Test", source_type: "sqlite",
          development_only: true, tags: [], availability: { available: true },
        }]}
        selectedDatasetId="test" selectedRun={null} onSelectRun={noop}
        onSelectDataset={noop} onOpenSettings={noop}
      />
    ));
    await click("Start run");
    expect(jobId).not.toBe("");
    expect(polls).toBe(0);
    await act(async () => vi.advanceTimersByTimeAsync(2000));
    expect(polls).toBe(1);
  });

  it("keeps polling after a stale waiting response while select-process is unresolved", async () => {
    let polls = 0;
    fetchMock.mockImplementation(async (input) => {
      const url = String(input);
      const shared = common(url);
      if (shared) return shared;
      if (url.includes("/select-process")) return new Promise(() => {});
      if (url.endsWith("/status")) {
        polls += 1;
        return json(polls === 1 ? run() : run({ status: "running", current_step: "agent_3_evidence",
          updated_at: "2026-09-29T10:00:02Z" }));
      }
      if (url.includes("/runs/parent?")) return json(run());
      throw new Error(`Unexpected request ${url}`);
    });
    await act(async () => root.render(<Harness initial={run()} />));
    await act(async () => {
      const select = container.querySelector("select")!;
      select.value = "candidate";
      select.dispatchEvent(new Event("change", { bubbles: true }));
    });
    await click("Continue workflow");
    expect(polls).toBe(1);
    await act(async () => vi.advanceTimersByTimeAsync(2000));
    expect(polls).toBe(2);
    expect(container.querySelector('[data-testid="step"]')?.textContent).toBe("parent:agent_3_evidence");
  });

  it("opens live execution for an already resumed persisted run without a pending request", async () => {
    const running = run({ status: "running", current_step: "sql_preview" });
    fetchMock.mockImplementation(async (input) => {
      const url = String(input);
      const shared = common(url);
      if (shared) return shared;
      if (url.endsWith("/status") || url.includes("/runs/parent?")) return json(running);
      throw new Error(`Unexpected request ${url}`);
    });
    await act(async () => root.render(<Harness initial={running} />));
    expect(container.querySelector('[data-testid="live"]')).not.toBeNull();
    expect(container.querySelector('[data-testid="step"]')?.textContent).toBe("parent:sql_preview");
  });

  it("can request technical diagnosis without requiring user feedback", async () => {
    let sent: unknown;
    fetchMock.mockImplementation(async (input, init) => {
      const url = String(input);
      const shared = common(url);
      if (shared) return shared;
      if (url.includes("/review")) {
        sent = JSON.parse(String(init?.body));
        return json({ proposal_id: "fix", explanation: "Namespace colliding IDs", plan: { operations: [] } });
      }
      throw new Error(`Unexpected request ${url}`);
    });
    await act(async () => root.render(<Harness initial={run({ status: "failed", output_paths: { process_selection: "selection.json", extraction_blueprint: "blueprint.json" } })} />));
    await click("Diagnose and propose repair (LLM call)");
    expect(sent).toEqual({ feedback: "" });
    expect(container.textContent).toContain("Namespace colliding IDs");
  });

  it("selects the recovery child and shows live progress before its job completes", async () => {
    const child = run({ run_id: "child", status: "running", current_step: "agent_3_evidence" });
    fetchMock.mockImplementation(async (input) => {
      const url = String(input);
      const shared = common(url);
      if (shared) return shared;
      if (url.endsWith("/recover") || url.endsWith("/jobs/job-child")) {
        return json({ job_id: "job-child", run_id: "child", status: "running" });
      }
      if (url.endsWith("/child/status") || url.includes("/runs/child?")) return json(child);
      throw new Error(`Unexpected request ${url}`);
    });
    await act(async () => root.render(<Harness initial={run({ status: "failed" })} />));
    await act(async () => container.querySelector<HTMLInputElement>('input[type="checkbox"]')!.click());
    await click("Continue from saved checkpoint");
    expect(container.querySelector('[data-testid="live"]')).not.toBeNull();
    expect(container.querySelector('[data-testid="step"]')?.textContent).toBe("child:agent_3_evidence");
    await act(async () => vi.advanceTimersByTimeAsync(2000));
    expect(container.querySelector('[data-testid="live"]')).not.toBeNull();
  });
});
