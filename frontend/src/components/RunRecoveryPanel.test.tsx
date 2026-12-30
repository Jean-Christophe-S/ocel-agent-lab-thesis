import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { WorkflowRunState } from "../types";
import { RunRecoveryPanel } from "./RunRecoveryPanel";

describe("RunRecoveryPanel", () => {
  it("offers a correction for a partial planning checkpoint before recovery", () => {
    const run = { status: "waiting_for_review", run_id: "partial",
      current_step: "agent_3_evidence", recovery_depth: 0,
      output_paths: { process_selection: "selection.json", planning_review: "checkpoint.json" }
    } as unknown as WorkflowRunState;
    const html = renderToStaticMarkup(<RunRecoveryPanel run={run} onRecoveryStarted={vi.fn()} />);
    expect(html).toContain("Diagnose and propose repair (LLM call)");
    expect(html).toContain("planning");
    expect(html).toMatch(/<button disabled="">Continue from saved checkpoint/);
  });
  it("shows the exhausted lineage budget and disables recovery", () => {
    const run = { status: "failed", recovery_depth: 2,
      output_paths: { process_selection: "selection.json" } } as unknown as WorkflowRunState;
    const html = renderToStaticMarkup(<RunRecoveryPanel run={run} onRecoveryStarted={vi.fn()} />);
    expect(html).toContain("0 of 2 recovery attempts remaining");
    expect(html).toContain("Recovery limit reached");
    expect(html).toMatch(/<button disabled="">Continue from saved checkpoint/);
  });
  it("does not offer recovery for a completed run", () => {
    for (const status of ["completed"] as const) {
      const run = { status } as WorkflowRunState;
      expect(renderToStaticMarkup(<RunRecoveryPanel run={run} onRecoveryStarted={vi.fn()} />)).toBe("");
    }
  });
  it("requires server confirmation before offering recovery for a running run", () => {
    const run = { status: "running", run_id: "active" } as WorkflowRunState;
    const html = renderToStaticMarkup(<RunRecoveryPanel run={run} onRecoveryStarted={vi.fn()} />);
    expect(html).toContain("Check for an interrupted job");
    expect(html).not.toContain("Continue from saved checkpoint");
  });
  it("requires approval and separates a proposal from its execution", () => {
    const run = { status: "waiting_for_review", run_id: "review",
      output_paths: { extraction_blueprint: "saved.json" } } as unknown as WorkflowRunState;
    const html = renderToStaticMarkup(<RunRecoveryPanel run={run} onRecoveryStarted={vi.fn()} />);
    expect(html).toContain("Review required");
    expect(html).toContain("The previous attempt stays unchanged");
    expect(html).toContain("Diagnose and propose repair (LLM call)");
    expect(html).toContain("additional LLM cost");
    expect(html).toContain('disabled=""');
  });
});
