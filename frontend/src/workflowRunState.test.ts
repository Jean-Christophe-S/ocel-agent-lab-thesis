import { describe, expect, it } from "vitest";

import type { WorkflowRunState } from "./types";
import { isSelectableModel, selectableModels } from "./llmModels";
import {
  formatWorkflowFailure,
  isManualProcessSelectionPending,
  needsWorkflowRunHydration,
  shouldAcceptWorkflowRunUpdate,
  shouldPollWorkflowRun,
} from "./workflowRunState";

describe("manual process-selection state", () => {
  it("keeps polling an old selection checkpoint while continuation is in flight", () => {
    expect(shouldPollWorkflowRun("waiting_for_process_selection", true)).toBe(true);
    expect(shouldPollWorkflowRun("waiting_for_process_selection", false)).toBe(false);
    for (const status of ["completed", "failed", "cancelled", "waiting_for_review"] as const) {
      expect(shouldPollWorkflowRun(status, true)).toBe(false);
    }
  });
  it("is shown only for an unconsumed waiting run", () => {
    expect(isManualProcessSelectionPending(run())).toBe(true);
    expect(
      isManualProcessSelectionPending(
        run({ manual_process_selection_consumed: true })
      )
    ).toBe(false);
    expect(isManualProcessSelectionPending(run({ status: "running" }))).toBe(
      false
    );
  });

  it("does not let stale polling reopen a consumed selection", () => {
    const current = run({
      status: "running",
      manual_process_selection_consumed: true,
      updated_at: "2026-08-19T10:00:02Z",
    });
    const staleWaiting = run({
      updated_at: "2026-08-19T10:00:01Z",
    });

    expect(shouldAcceptWorkflowRunUpdate(current, staleWaiting)).toBe(false);
  });

  it("does not let a late running response replace terminal state", () => {
    const failed = run({
      status: "failed",
      manual_process_selection_consumed: true,
      updated_at: "2026-08-19T10:00:02Z",
    });
    const lateRunning = run({
      status: "running",
      manual_process_selection_consumed: true,
      updated_at: "2026-08-19T10:00:03Z",
    });

    expect(shouldAcceptWorkflowRunUpdate(failed, lateRunning)).toBe(false);
  });

  it("hydrates the first persisted state for a client-created run id", () => {
    expect(needsWorkflowRunHydration(null, "run-new")).toBe(true);
    expect(needsWorkflowRunHydration(run(), "run-new")).toBe(true);
    expect(needsWorkflowRunHydration(run(), "run-manual")).toBe(false);
  });

  it("keeps cancellation terminal when a late running update arrives", () => {
    const cancelled = run({
      status: "cancelled",
      updated_at: "2026-08-19T10:00:02Z",
    });
    const lateRunning = run({
      status: "running",
      updated_at: "2026-08-19T10:00:03Z",
    });

    expect(shouldAcceptWorkflowRunUpdate(cancelled, lateRunning)).toBe(false);
  });

  it("uses the persisted progress revision before timestamps", () => {
    const current = run({
      updated_at: "2026-08-19T10:00:02Z",
      progress: progress(4, "agent_3_blueprint"),
    });
    const staleLateResponse = run({
      updated_at: "2026-08-19T10:00:03Z",
      progress: progress(3, "process_selection"),
    });
    const newerEarlierTimestamp = run({
      updated_at: "2026-08-19T10:00:01Z",
      progress: progress(5, "blueprint_validation"),
    });

    expect(shouldAcceptWorkflowRunUpdate(current, staleLateResponse)).toBe(false);
    expect(shouldAcceptWorkflowRunUpdate(current, newerEarlierTimestamp)).toBe(true);
  });

  it("formats persisted provider failure details", () => {
    const failed = run({
      status: "failed",
      failure_reason: "xAI request timed out. Try again later.",
      failure_details: {
        type: "llm_provider_error",
        stage: "agent_3_blueprint",
        provider: "xai",
        model: "grok-4.5",
        category: "timeout",
        user_message: "xAI request timed out. Try again later.",
        retryable: true,
        attempt_count: 2,
        max_attempts: 2,
        request_timeout_seconds: 900,
        elapsed_seconds: 901.25,
        timeout_kind: "read",
      },
    });

    expect(formatWorkflowFailure(failed)).toContain("Stage: agent_3_blueprint");
    expect(formatWorkflowFailure(failed)).toContain("Model: grok-4.5");
    expect(formatWorkflowFailure(failed)).toContain("Attempts: 2/2");
    expect(formatWorkflowFailure(failed)).toContain("Request timeout: 900s");
    expect(formatWorkflowFailure(failed)).toContain("Elapsed: 901.25s");
    expect(formatWorkflowFailure(failed)).toContain("Timeout kind: read");
  });
});

describe("xAI model selection", () => {
  it("offers grok-4.6 to both per-agent selectors without changing the default", () => {
    const status = {
      default_provider: "xai",
      default_model: "grok-4.5",
      available_models: ["grok-4.5", "grok-4.6", "grok-4.3"],
      agent_1: {
        mode: "llm",
        provider: "xai",
        model: "grok-4.5",
        temperature: 0,
        max_tokens: 8192,
      },
      agent_3: {
        mode: "llm",
        provider: "xai",
        model: "grok-4.5",
        temperature: 0,
        max_tokens: 8192,
      },
      xai_api_key_present: true,
      xai_base_url: "https://api.x.ai/v1",
      env_file: ".env",
      env_restart_required: true,
    };

    expect(selectableModels(status)).toContain("grok-4.6");
    expect(isSelectableModel(status, "grok-4.6")).toBe(true);
    expect(status.default_model).toBe("grok-4.5");
  });
});

function run(
  patch: Partial<WorkflowRunState> = {}
): WorkflowRunState {
  return {
    run_id: "run-manual",
    dataset_id: "pilot_order_to_cash",
    config: {},
    config_snapshot: {},
    workflow_variant: "llm",
    human_in_the_loop: true,
    manual_process_selection: true,
    manual_process_selection_consumed: false,
    enable_repair: false,
    max_repair_attempts: 1,
    enable_candidate_repair: false,
    max_candidate_repair_attempts: 1,
    candidate_repair_strategy: "targeted_llm",
    blueprint_repair_strategy: "deterministic_only",
    enable_post_sql_repair: false,
    max_post_sql_repair_attempts: 1,
    materialized_fanout_ratio_threshold: 10,
    max_repair_iterations: 1,
    current_step: "waiting_for_process_selection",
    status: "waiting_for_process_selection",
    total_prompt_tokens: 0,
    total_completion_tokens: 0,
    total_reasoning_tokens: 0,
    total_tokens: 0,
    agent_traces: [],
    output_paths: {},
    created_at: "2026-08-19T10:00:00Z",
    updated_at: "2026-08-19T10:00:00Z",
    ...patch,
  };
}

function progress(revision: number, stageId: string): WorkflowRunState["progress"] {
  return {
    revision,
    current_stage_id: stageId,
    workflow_status: "running",
    started_at: "2026-08-19T10:00:00Z",
    updated_at: "2026-08-19T10:00:00Z",
    stages: [
      {
        stage_id: stageId,
        title: stageId,
        status: "running",
        started_at: "2026-08-19T10:00:00Z",
      },
    ],
  };
}
