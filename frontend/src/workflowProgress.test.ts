import { describe, expect, it } from "vitest";

import type { WorkflowRunState, WorkflowStageProgress } from "./types";
import {
  elapsedWorkflowSeconds,
  formatProgressStageTitle,
  getCurrentProgressStage,
  getPersistedProgressStages,
  progressHeadline,
} from "./workflowProgress";

describe("persisted workflow progress", () => {
  it("keeps header and active row on the same backend stage", () => {
    const run = workflowRun(
      [
        stage("agent_1", "Agent 1", "completed"),
        stage("agent_3", "Agent 3 Blueprint Generation", "running"),
        stage("agent_4", "Agent 4 Deterministic SQL Compilation", "pending"),
      ],
      "agent_3"
    );

    const active = getCurrentProgressStage(run);

    expect(active?.stage_id).toBe("agent_3");
    expect(progressHeadline(run)).toBe(formatProgressStageTitle(active!));
    expect(getPersistedProgressStages(run)[2].status).toBe("pending");
  });

  it("renders manual selection as the persisted waiting stage", () => {
    const waiting = stage(
      "manual_process_selection",
      "Waiting for Manual Process Selection",
      "waiting"
    );
    const run = workflowRun([waiting], waiting.stage_id, {
      status: "waiting_for_process_selection",
    });
    run.progress!.workflow_status = "waiting_for_process_selection";

    expect(getCurrentProgressStage(run)?.status).toBe("waiting");
    expect(progressHeadline(run)).toBe("Waiting for Manual Process Selection");
  });

  it("derives elapsed time from persisted start and terminal timestamps", () => {
    const run = workflowRun([], null, {
      status: "completed",
      updated_at: "2026-08-19T10:01:05Z",
    });
    run.progress!.workflow_status = "completed";
    run.progress!.finished_at = "2026-08-19T10:01:05Z";

    expect(elapsedWorkflowSeconds(run, Date.parse("2026-08-19T12:00:00Z"))).toBe(
      65
    );
  });

  it("shows the cancelled stage and freezes elapsed time", () => {
    const cancelledStage = stage("agent_3", "Agent 3", "cancelled");
    cancelledStage.finished_at = "2026-08-19T10:00:45Z";
    const run = workflowRun([cancelledStage], null, {
      status: "cancelled",
      current_step: "agent_3_blueprint",
      updated_at: "2026-08-19T10:00:45Z",
    });
    run.progress!.workflow_status = "cancelled";
    run.progress!.finished_at = "2026-08-19T10:00:45Z";

    expect(getCurrentProgressStage(run)?.status).toBe("cancelled");
    expect(progressHeadline(run)).toBe("Agent 3");
    expect(elapsedWorkflowSeconds(run, Date.parse("2026-08-19T12:00:00Z"))).toBe(
      45
    );
  });
});

function stage(
  stageId: string,
  title: string,
  status: WorkflowStageProgress["status"]
): WorkflowStageProgress {
  return {
    stage_id: stageId,
    title,
    status,
    started_at: "2026-08-19T10:00:00Z",
  };
}

function workflowRun(
  stages: WorkflowStageProgress[],
  currentStageId: string | null,
  patch: Partial<WorkflowRunState> = {}
): WorkflowRunState {
  return {
    run_id: "run-progress",
    dataset_id: "mock_order_to_cash",
    config: {},
    config_snapshot: {},
    workflow_variant: "mock",
    human_in_the_loop: false,
    manual_process_selection: false,
    manual_process_selection_consumed: false,
    enable_repair: false,
    max_repair_attempts: 0,
    enable_candidate_repair: false,
    max_candidate_repair_attempts: 0,
    candidate_repair_strategy: "targeted_llm",
    blueprint_repair_strategy: "deterministic_only",
    enable_post_sql_repair: false,
    max_post_sql_repair_attempts: 0,
    materialized_fanout_ratio_threshold: 10,
    max_repair_iterations: 0,
    current_step: currentStageId ?? "completed",
    status: "running",
    progress: {
      revision: 4,
      current_stage_id: currentStageId,
      workflow_status: "running",
      started_at: "2026-08-19T10:00:00Z",
      updated_at: "2026-08-19T10:00:30Z",
      stages,
    },
    total_prompt_tokens: 0,
    total_completion_tokens: 0,
    total_reasoning_tokens: 0,
    total_tokens: 0,
    agent_traces: [],
    output_paths: {},
    created_at: "2026-08-19T10:00:00Z",
    updated_at: "2026-08-19T10:00:30Z",
    ...patch,
  };
}
