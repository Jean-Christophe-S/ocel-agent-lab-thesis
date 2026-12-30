import type {
  WorkflowRunState,
  WorkflowStageProgress,
  WorkflowStageStatus,
} from "./types";

export function getPersistedProgressStages(
  run: WorkflowRunState | null
): WorkflowStageProgress[] {
  if (!run) {
    return [];
  }
  if (run.progress) {
    return run.progress.stages;
  }
  return [legacyStage(run)];
}

export function getCurrentProgressStage(
  run: WorkflowRunState | null
): WorkflowStageProgress | null {
  if (!run) {
    return null;
  }
  const stages = getPersistedProgressStages(run);
  if (run.progress?.current_stage_id) {
    return (
      stages.find(
        (stage) => stage.stage_id === run.progress?.current_stage_id
      ) ?? null
    );
  }
  return (
    stages.find((stage) =>
      ["running", "waiting", "failed", "cancelled"].includes(stage.status)
    ) ?? null
  );
}

export function formatProgressStageTitle(stage: WorkflowStageProgress): string {
  if (stage.attempt && stage.max_attempts) {
    return `${stage.title} — attempt ${stage.attempt} of ${stage.max_attempts}`;
  }
  return stage.title;
}

export function progressHeadline(run: WorkflowRunState | null): string {
  if (!run) {
    return "Waiting for persisted workflow state";
  }
  const current = getCurrentProgressStage(run);
  if (current) {
    return formatProgressStageTitle(current);
  }
  if (run.status === "completed") {
    return "Workflow completed";
  }
  if (run.status === "failed") {
    return "Workflow failed";
  }
  if (run.status === "cancelled") {
    return "Workflow cancelled";
  }
  return "Waiting for persisted workflow transition";
}

export function elapsedWorkflowSeconds(
  run: WorkflowRunState | null,
  nowMilliseconds = Date.now()
): number {
  if (!run) {
    return 0;
  }
  const startedAt = timestamp(run.progress?.started_at ?? run.created_at);
  const finishedAt = run.progress?.finished_at
    ? timestamp(run.progress.finished_at)
    : ["completed", "failed", "cancelled"].includes(run.status)
      ? timestamp(run.updated_at)
      : nowMilliseconds;
  if (!startedAt || !finishedAt || finishedAt < startedAt) {
    return 0;
  }
  return Math.floor((finishedAt - startedAt) / 1000);
}

export function formatElapsed(seconds: number): string {
  const minutes = Math.floor(seconds / 60);
  const remainingSeconds = seconds % 60;
  return `${minutes}:${remainingSeconds.toString().padStart(2, "0")}`;
}

function legacyStage(run: WorkflowRunState): WorkflowStageProgress {
  return {
    stage_id: run.current_step,
    title: humanizeStageId(run.current_step),
    status: legacyStageStatus(run.status),
    description:
      "Legacy run: displaying the persisted current_step without artifact inference.",
    started_at: run.created_at,
    finished_at: ["completed", "failed", "cancelled"].includes(run.status)
      ? run.updated_at
      : null,
  };
}

function legacyStageStatus(
  status: WorkflowRunState["status"]
): WorkflowStageStatus {
  if (status === "waiting_for_process_selection") {
    return "waiting";
  }
  if (status === "completed" || status === "failed" || status === "cancelled") {
    return status;
  }
  return status === "pending" ? "pending" : "running";
}

function humanizeStageId(stageId: string): string {
  return stageId
    .split("_")
    .filter(Boolean)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(" ");
}

function timestamp(value: string): number {
  const parsed = Date.parse(value);
  return Number.isNaN(parsed) ? 0 : parsed;
}
