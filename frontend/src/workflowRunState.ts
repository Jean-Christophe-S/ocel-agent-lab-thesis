import type { WorkflowRunState } from "./types";

const TERMINAL_STATUSES = new Set<WorkflowRunState["status"]>([
  "completed",
  "failed",
  "cancelled",
]);

export function shouldPollWorkflowRun(
  status: WorkflowRunState["status"],
  continuationRequested: boolean
): boolean {
  return status === "running" || status === "pending" ||
    (continuationRequested && status === "waiting_for_process_selection");
}

export function needsWorkflowRunHydration(
  current: WorkflowRunState | null,
  incomingRunId: string
): boolean {
  return current?.run_id !== incomingRunId;
}

export function isManualProcessSelectionPending(
  run: WorkflowRunState | null
): boolean {
  return Boolean(
    run &&
      run.status === "waiting_for_process_selection" &&
      !run.manual_process_selection_consumed
  );
}

export function shouldAcceptWorkflowRunUpdate(
  current: WorkflowRunState | null,
  incoming: WorkflowRunState
): boolean {
  if (!current || current.run_id !== incoming.run_id) {
    return true;
  }
  if (
    TERMINAL_STATUSES.has(current.status) &&
    !TERMINAL_STATUSES.has(incoming.status)
  ) {
    return false;
  }
  if (
    current.manual_process_selection_consumed &&
    (!incoming.manual_process_selection_consumed ||
      incoming.status === "waiting_for_process_selection")
  ) {
    return false;
  }
  const currentRevision = current.progress?.revision;
  const incomingRevision = incoming.progress?.revision;
  if (typeof currentRevision === "number") {
    if (typeof incomingRevision !== "number") {
      return false;
    }
    if (incomingRevision !== currentRevision) {
      return incomingRevision > currentRevision;
    }
  }
  return timestamp(incoming.updated_at) >= timestamp(current.updated_at);
}

export function formatWorkflowFailure(run: WorkflowRunState): string {
  const failure = run.failure_details;
  const message = run.failure_reason ?? failure?.user_message ?? "Workflow failed.";
  if (!failure) {
    return message;
  }
  const details = [
    failure.stage ? `Stage: ${failure.stage}` : null,
    failure.provider ? `Provider: ${failure.provider}` : null,
    failure.model ? `Model: ${failure.model}` : null,
    failure.category ? `Category: ${failure.category}` : null,
    typeof failure.retryable === "boolean"
      ? `Retryable: ${failure.retryable ? "yes" : "no"}`
      : null,
    typeof failure.attempt_count === "number"
      ? `Attempts: ${failure.attempt_count}${
          typeof failure.max_attempts === "number"
            ? `/${failure.max_attempts}`
            : ""
        }`
      : null,
    typeof failure.request_timeout_seconds === "number"
      ? `Request timeout: ${failure.request_timeout_seconds}s`
      : null,
    typeof failure.elapsed_seconds === "number"
      ? `Elapsed: ${failure.elapsed_seconds}s`
      : null,
    failure.timeout_kind ? `Timeout kind: ${failure.timeout_kind}` : null,
  ].filter(Boolean);
  return details.length > 0 ? `${message}\n${details.join(" | ")}` : message;
}

function timestamp(value: string): number {
  const parsed = Date.parse(value);
  return Number.isNaN(parsed) ? 0 : parsed;
}
