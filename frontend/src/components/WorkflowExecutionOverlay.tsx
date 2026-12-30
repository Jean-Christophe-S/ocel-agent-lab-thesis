import { useEffect, useMemo, useState } from "react";

import type {
  DatasetSummary,
  WorkflowRunState,
  WorkflowStageProgress,
} from "../types";
import { getRunAgentConfigValue } from "../workflowRunConfiguration";
import {
  elapsedWorkflowSeconds,
  formatElapsed,
  formatProgressStageTitle,
  getCurrentProgressStage,
  getPersistedProgressStages,
  progressHeadline,
} from "../workflowProgress";

type ExecutionPhase = "start" | "continue";

interface WorkflowExecutionOverlayProps {
  cancelling: boolean;
  open: boolean;
  onCancel: () => void;
  onDismiss?: () => void;
  phase: ExecutionPhase;
  dataset?: DatasetSummary;
  run: WorkflowRunState | null;
}

export function WorkflowExecutionOverlay({
  cancelling,
  dataset,
  onCancel,
  onDismiss,
  open,
  phase,
  run,
}: WorkflowExecutionOverlayProps) {
  const [nowMilliseconds, setNowMilliseconds] = useState(() => Date.now());

  useEffect(() => {
    if (!open || run?.progress?.finished_at) {
      return undefined;
    }
    setNowMilliseconds(Date.now());
    const interval = window.setInterval(() => {
      setNowMilliseconds(Date.now());
    }, 1000);
    return () => window.clearInterval(interval);
  }, [open, run?.progress?.finished_at]);

  const steps = useMemo(() => getPersistedProgressStages(run), [run]);
  const activeStep = getCurrentProgressStage(run);
  const headline = progressHeadline(run);

  if (!open) {
    return null;
  }

  const activeDescription =
    activeStep?.description ??
    "Waiting for the backend to persist the first workflow checkpoint.";
  const llmMetadata = activeStep ? getActiveLlmMetadata(run, activeStep) : null;

  return (
    <div className="execution-overlay" role="status" aria-live="polite">
      <section className="execution-panel" aria-label="Workflow execution progress">
        {onDismiss && <button type="button" onClick={onDismiss}>Continue in background</button>}
        <div className="execution-panel-header">
          <div>
            <p className="eyebrow">Workflow execution</p>
            <h2>{phase === "continue" ? "Continuing workflow" : "Running workflow"}</h2>
          </div>
          <div className="execution-timer" aria-label="Elapsed time">
            {formatElapsed(elapsedWorkflowSeconds(run, nowMilliseconds))}
          </div>
        </div>

        <div className={`execution-active-step ${activeStep?.status ?? "pending"}`}>
          {activeStep?.status === "running" || activeStep?.status === "waiting" ? (
            <span className="execution-spinner" aria-hidden="true" />
          ) : (
            <span className="execution-state-marker" aria-hidden="true" />
          )}
          <div>
            <h3>{headline}</h3>
            <p>{activeDescription}</p>
          </div>
        </div>

        <div className="execution-meta" aria-label="Persisted run state">
          <span>Dataset: {run?.dataset_id ?? dataset?.name ?? "pending"}</span>
          <span>Status: {run?.progress?.workflow_status ?? run?.status ?? "pending"}</span>
          {run?.progress ? <span>Revision: {run.progress.revision}</span> : null}
          {llmMetadata ? <span>{llmMetadata}</span> : null}
        </div>

        {steps.length > 0 ? (
          <ol className="execution-steps">
            {steps.map((step, index) => {
              const label = formatProgressStageTitle(step);
              const current = activeStep?.stage_id === step.stage_id;
              return (
                <li
                  aria-current={current ? "step" : undefined}
                  className={`execution-step ${step.status}`}
                  key={step.stage_id}
                >
                  <span className="execution-step-index">{index + 1}</span>
                  <div>
                    <strong>{label}</strong>
                    <p>{step.description ?? formatStageStatus(step.status)}</p>
                  </div>
                </li>
              );
            })}
          </ol>
        ) : (
          <p className="empty-state">
            No stage is displayed until the backend persists the run state.
          </p>
        )}

        {run && isCancellable(run) ? (
          <div className="execution-actions">
            <p>Stopping preserves artifacts written before cancellation.</p>
            <button
              className="danger-button"
              disabled={cancelling}
              onClick={onCancel}
              type="button"
            >
              {cancelling ? "Cancelling" : "Cancel run"}
            </button>
          </div>
        ) : null}
      </section>
    </div>
  );
}

function isCancellable(run: WorkflowRunState): boolean {
  return ["pending", "running", "waiting_for_process_selection"].includes(
    run.status
  );
}

function getActiveLlmMetadata(
  run: WorkflowRunState | null,
  stage: WorkflowStageProgress
): string | null {
  if (!run) {
    return null;
  }
  const agentName =
    stage.stage_id === "agent_1_candidate_processes" ||
    stage.stage_id === "candidate_repair"
      ? "agent_1"
      : stage.stage_id === "agent_3_blueprint" ||
          stage.stage_id === "blueprint_repair"
        ? "agent_3"
        : null;
  if (!agentName) {
    return null;
  }
  const mode = getRunAgentConfigValue(run, agentName, "mode");
  const targetedRepair =
    stage.stage_id === "candidate_repair" ||
    (stage.stage_id === "blueprint_repair" &&
      run.blueprint_repair_strategy === "hybrid");
  if (mode !== "llm" && !targetedRepair) {
    return null;
  }
  const provider = getRunAgentConfigValue(run, agentName, "provider");
  const model = getRunAgentConfigValue(run, agentName, "model");
  return [agentName.replace("_", " "), provider, model]
    .filter(
      (value): value is string =>
        typeof value === "string" && value.length > 0
    )
    .join(" / ");
}

function formatStageStatus(status: WorkflowStageProgress["status"]): string {
  return status.charAt(0).toUpperCase() + status.slice(1);
}
