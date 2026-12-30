import type { WorkflowRunState, WorkflowStageStatus } from "../types";
import {
  formatProgressStageTitle,
  getPersistedProgressStages,
} from "../workflowProgress";

interface WorkflowStepperProps {
  run: WorkflowRunState | null;
}

export function WorkflowStepper({ run }: WorkflowStepperProps) {
  const steps = getPersistedProgressStages(run);

  return (
    <section className="panel">
      <div className="panel-heading">
        <h3>Workflow stepper</h3>
        <span className="muted">{run?.status ?? "no run"}</span>
      </div>
      {steps.length > 0 ? (
        <ol className="stepper">
          {steps.map((step, index) => (
            <li
              aria-current={
                step.status === "running" || step.status === "waiting"
                  ? "step"
                  : undefined
              }
              className={`step ${stepClass(step.status)}`}
              key={step.stage_id}
            >
              <span className="step-index" aria-hidden="true">
                {index + 1}
              </span>
              <span className="step-copy">
                <strong>{formatProgressStageTitle(step)}</strong>
                <small>{step.description ?? formatStepState(step.status)}</small>
              </span>
            </li>
          ))}
        </ol>
      ) : (
        <p className="empty-state">No persisted workflow progress is available.</p>
      )}
    </section>
  );
}

function stepClass(status: WorkflowStageStatus): string {
  return status === "running" || status === "waiting" ? "active" : status;
}

function formatStepState(state: WorkflowStageStatus): string {
  return state.charAt(0).toUpperCase() + state.slice(1);
}
