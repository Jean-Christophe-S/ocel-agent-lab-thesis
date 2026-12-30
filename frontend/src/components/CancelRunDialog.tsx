import type { WorkflowRunState, WorkflowRunSummary } from "../types";
import { Modal } from "./ui/Modal";

export type CancelRunTarget = Pick<
  WorkflowRunState | WorkflowRunSummary,
  "run_id" | "display_name" | "current_step"
>;

interface CancelRunDialogProps {
  error: string | null;
  isCancelling: boolean;
  onCancel: () => void;
  onClose: () => void;
  run: CancelRunTarget | null;
}

export function CancelRunDialog({
  error,
  isCancelling,
  onCancel,
  onClose,
  run,
}: CancelRunDialogProps) {
  return (
    <Modal
      closeOnBackdrop={!isCancelling}
      isOpen={Boolean(run)}
      onClose={isCancelling ? noop : onClose}
      title="Cancel workflow run?"
    >
      {run ? (
        <div className="dialog-form">
          <p className="dialog-context">
            The current stage will be stopped at the next safe checkpoint. A
            provider request that is already in flight may finish, but no later
            workflow stage will run.
          </p>
          <p className="cancel-run-target">
            <strong>{run.display_name?.trim() || run.run_id}</strong>
            <span>Current stage: {run.current_step}</span>
          </p>
          {error ? <p className="dialog-error">{error}</p> : null}
          <div className="modal-footer inline-footer">
            <button
              className="secondary-button"
              disabled={isCancelling}
              onClick={onClose}
              type="button"
            >
              Keep running
            </button>
            <button
              className="danger-button"
              disabled={isCancelling}
              onClick={onCancel}
              type="button"
            >
              {isCancelling ? "Cancelling" : "Yes, cancel run"}
            </button>
          </div>
        </div>
      ) : null}
    </Modal>
  );
}

function noop() {
  return undefined;
}
