import type { WorkflowRunSummary } from "../types";
import { Modal } from "./ui/Modal";

interface DeleteRunDialogProps {
  error: string | null;
  isDeleting: boolean;
  onClose: () => void;
  onDelete: () => void;
  run: WorkflowRunSummary | null;
}

export function DeleteRunDialog({
  error,
  isDeleting,
  onClose,
  onDelete,
  run,
}: DeleteRunDialogProps) {
  return (
    <Modal isOpen={Boolean(run)} onClose={onClose} title="Delete run?">
      {run ? (
        <div className="dialog-form">
          <p className="dialog-context">
            This will delete the saved artifacts for this workflow run. This action
            cannot be undone.
          </p>
          <p className="delete-run-target">
            {run.display_name?.trim() || run.run_id}
          </p>
          {error ? <p className="dialog-error">{error}</p> : null}
          <div className="modal-footer inline-footer">
            <button
              className="secondary-button"
              disabled={isDeleting}
              onClick={onClose}
              type="button"
            >
              Cancel
            </button>
            <button
              className="danger-button"
              disabled={isDeleting}
              onClick={onDelete}
              type="button"
            >
              {isDeleting ? "Deleting" : "Delete"}
            </button>
          </div>
        </div>
      ) : null}
    </Modal>
  );
}
