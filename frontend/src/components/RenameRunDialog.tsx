import { useEffect, useState } from "react";

import type { WorkflowRunSummary } from "../types";
import { Modal } from "./ui/Modal";

interface RenameRunDialogProps {
  error: string | null;
  isSaving: boolean;
  onClose: () => void;
  onSave: (displayName: string) => void;
  run: WorkflowRunSummary | null;
}

export function RenameRunDialog({
  error,
  isSaving,
  onClose,
  onSave,
  run,
}: RenameRunDialogProps) {
  const [displayName, setDisplayName] = useState("");

  useEffect(() => {
    setDisplayName(run?.display_name?.trim() ?? "");
  }, [run]);

  const trimmedName = displayName.trim();

  return (
    <Modal isOpen={Boolean(run)} onClose={onClose} title="Rename run">
      {run ? (
        <form
          className="dialog-form"
          onSubmit={(event) => {
            event.preventDefault();
            if (trimmedName && !isSaving) {
              onSave(trimmedName);
            }
          }}
        >
          <p className="dialog-context">
            Current run: <strong>{run.display_name?.trim() || run.run_id}</strong>
          </p>
          <label>
            New display name
            <input
              autoFocus
              disabled={isSaving}
              onChange={(event) => setDisplayName(event.target.value)}
              placeholder={shortRunId(run.run_id)}
              value={displayName}
            />
          </label>
          {error ? <p className="dialog-error">{error}</p> : null}
          <div className="modal-footer inline-footer">
            <button
              className="secondary-button"
              disabled={isSaving}
              onClick={onClose}
              type="button"
            >
              Cancel
            </button>
            <button
              className="primary-button"
              disabled={!trimmedName || isSaving}
              type="submit"
            >
              {isSaving ? "Saving" : "Save"}
            </button>
          </div>
        </form>
      ) : null}
    </Modal>
  );
}

function shortRunId(runId: string): string {
  return runId.length > 18 ? `${runId.slice(0, 18)}...` : runId;
}
