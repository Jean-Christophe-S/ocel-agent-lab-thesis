import {
  createDraftFromDefaults,
  FALLBACK_WORKFLOW_DEFAULTS,
  type WorkflowRunDraft,
} from "./workflowRunConfiguration";

export const WORKFLOW_RUN_DRAFT_KEY = "ocel-lab.workflow-run-draft.v1";

// Explicitly keep form fields only: no run artifacts, credentials or LLM consent.
function formFields(value: unknown): Partial<WorkflowRunDraft> {
  if (!value || typeof value !== "object" || Array.isArray(value)) return {};
  const template = createDraftFromDefaults(FALLBACK_WORKFLOW_DEFAULTS, "");
  const fields: Record<string, string | boolean> = {};
  for (const [key, fallback] of Object.entries(template)) {
    const field = (value as Record<string, unknown>)[key];
    if (typeof field === typeof fallback) {
      fields[key] = field as string | boolean;
    }
  }
  if (!["", "mock", "llm"].includes(String(fields.agent1ModeOverride))) {
    delete fields.agent1ModeOverride;
  }
  if (!["", "mock", "deterministic", "llm"].includes(String(fields.agent3ModeOverride))) {
    delete fields.agent3ModeOverride;
  }
  if (!["deterministic_only", "hybrid"].includes(String(fields.blueprintRepairStrategy))) {
    delete fields.blueprintRepairStrategy;
  }
  if (!["strict", "preserve_local"].includes(String(fields.localClockPolicy))) {
    delete fields.localClockPolicy;
  }
  return fields as Partial<WorkflowRunDraft>;
}

export function loadWorkflowRunDraft(): Partial<WorkflowRunDraft> | null {
  try {
    const raw = window.sessionStorage.getItem(WORKFLOW_RUN_DRAFT_KEY);
    if (!raw) return null;
    const fields = formFields(JSON.parse(raw));
    return Object.keys(fields).length > 0 ? fields : null;
  } catch {
    // Restricted storage or a malformed cache must not block the laboratory.
    return null;
  }
}

export function saveWorkflowRunDraft(draft: WorkflowRunDraft): void {
  try {
    window.sessionStorage.setItem(WORKFLOW_RUN_DRAFT_KEY, JSON.stringify(formFields(draft)));
  } catch {
    // The form remains usable when browser storage is unavailable.
  }
}
