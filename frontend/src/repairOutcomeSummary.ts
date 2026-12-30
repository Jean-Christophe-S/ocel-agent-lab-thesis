import type { RepairAttempt } from "./types";

export function repairTerminationSummary(
  attempts: RepairAttempt[] | undefined
): string | null {
  if (!attempts?.length) {
    return null;
  }
  return attempts
    .map((attempt) => {
      const outcomes = [
        attempt.patch_applied == null
          ? null
          : attempt.patch_applied
            ? "patch applied"
            : "patch not applied",
        attempt.trigger_issue_resolved == null
          ? null
          : attempt.trigger_issue_resolved
            ? "trigger resolved"
            : "trigger unresolved",
        attempt.quality_gate_passed == null
          ? null
          : attempt.quality_gate_passed
            ? "quality gate passed"
            : "quality gate rejected",
        attempt.stage_completed == null
          ? null
          : attempt.stage_completed
            ? "stage completed"
            : "stage incomplete",
        attempt.human_review_required === true ? "human review required" : null,
      ].filter(Boolean);
      const detail = outcomes.length
        ? outcomes.join(", ")
        : attempt.termination_reason ?? "outcome not recorded";
      return `${attempt.repair_iteration}: ${detail}`;
    })
    .join("; ");
}
