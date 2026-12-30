import { describe, expect, it } from "vitest";

import { repairTerminationSummary } from "../repairOutcomeSummary";
import type { RepairAttempt } from "../types";

function attempt(overrides: Partial<RepairAttempt>): RepairAttempt {
  return {
    repair_iteration: 1,
    issue_ids: ["issue-1"],
    repair_target: "agent3_blueprint",
    changes_made: [],
    success: false,
    ...overrides,
  };
}

describe("repairTerminationSummary", () => {
  it("distinguishes an applied patch from remaining human review", () => {
    expect(
      repairTerminationSummary([
        attempt({
          patch_applied: true,
          trigger_issue_resolved: true,
          quality_gate_passed: true,
          stage_completed: false,
          human_review_required: true,
          termination_reason: "human_review_required",
        }),
      ])
    ).toBe(
      "1: patch applied, trigger resolved, quality gate passed, stage incomplete, human review required"
    );
  });

  it("keeps legacy termination reasons readable", () => {
    expect(
      repairTerminationSummary([
        attempt({ termination_reason: "operation_failed" }),
      ])
    ).toBe("1: operation_failed");
  });

  it("does not hide rejected or unresolved outcomes", () => {
    expect(
      repairTerminationSummary([
        attempt({
          patch_applied: true,
          trigger_issue_resolved: false,
          quality_gate_passed: false,
          stage_completed: false,
          human_review_required: true,
        }),
      ])
    ).toBe(
      "1: patch applied, trigger unresolved, quality gate rejected, stage incomplete, human review required"
    );
  });
});
