import { describe, expect, it } from "vitest";

import {
  buildWorkflowRunRequest,
  createDraftFromDefaults,
  FALLBACK_WORKFLOW_DEFAULTS,
  validateWorkflowRunDraft,
} from "./workflowRunConfiguration";

describe("external dataset workflow configuration", () => {
  it("keeps strict defaults and explicitly transports local-clock serialization", () => {
    const draft = createDraftFromDefaults(FALLBACK_WORKFLOW_DEFAULTS, "mock_order_to_cash");
    expect(buildWorkflowRunRequest(draft, FALLBACK_WORKFLOW_DEFAULTS).local_clock_policy).toBe("strict");
    draft.localClockPolicy = "preserve_local";
    expect(buildWorkflowRunRequest(draft, FALLBACK_WORKFLOW_DEFAULTS).local_clock_policy).toBe("preserve_local");
    expect(createDraftFromDefaults({ ...FALLBACK_WORKFLOW_DEFAULTS, local_clock_policy: "preserve_local" }, "forgeflow").localClockPolicy).toBe("preserve_local");
  });
  it("transfers the selected ForgeFlow ID and configured sample limit", () => {
    const draft = createDraftFromDefaults(
      FALLBACK_WORKFLOW_DEFAULTS,
      "forgeflow"
    );
    draft.sampleLimitInput = "3";

    const request = buildWorkflowRunRequest(
      draft,
      FALLBACK_WORKFLOW_DEFAULTS
    );

    expect(request.dataset_id).toBe("forgeflow");
    expect(request.sample_limit).toBe(3);
  });

  it("blocks ForgeFlow when the API marks it unavailable", () => {
    const draft = createDraftFromDefaults(
      FALLBACK_WORKFLOW_DEFAULTS,
      "forgeflow"
    );

    expect(
      validateWorkflowRunDraft(
        draft,
        FALLBACK_WORKFLOW_DEFAULTS,
        ["mock_order_to_cash"]
    ).datasetId
    ).toBe("Choose an available dataset before starting the run.");
  });

  it("transports the exact bounded evidence feature flags", () => {
    const draft = createDraftFromDefaults(
      FALLBACK_WORKFLOW_DEFAULTS,
      "mock_order_to_cash"
    );
    draft.enableEvidence = true;
    draft.enableEnhancedProfiling = true;
    draft.enableAdaptiveEvidence = true;
    draft.enableSqlPreview = true;

    const request = buildWorkflowRunRequest(
      draft,
      FALLBACK_WORKFLOW_DEFAULTS
    );

    expect(request.enable_evidence).toBe(true);
    expect(request.enable_enhanced_profiling).toBe(true);
    expect(request.enable_adaptive_evidence).toBe(true);
    expect(request.enable_sql_preview).toBe(true);
  });
});
