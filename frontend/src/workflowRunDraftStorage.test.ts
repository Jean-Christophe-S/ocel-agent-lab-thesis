// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from "vitest";
import { createDraftFromDefaults, FALLBACK_WORKFLOW_DEFAULTS } from "./workflowRunConfiguration";
import { loadWorkflowRunDraft, saveWorkflowRunDraft, WORKFLOW_RUN_DRAFT_KEY } from "./workflowRunDraftStorage";

describe("workflow run draft session cache", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    sessionStorage.clear();
  });

  it("keeps configuration fields and drops secrets and unsupported values", () => {
    const draft = createDraftFromDefaults(FALLBACK_WORKFLOW_DEFAULTS, "forgeflow");
    saveWorkflowRunDraft({ ...draft, enableEvidence: true, apiKey: "must-not-be-stored" } as typeof draft);
    expect(loadWorkflowRunDraft()).toEqual({ ...draft, enableEvidence: true });
    expect(sessionStorage.getItem(WORKFLOW_RUN_DRAFT_KEY)).not.toContain("must-not-be-stored");
    sessionStorage.setItem(WORKFLOW_RUN_DRAFT_KEY, JSON.stringify({
      agent1ModeOverride: "unknown", enableEvidence: "true", sampleLimitInput: "not yet valid",
    }));
    expect(loadWorkflowRunDraft()).toEqual({ sampleLimitInput: "not yet valid" });
  });

  it("falls back for missing, malformed or unavailable storage", () => {
    expect(loadWorkflowRunDraft()).toBeNull();
    sessionStorage.setItem(WORKFLOW_RUN_DRAFT_KEY, "not JSON");
    expect(loadWorkflowRunDraft()).toBeNull();
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => { throw new Error("blocked"); });
    expect(loadWorkflowRunDraft()).toBeNull();
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => { throw new Error("blocked"); });
    expect(() => saveWorkflowRunDraft(createDraftFromDefaults(FALLBACK_WORKFLOW_DEFAULTS, "test"))).not.toThrow();
  });

  it("persists the explicit clock policy across tabs and rejects unsupported cached policies", () => {
    const draft = createDraftFromDefaults(FALLBACK_WORKFLOW_DEFAULTS, "forgeflow");
    saveWorkflowRunDraft({ ...draft, localClockPolicy: "preserve_local" });
    expect(loadWorkflowRunDraft()?.localClockPolicy).toBe("preserve_local");
    sessionStorage.setItem(WORKFLOW_RUN_DRAFT_KEY, JSON.stringify({ localClockPolicy: "guess_utc", datasetId: "forgeflow" }));
    expect(loadWorkflowRunDraft()).toEqual({ datasetId: "forgeflow" });
  });
});
