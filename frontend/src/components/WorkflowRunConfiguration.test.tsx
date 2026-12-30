// @vitest-environment jsdom
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

import {
  createDraftFromDefaults,
  FALLBACK_WORKFLOW_DEFAULTS,
} from "../workflowRunConfiguration";
import { WorkflowRunConfiguration } from "./WorkflowRunConfiguration";

describe("Process selection", () => {
  it.each([true, false])("shows the current manual selection setting (%s)", (manual) => {
    const defaults = FALLBACK_WORKFLOW_DEFAULTS;
    const draft = createDraftFromDefaults(defaults, "mock_order_to_cash");
    const markup = renderToStaticMarkup(
      <WorkflowRunConfiguration
        datasets={[{
          id: draft.datasetId,
          name: "Mock Order-to-Cash",
          description: "Test data",
          source_type: "sqlite",
          development_only: true,
          tags: [],
          availability: { available: true },
        }]}
        defaults={defaults}
        defaultsLoading={false}
        defaultsWarning={null}
        draft={{ ...draft, manualProcessSelection: manual }}
        llmStatus={null}
        llmStatusFailed={false}
        creatingRun={false}
        selectedRun={null}
        duplicateStatus={null}
        externalLlmEnabled={false}
        agent1Model="mock"
        agent1Provider="mock"
        agent3Model="mock"
        agent3Provider="mock"
        onChange={vi.fn()}
        onOpenSettings={vi.fn()}
        onReset={vi.fn()}
        onStart={vi.fn()}
        onUseSelectedRunSettings={vi.fn()}
      />
    );
    const form = document.createElement("div");
    form.innerHTML = markup;
    const toggle = form.querySelector<HTMLInputElement>("#manual-process-selection");
    expect(toggle?.checked).toBe(manual);
    expect(toggle?.disabled).toBe(false);
    expect(form.querySelector("#human-review")).toBeNull();
    expect(form.textContent).not.toContain("Coming soon");
  });
});
