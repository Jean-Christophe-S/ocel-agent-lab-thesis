import { describe, expect, it } from "vitest";

import {
  isSelectableModel,
  providerKeyPresent,
  selectableModels,
} from "./llmModels";
import type { LLMModelCatalog, LLMStatus } from "./types";
import {
  buildWorkflowRunRequest,
  createDraftFromDefaults,
  FALLBACK_WORKFLOW_DEFAULTS,
} from "./workflowRunConfiguration";

const status: LLMStatus = {
  default_provider: "xai",
  default_model: "grok-4.6",
  available_models: ["grok-4.6", "grok-4.5"],
  agent_1: {
    mode: "mock",
    provider: "xai",
    model: "grok-4.6",
    temperature: 0,
    max_tokens: 250000,
  },
  agent_3: {
    mode: "deterministic",
    provider: "xai",
    model: "grok-4.6",
    temperature: 0,
    max_tokens: 250000,
  },
  xai_api_key_present: true,
  xai_base_url: "https://api.x.ai/v1",
  openrouter_api_key_present: true,
  openrouter_base_url: "https://openrouter.ai/api/v1",
  supported_providers: ["mock", "xai", "openrouter"],
  env_file: ".env",
  env_restart_required: true,
};

const catalog: LLMModelCatalog = {
  provider: "openrouter",
  source: "models/user",
  stale: false,
  key_present: true,
  models: [
    {
      id: "anthropic/claude-test:free",
      name: "Claude Test",
      model_provider: "anthropic",
      context_length: 200000,
      input_price_per_token: "0",
      output_price_per_token: "0",
      free: true,
      supported_parameters: ["response_format"],
      input_modalities: ["text"],
      output_modalities: ["text"],
      compatible: true,
    },
    {
      id: "image/model-only",
      name: "Image only",
      model_provider: "image",
      free: false,
      supported_parameters: [],
      input_modalities: ["text"],
      output_modalities: ["image"],
      compatible: false,
      incompatibility_reason: "Agent responses require text output.",
    },
  ],
};

describe("OpenRouter model selection", () => {
  it("keeps full model IDs and disables incompatible catalog entries", () => {
    expect(selectableModels(status, "openrouter", catalog)).toEqual([
      "anthropic/claude-test:free",
    ]);
    expect(
      isSelectableModel(
        status,
        "image/model-only",
        "openrouter",
        catalog
      )
    ).toBe(false);
  });

  it("reports provider-specific backend key state", () => {
    expect(providerKeyPresent(status, "xai")).toBe(true);
    expect(providerKeyPresent(status, "openrouter")).toBe(true);
    expect(
      providerKeyPresent({ ...status, openrouter_api_key_present: false }, "openrouter")
    ).toBe(false);
  });

  it("transports provider and exact OpenRouter model per agent", () => {
    const draft = createDraftFromDefaults(
      FALLBACK_WORKFLOW_DEFAULTS,
      "pilot_order_to_cash"
    );
    draft.agent1ModeOverride = "llm";
    draft.agent3ModeOverride = "llm";
    const request = buildWorkflowRunRequest(draft, FALLBACK_WORKFLOW_DEFAULTS, {
      agent1Provider: "openrouter",
      agent3Provider: "openrouter",
      agent1Model: "anthropic/claude-test:free",
      agent3Model: "openai/gpt-test:alias",
    });
    expect(request.agent_1_provider).toBe("openrouter");
    expect(request.agent_3_provider).toBe("openrouter");
    expect(request.agent_1_model).toBe("anthropic/claude-test:free");
    expect(request.agent_3_model).toBe("openai/gpt-test:alias");
  });
});
