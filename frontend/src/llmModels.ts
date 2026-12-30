import type { LLMModelCatalog, LLMStatus } from "./types";

export function selectableModels(
  status: LLMStatus | null,
  provider = "xai",
  openRouterCatalog: LLMModelCatalog | null = null
): string[] {
  if (provider === "openrouter") {
    return (
      openRouterCatalog?.models
        .filter((model) => model.compatible)
        .map((model) => model.id) ?? []
    );
  }
  return status?.available_models ?? [];
}

export function isSelectableModel(
  status: LLMStatus | null,
  model: string,
  provider = "xai",
  openRouterCatalog: LLMModelCatalog | null = null
): boolean {
  return selectableModels(status, provider, openRouterCatalog).includes(model);
}


export function providerKeyPresent(
  status: LLMStatus | null,
  provider: string
): boolean {
  if (provider === "openrouter") {
    return Boolean(status?.openrouter_api_key_present);
  }
  if (provider === "xai") {
    return Boolean(status?.xai_api_key_present);
  }
  return provider === "mock";
}
