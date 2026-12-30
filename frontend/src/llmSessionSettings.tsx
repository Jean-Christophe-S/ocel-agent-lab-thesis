import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from "react";

import { getLLMModels, getLLMStatus } from "./api";
import { isSelectableModel, providerKeyPresent, selectableModels } from "./llmModels";
import type { LLMModelCatalog, LLMStatus } from "./types";

const STORAGE_KEY = "ocel-agent-lab:llm-session-settings";

interface StoredLLMSettings {
  externalLlmEnabled: boolean;
  sameModel: boolean;
  agent1Provider: string;
  agent3Provider: string;
  agent1Model: string;
  agent3Model: string;
}

interface LLMSessionSettingsValue {
  status: LLMStatus | null;
  statusLoading: boolean;
  statusError: string | null;
  openRouterCatalog: LLMModelCatalog | null;
  catalogLoading: boolean;
  catalogError: string | null;
  externalLlmEnabled: boolean;
  sameModel: boolean;
  agent1Provider: string;
  agent3Provider: string;
  agent1Model: string;
  agent3Model: string;
  storageAvailable: boolean;
  setExternalLlmEnabled: (enabled: boolean) => void;
  setSameModel: (same: boolean) => void;
  setAgent1Provider: (provider: string) => void;
  setAgent3Provider: (provider: string) => void;
  setAgent1Model: (model: string) => void;
  setAgent3Model: (model: string) => void;
  refreshStatus: () => void;
  refreshOpenRouterCatalog: () => void;
  resetToBackendDefaults: () => void;
}

const LLMSessionSettingsContext =
  createContext<LLMSessionSettingsValue | null>(null);

export function LLMSessionSettingsProvider({
  children,
}: {
  children: ReactNode;
}) {
  const initialStored = useMemo(readStoredSettings, []);
  const [status, setStatus] = useState<LLMStatus | null>(null);
  const [statusLoading, setStatusLoading] = useState(true);
  const [statusError, setStatusError] = useState<string | null>(null);
  const [openRouterCatalog, setOpenRouterCatalog] =
    useState<LLMModelCatalog | null>(null);
  const [catalogLoading, setCatalogLoading] = useState(false);
  const [catalogError, setCatalogError] = useState<string | null>(null);
  const [catalogRefreshVersion, setCatalogRefreshVersion] = useState(0);
  const [refreshVersion, setRefreshVersion] = useState(0);
  const [storageAvailable, setStorageAvailable] = useState(
    initialStored.storageAvailable
  );
  const [externalLlmEnabledState, setExternalLlmEnabledState] = useState(
    initialStored.value?.externalLlmEnabled ?? false
  );
  const [sameModel, setSameModelState] = useState(
    initialStored.value?.sameModel ?? true
  );
  const [agent1Provider, setAgent1ProviderState] = useState(
    initialStored.value?.agent1Provider ?? ""
  );
  const [agent3Provider, setAgent3ProviderState] = useState(
    initialStored.value?.agent3Provider ?? ""
  );
  const [agent1Model, setAgent1ModelState] = useState(
    initialStored.value?.agent1Model ?? ""
  );
  const [agent3Model, setAgent3ModelState] = useState(
    initialStored.value?.agent3Model ?? ""
  );

  useEffect(() => {
    let cancelled = false;
    setStatusLoading(true);
    getLLMStatus()
      .then((nextStatus) => {
        if (cancelled) {
          return;
        }
        setStatus(nextStatus);
        setStatusError(null);
        setAgent1ProviderState((current) =>
          (nextStatus.supported_providers ?? ["xai"]).includes(current)
            ? current
            : nextStatus.agent_1.provider
        );
        setAgent3ProviderState((current) =>
          (nextStatus.supported_providers ?? ["xai"]).includes(current)
            ? current
            : nextStatus.agent_3.provider
        );
        setAgent1ModelState((current) =>
          current
            ? current
            : nextStatus.agent_1.model
        );
        setAgent3ModelState((current) =>
          current
            ? current
            : nextStatus.agent_3.model
        );
        if (
          !nextStatus.xai_api_key_present &&
          !nextStatus.openrouter_api_key_present
        ) {
          setExternalLlmEnabledState(false);
        }
      })
      .catch(() => {
        if (!cancelled) {
          setStatus(null);
          setStatusError("Unable to load backend LLM status.");
          setExternalLlmEnabledState(false);
        }
      })
      .finally(() => {
        if (!cancelled) {
          setStatusLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [refreshVersion]);

  useEffect(() => {
    if (!status?.openrouter_api_key_present) {
      setOpenRouterCatalog(null);
      setCatalogError(null);
      return;
    }
    let cancelled = false;
    setCatalogLoading(true);
    getLLMModels("openrouter", catalogRefreshVersion > 0)
      .then((catalog) => {
        if (!cancelled) {
          setOpenRouterCatalog(catalog);
          setCatalogError(catalog.error ?? null);
        }
      })
      .catch((error: unknown) => {
        if (!cancelled) {
          setCatalogError(
            error instanceof Error
              ? error.message
              : "Unable to load the OpenRouter model catalog."
          );
        }
      })
      .finally(() => {
        if (!cancelled) {
          setCatalogLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [catalogRefreshVersion, status?.openrouter_api_key_present]);

  useEffect(() => {
    const result = writeStoredSettings({
      externalLlmEnabled: externalLlmEnabledState,
      sameModel,
      agent1Provider,
      agent3Provider,
      agent1Model,
      agent3Model,
    });
    setStorageAvailable(result);
  }, [
    agent1Model,
    agent1Provider,
    agent3Model,
    agent3Provider,
    externalLlmEnabledState,
    sameModel,
  ]);

  useEffect(() => {
    if (
      sameModel &&
      agent1Model &&
      (agent3Model !== agent1Model || agent3Provider !== agent1Provider)
    ) {
      setAgent3ProviderState(agent1Provider);
      setAgent3ModelState(agent1Model);
    }
  }, [agent1Model, agent1Provider, agent3Model, agent3Provider, sameModel]);

  useEffect(() => {
    if (!openRouterCatalog) {
      return;
    }
    const first = selectableModels(status, "openrouter", openRouterCatalog)[0];
    if (!first) {
      return;
    }
    if (
      agent1Provider === "openrouter" &&
      !isSelectableModel(status, agent1Model, "openrouter", openRouterCatalog)
    ) {
      setAgent1ModelState(first);
    }
    if (
      agent3Provider === "openrouter" &&
      !isSelectableModel(status, agent3Model, "openrouter", openRouterCatalog)
    ) {
      setAgent3ModelState(first);
    }
  }, [
    agent1Model,
    agent1Provider,
    agent3Model,
    agent3Provider,
    openRouterCatalog,
    status,
  ]);

  const setExternalLlmEnabled = useCallback(
    (enabled: boolean) => {
      setExternalLlmEnabledState(
        enabled &&
          (providerKeyPresent(status, agent1Provider) ||
            providerKeyPresent(status, agent3Provider))
      );
    },
    [agent1Provider, agent3Provider, status]
  );

  const setSameModel = useCallback((same: boolean) => {
    setSameModelState(same);
    if (same) {
      setAgent3ProviderState(agent1Provider);
      setAgent3ModelState(agent1Model);
    }
  }, [agent1Model, agent1Provider]);

  const setAgent1Provider = useCallback(
    (provider: string) => {
      if (!(status?.supported_providers ?? ["xai"]).includes(provider)) {
        return;
      }
      setAgent1ProviderState(provider);
      const first = selectableModels(status, provider, openRouterCatalog)[0];
      if (first) {
        setAgent1ModelState(first);
      }
      if (sameModel) {
        setAgent3ProviderState(provider);
        if (first) {
          setAgent3ModelState(first);
        }
      }
    },
    [openRouterCatalog, sameModel, status]
  );

  const setAgent3Provider = useCallback(
    (provider: string) => {
      if (!(status?.supported_providers ?? ["xai"]).includes(provider)) {
        return;
      }
      setAgent3ProviderState(provider);
      const first = selectableModels(status, provider, openRouterCatalog)[0];
      if (first) {
        setAgent3ModelState(first);
      }
    },
    [openRouterCatalog, status]
  );

  const setAgent1Model = useCallback(
    (model: string) => {
      if (!isSelectableModel(status, model, agent1Provider, openRouterCatalog)) {
        return;
      }
      setAgent1ModelState(model);
      if (sameModel) {
        setAgent3ModelState(model);
      }
    },
    [agent1Provider, openRouterCatalog, sameModel, status]
  );

  const setAgent3Model = useCallback(
    (model: string) => {
      if (!isSelectableModel(status, model, agent3Provider, openRouterCatalog)) {
        return;
      }
      setAgent3ModelState(model);
    },
    [agent3Provider, openRouterCatalog, status]
  );

  const resetToBackendDefaults = useCallback(() => {
    if (!status) {
      return;
    }
    setSameModelState(
      status.agent_1.model === status.agent_3.model &&
        status.agent_1.provider === status.agent_3.provider
    );
    setAgent1ProviderState(status.agent_1.provider);
    setAgent3ProviderState(status.agent_3.provider);
    setAgent1ModelState(status.agent_1.model);
    setAgent3ModelState(status.agent_3.model);
  }, [status]);

  const externalLlmEnabled =
    externalLlmEnabledState &&
    (providerKeyPresent(status, agent1Provider) ||
      providerKeyPresent(status, agent3Provider));

  const value = useMemo<LLMSessionSettingsValue>(
    () => ({
      status,
      statusLoading,
      statusError,
      openRouterCatalog,
      catalogLoading,
      catalogError,
      externalLlmEnabled,
      sameModel,
      agent1Provider,
      agent3Provider,
      agent1Model,
      agent3Model,
      storageAvailable,
      setExternalLlmEnabled,
      setSameModel,
      setAgent1Provider,
      setAgent3Provider,
      setAgent1Model,
      setAgent3Model,
      refreshStatus: () => setRefreshVersion((current) => current + 1),
      refreshOpenRouterCatalog: () =>
        setCatalogRefreshVersion((current) => current + 1),
      resetToBackendDefaults,
    }),
    [
      agent1Model,
      agent1Provider,
      agent3Model,
      agent3Provider,
      catalogError,
      catalogLoading,
      externalLlmEnabled,
      resetToBackendDefaults,
      sameModel,
      setAgent1Model,
      setAgent1Provider,
      setAgent3Model,
      setAgent3Provider,
      setExternalLlmEnabled,
      setSameModel,
      status,
      statusError,
      statusLoading,
      storageAvailable,
      openRouterCatalog,
    ]
  );

  return (
    <LLMSessionSettingsContext.Provider value={value}>
      {children}
    </LLMSessionSettingsContext.Provider>
  );
}

// The hook intentionally shares this module with its provider so they cannot
// drift into separate context instances.
// eslint-disable-next-line react-refresh/only-export-components
export function useLLMSessionSettings(): LLMSessionSettingsValue {
  const value = useContext(LLMSessionSettingsContext);
  if (!value) {
    throw new Error(
      "useLLMSessionSettings must be used inside LLMSessionSettingsProvider"
    );
  }
  return value;
}

function readStoredSettings(): {
  value: StoredLLMSettings | null;
  storageAvailable: boolean;
} {
  try {
    const raw = window.sessionStorage.getItem(STORAGE_KEY);
    if (!raw) {
      return { value: null, storageAvailable: true };
    }
    const value = JSON.parse(raw) as Partial<StoredLLMSettings>;
    if (
      typeof value.externalLlmEnabled !== "boolean" ||
      typeof value.sameModel !== "boolean" ||
      typeof value.agent1Model !== "string" ||
      typeof value.agent3Model !== "string"
    ) {
      return { value: null, storageAvailable: true };
    }
    return {
      value: {
        externalLlmEnabled: value.externalLlmEnabled,
        sameModel: value.sameModel,
        agent1Provider:
          typeof value.agent1Provider === "string" ? value.agent1Provider : "",
        agent3Provider:
          typeof value.agent3Provider === "string" ? value.agent3Provider : "",
        agent1Model: value.agent1Model,
        agent3Model: value.agent3Model,
      },
      storageAvailable: true,
    };
  } catch {
    return { value: null, storageAvailable: false };
  }
}

function writeStoredSettings(settings: StoredLLMSettings): boolean {
  try {
    window.sessionStorage.setItem(STORAGE_KEY, JSON.stringify(settings));
    return true;
  } catch {
    return false;
  }
}
