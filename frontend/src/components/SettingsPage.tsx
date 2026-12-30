import { useMemo, useState } from "react";

import { useLLMSessionSettings } from "../llmSessionSettings";
import { providerKeyPresent, selectableModels } from "../llmModels";
import type { LLMModelCatalog, LLMModelCatalogEntry, LLMStatus } from "../types";
import { InfoTooltip } from "./ui/InfoTooltip";

const ENV_EXAMPLES =
  "XAI_API_KEY=your_xai_key_here\nOPENROUTER_API_KEY=your_openrouter_key_here";

export function SettingsPage() {
  const {
    agent1Model,
    agent1Provider,
    agent3Model,
    agent3Provider,
    catalogError,
    catalogLoading,
    externalLlmEnabled,
    openRouterCatalog,
    refreshOpenRouterCatalog,
    refreshStatus,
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
  } = useLLMSessionSettings();
  const [copyStatus, setCopyStatus] = useState<string | null>(null);
  const keyPresent = Boolean(
    status?.xai_api_key_present || status?.openrouter_api_key_present
  );
  const modelControlsDisabled = !externalLlmEnabled;

  async function copyExample() {
    try {
      await navigator.clipboard.writeText(ENV_EXAMPLES);
      setCopyStatus("Example copied.");
    } catch {
      setCopyStatus(`Copy unavailable. Use the examples shown below.`);
    }
  }

  return (
    <div className="content-stack settings-page">
      <header className="page-header">
        <div>
          <p className="eyebrow">Local runtime safeguards</p>
          <h2>Settings</h2>
          <p>Configure local LLM access and session preferences.</p>
        </div>
      </header>

      <section className="settings-section" aria-labelledby="external-llm-title">
        <div className="settings-section-heading">
          <div>
            <h3 id="external-llm-title">External LLM</h3>
            <p>
              The backend owns credentials; this browser only stores temporary
              usage preferences.
            </p>
          </div>
        </div>

        <div className="settings-card-grid">
          <article className="settings-card">
            <div className="settings-card-heading">
              <div className="setting-label-row">
                <h4>API access</h4>
                <InfoTooltip
                  id="api-key-safety-tooltip"
                  label="How is the API key protected?"
                  text="The API key is read only by the backend. It is never sent to or stored in the browser."
                />
              </div>
              <span
                aria-live="polite"
                className={`status-badge ${
                  statusError
                    ? "neutral"
                    : keyPresent
                      ? "success"
                      : "warning"
                }`}
              >
                {statusLoading
                  ? "Checking"
                  : statusError
                    ? "Status unavailable"
                    : keyPresent
                      ? "API key configured"
                      : "API key not configured"}
              </span>
            </div>

            {statusError ? (
              <p className="configuration-warning" role="alert">
                {statusError} This does not mean that a key is missing.
              </p>
            ) : null}

            <dl className="settings-details">
              <div>
                <dt>Provider</dt>
                <dd>{formatProvider(status?.default_provider)}</dd>
              </div>
              <div>
                <dt>xAI endpoint</dt>
                <dd>{status?.xai_base_url ?? "—"}</dd>
              </div>
              <div>
                <dt>xAI key</dt>
                <dd>{status?.xai_api_key_present ? "Configured" : "Missing"}</dd>
              </div>
              <div>
                <dt>OpenRouter endpoint</dt>
                <dd>{status?.openrouter_base_url ?? "—"}</dd>
              </div>
              <div>
                <dt>OpenRouter key</dt>
                <dd>
                  {status?.openrouter_api_key_present ? "Configured" : "Missing"}
                </dd>
              </div>
              <div>
                <dt>Default model</dt>
                <dd>{status?.default_model ?? "—"}</dd>
              </div>
              <div>
                <dt>.env location</dt>
                <dd>{status?.env_file ?? ".env"} in the repository root</dd>
              </div>
            </dl>

            {!statusLoading && !statusError && !keyPresent ? (
              <div className="env-instructions">
                <p>
                  Set at least one provider key in the repository-root .env file
                  and restart the backend.
                </p>
                <div className="copy-row">
                  <code className="multiline-code">{ENV_EXAMPLES}</code>
                  <button
                    className="secondary-button compact-button"
                    onClick={copyExample}
                    type="button"
                  >
                    Copy example
                  </button>
                </div>
                <p aria-live="polite" className="muted">
                  {copyStatus}
                </p>
              </div>
            ) : null}

            {status?.env_restart_required ? (
              <p className="settings-note">
                Restart required after changing .env.
              </p>
            ) : null}

            {status ? (
              <div className="configured-agent-settings">
                <h5>Configured agents</h5>
                <dl className="settings-details compact-details">
                  <AgentDetails label="Agent 1" agent={status.agent_1} />
                  <AgentDetails label="Agent 3" agent={status.agent_3} />
                  <div>
                    <dt>Available models</dt>
                    <dd>{status.available_models.join(", ")} (xAI)</dd>
                  </div>
                </dl>
              </div>
            ) : null}

            <p className="settings-note">
              {keyPresent
                ? "The key is available to the backend. Costs are only incurred when a workflow step actually calls the external LLM."
                : "This status check does not contact the provider and cannot create usage or cost."}
            </p>

            <button
              className="secondary-button"
              disabled={statusLoading}
              onClick={refreshStatus}
              type="button"
            >
              {statusLoading ? "Checking…" : "Refresh status"}
            </button>
          </article>

          <article className="settings-card">
            <div className="settings-card-heading">
              <h4>Session usage</h4>
              <InfoTooltip
                id="external-llm-session-tooltip"
                label="About the session safeguard"
                text="External LLM calls are made only when Agent 1 or Agent 3 is explicitly run in LLM mode. This switch prevents accidental LLM runs from this browser session, but it is not an authentication or security boundary."
              />
            </div>

            <div className="switch-setting">
              <div className="switch-setting-copy">
                <span className="setting-label" id="external-llm-label">
                  Enable external LLM use for this browser session
                </span>
                <p id="external-llm-helper">
                  This is a local usage safeguard. Enabling it does not call the
                  provider or create costs.
                </p>
              </div>
              <label className="switch-control">
                <span className="visually-hidden">
                  Enable external LLM use for this browser session
                </span>
                <input
                  aria-describedby="external-llm-helper"
                  aria-labelledby="external-llm-label"
                  checked={externalLlmEnabled}
                  disabled={!keyPresent || Boolean(statusError)}
                  onChange={(event) =>
                    setExternalLlmEnabled(event.target.checked)
                  }
                  type="checkbox"
                />
                <span className="switch-track" aria-hidden="true">
                  <span className="switch-thumb" />
                </span>
              </label>
            </div>

            {!keyPresent && !statusError && !statusLoading ? (
              <p className="configuration-warning" role="status">
                Add XAI_API_KEY or OPENROUTER_API_KEY to the repository-root
                .env file and restart the backend before external LLM use can be
                enabled.
              </p>
            ) : null}
            {!storageAvailable ? (
              <p className="configuration-warning" role="status">
                Session storage is unavailable. Settings work in memory for this
                page load but cannot survive a reload.
              </p>
            ) : null}

            <div className="model-settings">
              <h5>Model configuration</h5>
              <div className="switch-setting compact-switch">
                <div className="switch-setting-copy">
                  <span className="setting-label" id="same-model-label">
                    Use the same model for Agent 1 and Agent 3
                  </span>
                  <p id="same-model-helper">
                    Turn this off to select independent per-run models.
                  </p>
                </div>
                <label className="switch-control">
                  <span className="visually-hidden">
                    Use the same model for Agent 1 and Agent 3
                  </span>
                  <input
                    aria-describedby="same-model-helper"
                    aria-labelledby="same-model-label"
                    checked={sameModel}
                    disabled={modelControlsDisabled}
                    onChange={(event) => setSameModel(event.target.checked)}
                    type="checkbox"
                  />
                  <span className="switch-track" aria-hidden="true">
                    <span className="switch-thumb" />
                  </span>
                </label>
              </div>

              {sameModel ? (
                <div className="configuration-grid">
                  <ProviderPicker
                    disabled={modelControlsDisabled}
                    onChange={setAgent1Provider}
                    status={status}
                    value={agent1Provider}
                  />
                  <ModelPicker
                    catalog={openRouterCatalog}
                    catalogLoading={catalogLoading}
                    disabled={modelControlsDisabled}
                    label="Default model for this session"
                    onChange={setAgent1Model}
                    provider={agent1Provider}
                    status={status}
                    value={agent1Model}
                  />
                </div>
              ) : (
                <div className="configuration-grid">
                  <ProviderAndModelPicker
                    catalog={openRouterCatalog}
                    catalogLoading={catalogLoading}
                    disabled={modelControlsDisabled}
                    label="Agent 1"
                    model={agent1Model}
                    onModelChange={setAgent1Model}
                    onProviderChange={setAgent1Provider}
                    provider={agent1Provider}
                    status={status}
                  />
                  <ProviderAndModelPicker
                    catalog={openRouterCatalog}
                    catalogLoading={catalogLoading}
                    disabled={modelControlsDisabled}
                    label="Agent 3"
                    model={agent3Model}
                    onModelChange={setAgent3Model}
                    onProviderChange={setAgent3Provider}
                    provider={agent3Provider}
                    status={status}
                  />
                </div>
              )}
              {catalogError ? (
                <p className="configuration-warning" role="status">
                  {catalogError}
                  {openRouterCatalog?.stale
                    ? " Showing the last cached catalog."
                    : ""}
                </p>
              ) : null}
              {status?.openrouter_api_key_present ? (
                <button
                  className="secondary-button compact-button"
                  disabled={catalogLoading}
                  onClick={refreshOpenRouterCatalog}
                  type="button"
                >
                  {catalogLoading ? "Loading catalog…" : "Refresh OpenRouter catalog"}
                </button>
              ) : null}
              <p className="setting-helper" id="model-controls-helper">
                Disabled values are retained but are not used while external
                LLM use is off.
              </p>
            </div>

            <div className="settings-actions">
              <button
                className="secondary-button"
                disabled={!status}
                onClick={resetToBackendDefaults}
                type="button"
              >
                Reset to backend defaults
              </button>
              <span className="muted">
                No API call is made until you start a workflow with an LLM agent.
              </span>
            </div>
          </article>
        </div>
      </section>
    </div>
  );
}

interface AgentDetailsProps {
  label: string;
  agent: {
    mode: string;
    provider: string;
    model: string;
    temperature: number;
    max_tokens: number;
  };
}

function AgentDetails({ agent, label }: AgentDetailsProps) {
  return (
    <div>
      <dt>{label}</dt>
      <dd>
        {agent.model} · temperature {agent.temperature} · {agent.max_tokens} max
        tokens · configured mode {agent.mode}
      </dd>
    </div>
  );
}

interface ProviderPickerProps {
  disabled: boolean;
  onChange: (provider: string) => void;
  status: LLMStatus | null;
  value: string;
}

function ProviderPicker({
  disabled,
  onChange,
  status,
  value,
}: ProviderPickerProps) {
  return (
    <label className="setting-field">
      <span className="setting-label">Provider</span>
      <select
        disabled={disabled}
        onChange={(event) => onChange(event.target.value)}
        value={value}
      >
        {["xai", "openrouter"].map((provider) => (
          <option
            disabled={!providerKeyPresent(status, provider)}
            key={provider}
            value={provider}
          >
            {formatProvider(provider)}
            {providerKeyPresent(status, provider) ? "" : " — key missing"}
          </option>
        ))}
      </select>
    </label>
  );
}

interface ModelPickerProps {
  catalog: LLMModelCatalog | null;
  catalogLoading: boolean;
  disabled: boolean;
  label: string;
  onChange: (model: string) => void;
  provider: string;
  status: LLMStatus | null;
  value: string;
}

function ModelPicker({
  catalog,
  catalogLoading,
  disabled,
  label,
  onChange,
  provider,
  status,
  value,
}: ModelPickerProps) {
  const [query, setQuery] = useState("");
  const entries = useMemo(
    () => modelEntries(status, provider, catalog),
    [catalog, provider, status]
  );
  const visibleEntries = useMemo(() => {
    const normalized = query.trim().toLowerCase();
    if (!normalized) {
      return entries;
    }
    return entries.filter((entry) =>
      [entry.name, entry.id, entry.model_provider].some((candidate) =>
        candidate.toLowerCase().includes(normalized)
      )
    );
  }, [entries, query]);
  const selected = entries.find((entry) => entry.id === value);
  const unavailable = value && !selected;

  return (
    <div className="model-catalog-picker">
      <label className="setting-field">
        <span className="setting-label">Search {label}</span>
        <input
          disabled={disabled || provider !== "openrouter"}
          onChange={(event) => setQuery(event.target.value)}
          placeholder="Search by name, model ID or provider"
          type="search"
          value={query}
        />
      </label>
      <label className="setting-field">
        <span className="setting-label">{label}</span>
        <select
          disabled={disabled || catalogLoading || visibleEntries.length === 0}
          onChange={(event) => onChange(event.target.value)}
          value={value}
        >
          {unavailable ? (
            <option value={value}>{value} — no longer available</option>
          ) : null}
          {visibleEntries.map((entry) => (
            <option
              disabled={!entry.compatible}
              key={entry.id}
              value={entry.id}
            >
              {modelOptionLabel(entry)}
            </option>
          ))}
        </select>
      </label>
      {selected ? (
        <p className="setting-helper model-catalog-details">
          {selected.id} · provider {selected.model_provider} · context{" "}
          {formatContextLength(selected.context_length)} · input{" "}
          {formatPrice(selected.input_price_per_token)} · output{" "}
          {formatPrice(selected.output_price_per_token)}
          {!selected.compatible
            ? ` · unavailable: ${selected.incompatibility_reason}`
            : ""}
        </p>
      ) : null}
    </div>
  );
}

function ProviderAndModelPicker({
  catalog,
  catalogLoading,
  disabled,
  label,
  model,
  onModelChange,
  onProviderChange,
  provider,
  status,
}: {
  catalog: LLMModelCatalog | null;
  catalogLoading: boolean;
  disabled: boolean;
  label: string;
  model: string;
  onModelChange: (model: string) => void;
  onProviderChange: (provider: string) => void;
  provider: string;
  status: LLMStatus | null;
}) {
  return (
    <div className="provider-model-picker">
      <h6>{label}</h6>
      <ProviderPicker
        disabled={disabled}
        onChange={onProviderChange}
        status={status}
        value={provider}
      />
      <ModelPicker
        catalog={catalog}
        catalogLoading={catalogLoading}
        disabled={disabled}
        label={`${label} model`}
        onChange={onModelChange}
        provider={provider}
        status={status}
        value={model}
      />
    </div>
  );
}

function modelEntries(
  status: LLMStatus | null,
  provider: string,
  catalog: LLMModelCatalog | null
): LLMModelCatalogEntry[] {
  if (provider === "openrouter") {
    return catalog?.models ?? [];
  }
  return selectableModels(status, provider, catalog).map((id) => ({
    id,
    name: id,
    model_provider: "xAI",
    free: false,
    supported_parameters: [],
    input_modalities: ["text"],
    output_modalities: ["text"],
    compatible: true,
  }));
}

function modelOptionLabel(model: LLMModelCatalogEntry): string {
  const capability = model.compatible
    ? ""
    : ` — unavailable: ${model.incompatibility_reason ?? "incompatible"}`;
  const price = model.free
    ? "free"
    : `${formatPrice(model.input_price_per_token)} in / ${formatPrice(
        model.output_price_per_token
      )} out`;
  return `${model.name} — ${model.id} — ${model.model_provider} — ${price}${capability}`;
}

function formatContextLength(value?: number | null): string {
  return typeof value === "number" ? value.toLocaleString() : "unknown";
}

function formatPrice(value?: string | null): string {
  if (!value) {
    return "price unavailable";
  }
  const perMillion = Number(value) * 1_000_000;
  return Number.isFinite(perMillion)
    ? `$${perMillion.toFixed(4)}/M tokens`
    : "price unavailable";
}

function formatProvider(provider?: string): string {
  if (!provider) {
    return "—";
  }
  return provider.toLowerCase() === "xai" ? "xAI" : provider;
}
