import type { FormEvent, ReactNode } from "react";

import type {
  Agent1Mode,
  Agent3Mode,
  DatasetSummary,
  LLMStatus,
  WorkflowDefaults,
  WorkflowRunState,
} from "../types";
import {
  formatMode,
  getConfigurationBlockers,
  getEffectiveAgent1Mode,
  getEffectiveAgent3Mode,
  validateWorkflowRunDraft,
  type WorkflowRunDraft,
} from "../workflowRunConfiguration";
import { InfoTooltip } from "./ui/InfoTooltip";

interface WorkflowRunConfigurationProps {
  datasets: DatasetSummary[];
  defaults: WorkflowDefaults;
  defaultsLoading: boolean;
  defaultsWarning: string | null;
  draft: WorkflowRunDraft;
  llmStatus: LLMStatus | null;
  llmStatusFailed: boolean;
  creatingRun: boolean;
  selectedRun: WorkflowRunState | null;
  duplicateStatus: string | null;
  externalLlmEnabled: boolean;
  agent1Model: string;
  agent1Provider: string;
  agent3Model: string;
  agent3Provider: string;
  onChange: (patch: Partial<WorkflowRunDraft>) => void;
  onOpenSettings: () => void;
  onReset: () => void;
  onStart: () => void;
  onUseSelectedRunSettings: () => void;
}

const SAMPLE_ROWS_TOOLTIP =
  "Sample rows provide value-level context to the workflow in addition to " +
  "table names, columns and foreign keys. Higher values expose more context " +
  "but create larger inputs.";

const AGENT_1_TOOLTIP =
  "Mock uses the deterministic benchmark implementation. LLM calls the " +
  "configured language model and records the prompt, response and trace artifacts.";

const MANUAL_SELECTION_TOOLTIP =
  "When enabled, the run pauses after Agent 1. You select one of that run's " +
  "generated candidates, and Agent 2 records the manual selection and " +
  "justification. When disabled, Agent 2 selects automatically.";

const AGENT_3_TOOLTIP =
  "Deterministic uses the benchmark blueprint generator. Mock uses the non-LLM " +
  "test path. LLM creates a structured blueprint from the schema and selected " +
  "process. Agent 3 does not generate executable SQL.";

const CANDIDATE_REPAIR_TOOLTIP =
  "Targeted candidate repair uses validator evidence to request an additive " +
  "structured patch from the configured Agent 1 model. It never regenerates " +
  "the full candidate list and can create an external provider call.";

const BLUEPRINT_REPAIR_TOOLTIP =
  "The bounded loop applies supported deterministic Blueprint patches first. " +
  "Hybrid mode may request one evidence-focused structured patch from the " +
  "configured Agent 3 model. Agent 4 consumes only the validated final Blueprint.";

const REPAIR_ATTEMPTS_TOOLTIP =
  "Maximum number of bounded repair-and-revalidation attempts for this stage.";

const POST_SQL_REPAIR_TOOLTIP =
  "Complete materialized rows are validated after deterministic SQL execution. " +
  "Supported execution evidence may route a repair back to the Blueprint and " +
  "then deterministically regenerate SQL. Agent 4 never becomes an LLM.";

const EVIDENCE_TOOLTIP =
  "Enables the bounded deterministic evidence service. Agents never submit " +
  "free-form SQL; typed needs are compiled into allowlisted probes with hard budgets.";

const ENHANCED_PROFILING_TOOLTIP =
  "Runs candidate-relevant Tier-1 profiling after the initial Agent 1 proposal. " +
  "It does not profile every schema column.";

const ADAPTIVE_EVIDENCE_TOOLTIP =
  "Collects additional source evidence within the configured limits for unresolved " +
  "questions. Provider calls follow the selected Agent 1 and Agent 3 modes.";

const SQL_PREVIEW_TOOLTIP =
  "Runs provider-free row preview and aggregate diagnostics after deterministic " +
  "Agent 4 compilation. Full materialization and validation remain mandatory.";

const AGENT_4_TOOLTIP =
  'Agent 4 translates the final Extraction Blueprint into SQL deterministically. ' +
  "It has no LLM provider, model selection, or alternative execution path.";

const INTERMEDIATE_TABLES = [
  "events",
  "objects",
  "event_object_relations",
  "object_object_relations",
  "event_attributes",
  "object_attributes",
];

export function WorkflowRunConfiguration({
  creatingRun,
  datasets,
  defaults,
  defaultsLoading,
  defaultsWarning,
  draft,
  duplicateStatus,
  externalLlmEnabled,
  agent1Model,
  agent1Provider,
  agent3Model,
  agent3Provider,
  llmStatus,
  llmStatusFailed,
  onChange,
  onOpenSettings,
  onReset,
  onStart,
  onUseSelectedRunSettings,
  selectedRun,
}: WorkflowRunConfigurationProps) {
  const datasetIds = datasets
    .filter((dataset) => dataset.availability.available)
    .map((dataset) => dataset.id);
  const selectedDataset = datasets.find(
    (dataset) => dataset.id === draft.datasetId
  );
  const fieldErrors = validateWorkflowRunDraft(draft, defaults, datasetIds);
  const blockers = getConfigurationBlockers(
    draft,
    defaults,
    llmStatus,
    llmStatusFailed,
    datasetIds,
    externalLlmEnabled,
    { agent1Provider, agent3Provider }
  );
  const effectiveAgent1Mode = getEffectiveAgent1Mode(draft, defaults);
  const effectiveAgent3Mode = getEffectiveAgent3Mode(draft, defaults);
  const repairAttempts =
    draft.maxRepairAttemptsInput.trim() === ""
      ? Number.NaN
      : Number(draft.maxRepairAttemptsInput);
  const candidateRepairAttempts = Number(
    draft.maxCandidateRepairAttemptsInput
  );
  const postSqlRepairAttempts = Number(draft.maxPostSqlRepairAttemptsInput);
  const startDisabled =
    defaultsLoading || creatingRun || blockers.length > 0;

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!startDisabled) {
      onStart();
    }
  }

  return (
    <section className="panel workflow-configuration-panel">
      <div className="panel-heading workflow-configuration-heading">
        <div>
          <p className="eyebrow">New workflow run</p>
          <h3>Configure the extraction workflow</h3>
        </div>
        <span className="muted">Defaults come from the running backend</span>
      </div>

      {defaultsLoading ? (
        <p className="configuration-notice" role="status">
          Loading workflow defaults…
        </p>
      ) : null}
      {defaultsWarning ? (
        <p className="configuration-warning" role="status">
          {defaultsWarning}
        </p>
      ) : null}

      <form className="workflow-configuration-form" onSubmit={submit}>
        <ConfigurationSection
          description="Choose the relational source and how much value-level schema context to inspect."
          number="1"
          title="Data input"
        >
          <div className="configuration-grid">
            <SettingField
              error={fieldErrors.datasetId}
              helper="Relational source used for schema inspection and extraction."
              id="workflow-dataset"
              label="Dataset"
            >
              <select
                aria-describedby={describedBy(
                  "workflow-dataset-helper",
                  fieldErrors.datasetId && "workflow-dataset-error"
                )}
                id="workflow-dataset"
                onChange={(event) =>
                  onChange({ datasetId: event.target.value })
                }
                value={draft.datasetId}
              >
                {datasets.length === 0 ? (
                  <option value="">No datasets available</option>
                ) : null}
                {datasets.map((dataset) => (
                  <option
                    disabled={!dataset.availability.available}
                    key={dataset.id}
                    value={dataset.id}
                  >
                    {dataset.name}
                    {dataset.availability.available ? "" : " (unavailable)"}
                  </option>
                ))}
              </select>
              {selectedDataset ? (
                <div className="dataset-setting-context">
                  <p>{selectedDataset.description}</p>
                  {!selectedDataset.availability.available &&
                  selectedDataset.availability.reason ? (
                    <p className="configuration-warning" role="status">
                      {selectedDataset.availability.reason}
                    </p>
                  ) : null}
                  <div className="tag-row" aria-label="Dataset attributes">
                    {selectedDataset.development_only ? (
                      <span className="tag warning">Development only</span>
                    ) : null}
                    {selectedDataset.tags.map((tag) => (
                      <span className="tag" key={tag}>
                        {tag}
                      </span>
                    ))}
                  </div>
                </div>
              ) : null}
            </SettingField>

            <SettingField
              error={fieldErrors.sampleLimit}
              helper={
                draft.sampleLimitInput === "0"
                  ? "Schema structure only; no sample rows."
                  : "Number of example rows included per table during schema inspection."
              }
              id="sample-limit"
              label="Schema sample rows"
              tooltip={SAMPLE_ROWS_TOOLTIP}
            >
              <input
                aria-describedby={describedBy(
                  "sample-limit-helper",
                  fieldErrors.sampleLimit && "sample-limit-error"
                )}
                id="sample-limit"
                inputMode="numeric"
                max={defaults.sample_limit_max}
                min={defaults.sample_limit_min}
                onChange={(event) =>
                  onChange({ sampleLimitInput: event.target.value })
                }
                step="1"
                type="number"
                value={draft.sampleLimitInput}
              />
              <span className="setting-range">
                Allowed range: {defaults.sample_limit_min}–
                {defaults.sample_limit_max}
              </span>
            </SettingField>
            <SettingField
              helper="Preserve local keeps verified calendar values and their raw clocks, using marked UTC-shaped coordinates. It does not establish the source timezone; cross-clock order and durations remain uncertain. Numeric units are never guessed."
              id="local-clock-policy"
              label="Calendar clocks without a timezone"
            >
              <select
                aria-describedby="local-clock-policy-helper"
                id="local-clock-policy"
                onChange={(event) => onChange({
                  localClockPolicy: event.target.value as "strict" | "preserve_local",
                })}
                value={draft.localClockPolicy ?? "strict"}
              >
                <option value="strict">Strict: require source timezone evidence</option>
                <option value="preserve_local">Preserve local: mark serialization coordinates</option>
              </select>
            </SettingField>
          </div>
        </ConfigurationSection>

        <ConfigurationSection
          description="Identify candidate processes and decide whether selection should pause for review."
          number="2"
          title="Process identification and selection"
        >
          <div className="configuration-grid">
            <AgentModeSetting
              agentLabel="Agent 1"
              config={defaults.agent_1}
              helper="Identifies candidate business processes from the relational schema."
              id="agent-1-mode"
              llmStatus={llmStatus}
              llmStatusFailed={llmStatusFailed}
              externalLlmEnabled={externalLlmEnabled}
              selectedModel={agent1Model}
              selectedProvider={agent1Provider}
              onOpenSettings={onOpenSettings}
              mode={draft.agent1ModeOverride}
              onChange={(mode) =>
                onChange({ agent1ModeOverride: mode as Agent1Mode | "" })
              }
              options={[
                { label: "Mock", value: "mock" },
                { label: "LLM", value: "llm" },
              ]}
              resolvedMode={effectiveAgent1Mode}
              tooltip={AGENT_1_TOOLTIP}
            />
            <SwitchSetting
              checked={draft.manualProcessSelection}
              helper="Pause after Agent 1 to choose a candidate. When disabled, automatic selection keeps low confidence visible and continues; unsupported scope still requires review."
              id="manual-process-selection"
              label="Manual process selection"
              onChange={(manualProcessSelection) =>
                onChange({ manualProcessSelection })
              }
              tooltip={MANUAL_SELECTION_TOOLTIP}
            />
          </div>
        </ConfigurationSection>

        <ConfigurationSection
          description="Configure bounded, typed database evidence acquisition and deterministic SQL diagnostics."
          number="3"
          title="Adaptive evidence"
        >
          <div className="configuration-grid">
            <SwitchSetting
              checked={draft.enableEvidence}
              helper="Enable the deterministic evidence boundary and persist its policy and budgets."
              id="enable-evidence"
              label="Enable evidence service"
              onChange={(enableEvidence) =>
                onChange(
                  enableEvidence
                    ? { enableEvidence }
                    : {
                        enableEvidence,
                        enableEnhancedProfiling: false,
                        enableAdaptiveEvidence: false,
                        enableSqlPreview: false,
                      }
                )
              }
              tooltip={EVIDENCE_TOOLTIP}
            />
            <SwitchSetting
              checked={draft.enableEnhancedProfiling}
              disabled={!draft.enableEvidence}
              helper="Collect bounded Tier-1 profiles only for candidate-relevant tables and columns."
              id="enable-enhanced-profiling"
              label="Enhanced profiling"
              onChange={(enableEnhancedProfiling) =>
                onChange({
                  enableEvidence:
                    enableEnhancedProfiling || draft.enableEvidence,
                  enableEnhancedProfiling,
                  enableAdaptiveEvidence: enableEnhancedProfiling
                    ? draft.enableAdaptiveEvidence
                    : false,
                })
              }
              tooltip={ENHANCED_PROFILING_TOOLTIP}
            />
            <SwitchSetting
              checked={draft.enableAdaptiveEvidence}
              disabled={!draft.enableEvidence}
              helper="Permit targeted Tier-2 probes for explicit unresolved Agent 1 or Agent 3 questions."
              id="enable-adaptive-evidence"
              label="Adaptive evidence rounds"
              onChange={(enableAdaptiveEvidence) =>
                onChange({
                  enableEvidence:
                    enableAdaptiveEvidence || draft.enableEvidence,
                  enableEnhancedProfiling:
                    enableAdaptiveEvidence || draft.enableEnhancedProfiling,
                  enableAdaptiveEvidence,
                })
              }
              tooltip={ADAPTIVE_EVIDENCE_TOOLTIP}
            />
            <SwitchSetting
              checked={draft.enableSqlPreview}
              disabled={!draft.enableEvidence}
              helper="Inspect bounded rows and aggregate diagnostics before the one complete execution."
              id="enable-sql-preview"
              label="SQL preview diagnostics"
              onChange={(enableSqlPreview) =>
                onChange({
                  enableEvidence: enableSqlPreview || draft.enableEvidence,
                  enableSqlPreview,
                })
              }
              tooltip={SQL_PREVIEW_TOOLTIP}
            />
          </div>
          <p className="workflow-path-note">
            Hard query, row, byte, cell, database-time and prompt-token budgets
            remain separate from the soft monetary admission ceiling. Evidence
            features are disabled by default.
          </p>
        </ConfigurationSection>

        <ConfigurationSection
          description="Optionally repair only the selected process candidate from deterministic coverage evidence."
          number="4"
          title="Candidate coverage and repair"
        >
          <div className="configuration-grid">
            <SwitchSetting
              checked={draft.enableCandidateRepair}
              helper="Allow a targeted structured patch when selected-candidate coverage validation finds a supported issue."
              id="enable-candidate-repair"
              label="Enable candidate repair"
              onChange={(enableCandidateRepair) =>
                onChange({ enableCandidateRepair })
              }
              tooltip={CANDIDATE_REPAIR_TOOLTIP}
            />
            <SettingField
              disabled={!draft.enableCandidateRepair}
              error={fieldErrors.maxCandidateRepairAttempts}
              helper="Independent attempt budget for selected-candidate patches."
              id="max-candidate-repair-attempts"
              label="Maximum candidate attempts"
              tooltip={REPAIR_ATTEMPTS_TOOLTIP}
            >
              <input
                aria-describedby={describedBy(
                  "max-candidate-repair-attempts-helper",
                  fieldErrors.maxCandidateRepairAttempts &&
                    "max-candidate-repair-attempts-error"
                )}
                disabled={!draft.enableCandidateRepair}
                id="max-candidate-repair-attempts"
                inputMode="numeric"
                max={defaults.max_repair_attempts_max}
                min={defaults.max_repair_attempts_min}
                onChange={(event) =>
                  onChange({
                    maxCandidateRepairAttemptsInput: event.target.value,
                  })
                }
                step="1"
                type="number"
                value={draft.maxCandidateRepairAttemptsInput}
              />
            </SettingField>
          </div>
          <p className="workflow-path-note">
            Strategy: targeted LLM patch using the configured Agent 1
            provider/model. Enabling a positive attempt budget permits an
            additional external call when a supported issue is detected.
          </p>
          {draft.enableCandidateRepair &&
          Number.isInteger(candidateRepairAttempts) &&
          candidateRepairAttempts === 0 ? (
            <p className="configuration-warning" role="status">
              Candidate coverage is still validated, but no candidate repair
              call or patch will be attempted.
            </p>
          ) : null}
        </ConfigurationSection>

        <ConfigurationSection
          description="Create the structured, schema-grounded contract consumed by SQL generation."
          number="5"
          title="Extraction Blueprint"
        >
          <AgentModeSetting
            agentLabel="Agent 3"
            config={defaults.agent_3}
            helper="Creates the structured, schema-grounded Extraction Blueprint consumed by Agent 4."
            id="agent-3-mode"
            llmStatus={llmStatus}
            llmStatusFailed={llmStatusFailed}
            externalLlmEnabled={externalLlmEnabled}
            selectedModel={agent3Model}
            selectedProvider={agent3Provider}
            onOpenSettings={onOpenSettings}
            mode={draft.agent3ModeOverride}
            onChange={(mode) =>
              onChange({ agent3ModeOverride: mode as Agent3Mode | "" })
            }
            options={[
              { label: "Deterministic", value: "deterministic" },
              { label: "Mock", value: "mock" },
              { label: "LLM", value: "llm" },
            ]}
            resolvedMode={effectiveAgent3Mode}
            tooltip={AGENT_3_TOOLTIP}
          />
        </ConfigurationSection>

        <ConfigurationSection
          description="Validate the Agent 3 result before deterministic SQL generation."
          number="6"
          title="Blueprint validation and repair"
        >
          <div className="configuration-grid">
            <SwitchSetting
              checked={draft.enableRepair}
              helper="Validate and, when necessary, repair the Agent 3 blueprint before SQL generation."
              id="enable-blueprint-repair"
              label="Enable blueprint repair"
              onChange={(enableRepair) => onChange({ enableRepair })}
              tooltip={BLUEPRINT_REPAIR_TOOLTIP}
            />
            <SettingField
              disabled={!draft.enableRepair}
              error={fieldErrors.maxRepairAttempts}
              helper="Maximum number of bounded repair-and-revalidation attempts before Agent 4."
              id="max-repair-attempts"
              label="Maximum repair attempts"
              tooltip={REPAIR_ATTEMPTS_TOOLTIP}
            >
              <input
                aria-describedby={describedBy(
                  "max-repair-attempts-helper",
                  fieldErrors.maxRepairAttempts &&
                    "max-repair-attempts-error"
                )}
                disabled={!draft.enableRepair}
                id="max-repair-attempts"
                inputMode="numeric"
                max={defaults.max_repair_attempts_max}
                min={defaults.max_repair_attempts_min}
                onChange={(event) =>
                  onChange({ maxRepairAttemptsInput: event.target.value })
                }
                step="1"
                type="number"
                value={draft.maxRepairAttemptsInput}
              />
              <span className="setting-range">
                Allowed range: {defaults.max_repair_attempts_min}–
                {defaults.max_repair_attempts_max}
              </span>
            </SettingField>
            <SettingField
              disabled={!draft.enableRepair}
              helper={
                draft.blueprintRepairStrategy === "hybrid"
                  ? "Deterministic operations run first; supported unresolved issues may trigger an Agent 3 model call."
                  : "Only deterministic, allowlisted Blueprint operations may run."
              }
              id="blueprint-repair-strategy"
              label="Blueprint repair strategy"
              tooltip={BLUEPRINT_REPAIR_TOOLTIP}
            >
              <select
                disabled={!draft.enableRepair}
                id="blueprint-repair-strategy"
                onChange={(event) =>
                  onChange({
                    blueprintRepairStrategy: event.target.value as
                      | "deterministic_only"
                      | "hybrid",
                  })
                }
                value={draft.blueprintRepairStrategy}
              >
                <option value="deterministic_only">Deterministic only</option>
                <option value="hybrid">Hybrid (may call Agent 3 model)</option>
              </select>
            </SettingField>
          </div>
          <p
            className={
              draft.enableRepair
                ? "workflow-path-note enabled"
                : "workflow-path-note"
            }
          >
            {draft.enableRepair
              ? "Agent 3 → Validate → Repair if needed → Revalidate → Agent 4"
              : "The pre-Agent-4 blueprint repair loop is skipped."}
          </p>
          {draft.enableRepair &&
          Number.isInteger(repairAttempts) &&
          repairAttempts === 0 ? (
            <p className="configuration-warning" role="status">
              Validation-only behavior: no repair operation will be attempted.
              Blocking blueprint issues stop the run before Agent 4.
            </p>
          ) : null}
          {draft.enableRepair &&
          draft.blueprintRepairStrategy === "hybrid" &&
          repairAttempts > 0 ? (
            <p className="configuration-warning" role="status">
              Hybrid repair permits additional external LLM calls for supported
              semantic issues that deterministic repair cannot resolve.
            </p>
          ) : null}
        </ConfigurationSection>

        <ConfigurationSection
          description="Generate standardized intermediate tables and continue to OCEL export."
          number="7"
          title="SQL generation and export"
        >
          <div className="read-only-agent-setting">
            <div>
              <div className="setting-label-row">
                <span className="setting-label">Agent 4</span>
                <InfoTooltip
                  id="agent-4-deterministic-tooltip"
                  label="Why is Agent 4 deterministic?"
                  text={AGENT_4_TOOLTIP}
                />
              </div>
              <strong>Deterministic SQL generation</strong>
              <p>
                Translates the final Extraction Blueprint into six standardized
                intermediate tables and continues to OCEL export.
              </p>
            </div>
            <div className="intermediate-table-tags" aria-label="Intermediate tables">
              {INTERMEDIATE_TABLES.map((table) => (
                <span className="tag" key={table}>
                  {table}
                </span>
              ))}
            </div>
          </div>
          <div className="configuration-grid">
            <SwitchSetting
              checked={draft.enablePostSqlRepair}
              helper="Validate complete SQL results and reroute supported failures to an upstream Blueprint patch."
              id="enable-post-sql-repair"
              label="Enable post-SQL repair"
              onChange={(enablePostSqlRepair) =>
                onChange({ enablePostSqlRepair })
              }
              tooltip={POST_SQL_REPAIR_TOOLTIP}
            />
            <SettingField
              disabled={!draft.enablePostSqlRepair}
              error={fieldErrors.maxPostSqlRepairAttempts}
              helper="Independent budget for execution-guided repair and deterministic SQL regeneration."
              id="max-post-sql-repair-attempts"
              label="Maximum post-SQL attempts"
              tooltip={REPAIR_ATTEMPTS_TOOLTIP}
            >
              <input
                aria-describedby={describedBy(
                  "max-post-sql-repair-attempts-helper",
                  fieldErrors.maxPostSqlRepairAttempts &&
                    "max-post-sql-repair-attempts-error"
                )}
                disabled={!draft.enablePostSqlRepair}
                id="max-post-sql-repair-attempts"
                inputMode="numeric"
                max={defaults.max_repair_attempts_max}
                min={defaults.max_repair_attempts_min}
                onChange={(event) =>
                  onChange({
                    maxPostSqlRepairAttemptsInput: event.target.value,
                  })
                }
                step="1"
                type="number"
                value={draft.maxPostSqlRepairAttemptsInput}
              />
            </SettingField>
          </div>
          <p className="workflow-path-note">
            Agent 4 remains deterministic. Post-SQL evidence can trigger an
            upstream Blueprint repair, followed by deterministic recompilation,
            re-execution and revalidation.
          </p>
          {draft.enablePostSqlRepair &&
          Number.isInteger(postSqlRepairAttempts) &&
          postSqlRepairAttempts === 0 ? (
            <p className="configuration-warning" role="status">
              Materialized validation runs, but no execution-guided repair will
              be attempted.
            </p>
          ) : null}
        </ConfigurationSection>

        <ConfigurationSection
          description="Confirm the effective values that will be sent for this run."
          number="8"
          title="Review and start"
        >
          <ConfigurationSummary
            dataset={selectedDataset}
            draft={draft}
            effectiveAgent1Mode={effectiveAgent1Mode}
            effectiveAgent3Mode={effectiveAgent3Mode}
            agent1Model={agent1Model}
            agent1Provider={agent1Provider}
            agent3Model={agent3Model}
            agent3Provider={agent3Provider}
            externalLlmEnabled={externalLlmEnabled}
          />

          <div className="configuration-reuse">
            <button
              className="secondary-button"
              onClick={onReset}
              type="button"
            >
              Reset to defaults
            </button>
            <button
              className="secondary-button"
              disabled={!selectedRun}
              onClick={onUseSelectedRunSettings}
              type="button"
            >
              Use selected run settings
            </button>
            <p aria-live="polite" className="configuration-copy-status">
              {duplicateStatus ??
                (selectedRun
                  ? "Copies configuration only; it never starts a run automatically."
                  : "Select a historical run to reuse its configuration.")}
            </p>
          </div>

          {blockers.length > 0 ? (
            <div
              aria-live="polite"
              className="configuration-blockers"
              id="workflow-start-blockers"
              role="alert"
            >
              <strong>Start run is unavailable</strong>
              <ul>
                {blockers.map((blocker) => (
                  <li key={blocker}>{blocker}</li>
                ))}
              </ul>
            </div>
          ) : (
            <p className="configuration-ready" role="status">
              Configuration is valid and ready to run.
            </p>
          )}

          <div className="configuration-start-row">
            <span className="muted">
              The workflow starts only when you confirm this final action.
            </span>
            <button
              aria-describedby={
                blockers.length > 0 ? "workflow-start-blockers" : undefined
              }
              className="primary-button configuration-start-button"
              disabled={startDisabled}
              type="submit"
            >
              {creatingRun ? "Starting…" : "Start run"}
            </button>
          </div>
        </ConfigurationSection>
      </form>
    </section>
  );
}

interface ConfigurationSectionProps {
  number: string;
  title: string;
  description: string;
  children: ReactNode;
}

function ConfigurationSection({
  children,
  description,
  number,
  title,
}: ConfigurationSectionProps) {
  return (
    <section className="configuration-section">
      <div className="configuration-section-heading">
        <span className="configuration-section-number" aria-hidden="true">
          {number}
        </span>
        <div>
          <h4>{title}</h4>
          <p>{description}</p>
        </div>
      </div>
      <div className="configuration-section-body">{children}</div>
    </section>
  );
}

interface SettingFieldProps {
  id: string;
  label: string;
  helper: string;
  tooltip?: string;
  error?: string;
  disabled?: boolean;
  children: ReactNode;
}

function SettingField({
  children,
  disabled = false,
  error,
  helper,
  id,
  label,
  tooltip,
}: SettingFieldProps) {
  return (
    <div className={`setting-field${disabled ? " disabled" : ""}`}>
      <div className="setting-label-row">
        <label className="setting-label" htmlFor={id}>
          {label}
        </label>
        {tooltip ? (
          <InfoTooltip
            id={`${id}-tooltip`}
            label={`About ${label}`}
            text={tooltip}
          />
        ) : null}
      </div>
      {children}
      <p className="setting-helper" id={`${id}-helper`}>
        {helper}
      </p>
      {error ? (
        <p
          aria-live="polite"
          className="setting-error"
          id={`${id}-error`}
        >
          {error}
        </p>
      ) : null}
    </div>
  );
}

interface ModeOption {
  value: string;
  label: string;
}

interface AgentModeSettingProps {
  id: string;
  agentLabel: "Agent 1" | "Agent 3";
  helper: string;
  tooltip: string;
  mode: string;
  resolvedMode: string;
  config: WorkflowDefaults["agent_1"] | WorkflowDefaults["agent_3"];
  options: ModeOption[];
  llmStatus: LLMStatus | null;
  llmStatusFailed: boolean;
  externalLlmEnabled: boolean;
  selectedModel: string;
  selectedProvider: string;
  onOpenSettings: () => void;
  onChange: (mode: string) => void;
}

function AgentModeSetting({
  agentLabel,
  config,
  externalLlmEnabled,
  helper,
  id,
  llmStatus,
  llmStatusFailed,
  mode,
  onChange,
  onOpenSettings,
  options,
  resolvedMode,
  selectedModel,
  selectedProvider,
  tooltip,
}: AgentModeSettingProps) {
  const usesLlm = resolvedMode === "llm";
  const usesXai = selectedProvider.trim().toLowerCase() === "xai";
  const usesOpenRouter = selectedProvider.trim().toLowerCase() === "openrouter";
  const keyMissing =
    usesLlm &&
    usesXai &&
    Boolean(llmStatus) &&
    !llmStatus?.xai_api_key_present;
  const openRouterKeyMissing =
    usesLlm &&
    usesOpenRouter &&
    Boolean(llmStatus) &&
    !llmStatus?.openrouter_api_key_present;
  const statusUnavailable = usesLlm && llmStatusFailed;
  const sessionDisabled = usesLlm && !externalLlmEnabled;

  return (
    <div className="agent-mode-setting">
      <SettingField
        helper={helper}
        id={id}
        label={`${agentLabel} mode`}
        tooltip={tooltip}
      >
        <select
          aria-describedby={describedBy(
            `${id}-helper`,
            (keyMissing || openRouterKeyMissing || statusUnavailable) &&
              `${id}-runtime-error`
          )}
          id={id}
          onChange={(event) => onChange(event.target.value)}
          value={mode}
        >
          <option value="">
            Config default: {formatMode(config.mode)}
          </option>
          {options.map((option) => (
            <option key={option.value} value={option.value}>
              {option.label}
            </option>
          ))}
        </select>
      </SettingField>

      {usesLlm ? (
        <div className="agent-runtime-card">
          <dl>
            <div>
              <dt>Provider</dt>
              <dd>{selectedProvider || config.provider}</dd>
            </div>
            <div>
              <dt>Run model</dt>
              <dd>{selectedModel || config.model}</dd>
            </div>
            <div>
              <dt>Backend default</dt>
              <dd>{config.model}</dd>
            </div>
            <div>
              <dt>Temperature</dt>
              <dd>{config.temperature}</dd>
            </div>
            <div>
              <dt>Max tokens</dt>
              <dd>{config.max_tokens}</dd>
            </div>
            <div>
              <dt>API key status</dt>
              <dd>
                {llmStatusFailed
                  ? "Unavailable"
                  : !llmStatus
                    ? "Checking"
                    : usesXai
                    ? llmStatus?.xai_api_key_present
                      ? "Configured"
                      : "Missing"
                    : usesOpenRouter
                      ? llmStatus?.openrouter_api_key_present
                        ? "Configured"
                        : "Missing"
                    : "Not reported"}
              </dd>
            </div>
          </dl>
          {keyMissing ? (
            <p
              className="agent-config-error"
              id={`${id}-runtime-error`}
              role="alert"
            >
              {agentLabel} requires xAI access. Set XAI_API_KEY in the backend
              environment and restart the backend before starting this run.
            </p>
          ) : null}
          {openRouterKeyMissing ? (
            <p
              className="agent-config-error"
              id={`${id}-runtime-error`}
              role="alert"
            >
              {agentLabel} requires OpenRouter access. Set OPENROUTER_API_KEY in
              the backend environment and restart the backend before starting
              this run.
            </p>
          ) : null}
          {statusUnavailable ? (
            <p
              className="agent-config-error"
              id={`${id}-runtime-error`}
              role="alert"
            >
              The backend LLM status could not be loaded, so the required API
              configuration cannot be verified.
            </p>
          ) : null}
          {sessionDisabled ? (
            <div className="agent-config-error" role="alert">
              <p>
                External LLM use is disabled for this browser session.
              </p>
              <button
                className="secondary-button compact-button"
                onClick={onOpenSettings}
                type="button"
              >
                Open Settings
              </button>
            </div>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}

interface SwitchSettingProps {
  id: string;
  label: string;
  helper: string;
  tooltip: string;
  checked: boolean;
  onChange: (checked: boolean) => void;
  disabled?: boolean;
}

function SwitchSetting({
  checked,
  disabled = false,
  helper,
  id,
  label,
  onChange,
  tooltip,
}: SwitchSettingProps) {
  return (
    <div className={`switch-setting${disabled ? " disabled" : ""}`}>
      <div className="switch-setting-copy">
        <div className="setting-label-row">
          <span className="setting-label" id={`${id}-label`}>
            {label}
          </span>
          <InfoTooltip
            id={`${id}-tooltip`}
            label={`About ${label}`}
            text={tooltip}
          />
        </div>
        <p id={`${id}-helper`}>{helper}</p>
      </div>
      <label className="switch-control">
        <span className="visually-hidden">{label}</span>
        <input
          aria-describedby={`${id}-helper`}
          aria-labelledby={`${id}-label`}
          checked={checked}
          disabled={disabled}
          id={id}
          onChange={(event) => onChange(event.target.checked)}
          type="checkbox"
        />
        <span className="switch-track" aria-hidden="true">
          <span className="switch-thumb" />
        </span>
      </label>
    </div>
  );
}

interface ConfigurationSummaryProps {
  dataset?: DatasetSummary;
  draft: WorkflowRunDraft;
  effectiveAgent1Mode: Agent1Mode;
  effectiveAgent3Mode: Agent3Mode;
  agent1Model: string;
  agent1Provider: string;
  agent3Model: string;
  agent3Provider: string;
  externalLlmEnabled: boolean;
}

function ConfigurationSummary({
  dataset,
  draft,
  effectiveAgent1Mode,
  effectiveAgent3Mode,
  agent1Model,
  agent1Provider,
  agent3Model,
  agent3Provider,
  externalLlmEnabled,
}: ConfigurationSummaryProps) {
  const llmCalls = [
    effectiveAgent1Mode === "llm"
      ? `Agent 1 (${agent1Provider}: ${agent1Model || "backend default"})`
      : null,
    effectiveAgent3Mode === "llm"
      ? `Agent 3 (${agent3Provider}: ${agent3Model || "backend default"})`
      : null,
    draft.enableCandidateRepair &&
    Number(draft.maxCandidateRepairAttemptsInput) > 0
      ? `targeted candidate repair (${agent1Provider}: ${agent1Model || "Agent 1 backend default"})`
      : null,
    draft.enableRepair &&
    draft.blueprintRepairStrategy === "hybrid" &&
    Number(draft.maxRepairAttemptsInput) > 0
      ? `hybrid Blueprint repair (${agent3Provider}: ${agent3Model || "Agent 3 backend default"})`
      : null,
  ].filter((value): value is string => Boolean(value));

  return (
    <dl className="configuration-summary">
      <div>
        <dt>Dataset</dt>
        <dd>{dataset?.name ?? (draft.datasetId || "Unavailable")}</dd>
      </div>
      <div>
        <dt>Sample rows</dt>
        <dd>{draft.sampleLimitInput || "Invalid"}</dd>
      </div>
      <div>
        <dt>Evidence service</dt>
        <dd>{draft.enableEvidence ? "On" : "Off"}</dd>
      </div>
      <div>
        <dt>Evidence modes</dt>
        <dd>
          {draft.enableEvidence
            ? [
                draft.enableEnhancedProfiling ? "Tier 1" : null,
                draft.enableAdaptiveEvidence ? "Tier 2" : null,
                draft.enableSqlPreview ? "SQL preview" : null,
              ]
                .filter(Boolean)
                .join(", ") || "Core only"
            : "Inactive"}
        </dd>
      </div>
      <div>
        <dt>Agent 1</dt>
        <dd>{formatMode(effectiveAgent1Mode)}</dd>
      </div>
      <div>
        <dt>Process selection</dt>
        <dd>{draft.manualProcessSelection ? "Manual" : "Automatic"}</dd>
      </div>
      <div>
        <dt>Candidate repair</dt>
        <dd>
          {draft.enableCandidateRepair
            ? `Targeted LLM, ${draft.maxCandidateRepairAttemptsInput || "Invalid"} max`
            : "Off"}
        </dd>
      </div>
      <div>
        <dt>Agent 3</dt>
        <dd>{formatMode(effectiveAgent3Mode)}</dd>
      </div>
      <div>
        <dt>Blueprint repair</dt>
        <dd>
          {draft.enableRepair
            ? draft.blueprintRepairStrategy === "hybrid"
              ? "Hybrid"
              : "Deterministic only"
            : "Off"}
        </dd>
      </div>
      <div>
        <dt>Maximum repair attempts</dt>
        <dd>{draft.enableRepair ? draft.maxRepairAttemptsInput || "Invalid" : "Inactive"}</dd>
      </div>
      <div>
        <dt>Agent 4</dt>
        <dd>Deterministic</dd>
      </div>
      <div>
        <dt>Post-SQL repair</dt>
        <dd>
          {draft.enablePostSqlRepair
            ? `${draft.maxPostSqlRepairAttemptsInput || "Invalid"} max`
            : "Off"}
        </dd>
      </div>
      <div className="configuration-summary-wide">
        <dt>External LLM calls</dt>
        <dd>
          {llmCalls.length === 0
            ? "No external LLM calls configured for this run."
            : externalLlmEnabled
              ? `This run will call ${llmCalls.join(" and ")}.`
              : `${llmCalls.join(" and ")} selected, but session use is disabled.`}
        </dd>
      </div>
    </dl>
  );
}

function describedBy(...ids: Array<string | false | null | undefined>): string {
  return ids.filter(Boolean).join(" ");
}
