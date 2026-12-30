import type {
  Agent1Mode,
  Agent3Mode,
  JsonValue,
  LLMStatus,
  WorkflowDefaults,
  WorkflowRunRequest,
  WorkflowRunState,
} from "./types";
import { providerKeyPresent } from "./llmModels";

export interface WorkflowRunDraft {
  localClockPolicy?: "strict" | "preserve_local";
  datasetId: string;
  sampleLimitInput: string;
  agent1ModeOverride: Agent1Mode | "";
  manualProcessSelection: boolean;
  enableEvidence: boolean;
  enableEnhancedProfiling: boolean;
  enableAdaptiveEvidence: boolean;
  enableSqlPreview: boolean;
  enableCandidateRepair: boolean;
  maxCandidateRepairAttemptsInput: string;
  agent3ModeOverride: Agent3Mode | "";
  enableRepair: boolean;
  maxRepairAttemptsInput: string;
  blueprintRepairStrategy: "deterministic_only" | "hybrid";
  enablePostSqlRepair: boolean;
  maxPostSqlRepairAttemptsInput: string;
}

export interface WorkflowRunDraftErrors {
  datasetId?: string;
  sampleLimit?: string;
  maxCandidateRepairAttempts?: string;
  maxRepairAttempts?: string;
  maxPostSqlRepairAttempts?: string;
}

export interface DuplicateConfigurationResult {
  draft: WorkflowRunDraft;
  usedDatasetFallback: boolean;
}

export const FALLBACK_WORKFLOW_DEFAULTS: WorkflowDefaults = {
  local_clock_policy: "strict",
  dataset_id: "mock_order_to_cash",
  manual_process_selection: true,
  agent_1: {
    mode: "mock",
    provider: "xai",
    model: "grok-4.5",
    temperature: 0,
    max_tokens: 4000,
  },
  agent_3: {
    mode: "deterministic",
    provider: "xai",
    model: "grok-4.5",
    temperature: 0,
    max_tokens: 4000,
  },
  enable_evidence: false,
  enable_enhanced_profiling: false,
  enable_adaptive_evidence: false,
  enable_sql_preview: false,
  enable_repair: true,
  max_repair_attempts: 3,
  max_repair_attempts_min: 0,
  max_repair_attempts_max: 10,
  enable_candidate_repair: false,
  max_candidate_repair_attempts: 1,
  candidate_repair_strategy: "targeted_llm",
  blueprint_repair_strategy: "deterministic_only",
  enable_post_sql_repair: false,
  max_post_sql_repair_attempts: 1,
  materialized_fanout_ratio_threshold: 10,
  sample_limit: 5,
  sample_limit_min: 0,
  sample_limit_max: 25,
  max_repair_iterations: 1,
};

export function createDraftFromDefaults(
  defaults: WorkflowDefaults,
  datasetId: string
): WorkflowRunDraft {
  return {
    datasetId,
    localClockPolicy: defaults.local_clock_policy ?? "strict",
    sampleLimitInput: String(defaults.sample_limit),
    agent1ModeOverride: "",
    manualProcessSelection: defaults.manual_process_selection,
    enableEvidence: defaults.enable_evidence,
    enableEnhancedProfiling: defaults.enable_enhanced_profiling,
    enableAdaptiveEvidence: defaults.enable_adaptive_evidence,
    enableSqlPreview: defaults.enable_sql_preview,
    enableCandidateRepair: defaults.enable_candidate_repair,
    maxCandidateRepairAttemptsInput: String(
      defaults.max_candidate_repair_attempts
    ),
    agent3ModeOverride: "",
    enableRepair: defaults.enable_repair,
    maxRepairAttemptsInput: String(defaults.max_repair_attempts),
    blueprintRepairStrategy: defaults.blueprint_repair_strategy,
    enablePostSqlRepair: defaults.enable_post_sql_repair,
    maxPostSqlRepairAttemptsInput: String(
      defaults.max_post_sql_repair_attempts
    ),
  };
}

export function validateWorkflowRunDraft(
  draft: WorkflowRunDraft,
  defaults: WorkflowDefaults,
  availableDatasetIds: string[]
): WorkflowRunDraftErrors {
  const errors: WorkflowRunDraftErrors = {};
  if (!draft.datasetId || !availableDatasetIds.includes(draft.datasetId)) {
    errors.datasetId = "Choose an available dataset before starting the run.";
  }

  const sampleLimit = parseInteger(draft.sampleLimitInput);
  if (sampleLimit === null) {
    errors.sampleLimit = "Enter a whole number for schema sample rows.";
  } else if (
    sampleLimit < defaults.sample_limit_min ||
    sampleLimit > defaults.sample_limit_max
  ) {
    errors.sampleLimit =
      `Schema sample rows must be between ${defaults.sample_limit_min} and ` +
      `${defaults.sample_limit_max}.`;
  }

  if (draft.enableRepair) {
    const maxRepairAttempts = parseInteger(draft.maxRepairAttemptsInput);
    if (maxRepairAttempts === null) {
      errors.maxRepairAttempts =
        "Enter a whole number for maximum repair attempts.";
    } else if (
      maxRepairAttempts < defaults.max_repair_attempts_min ||
      maxRepairAttempts > defaults.max_repair_attempts_max
    ) {
      errors.maxRepairAttempts =
        `Maximum repair attempts must be between ` +
        `${defaults.max_repair_attempts_min} and ` +
        `${defaults.max_repair_attempts_max}.`;
    }
  }

  validateRepairBudget(
    draft.enableCandidateRepair,
    draft.maxCandidateRepairAttemptsInput,
    defaults,
    "Candidate repair",
    (message) => {
      errors.maxCandidateRepairAttempts = message;
    }
  );
  validateRepairBudget(
    draft.enablePostSqlRepair,
    draft.maxPostSqlRepairAttemptsInput,
    defaults,
    "Post-SQL repair",
    (message) => {
      errors.maxPostSqlRepairAttempts = message;
    }
  );

  return errors;
}

export function getConfigurationBlockers(
  draft: WorkflowRunDraft,
  defaults: WorkflowDefaults,
  llmStatus: LLMStatus | null,
  llmStatusFailed: boolean,
  availableDatasetIds: string[],
  externalLlmEnabled: boolean,
  providers?: { agent1Provider: string; agent3Provider: string }
): string[] {
  const fieldErrors = validateWorkflowRunDraft(
    draft,
    defaults,
    availableDatasetIds
  );
  const blockers = Object.values(fieldErrors).filter(
    (value): value is string => Boolean(value)
  );
  const llmAgents = getLlmAgentLabels(draft, defaults);

  if (llmAgents.length > 0 && !externalLlmEnabled) {
    blockers.push(
      `External LLM use is disabled for this browser session. Open Settings ` +
        `and enable it before running ${formatList(llmAgents)} in LLM mode.`
    );
  }

  if (llmAgents.length > 0 && (llmStatusFailed || !llmStatus)) {
    blockers.push(
      `Cannot verify the backend LLM configuration required by ${formatList(
        llmAgents
      )}. Reload after the backend status endpoint is available.`
    );
  } else if (llmStatus) {
    const missingKeyAgents = llmAgents.filter((label) => {
      const provider = agentProvider(label, defaults, providers);
      return !providerKeyPresent(llmStatus, provider);
    });
    if (missingKeyAgents.length > 0) {
      const verb = missingKeyAgents.length === 1 ? "requires" : "require";
      blockers.push(
        `${formatList(missingKeyAgents)} ${verb} provider access, but the ` +
          "selected provider key is missing in the backend environment."
      );
    }
  }

  return blockers;
}

export function buildWorkflowRunRequest(
  draft: WorkflowRunDraft,
  defaults: WorkflowDefaults,
  models?: {
    agent1Provider: string;
    agent3Provider: string;
    agent1Model: string;
    agent3Model: string;
  }
): WorkflowRunRequest {
  const sampleLimit = parseInteger(draft.sampleLimitInput);
  const configuredAttempts = parseInteger(draft.maxRepairAttemptsInput);
  const candidateAttempts = parseInteger(
    draft.maxCandidateRepairAttemptsInput
  );
  const postSqlAttempts = parseInteger(draft.maxPostSqlRepairAttemptsInput);

  return {
    dataset_id: draft.datasetId,
    local_clock_policy: draft.localClockPolicy ?? "strict",
    manual_process_selection: draft.manualProcessSelection,
    agent_1_mode: draft.agent1ModeOverride || undefined,
    agent_3_mode: draft.agent3ModeOverride || undefined,
    agent_1_provider:
      getEffectiveAgent1Mode(draft, defaults) === "llm" ||
      (draft.enableCandidateRepair && (candidateAttempts ?? 0) > 0)
        ? models?.agent1Provider
        : undefined,
    agent_3_provider:
      getEffectiveAgent3Mode(draft, defaults) === "llm" ||
      (draft.enableRepair &&
        draft.blueprintRepairStrategy === "hybrid" &&
        (configuredAttempts ?? 0) > 0)
        ? models?.agent3Provider
        : undefined,
    agent_1_model:
      getEffectiveAgent1Mode(draft, defaults) === "llm" ||
      (
        draft.enableCandidateRepair &&
        (candidateAttempts ?? 0) > 0
      )
        ? models?.agent1Model
        : undefined,
    agent_3_model:
      getEffectiveAgent3Mode(draft, defaults) === "llm" ||
      (
        draft.enableRepair &&
        draft.blueprintRepairStrategy === "hybrid" &&
        (configuredAttempts ?? 0) > 0
      )
        ? models?.agent3Model
        : undefined,
    enable_evidence: draft.enableEvidence,
    enable_enhanced_profiling: draft.enableEnhancedProfiling,
    enable_adaptive_evidence: draft.enableAdaptiveEvidence,
    enable_sql_preview: draft.enableSqlPreview,
    enable_candidate_repair: draft.enableCandidateRepair,
    max_candidate_repair_attempts:
      candidateAttempts ?? defaults.max_candidate_repair_attempts,
    candidate_repair_strategy: "targeted_llm",
    enable_repair: draft.enableRepair,
    max_repair_attempts:
      configuredAttempts ?? defaults.max_repair_attempts,
    blueprint_repair_strategy: draft.blueprintRepairStrategy,
    enable_post_sql_repair: draft.enablePostSqlRepair,
    max_post_sql_repair_attempts:
      postSqlAttempts ?? defaults.max_post_sql_repair_attempts,
    sample_limit: sampleLimit ?? defaults.sample_limit,
  };
}

export function duplicateConfigurationFromRun(
  run: WorkflowRunState,
  defaults: WorkflowDefaults,
  availableDatasetIds: string[],
  fallbackDatasetId: string
): DuplicateConfigurationResult {
  const runDatasetAvailable = availableDatasetIds.includes(run.dataset_id);
  const agent1Mode = getRunAgentConfigValue(run, "agent_1", "mode");
  const agent3Mode = getRunAgentConfigValue(run, "agent_3", "mode");

  return {
    draft: {
      localClockPolicy:
        run.local_clock_policy ??
        (run.config?.local_clock_policy === "preserve_local" ? "preserve_local" : "strict"),
      datasetId: runDatasetAvailable ? run.dataset_id : fallbackDatasetId,
      sampleLimitInput: String(getRunSampleLimit(run) ?? defaults.sample_limit),
      agent1ModeOverride: isAgent1Mode(agent1Mode) ? agent1Mode : "",
      manualProcessSelection:
        getRunBoolean(run, "manual_process_selection") ??
        run.manual_process_selection ??
        run.human_in_the_loop ??
        defaults.manual_process_selection,
      enableEvidence:
        getRunEvidenceBoolean(run, "enabled") ?? defaults.enable_evidence,
      enableEnhancedProfiling:
        getRunEvidenceBoolean(run, "enhanced_profiling_enabled") ??
        defaults.enable_enhanced_profiling,
      enableAdaptiveEvidence:
        getRunEvidenceBoolean(run, "adaptive_evidence_enabled") ??
        defaults.enable_adaptive_evidence,
      enableSqlPreview:
        getRunEvidenceBoolean(run, "sql_preview_enabled") ??
        defaults.enable_sql_preview,
      enableCandidateRepair:
        getRunBoolean(run, "enable_candidate_repair") ??
        run.enable_candidate_repair ??
        defaults.enable_candidate_repair,
      maxCandidateRepairAttemptsInput: String(
        getRunNumber(run, "max_candidate_repair_attempts") ??
          run.max_candidate_repair_attempts ??
          defaults.max_candidate_repair_attempts
      ),
      agent3ModeOverride: isAgent3Mode(agent3Mode) ? agent3Mode : "",
      enableRepair:
        getRunBoolean(run, "enable_repair") ??
        run.enable_repair ??
        defaults.enable_repair,
      maxRepairAttemptsInput: String(
        getRunNumber(run, "max_repair_attempts") ??
          run.max_repair_attempts ??
          defaults.max_repair_attempts
      ),
      blueprintRepairStrategy:
        run.blueprint_repair_strategy ?? defaults.blueprint_repair_strategy,
      enablePostSqlRepair:
        getRunBoolean(run, "enable_post_sql_repair") ??
        run.enable_post_sql_repair ??
        defaults.enable_post_sql_repair,
      maxPostSqlRepairAttemptsInput: String(
        getRunNumber(run, "max_post_sql_repair_attempts") ??
          run.max_post_sql_repair_attempts ??
          defaults.max_post_sql_repair_attempts
      ),
    },
    usedDatasetFallback: !runDatasetAvailable,
  };
}

export function getEffectiveAgent1Mode(
  draft: WorkflowRunDraft,
  defaults: WorkflowDefaults
): Agent1Mode {
  return draft.agent1ModeOverride || defaults.agent_1.mode;
}

export function getEffectiveAgent3Mode(
  draft: WorkflowRunDraft,
  defaults: WorkflowDefaults
): Agent3Mode {
  return draft.agent3ModeOverride || defaults.agent_3.mode;
}

export function getRunSampleLimit(run: WorkflowRunState | null): number | null {
  return run ? getRunNumber(run, "sample_limit") : null;
}

export function getRunAgentConfigValue(
  run: WorkflowRunState | null,
  agentName: "agent_1" | "agent_3",
  key: "mode" | "provider" | "model" | "temperature" | "max_tokens"
): string | number | null {
  const directAgentConfig = run?.config?.[agentName];
  const agentsConfig = getRecordValue(run?.config_snapshot?.agents);
  const snapshotAgentConfig = agentsConfig?.[agentName];
  const value = getRecordValue(directAgentConfig ?? snapshotAgentConfig)?.[key];
  return typeof value === "string" || typeof value === "number" ? value : null;
}

export function getRunConfiguredAgentConfigValue(
  run: WorkflowRunState | null,
  agentName: "agent_1" | "agent_3",
  key: "mode" | "provider" | "model" | "temperature" | "max_tokens"
): string | number | null {
  const configuredAgents = getRecordValue(
    run?.config_snapshot?.configured_agents
  );
  const configuredAgent = configuredAgents?.[agentName];
  const value = getRecordValue(configuredAgent)?.[key];
  return typeof value === "string" || typeof value === "number" ? value : null;
}

export function getRunModelOverride(
  run: WorkflowRunState | null,
  agentName: "agent_1" | "agent_3"
): string | null {
  const value = run?.config?.[`${agentName}_model_override`];
  return typeof value === "string" ? value : null;
}

export function getBlueprintRepairAttemptCount(
  run: WorkflowRunState | null
): number {
  return (
    run?.repair_history?.attempts.filter(
      (attempt) =>
        attempt.repair_target === "agent_3_blueprint" &&
        !Object.values(attempt.attempt_artifact_paths ?? {}).some((path) =>
          path.includes("repair/post_sql/")
        )
    ).length ?? 0
  );
}

export function getPostValidationRepairAttemptCount(
  run: WorkflowRunState | null
): number {
  return (
    run?.repair_history?.attempts.filter(
      (attempt) =>
        Object.values(attempt.attempt_artifact_paths ?? {}).some((path) =>
          path.includes("repair/post_sql/")
        )
    ).length ?? 0
  );
}

export function getCandidateRepairAttemptCount(
  run: WorkflowRunState | null
): number {
  return run?.candidate_repair_history?.attempts.length ?? 0;
}

export function getRunBoolean(
  run: WorkflowRunState,
  key: string
): boolean | null {
  const value = run.config?.[key];
  return typeof value === "boolean" ? value : null;
}

export function getRunNumber(
  run: WorkflowRunState,
  key: string
): number | null {
  const value = run.config?.[key];
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function getRunEvidenceBoolean(
  run: WorkflowRunState,
  key: string
): boolean | null {
  const configured = getRecordValue(
    run.config?.evidence ?? run.config_snapshot?.evidence
  );
  const value = configured?.[key];
  return typeof value === "boolean" ? value : null;
}

export function formatMode(mode: string): string {
  if (mode === "llm") {
    return "LLM";
  }
  return mode.charAt(0).toUpperCase() + mode.slice(1);
}

function parseInteger(value: string): number | null {
  if (!/^-?\d+$/.test(value.trim())) {
    return null;
  }
  const parsed = Number(value);
  return Number.isSafeInteger(parsed) ? parsed : null;
}

function getLlmAgentLabels(
  draft: WorkflowRunDraft,
  defaults: WorkflowDefaults
): string[] {
  const labels: string[] = [];
  if (getEffectiveAgent1Mode(draft, defaults) === "llm") {
    labels.push("Agent 1");
  }
  if (getEffectiveAgent3Mode(draft, defaults) === "llm") {
    labels.push("Agent 3");
  }
  if (
    draft.enableCandidateRepair &&
    (parseInteger(draft.maxCandidateRepairAttemptsInput) ?? 0) > 0
  ) {
    labels.push("Candidate repair");
  }
  if (
    draft.enableRepair &&
    draft.blueprintRepairStrategy === "hybrid" &&
    (parseInteger(draft.maxRepairAttemptsInput) ?? 0) > 0
  ) {
    labels.push("Hybrid Blueprint repair");
  }
  return labels;
}

function agentProvider(
  label: string,
  defaults: WorkflowDefaults,
  providers?: { agent1Provider: string; agent3Provider: string }
): string {
  return (
    label === "Agent 1" || label === "Candidate repair"
      ? providers?.agent1Provider || defaults.agent_1.provider
      : providers?.agent3Provider || defaults.agent_3.provider
  ).trim().toLowerCase();
}

function validateRepairBudget(
  enabled: boolean,
  input: string,
  defaults: WorkflowDefaults,
  label: string,
  setError: (message: string) => void
): void {
  if (!enabled) {
    return;
  }
  const value = parseInteger(input);
  if (value === null) {
    setError(`Enter a whole number for ${label.toLowerCase()} attempts.`);
  } else if (
    value < defaults.max_repair_attempts_min ||
    value > defaults.max_repair_attempts_max
  ) {
    setError(
      `${label} attempts must be between ` +
        `${defaults.max_repair_attempts_min} and ` +
        `${defaults.max_repair_attempts_max}.`
    );
  }
}

function formatList(values: string[]): string {
  if (values.length <= 1) {
    return values[0] ?? "The selected agent";
  }
  return `${values.slice(0, -1).join(", ")} and ${
    values[values.length - 1]
  }`;
}

function getRecordValue(
  value: JsonValue | undefined
): Record<string, JsonValue> | null {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    return null;
  }
  return value;
}

function isAgent1Mode(value: unknown): value is Agent1Mode {
  return value === "mock" || value === "llm";
}

function isAgent3Mode(value: unknown): value is Agent3Mode {
  return value === "deterministic" || value === "mock" || value === "llm";
}
