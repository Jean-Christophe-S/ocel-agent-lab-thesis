import { getApiBaseUrl } from "../api";
import { repairTerminationSummary } from "../repairOutcomeSummary";
import type {
  AgentStepTrace,
  DatasetSummary,
  WorkflowRunState,
} from "../types";
import {
  getBlueprintRepairAttemptCount,
  getCandidateRepairAttemptCount,
  getPostValidationRepairAttemptCount,
  getRunAgentConfigValue,
  getRunConfiguredAgentConfigValue,
  getRunModelOverride,
  getRunSampleLimit,
} from "../workflowRunConfiguration";
import { ApiStatus } from "./ApiStatus";

interface MetadataPanelProps {
  datasets: DatasetSummary[];
  selectedDatasetId: string;
  selectedRun: WorkflowRunState | null;
}

export function MetadataPanel({
  datasets,
  selectedDatasetId,
  selectedRun,
}: MetadataPanelProps) {
  const newRunDataset = datasets.find(
    (dataset) => dataset.id === selectedDatasetId
  );
  const runDataset = datasets.find(
    (dataset) => dataset.id === selectedRun?.dataset_id
  );
  const agent1Trace = findTrace(selectedRun, "agent_1_candidate_processes");
  const agent3Trace = findTrace(selectedRun, "agent_3_blueprint");

  return (
    <div className="metadata-stack">
      <ApiStatus />

      <section className="metadata-section">
        <h2>Context</h2>
        <dl className="metadata-list">
          <MetadataItem label="API" value={getApiBaseUrl()} />
          <MetadataItem
            label="New-run dataset"
            value={newRunDataset?.name ?? (selectedDatasetId || "n/a")}
          />
          <MetadataItem label="Datasets loaded" value={datasets.length} />
        </dl>
      </section>

      <section className="metadata-section">
        <h2>Selected run</h2>
        <dl className="metadata-list">
          <MetadataItem label="Run ID" value={selectedRun?.run_id} />
          <MetadataItem label="Status" value={selectedRun?.status} />
          <MetadataItem
            label="Dataset"
            value={runDataset?.name ?? selectedRun?.dataset_id}
          />
          <MetadataItem label="Git commit" value={selectedRun?.git_commit_hash} />
          <MetadataItem
            label="Sample rows per table"
            value={getRunSampleLimit(selectedRun)}
          />
          <MetadataItem
            label="Process"
            value={selectedRun?.process_selection?.selected_process_name}
          />
          <MetadataItem
            label="Manual process selection"
            value={
              selectedRun
                ? selectedRun.manual_process_selection
                  ? "yes"
                  : "no"
                : null
            }
          />
          <MetadataItem
            label="Selection mode"
            value={selectionModeLabel(selectedRun)}
          />
          <MetadataItem
            label="Selection evidence review"
            value={
              selectedRun
                ? selectedRun.selection_review_required
                  ? "required"
                  : "not required"
                : null
            }
          />
        </dl>
      </section>

      <AgentMetadata
        agentName="agent_1"
        label="Agent 1"
        run={selectedRun}
        trace={agent1Trace}
      />

      <AgentMetadata
        agentName="agent_3"
        label="Agent 3"
        run={selectedRun}
        trace={agent3Trace}
      />

      <section className="metadata-section">
        <h2>Repair and SQL</h2>
        <dl className="metadata-list">
          <MetadataItem
            label="Candidate repair enabled"
            value={
              selectedRun
                ? selectedRun.enable_candidate_repair
                  ? "yes"
                  : "no"
                : null
            }
          />
          <MetadataItem
            label="Candidate repair strategy"
            value={selectedRun?.candidate_repair_strategy}
          />
          <MetadataItem
            label="Candidate repair attempt limit"
            value={selectedRun?.max_candidate_repair_attempts}
          />
          <MetadataItem
            label="Actual candidate repair attempts"
            value={
              selectedRun
                ? getCandidateRepairAttemptCount(selectedRun)
                : null
            }
          />
          <MetadataItem
            label="Candidate termination"
            value={repairTerminationSummary(
              selectedRun?.candidate_repair_history?.attempts
            )}
          />
          <MetadataItem
            label="Blueprint repair enabled"
            value={
              selectedRun
                ? selectedRun.enable_repair
                  ? "yes"
                  : "no"
                : null
            }
          />
          <MetadataItem
            label="Blueprint repair strategy"
            value={selectedRun?.blueprint_repair_strategy}
          />
          <MetadataItem
            label="Maximum blueprint repair attempts"
            value={selectedRun?.max_repair_attempts}
          />
          <MetadataItem
            label="Actual blueprint repair attempts"
            value={
              selectedRun
                ? getBlueprintRepairAttemptCount(selectedRun)
                : null
            }
          />
          <MetadataItem
            label="Blueprint/post-SQL termination"
            value={repairTerminationSummary(
              selectedRun?.repair_history?.attempts
            )}
          />
          <MetadataItem
            label="Agent 4"
            value={
              selectedRun?.sql_generation_result
                ? "Deterministic Blueprint-to-SQL compiler"
                : null
            }
          />
          <MetadataItem
            label="Post-SQL repair enabled"
            value={
              selectedRun
                ? selectedRun.enable_post_sql_repair
                  ? "yes"
                  : "no"
                : null
            }
          />
          <MetadataItem
            label="Post-SQL repair attempt limit"
            value={
              selectedRun?.max_post_sql_repair_attempts ??
              selectedRun?.max_repair_iterations
            }
          />
          <MetadataItem
            label="Post-SQL repair attempts recorded"
            value={
              selectedRun
                ? getPostValidationRepairAttemptCount(selectedRun)
                : null
            }
          />
          <MetadataItem
            label="Run LLM cost (USD)"
            value={
              selectedRun?.total_cost_usd ??
              selectedRun?.total_estimated_cost_usd
            }
          />
          <MetadataItem
            label="Actual provider cost (USD)"
            value={selectedRun?.total_actual_cost_usd}
          />
          <MetadataItem
            label="Cached / cache-write tokens"
            value={
              selectedRun
                ? `${selectedRun.total_cached_tokens ?? 0} / ${
                    selectedRun.total_cache_write_tokens ?? 0
                  }`
                : null
            }
          />
          <MetadataItem
            label="Prompt / completion / reasoning tokens"
            value={
              selectedRun
                ? `${selectedRun.total_prompt_tokens} / ${
                    selectedRun.total_completion_tokens
                  } / ${selectedRun.total_reasoning_tokens}`
                : null
            }
          />
        </dl>
      </section>
    </div>
  );
}

interface AgentMetadataProps {
  label: string;
  agentName: "agent_1" | "agent_3";
  run: WorkflowRunState | null;
  trace?: AgentStepTrace;
}

function AgentMetadata({
  agentName,
  label,
  run,
  trace,
}: AgentMetadataProps) {
  return (
    <section className="metadata-section">
      <h2>{label}</h2>
      <dl className="metadata-list">
        <MetadataItem
          label={`${label} configured mode`}
          value={
            getRunConfiguredAgentConfigValue(run, agentName, "mode") ??
            getRunAgentConfigValue(run, agentName, "mode")
          }
        />
        <MetadataItem
          label={`${label} execution mode`}
          value={trace?.execution_mode}
        />
        <MetadataItem
          label={`${label} provider`}
          value={
            trace?.provider ??
            getRunAgentConfigValue(run, agentName, "provider")
          }
        />
        <MetadataItem
          label={`${label} configured model`}
          value={
            getRunConfiguredAgentConfigValue(run, agentName, "model") ??
            getRunAgentConfigValue(run, agentName, "model")
          }
        />
        <MetadataItem
          label={`${label} requested model override`}
          value={getRunModelOverride(run, agentName)}
        />
        <MetadataItem
          label={`${label} effective model`}
          value={getRunAgentConfigValue(run, agentName, "model")}
        />
        <MetadataItem
          label={`${label} executed model`}
          value={trace?.actual_model ?? trace?.model}
        />
        <MetadataItem
          label={`${label} model provider`}
          value={trace?.model_provider}
        />
        <MetadataItem
          label={`${label} routed upstream`}
          value={trace?.upstream_provider}
        />
        <MetadataItem
          label={`${label} request/generation ID`}
          value={trace?.provider_response_id}
        />
        <MetadataItem
          label={`${label} cost`}
          value={
            trace?.cost_usd !== undefined && trace?.cost_usd !== null
              ? `$${trace.cost_usd} (${trace.cost_source ?? "unavailable"})`
              : null
          }
        />
        <MetadataItem
          label={`${label} prompt / completion tokens`}
          value={
            trace?.token_usage
              ? `${sumTokenUsage(trace.token_usage, "prompt_tokens")} / ${
                  sumTokenUsage(trace.token_usage, "completion_tokens")
                }`
              : null
          }
        />
        <MetadataItem
          label={`${label} reasoning / cached / cache-write tokens`}
          value={
            trace?.token_usage
              ? `${sumTokenUsage(trace.token_usage, "reasoning_tokens")} / ${
                  sumTokenUsage(trace.token_usage, "cached_tokens")
                } / ${sumTokenUsage(trace.token_usage, "cache_write_tokens")}`
              : null
          }
        />
        <MetadataItem
          label={`${label} temperature`}
          value={
            trace?.temperature ??
            getRunAgentConfigValue(run, agentName, "temperature")
          }
        />
        <MetadataItem
          label={`${label} max tokens`}
          value={
            trace?.max_tokens ??
            getRunAgentConfigValue(run, agentName, "max_tokens")
          }
        />
        <MetadataItem
          label={`${label} fallback`}
          value={trace ? (trace.fallback_used ? "yes" : "no") : null}
        />
      </dl>
    </section>
  );
}

function MetadataItem({
  label,
  value,
}: {
  label: string;
  value: string | number | null | undefined;
}) {
  return (
    <div>
      <dt>{label}</dt>
      <dd>{value ?? "n/a"}</dd>
    </div>
  );
}

function findTrace(
  run: WorkflowRunState | null,
  agentName: string
): AgentStepTrace | undefined {
  return run?.agent_traces.find((trace) => trace.agent_name === agentName);
}

function selectionModeLabel(run: WorkflowRunState | null): string | null {
  const selectionMode = run?.process_selection?.selection_mode;
  if (!selectionMode) {
    return null;
  }
  if (run?.manual_process_selection && selectionMode === "human") {
    return "manual";
  }
  return selectionMode;
}

function sumTokenUsage(value: unknown, key: string): number {
  if (Array.isArray(value)) {
    return value.reduce((total, item) => total + sumTokenUsage(item, key), 0);
  }
  if (!value || typeof value !== "object") {
    return 0;
  }
  return Object.entries(value).reduce((total, [entryKey, item]) => {
    if (entryKey === key && typeof item === "number") {
      return total + item;
    }
    return total + sumTokenUsage(item, key);
  }, 0);
}
