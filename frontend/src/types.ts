export type JsonValue =
  | string
  | number
  | boolean
  | null
  | JsonValue[]
  | { [key: string]: JsonValue };

export interface DatasetSummary {
  id: string;
  name: string;
  description: string;
  source_type: "sqlite";
  relative_source_path?: string | null;
  development_only: boolean;
  tags: string[];
  availability: {
    available: boolean;
    reason?: string | null;
    expected_relative_path?: string | null;
  };
}

export interface DatasetMetadata extends DatasetSummary {
  version?: string | null;
  database: string;
  ground_truth?: {
    path?: string | null;
    status?: string | null;
    notes?: string | null;
  } | null;
  tables: Record<
    string,
    {
      description?: string | null;
      columns: Record<string, string>;
    }
  >;
}

export interface ColumnProfile {
  null_count: number;
  distinct_count: number;
  minimum: JsonValue;
  maximum: JsonValue;
  min_max_applicable: boolean;
}

export interface ColumnInfo {
  name: string;
  data_type: string;
  nullable?: boolean | null;
  is_primary_key: boolean;
  description?: string | null;
  profile?: ColumnProfile | null;
  metadata: Record<string, JsonValue>;
}

export interface ForeignKeyInfo {
  source_table: string;
  source_columns: string[];
  target_table: string;
  target_columns: string[];
  constraint_name?: string | null;
  description?: string | null;
  metadata: Record<string, JsonValue>;
}

export interface InferredRelationEvidence {
  evidence_id: string;
  source_table: string;
  source_columns: string[];
  target_table: string;
  target_columns: string[];
  value_inclusion_ratio: number;
  source_null_rate: number;
  target_null_rate: number;
  source_unique: boolean;
  target_unique: boolean;
  composite_key_compatible: boolean;
  potential_fan_out_risk: boolean;
  confidence: "high" | "medium" | "low";
  automatic_path_eligible: boolean;
  rationale: string[];
}

export interface TableInfo {
  name: string;
  columns: ColumnInfo[];
  primary_key: string[];
  foreign_keys: ForeignKeyInfo[];
  sample_rows?: Record<string, JsonValue>[] | null;
  row_count?: number | null;
  description?: string | null;
  metadata: Record<string, JsonValue>;
}

export interface SchemaContext {
  tables: TableInfo[];
  foreign_keys: ForeignKeyInfo[];
  inferred_relations?: InferredRelationEvidence[];
  metadata: Record<string, JsonValue>;
}

export interface ProcessEventHint {
  event_type: string;
  source_table: string;
  timestamp_column: string;
  confidence: number;
  rationale: string;
  originating_issue_ids: string[];
}

export interface ProcessCandidate {
  candidate_id?: string | null;
  process_scope_signature?: string | null;
  name: string;
  description: string;
  relevant_tables: string[];
  main_object_types: string[];
  possible_event_types: string[];
  event_hints: ProcessEventHint[];
  timestamp_dispositions: Array<{
    evidence_id: string;
    disposition:
      | "mapped_to_event"
      | "excluded_planned"
      | "excluded_technical"
      | "excluded_out_of_scope"
      | "unresolved";
    event_type?: string | null;
    rationale: string;
    evidence_level: "high" | "medium" | "low";
  }>;
  confidence: number;
  assumptions: string[];
  risks: string[];
}

export interface ProcessCandidateList {
  candidates: ProcessCandidate[];
}

export interface ProcessCandidateCoverageReport {
  entries: JsonValue[];
  issues: ValidationIssue[];
  selected_candidate_name?: string | null;
  selected_candidate_id?: string | null;
}

export interface BlueprintCoverageReport {
  object_coverages: JsonValue[];
  event_types_absent_from_blueprint: string[];
  issues: ValidationIssue[];
}

export interface RuntimeQualityLayer {
  status: "checks_passed" | "issues_detected" | "unassessed";
  assessed: boolean;
  highest_severity?: "info" | "warning" | "error" | "blocking" | null;
  issue_count: number;
  issue_ids: string[];
  metrics: Record<string, JsonValue>;
  interpretation: string;
  limitations: string[];
}

export interface OCELQualityReport {
  activity_preservation?: Record<string, JsonValue>;
  semantic_coverage?: Record<string, JsonValue>;
  temporal_diagnostics?: Record<string, JsonValue>;
  structural: Record<string, JsonValue> & {
    neutral_json_o2o_relation_count?: number;
  };
  counts: Record<string, JsonValue>;
  coverage: Record<string, JsonValue>;
  repair_effects: JsonValue[];
  issues: ValidationIssue[];
  structural_validity: RuntimeQualityLayer;
  schema_grounding: RuntimeQualityLayer;
  mapping_completeness: RuntimeQualityLayer;
  semantic_plausibility: RuntimeQualityLayer;
  ambiguity_and_uncertainty: RuntimeQualityLayer;
  issue_counts: {
    total: number;
    by_severity: Record<string, number>;
    by_stage: Record<string, number>;
  };
  unassessed_dimensions: string[];
  interpretation_limits: string[];
  benchmark_accuracy_included: false;
  generated_after_successful_export: boolean;
}

export interface ProcessSelection {
  selected_process_name: string;
  selected_candidate_id?: string | null;
  selection_mode: "automatic" | "human";
  justification: string;
  selected_candidate: ProcessCandidate;
  rejected_candidates_summary: string[];
}

export interface ExtractionBlueprint {
  target_process: string;
  object_types: JsonValue[];
  event_types: JsonValue[];
  timestamp_mappings: JsonValue[];
  event_to_object_relations: JsonValue[];
  object_to_object_relations: JsonValue[];
  attribute_mappings: JsonValue[];
  join_paths: JsonValue[];
  assumptions: string[];
  uncertainties: string[];
}

export interface IntermediateTable {
  name: string;
  purpose: string;
  columns: string[];
}

export interface SQLGenerationResult {
  mode: "deterministic" | "llm";
  generated_sql_statements: string[];
  intermediate_tables: IntermediateTable[];
  assumptions: string[];
  warnings: string[];
}

export interface ValidationIssue {
  issue_id: string;
  category:
    | "sql_validation"
    | "ocel_structural_validation"
    | "semantic_process_validation"
    | "blueprint_consistency_validation";
  severity: "info" | "warning" | "error";
  message: string;
  location?: string | null;
  suggested_fix?: string | null;
  blocking: boolean;
}

export interface ValidationReport {
  sql_validation: ValidationIssue[];
  ocel_structural_validation: ValidationIssue[];
  semantic_process_validation: ValidationIssue[];
  blueprint_consistency_validation: ValidationIssue[];
}

export interface LLMStatus {
  default_provider: string;
  default_model: string;
  available_models: string[];
  agent_1: {
    mode: string;
    provider: string;
    model: string;
    temperature: number;
    max_tokens: number;
  };
  agent_3: {
    mode: string;
    provider: string;
    model: string;
    temperature: number;
    max_tokens: number;
  };
  xai_api_key_present: boolean;
  xai_base_url: string;
  openrouter_api_key_present?: boolean;
  openrouter_base_url?: string;
  supported_providers?: string[];
  env_file: string;
  env_restart_required: boolean;
}

export interface LLMModelCatalogEntry {
  id: string;
  name: string;
  description?: string | null;
  model_provider: string;
  context_length?: number | null;
  input_price_per_token?: string | null;
  output_price_per_token?: string | null;
  request_price?: string | null;
  cache_read_price_per_token?: string | null;
  cache_write_price_per_token?: string | null;
  free: boolean;
  supported_parameters: string[];
  input_modalities: string[];
  output_modalities: string[];
  max_completion_tokens?: number | null;
  expiration_date?: string | null;
  compatible: boolean;
  incompatibility_reason?: string | null;
}

export interface LLMModelCatalog {
  provider: string;
  models: LLMModelCatalogEntry[];
  source: string;
  fetched_at?: string | null;
  stale: boolean;
  key_present: boolean;
  error?: string | null;
}

export interface WorkflowAgentDefaults {
  mode: Agent1Mode | Agent3Mode;
  provider: string;
  model: string;
  temperature: number;
  max_tokens: number;
}

export interface WorkflowDefaults {
  local_clock_policy?: "strict" | "preserve_local";
  dataset_id: string;
  manual_process_selection: boolean;
  agent_1: WorkflowAgentDefaults & { mode: Agent1Mode };
  agent_3: WorkflowAgentDefaults & { mode: Agent3Mode };
  enable_evidence: boolean;
  enable_enhanced_profiling: boolean;
  enable_adaptive_evidence: boolean;
  enable_sql_preview: boolean;
  enable_repair: boolean;
  max_repair_attempts: number;
  max_repair_attempts_min: number;
  max_repair_attempts_max: number;
  enable_candidate_repair: boolean;
  max_candidate_repair_attempts: number;
  candidate_repair_strategy: "targeted_llm";
  blueprint_repair_strategy: "deterministic_only" | "hybrid";
  enable_post_sql_repair: boolean;
  max_post_sql_repair_attempts: number;
  materialized_fanout_ratio_threshold: number;
  sample_limit: number;
  sample_limit_min: number;
  sample_limit_max: number;
  max_repair_iterations: number;
}

export type LLMProviderErrorCategory =
  | "missing_api_key"
  | "authentication_failed"
  | "model_unavailable_or_no_access"
  | "endpoint_not_found"
  | "rate_limited"
  | "provider_server_error"
  | "timeout"
  | "network_error"
  | "invalid_provider_response"
  | "unknown_provider_error";

export interface LLMProviderErrorPayload {
  type: "llm_provider_error";
  provider: string;
  model?: string | null;
  status_code?: number | null;
  category: LLMProviderErrorCategory;
  user_message: string;
  technical_message?: string | null;
  retryable: boolean;
  attempt_count: number;
  max_attempts?: number;
  request_timeout_seconds?: number | null;
  elapsed_seconds?: number | null;
  timeout_kind?: string | null;
  safe_details: Record<string, JsonValue>;
}

export interface WorkflowFailureDetails {
  type: string;
  stage: string;
  category: string;
  user_message: string;
  provider?: string | null;
  model?: string | null;
  status_code?: number | null;
  technical_message?: string | null;
  retryable: boolean;
  attempt_count: number;
  max_attempts?: number;
  request_timeout_seconds?: number | null;
  elapsed_seconds?: number | null;
  timeout_kind?: string | null;
  safe_details?: Record<string, JsonValue>;
}

export interface AgentStepTrace {
  step_name: string;
  agent_name: string;
  provider: string;
  model: string;
  requested_model?: string | null;
  actual_model?: string | null;
  model_provider?: string | null;
  upstream_provider?: string | null;
  provider_response_id?: string | null;
  temperature?: number | null;
  max_tokens?: number | null;
  prompt_template_path: string;
  prompt_template_version?: string | null;
  rendered_prompt: string;
  input_artifact_paths: string[];
  input_snapshot?: Record<string, JsonValue> | null;
  raw_response?: JsonValue;
  parsed_output?: JsonValue;
  execution_mode: "llm" | "mock" | "deterministic" | "fallback";
  output_source:
    | "llm_response"
    | "mock_generator"
    | "deterministic_generator"
    | "fallback_generator";
  parsing_skipped: boolean;
  llm_call_attempted: boolean;
  parsing_success: boolean | null;
  fallback_used: boolean;
  validation_errors: string[];
  started_at: string;
  finished_at: string;
  duration_ms: number;
  token_usage?: Record<string, JsonValue> | null;
  cost_usd?: number | null;
  cost_source?: "actual" | "estimated" | "unavailable";
  pricing_snapshot?: Record<string, JsonValue> | null;
  estimated_cost?: number | null;
  estimated_cost_usd?: number | null;
  estimated_cost_cents?: number | null;
  error_message?: string | null;
  provider_error?: LLMProviderErrorPayload | null;
  provider_attempt_count?: number;
}

export interface RepairAttempt {
  repair_iteration: number;
  issue_ids: string[];
  issue_codes?: string[];
  repair_target: string;
  repair_strategy?: string | null;
  operation_signature?: string | null;
  issue_signature?: string | null;
  input_artifact_signature?: string | null;
  output_artifact_signature?: string | null;
  attempt_artifact_paths?: Record<string, string>;
  prompt_used?: string | null;
  trace_reference?: string | null;
  operations_applied?: JsonValue[];
  validation_passed_after_repair?: boolean | null;
  termination_reason?: string | null;
  invalidates_downstream_artifacts?: boolean;
  downstream_artifacts_invalidated?: string[];
  no_op?: boolean;
  quality_gate_passed?: boolean | null;
  quality_gate_failures?: string[];
  issue_severity_weight_before?: number | null;
  issue_severity_weight_after?: number | null;
  error_message?: string | null;
  changes_made: string[];
  success: boolean;
  outcome_schema_version?: string;
  patch_applied?: boolean | null;
  trigger_issue_resolved?: boolean | null;
  stage_completed?: boolean | null;
  human_review_required?: boolean | null;
}

export interface RepairHistory {
  attempts: RepairAttempt[];
}

export type WorkflowStageStatus =
  | "pending"
  | "running"
  | "waiting"
  | "completed"
  | "failed"
  | "cancelled"
  | "skipped";

export interface WorkflowStageProgress {
  stage_id: string;
  title: string;
  status: WorkflowStageStatus;
  description?: string | null;
  started_at?: string | null;
  finished_at?: string | null;
  attempt?: number | null;
  max_attempts?: number | null;
}

export interface WorkflowProgress {
  revision: number;
  current_stage_id?: string | null;
  workflow_status: WorkflowRunState["status"];
  started_at: string;
  finished_at?: string | null;
  updated_at: string;
  stages: WorkflowStageProgress[];
}

export interface WorkflowRunState {
  local_clock_policy?: "strict" | "preserve_local";
  local_clock_policy_audit?: Record<string, JsonValue> | null;
  recovery_depth?: number;
  recovery_parent_run_id?: string | null;
  run_id: string;
  dataset_id: string;
  display_name?: string | null;
  git_commit_hash?: string | null;
  config: Record<string, JsonValue>;
  config_snapshot: Record<string, JsonValue>;
  workflow_variant: string;
  human_in_the_loop: boolean;
  manual_process_selection: boolean;
  manual_process_selection_consumed: boolean;
  selection_review_required?: boolean;
  selection_review_issue_ids?: string[];
  enable_repair: boolean;
  max_repair_attempts: number;
  enable_candidate_repair: boolean;
  max_candidate_repair_attempts: number;
  candidate_repair_strategy: "targeted_llm";
  blueprint_repair_strategy: "deterministic_only" | "hybrid";
  enable_post_sql_repair: boolean;
  max_post_sql_repair_attempts: number;
  materialized_fanout_ratio_threshold: number;
  max_repair_iterations: number;
  current_step: string;
  status:
    | "pending"
    | "running"
    | "waiting_for_process_selection"
    | "waiting_for_review"
    | "completed"
    | "failed"
    | "cancelled";
  progress?: WorkflowProgress | null;
  failure_reason?: string | null;
  failure_details?: WorkflowFailureDetails | null;
  total_estimated_cost_usd?: number | null;
  total_cost_usd?: number | null;
  total_actual_cost_usd?: number;
  total_prompt_tokens: number;
  total_completion_tokens: number;
  total_reasoning_tokens: number;
  total_cached_tokens?: number;
  total_cache_write_tokens?: number;
  total_tokens: number;
  schema_context?: SchemaContext | null;
  process_candidates?: ProcessCandidateList | null;
  candidate_coverage_report?: ProcessCandidateCoverageReport | null;
  process_selection?: ProcessSelection | null;
  original_selected_process_candidate?: ProcessCandidate | null;
  repaired_selected_process_candidate?: ProcessCandidate | null;
  final_selected_process_candidate?: ProcessCandidate | null;
  candidate_repair_history?: RepairHistory | null;
  blueprint_coverage_report?: BlueprintCoverageReport | null;
  original_extraction_blueprint?: ExtractionBlueprint | null;
  repaired_extraction_blueprint?: ExtractionBlueprint | null;
  extraction_blueprint?: ExtractionBlueprint | null;
  sql_generation_result?: SQLGenerationResult | null;
  sql_execution_results?: JsonValue[];
  validation_report?: ValidationReport | null;
  ocel_quality_report?: OCELQualityReport | null;
  repair_history?: RepairHistory | null;
  agent_traces: AgentStepTrace[];
  output_paths: Record<string, string>;
  created_at: string;
  updated_at: string;
}

export interface WorkflowRunSummary {
  run_id: string;
  dataset_id: string;
  current_step: string;
  status: WorkflowRunState["status"];
  created_at: string;
  updated_at: string;
  display_name?: string | null;
  selected_process_name?: string;
  agent_1_mode?: string;
  agent_3_mode?: string;
  manual_process_selection?: boolean;
  enable_repair?: boolean;
  max_repair_attempts?: number;
  enable_candidate_repair?: boolean;
  max_candidate_repair_attempts?: number;
  candidate_repair_strategy?: "targeted_llm";
  blueprint_repair_strategy?: "deterministic_only" | "hybrid";
  enable_post_sql_repair?: boolean;
  max_post_sql_repair_attempts?: number;
  sample_limit?: number;
  metadata_error?: string | null;
}

export interface WorkflowRunPage {
  items: WorkflowRunSummary[];
  page: number;
  page_size: number;
  total_items: number;
  total_pages: number;
}

export interface WorkflowRunStatus {
  run_id: string;
  status: WorkflowRunState["status"];
  current_step: string;
  progress?: WorkflowProgress | null;
  failure_reason?: string | null;
  failure_details?: WorkflowFailureDetails | null;
  selection_review_required: boolean;
  selection_review_issue_ids: string[];
  updated_at: string;
}

export interface WorkflowArtifactContent {
  artifact_id: string;
  media_type: string;
  value: unknown;
}

export interface EvidenceRoundOverview {
  stage: "agent_1" | "agent_3";
  round_id: string;
  round_number: number;
  status: string;
  stop_reason?: string | null;
  need_count: number;
  request_count: number;
  evidence_count: number;
  started_at: string;
  completed_at?: string | null;
}

export interface EvidenceStageOverview {
  stage: "agent_1" | "agent_3";
  status: string;
  stop_reason?: string | null;
  policy_snapshot: Record<string, JsonValue>;
  budget_ledger: Record<string, JsonValue>;
  rounds: EvidenceRoundOverview[];
}

export interface EvidenceOverviewResponse {
  run_id: string;
  stages: EvidenceStageOverview[];
}

export interface EvidenceRoundDetailResponse {
  run_id: string;
  stage: "agent_1" | "agent_3";
  round: EvidenceRoundOverview;
  questions: Array<Record<string, JsonValue>>;
  probes: Array<Record<string, JsonValue>>;
  controller_proofs?: Array<Record<string, JsonValue>>;
  statistical_summaries: Array<Record<string, JsonValue>>;
  assessments: Array<Record<string, JsonValue>>;
  interpretations: Array<Record<string, JsonValue>>;
  decisions: Array<Record<string, JsonValue>>;
  resource_usage: Record<string, JsonValue>;
  cache: Record<string, number>;
  provider: Record<string, JsonValue>;
  policy_snapshot: Record<string, JsonValue>;
  budget_ledger: Record<string, JsonValue>;
}

export type Agent1Mode = "mock" | "llm";
export type Agent3Mode = "deterministic" | "mock" | "llm";

export interface WorkflowRunRequest {
  local_clock_policy?: "strict" | "preserve_local";
  run_id?: string;
  dataset_id: string;
  human_in_the_loop?: boolean;
  manual_process_selection?: boolean;
  selected_process_name?: string;
  selected_candidate_id?: string;
  agent_1_mode?: Agent1Mode;
  agent_3_mode?: Agent3Mode;
  agent_1_provider?: string;
  agent_3_provider?: string;
  agent_1_model?: string;
  agent_3_model?: string;
  enable_evidence?: boolean;
  enable_enhanced_profiling?: boolean;
  enable_adaptive_evidence?: boolean;
  enable_sql_preview?: boolean;
  enable_repair?: boolean;
  max_repair_attempts?: number;
  enable_candidate_repair?: boolean;
  max_candidate_repair_attempts?: number;
  candidate_repair_strategy?: "targeted_llm";
  blueprint_repair_strategy?: "deterministic_only" | "hybrid";
  enable_post_sql_repair?: boolean;
  max_post_sql_repair_attempts?: number;
  sample_limit?: number;
}

export interface WorkflowProcessSelectionRequest {
  selected_candidate_id?: string;
  selected_process_name?: string;
}
export interface WorkflowRunUpdateRequest {
  display_name?: string | null;
  title?: string | null;
}

export interface WorkflowRunDeleteResponse {
  run_id: string;
  deleted: boolean;
  message: string;
}
