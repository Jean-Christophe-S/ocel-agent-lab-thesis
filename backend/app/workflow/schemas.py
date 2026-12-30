from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from app.config import MODEL_ID_PATTERN_TEXT
from app.domain.extraction_input import ExtractionInputContext

Agent1Mode = Literal["mock", "llm"]
Agent3Mode = Literal["deterministic", "mock", "llm"]
CandidateRepairStrategy = Literal["targeted_llm"]
BlueprintRepairStrategy = Literal["deterministic_only", "hybrid"]

DEFAULT_DATASET_ID = "mock_order_to_cash"
DEFAULT_SAMPLE_LIMIT = 5
SAMPLE_LIMIT_MIN = 0
SAMPLE_LIMIT_MAX = 25
MAX_REPAIR_ATTEMPTS_MIN = 0
MAX_REPAIR_ATTEMPTS_MAX = 10


class WorkflowRunRequest(BaseModel):
    extraction_input_context: ExtractionInputContext | None = None
    local_clock_policy: Literal["strict", "preserve_local"] | None = None
    enable_review_pause: bool = False
    dataset_id: str = DEFAULT_DATASET_ID
    human_in_the_loop: bool | None = None
    manual_process_selection: bool | None = None
    selected_process_name: str | None = None
    selected_candidate_id: str | None = None
    agent_1_mode: Agent1Mode | None = None
    agent_3_mode: Agent3Mode | None = None
    agent_1_provider: str | None = Field(default=None, pattern=r"^[a-z0-9_-]+$")
    agent_3_provider: str | None = Field(default=None, pattern=r"^[a-z0-9_-]+$")
    agent_1_model: str | None = Field(
        default=None,
        min_length=1,
        max_length=200,
        pattern=MODEL_ID_PATTERN_TEXT,
    )
    agent_3_model: str | None = Field(
        default=None,
        min_length=1,
        max_length=200,
        pattern=MODEL_ID_PATTERN_TEXT,
    )
    enable_evidence: bool | None = None
    enable_enhanced_profiling: bool | None = None
    enable_adaptive_evidence: bool | None = None
    enable_sql_preview: bool | None = None
    enable_repair: bool | None = None
    max_repair_attempts: int | None = Field(
        default=None,
        ge=MAX_REPAIR_ATTEMPTS_MIN,
        le=MAX_REPAIR_ATTEMPTS_MAX,
    )
    enable_candidate_repair: bool | None = None
    max_candidate_repair_attempts: int | None = Field(
        default=None,
        ge=MAX_REPAIR_ATTEMPTS_MIN,
        le=MAX_REPAIR_ATTEMPTS_MAX,
    )
    candidate_repair_strategy: CandidateRepairStrategy | None = None
    blueprint_repair_strategy: BlueprintRepairStrategy | None = None
    enable_post_sql_repair: bool | None = None
    max_post_sql_repair_attempts: int | None = Field(
        default=None,
        ge=MAX_REPAIR_ATTEMPTS_MIN,
        le=MAX_REPAIR_ATTEMPTS_MAX,
    )
    run_id: str | None = None
    sample_limit: int = Field(
        default=DEFAULT_SAMPLE_LIMIT,
        ge=SAMPLE_LIMIT_MIN,
        le=SAMPLE_LIMIT_MAX,
    )


class RecoveryRequest(BaseModel):
    run_id: str | None = None
    acknowledge_new_attempt: bool = False
    proposal_id: str | None = None
    auto_diagnose: bool = False
    feedback: str = Field(default="", max_length=4000)


class ReviewProposalRequest(BaseModel):
    feedback: str = Field(default="", max_length=4000)


class Agent1WorkflowDefaults(BaseModel):
    mode: Agent1Mode
    provider: str
    model: str
    temperature: float
    max_tokens: int = Field(ge=1)


class Agent3WorkflowDefaults(BaseModel):
    mode: Agent3Mode
    provider: str
    model: str
    temperature: float
    max_tokens: int = Field(ge=1)


class WorkflowDefaultsResponse(BaseModel):
    local_clock_policy: Literal["strict", "preserve_local"] = "strict"
    dataset_id: str
    manual_process_selection: bool
    agent_1: Agent1WorkflowDefaults
    agent_3: Agent3WorkflowDefaults
    enable_evidence: bool = False
    enable_enhanced_profiling: bool = False
    enable_adaptive_evidence: bool = False
    enable_sql_preview: bool = False
    enable_repair: bool
    max_repair_attempts: int = Field(
        ge=MAX_REPAIR_ATTEMPTS_MIN,
        le=MAX_REPAIR_ATTEMPTS_MAX,
    )
    max_repair_attempts_min: int = MAX_REPAIR_ATTEMPTS_MIN
    max_repair_attempts_max: int = MAX_REPAIR_ATTEMPTS_MAX
    enable_candidate_repair: bool
    max_candidate_repair_attempts: int = Field(
        ge=MAX_REPAIR_ATTEMPTS_MIN,
        le=MAX_REPAIR_ATTEMPTS_MAX,
    )
    candidate_repair_strategy: CandidateRepairStrategy
    blueprint_repair_strategy: BlueprintRepairStrategy
    enable_post_sql_repair: bool
    max_post_sql_repair_attempts: int = Field(
        ge=MAX_REPAIR_ATTEMPTS_MIN,
        le=MAX_REPAIR_ATTEMPTS_MAX,
    )
    materialized_fanout_ratio_threshold: float = Field(gt=1.0)
    sample_limit: int = Field(ge=SAMPLE_LIMIT_MIN, le=SAMPLE_LIMIT_MAX)
    sample_limit_min: int = SAMPLE_LIMIT_MIN
    sample_limit_max: int = SAMPLE_LIMIT_MAX
    max_repair_iterations: int = Field(ge=0)


class WorkflowProcessSelectionRequest(BaseModel):
    selected_candidate_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=100,
    )
    selected_process_name: str | None = Field(
        default=None,
        min_length=1,
        max_length=200,
    )

    @model_validator(mode="after")
    def require_candidate_reference(self):
        if self.selected_candidate_id is None and self.selected_process_name is None:
            raise ValueError(
                "selected_candidate_id or legacy selected_process_name is required"
            )
        return self


class WorkflowRunUpdateRequest(BaseModel):
    display_name: str | None = Field(default=None, max_length=120)
    title: str | None = Field(default=None, max_length=120)


class WorkflowRunDeleteResponse(BaseModel):
    run_id: str
    deleted: bool
    message: str


class WorkflowRunSummary(BaseModel):
    run_id: str
    dataset_id: str
    current_step: str
    status: str
    created_at: datetime
    updated_at: datetime
    display_name: str | None = None
    selected_process_name: str | None = None
    agent_1_mode: str | None = None
    agent_3_mode: str | None = None
    manual_process_selection: bool | None = None
    enable_repair: bool | None = None
    max_repair_attempts: int | None = Field(default=None, ge=0)
    enable_candidate_repair: bool | None = None
    max_candidate_repair_attempts: int | None = Field(default=None, ge=0)
    candidate_repair_strategy: CandidateRepairStrategy | None = None
    blueprint_repair_strategy: BlueprintRepairStrategy | None = None
    enable_post_sql_repair: bool | None = None
    max_post_sql_repair_attempts: int | None = Field(default=None, ge=0)
    sample_limit: int | None = Field(default=None, ge=0)
    metadata_error: str | None = None


class WorkflowRunPage(BaseModel):
    items: list[WorkflowRunSummary]
    page: int = Field(ge=1)
    page_size: int = Field(ge=1, le=100)
    total_items: int = Field(ge=0)
    total_pages: int = Field(ge=0)


class WorkflowRunStatus(BaseModel):
    run_id: str
    status: str
    current_step: str
    progress: dict[str, Any] | None = None
    failure_reason: str | None = None
    failure_details: dict[str, Any] | None = None
    selection_review_required: bool = False
    selection_review_issue_ids: list[str] = Field(default_factory=list)
    updated_at: datetime


class WorkflowArtifactContent(BaseModel):
    artifact_id: str
    media_type: str
    value: Any


class EvidenceRoundOverview(BaseModel):
    stage: Literal["agent_1", "agent_3"]
    round_id: str
    round_number: int = Field(ge=1)
    status: str
    stop_reason: str | None = None
    need_count: int = Field(ge=0)
    request_count: int = Field(ge=0)
    evidence_count: int = Field(ge=0)
    started_at: datetime
    completed_at: datetime | None = None


class EvidenceStageOverview(BaseModel):
    stage: Literal["agent_1", "agent_3"]
    status: str
    stop_reason: str | None = None
    policy_snapshot: dict[str, Any]
    budget_ledger: dict[str, Any]
    rounds: list[EvidenceRoundOverview]


class EvidenceOverviewResponse(BaseModel):
    run_id: str
    stages: list[EvidenceStageOverview]


class EvidenceRoundDetailResponse(BaseModel):
    run_id: str
    stage: Literal["agent_1", "agent_3"]
    round: EvidenceRoundOverview
    questions: list[dict[str, Any]]
    probes: list[dict[str, Any]]
    controller_proofs: list[dict[str, Any]] = Field(default_factory=list)
    statistical_summaries: list[dict[str, Any]]
    assessments: list[dict[str, Any]]
    interpretations: list[dict[str, Any]]
    decisions: list[dict[str, Any]]
    resource_usage: dict[str, Any]
    cache: dict[str, int]
    provider: dict[str, Any]
    policy_snapshot: dict[str, Any]
    budget_ledger: dict[str, Any]
