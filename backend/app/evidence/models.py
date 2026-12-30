from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import Field, field_validator, model_validator

from app.domain.models import (
    ArtifactModel,
    AttributeMapping,
    CoverageDecision,
    EventIdentityRule,
    EventMapping,
    EventObjectMapping,
    ExtractionBlueprint,
    JoinPath,
    JsonValue,
    ObjectMapping,
    ObjectObjectMapping,
    ProcessCandidate,
    SchemaContext,
    SchemaEvidenceCatalog,
)


class EvidenceStage(StrEnum):
    AGENT_1 = "agent_1"
    AGENT_3 = "agent_3"
    VALIDATION = "validation"
    SQL_PREVIEW = "sql_preview"


class EvidenceQuestionType(StrEnum):
    REPRESENTATIVE_VALUES = "representative_values"
    VALUE_DIVERSE_SAMPLE = "value_diverse_sample"
    VALUE_DISTRIBUTION = "value_distribution"
    TOP_VALUES = "top_values"
    RARE_VALUES = "rare_values"
    NULL_DISTRIBUTION = "null_distribution"
    DISTINCT_COUNT = "distinct_count"
    CANDIDATE_KEY = "candidate_key"
    TIMESTAMP_PROFILE = "timestamp_profile"
    STATUS_TRANSITION = "status_transition"
    JSON_PROFILE = "json_profile"
    RELATION_COVERAGE = "relation_coverage"
    ORPHANS = "orphans"
    JOIN_CARDINALITY = "join_cardinality"
    FAN_OUT = "fan_out"
    VALUE_COOCCURRENCE = "value_cooccurrence"
    DUPLICATE_EVIDENCE = "duplicate_evidence"
    DUPLICATES = "duplicates"
    SOURCE_OVERLAP = "source_overlap"
    VERSION_SEQUENCE = "version_sequence"
    CHANGE_DETECTION = "change_detection"
    DOCUMENT_FLOW = "document_flow"


class EvidenceResultShape(StrEnum):
    ROWS = "rows"
    SCALAR = "scalar"
    DISTRIBUTION = "distribution"
    RELATION_METRICS = "relation_metrics"


class EvidencePriority(StrEnum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    BLOCKING = "blocking"


class EvidenceCacheStatus(StrEnum):
    DISABLED = "disabled"
    MISS = "miss"
    HIT = "hit"
    STORED = "stored"


class EvidenceProbeStatus(StrEnum):
    COMPLETED = "completed"
    CACHE_HIT = "cache_hit"
    FAILED = "failed"


class EvidenceLoopStatus(StrEnum):
    NOT_STARTED = "not_started"
    RUNNING = "running"
    COMPLETED = "completed"
    INTERRUPTED = "interrupted"
    STOPPED = "stopped"


class EvidenceInvocationStatus(StrEnum):
    PLANNED = "planned"
    IN_FLIGHT = "in_flight"
    COMPLETED = "completed"
    INTERRUPTED = "interrupted"
    FAILED = "failed"


class EvidenceAccessScope(ArtifactModel):
    """Isolation boundary for evidence persistence and reuse."""

    run_id: str = Field(min_length=1, max_length=128)
    user_id: str | None = Field(default=None, min_length=1, max_length=128)
    tenant_id: str | None = Field(default=None, min_length=1, max_length=128)

    @property
    def statistics_boundary(self) -> str:
        if self.tenant_id and self.user_id:
            return f"tenant:{self.tenant_id}:user:{self.user_id}"
        return f"run:{self.run_id}"

    @property
    def raw_boundary(self) -> str:
        # Raw samples never cross a run boundary, even if statistics may be shared
        # within a future authenticated tenant/user boundary.
        return f"run:{self.run_id}"


class EvidenceBudgetRequest(ArtifactModel):
    queries: int = Field(default=1, ge=0)
    database_milliseconds: int = Field(default=0, ge=0)
    rows: int = Field(default=0, ge=0)
    bytes: int = Field(default=0, ge=0)
    cells: int = Field(default=0, ge=0)
    prompt_tokens: int = Field(default=0, ge=0)
    provider_calls: int = Field(default=0, ge=0)
    provider_worst_case_usd: float = Field(default=0.0, ge=0)


class JsonReferenceFocus(ArtifactModel):
    """Observed literal family, never an arbitrary JSON expression or SQL filter."""

    array_path: str = Field(
        pattern=r"^\$(?:\.[A-Za-z_][A-Za-z0-9_]*)*$", max_length=256
    )
    value_prefix: str = Field(
        pattern=r"^[A-Za-z][A-Za-z0-9._:/-]*[-:/_]$", max_length=128
    )

    @field_validator("array_path")
    @classmethod
    def _no_sensitive_path(cls, value: str) -> str:
        if any(
            word in value.lower()
            for word in (
                "password",
                "secret",
                "token",
                "private_key",
                "credential",
                "api_key",
            )
        ):
            raise ValueError("Sensitive JSON paths cannot be profiled.")
        return value


class JsonReferencePairFocus(ArtifactModel):
    """Two observed literal families at one array path; not a semantic relation."""

    array_path: str = Field(
        pattern=r"^\$(?:\.[A-Za-z_][A-Za-z0-9_]*)*$", max_length=256
    )
    left_value_prefix: str = Field(
        pattern=r"^[A-Za-z][A-Za-z0-9._:/-]*[-:/_]$", max_length=128
    )
    right_value_prefix: str = Field(
        pattern=r"^[A-Za-z][A-Za-z0-9._:/-]*[-:/_]$", max_length=128
    )

    @model_validator(mode="after")
    def _distinct_safe_families(self) -> "JsonReferencePairFocus":
        for prefix in (self.left_value_prefix, self.right_value_prefix):
            JsonReferenceFocus(array_path=self.array_path, value_prefix=prefix)
        if self.left_value_prefix == self.right_value_prefix:
            raise ValueError("JSON pair evidence requires two distinct families.")
        if self.left_value_prefix.startswith(
            self.right_value_prefix
        ) or self.right_value_prefix.startswith(self.left_value_prefix):
            raise ValueError("JSON pair families cannot have overlapping prefixes.")
        return self


class EvidenceNeed(ArtifactModel):
    need_id: str = Field(min_length=1, max_length=160)
    stage: EvidenceStage
    requesting_component: str = Field(min_length=1, max_length=120)
    question_type: EvidenceQuestionType = Field(
        description=(
            "status_transition, version_sequence and change_detection are legacy "
            "labels with no executable deterministic probe; do not request them. "
            "value_cooccurrence is ONLY a typed JSON-array pair probe: one table, "
            "one JSON column and non-null reference_pair_focus are required. "
            "For joint scalar-column frequencies use value_distribution or "
            "value_diverse_sample instead. relation_coverage/source_overlap "
            "compare ordered scalar/composite column tuples; they do not expand "
            "JSON arrays. Natural-language questions do not add SQL filters."
        )
    )
    question: str = Field(min_length=1, max_length=2_000)
    rationale: str = Field(min_length=1, max_length=4_000)
    triggering_issue_ids: list[str] = Field(default_factory=list)
    decision_to_support: str = Field(min_length=1, max_length=1_000)
    tables: list[str] = Field(default_factory=list)
    columns: dict[str, list[str]] = Field(default_factory=dict)
    join_key_columns: dict[str, list[str]] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description=(
            "DOCUMENT_FLOW with ROWS only: exactly two declared tables mapped to "
            "equally sized, nonempty ordered equality keys. Each key must be an "
            "existing selected column. columns selects the independent bounded "
            "scalar payload on each side; payload widths may differ. This is "
            "paired context, never identity, direction, unit or relation proof. "
            "Omit for legacy document_flow and all other probe types."
        ),
    )
    decision_item_ids: list[str] = Field(default_factory=list, max_length=24)
    reference_focus: JsonReferenceFocus | None = Field(
        default=None,
        description=(
            "Only for question_type=json_profile with exactly one table and "
            "exactly one JSON column. Omit or set null for all other question "
            "types, including value_diverse_sample and relation_coverage. "
            "This field does not add filtering to other probe types."
        ),
    )
    reference_pair_focus: JsonReferencePairFocus | None = Field(
        default=None,
        description=(
            "Only for question_type=value_cooccurrence with exactly one table "
            "and exactly one JSON column; reference_focus must be null. "
            "Do not add timestamp/discriminator columns to this focused probe. "
            "Request other column context in a separate supported probe."
        ),
    )
    join_path_candidate_ids: list[str] = Field(default_factory=list)
    expected_result_shape: EvidenceResultShape
    priority: EvidencePriority = EvidencePriority.NORMAL
    confidence_before: float | None = Field(default=None, ge=0, le=1)
    blocking: bool = False

    @field_validator(
        "triggering_issue_ids",
        "tables",
        "join_path_candidate_ids",
        "decision_item_ids",
    )
    @classmethod
    def _unique_values(cls, values: list[str]) -> list[str]:
        if len(values) != len(set(values)):
            raise ValueError("Evidence identifiers and table names must be unique.")
        return values

    @model_validator(mode="after")
    def _columns_reference_tables(self) -> "EvidenceNeed":
        unknown = set(self.columns) - set(self.tables)
        if unknown:
            raise ValueError("Evidence columns must reference declared tables.")
        _validate_document_flow_join_keys(
            self.question_type,
            self.tables,
            self.columns,
            self.join_key_columns,
            self.expected_result_shape,
        )
        if self.reference_focus is not None and (
            self.question_type != EvidenceQuestionType.JSON_PROFILE
            or len(self.tables) != 1
            or len(self.columns.get(self.tables[0], [])) != 1
        ):
            raise ValueError("Reference focus requires a single-column JSON profile.")
        if self.reference_pair_focus is not None and (
            self.question_type != EvidenceQuestionType.VALUE_COOCCURRENCE
            or len(self.tables) != 1
            or len(self.columns.get(self.tables[0], [])) != 1
            or self.reference_focus is not None
        ):
            raise ValueError(
                "Reference pair focus requires single-column value cooccurrence."
            )
        return self


def validate_inference_evidence_needs(
    needs: list[EvidenceNeed],
    *,
    schema: SchemaContext | dict | None = None,
    catalog: SchemaEvidenceCatalog | dict | None = None,
) -> None:
    """Catch unsupported new requests before execution, retaining legacy loading.

    This is an inference boundary check, not a persisted-artifact validator:
    historical failed requests must remain readable and auditable.
    """
    if not needs:
        return

    from app.evidence.probes import DeterministicProbeCompiler
    from app.evidence.profiling import SUPPORTED_PROBES, EvidenceProfiler

    if schema is not None:
        schema = SchemaContext.model_validate(schema)
    if catalog is not None:
        catalog = SchemaEvidenceCatalog.model_validate(catalog)

    for need in needs:
        if need.question_type not in SUPPORTED_PROBES:
            raise ValueError(
                f"Evidence need {need.need_id}: no deterministic probe supports "
                f"{need.question_type.value}. Supported types: "
                + ", ".join(sorted(item.value for item in SUPPORTED_PROBES))
                + ". Request only an applicable supported observation; do not "
                "invent query semantics or treat this validation as source evidence."
            )
        if (
            need.question_type == EvidenceQuestionType.VALUE_COOCCURRENCE
            and need.reference_pair_focus is None
        ):
            raise ValueError(
                f"Evidence need {need.need_id}: value_cooccurrence requires "
                "reference_pair_focus on one JSON column. For scalar-column "
                "joint frequencies request value_distribution or "
                "value_diverse_sample; do not invent JSON focus."
            )
        if schema is not None:
            # Compile only: no database, cache, execution service or budget is
            # touched. Use the same path/key resolution and focus prerequisites
            # as runtime, so a repair cannot silently acquire new semantics.
            policy = EvidencePolicy()
            try:
                plan = EvidenceProfiler().plan_tier2(
                    need=need,
                    run_id="inference-validation",
                    dataset_id="inference-validation",
                    dataset_hash="sha256:" + "0" * 64,
                    policy=policy,
                    catalog=catalog,
                )
                for request in plan.requests:
                    DeterministicProbeCompiler().compile(request, schema, policy)
            except ValueError as exc:
                raise ValueError(
                    f"Evidence need {need.need_id} ({need.question_type.value}): "
                    f"{exc} This is request validation, not new source evidence. "
                    "Use only observed context; do not invent keys or JSON focus."
                ) from exc


class EvidenceRequest(ArtifactModel):
    request_id: str = Field(min_length=1, max_length=160)
    need_id: str = Field(min_length=1, max_length=160)
    run_id: str = Field(min_length=1, max_length=128)
    stage: EvidenceStage
    dataset_id: str = Field(min_length=1, max_length=128)
    dataset_hash: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    policy_version: str = Field(min_length=1, max_length=64)
    probe_version: str = Field(min_length=1, max_length=64)
    probe_type: EvidenceQuestionType
    tier: Literal[0, 1, 2]
    tables: list[str] = Field(min_length=1)
    columns: dict[str, list[str]] = Field(default_factory=dict)
    join_key_columns: dict[str, list[str]] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    join_path_candidate_ids: list[str] = Field(default_factory=list)
    parameters: dict[str, JsonValue] = Field(default_factory=dict)
    expected_result_shape: EvidenceResultShape
    access_scope: EvidenceAccessScope
    budget_request: EvidenceBudgetRequest = Field(default_factory=EvidenceBudgetRequest)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @model_validator(mode="after")
    def _scope_and_columns_are_consistent(self) -> "EvidenceRequest":
        if self.access_scope.run_id != self.run_id:
            raise ValueError("Evidence request and access scope run IDs must match.")
        if set(self.columns) - set(self.tables):
            raise ValueError("Evidence columns must reference declared tables.")
        _validate_document_flow_join_keys(
            self.probe_type,
            self.tables,
            self.columns,
            self.join_key_columns,
            self.expected_result_shape,
        )
        return self


def _validate_document_flow_join_keys(probe_type, tables, columns, keys, shape):
    """An optional explicit join does not change any other probe's semantics."""
    if keys is None:
        return
    if probe_type != EvidenceQuestionType.DOCUMENT_FLOW:
        raise ValueError("join_key_columns is only supported by document_flow.")
    if shape != EvidenceResultShape.ROWS:
        raise ValueError("Paired document_flow context requires ROWS shape.")
    if len(tables) != 2 or len(set(tables)) != 2 or set(keys) != set(tables):
        raise ValueError(
            "Paired document_flow requires exactly two distinct tables and their keys."
        )
    widths = []
    for table in tables:
        selected, join = columns.get(table, []), keys[table]
        if not join or len(join) != len(set(join)):
            raise ValueError("Join key columns must be nonempty and distinct.")
        if (
            not selected
            or len(selected) != len(set(selected))
            or not set(join) <= set(selected)
        ):
            raise ValueError(
                "Every join key must be an explicitly selected column in its table."
            )
        widths.append(len(join))
    if widths[0] != widths[1]:
        raise ValueError(
            "Join keys require equal widths and exact positional correspondence."
        )


class RawProbeResult(ArtifactModel):
    """Database output and execution metadata only; no semantic assessment."""

    evidence_id: str = Field(min_length=1, max_length=160)
    request_id: str = Field(min_length=1, max_length=160)
    request_signature: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    dataset_hash: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    policy_version: str
    probe_version: str
    probe_type: EvidenceQuestionType
    reference_focus: JsonReferenceFocus | None = None
    reference_pair_focus: JsonReferencePairFocus | None = None
    normalized_query: str
    parameter_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    tables: list[str]
    columns: list[str]
    rows: list[dict[str, JsonValue]]
    row_count: int = Field(ge=0)
    rows_returned: int = Field(ge=0)
    bytes_returned: int = Field(ge=0)
    cells_returned: int = Field(ge=0)
    database_milliseconds: int = Field(ge=0)
    result_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    truncated: bool
    cache_status: EvidenceCacheStatus = EvidenceCacheStatus.MISS
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @model_validator(mode="after")
    def _result_counts_are_consistent(self) -> "RawProbeResult":
        if self.rows_returned != len(self.rows):
            raise ValueError("rows_returned must match the bounded row payload.")
        if self.row_count < self.rows_returned:
            raise ValueError("row_count cannot be smaller than rows_returned.")
        return self


class StatisticalEvidenceSummary(ArtifactModel):
    """Deterministic statistics without semantic support/confidence claims."""

    summary_id: str = Field(min_length=1, max_length=160)
    evidence_id: str = Field(min_length=1, max_length=160)
    raw_result_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    method: str = Field(min_length=1, max_length=160)
    method_version: str = Field(min_length=1, max_length=64)
    metrics: dict[str, JsonValue]
    sample_digest: str | None = Field(
        default=None,
        pattern=r"^sha256:[0-9a-f]{64}$",
    )
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class EvidenceProfilingPlan(ArtifactModel):
    """Deterministic, bounded selection of profiling work for one tier."""

    plan_id: str = Field(min_length=1, max_length=160)
    dataset_id: str = Field(min_length=1, max_length=128)
    dataset_hash: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    tier: Literal[1, 2]
    relevant_tables: list[str] = Field(min_length=1)
    relevant_columns: dict[str, list[str]] = Field(default_factory=dict)
    requests: list[EvidenceRequest]
    truncated: bool = False
    rationale: str = Field(min_length=1, max_length=2_000)

    @model_validator(mode="after")
    def _scope_is_consistent(self) -> "EvidenceProfilingPlan":
        if set(self.relevant_columns) - set(self.relevant_tables):
            raise ValueError("Relevant columns must reference relevant tables.")
        if any(request.tier != self.tier for request in self.requests):
            raise ValueError("Profiling plan requests must use the plan tier.")
        if any(request.dataset_id != self.dataset_id for request in self.requests):
            raise ValueError("Profiling plan requests must use the plan dataset.")
        if any(request.dataset_hash != self.dataset_hash for request in self.requests):
            raise ValueError("Profiling plan requests must use the plan dataset hash.")
        return self


class EvidenceProbeExecution(ArtifactModel):
    """Run-owned record of one deterministic probe or statistics cache hit."""

    execution_id: str = Field(min_length=1, max_length=160)
    request_id: str = Field(min_length=1, max_length=160)
    request_signature: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    query_signature: str | None = Field(
        default=None,
        pattern=r"^sha256:[0-9a-f]{64}$",
    )
    status: EvidenceProbeStatus
    cache_status: EvidenceCacheStatus
    evidence_id: str | None = Field(default=None, min_length=1, max_length=160)
    summary_id: str | None = Field(default=None, min_length=1, max_length=160)
    actual_usage: "EvidenceResourceUsage" = Field(
        default_factory=lambda: EvidenceResourceUsage()
    )
    budget_ledger: "EvidenceBudgetLedger"
    remaining_budget: "EvidenceResourceUsage"
    artifact_paths: list[str] = Field(default_factory=list)
    error_code: str | None = Field(default=None, min_length=1, max_length=160)
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    completed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


CandidateRevisionAction = Literal[
    "add_event_hint",
    "add_assumption",
    "add_risk",
    "set_timestamp_disposition",
    "accept_no_change",
]


class CandidateRevisionOperation(ArtifactModel):
    operation_id: str = Field(min_length=1, max_length=160)
    action: CandidateRevisionAction
    candidate_id: str = Field(min_length=1, max_length=160)
    evidence_ids: list[str] = Field(min_length=1)
    summary_ids: list[str] = Field(min_length=1)
    rationale: str = Field(min_length=1, max_length=2_000)
    event_type: str | None = Field(default=None, min_length=1, max_length=200)
    source_table: str | None = Field(default=None, min_length=1, max_length=200)
    timestamp_column: str | None = Field(default=None, min_length=1, max_length=200)
    confidence: float | None = Field(default=None, ge=0, le=1)
    text: str | None = Field(default=None, min_length=1, max_length=2_000)
    timestamp_evidence_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=240,
    )
    timestamp_disposition: (
        Literal[
            "mapped_to_event",
            "excluded_planned",
            "excluded_technical",
            "excluded_out_of_scope",
            "unresolved",
        ]
        | None
    ) = None

    @model_validator(mode="after")
    def _fields_match_action(self) -> "CandidateRevisionOperation":
        structured_event_fields = (
            self.event_type,
            self.source_table,
            self.timestamp_column,
            self.confidence,
        )
        if self.action == "add_event_hint" and not all(
            (*structured_event_fields[:3], self.confidence is not None)
        ):
            raise ValueError("add_event_hint requires all structured event fields")
        if self.action in {"add_assumption", "add_risk"} and self.text is None:
            raise ValueError(f"{self.action} requires text")
        if self.action == "set_timestamp_disposition" and not all(
            (self.timestamp_evidence_id, self.timestamp_disposition)
        ):
            raise ValueError(
                "set_timestamp_disposition requires evidence and disposition"
            )
        if self.timestamp_disposition == "mapped_to_event" and self.event_type is None:
            raise ValueError("mapped_to_event requires event_type")
        if self.action == "add_event_hint" and any(
            (self.text, self.timestamp_evidence_id, self.timestamp_disposition)
        ):
            raise ValueError("add_event_hint contains unsupported fields")
        if self.action in {"add_assumption", "add_risk"} and any(
            (
                *structured_event_fields,
                self.timestamp_evidence_id,
                self.timestamp_disposition,
            )
        ):
            raise ValueError(f"{self.action} contains unsupported fields")
        if self.action == "set_timestamp_disposition" and any(
            (self.source_table, self.timestamp_column, self.confidence, self.text)
        ):
            raise ValueError("set_timestamp_disposition contains unsupported fields")
        if self.action == "accept_no_change" and any(
            (
                *structured_event_fields,
                self.text,
                self.timestamp_evidence_id,
                self.timestamp_disposition,
            )
        ):
            raise ValueError("accept_no_change contains unsupported fields")
        return self


class CandidateRevisionPlan(ArtifactModel):
    plan_id: str = Field(min_length=1, max_length=160)
    input_artifact_signature: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    operations: list[CandidateRevisionOperation] = Field(default_factory=list)
    triggering_evidence_ids: list[str] = Field(default_factory=list)
    triggering_summary_ids: list[str] = Field(default_factory=list)


class CandidateEvidenceRevisionEnvelope(ArtifactModel):
    revision_plan: CandidateRevisionPlan
    additional_candidates: list[ProcessCandidate] = Field(
        default_factory=list, max_length=3
    )
    evidence_needs: list[EvidenceNeed] = Field(default_factory=list, max_length=3)
    unresolved_decisions: list[str] = Field(default_factory=list)
    rationale: str = Field(min_length=1, max_length=4_000)


BlueprintComponentKind = Literal[
    "identity_rule",
    "coverage_decision",
    "scope",
    "object_mapping",
    "event_mapping",
    "event_object_mapping",
    "object_object_mapping",
    "attribute_mapping",
    "join_path",
    "filter",
    "assumption",
    "uncertainty",
]


class PartialBlueprintProposal(ArtifactModel):
    event_identity_rules: list[EventIdentityRule] = Field(
        default_factory=list, exclude_if=lambda v: not v
    )
    coverage_decisions: list[CoverageDecision] = Field(
        default_factory=list, exclude_if=lambda v: not v
    )
    target_process: str = Field(min_length=1, max_length=240)
    extraction_scope: str | None = Field(default=None, min_length=1)
    object_mappings: list[ObjectMapping] = Field(default_factory=list)
    event_mappings: list[EventMapping] = Field(default_factory=list)
    event_to_object_mappings: list[EventObjectMapping] = Field(default_factory=list)
    object_to_object_mappings: list[ObjectObjectMapping] = Field(default_factory=list)
    attribute_mappings: list[AttributeMapping] = Field(default_factory=list)
    join_paths: list[JoinPath] = Field(default_factory=list)
    filters: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)

    @classmethod
    def from_blueprint(
        cls,
        blueprint: ExtractionBlueprint,
    ) -> "PartialBlueprintProposal":
        return cls.model_validate(blueprint.model_dump(mode="python"))


class BlueprintPlanningEnvelope(ArtifactModel):
    plan_id: str = Field(min_length=1, max_length=160)
    input_artifact_signature: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    partial_blueprint_proposal: PartialBlueprintProposal
    evidence_needs: list[EvidenceNeed] = Field(default_factory=list, max_length=3)
    unresolved_decisions: list[str] = Field(default_factory=list)
    executable_blueprint: ExtractionBlueprint | None = None
    revised_component_keys: list[str] = Field(default_factory=list)
    preserved_component_keys: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    summary_ids: list[str] = Field(default_factory=list)
    rationale: str = Field(min_length=1, max_length=4_000)

    @model_validator(mode="after")
    def _planning_state_is_consistent(self) -> "BlueprintPlanningEnvelope":
        revised = set(self.revised_component_keys)
        preserved = set(self.preserved_component_keys)
        if len(revised) != len(self.revised_component_keys):
            raise ValueError("Revised Blueprint component keys must be unique")
        if len(preserved) != len(self.preserved_component_keys):
            raise ValueError("Preserved Blueprint component keys must be unique")
        if revised & preserved:
            raise ValueError("A Blueprint component cannot be revised and preserved")
        if len(self.evidence_ids) != len(set(self.evidence_ids)):
            raise ValueError("Blueprint evidence IDs must be unique")
        if len(self.summary_ids) != len(set(self.summary_ids)):
            raise ValueError("Blueprint summary IDs must be unique")
        if any(need.blocking for need in self.evidence_needs) and (
            self.executable_blueprint is not None
        ):
            raise ValueError("Blocking evidence needs prohibit an executable Blueprint")
        if (
            self.executable_blueprint is not None
            and self.executable_blueprint.target_process
            != self.partial_blueprint_proposal.target_process
        ):
            raise ValueError("Partial and executable Blueprint targets must match")
        return self


class BlueprintEvidenceManifestEntry(ArtifactModel):
    component_key: str = Field(min_length=1, max_length=400)
    component_kind: BlueprintComponentKind
    evidence_ids: list[str] = Field(default_factory=list)
    summary_ids: list[str] = Field(default_factory=list)
    interpretation_ids: list[str] = Field(default_factory=list)
    decision_ids: list[str] = Field(default_factory=list)


class BlueprintEvidenceManifest(ArtifactModel):
    manifest_id: str = Field(min_length=1, max_length=160)
    blueprint_signature: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    entries: list[BlueprintEvidenceManifestEntry] = Field(default_factory=list)


class BlueprintRevisionLineage(ArtifactModel):
    revision_id: str = Field(min_length=1, max_length=160)
    round_number: int = Field(ge=1)
    input_artifact_signature: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    output_artifact_signature: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    evidence_ids: list[str] = Field(default_factory=list)
    summary_ids: list[str] = Field(default_factory=list)
    interpretation_id: str | None = Field(default=None, min_length=1, max_length=160)
    decision_id: str = Field(min_length=1, max_length=160)
    revised_component_keys: list[str] = Field(default_factory=list)
    preserved_component_keys: list[str] = Field(default_factory=list)
    executable: bool
    stop_reason: str | None = None


class EvidenceBundleItem(ArtifactModel):
    request_id: str = Field(min_length=1, max_length=160)
    evidence_id: str = Field(min_length=1, max_length=160)
    summary_id: str = Field(min_length=1, max_length=160)
    probe_type: EvidenceQuestionType
    tables: list[str]
    columns: dict[str, list[str]]
    metrics: dict[str, JsonValue]
    bounded_samples: list[dict[str, JsonValue]] = Field(default_factory=list)


class EvidenceProbeFailure(ArtifactModel):
    request_id: str
    need_id: str | None = None
    code: str
    message: str


class CompactEvidenceBundle(ArtifactModel):
    bundle_id: str = Field(min_length=1, max_length=160)
    stage: EvidenceStage
    round_number: int = Field(ge=1)
    # Controller state, not a source observation or a new evidence citation.
    remaining_evidence_rounds: int | None = Field(default=None, ge=0)
    items: list[EvidenceBundleItem]
    probe_failures: list[EvidenceProbeFailure] = Field(default_factory=list)
    omitted_summary_ids: list[str] = Field(default_factory=list)
    selection_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")


class CandidateRevisionLineage(ArtifactModel):
    revision_id: str = Field(min_length=1, max_length=160)
    round_number: int = Field(ge=1)
    input_artifact_signature: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    output_artifact_signature: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    supersedes_artifact_signature: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    evidence_ids: list[str] = Field(default_factory=list)
    summary_ids: list[str] = Field(default_factory=list)
    interpretation_id: str | None = Field(default=None, min_length=1, max_length=160)
    decision_id: str = Field(min_length=1, max_length=160)
    operation_ids: list[str] = Field(default_factory=list)
    quality_gate_passed: bool
    changed: bool
    stop_reason: str | None = None


class EvidenceInvocationRecord(ArtifactModel):
    invocation_id: str = Field(min_length=1, max_length=160)
    kind: Literal["probe", "provider"]
    signature: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    status: EvidenceInvocationStatus
    round_number: int = Field(ge=1)
    request_id: str | None = Field(default=None, min_length=1, max_length=160)
    evidence_id: str | None = Field(default=None, min_length=1, max_length=160)
    provider: str | None = Field(default=None, min_length=1, max_length=120)
    model: str | None = Field(default=None, min_length=1, max_length=200)
    prompt_selection_digest: str | None = Field(
        default=None,
        pattern=r"^sha256:[0-9a-f]{64}$",
    )
    actual_usage: "EvidenceResourceUsage" = Field(
        default_factory=lambda: EvidenceResourceUsage()
    )
    actual_cost_usd: float = Field(default=0.0, ge=0)
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    completed_at: datetime | None = None
    error_code: str | None = Field(default=None, min_length=1, max_length=160)


class EvidenceLoopCheckpoint(ArtifactModel):
    loop_id: str = Field(min_length=1, max_length=160)
    stage: EvidenceStage
    status: EvidenceLoopStatus = EvidenceLoopStatus.NOT_STARTED
    policy_snapshot: "EvidencePolicy"
    budget_ledger: "EvidenceBudgetLedger"
    rounds: list["EvidenceRound"] = Field(default_factory=list)
    invocations: list[EvidenceInvocationRecord] = Field(default_factory=list)
    candidate_lineage: list[CandidateRevisionLineage] = Field(default_factory=list)
    blueprint_lineage: list[BlueprintRevisionLineage] = Field(default_factory=list)
    blueprint_planning_envelope: BlueprintPlanningEnvelope | None = None
    blueprint_evidence_manifest: BlueprintEvidenceManifest | None = None
    interpretations: list["EvidenceInterpretation"] = Field(default_factory=list)
    decisions: list["EvidenceDecision"] = Field(default_factory=list)
    seen_request_signatures: list[str] = Field(default_factory=list)
    seen_result_digests: list[str] = Field(default_factory=list)
    seen_decision_signatures: list[str] = Field(default_factory=list)
    seen_triples: list[str] = Field(default_factory=list)
    artifact_signatures: list[str] = Field(default_factory=list)
    blueprint_state_signatures: list[str] = Field(default_factory=list)
    investigation_summary: dict[str, Any] = Field(default_factory=dict)
    pending_evidence_needs: list[EvidenceNeed] = Field(default_factory=list)
    stop_reason: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @model_validator(mode="after")
    def _history_is_unique(self) -> "EvidenceLoopCheckpoint":
        for values in (
            self.seen_request_signatures,
            self.seen_result_digests,
            self.seen_decision_signatures,
            self.seen_triples,
        ):
            if len(values) != len(set(values)):
                raise ValueError("Evidence loop signature histories must be unique")
        return self


class EvidenceAssessment(ArtifactModel):
    """Versioned, mechanically derived interpretation of statistics."""

    assessment_id: str = Field(min_length=1, max_length=160)
    summary_ids: list[str] = Field(min_length=1)
    method: str = Field(min_length=1, max_length=160)
    method_version: str = Field(min_length=1, max_length=64)
    formula: str = Field(min_length=1, max_length=2_000)
    outcome: Literal["supports", "contradicts", "inconclusive"]
    score: float | None = None
    threshold: float | None = None
    confidence_after: float | None = Field(default=None, ge=0, le=1)
    findings: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class EvidenceInterpretation(ArtifactModel):
    """Explicit LLM interpretation; never represented as database evidence."""

    interpretation_id: str = Field(min_length=1, max_length=160)
    evidence_ids: list[str] = Field(default_factory=list)
    summary_ids: list[str] = Field(default_factory=list)
    assessment_ids: list[str] = Field(default_factory=list)
    provider: str = Field(min_length=1, max_length=120)
    model: str = Field(min_length=1, max_length=200)
    claims: list[str]
    uncertainties: list[str] = Field(default_factory=list)
    trace_id: str = Field(min_length=1, max_length=160)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class EvidenceDecision(ArtifactModel):
    decision_id: str = Field(min_length=1, max_length=160)
    need_id: str = Field(min_length=1, max_length=160)
    evidence_ids: list[str] = Field(default_factory=list)
    assessment_ids: list[str] = Field(default_factory=list)
    interpretation_ids: list[str] = Field(default_factory=list)
    action: Literal[
        "revise_candidate",
        "revise_blueprint",
        "continue",
        "accept_warning",
        "future_human_review",
        "terminal_blocker",
    ]
    rationale: str = Field(min_length=1, max_length=4_000)
    resolved: bool
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class EvidenceResourceUsage(ArtifactModel):
    queries: int = Field(default=0, ge=0)
    database_milliseconds: int = Field(default=0, ge=0)
    rows: int = Field(default=0, ge=0)
    bytes: int = Field(default=0, ge=0)
    cells: int = Field(default=0, ge=0)
    prompt_tokens: int = Field(default=0, ge=0)
    provider_calls: int = Field(default=0, ge=0)


class EvidenceBudgetReservation(ArtifactModel):
    reservation_id: str = Field(min_length=1, max_length=160)
    request_signature: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    resources: EvidenceResourceUsage
    provider_worst_case_usd: float = Field(default=0.0, ge=0)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class EvidenceBudgetLedger(ArtifactModel):
    """Persistent hard-resource and soft-monetary accounting."""

    policy_version: str
    consumed: EvidenceResourceUsage = Field(default_factory=EvidenceResourceUsage)
    reservations: list[EvidenceBudgetReservation] = Field(default_factory=list)
    provider_estimated_usd: float = Field(default=0.0, ge=0)
    provider_actual_usd: float = Field(default=0.0, ge=0)
    total_run_actual_usd: float = Field(default=0.0, ge=0)
    cache_hits: int = Field(default=0, ge=0)
    cache_misses: int = Field(default=0, ge=0)
    stop_reason: str | None = None


class EvidencePolicy(ArtifactModel):
    enabled: bool = False
    enhanced_profiling_enabled: bool = False
    adaptive_evidence_enabled: bool = False
    sql_preview_enabled: bool = False
    policy_version: str = "1.0"
    probe_version: str = "1.0"
    summary_version: str = "1.0"
    max_rounds_per_stage: int = Field(default=8, ge=0, le=10)
    max_rounds_per_run: int = Field(default=12, ge=0, le=20)
    max_requests_per_round: int = Field(default=30, ge=1, le=100)
    max_queries_per_run: int = Field(default=120, ge=1, le=1_000)
    max_provider_calls_per_run: int = Field(default=40, ge=0, le=100)
    max_database_milliseconds: int = Field(default=600_000, ge=1)
    max_rows_returned: int = Field(default=20_000, ge=1)
    max_bytes_returned: int = Field(default=20 * 1024 * 1024, ge=1)
    max_cells_returned: int = Field(default=200_000, ge=1)
    max_prompt_tokens: int = Field(default=1_800_000, ge=0)
    max_candidate_revision_operations: int = Field(default=12, ge=1, le=100)
    max_evidence_bundle_summaries: int = Field(default=6, ge=1, le=50)
    max_evidence_bundle_samples: int = Field(default=3, ge=0, le=20)
    soft_max_total_cost_usd: float | None = Field(default=15.0, gt=0)
    query_timeout_milliseconds: int = Field(default=5_000, ge=1, le=60_000)
    max_rows_per_query: int = Field(default=200, ge=1, le=10_000)
    max_bytes_per_query: int = Field(default=256 * 1024, ge=1)
    max_cells_per_query: int = Field(default=4_000, ge=1)
    max_joins_per_query: int = Field(default=4, ge=0, le=20)
    max_ctes_per_query: int = Field(default=3, ge=0, le=20)
    max_subquery_depth: int = Field(default=2, ge=0, le=10)
    max_ast_nodes: int = Field(default=250, ge=1, le=10_000)
    sql_preview_row_limit: int = Field(default=10, ge=1, le=100)
    sql_preview_timeout_milliseconds: int = Field(default=60_000, ge=1, le=120_000)
    # SQL text size and returned evidence bytes are different resources.
    max_sql_preview_query_bytes: int = Field(
        default=2 * 1024 * 1024, ge=1, le=8 * 1024 * 1024
    )
    max_sql_preview_recompiles: int = Field(default=1, ge=0, le=1)
    max_sql_preview_ast_nodes: int = Field(default=2_000, ge=1, le=20_000)
    max_sql_preview_joins: int = Field(default=64, ge=0, le=1_000)
    max_sql_preview_plan_steps: int = Field(default=250, ge=1, le=2_000)
    max_sql_preview_estimated_source_rows: int = Field(
        default=5_000_000,
        ge=1,
    )
    cache_enabled: bool = False
    cache_raw_results: bool = False
    cache_statistics: bool = True
    cache_ttl_seconds: int = Field(default=86_400, ge=1)
    cache_max_bytes: int = Field(default=64 * 1024 * 1024, ge=1)
    allowed_functions: list[str] = Field(
        default_factory=lambda: [
            "avg",
            "coalesce",
            "count",
            "date",
            "datetime",
            "length",
            "lower",
            "max",
            "min",
            "round",
            "strftime",
            "substr",
            "sum",
            "typeof",
            "upper",
        ]
    )

    @model_validator(mode="after")
    def _per_query_limits_fit_run_limits(self) -> "EvidencePolicy":
        if self.max_rows_per_query > self.max_rows_returned:
            raise ValueError("Per-query rows cannot exceed the run row budget.")
        if self.max_bytes_per_query > self.max_bytes_returned:
            raise ValueError("Per-query bytes cannot exceed the run byte budget.")
        if self.max_cells_per_query > self.max_cells_returned:
            raise ValueError("Per-query cells cannot exceed the run cell budget.")
        return self


class EvidenceRound(ArtifactModel):
    round_id: str = Field(min_length=1, max_length=160)
    stage: EvidenceStage
    round_number: int = Field(ge=1)
    status: Literal["planned", "executing", "completed", "interrupted", "stopped"]
    need_ids: list[str] = Field(default_factory=list)
    decision_item_ids: list[str] = Field(default_factory=list, max_length=24)
    request_ids: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    summary_ids: list[str] = Field(default_factory=list)
    assessment_ids: list[str] = Field(default_factory=list)
    interpretation_ids: list[str] = Field(default_factory=list)
    decision_ids: list[str] = Field(default_factory=list)
    policy_snapshot: EvidencePolicy
    budget_ledger: EvidenceBudgetLedger
    stop_reason: str | None = None
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    completed_at: datetime | None = None

    @model_validator(mode="after")
    def _completed_round_has_timestamp(self) -> "EvidenceRound":
        if self.status in {"completed", "stopped"} and self.completed_at is None:
            raise ValueError("Completed or stopped evidence rounds need completed_at.")
        return self
