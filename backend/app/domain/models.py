import hashlib
import json
import re
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

JsonValue = str | int | float | bool | None | dict[str, Any] | list[Any]
SelectionMode = Literal["automatic", "human"]
SQLGenerationMode = Literal["deterministic"]
BlueprintRepairStrategy = Literal["deterministic_only", "hybrid"]
SQLIntermediateTableName = Literal[
    "events",
    "objects",
    "event_object_relations",
    "object_object_relations",
    "event_attributes",
    "object_attributes",
]
TraceExecutionMode = Literal["llm", "mock", "deterministic", "fallback"]
TraceOutputSource = Literal[
    "llm_response",
    "mock_generator",
    "deterministic_generator",
    "fallback_generator",
]
WorkflowStatus = Literal[
    "pending",
    "running",
    "waiting_for_process_selection",
    "waiting_for_review",
    "completed",
    "failed",
    "cancelled",
]
WorkflowStageStatus = Literal[
    "pending",
    "running",
    "waiting",
    "completed",
    "failed",
    "cancelled",
    "skipped",
]
ValidationSeverity = Literal["info", "warning", "error", "blocking"]
ValidationStage = Literal[
    "agent1_process_candidates",
    "agent2_selection",
    "agent3_blueprint",
    "agent4_sql",
    "intermediate_tables",
    "ocel_export",
]
ValidationCategory = Literal[
    "sql_validation",
    "ocel_structural_validation",
    "semantic_process_validation",
    "blueprint_consistency_validation",
]


class RootCauseCategory(StrEnum):
    AGENT1_SCOPE = "agent1_scope"
    AGENT2_SELECTION = "agent2_selection"
    AGENT3_MAPPING = "agent3_mapping"
    AGENT4_TRANSLATION = "agent4_translation"
    SOURCE_DATA = "source_data"
    OCEL_EXPORT = "ocel_export"
    AMBIGUOUS = "ambiguous"
    UNKNOWN = "unknown"


class RepairStrategy(StrEnum):
    DETERMINISTIC_PATCH = "deterministic_patch"
    TARGETED_LLM_PATCH = "targeted_llm_patch"
    REGENERATE_ARTIFACT = "regenerate_artifact"
    RETRY_TRANSIENT_OPERATION = "retry_transient_operation"
    HUMAN_REVIEW = "human_review"
    NO_REPAIR = "no_repair"


class RepairTarget(StrEnum):
    AGENT1_CANDIDATES = "agent1_candidates"
    AGENT2_SELECTION = "agent2_selection"
    AGENT3_BLUEPRINT = "agent3_blueprint"
    AGENT4_TRANSLATION = "agent4_translation"
    SOURCE_DATA_REVIEW = "source_data_review"
    OCEL_EXPORT = "ocel_export"
    HUMAN_REVIEW = "human_review"
    NONE = "none"


class TerminationReason(StrEnum):
    VALIDATION_PASSED = "validation_passed"
    VALIDATION_FAILED = "validation_failed"
    NO_SUPPORTED_REPAIR = "no_supported_repair"
    NO_CHANGE = "no_change"
    MAX_ATTEMPTS_REACHED = "max_attempts_reached"
    HUMAN_REVIEW_REQUIRED = "human_review_required"
    AUTOMATIC_REPAIR_UNSUPPORTED = "automatic_repair_unsupported"
    TRANSIENT_RETRY_EXHAUSTED = "transient_retry_exhausted"
    OPERATION_FAILED = "operation_failed"
    REPEATED_ISSUE_AND_PATCH = "repeated_issue_and_patch"
    REPEATED_PATCH = "repeated_patch"
    REPEATED_ISSUE_STATE = "repeated_issue_state"
    OSCILLATION_DETECTED = "oscillation_detected"
    QUALITY_GATE_REJECTED = "quality_gate_rejected"


class ArtifactModel(BaseModel):
    """Base class for serialized research artifacts written to run folders."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    def to_json(self) -> str:
        return self.model_dump_json(indent=2)

    @classmethod
    def from_json(cls, data: str | bytes | bytearray) -> Self:
        return cls.model_validate_json(data)

    def to_json_file(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json() + "\n", encoding="utf-8")

    @classmethod
    def from_json_file(cls, path: str | Path) -> Self:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


class ColumnProfile(ArtifactModel):
    """Deterministic, read-only summary of one inspected source column."""

    null_count: int = Field(ge=0)
    distinct_count: int = Field(ge=0)
    minimum: JsonValue = None
    maximum: JsonValue = None
    min_max_applicable: bool = False


class ColumnInfo(ArtifactModel):
    name: str
    data_type: str
    nullable: bool | None = None
    is_primary_key: bool = False
    description: str | None = None
    profile: ColumnProfile | None = None
    metadata: dict[str, JsonValue] = Field(default_factory=dict)


class ForeignKeyInfo(ArtifactModel):
    source_table: str
    source_columns: list[str]
    target_table: str
    target_columns: list[str]
    constraint_name: str | None = None
    description: str | None = None
    metadata: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_column_pairs(self) -> Self:
        if len(self.source_columns) != len(self.target_columns):
            raise ValueError(
                "foreign key source and target columns must have same length"
            )
        return self


RelationEvidenceConfidence = Literal["high", "medium", "low"]
RelationEvidenceBasis = Literal["declared_foreign_key", "inferred_value_profile"]


class InferredRelationEvidence(ArtifactModel):
    """Deterministic data-profile evidence for one undeclared table relation.

    Inference is deliberately separate from declared foreign keys. Only evidence
    marked ``automatic_path_eligible`` may contribute edges to deterministic join
    path discovery; weaker candidates remain persisted review evidence.
    """

    evidence_id: str
    source_table: str
    source_columns: list[str] = Field(min_length=1)
    target_table: str
    target_columns: list[str] = Field(min_length=1)
    value_inclusion_ratio: float = Field(ge=0.0, le=1.0)
    matching_distinct_values: int = Field(ge=0)
    source_distinct_values: int = Field(ge=0)
    source_non_null_rows: int = Field(ge=0)
    target_non_null_rows: int = Field(ge=0)
    source_null_rate: float = Field(ge=0.0, le=1.0)
    target_null_rate: float = Field(ge=0.0, le=1.0)
    source_unique: bool
    target_unique: bool
    composite_key_compatible: bool
    relationship: Literal["one_to_one", "many_to_one", "unknown"]
    potential_fan_out_risk: bool
    name_compatibility: float = Field(ge=0.0, le=1.0)
    confidence: RelationEvidenceConfidence
    automatic_path_eligible: bool
    rationale: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_column_pairs(self) -> Self:
        if len(self.source_columns) != len(self.target_columns):
            raise ValueError(
                "inferred relation source and target columns must have same length"
            )
        if self.automatic_path_eligible and self.confidence != "high":
            raise ValueError(
                "only high-confidence inferred relations may be path eligible"
            )
        return self


class TableInfo(ArtifactModel):
    name: str
    columns: list[ColumnInfo]
    primary_key: list[str] = Field(default_factory=list)
    foreign_keys: list[ForeignKeyInfo] = Field(default_factory=list)
    sample_rows: list[dict[str, JsonValue]] | None = None
    row_count: int | None = Field(default=None, ge=0)
    description: str | None = None
    metadata: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_column_references(self) -> Self:
        column_names = {column.name for column in self.columns}
        missing_primary_keys = set(self.primary_key) - column_names
        if missing_primary_keys:
            missing = ", ".join(sorted(missing_primary_keys))
            raise ValueError(
                f"primary key columns are not defined on table {self.name}: {missing}"
            )

        for foreign_key in self.foreign_keys:
            if foreign_key.source_table != self.name:
                raise ValueError(
                    "table-level foreign keys must use the containing table as source"
                )
            missing_fk_columns = set(foreign_key.source_columns) - column_names
            if missing_fk_columns:
                missing = ", ".join(sorted(missing_fk_columns))
                raise ValueError(
                    "foreign key columns are not defined on table "
                    f"{self.name}: {missing}"
                )
        return self


class SchemaContext(ArtifactModel):
    """Inspectable relational schema snapshot passed into Agent 1."""

    tables: list[TableInfo]
    foreign_keys: list[ForeignKeyInfo] = Field(default_factory=list)
    inferred_relations: list[InferredRelationEvidence] = Field(default_factory=list)
    metadata: dict[str, JsonValue] = Field(default_factory=dict)

    @property
    def table_names(self) -> list[str]:
        return [table.name for table in self.tables]

    def column_names(self, table_name: str) -> list[str]:
        table = self.get_table(table_name)
        return [column.name for column in table.columns]

    def get_table(self, table_name: str) -> TableInfo:
        for table in self.tables:
            if table.name == table_name:
                return table
        raise KeyError(f"Unknown table: {table_name}")

    @model_validator(mode="after")
    def validate_unique_tables_and_foreign_keys(self) -> Self:
        table_names = [table.name for table in self.tables]
        duplicate_table_names = {
            table_name
            for table_name in table_names
            if table_names.count(table_name) > 1
        }
        if duplicate_table_names:
            duplicates = ", ".join(sorted(duplicate_table_names))
            raise ValueError(f"duplicate table names in schema context: {duplicates}")

        known_tables = set(table_names)
        all_foreign_keys = list(self.foreign_keys)
        for table in self.tables:
            all_foreign_keys.extend(table.foreign_keys)

        for foreign_key in all_foreign_keys:
            if foreign_key.source_table not in known_tables:
                raise ValueError(
                    f"unknown foreign key source table: {foreign_key.source_table}"
                )
            if foreign_key.target_table not in known_tables:
                raise ValueError(
                    f"unknown foreign key target table: {foreign_key.target_table}"
                )
        for relation in self.inferred_relations:
            if relation.source_table not in known_tables:
                raise ValueError(
                    f"unknown inferred relation source table: {relation.source_table}"
                )
            if relation.target_table not in known_tables:
                raise ValueError(
                    f"unknown inferred relation target table: {relation.target_table}"
                )
        return self


TimestampEvidenceKind = Literal[
    "observed_occurrence",
    "planned",
    "technical",
    "state_boundary",
    "master_data",
    "uncertain",
]
PathTraversalDirection = Literal["forward", "reverse"]
RelationshipCardinality = Literal["one_to_one", "many_to_one", "unknown"]


class TableSchemaEvidence(ArtifactModel):
    """Citable inspected table facts; never proof of business interpretations."""

    evidence_id: str = Field(min_length=1)
    source_table: str = Field(min_length=1)
    column_names: list[str] = Field(default_factory=list)
    table_row_count: int | None = Field(default=None, ge=0)
    inspected_row_count: int = Field(default=0, ge=0)
    support_scope: Literal["schema_and_inspected_profile_only"] = (
        "schema_and_inspected_profile_only"
    )

    @model_validator(mode="after")
    def validate_exact_table_handle(self) -> Self:
        if self.evidence_id != f"table:{self.source_table}":
            raise ValueError("Table evidence ID must identify its exact source table.")
        return self


class TimestampEvidence(ArtifactModel):
    """Deterministic timestamp evidence independent of process semantics."""

    evidence_id: str
    source_table: str
    timestamp_column: str
    data_type: str
    kind: TimestampEvidenceKind
    evidence_level: Literal["high", "medium", "low"]
    rationale: list[str] = Field(default_factory=list)
    table_row_count: int | None = Field(default=None, ge=0)
    inspected_row_count: int = Field(default=0, ge=0)
    non_null_count: int | None = Field(default=None, ge=0)
    sample_values: list[JsonValue] = Field(default_factory=list)
    normalized_action_tokens: list[str] = Field(default_factory=list)


class SourceKeyEvidence(ArtifactModel):
    """Primary-key evidence used for stable source provenance."""

    evidence_id: str
    source_table: str
    columns: list[str] = Field(min_length=1)
    composite: bool = False


class CardinalityEvidence(ArtifactModel):
    """Constraint/profile-backed cardinality evidence for one FK."""

    evidence_id: str
    source_table: str
    source_columns: list[str] = Field(min_length=1)
    target_table: str
    target_columns: list[str] = Field(min_length=1)
    relationship: RelationshipCardinality
    source_columns_unique: bool | None = None
    reverse_expansion_possible: bool
    rationale: str


class ForeignKeyEdgeEvidence(ArtifactModel):
    """One directed traversal edge in the deterministic FK graph."""

    evidence_id: str
    source_table: str
    target_table: str
    condition: str
    direction: PathTraversalDirection
    cardinality_evidence_id: str
    expansion_possible: bool
    relation_basis: RelationEvidenceBasis = "declared_foreign_key"
    relation_evidence_id: str | None = None
    confidence: RelationEvidenceConfidence = "high"


class ForeignKeyPathStepEvidence(ArtifactModel):
    source_table: str
    target_table: str
    condition: str
    direction: PathTraversalDirection
    cardinality_evidence_id: str
    expansion_possible: bool
    relation_basis: RelationEvidenceBasis = "declared_foreign_key"
    relation_evidence_id: str | None = None
    confidence: RelationEvidenceConfidence = "high"


class ForeignKeyPathCandidate(ArtifactModel):
    """Bounded, cycle-free FK path offered as review evidence."""

    evidence_id: str
    source_table: str
    target_table: str
    steps: list[ForeignKeyPathStepEvidence] = Field(default_factory=list)
    path_tables: list[str] = Field(min_length=1)
    path_length: int = Field(ge=0, le=4)
    shortest_path: bool
    equal_shortest_path_count: int = Field(ge=1)
    ambiguous: bool
    potential_fan_out_risk: bool
    automatic_repair_eligible: bool
    inferred_step_count: int = Field(default=0, ge=0)
    minimum_confidence: RelationEvidenceConfidence = "high"


class SchemaEvidenceCatalog(ArtifactModel):
    """Shared deterministic evidence for candidate, Blueprint, and repair stages."""

    json_structure_evidence: list[dict[str, JsonValue]] = Field(default_factory=list)
    catalog_version: Literal["1.0"] = "1.0"
    table_evidence: list[TableSchemaEvidence] = Field(default_factory=list)
    timestamp_evidence: list[TimestampEvidence] = Field(default_factory=list)
    source_keys: list[SourceKeyEvidence] = Field(default_factory=list)
    cardinalities: list[CardinalityEvidence] = Field(default_factory=list)
    inferred_relations: list[InferredRelationEvidence] = Field(default_factory=list)
    foreign_key_edges: list[ForeignKeyEdgeEvidence] = Field(default_factory=list)
    path_candidates: list[ForeignKeyPathCandidate] = Field(default_factory=list)
    max_review_path_edges: int = Field(default=4, ge=1, le=4)
    max_candidates_per_table_pair: int = Field(default=3, ge=1, le=3)

    @property
    def available_evidence_ids(self) -> set[str]:
        """Return raw/schema evidence IDs that an agent may cite immediately."""
        return {
            *(item.evidence_id for item in self.table_evidence),
            *(
                str(item["evidence_id"])
                for item in self.json_structure_evidence
                if "evidence_id" in item
            ),
            *(item.evidence_id for item in self.timestamp_evidence),
            *(item.evidence_id for item in self.source_keys),
            *(item.evidence_id for item in self.inferred_relations),
            *(item.evidence_id for item in self.foreign_key_edges),
            *(item.evidence_id for item in self.path_candidates),
        }

    @property
    def available_summary_ids(self) -> set[str]:
        """Return deterministic statistical summary IDs supplied by the catalog."""
        return {item.evidence_id for item in self.cardinalities}

    def paths_between(
        self,
        source_table: str,
        target_table: str,
    ) -> list[ForeignKeyPathCandidate]:
        return [
            candidate
            for candidate in self.path_candidates
            if candidate.source_table == source_table
            and candidate.target_table == target_table
        ]


class ProcessEventHint(ArtifactModel):
    """Timestamp-grounded event evidence attached to an Agent-1 candidate."""

    event_type: str = Field(min_length=1)
    source_table: str = Field(min_length=1)
    timestamp_column: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = Field(min_length=1)
    originating_issue_ids: list[str] = Field(default_factory=list)


CandidateEvidenceLevel = Literal["high", "medium", "low"]
TimestampDispositionKind = Literal[
    "mapped_to_event",
    "excluded_planned",
    "excluded_technical",
    "excluded_out_of_scope",
    "unresolved",
]


class TimestampDisposition(ArtifactModel):
    """Explicit Agent-1 treatment of one schema timestamp evidence item."""

    evidence_id: str = Field(min_length=1)
    disposition: TimestampDispositionKind
    event_type: str | None = None
    rationale: str = Field(min_length=1)
    evidence_level: CandidateEvidenceLevel

    @model_validator(mode="after")
    def validate_event_binding(self) -> Self:
        if self.disposition == "mapped_to_event" and not self.event_type:
            raise ValueError("mapped_to_event requires event_type")
        if self.disposition != "mapped_to_event" and self.event_type is not None:
            raise ValueError("excluded or unresolved timestamps cannot set event_type")
        return self


class ProcessCandidate(ArtifactModel):
    """One plausible business process identified from the schema."""

    name: str
    description: str
    relevant_tables: list[str]
    main_object_types: list[str]
    possible_event_types: list[str]
    event_hints: list[ProcessEventHint] = Field(default_factory=list)
    candidate_id: str | None = None
    process_scope_signature: str | None = None
    timestamp_dispositions: list[TimestampDisposition] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    assumptions: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_event_hint_consistency(self) -> Self:
        signature = _process_scope_signature(self)
        object.__setattr__(self, "process_scope_signature", signature)
        candidate_key = f"{signature}\0{_normalized_scope_value(self.name)}"
        candidate_digest = hashlib.sha256(candidate_key.encode("utf-8")).hexdigest()
        object.__setattr__(self, "candidate_id", f"candidate:{candidate_digest[:20]}")
        normalized_events = [
            event_type.casefold() for event_type in self.possible_event_types
        ]
        if len(normalized_events) != len(set(normalized_events)):
            raise ValueError("possible_event_types must be unique")
        hint_events = [hint.event_type.casefold() for hint in self.event_hints]
        if len(hint_events) != len(set(hint_events)):
            raise ValueError("event_hints must use unique event types")
        missing_events = {
            hint.event_type
            for hint in self.event_hints
            if hint.event_type.casefold() not in set(normalized_events)
        }
        if missing_events:
            missing = ", ".join(sorted(missing_events))
            raise ValueError(
                f"event_hints must also appear in possible_event_types: {missing}"
            )
        missing_tables = {
            hint.source_table
            for hint in self.event_hints
            if hint.source_table not in self.relevant_tables
        }
        if missing_tables:
            missing = ", ".join(sorted(missing_tables))
            raise ValueError(f"event_hints must reference relevant_tables: {missing}")
        disposition_ids = [
            disposition.evidence_id for disposition in self.timestamp_dispositions
        ]
        if len(disposition_ids) != len(set(disposition_ids)):
            raise ValueError("timestamp_dispositions must use unique evidence IDs")
        return self


def _process_scope_signature(candidate: ProcessCandidate) -> str:
    """Return a label-independent identity for one structured process scope."""

    payload = {
        "signature_version": "1.0",
        "relevant_tables": sorted(
            _normalized_scope_value(item) for item in candidate.relevant_tables
        ),
        "main_object_types": sorted(
            _normalized_scope_value(item) for item in candidate.main_object_types
        ),
        "possible_event_types": sorted(
            _normalized_scope_value(item) for item in candidate.possible_event_types
        ),
        "event_sources": sorted(
            (
                _normalized_scope_value(hint.event_type),
                _normalized_scope_value(hint.source_table),
                _normalized_scope_value(hint.timestamp_column),
            )
            for hint in candidate.event_hints
        ),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return f"sha256:{hashlib.sha256(encoded.encode('utf-8')).hexdigest()}"


def _normalized_scope_value(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()


class ProcessCandidateList(ArtifactModel):
    """Agent 1 output; multiple candidates are expected when plausible."""

    candidates: list[ProcessCandidate] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_unique_candidate_names(self) -> Self:
        names = [candidate.name for candidate in self.candidates]
        duplicate_names = {name for name in names if names.count(name) > 1}
        if duplicate_names:
            duplicates = ", ".join(sorted(duplicate_names))
            raise ValueError(f"duplicate process candidate names: {duplicates}")
        return self


class SchemaEventCandidateEvidence(ArtifactModel):
    """Timestamp-backed schema evidence evaluated against one process candidate."""

    evidence_id: str | None = None
    source_table: str
    timestamp_column: str
    data_type: str
    table_row_count: int | None = Field(default=None, ge=0)
    inspected_row_count: int = Field(default=0, ge=0)
    non_null_count: int | None = Field(default=None, ge=0)
    sample_values: list[JsonValue] = Field(default_factory=list)
    normalized_action_tokens: list[str] = Field(default_factory=list)
    table_in_candidate: bool
    represented: bool
    represented_event_type: str | None = None
    evidence_level: CandidateEvidenceLevel
    timestamp_kind: TimestampEvidenceKind = "uncertain"
    disposition: TimestampDispositionKind | None = None
    disposition_event_type: str | None = None
    disposition_rationale: str | None = None
    disposition_evidence_level: CandidateEvidenceLevel | None = None
    ambiguity_notes: list[str] = Field(default_factory=list)


class ProcessCandidateCoverageEntry(ArtifactModel):
    candidate_name: str
    candidate_id: str | None = None
    process_scope_signature: str | None = None
    selected: bool = False
    relevant_tables_connected: bool
    populated_relevant_tables_connected: bool = False
    populated_relevant_tables: list[str] = Field(default_factory=list)
    empty_relevant_tables: list[str] = Field(default_factory=list)
    unknown_row_count_tables: list[str] = Field(default_factory=list)
    connectivity_basis: Literal[
        "single_table",
        "declared_foreign_keys",
        "high_confidence_inferred_relations",
        "observed_shared_references",
        "mixed_with_observed_references",
        "mixed",
        "disconnected",
    ] = "disconnected"
    populated_connectivity_basis: Literal[
        "single_table",
        "declared_foreign_keys",
        "high_confidence_inferred_relations",
        "observed_shared_references",
        "mixed_with_observed_references",
        "mixed",
        "disconnected",
    ] = "disconnected"
    schema_event_candidates: list[SchemaEventCandidateEvidence] = Field(
        default_factory=list
    )
    represented_event_types: list[str] = Field(default_factory=list)
    events_without_timestamp_evidence: list[str] = Field(default_factory=list)


class ProcessSelection(ArtifactModel):
    """Agent 2 artifact linking a chosen process to its justification."""

    selected_process_name: str
    selected_candidate_id: str | None = None
    selection_mode: SelectionMode
    justification: str
    selected_candidate: ProcessCandidate
    rejected_candidates_summary: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_selected_candidate_name(self) -> Self:
        if self.selected_process_name != self.selected_candidate.name:
            raise ValueError("selected_process_name must match selected_candidate.name")
        object.__setattr__(
            self,
            "selected_candidate_id",
            self.selected_candidate.candidate_id,
        )
        return self


class ObjectTypeBlueprint(ArtifactModel):
    name: str
    source_tables: list[str]
    id_columns: list[str]
    description: str | None = None


class EventTypeBlueprint(ArtifactModel):
    name: str
    source_tables: list[str]
    description: str | None = None


class TimestampMapping(ArtifactModel):
    event_type: str
    source_table: str
    source_column: str
    timezone: str | None = None


class EventObjectRelation(ArtifactModel):
    event_type: str
    object_type: str
    relation_type: str
    source_columns: list[str]


class ObjectObjectRelation(ArtifactModel):
    source_object_type: str
    target_object_type: str
    relation_type: str
    source_columns: list[str]


class BlueprintModel(ArtifactModel):
    """Strict base class for Agent 3's SQL-oriented blueprint contract."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True, strict=True)


ObjectRole = Literal[
    "primary",
    "participating",
    "context",
    "resource",
    "reference",
    "unknown",
]
JoinType = Literal["inner", "left", "left outer"]
E2OQualifierKind = Literal["object_role", "legacy_untyped"]
O2OCanonicalDirection = Literal["forward", "inverse", "unresolved"]
AttributeSemanticRole = Literal[
    "actor",
    "channel",
    "descriptive_property",
    "location",
    "measure",
    "reference",
    "state",
    "unresolved",
]
AttributeTemporalBehavior = Literal[
    "stable",
    "time_varying",
    "event_specific",
    "unresolved",
]


class JsonReferenceSource(BlueprintModel):
    """A source-backed array expansion, not an inferred business relationship."""

    source_table: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    json_column: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    array_path: str = Field(
        default="$", pattern=r"^\$(?:\.[A-Za-z_][A-Za-z0-9_]*)*$", max_length=256
    )
    value_prefix: str | None = Field(default=None, min_length=1, max_length=256)
    evidence_references: list[str] = Field(min_length=1)

    @field_validator("array_path")
    @classmethod
    def no_sensitive_array_path(cls, value: str) -> str:
        from app.validation.json_relation_contract import sensitive_json_path

        if sensitive_json_path(value):
            raise ValueError("Sensitive JSON paths cannot supply source references.")
        return value


class ObjectMapping(BlueprintModel):
    object_type: str
    source_table: str
    object_id_expression: str
    namespace_id: bool = Field(default=False, exclude_if=lambda v: not v)
    description: str | None = None
    object_role: ObjectRole = "unknown"
    expected_lifecycle_coverage: list[str] = Field(default_factory=list)
    reference_sources: list[JsonReferenceSource] = Field(
        default_factory=list, exclude_if=lambda v: not v, max_length=64
    )
    reference_semantic_status: Literal["unverified", "source_grounded"] | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    identity_alias_of: str | None = Field(
        default=None, min_length=1, exclude_if=lambda v: v is None
    )
    identity_alias_interpretation: "SemanticInterpretation | None" = Field(
        default=None, exclude_if=lambda v: v is None
    )

    @model_validator(mode="after")
    def explicit_reference_identity_alias(self) -> Self:
        if bool(self.identity_alias_of) != bool(self.identity_alias_interpretation):
            raise ValueError(
                "Identity aliases require an owner and model_inferred "
                "interpretation together."
            )
        if self.identity_alias_of and not self.reference_sources:
            raise ValueError(
                "Only reference-only object mappings can declare an identity alias."
            )
        return self


class TimeContract(BlueprintModel):
    semantic_interpretation: "SemanticInterpretation | None" = Field(
        default=None, exclude_if=lambda value: value is None
    )
    encoding: Literal[
        "iso8601",
        "formatted",
        "epoch_seconds",
        "epoch_milliseconds",
        "epoch_microseconds",
        "relative_seconds",
    ]
    timezone: Literal["UTC"] | None = None
    timezone_basis: Literal["source", "local_coordinate"] = Field(
        default="source", exclude_if=lambda value: value == "source"
    )
    serialization_coordinate: Literal["UTC"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    format: str | None = None
    origin: str | None = None
    invalid_policy: Literal["reject", "exclude"] = "reject"
    justification: str = Field(min_length=1)

    @model_validator(mode="after")
    def explicit_time_basis(self) -> Self:
        if self.encoding == "relative_seconds" and (
            self.timezone_basis == "local_coordinate"
            or self.serialization_coordinate is not None
        ):
            raise ValueError(
                "relative_seconds uses its documented RFC3339 origin as the "
                "serialization anchor; keep timezone_basis='source' (or omit "
                "it), omit serialization_coordinate, and never use "
                "local_coordinate. Calendar-only flags do not describe "
                "relative numeric clocks."
            )
        if self.timezone_basis == "local_coordinate":
            if (
                self.encoding not in {"iso8601", "formatted"}
                or self.timezone is not None
                or self.serialization_coordinate != "UTC"
            ):
                raise ValueError(
                    "Local coordinates require a calendar clock, unknown source "
                    "timezone and explicit UTC serialization coordinate."
                )
            if self.encoding == "formatted":
                import re

                directives = set(re.findall(r"%[A-Za-z]", self.format or ""))
                if not (
                    directives & {"%Y", "%y"}
                    and ("%j" in directives or (
                        directives & {"%m", "%b", "%B"} and "%d" in directives
                    ))
                ):
                    raise ValueError(
                        "Local coordinates require a complete source calendar date."
                    )
        elif self.serialization_coordinate is not None:
            raise ValueError(
                "Serialization coordinates require local_coordinate basis."
            )
        if self.encoding == "formatted" and not self.format:
            raise ValueError("Formatted time requires an explicit format.")
        if self.encoding == "relative_seconds":
            from app.validation.timestamps import parse_timestamp

            parse_timestamp(self.origin)
        return self


class ActivityAbstraction(BlueprintModel):
    """An explicit choice to keep source distinctions outside the activity label."""

    discriminator_columns: list[str] = Field(min_length=1, max_length=8)
    rationale: str = Field(min_length=1)
    evidence_references: list[str] = Field(min_length=1, max_length=16)


class SemanticInterpretation(BlueprintModel):
    """A model's source-supported interpretation, never a semantic proof."""

    status: Literal["model_inferred"] = "model_inferred"
    rationale: str = Field(min_length=12, max_length=2000)
    evidence_references: list[str] = Field(min_length=1, max_length=16)
    uncertainty: str = Field(min_length=8, max_length=2000)
    confidence: Literal["low", "medium", "high"]

    @field_validator("rationale", "uncertainty")
    @classmethod
    def nonblank_explanation(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Interpretations require a substantive explanation.")
        return value


class ActivityInterpretation(SemanticInterpretation):
    label: str = Field(min_length=1, max_length=160, pattern=r"^[^\[\]\r\n]+$")
    # Null selects the static activity_label. Dynamic labels select exact raw
    # values; unknown values are preserved by the compiler, never filtered out.
    source_value: str | None = Field(default=None, max_length=256)

    @field_validator("label")
    @classmethod
    def nonblank_label(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("An interpreted activity label cannot be blank.")
        return value.strip()


class InferredCalendarComposition(SemanticInterpretation):
    """An explicitly uncertain interpretation of inspected calendar/clock parts."""

    date_column: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    time_column: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    date_format: Literal["%Y%m%d", "%Y-%m-%d"]
    time_unit: Literal["integer_seconds_since_midnight"]


class EventMapping(BlueprintModel):
    calendar_composition: InferredCalendarComposition | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    activity_interpretations: list[ActivityInterpretation] = Field(
        default_factory=list, exclude_if=lambda v: not v, max_length=256
    )
    occurrence_kind: Literal["observed", "last_update_snapshot", "uncertain"] = Field(
        default="uncertain", exclude_if=lambda v: v == "uncertain"
    )
    exclude_if_coincident_with: str | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    coincidence_evidence: list[str] = Field(
        default_factory=list, exclude_if=lambda v: not v
    )
    coincidence_rationale: str | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    event_type: str
    activity_label: str
    source_table: str
    event_id_expression: str
    timestamp_expression: str
    time_contract: TimeContract | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    activity_expression: str | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    activity_abstraction: ActivityAbstraction | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    event_source_key_expression: str | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    where_condition: str | None = None
    description: str | None = None


class ActivityObjectRole(SemanticInterpretation):
    """An uncertain per-occurrence role keyed by an exact raw activity value."""

    source_value: str = Field(min_length=1, max_length=256)
    role_key: Literal[
        "primary", "subject", "participant", "context", "resource", "reference",
        "actor", "location",
    ]


class EventObjectMapping(BlueprintModel):
    activity_role_interpretations: list[ActivityObjectRole] = Field(
        default_factory=list, exclude_if=lambda value: not value, max_length=256,
    )
    semantic_interpretation: SemanticInterpretation | None = Field(
        default=None, exclude_if=lambda v: v is None
    )

    @model_validator(mode="after")
    def unique_activity_role_values(self) -> Self:
        values = [item.source_value for item in self.activity_role_interpretations]
        if len(values) != len(set(values)):
            raise ValueError(
                "An E2O role may select each raw activity value only once."
            )
        return self

    @model_validator(mode="before")
    @classmethod
    def normalize_explicit_role_representation(cls, data: Any) -> Any:
        """Normalize an explicit registered role; never guess missing semantics."""
        if not isinstance(data, dict):
            return data
        value = dict(data)
        qualifier = value.get("qualifier")
        role_fields = {
            "qualifier_kind", "role_namespace_version", "role_key",
            "qualifier_description",
        }
        if isinstance(qualifier, dict):
            if set(qualifier) - role_fields:
                return data
            for key, field in qualifier.items():
                if key in value and value[key] != field:
                    raise ValueError(
                        "Nested qualifier conflicts with explicit role metadata."
                    )
                value[key] = field
            value.pop("qualifier")
        if "qualifier" not in value:
            from app.domain.relation_semantics import E2O_OBJECT_ROLE_KEYS

            if (value.get("qualifier_kind") == "object_role"
                and value.get("role_namespace_version") == "1.0"
                and value.get("role_key") in E2O_OBJECT_ROLE_KEYS):
                value["qualifier"] = value["role_key"]
        if (value.get("qualifier_kind") == "object_role"
                and value.get("role_namespace_version") == "1.0"):
            from app.domain.relation_semantics import canonical_e2o_role

            role = canonical_e2o_role(value.get("role_key"))
            if role is not None:
                text = value.get("qualifier")
                stated = canonical_e2o_role(text) if isinstance(text, str) else None
                if stated is not None and stated != role:
                    raise ValueError(
                        "Qualifier conflicts with the explicit E2O role_key."
                    )
                if isinstance(text, str) and text != role and stated is None:
                    if not value.get("qualifier_description"):
                        value["qualifier_description"] = text
                value["role_key"] = role
                # Preserve legacy free text in the artifact, so a narrowly
                # authorized technical patch cannot hide unrelated edits by
                # normalizing them away. SQL always exports the explicit role.
                if stated is not None or "qualifier" not in value:
                    value["qualifier"] = role
        return value

    event_type: str
    object_type: str
    object_id_expression: str
    qualifier: str
    join_path: str | None = None
    qualifier_kind: E2OQualifierKind = Field(
        default="legacy_untyped",
        exclude_if=lambda value: value == "legacy_untyped",
    )
    role_namespace_version: str | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    role_key: str | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    qualifier_description: str | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    path_candidate_id: str | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )


class ExplicitRelationSource(BlueprintModel):
    """Complete scalar or ordered tuple endpoints on one inspected source row."""

    source_table: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    source_column: str | None = Field(
        default=None,
        pattern=r"^[A-Za-z_][A-Za-z0-9_]*$",
        exclude_if=lambda value: value is None,
    )
    target_column: str | None = Field(
        default=None,
        pattern=r"^[A-Za-z_][A-Za-z0-9_]*$",
        exclude_if=lambda value: value is None,
    )
    source_columns: (
        list[Annotated[str, Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")]] | None
    ) = Field(
        default=None,
        min_length=2,
        max_length=16,
        exclude_if=lambda value: value is None,
    )
    target_columns: (
        list[Annotated[str, Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")]] | None
    ) = Field(
        default=None,
        min_length=2,
        max_length=16,
        exclude_if=lambda value: value is None,
    )
    source_tuple_encoding: Literal["typed_hex", "json_array"] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    target_tuple_encoding: Literal["typed_hex", "json_array"] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    evidence_references: list[str] = Field(min_length=1, max_length=32)

    @model_validator(mode="after")
    def complete_endpoint_columns(self) -> Self:
        for side in ("source", "target"):
            scalar, composite = (
                getattr(self, side + "_column"),
                getattr(self, side + "_columns"),
            )
            if (scalar is None) == (composite is None):
                raise ValueError(
                    "Explicit O2O requires scalar or composite columns per endpoint."
                )
            if (
                composite is None
                and getattr(self, side + "_tuple_encoding") is not None
            ):
                raise ValueError(
                    "Explicit O2O tuple encoding requires composite columns."
                )
            if composite is not None and len({c.casefold() for c in composite}) != len(
                composite
            ):
                raise ValueError(
                    "Explicit O2O composite columns must be distinct and ordered."
                )
        return self


class JsonRelationSource(BlueprintModel):
    """One observed pair from two disjoint ID families on the same source row.

    This expresses source co-reference only. It cannot prove a business predicate
    or expand an ambiguous collection into all pairs.
    """

    source_table: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    json_column: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    array_path: str = Field(
        default="$", pattern=r"^\$(?:\.[A-Za-z_][A-Za-z0-9_]*)*$", max_length=256
    )
    source_prefix: str = Field(min_length=1, max_length=256)
    target_prefix: str = Field(min_length=1, max_length=256)
    evidence_references: list[str] = Field(min_length=1, max_length=32)

    @field_validator("array_path")
    @classmethod
    def no_sensitive_array_path(cls, value: str) -> str:
        from app.validation.json_relation_contract import sensitive_json_path

        if sensitive_json_path(value):
            raise ValueError("Sensitive JSON paths cannot supply source references.")
        return value

    @model_validator(mode="after")
    def distinct_identity_families(self) -> Self:
        if self.source_prefix.startswith(self.target_prefix) or (
            self.target_prefix.startswith(self.source_prefix)
        ):
            raise ValueError("JSON O2O endpoint families must be disjoint prefixes.")
        return self


class ObjectObjectMapping(BlueprintModel):
    semantic_interpretation: SemanticInterpretation | None = Field(
        default=None, exclude_if=lambda v: v is None
    )

    @model_validator(mode="before")
    @classmethod
    def normalize_explicit_predicate(cls, data: Any) -> Any:
        if not isinstance(data, dict) or not isinstance(data.get("relation_type"), str):
            return data
        from app.domain.relation_semantics import (
            normalize_relation_key,
            registered_inverse,
        )

        value = dict(data)
        relation = normalize_relation_key(value["relation_type"])
        raw_qualifier = value.get("qualifier", "")
        stated = (
            normalize_relation_key(raw_qualifier)
            if isinstance(raw_qualifier, str) else ""
        )
        if (registered_inverse(relation) and registered_inverse(stated)
                and stated != relation):
            raise ValueError(
                "Qualifier conflicts with the explicit O2O relation_type."
            )
        # Never infer/flip endpoints here; the typed predicate describes their
        # existing order. Domain labels and neutral operators keep their contracts.
        if (value.get("predicate_namespace_version") == "1.0"
                and registered_inverse(relation)):
            value["relation_type"] = relation
        return value

    source_object_type: str
    target_object_type: str
    source_object_id_expression: str
    target_object_id_expression: str
    qualifier: str
    join_path: str | None = None
    relation_source: ExplicitRelationSource | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    json_relation_source: JsonRelationSource | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    semantic_basis: Literal["source_reference", "model_inferred"] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description=(
            "source_reference records a literal association; model_inferred "
            "requires a separate semantic_interpretation and is not proven."
        ),
    )
    predicate_namespace_version: str | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    relation_type: str | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    inverse_relation_type: str | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    canonical_direction: O2OCanonicalDirection | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    relation_description: str | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    path_candidate_id: str | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )

    @model_validator(mode="after")
    def exclusive_relation_source(self) -> Self:
        if self.relation_source is not None and self.json_relation_source is not None:
            raise ValueError("O2O mappings must use one source operator, not two.")
        return self


class AttributeMapping(BlueprintModel):
    target_scope: Literal["event", "object"]
    target_type: str
    attribute_name: str
    source_expression: str
    description: str | None = None
    temporal_kind: Literal["static", "initial", "snapshot", "change"] | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    attribute_time_expression: str | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    attribute_time_contract: TimeContract | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    semantic_role: AttributeSemanticRole = Field(
        default="unresolved",
        exclude_if=lambda value: value == "unresolved",
    )
    temporal_behavior: AttributeTemporalBehavior = Field(
        default="unresolved",
        exclude_if=lambda value: value == "unresolved",
    )
    scope_rationale: str | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    evidence_references: list[str] = Field(
        default_factory=list,
        exclude_if=lambda value: not value,
    )

    @model_validator(mode="after")
    def validate_attribute_time(self) -> Self:
        if self.temporal_kind == "change":
            if (
                self.target_scope != "object"
                or not self.attribute_time_expression
                or not self.attribute_time_contract
                or not self.evidence_references
            ):
                raise ValueError(
                    "Object changes require source time, time contract and evidence."
                )
        elif self.attribute_time_expression or self.attribute_time_contract:
            raise ValueError("Only a change can declare an attribute effective time.")
        return self


class JoinStep(BlueprintModel):
    table: str
    condition: str
    join_type: JoinType | None = None

    @field_validator("join_type", mode="before")
    @classmethod
    def normalize_join_type(cls, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        return " ".join(value.strip().lower().split())


class JoinPath(BlueprintModel):
    name: str
    base_table: str
    joins: list[JoinStep] = Field(min_length=1)

    @property
    def tables(self) -> list[str]:
        """Legacy read view used by existing validation code."""

        return [self.base_table, *(join.table for join in self.joins)]

    @property
    def join_conditions(self) -> list[str]:
        """Legacy read view used by existing validation code."""

        return [join.condition for join in self.joins]


def _legacy_id_expression(columns: list[str], fallback: str) -> str:
    if not columns:
        return fallback
    if len(columns) == 1:
        return columns[0]
    return " || ':' || ".join(f"CAST({column} AS TEXT)" for column in columns)


def _migrate_legacy_blueprint(data: dict[str, Any]) -> dict[str, Any]:
    """Convert persisted pre-contract blueprints without rewriting run artifacts."""

    object_types = data.get("object_types", [])
    event_types = data.get("event_types", [])
    timestamp_by_event = {
        mapping["event_type"]: mapping for mapping in data.get("timestamp_mappings", [])
    }

    object_mappings = []
    object_id_by_type: dict[str, str] = {}
    for legacy_object in object_types:
        source_tables = legacy_object.get("source_tables", [])
        id_columns = legacy_object.get("id_columns", [])
        source_table = source_tables[0] if source_tables else "unknown_source"
        id_expression = _legacy_id_expression(id_columns, f"{source_table}.rowid")
        object_id_by_type[legacy_object["name"]] = id_expression
        object_mappings.append(
            {
                "object_type": legacy_object["name"],
                "source_table": source_table,
                "object_id_expression": id_expression,
                "description": legacy_object.get("description"),
            }
        )

    event_mappings = []
    for legacy_event in event_types:
        event_type = legacy_event["name"]
        timestamp = timestamp_by_event.get(event_type, {})
        source_tables = legacy_event.get("source_tables", [])
        source_table = timestamp.get("source_table") or (
            source_tables[0] if source_tables else "unknown_source"
        )
        source_column = timestamp.get("source_column", "NULL")
        timestamp_expression = (
            source_column
            if source_column == "NULL" or "." in source_column
            else f"{source_table}.{source_column}"
        )
        event_mappings.append(
            {
                "event_type": event_type,
                "activity_label": event_type,
                "source_table": source_table,
                "event_id_expression": f"{source_table}.rowid",
                "timestamp_expression": timestamp_expression,
                "description": legacy_event.get("description"),
            }
        )

    event_to_object_mappings = [
        {
            "event_type": relation["event_type"],
            "object_type": relation["object_type"],
            "object_id_expression": _legacy_id_expression(
                relation.get("source_columns", []), "NULL"
            ),
            "qualifier": relation["relation_type"],
        }
        for relation in data.get("event_to_object_relations", [])
    ]
    object_to_object_mappings = [
        {
            "source_object_type": relation["source_object_type"],
            "target_object_type": relation["target_object_type"],
            "source_object_id_expression": object_id_by_type.get(
                relation["source_object_type"], "NULL"
            ),
            "target_object_id_expression": _legacy_id_expression(
                relation.get("source_columns", []), "NULL"
            ),
            "qualifier": relation["relation_type"],
        }
        for relation in data.get("object_to_object_relations", [])
    ]

    known_event_types = {mapping["event_type"] for mapping in event_mappings}
    attribute_mappings = []
    for mapping in data.get("attribute_mappings", []):
        target_type = mapping["target"]
        attribute_mappings.append(
            {
                "target_scope": (
                    "event" if target_type in known_event_types else "object"
                ),
                "target_type": target_type,
                "attribute_name": mapping["attribute_name"],
                "source_expression": (
                    f"{mapping['source_table']}.{mapping['source_column']}"
                ),
            }
        )

    join_paths = []
    for path in data.get("join_paths", []):
        tables = path.get("tables", [])
        conditions = path.get("join_conditions", [])
        if len(tables) < 2 or not conditions:
            continue
        join_paths.append(
            {
                "name": path["name"],
                "base_table": tables[0],
                "joins": [
                    {
                        "table": table,
                        "condition": conditions[min(index, len(conditions) - 1)],
                    }
                    for index, table in enumerate(tables[1:])
                ],
            }
        )

    target_process = data["target_process"]
    return {
        "target_process": target_process,
        "extraction_scope": f"Legacy extraction scope for {target_process}.",
        "object_mappings": object_mappings,
        "event_mappings": event_mappings,
        "event_to_object_mappings": event_to_object_mappings,
        "object_to_object_mappings": object_to_object_mappings,
        "attribute_mappings": attribute_mappings,
        "join_paths": join_paths,
        "filters": [],
        "assumptions": data.get("assumptions", []),
        "uncertainties": data.get("uncertainties", []),
    }


class EventIdentityRule(BlueprintModel):
    canonical_event_type: str
    event_types: list[str] = Field(min_length=2)
    identity_attributes: list[str] = Field(min_length=1)
    context_object_types: list[str] = Field(min_length=1)
    association_object_types: list[str] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    evidence_references: list[str] = Field(min_length=1)
    rationale: str = Field(min_length=1)

    @model_validator(mode="after")
    def separate_identity_and_association_context(self) -> Self:
        if set(self.context_object_types) & set(self.association_object_types):
            raise ValueError(
                "Association object types cannot also define occurrence identity."
            )
        return self


class CoverageDecision(BlueprintModel):
    item_id: str
    disposition: Literal["excluded", "unresolved"]
    rationale: str = Field(min_length=1)
    evidence_references: list[str] = Field(min_length=1)
    basis: (
        Literal[
            "outside_scope",
            "not_an_identity",
            "insufficient_identity_evidence",
            "business_meaning_unverified",
            "no_event_clock",
            "technical_recording",
            "other",
        ]
        | None
    ) = Field(default=None, exclude_if=lambda v: v is None)


class ExtractionBlueprint(ArtifactModel):
    """Agent 3 mapping plan from source schema to OCEL-oriented concepts."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True, strict=True)

    event_identity_rules: list[EventIdentityRule] = Field(
        default_factory=list, exclude_if=lambda v: not v
    )
    coverage_decisions: list[CoverageDecision] = Field(
        default_factory=list, exclude_if=lambda v: not v
    )
    target_process: str
    extraction_scope: str
    object_mappings: list[ObjectMapping]
    event_mappings: list[EventMapping]
    event_to_object_mappings: list[EventObjectMapping]
    object_to_object_mappings: list[ObjectObjectMapping]
    attribute_mappings: list[AttributeMapping]
    join_paths: list[JoinPath]
    filters: list[str]
    assumptions: list[str]
    uncertainties: list[str]

    @model_validator(mode="before")
    @classmethod
    def migrate_legacy_contract(cls, data: Any) -> Any:
        if isinstance(data, dict) and "object_types" in data:
            return _migrate_legacy_blueprint(data)
        return data

    @model_validator(mode="after")
    def validate_mapping_references(self) -> Self:
        object_types = [mapping.object_type for mapping in self.object_mappings]
        event_types = [mapping.event_type for mapping in self.event_mappings]
        join_path_names = [path.name for path in self.join_paths]

        self._validate_unique_names("object type", object_types)
        self._validate_unique_names("event type", event_types)
        self._validate_unique_names("join path", join_path_names)

        from app.domain.object_identity import canonical_object_mapping

        for mapping in self.object_mappings:
            if mapping.identity_alias_of:
                canonical_object_mapping(self, mapping.object_type)

        known_object_types = set(object_types)
        known_event_types = set(event_types)
        known_join_paths = set(join_path_names)

        event_by_type = {m.event_type: m for m in self.event_mappings}
        for mapping in self.event_mappings:
            if not mapping.exclude_if_coincident_with:
                continue
            reference = event_by_type.get(mapping.exclude_if_coincident_with)
            if (
                reference is None
                or reference is mapping
                or reference.source_table != mapping.source_table
                or reference.exclude_if_coincident_with
                or not mapping.coincidence_evidence
                or not mapping.coincidence_rationale
                or not mapping.time_contract
                or not reference.time_contract
            ):
                raise ValueError(
                    "Coincidence exclusion requires an independent same-row "
                    "mapping, time contracts and evidence."
                )
        used_identity_types = set()
        for rule in self.event_identity_rules:
            if rule.canonical_event_type not in rule.event_types:
                raise ValueError(
                    "Canonical event type must belong to its identity rule."
                )
            if len(set(rule.event_types)) != len(rule.event_types):
                raise ValueError("Identity rule event types must be distinct.")
            if used_identity_types.intersection(rule.event_types):
                raise ValueError("Event identity rules may not overlap.")
            used_identity_types.update(rule.event_types)
            for event_type in rule.event_types:
                self._require_reference(
                    "identity event type", event_type, known_event_types
                )
            for object_type in rule.context_object_types:
                self._require_reference(
                    "identity context", object_type, known_object_types
                )
            for object_type in rule.association_object_types:
                self._require_reference(
                    "identity association", object_type, known_object_types
                )
        for mapping in self.event_to_object_mappings:
            self._require_reference("event type", mapping.event_type, known_event_types)
            self._require_reference(
                "object type", mapping.object_type, known_object_types
            )
            self._require_optional_join_path(mapping.join_path, known_join_paths)

        for mapping in self.object_to_object_mappings:
            self._require_reference(
                "source object type", mapping.source_object_type, known_object_types
            )
            self._require_reference(
                "target object type", mapping.target_object_type, known_object_types
            )
            self._require_optional_join_path(mapping.join_path, known_join_paths)

        for mapping in self.attribute_mappings:
            known_types = (
                known_event_types
                if mapping.target_scope == "event"
                else known_object_types
            )
            self._require_reference(
                f"{mapping.target_scope} attribute target type",
                mapping.target_type,
                known_types,
            )
        return self

    @staticmethod
    def _validate_unique_names(label: str, values: list[str]) -> None:
        duplicates = {value for value in values if values.count(value) > 1}
        if duplicates:
            duplicate_names = ", ".join(sorted(duplicates))
            raise ValueError(f"duplicate {label} names: {duplicate_names}")

    @staticmethod
    def _require_reference(label: str, value: str, known_values: set[str]) -> None:
        if value not in known_values:
            raise ValueError(f"unknown {label}: {value}")

    @classmethod
    def _require_optional_join_path(
        cls, join_path: str | None, known_join_paths: set[str]
    ) -> None:
        if join_path is not None:
            cls._require_reference("join path", join_path, known_join_paths)

    @property
    def object_types(self) -> list[ObjectTypeBlueprint]:
        """Legacy read view for validators and the current Agent 4 scaffold."""

        return [
            ObjectTypeBlueprint(
                name=mapping.object_type,
                source_tables=[mapping.source_table],
                id_columns=[mapping.object_id_expression],
                description=mapping.description,
            )
            for mapping in self.object_mappings
        ]

    @property
    def event_types(self) -> list[EventTypeBlueprint]:
        """Legacy read view for validators and the current Agent 4 scaffold."""

        return [
            EventTypeBlueprint(
                name=mapping.event_type,
                source_tables=[mapping.source_table],
                description=mapping.description,
            )
            for mapping in self.event_mappings
        ]

    @property
    def timestamp_mappings(self) -> list[TimestampMapping]:
        """Legacy read view for validators and the current Agent 4 scaffold."""

        return [
            TimestampMapping(
                event_type=mapping.event_type,
                source_table=mapping.source_table,
                source_column=(
                    mapping.timestamp_expression.removeprefix(
                        f"{mapping.source_table}."
                    )
                ),
            )
            for mapping in self.event_mappings
        ]

    @property
    def event_to_object_relations(self) -> list[EventObjectRelation]:
        """Legacy read view for validators."""

        return [
            EventObjectRelation(
                event_type=mapping.event_type,
                object_type=mapping.object_type,
                relation_type=(
                    mapping.role_key
                    if mapping.qualifier_kind == "object_role" and mapping.role_key
                    else mapping.qualifier
                ),
                source_columns=[mapping.object_id_expression],
            )
            for mapping in self.event_to_object_mappings
        ]

    @property
    def object_to_object_relations(self) -> list[ObjectObjectRelation]:
        """Legacy read view for validators."""

        return [
            ObjectObjectRelation(
                source_object_type=mapping.source_object_type,
                target_object_type=mapping.target_object_type,
                relation_type=mapping.relation_type or mapping.qualifier,
                source_columns=[
                    mapping.source_object_id_expression,
                    mapping.target_object_id_expression,
                ],
            )
            for mapping in self.object_to_object_mappings
        ]


class IntermediateTable(ArtifactModel):
    name: str
    purpose: str
    columns: list[str] = Field(default_factory=list)


STANDARD_INTERMEDIATE_TABLE_SCHEMAS: dict[SQLIntermediateTableName, tuple[str, ...]] = {
    # Core bridge tables consumed by deterministic OCEL construction.
    "events": (
        "event_id",
        "event_type",
        "activity",
        "timestamp",
        "source_table",
        "source_pk",
    ),
    "objects": ("object_id", "object_type", "source_table", "source_pk"),
    "event_object_relations": (
        "event_id",
        "object_id",
        "object_type",
        "qualifier",
    ),
    "object_object_relations": (
        "object_id_1",
        "object_type_1",
        "object_id_2",
        "object_type_2",
        "qualifier",
    ),
    # Attribute bridge tables are part of the target contract, even though the
    # current Agent 4 scaffold does not generate them yet.
    "event_attributes": ("event_id", "attribute_name", "attribute_value"),
    "object_attributes": (
        "object_id",
        "object_type",
        "attribute_name",
        "attribute_value",
    ),
}

STANDARD_INTERMEDIATE_TABLE_PURPOSES: dict[SQLIntermediateTableName, str] = {
    "events": "One row per extracted OCEL event.",
    "objects": "One row per extracted OCEL object.",
    "event_object_relations": "Links events to participating objects.",
    "object_object_relations": "Links persistent object relationships.",
    "event_attributes": "Name/value attributes scoped to extracted events.",
    "object_attributes": "Name/value attributes scoped to extracted objects.",
}


def standardized_intermediate_tables() -> list[IntermediateTable]:
    return [
        IntermediateTable(
            name=name,
            purpose=STANDARD_INTERMEDIATE_TABLE_PURPOSES[name],
            columns=list(columns),
        )
        for name, columns in STANDARD_INTERMEDIATE_TABLE_SCHEMAS.items()
    ]


class SQLExtractionStatement(ArtifactModel):
    intermediate_table: SQLIntermediateTableName
    sql: str
    purpose: str | None = None
    blueprint_mapping: str | None = None
    row_audits: list[dict[str, str]] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_intermediate_table_tag(self) -> Self:
        expected_tag = f"-- intermediate_table: {self.intermediate_table}".lower()
        if expected_tag not in self.sql.lower():
            raise ValueError(
                "SQL extraction statements must include an "
                f"'-- intermediate_table: {self.intermediate_table}' tag."
            )
        return self


class SQLExtractionPlan(ArtifactModel):
    """Agent 4 plan boundary between ExtractionBlueprint and SQL strings."""

    target_dialect: str = "sqlite"
    intermediate_tables: list[IntermediateTable] = Field(
        default_factory=standardized_intermediate_tables
    )
    statements: list[SQLExtractionStatement] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_statement_tables_are_declared(self) -> Self:
        declared_tables = {table.name for table in self.intermediate_tables}
        for statement in self.statements:
            if statement.intermediate_table not in declared_tables:
                raise ValueError(
                    "SQL extraction statement targets undeclared intermediate "
                    f"table: {statement.intermediate_table}"
                )
        return self


class SQLGenerationResult(ArtifactModel):
    """Agent 4 output containing SQL and the expected intermediate table schema."""

    mode: SQLGenerationMode
    generated_sql_statements: list[str]
    intermediate_tables: list[IntermediateTable] = Field(default_factory=list)
    extraction_plan: SQLExtractionPlan | None = None
    assumptions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class MaterializedRowsReference(ArtifactModel):
    """Run-relative reference to lossless, non-inline SQL materialization rows."""

    format: Literal["sqlite-json-v1"] = "sqlite-json-v1"
    path: str = Field(pattern=r"^[A-Za-z0-9_.\-/]+$")
    statement_index: int = Field(ge=0)
    row_count: int = Field(ge=0)


class SQLExecutionResult(ArtifactModel):
    statement_index: int = Field(ge=0)
    sql: str
    intermediate_table_name: str | None = None
    success: bool
    error_message: str | None = None
    columns: list[str] = Field(default_factory=list)
    preview_rows: list[dict[str, JsonValue]] = Field(default_factory=list)
    materialized_rows: list[dict[str, JsonValue]] = Field(default_factory=list)
    materialized_rows_reference: MaterializedRowsReference | None = None
    row_count: int = Field(default=0, ge=0)
    diagnostics: dict[str, JsonValue] = Field(default_factory=dict)
    execution_time_ms: float = Field(ge=0.0)


class ValidationEvidence(ArtifactModel):
    """One structured observation supporting a validation issue."""

    evidence_type: Literal[
        "validator_observation",
        "source_schema",
        "source_data",
        "execution_result",
        "artifact_reference",
        "statistical_summary",
        "human_input",
    ]
    source_artifact: str | None = None
    location: str | None = None
    value: JsonValue = None
    description: str | None = None


class AcceptanceCriterion(ArtifactModel):
    """Machine-readable condition used to verify a repair."""

    criterion_id: str
    description: str
    artifact: str | None = None
    expected: JsonValue = None


class ForeignKeyPathEvidence(ArtifactModel):
    path_tables: list[str] = Field(min_length=1)
    join_conditions: list[str] = Field(default_factory=list)
    directions: list[Literal["forward", "reverse"]] = Field(default_factory=list)
    potential_fan_out_risk: bool = False
    path_candidate_id: str | None = None
    automatic_repair_eligible: bool = False


class ReachableEventObjectCandidate(ArtifactModel):
    event_type: str
    event_source_table: str
    object_type: str
    object_source_table: str
    existing_mapping: bool
    discovered_fk_paths: list[ForeignKeyPathEvidence] = Field(default_factory=list)
    plausible_fk_path_count: int = Field(ge=0)
    join_direction: Literal["same_table", "forward", "reverse", "mixed", "none"]
    ambiguous: bool = False
    potential_fan_out_risk: bool = False
    supporting_evidence: list[str] = Field(default_factory=list)
    weakening_evidence: list[str] = Field(default_factory=list)
    deterministic_repair_safe: bool = False
    reason: str


class ObjectLifecycleCoverage(ArtifactModel):
    object_type: str
    object_source_table: str
    object_role: ObjectRole
    expected_lifecycle_coverage: list[str] = Field(default_factory=list)
    current_connected_activities: list[str] = Field(default_factory=list)
    reachable_candidates: list[ReachableEventObjectCandidate] = Field(
        default_factory=list
    )
    expected_events_absent_from_blueprint: list[str] = Field(default_factory=list)
    expected_events_missing_e2o: list[str] = Field(default_factory=list)


class ValidationIssue(ArtifactModel):
    issue_id: str
    category: ValidationCategory
    severity: ValidationSeverity
    stage: ValidationStage
    code: str
    message: str
    affected_artifact: str
    affected_mapping_ids: list[str] = Field(default_factory=list)
    affected_object_types: list[str] = Field(default_factory=list)
    suggested_repair_target: RepairTarget
    repair_target_is_explicit: bool = False
    location: str | None = None
    suggested_fix: str | None = None
    blocking: bool = True
    observed: JsonValue = None
    expected: JsonValue = None
    evidence: list[ValidationEvidence] = Field(default_factory=list)
    likely_root_cause: RootCauseCategory = RootCauseCategory.UNKNOWN
    supported_repair_strategies: list[RepairStrategy] = Field(default_factory=list)
    acceptance_criteria: list[AcceptanceCriterion] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def populate_repair_contract_defaults(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data

        updated = dict(data)
        category = updated.get("category")
        if "stage" not in updated:
            updated["stage"] = _default_validation_stage(category)
        if "code" not in updated:
            updated["code"] = updated.get("issue_id", "unknown_issue")
        if "affected_artifact" not in updated:
            updated["affected_artifact"] = _default_affected_artifact(category)
        target_was_explicit = "suggested_repair_target" in updated
        if not target_was_explicit:
            updated["suggested_repair_target"] = _default_suggested_repair_target(
                category
            )
        updated["suggested_repair_target"] = _normalize_repair_target(
            updated["suggested_repair_target"]
        )
        if "repair_target_is_explicit" not in updated:
            updated["repair_target_is_explicit"] = target_was_explicit
        if updated.get("severity") == "blocking":
            updated["blocking"] = True
        return updated


class ProcessCandidateCoverageReport(ArtifactModel):
    """Deterministic Agent-1 coverage evidence; it does not decide process scope."""

    entries: list[ProcessCandidateCoverageEntry] = Field(default_factory=list)
    issues: list[ValidationIssue] = Field(default_factory=list)
    selected_candidate_name: str | None = None
    selected_candidate_id: str | None = None

    @property
    def has_blocking_issues(self) -> bool:
        return any(issue.blocking for issue in self.issues)


class BlueprintCoverageReport(ArtifactModel):
    """Lifecycle and reachable-E2O evidence without automatic semantic repair."""

    object_coverages: list[ObjectLifecycleCoverage] = Field(default_factory=list)
    event_types_absent_from_blueprint: list[str] = Field(default_factory=list)
    issues: list[ValidationIssue] = Field(default_factory=list)


class DistributionSummary(ArtifactModel):
    count: int = Field(default=0, ge=0)
    minimum: int = Field(default=0, ge=0)
    maximum: int = Field(default=0, ge=0)
    mean: float = Field(default=0.0, ge=0.0)
    median: float = Field(default=0.0, ge=0.0)
    values: list[int] = Field(default_factory=list)


class OCELStructuralQuality(ArtifactModel):
    unique_event_ids: bool
    unique_object_ids: bool
    dangling_e2o_count: int = Field(ge=0)
    dangling_o2o_count: int = Field(ge=0)
    event_type_references_valid: bool
    object_type_references_valid: bool
    qualifier_coverage: float = Field(ge=0.0, le=1.0)
    qualifier_semantic_valid_count: int = Field(default=0, ge=0)
    neutral_json_o2o_relation_count: int = Field(
        default=0, ge=0,
        description=(
            "Serialized relations matching the exact neutral JSON mapping contract; "
            "not business-semantic accuracy or source verification by this report."
        ),
    )
    qualifier_relation_count: int = Field(default=0, ge=0)
    qualifier_validation_basis: str = (
        "versioned Blueprint relation semantics and materialized qualifiers"
    )
    sqlite_export_created: bool
    sqlite_import_contract_valid: bool
    sqlite_contract_issues: list[str] = Field(default_factory=list)


class OCELCountMetrics(ArtifactModel):
    events_per_event_type: dict[str, int] = Field(default_factory=dict)
    events_per_mapping_type: dict[str, int] = Field(default_factory=dict)
    objects_per_object_type: dict[str, int] = Field(default_factory=dict)
    e2o_per_event_object_type_pair: dict[str, int] = Field(default_factory=dict)
    o2o_per_object_type_pair: dict[str, int] = Field(default_factory=dict)
    distinct_activities_per_object_type: dict[str, int] = Field(default_factory=dict)
    events_per_object_instance: DistributionSummary = Field(
        default_factory=DistributionSummary
    )
    isolated_object_count: int = Field(default=0, ge=0)
    event_disconnected_objects_per_object_type: dict[str, int] = Field(
        default_factory=dict
    )
    o2o_relations_touching_event_disconnected_objects: int = Field(default=0, ge=0)
    o2o_relations_between_event_disconnected_objects: int = Field(default=0, ge=0)
    object_instances_with_one_event: int = Field(default=0, ge=0)
    object_types_with_no_e2o: list[str] = Field(default_factory=list)
    event_types_with_no_e2o: list[str] = Field(default_factory=list)
    total_events: int = Field(default=0, ge=0)
    total_objects: int = Field(default=0, ge=0)
    total_e2o: int = Field(default=0, ge=0)
    total_o2o: int = Field(default=0, ge=0)


class LifecycleCoverageMetric(ArtifactModel):
    object_type: str
    expected_activities: list[str] = Field(default_factory=list)
    declared_expected_activities: list[str] = Field(default_factory=list)
    evidence_supported_expected_activities: list[str] = Field(default_factory=list)
    expectation_sources: list[str] = Field(default_factory=list)
    expectation_assessed: bool = True
    materialized_activities: list[str] = Field(default_factory=list)
    missing_activities: list[str] = Field(default_factory=list)
    coverage_ratio: float | None = Field(default=None, ge=0.0, le=1.0)


class OCELCoverageMetrics(ArtifactModel):
    selected_candidate_events_total: int = Field(default=0, ge=0)
    selected_candidate_events_represented: list[str] = Field(default_factory=list)
    selected_candidate_events_missing: list[str] = Field(default_factory=list)
    blueprint_events_total: int = Field(default=0, ge=0)
    blueprint_events_materialized: list[str] = Field(default_factory=list)
    blueprint_events_missing: list[str] = Field(default_factory=list)
    blueprint_e2o_pairs_total: int = Field(default=0, ge=0)
    blueprint_e2o_pairs_materialized: list[str] = Field(default_factory=list)
    blueprint_e2o_pairs_missing: list[str] = Field(default_factory=list)
    candidate_timestamp_evidence_total: int = Field(default=0, ge=0)
    candidate_timestamp_evidence_represented: list[str] = Field(default_factory=list)
    candidate_timestamp_evidence_missing: list[str] = Field(default_factory=list)
    lifecycle_coverage: list[LifecycleCoverageMetric] = Field(default_factory=list)


class OCELRepairEffect(ArtifactModel):
    stage: str
    attempt: int = Field(ge=1)
    issue_codes: list[str] = Field(default_factory=list)
    strategy: RepairStrategy | None = None
    before_counts: dict[str, int] = Field(default_factory=dict)
    after_counts: dict[str, int] = Field(default_factory=dict)
    mappings_added: list[str] = Field(default_factory=list)
    mappings_removed: list[str] = Field(default_factory=list)
    event_count_delta: int | None = None
    object_count_delta: int | None = None
    e2o_delta: int | None = None
    o2o_delta: int | None = None
    potential_fanout_warnings: list[str] = Field(default_factory=list)
    termination_reason: TerminationReason | None = None


RuntimeQualityLayerStatus = Literal[
    "checks_passed",
    "issues_detected",
    "unassessed",
]


class RuntimeQualityLayer(ArtifactModel):
    """One runtime evidence layer without claiming benchmark correctness."""

    status: RuntimeQualityLayerStatus = "unassessed"
    assessed: bool = False
    highest_severity: ValidationSeverity | None = None
    issue_count: int = Field(default=0, ge=0)
    issue_ids: list[str] = Field(default_factory=list)
    metrics: dict[str, JsonValue] = Field(default_factory=dict)
    interpretation: str
    limitations: list[str] = Field(default_factory=list)


class OCELQualityIssueCounts(ArtifactModel):
    total: int = Field(default=0, ge=0)
    by_severity: dict[str, int] = Field(default_factory=dict)
    by_stage: dict[str, int] = Field(default_factory=dict)


def _legacy_unassessed_layer() -> RuntimeQualityLayer:
    return RuntimeQualityLayer(
        interpretation=("This layer was not recorded by the producing report version."),
        limitations=["Load-compatible legacy report; regenerate to assess this layer."],
    )


class OCELQualityReport(ArtifactModel):
    activity_preservation: dict[str, Any] = Field(default_factory=dict)
    semantic_coverage: dict[str, Any] = Field(default_factory=dict)
    temporal_diagnostics: dict[str, Any] = Field(default_factory=dict)
    structural: OCELStructuralQuality
    counts: OCELCountMetrics
    coverage: OCELCoverageMetrics
    repair_effects: list[OCELRepairEffect] = Field(default_factory=list)
    issues: list[ValidationIssue] = Field(default_factory=list)
    structural_validity: RuntimeQualityLayer = Field(
        default_factory=_legacy_unassessed_layer
    )
    schema_grounding: RuntimeQualityLayer = Field(
        default_factory=_legacy_unassessed_layer
    )
    mapping_completeness: RuntimeQualityLayer = Field(
        default_factory=_legacy_unassessed_layer
    )
    semantic_plausibility: RuntimeQualityLayer = Field(
        default_factory=_legacy_unassessed_layer
    )
    ambiguity_and_uncertainty: RuntimeQualityLayer = Field(
        default_factory=_legacy_unassessed_layer
    )
    issue_counts: OCELQualityIssueCounts = Field(default_factory=OCELQualityIssueCounts)
    unassessed_dimensions: list[str] = Field(default_factory=list)
    interpretation_limits: list[str] = Field(default_factory=list)
    benchmark_accuracy_included: Literal[False] = False
    generated_after_successful_export: bool = True


def _default_validation_stage(category: object) -> ValidationStage:
    if category == "sql_validation":
        return "agent4_sql"
    if category == "ocel_structural_validation":
        return "intermediate_tables"
    if category in {
        "blueprint_consistency_validation",
        "semantic_process_validation",
    }:
        return "agent3_blueprint"
    return "agent3_blueprint"


def _default_affected_artifact(category: object) -> str:
    if category == "sql_validation":
        return "sql_generation_result"
    if category == "ocel_structural_validation":
        return "intermediate_tables"
    if category in {
        "blueprint_consistency_validation",
        "semantic_process_validation",
    }:
        return "extraction_blueprint"
    return "unknown"


def _default_suggested_repair_target(
    category: object,
) -> RepairTarget:
    if category == "sql_validation":
        return RepairTarget.AGENT4_TRANSLATION
    if category == "ocel_structural_validation":
        return RepairTarget.AGENT4_TRANSLATION
    if category == "blueprint_consistency_validation":
        return RepairTarget.AGENT3_BLUEPRINT
    if category == "semantic_process_validation":
        return RepairTarget.HUMAN_REVIEW
    return RepairTarget.HUMAN_REVIEW


def _normalize_repair_target(value: object) -> object:
    """Load target names emitted by older validation artifacts."""

    if isinstance(value, RepairTarget):
        return value
    aliases = {
        "blueprint": RepairTarget.AGENT3_BLUEPRINT,
        "sql": RepairTarget.AGENT4_TRANSLATION,
        "validation": RepairTarget.HUMAN_REVIEW,
        "agent_1_candidates": RepairTarget.AGENT1_CANDIDATES,
        "agent_2_selection": RepairTarget.AGENT2_SELECTION,
        "agent_3_blueprint": RepairTarget.AGENT3_BLUEPRINT,
        "agent4_sql": RepairTarget.AGENT4_TRANSLATION,
        "agent_4_sql": RepairTarget.AGENT4_TRANSLATION,
        "agent_4_translation": RepairTarget.AGENT4_TRANSLATION,
        "manual_review": RepairTarget.HUMAN_REVIEW,
        "agent_5_review": RepairTarget.HUMAN_REVIEW,
    }
    return aliases.get(value, value)


class ValidationReport(ArtifactModel):
    """Aggregates validation layers so each issue keeps its repair context."""

    sql_validation: list[ValidationIssue] = Field(default_factory=list)
    ocel_structural_validation: list[ValidationIssue] = Field(default_factory=list)
    semantic_process_validation: list[ValidationIssue] = Field(default_factory=list)
    blueprint_consistency_validation: list[ValidationIssue] = Field(
        default_factory=list
    )

    @property
    def all_issues(self) -> list[ValidationIssue]:
        return [
            *self.sql_validation,
            *self.ocel_structural_validation,
            *self.semantic_process_validation,
            *self.blueprint_consistency_validation,
        ]

    @property
    def has_blocking_issues(self) -> bool:
        return any(issue.blocking for issue in self.all_issues)

    @model_validator(mode="after")
    def validate_issue_categories(self) -> Self:
        expected_categories: dict[str, ValidationCategory] = {
            "sql_validation": "sql_validation",
            "ocel_structural_validation": "ocel_structural_validation",
            "semantic_process_validation": "semantic_process_validation",
            "blueprint_consistency_validation": "blueprint_consistency_validation",
        }
        for field_name, expected_category in expected_categories.items():
            for issue in getattr(self, field_name):
                if issue.category != expected_category:
                    raise ValueError(
                        f"issue {issue.issue_id} in {field_name} must use category "
                        f"{expected_category}"
                    )
        return self


class BlueprintComponentReplacement(ArtifactModel):
    component_key: str = Field(min_length=1)
    value: JsonValue


class BlueprintComponentAddition(ArtifactModel):
    kind: Literal[
        "object",
        "event",
        "e2o",
        "o2o",
        "attribute",
        "join",
        "filter",
        "assumption",
        "uncertainty",
        "identity_rule",
        "coverage_decision",
    ]
    value: JsonValue


class BlueprintComponentRemoval(ArtifactModel):
    component_key: str = Field(min_length=1)
    reason: str = Field(min_length=1)


class BlueprintComponentPatch(ArtifactModel):
    replacements: list[BlueprintComponentReplacement] = Field(
        default_factory=list, max_length=64
    )
    additions: list[BlueprintComponentAddition] = Field(
        default_factory=list, max_length=64
    )
    removals: list[BlueprintComponentRemoval] = Field(
        default_factory=list, max_length=8
    )


class ReviseBlueprintComponentsOperation(BlueprintComponentPatch):
    operation: Literal["revise_blueprint_components"]
    before_signature: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    evidence_ids: list[str] = Field(min_length=1)
    reason: str = Field(min_length=1)


class NamespaceObjectIdsOperation(ArtifactModel):
    operation: Literal["namespace_object_ids"]
    reason: str


class UpdateEventIdExpressionOperation(ArtifactModel):
    operation: Literal["update_event_id_expression"]
    event_type: str
    event_id_expression: str
    reason: str | None = None


class UpdateEventFieldsOperation(ArtifactModel):
    operation: Literal["update_event_fields"]
    event_type: str
    before_signature: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    changes: dict[str, JsonValue] = Field(min_length=1)
    evidence_ids: list[str] = Field(min_length=1)
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def allowlisted_fields(self) -> Self:
        allowed = {
            "timestamp_expression",
            "time_contract",
            "calendar_composition",
            "activity_expression",
            "where_condition",
        }
        if not set(self.changes) <= allowed:
            raise ValueError("Unsupported event field patch.")
        return self


class AddEventMappingOperation(ArtifactModel):
    operation: Literal["add_event_mapping"]
    mapping: EventMapping
    reason: str


class AddJoinPathOperation(ArtifactModel):
    operation: Literal["add_join_path"]
    join_path: JoinPath
    reason: str | None = None


class AttachJoinPathCandidateOperation(ArtifactModel):
    operation: Literal["attach_join_path_candidate"]
    relation_mapping_id: str = Field(min_length=1)
    path_candidate_id: str = Field(min_length=1)
    join_path: JoinPath
    reason: str


class NormalizeO2OEndpointsOperation(ArtifactModel):
    operation: Literal["normalize_o2o_endpoints"]
    source_object_type: str = Field(min_length=1)
    target_object_type: str = Field(min_length=1)
    source_object_id_expression: str = Field(min_length=1)
    target_object_id_expression: str = Field(min_length=1)
    path_candidate_id: str | None = None
    join_path: JoinPath | None = None
    clear_relation_source: bool = False
    reason: str

    @model_validator(mode="after")
    def validate_join_path_evidence(self) -> Self:
        if self.clear_relation_source and (
            self.path_candidate_id is None or self.join_path is not None
        ):
            raise ValueError(
                "Clearing an explicit source requires direct FK-path evidence "
                "and must not introduce a join."
            )
        if self.join_path is not None and self.path_candidate_id is None:
            raise ValueError(
                "normalize_o2o_endpoints join_path requires path_candidate_id"
            )
        return self


class UpdateE2OObjectRoleOperation(ArtifactModel):
    operation: Literal["update_e2o_object_role"]
    event_type: str = Field(min_length=1)
    object_type: str = Field(min_length=1)
    role_key: str = Field(min_length=1)
    qualifier_description: str | None = None
    reason: str


class InvertO2ORelationOperation(ArtifactModel):
    operation: Literal["invert_o2o_relation"]
    source_object_type: str = Field(min_length=1)
    target_object_type: str = Field(min_length=1)
    swap_endpoints: bool = False
    reason: str


class UpdateO2ORelationSemanticsOperation(ArtifactModel):
    operation: Literal["update_o2o_relation_semantics"]
    source_object_type: str = Field(min_length=1)
    target_object_type: str = Field(min_length=1)
    predicate_namespace_version: str = Field(min_length=1)
    relation_type: str = Field(min_length=1)
    inverse_relation_type: str = Field(min_length=1)
    canonical_direction: Literal["forward", "inverse"]
    relation_description: str = Field(min_length=1)
    reason: str


class MoveAttributeScopeOperation(ArtifactModel):
    operation: Literal["move_attribute_scope"]
    source_scope: Literal["event", "object"]
    source_target_type: str = Field(min_length=1)
    attribute_name: str = Field(min_length=1)
    target_scope: Literal["event", "object"]
    target_type: str = Field(min_length=1)
    semantic_role: AttributeSemanticRole
    temporal_behavior: AttributeTemporalBehavior
    scope_rationale: str = Field(min_length=1)
    evidence_references: list[str] = Field(min_length=1)
    reason: str


class UpdateEventSourceIdentityOperation(ArtifactModel):
    operation: Literal["update_event_source_identity"]
    event_type: str = Field(min_length=1)
    event_source_key_expression: str = Field(min_length=1)
    reason: str


class AddE2OMappingOperation(ArtifactModel):
    operation: Literal["add_e2o_mapping"]
    mapping: EventObjectMapping
    reason: str | None = None


class RemoveE2OMappingOperation(ArtifactModel):
    operation: Literal["remove_e2o_mapping"]
    event_type: str = Field(min_length=1)
    object_type: str = Field(min_length=1)
    reason: str


class AddO2OMappingOperation(ArtifactModel):
    operation: Literal["add_o2o_mapping"]
    mapping: ObjectObjectMapping
    reason: str | None = None


class AddAttributeMappingOperation(ArtifactModel):
    operation: Literal["add_attribute_mapping"]
    mapping: AttributeMapping
    reason: str = Field(min_length=1)


class AddAssumptionOperation(ArtifactModel):
    operation: Literal["add_assumption"]
    assumption: str
    reason: str | None = None


class AcceptWarningOperation(ArtifactModel):
    operation: Literal["accept_warning"]
    issue_id: str
    rationale: str


class AddCandidateEventOperation(ArtifactModel):
    operation: Literal["add_candidate_event"]
    hint: ProcessEventHint
    reason: str


class AddRelevantTableOperation(ArtifactModel):
    operation: Literal["add_relevant_table"]
    table_name: str = Field(min_length=1)
    originating_issue_ids: list[str] = Field(default_factory=list)
    reason: str


class AddCandidateAssumptionOperation(ArtifactModel):
    operation: Literal["add_candidate_assumption"]
    assumption: str = Field(min_length=1)
    originating_issue_ids: list[str] = Field(default_factory=list)
    reason: str


class AcceptCandidateWarningOperation(ArtifactModel):
    operation: Literal["accept_candidate_warning"]
    issue_id: str = Field(min_length=1)
    rationale: str = Field(min_length=1)


class AddTimestampDispositionOperation(ArtifactModel):
    operation: Literal["add_timestamp_disposition"]
    disposition: TimestampDisposition
    originating_issue_ids: list[str] = Field(min_length=1)
    reason: str


CandidateRepairOperation = Annotated[
    AddCandidateEventOperation
    | AddRelevantTableOperation
    | AddCandidateAssumptionOperation
    | AcceptCandidateWarningOperation
    | AddTimestampDispositionOperation,
    Field(discriminator="operation"),
]


BlueprintRepairOperation = Annotated[
    UpdateEventIdExpressionOperation
    | NamespaceObjectIdsOperation
    | ReviseBlueprintComponentsOperation
    | UpdateEventFieldsOperation
    | AddEventMappingOperation
    | AddJoinPathOperation
    | AttachJoinPathCandidateOperation
    | NormalizeO2OEndpointsOperation
    | UpdateE2OObjectRoleOperation
    | InvertO2ORelationOperation
    | UpdateO2ORelationSemanticsOperation
    | MoveAttributeScopeOperation
    | UpdateEventSourceIdentityOperation
    | AddE2OMappingOperation
    | RemoveE2OMappingOperation
    | AddO2OMappingOperation
    | AddAttributeMappingOperation
    | AddAssumptionOperation
    | AcceptWarningOperation,
    Field(discriminator="operation"),
]

RepairTargetArtifact = Literal[
    "process_candidates",
    "process_selection",
    "extraction_blueprint",
    "sql_generation_result",
    "intermediate_tables",
    "ocel_export",
    "manual_review",
]


class RepairPlan(ArtifactModel):
    """Structured repair patch contract; execution is intentionally separate."""

    target_artifact: RepairTargetArtifact
    reason: str
    triggering_issue_ids: list[str] = Field(default_factory=list)
    operations: list[BlueprintRepairOperation] = Field(default_factory=list)
    assumptions_added: list[str] = Field(default_factory=list)
    warnings_accepted: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_blueprint_operations_target_blueprint(self) -> Self:
        blueprint_only_operations = {
            "revise_blueprint_components",
            "update_event_fields",
            "update_event_id_expression",
            "update_event_source_identity",
            "add_event_mapping",
            "add_join_path",
            "attach_join_path_candidate",
            "normalize_o2o_endpoints",
            "update_e2o_object_role",
            "invert_o2o_relation",
            "update_o2o_relation_semantics",
            "move_attribute_scope",
            "add_e2o_mapping",
            "remove_e2o_mapping",
            "add_o2o_mapping",
            "add_attribute_mapping",
            "add_assumption",
        }
        if self.target_artifact != "extraction_blueprint" and any(
            operation.operation in blueprint_only_operations
            for operation in self.operations
        ):
            raise ValueError(
                "Blueprint repair operations require target_artifact "
                "'extraction_blueprint'."
            )
        return self


class CandidateRepairPlan(ArtifactModel):
    """Additive structured patch for one selected ProcessCandidate."""

    target_artifact: Literal["process_candidates"] = "process_candidates"
    target_candidate_name: str = Field(min_length=1)
    triggering_issue_ids: list[str] = Field(min_length=1)
    reason: str = Field(min_length=1)
    operations: list[CandidateRepairOperation] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_unique_triggering_issue_ids(self) -> Self:
        if len(self.triggering_issue_ids) != len(set(self.triggering_issue_ids)):
            raise ValueError("triggering_issue_ids must be unique")
        return self


class RepairAttempt(ArtifactModel):
    repair_iteration: int = Field(ge=1)
    issue_ids: list[str] = Field(min_length=1)
    issue_codes: list[str] = Field(default_factory=list)
    repair_target: RepairTarget
    repair_strategy: RepairStrategy | None = None
    input_artifact_type: str | None = None
    output_artifact_type: str | None = None
    operation_signature: str | None = None
    issue_signature: str | None = None
    input_artifact_signature: str | None = None
    output_artifact_signature: str | None = None
    prompt_used: str | None = None
    trace_reference: str | None = None
    attempt_artifact_paths: dict[str, str] = Field(default_factory=dict)
    operations_applied: list[JsonValue] = Field(default_factory=list)
    validation_passed_after_repair: bool | None = None
    termination_reason: TerminationReason | None = None
    invalidates_downstream_artifacts: bool = False
    downstream_artifacts_invalidated: list[str] = Field(default_factory=list)
    no_op: bool = False
    quality_gate_passed: bool | None = None
    quality_gate_failures: list[str] = Field(default_factory=list)
    issue_severity_weight_before: int | None = Field(default=None, ge=0)
    issue_severity_weight_after: int | None = Field(default=None, ge=0)
    error_message: str | None = None
    changes_made: list[str]
    success: bool
    outcome_schema_version: str = "2.0"
    patch_applied: bool | None = None
    trigger_issue_resolved: bool | None = None
    stage_completed: bool | None = None
    human_review_required: bool | None = None

    @model_validator(mode="before")
    @classmethod
    def normalize_legacy_repair_target(cls, data: Any) -> Any:
        if not isinstance(data, dict) or "repair_target" not in data:
            return data
        updated = dict(data)
        updated["repair_target"] = _normalize_repair_target(updated["repair_target"])
        return updated

    @model_validator(mode="after")
    def derive_backward_compatible_outcomes(self) -> Self:
        """Expose disjoint outcomes without reinterpreting legacy ``success``."""

        if self.patch_applied is None:
            modifying_operations = [
                operation
                for operation in self.operations_applied
                if isinstance(operation, dict)
                and operation.get("operation")
                not in {"accept_warning", "accept_candidate_warning"}
            ]
            rejected = self.termination_reason in {
                TerminationReason.OPERATION_FAILED,
                TerminationReason.NO_CHANGE,
                TerminationReason.REPEATED_ISSUE_AND_PATCH,
                TerminationReason.REPEATED_PATCH,
                TerminationReason.REPEATED_ISSUE_STATE,
                TerminationReason.OSCILLATION_DETECTED,
                TerminationReason.QUALITY_GATE_REJECTED,
            }
            object.__setattr__(
                self,
                "patch_applied",
                bool(modifying_operations or self.changes_made)
                and not self.no_op
                and not rejected,
            )
        if self.trigger_issue_resolved is None:
            object.__setattr__(
                self,
                "trigger_issue_resolved",
                True if self.validation_passed_after_repair is True else None,
            )
        if self.stage_completed is None:
            object.__setattr__(
                self,
                "stage_completed",
                self.termination_reason == TerminationReason.VALIDATION_PASSED,
            )
        if self.human_review_required is None:
            object.__setattr__(
                self,
                "human_review_required",
                self.termination_reason
                in {
                    TerminationReason.HUMAN_REVIEW_REQUIRED,
                    TerminationReason.AUTOMATIC_REPAIR_UNSUPPORTED,
                    TerminationReason.QUALITY_GATE_REJECTED,
                },
            )
        return self


class RepairHistory(ArtifactModel):
    attempts: list[RepairAttempt] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_unique_iterations(self) -> Self:
        iterations = [attempt.repair_iteration for attempt in self.attempts]
        duplicate_iterations = {
            iteration for iteration in iterations if iterations.count(iteration) > 1
        }
        if duplicate_iterations:
            duplicates = ", ".join(str(value) for value in sorted(duplicate_iterations))
            raise ValueError(f"duplicate repair iterations: {duplicates}")
        return self


RepairBlockingBehavior = Literal["stop", "continue", "escalate"]


class RepairPolicy(ArtifactModel):
    """Bounded repair rules for one concrete workflow stage."""

    stage: str
    target_artifact: RepairTargetArtifact
    repair_target: RepairTarget
    supported_issue_codes: list[str] = Field(default_factory=list)
    allowed_strategies: list[RepairStrategy] = Field(default_factory=list)
    maximum_attempts: int = Field(ge=0)
    maximum_changed_operations: int = Field(default=100, ge=0)
    blocking_behavior: RepairBlockingBehavior = "stop"
    llm_use_allowed: bool = False
    enforce_quality_gate: bool = False
    escalation_target: RepairTarget = RepairTarget.HUMAN_REVIEW
    downstream_artifacts: list[str] = Field(default_factory=list)


class RepairValidationSnapshot(ArtifactModel):
    """Attempt-level validation evidence before or after a repair patch."""

    stage: str
    issues: list[ValidationIssue] = Field(default_factory=list)
    has_blocking_issues: bool = False


class BlueprintRepairExpressionChange(ArtifactModel):
    event_type: str
    before_expression: str
    after_expression: str


class BlueprintRepairHistoryEntry(ArtifactModel):
    issue_id: str
    issue_code: str
    operations_applied: list[BlueprintRepairOperation] = Field(default_factory=list)
    expression_changes: list[BlueprintRepairExpressionChange] = Field(
        default_factory=list
    )
    validation_passed_after_repair: bool


class BlueprintRepairResult(ArtifactModel):
    repaired_blueprint: ExtractionBlueprint
    repair_plan: RepairPlan
    history_entry: BlueprintRepairHistoryEntry
    validation_issues_after_repair: list[ValidationIssue] = Field(default_factory=list)


class AgentStepTrace(ArtifactModel):
    """Reproducibility record for one agent step, including prompts and outputs."""

    step_name: str
    agent_name: str
    provider: str
    model: str = "unknown"
    requested_model: str | None = None
    actual_model: str | None = None
    model_provider: str | None = None
    upstream_provider: str | None = None
    provider_response_id: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    prompt_template_path: str
    prompt_template_version: str | None = None
    rendered_prompt: str
    input_artifact_paths: list[str] = Field(default_factory=list)
    input_snapshot: dict[str, JsonValue] | None = None
    raw_response: JsonValue = None
    parsed_output: JsonValue = None
    execution_mode: TraceExecutionMode = "llm"
    output_source: TraceOutputSource = "llm_response"
    parsing_skipped: bool = False
    llm_call_attempted: bool = True
    parsing_success: bool | None = None
    fallback_used: bool = False
    validation_errors: list[str] = Field(default_factory=list)
    started_at: datetime
    finished_at: datetime
    duration_ms: float = Field(ge=0.0)
    token_usage: dict[str, JsonValue] | None = None
    cost_usd: float | None = Field(default=None, ge=0.0)
    cost_source: Literal["actual", "estimated", "unavailable"] = "unavailable"
    pricing_snapshot: dict[str, JsonValue] | None = None
    estimated_cost: float | None = Field(default=None, ge=0.0)
    estimated_cost_usd: float | None = Field(default=None, ge=0.0)
    estimated_cost_cents: float | None = Field(default=None, ge=0.0)
    error_message: str | None = None
    provider_error: dict[str, JsonValue] | None = None
    provider_attempt_count: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def validate_finished_after_started(self) -> Self:
        if self.finished_at < self.started_at:
            raise ValueError("finished_at must be greater than or equal to started_at")
        return self


LEGACY_AGENT_4_MODE_FIELD = "agent_4_mode"


def _migrate_legacy_agent_4_run_field(data: Any) -> Any:
    """Normalize removed Agent 4 fields in persisted pre-refactor run artifacts."""

    if not isinstance(data, dict):
        return data
    migrated = dict(data)
    migrated.pop(LEGACY_AGENT_4_MODE_FIELD, None)
    sql_result = migrated.get("sql_generation_result")
    if isinstance(sql_result, dict) and sql_result.get("mode") == "llm":
        normalized_sql_result = dict(sql_result)
        normalized_sql_result["mode"] = "deterministic"
        migrated["sql_generation_result"] = normalized_sql_result
    return migrated


class DatasetSourceProvenance(ArtifactModel):
    """Safe, reproducible identity of the source database used by a run."""

    dataset_id: str
    source_type: Literal["sqlite"] = "sqlite"
    source_identifier: str
    storage: Literal["repository", "external"]
    sha256: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    size_bytes: int = Field(ge=0)
    captured_at: datetime


class WorkflowRunMetadata(ArtifactModel):
    run_id: str
    display_name: str | None = None
    dataset_id: str
    dataset_provenance: DatasetSourceProvenance | None = None
    git_commit_hash: str | None = None
    created_at: datetime
    updated_at: datetime
    config_snapshot: dict[str, JsonValue] = Field(default_factory=dict)
    workflow_variant: str
    human_in_the_loop: bool
    manual_process_selection: bool = False
    manual_process_selection_consumed: bool = False
    selection_review_required: bool = False
    selection_review_issue_ids: list[str] = Field(default_factory=list)
    local_clock_policy: Literal["strict", "preserve_local"] = "strict"
    enable_repair: bool = True
    max_repair_attempts: int = Field(default=3, ge=0)
    enable_candidate_repair: bool = False
    max_candidate_repair_attempts: int = Field(default=1, ge=0)
    candidate_repair_strategy: Literal["targeted_llm"] = "targeted_llm"
    blueprint_repair_strategy: BlueprintRepairStrategy = "deterministic_only"
    enable_post_sql_repair: bool = False
    max_post_sql_repair_attempts: int = Field(default=1, ge=0)
    materialized_fanout_ratio_threshold: float = Field(default=10.0, gt=1.0)
    max_repair_iterations: int = Field(ge=0)
    current_step: str = "unknown"
    progress: dict[str, JsonValue] | None = None
    selected_process_name: str | None = None
    agent_1_mode: str | None = None
    agent_3_mode: str | None = None
    sample_limit: int | None = Field(default=None, ge=0)
    status: WorkflowStatus
    failure_reason: str | None = None
    failure_details: dict[str, JsonValue] | None = None
    total_estimated_cost_usd: float | None = Field(default=None, ge=0.0)
    total_cost_usd: float | None = Field(default=None, ge=0.0)
    total_actual_cost_usd: float = Field(default=0.0, ge=0.0)
    total_prompt_tokens: int = Field(default=0, ge=0)
    total_completion_tokens: int = Field(default=0, ge=0)
    total_reasoning_tokens: int = Field(default=0, ge=0)
    total_cached_tokens: int = Field(default=0, ge=0)
    total_cache_write_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)

    @model_validator(mode="before")
    @classmethod
    def migrate_legacy_agent_4_mode(cls, data: Any) -> Any:
        return _migrate_legacy_agent_4_run_field(data)


class WorkflowStageProgress(ArtifactModel):
    """One backend-persisted workflow stage shown without UI inference."""

    stage_id: str
    title: str
    status: WorkflowStageStatus = "pending"
    description: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    attempt: int | None = Field(default=None, ge=1)
    max_attempts: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def validate_stage_timestamps(self) -> Self:
        if (
            self.started_at is not None
            and self.finished_at is not None
            and self.finished_at < self.started_at
        ):
            raise ValueError("finished_at must be greater than or equal to started_at")
        if self.attempt is not None and self.max_attempts is not None:
            if self.attempt > self.max_attempts:
                raise ValueError("attempt must not exceed max_attempts")
        return self


class WorkflowProgress(ArtifactModel):
    """Monotone progress snapshot persisted alongside every run checkpoint."""

    revision: int = Field(default=0, ge=0)
    current_stage_id: str | None = None
    workflow_status: WorkflowStatus
    started_at: datetime
    finished_at: datetime | None = None
    updated_at: datetime
    stages: list[WorkflowStageProgress] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_active_stage(self) -> Self:
        stage_ids = [stage.stage_id for stage in self.stages]
        if len(stage_ids) != len(set(stage_ids)):
            raise ValueError("workflow progress stage IDs must be unique")
        active = [
            stage for stage in self.stages if stage.status in {"running", "waiting"}
        ]
        if len(active) > 1:
            raise ValueError("workflow progress may contain at most one active stage")
        if active:
            if self.current_stage_id != active[0].stage_id:
                raise ValueError("current_stage_id must identify the active stage")
        elif self.current_stage_id is not None and self.workflow_status != "failed":
            raise ValueError("current_stage_id requires an active or failed workflow")
        if self.current_stage_id is not None and self.current_stage_id not in stage_ids:
            raise ValueError("current_stage_id must identify a persisted stage")
        if self.finished_at is not None and self.finished_at < self.started_at:
            raise ValueError("finished_at must be greater than or equal to started_at")
        return self


class WorkflowRunState(ArtifactModel):
    occurrence_association_audit: dict[str, JsonValue] | None = None
    local_clock_policy: Literal["strict", "preserve_local"] = "strict"
    local_clock_policy_audit: dict[str, JsonValue] | None = None
    """Complete persisted state for one workflow execution or paused run."""

    run_id: str
    recovery_parent_run_id: str | None = None
    recovery_depth: int = Field(default=0, ge=0, le=2)
    human_reviewed: bool = False
    dataset_id: str
    dataset_provenance: DatasetSourceProvenance | None = None
    display_name: str | None = None
    git_commit_hash: str | None = None
    config: dict[str, JsonValue]
    config_snapshot: dict[str, JsonValue] = Field(default_factory=dict)
    workflow_variant: str = "mock"
    human_in_the_loop: bool = False
    manual_process_selection: bool = False
    manual_process_selection_consumed: bool = False
    selection_review_required: bool = False
    selection_review_issue_ids: list[str] = Field(default_factory=list)
    enable_repair: bool = True
    max_repair_attempts: int = Field(default=3, ge=0)
    enable_candidate_repair: bool = False
    max_candidate_repair_attempts: int = Field(default=1, ge=0)
    candidate_repair_strategy: Literal["targeted_llm"] = "targeted_llm"
    blueprint_repair_strategy: BlueprintRepairStrategy = "deterministic_only"
    enable_post_sql_repair: bool = False
    max_post_sql_repair_attempts: int = Field(default=1, ge=0)
    materialized_fanout_ratio_threshold: float = Field(default=10.0, gt=1.0)
    max_repair_iterations: int = Field(default=0, ge=0)
    current_step: str
    status: WorkflowStatus
    progress: WorkflowProgress | None = None
    failure_reason: str | None = None
    failure_details: dict[str, JsonValue] | None = None
    total_estimated_cost_usd: float | None = Field(default=None, ge=0.0)
    total_cost_usd: float | None = Field(default=None, ge=0.0)
    total_actual_cost_usd: float = Field(default=0.0, ge=0.0)
    total_prompt_tokens: int = Field(default=0, ge=0)
    total_completion_tokens: int = Field(default=0, ge=0)
    total_reasoning_tokens: int = Field(default=0, ge=0)
    total_cached_tokens: int = Field(default=0, ge=0)
    total_cache_write_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    agent_1_evidence_checkpoint: dict[str, JsonValue] | None = None
    agent_3_evidence_checkpoint: dict[str, JsonValue] | None = None
    evidence_resolution_report: dict[str, JsonValue] | None = None
    sql_preview_report: dict[str, JsonValue] | None = None
    schema_context: SchemaContext | None = None
    schema_evidence_catalog: SchemaEvidenceCatalog | None = None
    process_candidates: ProcessCandidateList | None = None
    candidate_coverage_report: ProcessCandidateCoverageReport | None = None
    process_selection: ProcessSelection | None = None
    original_selected_process_candidate: ProcessCandidate | None = None
    repaired_selected_process_candidate: ProcessCandidate | None = None
    final_selected_process_candidate: ProcessCandidate | None = None
    candidate_repair_history: RepairHistory = Field(default_factory=RepairHistory)
    blueprint_coverage_report: BlueprintCoverageReport | None = None
    original_extraction_blueprint: ExtractionBlueprint | None = None
    repaired_extraction_blueprint: ExtractionBlueprint | None = None
    extraction_blueprint: ExtractionBlueprint | None = None
    sql_generation_result: SQLGenerationResult | None = None
    sql_execution_results: list[SQLExecutionResult] = Field(default_factory=list)
    validation_report: ValidationReport | None = None
    ocel_quality_report: OCELQualityReport | None = None
    repair_history: RepairHistory = Field(default_factory=RepairHistory)
    agent_traces: list[AgentStepTrace] = Field(default_factory=list)
    output_paths: dict[str, str] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @model_validator(mode="before")
    @classmethod
    def migrate_legacy_agent_4_mode(cls, data: Any) -> Any:
        return _migrate_legacy_agent_4_run_field(data)

    @model_validator(mode="after")
    def validate_updated_after_created(self) -> Self:
        if self.updated_at < self.created_at:
            raise ValueError("updated_at must be greater than or equal to created_at")
        return self
