"""Canonical, reference-isolated scoring for the pilot Order-to-Cash benchmark."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterable

import yaml
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[3]
BACKEND_ROOT = REPO_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.domain.models import (  # noqa: E402
    ExtractionBlueprint,
    ProcessSelection,
    WorkflowRunState,
)

from .generator import BENCHMARK_ROOT  # noqa: E402
from .reference_builder import (  # noqa: E402
    import_facts_with_pm4py,
    load_facts,
    pm4py_conformance,
)

REFERENCE_ROOT = BENCHMARK_ROOT / "reference"
MANIFEST_PATH = BENCHMARK_ROOT / "manifest.json"
BLUEPRINT_COMPONENTS = (
    "object_mappings",
    "event_mappings",
    "event_to_object_mappings",
    "object_to_object_mappings",
    "event_attributes",
    "object_attributes",
    "join_paths",
    "filters",
    "assumptions",
    "uncertainties",
)
FACT_COMPONENTS = (
    "objects",
    "events",
    "e2o",
    "o2o",
    "event_attributes",
    "object_attributes",
)
REQUIRED_BLUEPRINT_COMPONENTS = BLUEPRINT_COMPONENTS[:7] + ("assumptions",)
FactKey = tuple[str, ...]


class ScoreModel(BaseModel):
    """Stable base for machine-readable evaluation artifacts."""

    model_config = {"extra": "forbid"}


class SetScore(ScoreModel):
    true_positives: int = Field(ge=0)
    false_positives: int = Field(ge=0)
    false_negatives: int = Field(ge=0)
    reference_count: int = Field(ge=0)
    prediction_count: int = Field(ge=0)
    precision: float | None
    recall: float | None
    f1: float | None
    exact_match: bool
    applicable_to_macro: bool
    duplicate_predictions: int = Field(default=0, ge=0)
    matched: list[list[str]] = Field(default_factory=list)
    unexpected: list[list[str]] = Field(default_factory=list)
    missing: list[list[str]] = Field(default_factory=list)


class AggregateScore(ScoreModel):
    micro: SetScore
    macro_precision: float | None
    macro_recall: float | None
    macro_f1: float | None
    applicable_components: list[str]
    exact_match: bool


class ProcessSelectionScore(ScoreModel):
    artifact_available: bool
    selected_process_correct: bool
    reciprocal_rank: float | None = None
    relevant_tables: SetScore
    event_types: SetScore
    exact_match: bool


class StructuralBlueprintScore(ScoreModel):
    artifact_available: bool
    typed_contract_valid: bool
    schema_consistency_checked: bool = False
    schema_consistency_valid: bool | None = None
    blocking_issue_codes: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class ExecutionScore(ScoreModel):
    available: bool
    success: bool
    failed_statement_count: int = Field(default=0, ge=0)
    details: list[str] = Field(default_factory=list)


class ConformanceScore(ScoreModel):
    available: bool
    checked: bool
    passed: bool
    importer: str | None = None
    importer_version: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class EvaluationMetadata(ScoreModel):
    evaluation_id: str
    run_id: str
    condition: str
    repetition: int = Field(ge=1)
    dataset_id: str
    dataset_version: str
    reference_version: str
    reference_review_state: str
    scorer_version: str
    prompt_version: str | None = None
    model_configuration: dict[str, Any] = Field(default_factory=dict)
    workflow_configuration: dict[str, Any] = Field(default_factory=dict)
    seed: int
    runtime_seconds: float | None = Field(default=None, ge=0.0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    reasoning_tokens: int = Field(default=0, ge=0)
    cached_tokens: int = Field(default=0, ge=0)
    cache_write_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    estimated_cost_usd: float | None = Field(default=None, ge=0.0)
    total_cost_usd: float | None = Field(default=None, ge=0.0)
    actual_cost_usd: float = Field(default=0.0, ge=0.0)
    provider_calls: list[dict[str, Any]] = Field(default_factory=list)
    repair_attempts: int = Field(default=0, ge=0)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class RunEvaluation(ScoreModel):
    metadata: EvaluationMetadata
    run_success: bool
    intended_llm_fallback_detected: bool = False
    failure_stage: str | None = None
    failure_reason: str | None = None
    artifact_availability: dict[str, bool]
    process_selection: ProcessSelectionScore
    blueprint_components: dict[str, SetScore]
    blueprint_aggregate: AggregateScore
    structural_blueprint_validity: StructuralBlueprintScore
    sql_execution: ExecutionScore
    ocel_2_conformance: ConformanceScore
    extracted_fact_components: dict[str, SetScore]
    extracted_fact_aggregate: AggregateScore
    stage_attribution: dict[str, str]
    warnings: list[str] = Field(default_factory=list)


class PopulationAggregate(ScoreModel):
    run_count: int = Field(ge=0)
    run_success_rate: float | None
    process_selection_accuracy: float | None
    structural_blueprint_validity_rate: float | None
    sql_execution_success_rate: float | None
    ocel_2_conformance_rate: float | None
    blueprint_macro_f1_mean: float | None
    blueprint_pooled_micro: SetScore
    fact_macro_f1_mean: float | None
    fact_pooled_micro: SetScore


class EvaluationAggregateSummary(ScoreModel):
    all_runs: PopulationAggregate
    successful_runs_supplementary: PopulationAggregate | None = None


class ReferenceBundle:
    """Load the immutable pilot references after verifying their checksums."""

    def __init__(
        self,
        *,
        manifest: dict[str, Any],
        process: ProcessSelection,
        blueprint: ExtractionBlueprint,
        facts: dict[str, list[dict[str, str]]],
        canonicalizer: Canonicalizer,
    ) -> None:
        self.manifest = manifest
        self.process = process
        self.blueprint = blueprint
        self.facts = facts
        self.canonicalizer = canonicalizer

    @classmethod
    def load(cls) -> ReferenceBundle:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        _verify_reference_checksums(manifest)
        alternatives = yaml.safe_load(
            (REFERENCE_ROOT / "accepted_alternatives.yaml").read_text(
                encoding="utf-8"
            )
        )
        version = alternatives.get("version")
        expected = manifest["specification_version"]
        if version != expected or expected != "1.0-rc1":
            raise ValueError(
                "Pilot reference versions must remain aligned at 1.0-rc1."
            )
        return cls(
            manifest=manifest,
            process=ProcessSelection.from_json(
                (REFERENCE_ROOT / "process.json").read_text(encoding="utf-8")
            ),
            blueprint=ExtractionBlueprint.from_json(
                (REFERENCE_ROOT / "blueprint.json").read_text(encoding="utf-8")
            ),
            facts=load_facts(REFERENCE_ROOT / "facts"),
            canonicalizer=Canonicalizer(alternatives),
        )


class Canonicalizer:
    """Applies only the aliases frozen in accepted_alternatives.yaml."""

    ALIAS_CATEGORIES = frozenset(
        {"processes", "object_types", "event_types", "qualifiers"}
    )

    def __init__(self, alternatives: dict[str, Any]) -> None:
        self._aliases: dict[str, dict[str, str]] = {}
        configured = alternatives.get("aliases", {})
        unknown_categories = set(configured) - self.ALIAS_CATEGORIES
        if unknown_categories:
            unknown = ", ".join(sorted(unknown_categories))
            raise ValueError(f"Unsupported alias categories: {unknown}")
        for category, mappings in configured.items():
            resolved: dict[str, str] = {}
            for canonical, aliases in mappings.items():
                canonical_name = self._basic_name(canonical)
                for candidate in (canonical, *aliases):
                    normalized = self._basic_name(candidate)
                    existing = resolved.get(normalized)
                    if existing is not None and existing != canonical_name:
                        raise ValueError(
                            "Alias collision in "
                            f"{category}: {candidate!r} maps to both "
                            f"{existing!r} and {canonical_name!r}."
                        )
                    resolved[normalized] = canonical_name
            self._aliases[category] = resolved

    @staticmethod
    def _basic_name(value: Any) -> str:
        text = str(value).strip().casefold()
        text = re.sub(r"[\s_-]+", " ", text)
        return " ".join(text.split())

    def name(self, value: Any, category: str) -> str:
        normalized = self._basic_name(value)
        return self._aliases.get(category, {}).get(normalized, normalized)

    @staticmethod
    def identifier(value: Any) -> str:
        return str(value).strip()

    @staticmethod
    def expression(value: Any) -> str:
        return " ".join(str(value).strip().casefold().split())

    @staticmethod
    def timestamp(value: Any) -> str:
        text = str(value).strip()
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return text
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed.astimezone(UTC).isoformat().replace("+00:00", "Z")

    @staticmethod
    def value(value: Any) -> str:
        text = str(value).strip()
        try:
            decimal = Decimal(text)
        except InvalidOperation:
            return " ".join(text.split())
        if not decimal.is_finite():
            return text
        normalized = format(decimal.normalize(), "f")
        return "0" if normalized in {"-0", ""} else normalized


def score_run_directory(
    run_dir: Path,
    *,
    metadata_overrides: dict[str, Any] | None = None,
    reference: ReferenceBundle | None = None,
) -> RunEvaluation:
    """Score persisted artifacts without exposing references to the workflow."""

    run_dir = run_dir.resolve()
    state = _load_workflow_state(run_dir)
    prediction = _prediction_paths(run_dir)
    bundle = reference or ReferenceBundle.load()
    metadata = _metadata_from_state(
        state,
        bundle,
        metadata_overrides or {},
        run_dir.name,
    )
    process_payload = _read_json_optional(prediction["process_selection"])
    candidates_payload = _read_json_optional(prediction["process_candidates"])
    blueprint_payload = _read_json_optional(prediction["blueprint"])
    validation_payload = _read_json_optional(prediction["validation_report"])
    facts, fact_error = _load_prediction_facts(prediction)
    conformance = _score_conformance(prediction["ocel_sqlite"])
    sql_execution = _score_sql_execution(state, prediction["sql_results"])
    return score_prediction(
        reference=bundle,
        metadata=metadata,
        process_payload=process_payload,
        candidates_payload=candidates_payload,
        blueprint_payload=blueprint_payload,
        facts=facts,
        workflow_state=state,
        sql_execution=sql_execution,
        conformance=conformance,
        fact_error=fact_error,
        validation_payload=validation_payload,
    )


def score_prediction(
    *,
    reference: ReferenceBundle,
    metadata: EvaluationMetadata,
    process_payload: dict[str, Any] | None,
    blueprint_payload: dict[str, Any] | None,
    facts: dict[str, list[dict[str, str]]] | None,
    candidates_payload: dict[str, Any] | None = None,
    workflow_state: WorkflowRunState | None = None,
    sql_execution: ExecutionScore | None = None,
    conformance: ConformanceScore | None = None,
    fact_error: str | None = None,
    validation_payload: dict[str, Any] | None = None,
) -> RunEvaluation:
    canonicalizer = reference.canonicalizer
    process_score = _score_process_selection(
        process_payload,
        reference.process,
        canonicalizer,
        candidates_payload,
    )
    structural, predicted_blueprint = _parse_blueprint(blueprint_payload)
    structural = _apply_validation_report(structural, validation_payload)
    reference_components = _blueprint_components(
        reference.blueprint,
        canonicalizer,
    )
    if predicted_blueprint is None:
        blueprint_scores = {
            name: _score_counter(
                Counter(),
                reference_components[name],
                force_zero=name in REQUIRED_BLUEPRINT_COMPONENTS,
                set_semantics=True,
            )
            for name in BLUEPRINT_COMPONENTS
        }
    else:
        predicted_components = _blueprint_components(
            predicted_blueprint,
            canonicalizer,
        )
        blueprint_scores = {
            name: _score_counter(
                predicted_components[name],
                reference_components[name],
                set_semantics=True,
            )
            for name in BLUEPRINT_COMPONENTS
        }
    blueprint_aggregate = _aggregate(blueprint_scores)

    reference_facts = _canonical_facts(reference.facts, canonicalizer)
    predicted_facts = (
        _canonical_facts(facts, canonicalizer)
        if facts is not None
        else {name: Counter() for name in FACT_COMPONENTS}
    )
    fact_scores = {
        name: _score_counter(predicted_facts[name], reference_facts[name])
        for name in FACT_COMPONENTS
    }
    fact_aggregate = _aggregate(fact_scores)

    state_success = workflow_state is None or workflow_state.status == "completed"
    fallback = _intended_llm_fallback(workflow_state)
    execution = sql_execution or ExecutionScore(
        available=False,
        success=False,
        details=["SQL execution result was not supplied."],
    )
    ocel_conformance = conformance or ConformanceScore(
        available=False,
        checked=False,
        passed=False,
        details={"reason": "OCEL 2.0 SQLite artifact was not supplied."},
    )
    run_success = bool(
        state_success
        and not fallback
        and structural.typed_contract_valid
        and structural.schema_consistency_valid is not False
        and execution.success
        and ocel_conformance.passed
        and facts is not None
    )
    failure_stage, failure_reason = _failure_details(
        workflow_state,
        structural,
        execution,
        ocel_conformance,
        facts,
        fallback,
        fact_error,
    )
    availability = {
        "process_selection": process_payload is not None,
        "extraction_blueprint": blueprint_payload is not None,
        "sql_execution_results": execution.available,
        "ocel2_sqlite": ocel_conformance.available,
        "extracted_facts": facts is not None,
    }
    warnings = []
    if reference.manifest["reference_review_state"] != "human_semantic_reviewed":
        warnings.append(
            "Reference remains 1.0-rc1 and pending manual semantic review."
        )
    if fact_error:
        warnings.append(fact_error)
    return RunEvaluation(
        metadata=metadata,
        run_success=run_success,
        intended_llm_fallback_detected=fallback,
        failure_stage=failure_stage,
        failure_reason=failure_reason,
        artifact_availability=availability,
        process_selection=process_score,
        blueprint_components=blueprint_scores,
        blueprint_aggregate=blueprint_aggregate,
        structural_blueprint_validity=structural,
        sql_execution=execution,
        ocel_2_conformance=ocel_conformance,
        extracted_fact_components=fact_scores,
        extracted_fact_aggregate=fact_aggregate,
        stage_attribution=_stage_attribution(
            availability,
            structural,
            execution,
            ocel_conformance,
            facts is not None,
        ),
        warnings=warnings,
    )


def write_evaluation_reports(
    evaluations: list[RunEvaluation],
    output_dir: Path,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    detail_path = output_dir / "evaluation_detail.json"
    summary_path = output_dir / "evaluation_summary.csv"
    payload = {
        "schema_version": "pilot-evaluation-report-v1",
        "generated_at": datetime.now(UTC).isoformat(),
        "aggregates": _evaluation_aggregates(evaluations).model_dump(mode="json"),
        "runs": [item.model_dump(mode="json") for item in evaluations],
    }
    detail_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    rows = [_summary_row(item) for item in evaluations]
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)
    return detail_path, summary_path


def _score_process_selection(
    payload: dict[str, Any] | None,
    reference: ProcessSelection,
    canonicalizer: Canonicalizer,
    candidates_payload: dict[str, Any] | None,
) -> ProcessSelectionScore:
    reference_candidate = reference.selected_candidate
    reference_tables = _set_counter(reference_candidate.relevant_tables)
    reference_events = _set_counter(
        canonicalizer.name(value, "event_types")
        for value in reference_candidate.possible_event_types
    )
    if payload is None:
        return ProcessSelectionScore(
            artifact_available=False,
            selected_process_correct=False,
            relevant_tables=_score_counter(Counter(), reference_tables),
            event_types=_score_counter(
                Counter(), reference_events, set_semantics=True
            ),
            exact_match=False,
        )
    try:
        prediction = ProcessSelection.model_validate(payload)
    except ValueError:
        return ProcessSelectionScore(
            artifact_available=True,
            selected_process_correct=False,
            relevant_tables=_score_counter(Counter(), reference_tables),
            event_types=_score_counter(
                Counter(), reference_events, set_semantics=True
            ),
            exact_match=False,
        )
    candidate = prediction.selected_candidate
    selected_correct = canonicalizer.name(
        prediction.selected_process_name,
        "processes",
    ) == canonicalizer.name(reference.selected_process_name, "processes")
    tables = _score_counter(
        _set_counter(candidate.relevant_tables),
        reference_tables,
        set_semantics=True,
    )
    events = _score_counter(
        _set_counter(
            canonicalizer.name(value, "event_types")
            for value in candidate.possible_event_types
        ),
        reference_events,
        set_semantics=True,
    )
    reciprocal_rank = _reciprocal_rank(
        candidates_payload,
        reference.selected_process_name,
        canonicalizer,
    )
    return ProcessSelectionScore(
        artifact_available=True,
        selected_process_correct=selected_correct,
        reciprocal_rank=(
            reciprocal_rank
            if reciprocal_rank is not None
            else (1.0 if selected_correct else 0.0)
        ),
        relevant_tables=tables,
        event_types=events,
        exact_match=selected_correct and tables.exact_match and events.exact_match,
    )


def _parse_blueprint(
    payload: dict[str, Any] | None,
) -> tuple[StructuralBlueprintScore, ExtractionBlueprint | None]:
    if payload is None:
        return (
            StructuralBlueprintScore(
                artifact_available=False,
                typed_contract_valid=False,
                errors=["Extraction Blueprint artifact is missing."],
            ),
            None,
        )
    try:
        blueprint = ExtractionBlueprint.model_validate(payload)
    except ValueError as exc:
        return (
            StructuralBlueprintScore(
                artifact_available=True,
                typed_contract_valid=False,
                errors=[str(exc)],
            ),
            None,
        )
    return (
        StructuralBlueprintScore(
            artifact_available=True,
            typed_contract_valid=True,
        ),
        blueprint,
    )


def _apply_validation_report(
    structural: StructuralBlueprintScore,
    payload: dict[str, Any] | None,
) -> StructuralBlueprintScore:
    if payload is None:
        return structural
    raw_issues = payload.get("blueprint_consistency_validation", [])
    issues = [item for item in raw_issues if isinstance(item, dict)]
    blocking = [
        item
        for item in issues
        if item.get("blocking") is True
        or item.get("severity") in {"error", "blocking"}
    ]
    codes = sorted(
        {
            str(item.get("code") or item.get("issue_id") or "unknown")
            for item in blocking
        }
    )
    return structural.model_copy(
        update={
            "schema_consistency_checked": True,
            "schema_consistency_valid": not blocking,
            "blocking_issue_codes": codes,
        }
    )


def _reciprocal_rank(
    payload: dict[str, Any] | None,
    reference_name: str,
    canonicalizer: Canonicalizer,
) -> float | None:
    if payload is None or not isinstance(payload.get("candidates"), list):
        return None
    expected = canonicalizer.name(reference_name, "processes")
    for index, item in enumerate(payload["candidates"], start=1):
        if not isinstance(item, dict):
            continue
        if canonicalizer.name(item.get("name", ""), "processes") == expected:
            return 1.0 / index
    return 0.0


def _blueprint_components(
    blueprint: ExtractionBlueprint,
    canonicalizer: Canonicalizer,
) -> dict[str, Counter[FactKey]]:
    path_signatures = {
        path.name: _join_path_key(path, canonicalizer)
        for path in blueprint.join_paths
    }
    object_mappings = Counter(
        (
            canonicalizer.name(item.object_type, "object_types"),
            canonicalizer.name(item.source_table, "tables"),
            canonicalizer.expression(item.object_id_expression),
            canonicalizer.name(item.object_role, "object_roles"),
            *sorted(
                canonicalizer.name(event, "event_types")
                for event in item.expected_lifecycle_coverage
            ),
        )
        for item in blueprint.object_mappings
    )
    event_mappings = Counter(
        (
            canonicalizer.name(item.event_type, "event_types"),
            canonicalizer.name(item.activity_label, "event_types"),
            canonicalizer.name(item.source_table, "tables"),
            canonicalizer.expression(item.event_id_expression),
            canonicalizer.expression(item.timestamp_expression),
            canonicalizer.expression(item.where_condition or ""),
        )
        for item in blueprint.event_mappings
    )
    e2o = Counter(
        (
            canonicalizer.name(item.event_type, "event_types"),
            canonicalizer.name(item.object_type, "object_types"),
            canonicalizer.expression(item.object_id_expression),
            canonicalizer.name(item.qualifier, "qualifiers"),
            _mapping_path_key(item.join_path, path_signatures),
        )
        for item in blueprint.event_to_object_mappings
    )
    o2o = Counter(
        (
            canonicalizer.name(item.source_object_type, "object_types"),
            canonicalizer.name(item.target_object_type, "object_types"),
            canonicalizer.expression(item.source_object_id_expression),
            canonicalizer.expression(item.target_object_id_expression),
            canonicalizer.name(item.qualifier, "qualifiers"),
            _mapping_path_key(item.join_path, path_signatures),
        )
        for item in blueprint.object_to_object_mappings
    )
    event_attributes = Counter(
        (
            canonicalizer.name(item.target_type, "event_types"),
            canonicalizer.name(item.attribute_name, "attributes"),
            canonicalizer.expression(item.source_expression),
        )
        for item in blueprint.attribute_mappings
        if item.target_scope == "event"
    )
    object_attributes = Counter(
        (
            canonicalizer.name(item.target_type, "object_types"),
            canonicalizer.name(item.attribute_name, "attributes"),
            canonicalizer.expression(item.source_expression),
        )
        for item in blueprint.attribute_mappings
        if item.target_scope == "object"
    )
    return {
        "object_mappings": object_mappings,
        "event_mappings": event_mappings,
        "event_to_object_mappings": e2o,
        "object_to_object_mappings": o2o,
        "event_attributes": event_attributes,
        "object_attributes": object_attributes,
        "join_paths": Counter(path_signatures.values()),
        "filters": _set_counter(
            canonicalizer.expression(value) for value in blueprint.filters
        ),
        "assumptions": _set_counter(
            canonicalizer.expression(value) for value in blueprint.assumptions
        ),
        "uncertainties": _set_counter(
            canonicalizer.expression(value) for value in blueprint.uncertainties
        ),
    }


def _join_path_key(path: Any, canonicalizer: Canonicalizer) -> str:
    parts = [canonicalizer.name(path.base_table, "tables")]
    for join in path.joins:
        parts.extend(
            (
                canonicalizer.name(join.table, "tables"),
                canonicalizer.expression(join.condition),
                canonicalizer.name(join.join_type or "inner", "join_types"),
            )
        )
    return " -> ".join(parts)


def _mapping_path_key(
    name: str | None,
    signatures: dict[str, str],
) -> str:
    if name is None:
        return ""
    return signatures.get(name, f"unknown:{name}")


def _canonical_facts(
    facts: dict[str, list[dict[str, str]]],
    canonicalizer: Canonicalizer,
) -> dict[str, Counter[FactKey]]:
    return {
        "objects": Counter(
            (
                canonicalizer.identifier(row["object_id"]),
                canonicalizer.name(row["object_type"], "object_types"),
            )
            for row in facts.get("objects", [])
        ),
        "events": Counter(
            (
                canonicalizer.identifier(row["event_id"]),
                canonicalizer.name(row["event_type"], "event_types"),
                canonicalizer.timestamp(row["timestamp"]),
            )
            for row in facts.get("events", [])
        ),
        "e2o": Counter(
            (
                canonicalizer.identifier(row["event_id"]),
                canonicalizer.identifier(row["object_id"]),
                canonicalizer.name(row["qualifier"], "qualifiers"),
            )
            for row in facts.get("e2o", [])
        ),
        "o2o": Counter(
            (
                canonicalizer.identifier(row["source_object_id"]),
                canonicalizer.identifier(row["target_object_id"]),
                canonicalizer.name(row["qualifier"], "qualifiers"),
            )
            for row in facts.get("o2o", [])
        ),
        "event_attributes": Counter(
            (
                canonicalizer.identifier(row["event_id"]),
                canonicalizer.name(row["event_type"], "event_types"),
                canonicalizer.name(row["attribute_name"], "attributes"),
                canonicalizer.value(row["attribute_value"]),
            )
            for row in facts.get("event_attributes", [])
        ),
        "object_attributes": Counter(
            (
                canonicalizer.identifier(row["object_id"]),
                canonicalizer.name(row["object_type"], "object_types"),
                canonicalizer.name(row["attribute_name"], "attributes"),
                canonicalizer.value(row["attribute_value"]),
            )
            for row in facts.get("object_attributes", [])
        ),
    }


def _score_counter(
    prediction: Counter[FactKey],
    reference: Counter[FactKey],
    *,
    force_zero: bool = False,
    set_semantics: bool = False,
) -> SetScore:
    duplicate_predictions = sum(max(count - 1, 0) for count in prediction.values())
    if set_semantics:
        prediction = Counter({key: 1 for key in prediction})
        reference = Counter({key: 1 for key in reference})
    matched = prediction & reference
    unexpected = prediction - reference
    missing = reference - prediction
    tp = matched.total()
    fp = unexpected.total()
    fn = missing.total()
    predicted_count = prediction.total()
    reference_count = reference.total()
    if reference_count == 0 and predicted_count == 0:
        precision = recall = f1 = None
    elif reference_count == 0:
        precision, recall, f1 = 0.0, None, 0.0
    else:
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn)
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
    if force_zero:
        precision = 0.0
        recall = 0.0
        f1 = 0.0
    return SetScore(
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        reference_count=reference_count,
        prediction_count=predicted_count,
        precision=precision,
        recall=recall,
        f1=f1,
        exact_match=prediction == reference and not force_zero,
        applicable_to_macro=reference_count > 0 or predicted_count > 0,
        duplicate_predictions=duplicate_predictions,
        matched=_expanded_keys(matched),
        unexpected=_expanded_keys(unexpected),
        missing=_expanded_keys(missing),
    )


def _aggregate(scores: dict[str, SetScore]) -> AggregateScore:
    applicable = [name for name, score in scores.items() if score.applicable_to_macro]
    tp = sum(score.true_positives for score in scores.values())
    fp = sum(score.false_positives for score in scores.values())
    fn = sum(score.false_negatives for score in scores.values())
    micro = _score_counts(tp, fp, fn)
    return AggregateScore(
        micro=micro,
        macro_precision=_mean(scores[name].precision for name in applicable),
        macro_recall=_mean(scores[name].recall for name in applicable),
        macro_f1=_mean(scores[name].f1 for name in applicable),
        applicable_components=applicable,
        exact_match=all(score.exact_match for score in scores.values()),
    )


def _score_counts(tp: int, fp: int, fn: int) -> SetScore:
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall
        else (0.0 if tp + fp + fn else None)
    )
    return SetScore(
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        reference_count=tp + fn,
        prediction_count=tp + fp,
        precision=precision,
        recall=recall,
        f1=f1,
        exact_match=fp == 0 and fn == 0,
        applicable_to_macro=tp + fn > 0,
    )


def _mean(values: Iterable[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    return sum(present) / len(present) if present else None


def _expanded_keys(counter: Counter[FactKey]) -> list[list[str]]:
    return [list(key) for key, count in sorted(counter.items()) for _ in range(count)]


def _set_counter(values: Iterable[Any]) -> Counter[FactKey]:
    return Counter(_tuple_key(value) for value in values)


def _tuple_key(value: Any) -> FactKey:
    return value if isinstance(value, tuple) else (str(value),)


def _prediction_paths(run_dir: Path) -> dict[str, Path]:
    return {
        "process_selection": run_dir / "process_selection.json",
        "process_candidates": run_dir / "process_candidates.json",
        "blueprint": run_dir / "extraction_blueprint.json",
        "validation_report": run_dir / "validation_report.json",
        "sql_results": run_dir / "sql_execution_results.json",
        "ocel_sqlite": run_dir / "ocel" / "ocel2.sqlite",
        "facts": run_dir / "facts",
    }


def _load_workflow_state(run_dir: Path) -> WorkflowRunState | None:
    path = run_dir / "workflow_state.json"
    if not path.is_file():
        return None
    try:
        return WorkflowRunState.from_json(path.read_text(encoding="utf-8"))
    except ValueError:
        return None


def _read_json_optional(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else None


def _load_prediction_facts(
    paths: dict[str, Path],
) -> tuple[dict[str, list[dict[str, str]]] | None, str | None]:
    if paths["facts"].is_dir():
        try:
            return load_facts(paths["facts"]), None
        except (OSError, ValueError, KeyError) as exc:
            return None, f"Prediction fact CSVs could not be read: {exc}"
    if paths["ocel_sqlite"].is_file():
        try:
            return import_facts_with_pm4py(paths["ocel_sqlite"]), None
        except Exception as exc:  # noqa: BLE001 - third-party importer boundary
            return None, f"Prediction OCEL could not be imported: {exc}"
    return None, "No prediction facts or OCEL 2.0 SQLite artifact found."


def _score_conformance(path: Path) -> ConformanceScore:
    if not path.is_file():
        return ConformanceScore(
            available=False,
            checked=False,
            passed=False,
            details={"reason": "OCEL 2.0 SQLite artifact is missing."},
        )
    try:
        result = pm4py_conformance(path)
    except Exception as exc:  # noqa: BLE001 - third-party importer boundary
        return ConformanceScore(
            available=True,
            checked=True,
            passed=False,
            importer="pm4py.read_ocel2_sqlite",
            details={"error": str(exc)},
        )
    return ConformanceScore(
        available=True,
        checked=True,
        passed=bool(result["passed"]),
        importer=result["function"],
        importer_version=result["version"],
        details=result,
    )


def _score_sql_execution(
    state: WorkflowRunState | None,
    path: Path,
) -> ExecutionScore:
    results: list[dict[str, Any]] = []
    if state is not None:
        results = [item.model_dump(mode="json") for item in state.sql_execution_results]
    elif path.is_file():
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            results = [item for item in payload if isinstance(item, dict)]
    if not results:
        return ExecutionScore(
            available=False,
            success=False,
            details=["SQL execution results are missing."],
        )
    failures = [item for item in results if not item.get("success", False)]
    return ExecutionScore(
        available=True,
        success=not failures,
        failed_statement_count=len(failures),
        details=[
            str(item.get("error_message") or "SQL statement failed.")
            for item in failures
        ],
    )


def _metadata_from_state(
    state: WorkflowRunState | None,
    reference: ReferenceBundle,
    overrides: dict[str, Any],
    fallback_run_id: str,
) -> EvaluationMetadata:
    manifest = reference.manifest
    config = state.config if state is not None else {}
    defaults = {
        "evaluation_id": overrides.get("evaluation_id", "offline-score"),
        "run_id": state.run_id if state is not None else fallback_run_id,
        "condition": overrides.get("condition", "offline"),
        "repetition": overrides.get("repetition", 1),
        "dataset_id": (
            state.dataset_id if state is not None else "pilot_order_to_cash"
        ),
        "dataset_version": manifest["scenario_version"],
        "reference_version": manifest["specification_version"],
        "reference_review_state": manifest["reference_review_state"],
        "scorer_version": "1.0.0-rc1",
        "prompt_version": overrides.get("prompt_version"),
        "model_configuration": overrides.get(
            "model_configuration",
            {key: config.get(key) for key in ("agent_1", "agent_3")},
        ),
        "workflow_configuration": overrides.get("workflow_configuration", config),
        "seed": overrides.get("seed", manifest["seed"]),
        "runtime_seconds": overrides.get("runtime_seconds"),
        "prompt_tokens": state.total_prompt_tokens if state is not None else 0,
        "completion_tokens": (
            state.total_completion_tokens if state is not None else 0
        ),
        "reasoning_tokens": state.total_reasoning_tokens if state is not None else 0,
        "cached_tokens": state.total_cached_tokens if state is not None else 0,
        "cache_write_tokens": (
            state.total_cache_write_tokens if state is not None else 0
        ),
        "total_tokens": state.total_tokens if state is not None else 0,
        "estimated_cost_usd": (
            state.total_estimated_cost_usd if state is not None else None
        ),
        "total_cost_usd": state.total_cost_usd if state is not None else None,
        "actual_cost_usd": state.total_actual_cost_usd if state is not None else 0,
        "provider_calls": (
            [
                {
                    "stage": trace.step_name,
                    "provider": trace.provider,
                    "requested_model": trace.requested_model or trace.model,
                    "actual_model": trace.actual_model,
                    "model_provider": trace.model_provider,
                    "upstream_provider": trace.upstream_provider,
                    "cost_usd": trace.cost_usd,
                    "cost_source": trace.cost_source,
                    "token_usage": trace.token_usage,
                    "response_id": trace.provider_response_id,
                }
                for trace in state.agent_traces
                if trace.llm_call_attempted
            ]
            if state is not None
            else []
        ),
        "repair_attempts": (
            len(state.repair_history.attempts)
            + len(state.candidate_repair_history.attempts)
            if state is not None
            else 0
        ),
    }
    return EvaluationMetadata.model_validate(defaults | overrides)


def _intended_llm_fallback(state: WorkflowRunState | None) -> bool:
    if state is None:
        return False
    intended = {
        name
        for name, key in (
            ("agent_1_candidate_processes", "agent_1"),
            ("agent_3_blueprint", "agent_3"),
        )
        if isinstance(state.config.get(key), dict)
        and state.config[key].get("mode") == "llm"
    }
    return any(
        trace.agent_name in intended and trace.fallback_used
        for trace in state.agent_traces
    )


def _failure_details(
    state: WorkflowRunState | None,
    structural: StructuralBlueprintScore,
    execution: ExecutionScore,
    conformance: ConformanceScore,
    facts: dict[str, list[dict[str, str]]] | None,
    fallback: bool,
    fact_error: str | None,
) -> tuple[str | None, str | None]:
    if fallback:
        return "llm_execution", "Intended LLM condition used a deterministic fallback."
    if state is not None and state.status != "completed":
        return state.current_step, state.failure_reason or "Workflow did not complete."
    if not structural.typed_contract_valid:
        return "agent_3_blueprint", "; ".join(structural.errors)
    if structural.schema_consistency_valid is False:
        return (
            "agent_3_blueprint",
            "Blocking Blueprint validation issues: "
            + ", ".join(structural.blocking_issue_codes),
        )
    if not execution.success:
        return "sql_execution", "; ".join(execution.details)
    if not conformance.passed:
        return "ocel_conformance", json.dumps(conformance.details, sort_keys=True)
    if facts is None:
        return "fact_extraction", fact_error or "Extracted facts are missing."
    return None, None


def _stage_attribution(
    availability: dict[str, bool],
    structural: StructuralBlueprintScore,
    execution: ExecutionScore,
    conformance: ConformanceScore,
    facts_available: bool,
) -> dict[str, str]:
    return {
        "process_selection": (
            "available" if availability["process_selection"] else "missing"
        ),
        "agent_3_blueprint": (
            "valid"
            if structural.typed_contract_valid
            and structural.schema_consistency_valid is not False
            else ("invalid" if structural.artifact_available else "missing")
        ),
        "agent_4_sql_generation": (
            "executed" if execution.available else "not_executed"
        ),
        "sql_execution": (
            "success"
            if execution.success
            else ("failed" if execution.available else "missing")
        ),
        "ocel_export": (
            "conformant"
            if conformance.passed
            else ("nonconformant" if conformance.available else "missing")
        ),
        "fact_comparison": "available" if facts_available else "missing",
    }


def _summary_row(evaluation: RunEvaluation) -> dict[str, Any]:
    blueprint = evaluation.blueprint_aggregate
    facts = evaluation.extracted_fact_aggregate
    return {
        "evaluation_id": evaluation.metadata.evaluation_id,
        "run_id": evaluation.metadata.run_id,
        "condition": evaluation.metadata.condition,
        "repetition": evaluation.metadata.repetition,
        "run_success": evaluation.run_success,
        "failure_stage": evaluation.failure_stage or "",
        "process_selection_correct": (
            evaluation.process_selection.selected_process_correct
        ),
        "blueprint_macro_f1": blueprint.macro_f1,
        "blueprint_micro_precision": blueprint.micro.precision,
        "blueprint_micro_recall": blueprint.micro.recall,
        "blueprint_micro_f1": blueprint.micro.f1,
        "blueprint_exact_match": blueprint.exact_match,
        "structural_blueprint_valid": (
            evaluation.structural_blueprint_validity.typed_contract_valid
        ),
        "sql_execution_success": evaluation.sql_execution.success,
        "ocel_2_conformance": evaluation.ocel_2_conformance.passed,
        "fact_macro_f1": facts.macro_f1,
        "fact_micro_precision": facts.micro.precision,
        "fact_micro_recall": facts.micro.recall,
        "fact_micro_f1": facts.micro.f1,
        "fact_exact_match": facts.exact_match,
        "runtime_seconds": evaluation.metadata.runtime_seconds,
        "total_tokens": evaluation.metadata.total_tokens,
        "estimated_cost_usd": evaluation.metadata.estimated_cost_usd,
        "total_cost_usd": evaluation.metadata.total_cost_usd,
        "actual_cost_usd": evaluation.metadata.actual_cost_usd,
        "cached_tokens": evaluation.metadata.cached_tokens,
        "cache_write_tokens": evaluation.metadata.cache_write_tokens,
        "repair_attempts": evaluation.metadata.repair_attempts,
    }


def _evaluation_aggregates(
    evaluations: list[RunEvaluation],
) -> EvaluationAggregateSummary:
    successful = [item for item in evaluations if item.run_success]
    return EvaluationAggregateSummary(
        all_runs=_population_aggregate(evaluations),
        successful_runs_supplementary=(
            _population_aggregate(successful) if successful else None
        ),
    )


def _population_aggregate(
    evaluations: list[RunEvaluation],
) -> PopulationAggregate:
    count = len(evaluations)
    blueprint_micro = _pooled_micro(
        item.blueprint_aggregate.micro for item in evaluations
    )
    fact_micro = _pooled_micro(
        item.extracted_fact_aggregate.micro for item in evaluations
    )
    return PopulationAggregate(
        run_count=count,
        run_success_rate=_rate(item.run_success for item in evaluations),
        process_selection_accuracy=_rate(
            item.process_selection.selected_process_correct for item in evaluations
        ),
        structural_blueprint_validity_rate=_rate(
            item.structural_blueprint_validity.typed_contract_valid
            and item.structural_blueprint_validity.schema_consistency_valid is not False
            for item in evaluations
        ),
        sql_execution_success_rate=_rate(
            item.sql_execution.success for item in evaluations
        ),
        ocel_2_conformance_rate=_rate(
            item.ocel_2_conformance.passed for item in evaluations
        ),
        blueprint_macro_f1_mean=_mean(
            item.blueprint_aggregate.macro_f1 for item in evaluations
        ),
        blueprint_pooled_micro=blueprint_micro,
        fact_macro_f1_mean=_mean(
            item.extracted_fact_aggregate.macro_f1 for item in evaluations
        ),
        fact_pooled_micro=fact_micro,
    )


def _pooled_micro(scores: Iterable[SetScore]) -> SetScore:
    values = list(scores)
    return _score_counts(
        sum(item.true_positives for item in values),
        sum(item.false_positives for item in values),
        sum(item.false_negatives for item in values),
    )


def _rate(values: Iterable[bool]) -> float | None:
    items = list(values)
    return sum(items) / len(items) if items else None


def _verify_reference_checksums(manifest: dict[str, Any]) -> None:
    for relative, expected in manifest["artifact_checksums"].items():
        if not relative.startswith("reference/"):
            continue
        path = BENCHMARK_ROOT / relative
        actual = f"sha256:{hashlib.sha256(path.read_bytes()).hexdigest()}"
        if actual != expected:
            raise ValueError(f"Reference checksum mismatch: {relative}")
