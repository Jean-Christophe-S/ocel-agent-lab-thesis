"""Evidence-grounded semantic scorer protocol 3.0-rc1.

Protocol v3 is additive.  It delegates the frozen v2 diagnostics to
``scoring_v2`` and adds deterministic provenance alignment, a reviewed semantic
registry, component-specific semantic/canonical/exact scores, and disaggregated
repair outcomes.  It never calls an LLM or mutates workflow artifacts.
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import Field

from experiments.evaluation.semantic_alignment import (
    AlignmentAuditReport,
    AttributeAlignmentResult,
    AttributeEvidence,
    ConceptCategory,
    InstanceAlignmentResult,
    InstanceEvidence,
    SemanticEquivalenceRegistry,
    TypeAlignmentResult,
    align_instances,
    align_attributes,
    align_types,
    canonical_relation_key,
    normalize_identifier,
    normalize_label,
    normalize_timestamp,
)

from app.domain.models import ExtractionBlueprint, ProcessSelection

from .scoring import (
    REFERENCE_ROOT,
    AggregateScore,
    Canonicalizer,
    ConformanceScore,
    EvaluationMetadata,
    ExecutionScore,
    FactKey,
    ReferenceBundle,
    ScoreModel,
    SetScore,
    _aggregate,
    _load_prediction_facts,
    _load_workflow_state,
    _metadata_from_state,
    _parse_blueprint,
    _prediction_paths,
    _read_json_optional,
    _score_conformance,
    _score_counter,
    _score_sql_execution,
    _set_counter,
)
from .scoring_v2 import (
    EvaluationMetadataV2,
    RunEvaluationV2,
    _prediction_event_identity_rows,
    _execution_result_rows,
    _normalized_execution_result,
    score_prediction_v2,
)

SCORER_PROTOCOL_VERSION = "3.0-rc1"
SCORER_IMPLEMENTATION_VERSION = "3.0.1-rc1"
REPORT_SCHEMA_VERSION = "pilot-evaluation-report-v3.0-rc1"
ALIGNMENT_CONFIG_VERSION = "evidence-bijection-v2"
REGISTRY_PATH = REFERENCE_ROOT / "semantic_equivalence_registry.yaml"
BENCHMARK_SCOPE = "pilot_order_to_cash"


class EvaluationMetadataV3(EvaluationMetadataV2):
    semantic_registry_id: str
    semantic_registry_version: str
    semantic_registry_digest: str
    alignment_config_version: str = ALIGNMENT_CONFIG_VERSION


class ComponentScoreV3(ScoreModel):
    semantic: SetScore | None
    canonical: SetScore | None
    exact: SetScore | None
    included_in_primary_semantic: bool
    semantic_basis: str
    exclusion_reason: str | None = None


class PrimarySemanticScores(ScoreModel):
    process_selection: SetScore
    blueprint: AggregateScore
    extracted_facts: AggregateScore
    rule: str = (
        "Only evidence-grounded semantic components are aggregated. Process, "
        "Blueprint, and extracted facts remain separate; no overall score exists."
    )


class RepairOutcomeMetricsV3(ScoreModel):
    attempt_count: int = Field(ge=0)
    patch_applied_count: int = Field(ge=0)
    trigger_issue_resolved_count: int = Field(ge=0)
    quality_gate_passed_count: int = Field(ge=0)
    stage_completed_count: int = Field(ge=0)
    human_review_required_count: int = Field(ge=0)
    technical_failure_count: int = Field(ge=0)
    patch_application_rate: float | None
    trigger_resolution_rate: float | None
    quality_gate_pass_rate: float | None
    stage_completion_rate: float | None
    human_review_rate: float | None
    legacy_success_count: int = Field(ge=0)
    attempts: list[dict[str, Any]] = Field(default_factory=list)


class RunEvaluationV3(ScoreModel):
    metadata: EvaluationMetadataV3
    run_success: bool
    failure_stage: str | None = None
    failure_reason: str | None = None
    component_scores: dict[str, ComponentScoreV3]
    primary_semantic: PrimarySemanticScores
    canonical_blueprint_diagnostics: AggregateScore
    canonical_fact_diagnostics: AggregateScore
    exact_blueprint_diagnostics: AggregateScore
    exact_fact_diagnostics: AggregateScore
    alignment_audit: AlignmentAuditReport
    repair_outcomes: RepairOutcomeMetricsV3
    legacy_v2_diagnostics: RunEvaluationV2
    warnings: list[str] = Field(default_factory=list)


class PopulationAggregateV3(ScoreModel):
    run_count: int = Field(ge=0)
    run_success_rate: float | None
    semantic_blueprint_macro_f1_mean: float | None
    semantic_fact_macro_f1_mean: float | None
    canonical_blueprint_macro_f1_mean: float | None
    canonical_fact_macro_f1_mean: float | None
    exact_blueprint_macro_f1_mean: float | None
    exact_fact_macro_f1_mean: float | None
    event_instance_alignment_rate_mean: float | None
    object_instance_alignment_rate_mean: float | None
    patch_application_rate: float | None
    trigger_resolution_rate: float | None
    quality_gate_pass_rate: float | None
    stage_completion_rate: float | None
    human_review_rate: float | None


class EvaluationAggregateSummaryV3(ScoreModel):
    all_runs: PopulationAggregateV3
    successful_runs_supplementary: PopulationAggregateV3 | None = None


def load_semantic_registry(
    path: Path = REGISTRY_PATH,
) -> SemanticEquivalenceRegistry:
    return SemanticEquivalenceRegistry.load(path)


def score_run_directory_v3(
    run_dir: Path,
    *,
    metadata_overrides: dict[str, Any] | None = None,
    reference: ReferenceBundle | None = None,
    registry: SemanticEquivalenceRegistry | None = None,
) -> RunEvaluationV3:
    """Score preserved run artifacts offline; no provider can be invoked."""

    run_dir = run_dir.resolve()
    state = _load_workflow_state(run_dir)
    prediction = _prediction_paths(run_dir)
    bundle = reference or ReferenceBundle.load()
    semantic_registry = registry or load_semantic_registry()
    metadata = _metadata_v3(
        _metadata_from_state(
            state,
            bundle,
            metadata_overrides or {},
            run_dir.name,
        ),
        bundle,
        semantic_registry,
    )
    process_payload = _read_json_optional(prediction["process_selection"])
    candidates_payload = _read_json_optional(prediction["process_candidates"])
    blueprint_payload = _read_json_optional(prediction["blueprint"])
    validation_payload = _read_json_optional(prediction["validation_report"])
    facts, fact_error = _load_prediction_facts(prediction)
    event_rows = _prediction_event_identity_rows(state, prediction["sql_results"])
    object_rows = _prediction_object_identity_rows(state, prediction["sql_results"])
    repair_history = _combined_repair_history(
        state,
        _read_json_optional(run_dir / "repair_history.json"),
        _read_json_optional(run_dir / "candidate_repair_history.json"),
    )
    return score_prediction_v3(
        reference=bundle,
        registry=semantic_registry,
        metadata=metadata,
        process_payload=process_payload,
        candidates_payload=candidates_payload,
        blueprint_payload=blueprint_payload,
        facts=facts,
        event_identity_rows=event_rows,
        object_identity_rows=object_rows,
        workflow_state=state,
        sql_execution=_score_sql_execution(state, prediction["sql_results"]),
        conformance=_score_conformance(prediction["ocel_sqlite"]),
        fact_error=fact_error,
        validation_payload=validation_payload,
        repair_history_payload={"attempts": repair_history},
        quality_report_payload=_read_json_optional(
            run_dir / "ocel_quality_report.json"
        ),
    )


def score_prediction_v3(
    *,
    reference: ReferenceBundle,
    registry: SemanticEquivalenceRegistry,
    metadata: EvaluationMetadataV3,
    process_payload: dict[str, Any] | None,
    blueprint_payload: dict[str, Any] | None,
    facts: dict[str, list[dict[str, str]]] | None,
    event_identity_rows: list[dict[str, Any]] | None,
    object_identity_rows: list[dict[str, Any]] | None,
    candidates_payload: dict[str, Any] | None = None,
    workflow_state: Any = None,
    sql_execution: ExecutionScore | None = None,
    conformance: ConformanceScore | None = None,
    fact_error: str | None = None,
    validation_payload: dict[str, Any] | None = None,
    repair_history_payload: dict[str, Any] | None = None,
    quality_report_payload: dict[str, Any] | None = None,
) -> RunEvaluationV3:
    """Apply protocol v3 while retaining the complete v2 diagnostic report."""

    metadata_v2 = EvaluationMetadataV2.model_validate(
        metadata.model_dump(
            exclude={
                "semantic_registry_id",
                "semantic_registry_version",
                "semantic_registry_digest",
                "alignment_config_version",
            }
        )
        | {
            "scorer_version": "2.0.0-rc1",
            "scorer_protocol_version": "2.0-rc1",
        }
    )
    legacy = score_prediction_v2(
        reference=reference,
        metadata=metadata_v2,
        process_payload=process_payload,
        candidates_payload=candidates_payload,
        blueprint_payload=blueprint_payload,
        facts=facts,
        event_identity_rows=event_identity_rows,
        workflow_state=workflow_state,
        sql_execution=sql_execution,
        conformance=conformance,
        fact_error=fact_error,
        validation_payload=validation_payload,
        repair_history_payload=repair_history_payload,
        quality_report_payload=quality_report_payload,
    )
    predicted_facts = facts or {
        name: []
        for name in (
            "objects",
            "events",
            "e2o",
            "o2o",
            "event_attributes",
            "object_attributes",
        )
    }
    reference_object_records = _reference_instance_records(reference, "objects")
    prediction_object_records = _prediction_instance_records(
        predicted_facts,
        object_identity_rows or [],
        "objects",
    )
    object_instances = align_instances(
        prediction_object_records, reference_object_records
    )
    reference_event_records = _reference_instance_records(reference, "events")
    prediction_event_records = _prediction_instance_records(
        predicted_facts,
        event_identity_rows or [],
        "events",
        object_instance_mapping=object_instances.mapping,
    )
    event_instances = align_instances(prediction_event_records, reference_event_records)
    event_types = align_types(
        prediction_event_records,
        reference_event_records,
        event_instances.mapping,
        registry,
        "event_types",
        scope=BENCHMARK_SCOPE,
        instance_evidence_levels=_instance_evidence_levels(event_instances),
    )
    object_types = align_types(
        prediction_object_records,
        reference_object_records,
        object_instances.mapping,
        registry,
        "object_types",
        scope=BENCHMARK_SCOPE,
        instance_evidence_levels=_instance_evidence_levels(object_instances),
    )
    _, predicted_blueprint = _parse_blueprint(blueprint_payload)
    event_attributes = align_attributes(
        _attribute_evidence(predicted_blueprint, predicted_facts, "event"),
        _attribute_evidence(reference.blueprint, reference.facts, "event"),
        event_types.mapping,
        registry,
        scope=BENCHMARK_SCOPE,
    )
    object_attributes = align_attributes(
        _attribute_evidence(predicted_blueprint, predicted_facts, "object"),
        _attribute_evidence(reference.blueprint, reference.facts, "object"),
        object_types.mapping,
        registry,
        scope=BENCHMARK_SCOPE,
    )
    audit = AlignmentAuditReport(
        scorer_protocol_version=SCORER_PROTOCOL_VERSION,
        registry_id=registry.registry_id,
        registry_version=registry.registry_version,
        registry_digest=registry.digest(),
        event_instances=event_instances,
        object_instances=object_instances,
        event_types=event_types,
        object_types=object_types,
        event_attributes=event_attributes,
        object_attributes=object_attributes,
    )
    components, semantic_blueprint, semantic_facts, exact_facts = _component_scores(
        reference,
        registry,
        process_payload,
        predicted_blueprint,
        predicted_facts,
        audit,
    )
    process_semantic = components["process_selection"].semantic
    assert process_semantic is not None
    repair_outcomes = repair_outcome_metrics(
        (repair_history_payload or {}).get("attempts", [])
    )
    return RunEvaluationV3(
        metadata=metadata,
        run_success=legacy.run_success,
        failure_stage=legacy.failure_stage,
        failure_reason=legacy.failure_reason,
        component_scores=components,
        primary_semantic=PrimarySemanticScores(
            process_selection=process_semantic,
            blueprint=_aggregate(semantic_blueprint),
            extracted_facts=_aggregate(semantic_facts),
        ),
        canonical_blueprint_diagnostics=_component_level_aggregate(
            components, "blueprint.", "canonical"
        ),
        canonical_fact_diagnostics=_component_level_aggregate(
            components, "facts.", "canonical"
        ),
        exact_blueprint_diagnostics=_aggregate(
            {
                name.removeprefix("blueprint."): component.exact
                for name, component in components.items()
                if name.startswith("blueprint.") and component.exact is not None
            }
        ),
        exact_fact_diagnostics=_aggregate(exact_facts),
        alignment_audit=audit,
        repair_outcomes=repair_outcomes,
        legacy_v2_diagnostics=legacy,
        warnings=[
            "Protocol 3.0-rc1 is additive; v1 and v2 artifacts remain reproducible.",
            "Semantic, canonical, and exact scores are never substituted for one another.",
            "Ambiguous instance/type alignments receive no semantic credit.",
            "The semantic registry was developed on the pilot benchmark and is not held-out evidence.",
            "No combined overall score is reported.",
        ],
    )


def write_evaluation_reports_v3(
    evaluations: list[RunEvaluationV3],
    output_dir: Path,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    detail_path = output_dir / "evaluation_detail_v3.json"
    summary_path = output_dir / "evaluation_summary_v3.csv"
    payload = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "scorer_protocol_version": SCORER_PROTOCOL_VERSION,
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


def repair_outcome_metrics(
    attempts_payload: Any,
) -> RepairOutcomeMetricsV3:
    attempts = [item for item in attempts_payload if isinstance(item, dict)]
    normalized = [_normalized_repair_outcome(item) for item in attempts]
    count = len(normalized)
    patch_count = sum(bool(item["patch_applied"]) for item in normalized)
    trigger_applicable = [
        item for item in normalized if item["trigger_issue_resolved"] is not None
    ]
    trigger_count = sum(
        item["trigger_issue_resolved"] is True for item in trigger_applicable
    )
    gate_applicable = [
        item for item in normalized if item["quality_gate_passed"] is not None
    ]
    gate_count = sum(item["quality_gate_passed"] is True for item in gate_applicable)
    completed_count = sum(bool(item["stage_completed"]) for item in normalized)
    review_count = sum(bool(item["human_review_required"]) for item in normalized)
    technical_failure_count = sum(
        item["technical_failure"] is True for item in normalized
    )
    return RepairOutcomeMetricsV3(
        attempt_count=count,
        patch_applied_count=patch_count,
        trigger_issue_resolved_count=trigger_count,
        quality_gate_passed_count=gate_count,
        stage_completed_count=completed_count,
        human_review_required_count=review_count,
        technical_failure_count=technical_failure_count,
        patch_application_rate=_safe_rate(patch_count, count),
        trigger_resolution_rate=_safe_rate(trigger_count, len(trigger_applicable)),
        quality_gate_pass_rate=_safe_rate(gate_count, len(gate_applicable)),
        stage_completion_rate=_safe_rate(completed_count, count),
        human_review_rate=_safe_rate(review_count, count),
        legacy_success_count=sum(bool(item.get("success")) for item in attempts),
        attempts=normalized,
    )


def _normalized_repair_outcome(attempt: dict[str, Any]) -> dict[str, Any]:
    termination = str(attempt.get("termination_reason") or "")
    no_op = bool(attempt.get("no_op"))
    operations = [
        operation
        for operation in attempt.get("operations_applied", [])
        if isinstance(operation, dict)
        and operation.get("operation")
        not in {"accept_warning", "accept_candidate_warning"}
    ]
    patch_applied = attempt.get("patch_applied")
    if patch_applied is None:
        patch_applied = bool(operations or attempt.get("changes_made")) and not no_op
        if termination in {
            "operation_failed",
            "no_change",
            "repeated_patch",
            "repeated_issue_and_patch",
            "repeated_issue_state",
            "oscillation_detected",
        }:
            patch_applied = False
    trigger_resolved = attempt.get("trigger_issue_resolved")
    if (
        trigger_resolved is None
        and attempt.get("validation_passed_after_repair") is True
    ):
        trigger_resolved = True
    stage_completed = attempt.get("stage_completed")
    if stage_completed is None:
        stage_completed = termination == "validation_passed"
    human_review = attempt.get("human_review_required")
    if human_review is None:
        human_review = termination in {
            "human_review_required",
            "unsupported_issues",
            "quality_gate_rejected",
        }
    technical_failure = bool(attempt.get("error_message")) or termination in {
        "operation_failed",
        "exception",
        "invalid_plan",
    }
    return {
        "repair_iteration": attempt.get("repair_iteration"),
        "repair_target": attempt.get("repair_target"),
        "termination_reason": attempt.get("termination_reason"),
        "patch_applied": bool(patch_applied),
        "trigger_issue_resolved": trigger_resolved,
        "quality_gate_passed": attempt.get("quality_gate_passed"),
        "stage_completed": bool(stage_completed),
        "human_review_required": bool(human_review),
        "technical_failure": technical_failure,
        "legacy_success": bool(attempt.get("success")),
        "no_op": no_op,
    }


def _component_scores(
    reference: ReferenceBundle,
    registry: SemanticEquivalenceRegistry,
    process_payload: dict[str, Any] | None,
    prediction_blueprint: ExtractionBlueprint | None,
    prediction_facts: dict[str, list[dict[str, str]]],
    audit: AlignmentAuditReport,
) -> tuple[
    dict[str, ComponentScoreV3],
    dict[str, SetScore],
    dict[str, SetScore],
    dict[str, SetScore],
]:
    canonicalizer = reference.canonicalizer
    reference_blueprint = reference.blueprint
    exact_reference_facts = _raw_fact_dimension_counters(reference.facts)
    exact_prediction_facts = _raw_fact_dimension_counters(prediction_facts)
    exact_fact_scores = {
        name: _score_counter(exact_prediction_facts[name], exact_reference_facts[name])
        for name in exact_reference_facts
    }
    semantic_fact_counters = _semantic_fact_counters(
        reference.facts,
        prediction_facts,
        registry,
        audit,
    )
    semantic_fact_scores = {
        name: _score_counter(prediction, expected)
        for name, (prediction, expected) in semantic_fact_counters.items()
    }
    (
        process_scope_semantic,
        process_label_semantic,
        process_label_canonical,
        process_label_exact,
    ) = _process_scores(
        process_payload,
        reference.process,
        registry,
    )
    semantic_blueprint_counters = _semantic_blueprint_counters(
        prediction_blueprint,
        reference_blueprint,
        registry,
        audit,
    )
    semantic_blueprint_scores = {
        name: _score_counter(prediction, expected)
        for name, (prediction, expected) in semantic_blueprint_counters.items()
    }
    canonical_blueprint_counters = _canonical_blueprint_dimension_counters(
        prediction_blueprint,
        reference_blueprint,
        registry,
    )
    canonical_blueprint_scores = {
        name: _score_counter(prediction, expected)
        for name, (prediction, expected) in canonical_blueprint_counters.items()
    }
    exact_blueprint_counters = _raw_blueprint_dimension_counters(
        prediction_blueprint, reference_blueprint
    )
    exact_blueprint_scores = {
        name: _score_counter(prediction, expected)
        for name, (prediction, expected) in exact_blueprint_counters.items()
    }
    components: dict[str, ComponentScoreV3] = {
        "process_selection": ComponentScoreV3(
            semantic=process_scope_semantic,
            canonical=None,
            exact=None,
            included_in_primary_semantic=True,
            semantic_basis="selected scope, schema tables, object concepts, and timestamp evidence",
        ),
        "process_label": ComponentScoreV3(
            semantic=process_label_semantic,
            canonical=process_label_canonical,
            exact=process_label_exact,
            included_in_primary_semantic=False,
            semantic_basis="pre-registered process-label concept",
            exclusion_reason="display label is diagnostic; process scope is primary",
        ),
    }
    blueprint_exact_names = {
        "object_types": "object_types",
        "event_types": "event_types",
        "event_to_object": "event_to_object",
        "object_to_object": "object_to_object",
        "event_attributes": "event_attributes",
        "object_attributes": "object_attributes",
        "join_paths": "join_paths",
    }
    for name, exact_name in blueprint_exact_names.items():
        components[f"blueprint.{name}"] = ComponentScoreV3(
            semantic=semantic_blueprint_scores[name],
            canonical=canonical_blueprint_scores[name],
            exact=exact_blueprint_scores[exact_name],
            included_in_primary_semantic=True,
            semantic_basis=_blueprint_semantic_basis(name),
        )
    for name in ("filters", "assumptions", "uncertainties"):
        components[f"blueprint.{name}"] = ComponentScoreV3(
            semantic=None,
            canonical=exact_blueprint_scores[name],
            exact=exact_blueprint_scores[name],
            included_in_primary_semantic=False,
            semantic_basis="none",
            exclusion_reason=(
                "free-text or SQL serialization has no reviewed structured semantic concept"
            ),
        )
    for name, score in semantic_fact_scores.items():
        components[f"facts.{name}"] = ComponentScoreV3(
            semantic=score,
            canonical=_canonical_fact_score(
                name,
                reference.facts,
                prediction_facts,
                canonicalizer,
                registry,
                audit,
            ),
            exact=exact_fact_scores[name],
            included_in_primary_semantic=True,
            semantic_basis=_fact_semantic_basis(name),
        )
    _add_relation_endpoint_diagnostics(
        components,
        semantic_blueprint_counters,
        semantic_fact_counters,
    )
    return (
        components,
        semantic_blueprint_scores,
        semantic_fact_scores,
        exact_fact_scores,
    )


def _add_relation_endpoint_diagnostics(
    components: dict[str, ComponentScoreV3],
    blueprint_counters: dict[
        str, tuple[Counter[FactKey], Counter[FactKey]]
    ],
    fact_counters: dict[str, tuple[Counter[FactKey], Counter[FactKey]]],
) -> None:
    for prefix, counters, e2o_name, o2o_name in (
        ("blueprint", blueprint_counters, "event_to_object", "object_to_object"),
        ("facts", fact_counters, "e2o", "o2o"),
    ):
        for output_name, source_name, undirected, basis in (
            (
                "e2o_endpoint_pairs",
                e2o_name,
                False,
                "aligned event/object endpoints with qualifier omitted",
            ),
            (
                "o2o_endpoint_pairs",
                o2o_name,
                True,
                "aligned unordered object endpoints with predicate omitted",
            ),
        ):
            prediction, expected = counters[source_name]
            score = _score_counter(
                _relation_endpoint_counter(prediction, undirected=undirected),
                _relation_endpoint_counter(expected, undirected=undirected),
            )
            components[f"{prefix}.{output_name}"] = ComponentScoreV3(
                semantic=score,
                canonical=None,
                exact=None,
                included_in_primary_semantic=False,
                semantic_basis=basis,
                exclusion_reason=(
                    "endpoint-only coverage is diagnostic; the role/relation-aware "
                    "component is primary"
                ),
            )


def _relation_endpoint_counter(
    relations: Counter[FactKey],
    *,
    undirected: bool,
) -> Counter[FactKey]:
    endpoints: Counter[FactKey] = Counter()
    for relation, count in relations.items():
        left, right = relation[:2]
        key = tuple(sorted((left, right))) if undirected else (left, right)
        endpoints[key] += count
    return endpoints


def _instance_evidence_levels(
    alignment: InstanceAlignmentResult,
) -> dict[str, str]:
    return {
        decision.prediction_id: decision.evidence_level
        for decision in alignment.decisions
        if decision.status == "aligned" and decision.prediction_id is not None
    }


def _component_level_aggregate(
    components: dict[str, ComponentScoreV3],
    prefix: str,
    level: str,
) -> AggregateScore:
    return _aggregate(
        {
            name.removeprefix(prefix): score
            for name, component in components.items()
            if name.startswith(prefix)
            and (score := getattr(component, level)) is not None
        }
    )


def _process_scores(
    payload: dict[str, Any] | None,
    reference: ProcessSelection,
    registry: SemanticEquivalenceRegistry,
) -> tuple[SetScore, SetScore, SetScore, SetScore]:
    try:
        prediction = ProcessSelection.model_validate(payload) if payload else None
    except ValueError:
        prediction = None
    expected_semantic = _process_scope_counter(reference, registry)
    predicted_semantic = (
        _process_scope_counter(prediction, registry) if prediction else Counter()
    )
    expected_label_semantic = _set_counter(
        [_registry_concept_key(registry, "processes", reference.selected_process_name)]
    )
    predicted_label_semantic = _set_counter(
        [_registry_concept_key(registry, "processes", prediction.selected_process_name)]
        if prediction
        else []
    )
    expected_canonical = _set_counter(
        [_registry_canonical_key(registry, "processes", reference.selected_process_name)]
    )
    predicted_canonical = _set_counter(
        [_registry_canonical_key(registry, "processes", prediction.selected_process_name)]
        if prediction
        else []
    )
    expected_exact = _set_counter([reference.selected_process_name])
    predicted_exact = _set_counter(
        [prediction.selected_process_name] if prediction else []
    )
    return (
        _score_counter(predicted_semantic, expected_semantic),
        _score_counter(predicted_label_semantic, expected_label_semantic),
        _score_counter(predicted_canonical, expected_canonical),
        _score_counter(predicted_exact, expected_exact),
    )


def _registry_concept_key(
    registry: SemanticEquivalenceRegistry,
    category: ConceptCategory,
    label: str,
) -> str:
    match = registry.match_concept(category, label, scope=BENCHMARK_SCOPE)
    return match.concept_id or f"unregistered:{normalize_label(label)}"


def _registry_canonical_key(
    registry: SemanticEquivalenceRegistry,
    category: ConceptCategory,
    label: str,
) -> str:
    match = registry.match_concept(category, label, scope=BENCHMARK_SCOPE)
    return normalize_label(match.canonical_label or label)


def _process_scope_counter(
    selection: ProcessSelection,
    registry: SemanticEquivalenceRegistry,
) -> Counter[FactKey]:
    candidate = selection.selected_candidate
    result: Counter[FactKey] = Counter()
    for table in candidate.relevant_tables:
        result[("table", normalize_label(table))] += 1
    for object_type in candidate.main_object_types:
        match = registry.match_concept(
            "object_types", object_type, scope=BENCHMARK_SCOPE
        )
        result[
            (
                "object",
                match.concept_id or f"unregistered:{normalize_label(object_type)}",
            )
        ] += 1
    for hint in candidate.event_hints:
        match = registry.match_concept(
            "event_types", hint.event_type, scope=BENCHMARK_SCOPE
        )
        result[
            (
                "event-evidence",
                match.concept_id or f"unregistered:{normalize_label(hint.event_type)}",
                normalize_label(hint.source_table),
                normalize_label(hint.timestamp_column),
            )
        ] += 1
    return result


def _semantic_blueprint_counters(
    prediction: ExtractionBlueprint | None,
    reference: ExtractionBlueprint,
    registry: SemanticEquivalenceRegistry,
    audit: AlignmentAuditReport,
) -> dict[str, tuple[Counter[FactKey], Counter[FactKey]]]:
    return {
        name: (
            _semantic_blueprint_component(
                prediction, name, registry, audit, prediction_side=True
            ),
            _semantic_blueprint_component(
                reference, name, registry, audit, prediction_side=False
            ),
        )
        for name in (
            "object_types",
            "event_types",
            "event_to_object",
            "object_to_object",
            "event_attributes",
            "object_attributes",
            "join_paths",
        )
    }


def _semantic_blueprint_component(
    blueprint: ExtractionBlueprint | None,
    name: str,
    registry: SemanticEquivalenceRegistry,
    audit: AlignmentAuditReport,
    *,
    prediction_side: bool,
) -> Counter[FactKey]:
    if blueprint is None:
        return Counter()
    if name == "object_types":
        return Counter(
            (
                _type_concept(
                    item.object_type,
                    "object_types",
                    registry,
                    audit.object_types,
                    prediction_side,
                ),
                normalize_label(item.source_table),
            )
            for item in blueprint.object_mappings
        )
    if name == "event_types":
        return Counter(
            (
                _type_concept(
                    item.event_type,
                    "event_types",
                    registry,
                    audit.event_types,
                    prediction_side,
                ),
                normalize_label(item.source_table),
            )
            for item in blueprint.event_mappings
        )
    if name == "event_to_object":
        result: Counter[FactKey] = Counter()
        for item in blueprint.event_to_object_mappings:
            event = _type_concept(
                item.event_type,
                "event_types",
                registry,
                audit.event_types,
                prediction_side,
            )
            object_type = _type_concept(
                item.object_type,
                "object_types",
                registry,
                audit.object_types,
                prediction_side,
            )
            role = registry.match_concept(
                "e2o_roles", item.qualifier, scope=BENCHMARK_SCOPE
            )
            role_key = role.concept_id or _ungrounded(
                "e2o-role", item.qualifier, prediction_side
            )
            result[(event, object_type, role_key)] += 1
        return result
    if name == "object_to_object":
        result = Counter()
        for item in blueprint.object_to_object_mappings:
            source = _type_concept(
                item.source_object_type,
                "object_types",
                registry,
                audit.object_types,
                prediction_side,
            )
            target = _type_concept(
                item.target_object_type,
                "object_types",
                registry,
                audit.object_types,
                prediction_side,
            )
            relation = canonical_relation_key(
                source,
                target,
                item.relation_type or item.qualifier,
                registry,
                source_object_concept=source,
                target_object_concept=target,
                scope=BENCHMARK_SCOPE,
            )
            if relation is None:
                result[
                    (
                        source,
                        target,
                        _ungrounded("o2o", item.qualifier, prediction_side),
                    )
                ] += 1
            else:
                result[relation] += 1
        return result
    if name in {"event_attributes", "object_attributes"}:
        scope = "event" if name == "event_attributes" else "object"
        category = "event_types" if scope == "event" else "object_types"
        type_alignment = audit.event_types if scope == "event" else audit.object_types
        attribute_alignment = (
            audit.event_attributes if scope == "event" else audit.object_attributes
        )
        result = Counter()
        for item in blueprint.attribute_mappings:
            if item.target_scope != scope:
                continue
            target = _type_concept(
                item.target_type,
                category,
                registry,
                type_alignment,
                prediction_side,
            )
            attribute_key = _attribute_concept(
                item.attribute_name,
                item.target_type,
                registry,
                attribute_alignment,
                prediction_side,
            )
            result[(target, attribute_key)] += 1
        return result
    if name == "join_paths":
        return _join_topology(blueprint)
    raise ValueError(f"unknown semantic Blueprint component: {name}")


def _canonical_blueprint_dimension_counters(
    prediction: ExtractionBlueprint | None,
    reference: ExtractionBlueprint,
    registry: SemanticEquivalenceRegistry,
) -> dict[str, tuple[Counter[FactKey], Counter[FactKey]]]:
    def components(
        blueprint: ExtractionBlueprint | None,
    ) -> dict[str, Counter[FactKey]]:
        if blueprint is None:
            return {
                name: Counter()
                for name in (
                    "object_types",
                    "event_types",
                    "event_to_object",
                    "object_to_object",
                    "event_attributes",
                    "object_attributes",
                    "join_paths",
                )
            }
        return {
            "object_types": Counter(
                (
                    _registry_canonical_key(
                        registry, "object_types", item.object_type
                    ),
                    normalize_label(item.source_table),
                )
                for item in blueprint.object_mappings
            ),
            "event_types": Counter(
                (
                    _registry_canonical_key(
                        registry, "event_types", item.event_type
                    ),
                    normalize_label(item.source_table),
                )
                for item in blueprint.event_mappings
            ),
            "event_to_object": Counter(
                (
                    _registry_canonical_key(
                        registry, "event_types", item.event_type
                    ),
                    _registry_canonical_key(
                        registry, "object_types", item.object_type
                    ),
                    _registry_canonical_key(
                        registry, "e2o_roles", item.qualifier
                    ),
                )
                for item in blueprint.event_to_object_mappings
            ),
            "object_to_object": _canonical_blueprint_o2o(blueprint, registry),
            "event_attributes": Counter(
                (
                    _registry_canonical_key(
                        registry, "event_types", item.target_type
                    ),
                    _registry_canonical_key(
                        registry, "attributes", item.attribute_name
                    ),
                )
                for item in blueprint.attribute_mappings
                if item.target_scope == "event"
            ),
            "object_attributes": Counter(
                (
                    _registry_canonical_key(
                        registry, "object_types", item.target_type
                    ),
                    _registry_canonical_key(
                        registry, "attributes", item.attribute_name
                    ),
                )
                for item in blueprint.attribute_mappings
                if item.target_scope == "object"
            ),
            "join_paths": _join_topology(blueprint),
        }

    predicted = components(prediction)
    expected = components(reference)
    return {name: (predicted[name], expected[name]) for name in expected}


def _canonical_blueprint_o2o(
    blueprint: ExtractionBlueprint,
    registry: SemanticEquivalenceRegistry,
) -> Counter[FactKey]:
    result: Counter[FactKey] = Counter()
    for item in blueprint.object_to_object_mappings:
        source = _registry_concept_key(
            registry, "object_types", item.source_object_type
        )
        target = _registry_concept_key(
            registry, "object_types", item.target_object_type
        )
        relation = canonical_relation_key(
            source,
            target,
            item.relation_type or item.qualifier,
            registry,
            source_object_concept=source,
            target_object_concept=target,
            scope=BENCHMARK_SCOPE,
        )
        result[
            relation
            or (
                source,
                target,
                f"unregistered:{normalize_label(item.qualifier)}",
            )
        ] += 1
    return result


def _join_topology(blueprint: ExtractionBlueprint) -> Counter[FactKey]:
    edges: Counter[FactKey] = Counter()
    for path in blueprint.join_paths:
        current = normalize_label(path.base_table)
        for join in path.joins:
            target = normalize_label(join.table)
            edges[tuple(sorted((current, target)))] = 1
            current = target
    return edges


def _semantic_fact_counters(
    reference_facts: dict[str, list[dict[str, str]]],
    prediction_facts: dict[str, list[dict[str, str]]],
    registry: SemanticEquivalenceRegistry,
    audit: AlignmentAuditReport,
) -> dict[str, tuple[Counter[FactKey], Counter[FactKey]]]:
    return {
        name: (
            _semantic_fact_component(
                prediction_facts,
                name,
                registry,
                audit,
                prediction_side=True,
            ),
            _semantic_fact_component(
                reference_facts,
                name,
                registry,
                audit,
                prediction_side=False,
            ),
        )
        for name in (
            "event_instances",
            "event_types",
            "object_instances",
            "object_types",
            "e2o",
            "o2o",
            "event_attributes",
            "object_attributes",
        )
    }


def _semantic_fact_component(
    facts: dict[str, list[dict[str, str]]],
    name: str,
    registry: SemanticEquivalenceRegistry,
    audit: AlignmentAuditReport,
    *,
    prediction_side: bool,
) -> Counter[FactKey]:
    event_map = audit.event_instances.mapping
    object_map = audit.object_instances.mapping
    if name == "event_instances":
        return Counter(
            (
                _instance_key(row["event_id"], event_map, "event", prediction_side),
                normalize_timestamp(row["timestamp"]),
            )
            for row in facts.get("events", [])
        )
    if name == "object_instances":
        return Counter(
            (_instance_key(row["object_id"], object_map, "object", prediction_side),)
            for row in facts.get("objects", [])
        )
    if name == "event_types":
        return Counter(
            (
                _type_concept(
                    row["event_type"],
                    "event_types",
                    registry,
                    audit.event_types,
                    prediction_side,
                ),
            )
            for row in facts.get("events", [])
        )
    if name == "object_types":
        return Counter(
            (
                _type_concept(
                    row["object_type"],
                    "object_types",
                    registry,
                    audit.object_types,
                    prediction_side,
                ),
            )
            for row in facts.get("objects", [])
        )
    if name == "e2o":
        result: Counter[FactKey] = Counter()
        for row in facts.get("e2o", []):
            role = registry.match_concept(
                "e2o_roles", row["qualifier"], scope=BENCHMARK_SCOPE
            )
            result[
                (
                    _instance_key(row["event_id"], event_map, "event", prediction_side),
                    _instance_key(
                        row["object_id"], object_map, "object", prediction_side
                    ),
                    role.concept_id
                    or _ungrounded("e2o-role", row["qualifier"], prediction_side),
                )
            ] += 1
        return result
    if name == "o2o":
        return _semantic_o2o_facts(
            facts,
            registry,
            audit,
            prediction_side=prediction_side,
        )
    if name in {"event_attributes", "object_attributes"}:
        is_event = name == "event_attributes"
        id_field = "event_id" if is_event else "object_id"
        type_field = "event_type" if is_event else "object_type"
        instance_map = event_map if is_event else object_map
        alignment = audit.event_types if is_event else audit.object_types
        attribute_alignment = (
            audit.event_attributes if is_event else audit.object_attributes
        )
        category = "event_types" if is_event else "object_types"
        result = Counter()
        for row in facts.get(name, []):
            result[
                (
                    _instance_key(
                        row[id_field],
                        instance_map,
                        "event" if is_event else "object",
                        prediction_side,
                    ),
                    _type_concept(
                        row[type_field],
                        category,
                        registry,
                        alignment,
                        prediction_side,
                    ),
                    _attribute_concept(
                        row["attribute_name"],
                        row[type_field],
                        registry,
                        attribute_alignment,
                        prediction_side,
                    ),
                    str(row["attribute_value"]).strip(),
                )
            ] += 1
        return result
    raise ValueError(f"unknown semantic fact component: {name}")


def _semantic_o2o_facts(
    facts: dict[str, list[dict[str, str]]],
    registry: SemanticEquivalenceRegistry,
    audit: AlignmentAuditReport,
    *,
    prediction_side: bool,
) -> Counter[FactKey]:
    object_types = {
        normalize_identifier(row["object_id"]): row["object_type"]
        for row in facts.get("objects", [])
    }
    result: Counter[FactKey] = Counter()
    for row in facts.get("o2o", []):
        source_id = _instance_key(
            row["source_object_id"],
            audit.object_instances.mapping,
            "object",
            prediction_side,
        )
        target_id = _instance_key(
            row["target_object_id"],
            audit.object_instances.mapping,
            "object",
            prediction_side,
        )
        source_label = object_types.get(normalize_identifier(row["source_object_id"]))
        target_label = object_types.get(normalize_identifier(row["target_object_id"]))
        source_concept = (
            _type_concept(
                source_label,
                "object_types",
                registry,
                audit.object_types,
                prediction_side,
            )
            if source_label
            else None
        )
        target_concept = (
            _type_concept(
                target_label,
                "object_types",
                registry,
                audit.object_types,
                prediction_side,
            )
            if target_label
            else None
        )
        relation = canonical_relation_key(
            source_id,
            target_id,
            row["qualifier"],
            registry,
            source_object_concept=source_concept,
            target_object_concept=target_concept,
            scope=BENCHMARK_SCOPE,
        )
        if relation is None:
            result[
                (
                    source_id,
                    target_id,
                    _ungrounded("o2o", row["qualifier"], prediction_side),
                )
            ] += 1
        else:
            result[relation] += 1
    return result


def _type_concept(
    label: str,
    category: str,
    registry: SemanticEquivalenceRegistry,
    alignment: TypeAlignmentResult,
    prediction_side: bool,
) -> str:
    resolved_label = label
    if prediction_side:
        resolved_label = alignment.mapping.get(label, "")
        if not resolved_label:
            return _ungrounded(f"unaligned-{category}", label, True)
    match = registry.match_concept(category, resolved_label, scope=BENCHMARK_SCOPE)
    return match.concept_id or _ungrounded(category, resolved_label, prediction_side)


def _attribute_concept(
    attribute_name: str,
    owner_type: str,
    registry: SemanticEquivalenceRegistry,
    alignment: AttributeAlignmentResult,
    prediction_side: bool,
) -> str:
    resolved_name = attribute_name
    if prediction_side:
        evidence_id = f"{owner_type}\x1f{attribute_name}"
        resolved = alignment.mapping.get(evidence_id)
        if resolved is None:
            return _ungrounded("unaligned-attribute", evidence_id, True)
        _, resolved_name = resolved.split("\x1f", maxsplit=1)
    match = registry.match_concept("attributes", resolved_name, scope=BENCHMARK_SCOPE)
    return match.concept_id or _ungrounded("attribute", resolved_name, prediction_side)


def _instance_key(
    identifier: str,
    mapping: dict[str, str],
    kind: str,
    prediction_side: bool,
) -> str:
    normalized = normalize_identifier(identifier)
    if not prediction_side:
        return normalized
    return mapping.get(normalized, f"unmatched-prediction-{kind}:{normalized}")


def _ungrounded(kind: str, value: Any, prediction_side: bool) -> str:
    side = "prediction" if prediction_side else "reference"
    return f"ungrounded-{side}-{kind}:{normalize_label(value)}"


def _raw_fact_dimension_counters(
    facts: dict[str, list[dict[str, str]]],
) -> dict[str, Counter[FactKey]]:
    return {
        "event_instances": Counter(
            (str(row["event_id"]), str(row["timestamp"]))
            for row in facts.get("events", [])
        ),
        "event_types": Counter(
            (str(row["event_type"]),) for row in facts.get("events", [])
        ),
        "object_instances": Counter(
            (str(row["object_id"]),) for row in facts.get("objects", [])
        ),
        "object_types": Counter(
            (str(row["object_type"]),) for row in facts.get("objects", [])
        ),
        "e2o": Counter(
            (
                str(row["event_id"]),
                str(row["object_id"]),
                str(row["qualifier"]),
            )
            for row in facts.get("e2o", [])
        ),
        "o2o": Counter(
            (
                str(row["source_object_id"]),
                str(row["target_object_id"]),
                str(row["qualifier"]),
            )
            for row in facts.get("o2o", [])
        ),
        "event_attributes": Counter(
            (
                str(row["event_id"]),
                str(row["event_type"]),
                str(row["attribute_name"]),
                str(row["attribute_value"]),
            )
            for row in facts.get("event_attributes", [])
        ),
        "object_attributes": Counter(
            (
                str(row["object_id"]),
                str(row["object_type"]),
                str(row["attribute_name"]),
                str(row["attribute_value"]),
            )
            for row in facts.get("object_attributes", [])
        ),
    }


def _canonical_fact_score(
    name: str,
    reference_facts: dict[str, list[dict[str, str]]],
    prediction_facts: dict[str, list[dict[str, str]]],
    canonicalizer: Canonicalizer,
    registry: SemanticEquivalenceRegistry,
    audit: AlignmentAuditReport,
) -> SetScore:
    prediction = _canonical_fact_dimension(
        prediction_facts,
        name,
        canonicalizer,
        registry,
        audit,
        prediction_side=True,
    )
    expected = _canonical_fact_dimension(
        reference_facts,
        name,
        canonicalizer,
        registry,
        audit,
        prediction_side=False,
    )
    return _score_counter(prediction, expected)


def _canonical_fact_dimension(
    facts: dict[str, list[dict[str, str]]],
    name: str,
    canonicalizer: Canonicalizer,
    registry: SemanticEquivalenceRegistry,
    audit: AlignmentAuditReport,
    *,
    prediction_side: bool,
) -> Counter[FactKey]:
    event_map = audit.event_instances.mapping
    object_map = audit.object_instances.mapping
    if name == "event_instances":
        return Counter(
            (
                _instance_key(row["event_id"], event_map, "event", prediction_side),
                canonicalizer.timestamp(row["timestamp"]),
            )
            for row in facts.get("events", [])
        )
    if name == "object_instances":
        return Counter(
            (_instance_key(row["object_id"], object_map, "object", prediction_side),)
            for row in facts.get("objects", [])
        )
    if name == "event_types":
        return Counter(
            (_registry_canonical_key(registry, "event_types", row["event_type"]),)
            for row in facts.get("events", [])
        )
    if name == "object_types":
        return Counter(
            (_registry_canonical_key(registry, "object_types", row["object_type"]),)
            for row in facts.get("objects", [])
        )
    if name == "e2o":
        return Counter(
            (
                _instance_key(row["event_id"], event_map, "event", prediction_side),
                _instance_key(row["object_id"], object_map, "object", prediction_side),
                _registry_canonical_key(registry, "e2o_roles", row["qualifier"]),
            )
            for row in facts.get("e2o", [])
        )
    if name == "o2o":
        return _canonical_o2o_facts(
            facts,
            registry,
            audit,
            prediction_side=prediction_side,
        )
    is_event = name == "event_attributes"
    id_field = "event_id" if is_event else "object_id"
    type_field = "event_type" if is_event else "object_type"
    instance_map = event_map if is_event else object_map
    return Counter(
        (
            _instance_key(
                row[id_field],
                instance_map,
                "event" if is_event else "object",
                prediction_side,
            ),
            _registry_canonical_key(
                registry,
                "event_types" if is_event else "object_types",
                row[type_field],
            ),
            _registry_canonical_key(
                registry, "attributes", row["attribute_name"]
            ),
            canonicalizer.value(row["attribute_value"]),
        )
        for row in facts.get(name, [])
    )


def _canonical_o2o_facts(
    facts: dict[str, list[dict[str, str]]],
    registry: SemanticEquivalenceRegistry,
    audit: AlignmentAuditReport,
    *,
    prediction_side: bool,
) -> Counter[FactKey]:
    object_types = {
        normalize_identifier(row["object_id"]): row["object_type"]
        for row in facts.get("objects", [])
    }
    result: Counter[FactKey] = Counter()
    for row in facts.get("o2o", []):
        source_id = _instance_key(
            row["source_object_id"],
            audit.object_instances.mapping,
            "object",
            prediction_side,
        )
        target_id = _instance_key(
            row["target_object_id"],
            audit.object_instances.mapping,
            "object",
            prediction_side,
        )
        source_label = object_types.get(normalize_identifier(row["source_object_id"]))
        target_label = object_types.get(normalize_identifier(row["target_object_id"]))
        source_concept = (
            _registry_concept_key(registry, "object_types", source_label)
            if source_label
            else None
        )
        target_concept = (
            _registry_concept_key(registry, "object_types", target_label)
            if target_label
            else None
        )
        relation = canonical_relation_key(
            source_id,
            target_id,
            row["qualifier"],
            registry,
            source_object_concept=source_concept,
            target_object_concept=target_concept,
            scope=BENCHMARK_SCOPE,
        )
        result[
            relation
            or (
                source_id,
                target_id,
                f"unregistered:{normalize_label(row['qualifier'])}",
            )
        ] += 1
    return result


def _raw_blueprint_dimension_counters(
    prediction: ExtractionBlueprint | None,
    reference: ExtractionBlueprint,
) -> dict[str, tuple[Counter[FactKey], Counter[FactKey]]]:
    def components(
        blueprint: ExtractionBlueprint | None,
    ) -> dict[str, Counter[FactKey]]:
        if blueprint is None:
            return {
                name: Counter()
                for name in (
                    "object_types",
                    "event_types",
                    "event_to_object",
                    "object_to_object",
                    "event_attributes",
                    "object_attributes",
                    "join_paths",
                    "filters",
                    "assumptions",
                    "uncertainties",
                )
            }

        def serialized(items: Any) -> Counter[FactKey]:
            return Counter(
                (
                    json.dumps(
                        item.model_dump(mode="json"),
                        sort_keys=True,
                        separators=(",", ":"),
                    ),
                )
                for item in items
            )

        return {
            "object_types": serialized(blueprint.object_mappings),
            "event_types": serialized(blueprint.event_mappings),
            "event_to_object": serialized(blueprint.event_to_object_mappings),
            "object_to_object": serialized(blueprint.object_to_object_mappings),
            "event_attributes": serialized(
                item
                for item in blueprint.attribute_mappings
                if item.target_scope == "event"
            ),
            "object_attributes": serialized(
                item
                for item in blueprint.attribute_mappings
                if item.target_scope == "object"
            ),
            "join_paths": serialized(blueprint.join_paths),
            "filters": Counter((item,) for item in blueprint.filters),
            "assumptions": Counter((item,) for item in blueprint.assumptions),
            "uncertainties": Counter((item,) for item in blueprint.uncertainties),
        }

    predicted = components(prediction)
    expected = components(reference)
    return {name: (predicted[name], expected[name]) for name in expected}


def _attribute_evidence(
    blueprint: ExtractionBlueprint | None,
    facts: dict[str, list[dict[str, str]]],
    scope: str,
) -> list[AttributeEvidence]:
    fact_name = "event_attributes" if scope == "event" else "object_attributes"
    type_field = "event_type" if scope == "event" else "object_type"
    values: defaultdict[tuple[str, str], set[str]] = defaultdict(set)
    for row in facts.get(fact_name, []):
        values[(str(row[type_field]), str(row["attribute_name"]))].add(
            str(row["attribute_value"])
        )
    lineage: dict[tuple[str, str], str] = {}
    semantic_roles: dict[tuple[str, str], str] = {}
    temporal_behaviors: dict[tuple[str, str], str] = {}
    if blueprint is not None:
        lineage = {
            (item.target_type, item.attribute_name): item.source_expression
            for item in blueprint.attribute_mappings
            if item.target_scope == scope
        }
        semantic_roles = {
            (item.target_type, item.attribute_name): item.semantic_role
            for item in blueprint.attribute_mappings
            if item.target_scope == scope and item.semantic_role != "unresolved"
        }
        temporal_behaviors = {
            (item.target_type, item.attribute_name): item.temporal_behavior
            for item in blueprint.attribute_mappings
            if item.target_scope == scope and item.temporal_behavior != "unresolved"
        }
    keys = sorted(set(values) | set(lineage))
    return [
        AttributeEvidence(
            attribute_name=attribute_name,
            owner_type=owner_type,
            source_lineage=lineage.get((owner_type, attribute_name)),
            observed_values=sorted(values.get((owner_type, attribute_name), set())),
            semantic_role=semantic_roles.get((owner_type, attribute_name)),
            temporal_behavior=temporal_behaviors.get((owner_type, attribute_name)),
        )
        for owner_type, attribute_name in keys
    ]


def _reference_instance_records(
    reference: ReferenceBundle,
    category: str,
) -> list[InstanceEvidence]:
    id_field = "event_id" if category == "events" else "object_id"
    type_field = "event_type" if category == "events" else "object_type"
    provenance: dict[str, dict[str, str]] = {}
    with (REFERENCE_ROOT / "provenance.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        for row in csv.DictReader(handle):
            if row["fact_category"] == category:
                provenance[row["target_id"]] = row
    features = _structural_features(reference.facts, category)
    return [
        InstanceEvidence(
            instance_id=normalize_identifier(row[id_field]),
            type_label=str(row[type_field]),
            source_table=provenance.get(row[id_field], {}).get("source_table") or None,
            source_key=provenance.get(row[id_field], {}).get("source_primary_key")
            or None,
            timestamp=(row.get("timestamp") if category == "events" else None),
            structural_features=features.get(normalize_identifier(row[id_field]), []),
        )
        for row in reference.facts.get(category, [])
    ]


def _prediction_instance_records(
    facts: dict[str, list[dict[str, str]]],
    identity_rows: list[dict[str, Any]],
    category: str,
    *,
    object_instance_mapping: Mapping[str, str] | None = None,
) -> list[InstanceEvidence]:
    id_field = "event_id" if category == "events" else "object_id"
    type_field = "event_type" if category == "events" else "object_type"
    identities = {
        normalize_identifier(row[id_field]): row
        for row in identity_rows
        if row.get(id_field) not in {None, ""}
    }
    features = _structural_features(
        facts,
        category,
        object_instance_mapping=object_instance_mapping,
    )
    result = []
    for row in facts.get(category, []):
        identifier = normalize_identifier(row[id_field])
        identity = identities.get(identifier, {})
        result.append(
            InstanceEvidence(
                instance_id=identifier,
                type_label=str(row[type_field]),
                source_table=(
                    str(identity["source_table"])
                    if identity.get("source_table") not in {None, ""}
                    else None
                ),
                source_key=(
                    str(identity.get("source_pk") or identity.get("source_key"))
                    if identity.get("source_pk") or identity.get("source_key")
                    else None
                ),
                correspondence_key=(
                    str(identity["correspondence_key"])
                    if identity.get("correspondence_key") not in {None, ""}
                    else None
                ),
                timestamp=(
                    str(identity.get("timestamp") or row.get("timestamp"))
                    if identity.get("timestamp") or row.get("timestamp")
                    else None
                ),
                stable_attributes=(
                    {
                        str(key): str(value)
                        for key, value in identity["stable_attributes"].items()
                    }
                    if isinstance(identity.get("stable_attributes"), dict)
                    else {}
                ),
                structural_features=features.get(identifier, []),
            )
        )
    return result


def _structural_features(
    facts: dict[str, list[dict[str, str]]],
    category: str,
    *,
    object_instance_mapping: Mapping[str, str] | None = None,
) -> dict[str, list[str]]:
    if category == "events":
        endpoint_mapping = object_instance_mapping or {}
        endpoints: defaultdict[str, list[str]] = defaultdict(list)
        for row in facts.get("e2o", []):
            event_id = normalize_identifier(row["event_id"])
            object_id = normalize_identifier(row["object_id"])
            aligned_object = endpoint_mapping.get(object_id, object_id)
            endpoints[event_id].append(f"e2o-object:{aligned_object}")
        return {
            normalize_identifier(row["event_id"]): sorted(
                endpoints[normalize_identifier(row["event_id"])]
            )
            for row in facts.get("events", [])
        }
    e2o_degree = Counter(
        normalize_identifier(row["object_id"]) for row in facts.get("e2o", [])
    )
    outgoing = Counter(
        normalize_identifier(row["source_object_id"]) for row in facts.get("o2o", [])
    )
    incoming = Counter(
        normalize_identifier(row["target_object_id"]) for row in facts.get("o2o", [])
    )
    return {
        normalize_identifier(row["object_id"]): [
            f"e2o-degree:{e2o_degree[normalize_identifier(row['object_id'])]}",
            f"o2o-out-degree:{outgoing[normalize_identifier(row['object_id'])]}",
            f"o2o-in-degree:{incoming[normalize_identifier(row['object_id'])]}",
        ]
        for row in facts.get("objects", [])
    }


def _prediction_object_identity_rows(
    state: Any,
    sql_results_path: Path,
) -> list[dict[str, Any]]:
    if state is not None:
        results = state.sql_execution_results
    elif sql_results_path.is_file():
        payload = json.loads(sql_results_path.read_text(encoding="utf-8"))
        results = payload if isinstance(payload, list) else []
    else:
        results = []
    rows: list[dict[str, Any]] = []
    for result in results:
        normalized = _normalized_execution_result(result)
        if normalized is None:
            continue
        if normalized.intermediate_table_name != "objects":
            continue
        rows.extend(_execution_result_rows(normalized, sql_results_path.parent))
    return rows


def _metadata_v3(
    metadata: EvaluationMetadata,
    reference: ReferenceBundle,
    registry: SemanticEquivalenceRegistry,
) -> EvaluationMetadataV3:
    payload = metadata.model_dump(mode="json")
    payload.update(
        {
            "scorer_version": SCORER_IMPLEMENTATION_VERSION,
            "benchmark_data_version": reference.manifest["scenario_version"],
            "scorer_protocol_version": SCORER_PROTOCOL_VERSION,
            "semantic_registry_id": registry.registry_id,
            "semantic_registry_version": registry.registry_version,
            "semantic_registry_digest": registry.digest(),
            "alignment_config_version": ALIGNMENT_CONFIG_VERSION,
        }
    )
    return EvaluationMetadataV3.model_validate(payload)


def _combined_repair_history(
    state: Any,
    repair_payload: dict[str, Any] | None,
    candidate_payload: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    if state is not None:
        return [
            *(
                attempt.model_dump(mode="json")
                for attempt in state.candidate_repair_history.attempts
            ),
            *(
                attempt.model_dump(mode="json")
                for attempt in state.repair_history.attempts
            ),
        ]
    return [
        *(
            item
            for item in (candidate_payload or {}).get("attempts", [])
            if isinstance(item, dict)
        ),
        *(
            item
            for item in (repair_payload or {}).get("attempts", [])
            if isinstance(item, dict)
        ),
    ]


def _blueprint_semantic_basis(name: str) -> str:
    return {
        "object_types": "reviewed object concept plus source-table evidence",
        "event_types": "reviewed event concept plus source-table evidence",
        "event_to_object": "aligned endpoint concepts plus reviewed E2O role",
        "object_to_object": "aligned endpoints plus reviewed directed/inverse relation concept",
        "event_attributes": "aligned event concept plus reviewed attribute concept",
        "object_attributes": "aligned object concept plus reviewed attribute concept",
        "join_paths": "direction-independent source-schema table-edge topology",
    }[name]


def _fact_semantic_basis(name: str) -> str:
    return {
        "event_instances": "unique provenance/correspondence/fingerprint/identifier alignment",
        "event_types": "global bijection with event-type pair instance F1 primary",
        "object_instances": "unique provenance/correspondence/fingerprint/identifier alignment",
        "object_types": "global bijection with object-type pair instance F1 primary",
        "e2o": "aligned event/object endpoints plus reviewed E2O role",
        "o2o": "aligned endpoints plus reviewed forward/inverse relation concept",
        "event_attributes": "aligned event and type plus reviewed attribute concept and value",
        "object_attributes": "aligned object and type plus reviewed attribute concept and value",
    }[name]


def _evaluation_aggregates(
    evaluations: list[RunEvaluationV3],
) -> EvaluationAggregateSummaryV3:
    successful = [item for item in evaluations if item.run_success]
    return EvaluationAggregateSummaryV3(
        all_runs=_population_aggregate(evaluations),
        successful_runs_supplementary=(
            _population_aggregate(successful) if successful else None
        ),
    )


def _population_aggregate(
    evaluations: list[RunEvaluationV3],
) -> PopulationAggregateV3:
    return PopulationAggregateV3(
        run_count=len(evaluations),
        run_success_rate=_mean_bool(item.run_success for item in evaluations),
        semantic_blueprint_macro_f1_mean=_mean_value(
            item.primary_semantic.blueprint.macro_f1 for item in evaluations
        ),
        semantic_fact_macro_f1_mean=_mean_value(
            item.primary_semantic.extracted_facts.macro_f1 for item in evaluations
        ),
        canonical_blueprint_macro_f1_mean=_mean_value(
            item.canonical_blueprint_diagnostics.macro_f1 for item in evaluations
        ),
        canonical_fact_macro_f1_mean=_mean_value(
            item.canonical_fact_diagnostics.macro_f1 for item in evaluations
        ),
        exact_blueprint_macro_f1_mean=_mean_value(
            item.exact_blueprint_diagnostics.macro_f1 for item in evaluations
        ),
        exact_fact_macro_f1_mean=_mean_value(
            item.exact_fact_diagnostics.macro_f1 for item in evaluations
        ),
        event_instance_alignment_rate_mean=_mean_value(
            _alignment_rate(item.alignment_audit.event_instances)
            for item in evaluations
        ),
        object_instance_alignment_rate_mean=_mean_value(
            _alignment_rate(item.alignment_audit.object_instances)
            for item in evaluations
        ),
        patch_application_rate=_pooled_outcome_rate(
            evaluations, "patch_applied_count", "attempt_count"
        ),
        trigger_resolution_rate=_pooled_trigger_rate(evaluations),
        quality_gate_pass_rate=_pooled_quality_gate_rate(evaluations),
        stage_completion_rate=_pooled_outcome_rate(
            evaluations, "stage_completed_count", "attempt_count"
        ),
        human_review_rate=_pooled_outcome_rate(
            evaluations, "human_review_required_count", "attempt_count"
        ),
    )


def _summary_row(item: RunEvaluationV3) -> dict[str, Any]:
    return {
        "evaluation_id": item.metadata.evaluation_id,
        "run_id": item.metadata.run_id,
        "condition": item.metadata.condition,
        "run_success": item.run_success,
        "benchmark_data_version": item.metadata.benchmark_data_version,
        "reference_version": item.metadata.reference_version,
        "scorer_protocol_version": item.metadata.scorer_protocol_version,
        "semantic_registry_version": item.metadata.semantic_registry_version,
        "semantic_process_f1": item.primary_semantic.process_selection.f1,
        "semantic_process_label_f1": item.component_scores["process_label"].semantic.f1,
        "canonical_process_label_f1": item.component_scores["process_label"].canonical.f1,
        "exact_process_label_f1": item.component_scores["process_label"].exact.f1,
        "semantic_blueprint_macro_f1": item.primary_semantic.blueprint.macro_f1,
        "semantic_fact_macro_f1": item.primary_semantic.extracted_facts.macro_f1,
        "canonical_blueprint_macro_f1": item.canonical_blueprint_diagnostics.macro_f1,
        "canonical_fact_macro_f1": item.canonical_fact_diagnostics.macro_f1,
        "exact_blueprint_macro_f1": item.exact_blueprint_diagnostics.macro_f1,
        "exact_fact_macro_f1": item.exact_fact_diagnostics.macro_f1,
        "semantic_e2o_endpoint_pair_f1": item.component_scores[
            "facts.e2o_endpoint_pairs"
        ].semantic.f1,
        "semantic_e2o_role_f1": item.component_scores["facts.e2o"].semantic.f1,
        "canonical_e2o_role_f1": item.component_scores["facts.e2o"].canonical.f1,
        "exact_e2o_qualifier_f1": item.component_scores["facts.e2o"].exact.f1,
        "semantic_o2o_endpoint_pair_f1": item.component_scores[
            "facts.o2o_endpoint_pairs"
        ].semantic.f1,
        "semantic_o2o_relation_f1": item.component_scores["facts.o2o"].semantic.f1,
        "canonical_o2o_predicate_f1": item.component_scores["facts.o2o"].canonical.f1,
        "exact_o2o_direction_predicate_f1": item.component_scores["facts.o2o"].exact.f1,
        "event_instances_aligned": item.alignment_audit.event_instances.aligned_count,
        "object_instances_aligned": item.alignment_audit.object_instances.aligned_count,
        "event_type_alignment_ambiguous": item.alignment_audit.event_types.globally_ambiguous,
        "object_type_alignment_ambiguous": item.alignment_audit.object_types.globally_ambiguous,
        "patch_application_rate": item.repair_outcomes.patch_application_rate,
        "trigger_resolution_rate": item.repair_outcomes.trigger_resolution_rate,
        "quality_gate_pass_rate": item.repair_outcomes.quality_gate_pass_rate,
        "stage_completion_rate": item.repair_outcomes.stage_completion_rate,
        "human_review_rate": item.repair_outcomes.human_review_rate,
    }


def _alignment_rate(result: InstanceAlignmentResult) -> float | None:
    denominator = result.aligned_count + len(result.unmatched_reference_ids)
    return _safe_rate(result.aligned_count, denominator)


def _pooled_outcome_rate(
    evaluations: list[RunEvaluationV3],
    numerator_field: str,
    denominator_field: str,
) -> float | None:
    numerator = sum(
        int(getattr(item.repair_outcomes, numerator_field)) for item in evaluations
    )
    denominator = sum(
        int(getattr(item.repair_outcomes, denominator_field)) for item in evaluations
    )
    return _safe_rate(numerator, denominator)


def _pooled_trigger_rate(evaluations: list[RunEvaluationV3]) -> float | None:
    attempts = [
        attempt
        for item in evaluations
        for attempt in item.repair_outcomes.attempts
        if attempt["trigger_issue_resolved"] is not None
    ]
    return _safe_rate(
        sum(attempt["trigger_issue_resolved"] is True for attempt in attempts),
        len(attempts),
    )


def _pooled_quality_gate_rate(
    evaluations: list[RunEvaluationV3],
) -> float | None:
    attempts = [
        attempt
        for item in evaluations
        for attempt in item.repair_outcomes.attempts
        if attempt["quality_gate_passed"] is not None
    ]
    return _safe_rate(
        sum(attempt["quality_gate_passed"] is True for attempt in attempts),
        len(attempts),
    )


def _safe_rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _mean_bool(values: Any) -> float | None:
    rendered = list(values)
    return sum(bool(value) for value in rendered) / len(rendered) if rendered else None


def _mean_value(values: Any) -> float | None:
    present = [value for value in values if value is not None]
    return sum(present) / len(present) if present else None
