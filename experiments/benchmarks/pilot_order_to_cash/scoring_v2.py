"""Semantic pilot scorer protocol 2.0-rc1 alongside the frozen v1 scorer."""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import Field

REPO_ROOT = Path(__file__).resolve().parents[3]
BACKEND_ROOT = REPO_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.domain.models import (  # noqa: E402
    ExtractionBlueprint,
    ProcessCandidate,
    ProcessSelection,
    SQLExecutionResult,
)
from app.domain.relation_semantics import (  # noqa: E402
    E2O_OBJECT_ROLE_KEYS,
    E2O_OBJECT_ROLE_NAMESPACE_VERSION,
    canonical_predicate_direction,
    normalize_relation_key,
    registered_inverse,
)
from app.workflow.storage import iter_materialized_rows  # noqa: E402

from .scoring import (  # noqa: E402
    FACT_COMPONENTS,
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
    StructuralBlueprintScore,
    _aggregate,
    _canonical_facts,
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
    score_prediction,
)

SCORER_PROTOCOL_VERSION = "2.0-rc1"
SCORER_IMPLEMENTATION_VERSION = "2.0.0-rc1"
REPORT_SCHEMA_VERSION = "pilot-evaluation-report-v2.0-rc1"


class EvaluationMetadataV2(EvaluationMetadata):
    """Keep benchmark data, references, and scorer protocol separately versioned."""

    benchmark_data_version: str
    scorer_protocol_version: str = SCORER_PROTOCOL_VERSION


class ProcessSelectionScoreV2(ScoreModel):
    artifact_available: bool
    process_label_match: bool
    process_scope_signature_match: bool
    relevant_table_coverage: SetScore
    object_scope_coverage: SetScore
    timestamp_event_evidence_coverage: SetScore
    reciprocal_rank: float | None = None
    exact_match: bool


class EventIdentityAlignmentScore(ScoreModel):
    semantic_event_identity_score: SetScore
    exact_event_id_serialization_match: SetScore
    aligned_event_count: int = Field(ge=0)
    reference_identity_count: int = Field(ge=0)
    prediction_identity_count: int = Field(ge=0)
    ambiguous_identity_keys: list[list[str]] = Field(default_factory=list)
    unmatched_prediction_event_ids: list[str] = Field(default_factory=list)
    matching_rule: str = (
        "unique bijection over canonical event type, source table, exact source "
        "primary/composite key, and normalized timestamp"
    )


class O2OSemanticScorePair(ScoreModel):
    blueprint_semantic_relation: SetScore
    blueprint_exact_direction_qualifier: SetScore
    facts_semantic_relation: SetScore
    facts_exact_direction_qualifier: SetScore


class E2ORoleValidityScore(ScoreModel):
    checked: bool
    mapping_count: int = Field(ge=0)
    valid_mapping_count: int = Field(ge=0)
    coverage: float | None
    invalid_mapping_ids: list[str] = Field(default_factory=list)
    rule: str = (
        "qualifier_kind=object_role, namespace version 1.0, and a registered "
        "object-role key"
    )


class E2OSemanticScorePair(ScoreModel):
    blueprint_pair_coverage: SetScore
    blueprint_exact_qualifier: SetScore
    facts_pair_coverage: SetScore
    facts_exact_qualifier: SetScore
    role_namespace_validity: E2ORoleValidityScore


class SchemaGroundingScore(ScoreModel):
    checked: bool
    blocking_valid: bool | None
    issue_count: int = Field(default=0, ge=0)
    issue_codes: list[str] = Field(default_factory=list)
    by_severity: dict[str, int] = Field(default_factory=dict)


class OperationalMetrics(ScoreModel):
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
    failed: bool
    repair_attempts: int = Field(default=0, ge=0)
    repair_successes: int = Field(default=0, ge=0)
    repair_no_ops: int = Field(default=0, ge=0)
    repair_failures: int = Field(default=0, ge=0)
    quality_deltas: list[dict[str, Any]] = Field(default_factory=list)


class RunEvaluationV2(ScoreModel):
    metadata: EvaluationMetadataV2
    run_success: bool
    intended_llm_fallback_detected: bool = False
    failure_stage: str | None = None
    failure_reason: str | None = None
    artifact_availability: dict[str, bool]
    process_selection: ProcessSelectionScoreV2
    blueprint_components: dict[str, SetScore]
    blueprint_aggregate: AggregateScore
    structural_blueprint_validity: StructuralBlueprintScore
    schema_grounding: SchemaGroundingScore
    sql_execution: ExecutionScore
    ocel_2_conformance: ConformanceScore
    event_identity_alignment: EventIdentityAlignmentScore
    e2o_scores: E2OSemanticScorePair
    o2o_scores: O2OSemanticScorePair
    extracted_fact_components: dict[str, SetScore]
    extracted_fact_aggregate: AggregateScore
    operational_metrics: OperationalMetrics
    stage_attribution: dict[str, str]
    warnings: list[str] = Field(default_factory=list)


class PopulationAggregateV2(ScoreModel):
    run_count: int = Field(ge=0)
    run_success_rate: float | None
    failure_rate: float | None
    process_scope_signature_accuracy: float | None
    process_label_accuracy: float | None
    blueprint_macro_f1_mean: float | None
    semantic_fact_macro_f1_mean: float | None
    semantic_event_identity_f1_mean: float | None
    exact_event_id_f1_mean: float | None
    e2o_pair_blueprint_f1_mean: float | None
    e2o_exact_blueprint_f1_mean: float | None
    e2o_pair_fact_f1_mean: float | None
    e2o_exact_fact_f1_mean: float | None
    e2o_role_namespace_coverage_mean: float | None
    semantic_o2o_fact_f1_mean: float | None
    exact_o2o_fact_f1_mean: float | None


class EvaluationAggregateSummaryV2(ScoreModel):
    all_runs: PopulationAggregateV2
    successful_runs_supplementary: PopulationAggregateV2 | None = None


def score_run_directory_v2(
    run_dir: Path,
    *,
    metadata_overrides: dict[str, Any] | None = None,
    reference: ReferenceBundle | None = None,
) -> RunEvaluationV2:
    """Score preserved artifacts with v2 without changing the v1 path."""

    run_dir = run_dir.resolve()
    state = _load_workflow_state(run_dir)
    prediction = _prediction_paths(run_dir)
    bundle = reference or ReferenceBundle.load()
    metadata = _metadata_v2(
        _metadata_from_state(
            state,
            bundle,
            metadata_overrides or {},
            run_dir.name,
        ),
        bundle,
    )
    process_payload = _read_json_optional(prediction["process_selection"])
    candidates_payload = _read_json_optional(prediction["process_candidates"])
    blueprint_payload = _read_json_optional(prediction["blueprint"])
    validation_payload = _read_json_optional(prediction["validation_report"])
    facts, fact_error = _load_prediction_facts(prediction)
    conformance = _score_conformance(prediction["ocel_sqlite"])
    execution = _score_sql_execution(state, prediction["sql_results"])
    identity_rows = _prediction_event_identity_rows(
        state,
        prediction["sql_results"],
    )
    repair_history_payload = _read_json_optional(run_dir / "repair_history.json")
    quality_report_payload = _read_json_optional(run_dir / "ocel_quality_report.json")
    return score_prediction_v2(
        reference=bundle,
        metadata=metadata,
        process_payload=process_payload,
        candidates_payload=candidates_payload,
        blueprint_payload=blueprint_payload,
        facts=facts,
        event_identity_rows=identity_rows,
        workflow_state=state,
        sql_execution=execution,
        conformance=conformance,
        fact_error=fact_error,
        validation_payload=validation_payload,
        repair_history_payload=repair_history_payload,
        quality_report_payload=quality_report_payload,
    )


def score_prediction_v2(
    *,
    reference: ReferenceBundle,
    metadata: EvaluationMetadataV2,
    process_payload: dict[str, Any] | None,
    blueprint_payload: dict[str, Any] | None,
    facts: dict[str, list[dict[str, str]]] | None,
    event_identity_rows: list[dict[str, Any]] | None,
    candidates_payload: dict[str, Any] | None = None,
    workflow_state: Any = None,
    sql_execution: ExecutionScore | None = None,
    conformance: ConformanceScore | None = None,
    fact_error: str | None = None,
    validation_payload: dict[str, Any] | None = None,
    repair_history_payload: dict[str, Any] | None = None,
    quality_report_payload: dict[str, Any] | None = None,
) -> RunEvaluationV2:
    """Apply v2 semantics while retaining v1 component definitions verbatim."""

    legacy_metadata = EvaluationMetadata.model_validate(
        metadata.model_dump(
            exclude={"benchmark_data_version", "scorer_protocol_version"}
        )
    )
    legacy = score_prediction(
        reference=reference,
        metadata=legacy_metadata,
        process_payload=process_payload,
        candidates_payload=candidates_payload,
        blueprint_payload=blueprint_payload,
        facts=facts,
        workflow_state=workflow_state,
        sql_execution=sql_execution,
        conformance=conformance,
        fact_error=fact_error,
        validation_payload=validation_payload,
    )
    process_score = _score_process_selection_v2(
        process_payload,
        candidates_payload,
        reference.process,
        reference.canonicalizer,
    )
    reference_identity_rows = _reference_event_identity_rows(reference)
    exact_event_id_score = _exact_event_id_score(reference.facts, facts)
    alignment, event_id_map = _event_identity_alignment(
        reference_identity_rows,
        event_identity_rows or [],
        reference.canonicalizer,
        exact_event_id_score,
    )
    semantic_fact_scores = _semantic_fact_scores(
        reference.facts,
        facts,
        event_id_map,
        reference.canonicalizer,
    )
    semantic_fact_aggregate = _aggregate(semantic_fact_scores)
    _, predicted_blueprint = _parse_blueprint(blueprint_payload)
    e2o_scores = E2OSemanticScorePair(
        blueprint_pair_coverage=_blueprint_e2o_pair_score(
            predicted_blueprint,
            reference.blueprint,
            reference.canonicalizer,
        ),
        blueprint_exact_qualifier=legacy.blueprint_components[
            "event_to_object_mappings"
        ],
        facts_pair_coverage=_fact_e2o_pair_score(
            reference.facts,
            facts,
            event_id_map,
            reference.canonicalizer,
        ),
        facts_exact_qualifier=semantic_fact_scores["e2o"],
        role_namespace_validity=_e2o_role_validity(predicted_blueprint),
    )
    semantic_blueprint_o2o = _score_counter(
        _semantic_blueprint_o2o(predicted_blueprint, reference.canonicalizer),
        _semantic_blueprint_o2o(reference.blueprint, reference.canonicalizer),
        set_semantics=True,
    )
    o2o_scores = O2OSemanticScorePair(
        blueprint_semantic_relation=semantic_blueprint_o2o,
        blueprint_exact_direction_qualifier=legacy.blueprint_components[
            "object_to_object_mappings"
        ],
        facts_semantic_relation=semantic_fact_scores["o2o"],
        facts_exact_direction_qualifier=legacy.extracted_fact_components["o2o"],
    )
    schema_grounding = _schema_grounding_score(validation_payload)
    operational = _operational_metrics(
        workflow_state,
        metadata,
        legacy.run_success,
        repair_history_payload,
        quality_report_payload,
    )
    warnings = [
        *legacy.warnings,
        "Protocol 2.0-rc1 reports no combined overall score.",
        "All-run aggregation is primary; successful-only is supplementary.",
        "E2O pair coverage, exact reference qualifiers, and typed role validity "
        "are separate dimensions; the pending reference uses legacy qualifiers.",
    ]
    return RunEvaluationV2(
        metadata=metadata,
        run_success=legacy.run_success,
        intended_llm_fallback_detected=legacy.intended_llm_fallback_detected,
        failure_stage=legacy.failure_stage,
        failure_reason=legacy.failure_reason,
        artifact_availability=legacy.artifact_availability,
        process_selection=process_score,
        blueprint_components=legacy.blueprint_components,
        blueprint_aggregate=legacy.blueprint_aggregate,
        structural_blueprint_validity=legacy.structural_blueprint_validity,
        schema_grounding=schema_grounding,
        sql_execution=legacy.sql_execution,
        ocel_2_conformance=legacy.ocel_2_conformance,
        event_identity_alignment=alignment,
        e2o_scores=e2o_scores,
        o2o_scores=o2o_scores,
        extracted_fact_components=semantic_fact_scores,
        extracted_fact_aggregate=semantic_fact_aggregate,
        operational_metrics=operational,
        stage_attribution=legacy.stage_attribution,
        warnings=warnings,
    )


def write_evaluation_reports_v2(
    evaluations: list[RunEvaluationV2],
    output_dir: Path,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    detail_path = output_dir / "evaluation_detail.json"
    summary_path = output_dir / "evaluation_summary.csv"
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


def _metadata_v2(
    metadata: EvaluationMetadata,
    reference: ReferenceBundle,
) -> EvaluationMetadataV2:
    payload = metadata.model_dump(mode="json")
    payload["scorer_version"] = SCORER_IMPLEMENTATION_VERSION
    payload["benchmark_data_version"] = reference.manifest["scenario_version"]
    payload["scorer_protocol_version"] = SCORER_PROTOCOL_VERSION
    return EvaluationMetadataV2.model_validate(payload)


def _score_process_selection_v2(
    payload: dict[str, Any] | None,
    candidates_payload: dict[str, Any] | None,
    reference: ProcessSelection,
    canonicalizer: Canonicalizer,
) -> ProcessSelectionScoreV2:
    reference_parts = _candidate_scope_parts(
        reference.selected_candidate,
        canonicalizer,
    )
    empty = Counter()
    if payload is None:
        return ProcessSelectionScoreV2(
            artifact_available=False,
            process_label_match=False,
            process_scope_signature_match=False,
            relevant_table_coverage=_score_counter(
                empty, reference_parts["tables"], set_semantics=True
            ),
            object_scope_coverage=_score_counter(
                empty, reference_parts["objects"], set_semantics=True
            ),
            timestamp_event_evidence_coverage=_score_counter(
                empty, reference_parts["evidence"], set_semantics=True
            ),
            exact_match=False,
        )
    try:
        prediction = ProcessSelection.model_validate(payload)
    except ValueError:
        return _score_process_selection_v2(
            None,
            candidates_payload,
            reference,
            canonicalizer,
        ).model_copy(update={"artifact_available": True})
    predicted_parts = _candidate_scope_parts(
        prediction.selected_candidate,
        canonicalizer,
    )
    tables = _score_counter(
        predicted_parts["tables"], reference_parts["tables"], set_semantics=True
    )
    objects = _score_counter(
        predicted_parts["objects"], reference_parts["objects"], set_semantics=True
    )
    evidence = _score_counter(
        predicted_parts["evidence"],
        reference_parts["evidence"],
        set_semantics=True,
    )
    scope_match = tables.exact_match and objects.exact_match and evidence.exact_match
    label_match = canonicalizer.name(
        prediction.selected_process_name, "processes"
    ) == canonicalizer.name(reference.selected_process_name, "processes")
    reciprocal_rank = _scope_reciprocal_rank(
        candidates_payload,
        reference_parts,
        canonicalizer,
    )
    return ProcessSelectionScoreV2(
        artifact_available=True,
        process_label_match=label_match,
        process_scope_signature_match=scope_match,
        relevant_table_coverage=tables,
        object_scope_coverage=objects,
        timestamp_event_evidence_coverage=evidence,
        reciprocal_rank=(
            reciprocal_rank
            if reciprocal_rank is not None
            else (1.0 if scope_match else 0.0)
        ),
        exact_match=label_match and scope_match,
    )


def _candidate_scope_parts(
    candidate: ProcessCandidate,
    canonicalizer: Canonicalizer,
) -> dict[str, Counter[FactKey]]:
    return {
        "tables": _set_counter(
            canonicalizer.name(table, "tables")
            for table in candidate.relevant_tables
        ),
        "objects": _set_counter(
            canonicalizer.name(object_type, "object_types")
            for object_type in candidate.main_object_types
        ),
        "evidence": Counter(
            {
                (
                    canonicalizer.name(hint.event_type, "event_types"),
                    canonicalizer.name(hint.source_table, "tables"),
                    canonicalizer.name(hint.timestamp_column, "columns"),
                ): 1
                for hint in candidate.event_hints
            }
        ),
    }


def _scope_reciprocal_rank(
    payload: dict[str, Any] | None,
    reference_parts: dict[str, Counter[FactKey]],
    canonicalizer: Canonicalizer,
) -> float | None:
    if payload is None or not isinstance(payload.get("candidates"), list):
        return None
    for index, raw_candidate in enumerate(payload["candidates"], start=1):
        try:
            candidate = ProcessCandidate.model_validate(raw_candidate)
        except ValueError:
            continue
        if _candidate_scope_parts(candidate, canonicalizer) == reference_parts:
            return 1.0 / index
    return 0.0


def _reference_event_identity_rows(
    reference: ReferenceBundle,
) -> list[dict[str, str]]:
    event_by_id = {
        row["event_id"]: row for row in reference.facts.get("events", [])
    }
    rows = []
    with (REFERENCE_ROOT / "provenance.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        for row in csv.DictReader(handle):
            if row["fact_category"] != "events":
                continue
            event = event_by_id[row["target_id"]]
            rows.append(
                {
                    "event_id": row["target_id"],
                    "event_type": event["event_type"],
                    "timestamp": event["timestamp"],
                    "source_table": row["source_table"],
                    "source_pk": row["source_primary_key"],
                }
            )
    return rows


def _prediction_event_identity_rows(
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
    rows = []
    for result in results:
        normalized = _normalized_execution_result(result)
        if normalized is None:
            continue
        table_name = normalized.intermediate_table_name
        if table_name != "events":
            continue
        rows.extend(_execution_result_rows(normalized, sql_results_path.parent))
    return rows


def _normalized_execution_result(value: Any) -> SQLExecutionResult | None:
    if isinstance(value, SQLExecutionResult):
        return value
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    if not isinstance(value, dict):
        return None
    return SQLExecutionResult.model_validate(value)


def _execution_result_rows(
    result: SQLExecutionResult,
    run_dir: Path,
) -> list[dict[str, Any]]:
    return list(iter_materialized_rows(run_dir, result))


def _event_identity_alignment(
    reference_rows: list[dict[str, Any]],
    prediction_rows: list[dict[str, Any]],
    canonicalizer: Canonicalizer,
    exact_event_score: SetScore,
) -> tuple[EventIdentityAlignmentScore, dict[str, str]]:
    reference_counter, reference_ids = _identity_index(
        reference_rows, canonicalizer
    )
    prediction_counter, prediction_ids = _identity_index(
        prediction_rows, canonicalizer
    )
    mapping: dict[str, str] = {}
    ambiguous = []
    for key in sorted(set(reference_ids) | set(prediction_ids)):
        reference_matches = reference_ids.get(key, [])
        prediction_matches = prediction_ids.get(key, [])
        if len(reference_matches) == len(prediction_matches) == 1:
            mapping[prediction_matches[0]] = reference_matches[0]
        elif len(reference_matches) > 1 or len(prediction_matches) > 1:
            ambiguous.append(list(key))
    unmatched = sorted(
        event_id
        for event_ids in prediction_ids.values()
        for event_id in event_ids
        if event_id not in mapping
    )
    semantic_score = _score_counter(prediction_counter, reference_counter)
    return (
        EventIdentityAlignmentScore(
            semantic_event_identity_score=semantic_score,
            exact_event_id_serialization_match=exact_event_score,
            aligned_event_count=len(mapping),
            reference_identity_count=reference_counter.total(),
            prediction_identity_count=prediction_counter.total(),
            ambiguous_identity_keys=ambiguous,
            unmatched_prediction_event_ids=unmatched,
        ),
        mapping,
    )


def _exact_event_id_score(
    reference_facts: dict[str, list[dict[str, str]]],
    prediction_facts: dict[str, list[dict[str, str]]] | None,
) -> SetScore:
    reference = Counter(
        (str(row["event_id"]).strip(),)
        for row in reference_facts.get("events", [])
    )
    prediction = Counter(
        (str(row["event_id"]).strip(),)
        for row in (
            prediction_facts.get("events", [])
            if prediction_facts is not None
            else []
        )
    )
    return _score_counter(prediction, reference)


def _identity_index(
    rows: list[dict[str, Any]],
    canonicalizer: Canonicalizer,
) -> tuple[Counter[FactKey], dict[FactKey, list[str]]]:
    counter: Counter[FactKey] = Counter()
    ids: defaultdict[FactKey, list[str]] = defaultdict(list)
    required = ("event_id", "event_type", "source_table", "source_pk", "timestamp")
    for row in rows:
        if any(row.get(field) in {None, ""} for field in required):
            continue
        key = (
            canonicalizer.name(row["event_type"], "event_types"),
            canonicalizer.name(row["source_table"], "tables"),
            canonicalizer.identifier(row["source_pk"]),
            canonicalizer.timestamp(row["timestamp"]),
        )
        event_id = canonicalizer.identifier(row["event_id"])
        counter[key] += 1
        ids[key].append(event_id)
    return counter, ids


def _semantic_fact_scores(
    reference_facts: dict[str, list[dict[str, str]]],
    prediction_facts: dict[str, list[dict[str, str]]] | None,
    event_id_map: dict[str, str],
    canonicalizer: Canonicalizer,
) -> dict[str, SetScore]:
    reference = _canonical_facts(reference_facts, canonicalizer)
    prediction = (
        _canonical_facts(prediction_facts, canonicalizer)
        if prediction_facts is not None
        else {name: Counter() for name in FACT_COMPONENTS}
    )
    for component in ("events", "e2o", "event_attributes"):
        prediction[component] = _remap_event_fact_ids(
            prediction[component], event_id_map
        )
    prediction["o2o"] = _semantic_o2o_facts(
        prediction_facts.get("o2o", []) if prediction_facts is not None else [],
        canonicalizer,
    )
    reference["o2o"] = _semantic_o2o_facts(
        reference_facts.get("o2o", []), canonicalizer
    )
    return {
        name: _score_counter(prediction[name], reference[name])
        for name in FACT_COMPONENTS
    }


def _remap_event_fact_ids(
    facts: Counter[FactKey],
    event_id_map: dict[str, str],
) -> Counter[FactKey]:
    remapped: Counter[FactKey] = Counter()
    for key, count in facts.items():
        event_id = event_id_map.get(key[0], f"unmatched-prediction:{key[0]}")
        remapped[(event_id, *key[1:])] += count
    return remapped


def _semantic_o2o_facts(
    rows: list[dict[str, str]],
    canonicalizer: Canonicalizer,
) -> Counter[FactKey]:
    return Counter(
        _canonical_directed_relation(
            canonicalizer.identifier(row["source_object_id"]),
            canonicalizer.identifier(row["target_object_id"]),
            canonicalizer.name(row["qualifier"], "qualifiers"),
        )
        for row in rows
    )


def _fact_e2o_pair_score(
    reference_facts: dict[str, list[dict[str, str]]],
    prediction_facts: dict[str, list[dict[str, str]]] | None,
    event_id_map: dict[str, str],
    canonicalizer: Canonicalizer,
) -> SetScore:
    reference = _canonical_facts(reference_facts, canonicalizer)["e2o"]
    prediction = (
        _canonical_facts(prediction_facts, canonicalizer)["e2o"]
        if prediction_facts is not None
        else Counter()
    )
    remapped = _remap_event_fact_ids(prediction, event_id_map)
    return _score_counter(
        Counter((key[0], key[1]) for key in remapped),
        Counter((key[0], key[1]) for key in reference),
        set_semantics=True,
    )


def _blueprint_e2o_pair_score(
    prediction: ExtractionBlueprint | None,
    reference: ExtractionBlueprint,
    canonicalizer: Canonicalizer,
) -> SetScore:
    def pairs(blueprint: ExtractionBlueprint | None) -> Counter[FactKey]:
        if blueprint is None:
            return Counter()
        return Counter(
            (
                canonicalizer.name(mapping.event_type, "event_types"),
                canonicalizer.name(mapping.object_type, "object_types"),
            )
            for mapping in blueprint.event_to_object_mappings
        )

    return _score_counter(
        pairs(prediction),
        pairs(reference),
        set_semantics=True,
    )


def _e2o_role_validity(
    blueprint: ExtractionBlueprint | None,
) -> E2ORoleValidityScore:
    if blueprint is None:
        return E2ORoleValidityScore(
            checked=False,
            mapping_count=0,
            valid_mapping_count=0,
            coverage=None,
        )
    invalid = []
    for mapping in blueprint.event_to_object_mappings:
        role_key = normalize_relation_key(mapping.role_key or "")
        if not (
            mapping.qualifier_kind == "object_role"
            and mapping.role_namespace_version
            == E2O_OBJECT_ROLE_NAMESPACE_VERSION
            and role_key in E2O_OBJECT_ROLE_KEYS
        ):
            invalid.append(f"{mapping.event_type}->{mapping.object_type}")
    total = len(blueprint.event_to_object_mappings)
    valid = total - len(invalid)
    return E2ORoleValidityScore(
        checked=True,
        mapping_count=total,
        valid_mapping_count=valid,
        coverage=valid / total if total else 1.0,
        invalid_mapping_ids=sorted(invalid),
    )


def _semantic_blueprint_o2o(
    blueprint: ExtractionBlueprint | None,
    canonicalizer: Canonicalizer,
) -> Counter[FactKey]:
    if blueprint is None:
        return Counter()
    result: Counter[FactKey] = Counter()
    for mapping in blueprint.object_to_object_mappings:
        source = (
            canonicalizer.name(mapping.source_object_type, "object_types"),
            canonicalizer.expression(mapping.source_object_id_expression),
        )
        target = (
            canonicalizer.name(mapping.target_object_type, "object_types"),
            canonicalizer.expression(mapping.target_object_id_expression),
        )
        qualifier = mapping.relation_type or mapping.qualifier
        if (
            registered_inverse(qualifier) is None
            and mapping.canonical_direction == "inverse"
            and mapping.inverse_relation_type
        ):
            source, target = target, source
            qualifier = mapping.inverse_relation_type
        result[
            _canonical_directed_relation(
                source,
                target,
                canonicalizer.name(qualifier, "qualifiers"),
            )
        ] += 1
    return result


def _canonical_directed_relation(
    source: Any,
    target: Any,
    qualifier: str,
) -> FactKey:
    predicate = normalize_relation_key(qualifier)
    inverse = registered_inverse(predicate)
    rendered_predicate = qualifier
    if inverse is not None and canonical_predicate_direction(predicate) == "inverse":
        source, target = target, source
        predicate = inverse
        rendered_predicate = predicate
    elif inverse is not None:
        rendered_predicate = predicate
    source_parts = (
        tuple(str(part) for part in source)
        if isinstance(source, tuple)
        else (str(source),)
    )
    target_parts = (
        tuple(str(part) for part in target)
        if isinstance(target, tuple)
        else (str(target),)
    )
    return (*source_parts, *target_parts, rendered_predicate)


def _schema_grounding_score(
    validation_payload: dict[str, Any] | None,
) -> SchemaGroundingScore:
    if validation_payload is None:
        return SchemaGroundingScore(checked=False, blocking_valid=None)
    issues = [
        issue
        for values in validation_payload.values()
        if isinstance(values, list)
        for issue in values
        if isinstance(issue, dict)
        and any(
            marker in str(issue.get("code", ""))
            for marker in (
                "schema",
                "source",
                "join_path",
                "unknown_table",
                "unknown_column",
                "qualifier_namespace",
                "predicate_namespace",
            )
        )
    ]
    blocking = [
        issue
        for issue in issues
        if issue.get("blocking") is True
        or issue.get("severity") in {"error", "blocking"}
    ]
    return SchemaGroundingScore(
        checked=True,
        blocking_valid=not blocking,
        issue_count=len(issues),
        issue_codes=sorted(
            {str(issue.get("code", "unknown")) for issue in issues}
        ),
        by_severity=dict(
            sorted(
                Counter(
                    str(issue.get("severity", "unknown")) for issue in issues
                ).items()
            )
        ),
    )


def _operational_metrics(
    state: Any,
    metadata: EvaluationMetadataV2,
    run_success: bool,
    repair_history_payload: dict[str, Any] | None,
    quality_report_payload: dict[str, Any] | None,
) -> OperationalMetrics:
    attempts: list[dict[str, Any]] = []
    if state is not None:
        attempts = [
            *[
                attempt.model_dump(mode="json")
                for attempt in state.candidate_repair_history.attempts
            ],
            *[
                attempt.model_dump(mode="json")
                for attempt in state.repair_history.attempts
            ],
        ]
    elif repair_history_payload is not None:
        attempts = [
            attempt
            for attempt in repair_history_payload.get("attempts", [])
            if isinstance(attempt, dict)
        ]
    quality_deltas = [
        {
            "repair_target": attempt.get("repair_target"),
            "issue_codes": attempt.get("issue_codes", []),
            "severity_weight_before": attempt.get(
                "issue_severity_weight_before"
            ),
            "severity_weight_after": attempt.get(
                "issue_severity_weight_after"
            ),
            "quality_gate_passed": attempt.get("quality_gate_passed"),
        }
        for attempt in attempts
        if attempt.get("issue_severity_weight_before") is not None
        or attempt.get("issue_severity_weight_after") is not None
    ]
    repair_effects = []
    if state is not None and state.ocel_quality_report is not None:
        repair_effects = [
            effect.model_dump(mode="json")
            for effect in state.ocel_quality_report.repair_effects
        ]
    elif quality_report_payload is not None:
        repair_effects = [
            effect
            for effect in quality_report_payload.get("repair_effects", [])
            if isinstance(effect, dict)
        ]
    if repair_effects:
        quality_deltas.extend(
            {
                "stage": effect.get("stage"),
                "attempt": effect.get("attempt"),
                "before_counts": effect.get("before_counts", {}),
                "after_counts": effect.get("after_counts", {}),
                "event_count_delta": effect.get("event_count_delta"),
                "object_count_delta": effect.get("object_count_delta"),
                "e2o_delta": effect.get("e2o_delta"),
                "o2o_delta": effect.get("o2o_delta"),
                "potential_fanout_warnings": effect.get(
                    "potential_fanout_warnings", []
                ),
            }
            for effect in repair_effects
        )
    return OperationalMetrics(
        runtime_seconds=metadata.runtime_seconds,
        prompt_tokens=metadata.prompt_tokens,
        completion_tokens=metadata.completion_tokens,
        reasoning_tokens=metadata.reasoning_tokens,
        cached_tokens=metadata.cached_tokens,
        cache_write_tokens=metadata.cache_write_tokens,
        total_tokens=metadata.total_tokens,
        estimated_cost_usd=metadata.estimated_cost_usd,
        total_cost_usd=metadata.total_cost_usd,
        actual_cost_usd=metadata.actual_cost_usd,
        failed=not run_success,
        repair_attempts=len(attempts),
        repair_successes=sum(
            bool(attempt.get("success")) and not bool(attempt.get("no_op"))
            for attempt in attempts
        ),
        repair_no_ops=sum(bool(attempt.get("no_op")) for attempt in attempts),
        repair_failures=sum(
            not bool(attempt.get("success")) for attempt in attempts
        ),
        quality_deltas=quality_deltas,
    )


def _evaluation_aggregates(
    evaluations: list[RunEvaluationV2],
) -> EvaluationAggregateSummaryV2:
    successful = [item for item in evaluations if item.run_success]
    return EvaluationAggregateSummaryV2(
        all_runs=_population_aggregate(evaluations),
        successful_runs_supplementary=(
            _population_aggregate(successful) if successful else None
        ),
    )


def _population_aggregate(
    evaluations: list[RunEvaluationV2],
) -> PopulationAggregateV2:
    return PopulationAggregateV2(
        run_count=len(evaluations),
        run_success_rate=_rate(item.run_success for item in evaluations),
        failure_rate=_rate(not item.run_success for item in evaluations),
        process_scope_signature_accuracy=_rate(
            item.process_selection.process_scope_signature_match
            for item in evaluations
        ),
        process_label_accuracy=_rate(
            item.process_selection.process_label_match for item in evaluations
        ),
        blueprint_macro_f1_mean=_mean(
            item.blueprint_aggregate.macro_f1 for item in evaluations
        ),
        semantic_fact_macro_f1_mean=_mean(
            item.extracted_fact_aggregate.macro_f1 for item in evaluations
        ),
        semantic_event_identity_f1_mean=_mean(
            item.event_identity_alignment.semantic_event_identity_score.f1
            for item in evaluations
        ),
        exact_event_id_f1_mean=_mean(
            item.event_identity_alignment.exact_event_id_serialization_match.f1
            for item in evaluations
        ),
        e2o_pair_blueprint_f1_mean=_mean(
            item.e2o_scores.blueprint_pair_coverage.f1 for item in evaluations
        ),
        e2o_exact_blueprint_f1_mean=_mean(
            item.e2o_scores.blueprint_exact_qualifier.f1
            for item in evaluations
        ),
        e2o_pair_fact_f1_mean=_mean(
            item.e2o_scores.facts_pair_coverage.f1 for item in evaluations
        ),
        e2o_exact_fact_f1_mean=_mean(
            item.e2o_scores.facts_exact_qualifier.f1 for item in evaluations
        ),
        e2o_role_namespace_coverage_mean=_mean(
            item.e2o_scores.role_namespace_validity.coverage
            for item in evaluations
        ),
        semantic_o2o_fact_f1_mean=_mean(
            item.o2o_scores.facts_semantic_relation.f1 for item in evaluations
        ),
        exact_o2o_fact_f1_mean=_mean(
            item.o2o_scores.facts_exact_direction_qualifier.f1
            for item in evaluations
        ),
    )


def _summary_row(evaluation: RunEvaluationV2) -> dict[str, Any]:
    return {
        "evaluation_id": evaluation.metadata.evaluation_id,
        "run_id": evaluation.metadata.run_id,
        "condition": evaluation.metadata.condition,
        "repetition": evaluation.metadata.repetition,
        "benchmark_data_version": evaluation.metadata.benchmark_data_version,
        "reference_version": evaluation.metadata.reference_version,
        "scorer_protocol_version": evaluation.metadata.scorer_protocol_version,
        "run_success": evaluation.run_success,
        "failure_stage": evaluation.failure_stage or "",
        "process_label_match": evaluation.process_selection.process_label_match,
        "process_scope_signature_match": (
            evaluation.process_selection.process_scope_signature_match
        ),
        "reciprocal_rank": evaluation.process_selection.reciprocal_rank,
        "blueprint_macro_f1": evaluation.blueprint_aggregate.macro_f1,
        "semantic_event_identity_f1": (
            evaluation.event_identity_alignment.semantic_event_identity_score.f1
        ),
        "exact_event_id_f1": (
            evaluation.event_identity_alignment.exact_event_id_serialization_match.f1
        ),
        "e2o_pair_blueprint_f1": (
            evaluation.e2o_scores.blueprint_pair_coverage.f1
        ),
        "e2o_exact_blueprint_f1": (
            evaluation.e2o_scores.blueprint_exact_qualifier.f1
        ),
        "e2o_pair_fact_f1": evaluation.e2o_scores.facts_pair_coverage.f1,
        "e2o_exact_fact_f1": evaluation.e2o_scores.facts_exact_qualifier.f1,
        "e2o_role_namespace_coverage": (
            evaluation.e2o_scores.role_namespace_validity.coverage
        ),
        "semantic_o2o_fact_f1": evaluation.o2o_scores.facts_semantic_relation.f1,
        "exact_o2o_fact_f1": (
            evaluation.o2o_scores.facts_exact_direction_qualifier.f1
        ),
        "semantic_fact_macro_f1": evaluation.extracted_fact_aggregate.macro_f1,
        "sql_execution_success": evaluation.sql_execution.success,
        "ocel_2_conformance": evaluation.ocel_2_conformance.passed,
        "runtime_seconds": evaluation.operational_metrics.runtime_seconds,
        "total_tokens": evaluation.operational_metrics.total_tokens,
        "estimated_cost_usd": evaluation.operational_metrics.estimated_cost_usd,
        "total_cost_usd": evaluation.operational_metrics.total_cost_usd,
        "actual_cost_usd": evaluation.operational_metrics.actual_cost_usd,
        "cached_tokens": evaluation.operational_metrics.cached_tokens,
        "cache_write_tokens": (
            evaluation.operational_metrics.cache_write_tokens
        ),
        "repair_attempts": evaluation.operational_metrics.repair_attempts,
        "repair_successes": evaluation.operational_metrics.repair_successes,
        "repair_no_ops": evaluation.operational_metrics.repair_no_ops,
        "repair_failures": evaluation.operational_metrics.repair_failures,
    }


def _mean(values: Iterable[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    return sum(present) / len(present) if present else None


def _rate(values: Iterable[bool]) -> float | None:
    items = list(values)
    return sum(items) / len(items) if items else None
