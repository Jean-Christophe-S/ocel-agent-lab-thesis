from __future__ import annotations

import copy
import csv
import json
from pathlib import Path

import experiments.benchmarks.pilot_order_to_cash.harness as harness_module
import pytest
import yaml
from experiments.benchmarks.pilot_order_to_cash.generator import BENCHMARK_ROOT
from experiments.benchmarks.pilot_order_to_cash.harness import (
    run_reference_smoke_v2,
)
from experiments.benchmarks.pilot_order_to_cash.scoring import (
    ConformanceScore,
    EvaluationMetadata,
    ExecutionScore,
    ReferenceBundle,
    score_prediction,
)
from experiments.benchmarks.pilot_order_to_cash.scoring_v2 import (
    EvaluationMetadataV2,
    _reference_event_identity_rows,
    score_prediction_v2,
    write_evaluation_reports_v2,
)

from app.config import load_config
from app.llm.providers import MockProvider


@pytest.fixture(scope="module")
def reference() -> ReferenceBundle:
    return ReferenceBundle.load()


def _metadata(reference: ReferenceBundle) -> EvaluationMetadataV2:
    manifest = reference.manifest
    return EvaluationMetadataV2(
        evaluation_id="v2-unit-test",
        run_id="v2-unit-test-r01",
        condition="offline-test",
        repetition=1,
        dataset_id="pilot_order_to_cash",
        dataset_version=manifest["scenario_version"],
        benchmark_data_version=manifest["scenario_version"],
        reference_version=manifest["specification_version"],
        reference_review_state=manifest["reference_review_state"],
        scorer_version="2.0.0-rc1",
        scorer_protocol_version="2.0-rc1",
        seed=manifest["seed"],
    )


def _score(
    reference: ReferenceBundle,
    *,
    process: dict | None = None,
    candidates: dict | None = None,
    blueprint: dict | None = None,
    facts: dict | None = None,
    identity_rows: list[dict] | None = None,
    repair_history: dict | None = None,
    quality_report: dict | None = None,
):
    return score_prediction_v2(
        reference=reference,
        metadata=_metadata(reference),
        process_payload=(
            reference.process.model_dump(mode="json")
            if process is None
            else process
        ),
        candidates_payload=candidates,
        blueprint_payload=(
            reference.blueprint.model_dump(mode="json")
            if blueprint is None
            else blueprint
        ),
        facts=copy.deepcopy(reference.facts) if facts is None else facts,
        event_identity_rows=(
            _reference_event_identity_rows(reference)
            if identity_rows is None
            else identity_rows
        ),
        sql_execution=ExecutionScore(available=True, success=True),
        conformance=ConformanceScore(
            available=True,
            checked=True,
            passed=True,
            importer="pm4py.read_ocel2_sqlite",
            importer_version="2.7.22",
        ),
        repair_history_payload=repair_history,
        quality_report_payload=quality_report,
    )


def test_v2_perfect_reference_reaches_every_applicable_maximum(
    reference: ReferenceBundle,
) -> None:
    result = _score(reference)

    assert result.run_success
    assert result.metadata.benchmark_data_version == "1.0-rc1"
    assert result.metadata.reference_version == "1.0-rc1"
    assert result.metadata.scorer_protocol_version == "2.0-rc1"
    assert result.process_selection.process_label_match
    assert result.process_selection.process_scope_signature_match
    assert result.process_selection.relevant_table_coverage.f1 == 1.0
    assert result.process_selection.object_scope_coverage.f1 == 1.0
    assert result.process_selection.timestamp_event_evidence_coverage.f1 == 1.0
    assert result.blueprint_aggregate.macro_f1 == 1.0
    assert result.event_identity_alignment.semantic_event_identity_score.f1 == 1.0
    assert (
        result.event_identity_alignment.exact_event_id_serialization_match.f1
        == 1.0
    )
    assert result.o2o_scores.blueprint_semantic_relation.f1 == 1.0
    assert result.e2o_scores.blueprint_pair_coverage.f1 == 1.0
    assert result.e2o_scores.facts_pair_coverage.f1 == 1.0
    assert result.o2o_scores.blueprint_exact_direction_qualifier.f1 == 1.0
    assert result.o2o_scores.facts_semantic_relation.f1 == 1.0
    assert result.o2o_scores.facts_exact_direction_qualifier.f1 == 1.0
    assert result.extracted_fact_aggregate.macro_f1 == 1.0


def test_typed_e2o_roles_are_separate_from_pair_accuracy(
    reference: ReferenceBundle,
) -> None:
    blueprint = reference.blueprint.model_dump(mode="json")
    for mapping in blueprint["event_to_object_mappings"]:
        mapping.update(
            {
                "qualifier": "primary",
                "qualifier_kind": "object_role",
                "role_namespace_version": "1.0",
                "role_key": "primary",
            }
        )
    facts = copy.deepcopy(reference.facts)
    for row in facts["e2o"]:
        row["qualifier"] = "primary"

    result = _score(reference, blueprint=blueprint, facts=facts)

    assert result.e2o_scores.blueprint_pair_coverage.f1 == 1.0
    assert result.e2o_scores.blueprint_exact_qualifier.f1 < 1.0
    assert result.e2o_scores.facts_pair_coverage.f1 == 1.0
    assert result.e2o_scores.facts_exact_qualifier.f1 < 1.0
    assert result.e2o_scores.role_namespace_validity.coverage == 1.0
    assert result.e2o_scores.role_namespace_validity.invalid_mapping_ids == []


def test_alternative_bijective_event_ids_keep_semantic_fact_credit(
    reference: ReferenceBundle,
) -> None:
    facts = copy.deepcopy(reference.facts)
    id_map = {
        row["event_id"]: f"prediction::{index:03d}"
        for index, row in enumerate(facts["events"], start=1)
    }
    for row in facts["events"]:
        row["event_id"] = id_map[row["event_id"]]
    for component in ("e2o", "event_attributes"):
        for row in facts[component]:
            row["event_id"] = id_map[row["event_id"]]
    identity_rows = _reference_event_identity_rows(reference)
    for row in identity_rows:
        row["event_id"] = id_map[row["event_id"]]

    result = _score(reference, facts=facts, identity_rows=identity_rows)

    assert result.event_identity_alignment.aligned_event_count == 101
    assert result.event_identity_alignment.semantic_event_identity_score.f1 == 1.0
    assert (
        result.event_identity_alignment.exact_event_id_serialization_match.f1
        < 1.0
    )
    assert result.extracted_fact_components["events"].f1 == 1.0
    assert result.extracted_fact_components["e2o"].f1 == 1.0
    assert result.extracted_fact_components["event_attributes"].f1 == 1.0


def test_ambiguous_event_identity_does_not_receive_alignment_credit(
    reference: ReferenceBundle,
) -> None:
    facts = copy.deepcopy(reference.facts)
    identity_rows = _reference_event_identity_rows(reference)
    duplicate = copy.deepcopy(identity_rows[0])
    duplicate["event_id"] = "ambiguous-alternative-id"
    identity_rows.append(duplicate)

    result = _score(reference, facts=facts, identity_rows=identity_rows)

    assert result.event_identity_alignment.ambiguous_identity_keys
    assert result.event_identity_alignment.semantic_event_identity_score.f1 < 1.0
    assert identity_rows[0]["event_id"] in (
        result.event_identity_alignment.unmatched_prediction_event_ids
    )


def test_registered_inverse_o2o_keeps_semantic_but_not_exact_credit(
    reference: ReferenceBundle,
) -> None:
    blueprint = reference.blueprint.model_dump(mode="json")
    mapping = next(
        item
        for item in blueprint["object_to_object_mappings"]
        if item["qualifier"] == "contains"
    )
    mapping["source_object_type"], mapping["target_object_type"] = (
        mapping["target_object_type"],
        mapping["source_object_type"],
    )
    (
        mapping["source_object_id_expression"],
        mapping["target_object_id_expression"],
    ) = (
        mapping["target_object_id_expression"],
        mapping["source_object_id_expression"],
    )
    mapping.update(
        {
            "qualifier": "part of",
            "relation_type": "part_of",
            "inverse_relation_type": "contains",
            "canonical_direction": "inverse",
            "predicate_namespace_version": "1.0",
        }
    )
    facts = copy.deepcopy(reference.facts)
    for row in facts["o2o"]:
        if row["qualifier"] != "contains":
            continue
        row["source_object_id"], row["target_object_id"] = (
            row["target_object_id"],
            row["source_object_id"],
        )
        row["qualifier"] = "part_of"

    result = _score(reference, blueprint=blueprint, facts=facts)

    assert result.o2o_scores.blueprint_semantic_relation.f1 == 1.0
    assert result.o2o_scores.blueprint_exact_direction_qualifier.f1 < 1.0
    assert result.o2o_scores.facts_semantic_relation.f1 == 1.0
    assert result.o2o_scores.facts_exact_direction_qualifier.f1 < 1.0


def test_different_process_label_keeps_identical_scope_score(
    reference: ReferenceBundle,
) -> None:
    process = reference.process.model_dump(mode="json")
    process["selected_process_name"] = "Commercial fulfilment lifecycle"
    process["selected_candidate"]["name"] = "Commercial fulfilment lifecycle"
    process["selected_candidate"].pop("candidate_id", None)
    process["selected_candidate"].pop("process_scope_signature", None)
    process.pop("selected_candidate_id", None)
    candidates = {"candidates": [copy.deepcopy(process["selected_candidate"])]}

    result = _score(reference, process=process, candidates=candidates)

    assert result.process_selection.process_label_match is False
    assert result.process_selection.process_scope_signature_match is True
    assert result.process_selection.reciprocal_rank == 1.0
    assert result.process_selection.relevant_table_coverage.f1 == 1.0
    assert result.process_selection.object_scope_coverage.f1 == 1.0
    assert result.process_selection.timestamp_event_evidence_coverage.f1 == 1.0


def test_missing_identity_evidence_is_explicit_and_not_fuzzy_matched(
    reference: ReferenceBundle,
) -> None:
    result = _score(reference, identity_rows=[])

    assert result.event_identity_alignment.prediction_identity_count == 0
    assert result.event_identity_alignment.aligned_event_count == 0
    assert result.event_identity_alignment.semantic_event_identity_score.f1 == 0.0
    assert result.extracted_fact_components["events"].f1 == 0.0
    assert result.extracted_fact_components["e2o"].f1 == 0.0
    assert result.extracted_fact_components["event_attributes"].f1 == 0.0


def test_v2_reports_all_run_primary_without_overall_score(
    reference: ReferenceBundle,
    tmp_path: Path,
) -> None:
    result = _score(reference)
    detail, summary = write_evaluation_reports_v2([result], tmp_path)

    payload = json.loads(detail.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "pilot-evaluation-report-v2.0-rc1"
    assert payload["scorer_protocol_version"] == "2.0-rc1"
    assert "overall_score" not in payload
    assert payload["aggregates"]["all_runs"]["run_count"] == 1
    assert payload["aggregates"]["all_runs"]["run_success_rate"] == 1.0
    assert payload["aggregates"]["successful_runs_supplementary"] is not None
    with summary.open(encoding="utf-8", newline="") as handle:
        row = next(csv.DictReader(handle))
    assert row["benchmark_data_version"] == "1.0-rc1"
    assert row["scorer_protocol_version"] == "2.0-rc1"
    assert row["semantic_event_identity_f1"] == "1.0"
    assert row["e2o_pair_blueprint_f1"] == "1.0"
    assert row["e2o_pair_fact_f1"] == "1.0"


def test_repair_outcomes_and_before_after_quality_deltas_are_separate(
    reference: ReferenceBundle,
) -> None:
    result = _score(
        reference,
        repair_history={
            "attempts": [
                {
                    "repair_target": "agent3_blueprint",
                    "issue_codes": ["attribute_scope_suspicious"],
                    "issue_severity_weight_before": 3,
                    "issue_severity_weight_after": 1,
                    "quality_gate_passed": True,
                    "success": True,
                    "no_op": False,
                },
                {
                    "repair_target": "agent3_blueprint",
                    "issue_codes": ["ambiguous_reachable_e2o"],
                    "success": False,
                    "no_op": True,
                },
            ]
        },
        quality_report={
            "repair_effects": [
                {
                    "stage": "blueprint_or_post_sql",
                    "attempt": 1,
                    "before_counts": {"events": 8, "e2o": 10},
                    "after_counts": {"events": 8, "e2o": 11},
                    "event_count_delta": 0,
                    "e2o_delta": 1,
                    "potential_fanout_warnings": [],
                }
            ]
        },
    )

    metrics = result.operational_metrics
    assert metrics.repair_attempts == 2
    assert metrics.repair_successes == 1
    assert metrics.repair_no_ops == 1
    assert metrics.repair_failures == 1
    assert metrics.quality_deltas[0]["severity_weight_before"] == 3
    assert metrics.quality_deltas[0]["severity_weight_after"] == 1
    assert metrics.quality_deltas[1]["before_counts"] == {
        "events": 8,
        "e2o": 10,
    }
    assert metrics.quality_deltas[1]["after_counts"] == {
        "events": 8,
        "e2o": 11,
    }


def test_v1_scorer_contract_remains_reproducible(
    reference: ReferenceBundle,
) -> None:
    manifest = reference.manifest
    metadata = EvaluationMetadata(
        evaluation_id="v1-compatibility",
        run_id="v1-compatibility-r01",
        condition="offline-test",
        repetition=1,
        dataset_id="pilot_order_to_cash",
        dataset_version=manifest["scenario_version"],
        reference_version=manifest["specification_version"],
        reference_review_state=manifest["reference_review_state"],
        scorer_version="1.0.0-rc1",
        seed=manifest["seed"],
    )
    result = score_prediction(
        reference=reference,
        metadata=metadata,
        process_payload=reference.process.model_dump(mode="json"),
        blueprint_payload=reference.blueprint.model_dump(mode="json"),
        facts=copy.deepcopy(reference.facts),
        sql_execution=ExecutionScore(available=True, success=True),
        conformance=ConformanceScore(available=True, checked=True, passed=True),
    )

    assert result.metadata.scorer_version == "1.0.0-rc1"
    assert result.blueprint_aggregate.macro_f1 == 1.0
    assert result.extracted_fact_aggregate.macro_f1 == 1.0


def test_v2_provider_free_reference_smoke_is_maximal(tmp_path: Path) -> None:
    result = run_reference_smoke_v2(tmp_path / "v2-smoke")

    assert result.run_success
    assert result.metadata.total_tokens == 0
    assert result.metadata.benchmark_data_version == "1.0-rc1"
    assert result.metadata.scorer_protocol_version == "2.0-rc1"
    assert result.schema_grounding.checked
    assert result.event_identity_alignment.semantic_event_identity_score.f1 == 1.0
    assert result.extracted_fact_aggregate.macro_f1 == 1.0
    assert result.ocel_2_conformance.passed


def test_reviewed_selection_repair_on_uses_bounded_deterministic_loop(
    reference: ReferenceBundle,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    class StaticBlueprintAgent:
        def __init__(self, *_args, **_kwargs) -> None:
            self.last_trace = None

        def run(self, *_args, **_kwargs):
            return reference.blueprint

    monkeypatch.setattr(harness_module, "BlueprintAgent", StaticBlueprintAgent)
    monkeypatch.setattr(
        harness_module,
        "create_llm_provider",
        lambda *_args, **_kwargs: MockProvider(),
    )
    config = load_config(
        Path(__file__).resolve().parents[2] / "configs" / "evaluation-pilot.yaml"
    )
    run_dir = tmp_path / "reviewed-repair-on"

    fallback = harness_module._run_conditional_agent3(
        run_dir,
        config,
        sample_limit=3,
        enable_blueprint_repair=True,
    )

    assert fallback is False
    history = json.loads(
        (run_dir / "repair_history.json").read_text(encoding="utf-8")
    )
    assert len(history["attempts"]) <= config.workflow.max_repair_attempts
    assert (run_dir / "original_extraction_blueprint.json").is_file()
    assert (run_dir / "final_extraction_blueprint.json").is_file()
    assert (run_dir / "ocel" / "ocel2.sqlite").is_file()
    traces_path = run_dir / "agent_traces.json"
    if traces_path.is_file():
        traces = json.loads(traces_path.read_text(encoding="utf-8"))
        assert all(not trace["llm_call_attempted"] for trace in traces)


def test_v2_plan_freezes_four_cells_and_dataset_roles() -> None:
    plan = yaml.safe_load(
        (BENCHMARK_ROOT / "evaluation_plan_v2.yaml").read_text(encoding="utf-8")
    )

    assert plan["benchmark_data_version"] == "1.0-rc1"
    assert plan["reference_version"] == "1.0-rc1"
    assert plan["scorer_protocol_version"] == "2.0-rc1"
    assert plan["minimum_repetitions_per_cell"] == 5
    assert [condition["name"] for condition in plan["conditions"]] == [
        "reviewed-selection-repair-off",
        "reviewed-selection-repair-on",
        "end-to-end-repair-off",
        "end-to-end-repair-on",
    ]
    assert all(
        condition["repetitions"] >= 5 for condition in plan["conditions"]
    )
    assert plan["dataset_roles"] == {
        "pilot_order_to_cash": "development_benchmark",
        "venue_operations_relational": "development_regression",
        "future_benchmark": "held_out_after_policy_freeze",
    }
