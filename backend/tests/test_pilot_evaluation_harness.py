from __future__ import annotations

import copy
import csv
import json
from datetime import UTC, datetime
from pathlib import Path

import experiments.benchmarks.pilot_order_to_cash.harness as harness_module
import pytest
from experiments.benchmarks.pilot_order_to_cash.harness import (
    EvaluationRunConfig,
    run_reference_smoke,
)
from experiments.benchmarks.pilot_order_to_cash.scoring import (
    FACT_COMPONENTS,
    REFERENCE_ROOT,
    ConformanceScore,
    EvaluationMetadata,
    ExecutionScore,
    ReferenceBundle,
    score_prediction,
    write_evaluation_reports,
)
from pydantic import ValidationError

from app.config import load_config
from app.domain.models import AgentStepTrace, WorkflowRunState


@pytest.fixture(scope="module")
def reference() -> ReferenceBundle:
    return ReferenceBundle.load()


def _metadata(reference: ReferenceBundle) -> EvaluationMetadata:
    manifest = reference.manifest
    return EvaluationMetadata(
        evaluation_id="unit-test",
        run_id="unit-test-r01",
        condition="offline-test",
        repetition=1,
        dataset_id="pilot_order_to_cash",
        dataset_version=manifest["scenario_version"],
        reference_version=manifest["specification_version"],
        reference_review_state=manifest["reference_review_state"],
        scorer_version="1.0.0-rc1",
        seed=manifest["seed"],
    )


def _score(
    reference: ReferenceBundle,
    *,
    process: dict | None = None,
    blueprint: dict | None = None,
    facts: dict | None = None,
):
    return score_prediction(
        reference=reference,
        metadata=_metadata(reference),
        process_payload=(
            reference.process.model_dump(mode="json") if process is None else process
        ),
        blueprint_payload=(
            reference.blueprint.model_dump(mode="json")
            if blueprint is None
            else blueprint
        ),
        facts=copy.deepcopy(reference.facts) if facts is None else facts,
        sql_execution=ExecutionScore(available=True, success=True),
        conformance=ConformanceScore(
            available=True,
            checked=True,
            passed=True,
            importer="pm4py.read_ocel2_sqlite",
            importer_version="2.7.22",
        ),
    )


def test_perfect_reference_reaches_every_applicable_maximum(
    reference: ReferenceBundle,
) -> None:
    result = _score(reference)

    assert result.run_success
    assert result.process_selection.exact_match
    assert result.blueprint_aggregate.macro_f1 == 1.0
    assert result.blueprint_aggregate.micro.f1 == 1.0
    assert result.blueprint_aggregate.exact_match
    assert result.extracted_fact_aggregate.macro_f1 == 1.0
    assert result.extracted_fact_aggregate.micro.f1 == 1.0
    assert result.extracted_fact_aggregate.exact_match
    assert result.structural_blueprint_validity.typed_contract_valid


def test_order_and_frozen_aliases_do_not_change_score(
    reference: ReferenceBundle,
) -> None:
    blueprint = reference.blueprint.model_dump(mode="json")
    for field in (
        "object_mappings",
        "event_mappings",
        "event_to_object_mappings",
        "object_to_object_mappings",
        "attribute_mappings",
        "join_paths",
    ):
        blueprint[field].reverse()
    for mapping in blueprint["object_mappings"]:
        if mapping["object_type"] == "OrderItem":
            mapping["object_type"] = "Order Item"
    for mapping in blueprint["event_to_object_mappings"]:
        if mapping["object_type"] == "OrderItem":
            mapping["object_type"] = "Order Item"
    for mapping in blueprint["object_to_object_mappings"]:
        if mapping["source_object_type"] == "OrderItem":
            mapping["source_object_type"] = "Order Item"
        if mapping["target_object_type"] == "OrderItem":
            mapping["target_object_type"] = "Order Item"
    for mapping in blueprint["attribute_mappings"]:
        if mapping["target_type"] == "OrderItem":
            mapping["target_type"] = "Order Item"
    facts = copy.deepcopy(reference.facts)
    for category in FACT_COMPONENTS:
        facts[category].reverse()
    for row in facts["objects"] + facts["object_attributes"]:
        if row["object_type"] == "OrderItem":
            row["object_type"] = "order_item"

    result = _score(reference, blueprint=blueprint, facts=facts)

    assert result.blueprint_aggregate.exact_match
    assert result.extracted_fact_aggregate.exact_match


def test_removed_and_added_blueprint_mappings_are_fn_and_fp(
    reference: ReferenceBundle,
) -> None:
    removed = reference.blueprint.model_dump(mode="json")
    removed["attribute_mappings"].pop()
    missing_result = _score(reference, blueprint=removed)
    assert missing_result.blueprint_components["event_attributes"].false_negatives == 1
    assert missing_result.blueprint_components["event_attributes"].recall < 1.0

    added = reference.blueprint.model_dump(mode="json")
    added["filters"].append("orders.total_amount > 0")
    extra_result = _score(reference, blueprint=added)
    filters = extra_result.blueprint_components["filters"]
    assert filters.false_positives == 1
    assert filters.precision == 0.0
    assert filters.recall is None
    assert filters.f1 == 0.0
    assert filters.applicable_to_macro
    assert extra_result.blueprint_aggregate.macro_f1 < 1.0
    assert extra_result.blueprint_aggregate.micro.precision < 1.0


def test_reference_empty_prediction_only_uncertainty_lowers_macro_f1(
    reference: ReferenceBundle,
) -> None:
    blueprint = reference.blueprint.model_dump(mode="json")
    blueprint["uncertainties"].append("Payment ownership needs review")

    result = _score(reference, blueprint=blueprint)
    uncertainties = result.blueprint_components["uncertainties"]

    assert uncertainties.false_positives == 1
    assert uncertainties.precision == 0.0
    assert uncertainties.recall is None
    assert uncertainties.f1 == 0.0
    assert uncertainties.applicable_to_macro
    assert result.blueprint_aggregate.macro_f1 < 1.0


def test_both_empty_component_is_exact_and_excluded_from_macro(
    reference: ReferenceBundle,
) -> None:
    result = _score(reference)
    filters = result.blueprint_components["filters"]

    assert filters.reference_count == 0
    assert filters.prediction_count == 0
    assert filters.precision is None
    assert filters.recall is None
    assert filters.f1 is None
    assert filters.exact_match
    assert not filters.applicable_to_macro


@pytest.mark.parametrize(
    ("mutation", "component"),
    [
        ("qualifier", "event_to_object_mappings"),
        ("reverse_o2o", "object_to_object_mappings"),
        ("timestamp", "event_mappings"),
    ],
)
def test_relation_and_timestamp_mutations_produce_fp_and_fn(
    reference: ReferenceBundle,
    mutation: str,
    component: str,
) -> None:
    blueprint = reference.blueprint.model_dump(mode="json")
    if mutation == "qualifier":
        blueprint["event_to_object_mappings"][0]["qualifier"] = "wrong"
    elif mutation == "timestamp":
        blueprint["event_mappings"][0]["timestamp_expression"] = (
            "orders.confirmed_at"
        )
    else:
        mapping = blueprint["object_to_object_mappings"][0]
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

    score = _score(reference, blueprint=blueprint).blueprint_components[component]

    assert score.false_positives == 1
    assert score.false_negatives == 1


def test_website_scope_extra_is_not_semantically_ignored(
    reference: ReferenceBundle,
) -> None:
    blueprint = reference.blueprint.model_dump(mode="json")
    blueprint["object_mappings"].append(
        {
            "object_type": "WebsiteSession",
            "source_table": "website_sessions",
            "object_id_expression": "website_sessions.session_id",
            "object_role": "context",
            "expected_lifecycle_coverage": ["Website Visit"],
        }
    )
    blueprint["event_mappings"].append(
        {
            "event_type": "Website Visit",
            "activity_label": "Website Visit",
            "source_table": "website_sessions",
            "event_id_expression": "website_sessions.session_id",
            "timestamp_expression": "website_sessions.started_at",
        }
    )
    blueprint["event_to_object_mappings"].append(
        {
            "event_type": "Website Visit",
            "object_type": "WebsiteSession",
            "object_id_expression": "website_sessions.session_id",
            "qualifier": "session",
        }
    )

    result = _score(reference, blueprint=blueprint)

    assert result.blueprint_components["object_mappings"].false_positives == 1
    assert result.blueprint_components["event_mappings"].false_positives == 1
    assert (
        result.blueprint_components["event_to_object_mappings"].false_positives
        == 1
    )


def test_fact_multiset_counts_removal_extra_qualifier_timestamp_and_duplicate(
    reference: ReferenceBundle,
) -> None:
    facts = copy.deepcopy(reference.facts)
    facts["objects"].pop()
    facts["events"][0]["timestamp"] = "2020-01-01T00:00:00Z"
    facts["e2o"][0]["qualifier"] = "wrong"
    reversed_o2o = copy.deepcopy(facts["o2o"][0])
    reversed_o2o["source_object_id"], reversed_o2o["target_object_id"] = (
        reversed_o2o["target_object_id"],
        reversed_o2o["source_object_id"],
    )
    facts["o2o"][0] = reversed_o2o
    facts["events"].append(copy.deepcopy(facts["events"][1]))

    result = _score(reference, facts=facts)

    assert result.extracted_fact_components["objects"].false_negatives == 1
    assert result.extracted_fact_components["events"].false_positives == 2
    assert result.extracted_fact_components["events"].false_negatives == 1
    assert result.extracted_fact_components["events"].duplicate_predictions == 1
    assert result.extracted_fact_components["e2o"].false_positives == 1
    assert result.extracted_fact_components["e2o"].false_negatives == 1
    assert result.extracted_fact_components["o2o"].false_positives == 1
    assert result.extracted_fact_components["o2o"].false_negatives == 1


def test_structurally_invalid_blueprint_is_retained_with_required_zeroes(
    reference: ReferenceBundle,
) -> None:
    blueprint = reference.blueprint.model_dump(mode="json")
    blueprint["event_to_object_mappings"][0]["object_type"] = "Unknown"

    result = _score(reference, blueprint=blueprint)

    assert not result.run_success
    assert not result.structural_blueprint_validity.typed_contract_valid
    assert result.failure_stage == "agent_3_blueprint"
    for component in (
        "object_mappings",
        "event_mappings",
        "event_to_object_mappings",
        "object_to_object_mappings",
        "event_attributes",
        "object_attributes",
        "join_paths",
        "assumptions",
    ):
        assert result.blueprint_components[component].f1 == 0.0


def test_schema_validation_and_duplicate_mapping_are_explicit(
    reference: ReferenceBundle,
) -> None:
    blueprint = reference.blueprint.model_dump(mode="json")
    blueprint["event_to_object_mappings"].append(
        copy.deepcopy(blueprint["event_to_object_mappings"][0])
    )
    result = score_prediction(
        reference=reference,
        metadata=_metadata(reference),
        process_payload=reference.process.model_dump(mode="json"),
        blueprint_payload=blueprint,
        facts=copy.deepcopy(reference.facts),
        validation_payload={
            "blueprint_consistency_validation": [
                {
                    "issue_id": "invalid-source",
                    "code": "invalid_source_column",
                    "severity": "error",
                    "blocking": True,
                }
            ]
        },
        sql_execution=ExecutionScore(available=True, success=True),
        conformance=ConformanceScore(
            available=True,
            checked=True,
            passed=True,
        ),
    )

    e2o = result.blueprint_components["event_to_object_mappings"]
    assert e2o.exact_match
    assert e2o.duplicate_predictions == 1
    assert result.structural_blueprint_validity.schema_consistency_checked
    assert result.structural_blueprint_validity.schema_consistency_valid is False
    assert result.failure_stage == "agent_3_blueprint"
    assert not result.run_success


def test_process_reciprocal_rank_uses_preserved_candidate_order(
    reference: ReferenceBundle,
) -> None:
    process = reference.process.model_dump(mode="json")
    process["selected_process_name"] = "Shipment Handling"
    process["selected_candidate"]["name"] = "Shipment Handling"
    candidates = {
        "candidates": [
            {"name": "Shipment Handling"},
            {"name": reference.process.selected_process_name},
        ]
    }

    result = score_prediction(
        reference=reference,
        metadata=_metadata(reference),
        process_payload=process,
        candidates_payload=candidates,
        blueprint_payload=reference.blueprint.model_dump(mode="json"),
        facts=copy.deepcopy(reference.facts),
        sql_execution=ExecutionScore(available=True, success=True),
        conformance=ConformanceScore(
            available=True,
            checked=True,
            passed=True,
        ),
    )

    assert not result.process_selection.selected_process_correct
    assert result.process_selection.reciprocal_rank == 0.5


def test_missing_artifacts_are_explicit_zero_results(
    reference: ReferenceBundle,
) -> None:
    result = score_prediction(
        reference=reference,
        metadata=_metadata(reference),
        process_payload=None,
        blueprint_payload=None,
        facts=None,
    )

    assert not result.run_success
    assert result.failure_stage == "agent_3_blueprint"
    assert not result.process_selection.artifact_available
    assert not result.artifact_availability["extracted_facts"]
    assert result.extracted_fact_aggregate.micro.f1 == 0.0
    assert all(
        score.f1 == 0.0 for score in result.extracted_fact_components.values()
    )


def test_fact_score_is_independent_of_sql_text(reference: ReferenceBundle) -> None:
    first = _score(reference)
    second = _score(reference)

    assert first.extracted_fact_components == second.extracted_fact_components
    assert first.extracted_fact_aggregate.exact_match


def test_reports_are_machine_readable_and_tabular(
    reference: ReferenceBundle,
    tmp_path: Path,
) -> None:
    result = _score(reference)
    detail, summary = write_evaluation_reports([result], tmp_path)

    payload = json.loads(detail.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "pilot-evaluation-report-v1"
    assert payload["runs"][0]["metadata"]["reference_version"] == "1.0-rc1"
    assert payload["aggregates"]["all_runs"]["run_count"] == 1
    assert payload["aggregates"]["all_runs"]["blueprint_macro_f1_mean"] == 1.0
    assert (
        payload["aggregates"]["all_runs"]["blueprint_pooled_micro"]["f1"]
        == 1.0
    )
    with summary.open(encoding="utf-8", newline="") as handle:
        row = next(csv.DictReader(handle))
    assert row["blueprint_macro_f1"] == "1.0"
    assert row["fact_micro_f1"] == "1.0"


def test_real_llm_execution_is_never_enabled_by_default(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="allow-real-llm"):
        EvaluationRunConfig(
            condition="conditional-agent3",
            output_root=tmp_path,
        )


def test_pilot_run_configuration_uses_three_sample_rows() -> None:
    config = EvaluationRunConfig(
        condition="conditional-agent3",
        allow_real_llm=True,
    )

    assert config.sample_limit == 3


def test_pilot_model_configuration_is_explicit_and_secret_free() -> None:
    path = Path(__file__).resolve().parents[2] / "configs" / "evaluation-pilot.yaml"
    config = load_config(path)
    raw = path.read_text(encoding="utf-8").casefold()

    assert config.agents.agent_1.mode == "llm"
    assert config.agents.agent_3.mode == "llm"
    assert config.llm.request_timeout_seconds == 900
    assert config.llm.max_retries == 0
    assert config.workflow.human_in_the_loop is True
    assert not config.workflow.enable_candidate_repair
    assert not config.workflow.enable_repair
    assert not config.workflow.enable_post_sql_repair
    assert "api_key" not in raw
    assert "xai-" not in raw


def test_references_are_loaded_only_after_workflow_returns(
    reference: ReferenceBundle,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    order: list[str] = []

    def fake_run(runs_root: Path, run_id: str, config: object) -> None:
        del config
        order.append("workflow")
        (runs_root / run_id).mkdir(parents=True)

    def load_reference(cls: type[ReferenceBundle]) -> ReferenceBundle:
        del cls
        order.append("reference")
        return reference

    monkeypatch.setattr(harness_module, "_run_end_to_end", fake_run)
    monkeypatch.setattr(
        harness_module,
        "_validate_intended_llm_modes",
        lambda condition, app_config: None,
    )
    monkeypatch.setattr(ReferenceBundle, "load", classmethod(load_reference))
    harness_module.run_evaluation(
        EvaluationRunConfig(
            evaluation_id="isolation-test",
            condition="end-to-end",
            repetitions=1,
            output_root=tmp_path / "evaluation",
            allow_real_llm=True,
        )
    )

    assert order == ["workflow", "reference"]


def test_intended_llm_fallback_is_retained_as_unsuccessful(
    reference: ReferenceBundle,
) -> None:
    now = datetime.now(UTC)
    trace = AgentStepTrace(
        step_name="agent_3_blueprint",
        agent_name="agent_3_blueprint",
        provider="xai",
        model="test-model",
        prompt_template_path="prompts/agent_3_blueprint.md",
        rendered_prompt="test",
        execution_mode="fallback",
        output_source="fallback_generator",
        fallback_used=True,
        started_at=now,
        finished_at=now,
        duration_ms=0.0,
    )
    state = WorkflowRunState(
        run_id="fallback-run",
        dataset_id="pilot_order_to_cash",
        config={"agent_3": {"mode": "llm"}},
        current_step="completed",
        status="completed",
        max_repair_iterations=0,
        agent_traces=[trace],
    )

    result = score_prediction(
        reference=reference,
        metadata=_metadata(reference),
        process_payload=reference.process.model_dump(mode="json"),
        blueprint_payload=reference.blueprint.model_dump(mode="json"),
        facts=copy.deepcopy(reference.facts),
        workflow_state=state,
        sql_execution=ExecutionScore(available=True, success=True),
        conformance=ConformanceScore(
            available=True,
            checked=True,
            passed=True,
        ),
    )

    assert result.intended_llm_fallback_detected
    assert not result.run_success
    assert result.failure_stage == "llm_execution"


def test_reference_version_remains_release_candidate(
    reference: ReferenceBundle,
) -> None:
    assert reference.manifest["specification_version"] == "1.0-rc1"
    assert reference.manifest["reference_review_state"] == (
        "pending_human_semantic_review"
    )
    alternatives = (REFERENCE_ROOT / "accepted_alternatives.yaml").read_text(
        encoding="utf-8"
    )
    assert "version: 1.0-rc1" in alternatives


def test_provider_free_reference_smoke_is_maximal(tmp_path: Path) -> None:
    result = run_reference_smoke(tmp_path / "smoke")

    assert result.run_success
    assert result.metadata.total_tokens == 0
    assert result.metadata.model_configuration["agent_4"]["provider"] is None
    assert result.blueprint_aggregate.macro_f1 == 1.0
    assert result.extracted_fact_aggregate.macro_f1 == 1.0
    assert result.ocel_2_conformance.passed
