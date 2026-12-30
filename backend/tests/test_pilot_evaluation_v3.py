from __future__ import annotations

import copy
import csv
import json
import socket
from pathlib import Path

import pytest
import yaml
from experiments.benchmarks.pilot_order_to_cash.harness import (
    run_reference_smoke_v3,
)
from experiments.benchmarks.pilot_order_to_cash.scoring import (
    ConformanceScore,
    ExecutionScore,
    ReferenceBundle,
)
from experiments.benchmarks.pilot_order_to_cash.scoring_v3 import (
    EvaluationMetadataV3,
    _reference_instance_records,
    load_semantic_registry,
    repair_outcome_metrics,
    score_prediction_v3,
    write_evaluation_reports_v3,
)

from app.domain.models import RepairAttempt


@pytest.fixture(scope="module")
def reference() -> ReferenceBundle:
    return ReferenceBundle.load()


def _metadata(reference: ReferenceBundle) -> EvaluationMetadataV3:
    registry = load_semantic_registry()
    manifest = reference.manifest
    return EvaluationMetadataV3(
        evaluation_id="v3-unit-test",
        run_id="v3-unit-test-r01",
        condition="offline-test",
        repetition=1,
        dataset_id="pilot_order_to_cash",
        dataset_version=manifest["scenario_version"],
        benchmark_data_version=manifest["scenario_version"],
        reference_version=manifest["specification_version"],
        reference_review_state=manifest["reference_review_state"],
        scorer_version="3.0.1-rc1",
        scorer_protocol_version="3.0-rc1",
        semantic_registry_id=registry.registry_id,
        semantic_registry_version=registry.registry_version,
        semantic_registry_digest=registry.digest(),
        alignment_config_version="evidence-bijection-v2",
        seed=manifest["seed"],
    )


def _identity_rows(reference: ReferenceBundle, category: str) -> list[dict]:
    id_field = "event_id" if category == "events" else "object_id"
    return [
        {
            id_field: item.instance_id,
            "source_table": item.source_table,
            "source_pk": item.source_key,
            "timestamp": item.timestamp,
        }
        for item in _reference_instance_records(reference, category)
    ]


def _score(
    reference: ReferenceBundle,
    *,
    process: dict | None = None,
    blueprint: dict | None = None,
    facts: dict | None = None,
    event_rows: list[dict] | None = None,
    object_rows: list[dict] | None = None,
    repairs: list[dict] | None = None,
):
    return score_prediction_v3(
        reference=reference,
        registry=load_semantic_registry(),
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
        event_identity_rows=(
            _identity_rows(reference, "events") if event_rows is None else event_rows
        ),
        object_identity_rows=(
            _identity_rows(reference, "objects") if object_rows is None else object_rows
        ),
        sql_execution=ExecutionScore(available=True, success=True),
        conformance=ConformanceScore(
            available=True,
            checked=True,
            passed=True,
            importer="pm4py.read_ocel2_sqlite",
            importer_version="2.7.22",
        ),
        repair_history_payload={"attempts": repairs or []},
    )


def _rename_types(
    blueprint: dict,
    facts: dict,
    event_names: dict[str, str],
    object_names: dict[str, str],
) -> None:
    for item in blueprint["event_mappings"]:
        item["event_type"] = event_names[item["event_type"]]
        item["activity_label"] = item["event_type"]
    for item in blueprint["object_mappings"]:
        item["object_type"] = object_names[item["object_type"]]
        item["expected_lifecycle_coverage"] = [
            event_names.get(name, name)
            for name in item.get("expected_lifecycle_coverage", [])
        ]
    for item in blueprint["event_to_object_mappings"]:
        item["event_type"] = event_names[item["event_type"]]
        item["object_type"] = object_names[item["object_type"]]
    for item in blueprint["object_to_object_mappings"]:
        item["source_object_type"] = object_names[item["source_object_type"]]
        item["target_object_type"] = object_names[item["target_object_type"]]
    for item in blueprint["attribute_mappings"]:
        names = event_names if item["target_scope"] == "event" else object_names
        item["target_type"] = names[item["target_type"]]
    for row in facts["events"]:
        row["event_type"] = event_names[row["event_type"]]
    for row in facts["objects"]:
        row["object_type"] = object_names[row["object_type"]]
    for component in ("event_attributes",):
        for row in facts[component]:
            row["event_type"] = event_names[row["event_type"]]
    for component in ("object_attributes",):
        for row in facts[component]:
            row["object_type"] = object_names[row["object_type"]]


def test_v3_reference_reaches_all_corresponding_maxima(
    reference: ReferenceBundle,
) -> None:
    result = _score(reference)

    assert result.run_success
    assert result.metadata.scorer_protocol_version == "3.0-rc1"
    assert result.metadata.semantic_registry_version == "1.0-rc1"
    assert result.metadata.scorer_version == "3.0.1-rc1"
    assert result.metadata.alignment_config_version == "evidence-bijection-v2"
    assert result.primary_semantic.process_selection.f1 == 1.0
    assert result.primary_semantic.blueprint.macro_f1 == 1.0
    assert result.primary_semantic.extracted_facts.macro_f1 == 1.0
    assert result.canonical_blueprint_diagnostics.macro_f1 == 1.0
    assert result.canonical_fact_diagnostics.macro_f1 == 1.0
    assert result.exact_blueprint_diagnostics.macro_f1 == 1.0
    assert result.exact_fact_diagnostics.macro_f1 == 1.0
    non_maximal = {
        f"{name}.{level}": score.f1
        for name, component in result.component_scores.items()
        for level, score in (
            ("semantic", component.semantic),
            ("canonical", component.canonical),
            ("exact", component.exact),
        )
        if score is not None and score.f1 not in {1.0, None}
    }
    assert non_maximal == {}
    assert "overall_score" not in result.model_dump(mode="json")


def test_fully_renamed_types_keep_semantic_but_not_exact_credit(
    reference: ReferenceBundle,
) -> None:
    blueprint = reference.blueprint.model_dump(mode="json")
    facts = copy.deepcopy(reference.facts)
    event_names = {
        name: f"Activity_{index}"
        for index, name in enumerate(
            (item["event_type"] for item in blueprint["event_mappings"]), start=1
        )
    }
    object_names = {
        name: f"Entity_{index}"
        for index, name in enumerate(
            (item["object_type"] for item in blueprint["object_mappings"]), start=1
        )
    }
    _rename_types(blueprint, facts, event_names, object_names)

    result = _score(reference, blueprint=blueprint, facts=facts)

    assert result.component_scores["facts.event_types"].semantic.f1 == 1.0
    assert result.component_scores["facts.object_types"].semantic.f1 == 1.0
    assert result.component_scores["facts.event_types"].exact.f1 < 1.0
    assert result.component_scores["facts.object_types"].exact.f1 < 1.0
    assert result.primary_semantic.extracted_facts.macro_f1 == 1.0


def test_alternative_event_id_serialization_changes_only_exact_id_metric(
    reference: ReferenceBundle,
) -> None:
    facts = copy.deepcopy(reference.facts)
    mapping = {
        row["event_id"]: f"serialized::{index:03d}"
        for index, row in enumerate(facts["events"], start=1)
    }
    for row in facts["events"]:
        row["event_id"] = mapping[row["event_id"]]
    for component in ("e2o", "event_attributes"):
        for row in facts[component]:
            row["event_id"] = mapping[row["event_id"]]
    event_rows = _identity_rows(reference, "events")
    for row in event_rows:
        row["event_id"] = mapping[row["event_id"]]

    result = _score(reference, facts=facts, event_rows=event_rows)

    event_score = result.component_scores["facts.event_instances"]
    assert event_score.semantic.f1 == 1.0
    assert event_score.canonical.f1 == 1.0
    assert event_score.exact.f1 < 1.0
    assert result.component_scores["facts.e2o"].semantic.f1 == 1.0


def test_wrong_event_timestamp_loses_semantic_instance_credit(
    reference: ReferenceBundle,
) -> None:
    facts = copy.deepcopy(reference.facts)
    event_rows = _identity_rows(reference, "events")
    event_id = facts["events"][0]["event_id"]
    facts["events"][0]["timestamp"] = "2099-01-01T00:00:00Z"
    next(row for row in event_rows if row["event_id"] == event_id)["timestamp"] = (
        "2099-01-01T00:00:00Z"
    )

    result = _score(reference, facts=facts, event_rows=event_rows)

    assert result.component_scores["facts.event_instances"].semantic.f1 < 1.0


def test_process_display_label_is_not_substituted_for_scope_semantics(
    reference: ReferenceBundle,
) -> None:
    process = reference.process.model_dump(mode="json")
    process["selected_process_name"] = "Commercial fulfilment lifecycle"
    process["selected_candidate"]["name"] = "Commercial fulfilment lifecycle"
    process["selected_candidate"].pop("candidate_id", None)
    process["selected_candidate"].pop("process_scope_signature", None)
    process.pop("selected_candidate_id", None)

    result = _score(reference, process=process)

    assert result.component_scores["process_selection"].semantic.f1 == 1.0
    assert result.component_scores["process_label"].semantic.f1 == 0.0
    assert result.component_scores["process_label"].exact.f1 == 0.0


def test_attribute_rename_uses_owner_lineage_and_values(
    reference: ReferenceBundle,
) -> None:
    blueprint = reference.blueprint.model_dump(mode="json")
    facts = copy.deepcopy(reference.facts)
    target = next(
        item
        for item in blueprint["attribute_mappings"]
        if item["target_type"] == "Order" and item["attribute_name"] == "currency"
    )
    target["attribute_name"] = "monetary_unit"
    for row in facts["object_attributes"]:
        if row["object_type"] == "Order" and row["attribute_name"] == "currency":
            row["attribute_name"] = "monetary_unit"

    result = _score(reference, blueprint=blueprint, facts=facts)

    assert result.component_scores["facts.object_attributes"].semantic.f1 == 1.0
    assert result.component_scores["facts.object_attributes"].exact.f1 < 1.0
    assert (
        result.alignment_audit.object_attributes.mapping["Order\x1fmonetary_unit"]
        == "Order\x1fcurrency"
    )


def test_e2o_roles_are_semantic_and_extra_edges_remain_false_positives(
    reference: ReferenceBundle,
) -> None:
    facts = copy.deepcopy(reference.facts)
    aliases = {
        "customer": "client",
        "order": "sales order",
        "order item": "line item",
        "shipment": "delivery",
        "invoice": "billing document",
        "payment": "incoming payment",
    }
    for row in facts["e2o"]:
        row["qualifier"] = aliases[row["qualifier"]]

    alias_result = _score(reference, facts=facts)
    assert alias_result.component_scores["facts.e2o"].semantic.f1 == 1.0
    assert alias_result.component_scores["facts.e2o"].canonical.f1 == 1.0
    assert alias_result.component_scores["facts.e2o"].exact.f1 < 1.0

    wrong_role = copy.deepcopy(reference.facts)
    wrong_role["e2o"][0]["qualifier"] = "loosely associated with"
    wrong_role_result = _score(reference, facts=wrong_role)
    assert (
        wrong_role_result.component_scores["facts.e2o_endpoint_pairs"].semantic.f1
        == 1.0
    )
    assert wrong_role_result.component_scores["facts.e2o"].semantic.f1 < 1.0

    facts["e2o"].append(copy.deepcopy(facts["e2o"][0]))
    extra_result = _score(reference, facts=facts)
    assert extra_result.component_scores["facts.e2o"].semantic.false_positives == 1
    assert (
        extra_result.component_scores["facts.e2o"].semantic.precision
        < alias_result.component_scores["facts.e2o"].semantic.precision
    )


def test_registered_and_unregistered_inverse_o2o_are_separate(
    reference: ReferenceBundle,
) -> None:
    registered = copy.deepcopy(reference.facts)
    for row in registered["o2o"]:
        if row["qualifier"] == "settled by":
            row["source_object_id"], row["target_object_id"] = (
                row["target_object_id"],
                row["source_object_id"],
            )
            row["qualifier"] = "settles"
    registered_result = _score(reference, facts=registered)
    assert registered_result.component_scores["facts.o2o"].semantic.f1 == 1.0
    assert registered_result.component_scores["facts.o2o"].canonical.f1 == 1.0
    assert registered_result.component_scores["facts.o2o"].exact.f1 < 1.0

    unregistered = copy.deepcopy(reference.facts)
    for row in unregistered["o2o"]:
        if row["qualifier"] == "settled by":
            row["source_object_id"], row["target_object_id"] = (
                row["target_object_id"],
                row["source_object_id"],
            )
            row["qualifier"] = "clears debt for"
    unregistered_result = _score(reference, facts=unregistered)
    assert (
        unregistered_result.component_scores["facts.o2o_endpoint_pairs"].semantic.f1
        == 1.0
    )
    assert unregistered_result.component_scores["facts.o2o"].semantic.f1 < 1.0
    assert unregistered_result.component_scores["facts.o2o"].canonical.f1 < 1.0


def test_join_topology_is_semantic_while_path_serialization_is_exact(
    reference: ReferenceBundle,
) -> None:
    blueprint = reference.blueprint.model_dump(mode="json")
    rename = {
        item["name"]: f"path_{index}"
        for index, item in enumerate(blueprint["join_paths"], 1)
    }
    for item in blueprint["join_paths"]:
        item["name"] = rename[item["name"]]
    for component in ("event_to_object_mappings", "object_to_object_mappings"):
        for item in blueprint[component]:
            if item.get("join_path") in rename:
                item["join_path"] = rename[item["join_path"]]

    result = _score(reference, blueprint=blueprint)

    assert result.component_scores["blueprint.join_paths"].semantic.f1 == 1.0
    assert result.component_scores["blueprint.join_paths"].exact.f1 < 1.0


def test_exact_blueprint_aggregate_is_componentwise_not_all_or_nothing(
    reference: ReferenceBundle,
) -> None:
    blueprint = reference.blueprint.model_dump(mode="json")
    blueprint["object_mappings"][0]["object_id_expression"] = (
        f"({blueprint['object_mappings'][0]['object_id_expression']})"
    )

    result = _score(reference, blueprint=blueprint)
    changed = result.component_scores["blueprint.object_types"].exact
    unchanged = result.component_scores["blueprint.event_types"].exact

    assert changed is not None and 0.0 < changed.f1 < 1.0
    assert unchanged is not None and unchanged.f1 == 1.0
    assert result.exact_blueprint_diagnostics.macro_f1 is not None
    assert 0.0 < result.exact_blueprint_diagnostics.macro_f1 < 1.0


def test_zero_exact_blueprint_macro_requires_zero_matches_in_every_component(
    reference: ReferenceBundle,
) -> None:
    blueprint = reference.blueprint.model_dump(mode="json")
    for item in blueprint["object_mappings"]:
        item["object_id_expression"] = f"({item['object_id_expression']})"
    for item in blueprint["event_mappings"]:
        item["event_id_expression"] = f"({item['event_id_expression']})"
    for item in blueprint["event_to_object_mappings"]:
        item["object_id_expression"] = f"({item['object_id_expression']})"
    for item in blueprint["object_to_object_mappings"]:
        item["source_object_id_expression"] = (
            f"({item['source_object_id_expression']})"
        )
    for item in blueprint["attribute_mappings"]:
        item["source_expression"] = f"({item['source_expression']})"
    renamed_paths = {
        item["name"]: f"strict_exact_path_{index}"
        for index, item in enumerate(blueprint["join_paths"], 1)
    }
    for item in blueprint["join_paths"]:
        item["name"] = renamed_paths[item["name"]]
    for component in ("event_to_object_mappings", "object_to_object_mappings"):
        for item in blueprint[component]:
            if item.get("join_path") in renamed_paths:
                item["join_path"] = renamed_paths[item["join_path"]]
    blueprint["assumptions"] = [
        "Alternative strict-exact diagnostic assumption one.",
        "Alternative strict-exact diagnostic assumption two.",
    ]
    blueprint["uncertainties"] = [
        "Prediction-only strict-exact diagnostic uncertainty."
    ]

    result = _score(reference, blueprint=blueprint)
    exact_components = {
        name: component.exact
        for name, component in result.component_scores.items()
        if name.startswith("blueprint.") and component.exact is not None
    }

    assert "blueprint.filters" in exact_components
    assert exact_components["blueprint.filters"].applicable_to_macro is False
    assert all(
        score.f1 == 0.0
        for name, score in exact_components.items()
        if name != "blueprint.filters"
    )
    assert result.exact_blueprint_diagnostics.macro_f1 == 0.0
    assert result.exact_blueprint_diagnostics.micro.f1 == 0.0
    assert result.primary_semantic.blueprint.macro_f1 == 1.0


def test_free_assumptions_are_exact_diagnostics_not_semantic_primary(
    reference: ReferenceBundle,
) -> None:
    blueprint = reference.blueprint.model_dump(mode="json")
    blueprint["assumptions"] = ["Equivalent prose with no registered concept."]

    result = _score(reference, blueprint=blueprint)
    dimension = result.component_scores["blueprint.assumptions"]

    assert dimension.semantic is None
    assert not dimension.included_in_primary_semantic
    assert dimension.exact.f1 < 1.0
    assert "free-text" in dimension.exclusion_reason


def test_removing_correct_fact_cannot_improve_recall(
    reference: ReferenceBundle,
) -> None:
    complete = _score(reference)
    facts = copy.deepcopy(reference.facts)
    facts["e2o"].pop()
    reduced = _score(reference, facts=facts)

    assert (
        reduced.component_scores["facts.e2o"].semantic.recall
        < complete.component_scores["facts.e2o"].semantic.recall
    )


def test_alignment_audit_and_reports_are_versioned_and_stably_sorted(
    reference: ReferenceBundle,
    tmp_path: Path,
) -> None:
    first = _score(
        reference,
        repairs=[
            {
                "repair_iteration": 1,
                "patch_applied": True,
                "trigger_issue_resolved": True,
                "quality_gate_passed": True,
                "stage_completed": False,
                "human_review_required": True,
            }
        ],
    )
    second = _score(
        reference,
        repairs=[
            {
                "repair_iteration": 1,
                "patch_applied": False,
                "trigger_issue_resolved": False,
                "quality_gate_passed": None,
                "stage_completed": False,
                "human_review_required": False,
            }
        ],
    )

    assert first.alignment_audit == second.alignment_audit
    assert first.alignment_audit.schema_version == "semantic-alignment-audit-v1"
    assert first.alignment_audit.registry_version == "1.0-rc1"
    assert first.alignment_audit.event_instances.decisions == sorted(
        first.alignment_audit.event_instances.decisions,
        key=lambda item: (
            item.status,
            item.prediction_id or "",
            item.reference_id or "",
            item.evidence_level,
            item.evidence_key,
        ),
    )
    detail, summary = write_evaluation_reports_v3([first, second], tmp_path)
    payload = json.loads(detail.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "pilot-evaluation-report-v3.0-rc1"
    assert payload["aggregates"]["all_runs"]["run_count"] == 2
    assert payload["aggregates"]["all_runs"]["patch_application_rate"] == 0.5
    assert payload["aggregates"]["all_runs"]["trigger_resolution_rate"] == 0.5
    assert payload["aggregates"]["all_runs"]["human_review_rate"] == 0.5
    assert "overall_score" not in payload
    with summary.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert all(row["semantic_fact_macro_f1"] == "1.0" for row in rows)
    assert all(row["canonical_fact_macro_f1"] == "1.0" for row in rows)
    assert all(row["semantic_e2o_endpoint_pair_f1"] == "1.0" for row in rows)


def test_repair_outcomes_distinguish_patch_review_and_technical_failure() -> None:
    metrics = repair_outcome_metrics(
        [
            {
                "repair_iteration": 1,
                "patch_applied": True,
                "trigger_issue_resolved": True,
                "quality_gate_passed": True,
                "stage_completed": False,
                "human_review_required": True,
                "success": False,
                "no_op": False,
            },
            {
                "repair_iteration": 2,
                "termination_reason": "operation_failed",
                "error_message": "invalid patch",
                "success": False,
                "no_op": True,
            },
        ]
    )

    assert metrics.patch_application_rate == 0.5
    assert metrics.trigger_resolution_rate == 1.0
    assert metrics.stage_completion_rate == 0.0
    assert metrics.human_review_rate == 0.5
    assert metrics.technical_failure_count == 1
    assert metrics.legacy_success_count == 0


def test_legacy_repair_attempt_remains_readable_with_derived_fields() -> None:
    attempt = RepairAttempt.model_validate(
        {
            "repair_iteration": 1,
            "issue_ids": ["issue-1"],
            "repair_target": "agent3_blueprint",
            "operations_applied": [{"operation": "replace_event_id_expression"}],
            "validation_passed_after_repair": True,
            "termination_reason": "human_review_required",
            "changes_made": ["changed expression"],
            "success": False,
        }
    )

    assert attempt.success is False
    assert attempt.patch_applied is True
    assert attempt.trigger_issue_resolved is True
    assert attempt.stage_completed is False
    assert attempt.human_review_required is True


def test_runtime_prompts_do_not_contain_reference_or_registry_payloads() -> None:
    root = Path(__file__).resolve().parents[2]
    for prompt_path in (root / "prompts").glob("*.md"):
        text = prompt_path.read_text(encoding="utf-8").casefold()
        assert "semantic_equivalence_registry.yaml" not in text
        assert "reference/facts" not in text
        assert "ground_truth.ocel" not in text
    for runtime_path in (root / "backend" / "app").rglob("*.py"):
        text = runtime_path.read_text(encoding="utf-8").casefold()
        assert "semantic_equivalence_registry" not in text
        assert "reference/facts" not in text


def test_frozen_v3_plan_separates_versions_and_prohibits_overall_score() -> None:
    root = Path(__file__).resolve().parents[2]
    plan_path = (
        root
        / "experiments"
        / "benchmarks"
        / "pilot_order_to_cash"
        / "evaluation_plan_v3.yaml"
    )
    plan = yaml.safe_load(plan_path.read_text(encoding="utf-8"))

    assert plan["benchmark_data_version"] == "1.0-rc1"
    assert plan["reference_version"] == "1.0-rc1"
    assert plan["scorer_protocol_version"] == "3.0-rc1"
    assert plan["semantic_registry_version"] == "1.0-rc1"
    assert plan["alignment_config_version"] == "evidence-bijection-v2"
    assert plan["overall_score"] == "prohibited"
    assert all(condition["repetitions"] >= 5 for condition in plan["conditions"])


def test_offline_scoring_does_not_open_network_connections(
    reference: ReferenceBundle,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def reject_network(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("evaluation must remain provider-free")

    monkeypatch.setattr(socket, "create_connection", reject_network)

    result = _score(reference)

    assert result.run_success
    assert result.metadata.total_tokens == 0


def test_v3_provider_free_reference_smoke_is_maximal(tmp_path: Path) -> None:
    result = run_reference_smoke_v3(tmp_path / "v3-smoke")

    assert result.run_success
    assert result.metadata.total_tokens == 0
    assert result.primary_semantic.blueprint.macro_f1 == 1.0
    assert result.primary_semantic.extracted_facts.macro_f1 == 1.0
    assert result.exact_blueprint_diagnostics.macro_f1 == 1.0
    assert result.exact_fact_diagnostics.macro_f1 == 1.0
    assert result.legacy_v2_diagnostics.ocel_2_conformance.passed
