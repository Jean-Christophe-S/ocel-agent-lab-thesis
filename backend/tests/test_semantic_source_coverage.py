import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.datasets.manager import DatasetManager
from app.domain.models import (
    AddAttributeMappingOperation,
    AttributeMapping,
    CoverageDecision,
    ExtractionBlueprint,
    RepairPlan,
)
from app.validation.blueprint_repair import apply_blueprint_repair_plan
from app.validation.hybrid_blueprint_repair import (
    validate_and_apply_hybrid_blueprint_plan,
)
from app.validation.repair_router import RepairRouter
from app.validation.semantic_coverage import coverage_issues, source_coverage


def fixture():
    schema = DatasetManager().inspect_schema("mock_order_to_cash")
    path = (
        Path(__file__).resolve().parents[2]
        / "datasets/mock_order_to_cash/ground_truth/extraction_blueprint.json"
    )
    blueprint = ExtractionBlueprint.model_validate(json.loads(path.read_text()))
    return schema, blueprint


def test_missing_attribute_is_distinct_from_reviewed_exclusion():
    schema, b = fixture()
    m = b.attribute_mappings[0]
    b.attribute_mappings = b.attribute_mappings[1:]
    item_id = "attribute:" + m.source_expression
    before = source_coverage(schema, b)
    assert (
        next(i for i in before["items"] if i["item_id"] == item_id)["status"]
        == "unresolved"
    )
    b.coverage_decisions = [
        CoverageDecision(
            item_id=item_id,
            disposition="excluded",
            rationale="Outside analysis question",
            evidence_references=["scope:review"],
        )
    ]
    after = source_coverage(schema, b)
    assert (
        next(i for i in after["items"] if i["item_id"] == item_id)["status"]
        == "excluded"
    )
    assert before["counts"]["attribute"].get("mapped", 0) == after["counts"][
        "attribute"
    ].get("mapped", 0)


def test_missing_relation_remains_visible_despite_connected_graph():
    schema, b = fixture()
    b.object_to_object_mappings = []
    b.event_to_object_mappings = []
    report = source_coverage(schema, b)
    assert report["counts"]["relation"]["unresolved"] > 0
    issue = next(
        i for i in coverage_issues(report) if i.code == "semantic_relation_unaccounted"
    )
    route = RepairRouter().route_issue(issue)
    assert route.repair_strategy == "targeted_llm_patch"
    assert not issue.blocking


def test_additive_attribute_patch_keeps_existing_mappings():
    _, b = fixture()
    old = len(b.attribute_mappings)
    operation = AddAttributeMappingOperation(
        operation="add_attribute_mapping",
        reason="Source review",
        mapping=AttributeMapping(
            target_scope="object",
            target_type="Customer",
            attribute_name="reviewed_name",
            source_expression="customers.customer_name",
            temporal_kind="static",
        ),
    )
    plan = RepairPlan(
        target_artifact="extraction_blueprint",
        reason="Coverage",
        operations=[operation],
    )
    revised, _ = apply_blueprint_repair_plan(b, plan)
    assert len(revised.attribute_mappings) == old + 1
    assert b.attribute_mappings == revised.attribute_mappings[:old]


@pytest.mark.parametrize("unrelated", [False, True])
def test_coverage_repair_requires_actual_supplied_source_gain(unrelated):
    schema, b = fixture()
    missing = b.attribute_mappings.pop(0)
    selection = SimpleNamespace(
        selected_candidate=SimpleNamespace(
            relevant_tables=[t.name for t in schema.tables],
            possible_event_types=[],
            event_hints=[],
        )
    )
    report = source_coverage(schema, b, selection)
    issue = next(
        i for i in coverage_issues(report) if i.code == "semantic_attribute_unaccounted"
    )
    if unrelated:
        missing = b.attribute_mappings[0].model_copy(
            update={"attribute_name": "duplicate"}
        )
    plan = RepairPlan(
        target_artifact="extraction_blueprint",
        reason="Restore source coverage",
        triggering_issue_ids=[issue.issue_id],
        operations=[
            AddAttributeMappingOperation(
                operation="add_attribute_mapping",
                reason="Reviewed source",
                mapping=missing,
            )
        ],
    )
    if unrelated:
        with pytest.raises(ValueError, match="supplied coverage"):
            validate_and_apply_hybrid_blueprint_plan(
                schema, selection, b, [issue], plan
            )
    else:
        result = validate_and_apply_hybrid_blueprint_plan(
            schema, selection, b, [issue], plan
        )
        after = source_coverage(schema, result.repaired_blueprint, selection)
        assert (
            after["counts"]["attribute"]["mapped"]
            == report["counts"]["attribute"]["mapped"] + 1
        )
        assert result.repaired_blueprint.attribute_mappings[:-1] == b.attribute_mappings
