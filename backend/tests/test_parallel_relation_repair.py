"""Targeted component repair must keep parallel source bindings and orphans."""

import copy

import pytest
from test_source_reference_o2o import _apply, _execute, _fixture, _relation_rows

from app.domain.models import (
    ColumnInfo,
    EventMapping,
    EventObjectMapping,
    JoinPath,
    JoinStep,
    RepairPlan,
    TableInfo,
    TimeContract,
    ValidationIssue,
)
from app.evidence.agent3_loop import _component_payloads
from app.evidence.signatures import stable_signature
from app.validation.blueprint_repair import (
    apply_blueprint_repair_plan,
    deterministic_evidence_guided_repair_plan,
)
from app.validation.hybrid_blueprint_repair import (
    validate_and_apply_hybrid_blueprint_plan,
)
from app.validation.materialized_data import MaterializedDataValidator
from app.validation.validators import BlueprintConsistencyValidator


def _issue(code="relation_path_candidate_missing"):
    return ValidationIssue(
        issue_id="binding-problem",
        category="blueprint_consistency_validation",
        severity="error",
        blocking=True,
        code=code,
        message="Fix only the supplied relation binding.",
        affected_mapping_ids=["e2o:Observed:x2"],
    )


def _event_fixture():
    schema, blueprint, selection = _fixture()
    schema.tables[0].columns.append(ColumnInfo(name="time", data_type="TEXT"))
    blueprint.event_mappings = [
        EventMapping(
            event_type="Observed",
            activity_label="Observed",
            source_table="x1",
            event_id_expression="'observe:' || CAST(x1.k0 AS TEXT)",
            event_source_key_expression="x1.k0",
            timestamp_expression="x1.time",
            time_contract=TimeContract(
                encoding="iso8601", justification="Fixture source clock."
            ),
        )
    ]
    blueprint.event_to_object_mappings = [
        EventObjectMapping(
            event_type="Observed",
            object_type="x2",
            object_id_expression="x1.q7",
            qualifier="primary",
            qualifier_kind="object_role",
            role_namespace_version="1.0",
            role_key="primary",
        )
    ]
    return schema, blueprint, selection


def test_existing_inner_join_is_preserved_but_not_exhaustive_orphan_evidence():
    schema, blueprint, selection = _fixture()
    direct, _ = _apply(schema, blueprint, selection)
    authored = direct.object_to_object_mappings[0].model_copy(
        update={
            "target_object_id_expression": "x2.k0",
            "join_path": "authored_fk",
            "qualifier": "part_of",
            "relation_type": "part_of",
            "inverse_relation_type": "contains",
            "canonical_direction": "inverse",
            "predicate_namespace_version": "1.0",
        }
    )
    blueprint.join_paths = [
        JoinPath(
            name="authored_fk",
            base_table="x1",
            joins=[JoinStep(table="x2", condition="x1.q7 = x2.k0")],
        )
    ]
    blueprint.object_to_object_mappings = [authored]
    schema.metadata.clear()
    updated, audit = _apply(schema, blueprint, selection)
    assert updated.object_to_object_mappings[0] == authored
    assert audit["added_this_pass_count"] == 1
    assert len(updated.object_to_object_mappings) == 2
    sql, results = _execute(schema, updated, {"x1": [(1, 99), (2, 1)], "x2": [(1,)]})
    assert any(row["object_id_2"] == "2:x2:99" for row in _relation_rows(results))
    assert any(
        i.blocking and "dangling" in i.code
        for i in MaterializedDataValidator().validate(schema, updated, sql, results)
    )


def test_exact_e2o_replacement_keeps_parallel_component_without_addition_rights():
    schema, blueprint, selection = _event_fixture()
    # The qualifier and role are one contract; update them atomically rather
    # than constructing an intermediate pair of contradictory known roles.
    first = blueprint.event_to_object_mappings[0].model_copy(
        update={"qualifier": "reference", "role_key": "reference"}
    )
    second = first.model_copy(update={"qualifier": "context", "role_key": "context"})
    blueprint.event_to_object_mappings = [first, second]
    before = blueprint.model_dump(mode="json")
    updated = first.model_dump(mode="json")
    updated["qualifier_description"] = (
        "The exact existing reference role is source-grounded."
    )
    issue = _issue("sql_preview_compilation_error")
    plan = RepairPlan(
        target_artifact="extraction_blueprint",
        triggering_issue_ids=[issue.issue_id],
        reason="One in-place edit.",
        operations=[
            {
                "operation": "revise_blueprint_components",
                "before_signature": stable_signature(blueprint.model_dump(mode="json")),
                "evidence_ids": ["column:x1.q7"],
                "reason": "Exact field role.",
                "replacements": [
                    {"component_key": "e2o:Observed:x2", "value": updated}
                ],
            }
        ],
    )
    application = validate_and_apply_hybrid_blueprint_plan(
        schema, selection, blueprint, [issue], plan
    )
    repaired = application.repaired_blueprint
    assert repaired.event_to_object_mappings[1] == second
    assert (
        repaired.event_to_object_mappings[0].qualifier_description
        == updated["qualifier_description"]
    )
    assert blueprint.model_dump(mode="json") == before
    addition = copy.deepcopy(plan.model_dump(mode="json"))
    addition["operations"][0]["replacements"] = []
    addition["operations"][0]["additions"] = [{"kind": "e2o", "value": updated}]
    with pytest.raises(ValueError, match="already exists"):
        validate_and_apply_hybrid_blueprint_plan(
            schema, selection, blueprint, [issue], RepairPlan.model_validate(addition)
        )


def test_exact_replacement_cannot_become_identical_duplicate_of_parallel_component():
    schema, blueprint, selection = _event_fixture()
    first = blueprint.event_to_object_mappings[0]
    second = first.model_copy(update={"qualifier": "context", "role_key": "context"})
    blueprint.event_to_object_mappings = [first, second]
    issue = _issue("sql_preview_compilation_error")
    plan = RepairPlan(
        target_artifact="extraction_blueprint",
        triggering_issue_ids=[issue.issue_id],
        reason="Duplicate negative.",
        operations=[
            {
                "operation": "revise_blueprint_components",
                "before_signature": stable_signature(blueprint.model_dump(mode="json")),
                "evidence_ids": ["column:x1.q7"],
                "reason": "Invalid duplicate.",
                "replacements": [
                    {
                        "component_key": "e2o:Observed:x2",
                        "value": second.model_dump(mode="json"),
                    }
                ],
            }
        ],
    )
    with pytest.raises(ValueError, match="Duplicate|already exists"):
        validate_and_apply_hybrid_blueprint_plan(
            schema, selection, blueprint, [issue], plan
        )


def test_missing_catalog_id_preserves_existing_exact_join_and_all_expression_tables():
    schema, blueprint, selection = _event_fixture()
    relation = blueprint.event_to_object_mappings[0]
    relation.object_id_expression = "x2.k0"
    relation.join_path = "existing_exact_fk"
    blueprint.join_paths = [
        JoinPath(
            name=relation.join_path,
            base_table="x1",
            joins=[JoinStep(table="x2", condition="x1.q7 = x2.k0")],
        )
    ]
    plan = deterministic_evidence_guided_repair_plan(schema, blueprint, [_issue()])
    assert len(plan.operations) == 1
    assert plan.operations[0].join_path.name == "existing_exact_fk"
    repaired, _ = apply_blueprint_repair_plan(blueprint, plan)
    assert repaired.join_paths == blueprint.join_paths
    assert repaired.event_to_object_mappings[0].object_id_expression == "x2.k0"
    assert not any(
        i.code == "relation_path_candidate_missing"
        for i in (BlueprintConsistencyValidator().validate(schema, repaired, selection))
    )


def test_sole_shortest_path_cannot_replace_a_bridge_missing_expression_table():
    schema, blueprint, _ = _event_fixture()
    schema.tables.append(
        TableInfo(
            name="x3",
            columns=[
                ColumnInfo(name="k0", data_type="INTEGER"),
                ColumnInfo(name="q8", data_type="INTEGER"),
            ],
            primary_key=["k0"],
        )
    )
    relation = blueprint.event_to_object_mappings[0]
    relation.object_id_expression = "x3.q8"
    relation.join_path = "saved_bridge"
    blueprint.join_paths = [
        JoinPath(
            name="saved_bridge",
            base_table="x1",
            joins=[
                JoinStep(table="x3", condition="x1.k0 = x3.k0"),
                JoinStep(table="x2", condition="x3.q8 = x2.k0"),
            ],
        )
    ]
    # A source FK offers an unrelated short route x1->x2, but not x3 binding.
    before = blueprint.model_dump(mode="json")
    plan = deterministic_evidence_guided_repair_plan(schema, blueprint, [_issue()])
    assert plan.operations == []
    assert blueprint.model_dump(mode="json") == before


def test_parallel_type_pair_never_selects_last_mapping_or_attaches_path_to_both():
    schema, blueprint, _ = _event_fixture()
    first = blueprint.event_to_object_mappings[0]
    first.object_id_expression = "x2.k0"
    first.join_path = "actual_fk"
    blueprint.join_paths = [
        JoinPath(
            name="actual_fk",
            base_table="x1",
            joins=[JoinStep(table="x2", condition="x1.q7 = x2.k0")],
        )
    ]
    second = first.model_copy(update={"qualifier": "context", "role_key": "context"})
    blueprint.event_to_object_mappings = [first, second]
    assert set(_component_payloads(blueprint)) >= {
        "e2o:Observed:x2",
        "e2o:Observed:x2:2",
    }
    assert (
        deterministic_evidence_guided_repair_plan(
            schema, blueprint, [_issue()]
        ).operations
        == []
    )
    catalog_schema, one, _ = _event_fixture()
    one.join_paths = blueprint.join_paths
    one.event_to_object_mappings = [first]
    attachment = deterministic_evidence_guided_repair_plan(
        catalog_schema, one, [_issue()]
    )
    with pytest.raises(ValueError, match="ambiguous type pair"):
        apply_blueprint_repair_plan(blueprint, attachment)


def test_o2o_parallel_type_pair_is_not_overwritten_in_deterministic_repair():
    schema, blueprint, selection = _fixture(self_fk=True, fields=("q7", "q8"))
    blueprint, _ = _apply(schema, blueprint, selection)
    blueprint.object_to_object_mappings[0].predicate_namespace_version = "1.0"
    issue = ValidationIssue(
        issue_id="o2o-metadata",
        code="o2o_predicate_namespace_version_invalid",
        category="blueprint_consistency_validation",
        severity="warning",
        message="Do not select the last qualified component.",
        affected_mapping_ids=["o2o:x1:x1"],
    )
    assert (
        deterministic_evidence_guided_repair_plan(schema, blueprint, [issue]).operations
        == []
    )
