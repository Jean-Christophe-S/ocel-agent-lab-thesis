"""Representations are mapping annotations, not new source-fact counts."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from app.domain.models import (
    ColumnInfo,
    CoverageDecision,
    EventMapping,
    EventObjectMapping,
    ExtractionBlueprint,
    ForeignKeyInfo,
    ObjectMapping,
    ObjectObjectMapping,
    SchemaContext,
    TableInfo,
)
from app.validation.semantic_coverage import source_coverage


def fixture():
    relation = ForeignKeyInfo(
        source_table="records",
        source_columns=["group_id"],
        target_table="groups",
        target_columns=["id"],
    )
    schema = SchemaContext(
        tables=[
            TableInfo(
                name="records",
                columns=[
                    ColumnInfo(name="id", data_type="INTEGER", is_primary_key=True),
                    ColumnInfo(name="group_id", data_type="INTEGER"),
                ],
                primary_key=["id"],
                row_count=3,
            ),
            TableInfo(
                name="groups",
                columns=[
                    ColumnInfo(name="id", data_type="INTEGER", is_primary_key=True),
                ],
                primary_key=["id"],
                row_count=2,
            ),
        ],
        foreign_keys=[relation],
    )
    blueprint = ExtractionBlueprint(
        target_process="source references",
        extraction_scope="selected records and groups",
        object_mappings=[
            ObjectMapping(
                object_type="Record",
                source_table="records",
                object_id_expression="records.id",
            ),
            ObjectMapping(
                object_type="Group",
                source_table="groups",
                object_id_expression="groups.id",
            ),
        ],
        event_mappings=[],
        event_to_object_mappings=[],
        object_to_object_mappings=[],
        attribute_mappings=[],
        join_paths=[],
        filters=[],
        assumptions=[],
        uncertainties=[],
    )
    return schema, blueprint


def item(schema, blueprint):
    report = source_coverage(schema, blueprint)
    return next(i for i in report["items"] if i["kind"] == "relation"), report


def direct_mapping():
    return ObjectObjectMapping(
        source_object_type="Record",
        target_object_type="Group",
        source_object_id_expression="records.id",
        target_object_id_expression="records.group_id",
        qualifier="source_ref",
    )


def add_event(blueprint):
    blueprint.event_mappings = [
        EventMapping(
            event_type="Observed",
            activity_label="Observed",
            source_table="records",
            event_id_expression="records.id",
            timestamp_expression="records.id",
        )
    ]
    blueprint.event_to_object_mappings = [
        EventObjectMapping(
            event_type="Observed",
            object_type="Group",
            object_id_expression="records.group_id",
            qualifier="source_ref",
        )
    ]


def test_o2o_mapping_does_not_need_an_event_or_clock():
    schema, blueprint = fixture()
    blueprint.object_to_object_mappings = [direct_mapping()]
    before = deepcopy(blueprint.model_dump())
    relation, report = item(schema, blueprint)
    assert relation["representation"] == "direct_o2o"
    assert relation["representation_kinds"] == ["direct_o2o"]
    assert relation["source"] == "records.group_id → groups.id"
    assert relation["basis"] == "declared"
    assert relation["status"] == "mapped"
    assert report["relation_representation_counts"] == {"direct_o2o": 1}
    assert blueprint.model_dump() == before
    assert not blueprint.event_mappings


def test_event_association_does_not_count_as_direct_o2o():
    schema, blueprint = fixture()
    add_event(blueprint)
    relation, report = item(schema, blueprint)
    assert relation["status"] == "mapped"
    assert relation["representation"] == "represented_via_events"
    assert report["relation_representation_counts"] == {"represented_via_events": 1}


def test_both_representations_count_one_candidate_not_two_facts():
    schema, blueprint = fixture()
    add_event(blueprint)
    blueprint.object_to_object_mappings = [direct_mapping()]
    relation, report = item(schema, blueprint)
    assert relation["representation"] == "direct_o2o"
    assert relation["representation_kinds"] == ["direct_o2o", "represented_via_events"]
    assert report["counts"]["relation"] == {"mapped": 1}
    assert report["relation_representation_counts"] == {"direct_o2o": 1}


def test_clock_exclusion_remains_an_open_association_decision():
    schema, blueprint = fixture()
    blueprint.coverage_decisions = [
        CoverageDecision(
            item_id="relation:records.group_id->groups.id",
            disposition="excluded",
            rationale="There is no occurrence clock",
            basis="no_event_clock",
            evidence_references=["column:records.group_id"],
        )
    ]
    relation, _ = item(schema, blueprint)
    assert relation["representation"] == "unresolved"
    assert relation["status"] == "unresolved"
    assert relation["needs_association_decision"]
    assert relation["declared_disposition"] == "excluded"


def test_reviewed_exclusion_is_not_a_direct_or_event_mapping():
    schema, blueprint = fixture()
    blueprint.coverage_decisions = [
        CoverageDecision(
            item_id="relation:records.group_id->groups.id",
            disposition="excluded",
            rationale="Outside the selected relationship scope",
            basis="other",
            evidence_references=["column:records.group_id"],
        )
    ]
    relation, report = item(schema, blueprint)
    assert relation["representation"] == "unresolved"
    assert relation["status"] == "excluded"
    assert report["counts"]["relation"] == {"excluded": 1}


def test_distinct_self_reference_columns_are_not_conflated():
    schema, blueprint = fixture()
    table = schema.tables[0]
    table.columns.append(ColumnInfo(name="peer_id", data_type="INTEGER"))
    schema.foreign_keys = [
        ForeignKeyInfo(
            source_table="records",
            source_columns=["peer_id"],
            target_table="records",
            target_columns=["id"],
        ),
        ForeignKeyInfo(
            source_table="records",
            source_columns=["group_id"],
            target_table="records",
            target_columns=["id"],
        ),
    ]
    blueprint.object_to_object_mappings = [
        ObjectObjectMapping(
            source_object_type="Record",
            target_object_type="Record",
            source_object_id_expression="records.id",
            target_object_id_expression="records.peer_id",
            qualifier="peer_id",
        )
    ]
    report = source_coverage(schema, blueprint)
    by_id = {i["item_id"]: i for i in report["items"]}
    assert (
        by_id["relation:records.peer_id->records.id"]["representation"] == "direct_o2o"
    )
    assert (
        by_id["relation:records.group_id->records.id"]["representation"] == "unresolved"
    )


def test_scope_does_not_gain_unselected_relations():
    schema, blueprint = fixture()
    blueprint.object_to_object_mappings = [direct_mapping()]
    selection = SimpleNamespace(
        selected_candidate=SimpleNamespace(relevant_tables=["records"])
    )
    report = source_coverage(schema, blueprint, selection)
    assert not [i for i in report["items"] if i["kind"] == "relation"]
    assert report["relation_representation_counts"] == {}


def relation_source_fixture(row_count=3):
    schema, blueprint = fixture()
    schema.tables.append(
        TableInfo(
            name="links",
            columns=[
                ColumnInfo(name="source_id", data_type="INTEGER"),
                ColumnInfo(name="target_id", data_type="INTEGER"),
            ],
            row_count=row_count,
        )
    )
    # The coverage boundary accepts the same validated fields as the optional
    # typed operator. Existing contracts without that operator remain supported.
    mapping = direct_mapping().model_copy(
        update={
            "source_object_id_expression": "links.source_id",
            "target_object_id_expression": "links.target_id",
            "relation_source": SimpleNamespace(
                source_table="links",
                source_column="source_id",
                target_column="target_id",
                evidence_references=[
                    "column:links.source_id",
                    "column:links.target_id",
                ],
            ),
        }
    )
    blueprint.object_to_object_mappings = [mapping]
    return schema, blueprint


@pytest.mark.parametrize("row_count", [None, 3])
def test_explicit_relation_source_is_visible_without_new_object_event_types(row_count):
    schema, blueprint = relation_source_fixture(row_count)
    before = deepcopy(schema.model_dump())
    report = source_coverage(schema, blueprint)
    by_id = {i["item_id"]: i for i in report["items"]}
    relation = next(
        i for i in report["items"] if i["item_id"].startswith("relation_source:")
    )
    assert relation["source"] == "links.source_id → links.target_id"
    assert relation["representation"] == "direct_o2o"
    assert relation["basis"] == "typed_relation_source"
    assert relation["source_row_count"] == row_count
    assert relation["evidence_references"] == [
        "column:links.source_id",
        "column:links.target_id",
    ]
    assert by_id["table:links"]["usage_basis"] == "object_reference_source"
    assert by_id["attribute:links.target_id"]["value_binding_roles"] == [
        "object_reference"
    ]
    assert (
        "not a separately exported attribute"
        in by_id["attribute:links.target_id"]["interpretation"]
    )
    assert schema.model_dump() == before
    assert len(blueprint.object_mappings) == 2
    assert not blueprint.event_mappings


def test_empty_relation_source_does_not_claim_populated_mappings():
    schema, blueprint = relation_source_fixture(0)
    report = source_coverage(schema, blueprint)
    assert not [
        i for i in report["items"] if i["item_id"].startswith("relation_source:")
    ]
    assert not [i for i in report["items"] if i["item_id"] == "table:links"]


def test_mismatched_explicit_source_expression_gains_no_coverage():
    schema, blueprint = relation_source_fixture()
    blueprint.object_to_object_mappings[0].target_object_id_expression = "groups.id"
    report = source_coverage(schema, blueprint)
    assert not [
        i for i in report["items"] if i["item_id"].startswith("relation_source:")
    ]
    assert "links" not in report["scope_tables"]


def test_controller_summary_never_copies_rows_decisions_or_invented_eligibility():
    schema, blueprint = fixture()
    schema.metadata["source_reference_o2o_audit"] = {
        "policy_version": "literal-reference@1",
        "considered_key_count": 4,
        "added_mapping_count": 1,
        "represented_key_count": 2,
        "deferred_key_count": 2,
        "decisions": [{"raw_value": "large source payload must stay out"}],
        "eligible": 99,
        "added_mapping_keys": ["raw:a:b"],
    }
    summary = source_coverage(schema, blueprint)["source_reference_o2o_summary"]
    assert summary == {
        "policy_version": "literal-reference@1",
        "counts": {
            "considered_key_count": 4,
            "added_mapping_count": 1,
            "represented_key_count": 2,
            "deferred_key_count": 2,
        },
    }
    schema.metadata["source_reference_o2o_audit"] = {
        "added_mapping_count": True,
        "represented_key_count": -1,
        "deferred_key_count": "3",
        "considered_key_count": None,
    }
    assert (
        source_coverage(schema, blueprint)["source_reference_o2o_summary"]["counts"]
        == {}
    )


def test_older_schema_has_no_controller_summary():
    schema, blueprint = fixture()
    assert "source_reference_o2o_summary" not in source_coverage(schema, blueprint)
