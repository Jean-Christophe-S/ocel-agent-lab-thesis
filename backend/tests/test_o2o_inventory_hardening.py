"""Partial invalid drafts and bounded arrays must not become false facts."""

import json

import pytest

from app.domain.models import (
    ColumnInfo,
    ExtractionBlueprint,
    SchemaContext,
    TableInfo,
)
from app.validation.o2o_inventory import build_o2o_candidate_inventory
from app.validation.o2o_inventory_state import current_o2o_candidate_inventory
from app.validation.semantic_coverage import source_coverage
from app.validation.validators import BlueprintConsistencyValidator


def _schema(payloads):
    table = TableInfo(
        name="x",
        columns=[ColumnInfo(name="p", data_type="TEXT")],
        sample_rows=[{"p": json.dumps(value)} for value in payloads],
        row_count=len(payloads),
        metadata={
            "json_structure_profiles": [
                {
                    "column": "p",
                    "reference_family_hypotheses": [
                        {
                            "array_path": "$",
                            "value_prefix": "A-",
                            "sample_ids": ["A-1"],
                        },
                        {
                            "array_path": "$",
                            "value_prefix": "B-",
                            "sample_ids": ["B-1"],
                        },
                    ],
                }
            ]
        },
    )
    return SchemaContext(tables=[table])


def _families(inventory):
    return [i for i in inventory["items"] if i["kind"] == "json_family_pair"]


def test_endpoint_after_array_cap_cannot_be_hidden_by_truncation():
    # The first 100 members look one-per-family; member 101 makes A ambiguous.
    oversized = ["A-1", "B-1", *(["C-1"] * 98), "A-2"]
    inventory = build_o2o_candidate_inventory(_schema([oversized]))
    assert not _families(inventory)
    assert {
        "source_table": "x",
        "source_column": "p",
        "path": "$",
        "reason": "json_family_array_interpretation_budget_exhausted",
    } in inventory["deferred_sources"]
    assert not inventory["complete"]


@pytest.mark.parametrize("member", [None, 17, False, {}, ["A-2"], "", "C" * 257])
def test_unsupported_array_member_is_not_filtered_to_fabricate_a_pair(member):
    inventory = build_o2o_candidate_inventory(_schema([["A-1", "B-1", member]]))
    assert not _families(inventory)
    assert any(
        item["reason"] == "json_family_array_contains_unsupported_members"
        for item in inventory["deferred_sources"]
    )


def test_valid_rows_survive_but_skipped_rows_remain_explicitly_uninterpreted():
    inventory = build_o2o_candidate_inventory(
        _schema([["A-1", "B-1"], ["A-1", "B-1", None]])
    )
    pair = _families(inventory)[0]
    assert pair["paired_sample_count"] == 1
    assert pair["observed_pairs"] == [{"source_id": "A-1", "target_id": "B-1"}]
    assert not pair["sampled_dependency"]["complete"]
    assert any(
        item["reason"] == "json_family_array_contains_unsupported_members"
        for item in inventory["deferred_sources"]
    )


def test_exact_array_budget_can_observe_pair_but_never_claims_full_proof():
    inventory = build_o2o_candidate_inventory(
        _schema([["A-1", "B-1", *(["C-1"] * 98)]])
    )
    pair = _families(inventory)[0]
    assert pair["paired_sample_count"] == 1
    assert not pair["automatic_mapping_eligible"]
    assert not any(
        item["reason"] == "json_family_array_interpretation_budget_exhausted"
        for item in inventory["deferred_sources"]
    )


def test_adapter_discloses_unknown_draft_scope_without_expanding_known_scope():
    schema = _schema([["A-1", "B-1"]])
    original = schema.model_dump(mode="json")
    inventory = current_o2o_candidate_inventory(schema, scope_tables={"x", "missing"})
    assert inventory["scope_tables"] == ["x"]
    assert inventory["unknown_scope_tables"] == ["missing"]
    assert len(_families(inventory)) == 1
    assert {
        "source_table": "missing",
        "reason": "unknown_scope_table_not_inspected",
    } in inventory["deferred_sources"]
    assert schema.model_dump(mode="json") == original
    # Lower-level callers retain the strict API; this is only a draft adapter.
    with pytest.raises(ValueError, match="Unknown O2O inventory scope"):
        build_o2o_candidate_inventory(schema, scope_tables={"missing"})


def test_historical_unknown_sources_do_not_enter_known_inventory():
    schema = _schema([["A-1", "B-1"]])
    schema.metadata["o2o_candidate_inventory"] = {
        "items": [
            {
                "item_id": "relation:old_missing",
                "kind": "scalar_pair",
                "source_table": "missing",
                "status": "candidate",
            }
        ]
    }
    inventory = current_o2o_candidate_inventory(schema, scope_tables={"missing"})
    assert inventory["items"] == []
    assert inventory["scope_tables"] == []
    assert inventory["unknown_scope_tables"] == ["missing"]


def test_coverage_of_invalid_draft_does_not_preempt_unknown_source_validator():
    schema = _schema([["A-1", "B-1"]])
    blueprint = ExtractionBlueprint(
        target_process="Observed",
        extraction_scope="missing",
        object_mappings=[
            dict(
                object_type="A",
                source_table="missing",
                object_id_expression="missing.k",
            )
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
    # Previously inventory's strict scope exception stopped validation first.
    source_coverage(schema, blueprint)
    issues = BlueprintConsistencyValidator().validate(schema, blueprint)
    assert any(
        "invalid-object-source-table-unknown-table" in issue.issue_id
        and issue.severity == "error"
        for issue in issues
    )
