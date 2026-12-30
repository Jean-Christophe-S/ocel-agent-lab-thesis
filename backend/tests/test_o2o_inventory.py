"""Source associations stay separate from semantic claims and co-occurrence."""

import copy
import json

import pytest

from app.domain.models import ColumnInfo, ForeignKeyInfo, SchemaContext, TableInfo
from app.validation.o2o_inventory import build_o2o_candidate_inventory


def _table(name, rows, *, pk=(), types=None):
    names = sorted({key for row in rows for key in row})
    return TableInfo(
        name=name,
        columns=[
            ColumnInfo(name=n, data_type=(types or {}).get(n, "TEXT")) for n in names
        ],
        primary_key=list(pk),
        sample_rows=rows,
        row_count=len(rows),
    )


@pytest.mark.parametrize("renamed", [False, True])
def test_bridge_is_found_without_foreign_keys_and_without_business_names(renamed):
    table, left, right = (
        ("x7", "v1", "v2") if renamed else ("connections", "source_ref", "target_ref")
    )
    schema = SchemaContext(
        tables=[
            _table(
                table,
                [
                    {"row_id": 1, left: "A-1", right: "B-1", "relation_kind": "ROOT"},
                    {"row_id": 2, left: "A-2", right: "B-2", "relation_kind": "ROOT"},
                ],
                pk=["row_id"],
                types={"row_id": "INTEGER"},
            )
        ]
    )
    inventory = build_o2o_candidate_inventory(schema)
    assert len(inventory["items"]) == 1
    item = inventory["items"][0]
    assert item["kind"] == "scalar_pair"
    assert item["source_columns"] == [left] and item["target_columns"] == [right]
    assert item["observed_pairs"] == [
        {"source_id": "A-1", "target_id": "B-1"},
        {"source_id": "A-2", "target_id": "B-2"},
    ]
    assert item["business_meaning"] == "unverified"
    assert item["direction"] == "unverified"
    assert not item["automatic_mapping_eligible"]
    assert item["observed_role_columns"][0]["sample_values"] == ["ROOT"]


def test_anonymous_integer_bridge_needs_sampled_identity_overlap():
    schema = SchemaContext(
        tables=[
            _table("x", [{"k": 10}, {"k": 20}], pk=["k"], types={"k": "INTEGER"}),
            _table("y", [{"k": 30}, {"k": 40}], pk=["k"], types={"k": "INTEGER"}),
            _table(
                "z",
                [{"a": 10, "b": 30}, {"a": 20, "b": 40}],
                types={"a": "INTEGER", "b": "INTEGER"},
            ),
        ]
    )
    items = build_o2o_candidate_inventory(schema)["items"]
    pair = next(i for i in items if i["source_table"] == "z")
    assert pair["endpoint_observations"][0]["sampled_target_keys"] == [
        {"table": "x", "column": "k", "matching_sample_value_count": 2}
    ]
    assert not pair["automatic_mapping_eligible"]


def test_clock_category_and_surrogate_pk_are_not_object_pair_endpoints():
    schema = SchemaContext(
        tables=[
            _table(
                "x",
                [
                    {
                        "row_id": 1,
                        "phase_code": "FF001",
                        "event_epoch_ms": 1790150123456,
                        "recorded_at": "2026-09-01T12:00:00Z",
                        "a": "A-1",
                        "b": "B-1",
                    },
                    {
                        "row_id": 2,
                        "phase_code": "FF002",
                        "event_epoch_ms": 1790150123457,
                        "recorded_at": "2026-09-01T13:00:00Z",
                        "a": "A-2",
                        "b": "B-2",
                    },
                ],
                pk=["row_id"],
                types={"row_id": "INTEGER", "event_epoch_ms": "INTEGER"},
            )
        ]
    )
    items = build_o2o_candidate_inventory(schema)["items"]
    assert len(items) == 1
    assert items[0]["source_columns"] == ["a"]
    assert items[0]["target_columns"] == ["b"]


def test_untyped_json_list_never_becomes_all_pairs():
    schema = SchemaContext(
        tables=[
            _table(
                "x",
                [
                    {"payload": json.dumps(["A-1", "B-1", "C-1"])},
                    {"payload": json.dumps(["A-2", "B-2", "C-2"])},
                ],
            )
        ]
    )
    inventory = build_o2o_candidate_inventory(schema)
    assert inventory["items"] == []
    assert (
        inventory["deferred_sources"][0]["reason"]
        == "untyped_reference_list_is_cooccurrence_only"
    )


def test_named_json_pair_retains_same_nested_record_binding():
    schema = SchemaContext(
        tables=[
            _table(
                "x",
                [
                    {
                        "payload": json.dumps(
                            {
                                "edges": [
                                    {
                                        "source": "A-1",
                                        "target": "B-1",
                                        "relation": "contains",
                                    },
                                    {
                                        "source": "A-2",
                                        "target": "B-2",
                                        "relation": "contains",
                                    },
                                ]
                            }
                        ),
                    }
                ],
            )
        ]
    )
    item = build_o2o_candidate_inventory(schema)["items"][0]
    assert item["kind"] == "json_role_pair"
    assert (item["source_path"], item["target_path"]) == (
        "$.edges[].source",
        "$.edges[].target",
    )
    assert item["observed_pairs"] == [
        {"source_id": "A-1", "target_id": "B-1"},
        {"source_id": "A-2", "target_id": "B-2"},
    ]
    assert "same_nested_record_json_binding" in item["requires_verification"]
    assert item["observed_roles"][0] == {
        "path": "$.edges[].relation",
        "value": "contains",
    }


def test_three_named_json_id_fields_need_interpretation_not_all_pairs():
    schema = SchemaContext(
        tables=[
            _table(
                "x",
                [
                    {
                        "payload": json.dumps({"a": "A-1", "b": "B-1", "c": "C-1"}),
                    }
                ],
            )
        ]
    )
    inventory = build_o2o_candidate_inventory(schema)
    assert inventory["items"] == []
    assert (
        inventory["deferred_sources"][0]["reason"]
        == "multiple_role_ids_need_explicit_relation_interpretation"
    )


def test_secret_values_are_not_inventory_evidence():
    schema = SchemaContext(
        tables=[
            _table(
                "x",
                [
                    {
                        "source_ref": "A-1",
                        "api_key": "B-1",
                        "payload": json.dumps({"source": "A-1", "secret": "B-1"}),
                    }
                ],
            )
        ]
    )
    inventory = build_o2o_candidate_inventory(schema)
    assert inventory["items"] == []
    assert "B-1" not in json.dumps(inventory)


def test_empty_typed_tables_do_not_supply_fake_pair_evidence():
    empty = TableInfo(
        name="empty",
        columns=[
            ColumnInfo(name="source_ref", data_type="TEXT"),
            ColumnInfo(name="target_ref", data_type="TEXT"),
        ],
        row_count=0,
    )
    inventory = build_o2o_candidate_inventory(SchemaContext(tables=[empty]))
    assert inventory["items"] == [] and inventory["deferred_sources"] == []


def test_declared_key_deduplicated_and_uses_existing_coverage_handle():
    relation = ForeignKeyInfo(
        source_table="b",
        source_columns=["a_id"],
        target_table="a",
        target_columns=["id"],
    )
    a = _table("a", [{"id": "A-1"}], pk=["id"])
    b = _table("b", [{"id": "B-1", "a_id": "A-1"}], pk=["id"])
    b.foreign_keys = [relation]
    schema = SchemaContext(tables=[a, b], foreign_keys=[relation])
    keys = [
        i
        for i in build_o2o_candidate_inventory(schema)["items"]
        if i["kind"] == "key_reference"
    ]
    assert len(keys) == 1
    assert keys[0]["item_id"] == "relation:b.a_id->a.id"
    assert keys[0]["direction"] == "stored_key_to_target_key"
    assert keys[0]["automatic_mapping_eligible"]
    assert keys[0]["business_meaning"] == "unverified"


def test_inventory_is_deterministic_does_not_mutate_schema_and_discloses_caps():
    schema = SchemaContext(
        tables=[
            _table(
                "x",
                [
                    {"c": "C-1", "a": "A-1", "b": "B-1"},
                ],
            )
        ]
    )
    before = copy.deepcopy(schema.model_dump())
    full = build_o2o_candidate_inventory(schema)
    limited = build_o2o_candidate_inventory(schema, max_candidates=1)
    assert schema.model_dump() == before
    assert full == build_o2o_candidate_inventory(schema)
    assert limited["candidate_total_count"] == 3
    assert limited["truncated"] and limited["truncated_candidate_count"] == 2
    assert not limited["complete"]
    assert limited["queries"] == limited["provider_calls"] == 0


def test_samples_missing_are_visible_and_scope_does_not_silently_expand():
    x = TableInfo(name="x", columns=[ColumnInfo(name="a", data_type="TEXT")])
    y = _table("y", [{"a": "A-1", "b": "B-1"}])
    inventory = build_o2o_candidate_inventory(
        SchemaContext(tables=[x, y]), scope_tables=["x"]
    )
    assert inventory["items"] == []
    assert inventory["deferred_sources"] == [
        {"source_table": "x", "reason": "no_inspected_source_rows"}
    ]
    with pytest.raises(ValueError, match="Unknown O2O"):
        build_o2o_candidate_inventory(
            SchemaContext(tables=[x]), scope_tables=["unknown"]
        )


def test_profiled_family_pair_is_an_explicit_review_hypothesis_not_business_fact():
    table = _table(
        "x",
        [
            {"p": json.dumps(["A-1", "B-1"])},
            {"p": json.dumps(["A-1", "B-1"])},
            {"p": json.dumps(["A-2", "B-2"])},
        ],
    )
    table.metadata["json_structure_profiles"] = [
        {
            "column": "p",
            "reference_family_hypotheses": [
                {"array_path": "$", "value_prefix": "A-", "sample_ids": ["A-1", "A-2"]},
                {"array_path": "$", "value_prefix": "B-", "sample_ids": ["B-1", "B-2"]},
            ],
        }
    ]
    inventory = build_o2o_candidate_inventory(SchemaContext(tables=[table]))
    item = inventory["items"][0]
    assert item["kind"] == "json_family_pair"
    assert item["array_path"] == "$"
    assert (item["source_prefix"], item["target_prefix"]) == ("A-", "B-")
    assert item["sampled_dependency"] == {
        "max_targets_per_source_id": 1,
        "max_sources_per_target_id": 1,
        "repeated_source_id_count": 1,
        "complete": False,
        "business_predicate_established": False,
    }
    assert not item["automatic_mapping_eligible"]
    assert item["direction"] == item["business_meaning"] == "unverified"
    assert item["confidence"] == "low"
    assert inventory["json_family_pair_hypotheses_examined"] == 1
    assert not inventory["complete"]


def test_family_pair_ambiguity_is_retained_for_full_verification_not_dropped():
    table = _table(
        "x",
        [
            {"p": json.dumps(["A-1", "B-1"])},
            {"p": json.dumps(["A-2", "A-3", "B-2"])},
        ],
    )
    table.metadata["json_structure_profiles"] = [
        {
            "column": "p",
            "reference_family_hypotheses": [
                {"array_path": "$", "value_prefix": "A-", "sample_ids": ["A-1"]},
                {"array_path": "$", "value_prefix": "B-", "sample_ids": ["B-1"]},
            ],
        }
    ]
    item = build_o2o_candidate_inventory(SchemaContext(tables=[table]))["items"][0]
    assert item["ambiguous_sample_rows"] == 1
    assert item["paired_sample_count"] == 1
    assert (
        "full_source_no_ambiguous_endpoint_families"
        in item["requires_verification"]
    )
    assert not item["automatic_mapping_eligible"]


@pytest.mark.parametrize("cap", [0, -1, True, 1.5])
def test_invalid_candidate_budget_rejected(cap):
    with pytest.raises(ValueError, match="positive integer"):
        build_o2o_candidate_inventory(SchemaContext(tables=[]), max_candidates=cap)
