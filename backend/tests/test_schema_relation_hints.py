"""Empty schema is useful context but cannot supply observed relationship facts."""

import copy

import pytest

from app.domain.models import ColumnInfo, ForeignKeyInfo, SchemaContext, TableInfo
from app.validation.schema_relation_hints import build_schema_relation_hints


def _table(name, columns, pk, rows=0):
    return TableInfo(
        name=name,
        columns=[ColumnInfo(name=n, data_type=t) for n, t in columns],
        primary_key=pk,
        row_count=rows,
    )


def test_empty_schema_can_describe_complete_composite_parent_child_intent():
    schema = SchemaContext(
        tables=[
            _table("p", [("a", "TEXT"), ("b", "INTEGER")], ["a", "b"]),
            _table(
                "c",
                [("a", "VARCHAR"), ("b", "BIGINT"), ("d", "INTEGER")],
                ["a", "b", "d"],
            ),
        ]
    )
    result = build_schema_relation_hints(schema)
    item = next(h for h in result["hints"] if h["source_table"] == "c")
    assert item["source_columns"] == item["target_columns"] == ["a", "b"]
    assert item["basis"] == "complete_primary_key_containment"
    assert item["empty_schema_context"]
    assert item["target_primary_key_complete"]
    assert not item["factual_relation_established"]
    assert not item["automatic_mapping_eligible"]
    assert result["queries"] == result["provider_calls"] == 0
    assert not result["complete_factual_relation_coverage"]


def test_partial_composite_key_does_not_become_complete_endpoint_hint():
    schema = SchemaContext(
        tables=[
            _table("p", [("a", "TEXT"), ("b", "INTEGER")], ["a", "b"]),
            _table("c", [("a", "TEXT"), ("x", "TEXT")], ["x"]),
        ]
    )
    assert build_schema_relation_hints(schema)["hints"] == []


def test_role_specific_alias_and_local_ordinal_match_remain_ambiguous():
    schema = SchemaContext(
        tables=[
            _table(
                "purchase_order_line",
                [("purchase_order_no", "TEXT"), ("line_no", "INTEGER")],
                ["purchase_order_no", "line_no"],
            ),
            _table(
                "receipt_line",
                [
                    ("receipt_no", "TEXT"),
                    ("line_no", "INTEGER"),
                    ("purchase_order_no", "TEXT"),
                    ("purchase_order_line_no", "INTEGER"),
                ],
                ["receipt_no", "line_no"],
            ),
        ]
    )
    hints = [
        h
        for h in build_schema_relation_hints(schema)["hints"]
        if h["source_table"] == "receipt_line"
    ]
    assert {tuple(h["source_columns"]) for h in hints} == {
        ("purchase_order_no", "line_no"),
        ("purchase_order_no", "purchase_order_line_no"),
    }
    assert all(h["role_alias_caution"] for h in hints)
    assert all(h["alternative_endpoint_bindings"] for h in hints)
    assert all(not h["automatic_mapping_eligible"] for h in hints)


def test_same_identifier_name_does_not_pick_one_of_ambiguous_parent_tables():
    schema = SchemaContext(
        tables=[
            _table("a", [("ref", "TEXT")], ["ref"]),
            _table("b", [("ref", "TEXT")], ["ref"]),
            _table("c", [("key", "TEXT"), ("ref", "TEXT")], ["key"]),
        ]
    )
    hints = [
        h
        for h in build_schema_relation_hints(schema)["hints"]
        if h["source_table"] == "c"
    ]
    assert len(hints) == 2
    assert all(h["ambiguous_target_tables"] for h in hints)
    assert all(h["role_alias_caution"] for h in hints)


def test_populated_schema_still_requires_data_proof_without_inspecting_samples():
    parent = _table("entities", [("entity_id", "TEXT")], ["entity_id"], rows=5)
    child = _table(
        "notes", [("note_id", "TEXT"), ("entity_id", "TEXT")], ["note_id"], rows=10
    )
    child.sample_rows = [{"note_id": "not-a-relation", "entity_id": "FAKE"}]
    item = build_schema_relation_hints(SchemaContext(tables=[parent, child]))["hints"][
        0
    ]
    assert not item["empty_schema_context"]
    assert item["join_coverage"] == "not_measured"
    assert not item["factual_relation_established"]
    assert "FAKE" not in str(item)


def test_incompatible_types_and_unknown_blob_identity_do_not_get_hints():
    schema = SchemaContext(
        tables=[
            _table("p", [("id", "TEXT")], ["id"]),
            _table("c", [("k", "TEXT"), ("id", "INTEGER")], ["k"]),
            _table("z", [("id", "BLOB")], ["id"]),
        ]
    )
    assert build_schema_relation_hints(schema)["hints"] == []


def test_declared_fk_is_schema_contract_without_asserting_empty_data_exists():
    parent = _table("p", [("id", "TEXT")], ["id"])
    child = _table("c", [("key", "TEXT"), ("id", "TEXT")], ["key"])
    schema = SchemaContext(
        tables=[parent, child],
        foreign_keys=[
            ForeignKeyInfo(
                source_table="c",
                source_columns=["id"],
                target_table="p",
                target_columns=["id"],
            )
        ],
    )
    item = build_schema_relation_hints(schema)["hints"][0]
    assert item["basis"] == "declared_foreign_key_schema"
    assert not item["factual_relation_established"]


def test_generic_anonymous_columns_work_without_entity_dictionary():
    schema = SchemaContext(
        tables=[
            _table("x1", [("q7", "TEXT")], ["q7"]),
            _table("x2", [("q7", "TEXT"), ("q9", "INTEGER")], ["q7", "q9"]),
        ]
    )
    hint = build_schema_relation_hints(schema)["hints"][0]
    assert hint["basis"] == "complete_primary_key_containment"
    assert hint["source_table"] == "x2" and hint["target_table"] == "x1"


def test_sensitive_schema_and_columns_do_not_supply_context_hints():
    schema = SchemaContext(
        tables=[
            _table("secrets", [("id", "TEXT")], ["id"]),
            _table("p", [("api_key", "TEXT")], ["api_key"]),
            _table(
                "c", [("key", "TEXT"), ("id", "TEXT"), ("api_key", "TEXT")], ["key"]
            ),
        ]
    )
    result = build_schema_relation_hints(schema)
    assert result["hints"] == []
    assert any(
        h["reason"] == "sensitive_schema_context"
        for h in result["deferred_schema_context"]
    )


def test_stable_ids_caps_and_schema_immutability():
    schema = SchemaContext(
        tables=[
            _table("p", [("id", "TEXT")], ["id"]),
            _table("c", [("key", "TEXT"), ("id", "TEXT")], ["key"]),
            _table("d", [("key2", "TEXT"), ("id", "TEXT")], ["key2"]),
        ]
    )
    before = copy.deepcopy(schema.model_dump())
    full = build_schema_relation_hints(schema)
    limited = build_schema_relation_hints(schema, maximum_hints=1)
    assert full == build_schema_relation_hints(schema)
    assert before == schema.model_dump()
    assert limited["total_hint_count"] > 1
    assert limited["returned_hint_count"] == 1 and limited["truncated_hint_count"] > 0
    assert (
        limited["scope_policy"]
        == "context_only_does_not_expand_selected_extraction_scope"
    )


def test_declared_fk_can_use_unrelated_column_names_without_lexical_alias():
    schema = SchemaContext(
        tables=[
            _table("x", [("q7", "TEXT")], ["q7"]),
            _table("y", [("r1", "TEXT"), ("r2", "TEXT")], ["r1"]),
        ],
        foreign_keys=[
            ForeignKeyInfo(
                source_table="y",
                source_columns=["r2"],
                target_table="x",
                target_columns=["q7"],
            )
        ],
    )
    item = build_schema_relation_hints(schema)["hints"][0]
    assert item["source_columns"] == ["r2"] and item["target_columns"] == ["q7"]
    assert item["basis"] == "declared_foreign_key_schema"
    assert item["endpoint_binding_bases"] == ["declared_foreign_key_column"]
    assert not item["factual_relation_established"]


def test_too_wide_composite_identity_is_visibly_deferred_not_truncated_to_one_key():
    keys = [f"q{i}" for i in range(7)]
    schema = SchemaContext(
        tables=[
            _table("x", [(key, "TEXT") for key in keys], keys),
            _table("y", [(key, "TEXT") for key in keys] + [("k", "TEXT")], ["k"]),
        ]
    )
    result = build_schema_relation_hints(schema)
    assert result["hints"] == []
    assert result["search_truncated"] and not result["search_complete"]
    assert (
        result["deferred_schema_context"][0]["reason"] == "target_key_not_interpreted"
    )


@pytest.mark.parametrize("budget", [0, -1, True, 1.5])
def test_invalid_hint_budget_is_rejected(budget):
    with pytest.raises(ValueError, match="positive integer"):
        build_schema_relation_hints(SchemaContext(tables=[]), maximum_hints=budget)
