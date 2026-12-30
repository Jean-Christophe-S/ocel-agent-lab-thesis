"""Explicit tuple encodings bind existing identities without rewriting them."""

import json
import sqlite3

import pytest
from pydantic import ValidationError
from test_explicit_composite_o2o import composite_case
from test_explicit_o2o_source import execute, setup

from app.agents.sql_generation import SQLGenerationAgent
from app.domain.models import ExplicitRelationSource, ExtractionBlueprint
from app.domain.source_identity import source_key_expression
from app.validation.explicit_o2o import explicit_endpoint_expressions
from app.validation.semantic_coverage import source_coverage
from app.validation.validators import BlueprintConsistencyValidator


def encoded_case(
    tmp_path,
    *,
    source_encoding="json_array",
    target_encoding="json_array",
    namespace=False,
):
    manager, _, path, blueprint = composite_case(tmp_path, namespace=namespace)
    # No column affinity: SQLite INTEGER 1 and TEXT '1' must remain distinct.
    with sqlite3.connect(path) as connection:
        connection.executescript(
            "DROP TABLE a; DROP TABLE b; DROP TABLE t2;"
            "CREATE TABLE a(tenant,k,happened TEXT,PRIMARY KEY(tenant,k));"
            "CREATE TABLE b(tenant,k,PRIMARY KEY(tenant,k));"
            "CREATE TABLE t2(lt,l,rt,r);"
        )
        connection.executemany(
            "INSERT INTO a VALUES(?,?,?)",
            [
                (1, "same", "2026-01-01T00:00:00Z"),
                ("1", "same", "2026-01-02T00:00:00Z"),
                ("delimiter:;", "a,b", "2026-01-03T00:00:00Z"),
            ],
        )
        connection.executemany(
            "INSERT INTO b VALUES(?,?)", [(1, "asset"), ("1", "asset")]
        )
        connection.executemany(
            "INSERT INTO t2 VALUES(?,?,?,?)",
            [
                (1, "same", 1, "asset"),
                ("1", "same", "1", "asset"),
                ("delimiter:;", "a,b", "1", "asset"),
            ],
        )
    mapping = blueprint.object_to_object_mappings[0]
    recipe = mapping.relation_source.model_dump()
    for side, encoding in [("source", source_encoding), ("target", target_encoding)]:
        if encoding is not None:
            recipe[side + "_tuple_encoding"] = encoding
    mapping.relation_source = ExplicitRelationSource.model_validate(recipe)
    for obj, encoding in zip(
        blueprint.object_mappings, (source_encoding, target_encoding), strict=True
    ):
        obj.object_id_expression = (
            f"json_array({obj.source_table}.tenant, {obj.source_table}.k)"
            if encoding == "json_array"
            else source_key_expression(obj.source_table, ["tenant", "k"])
        )
    blueprint.event_to_object_mappings[
        0
    ].object_id_expression = blueprint.object_mappings[0].object_id_expression
    mapping.source_object_id_expression, mapping.target_object_id_expression = (
        explicit_endpoint_expressions(mapping)
    )
    return manager, manager.inspect_schema_discovery("opaque"), path, blueprint


@pytest.mark.parametrize("namespace", [False, True])
@pytest.mark.parametrize(
    "encodings",
    [("json_array", "json_array"), ("json_array", "typed_hex"), (None, "json_array")],
)
def test_json_tuple_pairs_bind_existing_mixed_type_objects_and_keep_identities(
    tmp_path, namespace, encodings
):
    case = encoded_case(
        tmp_path,
        source_encoding=encodings[0],
        target_encoding=encodings[1],
        namespace=namespace,
    )
    _, schema, path, blueprint = case
    before = path.read_bytes()
    object_ids = [obj.object_id_expression for obj in blueprint.object_mappings]
    assert not [
        i
        for i in BlueprintConsistencyValidator().validate(schema, blueprint)
        if i.blocking
    ]
    _, results, issues = execute(case)
    assert not [i for i in issues if i.blocking]
    rows = results[3].materialized_rows
    assert len(rows) == 3
    assert len({r["object_id_1"] for r in rows}) == 3
    assert len({r["object_id_2"] for r in rows}) == 2
    if encodings[0] == "json_array":
        prefix = "1:A:" if namespace else ""
        assert {r["object_id_1"] for r in rows} == {
            prefix + json.dumps(v, separators=(",", ":"))
            for v in [(1, "same"), ("1", "same"), ("delimiter:;", "a,b")]
        }
    assert [obj.object_id_expression for obj in blueprint.object_mappings] == object_ids
    assert path.read_bytes() == before
    assert ExtractionBlueprint.from_json(blueprint.to_json()) == blueprint
    assert any(
        i.get("basis") == "typed_relation_source"
        for i in source_coverage(schema, blueprint)["items"]
    )


@pytest.mark.parametrize("side", ["source", "target"])
@pytest.mark.parametrize(
    "damage",
    [
        "partial",
        "wrong_order",
        "extra_component",
        "cast",
        "concat",
        "alias",
        "extra_statement",
        "typed_hex",
    ],
)
def test_json_tuple_serializer_accepts_only_exact_ordered_raw_components(
    tmp_path, side, damage
):
    _, schema, _, blueprint = encoded_case(tmp_path)
    mapping = blueprint.object_to_object_mappings[0]
    columns = ["lt", "l"] if side == "source" else ["rt", "r"]
    left, right = ("t2." + c for c in columns)
    expression = {
        "partial": f"json_array({left})",
        "wrong_order": f"json_array({right}, {left})",
        "extra_component": f"json_array({left}, {right}, {left})",
        "cast": f"json_array(CAST({left} AS TEXT), {right})",
        "concat": f"{left} || ':' || {right}",
        "alias": f"json_array(other.{columns[0]}, other.{columns[1]})",
        "extra_statement": f"json_array({left}, {right}); SELECT 1",
        "typed_hex": source_key_expression("t2", columns),
    }[damage]
    setattr(mapping, side + "_object_id_expression", expression)
    with pytest.raises(ValueError, match="Explicit O2O"):
        SQLGenerationAgent().run(schema, blueprint)


@pytest.mark.parametrize("side", ["source", "target"])
@pytest.mark.parametrize("encoding", ["json_array", "typed_hex", "concat"])
def test_encoding_is_allowlisted_and_requires_composite_endpoint(side, encoding):
    recipe = dict(
        source_table="links",
        source_column="left_id",
        target_column="right_id",
        evidence_references=["table:links"],
    )
    recipe[side + "_tuple_encoding"] = encoding
    with pytest.raises(ValidationError):
        ExplicitRelationSource.model_validate(recipe)


@pytest.mark.parametrize("encoding", ["concat", "JSON_ARRAY", "json_array(x,y)"])
def test_unknown_composite_encoding_is_rejected(encoding):
    with pytest.raises(ValidationError):
        ExplicitRelationSource(
            source_table="links",
            source_columns=["kind", "local_id"],
            target_column="right_id",
            source_tuple_encoding=encoding,
            evidence_references=["table:links"],
        )


def test_absent_encoding_preserves_scalar_wire_and_typed_hex_sql(tmp_path):
    scalar_path = tmp_path / "scalar"
    scalar_path.mkdir()
    _, _, _, scalar = setup(scalar_path)
    recipe = scalar.object_to_object_mappings[0].relation_source.model_dump(mode="json")
    assert set(recipe) == {
        "source_table",
        "source_column",
        "target_column",
        "evidence_references",
    }
    typed_path = tmp_path / "typed"
    typed_path.mkdir()
    _, schema, _, blueprint = composite_case(typed_path)
    mapping = blueprint.object_to_object_mappings[0]
    before = SQLGenerationAgent().run(schema, blueprint)
    recipe = mapping.relation_source.model_dump()
    assert (
        "source_tuple_encoding" not in recipe and "target_tuple_encoding" not in recipe
    )
    mapping.relation_source = ExplicitRelationSource.model_validate(
        {
            **recipe,
            "source_tuple_encoding": "typed_hex",
            "target_tuple_encoding": "typed_hex",
        }
    )
    assert SQLGenerationAgent().run(schema, blueprint) == before


@pytest.mark.parametrize(
    "damage", ["null", "empty", "orphan", "missing_citation", "wrong_object_encoding"]
)
def test_json_tuple_full_validation_gates_remain_in_force(tmp_path, damage):
    case = encoded_case(tmp_path)
    _, schema, path, blueprint = case
    mapping = blueprint.object_to_object_mappings[0]
    if damage == "missing_citation":
        mapping.relation_source.evidence_references.remove("column:t2.lt")
        with pytest.raises(ValueError, match="Explicit O2O"):
            SQLGenerationAgent().run(schema, blueprint)
        return
    if damage == "wrong_object_encoding":
        blueprint.object_mappings[0].object_id_expression = source_key_expression(
            "a", ["tenant", "k"]
        )
        blueprint.event_to_object_mappings[
            0
        ].object_id_expression = blueprint.object_mappings[0].object_id_expression
    else:
        with sqlite3.connect(path) as connection:
            connection.execute(
                "INSERT INTO t2 VALUES(?,?,?,?)",
                (
                    {"null": None, "empty": "", "orphan": "unknown"}[damage],
                    "same",
                    1,
                    "asset",
                ),
            )
    _, results, issues = execute(case)
    audit = results[3].diagnostics["row_accounting"][0]
    if damage == "null":
        assert len(results[3].materialized_rows) == 3
        assert audit["null_endpoint_rows"] == 1
        assert not [i for i in issues if i.blocking]
    else:
        assert len(results[3].materialized_rows) == (
            3 if damage == "wrong_object_encoding" else 4
        )
        assert any(
            i.blocking and ("dangling" in i.code or "invalid_explicit" in i.code)
            for i in issues
        )


@pytest.mark.parametrize("tuple_side", ["source", "target"])
def test_json_tuple_and_scalar_endpoints_can_mix_without_scalar_encoding(
    tmp_path, tuple_side
):
    manager, _, path, blueprint = composite_case(tmp_path)
    mapping = blueprint.object_to_object_mappings[0]
    recipe = mapping.relation_source.model_dump()
    for side, obj in zip(("source", "target"), blueprint.object_mappings, strict=True):
        if side == tuple_side:
            recipe[side + "_tuple_encoding"] = "json_array"
            obj.object_id_expression = (
                f"json_array({obj.source_table}.tenant, {obj.source_table}.k)"
            )
        else:
            columns = recipe.pop(side + "_columns")
            recipe[side + "_column"] = columns[0]
            recipe["evidence_references"].remove("column:t2." + columns[1])
            obj.object_id_expression = f"{obj.source_table}.tenant"
    mapping.relation_source = ExplicitRelationSource.model_validate(recipe)
    mapping.source_object_id_expression, mapping.target_object_id_expression = (
        explicit_endpoint_expressions(mapping)
    )
    blueprint.event_to_object_mappings[
        0
    ].object_id_expression = blueprint.object_mappings[0].object_id_expression
    schema = manager.inspect_schema_discovery("opaque")
    _, results, issues = execute((manager, schema, path, blueprint))
    assert not [i for i in issues if i.blocking]
    assert len(results[3].materialized_rows) == 3


def test_copy_cannot_bypass_scalar_encoding_rejection(tmp_path):
    _, schema, _, blueprint = setup(tmp_path)
    mapping = blueprint.object_to_object_mappings[0]
    blueprint.object_to_object_mappings[0] = mapping.model_copy(
        update={
            "relation_source": mapping.relation_source.model_copy(
                update={"source_tuple_encoding": "json_array"}
            )
        }
    )
    with pytest.raises(ValueError, match="tuple encoding requires composite"):
        SQLGenerationAgent().run(schema, blueprint)
