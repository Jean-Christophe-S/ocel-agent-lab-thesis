"""Complete same-row tuple endpoints keep scalar serialization and safety gates."""

import sqlite3

import pytest
from pydantic import ValidationError
from test_explicit_o2o_source import execute, setup

from app.agents.sql_generation import SQLGenerationAgent
from app.domain.models import ExplicitRelationSource
from app.domain.source_identity import source_key_expression
from app.validation.semantic_coverage import source_coverage
from app.validation.source_reference_metadata import (
    complete_authored_scalar_reference_metadata,
)
from app.validation.validators import BlueprintConsistencyValidator


def composite_case(tmp_path, *, namespace=False, pair_rows=None):
    manager, _, path, blueprint = setup(tmp_path, json_source=False)
    with sqlite3.connect(path) as c:
        c.executescript(
            "CREATE TABLE a(tenant TEXT,k TEXT,happened TEXT,PRIMARY KEY(tenant,k));"
            "CREATE TABLE b(tenant TEXT,k TEXT,PRIMARY KEY(tenant,k));"
            "ALTER TABLE t2 ADD COLUMN lt TEXT; ALTER TABLE t2 ADD COLUMN rt TEXT;"
            "DELETE FROM t2;"
        )
        c.executemany(
            "INSERT INTO a VALUES(?,?,?)",
            [
                ("org:one", "same", "2026-01-01T00:00:00Z"),
                ("org", "one:same", "2026-01-02T00:00:00Z"),
                ("other", "same", "2026-01-03T00:00:00Z"),
            ],
        )
        c.executemany("INSERT INTO b VALUES(?,?)", [("one", "local"), ("two", "local")])
        c.executemany(
            "INSERT INTO t2(l,r,lt,rt) VALUES(?,?,?,?)",
            pair_rows
            or [
                ("same", "local", "org:one", "one"),
                ("one:same", "local", "org", "two"),
                ("same", "local", "other", "two"),
            ],
        )
    for obj, table in zip(blueprint.object_mappings, ("a", "b"), strict=True):
        obj.source_table = table
        obj.object_id_expression = source_key_expression(table, ["tenant", "k"])
        obj.namespace_id = namespace
        obj.reference_sources = []
    event = blueprint.event_mappings[0]
    event.source_table = "a"
    event.event_id_expression = source_key_expression("a", ["tenant", "k"])
    event.event_source_key_expression = event.event_id_expression
    event.timestamp_expression = "a.happened"
    blueprint.event_to_object_mappings[
        0
    ].object_id_expression = event.event_id_expression
    mapping = blueprint.object_to_object_mappings[0]
    mapping.source_object_id_expression = source_key_expression("t2", ["lt", "l"])
    mapping.target_object_id_expression = source_key_expression("t2", ["rt", "r"])
    mapping.relation_source = ExplicitRelationSource(
        source_table="t2",
        source_columns=["lt", "l"],
        target_columns=["rt", "r"],
        evidence_references=["column:t2." + v for v in ("lt", "l", "rt", "r")],
    )
    schema = manager.inspect_schema_discovery("opaque")
    return manager, schema, path, blueprint


@pytest.mark.parametrize("namespace", [False, True])
@pytest.mark.parametrize("composite_target", [False, True])
def test_complete_composite_pairs_bind_namespaced_objects_without_local_id_collisions(
    tmp_path, namespace, composite_target
):
    case = composite_case(tmp_path, namespace=namespace)
    _, schema, path, blueprint = case
    if not composite_target:
        blueprint.object_mappings[1].object_id_expression = "b.tenant"
        mapping = blueprint.object_to_object_mappings[0]
        mapping.target_object_id_expression = "t2.rt"
        recipe = mapping.relation_source.model_dump()
        recipe.pop("target_columns")
        recipe["target_column"] = "rt"
        recipe["evidence_references"].remove("column:t2.r")
        mapping.relation_source = ExplicitRelationSource.model_validate(recipe)
    before = path.read_bytes()
    issues = BlueprintConsistencyValidator().validate(schema, blueprint)
    assert not [i for i in issues if i.blocking]
    _, results, issues = execute(case)
    assert not [i for i in issues if i.blocking]
    assert len(results[3].materialized_rows) == 3
    assert len({row["object_id_1"] for row in results[3].materialized_rows}) == 3
    assert len({row["object_id_2"] for row in results[3].materialized_rows}) == 2
    audit = results[3].diagnostics["row_accounting"][0]
    assert audit["null_endpoint_rows"] == 0
    report = source_coverage(schema, blueprint)
    item = next(i for i in report["items"] if i.get("basis") == "typed_relation_source")
    assert item["source_columns"] == ["lt", "l"]
    assert item["target_columns"] == (["rt", "r"] if composite_target else ["rt"])
    assert path.read_bytes() == before
    serialized = blueprint.model_dump(mode="json")
    recipe = serialized["object_to_object_mappings"][0]["relation_source"]
    assert "source_column" not in recipe
    assert ("target_column" not in recipe) is composite_target


def test_null_tuple_member_is_absent_audited_and_never_serialized_as_real_identity(
    tmp_path,
):
    case = composite_case(
        tmp_path,
        pair_rows=[
            ("same", "local", "org:one", "one"),
            ("same", "local", None, "one"),
        ],
    )
    _, results, issues = execute(case)
    assert len(results[3].materialized_rows) == 1
    assert results[3].diagnostics["row_accounting"][0]["null_endpoint_rows"] == 1
    assert not [i for i in issues if i.blocking]


@pytest.mark.parametrize("endpoint", ["missing", ""])
def test_orphan_and_empty_tuple_members_remain_blocking(tmp_path, endpoint):
    case = composite_case(tmp_path, pair_rows=[("same", "local", "org:one", endpoint)])
    _, results, issues = execute(case)
    assert len(results[3].materialized_rows) == 1
    assert any(
        i.blocking and ("dangling" in i.code or "invalid_explicit" in i.code)
        for i in issues
    )


@pytest.mark.parametrize(
    "damage",
    [
        "fragment",
        "row_pk",
        "reorder",
        "literal",
        "unknown",
        "missing_citation",
        "extra_statement",
    ],
)
def test_partial_altered_unknown_or_uncited_composite_recipe_rejected(tmp_path, damage):
    _, schema, _, blueprint = composite_case(tmp_path)
    mapping = blueprint.object_to_object_mappings[0]
    if damage == "fragment":
        mapping.source_object_id_expression = "t2.l"
    elif damage == "row_pk":
        mapping.source_object_id_expression = "t2.rowid"
    elif damage == "reorder":
        mapping.source_object_id_expression = source_key_expression("t2", ["l", "lt"])
    elif damage == "literal":
        mapping.source_object_id_expression = (
            mapping.source_object_id_expression.replace("'real'", "'REAL'")
        )
    elif damage == "extra_statement":
        mapping.source_object_id_expression += "; SELECT 1"
    elif damage == "unknown":
        mapping.relation_source.source_columns = ["absent", "l"]
    else:
        mapping.relation_source.evidence_references.remove("column:t2.lt")
    with pytest.raises(ValueError, match="Explicit O2O"):
        SQLGenerationAgent().run(schema, blueprint)


@pytest.mark.parametrize(
    "changes",
    [
        {"source_column": "lt"},
        {"source_columns": []},
        {"source_columns": ["lt"]},
        {"source_columns": ["lt", "lt"]},
        {"source_columns": ["lt", "LT"]},
        {"source_columns": ["lt", "l || 1"]},
    ],
)
def test_ambiguous_or_incomplete_composite_shape_is_rejected(changes):
    value = dict(
        source_table="t2",
        source_columns=["lt", "l"],
        target_column="r",
        evidence_references=["column:t2.lt", "column:t2.l", "column:t2.r"],
    )
    value.update(changes)
    with pytest.raises(ValidationError):
        ExplicitRelationSource.model_validate(value)


def test_scalar_recipe_shape_and_metadata_completion_remain_compatible(tmp_path):
    _, _, _, scalar = setup(tmp_path)
    recipe = scalar.object_to_object_mappings[0].relation_source.model_dump(mode="json")
    assert set(recipe) == {
        "source_table",
        "source_column",
        "target_column",
        "evidence_references",
    }


def test_composite_recipe_is_not_reinterpreted_by_scalar_metadata_completion(tmp_path):
    _, schema, _, blueprint = composite_case(tmp_path)
    mapping = blueprint.object_to_object_mappings[0]
    mapping.qualifier = "lt"
    for field in (
        "predicate_namespace_version",
        "relation_type",
        "inverse_relation_type",
        "canonical_direction",
        "relation_description",
    ):
        setattr(mapping, field, None)
    before = blueprint.to_json()
    completed, audit = complete_authored_scalar_reference_metadata(
        schema, blueprint, None
    )
    assert completed.to_json() == before
    assert audit["completed_this_pass_count"] == 0
    assert audit["decisions"] == []


def test_literal_family_filters_do_not_hide_serialized_tuple_orphans(tmp_path):
    from app.validation.explicit_o2o import explicit_pair_conditions

    _, _, _, blueprint = composite_case(tmp_path)
    obj = blueprint.object_mappings[0]
    obj.reference_sources = [
        {
            "source_table": "a",
            "json_column": "tenant",
            "value_prefix": "literal-family-",
            "evidence_references": ["column:a.tenant"],
        }
    ]
    present, family = explicit_pair_conditions(
        blueprint, blueprint.object_to_object_mappings[0]
    )
    assert family == "1=1"
    assert "t2.lt IS NOT NULL" in present
    assert "t2.l IS NOT NULL" in present
