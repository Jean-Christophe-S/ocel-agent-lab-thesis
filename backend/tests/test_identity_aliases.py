"""Authored exact identity aliases retain scalar owners and audit all references."""

import json
import sqlite3
from types import SimpleNamespace

import pytest
from pydantic import ValidationError
from test_json_o2o_source import _case

from app.agents.sql_generation import SQLGenerationAgent
from app.domain.models import ExtractionBlueprint
from app.domain.object_identity import (
    identity_alias_row_audit,
    validate_identity_aliases,
)
from app.ocel.builder import OCELBuilder, intermediate_tables_from_sql_execution_results
from app.ocel.exporters import OCELExporter
from app.validation.materialized_data import MaterializedDataValidator
from app.validation.sql_execution import SQLExecutionTool
from app.validation.validators import BlueprintConsistencyValidator


def alias_case(tmp_path):
    manager, _, blueprint, path = _case(
        tmp_path, [["A-1", "B-1"], ["A-2", "B-1"]], namespace=True
    )
    with sqlite3.connect(path) as db:
        db.executescript(
            "CREATE TABLE registry(id TEXT PRIMARY KEY); "
            "INSERT INTO registry VALUES('A-1'),('A-2'),('A-unlinked');"
        )
    schema = manager.inspect_schema_discovery("case")
    data = blueprint.model_dump(mode="json")
    data["object_mappings"].append(
        {
            "object_type": "Registry",
            "source_table": "registry",
            "object_id_expression": "registry.id",
            "namespace_id": True,
        }
    )
    data["object_mappings"][0].update(
        identity_alias_of="Registry",
        identity_alias_interpretation={
            "status": "model_inferred",
            "confidence": "medium",
            "rationale": "Exact full reference IDs denote registry row identities.",
            "uncertainty": (
                "Membership is mechanical; the identity meaning remains inferred."
            ),
            "evidence_references": ["column:registry.id", "column:x.p"],
        },
    )
    return manager, schema, ExtractionBlueprint.model_validate(data), path


def _execute(case):
    manager, schema, blueprint, _ = case
    sql = SQLGenerationAgent().run(schema, blueprint)
    results = SQLExecutionTool(manager).execute_generated_sql("case", sql)
    return sql, results


def test_owner_population_namespace_and_source_grounded_endpoints_survive(tmp_path):
    case = alias_case(tmp_path)
    _, schema, blueprint, _ = case
    issues = BlueprintConsistencyValidator().validate(schema, blueprint)
    assert not [issue for issue in issues if issue.blocking], [
        (i.code, i.message) for i in issues
    ]
    sql, results = _execute(case)
    assert all(row.success for row in results), [row.error_message for row in results]
    objects = results[1].materialized_rows
    assert {(row["object_type"], row["object_id"]) for row in objects} == {
        ("Registry", "8:Registry:A-1"),
        ("Registry", "8:Registry:A-2"),
        ("Registry", "8:Registry:A-unlinked"),
        ("B", "1:B:B-1"),
    }
    assert {
        (row["object_type"], row["object_id"]) for row in results[2].materialized_rows
    } == {
        ("Registry", "8:Registry:A-1"),
        ("Registry", "8:Registry:A-2"),
    }
    assert {
        (
            row["object_type_1"],
            row["object_id_1"],
            row["object_type_2"],
            row["object_id_2"],
        )
        for row in results[3].materialized_rows
    } == {
        ("Registry", "8:Registry:A-1", "B", "1:B:B-1"),
        ("Registry", "8:Registry:A-2", "B", "1:B:B-1"),
    }
    alias_audit = next(
        a
        for a in results[1].diagnostics["row_accounting"]
        if a.get("origin") == "reference_identity_alias"
    )
    assert alias_audit["source_rows"] == 2
    assert alias_audit["unknown_reference_members"] == 0
    issues = MaterializedDataValidator().validate(schema, blueprint, sql, results)
    assert not [issue for issue in issues if issue.blocking], [
        (i.code, i.message) for i in issues
    ]
    tables = intermediate_tables_from_sql_execution_results(results)
    log = OCELBuilder().build(tables)
    paths = OCELExporter().export_all(log, tmp_path / "export", tables)
    with sqlite3.connect(paths["ocel2_sqlite"]) as db:
        assert db.execute(
            "SELECT source_pk FROM object_Registry ORDER BY source_pk"
        ).fetchall() == [
            ("A-1",),
            ("A-2",),
            ("A-unlinked",),
        ]
        assert db.execute("SELECT COUNT(*) FROM object_object").fetchone() == (2,)


@pytest.mark.parametrize(
    "bad",
    [
        ["A-unknown"],
        ["a-1"],
        ["A-1", {"id": "A-1"}],
        [None],
        "malformed",
        {"not": "an array"},
    ],
)
def test_unlinked_source_rows_cannot_hide_unknown_or_non_scalar_members(tmp_path, bad):
    case = alias_case(tmp_path)
    _, _, _, path = case
    with sqlite3.connect(path) as db:
        db.execute(
            "INSERT INTO x VALUES('unlinked', ?, NULL)",
            (bad if isinstance(bad, str) else json.dumps(bad),),
        )
    # Lowercase member belongs to the declared family only without a prefix;
    # exact identity comparison must still reject it rather than using NOCASE.
    if bad == ["a-1"]:
        case[2].object_mappings[0].reference_sources[0].value_prefix = None
        with sqlite3.connect(path) as db:
            db.execute("DELETE FROM x WHERE k <> 'unlinked'")
    _, results = _execute(case)
    assert not results[1].success
    assert (
        "Identity alias full-source membership audit failed" in results[1].error_message
    )


def test_ambiguous_owner_membership_blocks_even_for_unlinked_rows(tmp_path):
    case = alias_case(tmp_path)
    with sqlite3.connect(case[3]) as db:
        # Simulate a source changing after inspection; never trust a stale key claim.
        db.executescript(
            "ALTER TABLE registry RENAME TO old_registry; "
            "CREATE TABLE registry(id TEXT); "
            "INSERT INTO registry SELECT id FROM old_registry; "
            "INSERT INTO registry VALUES('A-1');"
        )
        db.execute("UPDATE x SET at=NULL WHERE k='0'")
    _, results = _execute(case)
    assert not results[1].success
    assert "ambiguous_reference_members" in results[1].error_message


@pytest.mark.parametrize(
    "owner_value,member,allowed",
    [
        ("001", "001", True),
        ("001", "1", False),
        (1, "1", True),
        (1, "001", False),
        (1, 1, False),
        ("A-1", "a-1", False),
        (sqlite3.Binary(b"1"), "1", False),
    ],
)
def test_membership_uses_complete_case_sensitive_serialized_scalar_identity(
    tmp_path,
    owner_value,
    member,
    allowed,
):
    case = alias_case(tmp_path)
    manager, schema, blueprint, path = case
    # No declared affinity (and NOCASE collation) deliberately stresses exact
    # runtime serialization instead of accepting SQLite equality coercions.
    with sqlite3.connect(path) as db:
        db.executescript(
            "DROP TABLE registry; CREATE TABLE registry(id PRIMARY KEY COLLATE NOCASE);"
        )
        db.execute("INSERT INTO registry VALUES(?)", (owner_value,))
        db.execute("DELETE FROM x")
        db.execute("INSERT INTO x VALUES('unlinked',?,NULL)", (json.dumps([member]),))
    schema = manager.inspect_schema_discovery("case")
    blueprint.object_mappings[0].reference_sources[0].value_prefix = None
    sql = SQLGenerationAgent().run(schema, blueprint)
    result = SQLExecutionTool(manager).execute_generated_sql("case", sql)[1]
    assert result.success is allowed
    if not allowed:
        assert (
            "Identity alias full-source membership audit failed" in result.error_message
        )


@pytest.mark.parametrize(
    "change",
    [
        "missing_owner",
        "self",
        "alias_owner",
        "cycle",
        "reference_owner",
        "no_interpretation",
        "not_reference",
        "no_alias",
    ],
)
def test_invalid_alias_structure_is_rejected(tmp_path, change):
    _, _, blueprint, _ = alias_case(tmp_path)
    data = blueprint.model_dump(mode="json")
    alias = data["object_mappings"][0]
    if change == "missing_owner":
        alias["identity_alias_of"] = "Missing"
    elif change == "self":
        alias["identity_alias_of"] = "A"
    elif change in {"alias_owner", "cycle"}:
        other = dict(alias, object_type="OtherAlias")
        if change == "cycle":
            other["identity_alias_of"] = "A"
        data["object_mappings"].append(other)
        alias["identity_alias_of"] = "OtherAlias"
    elif change == "reference_owner":
        alias["identity_alias_of"] = "B"
    elif change == "no_interpretation":
        alias.pop("identity_alias_interpretation")
    elif change == "not_reference":
        alias.pop("reference_sources")
    elif change == "no_alias":
        alias.pop("identity_alias_of")
    with pytest.raises((ValidationError, ValueError)):
        ExtractionBlueprint.model_validate(data)


@pytest.mark.parametrize(
    "expression",
    [
        "upper(registry.id)",
        "substr(registry.id,3)",
        "CAST(registry.id AS TEXT)",
        "registry.rowid",
    ],
)
def test_alias_owner_requires_untransformed_declared_primary_key(tmp_path, expression):
    _, schema, blueprint, _ = alias_case(tmp_path)
    blueprint.object_mappings[-1].object_id_expression = expression
    with pytest.raises(ValueError, match="exact single-column primary key"):
        SQLGenerationAgent().run(schema, blueprint)


@pytest.mark.parametrize(
    "change",
    [
        "missing_owner_citation",
        "out_of_scope_citation",
        "alias_attribute",
        "owner_without_pk",
        "scope",
    ],
)
def test_alias_scope_citations_and_attributes_are_explicitly_bounded(tmp_path, change):
    _, schema, blueprint, _ = alias_case(tmp_path)
    selection = None
    if change == "missing_owner_citation":
        blueprint.object_mappings[
            0
        ].identity_alias_interpretation.evidence_references = ["column:x.p"]
    elif change == "out_of_scope_citation":
        blueprint.object_mappings[
            0
        ].identity_alias_interpretation.evidence_references.append("column:y.k")
    elif change == "alias_attribute":
        from app.domain.models import AttributeMapping

        blueprint.attribute_mappings.append(
            AttributeMapping(
                target_scope="object",
                target_type="A",
                attribute_name="label",
                source_expression="x.k",
            )
        )
    elif change == "owner_without_pk":
        schema.get_table("registry").primary_key = []
    elif change == "scope":
        selection = SimpleNamespace(
            selected_candidate=SimpleNamespace(relevant_tables=["x", "y"])
        )
    with pytest.raises(ValueError):
        validate_identity_aliases(schema, blueprint, selection)


def test_legacy_mappings_keep_wire_shape_and_independent_reference_population(tmp_path):
    case = _case(tmp_path, [["A-1", "B-1"]], namespace=True)
    for mapping in case[2].object_mappings:
        assert "identity_alias_of" not in mapping.model_dump(mode="json")
        assert "identity_alias_interpretation" not in mapping.model_dump(mode="json")
    _, results = _execute(case)
    assert all(result.success for result in results)
    assert {row["object_id"] for row in results[1].materialized_rows} == {
        "1:A:A-1",
        "1:B:B-1",
    }


@pytest.mark.parametrize(
    "owner_namespace,alias_namespace", [(False, True), (True, False)]
)
def test_owner_controls_namespace_even_when_alias_namespace_differs(
    tmp_path,
    owner_namespace,
    alias_namespace,
):
    case = alias_case(tmp_path)
    case[2].object_mappings[0].namespace_id = alias_namespace
    case[2].object_mappings[-1].namespace_id = owner_namespace
    _, results = _execute(case)
    assert all(result.success for result in results)
    prefix = "8:Registry:" if owner_namespace else ""
    assert {
        row["object_id"]
        for row in results[1].materialized_rows
        if row["object_type"] == "Registry"
    } == {prefix + value for value in ("A-1", "A-2", "A-unlinked")}
    assert {row["object_id"] for row in results[2].materialized_rows} == {
        prefix + "A-1",
        prefix + "A-2",
    }
    assert {row["object_id_1"] for row in results[3].materialized_rows} == {
        prefix + "A-1",
        prefix + "A-2",
    }
    assert {row["object_type_1"] for row in results[3].materialized_rows} == {
        "Registry"
    }


def test_full_source_audit_indexes_serialized_owner_identities_once(tmp_path):
    _, _, blueprint, path = alias_case(tmp_path)
    alias = blueprint.object_mappings[0]
    query = identity_alias_row_audit(blueprint, alias, alias.reference_sources[0])[
        "sql"
    ]
    with sqlite3.connect(path) as db:
        db.row_factory = sqlite3.Row
        db.execute("DELETE FROM registry")
        db.execute("ALTER TABLE registry ADD COLUMN raw_id TEXT")
        db.executemany(
            "INSERT INTO registry(id) VALUES(?)", [(f"A-{i}",) for i in range(3000)]
        )
        db.execute("DELETE FROM x")
        db.executemany(
            "INSERT INTO x VALUES(?,?,NULL)",
            [
                (
                    str(row),
                    json.dumps([f"A-{(row * 20 + item) % 3000}" for item in range(20)]),
                )
                for row in range(600)
            ],
        )
        plan = [row["detail"] for row in db.execute("EXPLAIN QUERY PLAN " + query)]
        assert sum("SCAN registry" in step for step in plan) == 1, plan
        assert any(
            "SEARCH __ocel_alias_identities USING AUTOMATIC" in step for step in plan
        ), plan
        steps = [0]

        def progress():
            steps[0] += 1
            return int(steps[0] > 5000)  # Bound work, not machine-dependent time.

        db.set_progress_handler(progress, 1000)
        audit = dict(db.execute(query).fetchone())
        assert audit["source_rows"] == 600
        assert audit["unknown_reference_members"] == 0
        assert audit["ambiguous_reference_members"] == 0
        assert steps[0] < 5000
