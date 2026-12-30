"""Literal scalar IDs can reference a JSON identity union without creating nodes."""

import sqlite3

import pytest
from test_json_o2o_source import _case, _execute

from app.agents.sql_generation import SQLGenerationAgent
from app.domain.models import EventObjectMapping, JoinPath, JoinStep
from app.validation.schema_evidence import build_schema_evidence_catalog
from app.validation.validators import BlueprintConsistencyValidator


def scalar_case(tmp_path, *, orphan=False, joined=True):
    manager, _, blueprint, source = _case(tmp_path, [["A-1", "B-1"], ["A-2", "B-1"]])
    with sqlite3.connect(source) as connection:
        connection.executescript(
            "CREATE TABLE links(id INTEGER PRIMARY KEY, event_id TEXT "
            "REFERENCES x(k), asset_id TEXT);"
            "ALTER TABLE x ADD COLUMN scalar_id TEXT;"
        )
        target = "A-missing" if orphan else "A-2"
        connection.executemany("INSERT INTO links VALUES (?,?,?)", [
            (1, "0", target), (2, "0", target), (3, "1", "A-1"),
        ])
        connection.execute("UPDATE x SET scalar_id=? WHERE k='0'", (target,))
        connection.execute("UPDATE x SET scalar_id='A-1' WHERE k='1'")
    schema = manager.inspect_schema_discovery("case")
    mapping = EventObjectMapping(
        event_type="Seen", object_type="A",
        object_id_expression="links.asset_id" if joined else "x.scalar_id",
        qualifier="reference", qualifier_kind="object_role",
        role_namespace_version="1.0", role_key="reference",
    )
    if joined:
        candidate, = build_schema_evidence_catalog(schema).paths_between("x", "links")
        mapping.path_candidate_id = candidate.evidence_id
        mapping.join_path = "observed_links"
        blueprint.join_paths = [JoinPath(
            name="observed_links", base_table="x",
            joins=[JoinStep(table="links", condition="links.event_id = x.k")],
        )]
    blueprint.event_to_object_mappings.append(mapping)
    return manager, schema, blueprint, source


@pytest.mark.parametrize("joined", [False, True])
def test_scalar_reference_preserves_global_identity_and_complete_join_checks(
    tmp_path, joined,
):
    case = scalar_case(tmp_path, joined=joined)
    _, schema, blueprint, source = case
    before = source.read_bytes()
    issues = BlueprintConsistencyValidator().validate(schema, blueprint)
    assert not [issue for issue in issues if issue.blocking]
    _, results, issues = _execute(case)
    assert not [issue for issue in issues if issue.blocking]
    assert len(results[0].materialized_rows) == 2
    assert {row["object_id"] for row in results[1].materialized_rows} == {
        "A-1", "A-2", "B-1",
    }
    scalar_rows = [row for row in results[2].materialized_rows
                   if row["qualifier"] == "reference"]
    assert {(row["event_id"], row["object_id"]) for row in scalar_rows} == {
        ("0", "A-2"), ("1", "A-1"),
    }
    assert len(scalar_rows) == 2  # Two ledger lines do not duplicate one E2O fact.
    assert source.read_bytes() == before


@pytest.mark.parametrize("joined", [False, True])
def test_missing_scalar_identity_stays_visible_and_blocks_materialization(
    tmp_path, joined,
):
    case = scalar_case(tmp_path, orphan=True, joined=joined)
    _, results, issues = _execute(case)
    assert any(row["object_id"] == "A-missing"
               for row in results[2].materialized_rows)
    assert not any(row["object_id"] == "A-missing"
                   for row in results[1].materialized_rows)
    assert any(issue.code == "dangling_materialized_e2o_object" and issue.blocking
               for issue in issues)


def test_cross_table_binding_still_requires_a_valid_catalog_path(tmp_path):
    _, schema, blueprint, _ = scalar_case(tmp_path)
    blueprint.event_to_object_mappings[-1].path_candidate_id = "unknown:path"
    issues = BlueprintConsistencyValidator().validate(schema, blueprint)
    assert any(issue.code == "relation_path_candidate_unknown" and issue.blocking
               for issue in issues)
    blueprint.event_to_object_mappings[-1].join_path = None
    with pytest.raises(ValueError, match="needs a join path"):
        SQLGenerationAgent().run(schema, blueprint)


@pytest.mark.parametrize("expression", ["upper(links.asset_id)", "x.unknown_column"])
def test_computed_or_unknown_identity_bindings_do_not_bypass_source_contract(
    tmp_path, expression,
):
    _, schema, blueprint, _ = scalar_case(tmp_path)
    blueprint.event_to_object_mappings[-1].object_id_expression = expression
    with pytest.raises(ValueError):
        SQLGenerationAgent().run(schema, blueprint)
