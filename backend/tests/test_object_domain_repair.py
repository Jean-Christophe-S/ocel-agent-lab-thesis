import json
import sqlite3

import pytest
from test_explicit_o2o_source import setup

from app.agents.sql_generation import SQLGenerationAgent
from app.domain.models import (
    AttributeMapping,
    EventObjectMapping,
    ProcessCandidate,
    ProcessSelection,
)
from app.validation import MaterializedDataValidator, SQLExecutionTool
from app.validation.blueprint_repair import apply_blueprint_repair_plan
from app.validation.fact_preservation import compare_repair_facts
from app.validation.object_domain_repair import object_domain_repair_plan


def fixture(tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    manager, _, path, blueprint = setup(tmp_path, json_source=False)
    with sqlite3.connect(path) as connection:
        connection.executescript(
            "ALTER TABLE t0 ADD COLUMN ref TEXT; UPDATE t0 SET ref='B-2';"
            "ALTER TABLE t1 ADD COLUMN ref TEXT; UPDATE t1 SET ref='B-1';"
            "CREATE TABLE impostor(id TEXT); "
            "INSERT INTO impostor VALUES('B-1'),('B-2');"
        )
    schema = manager.inspect_schema_discovery("opaque")
    blueprint.object_mappings[1].object_id_expression = "t1.ref"
    blueprint.event_to_object_mappings.append(
        EventObjectMapping(
            event_type="Observation",
            object_type="B",
            object_id_expression="t0.ref",
            qualifier="participant",
            qualifier_kind="object_role",
            role_namespace_version="1.0",
            role_key="participant",
        )
    )
    candidate = ProcessCandidate(
        name=blueprint.target_process,
        description="Observed scalar reference population",
        relevant_tables=schema.table_names,
        main_object_types=["A", "B"],
        possible_event_types=["Observation"],
        confidence=1,
    )
    selection = ProcessSelection(
        selected_process_name=candidate.name,
        selection_mode="automatic",
        justification="Fixed fixture scope",
        selected_candidate=candidate,
    )
    return manager, schema, path, blueprint, selection


def execute(case, blueprint=None):
    manager, schema, _, original, selection = case
    blueprint = blueprint or original
    sql = SQLGenerationAgent().run(schema, blueprint)
    results = SQLExecutionTool(manager).execute_generated_sql("opaque", sql)
    assert all(result.success for result in results)
    issues = MaterializedDataValidator().validate(
        schema, blueprint, sql, results, selection
    )
    return sql, results, issues


def plan_for(case, results, issues, **kwargs):
    manager, schema, _, blueprint, selection = case
    return object_domain_repair_plan(
        datasets=manager,
        dataset_id="opaque",
        schema=schema,
        selection=selection,
        blueprint=blueprint,
        execution_results=results,
        issues=issues,
        **kwargs,
    )


def test_exact_authored_domain_corrects_existing_population_without_losing_facts(
    tmp_path,
):
    case = fixture(tmp_path)
    manager, _, path, blueprint, _ = case
    original = path.read_bytes()
    _, results, issues = execute(case)
    orphan = next(
        issue for issue in issues if issue.code == "dangling_materialized_e2o_object"
    )
    assert orphan.affected_object_types == ["B"]
    assert {"object:B", "e2o:Observation:B"} <= set(orphan.affected_mapping_ids)
    witness_path = tmp_path / "witness.json"
    plan, witness = plan_for(case, results, issues, witness_path=witness_path)
    assert plan is not None and witness["verified"]
    assert witness["chosen"]["source_table"] == "t2"
    assert witness["chosen"]["source_column"] == "r"
    assert witness["chosen"]["metrics"]["missing_count"] == 0
    assert all(record["source_table"] != "impostor" for record in witness["candidates"])
    assert json.loads(witness_path.read_text())["limits"]["candidates"] == 12
    repaired, _ = apply_blueprint_repair_plan(blueprint, plan)
    _, after_results, after_issues = execute(case, repaired)
    assert not any(
        issue.code.startswith("dangling_materialized") for issue in after_issues
    )
    source_hash = manager.source_provenance("opaque").sha256
    assert not compare_repair_facts(results, after_results, blueprint, repaired)[
        "passed"
    ]
    check = compare_repair_facts(
        results,
        after_results,
        blueprint,
        repaired,
        object_domain_witness=witness,
        source_sha256=source_hash,
    )
    assert check["passed"] and check["witnessed_object_provenance_moves"] == ["B"]
    assert path.read_bytes() == original


@pytest.mark.parametrize(
    "unsafe",
    [
        "extras",
        "lost_ids",
        "outscope",
        "blob",
        "transformed",
        "attrs",
        "primary_key",
        "nested_fk",
        "outgoing_fk",
    ],
)
def test_unproven_or_source_dependent_canonical_moves_are_refused(tmp_path, unsafe):
    case = fixture(tmp_path)
    _, schema, path, blueprint, selection = case
    if unsafe == "extras":
        with sqlite3.connect(path) as connection:
            connection.execute("INSERT INTO t2 VALUES(NULL, 'B-extra')")
    elif unsafe == "lost_ids":
        with sqlite3.connect(path) as connection:
            connection.execute("DELETE FROM t2 WHERE r='B-1'")
    elif unsafe == "outscope":
        selection.selected_candidate.relevant_tables.remove("t2")
    elif unsafe == "blob":
        next(
            c for c in schema.get_table("t2").columns if c.name == "r"
        ).data_type = "BLOB"
    elif unsafe == "transformed":
        blueprint.event_to_object_mappings[-1].object_id_expression = "upper(t0.ref)"
    elif unsafe == "attrs":
        blueprint.attribute_mappings.append(
            AttributeMapping(
                target_scope="object",
                target_type="B",
                attribute_name="data",
                source_expression="t1.p",
            )
        )
    elif unsafe == "primary_key":
        next(
            c for c in schema.get_table("t1").columns if c.name == "ref"
        ).is_primary_key = True
    elif unsafe == "nested_fk":
        from app.domain.models import ForeignKeyInfo

        schema.get_table("t0").foreign_keys.append(
            ForeignKeyInfo(
                source_table="t0",
                source_columns=["ref"],
                target_table="t1",
                target_columns=["ref"],
            )
        )
    elif unsafe == "outgoing_fk":
        from app.domain.models import ForeignKeyInfo

        schema.get_table("t1").foreign_keys.append(
            ForeignKeyInfo(
                source_table="t1",
                source_columns=["ref"],
                target_table="impostor",
                target_columns=["id"],
            )
        )
    # These refusal conditions must be checked even when saved diagnostics and
    # complete rows came from the preceding valid executable plan.
    saved = (
        fixture(tmp_path / "saved")
        if unsafe in {"blob", "transformed", "attrs"}
        else case
    )
    _, results, issues = execute(saved)
    plan, witness = plan_for(case, results, issues)
    assert plan is None and not witness["verified"]


def test_truncated_rows_or_duplicate_statement_domains_cannot_prove_coverage(tmp_path):
    case = fixture(tmp_path)
    _, results, issues = execute(case)
    incomplete = [
        r.model_copy(update={"materialized_rows": [], "preview_rows": []})
        if r.intermediate_table_name == "objects"
        else r
        for r in results
    ]
    assert plan_for(case, incomplete, issues)[0] is None
    assert plan_for(case, [*results, results[1]], issues)[0] is None


def test_witness_is_bound_to_source_blueprint_and_exact_resulting_domain(tmp_path):
    case = fixture(tmp_path)
    manager, _, _, blueprint, _ = case
    _, before, issues = execute(case)
    plan, witness = plan_for(case, before, issues)
    repaired, _ = apply_blueprint_repair_plan(blueprint, plan)
    _, after, _ = execute(case, repaired)
    source_hash = manager.source_provenance("opaque").sha256
    for tampered in [
        {**witness, "source_sha256": "different"},
        {**witness, "before_signature": "different"},
        {**witness, "expected_domain_sha256": "different"},
    ]:
        assert not compare_repair_facts(
            before,
            after,
            blueprint,
            repaired,
            object_domain_witness=tampered,
            source_sha256=source_hash,
        )["passed"]
    lost = [
        r.model_copy(
            update={
                "materialized_rows": [
                    row for row in r.materialized_rows if row.get("object_id") != "B-2"
                ],
                "row_count": r.row_count - 1,
            }
        )
        if r.intermediate_table_name == "objects"
        else r
        for r in after
    ]
    assert not compare_repair_facts(
        before,
        lost,
        blueprint,
        repaired,
        object_domain_witness=witness,
        source_sha256=source_hash,
    )["passed"]


def test_domain_bounds_and_query_timeout_never_claim_complete_proof(
    tmp_path, monkeypatch
):
    from app.datasets.manager import DatasetError
    from app.validation import object_domain_repair

    case = fixture(tmp_path)
    _, results, issues = execute(case)
    with monkeypatch.context() as context:
        context.setattr(object_domain_repair, "MAX_DOMAIN_IDS", 1)
        plan, witness = plan_for(case, results, issues)
        assert plan is None and not witness["verified"] and not witness["candidates"]

    def timeout(*args, **kwargs):
        raise DatasetError("preview_query_timeout")

    monkeypatch.setattr(case[0], "execute_readonly_query", timeout)
    plan, witness = plan_for(case, results, issues)
    assert plan is None and not witness["verified"]
    assert all(
        candidate["status"] == "query_rejected" for candidate in witness["candidates"]
    )
