"""Qualified E2O facts form a set; each raw representation remains auditable."""

import copy
import json
import sqlite3

import pytest

from app.domain.models import MaterializedRowsReference, SQLExecutionResult
from app.ocel import (
    OCELBuilder,
    OCELExporter,
    OCELQualityReporter,
    intermediate_tables_from_sql_execution_results,
)
from app.ocel.exporters import OCEL2ExportError
from app.ocel.relation_identity import reconcile_e2o_rows
from app.validation.materialized_data import MaterializedDataValidator
from app.workflow.runner import WorkflowRunner
from app.workflow.schemas import WorkflowRunRequest
from app.workflow.storage import load_sql_execution_results


def _row(event="e", obj="o", qualifier="observed", **extra):
    return {"event_id": event, "object_id": obj, "qualifier": qualifier, **extra}


def _result(index, name, rows):
    return SQLExecutionResult(
        statement_index=index,
        sql="SELECT 1",
        success=True,
        intermediate_table_name=name,
        materialized_rows=rows,
        row_count=len(rows),
        execution_time_ms=0,
    )


def test_exact_fact_preserves_occurrences_and_distinct_qualifiers_and_endpoints():
    rows = [
        _row(source_pk="r1"),
        _row(source_pk="r2"),
        _row(qualifier="reference"),
        _row(qualifier="Observed"),
        _row(qualifier=""),
        _row(event="other:e"),
        _row(obj="other:o"),
    ]
    before = copy.deepcopy(rows)
    canonical, audit = reconcile_e2o_rows(rows)
    assert canonical == [rows[0], *rows[2:]]
    assert audit["raw_row_count"] == 7
    assert audit["distinct_fact_count"] == 6
    assert audit["duplicate_source_row_count"] == audit["duplicate_fact_count"] == 1
    assert [
        o["source_row"]["source_pk"]
        for o in audit["duplicate_lineage"][0]["occurrences"]
    ] == ["r1", "r2"]
    assert rows == before
    assert reconcile_e2o_rows(canonical)[0] == canonical
    assert reconcile_e2o_rows(canonical)[1]["duplicate_source_row_count"] == 0


@pytest.mark.parametrize(
    "changes",
    [
        {"qualifier": None},
        {"qualifier": 1},
        {"qualifier": []},
        {"event_id": None},
        {"event_id": ""},
        {"object_id": []},
        {"object_type": None},
        {"object_type": []},
        {"event_type": ""},
    ],
)
def test_malformed_rows_are_not_reconciled(changes):
    rows = [_row(**changes), _row(**changes)]
    canonical, audit = reconcile_e2o_rows(rows)
    assert canonical == rows
    assert not audit["duplicate_source_row_count"]


@pytest.mark.parametrize("field", ["event_type", "object_type"])
def test_later_conflicting_type_claim_keeps_entire_group(field):
    rows = [_row(**{field: "A"}), _row(**{field: "A"}), _row(**{field: "B"})]
    canonical, audit = reconcile_e2o_rows(rows)
    assert canonical == rows
    assert audit["conflicting_fact_count"] == 1
    assert not audit["duplicate_source_row_count"]
    assert len(audit["conflicting_facts"][0]["occurrences"]) == 3


def test_singleton_raw_type_claims_are_order_independent_without_mutating_rows():
    untyped = _row()
    typed = _row(event_type="Observation", object_type="Record")
    for rows in ([untyped, typed], [typed, untyped]):
        before = copy.deepcopy(rows)
        canonical, audit = reconcile_e2o_rows(rows)
        assert canonical == [typed]
        assert audit["duplicate_source_row_count"] == 1
        assert not audit["conflicting_fact_count"]
        assert rows == before
        assert audit["duplicate_lineage"][0]["occurrences"][0]["source_row"] == rows[0]
    _, completed = reconcile_e2o_rows([untyped, typed])
    assert completed["type_claim_completion_fact_count"] == 1
    assert "event_type" not in untyped and "object_type" not in untyped


def test_each_saved_occurrence_keeps_statement_row_and_materialization_path():
    result = _result(3, "event_object_relations", [_row(), _row()])
    result.materialized_rows_reference = MaterializedRowsReference(
        path="materialized_rows.sqlite",
        statement_index=3,
        row_count=2,
    )
    results = [
        result,
        _result(8, "event_object_relations", [_row(), _row(obj="other")]),
    ]
    before = [r.model_dump(mode="json") for r in results]
    tables = intermediate_tables_from_sql_execution_results(results)
    assert len(tables.event_object_relations) == 2
    occurrences = tables.metadata["qualified_e2o_reconciliation"]["duplicate_lineage"][
        0
    ]["occurrences"]
    assert [(o["statement_index"], o["row_index"]) for o in occurrences] == [
        (3, 0),
        (3, 1),
        (8, 0),
    ]
    assert occurrences[0]["materialization_path"] == "materialized_rows.sqlite"
    assert occurrences[2]["artifact"] == "sql_execution_results.json"
    assert [r.model_dump(mode="json") for r in results] == before


@pytest.fixture
def complete_run(tmp_path):
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    state = runner.create_run(
        WorkflowRunRequest(
            run_id="e2o-control",
            manual_process_selection=False,
        )
    )
    assert state.status == "completed"
    directory = tmp_path / "runs" / state.run_id
    results = load_sql_execution_results(
        directory,
        directory / "sql_execution_results.json",
        hydrate=True,
    )
    return state, results


def test_validation_builder_quality_and_export_use_same_qualified_set(
    complete_run, tmp_path
):
    state, results = complete_run
    original = next(
        r for r in results if r.intermediate_table_name == "event_object_relations"
    )
    count = len(original.materialized_rows)
    first = original.materialized_rows[0]
    raw = [
        *original.materialized_rows,
        dict(first),
        {**first, "qualifier": "other-role"},
    ]
    modified = [
        r.model_copy(
            update={
                "materialized_rows": raw,
                "row_count": len(raw),
                "materialized_rows_reference": None,
            }
        )
        if r is original
        else r
        for r in results
    ]
    before = [r.model_dump(mode="json") for r in modified]
    issues = MaterializedDataValidator().validate(
        state.schema_context,
        state.extraction_blueprint,
        state.sql_generation_result,
        modified,
        state.process_selection,
    )
    assert not [i for i in issues if i.blocking]
    assert not [i for i in issues if i.code == "mapping_duplicate_rows"]
    warning = next(i for i in issues if i.code == "duplicate_qualified_e2o_reconciled")
    assert not warning.blocking and warning.observed["duplicate_source_row_count"] == 1
    assert warning.observed["raw_row_count"] == count + 2
    tables = intermediate_tables_from_sql_execution_results(modified)
    log = OCELBuilder().build(tables)
    assert len(log.event_object_relations) == count + 1
    assert (
        log.metadata["qualified_e2o_reconciliation"]["duplicate_source_row_count"] == 1
    )
    paths = OCELExporter().export_all(log, tmp_path / "reconciled", tables)
    report = OCELQualityReporter().generate(
        ocel_log=log,
        intermediate_tables=tables,
        blueprint=state.extraction_blueprint,
        process_selection=state.process_selection,
        candidate_coverage_report=state.candidate_coverage_report,
        blueprint_coverage_report=state.blueprint_coverage_report,
        candidate_repair_history=state.candidate_repair_history,
        blueprint_repair_history=state.repair_history,
        sqlite_path=paths["ocel2_sqlite"],
    )
    summary = report.semantic_coverage["event_object_relation_reconciliation"]
    assert summary["raw_row_count"] == count + 2
    assert summary["distinct_fact_count"] == count + 1
    assert "duplicate_lineage" not in summary
    with sqlite3.connect(paths["ocel2_sqlite"]) as db:
        assert (
            db.execute("SELECT COUNT(*) FROM event_object").fetchone()[0] == count + 1
        )
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
        assert (
            db.execute(
                "SELECT COUNT(*) FROM event_object WHERE ocel_qualifier='other-role'"
            ).fetchone()[0]
            == 1
        )
    exported = json.loads(paths["ocel_internal_json"].read_text("utf-8"))
    assert (
        exported["metadata"]["qualified_e2o_reconciliation"][
            "duplicate_source_row_count"
        ]
        == 1
    )
    assert [r.model_dump(mode="json") for r in modified] == before


@pytest.mark.parametrize("fault", ["orphan", "conflicting_types", "invalid_type"])
def test_reconciliation_never_masks_blocking_rows(complete_run, tmp_path, fault):
    state, results = complete_run
    original = next(
        r for r in results if r.intermediate_table_name == "event_object_relations"
    )
    first = dict(original.materialized_rows[0])
    if fault == "orphan":
        first["object_id"] = "absent-object"
    elif fault == "conflicting_types":
        first["object_type"] = "different-type"
    else:
        first["object_type"] = None
    raw = [*original.materialized_rows, first, dict(first)]
    modified = [
        r.model_copy(
            update={
                "materialized_rows": raw,
                "row_count": len(raw),
                "materialized_rows_reference": None,
            }
        )
        if r is original
        else r
        for r in results
    ]
    issues = MaterializedDataValidator().validate(
        state.schema_context,
        state.extraction_blueprint,
        state.sql_generation_result,
        modified,
        state.process_selection,
    )
    assert any(i.blocking for i in issues)
    tables = intermediate_tables_from_sql_execution_results(modified)
    with pytest.raises(OCEL2ExportError):
        OCELExporter().export_ocel2_sqlite(tables, tmp_path / "must-not-export.sqlite")
