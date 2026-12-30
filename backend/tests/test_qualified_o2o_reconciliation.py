"""Qualified edge facts have set identity; source occurrences remain inspectable."""

import copy
import sqlite3

import pytest

from app.domain.models import MaterializedRowsReference, SQLExecutionResult
from app.ocel import (
    OCELBuilder,
    OCELExporter,
    intermediate_tables_from_sql_execution_results,
)
from app.ocel.exporters import OCEL2ExportError
from app.ocel.relation_identity import reconcile_o2o_rows
from app.validation.materialized_data import MaterializedDataValidator
from app.workflow.runner import WorkflowRunner
from app.workflow.schemas import WorkflowRunRequest
from app.workflow.storage import load_sql_execution_results


def _row(source="a", target="b", qualifier="references", **extra):
    return {
        "object_id_1": source,
        "object_id_2": target,
        "qualifier": qualifier,
        **extra,
    }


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


def test_same_fact_keeps_all_occurrence_values_and_preserves_direction_and_qualifier():
    rows = [
        _row(source_time=0),
        _row(source_time=70),
        _row(source="b", target="a"),
        _row(qualifier="contains"),
        _row(source="other:a"),
        _row(qualifier=""),
    ]
    before = copy.deepcopy(rows)
    canonical, audit = reconcile_o2o_rows(rows)
    assert canonical == [rows[0], *rows[2:]]
    assert audit["raw_row_count"] == 6
    assert audit["distinct_fact_count"] == 5
    assert audit["duplicate_source_row_count"] == 1
    assert audit["duplicate_fact_count"] == 1
    occurrences = audit["duplicate_lineage"][0]["occurrences"]
    assert [item["input_row_index"] for item in occurrences] == [0, 1]
    assert [item["source_row"]["source_time"] for item in occurrences] == [0, 70]
    assert rows == before
    canonical_again, repeated_audit = reconcile_o2o_rows(canonical)
    assert canonical_again == canonical
    assert repeated_audit["duplicate_source_row_count"] == 0


def test_sql_conversion_lineage_uses_each_actual_statement_and_row_index():
    results = [
        _result(3, "object_object_relations", [_row()]),
        _result(8, "object_object_relations", [_row(), _row(target="c")]),
    ]
    before = [result.model_dump(mode="json") for result in results]
    tables = intermediate_tables_from_sql_execution_results(results)
    assert len(tables.object_object_relations) == 2
    audit = tables.metadata["qualified_o2o_reconciliation"]
    assert [
        (item["statement_index"], item["row_index"])
        for item in audit["duplicate_lineage"][0]["occurrences"]
    ] == [(3, 0), (8, 0)]
    assert [result.model_dump(mode="json") for result in results] == before


def test_invalid_qualifier_shapes_are_never_hidden_by_edge_reconciliation():
    rows = [_row(qualifier=None), _row(qualifier=None)]
    canonical, audit = reconcile_o2o_rows(rows)
    assert canonical == rows
    assert audit["duplicate_source_row_count"] == 0


def test_hydrated_repetition_retains_saved_materialization_path():
    result = _result(3, "object_object_relations", [_row(), _row()])
    result.materialized_rows_reference = MaterializedRowsReference(
        path="materialized_rows.sqlite", statement_index=3, row_count=2
    )
    tables = intermediate_tables_from_sql_execution_results([result])
    occurrences = tables.metadata["qualified_o2o_reconciliation"]["duplicate_lineage"][
        0
    ]["occurrences"]
    assert [item["row_index"] for item in occurrences] == [0, 1]
    assert all(
        item["materialization_path"] == "materialized_rows.sqlite"
        and item["statement_index"] == 3
        for item in occurrences
    )


def test_reconciled_duplicate_does_not_mask_an_orphan_export_error(tmp_path):
    results = [
        _result(
            0,
            "events",
            [
                {
                    "event_id": "e",
                    "activity": "Observe",
                    "timestamp": "2026-01-01T00:00:00Z",
                }
            ],
        ),
        _result(1, "objects", [{"object_id": "a", "object_type": "Record"}]),
        _result(
            2,
            "event_object_relations",
            [{"event_id": "e", "object_id": "a", "qualifier": "observed"}],
        ),
        _result(3, "object_object_relations", [_row(), _row()]),
    ]
    tables = intermediate_tables_from_sql_execution_results(results)
    assert len(tables.object_object_relations) == 1
    with pytest.raises(OCEL2ExportError, match="unknown target object ID"):
        OCELExporter().export_ocel2_sqlite(tables, tmp_path / "invalid.sqlite")


def test_full_validation_accepts_reconciled_facts_and_export_retains_all_distinct_edges(
    tmp_path,
):
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    state = runner.create_run(
        WorkflowRunRequest(run_id="o2o-control", manual_process_selection=False)
    )
    assert state.status == "completed"
    directory = tmp_path / "runs" / state.run_id
    results = load_sql_execution_results(
        directory, directory / "sql_execution_results.json", hydrate=True
    )
    o2o = next(
        result
        for result in results
        if result.intermediate_table_name == "object_object_relations"
    )
    assert o2o.materialized_rows
    original_count = len(o2o.materialized_rows)
    duplicated = [*o2o.materialized_rows, dict(o2o.materialized_rows[0])]
    modified = [
        result.model_copy(
            update={
                "materialized_rows": duplicated,
                "materialized_rows_reference": None,
                "row_count": len(duplicated),
            }
        )
        if result is o2o
        else result
        for result in results
    ]
    before = [result.model_dump(mode="json") for result in modified]
    issues = MaterializedDataValidator().validate(
        state.schema_context,
        state.extraction_blueprint,
        state.sql_generation_result,
        modified,
        state.process_selection,
    )
    assert not [issue for issue in issues if issue.blocking]
    warning = next(
        issue for issue in issues if issue.code == "duplicate_qualified_o2o_reconciled"
    )
    assert warning.observed["duplicate_source_row_count"] == 1
    assert warning.observed["distinct_fact_count"] == original_count
    tables = intermediate_tables_from_sql_execution_results(modified)
    log = OCELBuilder().build(tables)
    assert len(log.object_object_relations) == original_count
    assert (
        log.metadata["qualified_o2o_reconciliation"]["duplicate_source_row_count"] == 1
    )
    path = OCELExporter().export_ocel2_sqlite(tables, tmp_path / "reconciled.sqlite")
    with sqlite3.connect(path) as connection:
        assert (
            connection.execute("SELECT COUNT(*) FROM object_object").fetchone()[0]
            == original_count
        )
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
    assert [result.model_dump(mode="json") for result in modified] == before
