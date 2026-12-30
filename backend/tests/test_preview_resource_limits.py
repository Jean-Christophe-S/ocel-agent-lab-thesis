"""Incomplete or over-budget preview results never become valid diagnostics."""

import sqlite3
from time import monotonic

import pytest

from app.datasets.manager import DatasetError, DatasetManager
from app.datasets.models import QueryResult
from app.domain.models import ColumnInfo, SchemaContext, SQLGenerationResult, TableInfo
from app.evidence.models import EvidencePolicy
from app.validation.sql_preview import SQLPreviewExecutor


@pytest.fixture
def source(tmp_path):
    directory = tmp_path / "datasets" / "bounded"
    directory.mkdir(parents=True)
    (directory / "dataset.yaml").write_text(
        "id: bounded\nname: Bounded\ndescription: test\ndatabase: source.sqlite\n"
    )
    with sqlite3.connect(directory / "source.sqlite") as connection:
        connection.execute("CREATE TABLE items(id INTEGER PRIMARY KEY,payload TEXT)")
        connection.executemany(
            "INSERT INTO items VALUES(?,?)", [(i, "x" * 1024) for i in range(500)]
        )
    manager = DatasetManager(tmp_path / "datasets")
    schema = manager.inspect_schema_tier0("bounded")
    schema.get_table("items").row_count = 500
    return manager, schema


EXPENSIVE = (
    "SELECT SUM(a.id*b.id*c.id) AS event_id,'Observed' AS event_type "
    "FROM items a JOIN items b ON a.id<>b.id JOIN items c ON b.id<>c.id"
)


def test_native_sqlite_progress_timeout_stops_aggregate_and_connection_recovers(source):
    manager, _ = source
    start = monotonic()
    with pytest.raises(DatasetError, match="preview_query_timeout"):
        manager.execute_readonly_query("bounded", EXPENSIVE, timeout_milliseconds=10)
    assert monotonic() - start < 2
    assert (
        manager.execute_readonly_query(
            "bounded", "SELECT id FROM items LIMIT 1"
        ).row_count
        == 1
    )


@pytest.mark.parametrize(
    "limits,marker", [({"max_bytes": 64}, "byte"), ({"max_cells": 1}, "cell")]
)
def test_returned_byte_and_cell_caps_reject_without_truncating_to_success(
    source, limits, marker
):
    manager, _ = source
    with pytest.raises(DatasetError, match=f"preview_result_{marker}_budget_exceeded"):
        manager.execute_readonly_query(
            "bounded", "SELECT id,payload FROM items", limit=1, **limits
        )


def test_timeout_is_a_persisted_blocking_statement_budget_finding(source):
    manager, schema = source
    report = SQLPreviewExecutor(manager).run(
        "bounded",
        schema,
        SQLGenerationResult(
            mode="deterministic",
            generated_sql_statements=["-- intermediate_table: events\n" + EXPENSIVE],
        ),
        EvidencePolicy(sql_preview_timeout_milliseconds=10),
    )
    statement = report.statements[0]
    assert not statement.gate.allowed
    assert (
        statement.aggregate_diagnostics is None
        or not statement.aggregate_diagnostics.complete_for_reported_aggregates
    )
    issue = next(
        issue
        for issue in report.issues
        if issue.code == "sql_preview_resource_budget_exceeded"
    )
    assert issue.blocking and issue.suggested_repair_target == "none"
    assert (
        "Statement 1 (events)" in issue.message
        and "statement_milliseconds" in issue.message
    )
    assert issue.observed["resource_limits"]["statement_milliseconds"] == 10


def test_large_row_preview_is_reported_with_no_complete_aggregate_claim(source):
    manager, schema = source
    report = SQLPreviewExecutor(manager).run(
        "bounded",
        schema,
        SQLGenerationResult(
            mode="deterministic",
            generated_sql_statements=["SELECT id,payload FROM items"],
        ),
        EvidencePolicy(max_bytes_per_query=512),
    )
    assert not report.statements[0].gate.allowed
    assert "preview_result_byte_budget_exceeded" in report.statements[0].gate.reason
    assert not report.statements[
        0
    ].aggregate_diagnostics.complete_for_reported_aggregates


@pytest.mark.parametrize("elapsed_per_call", [0.2, 0.3])
@pytest.mark.parametrize("unique", [True, False])
def test_statement_deadline_is_shared_across_plan_sample_and_both_diagnostics(
    monkeypatch,
    elapsed_per_call,
    unique,
):
    import app.validation.sql_preview as module

    clock = [0.0]
    monkeypatch.setattr(module, "perf_counter", lambda: clock[0])

    class Manager:
        calls = []

        def explain_readonly_query_plan(self, *args, **limits):
            self.calls.append(limits)
            clock[0] += elapsed_per_call
            return [{"id": 1, "parent": 0, "detail": "SCAN items"}]

        def execute_readonly_query(self, dataset, sql, limit, **limits):
            self.calls.append(limits)
            clock[0] += elapsed_per_call
            rows = (
                [
                    {
                        "row_count": 2,
                        "null_identifier_count": 0,
                        "distinct_identifier_count": 2 if unique else 1,
                        "distinct_type_count": 1,
                    }
                ]
                if "SELECT COUNT(*)" in sql
                else [{
                    "identifier": "1",
                    "affected_types": "Record",
                    "duplicate_count": 2,
                }]
                if "HAVING" in sql
                else [{"object_id": "1", "object_type": "Record"}]
            )
            return QueryResult(
                columns=list(rows[0]) if rows else [], rows=rows, row_count=len(rows)
            )

    schema = SchemaContext(
        tables=[
            TableInfo(
                name="items",
                row_count=2,
                columns=[ColumnInfo(name="id", data_type="INTEGER")],
            )
        ]
    )
    manager = Manager()
    report = SQLPreviewExecutor(manager).run(
        "bounded",
        schema,
        SQLGenerationResult(
            mode="deterministic",
            generated_sql_statements=[
                "-- intermediate_table: objects\n"
                "SELECT id AS object_id,'Record' AS object_type FROM items"
            ],
        ),
        EvidencePolicy(sql_preview_timeout_milliseconds=1000),
    )
    # Proven uniqueness avoids the duplicate-sampling query.
    calls = 3 if unique else 4
    within_deadline = elapsed_per_call * calls < 1
    statement = report.statements[0]
    assert statement.gate.allowed is within_deadline
    diagnostics = statement.aggregate_diagnostics
    assert diagnostics.complete_for_reported_aggregates is within_deadline
    assert len(manager.calls) == calls
    for index, call in enumerate(manager.calls):
        expected_ms = 1000 - round(index * elapsed_per_call * 1000)
        assert call["timeout_milliseconds"] in {expected_ms, expected_ms + 1}
        # EXPLAIN returns bounded metadata. Later queries read source data.
        assert call["max_bytes"] == (524288 if index == 0 else 262144)
        assert call["max_cells"] == (8000 if index == 0 else 4000)
    if within_deadline:
        assert bool(diagnostics.duplicate_identifier_samples) is not unique
    else:
        assert "preview_query_timeout" in diagnostics.error


def test_preview_budget_default_is_separate_and_bounded():
    assert EvidencePolicy().query_timeout_milliseconds == 5000
    assert EvidencePolicy().sql_preview_timeout_milliseconds == 60000
    with pytest.raises(ValueError):
        EvidencePolicy(sql_preview_timeout_milliseconds=120001)
