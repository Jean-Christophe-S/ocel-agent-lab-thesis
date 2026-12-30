import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

from fastapi.testclient import TestClient

from app.domain.models import SQLExecutionResult, WorkflowRunMetadata
from app.main import app
from app.workflow import router as workflow_router
from app.workflow.runner import WorkflowRunner
from app.workflow.schemas import WorkflowRunRequest
from app.workflow.storage import (
    atomic_write_text,
    iter_materialized_rows,
    write_sql_execution_artifacts,
)


def test_materialized_rows_are_lossless_but_not_duplicated_in_state(
    tmp_path: Path,
) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    in_memory = runner.create_run(
        WorkflowRunRequest(human_in_the_loop=False, run_id="separate-rows")
    )
    run_dir = tmp_path / "runs" / "separate-rows"

    persisted_state = json.loads(
        (run_dir / "workflow_state.json").read_text(encoding="utf-8")
    )
    descriptors = json.loads(
        (run_dir / "sql_execution_results.json").read_text(encoding="utf-8")
    )
    assert all(
        not result["materialized_rows"]
        for result in persisted_state["sql_execution_results"]
    )
    assert all(not result["materialized_rows"] for result in descriptors)
    assert all(result["materialized_rows_reference"] for result in descriptors)

    database_path = run_dir / "materialized_rows.sqlite"
    with sqlite3.connect(database_path) as connection:
        stored_rows = connection.execute(
            "SELECT COUNT(*) FROM materialized_rows"
        ).fetchone()[0]
    assert stored_rows == sum(
        result.row_count for result in in_memory.sql_execution_results
    )

    hydrated = runner.get_run("separate-rows", hydrate_materialized_rows=True)
    assert [result.materialized_rows for result in hydrated.sql_execution_results] == [
        result.materialized_rows for result in in_memory.sql_execution_results
    ]


def test_large_materialization_stays_compact_without_truncation(
    tmp_path: Path,
) -> None:
    row_count = 100_000
    result = SQLExecutionResult(
        statement_index=0,
        sql="SELECT id, payload FROM source",
        success=True,
        columns=["id", "payload"],
        preview_rows=[{"id": 0, "payload": "value-0"}],
        materialized_rows=[
            {"id": index, "payload": f"value-{index}"}
            for index in range(row_count)
        ],
        row_count=row_count,
        execution_time_ms=1.0,
    )
    descriptor_path = tmp_path / "sql_execution_results.json"

    descriptors = write_sql_execution_artifacts(
        tmp_path,
        descriptor_path,
        [result],
    )

    assert descriptor_path.stat().st_size < 10_000
    assert descriptors[0].materialized_rows == []
    assert descriptors[0].materialized_rows_reference is not None
    with sqlite3.connect(tmp_path / "materialized_rows.sqlite") as connection:
        stored_count = connection.execute(
            "SELECT COUNT(*) FROM materialized_rows"
        ).fetchone()[0]
    assert stored_count == row_count
    streamed_rows = iter_materialized_rows(tmp_path, descriptors[0])
    first = next(streamed_rows)
    last = first
    for row in streamed_rows:
        last = row
    assert first == {"id": 0, "payload": "value-0"}
    assert last == {"id": row_count - 1, "payload": f"value-{row_count - 1}"}


def test_list_and_status_read_metadata_without_parsing_workflow_state(
    tmp_path: Path,
) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    runner.create_run(
        WorkflowRunRequest(human_in_the_loop=False, run_id="metadata-only")
    )
    state_path = tmp_path / "runs" / "metadata-only" / "workflow_state.json"
    state_path.write_text(
        "not valid JSON and intentionally unreadable",
        encoding="utf-8",
    )

    summaries = runner.list_runs()
    status = runner.get_run_status("metadata-only")

    assert [summary.run_id for summary in summaries] == ["metadata-only"]
    assert summaries[0].current_step == "completed"
    assert status.status == "completed"
    assert status.current_step == "completed"


def test_paginated_run_api_defaults_to_latest_five(
    tmp_path: Path,
    monkeypatch,
) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    monkeypatch.setattr(workflow_router, "runner", runner)
    start = datetime(2026, 1, 1, tzinfo=UTC)
    for index in range(12):
        run_dir = tmp_path / "runs" / f"run-{index:02d}"
        run_dir.mkdir(parents=True)
        timestamp = start + timedelta(minutes=index)
        WorkflowRunMetadata(
            run_id=run_dir.name,
            dataset_id="forgeflow",
            created_at=timestamp,
            updated_at=timestamp,
            workflow_variant="test",
            human_in_the_loop=False,
            max_repair_iterations=0,
            current_step="completed",
            status="completed",
        ).to_json_file(run_dir / "metadata.json")

    client = TestClient(app)
    first = client.get("/workflow/runs/page")
    third = client.get("/workflow/runs/page?page=3&page_size=5")

    assert first.status_code == 200
    assert first.json()["page_size"] == 5
    assert first.json()["total_items"] == 12
    assert first.json()["total_pages"] == 3
    assert [item["run_id"] for item in first.json()["items"]] == [
        "run-11",
        "run-10",
        "run-09",
        "run-08",
        "run-07",
    ]
    assert [item["run_id"] for item in third.json()["items"]] == [
        "run-01",
        "run-00",
    ]


def test_compact_run_and_lazy_artifact_endpoints(
    tmp_path: Path,
    monkeypatch,
) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    monkeypatch.setattr(workflow_router, "runner", runner)
    client = TestClient(app)

    created = client.post(
        "/workflow/runs?include_artifacts=false",
        json={"human_in_the_loop": False, "run_id": "lazy-artifacts"},
    )

    assert created.status_code == 200
    assert created.json()["extraction_blueprint"] is None
    assert created.json()["agent_traces"] == []
    assert "extraction_blueprint" in created.json()["output_paths"]

    blueprint = client.get(
        "/workflow/runs/lazy-artifacts/artifacts/extraction_blueprint"
    )
    compact_state = client.get(
        "/workflow/runs/lazy-artifacts/artifacts/workflow_state"
    )
    assert blueprint.status_code == 200
    assert blueprint.json()["value"]["object_mappings"]
    assert compact_state.status_code == 200
    assert compact_state.json()["value"]["sql_execution_results"] == []


def test_atomic_write_retries_short_windows_reader_locks(
    tmp_path: Path,
    monkeypatch,
) -> None:
    destination = tmp_path / "state.json"
    destination.write_text("previous checkpoint", encoding="utf-8")
    original_replace = Path.replace
    attempts = 0

    def intermittently_locked(source: Path, target: Path):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise PermissionError(13, "file is temporarily locked")
        return original_replace(source, target)

    monkeypatch.setattr(Path, "replace", intermittently_locked)

    atomic_write_text(destination, '{"status":"completed"}\n')

    assert attempts == 3
    assert destination.read_text(encoding="utf-8") == '{"status":"completed"}\n'
