import sqlite3
from pathlib import Path

import pytest
from experiments.benchmarks.pilot_order_to_cash.reference_builder import (
    pm4py_conformance,
)
from fastapi.testclient import TestClient

from app.main import app
from app.ocel import (
    IntermediateEvent,
    IntermediateEventAttribute,
    IntermediateEventObjectRelation,
    IntermediateObject,
    IntermediateObjectAttribute,
    IntermediateObjectObjectRelation,
    IntermediateTables,
    OCEL2ExportError,
    OCELBuilder,
    OCELConstructionError,
    OCELExporter,
    OCELExportIOError,
)
from app.workflow import router as workflow_router
from app.workflow.runner import WorkflowRunner
from app.workflow.schemas import WorkflowRunRequest


def test_successful_ocel_construction_from_mock_intermediate_tables() -> None:
    ocel_log = OCELBuilder().build(_intermediate_tables())

    assert len(ocel_log.events) == 2
    assert len(ocel_log.objects) == 1
    assert ocel_log.events[0].activity == "Order Created"
    assert ocel_log.event_object_relations[0].object_id == "order-1"
    assert ocel_log.metadata["event_count"] == 2


def test_ocel_construction_fails_for_missing_timestamp() -> None:
    tables = _intermediate_tables()
    tables.events[0].timestamp = None

    with pytest.raises(OCELConstructionError) as exc_info:
        OCELBuilder().build(tables)

    assert "missing timestamp" in str(exc_info.value)


def test_ocel_construction_fails_for_event_without_object_relation() -> None:
    tables = _intermediate_tables()
    tables.event_object_relations = [tables.event_object_relations[0]]

    with pytest.raises(OCELConstructionError) as exc_info:
        OCELBuilder().build(tables)

    assert "has no event-object relation" in str(exc_info.value)


def test_ocel_export_files_are_created(tmp_path: Path) -> None:
    intermediate_tables = _intermediate_tables()
    ocel_log = OCELBuilder().build(intermediate_tables)

    paths = OCELExporter().export_all(
        ocel_log,
        tmp_path / "ocel",
        intermediate_tables=intermediate_tables,
    )

    assert paths["ocel_json"].exists()
    assert paths["ocel_internal_json"].exists()
    assert paths["ocel2_sqlite"].exists()
    assert (paths["ocel_csv_directory"] / "events.csv").exists()
    assert (paths["ocel_csv_directory"] / "objects.csv").exists()
    assert (paths["ocel_csv_directory"] / "event_object_relations.csv").exists()
    assert (paths["ocel_csv_directory"] / "object_object_relations.csv").exists()
    assert paths["ocel_pm4py_placeholder"].exists()


def test_ocel2_sqlite_export_contains_core_and_typed_tables(tmp_path: Path) -> None:
    intermediate_tables = _intermediate_tables()

    sqlite_path = OCELExporter().export_ocel2_sqlite(
        intermediate_tables,
        tmp_path / "ocel2.sqlite",
    )

    with sqlite3.connect(sqlite_path) as connection:
        table_names = _sqlite_table_names(connection)
        assert {
            "event",
            "object",
            "event_object",
            "object_object",
            "event_map_type",
            "object_map_type",
            "event_OrderCreated",
            "event_InvoiceIssued",
            "object_Order",
        } <= table_names
        assert _fetch_all(connection, "event_map_type") == [
            ("Invoice Issued", "InvoiceIssued"),
            ("Order Created", "OrderCreated"),
        ]
        assert _fetch_all(connection, "object_map_type") == [("Order", "Order")]
        assert _table_columns(connection, "event_InvoiceIssued") == [
            "ocel_id",
            "ocel_time",
            "amount",
        ]
        assert _fetch_all(connection, "event_InvoiceIssued") == [
            ("event-2", "2024-01-02T10:00:00Z", "100.50")
        ]
        assert _table_columns(connection, "object_Order") == [
            "ocel_id",
            "ocel_time",
            "ocel_changed_field",
            "order_status",
        ]
        assert _fetch_all(connection, "object_Order") == [
            ("order-1", "1970-01-01 00:00:00", None, "open")
        ]
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
        assert _primary_key_columns(connection, "event") == ["ocel_id"]
        assert _primary_key_columns(connection, "object") == ["ocel_id"]
        assert _primary_key_columns(connection, "event_object") == [
            "ocel_event_id",
            "ocel_object_id",
            "ocel_qualifier",
        ]
        assert _foreign_key_count(connection, "event_object") == 2
        assert _foreign_key_count(connection, "object_object") == 2
        assert _foreign_key_count(connection, "event_OrderCreated") == 1
        assert _foreign_key_count(connection, "object_Order") == 1


def test_ocel2_sqlite_export_reports_destination_io_failure(tmp_path: Path) -> None:
    destination = tmp_path / "blocked.sqlite"
    destination.mkdir()

    with pytest.raises(OCELExportIOError) as exc_info:
        OCELExporter().export_ocel2_sqlite(_intermediate_tables(), destination)

    error = exc_info.value
    assert error.operation == "prepare the OCEL 2.0 SQLite destination"
    assert error.path == destination
    assert error.error_type in {"IsADirectoryError", "PermissionError"}
    assert f"path={destination}" in str(error)


def test_dynamic_activities_survive_export_and_mapping_provenance_is_retained(
    tmp_path: Path,
) -> None:
    tables = _intermediate_tables()
    for event, activity in zip(tables.events, ["X:001", "X/001"], strict=True):
        event.activity = activity
        event.attributes = {"event_type": "Generic Observation", "score": 0.75}
    path = OCELExporter().export_ocel2_sqlite(tables, tmp_path / "dynamic.sqlite")
    with sqlite3.connect(path) as connection:
        assert dict(connection.execute('SELECT ocel_id, ocel_type FROM "event"')) == {
            event.event_id: event.activity for event in tables.events
        }
        type_map = dict(connection.execute("SELECT * FROM event_map_type"))
        assert len(set(type_map.values())) == 2  # Sanitized table names may collide.
        for name in type_map.values():
            row = connection.execute(
                f'SELECT event_type, score FROM "event_{name}"'
            ).fetchone()
            assert row == ("Generic Observation", 0.75)
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
    conformance = pm4py_conformance(path)
    assert conformance["passed"]
    assert conformance["relational_constraints_satisfied"] == 24


def test_production_export_satisfies_ocel20_relational_constraints(
    tmp_path: Path,
) -> None:
    sqlite_path = OCELExporter().export_ocel2_sqlite(
        _intermediate_tables(),
        tmp_path / "conformant.sqlite",
    )

    conformance = pm4py_conformance(sqlite_path)

    assert conformance["passed"] is True
    assert conformance["relational_constraints_satisfied"] == 24
    assert conformance["relational_constraints_unsatisfied"] == []


def test_ocel2_sqlite_export_rejects_invalid_relation_reference(
    tmp_path: Path,
) -> None:
    intermediate_tables = _intermediate_tables()
    intermediate_tables.event_object_relations[0].event_id = "missing-event"

    with pytest.raises(OCEL2ExportError, match="unknown event ID: missing-event"):
        OCELExporter().export_ocel2_sqlite(
            intermediate_tables,
            tmp_path / "invalid.sqlite",
        )


def test_workflow_state_contains_ocel_output_paths(tmp_path: Path) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")

    state = runner.create_run(
        WorkflowRunRequest(
            human_in_the_loop=False,
            run_id="ocel-run",
        )
    )

    assert state.status == "completed"
    assert state.current_step == "completed"
    assert "ocel_json" in state.output_paths
    assert "ocel_internal_json" in state.output_paths
    assert "ocel2_sqlite" in state.output_paths
    assert "ocel_csv_directory" in state.output_paths
    assert "ocel_pm4py_placeholder" in state.output_paths
    assert (tmp_path / "runs" / "ocel-run" / "ocel" / "ocel.json").exists()
    assert (tmp_path / "runs" / "ocel-run" / "ocel" / "ocel_internal.json").exists()
    assert (tmp_path / "runs" / "ocel-run" / "ocel" / "ocel2.sqlite").exists()
    assert runner.get_ocel("ocel-run").events
    assert runner.get_artifacts("ocel-run")["ocel_json"].endswith("ocel/ocel.json")


def test_workflow_persists_actionable_export_io_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    destination = tmp_path / "runs" / "io-failure" / "ocel"

    def fail_export(*_args, **_kwargs):
        raise OCELExportIOError(
            operation="write the export bundle",
            path=destination,
            cause=PermissionError(13, "access denied"),
        )

    monkeypatch.setattr(runner.ocel_exporter, "export_all", fail_export)

    state = runner.create_run(
        WorkflowRunRequest(human_in_the_loop=False, run_id="io-failure")
    )

    assert state.status == "failed"
    assert state.current_step == "ocel_export"
    assert state.failure_details is not None
    assert state.failure_details["category"] == "ocel_export_io"
    assert state.failure_details["path"] == str(destination)
    assert state.failure_details["error_type"] == "PermissionError"
    assert state.failure_details["retryable"] is True


def test_workflow_official_ocel2_sqlite_export_for_mock_order_to_cash(
    tmp_path: Path,
) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")

    state = runner.create_run(
        WorkflowRunRequest(
            human_in_the_loop=False,
            run_id="official-ocel-run",
        )
    )

    assert state.status == "completed"
    sqlite_path = tmp_path / "runs" / "official-ocel-run" / "ocel" / "ocel2.sqlite"
    internal_ocel = runner.get_ocel("official-ocel-run")
    with sqlite3.connect(sqlite_path) as connection:
        table_names = _sqlite_table_names(connection)
        assert {
            "event",
            "object",
            "event_object",
            "object_object",
            "event_map_type",
            "object_map_type",
            "event_InvoiceIssued",
            "event_PaymentReceived",
            "object_Invoice",
            "object_Order",
            "object_Payment",
        } <= table_names
        assert _count_rows(connection, "event") == len(internal_ocel.events)
        assert _count_rows(connection, "object") == len(internal_ocel.objects)
        assert _count_rows(connection, "event_object") == len(
            internal_ocel.event_object_relations
        )
        assert _count_rows(connection, "object_object") == len(
            internal_ocel.object_object_relations
        )
        assert ("Invoice Issued", "InvoiceIssued") in _fetch_all(
            connection,
            "event_map_type",
        )
        assert ("Payment Received", "PaymentReceived") in _fetch_all(
            connection,
            "event_map_type",
        )
        assert ("Invoice", "Invoice") in _fetch_all(connection, "object_map_type")
        assert ("Order", "Order") in _fetch_all(connection, "object_map_type")
        assert ("Payment", "Payment") in _fetch_all(connection, "object_map_type")
        assert {"amount", "payment_method"} <= set(
            _table_columns(connection, "event_PaymentReceived")
        )
        assert "invoice_status" not in _table_columns(connection, "object_Invoice")
        assert any(
            a["attribute_name"] == "invoice_status"
            for a in internal_ocel.metadata["snapshot_attributes"]
        )
        assert "order_status" not in _table_columns(connection, "object_Order")
        assert _count_invalid_event_object_references(connection) == 0
        assert _count_invalid_object_object_references(connection) == 0


def test_workflow_ocel_and_artifacts_api_endpoints(tmp_path: Path, monkeypatch) -> None:
    test_runner = WorkflowRunner(output_root=tmp_path / "runs")
    monkeypatch.setattr(workflow_router, "runner", test_runner)
    client = TestClient(app)

    create_response = client.post(
        "/workflow/runs",
        json={
            "human_in_the_loop": False,
            "run_id": "api-ocel-run",
        },
    )
    assert create_response.status_code == 200

    ocel_response = client.get("/workflow/runs/api-ocel-run/ocel")
    assert ocel_response.status_code == 200
    assert ocel_response.json()["events"]

    artifacts_response = client.get("/workflow/runs/api-ocel-run/artifacts")
    assert artifacts_response.status_code == 200
    assert artifacts_response.json()["ocel_json"].endswith("ocel/ocel.json")
    assert artifacts_response.json()["ocel2_sqlite"].endswith("ocel/ocel2.sqlite")


def _intermediate_tables() -> IntermediateTables:
    return IntermediateTables(
        events=[
            IntermediateEvent(
                event_id="event-1",
                activity="Order Created",
                timestamp="2024-01-01T10:00:00Z",
            ),
            IntermediateEvent(
                event_id="event-2",
                activity="Invoice Issued",
                timestamp="2024-01-02T10:00:00Z",
            ),
        ],
        objects=[
            IntermediateObject(
                object_id="order-1",
                object_type="Order",
            )
        ],
        event_object_relations=[
            IntermediateEventObjectRelation(
                event_id="event-1",
                object_id="order-1",
                qualifier="related",
            ),
            IntermediateEventObjectRelation(
                event_id="event-2",
                object_id="order-1",
                qualifier="related",
            ),
        ],
        object_object_relations=[
            IntermediateObjectObjectRelation(
                object_id_1="order-1",
                object_id_2="order-1",
                qualifier="self",
            )
        ],
        event_attributes=[
            IntermediateEventAttribute(
                event_id="event-2",
                attribute_name="amount",
                attribute_value="100.50",
            )
        ],
        object_attributes=[
            IntermediateObjectAttribute(
                object_id="order-1",
                object_type="Order",
                attribute_name="order_status",
                attribute_value="open",
            )
        ],
    )


def _sqlite_table_names(connection: sqlite3.Connection) -> set[str]:
    return {
        row[0]
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ).fetchall()
    }


def _table_columns(connection: sqlite3.Connection, table_name: str) -> list[str]:
    return [
        row[1]
        for row in connection.execute(
            f"PRAGMA table_info({_quote_string_literal(table_name)})"
        ).fetchall()
    ]


def _primary_key_columns(
    connection: sqlite3.Connection,
    table_name: str,
) -> list[str]:
    return [
        row[1]
        for row in sorted(
            connection.execute(
                f"PRAGMA table_info({_quote_string_literal(table_name)})"
            ).fetchall(),
            key=lambda row: row[5],
        )
        if row[5]
    ]


def _foreign_key_count(connection: sqlite3.Connection, table_name: str) -> int:
    return len(
        connection.execute(
            f"PRAGMA foreign_key_list({_quote_string_literal(table_name)})"
        ).fetchall()
    )


def _fetch_all(connection: sqlite3.Connection, table_name: str) -> list[tuple]:
    return connection.execute(
        f"SELECT * FROM {_quote_identifier(table_name)} ORDER BY 1, 2"
    ).fetchall()


def _count_rows(connection: sqlite3.Connection, table_name: str) -> int:
    return int(
        connection.execute(
            f"SELECT COUNT(*) FROM {_quote_identifier(table_name)}"
        ).fetchone()[0]
    )


def _count_invalid_event_object_references(connection: sqlite3.Connection) -> int:
    return int(
        connection.execute(
            """
            SELECT COUNT(*)
            FROM event_object eo
            LEFT JOIN event e ON e.ocel_id = eo.ocel_event_id
            LEFT JOIN object o ON o.ocel_id = eo.ocel_object_id
            WHERE e.ocel_id IS NULL OR o.ocel_id IS NULL
            """
        ).fetchone()[0]
    )


def _count_invalid_object_object_references(connection: sqlite3.Connection) -> int:
    return int(
        connection.execute(
            """
            SELECT COUNT(*)
            FROM object_object oo
            LEFT JOIN object source ON source.ocel_id = oo.ocel_source_id
            LEFT JOIN object target ON target.ocel_id = oo.ocel_target_id
            WHERE source.ocel_id IS NULL OR target.ocel_id IS NULL
            """
        ).fetchone()[0]
    )


def _quote_identifier(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _quote_string_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"
