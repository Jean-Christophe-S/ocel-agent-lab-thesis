import hashlib
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.datasets.manager import DatasetManager, UnsafeQueryError
from app.main import app
from app.validation import build_schema_evidence_catalog
from app.workflow.runner import WorkflowRunner
from app.workflow.schemas import WorkflowRunRequest

DATASET_ID = "mock_order_to_cash"
ORDER_MANAGEMENT_DATASET_ID = "order_management_ocel_style"
VENUE_OPERATIONS_DATASET_ID = "venue_operations_relational"


def test_list_available_datasets_includes_mock_order_to_cash() -> None:
    manager = DatasetManager()

    datasets = manager.list_datasets()

    assert any(dataset.id == DATASET_ID for dataset in datasets)


def test_load_dataset_metadata() -> None:
    manager = DatasetManager()

    metadata = manager.load_metadata(DATASET_ID)

    assert metadata.name == "Mock Order-to-Cash"
    assert metadata.development_only is True
    assert metadata.database == "database.sqlite"


@pytest.mark.parametrize("quick_check", [False, True])
def test_availability_rejects_valid_sqlite_without_user_tables(tmp_path, quick_check):
    manager = _profile_dataset_manager(tmp_path)
    database = tmp_path / "datasets/profile_fixture/database.sqlite"
    with sqlite3.connect(database) as connection:
        connection.executescript('DROP TABLE "odd table"; DROP TABLE "empty table";')
        assert connection.execute("PRAGMA quick_check").fetchone()[0] == "ok"
    before = hashlib.sha256(database.read_bytes()).hexdigest()
    result = manager.check_availability("profile_fixture", quick_check=quick_check)
    assert result.available is False
    assert "no user tables" in result.reason
    assert hashlib.sha256(database.read_bytes()).hexdigest() == before


def test_schema_only_source_is_available(tmp_path):
    manager = _profile_dataset_manager(tmp_path)
    database = tmp_path / "datasets/profile_fixture/database.sqlite"
    with sqlite3.connect(database) as connection:
        connection.execute('DROP TABLE "odd table"')
    # A real, empty source schema is distinct from an accidentally empty file.
    assert manager.check_availability("profile_fixture", quick_check=True).available


def test_inspect_schema_returns_tables_columns_and_primary_keys() -> None:
    manager = DatasetManager()

    schema = manager.inspect_schema(DATASET_ID, sample_limit=2)

    assert "orders" in schema.table_names
    orders = schema.get_table("orders")
    assert orders.primary_key == ["order_id"]
    assert "customer_id" in schema.column_names("orders")
    assert orders.row_count == 4
    assert orders.sample_rows is not None
    assert len(orders.sample_rows) == 2


def test_inspect_schema_adds_deterministic_column_profiles() -> None:
    manager = DatasetManager()

    first = manager.inspect_schema(DATASET_ID, sample_limit=3)
    second = manager.inspect_schema(DATASET_ID, sample_limit=3)
    order_id = next(
        column
        for column in first.get_table("orders").columns
        if column.name == "order_id"
    )

    assert order_id.profile is not None
    assert order_id.profile.null_count == 0
    assert order_id.profile.distinct_count == 4
    assert order_id.profile.minimum == 100
    assert order_id.profile.maximum == 103
    assert order_id.profile.min_max_applicable is True
    assert first.to_json() == second.to_json()


def test_column_profiles_handle_empty_tables_nulls_types_and_quoted_identifiers(
    tmp_path: Path,
) -> None:
    manager = _profile_dataset_manager(tmp_path)

    schema = manager.inspect_schema("profile_fixture", sample_limit=3)
    odd_table = schema.get_table("odd table")
    empty_table = schema.get_table("empty table")
    profiles = {
        column.name: column.profile for column in odd_table.columns
    }

    assert profiles["select"] is not None
    assert profiles["select"].model_dump(mode="json") == {
        "null_count": 0,
        "distinct_count": 2,
        "minimum": "alpha",
        "maximum": "beta",
        "min_max_applicable": True,
    }
    assert profiles["nullable value"].null_count == 1
    assert profiles["nullable value"].distinct_count == 2
    assert profiles["gross total"].minimum == "2.25"
    assert profiles["gross total"].maximum == "10.50"
    assert profiles["occurred at"].minimum == "2026-08-18T10:00:00Z"
    assert profiles["payload blob"].minimum is None
    assert profiles["payload blob"].maximum is None
    assert profiles["payload blob"].min_max_applicable is False
    assert empty_table.columns[0].profile is not None
    assert empty_table.columns[0].profile.model_dump(mode="json") == {
        "null_count": 0,
        "distinct_count": 0,
        "minimum": None,
        "maximum": None,
        "min_max_applicable": True,
    }


def test_schema_inspection_does_not_modify_the_sqlite_database() -> None:
    manager = DatasetManager()
    metadata = manager.load_metadata(DATASET_ID)
    database_path = manager.datasets_root / DATASET_ID / metadata.database
    before = hashlib.sha256(database_path.read_bytes()).hexdigest()

    manager.inspect_schema(DATASET_ID, sample_limit=3)

    after = hashlib.sha256(database_path.read_bytes()).hexdigest()
    assert after == before


def test_binary_identifiers_survive_schema_and_query_json(tmp_path: Path) -> None:
    manager = _profile_dataset_manager(tmp_path)
    path = tmp_path / "datasets/profile_fixture/database.sqlite"
    with sqlite3.connect(path) as connection:
        connection.execute(
            'UPDATE "odd table" SET "payload blob"=? WHERE rowid=1', (b"\x00\xff\x80",)
        )
        connection.execute(
            'UPDATE "odd table" SET "payload blob"=? WHERE rowid=2', (b"\x00\xfe\x80",)
        )
        connection.execute(
            'UPDATE "odd table" SET "payload blob"=? WHERE rowid=3', (b"",)
        )
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    schema = manager.inspect_schema("profile_fixture", sample_limit=3)
    table = next(t for t in schema.tables if t.name == "odd table")
    assert [r["payload blob"] for r in table.sample_rows] == [
        "0x00ff80",
        "0x00fe80",
        "0x",
    ]
    assert "0x00ff80" in schema.model_dump_json()
    rows = manager.sample_rows("profile_fixture", "odd table", 3)
    assert rows == table.sample_rows
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


def test_inspect_schema_detects_foreign_keys() -> None:
    manager = DatasetManager()

    schema = manager.inspect_schema(DATASET_ID)

    foreign_key = next(
        key
        for key in schema.foreign_keys
        if key.source_table == "order_items" and key.source_columns == ["order_id"]
    )
    assert foreign_key.target_table == "orders"
    assert foreign_key.target_columns == ["order_id"]


def test_inspect_schema_profiles_undeclared_relation_evidence(tmp_path: Path) -> None:
    manager = _inferred_relation_dataset_manager(tmp_path)

    schema = manager.inspect_schema("inferred_relation_fixture", sample_limit=5)

    profiling = schema.metadata["inferred_relation_profiling"]
    assert isinstance(profiling, dict)
    assert profiling["profiles_evaluated"] > 0
    assert profiling["truncated"] is False

    scope_relation = next(
        relation
        for relation in schema.inferred_relations
        if relation.source_table == "scope_events"
        and relation.source_columns == ["scope_ref"]
        and relation.target_table == "scopes"
        and relation.target_columns == ["scope_key"]
    )
    assert scope_relation.value_inclusion_ratio == 1.0
    assert scope_relation.source_null_rate == 0.0
    assert scope_relation.source_unique is False
    assert scope_relation.target_unique is True
    assert scope_relation.relationship == "many_to_one"
    assert scope_relation.potential_fan_out_risk is False
    assert scope_relation.confidence == "high"
    assert scope_relation.automatic_path_eligible is True

    dirty_relation = next(
        relation
        for relation in schema.inferred_relations
        if relation.source_table == "dirty_events"
        and relation.source_columns == ["scope_ref"]
        and relation.target_table == "scopes"
        and relation.target_columns == ["scope_key"]
    )
    assert dirty_relation.value_inclusion_ratio == pytest.approx(10 / 12)
    assert dirty_relation.confidence == "medium"
    assert dirty_relation.automatic_path_eligible is False

    composite_relation = next(
        relation
        for relation in schema.inferred_relations
        if relation.source_table == "line_events"
        and relation.source_columns == ["order_no", "line_no"]
        and relation.target_table == "order_lines"
        and relation.target_columns == ["order_no", "line_no"]
    )
    assert composite_relation.composite_key_compatible is True
    assert composite_relation.value_inclusion_ratio == 1.0
    assert composite_relation.confidence == "high"
    assert composite_relation.automatic_path_eligible is True
    assert not any(
        relation.source_table == "empty_business_table"
        or relation.target_table == "empty_business_table"
        for relation in schema.inferred_relations
    )

    catalog = build_schema_evidence_catalog(schema)
    inferred_path = next(
        path
        for path in catalog.paths_between("scope_events", "scopes")
        if path.path_length == 1
    )
    assert inferred_path.inferred_step_count == 1
    assert inferred_path.minimum_confidence == "high"
    assert inferred_path.automatic_repair_eligible is True
    assert catalog.paths_between("dirty_events", "scopes") == []


def test_sample_rows_returns_limited_rows() -> None:
    manager = DatasetManager()

    rows = manager.sample_rows(DATASET_ID, "payments", limit=2)

    assert len(rows) == 2
    assert set(rows[0]) == {
        "payment_id",
        "invoice_id",
        "paid_at",
        "amount",
        "payment_method",
    }


def test_execute_readonly_query_rejects_non_select_sql() -> None:
    manager = DatasetManager()

    with pytest.raises(UnsafeQueryError, match="SELECT"):
        manager.execute_readonly_query(
            DATASET_ID,
            "DELETE FROM orders WHERE order_id = 100",
        )


def test_execute_readonly_query_rejects_multiple_statements() -> None:
    manager = DatasetManager()

    with pytest.raises(UnsafeQueryError, match="single SELECT"):
        manager.execute_readonly_query(
            DATASET_ID,
            "SELECT * FROM orders; SELECT * FROM customers",
        )


def test_execute_valid_select_query() -> None:
    manager = DatasetManager()

    result = manager.execute_readonly_query(
        DATASET_ID,
        "SELECT order_number FROM orders ORDER BY order_id",
        limit=2,
    )

    assert result.columns == ["order_number"]
    assert result.row_count == 2
    assert result.rows == [
        {"order_number": "SO-100"},
        {"order_number": "SO-101"},
    ]


def test_dataset_api_endpoints() -> None:
    client = TestClient(app)

    datasets_response = client.get("/datasets")
    assert datasets_response.status_code == 200
    assert any(dataset["id"] == DATASET_ID for dataset in datasets_response.json())

    metadata_response = client.get(f"/datasets/{DATASET_ID}")
    assert metadata_response.status_code == 200
    assert metadata_response.json()["development_only"] is True

    schema_response = client.get(f"/datasets/{DATASET_ID}/schema?sample_limit=1")
    assert schema_response.status_code == 200
    assert any(table["name"] == "orders" for table in schema_response.json()["tables"])

    sample_response = client.get(f"/datasets/{DATASET_ID}/tables/orders/sample?limit=1")
    assert sample_response.status_code == 200
    assert len(sample_response.json()) == 1


def test_dataset_query_api_rejects_writes_and_accepts_selects() -> None:
    client = TestClient(app)

    rejected_response = client.post(
        f"/datasets/{DATASET_ID}/query",
        json={"sql": "UPDATE orders SET order_status = 'paid'", "limit": 5},
    )
    assert rejected_response.status_code == 400

    accepted_response = client.post(
        f"/datasets/{DATASET_ID}/query",
        json={"sql": "SELECT COUNT(*) AS order_count FROM orders", "limit": 5},
    )
    assert accepted_response.status_code == 200
    assert accepted_response.json()["rows"] == [{"order_count": 4}]


def test_list_available_datasets_includes_order_management_ocel_style() -> None:
    manager = DatasetManager()

    datasets = manager.list_datasets()

    assert any(dataset.id == ORDER_MANAGEMENT_DATASET_ID for dataset in datasets)


def test_order_management_dataset_schema_inspection_smoke() -> None:
    manager = DatasetManager()

    metadata = manager.load_metadata(ORDER_MANAGEMENT_DATASET_ID)
    schema = manager.inspect_schema(ORDER_MANAGEMENT_DATASET_ID, sample_limit=2)

    assert metadata.database == "database.sqlite"
    assert metadata.development_only is True
    assert schema.tables
    assert "event" in schema.table_names
    assert "object" in schema.table_names

    event_table = schema.get_table("event")
    assert event_table.row_count is not None
    assert event_table.row_count > 0
    assert event_table.sample_rows is not None
    assert 0 < len(event_table.sample_rows) <= 2
    assert "ocel_id" in event_table.sample_rows[0]


def test_order_management_dataset_sample_rows_can_be_limited() -> None:
    manager = DatasetManager()

    rows = manager.sample_rows(ORDER_MANAGEMENT_DATASET_ID, "event", limit=2)

    assert 0 < len(rows) <= 2
    assert "ocel_id" in rows[0]
    assert "ocel_type" in rows[0]


def test_list_available_datasets_includes_venue_operations_relational() -> None:
    manager = DatasetManager()

    datasets = manager.list_datasets()

    dataset = next(
        dataset
        for dataset in datasets
        if dataset.id == VENUE_OPERATIONS_DATASET_ID
    )
    assert dataset.name == "Venue Operations"
    assert "relational-database" in dataset.tags


def test_venue_operations_dataset_file_exists() -> None:
    manager = DatasetManager()

    metadata = manager.load_metadata(VENUE_OPERATIONS_DATASET_ID)
    database_path = (
        manager.datasets_root / VENUE_OPERATIONS_DATASET_ID / metadata.database
    )

    assert metadata.name == "Venue Operations"
    assert metadata.database == "database.sqlite"
    assert database_path.exists()


def test_venue_operations_schema_inspection_returns_expected_tables() -> None:
    manager = DatasetManager()

    schema = manager.inspect_schema(VENUE_OPERATIONS_DATASET_ID, sample_limit=2)

    assert {
        "athletes",
        "competition_sessions",
        "transport_assignments",
    } <= set(schema.table_names)
    assert schema.get_table("athletes").primary_key == ["athlete_id"]
    assert schema.get_table("competition_sessions").primary_key == ["session_id"]
    assert schema.get_table("transport_assignments").primary_key == ["assignment_id"]
    assert "session_id" in schema.column_names("competition_sessions")
    assert any(
        foreign_key.source_table == "transport_assignments"
        and foreign_key.target_table == "athletes"
        for foreign_key in schema.foreign_keys
    )


def test_workflow_can_be_initialized_with_venue_operations_dataset(
    tmp_path,
) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")

    state = runner.create_run(
        WorkflowRunRequest(
            dataset_id=VENUE_OPERATIONS_DATASET_ID,
            manual_process_selection=True,
            run_id="venue-operations-run",
        )
    )

    assert state.dataset_id == VENUE_OPERATIONS_DATASET_ID
    assert state.status == "waiting_for_process_selection"
    assert state.schema_context is not None
    assert {
        "athletes",
        "competition_sessions",
        "transport_assignments",
    } <= set(state.schema_context.table_names)


def _profile_dataset_manager(tmp_path: Path) -> DatasetManager:
    datasets_root = tmp_path / "datasets"
    dataset_dir = datasets_root / "profile_fixture"
    dataset_dir.mkdir(parents=True)
    (dataset_dir / "dataset.yaml").write_text(
        "\n".join(
            [
                "id: profile_fixture",
                "name: Profile Fixture",
                "description: Dataset for deterministic profile tests.",
                "database: database.sqlite",
                "development_only: true",
                "tables: {}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    database_path = dataset_dir / "database.sqlite"
    with sqlite3.connect(database_path) as connection:
        connection.executescript(
            '''
            CREATE TABLE "odd table" (
                "select" TEXT NOT NULL,
                "nullable value" INTEGER,
                "gross total" DECIMAL(12,2),
                "occurred at" TIMESTAMP,
                "payload blob" BLOB
            );
            CREATE TABLE "empty table" ("value column" TEXT);
            '''
        )
        connection.executemany(
            'INSERT INTO "odd table" VALUES (?, ?, ?, ?, ?)',
            [
                ("alpha", 1, "10.50", "2026-08-18T10:00:00Z", b"a"),
                ("alpha", None, "2.25", "2026-08-18T11:00:00Z", b"b"),
                ("beta", 3, None, "2026-08-18T12:00:00Z", b"b"),
            ],
        )
    return DatasetManager(datasets_root)


def _inferred_relation_dataset_manager(tmp_path: Path) -> DatasetManager:
    datasets_root = tmp_path / "datasets"
    dataset_dir = datasets_root / "inferred_relation_fixture"
    dataset_dir.mkdir(parents=True)
    (dataset_dir / "dataset.yaml").write_text(
        "\n".join(
            [
                "id: inferred_relation_fixture",
                "name: Inferred Relation Fixture",
                "description: Undeclared relation profiling fixture.",
                "database: database.sqlite",
                "development_only: true",
                "tables: {}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    database_path = dataset_dir / "database.sqlite"
    with sqlite3.connect(database_path) as connection:
        connection.executescript(
            """
            CREATE TABLE scopes (scope_key TEXT PRIMARY KEY);
            CREATE TABLE scope_events (
                event_id TEXT PRIMARY KEY,
                scope_ref TEXT NOT NULL
            );
            CREATE TABLE dirty_events (
                event_id TEXT PRIMARY KEY,
                scope_ref TEXT NOT NULL
            );
            CREATE TABLE order_lines (
                order_no TEXT NOT NULL,
                line_no INTEGER NOT NULL,
                PRIMARY KEY(order_no, line_no)
            );
            CREATE TABLE line_events (
                event_id TEXT PRIMARY KEY,
                order_no TEXT NOT NULL,
                line_no INTEGER NOT NULL
            );
            CREATE TABLE empty_business_table (
                business_key TEXT PRIMARY KEY
            );
            """
        )
        connection.executemany(
            "INSERT INTO scopes VALUES (?)",
            [(f"S-{index:02d}",) for index in range(1, 13)],
        )
        connection.executemany(
            "INSERT INTO scope_events VALUES (?, ?)",
            [
                (f"E-{index:03d}", f"S-{((index - 1) % 12) + 1:02d}")
                for index in range(1, 25)
            ],
        )
        connection.executemany(
            "INSERT INTO dirty_events VALUES (?, ?)",
            [
                (f"D-{index:03d}", f"S-{index:02d}")
                for index in range(1, 11)
            ]
            + [("D-011", "BAD-01"), ("D-012", "BAD-02")],
        )
        connection.executemany(
            "INSERT INTO order_lines VALUES (?, ?)",
            [
                (f"O-{order_no:02d}", line_no)
                for order_no in range(1, 4)
                for line_no in range(1, 3)
            ],
        )
        connection.executemany(
            "INSERT INTO line_events VALUES (?, ?, ?)",
            [
                (
                    f"LE-{event_no:03d}",
                    f"O-{((event_no - 1) // 4) + 1:02d}",
                    ((event_no - 1) % 2) + 1,
                )
                for event_no in range(1, 13)
            ],
        )
    return DatasetManager(datasets_root)
