import hashlib
import importlib
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.agents import CandidateProcessAgent
from app.datasets.manager import DatasetError, DatasetManager, DatasetUnavailableError
from app.domain.models import WorkflowRunState
from app.llm.providers import MockProvider
from app.main import app
from app.workflow.runner import WorkflowRunner
from app.workflow.schemas import WorkflowRunRequest

ORACLE_FILENAMES = (
    "ground_truth.ocel2.sqlite",
    "business_glossary.md",
    "source_documentation.md",
    "challenge_manifest.json",
    "validation_report.json",
    "schema.sql",
    "generate_data.py",
)


@pytest.fixture
def forgeflow_manager(tmp_path: Path) -> tuple[DatasetManager, Path, Path]:
    registry_root = tmp_path / "registry"
    external_root = tmp_path / "external"
    _write_registry(registry_root)
    source = external_root / "forgeflow" / "source.sqlite"
    _write_source(source)
    return DatasetManager(registry_root, external_root), external_root, source


def test_external_forgeflow_resolves_and_inspects_only_source_sqlite(
    forgeflow_manager: tuple[DatasetManager, Path, Path],
) -> None:
    manager, external_root, source = forgeflow_manager

    summary = manager.list_datasets()[0]
    schema = manager.inspect_schema("forgeflow", sample_limit=3)

    assert summary.id == "forgeflow"
    assert summary.name == "ForgeFlow"
    assert summary.availability.available is True
    assert manager._database_path(manager.load_metadata("forgeflow")) == source
    assert source.is_relative_to(external_root)
    assert schema.table_names == ["work_orders"]
    assert len(schema.get_table("work_orders").sample_rows or []) == 3


def test_forgeflow_api_is_selectable_without_exposing_host_path(
    forgeflow_manager: tuple[DatasetManager, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager, external_root, _source = forgeflow_manager
    dataset_router = importlib.import_module("app.datasets.router")
    monkeypatch.setattr(dataset_router, "manager", manager)
    client = TestClient(app)

    listing = client.get("/datasets")
    metadata = client.get("/datasets/forgeflow")
    preflight = client.get("/datasets/forgeflow/availability?quick_check=true")

    assert listing.status_code == metadata.status_code == preflight.status_code == 200
    assert listing.json()[0]["availability"]["available"] is True
    assert metadata.json()["relative_source_path"] == "forgeflow/source.sqlite"
    assert preflight.json()["available"] is True
    serialized = json.dumps([listing.json(), metadata.json(), preflight.json()])
    assert str(external_root) not in serialized
    assert "ground_truth.ocel2.sqlite" not in serialized


def test_missing_external_configuration_is_non_blocking_and_safe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("EXTERNAL_DATASETS_ROOT", raising=False)
    registry_root = tmp_path / "registry"
    _write_registry(registry_root)
    manager = DatasetManager(registry_root)

    summary = manager.list_datasets()[0]

    assert summary.availability.available is False
    assert "EXTERNAL_DATASETS_ROOT is not configured" in (
        summary.availability.reason or ""
    )
    assert "forgeflow/source.sqlite" in (summary.availability.reason or "")
    assert str(tmp_path) not in (summary.availability.reason or "")


def test_missing_source_lfs_pointer_and_invalid_header_are_rejected(
    tmp_path: Path,
) -> None:
    registry_root = tmp_path / "registry"
    external_root = tmp_path / "external"
    _write_registry(registry_root)
    manager = DatasetManager(registry_root, external_root)

    missing = manager.check_availability("forgeflow")
    assert missing.available is False
    assert "missing or unreadable" in (missing.reason or "")

    source = external_root / "forgeflow" / "source.sqlite"
    source.parent.mkdir(parents=True)
    source.write_text(
        "version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 10\n",
        encoding="utf-8",
    )
    lfs = manager.check_availability("forgeflow")
    assert lfs.available is False
    assert "Git LFS pointer" in (lfs.reason or "")

    source.write_bytes(b"not a sqlite database")
    invalid = manager.check_availability("forgeflow")
    assert invalid.available is False
    assert "SQLite header is invalid" in (invalid.reason or "")


def test_external_database_is_opened_read_only(
    forgeflow_manager: tuple[DatasetManager, Path, Path],
) -> None:
    manager, _external_root, source = forgeflow_manager
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    connection = manager._connect_readonly(manager.load_metadata("forgeflow"))
    try:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            connection.execute("CREATE TABLE forbidden (id INTEGER)")
    finally:
        connection.close()
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before


@pytest.mark.parametrize(
    "dataset_id,relative_source_path",
    [
        ("../forgeflow", "forgeflow/source.sqlite"),
        ("forgeflow", "../source.sqlite"),
        ("forgeflow", "/forgeflow/source.sqlite"),
        ("forgeflow", "forgeflow\\source.sqlite"),
    ],
)
def test_dataset_path_traversal_is_rejected(
    tmp_path: Path,
    dataset_id: str,
    relative_source_path: str,
) -> None:
    registry_root = tmp_path / "registry"
    directory_name = dataset_id if dataset_id == "forgeflow" else "forgeflow"
    _write_registry(
        registry_root,
        dataset_id=dataset_id,
        directory_name=directory_name,
        relative_source_path=relative_source_path,
    )
    manager = DatasetManager(registry_root, tmp_path / "external")

    with pytest.raises((DatasetError, DatasetUnavailableError)):
        manager.load_metadata(directory_name)


def test_ground_truth_database_cannot_be_registered_as_source(tmp_path: Path) -> None:
    registry_root = tmp_path / "registry"
    _write_registry(
        registry_root,
        database="ground_truth.ocel2.sqlite",
        relative_source_path="forgeflow/ground_truth.ocel2.sqlite",
    )

    with pytest.raises(DatasetError, match="Ground-truth"):
        DatasetManager(registry_root, tmp_path / "external").load_metadata(
            "forgeflow"
        )


def test_oracle_files_never_enter_schema_or_agent_input(
    forgeflow_manager: tuple[DatasetManager, Path, Path],
) -> None:
    manager, external_root, _source = forgeflow_manager
    marker = "FORBIDDEN_ORACLE_MARKER_9d227"
    forgeflow_dir = external_root / "forgeflow"
    for filename in ORACLE_FILENAMES:
        (forgeflow_dir / filename).write_text(marker, encoding="utf-8")
    case_views = forgeflow_dir / "case_views"
    case_views.mkdir()
    (case_views / "view.sql").write_text(marker, encoding="utf-8")

    schema = manager.inspect_schema("forgeflow", sample_limit=3)
    agent = CandidateProcessAgent(MockProvider(), execution_mode="mock")
    agent.run(schema)
    serialized = schema.to_json() + (
        agent.last_trace.to_json() if agent.last_trace else ""
    )

    assert marker not in serialized
    assert "ground_truth.ocel2.sqlite" not in serialized
    assert "business_glossary.md" not in serialized
    assert "case_views" not in serialized


def test_run_persists_safe_source_provenance_and_legacy_runs_still_load(
    forgeflow_manager: tuple[DatasetManager, Path, Path],
    tmp_path: Path,
) -> None:
    manager, external_root, source = forgeflow_manager
    output_root = tmp_path / "runs"
    runner = WorkflowRunner(dataset_manager=manager, output_root=output_root)

    state = runner.create_run(
        WorkflowRunRequest(
            dataset_id="forgeflow",
            manual_process_selection=True,
            agent_1_mode="mock",
            sample_limit=3,
            run_id="forgeflow-safe-run",
        )
    )

    assert state.dataset_provenance is not None
    assert state.dataset_provenance.source_identifier == "forgeflow/source.sqlite"
    assert state.dataset_provenance.sha256 == (
        f"sha256:{hashlib.sha256(source.read_bytes()).hexdigest()}"
    )
    assert state.dataset_provenance.size_bytes == source.stat().st_size
    assert state.dataset_provenance.captured_at.tzinfo is not None
    assert state.config["dataset_source"] == state.dataset_provenance.model_dump(
        mode="json"
    )
    persisted = "\n".join(
        path.read_text(encoding="utf-8")
        for path in (output_root / "forgeflow-safe-run").rglob("*")
        if path.is_file() and path.suffix in {".json", ".yaml", ".md"}
    )
    assert str(external_root) not in persisted
    assert "ground_truth.ocel2.sqlite" not in persisted

    legacy = WorkflowRunState.model_validate(
        {
            "run_id": "legacy",
            "dataset_id": "mock_order_to_cash",
            "config": {},
            "current_step": "completed",
            "status": "completed",
            "created_at": datetime.now(UTC).isoformat(),
            "updated_at": datetime.now(UTC).isoformat(),
        }
    )
    assert legacy.dataset_provenance is None


def test_unavailable_source_fails_before_run_artifacts_are_created(
    tmp_path: Path,
) -> None:
    registry_root = tmp_path / "registry"
    _write_registry(registry_root)
    output_root = tmp_path / "runs"
    runner = WorkflowRunner(
        dataset_manager=DatasetManager(registry_root, tmp_path / "external"),
        output_root=output_root,
    )

    with pytest.raises(DatasetUnavailableError, match="forgeflow/source.sqlite"):
        runner.create_run(
            WorkflowRunRequest(dataset_id="forgeflow", run_id="must-not-exist")
        )
    assert not (output_root / "must-not-exist").exists()


def test_docker_compose_mounts_external_dataset_root_read_only() -> None:
    repository_root = Path(__file__).parents[2]
    compose = (repository_root / "docker-compose.yml").read_text(encoding="utf-8")

    assert "EXTERNAL_DATASETS_ROOT: /app/external-datasets" in compose
    assert "${EXAMPLE_RELATIONAL_DATABASES_DIR:-./datasets}" in compose
    assert ":/app/external-datasets:ro" in compose


def _write_registry(
    root: Path,
    *,
    dataset_id: str = "forgeflow",
    directory_name: str = "forgeflow",
    database: str = "source.sqlite",
    relative_source_path: str = "forgeflow/source.sqlite",
) -> None:
    dataset_dir = root / directory_name
    dataset_dir.mkdir(parents=True)
    (dataset_dir / "dataset.yaml").write_text(
        "\n".join(
            [
                f"id: {dataset_id}",
                "name: ForgeFlow",
                "description: External test dataset.",
                f"database: {database}",
                "source_type: sqlite",
                f"relative_source_path: {relative_source_path}",
                "development_only: false",
                "tables: {}",
                "",
            ]
        ),
        encoding="utf-8",
    )


def _write_source(path: Path) -> None:
    path.parent.mkdir(parents=True)
    with sqlite3.connect(path) as connection:
        connection.executescript(
            """
            CREATE TABLE work_orders (
                work_order_id INTEGER PRIMARY KEY,
                created_at TEXT NOT NULL,
                status TEXT NOT NULL
            );
            INSERT INTO work_orders VALUES (1, '2026-01-01T08:00:00Z', 'created');
            INSERT INTO work_orders VALUES (2, '2026-01-02T08:00:00Z', 'planned');
            INSERT INTO work_orders VALUES (3, '2026-01-03T08:00:00Z', 'released');
            INSERT INTO work_orders VALUES (4, '2026-01-04T08:00:00Z', 'complete');
            """
        )
