import hashlib
import os
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import sqlglot
from pydantic import ValidationError

from app.evidence.budget import EvidenceBudgetExceeded, EvidenceBudgetTracker
from app.evidence.models import (
    EvidenceAccessScope,
    EvidenceBudgetRequest,
    EvidenceNeed,
    EvidencePolicy,
    EvidenceQuestionType,
    EvidenceRequest,
    EvidenceResourceUsage,
    EvidenceResultShape,
    EvidenceStage,
    RawProbeResult,
    StatisticalEvidenceSummary,
)
from app.evidence.signatures import evidence_request_signature, stable_signature
from app.evidence.sql_sandbox import (
    EvidenceDatasetChangedError,
    EvidenceExecutionError,
    EvidenceQuery,
    EvidenceSecurityError,
    EvidenceSQLSandbox,
)
from app.evidence.store import EvidenceStore

DATASET_HASH = "sha256:" + "a" * 64


def test_sqlglot_security_dependency_is_pinned() -> None:
    assert sqlglot.__version__ == "30.17.0"


def test_evidence_contracts_keep_raw_statistics_and_interpretation_separate() -> None:
    need = EvidenceNeed(
        need_id="need-1",
        stage=EvidenceStage.AGENT_1,
        requesting_component="agent_1",
        question_type=EvidenceQuestionType.VALUE_DISTRIBUTION,
        question="Which values occur?",
        rationale="The status vocabulary is unknown.",
        decision_to_support="Choose a candidate lifecycle.",
        tables=["records"],
        columns={"records": ["status"]},
        expected_result_shape=EvidenceResultShape.DISTRIBUTION,
    )

    assert EvidenceNeed.from_json(need.to_json()) == need
    with pytest.raises(ValidationError, match="supports"):
        RawProbeResult.model_validate(
            {
                **_raw_result().model_dump(mode="python"),
                "supports": True,
            }
        )
    with pytest.raises(ValidationError, match="confidence_after"):
        StatisticalEvidenceSummary.model_validate(
            {
                **_summary().model_dump(mode="python"),
                "confidence_after": 0.9,
            }
        )


def test_evidence_request_signature_ignores_invocation_metadata() -> None:
    first = _request("request-1")
    second = _request("request-2").model_copy(
        update={
            "created_at": datetime.now(UTC) + timedelta(hours=1),
            "budget_request": EvidenceBudgetRequest(rows=99),
        }
    )

    assert evidence_request_signature(first) == evidence_request_signature(second)
    cross_run = first.model_copy(
        update={
            "run_id": "run-2",
            "stage": EvidenceStage.AGENT_3,
            "access_scope": EvidenceAccessScope(run_id="run-2"),
        }
    )
    assert evidence_request_signature(first) == evidence_request_signature(cross_run)
    assert stable_signature({"b": 2, "a": 1}) == stable_signature({"a": 1, "b": 2})


def test_budget_tracker_reserves_hard_resources_and_records_actual_cost() -> None:
    policy = EvidencePolicy(
        max_queries_per_run=2,
        max_database_milliseconds=100,
        max_rows_returned=10,
        max_bytes_returned=1_000,
        max_cells_returned=100,
        max_prompt_tokens=50,
        max_provider_calls_per_run=1,
        max_rows_per_query=10,
        max_bytes_per_query=1_000,
        max_cells_per_query=100,
        soft_max_total_cost_usd=1.0,
    )
    tracker = EvidenceBudgetTracker(policy)
    tracker.reserve(
        "reservation-1",
        DATASET_HASH,
        EvidenceBudgetRequest(
            queries=1,
            rows=8,
            provider_calls=1,
            provider_worst_case_usd=0.8,
        ),
    )

    with pytest.raises(EvidenceBudgetExceeded, match="queries"):
        tracker.reserve(
            "reservation-2",
            "sha256:" + "b" * 64,
            EvidenceBudgetRequest(queries=2),
        )
    with pytest.raises(EvidenceBudgetExceeded, match="soft_provider_cost_estimate"):
        tracker.reserve(
            "reservation-3",
            "sha256:" + "c" * 64,
            EvidenceBudgetRequest(provider_worst_case_usd=0.3),
        )

    snapshot = tracker.consume(
        "reservation-1",
        EvidenceResourceUsage(queries=1, rows=6, provider_calls=1),
        provider_actual_usd=1.2,
    )

    # The pre-call ceiling is deliberately soft: a reported actual can exceed it.
    assert snapshot.provider_estimated_usd == 0.8
    assert snapshot.provider_actual_usd == 1.2
    assert snapshot.consumed.rows == 6
    assert tracker.remaining().queries == 1


def test_sql_sandbox_executes_one_bounded_parameterized_select(tmp_path: Path) -> None:
    database = _database(tmp_path)
    sandbox = EvidenceSQLSandbox([tmp_path])
    query = EvidenceQuery(
        sql=(
            "WITH selected AS ("
            "SELECT id, status FROM records WHERE status = ? LIMIT 2"
            ") SELECT id, status FROM selected ORDER BY id LIMIT 2"
        ),
        parameters=["ready"],
        tables=["records"],
        columns={"records": ["id", "status"]},
        probe_type=EvidenceQuestionType.REPRESENTATIVE_VALUES,
    )

    result = sandbox.execute(
        database,
        query,
        EvidencePolicy(),
        request_id="request-1",
        request_signature=DATASET_HASH,
        evidence_id="evidence-1",
        expected_dataset_hash=_hash(database),
    )

    assert result.rows == [
        {"id": 1, "status": "ready"},
        {"id": 3, "status": "ready"},
    ]
    assert result.truncated is False
    assert result.dataset_hash == _hash(database)


@pytest.mark.parametrize(
    ("sql", "parameters", "code"),
    [
        ("DELETE FROM records", [], "select_required"),
        ("PRAGMA table_info(records)", [], "select_required"),
        ("ATTACH DATABASE ? AS other", ["other.sqlite"], "select_required"),
        (
            "SELECT id FROM records; SELECT status FROM records",
            [],
            "multiple_statements",
        ),
        ("SELECT id FROM records", [], "bounded_limit_required"),
        (
            "SELECT id FROM records CROSS JOIN records AS b LIMIT 2",
            [],
            "explosive_join_forbidden",
        ),
        ("SELECT readfile(?) FROM records LIMIT 1", ["secret"], "function_not_allowed"),
        (
            "SELECT id FROM records WHERE status = 'ready' LIMIT 2",
            [],
            "unbound_literal_forbidden",
        ),
    ],
)
def test_sql_sandbox_rejects_unsafe_structures(
    tmp_path: Path,
    sql: str,
    parameters: list[str],
    code: str,
) -> None:
    sandbox = EvidenceSQLSandbox([tmp_path])
    query = EvidenceQuery(
        sql=sql,
        parameters=parameters,
        tables=["records"],
        columns={"records": ["id", "status"]},
        probe_type=EvidenceQuestionType.REPRESENTATIVE_VALUES,
    )

    with pytest.raises(EvidenceSecurityError) as raised:
        sandbox.validate(query, EvidencePolicy())

    assert raised.value.code == code
    assert sql not in str(raised.value)


def test_sql_sandbox_enforces_table_column_and_function_allowlists() -> None:
    sandbox = EvidenceSQLSandbox([Path.cwd()])

    with pytest.raises(EvidenceSecurityError, match="table outside"):
        sandbox.validate(
            EvidenceQuery(
                sql="SELECT id FROM hidden LIMIT 1",
                tables=["records"],
                columns={"records": ["id"]},
                probe_type=EvidenceQuestionType.DISTINCT_COUNT,
            ),
            EvidencePolicy(),
        )
    with pytest.raises(EvidenceSecurityError, match="column outside"):
        sandbox.validate(
            EvidenceQuery(
                sql="SELECT secret FROM records LIMIT 1",
                tables=["records"],
                columns={"records": ["id"]},
                probe_type=EvidenceQuestionType.DISTINCT_COUNT,
            ),
            EvidencePolicy(),
        )
    with pytest.raises(EvidenceSecurityError, match="function outside"):
        sandbox.validate(
            EvidenceQuery(
                sql="SELECT random() FROM records LIMIT 1",
                tables=["records"],
                columns={"records": ["id"]},
                probe_type=EvidenceQuestionType.DISTINCT_COUNT,
            ),
            EvidencePolicy(),
        )


def test_sql_sandbox_allows_allowlisted_aggregate_with_bounded_limit(
    tmp_path: Path,
) -> None:
    database = _database(tmp_path)
    result = EvidenceSQLSandbox([tmp_path]).execute(
        database,
        EvidenceQuery(
            sql="SELECT COUNT(*) AS record_count FROM records LIMIT 1",
            tables=["records"],
            columns={"records": ["id"]},
            probe_type=EvidenceQuestionType.DISTINCT_COUNT,
        ),
        EvidencePolicy(),
        request_id="request-count",
        request_signature=DATASET_HASH,
        evidence_id="evidence-count",
        expected_dataset_hash=_hash(database),
    )

    assert result.rows == [{"record_count": 3}]


def test_sql_sandbox_limits_results_and_detects_dataset_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database = _database(tmp_path)
    sandbox = EvidenceSQLSandbox([tmp_path])
    query = EvidenceQuery(
        sql="SELECT id, status FROM records ORDER BY id LIMIT 3",
        tables=["records"],
        columns={"records": ["id", "status"]},
        probe_type=EvidenceQuestionType.REPRESENTATIVE_VALUES,
    )
    policy = EvidencePolicy(
        max_bytes_per_query=20,
        max_bytes_returned=20,
    )
    result = sandbox.execute(
        database,
        query,
        policy,
        request_id="request-1",
        request_signature=DATASET_HASH,
        evidence_id="evidence-1",
        expected_dataset_hash=_hash(database),
    )
    assert result.truncated is True
    assert result.bytes_returned <= 20

    signatures = iter([(1, 1), (2, 2)])
    monkeypatch.setattr(
        "app.evidence.sql_sandbox._stat_signature",
        lambda _path: next(signatures),
    )
    with pytest.raises(EvidenceDatasetChangedError):
        sandbox.execute(
            database,
            query,
            EvidencePolicy(),
            request_id="request-2",
            request_signature=DATASET_HASH,
            evidence_id="evidence-2",
            expected_dataset_hash=_hash(database),
        )


def test_sql_sandbox_blocks_reference_and_outside_runtime_paths(tmp_path: Path) -> None:
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    database = _database(runtime)
    reference = tmp_path / "reference"
    reference.mkdir()
    reference_database = _database(reference)
    sandbox = EvidenceSQLSandbox([tmp_path])
    query = EvidenceQuery(
        sql="SELECT id FROM records LIMIT 1",
        tables=["records"],
        columns={"records": ["id"]},
        probe_type=EvidenceQuestionType.DISTINCT_COUNT,
    )

    with pytest.raises(EvidenceSecurityError) as reference_error:
        sandbox.execute(
            reference_database,
            query,
            EvidencePolicy(),
            request_id="request-1",
            request_signature=DATASET_HASH,
            evidence_id="evidence-1",
            expected_dataset_hash=_hash(reference_database),
        )
    assert reference_error.value.code == "reference_source_forbidden"

    with pytest.raises(EvidenceSecurityError) as outside_error:
        EvidenceSQLSandbox([runtime]).execute(
            reference_database,
            query,
            EvidencePolicy(),
            request_id="request-2",
            request_signature=DATASET_HASH,
            evidence_id="evidence-2",
            expected_dataset_hash=_hash(reference_database),
        )
    assert outside_error.value.code == "runtime_root_violation"
    assert database.exists()


def test_sql_sandbox_interrupts_queries_at_monotonic_deadline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database = _database(tmp_path)
    with sqlite3.connect(database) as connection:
        connection.executemany(
            "INSERT INTO records (id, status) VALUES (?, ?)",
            ((index, f"status-{index % 17}") for index in range(4, 20_004)),
        )
    expected_hash = _hash(database)
    sandbox = EvidenceSQLSandbox([tmp_path])
    monotonic_values = iter([0.0])
    monkeypatch.setattr(
        "app.evidence.sql_sandbox.time.monotonic",
        lambda: next(monotonic_values, 10.0),
    )
    with pytest.raises(EvidenceExecutionError) as raised:
        sandbox.execute(
            database,
            EvidenceQuery(
                sql=(
                    "SELECT id, status FROM records "
                    "ORDER BY status, id DESC LIMIT 200"
                ),
                tables=["records"],
                columns={"records": ["id", "status"]},
                probe_type=EvidenceQuestionType.REPRESENTATIVE_VALUES,
            ),
            EvidencePolicy(query_timeout_milliseconds=1),
            request_id="request-timeout",
            request_signature=DATASET_HASH,
            evidence_id="evidence-timeout",
            expected_dataset_hash=expected_hash,
        )
    assert raised.value.code == "query_timeout"


def test_evidence_store_isolates_raw_cache_and_copies_hits_into_run(
    tmp_path: Path,
) -> None:
    store = EvidenceStore(tmp_path / "store")
    policy = EvidencePolicy(
        cache_enabled=True,
        cache_raw_results=True,
        cache_statistics=True,
    )
    first_scope = EvidenceAccessScope(run_id="run-1", user_id="user", tenant_id="org")
    second_scope = EvidenceAccessScope(run_id="run-2", user_id="user", tenant_id="org")
    first_key = store.cache_key(
        request_signature=DATASET_HASH,
        dataset_hash=DATASET_HASH,
        policy=policy,
        kind="raw",
        scope=first_scope,
    )
    second_key = store.cache_key(
        request_signature=DATASET_HASH,
        dataset_hash=DATASET_HASH,
        policy=policy,
        kind="raw",
        scope=second_scope,
    )
    assert first_key != second_key
    assert store.put_raw(first_key, first_scope, policy, _raw_result()) is True
    assert store.get_raw(first_key, second_scope, policy) is None

    run_directory = tmp_path / "runs" / "run-1"
    hit = store.get_raw(
        first_key,
        first_scope,
        policy,
        run_directory=run_directory,
    )
    assert hit is not None
    assert hit.cache_status == "hit"
    assert len(list((run_directory / "evidence" / "cache_hits").glob("*.json"))) == 1


def test_evidence_store_versions_ttl_size_and_disabled_cache(tmp_path: Path) -> None:
    store = EvidenceStore(tmp_path / "store")
    scope = EvidenceAccessScope(run_id="run-1")
    disabled = EvidencePolicy()
    key = store.cache_key(
        request_signature=DATASET_HASH,
        dataset_hash=DATASET_HASH,
        policy=disabled,
        kind="statistics",
        scope=scope,
    )
    assert store.put_summary(key, scope, disabled, _summary()) is False

    first_policy = EvidencePolicy(cache_enabled=True, cache_ttl_seconds=1)
    second_policy = first_policy.model_copy(update={"summary_version": "2.0"})
    first_key = store.cache_key(
        request_signature=DATASET_HASH,
        dataset_hash=DATASET_HASH,
        policy=first_policy,
        kind="statistics",
        scope=scope,
    )
    second_key = store.cache_key(
        request_signature=DATASET_HASH,
        dataset_hash=DATASET_HASH,
        policy=second_policy,
        kind="statistics",
        scope=scope,
    )
    assert first_key != second_key
    assert store.put_summary(first_key, scope, first_policy, _summary()) is True
    entry = next((tmp_path / "store" / "cache").rglob("*.json"))
    old = datetime.now().timestamp() - 10
    os.utime(entry, (old, old))
    assert store.get_summary(first_key, scope, first_policy) is None

    size_store = EvidenceStore(tmp_path / "size-store")
    size_policy = EvidencePolicy(cache_enabled=True, cache_max_bytes=500)
    keys = [
        size_store.cache_key(
            request_signature="sha256:" + character * 64,
            dataset_hash=DATASET_HASH,
            policy=size_policy,
            kind="statistics",
            scope=scope,
        )
        for character in ("b", "c")
    ]
    size_store.put_summary(keys[0], scope, size_policy, _summary())
    size_store.put_summary(
        keys[1],
        scope,
        size_policy,
        _summary().model_copy(update={"summary_id": "summary-2"}),
    )
    cache_files = list((tmp_path / "size-store" / "cache").rglob("*.json"))
    assert len(cache_files) == 1
    assert sum(path.stat().st_size for path in cache_files) <= 500
    assert size_store.clear() == 1
    assert not list((tmp_path / "size-store" / "cache").rglob("*.json"))


def _request(request_id: str) -> EvidenceRequest:
    return EvidenceRequest(
        request_id=request_id,
        need_id="need-1",
        run_id="run-1",
        stage=EvidenceStage.AGENT_1,
        dataset_id="dataset",
        dataset_hash=DATASET_HASH,
        policy_version="1.0",
        probe_version="1.0",
        probe_type=EvidenceQuestionType.VALUE_DISTRIBUTION,
        tier=2,
        tables=["records"],
        columns={"records": ["status"]},
        expected_result_shape=EvidenceResultShape.DISTRIBUTION,
        access_scope=EvidenceAccessScope(run_id="run-1"),
    )


def _raw_result() -> RawProbeResult:
    return RawProbeResult(
        evidence_id="evidence-1",
        request_id="request-1",
        request_signature=DATASET_HASH,
        dataset_hash=DATASET_HASH,
        policy_version="1.0",
        probe_version="1.0",
        probe_type=EvidenceQuestionType.VALUE_DISTRIBUTION,
        normalized_query="SELECT status FROM records LIMIT 1",
        parameter_digest=DATASET_HASH,
        tables=["records"],
        columns=["status"],
        rows=[{"status": "ready"}],
        row_count=1,
        rows_returned=1,
        bytes_returned=18,
        cells_returned=1,
        database_milliseconds=1,
        result_digest=DATASET_HASH,
        truncated=False,
    )


def _summary() -> StatisticalEvidenceSummary:
    return StatisticalEvidenceSummary(
        summary_id="summary-1",
        evidence_id="evidence-1",
        raw_result_digest=DATASET_HASH,
        method="value-count-summary",
        method_version="1.0",
        metrics={"distinct_count": 1},
    )


def _database(root: Path) -> Path:
    path = root / "source.sqlite"
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE records (id INTEGER PRIMARY KEY, status TEXT NOT NULL)"
        )
        connection.executemany(
            "INSERT INTO records (id, status) VALUES (?, ?)",
            [(1, "ready"), (2, "held"), (3, "ready")],
        )
    return path


def _hash(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
