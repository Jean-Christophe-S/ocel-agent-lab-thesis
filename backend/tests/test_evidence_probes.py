import hashlib
import json
import sqlite3
from pathlib import Path

import pytest

from app.datasets.manager import DatasetManager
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
)
from app.evidence.probes import DeterministicProbeCompiler, EvidenceProbeCompilerError
from app.evidence.profiling import EvidenceProfiler, EvidenceProfilingError
from app.evidence.service import EvidenceProbeService
from app.evidence.signatures import evidence_request_signature
from app.evidence.sql_sandbox import EvidenceSQLSandbox
from app.evidence.store import EvidenceStore
from app.evidence.summaries import DeterministicProbeSummarizer


@pytest.fixture
def evidence_dataset(tmp_path: Path) -> tuple[DatasetManager, Path, Path]:
    registry = tmp_path / "registry"
    external = tmp_path / "external"
    dataset = registry / "forgeflow"
    dataset.mkdir(parents=True)
    (dataset / "dataset.yaml").write_text(
        "\n".join(
            [
                "id: forgeflow",
                "name: ForgeFlow Probe Fixture",
                "description: Provider-free evidence fixture.",
                "database: source.sqlite",
                "source_type: sqlite",
                "relative_source_path: forgeflow/source.sqlite",
                "development_only: false",
                "tags: [external, benchmark]",
                "tables: {}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    source = external / "forgeflow" / "source.sqlite"
    source.parent.mkdir(parents=True)
    connection = sqlite3.connect(source)
    connection.executescript(
        """
        CREATE TABLE customers (
            customer_id INTEGER PRIMARY KEY,
            name TEXT NOT NULL
        );
        CREATE TABLE orders (
            order_id INTEGER PRIMARY KEY,
            customer_id INTEGER,
            status TEXT,
            occurred_at TEXT,
            payload TEXT,
            external_ref TEXT
        );
        INSERT INTO customers VALUES (1, 'Ada'), (2, 'Bob'), (3, 'Cid');
        INSERT INTO orders VALUES
            (1, 1, 'new', '2026-01-01T10:00:00Z', '{"version":1,"x":2}', 'A'),
            (2, 1, 'done', '2026-01-02T10:00:00Z', '{"version":1,"x":3}', 'A'),
            (3, 2, 'new', '2026-01-03T10:00:00Z', 'not-json', 'B'),
            (4, 99, NULL, NULL, '{"schema_version":"2"}', NULL);
        """
    )
    connection.commit()
    connection.close()
    return DatasetManager(registry, external), external, source


def test_multitable_single_table_probe_is_rejected_and_persisted_without_query(
    evidence_dataset, tmp_path, monkeypatch
):
    manager, external, source = evidence_dataset
    policy = _policy()
    request = _request(
        EvidenceQuestionType.REPRESENTATIVE_VALUES,
        ["orders", "customers"],
        {"orders": ["order_id"], "customers": ["customer_id"]},
        _hash(source),
    )
    sandbox = EvidenceSQLSandbox([external])

    def forbidden(*args, **kwargs):
        raise AssertionError("Invalid probe must not reach SQL execution")

    monkeypatch.setattr(sandbox, "execute", forbidden)
    service = EvidenceProbeService(
        datasets=manager, sandbox=sandbox, store=EvidenceStore(tmp_path / "cache")
    )
    budget = EvidenceBudgetTracker(policy)
    run = tmp_path / "run"
    with pytest.raises(EvidenceProbeCompilerError, match="exactly one table"):
        service.execute(
            request,
            schema=manager.inspect_schema_tier0("forgeflow"),
            policy=policy,
            budget=budget,
            run_directory=run,
        )
    saved = list(run.glob("evidence/probes/*/execution.json"))
    assert len(saved) == 1
    report = json.loads(saved[0].read_text(encoding="utf-8"))
    assert report["status"] == "failed"
    assert report["query_signature"] is None
    assert report["error_code"] == "invalid_probe_request"
    assert budget.snapshot().consumed.queries == 0


def _overlap_fixture(source):
    with sqlite3.connect(source) as connection:
        connection.executescript(
            """
            CREATE TABLE primary_observations (
                run_key TEXT, label TEXT, tick INTEGER, step INTEGER, value REAL,
                quality_flag INTEGER,
                PRIMARY KEY (run_key, label, tick, step, value, quality_flag)
            );
            CREATE TABLE secondary_observations (
                ref_run TEXT, ref_label TEXT, ref_tick INTEGER,
                ref_step INTEGER, ref_value REAL
            );
            INSERT INTO primary_observations VALUES
                ('r1', 'm1', 10, 0, 1.0, 0), ('r1', 'm1', 10, 0, 1.0, 1);
            INSERT INTO secondary_observations VALUES ('r1', 'm1', 10, 0, 1.0);
            """
        )
    return {
        "primary_observations": [
            "run_key", "label", "tick", "step", "value", "quality_flag"
        ],
        "secondary_observations": [
            "ref_run", "ref_label", "ref_tick", "ref_step", "ref_value"
        ],
    }


@pytest.mark.parametrize("reverse", [False, True])
def test_overlap_unequal_keys_report_direction_and_unpaired_fields_without_query(
    evidence_dataset, tmp_path, monkeypatch, reverse
):
    manager, external, source = evidence_dataset
    columns = _overlap_fixture(source)
    tables = list(columns)
    if reverse:
        tables.reverse()
    schema = manager.inspect_schema_tier0("forgeflow")
    request = _request(
        EvidenceQuestionType.SOURCE_OVERLAP, tables, columns, _hash(source)
    )
    sandbox = EvidenceSQLSandbox([external])

    def forbidden(*args, **kwargs):
        raise AssertionError("Unequal keys must not reach SQL validation or execution")

    monkeypatch.setattr(sandbox, "validate", forbidden)
    monkeypatch.setattr(sandbox, "execute", forbidden)
    service = EvidenceProbeService(
        datasets=manager,
        sandbox=sandbox,
        store=EvidenceStore(tmp_path / "overlap-cache"),
    )
    policy = _policy()
    budget = EvidenceBudgetTracker(policy)
    run = tmp_path / "overlap-run"
    with pytest.raises(EvidenceProbeCompilerError, match="exact positional") as raised:
        service.execute(
            request, schema=schema, policy=policy, budget=budget, run_directory=run
        )
    message = str(raised.value)
    assert "primary_observations: 6 columns" in message
    assert "secondary_observations: 5 columns" in message
    side = "target" if reverse else "source"
    assert f"{side} columns: ['quality_flag']" in message
    assert "do not drop identity fields or invent counterparts" in message
    assert "Partial overlap alone is not occurrence identity evidence" in message
    assert request.columns == columns
    saved = next(run.glob("evidence/probes/*/execution.json"))
    report = json.loads(saved.read_text(encoding="utf-8"))
    assert report["status"] == "failed"
    assert report["error_code"] == "invalid_probe_request"
    assert report["query_signature"] is None
    assert report["actual_usage"]["queries"] == 0
    assert budget.snapshot().consumed.queries == 0
    assert not list(run.glob("evidence/probes/*/raw_result.json"))


def test_overlap_keeps_exact_positional_projection_without_certifying_full_identity(
    evidence_dataset,
):
    manager, external, source = evidence_dataset
    complete_columns = _overlap_fixture(source)
    columns = {
        "primary_observations": complete_columns["primary_observations"][:-1],
        "secondary_observations": complete_columns["secondary_observations"],
    }
    request = _request(
        EvidenceQuestionType.SOURCE_OVERLAP, list(columns), columns, _hash(source)
    )
    schema = manager.inspect_schema_tier0("forgeflow")
    policy = _policy()
    query = DeterministicProbeCompiler().compile(request, schema, policy)
    assert (
        '"s"."run_key", "s"."label", "s"."tick", "s"."step", "s"."value"'
    ) in query.sql
    assert (
        '"t"."ref_run", "t"."ref_label", "t"."ref_tick", '
        '"t"."ref_step", "t"."ref_value"'
    ) in query.sql
    assert "CAST" not in query.sql
    assert "quality_flag" not in query.sql
    result = EvidenceSQLSandbox([external]).execute(
        source, query, policy,
        request_id=request.request_id,
        request_signature=evidence_request_signature(request),
        evidence_id="projected-overlap",
        expected_dataset_hash=request.dataset_hash,
    )
    # Two different complete identities share this projection. Matching it
    # cannot erase the source-only flag or establish one common occurrence.
    assert result.rows == [{"source_non_null_rows": 2, "matched_source_rows": 2}]
    with sqlite3.connect(source) as connection:
        assert connection.execute(
            "SELECT COUNT(DISTINCT quality_flag) FROM primary_observations"
        ).fetchone()[0] == 2


@pytest.mark.parametrize("probe_type", [
    EvidenceQuestionType.VALUE_DISTRIBUTION,
    EvidenceQuestionType.TOP_VALUES,
    EvidenceQuestionType.RARE_VALUES,
])
@pytest.mark.parametrize("column", ["status", "value", "frequency"])
def test_single_frequency_probe_preserves_literal_values(
    evidence_dataset, tmp_path, probe_type, column
):
    manager, external, source = evidence_dataset
    with sqlite3.connect(source) as connection:
        connection.execute(f'CREATE TABLE categories ("{column}" TEXT)')
        connection.executemany(
            "INSERT INTO categories VALUES (?)",
            [("open",), ("open",), ("closed",), (None,)],
        )
    policy = _policy()
    request = _request(
        probe_type, ["categories"], {"categories": [column]}, _hash(source)
    )
    service = EvidenceProbeService(
        datasets=manager,
        sandbox=EvidenceSQLSandbox([external]),
        store=EvidenceStore(tmp_path / "scalar-cache"),
    )
    result = service.execute(
        request,
        schema=manager.inspect_schema_tier0("forgeflow"),
        policy=policy,
        budget=EvidenceBudgetTracker(policy),
        run_directory=tmp_path / "scalar-run",
    )
    expected = [{"value": "open", "frequency": 2}, {"value": "closed", "frequency": 1}]
    if probe_type == EvidenceQuestionType.RARE_VALUES:
        expected.reverse()
    assert result.raw_result.columns == [column]
    assert result.raw_result.rows == expected
    assert result.summary.metrics["frequencies"] == expected
    assert result.summary.metrics["frequency_sum_in_bounded_result"] == 3
    assert "joint_columns" not in result.summary.metrics
    assert "null_policy" not in result.summary.metrics


def test_outdated_frequency_summary_is_regenerated_from_cached_raw(
    evidence_dataset, tmp_path, monkeypatch
):
    manager, external, source = evidence_dataset
    policy = _policy(cache_enabled=True, cache_statistics=True, cache_raw_results=True)
    request = _request(
        EvidenceQuestionType.TOP_VALUES,
        ["orders"], {"orders": ["status"]}, _hash(source),
    )
    summarizer = DeterministicProbeSummarizer()
    monkeypatch.setattr(summarizer, "VERSION", "outdated")
    service = EvidenceProbeService(
        datasets=manager,
        sandbox=EvidenceSQLSandbox([external]),
        store=EvidenceStore(tmp_path / "version-cache"),
        summarizer=summarizer,
    )
    schema = manager.inspect_schema_tier0("forgeflow")
    budget = EvidenceBudgetTracker(policy)
    first = service.execute(
        request, schema=schema, policy=policy, budget=budget,
        run_directory=tmp_path / "old-version-run",
    )
    monkeypatch.setattr(summarizer, "VERSION", DeterministicProbeSummarizer.VERSION)

    def forbidden(*args, **kwargs):
        raise AssertionError("Summary refresh must reuse cached raw evidence")

    monkeypatch.setattr(service.sandbox, "execute", forbidden)
    refreshed = service.execute(
        request, schema=schema, policy=policy, budget=budget,
        run_directory=tmp_path / "new-version-run",
    )
    assert refreshed.summary.method_version == DeterministicProbeSummarizer.VERSION
    assert refreshed.summary.summary_id != first.summary.summary_id
    assert refreshed.raw_result is not None
    assert refreshed.summary.metrics["frequencies"] == [
        {"value": "new", "frequency": 2}, {"value": "done", "frequency": 1}
    ]
    assert budget.snapshot().consumed.queries == 1
    assert len(list((tmp_path / "version-cache").rglob("*.json"))) == 3


def test_joint_frequency_probe_preserves_column_values_counts_and_null_policy(
    evidence_dataset, tmp_path
):
    manager, external, source = evidence_dataset
    with sqlite3.connect(source) as connection:
        connection.execute(
            "INSERT INTO orders (order_id, customer_id, status) VALUES (5, 1, 'new')"
        )
    policy = _policy()
    request = _request(
        EvidenceQuestionType.VALUE_DISTRIBUTION,
        ["orders"],
        {"orders": ["customer_id", "status"]},
        _hash(source),
    )
    budget = EvidenceBudgetTracker(policy)
    service = EvidenceProbeService(
        datasets=manager,
        sandbox=EvidenceSQLSandbox([external]),
        store=EvidenceStore(tmp_path / "joint-cache"),
    )
    result = service.execute(
        request,
        schema=manager.inspect_schema_tier0("forgeflow"),
        policy=policy,
        budget=budget,
        run_directory=tmp_path / "joint-run",
    )
    metrics = result.summary.metrics
    assert metrics["joint_columns"] == ["customer_id", "status"]
    assert metrics["null_policy"] == "complete_cases_only"
    assert metrics["frequency_sum_in_bounded_result"] == 4
    assert {"value": {"customer_id": 1, "status": "new"}, "frequency": 2} in metrics[
        "frequencies"
    ]
    assert budget.snapshot().consumed.queries == 1
    assert result.raw_result.rows_returned <= policy.max_rows_per_query


def test_tier0_uses_metadata_only_without_profiles_or_samples(
    evidence_dataset: tuple[DatasetManager, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager, _external, _source = evidence_dataset

    def forbidden(*_args, **_kwargs):
        raise AssertionError("Tier 0 performed an unbounded value scan")

    monkeypatch.setattr(manager, "_column_profile", forbidden)
    monkeypatch.setattr(manager, "sample_rows", forbidden)
    monkeypatch.setattr(manager, "_row_count", forbidden)
    monkeypatch.setattr(manager, "_infer_relation_evidence", forbidden)

    schema = manager.inspect_schema_tier0("forgeflow")

    assert schema.metadata["evidence_profile_tier"] == 0
    assert schema.metadata["value_scans_performed"] is False
    assert schema.inferred_relations == []
    assert all(table.row_count is None for table in schema.tables)
    assert all(table.sample_rows is None for table in schema.tables)
    assert all(
        column.profile is None for table in schema.tables for column in table.columns
    )


@pytest.mark.parametrize(
    ("probe_type", "tables", "columns"),
    [
        (
            EvidenceQuestionType.REPRESENTATIVE_VALUES,
            ["orders"],
            {"orders": ["order_id", "status"]},
        ),
        (
            EvidenceQuestionType.VALUE_DIVERSE_SAMPLE,
            ["orders"],
            {"orders": ["status"]},
        ),
        (
            EvidenceQuestionType.TOP_VALUES,
            ["orders"],
            {"orders": ["status"]},
        ),
        (
            EvidenceQuestionType.RARE_VALUES,
            ["orders"],
            {"orders": ["status"]},
        ),
        (
            EvidenceQuestionType.NULL_DISTRIBUTION,
            ["orders"],
            {"orders": ["customer_id"]},
        ),
        (
            EvidenceQuestionType.DISTINCT_COUNT,
            ["orders"],
            {"orders": ["customer_id"]},
        ),
        (
            EvidenceQuestionType.CANDIDATE_KEY,
            ["orders"],
            {"orders": ["external_ref"]},
        ),
        (
            EvidenceQuestionType.TIMESTAMP_PROFILE,
            ["orders"],
            {"orders": ["occurred_at"]},
        ),
        (
            EvidenceQuestionType.JSON_PROFILE,
            ["orders"],
            {"orders": ["payload"]},
        ),
        (
            EvidenceQuestionType.RELATION_COVERAGE,
            ["orders", "customers"],
            {"orders": ["customer_id"], "customers": ["customer_id"]},
        ),
        (
            EvidenceQuestionType.ORPHANS,
            ["orders", "customers"],
            {"orders": ["customer_id"], "customers": ["customer_id"]},
        ),
        (
            EvidenceQuestionType.JOIN_CARDINALITY,
            ["orders", "customers"],
            {"orders": ["customer_id"], "customers": ["customer_id"]},
        ),
        (
            EvidenceQuestionType.FAN_OUT,
            ["orders", "customers"],
            {"orders": ["customer_id"], "customers": ["customer_id"]},
        ),
        (
            EvidenceQuestionType.SOURCE_OVERLAP,
            ["orders", "customers"],
            {"orders": ["customer_id"], "customers": ["customer_id"]},
        ),
        (
            EvidenceQuestionType.DOCUMENT_FLOW,
            ["orders", "customers"],
            {"orders": ["customer_id"], "customers": ["customer_id"]},
        ),
        (
            EvidenceQuestionType.DUPLICATES,
            ["orders"],
            {"orders": ["external_ref"]},
        ),
    ],
)
def test_probe_library_compiles_and_executes_bounded_deterministic_queries(
    evidence_dataset: tuple[DatasetManager, Path, Path],
    probe_type: EvidenceQuestionType,
    tables: list[str],
    columns: dict[str, list[str]],
) -> None:
    manager, external, source = evidence_dataset
    schema = manager.inspect_schema_tier0("forgeflow")
    policy = _policy()
    request = _request(probe_type, tables, columns, _hash(source))
    compiler = DeterministicProbeCompiler()
    query = compiler.compile(request, schema, policy)
    sandbox = EvidenceSQLSandbox([external])

    first = sandbox.execute(
        source,
        query,
        policy,
        request_id=request.request_id,
        request_signature=evidence_request_signature(request),
        evidence_id="evidence-1",
        expected_dataset_hash=request.dataset_hash,
    )
    second = sandbox.execute(
        source,
        query,
        policy,
        request_id=request.request_id,
        request_signature=evidence_request_signature(request),
        evidence_id="evidence-2",
        expected_dataset_hash=request.dataset_hash,
    )
    summary = DeterministicProbeSummarizer().summarize(first)

    assert first.rows == second.rows
    assert first.result_digest == second.result_digest
    assert first.rows_returned <= policy.max_rows_per_query
    serialized = summary.to_json()
    assert "supports" not in serialized
    assert "confidence_after" not in serialized


def test_tier1_is_candidate_relevant_deterministic_and_bounded(
    evidence_dataset: tuple[DatasetManager, Path, Path],
) -> None:
    manager, _external, source = evidence_dataset
    schema = manager.inspect_schema_tier0("forgeflow")
    policy = _policy(max_requests_per_round=3)
    profiler = EvidenceProfiler()

    first = profiler.plan_tier1(
        schema=schema,
        run_id="run-1",
        dataset_id="forgeflow",
        dataset_hash=_hash(source),
        relevant_columns={"orders": ["status", "occurred_at", "order_id"]},
        policy=policy,
    )
    second = profiler.plan_tier1(
        schema=schema,
        run_id="run-1",
        dataset_id="forgeflow",
        dataset_hash=_hash(source),
        relevant_columns={"orders": ["order_id", "occurred_at", "status"]},
        policy=policy,
    )

    assert first.plan_id == second.plan_id
    assert len(first.requests) == 3
    assert first.truncated is True
    assert {table for request in first.requests for table in request.tables} == {
        "orders"
    }
    with pytest.raises(EvidenceProfilingError, match="candidate-relevant"):
        profiler.plan_tier1(
            schema=schema,
            run_id="run-1",
            dataset_id="forgeflow",
            dataset_hash=_hash(source),
            relevant_columns={},
            policy=policy,
        )


def test_summaries_measure_json_coverage_duplicates_and_fan_out_without_claims(
    evidence_dataset: tuple[DatasetManager, Path, Path],
) -> None:
    manager, external, source = evidence_dataset
    schema = manager.inspect_schema_tier0("forgeflow")
    policy = _policy()
    sandbox = EvidenceSQLSandbox([external])
    compiler = DeterministicProbeCompiler()
    summarizer = DeterministicProbeSummarizer()

    cases = [
        (
            EvidenceQuestionType.JSON_PROFILE,
            ["orders"],
            {"orders": ["payload"]},
        ),
        (
            EvidenceQuestionType.RELATION_COVERAGE,
            ["orders", "customers"],
            {"orders": ["customer_id"], "customers": ["customer_id"]},
        ),
        (
            EvidenceQuestionType.DUPLICATES,
            ["orders"],
            {"orders": ["external_ref"]},
        ),
        (
            EvidenceQuestionType.FAN_OUT,
            ["orders", "customers"],
            {"orders": ["customer_id"], "customers": ["customer_id"]},
        ),
    ]
    metrics = {}
    for probe_type, tables, columns in cases:
        request = _request(probe_type, tables, columns, _hash(source))
        raw = sandbox.execute(
            source,
            compiler.compile(request, schema, policy),
            policy,
            request_id=request.request_id,
            request_signature=evidence_request_signature(request),
            evidence_id=f"evidence-{probe_type.value}",
            expected_dataset_hash=request.dataset_hash,
        )
        metrics[probe_type] = summarizer.summarize(raw).metrics

    assert metrics[EvidenceQuestionType.JSON_PROFILE]["valid_json_weight"] == 3
    assert metrics[EvidenceQuestionType.JSON_PROFILE]["invalid_json_weight"] == 1
    assert metrics[EvidenceQuestionType.RELATION_COVERAGE] == {
        "source_non_null_rows": 4,
        "matched_source_rows": 3,
        "orphan_source_rows": 1,
        "value_inclusion_ratio": 0.75,
    }
    assert (
        metrics[EvidenceQuestionType.DUPLICATES][
            "duplicate_excess_rows_in_returned_groups"
        ]
        == 1
    )
    assert metrics[EvidenceQuestionType.FAN_OUT]["target_keys_with_fan_out_risk"] == 0


def test_tier2_requires_a_concrete_supported_evidence_need(
    evidence_dataset: tuple[DatasetManager, Path, Path],
) -> None:
    manager, _external, source = evidence_dataset
    need = EvidenceNeed(
        need_id="need-relation-coverage",
        stage=EvidenceStage.AGENT_3,
        requesting_component="agent_3",
        question_type=EvidenceQuestionType.RELATION_COVERAGE,
        question="How many order customer keys resolve?",
        rationale="The proposed relation has not been measured.",
        decision_to_support="Retain or abstain from the relation.",
        tables=["orders", "customers"],
        columns={"orders": ["customer_id"], "customers": ["customer_id"]},
        expected_result_shape=EvidenceResultShape.RELATION_METRICS,
        blocking=True,
    )

    plan = EvidenceProfiler().plan_tier2(
        need=need,
        run_id="run-1",
        dataset_id="forgeflow",
        dataset_hash=_hash(source),
        policy=_policy(),
    )

    assert plan.tier == 2
    assert plan.requests[0].need_id == need.need_id
    assert plan.requests[0].probe_type is EvidenceQuestionType.RELATION_COVERAGE
    assert (
        manager.inspect_schema_tier0("forgeflow").metadata["value_scans_performed"]
        is False
    )


def test_existing_profiles_are_reused_without_interpretive_fields(
    evidence_dataset: tuple[DatasetManager, Path, Path],
) -> None:
    manager, _external, _source = evidence_dataset
    schema = manager.inspect_schema("forgeflow", sample_limit=1)

    summaries = EvidenceProfiler().summaries_from_existing_schema(schema)
    serialized = json.dumps(
        [summary.model_dump(mode="json") for summary in summaries],
        sort_keys=True,
    )

    assert summaries
    assert "confidence" not in serialized
    assert "automatic_path_eligible" not in serialized
    assert "rationale" not in serialized
    assert "supports" not in serialized


def test_provider_free_forgeflow_probe_smoke_persists_and_reuses_statistics(
    evidence_dataset: tuple[DatasetManager, Path, Path],
    tmp_path: Path,
) -> None:
    manager, external, source = evidence_dataset
    policy = _policy(cache_enabled=True, cache_statistics=True)
    schema = manager.inspect_schema_tier0("forgeflow")
    request = _request(
        EvidenceQuestionType.TOP_VALUES,
        ["orders"],
        {"orders": ["status"]},
        _hash(source),
    )
    budget = EvidenceBudgetTracker(policy)
    service = EvidenceProbeService(
        datasets=manager,
        sandbox=EvidenceSQLSandbox([external]),
        store=EvidenceStore(tmp_path / "evidence-store"),
    )
    run_directory = tmp_path / "runs" / "run-1"

    first = service.execute(
        request,
        schema=schema,
        policy=policy,
        budget=budget,
        run_directory=run_directory,
    )
    second = service.execute(
        request,
        schema=schema,
        policy=policy,
        budget=budget,
        run_directory=run_directory,
    )

    assert first.raw_result is not None
    assert first.summary.metrics["values_returned"] == 2
    assert second.raw_result is None
    assert second.execution.status.value == "cache_hit"
    assert budget.snapshot().consumed.queries == 1
    assert budget.snapshot().cache_hits == 1
    assert budget.snapshot().cache_misses == 1
    execution_artifacts = list(
        (run_directory / "evidence" / "probes").glob("*/execution.json")
    )
    assert len(execution_artifacts) == 1
    persisted_first = json.loads(execution_artifacts[0].read_text(encoding="utf-8"))
    assert persisted_first["status"] == "completed"
    assert (
        len(list((run_directory / "evidence" / "probes").glob("*/cache_reuse.json")))
        == 1
    )
    assert not any("provider" in path.name for path in run_directory.rglob("*"))


def test_probe_service_stops_before_query_when_hard_budget_is_exhausted(
    evidence_dataset: tuple[DatasetManager, Path, Path],
    tmp_path: Path,
) -> None:
    manager, external, source = evidence_dataset
    policy = _policy(max_queries_per_run=1)
    budget = EvidenceBudgetTracker(policy)
    budget.reserve(
        "already-used",
        "sha256:" + "a" * 64,
        EvidenceBudgetRequest(queries=1),
    )
    budget.consume("already-used", EvidenceResourceUsage(queries=1))
    request = _request(
        EvidenceQuestionType.TOP_VALUES,
        ["orders"],
        {"orders": ["status"]},
        _hash(source),
    )
    run_directory = tmp_path / "runs" / "run-1"
    service = EvidenceProbeService(
        datasets=manager,
        sandbox=EvidenceSQLSandbox([external]),
        store=EvidenceStore(tmp_path / "store"),
    )

    with pytest.raises(EvidenceBudgetExceeded, match="queries"):
        service.execute(
            request,
            schema=manager.inspect_schema_tier0("forgeflow"),
            policy=policy,
            budget=budget,
            run_directory=run_directory,
        )

    execution = next((run_directory / "evidence" / "probes").glob("*/execution.json"))
    payload = json.loads(execution.read_text(encoding="utf-8"))
    assert payload["status"] == "failed"
    assert payload["error_code"] == "budget_queries"
    assert not list((run_directory / "evidence" / "probes").glob("*/raw_result.json"))


@pytest.mark.parametrize("columns, expected", [
    (["order_id"], (4, 4, 0, 0, True)),
    (["external_ref"], (4, 3, 1, 1, False)),
    (["external_ref", "status"], (4, 3, 0, 0, False)),
    (["customer_id", "order_id"], (4, 4, 0, 0, True)),
])
def test_candidate_key_reports_complete_nullness_and_uniqueness(
    evidence_dataset, tmp_path, columns, expected
):
    manager, external, source = evidence_dataset
    policy = _policy()
    request = _request(
        EvidenceQuestionType.CANDIDATE_KEY,
        ["orders"], {"orders": columns}, _hash(source)
    )
    budget = EvidenceBudgetTracker(policy)
    service = EvidenceProbeService(
        datasets=manager, sandbox=EvidenceSQLSandbox([external]),
        store=EvidenceStore(tmp_path / "key-cache"),
    )
    result = service.execute(
        request, schema=manager.inspect_schema_tier0("forgeflow"), policy=policy,
        budget=budget, run_directory=tmp_path / "key-run",
    )
    metrics = result.summary.metrics
    assert tuple(metrics[key] for key in (
        "total_rows", "non_null_key_rows", "duplicate_groups_total",
        "duplicate_excess_rows_total", "non_empty_unique_non_null_key",
    )) == expected
    assert metrics["null_key_rows"] == expected[0] - expected[1]
    assert metrics["key_nullness_checked"] is True
    assert budget.snapshot().consumed.queries == 1


@pytest.mark.parametrize("values, expected", [
    ([], (0, 0)), ([(None, None), (None, "a")], (2, 0)),
])
def test_candidate_key_empty_or_null_only_is_not_a_proven_key(
    evidence_dataset, tmp_path, values, expected
):
    manager, external, source = evidence_dataset
    with sqlite3.connect(source) as connection:
        connection.execute("CREATE TABLE keys_fixture (first TEXT, second TEXT)")
        connection.executemany("INSERT INTO keys_fixture VALUES (?, ?)", values)
    policy = _policy()
    request = _request(
        EvidenceQuestionType.CANDIDATE_KEY, ["keys_fixture"],
        {"keys_fixture": ["first", "second"]}, _hash(source),
    )
    query = DeterministicProbeCompiler().compile(
        request, manager.inspect_schema_tier0("forgeflow"), policy
    )
    raw = EvidenceSQLSandbox([external]).execute(
        source, query, policy, request_id=request.request_id,
        request_signature=evidence_request_signature(request), evidence_id="empty-key",
        expected_dataset_hash=request.dataset_hash,
    )
    metrics = DeterministicProbeSummarizer().summarize(raw).metrics
    assert (metrics["total_rows"], metrics["non_null_key_rows"]) == expected
    assert metrics["non_empty_unique_non_null_key"] is False
    assert metrics["duplicate_groups_total"] == 0


def test_candidate_key_bounded_result_keeps_global_totals_and_legacy_uncertainty(
    evidence_dataset, tmp_path
):
    manager, external, source = evidence_dataset
    with sqlite3.connect(source) as connection:
        connection.execute("UPDATE orders SET external_ref='B' WHERE order_id=4")
    policy = _policy()
    request = _request(
        EvidenceQuestionType.CANDIDATE_KEY,
        ["orders"], {"orders": ["external_ref"]}, _hash(source)
    ).model_copy(update={"parameters": {"limit": 1}})
    query = DeterministicProbeCompiler().compile(
        request, manager.inspect_schema_tier0("forgeflow"), policy
    )
    raw = EvidenceSQLSandbox([external]).execute(
        source, query, policy, request_id=request.request_id,
        request_signature=evidence_request_signature(request),
        evidence_id="bounded-key",
        expected_dataset_hash=request.dataset_hash,
    )
    summarizer = DeterministicProbeSummarizer()
    metrics = summarizer.summarize(raw).metrics
    assert metrics["total_rows"] == 4
    assert metrics["duplicate_groups_total"] == 2
    assert metrics["duplicate_excess_rows_total"] == 2
    assert raw.rows_returned == 1
    legacy = raw.model_copy(
        update={"rows": [{"external_ref": "A", "duplicate_count": 2}]}
    )
    old_metrics = summarizer.summarize(legacy).metrics
    assert old_metrics["key_nullness_checked"] is False
    assert "null_key_rows" not in old_metrics
    assert "non_empty_unique_non_null_key" not in old_metrics


@pytest.mark.parametrize("table,width,ctes", [
    ("wide_keys", 12, 3), ("narrow_keys", 1, 0), ("key_statistics", 1, 3),
])
def test_key_statistics_preserve_legacy_probe_under_tighter_sql_limits(
    evidence_dataset, tmp_path, table, width, ctes
):
    manager, external, source = evidence_dataset
    columns = [f"part_{n}" for n in range(width)]
    with sqlite3.connect(source) as connection:
        connection.execute(
            f'CREATE TABLE "{table}" ('
            + ', '.join(f'"{column}" INTEGER' for column in columns) + ')'
        )
        connection.executemany(
            f'INSERT INTO "{table}" VALUES (' + ','.join('?' for _ in columns) + ')',
            [[1] * width, [1] * width, [None] * width],
        )
    policy = _policy(max_ctes_per_query=ctes)
    request = _request(
        EvidenceQuestionType.CANDIDATE_KEY, [table], {table: columns}, _hash(source)
    )
    query = DeterministicProbeCompiler().compile(
        request, manager.inspect_schema_tier0("forgeflow"), policy
    )
    raw = EvidenceSQLSandbox([external]).execute(
        source, query, policy, request_id=request.request_id,
        request_signature=evidence_request_signature(request),
        evidence_id="limited-key",
        expected_dataset_hash=request.dataset_hash,
    )
    metrics = DeterministicProbeSummarizer().summarize(raw).metrics
    assert metrics["key_nullness_checked"] is False
    assert metrics["duplicate_groups_returned"] == 1
    assert metrics["duplicate_excess_rows_in_returned_groups"] == 1
    assert "non_empty_unique_non_null_key" not in metrics


def _request(
    probe_type: EvidenceQuestionType,
    tables: list[str],
    columns: dict[str, list[str]],
    dataset_hash: str,
) -> EvidenceRequest:
    return EvidenceRequest(
        request_id=f"request-{probe_type.value}",
        need_id=f"need-{probe_type.value}",
        run_id="run-1",
        stage=EvidenceStage.AGENT_1,
        dataset_id="forgeflow",
        dataset_hash=dataset_hash,
        policy_version="1.0",
        probe_version="1.0",
        probe_type=probe_type,
        tier=2,
        tables=tables,
        columns=columns,
        parameters={"limit": 10},
        expected_result_shape=EvidenceResultShape.ROWS,
        access_scope=EvidenceAccessScope(run_id="run-1"),
    )


def _policy(**updates) -> EvidencePolicy:
    return EvidencePolicy(
        enabled=True,
        max_requests_per_round=updates.pop("max_requests_per_round", 10),
        max_rows_returned=100,
        max_bytes_returned=100_000,
        max_cells_returned=1_000,
        max_rows_per_query=20,
        max_bytes_per_query=20_000,
        max_cells_per_query=200,
        **updates,
    )


def _hash(path: Path) -> str:
    return f"sha256:{hashlib.sha256(path.read_bytes()).hexdigest()}"


def test_timestamp_need_splits_columns_and_accounts_each_query(
    evidence_dataset, tmp_path
):
    manager, external, source = evidence_dataset
    with sqlite3.connect(source) as connection:
        connection.execute("ALTER TABLE customers ADD COLUMN created_at INTEGER")
        connection.execute("ALTER TABLE orders ADD COLUMN ended_at INTEGER")
        connection.execute("UPDATE customers SET created_at=1700000000000")
        connection.execute("UPDATE orders SET ended_at=1700000001000")
    need = EvidenceNeed(
        need_id="compare-clocks",
        stage=EvidenceStage.AGENT_3,
        requesting_component="events",
        question_type=EvidenceQuestionType.TIMESTAMP_PROFILE,
        question="Compare the source clocks",
        rationale="Units are unknown",
        decision_to_support="Choose supported contracts",
        tables=["orders", "customers"],
        columns={"orders": ["occurred_at", "ended_at"], "customers": ["created_at"]},
        expected_result_shape=EvidenceResultShape.DISTRIBUTION,
    )
    policy = _policy()
    plan = EvidenceProfiler().plan_tier2(
        need=need,
        run_id="run-1",
        dataset_id="forgeflow",
        dataset_hash=_hash(source),
        policy=policy,
    )
    assert len(plan.requests) == 3
    assert len({r.request_id for r in plan.requests}) == 3
    assert all(r.need_id == need.need_id for r in plan.requests)
    service = EvidenceProbeService(
        datasets=manager,
        sandbox=EvidenceSQLSandbox([external]),
        store=EvidenceStore(tmp_path / "cache"),
    )
    budget = EvidenceBudgetTracker(policy)
    schema = manager.inspect_schema_tier0("forgeflow")
    for request in plan.requests:
        outcome = service.execute(
            request,
            schema=schema,
            policy=policy,
            budget=budget,
            run_directory=tmp_path / "run",
        )
        assert outcome.summary.metrics
    assert budget.snapshot().consumed.queries == 3
