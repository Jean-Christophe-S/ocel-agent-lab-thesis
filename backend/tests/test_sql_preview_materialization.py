import json
from pathlib import Path

from app.domain.models import RepairHistory, SQLGenerationResult
from app.evidence.models import EvidencePolicy
from app.llm.providers import MockProvider
from app.validation import SQLPreviewExecutor
from app.workflow.runner import WorkflowRunner
from app.workflow.schemas import WorkflowRunRequest


def test_preview_enabled_run_persists_separate_bounded_report(
    tmp_path: Path,
) -> None:
    provider = MockProvider()
    runner = WorkflowRunner(output_root=tmp_path / "runs", llm_provider=provider)

    state = runner.create_run(
        WorkflowRunRequest(
            run_id="preview-enabled",
            manual_process_selection=False,
            enable_sql_preview=True,
        )
    )

    assert state.status == "completed"
    assert state.sql_preview_report is not None
    assert state.sql_preview_report["full_materialization_required"] is True
    assert state.sql_preview_report["full_validation_required"] is True
    assert state.sql_preview_report["recompile_count"] <= 1
    report_path = tmp_path / "runs" / state.run_id / "sql_preview_report.json"
    assert report_path.is_file()
    persisted = json.loads(report_path.read_text(encoding="utf-8"))
    assert persisted["rounds"]
    for statement in persisted["rounds"][-1]["statements"]:
        if statement["row_preview"] is not None:
            assert statement["row_preview"]["proves_complete_validity"] is False
        if statement["aggregate_diagnostics"] is not None:
            assert (
                statement["aggregate_diagnostics"]["proves_complete_validity"]
                is False
            )
    assert len(provider.requests) == 0


def test_preview_feature_off_preserves_legacy_artifact_surface(
    tmp_path: Path,
) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")

    state = runner.create_run(
        WorkflowRunRequest(
            run_id="preview-disabled",
            manual_process_selection=False,
            enable_sql_preview=False,
        )
    )

    assert state.status == "completed"
    assert state.sql_preview_report is None
    assert not (
        tmp_path / "runs" / state.run_id / "sql_preview_report.json"
    ).exists()


def test_limit_does_not_discount_preview_scan_gate() -> None:
    runner = WorkflowRunner()
    schema = runner.dataset_manager.inspect_schema("mock_order_to_cash")
    sql = SQLGenerationResult(
        mode="deterministic",
        generated_sql_statements=[
            "-- intermediate_table: events\n"
            "SELECT order_id AS event_id, 'Order' AS event_type "
            "FROM orders LIMIT 1"
        ],
    )
    policy = EvidencePolicy(
        enabled=True,
        sql_preview_enabled=True,
        max_sql_preview_estimated_source_rows=1,
    )

    preview = SQLPreviewExecutor(runner.dataset_manager).run(
        "mock_order_to_cash",
        schema,
        sql,
        policy,
    )

    gate = preview.statements[0].gate
    assert gate.allowed is False
    assert gate.reason == "preview_estimated_scan_budget_exceeded"
    assert gate.limit_discounts_scan_cost is False
    assert preview.statements[0].row_preview is None
    assert preview.issues[0].blocking is True


def test_blocking_preview_gate_stops_before_full_materialization(
    tmp_path: Path,
) -> None:
    default_config = (
        Path(__file__).resolve().parents[2] / "configs" / "default.yaml"
    ).read_text(encoding="utf-8")
    config_path = tmp_path / "preview-gate.yaml"
    config_path.write_text(
        default_config.replace(
            "max_sql_preview_estimated_source_rows: 5000000",
            "max_sql_preview_estimated_source_rows: 1",
        ),
        encoding="utf-8",
    )
    runner = WorkflowRunner(
        output_root=tmp_path / "runs",
        config_path=config_path,
    )

    state = runner.create_run(
        WorkflowRunRequest(
            run_id="preview-gated",
            manual_process_selection=False,
            enable_evidence=True,
            enable_sql_preview=True,
        )
    )

    assert state.status == "failed"
    assert "SQL preview stopped before full materialization" in (
        state.failure_reason or ""
    )
    assert state.sql_execution_results == []
    assert not (tmp_path / "runs" / state.run_id / "materialized_rows.sqlite").exists()


def test_preview_detects_duplicate_identifiers_from_complete_aggregate() -> None:
    runner = WorkflowRunner()
    schema = runner.dataset_manager.inspect_schema("mock_order_to_cash")
    sql = SQLGenerationResult(
        mode="deterministic",
        generated_sql_statements=[
            "-- intermediate_table: events\n"
            "SELECT 'same' AS event_id, 'A' AS event_type "
            "UNION ALL SELECT 'same' AS event_id, 'B' AS event_type"
        ],
    )

    preview = SQLPreviewExecutor(runner.dataset_manager).run(
        "mock_order_to_cash",
        schema,
        sql,
        EvidencePolicy(enabled=True, sql_preview_enabled=True),
    )

    assert "duplicate_materialized_event_id" in {
        issue.code for issue in preview.issues
    }
    diagnostics = preview.statements[0].aggregate_diagnostics
    assert diagnostics is not None
    assert diagnostics.complete_for_reported_aggregates is True
    assert diagnostics.duplicate_identifier_samples[0]["duplicate_count"] == 2


def test_preview_recompile_is_bounded_and_provider_free(tmp_path: Path) -> None:
    provider = MockProvider()
    runner = WorkflowRunner(output_root=tmp_path / "runs", llm_provider=provider)
    baseline = runner.create_run(
        WorkflowRunRequest(
            run_id="preview-recompile-fixture",
            manual_process_selection=False,
            enable_repair=False,
        )
    )
    assert baseline.schema_context is not None
    assert baseline.process_selection is not None
    assert baseline.extraction_blueprint is not None
    event_types = [
        mapping.event_type
        for mapping in baseline.extraction_blueprint.event_mappings[:2]
    ]
    bad_sql = SQLGenerationResult(
        mode="deterministic",
        generated_sql_statements=[
            "-- intermediate_table: events\n"
            f"SELECT 'collision' AS event_id, '{event_types[0]}' AS event_type "
            "UNION ALL "
            f"SELECT 'collision' AS event_id, '{event_types[1]}' AS event_type"
        ],
    )
    history = RepairHistory()

    repaired, _sql, report, _routes = runner._run_sql_preview_stage(
        schema_context=baseline.schema_context,
        process_selection=baseline.process_selection,
        extraction_blueprint=baseline.extraction_blueprint,
        sql_generation_result=bad_sql,
        dataset_id=baseline.dataset_id,
        policy=EvidencePolicy(
            enabled=True,
            sql_preview_enabled=True,
            max_sql_preview_recompiles=1,
        ),
        fanout_ratio_threshold=10.0,
        blueprint_repair_history=history,
        agent_traces=baseline.agent_traces,
    )

    assert repaired != baseline.extraction_blueprint
    assert report.recompile_count == 1
    assert len(report.rounds) == 2
    assert report.stop_reason == (
        "preview_recompile_accepted_full_materialization_required"
    )
    assert len(history.attempts) == 1
    assert history.attempts[0].success is True
    assert len(provider.requests) == 0


def test_preview_no_op_plan_stops_without_recompile(
    tmp_path: Path,
    monkeypatch,
) -> None:
    provider = MockProvider()
    runner = WorkflowRunner(output_root=tmp_path / "runs", llm_provider=provider)
    baseline = runner.create_run(
        WorkflowRunRequest(
            run_id="preview-no-op-fixture",
            manual_process_selection=False,
            enable_repair=False,
        )
    )
    assert baseline.schema_context is not None
    assert baseline.process_selection is not None
    assert baseline.extraction_blueprint is not None
    event_types = [
        mapping.event_type
        for mapping in baseline.extraction_blueprint.event_mappings[:2]
    ]
    bad_sql = SQLGenerationResult(
        mode="deterministic",
        generated_sql_statements=[
            "-- intermediate_table: events\n"
            f"SELECT 'same' AS event_id, '{event_types[0]}' AS event_type "
            "UNION ALL "
            f"SELECT 'same' AS event_id, '{event_types[1]}' AS event_type"
        ],
    )
    monkeypatch.setattr(
        "app.workflow.runner.apply_blueprint_repair_plan",
        lambda blueprint, _plan: (blueprint, []),
    )
    history = RepairHistory()

    repaired, _sql, report, _routes = runner._run_sql_preview_stage(
        schema_context=baseline.schema_context,
        process_selection=baseline.process_selection,
        extraction_blueprint=baseline.extraction_blueprint,
        sql_generation_result=bad_sql,
        dataset_id=baseline.dataset_id,
        policy=EvidencePolicy(
            enabled=True,
            sql_preview_enabled=True,
            max_sql_preview_recompiles=1,
        ),
        fanout_ratio_threshold=10.0,
        blueprint_repair_history=history,
        agent_traces=baseline.agent_traces,
    )

    assert repaired == baseline.extraction_blueprint
    assert report.recompile_count == 0
    assert report.stop_reason == "preview_recompile_no_change"
    assert len(history.attempts) == 1
    assert history.attempts[0].no_op is True
    assert history.attempts[0].termination_reason == "no_change"
    assert len(provider.requests) == 0


def test_streamed_materialization_is_complete_without_inline_source_rows(
    tmp_path: Path,
    monkeypatch,
) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")

    def forbid_full_python_materialization(*_args, **_kwargs):
        raise AssertionError("final execution must use the streaming cursor path")

    monkeypatch.setattr(
        runner.dataset_manager,
        "execute_readonly_query_all",
        forbid_full_python_materialization,
    )
    state = runner.create_run(
        WorkflowRunRequest(
            run_id="streamed-materialization",
            manual_process_selection=False,
        )
    )
    descriptor_path = (
        tmp_path / "runs" / state.run_id / "sql_execution_results.json"
    )
    descriptors = json.loads(descriptor_path.read_text(encoding="utf-8"))

    assert all(not result["materialized_rows"] for result in descriptors)
    assert all(
        result["diagnostics"].get("materialization_mode") == "streamed_sqlite"
        for result in descriptors
        if result["success"]
    )
    hydrated = runner.get_run(state.run_id, hydrate_materialized_rows=True)
    assert all(
        len(result.materialized_rows) == result.row_count
        for result in hydrated.sql_execution_results
        if result.success
    )


def test_preview_sql_text_budget_is_separate_from_returned_data_budget():
    runner = WorkflowRunner()
    executor = SQLPreviewExecutor(runner.dataset_manager)
    schema = runner.dataset_manager.inspect_schema("mock_order_to_cash")
    # Many independent, simple compiler arms: modest AST per arm, >256 KiB SQL.
    query = " UNION ALL ".join(
        f"SELECT '{i}:" + "x" * 1800 + "' AS event_id, 'Observed' AS event_type"
        for i in range(160)
    )
    policy = EvidencePolicy(max_bytes_per_query=256 * 1024)
    assert len(query.encode()) > policy.max_bytes_per_query
    gate = executor._gate("mock_order_to_cash", schema, query, policy)
    assert gate.allowed, gate.reason
    assert gate.resource_limits["returned_bytes_per_query"] == 256 * 1024
    assert gate.resource_limits["query_bytes"] == 2 * 1024 * 1024

    import pytest

    with pytest.raises(ValueError, match="preview_query_byte_budget_exceeded"):
        executor._gate("mock_order_to_cash", schema, query,
                       policy.model_copy(update={"max_sql_preview_query_bytes": 1000}))


def test_large_complete_plan_does_not_spend_source_data_cell_budget():
    runner = WorkflowRunner()
    query = " UNION ALL ".join(
        "SELECT a.order_id FROM orders a JOIN orders b ON a.order_id=b.order_id"
        for _ in range(400)
    )
    policy = EvidencePolicy()
    gate = SQLPreviewExecutor(runner.dataset_manager)._gate(
        "mock_order_to_cash",
        runner.dataset_manager.inspect_schema("mock_order_to_cash"), query, policy,
    )
    assert gate.allowed, gate.reason
    assert gate.query_plan_complete
    assert len(gate.query_plan) * 4 > policy.max_cells_per_query
    assert gate.resource_limits["returned_cells_per_query"] == 4000
    assert gate.resource_limits["plan_cells"] == 8000


def test_complete_uniqueness_proof_avoids_repeating_full_source_scan(monkeypatch):
    runner = WorkflowRunner()
    manager = runner.dataset_manager
    original = manager.execute_readonly_query
    queries = []

    def record(dataset_id, query, **kwargs):
        queries.append(query)
        return original(dataset_id, query, **kwargs)

    monkeypatch.setattr(manager, "execute_readonly_query", record)
    sql = SQLGenerationResult(mode="deterministic", generated_sql_statements=[
        "-- intermediate_table: events\n"
        "SELECT 'one' AS event_id, 'A' AS event_type "
        "UNION ALL SELECT 'two' AS event_id, 'B' AS event_type",
    ])
    result = SQLPreviewExecutor(manager).run(
        "mock_order_to_cash", manager.inspect_schema("mock_order_to_cash"),
        sql, EvidencePolicy(),
    )
    diagnostic = result.statements[0].aggregate_diagnostics
    assert diagnostic.complete_for_reported_aggregates
    assert diagnostic.metrics["distinct_identifier_count"] == 2
    assert not diagnostic.duplicate_identifier_samples
    assert len(queries) == 2  # bounded rows + one complete aggregate, no third scan
