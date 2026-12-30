"""Post-SQL rollback must keep artifacts and executions on the same accepted step."""

from types import SimpleNamespace

from test_post_sql_repair import _order_to_cash

from app.domain.models import (
    RepairPlan,
    SQLExecutionResult,
    SQLGenerationResult,
    TerminationReason,
    ValidationIssue,
    ValidationReport,
)
from app.llm.providers import MockProvider
from app.validation.fact_preservation import compare_repair_facts
from app.workflow.runner import WorkflowRunner


def _issue(name, code):
    return ValidationIssue(
        issue_id=name,
        code=code,
        category="ocel_structural_validation",
        severity="error",
        blocking=True,
        stage="intermediate_tables",
        message=name,
        likely_root_cause="agent3_mapping",
        suggested_repair_target="agent3_blueprint",
        supported_repair_strategies=["deterministic_patch"],
    )


def _step(blueprint):
    return sum(value.startswith("snapshot step ") for value in blueprint.assumptions)


def _sql(step):
    return SQLGenerationResult(
        mode="deterministic", generated_sql_statements=[f"-- snapshot step {step}"]
    )


def _rows(step, *, drop_initial=False):
    rows = [
        {
            "object_id": f"snapshot-{index}",
            "object_type": "FixtureUnit",
            "source_table": "fixture",
            "source_pk": str(index),
        }
        for index in range(step + 1)
        if not (drop_initial and index == 0)
    ]
    return [
        SQLExecutionResult(
            statement_index=0,
            sql=f"-- snapshot step {step}",
            intermediate_table_name="objects",
            success=True,
            columns=list(rows[0]),
            row_count=len(rows),
            materialized_rows=rows,
            preview_rows=rows,
            diagnostics={"snapshot_step": step},
            execution_time_ms=0,
        )
    ]


def _exercise(tmp_path, monkeypatch, *, reject_second):
    schema, selection, blueprint = _order_to_cash()
    provider = MockProvider(response="No provider call is allowed")
    runner = WorkflowRunner(output_root=tmp_path / "runs", llm_provider=provider)
    first = _issue("first", "dangling_materialized_e2o_object")
    second = _issue("second", "dangling_materialized_o2o_target")
    initial_report = ValidationReport(ocel_structural_validation=[first, second])
    produced_baselines, preserved_pairs = [], []

    def propose(**kwargs):
        old = kwargs["blueprint"]
        baseline_step = kwargs["execution_results"][0].diagnostics["snapshot_step"]
        produced_baselines.append((_step(old), baseline_step))
        next_step = _step(old) + 1
        trigger = first if next_step == 1 else second
        operations = [
            {
                "operation": "add_assumption",
                "assumption": f"snapshot step {next_step}",
                "reason": "Distinguish accepted and rejected execution snapshots",
            }
        ]
        return RepairPlan(
            target_artifact="extraction_blueprint",
            reason="A controlled provider-free repair proposal",
            triggering_issue_ids=[trigger.issue_id],
            operations=operations,
        ), None

    def preservation(before_rows, after_rows, before, after, **kwargs):
        before_step = before_rows[0].diagnostics["snapshot_step"]
        after_step = after_rows[0].diagnostics["snapshot_step"]
        preserved_pairs.append((_step(before), before_step, _step(after), after_step))
        return compare_repair_facts(before_rows, after_rows, before, after, **kwargs)

    def report(_schema, _blueprint, sql, _rows, **_kwargs):
        step = int(sql.generated_sql_statements[0].rsplit(" ", 1)[1])
        return ValidationReport(
            ocel_structural_validation=[second] if step == 1 else []
        )

    monkeypatch.setattr(
        "app.validation.object_domain_repair.object_domain_repair_plan", propose
    )
    monkeypatch.setattr(
        "app.validation.fact_preservation.compare_repair_facts", preservation
    )
    monkeypatch.setattr(
        "app.workflow.runner.MaterializedDataValidator",
        lambda *_args, **_kwargs: SimpleNamespace(
            validate=lambda *_a, **_kw: [], source_proof_audit={}
        ),
    )
    runner.sql_generation_agent = SimpleNamespace(
        run=lambda _schema, value: _sql(_step(value))
    )
    runner.sql_execution_tool = SimpleNamespace(
        execute_generated_sql=lambda _dataset, sql, **_kwargs: _rows(
            int(sql.generated_sql_statements[0].rsplit(" ", 1)[1]),
            drop_initial=reject_second
            and sql.generated_sql_statements == ["-- snapshot step 2"],
        )
    )
    runner.validation_pipeline = SimpleNamespace(validate=report)
    runner.blueprint_lifecycle_coverage_validator = SimpleNamespace(
        validate=lambda *_args: SimpleNamespace(issues=[])
    )
    result = runner._run_post_sql_repair_loop(
        schema_context=schema,
        process_selection=selection,
        extraction_blueprint=blueprint,
        validation_report=initial_report,
        dataset_id="mock_order_to_cash",
        initial_sql_generation_result=_sql(0),
        initial_sql_execution_results=_rows(0),
        max_attempts=2,
        fanout_ratio_threshold=10,
        agent_traces=[],
        run_dir=tmp_path / "saved_run",
    )
    assert provider.requests == []
    return result, produced_baselines, preserved_pairs


def test_chained_repairs_compare_against_each_accepted_prior_execution(
    tmp_path, monkeypatch
):
    result, baselines, comparisons = _exercise(
        tmp_path, monkeypatch, reject_second=False
    )
    blueprint, sql, execution, report, history, termination, error = result
    assert baselines == [(0, 0), (1, 1)]
    assert comparisons == [(0, 0, 1, 1), (1, 1, 2, 2)]
    assert [attempt.patch_applied for attempt in history.attempts] == [True, True]
    assert _step(blueprint) == 2
    assert sql.generated_sql_statements == ["-- snapshot step 2"]
    assert execution[0].materialized_rows == _rows(2)[0].materialized_rows
    assert not report.has_blocking_issues
    assert termination == TerminationReason.VALIDATION_PASSED
    assert error is None


def test_rejected_candidate_cannot_leak_sql_results_or_report(tmp_path, monkeypatch):
    result, baselines, comparisons = _exercise(
        tmp_path, monkeypatch, reject_second=True
    )
    blueprint, sql, execution, report, history, termination, _error = result
    assert baselines == [(0, 0), (1, 1)]
    assert comparisons == [(0, 0, 1, 1), (1, 1, 2, 2)]
    assert [attempt.patch_applied for attempt in history.attempts] == [True, False]
    assert _step(blueprint) == 1
    assert sql.generated_sql_statements == ["-- snapshot step 1"]
    assert execution[0].materialized_rows == _rows(1)[0].materialized_rows
    assert {issue.issue_id for issue in report.all_issues} == {"second"}
    assert termination == TerminationReason.QUALITY_GATE_REJECTED
    rejected = history.attempts[1]
    assert rejected.quality_gate_passed is False
    assert any(
        "repair-fact-regression" in value for value in rejected.quality_gate_failures
    )
