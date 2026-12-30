"""An unrelated old gate cannot undo a resolved namespace repair."""

import pytest
from test_context_contracts import inputs

from app.domain.models import RepairHistory, SQLGenerationResult
from app.evidence.models import EvidencePolicy
from app.llm.providers import MockProvider
from app.validation.sql_preview import SQLPreviewExecutor, SQLQueryGate, _gate_issue
from app.workflow.runner import WorkflowRunner, _preview_blocker_signature


def _gate(index, location, reason):
    return _gate_issue(
        index,
        location,
        SQLQueryGate(
            allowed=False,
            reason=reason,
            ast_node_count=2198,
            join_count=0,
            cte_count=0,
            subquery_depth=1,
            estimated_source_rows=10,
            query_plan_step_count=0,
        ),
    )


def test_preview_blocker_signature_ignores_counts_but_not_reason_or_scope():
    issue = _gate(4, "event_attributes", "preview_ast_node_budget_exceeded")
    observed = dict(issue.observed)
    observed["ast_node_count"] = 2300
    assert _preview_blocker_signature(issue) == _preview_blocker_signature(
        issue.model_copy(update={"observed": observed})
    )
    assert _preview_blocker_signature(issue) != _preview_blocker_signature(
        issue.model_copy(update={"location": "object_attributes"})
    )
    observed["reason"] = "preview_cte_budget_exceeded"
    assert _preview_blocker_signature(issue) != _preview_blocker_signature(
        issue.model_copy(update={"observed": observed})
    )
    assert _preview_blocker_signature(issue.model_copy(update={"observed": None}))


@pytest.mark.parametrize("new_blocker", [False, True])
def test_namespace_patch_is_retained_with_old_gate_but_rejected_for_new_gate(
    monkeypatch, new_blocker
):
    schema, selection, blueprint = inputs()
    provider = MockProvider()
    runner = WorkflowRunner(llm_provider=provider)
    object_types = [mapping.object_type for mapping in blueprint.object_mappings[:2]]
    assert len(object_types) == 2
    bad_sql = SQLGenerationResult(
        mode="deterministic",
        generated_sql_statements=[
            "-- intermediate_table: objects\n"
            f"SELECT 'collision' AS object_id, '{object_types[0]}' AS object_type "
            "UNION ALL "
            f"SELECT 'collision' AS object_id, '{object_types[1]}' AS object_type"
        ],
    )
    original_run = SQLPreviewExecutor.run

    def preview_with_independent_gates(self, *args, **kwargs):
        report = original_run(self, *args, **kwargs)
        report.issues.append(
            _gate(4, "event_attributes", "preview_ast_node_budget_exceeded")
        )
        if new_blocker and kwargs["round_number"] == 2:
            report.issues.append(
                _gate(5, "object_attributes", "preview_cte_budget_exceeded")
            )
        return report

    monkeypatch.setattr(SQLPreviewExecutor, "run", preview_with_independent_gates)
    history = RepairHistory()
    repaired, returned_sql, report, _ = runner._run_sql_preview_stage(
        schema_context=schema,
        process_selection=selection,
        extraction_blueprint=blueprint,
        sql_generation_result=bad_sql,
        dataset_id="mock_order_to_cash",
        policy=EvidencePolicy(enabled=True, sql_preview_enabled=True),
        fanout_ratio_threshold=10,
        blueprint_repair_history=history,
        agent_traces=[],
    )
    attempt = history.attempts[-1]
    assert attempt.trigger_issue_resolved is True
    assert attempt.stage_completed is False
    assert attempt.success is False  # Partial repair is not completed validation.
    assert any(issue.blocking for issue in report.latest_issues)
    assert provider.requests == []
    if new_blocker:
        assert repaired is blueprint
        assert returned_sql is bad_sql
        assert attempt.patch_applied is False
        assert attempt.quality_gate_passed is False
        assert report.stop_reason == "preview_recompile_rejected"
    else:
        assert all(mapping.namespace_id for mapping in repaired.object_mappings)
        assert all(not mapping.namespace_id for mapping in blueprint.object_mappings)
        assert attempt.patch_applied is True
        assert attempt.quality_gate_passed is True
        assert attempt.validation_passed_after_repair is False
        assert report.stop_reason == "preview_recompile_accepted_remaining_blockers"
        # No mapping/reference is lost when global IDs gain a typed namespace.
        before = blueprint.model_dump(mode="json")
        after = repaired.model_dump(mode="json")
        for mapping in after["object_mappings"]:
            mapping.pop("namespace_id", None)
        assert after == before
