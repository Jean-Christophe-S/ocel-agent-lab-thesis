from pathlib import Path

import pytest
from test_agent3_evidence_loop import (
    _coordinator,
    _executable,
    _final_revision,
    _initial_plan,
    _partial,
    _policy,
    _ScriptedBlueprintAgent,
)
from test_agent3_evidence_loop import agent3_evidence_fixture as agent3_evidence_fixture

from app.evidence.agent3_loop import _new_checkpoint
from app.evidence.budget import EvidenceBudgetTracker
from app.evidence.models import EvidenceBudgetRequest
from app.evidence.recovery import rebase_evidence_checkpoint, saved_blueprint_plan
from app.workflow.runner import WorkflowRunner
from app.workflow.schemas import RecoveryRequest, WorkflowRunRequest


def test_saved_blueprint_continues_pending_evidence_without_resetting_costs(
    agent3_evidence_fixture, tmp_path
):
    manager, source, schema, catalog, selection = agent3_evidence_fixture
    policy = _policy(max_rounds_per_stage=5, max_rounds_per_run=6)
    original = _initial_plan(selection)
    parent = _new_checkpoint(
        policy, original, run_id="parent", initial_budget_ledger=None
    )
    tracker = EvidenceBudgetTracker(policy, parent.budget_ledger)
    tracker.reserve("old", "sha256:" + "a" * 64, EvidenceBudgetRequest(queries=2))
    tracker.consume("old", EvidenceBudgetRequest(queries=2))
    parent.budget_ledger = tracker.snapshot()
    parent.seen_request_signatures = ["parent-probe"]
    before = parent.to_json()
    plan = saved_blueprint_plan(_executable(_partial()), selection, parent)
    child = rebase_evidence_checkpoint(parent, plan, policy, run_id="child")
    assert child.budget_ledger.consumed.queries == 2
    assert child.seen_request_signatures == ["parent-probe"]
    result = _coordinator(manager, source, tmp_path).run(
        schema=schema,
        catalog=catalog,
        process_selection=selection,
        initial_plan=plan,
        checkpoint=child,
        policy=policy,
        agent=_ScriptedBlueprintAgent(_final_revision),
        run_id="child",
        dataset_id="blueprint_fixture",
        dataset_hash=manager.source_provenance("blueprint_fixture").sha256,
        run_directory=tmp_path / "child",
    )
    assert result.executable_blueprint is not None
    assert result.checkpoint.budget_ledger.consumed.queries > 2
    assert parent.to_json() == before
    with pytest.raises(ValueError, match="saved evidence policy"):
        rebase_evidence_checkpoint(parent, plan, _policy(), run_id="other")


def test_adaptive_recovery_reuses_plan_and_preserves_checkpoint(
    tmp_path: Path, monkeypatch
):
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    parent = runner.create_run(
        WorkflowRunRequest(
            run_id="parent",
            manual_process_selection=False,
            enable_evidence=True,
            enable_enhanced_profiling=True,
            enable_adaptive_evidence=True,
        )
    )
    assert parent.status == "completed", parent.failure_reason
    parent.status = "failed"
    parent.to_json_file(tmp_path / "runs/parent/workflow_state.json")
    original = (tmp_path / "runs/parent/workflow_state.json").read_bytes()
    from app.evidence.agent3_loop import Agent3EvidenceCoordinator

    run = Agent3EvidenceCoordinator.run
    calls = []

    def continuing(self, **kwargs):
        calls.append(kwargs)
        assert kwargs["checkpoint"] is not None
        return run(self, **kwargs)

    monkeypatch.setattr(Agent3EvidenceCoordinator, "run", continuing)
    monkeypatch.setattr(
        "app.agents.BlueprintAgent.plan_with_evidence",
        lambda *a, **k: pytest.fail("Do not restart saved planning"),
    )
    child = runner.recover_run("parent", RecoveryRequest(acknowledge_new_attempt=True))
    assert child.status == "completed", child.failure_reason
    assert len(calls) == 1
    assert child.extraction_blueprint == parent.extraction_blueprint
    assert child.agent_3_evidence_checkpoint is not None
    assert "a3_investigation" in child.ocel_quality_report.semantic_coverage
    assert (tmp_path / "runs/parent/workflow_state.json").read_bytes() == original


def test_recovery_does_not_reset_spent_rounds(agent3_evidence_fixture, tmp_path):
    from test_agent3_evidence_loop import _component_payloads, _need, _run

    from app.evidence.models import EvidenceQuestionType

    policy = _policy(max_rounds_per_stage=1)

    def request_next(current, bundle, signature, round_number):
        return current.model_copy(
            update={
                "input_artifact_signature": signature,
                "evidence_needs": [_need(EvidenceQuestionType.TOP_VALUES)],
                "preserved_component_keys": list(
                    _component_payloads(current.partial_blueprint_proposal)
                ),
            }
        )

    parent = _run(
        agent3_evidence_fixture,
        tmp_path / "parent",
        _ScriptedBlueprintAgent(request_next),
        policy=policy,
    ).checkpoint
    plan = saved_blueprint_plan(
        _executable(_partial()), agent3_evidence_fixture[-1], parent
    )
    child = rebase_evidence_checkpoint(parent, plan, policy, run_id="child")
    agent = _ScriptedBlueprintAgent(_final_revision)
    result = _run(
        agent3_evidence_fixture,
        tmp_path / "child",
        agent,
        plan=plan,
        policy=policy,
        checkpoint=child,
    )
    assert agent.calls == 0
    assert len(result.checkpoint.rounds) == 1
    assert result.checkpoint.budget_ledger.consumed == parent.budget_ledger.consumed
    assert result.checkpoint.stop_reason == "max_rounds_reached"
    assert result.checkpoint.pending_evidence_needs
