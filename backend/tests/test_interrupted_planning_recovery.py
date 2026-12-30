"""A server-observed orphan resumes a draft without approving unresolved work."""

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from test_agent3_evidence_loop import _initial_plan, _policy
from test_agent3_evidence_loop import agent3_evidence_fixture as agent3_evidence_fixture
from test_recovery_jobs import stopped_run

from app.evidence.agent1_loop import artifact_signature
from app.evidence.agent3_loop import _new_checkpoint
from app.evidence.models import (
    EvidenceInvocationRecord,
    EvidenceLoopCheckpoint,
    EvidenceRound,
)
from app.evidence.recovery import saved_blueprint_plan
from app.workflow.recovery import review_blueprint, validate_planning_recovery
from app.workflow.runner import WorkflowConfigurationError
from app.workflow.schemas import RecoveryRequest


def orphan(selection, *, status="running", stop_reason=None):
    checkpoint = _new_checkpoint(
        _policy(), _initial_plan(selection), run_id="parent", initial_budget_ledger=None
    )
    checkpoint.status = "running"
    checkpoint.stop_reason = stop_reason
    return SimpleNamespace(
        run_id="parent",
        status=status,
        process_selection=selection,
        extraction_blueprint=None,
        agent_3_evidence_checkpoint=checkpoint.model_dump(mode="json"),
    )


def provider_timeout(selection):
    state = orphan(selection, status="failed")
    state.current_step = "agent_3_evidence"
    state.failure_details = {
        "type": "workflow_execution_error",
        "stage": "agent_3_evidence",
    }
    checkpoint = EvidenceLoopCheckpoint.model_validate(
        state.agent_3_evidence_checkpoint
    )
    checkpoint.status = "interrupted"
    checkpoint.stop_reason = "TimeoutError"
    checkpoint.invocations = [
        EvidenceInvocationRecord(
            invocation_id="provider-last",
            kind="provider",
            signature="sha256:" + "a" * 64,
            status="failed",
            round_number=1,
            error_code="TimeoutError",
            completed_at=datetime.now(UTC),
        )
    ]
    checkpoint.rounds = [
        EvidenceRound(
            round_id="round-last",
            stage="agent_3",
            round_number=1,
            status="interrupted",
            stop_reason="TimeoutError",
            policy_snapshot=checkpoint.policy_snapshot,
            budget_ledger=checkpoint.budget_ledger,
        )
    ]
    state.agent_3_evidence_checkpoint = checkpoint.model_dump(mode="json")
    return state


def test_authentic_interruption_preserves_unresolved_envelope(agent3_evidence_fixture):
    selection = agent3_evidence_fixture[-1]
    state = orphan(selection)
    assert review_blueprint(state) is not None
    request = RecoveryRequest(acknowledge_new_attempt=True)
    validate_planning_recovery(state, request, interrupted=True)
    from app.evidence.models import EvidenceLoopCheckpoint

    checkpoint = EvidenceLoopCheckpoint.model_validate(
        state.agent_3_evidence_checkpoint
    )
    before = checkpoint.to_json()
    restored = saved_blueprint_plan(review_blueprint(state), selection, checkpoint)
    assert restored == checkpoint.blueprint_planning_envelope
    assert restored.unresolved_decisions
    assert restored.executable_blueprint is None
    assert checkpoint.to_json() == before


@pytest.mark.parametrize(
    "interrupted,status,stop_reason",
    [
        (False, "running", None),
        (True, "failed", None),
        (True, "waiting_for_review", None),
        (True, "running", "max_rounds_reached"),
    ],
)
def test_live_failed_review_and_budget_stops_keep_review_gate(
    agent3_evidence_fixture, interrupted, status, stop_reason
):
    state = orphan(agent3_evidence_fixture[-1], status=status, stop_reason=stop_reason)
    with pytest.raises(WorkflowConfigurationError, match="reviewed correction"):
        validate_planning_recovery(state, RecoveryRequest(), interrupted=interrupted)


def test_checkpoint_selection_binding_must_match(agent3_evidence_fixture):
    state = orphan(agent3_evidence_fixture[-1])
    state.agent_3_evidence_checkpoint["blueprint_planning_envelope"][
        "input_artifact_signature"
    ] = "sha256:" + "0" * 64
    with pytest.raises(WorkflowConfigurationError, match="reviewed correction"):
        validate_planning_recovery(state, RecoveryRequest(), interrupted=True)


@pytest.mark.parametrize("timeout", [False, True])
def test_router_and_native_recovery_both_use_server_interruption(
    tmp_path, monkeypatch, timeout
):
    import app.workflow.recovery as recovery
    from app.workflow import router
    from app.workflow.jobs import jobs

    runner, parent = stopped_run(tmp_path)
    stopped = (
        provider_timeout(parent.process_selection)
        if timeout
        else orphan(parent.process_selection)
    )
    parent.status = stopped.status
    parent.extraction_blueprint = None
    parent.agent_3_evidence_checkpoint = stopped.agent_3_evidence_checkpoint
    if timeout:
        parent.current_step = stopped.current_step
        parent.failure_details = stopped.failure_details
    parent.to_json_file(tmp_path / "runs/parent/workflow_state.json")
    original = (tmp_path / "runs/parent/workflow_state.json").read_bytes()
    observed = []
    original_validator = recovery.validate_planning_recovery

    def observe(state, request, *, interrupted=False, controller_interrupted=False):
        observed.append(interrupted)
        return original_validator(
            state,
            request,
            interrupted=interrupted,
            controller_interrupted=controller_interrupted,
        )

    monkeypatch.setattr(recovery, "validate_planning_recovery", observe)
    monkeypatch.setattr(jobs, "is_interrupted", lambda root, run_id: not timeout)
    monkeypatch.setattr(router, "runner", runner)
    submitted = []
    monkeypatch.setattr(
        jobs, "submit", lambda *args: submitted.append(args) or {"queued": True}
    )
    request = RecoveryRequest(acknowledge_new_attempt=True, run_id="child")
    assert router.recover_workflow_run("parent", request) == {"queued": True}
    captured = []
    monkeypatch.setattr(
        runner,
        "_continue_run_safely",
        lambda **kwargs: captured.append(kwargs) or kwargs["state"],
    )
    monkeypatch.setattr(
        runner.candidate_process_agent,
        "run",
        lambda *a, **kw: pytest.fail("A1 resampling forbidden"),
    )
    monkeypatch.setattr(
        runner.blueprint_agent,
        "plan_with_evidence",
        lambda *a, **kw: pytest.fail("Initial A3 planning forbidden"),
    )
    child = runner.recover_run("parent", request)
    assert observed == [not timeout, not timeout]
    assert child.process_selection == parent.process_selection
    assert child.agent_3_evidence_checkpoint == parent.agent_3_evidence_checkpoint
    assert child.enable_candidate_repair is False
    assert captured[0]["resume_blueprint"] is not None
    assert (tmp_path / "runs/parent/workflow_state.json").read_bytes() == original


def test_matching_provider_timeout_resumes_preserving_full_draft(
    agent3_evidence_fixture,
):
    state = provider_timeout(agent3_evidence_fixture[-1])
    validate_planning_recovery(state, RecoveryRequest())
    checkpoint = EvidenceLoopCheckpoint.model_validate(
        state.agent_3_evidence_checkpoint
    )
    restored = saved_blueprint_plan(
        review_blueprint(state), state.process_selection, checkpoint
    )
    assert restored == checkpoint.blueprint_planning_envelope
    assert restored.unresolved_decisions


@pytest.mark.parametrize(
    "mutation",
    [
        "db_timeout",
        "validation_error",
        "budget_stop",
        "stale_round",
        "semantic_blocker",
    ],
)
def test_provider_resume_requires_matching_transport_telemetry(
    agent3_evidence_fixture, mutation
):
    state = provider_timeout(agent3_evidence_fixture[-1])
    checkpoint = state.agent_3_evidence_checkpoint
    if mutation == "db_timeout":
        checkpoint["invocations"][-1]["kind"] = "probe"
    elif mutation == "validation_error":
        checkpoint["invocations"][-1]["error_code"] = "ValidationError"
    elif mutation == "budget_stop":
        checkpoint["stop_reason"] = "max_rounds_reached"
    elif mutation == "stale_round":
        checkpoint["invocations"][-1]["round_number"] = 2
    else:
        state.validation_report = SimpleNamespace(has_blocking_issues=True)
    with pytest.raises(WorkflowConfigurationError, match="reviewed correction"):
        validate_planning_recovery(state, RecoveryRequest())


def test_router_rejects_live_draft_even_when_client_claims_interruption(
    tmp_path, monkeypatch
):
    from fastapi import HTTPException

    from app.workflow import router
    from app.workflow.jobs import jobs

    runner, parent = stopped_run(tmp_path)
    parent.status = "running"
    parent.extraction_blueprint = None
    parent.agent_3_evidence_checkpoint = orphan(
        parent.process_selection
    ).agent_3_evidence_checkpoint
    monkeypatch.setattr(router.runner, "get_run", lambda _: parent)
    monkeypatch.setattr(jobs, "is_interrupted", lambda *a: False)
    monkeypatch.setattr(jobs, "submit", lambda *a: pytest.fail("No live recovery job"))
    request = RecoveryRequest.model_validate(
        {"acknowledge_new_attempt": True, "interrupted": True}
    )
    with pytest.raises(HTTPException, match="409"):
        router.recover_workflow_run("parent", request)


def test_native_interrupted_draft_uses_checkpoint_without_initial_planning(
    tmp_path, monkeypatch
):
    from app.workflow.jobs import jobs
    from app.workflow.runner import WorkflowRunner
    from app.workflow.schemas import WorkflowRunRequest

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
    expected = parent.extraction_blueprint
    parent.status = "running"
    parent.extraction_blueprint = None
    parent.agent_3_evidence_checkpoint["status"] = "running"
    parent.agent_3_evidence_checkpoint["stop_reason"] = None
    from app.evidence.models import EvidenceLoopCheckpoint

    envelope = EvidenceLoopCheckpoint.model_validate(
        parent.agent_3_evidence_checkpoint
    ).blueprint_planning_envelope
    parent.agent_3_evidence_checkpoint["artifact_signatures"][-1] = artifact_signature(
        envelope
    )
    parent.to_json_file(tmp_path / "runs/parent/workflow_state.json")
    original = (tmp_path / "runs/parent/workflow_state.json").read_bytes()
    monkeypatch.setattr(jobs, "is_interrupted", lambda *a: True)
    monkeypatch.setattr(
        "app.agents.CandidateProcessAgent.run",
        lambda *a, **kw: pytest.fail("A1 resampling forbidden"),
    )
    monkeypatch.setattr(
        "app.agents.BlueprintAgent.plan_with_evidence",
        lambda *a, **kw: pytest.fail("Initial A3 planning forbidden"),
    )
    child = runner.recover_run("parent", RecoveryRequest(acknowledge_new_attempt=True))
    assert child.status == "completed", child.failure_reason
    assert child.extraction_blueprint == expected
    assert (
        child.agent_3_evidence_checkpoint["budget_ledger"]["consumed"]
        == parent.agent_3_evidence_checkpoint["budget_ledger"]["consumed"]
    )
    assert (tmp_path / "runs/parent/workflow_state.json").read_bytes() == original
