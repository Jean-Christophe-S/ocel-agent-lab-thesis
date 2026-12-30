import pytest
from test_agent3_evidence_loop import agent3_evidence_fixture as agent3_evidence_fixture
from test_interrupted_planning_recovery import provider_timeout

from app.evidence.agent1_loop import _prepare_deterministic_probe_resume
from app.evidence.models import EvidenceLoopCheckpoint
from app.evidence.recovery import (
    authenticated_fresh_child,
    rebase_evidence_checkpoint,
    saved_blueprint_plan,
)
from app.workflow.recovery import review_blueprint


def checkpoint(selection):
    return EvidenceLoopCheckpoint.model_validate(
        provider_timeout(selection).agent_3_evidence_checkpoint
    )


@pytest.mark.parametrize(
    "fresh,status,code,complete,expected",
    [
        (True, "failed", "TimeoutError", True, None),
        (False, "failed", "TimeoutError", True, "provider_retry_requires_new_run"),
        (True, "completed", "TimeoutError", True, "provider_retry_requires_new_run"),
        (True, "in_flight", "TimeoutError", False, "provider_retry_requires_new_run"),
        (True, "failed", "ValidationError", True, "provider_retry_requires_new_run"),
        (True, "failed", "TimeoutError", False, "provider_retry_requires_new_run"),
    ],
)
def test_only_acknowledged_child_known_failed_transport_retry(
    agent3_evidence_fixture, fresh, status, code, complete, expected
):
    cp = checkpoint(agent3_evidence_fixture[-1])
    cp.invocations[-1].status = status
    cp.invocations[-1].error_code = code
    if not complete:
        cp.invocations[-1].completed_at = None
    before = cp.model_dump(mode="json")
    assert (
        _prepare_deterministic_probe_resume(cp, fresh_child_provider_retry=fresh)
        == expected
    )
    assert cp.model_dump(mode="json") == before


@pytest.mark.parametrize(
    "parent_id,run_id,expected",
    [
        ("parent", "child", True),
        ("parent", "parent", False),
        ("wrong", "child", False),
        (None, "child", False),
    ],
)
def test_parent_binding(agent3_evidence_fixture, parent_id, run_id, expected):
    cp = checkpoint(agent3_evidence_fixture[-1])
    assert (
        authenticated_fresh_child(cp, parent_run_id=parent_id, run_id=run_id)
        == expected
    )


def test_changed_approved_blueprint_wins(agent3_evidence_fixture):
    selection = agent3_evidence_fixture[-1]
    state = provider_timeout(selection)
    cp = EvidenceLoopCheckpoint.model_validate(state.agent_3_evidence_checkpoint)
    saved = review_blueprint(state)
    assert saved_blueprint_plan(saved, selection, cp).unresolved_decisions
    changed = saved.model_copy(
        deep=True, update={"extraction_scope": "Approved corrected scope"}
    )
    plan = saved_blueprint_plan(changed, selection, cp)
    assert (
        plan.partial_blueprint_proposal.extraction_scope == "Approved corrected scope"
    )


def test_history_and_budget_deep_copy(agent3_evidence_fixture):
    selection = agent3_evidence_fixture[-1]
    state = provider_timeout(selection)
    cp = EvidenceLoopCheckpoint.model_validate(state.agent_3_evidence_checkpoint)
    cp.seen_decision_signatures = ["decision"]
    cp.seen_triples = ["triple"]
    cp.investigation_summary = {"o2o_review_attempts": 7}
    before = cp.model_dump(mode="json")
    plan = saved_blueprint_plan(review_blueprint(state), selection, cp)
    child = rebase_evidence_checkpoint(cp, plan, cp.policy_snapshot, run_id="child")
    for field in [
        "budget_ledger",
        "rounds",
        "invocations",
        "decisions",
        "interpretations",
        "seen_decision_signatures",
        "seen_triples",
        "investigation_summary",
    ]:
        assert getattr(child, field) == getattr(cp, field)
    child.investigation_summary["o2o_review_attempts"] = 8
    assert cp.model_dump(mode="json") == before


def test_rebased_child_reaches_new_dispatch_preserving_charge(
    agent3_evidence_fixture, tmp_path
):
    from test_agent3_evidence_loop import (
        _coordinator,
        _final_revision,
        _ScriptedBlueprintAgent,
    )

    manager, source, schema, catalog, selection = agent3_evidence_fixture
    state = provider_timeout(selection)
    cp = EvidenceLoopCheckpoint.model_validate(state.agent_3_evidence_checkpoint)
    cp.budget_ledger.consumed.provider_calls = 1
    plan = saved_blueprint_plan(review_blueprint(state), selection, cp)
    child = rebase_evidence_checkpoint(cp, plan, cp.policy_snapshot, run_id="child")
    assert child.stop_reason is None
    from types import SimpleNamespace

    agent = _ScriptedBlueprintAgent(_final_revision)
    from datetime import UTC, datetime

    from app.domain.models import AgentStepTrace

    now = datetime.now(UTC)
    agent.last_trace = AgentStepTrace(
        step_name="offline",
        agent_name="offline",
        provider="offline",
        prompt_template_path="offline",
        rendered_prompt="offline",
        started_at=now,
        finished_at=now,
        duration_ms=0,
        provider_attempt_count=1,
    )
    agent.execution_mode = "llm"
    agent.llm_provider = SimpleNamespace(
        config=None, provider_name="offline_script", model="offline"
    )
    agent.evidence_revision_prompt_upper_bound = lambda *args, **kwargs: 1000
    cp.policy_snapshot.soft_max_total_cost_usd = None
    child.policy_snapshot.soft_max_total_cost_usd = None
    result = _coordinator(manager, source, tmp_path).run(
        schema=schema,
        catalog=catalog,
        process_selection=selection,
        initial_plan=plan,
        agent=agent,
        policy=cp.policy_snapshot,
        run_id="child",
        dataset_id="blueprint_fixture",
        dataset_hash=manager.source_provenance("blueprint_fixture").sha256,
        run_directory=tmp_path / "run",
        checkpoint=child,
        fresh_child_provider_retry=authenticated_fresh_child(
            cp, parent_run_id="parent", run_id="child"
        ),
    )
    assert agent.calls >= 1
    assert result.checkpoint.invocations[0] == cp.invocations[0]
    assert result.checkpoint.budget_ledger.consumed.provider_calls >= 2
    assert result.checkpoint.rounds[0] == cp.rounds[0]
    assert len(result.checkpoint.rounds) > len(cp.rounds)


def test_duplicate_provider_outcomes_block_even_fresh_child(agent3_evidence_fixture):
    cp = checkpoint(agent3_evidence_fixture[-1])
    cp.invocations.append(
        cp.invocations[0].model_copy(update={"invocation_id": "duplicate"})
    )
    assert (
        _prepare_deterministic_probe_resume(cp, fresh_child_provider_retry=True)
        == "provider_retry_requires_new_run"
    )


@pytest.mark.parametrize("repeat", [False, True])
def test_real_acquired_bundle_timeout_is_retried_only_in_fresh_child(
    agent3_evidence_fixture, tmp_path, repeat
):
    from types import SimpleNamespace

    from test_agent3_evidence_loop import (
        _coordinator,
        _final_revision,
        _initial_plan,
        _policy,
        _ScriptedBlueprintAgent,
    )

    manager, source, schema, catalog, selection = agent3_evidence_fixture

    def timeout(*args, **kwargs):
        raise TimeoutError("Offline transport interruption after bundle acquired")

    agent = _ScriptedBlueprintAgent(timeout)
    agent.execution_mode = "llm"
    agent.llm_provider = SimpleNamespace(
        config=None, provider_name="offline_script", model="offline"
    )
    agent.evidence_revision_prompt_upper_bound = lambda *args, **kwargs: 1000
    policy = _policy()
    policy.max_rounds_per_stage = 4
    policy.max_rounds_per_run = 8
    policy.soft_max_total_cost_usd = None
    captured = []

    def invoke(run_id, plan, checkpoint, agent, fresh=False):
        return _coordinator(manager, source, tmp_path).run(
            schema=schema,
            catalog=catalog,
            process_selection=selection,
            initial_plan=plan,
            agent=agent,
            policy=policy,
            run_id=run_id,
            dataset_id="blueprint_fixture",
            dataset_hash=manager.source_provenance("blueprint_fixture").sha256,
            run_directory=tmp_path / run_id,
            checkpoint=checkpoint,
            on_checkpoint=lambda cp: captured.append(cp.model_copy(deep=True)),
            fresh_child_provider_retry=fresh,
        )

    plan = _initial_plan(selection)
    with pytest.raises(TimeoutError):
        invoke("parent", plan, None, agent)
    parent = captured[-1]
    assert (
        parent.seen_result_digests
        and parent.invocations[-1].error_code == "TimeoutError"
    )
    original = parent.model_dump(mode="json")
    blocked_agent = _ScriptedBlueprintAgent(_final_revision)
    blocked = invoke(
        "parent",
        parent.blueprint_planning_envelope,
        parent.model_copy(deep=True),
        blocked_agent,
        fresh=False,
    )
    assert blocked.checkpoint.stop_reason == "provider_retry_requires_new_run"
    assert blocked_agent.calls == 0
    child = rebase_evidence_checkpoint(
        parent, parent.blueprint_planning_envelope, policy, run_id="child"
    )

    def request_identical_again(current, bundle, signature, round_number):
        from app.evidence.models import BlueprintPlanningEnvelope

        return BlueprintPlanningEnvelope(
            plan_id=f"repeat-{round_number}",
            input_artifact_signature=signature,
            partial_blueprint_proposal=current.partial_blueprint_proposal,
            evidence_needs=current.evidence_needs,
            unresolved_decisions=current.unresolved_decisions,
            evidence_ids=[item.evidence_id for item in bundle.items],
            summary_ids=[item.summary_id for item in bundle.items],
            preserved_component_keys=["scope", "object:Order"],
            rationale="Repeat identical source evidence after authorized retry.",
        )

    retry = _ScriptedBlueprintAgent(
        request_identical_again if repeat else _final_revision
    )
    result = invoke(
        "child",
        parent.blueprint_planning_envelope,
        child,
        retry,
        fresh=authenticated_fresh_child(parent, parent_run_id="parent", run_id="child"),
    )
    assert retry.calls == 1
    if repeat:
        assert result.checkpoint.stop_reason in {
            "no_op_revision",
            "identical_request_signature",
            "no_new_evidence",
        }
        same_child = _ScriptedBlueprintAgent(request_identical_again)
        resumed = invoke(
            "child",
            parent.blueprint_planning_envelope,
            result.checkpoint,
            same_child,
            fresh=False,
        )
        assert same_child.calls == 0
        assert resumed.checkpoint.stop_reason in {
            "identical_request_signature",
            "no_new_evidence",
            "no_op_revision",
        }
    else:
        assert result.executable_blueprint is not None
    assert parent.model_dump(mode="json") == original
    assert (
        result.checkpoint.budget_ledger.consumed.provider_calls
        >= parent.budget_ledger.consumed.provider_calls
    )
