"""Incomplete drafts receive bounded control feedback, never fake evidence."""

from test_agent3_evidence_loop import (
    _executable,
    _partial,
    _policy,
    _run,
    _ScriptedBlueprintAgent,
)
from test_agent3_evidence_loop import (
    agent3_evidence_fixture as agent3_evidence_fixture,
)

from app.agents.blueprint import BlueprintAgent
from app.agents.blueprint_delta import BlueprintDelta, BlueprintDraft, merge_delta
from app.evidence.agent1_loop import artifact_signature
from app.evidence.agent3_loop import _component_payloads
from app.evidence.models import PartialBlueprintProposal
from app.llm.providers import MockProvider


class DecisionAgent(_ScriptedBlueprintAgent):
    execution_mode = "llm"
    llm_provider = MockProvider()

    def evidence_revision_prompt_upper_bound(self, *args, **kwargs):
        return 1


def incomplete(selection):
    return BlueprintDraft(
        partial_blueprint_proposal=PartialBlueprintProposal.from_blueprint(
            _executable(_partial())
        ),
        unresolved_decisions=["An optional interpretation is not established."],
        finalize=False,
        rationale="Supported core is present, but no finalization was supplied.",
    ).to_envelope(artifact_signature(selection))


def finalize(current, bundle, signature, number):
    assert not bundle.items and not bundle.probe_failures
    assert current.evidence_needs[0].requesting_component == "blueprint_finalization"
    return merge_delta(
        current,
        BlueprintDelta(
            finalize=True,
            unresolved_decisions=current.unresolved_decisions,
            rationale="Finalize the unchanged core; optional uncertainty remains.",
        ),
        signature,
    )


def test_completion_decision_preserves_core_and_uncertainty_without_queries(
    agent3_evidence_fixture,
    tmp_path,
):
    plan = incomplete(agent3_evidence_fixture[-1])
    agent = DecisionAgent(finalize)
    result = _run(
        agent3_evidence_fixture,
        tmp_path,
        agent,
        plan=plan,
        policy=_policy(soft_max_total_cost_usd=None),
    )
    assert agent.calls == 1
    assert result.executable_blueprint is not None
    assert _component_payloads(
        result.planning_envelope.partial_blueprint_proposal
    ) == _component_payloads(plan.partial_blueprint_proposal)
    assert result.planning_envelope.unresolved_decisions == plan.unresolved_decisions
    assert result.checkpoint.budget_ledger.consumed.queries == 0
    # The script performs no provider call; its normal admission/invocation path
    # is still exercised. Genuine provider traces supply actual call accounting.
    assert result.checkpoint.budget_ledger.consumed.provider_calls == 0
    assert result.checkpoint.invocations[0].kind == "provider"
    assert result.checkpoint.invocations[0].status == "completed"
    assert len(result.checkpoint.rounds) == 1
    assert result.checkpoint.rounds[0].evidence_ids == []
    assert result.checkpoint.rounds[0].summary_ids == []
    assert result.checkpoint.stop_reason == "executable_blueprint_ready_partial"


def test_completion_check_does_not_repeat_or_force_an_export(
    agent3_evidence_fixture,
    tmp_path,
):
    plan = incomplete(agent3_evidence_fixture[-1])

    def abstain(current, bundle, signature, number):
        return merge_delta(
            current,
            BlueprintDelta(
                finalize=False,
                unresolved_decisions=current.unresolved_decisions,
                rationale="No permitted conclusion can be reached.",
            ),
            signature,
        )

    agent = DecisionAgent(abstain)
    result = _run(
        agent3_evidence_fixture,
        tmp_path,
        agent,
        plan=plan,
        policy=_policy(soft_max_total_cost_usd=None),
    )
    assert agent.calls == 1
    assert result.executable_blueprint is None
    assert len(result.checkpoint.rounds) == 1
    assert result.checkpoint.budget_ledger.consumed.queries == 0


def test_completion_respects_provider_and_feature_budgets(
    agent3_evidence_fixture,
    tmp_path,
):
    plan = incomplete(agent3_evidence_fixture[-1])
    agent = DecisionAgent(finalize)
    result = _run(
        agent3_evidence_fixture,
        tmp_path,
        agent,
        plan=plan,
        policy=_policy(soft_max_total_cost_usd=None, max_provider_calls_per_run=1),
    )
    assert agent.calls == 0  # Ordinary two-attempt admission remains in force.
    assert result.executable_blueprint is None
    assert result.checkpoint.budget_ledger.consumed.queries == 0
    agent = DecisionAgent(finalize)
    result = _run(
        agent3_evidence_fixture,
        tmp_path / "disabled",
        agent,
        plan=plan,
        policy=_policy(adaptive_evidence_enabled=False),
    )
    assert agent.calls == 0
    assert result.executable_blueprint is None


def test_completion_payload_explains_no_new_source_evidence(agent3_evidence_fixture):
    from test_agent3_evidence_loop import _coordinator

    from app.evidence.agent3_loop import _new_checkpoint
    from app.evidence.models import CompactEvidenceBundle

    manager, source, schema, catalog, selection = agent3_evidence_fixture
    plan = incomplete(selection)
    policy = _policy()
    checkpoint = _new_checkpoint(
        policy, plan, run_id="completion", initial_budget_ledger=None
    )
    seeded = _coordinator(manager, source, source.parent)._coverage_plan(
        plan,
        schema,
        catalog,
        selection,
        checkpoint,
        policy,
        BlueprintAgent(MockProvider(), execution_mode="llm"),
        "completion",
        "blueprint_fixture",
        manager.source_provenance("blueprint_fixture").sha256,
    )
    bundle = CompactEvidenceBundle(
        bundle_id="completion",
        stage="agent_3",
        round_number=1,
        items=[],
        selection_digest="sha256:" + "0" * 64,
    )
    payload = BlueprintAgent._blueprint_revision_payload(
        seeded,
        bundle,
        schema,
        catalog,
        selection,
        input_artifact_signature=artifact_signature(seeded),
        round_number=1,
    )
    assert payload["plan_completion_check"]["active"]
    assert (
        "not fresh database evidence" in payload["plan_completion_check"]["instruction"]
    )
