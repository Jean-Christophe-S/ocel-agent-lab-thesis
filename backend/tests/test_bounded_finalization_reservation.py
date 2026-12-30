"""Last-round completion preserves optional work without restoring stale drafts."""

import json

import pytest
from test_agent3_evidence_loop import _policy, _run
from test_agent3_evidence_loop import (
    agent3_evidence_fixture as agent3_evidence_fixture,
)
from test_planning_finalization_pass import DecisionAgent, incomplete

from app.agents.blueprint import BlueprintAgent
from app.agents.blueprint_delta import BlueprintDelta, merge_delta
from app.evidence.agent3_loop import _reserve_final_blueprint_finalization
from app.evidence.models import EvidenceNeed


def optional_need(kind="top_values", *, blocking=False):
    return EvidenceNeed(
        need_id="optional-" + kind,
        stage="agent_3",
        requesting_component="source_coverage",
        question_type=kind,
        tables=["orders"],
        columns={"orders": ["status"]},
        decision_item_ids=["attribute:orders.status"],
        expected_result_shape="distribution",
        question="Can the optional source status interpretation be clarified?",
        rationale="The supported occurrence does not require interpreting status.",
        decision_to_support="Keep an unsupported optional interpretation visible.",
        blocking=blocking,
    )


@pytest.mark.parametrize(
    "round_number,maximum_rounds,blocking,executable,reserved",
    [
        (2, 2, False, False, True),
        (2, 2, True, False, False),
        (2, 2, False, True, True),
        (1, 2, False, False, False),
        (1, 1, False, False, False),
    ],
)
def test_reservation_keeps_original_work_and_budget_guards(
    agent3_evidence_fixture,
    round_number,
    maximum_rounds,
    blocking,
    executable,
    reserved,
):
    plan = incomplete(agent3_evidence_fixture[-1])
    if executable:
        plan = merge_delta(
            plan,
            BlueprintDelta(finalize=True, rationale="Explicit test finalization."),
            plan.input_artifact_signature,
        )
    original = optional_need(blocking=blocking)
    plan = plan.model_copy(update={"evidence_needs": [original]})
    revised, audit = _reserve_final_blueprint_finalization(
        plan, round_number=round_number, maximum_rounds=maximum_rounds
    )
    assert (audit is not None) is reserved
    assert plan.evidence_needs == [original]
    if not reserved:
        assert revised is plan
        return
    assert revised.partial_blueprint_proposal == plan.partial_blueprint_proposal
    assert revised.executable_blueprint == plan.executable_blueprint
    assert revised.unresolved_decisions == plan.unresolved_decisions
    assert revised.evidence_needs[0].requesting_component == "blueprint_finalization"
    assert audit["deferred_core_need_ids"] == [original.need_id]
    assert audit["deferred_core_needs"] == [original.model_dump(mode="json")]
    assert audit["new_source_evidence"] is False
    assert audit["maximum_rounds"] == maximum_rounds


def test_final_available_round_finalizes_without_optional_probe_or_reseeding(
    agent3_evidence_fixture, tmp_path
):
    plan = incomplete(agent3_evidence_fixture[-1]).model_copy(
        update={"evidence_needs": [optional_need()]}
    )

    def revise(current, bundle, signature, number):
        if number == 1:
            assert bundle.items
            assert bundle.bundle_id.startswith("agent3-bundle-")
            return merge_delta(
                current,
                BlueprintDelta(
                    finalize=False,
                    evidence_needs=[optional_need("distinct_count")],
                    unresolved_decisions=current.unresolved_decisions,
                    rationale="One optional distinct-value check remains.",
                ),
                signature,
            )
        assert number == 2
        assert bundle.bundle_id.startswith("agent3-finalization-bundle-")
        assert current.executable_blueprint is None
        assert (
            current.evidence_needs[0].requesting_component == "blueprint_finalization"
        )
        assert not bundle.items and not bundle.probe_failures
        return merge_delta(
            current,
            BlueprintDelta(
                finalize=True,
                unresolved_decisions=current.unresolved_decisions,
                rationale=(
                    "Finalize current supported core; optional status remains unknown."
                ),
            ),
            signature,
        )

    agent = DecisionAgent(revise)
    result = _run(
        agent3_evidence_fixture,
        tmp_path,
        agent,
        plan=plan,
        policy=_policy(max_rounds_per_stage=2, max_rounds_per_run=3),
    )
    assert agent.calls == 2
    assert len(result.checkpoint.rounds) == 2
    assert result.checkpoint.rounds[0].request_ids
    assert result.checkpoint.rounds[1].request_ids == []
    assert result.executable_blueprint is not None
    assert result.planning_envelope.evidence_needs == []
    assert result.checkpoint.stop_reason == "executable_blueprint_ready_partial"
    summary = result.checkpoint.investigation_summary
    assert summary["status"] == "partial"
    assert summary["unresolved_item_ids"] == ["attribute:orders.status"]
    assert summary["finalization_deferred_core_need_ids"] == ["optional-distinct_count"]
    assert result.planning_envelope.unresolved_decisions == plan.unresolved_decisions
    audit = json.loads(
        (
            tmp_path / "run/evidence/agent_3/round_02/finalization_scheduler.json"
        ).read_text()
    )
    assert audit["deferred_core_needs"][0]["columns"] == {"orders": ["status"]}


def test_reserved_finalization_does_not_force_export_when_model_refuses(
    agent3_evidence_fixture, tmp_path
):
    plan = incomplete(agent3_evidence_fixture[-1]).model_copy(
        update={"evidence_needs": [optional_need()]}
    )

    def refuse(current, bundle, signature, number):
        return merge_delta(
            current,
            BlueprintDelta(
                finalize=False,
                evidence_needs=[optional_need("distinct_count")]
                if number == 1
                else [optional_need("distinct_count", blocking=True)],
                unresolved_decisions=current.unresolved_decisions,
                rationale="No supported completion; a concrete blocker remains.",
            ),
            signature,
        )

    result = _run(
        agent3_evidence_fixture,
        tmp_path,
        DecisionAgent(refuse),
        plan=plan,
        policy=_policy(max_rounds_per_stage=2, max_rounds_per_run=3),
    )
    assert result.executable_blueprint is None
    assert len(result.checkpoint.rounds) == 2
    assert result.checkpoint.rounds[-1].request_ids == []
    assert result.checkpoint.pending_evidence_needs[0].blocking
    assert result.checkpoint.stop_reason == "max_rounds_reached"


def test_finalization_payload_describes_budget_and_preservation(
    agent3_evidence_fixture,
):
    from app.evidence.agent1_loop import artifact_signature
    from app.evidence.models import CompactEvidenceBundle

    _, _, schema, catalog, selection = agent3_evidence_fixture
    plan = incomplete(selection).model_copy(
        update={"evidence_needs": [optional_need()]}
    )
    reserved, _ = _reserve_final_blueprint_finalization(
        plan, round_number=2, maximum_rounds=2
    )
    payload = BlueprintAgent._blueprint_revision_payload(
        reserved,
        CompactEvidenceBundle(
            bundle_id="agent3-finalization-last",
            stage="agent_3",
            round_number=2,
            items=[],
            selection_digest="sha256:" + "0" * 64,
        ),
        schema,
        catalog,
        selection,
        input_artifact_signature=artifact_signature(reserved),
        round_number=2,
    )
    check = payload["plan_completion_check"]
    assert check["active"]
    assert "does not add another round" in check["instruction"]
    assert "clear pending needs" in check["instruction"]


@pytest.mark.parametrize("refuse", [False, True])
def test_last_blocking_probe_still_gets_completion_budget_and_preserves_refusal(
    agent3_evidence_fixture, tmp_path, refuse
):
    from app.evidence.agent1_loop import artifact_signature

    plan = incomplete(agent3_evidence_fixture[-1]).model_copy(
        update={"evidence_needs": [optional_need(blocking=True)]}
    )

    def decide(current, bundle, signature, number):
        assert number == 1
        assert bundle.items  # A real blocking probe was not skipped.
        assert bundle.remaining_evidence_rounds == 0
        _, _, schema, catalog, selection = agent3_evidence_fixture
        payload = BlueprintAgent._blueprint_revision_payload(
            current, bundle, schema, catalog, selection,
            input_artifact_signature=artifact_signature(current), round_number=number,
        )
        assert payload["plan_completion_check"]["active"]
        assert payload["plan_completion_check"]["remaining_evidence_rounds"] == 0
        return merge_delta(
            current,
            BlueprintDelta(
                finalize=not refuse,
                evidence_needs=[optional_need("distinct_count", blocking=True)]
                if refuse else [],
                unresolved_decisions=current.unresolved_decisions,
                rationale="Use measured result or retain an explicit missing proof.",
            ),
            signature,
        )

    agent = DecisionAgent(decide)
    result = _run(
        agent3_evidence_fixture, tmp_path, agent, plan=plan,
        policy=_policy(max_rounds_per_stage=1, max_rounds_per_run=1),
    )
    assert agent.calls == 1
    assert result.checkpoint.budget_ledger.consumed.queries == 1
    assert len(result.checkpoint.rounds) == 1
    assert (result.executable_blueprint is None) is refuse
    assert (
        result.planning_envelope.partial_blueprint_proposal
        == plan.partial_blueprint_proposal
    )
    if refuse:
        assert result.checkpoint.pending_evidence_needs[0].blocking
        assert result.checkpoint.stop_reason == "max_rounds_reached"
    else:
        assert result.planning_envelope.evidence_needs == []
        assert result.checkpoint.stop_reason == "executable_blueprint_ready_partial"
