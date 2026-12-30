import sqlite3

import pytest
from test_agent3_evidence_loop import agent3_evidence_fixture  # noqa: F401

from app.agents.base import AgentExecutionError
from app.agents.blueprint import BlueprintAgent
from app.agents.blueprint_delta import BlueprintDelta, BlueprintDraft
from app.evidence.agent1_loop import artifact_signature
from app.evidence.models import (
    CompactEvidenceBundle,
    EvidenceNeed,
    PartialBlueprintProposal,
)
from app.llm.providers import MockProvider


def evidence_need(item_ids):
    return EvidenceNeed(
        need_id="clock", stage="agent_3", requesting_component="clock_review",
        question_type="timestamp_profile", question="Inspect the recorded clock.",
        rationale="The raw clock format needs a bounded profile.",
        decision_to_support="Choose the source timestamp format without guessing.",
        tables=["orders"], columns={"orders": ["occurred_at"]},
        expected_result_shape="distribution", priority="blocking", blocking=True,
        decision_item_ids=item_ids,
    )


@pytest.mark.parametrize("stage", ["initial", "revision"])
@pytest.mark.parametrize("correct_second", [True, False])
def test_unknown_work_id_uses_existing_correction_without_weakening_need(
    request, monkeypatch, stage, correct_second,
):
    fixture = request.getfixturevalue("agent3_evidence_fixture")
    _, _, schema, catalog, selection = fixture
    monkeypatch.setattr(
        sqlite3, "connect", lambda *a, **k: pytest.fail("No query here")
    )
    signature = artifact_signature(selection)
    partial = PartialBlueprintProposal(target_process=selection.selected_process_name)
    needs = [evidence_need(["event:not_a_supplied_item"]), evidence_need([])]
    if not correct_second:
        needs[1] = needs[0]
    def draft(need):
        return BlueprintDraft(
            partial_blueprint_proposal=partial, evidence_needs=[need],
            rationale="Preserve the pending source-clock check.",
        )
    responses = [
        (draft(need) if stage == "initial" else BlueprintDelta(
            evidence_needs=[need], rationale="Preserve the clock and correct metadata.",
        )).model_dump_json()
        for need in needs
    ]
    provider = MockProvider(response=responses)
    agent = BlueprintAgent(provider, execution_mode="llm")
    def run():
        if stage == "initial":
            return agent.plan_with_evidence(
                schema, catalog, selection, input_artifact_signature=signature,
            )
        return agent.revise_evidence_plan(
            draft(evidence_need([])).to_envelope(signature),
            CompactEvidenceBundle(
                bundle_id="clock-feedback", stage="agent_3", round_number=1,
                items=[], selection_digest="sha256:" + "b" * 64,
            ),
            schema, catalog, selection, input_artifact_signature=signature,
            round_number=1,
        )
    if correct_second:
        result = run()
        assert result.evidence_needs[0].blocking
        assert result.evidence_needs[0].columns == {"orders": ["occurred_at"]}
        assert result.evidence_needs[0].decision_item_ids == []
        assert result.executable_blueprint is None
    else:
        with pytest.raises(AgentExecutionError):
            run()
    assert len(provider.requests) == 2
    assert "event:not_a_supplied_item" in provider.requests[1].prompt
    assert "unknown_coverage_decision_item" in provider.requests[1].prompt
    assert "weaken a real blocker" in provider.requests[1].prompt
