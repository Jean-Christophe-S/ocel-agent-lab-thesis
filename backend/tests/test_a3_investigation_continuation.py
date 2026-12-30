from test_agent3_evidence_loop import (
    _component_payloads,
    _final_revision,
    _need,
    _policy,
    _run,
    _ScriptedBlueprintAgent,
)
from test_agent3_evidence_loop import agent3_evidence_fixture as agent3_evidence_fixture

from app.evidence.models import EvidenceQuestionType
from app.validation.semantic_coverage import coverage_issues


def test_a3_investigates_more_than_two_distinct_questions(
    agent3_evidence_fixture, tmp_path
):
    types = [EvidenceQuestionType.TOP_VALUES, EvidenceQuestionType.DISTINCT_COUNT]

    def revise(current, bundle, signature, round_number):
        if round_number == 3:
            return _final_revision(current, bundle, signature, round_number)
        return current.model_copy(
            update={
                "plan_id": f"next-{round_number}",
                "input_artifact_signature": signature,
                "evidence_needs": [_need(types[round_number - 1])],
                "preserved_component_keys": list(
                    _component_payloads(current.partial_blueprint_proposal)
                ),
            }
        )

    agent = _ScriptedBlueprintAgent(revise)
    result = _run(
        agent3_evidence_fixture,
        tmp_path,
        agent,
        policy=_policy(max_rounds_per_stage=5, max_rounds_per_run=6),
    )
    assert agent.calls == 3
    assert result.executable_blueprint is not None
    # Finishing the three core questions does not establish attribute coverage.
    summary = result.checkpoint.investigation_summary
    assert summary["status"] == "partial"
    assert summary["unresolved_item_ids"] == ["attribute:orders.status"]
    assert summary["attribute_accounting"] == {"unresolved": 1}
    assert result.checkpoint.stop_reason == "executable_blueprint_ready_partial"
    assert not result.checkpoint.pending_evidence_needs


def test_controller_receives_reference_families_beyond_display_limit():
    items = [
        {
            "kind": "reference",
            "status": "unresolved",
            "item_id": f"reference:t{n}.refs:$:F-",
            "source": f"t{n}.refs",
        }
        for n in range(75)
    ]
    report = {"items": items, "unknown_decision_ids": []}
    assert len(coverage_issues(report)[0].observed["items"]) == 50
    assert len(coverage_issues(report, item_limit=None)[0].observed["items"]) == 75


def test_explicit_round_budget_keeps_pending_work_visible(
    agent3_evidence_fixture, tmp_path
):
    def revise(current, bundle, signature, round_number):
        return current.model_copy(
            update={
                "input_artifact_signature": signature,
                "evidence_needs": [_need(EvidenceQuestionType.TOP_VALUES)],
                "preserved_component_keys": list(
                    _component_payloads(current.partial_blueprint_proposal)
                ),
            }
        )

    result = _run(
        agent3_evidence_fixture,
        tmp_path,
        _ScriptedBlueprintAgent(revise),
        policy=_policy(max_rounds_per_stage=1),
    )
    assert result.checkpoint.stop_reason == "max_rounds_reached"
    assert result.checkpoint.investigation_summary["status"] == "partial"
    assert result.checkpoint.pending_evidence_needs
