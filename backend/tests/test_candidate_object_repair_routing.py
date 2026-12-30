from test_hybrid_blueprint_repair import _venue_hybrid_case

from app.validation import BlueprintInformationLossValidator, blueprint_repair_decision
from app.validation.hybrid_blueprint_repair import SUPPORTED_HYBRID_ISSUES


def test_missing_candidate_object_is_investigated_not_silently_dropped():
    _, selection, blueprint, _ = _venue_hybrid_case()
    selection.selected_candidate.main_object_types.append("UnverifiedSourceFamily")
    issue = next(
        i
        for i in BlueprintInformationLossValidator().validate(selection, blueprint)
        if i.observed.get("object_type") == "UnverifiedSourceFamily"
    )
    assert issue.code == "candidate_object_missing_in_blueprint"
    assert issue.code in SUPPORTED_HYBRID_ISSUES
    decision = blueprint_repair_decision(issue)
    assert decision.strategy == "targeted_llm_patch"
    assert decision.automatic is True
    assert issue.evidence[0].value["candidate_is_hypothesis"] is True
    from app.validation.evidence_resolution import (
        EvidenceResolutionRouter,
        ResolutionAction,
    )

    assert (
        EvidenceResolutionRouter().route_issue(issue).action
        == ResolutionAction.TARGETED_LLM_REPAIR
    )
    assert issue.blocking is False  # hypothesis alone does not establish a missing fact
