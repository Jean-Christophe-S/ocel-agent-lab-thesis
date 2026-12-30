"""Repeated explanatory notes do not spend an LLM correction or erase a caveat."""

import pytest

from app.agents.base import StructuredOutputValidationError
from app.agents.blueprint_delta import BlueprintDelta, BlueprintDraft, merge_delta
from app.evidence.agent3_loop import _component_payloads
from app.evidence.models import PartialBlueprintProposal


@pytest.mark.parametrize("kind,field", [
    ("assumption", "assumptions"), ("uncertainty", "uncertainties"),
])
def test_exact_note_repeats_are_idempotent_but_distinct_notes_survive(kind, field):
    initial = {"target_process": "Observed lifecycle", field: ["Clock is unresolved."]}
    current = BlueprintDraft(
        partial_blueprint_proposal=PartialBlueprintProposal.model_validate(initial),
        rationale="Retain the partial source caveat.",
    ).to_envelope("sha256:" + "1" * 64)
    before = current.model_dump()
    delta = BlueprintDelta(
        additions=[{"kind": kind, "value": value} for value in [
            "Clock is unresolved.", "Clock is unresolved.",
            "Clock is unresolved. Other source needs separate review.",
            "Clock is unresolved. Other source needs separate review.",
        ]],
        rationale="Reiterate one caveat and add a different one.",
    )
    merged = merge_delta(current, delta, "sha256:" + "2" * 64)
    assert getattr(merged.partial_blueprint_proposal, field) == [
        "Clock is unresolved.",
        "Clock is unresolved. Other source needs separate review.",
    ]
    assert current.model_dump() == before
    assert len(merged.revised_component_keys) == 1
    assert merged.executable_blueprint is None


@pytest.mark.parametrize("kind,field", [
    ("assumption", "assumptions"), ("uncertainty", "uncertainties"),
])
def test_explicit_note_replacements_can_converge_on_same_caveat(kind, field):
    current = BlueprintDraft(
        partial_blueprint_proposal=PartialBlueprintProposal.model_validate({
            "target_process": "Observed lifecycle",
            field: ["First caveat", "Second caveat"],
        }),
        rationale="Keep both original caveats until explicitly replaced.",
    ).to_envelope("sha256:" + "1" * 64)
    keys = [key for key in _component_payloads(current.partial_blueprint_proposal)
            if key.startswith(kind + ":")]
    delta = BlueprintDelta(
        replacements=[{"component_key": key, "value": "Both clocks remain unresolved."}
                      for key in keys],
        rationale="Explicitly consolidate the identical unresolved caveat.",
    )
    merged = merge_delta(current, delta, "sha256:" + "2" * 64)
    assert getattr(merged.partial_blueprint_proposal, field) == [
        "Both clocks remain unresolved.",
    ]
    assert len(getattr(current.partial_blueprint_proposal, field)) == 2
    assert merged.executable_blueprint is None


@pytest.mark.parametrize("kind,value", [
    ("filter", "observations.deleted = 0"),
    ("object", {"object_type": "Asset", "source_table": "assets",
                "object_id_expression": "assets.id"}),
])
def test_duplicate_executable_components_stay_rejected(kind, value):
    current = BlueprintDraft(
        partial_blueprint_proposal=PartialBlueprintProposal(
            target_process="Observed lifecycle"
        ),
        rationale="Partial source plan.",
    ).to_envelope("sha256:" + "1" * 64)
    delta = BlueprintDelta(
        additions=[{"kind": kind, "value": value}] * 2,
        rationale="Executable duplicates must not be silently accepted.",
    )
    with pytest.raises(StructuredOutputValidationError, match="not unique"):
        merge_delta(current, delta, "sha256:" + "2" * 64)
