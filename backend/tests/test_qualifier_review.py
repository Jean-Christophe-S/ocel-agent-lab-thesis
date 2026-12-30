from copy import deepcopy

import pytest
from test_focused_prompt_context import proposal

from app.agents.context import focused_patch_payload
from app.agents.qualifier_review import qualifier_decision_work
from app.domain.models import EventObjectMapping, ObjectObjectMapping
from app.evidence.agent3_loop import _component_payloads


def test_review_exposes_choices_without_assigning_or_mutating_semantics():
    draft = proposal()
    before = draft.model_dump()
    work = qualifier_decision_work(draft)
    assert draft.model_dump() == before
    assert len(work["items"]) == 2
    assert all(item["current_qualifier"] == "reference" for item in work["items"])
    assert not work["automatic_qualifier_assignment"]
    assert not work["self_reported_confidence_is_calibrated"]
    assert all(not item["object_role_is_source_proof"] for item in work["items"])


def test_rotating_review_reaches_both_kinds_and_preserves_parallel_operators():
    draft = proposal()
    draft.event_to_object_mappings = [
        EventObjectMapping(
            event_type="A", object_type=f"Unit-{index}",
            object_id_expression="stream_a.unit_id", qualifier="reference",
        ) for index in range(21)
    ]
    draft.object_to_object_mappings = [
        ObjectObjectMapping(
            source_object_type="Unit", target_object_type="Group",
            source_object_id_expression=f"stream_{index}.unit_id",
            target_object_id_expression=f"stream_{index}.group_id",
            qualifier="stored_pair",
        ) for index in range(11)
    ]
    seen = set()
    for round_number in range(8):
        work = qualifier_decision_work(draft, round_number=round_number)
        assert len(work["items"]) <= 16
        assert {item["kind"] for item in work["items"]} == {"e2o", "o2o"}
        assert not work["batch_is_complete_review"]
        seen.update(item["component_key"] for item in work["items"])
    assert seen == {
        key for key in _component_payloads(draft)
        if key.startswith(("e2o:", "o2o:"))
    }


def test_reviewed_link_and_event_remain_editable_outside_current_probe_tables():
    draft = proposal()
    components = _component_payloads(draft)
    payload = {
        "task": "targeted_blueprint_evidence_revision",
        "current_components": components,
        "new_evidence_bundle": {"items": [{"tables": ["stream_a"]}]},
        "qualifier_decision_work": qualifier_decision_work(draft),
    }
    before = deepcopy(payload)
    compact = focused_patch_payload(payload, "agent_3_blueprint")
    assert compact["current_components"]["e2o:B:Unit"] == components["e2o:B:Unit"]
    assert compact["current_components"]["event:B"] == components["event:B"]
    assert payload == before


@pytest.mark.parametrize("kwargs", [{"maximum_items": 1}, {"round_number": -1}])
def test_invalid_review_bounds_are_rejected(kwargs):
    with pytest.raises(ValueError):
        qualifier_decision_work(proposal(), **kwargs)
