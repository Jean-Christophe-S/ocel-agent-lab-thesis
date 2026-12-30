"""The last existing completion call must still interpret bounded saved work."""

import pytest
from test_agent3_evidence_loop import (
    agent3_evidence_fixture as agent3_evidence_fixture,
)
from test_bounded_finalization_reservation import optional_need
from test_planning_finalization_pass import incomplete

from app.agents.blueprint_delta import BlueprintDelta, merge_delta
from app.evidence.agent3_loop import (
    _is_finalization_pass,
    _reserve_final_blueprint_finalization,
)


def review(component, prefix, count):
    return optional_need().model_copy(
        update={
            "need_id": prefix + "-review",
            "requesting_component": component,
            "decision_item_ids": [prefix + ":" + str(i) for i in range(count)],
        }
    )


@pytest.mark.parametrize("executable", [False, True])
def test_completion_oo_and_cached_source_share_24_items_and_one_existing_round(
    agent3_evidence_fixture,
    executable,
):
    plan = incomplete(agent3_evidence_fixture[-1])
    if executable:
        plan = merge_delta(
            plan,
            BlueprintDelta(finalize=True, rationale="Supported core."),
            plan.input_artifact_signature,
        )
    cached = review("source_coverage_decision", "reference", 40)
    oo = review("source_o2o_decision", "relation", 40)
    original = [cached, optional_need(), oo]
    plan = plan.model_copy(update={"evidence_needs": original})
    reserved, audit = _reserve_final_blueprint_finalization(
        plan,
        round_number=8,
        maximum_rounds=8,
    )
    assert _is_finalization_pass(reserved)
    assert len(reserved.evidence_needs) == 3
    completion, retained_oo, retained_cached = reserved.evidence_needs
    assert completion.requesting_component == "blueprint_finalization"
    assert retained_oo.requesting_component == "source_o2o_decision"
    assert retained_cached.requesting_component == "source_coverage_decision"
    assert retained_oo.decision_item_ids == oo.decision_item_ids[:12]
    assert retained_cached.decision_item_ids == cached.decision_item_ids[:12]
    assert len(set(audit["retained_review_item_ids"])) == 24
    assert audit["deferred_core_needs"] == [n.model_dump(mode="json") for n in original]
    assert audit["deferred_core_need_ids"] == [n.need_id for n in original]
    assert audit["retained_o2o_item_ids"] == retained_oo.decision_item_ids
    assert not audit["new_source_evidence"]
    assert audit["round_number"] == audit["maximum_rounds"] == 8
    assert plan.evidence_needs == original
    assert reserved.executable_blueprint == plan.executable_blueprint
    assert reserved.partial_blueprint_proposal == plan.partial_blueprint_proposal
    assert reserved.unresolved_decisions == plan.unresolved_decisions


@pytest.mark.parametrize(
    "component", ["source_coverage_decision", "source_payload_decision"]
)
def test_single_cached_group_is_retained_without_requesting_a_new_probe(
    agent3_evidence_fixture,
    component,
):
    plan = incomplete(agent3_evidence_fixture[-1])
    cached = review(component, "attribute", 24)
    plan = plan.model_copy(update={"evidence_needs": [cached]})
    reserved, audit = _reserve_final_blueprint_finalization(
        plan,
        round_number=4,
        maximum_rounds=4,
    )
    assert _is_finalization_pass(reserved)
    assert reserved.evidence_needs[1] == cached
    assert audit["retained_source_review_need_ids"] == [cached.need_id]
    assert audit["retained_review_item_ids"] == cached.decision_item_ids


def test_three_cached_groups_never_exceed_completion_packet_cap(
    agent3_evidence_fixture,
):
    plan = incomplete(agent3_evidence_fixture[-1])
    cached = [
        review("source_coverage_decision", f"reference:{i}", 20) for i in range(3)
    ]
    plan = plan.model_copy(update={"evidence_needs": cached})
    reserved, audit = _reserve_final_blueprint_finalization(
        plan,
        round_number=4,
        maximum_rounds=4,
    )
    assert len(reserved.evidence_needs) == 3
    assert set(audit["retained_source_review_need_ids"]) == {
        n.need_id for n in cached[:2]
    }
    assert len(audit["retained_review_item_ids"]) == 24
    # The omitted source group and all omitted item IDs remain in the saved ledger.
    assert audit["deferred_core_needs"][2] == cached[2].model_dump(mode="json")
    assert cached[2].need_id not in audit["retained_source_review_need_ids"]


def test_multiple_relation_batches_cannot_displace_first_cached_source(
    agent3_evidence_fixture,
):
    plan = incomplete(agent3_evidence_fixture[-1])
    oo = [review("source_o2o_decision", f"relation:{i}", 24) for i in range(2)]
    cached = review("source_coverage_decision", "reference", 24)
    plan = plan.model_copy(update={"evidence_needs": [*oo, cached]})
    reserved, audit = _reserve_final_blueprint_finalization(
        plan, round_number=4, maximum_rounds=4
    )
    assert [n.need_id for n in reserved.evidence_needs[1:]] == [
        oo[0].need_id,
        cached.need_id,
    ]
    assert len(audit["retained_review_item_ids"]) == 24
    assert audit["deferred_core_needs"][1] == oo[1].model_dump(mode="json")


def test_cached_blocker_or_unresolved_mandatory_query_cannot_be_hidden_by_completion(
    agent3_evidence_fixture,
):
    for component in ("source_coverage_decision", "source_coverage"):
        blocker = optional_need(blocking=True).model_copy(
            update={"requesting_component": component}
        )
        plan = incomplete(agent3_evidence_fixture[-1]).model_copy(
            update={
                "evidence_needs": [
                    blocker,
                    review("source_o2o_decision", "relation", 12),
                ]
            }
        )
        reserved, audit = _reserve_final_blueprint_finalization(
            plan,
            round_number=4,
            maximum_rounds=4,
        )
        assert reserved is plan
        assert audit is None
        assert not _is_finalization_pass(reserved)
        assert reserved.evidence_needs[0].blocking
