import copy

import pytest
from test_summary_provenance_completion import (
    _complete,
    _revision,
    _validate,
)
from test_summary_provenance_completion import (
    acquired_a1 as source_fixture,
)

from app.domain.models import CoverageDecision
from app.evidence.agent3_loop import Agent3PlanValidationError


@pytest.fixture
def acquired_a1(tmp_path):
    return source_fixture.__wrapped__(tmp_path)


def coverage_revision(fixture, *, probe_first=False, unknown=False):
    current, plan = _revision(fixture)
    outcome = fixture[6]
    parts = ["table:orders", outcome.summary.evidence_id]
    if probe_first is None:
        parts = [outcome.summary.evidence_id]
    elif probe_first:
        parts.reverse()
    if unknown:
        parts.append("evidence-invented")
    raw = " ".join(parts)
    decision = CoverageDecision(
        item_id="attribute:orders.status",
        disposition="unresolved",
        rationale="Source evidence leaves meaning uncertain.",
        evidence_references=[raw],
    )
    plan.partial_blueprint_proposal.coverage_decisions = [decision]
    plan.executable_blueprint.coverage_decisions = [decision]
    plan.revised_component_keys.append("coverage_decision:attribute:orders.status")
    return current, plan, raw


@pytest.mark.parametrize("probe_first", [False, True])
def test_both_group_orders_require_real_pair_and_leave_raw_unchanged(
    acquired_a1, probe_first
):
    current, plan, raw = coverage_revision(acquired_a1, probe_first=probe_first)
    plan.evidence_ids = []
    original = plan.model_dump(mode="json")
    source_before = acquired_a1[1].read_bytes()
    completed, outcomes, audit = _complete(acquired_a1, plan, previous=current)
    _validate(acquired_a1, current, completed, outcomes)
    assert audit["changed_component_citations"][
        "coverage_decision:attribute:orders.status"
    ] == [acquired_a1[6].summary.evidence_id]
    assert completed.partial_blueprint_proposal.coverage_decisions[
        0
    ].evidence_references == [raw]
    assert plan.model_dump(mode="json") == original
    assert acquired_a1[1].read_bytes() == source_before


@pytest.mark.parametrize("probe_first", [False, True, None])
def test_grouped_acquired_reference_cannot_bypass_missing_summary(
    acquired_a1, probe_first
):
    current, plan, _ = coverage_revision(acquired_a1, probe_first=probe_first)
    plan.summary_ids = []
    with pytest.raises(Agent3PlanValidationError) as caught:
        _validate(acquired_a1, current, plan, [acquired_a1[6]])
    assert caught.value.code == "revision_evidence_summary_pair_missing"


@pytest.mark.parametrize("probe_first", [False, True])
def test_group_with_unknown_token_blocks_without_partial_extraction(
    acquired_a1, probe_first
):
    current, plan, raw = coverage_revision(
        acquired_a1, probe_first=probe_first, unknown=True
    )
    plan.evidence_ids = []
    completed, outcomes, audit = _complete(acquired_a1, plan, previous=current)
    assert acquired_a1[6].summary.evidence_id not in audit[
        "changed_component_citations"
    ].get("coverage_decision:attribute:orders.status", [])
    assert audit["added_pairs"] == []
    with pytest.raises(Agent3PlanValidationError) as caught:
        _validate(acquired_a1, current, completed, outcomes)
    assert caught.value.code == "coverage_decision_evidence_unavailable"
    assert completed.partial_blueprint_proposal.coverage_decisions[
        0
    ].evidence_references == [raw]


@pytest.mark.parametrize("probe_first", [False, True, None])
def test_failed_probe_does_not_supply_acquired_summary_pair(acquired_a1, probe_first):
    current, plan, _ = coverage_revision(acquired_a1, probe_first=probe_first)
    outcome = copy.deepcopy(acquired_a1[6])
    outcome.execution.status = "failed"
    plan.summary_ids = [outcome.summary.summary_id]
    with pytest.raises(Agent3PlanValidationError) as caught:
        _validate(acquired_a1, current, plan, [outcome])
    assert caught.value.code == "revision_evidence_summary_pair_missing"
