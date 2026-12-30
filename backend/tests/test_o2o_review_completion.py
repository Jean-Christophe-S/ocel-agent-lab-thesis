from types import SimpleNamespace

import pytest
from test_agent3_evidence_loop import (
    _coordinator,
    _executable,
    _need,
    _partial,
    _policy,
)
from test_agent3_evidence_loop import (
    agent3_evidence_fixture as agent3_evidence_fixture,
)
from test_o2o_binding_revisit import _complete
from test_o2o_planning_review import _fixture

from app.evidence.agent1_loop import artifact_signature
from app.evidence.agent3_loop import (
    _o2o_review_binding_history,
    _o2o_review_needs,
)
from app.evidence.budget import EvidenceBudgetTracker
from app.evidence.models import (
    BlueprintPlanningEnvelope,
    EvidenceLoopCheckpoint,
    EvidenceQuestionType,
    EvidenceStage,
    PartialBlueprintProposal,
)
from app.evidence.signatures import evidence_request_signature


@pytest.mark.parametrize("status", ["executing", "stopped", "interrupted", "completed"])
def test_queued_o2o_batch_without_provider_or_decision_does_not_consume_review(status):
    schema, proposal, selection = _fixture()
    checkpoint = SimpleNamespace(rounds=[], investigation_summary={}, invocations=[])
    first = _o2o_review_needs(schema, proposal, selection, checkpoint)[0]
    _complete(checkpoint, schema, proposal, selection, first, ordinary_id="ordinary")
    queued = checkpoint.rounds[0]
    queued.status = status
    queued.round_number = 1
    queued.decision_ids = []
    assert not _o2o_review_binding_history(checkpoint)
    retry = _o2o_review_needs(schema, proposal, selection, checkpoint)[0]
    assert retry.decision_item_ids == first.decision_item_ids
    assert retry.need_id == first.need_id


@pytest.mark.parametrize("provider_status", ["in_flight", "failed", "completed"])
def test_provider_attempt_and_unknown_outcome_are_never_repeated_for_same_binding(
    provider_status,
):
    schema, proposal, selection = _fixture()
    checkpoint = SimpleNamespace(rounds=[], investigation_summary={}, invocations=[])
    first = _o2o_review_needs(schema, proposal, selection, checkpoint)[0]
    _complete(checkpoint, schema, proposal, selection, first, ordinary_id="ordinary")
    queued = checkpoint.rounds[0]
    queued.status = "interrupted"
    queued.round_number = 1
    queued.decision_ids = []
    checkpoint.invocations.append(
        SimpleNamespace(
            kind="provider",
            round_number=1,
            status=provider_status,
        )
    )
    assert set(_o2o_review_binding_history(checkpoint)) == set(first.decision_item_ids)
    assert _o2o_review_needs(schema, proposal, selection, checkpoint) == []


def test_received_mock_decision_counts_without_provider_invocation():
    schema, proposal, selection = _fixture()
    checkpoint = SimpleNamespace(rounds=[], investigation_summary={}, invocations=[])
    first = _o2o_review_needs(schema, proposal, selection, checkpoint)[0]
    _complete(checkpoint, schema, proposal, selection, first)
    queued = checkpoint.rounds[0]
    queued.status = "completed"
    queued.round_number = 1
    queued.decision_ids = ["received-decision"]
    assert _o2o_review_needs(schema, proposal, selection, checkpoint) == []


def test_llm_mode_consumed_blocking_need_is_preserved_before_optional_work(
    agent3_evidence_fixture,
    tmp_path,
):
    manager, source, schema, catalog, selection = agent3_evidence_fixture
    coordinator = _coordinator(manager, source, tmp_path)
    policy = _policy()
    # This authored blocker is not derivable from structural/event coverage:
    # the complete draft already maps the candidate's event and object.
    need = _need(EvidenceQuestionType.TOP_VALUES).model_copy(
        update={
            "need_id": "explicit-source-state-proof",
            "question": "Which source states justify this recorded occurrence?",
        }
    )
    proposal = PartialBlueprintProposal.from_blueprint(_executable(_partial()))
    plan = BlueprintPlanningEnvelope(
        plan_id="blocked-complete-draft",
        input_artifact_signature=artifact_signature(selection),
        partial_blueprint_proposal=proposal,
        evidence_needs=[need],
        rationale="The source-state question is still blocking despite a full draft.",
    )
    checkpoint = EvidenceLoopCheckpoint(
        loop_id="blocking-llm-mode",
        stage=EvidenceStage.AGENT_3,
        policy_snapshot=policy,
        budget_ledger=EvidenceBudgetTracker(policy).snapshot(),
    )
    request_plan = coordinator.profiler.plan_tier2(
        need=need,
        catalog=catalog,
        run_id="blocked-llm-mode",
        dataset_id="blueprint_fixture",
        dataset_hash=manager.source_provenance("blueprint_fixture").sha256,
        policy=policy,
    )
    checkpoint.seen_request_signatures = [
        evidence_request_signature(r) for r in request_plan.requests
    ]
    updated = coordinator._coverage_plan(
        plan,
        schema,
        catalog,
        selection,
        checkpoint,
        policy,
        SimpleNamespace(execution_mode="llm"),
        "blocked-llm-mode",
        "blueprint_fixture",
        manager.source_provenance("blueprint_fixture").sha256,
    )
    blockers = [n for n in updated.evidence_needs if n.blocking]
    assert [n.need_id for n in blockers] == [need.need_id]
    assert blockers[0].requesting_component == "source_coverage_decision"
    assert updated.executable_blueprint is None
    assert not any(
        n.requesting_component == "blueprint_finalization"
        for n in updated.evidence_needs
    )
    assert checkpoint.budget_ledger.consumed.queries == 0
    assert checkpoint.budget_ledger.consumed.provider_calls == 0
