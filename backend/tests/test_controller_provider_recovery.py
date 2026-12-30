from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from test_agent3_evidence_loop import agent3_evidence_fixture as agent3_evidence_fixture
from test_interrupted_planning_recovery import provider_timeout

from app.evidence.models import (
    EvidenceInvocationRecord,
    EvidenceLoopCheckpoint,
    EvidenceRound,
)
from app.evidence.recovery import rebase_evidence_checkpoint
from app.workflow.recovery import (
    controller_interrupted_checkpoint,
    validate_planning_recovery,
)
from app.workflow.schemas import RecoveryRequest


def controller_pair(selection, monkeypatch):
    original = provider_timeout(selection)
    original.dataset_provenance = SimpleNamespace(sha256="sha256:" + "a" * 64)
    original.recovery_depth = 0
    old = EvidenceLoopCheckpoint.model_validate(original.agent_3_evidence_checkpoint)
    current = rebase_evidence_checkpoint(
        old, old.blueprint_planning_envelope, old.policy_snapshot, run_id="latest"
    )
    current.status = "stopped"
    current.stop_reason = "no_new_evidence"
    current.rounds.append(
        EvidenceRound(
            round_id="controller-round",
            stage="agent_3",
            round_number=2,
            status="completed",
            completed_at=datetime.now(UTC),
            stop_reason="no_new_evidence",
            request_ids=["controller-request"],
            evidence_ids=["controller-evidence"],
            policy_snapshot=current.policy_snapshot,
            budget_ledger=current.budget_ledger,
        )
    )
    current.invocations.append(
        EvidenceInvocationRecord(
            invocation_id="controller-probe",
            kind="probe",
            request_id="controller-request",
            evidence_id="controller-evidence",
            round_number=2,
            signature="sha256:" + "b" * 64,
            status="completed",
            completed_at=datetime.now(UTC),
        )
    )
    current.budget_ledger.consumed.queries += 1
    latest = SimpleNamespace(
        run_id="latest",
        status="waiting_for_review",
        recovery_depth=1,
        recovery_parent_run_id="parent",
        process_selection=selection,
        dataset_provenance=original.dataset_provenance,
        agent_3_evidence_checkpoint=current.model_dump(mode="json"),
        extraction_blueprint=None,
    )
    latest.schema_context = SimpleNamespace(model_copy=lambda **kwargs: None)
    latest.dataset_id = "fixture"
    import app.evidence.registry as registry
    import app.evidence.signatures as signatures

    monkeypatch.setattr(
        registry,
        "completed_probe_outcomes",
        lambda *a, **kw: [
            (
                SimpleNamespace(request_id="controller-request"),
                SimpleNamespace(
                    summary=SimpleNamespace(evidence_id="controller-evidence")
                ),
            )
        ],
    )
    monkeypatch.setattr(
        signatures, "evidence_request_signature", lambda request: "sha256:" + "b" * 64
    )
    runner = SimpleNamespace(
        _run_dir=lambda run_id: __import__("pathlib").Path("unused"),
        get_run=lambda rid: original if rid == "parent" else None,
    )
    return runner, original, latest


def test_controller_only_stop_authenticates_latest_charged_parent(
    agent3_evidence_fixture,
    monkeypatch,
):
    runner, original, latest = controller_pair(agent3_evidence_fixture[-1], monkeypatch)
    cp = controller_interrupted_checkpoint(runner, latest)
    assert cp is not None
    validate_planning_recovery(
        latest,
        RecoveryRequest(acknowledge_new_attempt=True),
        controller_interrupted=True,
    )
    assert cp.budget_ledger.consumed.queries == 1


@pytest.mark.parametrize(
    "mutation",
    [
        "depth3",
        "unrelated_stop",
        "provider_success",
        "later_provider",
        "changed_plan",
        "changed_pending",
        "budget_stop",
        "lost_charge",
        "wrong_loop",
        "wrong_source",
        "policy",
        "changed_envelope",
        "wrong_probe_round",
        "missing_probe_proof",
        "money_reduced",
    ],
)
def test_controller_only_gate_rejects_unrelated_or_changed_state(
    agent3_evidence_fixture, mutation, monkeypatch
):
    runner, original, latest = controller_pair(agent3_evidence_fixture[-1], monkeypatch)
    cp = EvidenceLoopCheckpoint.model_validate(latest.agent_3_evidence_checkpoint)
    if mutation == "depth3":
        latest.recovery_depth = 2
    elif mutation == "unrelated_stop":
        cp.stop_reason = "budget_exhausted"
    elif mutation == "provider_success":
        original.agent_3_evidence_checkpoint["invocations"][-1]["status"] = "completed"
    elif mutation == "later_provider":
        cp.invocations[-1].kind = "provider"
    elif mutation == "changed_plan":
        cp.blueprint_planning_envelope.partial_blueprint_proposal.extraction_scope = (
            "Modified plan"
        )
    elif mutation == "changed_pending":
        cp.pending_evidence_needs = list(cp.blueprint_planning_envelope.evidence_needs)
    elif mutation == "budget_stop":
        cp.budget_ledger.stop_reason = "hard_max_queries"
    elif mutation == "lost_charge":
        original.agent_3_evidence_checkpoint["budget_ledger"]["consumed"]["queries"] = 2
    elif mutation == "wrong_loop":
        cp.loop_id = "wrong"
    elif mutation == "wrong_source":
        latest.dataset_provenance = {"source": "changed"}
    elif mutation == "policy":
        cp.policy_snapshot.max_rounds_per_stage = 1
    elif mutation == "changed_envelope":
        cp.blueprint_planning_envelope.rationale = "Altered semantic context"
    elif mutation == "wrong_probe_round":
        cp.invocations[-1].round_number = 3
    elif mutation == "missing_probe_proof":
        import app.evidence.registry as registry

        monkeypatch.setattr(registry, "completed_probe_outcomes", lambda *a, **kw: [])
    elif mutation == "money_reduced":
        original.agent_3_evidence_checkpoint["budget_ledger"]["provider_actual_usd"] = (
            1.0
        )
    latest.agent_3_evidence_checkpoint = cp.model_dump(mode="json")
    assert controller_interrupted_checkpoint(runner, latest) is None
