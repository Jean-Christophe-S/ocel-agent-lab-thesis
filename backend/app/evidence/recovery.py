"""Rebase accepted saved work without resetting evidence limits or history."""

from app.agents.blueprint_delta import BlueprintDraft
from app.domain.models import ExtractionBlueprint, ProcessSelection
from app.evidence.agent1_loop import artifact_signature
from app.evidence.agent3_loop import _new_checkpoint
from app.evidence.models import (
    EvidenceLoopCheckpoint,
    EvidencePolicy,
    PartialBlueprintProposal,
)


def authenticated_fresh_child(
    parent, *, parent_run_id: str | None, run_id: str, controller_interrupted=False
) -> bool:
    """Bind an internal retry to the actual loaded parent, never a request flag."""
    return bool(
        parent is not None
        and parent_run_id
        and run_id != parent_run_id
        and parent.stage == "agent_3"
        and parent.loop_id == f"agent3-evidence-{parent_run_id}"
        and (
            (parent.status == "interrupted" and parent.stop_reason == "TimeoutError")
            or (
                controller_interrupted
                and parent.status == "stopped"
                and parent.stop_reason == "no_new_evidence"
            )
        )
    )


def _same_saved_blueprint(blueprint, selection, parent) -> bool:
    if parent is None or parent.blueprint_planning_envelope is None:
        return False
    draft = parent.blueprint_planning_envelope.partial_blueprint_proposal
    if draft is None:
        return False
    data = draft.model_dump(mode="json")
    if not data.get("extraction_scope"):
        data["extraction_scope"] = selection.selected_candidate.description
    return data == blueprint.model_dump(mode="json")


def saved_blueprint_plan(
    blueprint: ExtractionBlueprint,
    selection: ProcessSelection,
    parent: EvidenceLoopCheckpoint | None,
    *,
    controller_interrupted=False,
):
    if (
        parent is not None
        and (
            (parent.status == "running" and parent.stop_reason is None)
            or (parent.status == "interrupted" and parent.stop_reason == "TimeoutError")
            or (
                controller_interrupted
                and parent.status == "stopped"
                and parent.stop_reason == "no_new_evidence"
            )
        )
        and parent.blueprint_planning_envelope is not None
        and _same_saved_blueprint(blueprint, selection, parent)
    ):
        # A genuinely interrupted investigation has not approved a final plan.
        # Keep its unresolved obligations and component/provenance inventories.
        # The recovery entry point authenticates the orphan before using this.
        return parent.blueprint_planning_envelope.model_copy(
            deep=True,
            update={
                "input_artifact_signature": artifact_signature(selection),
                "evidence_needs": parent.pending_evidence_needs
                or parent.blueprint_planning_envelope.evidence_needs,
            },
        )
    return BlueprintDraft(
        partial_blueprint_proposal=PartialBlueprintProposal.from_blueprint(blueprint),
        evidence_needs=(
            parent.pending_evidence_needs
            or (
                parent.blueprint_planning_envelope.evidence_needs
                if parent.blueprint_planning_envelope
                else []
            )
        )
        if parent
        else [],
        finalize=True,
        rationale=(
            "Continue investigation from the accepted saved blueprint; "
            "preserve its mappings."
        ),
    ).to_envelope(artifact_signature(selection))


def rebase_evidence_checkpoint(
    parent: EvidenceLoopCheckpoint, plan, policy: EvidencePolicy, *, run_id: str
):
    if parent.policy_snapshot != policy:
        raise ValueError("Recovery cannot silently change the saved evidence policy.")
    child = _new_checkpoint(
        policy,
        plan,
        run_id=run_id,
        initial_budget_ledger=parent.budget_ledger.model_copy(deep=True),
    )
    for field in (
        "rounds",
        "invocations",
        "seen_request_signatures",
        "seen_result_digests",
        "decisions",
        "interpretations",
        "seen_decision_signatures",
        "seen_triples",
        "investigation_summary",
        "candidate_lineage",
        "blueprint_lineage",
    ):
        setattr(child, field, getattr(parent.model_copy(deep=True), field))
    if (
        parent.blueprint_planning_envelope is not None
        and plan.partial_blueprint_proposal
        == parent.blueprint_planning_envelope.partial_blueprint_proposal
    ):
        child.blueprint_evidence_manifest = (
            parent.blueprint_evidence_manifest.model_copy(deep=True)
            if parent.blueprint_evidence_manifest is not None
            else None
        )
    # Artifact/revision signatures start from the accepted correction; probe and
    # invocation history remains charged and auditable via the linked parent.
    return child
