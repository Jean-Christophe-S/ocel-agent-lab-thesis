"""Bounded additions, corrected patches and reviewed planning checkpoints."""

import json
from types import SimpleNamespace

import pytest
from test_context_contracts import inputs
from test_recovery_jobs import stopped_run

from app.agents import BlueprintAgent
from app.agents.blueprint_delta import BlueprintDelta, BlueprintDraft, merge_delta
from app.domain.models import RepairPlan
from app.evidence.models import CompactEvidenceBundle, PartialBlueprintProposal
from app.evidence.signatures import stable_signature
from app.llm.providers import MockProvider
from app.validation.blueprint_repair import apply_blueprint_repair_plan
from app.workflow.recovery import ReviewProposal, propose_review, review_blueprint
from app.workflow.runner import WorkflowConfigurationError
from app.workflow.schemas import RecoveryRequest


def envelope(blueprint):
    return BlueprintDraft(
        partial_blueprint_proposal=PartialBlueprintProposal.from_blueprint(blueprint),
        rationale="Saved source-grounded plan",
    ).to_envelope(stable_signature(blueprint))


def test_real_revision_parser_adds_deferred_event_and_relation():
    from app.validation.schema_evidence import build_schema_evidence_catalog

    schema, selection, full = inputs()
    missing = full.event_mappings[-1]
    relations = [
        m for m in full.event_to_object_mappings if m.event_type == missing.event_type
    ]
    partial = full.model_copy(
        deep=True,
        update={
            "event_mappings": [m for m in full.event_mappings if m != missing],
            "event_to_object_mappings": [
                m for m in full.event_to_object_mappings if m not in relations
            ],
            "attribute_mappings": [
                m
                for m in full.attribute_mappings
                if m.target_type != missing.event_type
            ],
        },
    )
    current = envelope(partial)
    delta = BlueprintDelta(
        additions=[
            {"kind": "event", "value": missing.model_dump(mode="json")},
            *[{"kind": "e2o", "value": m.model_dump(mode="json")} for m in relations],
        ],
        finalize=True,
        rationale="Add the event after examining source evidence",
    )
    provider = MockProvider(response=delta.model_dump_json())
    agent = BlueprintAgent(provider, execution_mode="llm")
    updated = agent.revise_evidence_plan(
        current,
        CompactEvidenceBundle(
            bundle_id="test",
            stage="agent_3",
            round_number=1,
            items=[],
            selection_digest=stable_signature(current),
        ),
        schema,
        build_schema_evidence_catalog(schema),
        selection,
        input_artifact_signature=stable_signature(current),
        round_number=1,
    )
    assert updated.executable_blueprint is not None
    assert missing in updated.executable_blueprint.event_mappings
    assert all(
        m in updated.executable_blueprint.event_to_object_mappings for m in relations
    )
    assert "event:" + missing.event_type in updated.revised_component_keys
    assert provider.requests
    assert current.partial_blueprint_proposal.event_mappings == partial.event_mappings


def test_explicit_remove_and_readd_preserves_unaffected_components():
    _, _, blueprint = inputs()
    current = envelope(blueprint)
    old = blueprint.attribute_mappings[0]
    key = f"attribute:{old.target_scope}:{old.target_type}:{old.attribute_name}"
    changed = old.model_dump(mode="json")
    changed["attribute_name"] = "reviewed_name"
    delta = BlueprintDelta(
        removals=[{"component_key": key, "reason": "Correct misleading name"}],
        additions=[{"kind": "attribute", "value": changed}],
        finalize=True,
        rationale="One atomic edit",
    )
    updated = merge_delta(current, delta, stable_signature(current))
    assert (
        updated.executable_blueprint.attribute_mappings[-1].attribute_name
        == "reviewed_name"
    )
    assert updated.executable_blueprint.event_mappings == blueprint.event_mappings
    assert key in updated.revised_component_keys
    with pytest.raises(ValueError, match="scope"):
        merge_delta(
            current,
            BlueprintDelta(
                removals=[{"component_key": "scope", "reason": "Not allowed"}],
                rationale="Bad edit",
            ),
            stable_signature(current),
        )


def test_component_patch_rejects_stale_signature_and_dangling_reference():
    _, _, blueprint = inputs()
    operation = {
        "operation": "revise_blueprint_components",
        "before_signature": "sha256:" + "0" * 64,
        "evidence_ids": ["column:orders.order_id"],
        "reason": "Test invalid patch",
        "removals": [
            {
                "component_key": "object:" + blueprint.object_mappings[0].object_type,
                "reason": "Would leave dangling relations",
            }
        ],
    }
    plan = RepairPlan(
        target_artifact="extraction_blueprint", reason="Test", operations=[operation]
    )
    with pytest.raises(ValueError, match="signature|Stale|stale"):
        apply_blueprint_repair_plan(blueprint, plan)
    operation["before_signature"] = stable_signature(blueprint.model_dump(mode="json"))
    plan = RepairPlan(
        target_artifact="extraction_blueprint", reason="Test", operations=[operation]
    )
    with pytest.raises(ValueError):
        apply_blueprint_repair_plan(blueprint, plan)


def test_reviewed_partial_plan_reuses_saved_work_and_exports(tmp_path, monkeypatch):
    runner, parent = stopped_run(tmp_path)
    saved = parent.extraction_blueprint
    parent.agent_3_evidence_checkpoint = {
        "blueprint_planning_envelope": envelope(saved).model_dump(mode="json")
    }
    parent.extraction_blueprint = None
    parent.status = "waiting_for_review"
    parent.current_step = "agent_3_evidence"
    path = tmp_path / "runs/parent/workflow_state.json"
    parent.to_json_file(path)
    original = path.read_bytes()
    assert review_blueprint(parent) is not None
    with pytest.raises(WorkflowConfigurationError, match="reviewed correction"):
        runner.recover_run("parent", RecoveryRequest(acknowledge_new_attempt=True))
    old = saved.event_mappings[0]
    revised = old.model_dump(mode="json")
    revised["description"] = "Source semantics explicitly confirmed in human review"
    monkeypatch.setattr(
        runner, "_create_agent_3_llm_provider", lambda *_: MockProvider()
    )

    def review(agent, payload, *_args, **_kwargs):
        agent.last_trace = SimpleNamespace(model_dump=lambda **_: {"fixture": True})
        assert payload["current_components"]
        return ReviewProposal(
            explanation="Confirmed source mapping",
            component_patch={
                "replacements": [
                    {"component_key": "event:" + old.event_type, "value": revised}
                ]
            },
            evidence_ids=[
                next(
                    x
                    for x in payload["allowed_evidence_ids"]
                    if x.startswith("human-feedback:")
                )
            ],
        )

    monkeypatch.setattr(
        "app.workflow.recovery.ReviewAgent._request_structured_output", review
    )
    proposal = propose_review(runner, "parent", "I confirm the saved event mapping.")
    monkeypatch.setattr(
        "app.agents.BlueprintAgent.run",
        lambda *a, **k: pytest.fail("Must not regenerate the saved draft"),
    )
    child = runner.recover_run(
        "parent",
        RecoveryRequest(
            acknowledge_new_attempt=True, proposal_id=proposal["proposal_id"]
        ),
    )
    assert child.status == "completed", child.failure_reason
    assert child.human_reviewed
    assert path.read_bytes() == original
    assert (tmp_path / "runs" / child.run_id / "ocel/ocel2.sqlite").is_file()
    audit = json.loads((tmp_path / "runs" / child.run_id / "recovery.json").read_text())
    assert audit["checkpoint"] == "blueprint"


def test_review_cannot_promote_unchanged_partial_draft(tmp_path):
    from app.workflow.recovery import validate_review_change

    _, parent = stopped_run(tmp_path)
    plan = RepairPlan(
        target_artifact="extraction_blueprint", reason="No fix", operations=[]
    )
    with pytest.raises(WorkflowConfigurationError, match="concrete correction"):
        validate_review_change(
            parent, parent.extraction_blueprint, parent.extraction_blueprint, plan
        )


@pytest.mark.parametrize("invalid", ["evidence", "table", "role"])
def test_broader_authority_preserves_source_scope_and_relation_guards(invalid):
    from app.validation.hybrid_blueprint_repair import (
        validate_and_apply_hybrid_blueprint_plan,
    )

    schema, selection, blueprint = inputs()
    mapping = blueprint.event_to_object_mappings[0]
    value = mapping.model_dump(mode="json")
    value["qualifier"] = "A readable label is not a registered role"
    operation = {
        "operation": "revise_blueprint_components",
        "before_signature": stable_signature(blueprint.model_dump(mode="json")),
        "evidence_ids": ["column:orders.order_id"],
        "reason": "Guard regression",
        "replacements": [
            {
                "component_key": f"e2o:{mapping.event_type}:{mapping.object_type}",
                "value": value,
            }
        ],
    }
    expected = "object-role"
    if invalid == "evidence":
        operation["evidence_ids"] = ["invented-proof"]
        expected = "unknown source evidence"
    elif invalid == "table":
        obj = blueprint.object_mappings[0]
        operation["replacements"] = [
            {
                "component_key": "object:" + obj.object_type,
                "value": {
                    **obj.model_dump(mode="json"),
                    "source_table": "not_selected",
                },
            }
        ]
        expected = "selected process scope"
    plan = RepairPlan(
        target_artifact="extraction_blueprint", reason="Test", operations=[operation]
    )
    with pytest.raises(ValueError, match=expected):
        validate_and_apply_hybrid_blueprint_plan(schema, selection, blueprint, [], plan)


def test_partial_recovery_is_rejected_before_enqueuing_a_job(tmp_path, monkeypatch):
    import importlib

    from fastapi import HTTPException

    router = importlib.import_module("app.workflow.router")
    runner, parent = stopped_run(tmp_path)
    parent.agent_3_evidence_checkpoint = {
        "blueprint_planning_envelope": envelope(parent.extraction_blueprint).model_dump(
            mode="json"
        )
    }
    parent.extraction_blueprint = None
    parent.to_json_file(tmp_path / "runs/parent/workflow_state.json")
    monkeypatch.setattr(router, "runner", runner)
    monkeypatch.setattr(
        "app.workflow.jobs.jobs.submit",
        lambda *a, **k: pytest.fail("Must reject before enqueue"),
    )
    with pytest.raises(HTTPException) as error:
        router.recover_workflow_run(
            "parent", RecoveryRequest(acknowledge_new_attempt=True)
        )
    assert error.value.status_code == 409
    assert "reviewed correction" in error.value.detail


def test_identity_and_coverage_components_survive_planning_and_atomic_edits():
    _, _, blueprint = inputs()
    # Contract fixture only, not a claim that these source activities are duplicates.
    types = [m.event_type for m in blueprint.event_mappings[:2]]
    rule = {
        "canonical_event_type": types[0],
        "event_types": types,
        "identity_attributes": ["source_id"],
        "context_object_types": [blueprint.object_mappings[0].object_type],
        "evidence_references": ["column:orders.order_id"],
        "rationale": "Fixture",
    }
    decision = {
        "item_id": "source:fixture",
        "disposition": "unresolved",
        "evidence_references": ["column:orders.order_id"],
        "rationale": "Needs source confirmation",
    }
    current = envelope(blueprint)
    updated = merge_delta(
        current,
        BlueprintDelta(
            additions=[
                {"kind": "identity_rule", "value": rule},
                {"kind": "coverage_decision", "value": decision},
            ],
            finalize=True,
            rationale="Complete metadata contract",
        ),
        stable_signature(current),
    ).executable_blueprint
    assert updated.event_identity_rules[0].canonical_event_type == types[0]
    assert envelope(updated).partial_blueprint_proposal.coverage_decisions
    patch = RepairPlan(
        target_artifact="extraction_blueprint",
        reason="Keep metadata",
        operations=[
            {
                "operation": "revise_blueprint_components",
                "before_signature": stable_signature(updated.model_dump(mode="json")),
                "evidence_ids": ["column:orders.order_id"],
                "reason": "Add annotation",
                "additions": [{"kind": "uncertainty", "value": "Review pending"}],
            }
        ],
    )
    repaired, _ = apply_blueprint_repair_plan(updated, patch)
    assert repaired.event_identity_rules == updated.event_identity_rules
    assert repaired.coverage_decisions == updated.coverage_decisions
