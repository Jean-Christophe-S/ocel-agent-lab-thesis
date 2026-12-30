"""Citation bookkeeping may be completed only from verified saved source probes."""

import json
import shutil
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from test_agent3_evidence_loop import (
    _coordinator,
    _final_revision,
    _initial_plan,
    _policy,
    _ScriptedBlueprintAgent,
)
from test_agent3_evidence_loop import (
    agent3_evidence_fixture as blueprint_source_fixture,
)
from test_prior_stage_evidence import acquired_a1 as acquired_source_fixture

from app.domain.models import AttributeMapping, CoverageDecision
from app.evidence.agent1_loop import artifact_signature
from app.evidence.agent3_loop import (
    Agent3EvidenceCoordinator,
    Agent3PlanValidationError,
    _complete_verified_summary_links,
    _new_checkpoint,
)
from app.evidence.budget import EvidenceBudgetTracker
from app.evidence.models import (
    EvidenceAccessScope,
    EvidencePolicy,
    EvidenceRound,
    EvidenceStage,
)
from app.evidence.service import EvidenceProbeService
from app.evidence.sql_sandbox import EvidenceSQLSandbox
from app.evidence.store import EvidenceStore
from app.validation.schema_evidence import build_schema_evidence_catalog
from app.workflow.runner import _agent3_planning_review_reason


@pytest.fixture
def acquired_a1(tmp_path):
    return acquired_source_fixture.__wrapped__(tmp_path)


@pytest.fixture
def agent3_evidence_fixture(tmp_path):
    return blueprint_source_fixture.__wrapped__(tmp_path)


def _revision(fixture, *, evidence_ids=None, summary_ids=None):
    _, _, _, selection, _, _, outcome, _ = fixture
    current = _initial_plan(selection)
    plan = _final_revision(
        current,
        SimpleNamespace(items=[outcome.summary]),
        artifact_signature(current),
        1,
    )
    return current, plan.model_copy(
        update={
            "evidence_ids": evidence_ids or [outcome.summary.evidence_id],
            "summary_ids": summary_ids or [],
        }
    )


def _complete(
    fixture, plan, *, previous=None, run=None, selection=None, source_hash=None
):
    _, _, schema, original_selection, original_run, request, _, _ = fixture
    return _complete_verified_summary_links(
        plan,
        run or original_run,
        previous=previous,
        schema=schema,
        process_selection=selection or original_selection,
        dataset_id=request.dataset_id,
        dataset_hash=source_hash or request.dataset_hash,
    )


def _with_nested_citation(plan, evidence_id):
    plan = plan.model_copy(deep=True)
    mapping = AttributeMapping(
        attribute_name="status",
        target_scope="event",
        target_type="Order Occurred",
        source_expression="orders.status",
        semantic_role="state",
        temporal_behavior="event_specific",
        scope_rationale="Observed source field; no business interpretation inferred.",
        evidence_references=[evidence_id],
    )
    plan.partial_blueprint_proposal.attribute_mappings = [mapping]
    plan.executable_blueprint.attribute_mappings = [mapping]
    key = "attribute:event:Order Occurred:status"
    if key not in plan.revised_component_keys:
        plan.revised_component_keys.append(key)
    plan.evidence_ids = []
    plan.summary_ids = []
    return plan


def _validate(fixture, current, plan, outcomes):
    _, _, schema, selection, _, _, _, _ = fixture
    Agent3EvidenceCoordinator._validate_plan(
        plan,
        expected_input_signature=artifact_signature(current),
        previous=current,
        schema=schema,
        catalog=build_schema_evidence_catalog(schema),
        process_selection=selection,
        outcomes=outcomes,
    )


def test_completes_only_cited_a1_pair_without_changing_artifact_semantics(acquired_a1):
    _, source, _, _, _, request, outcome, all_pairs = acquired_a1
    current, plan = _revision(acquired_a1)
    before = source.read_bytes()
    completed, outcomes, audit = _complete(acquired_a1, plan)
    _validate(acquired_a1, current, completed, outcomes)
    assert completed.summary_ids == [outcome.summary.summary_id]
    assert len(all_pairs) > len(outcomes) == 1  # No unrelated bundle default.
    original_payload = plan.model_dump(mode="json")
    completed_payload = completed.model_dump(mode="json")
    original_payload.pop("summary_ids")
    completed_payload.pop("summary_ids")
    assert completed_payload == original_payload
    assert plan.summary_ids == []  # Original provider result remains unchanged.
    assert audit["original_summary_ids"] == []
    assert audit["completed_summary_ids"] == completed.summary_ids
    assert audit["added_pairs"][0]["source_run_id"] == request.run_id
    assert audit["added_pairs"][0]["evidence_id"] == outcome.summary.evidence_id
    assert audit["semantic_changes"] is False
    assert source.read_bytes() == before
    second, _, audit_again = _complete(acquired_a1, completed)
    assert second is completed
    assert audit_again["status"] == "unchanged"
    assert audit_again["added_pairs"] == []


def test_loop_completes_missing_current_a3_links_and_saves_audit(
    agent3_evidence_fixture, tmp_path
):
    manager, source, schema, catalog, selection = agent3_evidence_fixture
    original_results = []

    def omit_summaries(current, bundle, signature, round_number):
        plan = _final_revision(current, bundle, signature, round_number)
        plan.summary_ids = []
        original_results.append(plan)
        return plan

    run = tmp_path / "runs" / "native-a3-completion"
    result = _coordinator(manager, source, tmp_path).run(
        schema=schema,
        catalog=catalog,
        process_selection=selection,
        initial_plan=_initial_plan(selection),
        agent=_ScriptedBlueprintAgent(omit_summaries),
        policy=_policy(),
        run_id=run.name,
        dataset_id="blueprint_fixture",
        dataset_hash=manager.source_provenance("blueprint_fixture").sha256,
        run_directory=run,
    )
    assert result.executable_blueprint is not None
    assert result.planning_envelope.summary_ids
    assert all(plan.summary_ids == [] for plan in original_results)
    audit = json.loads(
        (run / "evidence/agent_3/round_01/provenance_completion.json").read_text(
            encoding="utf-8"
        )
    )
    assert audit["status"] == "completed"
    assert all(pair["stage"] == "agent_3" for pair in audit["added_pairs"])
    assert audit["completed_summary_ids"] == result.planning_envelope.summary_ids


def test_changed_nested_citation_closes_empty_envelope_without_mutating_reply(
    acquired_a1,
):
    _, source, _, _, _, _, outcome, _ = acquired_a1
    current, plan = _revision(acquired_a1)
    plan = _with_nested_citation(plan, outcome.summary.evidence_id)
    original = plan.model_dump(mode="json")
    source_before = source.read_bytes()
    completed, outcomes, audit = _complete(acquired_a1, plan, previous=current)
    _validate(acquired_a1, current, completed, outcomes)
    assert completed.evidence_ids == [outcome.summary.evidence_id]
    assert completed.summary_ids == [outcome.summary.summary_id]
    assert audit["method"] == "verified_raw_summary_pair@2"
    assert audit["changed_component_citations"] == {
        "attribute:event:Order Occurred:status": [outcome.summary.evidence_id]
    }
    assert audit["original_evidence_ids"] == audit["original_summary_ids"] == []
    assert completed.partial_blueprint_proposal == plan.partial_blueprint_proposal
    assert completed.executable_blueprint == plan.executable_blueprint
    assert plan.model_dump(mode="json") == original
    assert source.read_bytes() == source_before


def test_raw_only_nested_metadata_completion_keeps_exact_pair_audit(acquired_a1):
    _, _, _, _, _, request, outcome, _ = acquired_a1
    current, plan = _revision(acquired_a1)
    plan = _with_nested_citation(plan, outcome.summary.evidence_id)
    plan.summary_ids = [outcome.summary.summary_id]
    completed, outcomes, audit = _complete(acquired_a1, plan, previous=current)
    _validate(acquired_a1, current, completed, outcomes)
    assert completed.summary_ids == plan.summary_ids
    assert audit["added_pairs"][0]["source_run_id"] == request.run_id
    assert audit["added_pairs"][0]["added_evidence_id"] is True
    assert audit["added_pairs"][0]["added_summary_id"] is False


def test_loop_closes_nested_only_current_probe_and_keeps_provider_reply(
    agent3_evidence_fixture, tmp_path
):
    manager, source, schema, catalog, selection = agent3_evidence_fixture
    original_results = []

    def nested_only(current, bundle, signature, round_number):
        plan = _with_nested_citation(
            _final_revision(current, bundle, signature, round_number),
            bundle.items[0].evidence_id,
        )
        original_results.append(plan.model_dump(mode="json"))
        return plan

    run = tmp_path / "runs" / "nested-only-completion"
    result = _coordinator(manager, source, tmp_path).run(
        schema=schema,
        catalog=catalog,
        process_selection=selection,
        initial_plan=_initial_plan(selection),
        agent=_ScriptedBlueprintAgent(nested_only),
        policy=_policy(),
        run_id=run.name,
        dataset_id="blueprint_fixture",
        dataset_hash=manager.source_provenance("blueprint_fixture").sha256,
        run_directory=run,
    )
    assert result.executable_blueprint is not None
    assert result.checkpoint.budget_ledger.consumed.queries == 1
    assert all(
        reply["evidence_ids"] == reply["summary_ids"] == []
        for reply in original_results
    )
    audit = json.loads(
        (run / "evidence/agent_3/round_01/provenance_completion.json").read_text()
    )
    assert audit["changed_component_citations"]
    assert audit["semantic_changes"] is False


def test_unchanged_nested_fields_do_not_select_saved_proofs(acquired_a1):
    _, _, _, _, _, _, outcome, _ = acquired_a1
    current, plan = _revision(acquired_a1)
    plan = _with_nested_citation(plan, outcome.summary.evidence_id)
    current.partial_blueprint_proposal.attribute_mappings = (
        plan.partial_blueprint_proposal.attribute_mappings
    )
    plan.input_artifact_signature = artifact_signature(current)
    plan.preserved_component_keys.append("attribute:event:Order Occurred:status")
    plan.revised_component_keys.remove("attribute:event:Order Occurred:status")
    completed, outcomes, audit = _complete(acquired_a1, plan, previous=current)
    assert completed is plan
    assert outcomes == []
    assert audit["changed_component_citations"] == {}
    with pytest.raises(Agent3PlanValidationError) as error:
        _validate(acquired_a1, current, completed, outcomes)
    assert error.value.code == "revision_evidence_links_missing"


def test_duplicate_components_during_closure_still_save_review_state(
    agent3_evidence_fixture, tmp_path
):
    manager, source, schema, catalog, selection = agent3_evidence_fixture

    def duplicate(current, bundle, signature, round_number):
        plan = _final_revision(current, bundle, signature, round_number)
        partial = plan.partial_blueprint_proposal.model_copy(
            update={
                "object_mappings": plan.partial_blueprint_proposal.object_mappings * 2
            }
        )
        return plan.model_copy(
            update={"partial_blueprint_proposal": partial, "executable_blueprint": None}
        )

    run = tmp_path / "runs" / "duplicate-component-review"
    result = _coordinator(manager, source, tmp_path).run(
        schema=schema,
        catalog=catalog,
        process_selection=selection,
        initial_plan=_initial_plan(selection),
        agent=_ScriptedBlueprintAgent(duplicate),
        policy=_policy(),
        run_id=run.name,
        dataset_id="blueprint_fixture",
        dataset_hash=manager.source_provenance("blueprint_fixture").sha256,
        run_directory=run,
    )
    assert result.executable_blueprint is None
    assert result.checkpoint.stop_reason == "invalid_blueprint_revision"
    assert result.checkpoint.rounds[-1].status == "stopped"
    diagnostic = json.loads(
        (run / "evidence/agent_3/round_01/revision_validation.json").read_text()
    )
    assert diagnostic["accepted"] is False
    assert "component key is not unique" in diagnostic["message"]


def test_unchanged_unknown_coverage_citation_stays_rejected(acquired_a1):
    current, plan = _revision(acquired_a1, evidence_ids=["column:orders.occurred_at"])
    decision = CoverageDecision(
        item_id="attribute:orders.status",
        disposition="unresolved",
        evidence_references=["evidence-" + "f" * 24],
        rationale="This citation is unavailable, even in an unchanged component.",
    )
    current.partial_blueprint_proposal.coverage_decisions = [decision]
    plan.partial_blueprint_proposal.coverage_decisions = [decision]
    plan.executable_blueprint.coverage_decisions = [decision]
    plan.preserved_component_keys.append("coverage_decision:attribute:orders.status")
    plan.input_artifact_signature = artifact_signature(current)
    completed, outcomes, audit = _complete(acquired_a1, plan, previous=current)
    assert completed is plan
    assert audit["changed_component_citations"] == {}
    with pytest.raises(Agent3PlanValidationError) as error:
        _validate(acquired_a1, current, completed, outcomes)
    assert error.value.code == "coverage_decision_evidence_unavailable"


@pytest.mark.parametrize(
    "case", ["unknown_key", "undeclared_change", "preserved_change"]
)
def test_nested_completion_does_not_override_component_accounting(acquired_a1, case):
    _, _, _, _, _, _, outcome, _ = acquired_a1
    current, plan = _revision(acquired_a1)
    plan = _with_nested_citation(plan, outcome.summary.evidence_id)
    key = "attribute:event:Order Occurred:status"
    if case == "unknown_key":
        plan.revised_component_keys.append("attribute:event:Order Occurred:absent")
    else:
        plan.revised_component_keys.remove(key)
        if case == "preserved_change":
            plan.preserved_component_keys.append(key)
    completed, outcomes, audit = _complete(acquired_a1, plan, previous=current)
    if case != "unknown_key":
        assert audit["changed_component_citations"] == {}
    with pytest.raises(Agent3PlanValidationError) as error:
        _validate(acquired_a1, current, completed, outcomes)
    assert error.value.code == (
        "unknown_component_key"
        if case == "unknown_key"
        else "undeclared_component_change"
    )


def test_free_text_raw_id_does_not_create_a_citation(acquired_a1):
    _, _, _, _, _, _, outcome, _ = acquired_a1
    current, plan = _revision(acquired_a1)
    plan.evidence_ids = []
    plan.rationale = f"Free text mentions {outcome.summary.evidence_id}."
    completed, outcomes, audit = _complete(acquired_a1, plan, previous=current)
    assert completed is plan
    assert outcomes == []
    assert audit["changed_component_citations"] == {}
    with pytest.raises(Agent3PlanValidationError) as error:
        _validate(acquired_a1, current, completed, outcomes)
    assert error.value.code == "revision_evidence_links_missing"


def _save_other_stage(fixture, tmp_path, stage):
    manager, source, schema, _, run, request, _, _ = fixture
    policy = EvidencePolicy(enabled=True)
    staged_request = request.model_copy(
        update={
            "stage": stage,
            "request_id": "separately-acquired-stage",
            "access_scope": EvidenceAccessScope(run_id=run.name),
        }
    )
    outcome = EvidenceProbeService(
        datasets=manager,
        sandbox=EvidenceSQLSandbox([source.parent]),
        store=EvidenceStore(tmp_path / "other-stage-cache"),
    ).execute(
        staged_request,
        schema=schema,
        policy=policy,
        budget=EvidenceBudgetTracker(policy),
        run_directory=run,
    )
    return outcome


@pytest.mark.parametrize("nested", [False, True])
def test_prior_a3_and_hash_matching_linked_source_pairs_remain_usable(
    acquired_a1, tmp_path, nested
):
    _, _, _, _, parent, request, _, _ = acquired_a1
    outcome = _save_other_stage(acquired_a1, tmp_path, EvidenceStage.AGENT_3)
    current, plan = _revision(acquired_a1, evidence_ids=[outcome.summary.evidence_id])
    if nested:
        plan = _with_nested_citation(plan, outcome.summary.evidence_id)
    # No round/checkpoint string is needed; the saved completed probe is proof.
    complete, outcomes, _ = _complete(acquired_a1, plan, previous=current)
    _validate(acquired_a1, current, complete, outcomes)
    child = parent.parent / "linked-recovery"
    child.mkdir()
    (parent / "metadata.json").write_text(
        json.dumps(
            {
                "run_id": parent.name,
                "dataset_id": request.dataset_id,
                "dataset_provenance": {"sha256": request.dataset_hash},
            }
        ),
        encoding="utf-8",
    )
    (child / "metadata.json").write_text("{}", encoding="utf-8")
    (child / "recovery.json").write_text(
        json.dumps(
            {
                "parent_run_id": parent.name,
                "source_sha256": request.dataset_hash,
            }
        ),
        encoding="utf-8",
    )
    linked, outcomes, audit = _complete(acquired_a1, plan, run=child, previous=current)
    _validate(acquired_a1, current, linked, outcomes)
    assert linked.summary_ids == [outcome.summary.summary_id]
    assert audit["added_pairs"][0]["source_run_id"] == parent.name
    assert audit["added_pairs"][0]["stage"] == "agent_3"
    with pytest.raises(ValueError, match="source changed"):
        _complete(
            acquired_a1,
            plan,
            run=child,
            previous=current,
            source_hash="sha256:" + "f" * 64,
        )


def test_explicit_invalid_summary_is_preserved_and_rejected(acquired_a1):
    fabricated = "summary-" + "f" * 24
    current, plan = _revision(acquired_a1, summary_ids=[fabricated])
    completed, outcomes, audit = _complete(acquired_a1, plan)
    assert completed.summary_ids[0] == fabricated
    assert audit["original_summary_ids"] == [fabricated]
    with pytest.raises(Agent3PlanValidationError) as error:
        _validate(acquired_a1, current, completed, outcomes)
    assert error.value.code == "unavailable_summary_ids"


def test_partial_completion_retains_existing_summary_order(acquired_a1):
    _, _, _, _, _, _, _, pairs = acquired_a1
    ids = [outcome.summary.evidence_id for _, outcome in pairs]
    existing = [pairs[-1][1].summary.summary_id]
    _, plan = _revision(acquired_a1, evidence_ids=ids, summary_ids=existing)
    completed, _, audit = _complete(acquired_a1, plan)
    assert completed.summary_ids[0] == existing[0]
    assert set(completed.summary_ids) == {
        outcome.summary.summary_id for _, outcome in pairs
    }
    assert len(audit["added_pairs"]) == len(pairs) - 1
    assert audit["original_summary_ids"] == existing


def test_valid_pair_completion_does_not_hide_an_explicit_unknown_raw_id(acquired_a1):
    _, _, _, _, _, _, outcome, _ = acquired_a1
    fabricated = "evidence-" + "f" * 24
    current, plan = _revision(
        acquired_a1, evidence_ids=[outcome.summary.evidence_id, fabricated]
    )
    completed, outcomes, audit = _complete(acquired_a1, plan)
    assert completed.evidence_ids == plan.evidence_ids
    assert completed.summary_ids == [outcome.summary.summary_id]
    assert audit["unmatched_acquired_evidence_ids"] == [fabricated]
    with pytest.raises(Agent3PlanValidationError) as error:
        _validate(acquired_a1, current, completed, outcomes)
    assert error.value.code == "unavailable_evidence_ids"


def test_static_raw_ids_cannot_create_synthetic_summary_links(acquired_a1):
    current, plan = _revision(acquired_a1, evidence_ids=["column:orders.occurred_at"])
    completed, outcomes, audit = _complete(acquired_a1, plan)
    assert completed is plan
    assert completed.summary_ids == []
    assert audit["added_pairs"] == []
    # Schema-only revisions need no statistical citation; completing a raw
    # source handle still must not fabricate a summary.
    _validate(acquired_a1, current, completed, outcomes)


@pytest.mark.parametrize(
    "damage",
    [
        "fabricated_raw",
        "registry_only",
        "summary_mismatch",
        "raw_digest",
        "failed_execution",
        "source_hash",
        "different_dataset",
        "unlinked_run",
        "outside_scope",
        "malformed_summary",
    ],
)
@pytest.mark.parametrize("nested", [False, True])
def test_unproven_or_out_of_scope_raw_ids_are_never_completed(
    acquired_a1, damage, nested
):
    _, _, _, selection, run, _, outcome, pairs = acquired_a1
    current, plan = _revision(acquired_a1)
    if nested:
        plan = _with_nested_citation(plan, outcome.summary.evidence_id)
    folder = next(
        path
        for path in (run / "evidence/probes").iterdir()
        if json.loads((path / "summary.json").read_text(encoding="utf-8"))[
            "evidence_id"
        ]
        == outcome.summary.evidence_id
    )
    if damage == "fabricated_raw":
        if nested:
            plan = _with_nested_citation(plan, "evidence-" + "f" * 24)
        else:
            plan.evidence_ids = ["evidence-" + "f" * 24]
    elif damage == "registry_only":
        (folder / "summary.json").unlink()
    elif damage == "summary_mismatch":
        unrelated = next(other for _, other in pairs if other is not outcome)
        (folder / "summary.json").write_text(
            unrelated.summary.to_json(), encoding="utf-8"
        )
    elif damage == "raw_digest":
        path = folder / "raw_result.json"
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["rows"] = [{"invented": "not acquired"}]
        path.write_text(json.dumps(raw), encoding="utf-8")
    elif damage == "failed_execution":
        path = folder / "execution.json"
        execution = json.loads(path.read_text(encoding="utf-8"))
        execution["status"] = "failed"
        path.write_text(json.dumps(execution), encoding="utf-8")
    elif damage in {"source_hash", "different_dataset"}:
        path = folder / "request.json"
        request = json.loads(path.read_text(encoding="utf-8"))
        request["dataset_hash" if damage == "source_hash" else "dataset_id"] = (
            "sha256:" + "f" * 64 if damage == "source_hash" else "other-source"
        )
        path.write_text(json.dumps(request), encoding="utf-8")
    elif damage == "unlinked_run":
        other_run = run.parent / "unrelated-run"
        shutil.copytree(run, other_run)
        run = other_run
    elif damage == "outside_scope":
        selection = selection.model_copy(
            update={
                "selected_candidate": selection.selected_candidate.model_copy(
                    update={"relevant_tables": ["archive"]}
                )
            }
        )
    elif damage == "malformed_summary":
        (folder / "summary.json").write_text("[]", encoding="utf-8")
    completed, outcomes, audit = _complete(
        acquired_a1, plan, previous=current, run=run, selection=selection
    )
    assert completed is plan
    assert completed.summary_ids == []
    assert outcomes == []
    assert audit["unmatched_acquired_evidence_ids"] == (
        list(plan.partial_blueprint_proposal.attribute_mappings[0].evidence_references)
        if nested
        else plan.evidence_ids
    )
    with pytest.raises(Agent3PlanValidationError) as error:
        _validate(acquired_a1, current, completed, outcomes)
    assert error.value.code == (
        "revision_evidence_links_missing" if nested else "unavailable_evidence_ids"
    )


def test_validation_probe_is_not_admitted_as_a1_or_a3_completion(acquired_a1, tmp_path):
    outcome = _save_other_stage(acquired_a1, tmp_path, EvidenceStage.VALIDATION)
    _, plan = _revision(acquired_a1, evidence_ids=[outcome.summary.evidence_id])
    completed, outcomes, _ = _complete(acquired_a1, plan)
    assert completed is plan
    assert outcomes == []


def _checkpoint(selection, *, stop_reason, round_numbers=()):
    plan = _initial_plan(selection)
    checkpoint = _new_checkpoint(
        _policy(), plan, run_id="diagnostic-run", initial_budget_ledger=None
    )
    checkpoint.stop_reason = stop_reason
    for ordinal, number in enumerate(round_numbers):
        checkpoint.rounds.append(
            EvidenceRound(
                round_id=f"agent3-evidence-round-{number:02d}-{ordinal}",
                stage=EvidenceStage.AGENT_3,
                round_number=number,
                status="stopped",
                policy_snapshot=checkpoint.policy_snapshot,
                budget_ledger=checkpoint.budget_ledger,
                completed_at=datetime.now(UTC),
            )
        )
    return checkpoint


def test_review_prefers_latest_rejection_over_stale_plan_question(
    acquired_a1, tmp_path
):
    _, _, _, selection, _, _, _, _ = acquired_a1
    checkpoint = _checkpoint(
        selection, stop_reason="invalid_blueprint_revision", round_numbers=(1, 2)
    )
    path = tmp_path / "evidence/agent_3/round_02/revision_validation.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "accepted": False,
                "code": "revision_evidence_links_missing",
                "message": (
                    "Blueprint component revisions require explicit evidence links."
                ),
            }
        ),
        encoding="utf-8",
    )
    reason, details = _agent3_planning_review_reason(
        checkpoint, ["Obsolete: ask the user what to fix."], tmp_path
    )
    assert "revision_evidence_links_missing" in reason
    assert "explicit evidence links" in reason
    assert "Obsolete" not in reason
    assert details["rejection_code"] == "revision_evidence_links_missing"
    assert details["stop_reason"] == "invalid_blueprint_revision"


@pytest.mark.parametrize(
    "diagnostic", ["missing", "malformed", "wrong_shape", "accepted"]
)
def test_review_invalid_or_missing_diagnostic_keeps_actual_stop(
    acquired_a1, tmp_path, diagnostic
):
    _, _, _, selection, _, _, _, _ = acquired_a1
    checkpoint = _checkpoint(
        selection, stop_reason="invalid_blueprint_revision", round_numbers=(1,)
    )
    if diagnostic != "missing":
        path = tmp_path / "evidence/agent_3/round_01/revision_validation.json"
        path.parent.mkdir(parents=True)
        path.write_text(
            {
                "malformed": "{",
                "wrong_shape": "[]",
                "accepted": json.dumps(
                    {"accepted": True, "code": "stale", "message": "stale"}
                ),
            }[diagnostic],
            encoding="utf-8",
        )
    reason, details = _agent3_planning_review_reason(
        checkpoint, ["stale question"], tmp_path
    )
    assert "Stopped: invalid_blueprint_revision" in reason
    assert "stale" not in reason
    assert "rejection_code" not in details


def test_review_only_uses_resumed_round_diagnostic(acquired_a1, tmp_path):
    _, _, _, selection, _, _, _, _ = acquired_a1
    checkpoint = _checkpoint(
        selection, stop_reason="invalid_blueprint_revision", round_numbers=(1, 1)
    )
    for folder, code in [("round_01", "obsolete"), ("round_01_resume_02", "latest")]:
        path = tmp_path / "evidence/agent_3" / folder / "revision_validation.json"
        path.parent.mkdir(parents=True)
        path.write_text(
            json.dumps({"accepted": False, "code": code, "message": code}),
            encoding="utf-8",
        )
    reason, _ = _agent3_planning_review_reason(checkpoint, ["old question"], tmp_path)
    assert "latest" in reason
    assert "obsolete" not in reason


def test_review_reports_budget_stop_before_questions_but_preserves_true_clarification(
    acquired_a1, tmp_path
):
    _, _, _, selection, _, _, _, _ = acquired_a1
    checkpoint = _checkpoint(selection, stop_reason="max_total_rounds")
    reason, _ = _agent3_planning_review_reason(checkpoint, ["old question"], tmp_path)
    assert "max_total_rounds" in reason
    assert "old question" not in reason
    checkpoint.stop_reason = None
    reason, _ = _agent3_planning_review_reason(
        checkpoint, ["Unresolved unit"], tmp_path
    )
    assert "Unresolved unit" in reason
