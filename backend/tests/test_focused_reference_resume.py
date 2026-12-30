"""Saved focused evidence survives an interruption before schema persistence."""

import json

import pytest
from test_focused_reference_evidence import FOCUS, request
from test_focused_reference_evidence import fixture as focused_fixture

from app.domain.models import (
    ExtractionBlueprint,
    ProcessCandidate,
    ProcessCandidateList,
    ProcessSelection,
    WorkflowRunState,
)
from app.evidence.budget import EvidenceBudgetTracker
from app.evidence.registry import completed_probe_outcomes, trusted_probe_ids
from app.evidence.service import EvidenceProbeService
from app.validation.semantic_coverage import source_coverage
from app.workflow.runner import WorkflowRunner


@pytest.fixture
def interrupted_focus(tmp_path):
    f = focused_fixture.__wrapped__(tmp_path)
    manager, schema, policy, service, source, tmp = f
    # The saved worker schema precedes the completed probe's profile update.
    saved_schema = type(schema).from_json(schema.to_json())
    req = request(f, focus=FOCUS)
    budget = EvidenceBudgetTracker(policy)
    outcome = service.execute(
        req, schema=schema, policy=policy, budget=budget, run_directory=tmp / "run"
    )
    return f, saved_schema, req, outcome, budget


def _family(schema, prefix="X-RARE-"):
    profile = schema.get_table("observations").metadata["json_structure_profiles"][0]
    return next(
        f for f in profile["reference_family_hypotheses"] if f["value_prefix"] == prefix
    )


def _selection():
    candidate = ProcessCandidate(
        name="Observations",
        description="Inspect unfamiliar observation identities.",
        relevant_tables=["observations"],
        main_object_types=["ObservedRow"],
        possible_event_types=[],
        confidence=0.5,
    )
    return ProcessSelection(
        selected_process_name=candidate.name,
        selected_candidate=candidate,
        selection_mode="human",
        justification="Selected source scope.",
    )


def _inventory(schema):
    draft = ExtractionBlueprint(
        target_process="Observations",
        extraction_scope="observations",
        object_mappings=[],
        event_mappings=[],
        event_to_object_mappings=[],
        object_to_object_mappings=[],
        attribute_mappings=[],
        join_paths=[],
        filters=[],
        assumptions=[],
        uncertainties=[],
    )
    return {i["item_id"] for i in source_coverage(schema, draft, _selection())["items"]}


def _restore(run, schema, req, **kwargs):
    return completed_probe_outcomes(
        run,
        schema=schema,
        dataset_id=req.dataset_id,
        dataset_hash=req.dataset_hash,
        **kwargs,
    )


@pytest.mark.parametrize("saved_path", ["current", "cache_hit", "linked_parent"])
def test_rebuild_restores_verified_families_inventory_and_consumed_ledger(
    interrupted_focus, monkeypatch, saved_path
):
    f, saved, req, outcome, budget = interrupted_focus
    _, _, policy, service, source, tmp = f
    run = tmp / "run"
    if saved_path == "cache_hit":
        req = req.model_copy(update={"request_id": "new-focus-interpretation"})
        cached = service.execute(
            req, schema=f[1], policy=policy, budget=budget, run_directory=run
        )
        assert cached.execution.status == "cache_hit"
    elif saved_path == "linked_parent":
        parent = run
        (parent / "metadata.json").write_text(
            json.dumps(
                {
                    "run_id": parent.name,
                    "dataset_id": req.dataset_id,
                    "dataset_provenance": {"sha256": req.dataset_hash},
                }
            )
        )
        run = tmp / "linked-child"
        run.mkdir()
        (run / "metadata.json").write_text("{}")
        (run / "recovery.json").write_text(
            json.dumps(
                {"parent_run_id": parent.name, "source_sha256": req.dataset_hash}
            )
        )
    before = source.read_bytes()
    original_inventory = _inventory(saved)
    common_before = dict(_family(saved, "X-COMMON-"))
    ledger_before = budget.snapshot().to_json()
    monkeypatch.setattr(
        EvidenceProbeService,
        "execute",
        lambda *a, **kw: pytest.fail("Rehydration must not query the source again."),
    )
    restored = _restore(run, saved, req, register=True, rebuild=True)
    assert len(restored) == 1
    assert trusted_probe_ids(saved) == {outcome.summary.evidence_id}
    rare = _family(saved)
    assert rare["distinct_sample_id_count"] == 8
    assert rare["focused_probe_completed"] is True
    assert rare["focused_probe_evidence_id"] == outcome.summary.evidence_id
    assert rare["focused_probe_summary_id"] == outcome.summary.summary_id
    assert rare["complete_source_identity_coverage"] is False
    assert rare["business_meaning"] == "unverified"
    assert _family(saved, "X-COMMON-") == common_before
    assert _inventory(saved) == original_inventory
    assert budget.snapshot().to_json() == ledger_before
    assert budget.snapshot().consumed.queries == 1
    assert source.read_bytes() == before


@pytest.mark.parametrize("damage", ["missing_summary", "failed", "wrong_source"])
def test_invalid_focused_proof_cannot_enrich_a_resumed_profile(
    interrupted_focus, damage
):
    f, saved, req, _, _ = interrupted_focus
    folder = next((f[-1] / "run/evidence/probes").iterdir())
    if damage == "missing_summary":
        (folder / "summary.json").unlink()
    else:
        name = "execution.json" if damage == "failed" else "request.json"
        path = folder / name
        data = json.loads(path.read_text())
        if damage == "failed":
            data.update(status="failed", error_code="query_timeout")
        else:
            data["dataset_hash"] = "sha256:" + "f" * 64
        path.write_text(json.dumps(data))
    inventory_before = _inventory(saved)
    tables_before = [t.to_json() for t in saved.tables]
    assert _restore(f[-1] / "run", saved, req, register=True, rebuild=True) == []
    assert trusted_probe_ids(saved) == set()
    assert [t.to_json() for t in saved.tables] == tables_before
    assert _inventory(saved) == inventory_before
    assert not _family(saved).get("focused_probe_completed")


def test_validation_only_loader_keeps_table_metadata_unchanged(interrupted_focus):
    f, saved, req, _, _ = interrupted_focus
    tables_before = [t.to_json() for t in saved.tables]
    assert len(_restore(f[-1] / "run", saved, req)) == 1
    assert [t.to_json() for t in saved.tables] == tables_before
    assert _family(saved)["distinct_sample_id_count"] == 1
    assert trusted_probe_ids(saved) == set()


def test_actual_worker_resume_restores_focus_before_coverage_without_new_queries(
    interrupted_focus, monkeypatch
):
    f, saved, req, _, budget = interrupted_focus
    manager, _, _, _, source, tmp = f
    selection = _selection()
    state = WorkflowRunState(
        run_id=req.run_id,
        dataset_id=req.dataset_id,
        dataset_provenance=manager.source_provenance(req.dataset_id),
        config={},
        current_step="agent_3_evidence",
        status="running",
        enable_repair=False,
        enable_candidate_repair=False,
        schema_context=saved,
        process_candidates=ProcessCandidateList(candidates=[selection.selected_candidate]),
        process_selection=selection,
        agent_3_evidence_checkpoint={
            "budget_ledger": budget.snapshot().model_dump(mode="json"),
        },
    )
    state = WorkflowRunState.from_json(state.to_json())
    checkpoint_before = dict(state.agent_3_evidence_checkpoint)
    inventory_before = _inventory(state.schema_context)
    before = source.read_bytes()
    runner = WorkflowRunner(dataset_manager=manager, output_root=tmp)

    class InspectedBoundary(BaseException):
        pass

    def inspect(schema, *_args, **_kwargs):
        assert _family(schema)["distinct_sample_id_count"] == 8
        assert _family(schema)["focused_probe_completed"]
        assert _family(schema)["complete_source_identity_coverage"] is False
        assert _inventory(schema) == inventory_before
        assert state.agent_3_evidence_checkpoint == checkpoint_before
        raise InspectedBoundary

    monkeypatch.setattr(runner.candidate_coverage_validator, "validate", inspect)
    monkeypatch.setattr(
        EvidenceProbeService,
        "execute",
        lambda *a, **kw: pytest.fail("Resume must not repeat saved acquisition."),
    )
    with pytest.raises(InspectedBoundary):
        runner._continue_run_after_process_selection(
            state, tmp / "run", None, False, accepted_process_selection=selection
        )
    assert source.read_bytes() == before
