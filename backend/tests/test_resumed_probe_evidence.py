"""Resumed workers trust saved acquisition proofs, not persisted registry extras."""

import json
from copy import deepcopy
from datetime import timedelta

import pytest
from test_complex_sources import blueprint
from test_prior_stage_evidence import acquired_a1 as native_a1_fixture
from test_trusted_probe_evidence import acquire
from test_trusted_probe_evidence import complex_db as complex_fixture

from app.agents.sql_generation import SQLGenerationAgent
from app.domain.models import ProcessCandidateList, WorkflowRunState
from app.evidence.budget import EvidenceBudgetTracker
from app.evidence.models import EvidencePolicy, EvidenceProbeStatus
from app.evidence.registry import (
    REGISTRY_KEY,
    completed_probe_outcomes,
    trusted_probe_ids,
)
from app.evidence.service import EvidenceProbeService
from app.evidence.signatures import stable_signature
from app.workflow.runner import WorkflowRunner


@pytest.fixture
def complex_db(tmp_path):
    return complex_fixture.__wrapped__(tmp_path)


def _invent_saved_entry(schema):
    entry = deepcopy(next(iter(schema.metadata[REGISTRY_KEY].values())))
    entry["request_scope"]["parameters"] = {"never_executed_probe": True}
    signature = stable_signature(entry["request_scope"])
    evidence_id = "evidence-" + signature.removeprefix("sha256:")[:24]
    entry.update(
        evidence_id=evidence_id,
        request_signature=signature,
        summary_id="summary-" + "f" * 24,
        result_digest="sha256:" + "f" * 64,
        run_id="unrelated-owner",
    )
    schema.metadata[REGISTRY_KEY][evidence_id] = entry
    assert evidence_id in trusted_probe_ids(schema)
    return evidence_id


def _rebuild(run, schema, request):
    return completed_probe_outcomes(
        run,
        schema=schema,
        dataset_id=request.dataset_id,
        dataset_hash=request.dataset_hash,
        register=True,
        rebuild=True,
    )


def test_rebuild_drops_invented_entries_and_preserves_native_compilation(
    complex_db, tmp_path
):
    _, schema, source = complex_db
    before = source.read_bytes()
    request, outcome, run, _ = acquire(complex_db, tmp_path)
    invented = _invent_saved_entry(schema)
    resumed = type(schema).from_json(schema.to_json())
    restored = _rebuild(run, resumed, request)
    assert [o.summary.evidence_id for _, o in restored] == [outcome.summary.evidence_id]
    assert trusted_probe_ids(resumed) == {outcome.summary.evidence_id}
    plan = blueprint()
    plan.object_mappings[0].reference_sources[0].evidence_references = [invented]
    with pytest.raises(ValueError, match="unknown evidence"):
        SQLGenerationAgent().run(resumed, plan)
    plan.object_mappings[0].reference_sources[0].evidence_references = [
        outcome.summary.evidence_id
    ]
    result = SQLGenerationAgent().run(resumed, plan)
    assert "json_each" in result.extraction_plan.statements[1].sql
    assert source.read_bytes() == before


def test_new_request_id_cache_hit_survives_saved_proof_rebuild(complex_db, tmp_path):
    _, schema, source = complex_db
    request, first, run, service = acquire(complex_db, tmp_path)
    second_request = request.model_copy(update={"request_id": "new-stage-clock-probe"})
    policy = EvidencePolicy(enabled=True, cache_enabled=True, cache_statistics=True)
    budget = EvidenceBudgetTracker(policy)
    cached = service.execute(
        second_request,
        schema=schema,
        policy=policy,
        budget=budget,
        run_directory=run,
    )
    assert cached.execution.status == "cache_hit"
    assert budget.snapshot().consumed.queries == 0
    assert cached.summary.evidence_id == first.summary.evidence_id
    folder = next((run / "evidence/probes").iterdir())
    assert (
        json.loads((folder / "execution.json").read_text())["request_id"]
        == request.request_id
    )
    assert (
        json.loads((folder / "cache_reuse.json").read_text())["request_id"]
        == second_request.request_id
    )
    before = source.read_bytes()
    invented = _invent_saved_entry(schema)
    resumed = type(schema).from_json(schema.to_json())
    restored = _rebuild(run, resumed, second_request)
    assert len(restored) == 1
    assert restored[0][0].request_id == second_request.request_id
    assert restored[0][1].execution.status == "cache_hit"
    assert invented not in trusted_probe_ids(resumed)
    assert trusted_probe_ids(resumed) == {cached.summary.evidence_id}
    assert source.read_bytes() == before


@pytest.mark.parametrize("damage", ["missing_summary", "failed", "wrong_source"])
def test_rebuild_does_not_retain_stale_saved_entries(complex_db, tmp_path, damage):
    _, schema, _ = complex_db
    request, outcome, run, _ = acquire(complex_db, tmp_path)
    assert outcome.summary.evidence_id in trusted_probe_ids(schema)
    folder = next((run / "evidence/probes").iterdir())
    if damage == "missing_summary":
        (folder / "summary.json").unlink()
    elif damage == "failed":
        path = folder / "execution.json"
        record = json.loads(path.read_text())
        record.update(status="failed", error_code="query_timeout")
        path.write_text(json.dumps(record))
    else:
        path = folder / "request.json"
        record = json.loads(path.read_text())
        record["dataset_hash"] = "sha256:" + "f" * 64
        path.write_text(json.dumps(record))
    resumed = type(schema).from_json(schema.to_json())
    assert _rebuild(run, resumed, request) == []
    assert trusted_probe_ids(resumed) == set()


def test_rebuild_preserves_linked_parent_and_current_evidence(complex_db, tmp_path):
    _, schema, source = complex_db
    parent_request, parent_outcome, parent, _ = acquire(complex_db, tmp_path)
    child_request, child_outcome, child, _ = acquire(
        complex_db, tmp_path, table="archive", run_id="linked-child"
    )
    (parent / "metadata.json").write_text(
        json.dumps(
            {
                "run_id": parent.name,
                "dataset_id": parent_request.dataset_id,
                "dataset_provenance": {"sha256": parent_request.dataset_hash},
            }
        )
    )
    (child / "metadata.json").write_text("{}")
    (child / "recovery.json").write_text(
        json.dumps(
            {
                "parent_run_id": parent.name,
                "source_sha256": child_request.dataset_hash,
            }
        )
    )
    before = source.read_bytes()
    invented = _invent_saved_entry(schema)
    resumed = type(schema).from_json(schema.to_json())
    restored = _rebuild(child, resumed, child_request)
    expected = {parent_outcome.summary.evidence_id, child_outcome.summary.evidence_id}
    assert {o.summary.evidence_id for _, o in restored} == expected
    assert trusted_probe_ids(resumed) == expected
    assert invented not in trusted_probe_ids(resumed)
    assert source.read_bytes() == before


def test_rebuild_prunes_probe_from_unlinked_owner(complex_db, tmp_path):
    _, schema, _ = complex_db
    request, outcome, run, _ = acquire(complex_db, tmp_path)
    _, unrelated, _, _ = acquire(
        complex_db, tmp_path, table="archive", run_id="unrelated-owner"
    )
    assert unrelated.summary.evidence_id in trusted_probe_ids(schema)
    restored = _rebuild(run, schema, request)
    assert {o.summary.evidence_id for _, o in restored} == {outcome.summary.evidence_id}
    assert unrelated.summary.evidence_id not in trusted_probe_ids(schema)


def test_latest_failed_gate_cannot_fall_back_to_an_earlier_cache_success(
    complex_db, tmp_path
):
    _, schema, _ = complex_db
    request, outcome, run, _ = acquire(complex_db, tmp_path)
    folder = next((run / "evidence/probes").iterdir())
    earlier = outcome.execution.model_copy(
        update={
            "status": EvidenceProbeStatus.CACHE_HIT,
            "completed_at": outcome.execution.completed_at - timedelta(seconds=1),
        }
    )
    (folder / "cache_reuse.json").write_text(earlier.to_json())
    failed = outcome.execution.model_copy(
        update={
            "status": EvidenceProbeStatus.FAILED,
            "error_code": "query_timeout",
            "completed_at": outcome.execution.completed_at + timedelta(seconds=1),
        }
    )
    (folder / "execution.json").write_text(failed.to_json())
    assert _rebuild(run, schema, request) == []
    assert trusted_probe_ids(schema) == set()


def test_readonly_proof_validation_ignores_malformed_saved_entries(
    complex_db, tmp_path
):
    _, schema, _ = complex_db
    request, outcome, run, _ = acquire(complex_db, tmp_path)
    schema.metadata[REGISTRY_KEY] = ["malformed persisted registry"]
    restored = completed_probe_outcomes(
        run,
        schema=schema,
        dataset_id=request.dataset_id,
        dataset_hash=request.dataset_hash,
    )
    assert [o.summary.evidence_id for _, o in restored] == [outcome.summary.evidence_id]
    assert schema.metadata[REGISTRY_KEY] == ["malformed persisted registry"]
    _rebuild(run, schema, request)
    assert trusted_probe_ids(schema) == {outcome.summary.evidence_id}


def test_rebuild_is_an_explicit_mutation(complex_db, tmp_path):
    _, schema, _ = complex_db
    request, _, run, _ = acquire(complex_db, tmp_path)
    before = schema.to_json()
    with pytest.raises(ValueError, match="requires register=True"):
        completed_probe_outcomes(
            run,
            schema=schema,
            dataset_id=request.dataset_id,
            dataset_hash=request.dataset_hash,
            rebuild=True,
        )
    assert schema.to_json() == before


def test_resumed_worker_prunes_unacquired_entries_before_validation_or_repair(
    tmp_path, monkeypatch
):
    manager, source, schema, selection, run, request, _, pairs = (
        native_a1_fixture.__wrapped__(tmp_path)
    )
    invented = _invent_saved_entry(schema)
    state = WorkflowRunState(
        run_id=run.name,
        dataset_id=request.dataset_id,
        dataset_provenance=manager.source_provenance(request.dataset_id),
        config={},
        current_step="process_selection",
        status="running",
        enable_repair=False,
        enable_candidate_repair=False,
        schema_context=schema,
        process_candidates=ProcessCandidateList(
            candidates=[selection.selected_candidate]
        ),
        process_selection=selection,
    )
    # Exercise the real persisted-state deserialization boundary.
    state = WorkflowRunState.from_json(state.to_json())
    assert invented in trusted_probe_ids(state.schema_context)
    runner = WorkflowRunner(dataset_manager=manager, output_root=run.parent)
    before = source.read_bytes()

    class InspectedBoundary(BaseException):
        pass

    def inspect(restored_schema, *_args, **_kwargs):
        expected = {o.summary.evidence_id for _, o in pairs}
        assert trusted_probe_ids(restored_schema) == expected
        assert invented not in trusted_probe_ids(restored_schema)
        raise InspectedBoundary

    monkeypatch.setattr(runner.candidate_coverage_validator, "validate", inspect)
    monkeypatch.setattr(
        EvidenceProbeService,
        "execute",
        lambda *args, **kwargs: pytest.fail("Resume must not repeat acquisition."),
    )
    with pytest.raises(InspectedBoundary):
        runner._continue_run_after_process_selection(
            state,
            run,
            None,
            False,
            accepted_process_selection=selection,
        )
    assert source.read_bytes() == before
