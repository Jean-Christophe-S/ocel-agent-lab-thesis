"""Recovery proposals can cite genuinely acquired evidence, not metadata claims."""

import json
import shutil
from types import SimpleNamespace

import pytest
from test_agent3_evidence_loop import _coordinator, _executable, _partial
from test_prior_stage_evidence import acquired_a1 as native_a1_fixture

from app.domain.models import BlueprintComponentPatch, BlueprintComponentReplacement
from app.evidence.budget import EvidenceBudgetTracker
from app.evidence.models import EvidencePolicy, EvidenceStage
from app.workflow import recovery
from app.workflow.runner import WorkflowConfigurationError


@pytest.fixture
def native_review(tmp_path, monkeypatch):
    fixture = native_a1_fixture.__wrapped__(tmp_path)
    manager, source, schema, selection, run, request, outcome, pairs = fixture
    state = SimpleNamespace(
        run_id=run.name,
        status="waiting_for_review",
        extraction_blueprint=_executable(_partial()),
        schema_context=schema,
        process_selection=selection,
        agent_3_evidence_checkpoint=None,
        dataset_id=request.dataset_id,
        dataset_provenance=SimpleNamespace(sha256=request.dataset_hash),
        config={
            "agent_3": {
                "mode": "llm",
                "provider": "mock",
                "model": "mock",
                "temperature": 0,
                "max_tokens": 1024,
            }
        },
        failure_reason="Saved technical failure.",
        failure_details={"category": "blueprint_consistency"},
        sql_preview_report=None,
        sql_generation_result=None,
        evidence_resolution_report=None,
        validation_report=None,
    )
    runner = SimpleNamespace(
        config_path=tmp_path / "unused-config",
        prompt_loader=None,
        get_run=lambda _: state,
        _run_dir=lambda _: run,
        _create_agent_3_llm_provider=lambda _: None,
    )
    monkeypatch.setattr(
        recovery,
        "load_config",
        lambda _: SimpleNamespace(llm=SimpleNamespace(request_timeout_seconds=30)),
    )
    monkeypatch.setattr(
        recovery,
        "ReviewAgent",
        lambda *args, **kwargs: SimpleNamespace(
            last_trace=SimpleNamespace(model_dump=lambda **kwargs: {"mock": True})
        ),
    )
    captured = []

    def propose(*args, **kwargs):
        pytest.fail("No real provider invocation is allowed in these tests.")

    monkeypatch.setattr(recovery, "_request_review_with_audit", propose)
    return fixture, state, runner, captured


def _stub_proposal(monkeypatch, native_review, citation, *, component_target=None):
    _, state, _, captured = native_review
    event = state.extraction_blueprint.event_mappings[0]

    def propose(_runner, _run_id, _agent, payload):
        captured.append(payload)
        if component_target is not None:
            value = event.model_dump(mode="json")
            value["where_condition"] = "orders.occurred_at IS NOT NULL"
            return recovery.ReviewProposal(
                explanation="Restore the source clock's non-null predicate.",
                component_patch=BlueprintComponentPatch(
                    replacements=[
                        BlueprintComponentReplacement(
                            component_key=component_target,
                            value=value,
                        )
                    ]
                ),
                evidence_ids=[citation],
            )
        return recovery.ReviewProposal(
            changes=[
                recovery.ReviewChange(
                    event_type=event.event_type,
                    changes={"where_condition": "orders.occurred_at IS NOT NULL"},
                    evidence_ids=[citation],
                    reason="The completed source profile observes a populated clock.",
                )
            ],
            explanation="Restore the source clock's non-null predicate.",
        )

    monkeypatch.setattr(recovery, "_request_review_with_audit", propose)


@pytest.mark.parametrize("stage", [EvidenceStage.AGENT_1, EvidenceStage.AGENT_3])
@pytest.mark.parametrize("citation_kind", ["raw", "summary"])
def test_review_accepts_native_completed_probe_and_paired_summary(
    native_review, tmp_path, monkeypatch, stage, citation_kind
):
    fixture, state, runner, captured = native_review
    manager, source, schema, _, run, request, outcome, _ = fixture
    before = source.read_bytes()
    if stage is EvidenceStage.AGENT_3:
        request = request.model_copy(update={"stage": stage})
        policy = EvidencePolicy(enabled=True)
        outcome = _coordinator(manager, source, tmp_path).probe_service.execute(
            request,
            schema=schema,
            policy=policy,
            budget=EvidenceBudgetTracker(policy),
            run_directory=run,
        )
    citation = (
        outcome.summary.evidence_id
        if citation_kind == "raw"
        else outcome.summary.summary_id
    )
    _stub_proposal(monkeypatch, native_review, citation)
    result = recovery.propose_review(runner, state.run_id, "")
    assert result["plan"]["target_artifact"] == "extraction_blueprint"
    assert result["plan"]["operations"][0]["operation"] == "update_event_fields"
    assert result["plan"]["operations"][0]["evidence_ids"] == [citation]
    assert citation in captured[0]["allowed_evidence_ids"]
    assert any(
        item["evidence_id"] == outcome.summary.evidence_id
        and item["summary_id"] == outcome.summary.summary_id
        and item["columns"] == request.columns
        for item in captured[0]["verified_probe_evidence"]
    )
    assert all(
        "raw_result" not in item for item in captured[0]["verified_probe_evidence"]
    )
    assert source.read_bytes() == before
    assert (run / "review" / (result["proposal_id"] + ".json")).is_file()


@pytest.mark.parametrize(
    "tampering",
    [
        "fake_raw",
        "fake_summary",
        "registry_only",
        "different_source",
        "different_dataset",
        "unlinked_run",
        "outside_selected_scope",
        "mismatched_summary",
        "component_id_as_evidence",
        "fake_profile_entry",
    ],
)
def test_review_rejects_unproven_or_out_of_scope_probe_citations(
    native_review, monkeypatch, tampering
):
    fixture, state, runner, captured = native_review
    _, _, schema, selection, run, request, outcome, pairs = fixture
    citation = outcome.summary.evidence_id
    folder = next(
        path
        for path in (run / "evidence/probes").iterdir()
        if json.loads((path / "summary.json").read_text())["evidence_id"] == citation
    )
    if tampering in {"fake_raw", "fake_profile_entry"}:
        citation = "evidence-" + "f" * 24
        if tampering == "fake_profile_entry":
            schema.get_table("orders").metadata.setdefault(
                "json_structure_profiles", []
            ).append({"evidence_id": citation, "column": "status"})
    elif tampering == "fake_summary":
        citation = "summary-" + "f" * 24
    elif tampering == "registry_only":
        (folder / "summary.json").unlink()
    elif tampering == "different_source":
        state.dataset_provenance.sha256 = "sha256:" + "f" * 64
    elif tampering == "different_dataset":
        payload = request.model_dump(mode="json")
        payload["dataset_id"] = "other_dataset"
        (folder / "request.json").write_text(json.dumps(payload))
    elif tampering == "unlinked_run":
        other = run.parent / "unlinked-review"
        shutil.copytree(run, other)
        runner._run_dir = lambda _: other
    elif tampering == "outside_selected_scope":
        state.process_selection = selection.model_copy(
            update={
                "selected_candidate": selection.selected_candidate.model_copy(
                    update={"relevant_tables": ["archive"]}
                )
            }
        )
    elif tampering == "mismatched_summary":
        other_summary = next(o.summary for _, o in pairs if o is not outcome)
        (folder / "summary.json").write_text(other_summary.to_json())
    elif tampering == "component_id_as_evidence":
        citation = "event:" + state.extraction_blueprint.event_mappings[0].event_type
    _stub_proposal(monkeypatch, native_review, citation)
    with pytest.raises(WorkflowConfigurationError, match="unknown|source checkpoint"):
        recovery.propose_review(runner, state.run_id, "")
    if captured:
        assert citation not in captured[0]["allowed_evidence_ids"]
    assert not (run / "review").exists()


def test_review_keeps_component_keys_separate_from_probe_ids(
    native_review, monkeypatch
):
    fixture, state, runner, _ = native_review
    citation = fixture[6].summary.evidence_id
    _stub_proposal(monkeypatch, native_review, citation, component_target=citation)
    with pytest.raises(ValueError):
        recovery.propose_review(runner, state.run_id, "")
    assert not (fixture[4] / "review").exists()


def test_review_component_patch_uses_existing_target_key_with_verified_evidence(
    native_review, monkeypatch
):
    fixture, state, runner, _ = native_review
    citation = fixture[6].summary.evidence_id
    component_key = "event:" + state.extraction_blueprint.event_mappings[0].event_type
    _stub_proposal(monkeypatch, native_review, citation, component_target=component_key)
    result = recovery.propose_review(runner, state.run_id, "")
    operation = result["plan"]["operations"][0]
    assert operation["operation"] == "revise_blueprint_components"
    assert operation["replacements"][0]["component_key"] == component_key
    assert operation["evidence_ids"] == [citation]


@pytest.mark.parametrize("same_source", [True, False])
def test_review_uses_only_source_matching_linked_parent_evidence(
    native_review, monkeypatch, same_source
):
    fixture, state, runner, captured = native_review
    _, _, _, _, parent, request, outcome, _ = fixture
    (parent / "metadata.json").write_text(
        json.dumps(
            {
                "run_id": parent.name,
                "dataset_id": request.dataset_id,
                "dataset_provenance": {
                    "sha256": request.dataset_hash
                    if same_source
                    else "sha256:" + "f" * 64
                },
            }
        )
    )
    child = parent.parent / "linked-review"
    child.mkdir()
    (child / "metadata.json").write_text("{}")
    (child / "recovery.json").write_text(
        json.dumps(
            {
                "parent_run_id": parent.name,
                "source_sha256": request.dataset_hash,
            }
        )
    )
    state.run_id = child.name
    runner._run_dir = lambda _: child
    citation = outcome.summary.evidence_id
    _stub_proposal(monkeypatch, native_review, citation)
    if same_source:
        result = recovery.propose_review(runner, child.name, "")
        assert citation in captured[0]["allowed_evidence_ids"]
        assert (child / "review" / (result["proposal_id"] + ".json")).is_file()
    else:
        with pytest.raises(WorkflowConfigurationError, match="unknown.*evidence"):
            recovery.propose_review(runner, child.name, "")
        assert citation not in captured[0]["allowed_evidence_ids"]
        assert not (child / "review").exists()
