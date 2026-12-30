"""Native A1 acquisition must remain usable at the A3 stage boundary."""

import json
import shutil
import sqlite3

import pytest
from test_agent1_evidence_loop import (
    _coordinator as candidate_coordinator,
)
from test_agent1_evidence_loop import (
    _ScriptedRevisionAgent,
)
from test_agent1_evidence_loop import (
    agent1_evidence_fixture as candidate_fixture,
)
from test_agent3_evidence_loop import (
    _coordinator as blueprint_coordinator,
)
from test_agent3_evidence_loop import (
    _executable,
    _final_revision,
    _partial,
    _ScriptedBlueprintAgent,
)

from app.domain.models import ProcessSelection
from app.evidence.agent1_loop import artifact_signature
from app.evidence.agent3_loop import (
    Agent3EvidenceCoordinator,
    Agent3PlanValidationError,
    _cached_decision_evidence,
    _component_payloads,
    _trusted_a1_handoff,
)
from app.evidence.budget import EvidenceBudgetTracker
from app.evidence.models import (
    BlueprintPlanningEnvelope,
    EvidenceLoopCheckpoint,
    EvidenceNeed,
    EvidencePolicy,
    EvidenceQuestionType,
    EvidenceResultShape,
    EvidenceStage,
    PartialBlueprintProposal,
)
from app.validation.schema_evidence import build_schema_evidence_catalog


@pytest.fixture
def acquired_a1(tmp_path):
    manager, source, schema, catalog, candidates = candidate_fixture.__wrapped__(
        tmp_path
    )
    # A real but unselected table makes the process-scope negative meaningful.
    with sqlite3.connect(source) as connection:
        connection.execute("CREATE TABLE archive (archive_id INTEGER PRIMARY KEY)")
        connection.execute("INSERT INTO archive VALUES (9)")
    schema = manager.inspect_schema_tier0("bounded_fixture")
    catalog = build_schema_evidence_catalog(schema)
    agent = _ScriptedRevisionAgent(["add_event"])
    agent.current_candidate_id = candidates.candidates[0].candidate_id
    run_id = "native-a1-a3"
    run = tmp_path / "runs" / run_id
    policy = EvidencePolicy(
        enabled=True,
        enhanced_profiling_enabled=True,
        adaptive_evidence_enabled=True,
        max_requests_per_round=3,
    )
    source_hash = manager.source_provenance("bounded_fixture").sha256
    result = candidate_coordinator(manager, source, tmp_path).run(
        schema=schema,
        catalog=catalog,
        initial_candidates=candidates,
        agent=agent,
        policy=policy,
        run_id=run_id,
        dataset_id="bounded_fixture",
        dataset_hash=source_hash,
        run_directory=run,
    )
    candidate = result.candidates.candidates[0]
    selection = ProcessSelection(
        selected_process_name=candidate.name,
        selected_candidate_id=candidate.candidate_id,
        selected_candidate=candidate,
        selection_mode="automatic",
        justification="Use the source-grounded A1 candidate.",
    )
    pairs = _trusted_a1_handoff(
        run,
        schema=schema,
        process_selection=selection,
        dataset_id="bounded_fixture",
        dataset_hash=source_hash,
    )
    request, outcome = next(
        pair
        for pair in pairs
        if pair[0].probe_type is EvidenceQuestionType.TIMESTAMP_PROFILE
    )
    assert result.checkpoint.budget_ledger.consumed.queries == 3
    assert outcome.summary.evidence_id in result.checkpoint.rounds[0].evidence_ids
    return manager, source, schema, selection, run, request, outcome, pairs


def _plan(selection, outcome, *, summaries=False):
    blueprint = _executable(_partial())
    return BlueprintPlanningEnvelope(
        plan_id="initial-cites-a1",
        input_artifact_signature=artifact_signature(selection),
        partial_blueprint_proposal=PartialBlueprintProposal.from_blueprint(blueprint),
        executable_blueprint=blueprint,
        evidence_ids=[outcome.summary.evidence_id],
        summary_ids=[outcome.summary.summary_id] if summaries else [],
        rationale="Reuse the observed occurrence clock without querying it again.",
    )


def _run_a3(acquired_a1, tmp_path, plan, *, run=None, selection=None):
    manager, source, schema, original_selection, original_run, request, _, _ = (
        acquired_a1
    )
    agent = _ScriptedBlueprintAgent(_final_revision)
    result = blueprint_coordinator(manager, source, tmp_path).run(
        schema=schema,
        catalog=build_schema_evidence_catalog(schema),
        process_selection=selection or original_selection,
        initial_plan=plan,
        agent=agent,
        policy=EvidencePolicy(enabled=True, adaptive_evidence_enabled=False),
        run_id=(run or original_run).name,
        dataset_id="bounded_fixture",
        dataset_hash=request.dataset_hash,
        run_directory=run or original_run,
    )
    return result, agent


@pytest.mark.parametrize("summaries", [False, True])
def test_native_a1_probe_citations_survive_initial_a3_validation(
    acquired_a1, tmp_path, summaries
):
    _, source, _, selection, run, _, outcome, pairs = acquired_a1
    before = source.read_bytes()
    plan = _plan(selection, outcome, summaries=summaries)
    result, agent = _run_a3(acquired_a1, tmp_path, plan)
    assert result.executable_blueprint is not None
    assert result.checkpoint.budget_ledger.consumed.queries == 0
    assert agent.calls == 0
    assert result.planning_envelope.evidence_ids == plan.evidence_ids
    assert result.planning_envelope.summary_ids == plan.summary_ids
    audit = json.loads((run / "evidence/agent_3/prior_stage_evidence.json").read_text())
    assert len(audit["items"]) == len(pairs)
    assert any(
        item["evidence_id"] == outcome.summary.evidence_id
        and item["summary_id"] == outcome.summary.summary_id
        for item in audit["items"]
    )
    assert "raw_result" not in audit
    assert source.read_bytes() == before
    # A later revision can retain the earlier citations, even with no new SQL
    # probe in that round. Unchanged components remain explicitly preserved.
    _, _, schema, _, _, _, _, _ = acquired_a1
    revision = plan.model_copy(
        update={
            "input_artifact_signature": artifact_signature(plan),
            "preserved_component_keys": sorted(
                _component_payloads(plan.partial_blueprint_proposal)
            ),
        }
    )
    Agent3EvidenceCoordinator._validate_plan(
        revision,
        expected_input_signature=artifact_signature(plan),
        previous=plan,
        schema=schema,
        catalog=build_schema_evidence_catalog(schema),
        process_selection=selection,
        outcomes=[o for _, o in pairs],
    )


def test_a3_rejects_fabricated_summary_despite_valid_a1_raw_id(acquired_a1, tmp_path):
    _, _, _, selection, _, _, outcome, _ = acquired_a1
    plan = _plan(selection, outcome)
    plan.executable_blueprint = None
    plan.summary_ids = ["summary-" + "f" * 24]
    with pytest.raises(Agent3PlanValidationError, match="unavailable statistics"):
        _run_a3(acquired_a1, tmp_path, plan)


@pytest.mark.parametrize(
    "tampering",
    [
        "fabricated_id",
        "registry_only",
        "summary_mismatch",
        "raw_digest_mismatch",
        "different_source",
        "different_dataset",
        "unlinked_run",
        "outside_selected_scope",
    ],
)
def test_initial_a3_does_not_accept_unproven_prior_stage_citations(
    acquired_a1, tmp_path, tampering
):
    _, _, _, selection, run, request, outcome, pairs = acquired_a1
    plan = _plan(selection, outcome)
    # A partial plan makes invalid evidence a hard failure, not the separately
    # supported preservation of an already complete executable artifact.
    plan.executable_blueprint = None
    folder = next(
        path
        for path in (run / "evidence/probes").iterdir()
        if json.loads((path / "summary.json").read_text())["evidence_id"]
        == outcome.summary.evidence_id
    )
    if tampering == "fabricated_id":
        plan.evidence_ids = ["evidence-" + "f" * 24]
    elif tampering == "registry_only":
        (folder / "summary.json").unlink()
    elif tampering == "summary_mismatch":
        unrelated = next(o for _, o in pairs if o is not outcome)
        (folder / "summary.json").write_text(unrelated.summary.to_json())
    elif tampering == "raw_digest_mismatch":
        raw_path = folder / "raw_result.json"
        raw = json.loads(raw_path.read_text())
        raw["rows"] = [{"invented": "not acquired"}]
        raw_path.write_text(json.dumps(raw))
    elif tampering in {"different_source", "different_dataset"}:
        payload = request.model_dump(mode="json")
        if tampering == "different_source":
            payload["dataset_hash"] = "sha256:" + "f" * 64
        else:
            payload["dataset_id"] = "other_source"
        (folder / "request.json").write_text(json.dumps(payload))
    elif tampering == "unlinked_run":
        other_run = run.parent / "unrelated-run"
        shutil.copytree(run, other_run)
        # The copied request still belongs to its actual acquisition run.
        run = other_run
    elif tampering == "outside_selected_scope":
        selection = selection.model_copy(
            update={
                "selected_candidate": selection.selected_candidate.model_copy(
                    update={"relevant_tables": ["archive"]}
                )
            }
        )
        plan.input_artifact_signature = artifact_signature(selection)
    with pytest.raises(Agent3PlanValidationError, match="unavailable raw evidence"):
        _run_a3(acquired_a1, tmp_path, plan, run=run, selection=selection)


def test_cached_coverage_decision_reuses_only_matching_a1_probe_scope(acquired_a1):
    _, _, schema, selection, run, request, outcome, _ = acquired_a1
    policy = EvidencePolicy(enabled=True)
    checkpoint = EvidenceLoopCheckpoint(
        loop_id="new-a3-loop",
        stage=EvidenceStage.AGENT_3,
        policy_snapshot=policy,
        budget_ledger=EvidenceBudgetTracker(policy).snapshot(),
    )
    plan = _plan(selection, outcome)
    plan.executable_blueprint = None
    need = EvidenceNeed(
        need_id="interpret-clock",
        stage=EvidenceStage.AGENT_3,
        requesting_component="source_coverage_decision",
        question_type=EvidenceQuestionType.TIMESTAMP_PROFILE,
        question="Decide how to use the already observed clock.",
        rationale="Acquisition and interpretation are separate steps.",
        decision_to_support="Use an occurrence time.",
        tables=["orders"],
        columns={"orders": ["occurred_at"]},
        expected_result_shape=EvidenceResultShape.DISTRIBUTION,
    )
    plan.evidence_needs = [need]

    def cached():
        return _cached_decision_evidence(
            plan,
            checkpoint,
            run,
            schema,
            request.dataset_id,
            request.dataset_hash,
            policy,
        )

    assert [o.summary.evidence_id for _, o in cached()] == [outcome.summary.evidence_id]
    need.columns = {"orders": ["status"]}
    assert cached() == []
    plan.evidence_needs = [
        need.model_copy(
            update={"tables": ["archive"], "columns": {"archive": ["archive_id"]}}
        )
    ]
    assert cached() == []
