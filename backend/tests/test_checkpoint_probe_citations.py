"""A saved round's ID list alone cannot authenticate earlier A3 evidence."""

import json
from datetime import UTC, datetime

import pytest
from test_agent3_evidence_loop import (
    _coordinator,
    _final_revision,
    _initial_plan,
    _need,
    _ScriptedBlueprintAgent,
)
from test_prior_stage_evidence import _plan
from test_prior_stage_evidence import acquired_a1 as native_a1_fixture

from app.evidence.agent1_loop import artifact_signature
from app.evidence.agent3_loop import (
    Agent3EvidenceCoordinator,
    Agent3PlanValidationError,
    _verified_checkpoint_probe_pairs,
)
from app.evidence.budget import EvidenceBudgetTracker
from app.evidence.models import (
    EvidenceLoopCheckpoint,
    EvidencePolicy,
    EvidenceQuestionType,
    EvidenceRound,
    EvidenceStage,
)
from app.validation.schema_evidence import build_schema_evidence_catalog


@pytest.fixture
def prior_a3(tmp_path):
    manager, source, schema, selection, run, request, _, _ = (
        native_a1_fixture.__wrapped__(tmp_path)
    )
    request = request.model_copy(
        update={
            "request_id": "saved-a3-occurrence-clock",
            "stage": EvidenceStage.AGENT_3,
        }
    )
    policy = EvidencePolicy(enabled=True, cache_enabled=True, cache_statistics=True)
    service = _coordinator(manager, source, tmp_path).probe_service
    outcome = service.execute(
        request,
        schema=schema,
        policy=policy,
        budget=EvidenceBudgetTracker(policy),
        run_directory=run,
    )
    plan = _plan(selection, outcome, summaries=True)
    loop_policy = EvidencePolicy(enabled=True, adaptive_evidence_enabled=False)
    ledger = EvidenceBudgetTracker(loop_policy).snapshot()
    checkpoint = EvidenceLoopCheckpoint(
        loop_id="saved-a3-loop",
        stage=EvidenceStage.AGENT_3,
        policy_snapshot=loop_policy,
        budget_ledger=ledger,
        artifact_signatures=[artifact_signature(plan)],
        blueprint_planning_envelope=plan,
        rounds=[
            EvidenceRound(
                round_id="earlier-acquisition",
                stage=EvidenceStage.AGENT_3,
                round_number=1,
                status="completed",
                completed_at=datetime.now(UTC),
                evidence_ids=[outcome.summary.evidence_id],
                summary_ids=[outcome.summary.summary_id],
                policy_snapshot=loop_policy,
                budget_ledger=ledger,
            )
        ],
    )
    return (
        manager,
        source,
        schema,
        selection,
        run,
        request,
        outcome,
        plan,
        checkpoint,
        service,
    )


def _pairs(fixture, *, run=None, selection=None):
    _, _, schema, original_selection, original_run, request, _, _, checkpoint, _ = (
        fixture
    )
    return _verified_checkpoint_probe_pairs(
        checkpoint,
        run or original_run,
        schema=schema,
        process_selection=selection or original_selection,
        dataset_id=request.dataset_id,
        dataset_hash=request.dataset_hash,
    )


def _validate(fixture, pairs, *, plan=None, selection=None):
    _, _, schema, original_selection, _, _, _, original_plan, checkpoint, _ = fixture
    target_selection = selection or original_selection
    Agent3EvidenceCoordinator._validate_plan(
        plan or original_plan,
        expected_input_signature=artifact_signature(target_selection),
        previous=None,
        schema=schema,
        catalog=build_schema_evidence_catalog(schema),
        process_selection=target_selection,
        outcomes=[],
        prior_evidence_ids={e for r in checkpoint.rounds for e in r.evidence_ids},
        prior_summary_ids={s for r in checkpoint.rounds for s in r.summary_ids},
        verified_prior_pairs=pairs,
    )


@pytest.mark.parametrize("source_path", ["current", "linked_parent", "cache_hit"])
def test_native_prior_a3_pairs_survive_checkpoint_validation_and_resume(
    prior_a3, tmp_path, source_path
):
    (
        manager,
        source,
        schema,
        selection,
        run,
        request,
        outcome,
        plan,
        checkpoint,
        service,
    ) = prior_a3
    if source_path == "linked_parent":
        parent = run
        (parent / "metadata.json").write_text(
            json.dumps(
                {
                    "run_id": parent.name,
                    "dataset_id": request.dataset_id,
                    "dataset_provenance": {"sha256": request.dataset_hash},
                }
            )
        )
        run = parent.parent / "prior-a3-recovery"
        run.mkdir()
        (run / "metadata.json").write_text("{}")
        (run / "recovery.json").write_text(
            json.dumps(
                {
                    "parent_run_id": parent.name,
                    "source_sha256": request.dataset_hash,
                }
            )
        )
    elif source_path == "cache_hit":
        policy = EvidencePolicy(enabled=True, cache_enabled=True, cache_statistics=True)
        budget = EvidenceBudgetTracker(policy)
        cached = service.execute(
            request.model_copy(update={"request_id": "later-cached-clock"}),
            schema=schema,
            policy=policy,
            budget=budget,
            run_directory=run,
        )
        assert cached.execution.status == "cache_hit"
        assert budget.snapshot().consumed.queries == 0
    before = source.read_bytes()
    pairs = _pairs(prior_a3, run=run)
    assert [o.summary.evidence_id for _, o in pairs] == [outcome.summary.evidence_id]
    _validate(prior_a3, pairs)
    agent = _ScriptedBlueprintAgent(
        lambda *_args: pytest.fail("No new interpretation.")
    )
    result = _coordinator(manager, source, tmp_path).run(
        schema=schema,
        catalog=build_schema_evidence_catalog(schema),
        process_selection=selection,
        initial_plan=plan,
        agent=agent,
        policy=checkpoint.policy_snapshot,
        run_id=run.name,
        dataset_id=request.dataset_id,
        dataset_hash=request.dataset_hash,
        run_directory=run,
        checkpoint=checkpoint,
    )
    assert result.executable_blueprint is not None
    assert result.planning_envelope.evidence_ids == [outcome.summary.evidence_id]
    assert result.planning_envelope.summary_ids == [outcome.summary.summary_id]
    assert result.checkpoint.budget_ledger.consumed.queries == 0
    assert agent.calls == 0
    assert source.read_bytes() == before


@pytest.mark.parametrize("raw", [True, False])
def test_checkpoint_id_lists_alone_cannot_admit_fabricated_citations(prior_a3, raw):
    _, _, _, selection, _, _, _, plan, checkpoint, _ = prior_a3
    fake_raw, fake_summary = "evidence-" + "f" * 24, "summary-" + "f" * 24
    checkpoint.rounds[0].evidence_ids = [fake_raw]
    checkpoint.rounds[0].summary_ids = [fake_summary]
    forged = plan.model_copy(
        update={
            "evidence_ids": [fake_raw] if raw else [],
            "summary_ids": [] if raw else [fake_summary],
        }
    )
    assert _pairs(prior_a3) == []
    with pytest.raises(Agent3PlanValidationError, match="unavailable"):
        _validate(prior_a3, [], plan=forged, selection=selection)


def test_even_real_ids_require_full_verified_pairs_not_checkpoint_strings(prior_a3):
    with pytest.raises(Agent3PlanValidationError, match="unavailable raw evidence"):
        _validate(prior_a3, [])


@pytest.mark.parametrize(
    "damage",
    [
        "missing_proof",
        "mismatched_pair",
        "split_rounds",
        "different_source",
        "outside_scope",
        "unlinked_owner",
    ],
)
def test_prior_checkpoint_citations_reject_incomplete_or_unrelated_proof(
    prior_a3, damage
):
    _, _, _, selection, run, request, outcome, plan, checkpoint, _ = prior_a3
    folder = next(
        path
        for path in (run / "evidence/probes").iterdir()
        if json.loads((path / "summary.json").read_text())["evidence_id"]
        == outcome.summary.evidence_id
    )
    if damage == "missing_proof":
        (folder / "summary.json").unlink()
    elif damage == "mismatched_pair":
        checkpoint.rounds[0].summary_ids = ["summary-" + "f" * 24]
    elif damage == "split_rounds":
        checkpoint.rounds[0].summary_ids = []
        checkpoint.rounds.append(
            checkpoint.rounds[0].model_copy(
                update={
                    "round_id": "separate-round",
                    "round_number": 2,
                    "evidence_ids": [],
                    "summary_ids": [outcome.summary.summary_id],
                }
            )
        )
    elif damage == "different_source":
        payload = request.model_dump(mode="json")
        payload["dataset_hash"] = "sha256:" + "f" * 64
        (folder / "request.json").write_text(json.dumps(payload))
    elif damage == "outside_scope":
        selection = selection.model_copy(
            update={
                "selected_candidate": selection.selected_candidate.model_copy(
                    update={"relevant_tables": ["archive"]}
                ),
            }
        )
        plan = plan.model_copy(
            update={"input_artifact_signature": artifact_signature(selection)}
        )
    elif damage == "unlinked_owner":
        run = run.parent / "no-linked-probes"
        run.mkdir()
    assert _pairs(prior_a3, run=run, selection=selection) == []
    with pytest.raises(Agent3PlanValidationError, match="unavailable raw evidence"):
        _validate(prior_a3, [], plan=plan, selection=selection)


def test_later_native_revision_can_keep_verified_earlier_round_clock(
    prior_a3, tmp_path
):
    manager, source, schema, selection, run, request, _, _, _, _ = prior_a3
    earlier = []

    def revise(current, bundle, signature, round_number):
        final = _final_revision(current, bundle, signature, round_number)
        if round_number == 1:
            earlier.extend((final.evidence_ids[0], final.summary_ids[0]))
            return final.model_copy(
                update={
                    "executable_blueprint": None,
                    "evidence_needs": [_need(EvidenceQuestionType.TOP_VALUES)],
                    "unresolved_decisions": ["Inspect the observed status values."],
                }
            )
        return final.model_copy(
            update={
                "evidence_ids": [earlier[0]],
                "summary_ids": [earlier[1]],
            }
        )

    agent = _ScriptedBlueprintAgent(revise)
    before = source.read_bytes()
    result = _coordinator(manager, source, tmp_path).run(
        schema=schema,
        catalog=build_schema_evidence_catalog(schema),
        process_selection=selection,
        initial_plan=_initial_plan(selection),
        agent=agent,
        policy=EvidencePolicy(
            enabled=True,
            adaptive_evidence_enabled=True,
            max_rounds_per_stage=2,
            max_rounds_per_run=2,
        ),
        run_id=run.name,
        dataset_id=request.dataset_id,
        dataset_hash=request.dataset_hash,
        run_directory=run,
    )
    assert agent.calls == 2
    assert result.executable_blueprint is not None
    assert result.planning_envelope.evidence_ids == [earlier[0]]
    assert result.checkpoint.budget_ledger.consumed.queries == 2
    assert source.read_bytes() == before
