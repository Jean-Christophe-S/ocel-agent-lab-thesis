"""Generic regression for a visible literal family hidden by an unresolved note."""

import json
from datetime import UTC, datetime

import pytest
from test_agent3_evidence_loop import _coordinator, _policy
from test_agent3_evidence_loop import agent3_evidence_fixture as agent3_evidence_fixture
from test_coverage_evidence import _extended, _plan

from app.agents import BlueprintAgent
from app.agents.blueprint import _coverage_decision_work
from app.domain.models import CoverageDecision
from app.evidence.agent3_loop import (
    _cached_reference_identity_reviews,
    _new_checkpoint,
    _new_requests,
)
from app.evidence.models import EvidenceRound, EvidenceStage
from app.evidence.signatures import evidence_request_signature
from app.llm.providers import MockProvider
from app.validation.coverage_evidence import coverage_evidence_needs
from app.validation.json_references import describe_json
from app.validation.semantic_coverage import coverage_issues, source_coverage


def _context(fixture, tmp_path, *, families=1, disposition="unresolved", basis="other"):
    manager, source, schema, catalog, selection = _extended(fixture)
    values = [f"Opaque{n}-{v}" for n in range(families) for v in [1, 2]]
    profile = describe_json([json.dumps(values)])
    profile.update(column="refs_json", evidence_id="json:archive:refs_json")
    schema.get_table("archive").metadata["json_structure_profiles"] = [profile]
    plan = _plan(selection)
    plan.partial_blueprint_proposal.coverage_decisions = [
        CoverageDecision(
            item_id=f"reference:archive.refs_json:$:Opaque{n}-",
            disposition=disposition,
            basis=basis,
            rationale="Literal IDs are observed but the family is not yet mapped.",
            evidence_references=["column:archive.refs_json"],
        )
        for n in range(families)
    ]
    coordinator = _coordinator(manager, source, tmp_path)
    policy = _policy(soft_max_total_cost_usd=None)
    checkpoint = _new_checkpoint(
        policy, plan, run_id="test", initial_budget_ledger=None
    )
    return coordinator, schema, catalog, selection, plan, policy, checkpoint


def _mark_profiles_seen(context):
    coordinator, schema, catalog, selection, plan, policy, checkpoint = context
    report = source_coverage(schema, plan.partial_blueprint_proposal, selection)
    for issue in coverage_issues(report):
        for need in coverage_evidence_needs(issue, schema, stage=EvidenceStage.AGENT_3):
            for request in coordinator.profiler.plan_tier2(
                need=need,
                catalog=catalog,
                policy=policy,
                run_id="test",
                dataset_id="blueprint_fixture",
                dataset_hash="sha256:" + "a" * 64,
            ).requests:
                signature = evidence_request_signature(request)
                if signature not in checkpoint.seen_request_signatures:
                    checkpoint.seen_request_signatures.append(signature)


def _reviews(context):
    coordinator, schema, catalog, selection, plan, policy, checkpoint = context
    return _cached_reference_identity_reviews(
        source_coverage(schema, plan.partial_blueprint_proposal, selection),
        schema,
        checkpoint,
        coordinator.profiler,
        catalog,
        policy,
        run_id="test",
        dataset_id="blueprint_fixture",
        dataset_hash="sha256:" + "a" * 64,
    )


def test_unresolved_other_remains_active_and_offers_typed_recipe(
    agent3_evidence_fixture, tmp_path
):
    context = _context(agent3_evidence_fixture, tmp_path)
    _, schema, _, selection, plan, _, _ = context
    before = plan.model_dump(mode="json")
    work = _coverage_decision_work(schema, plan.partial_blueprint_proposal, selection)
    assert "reference:archive.refs_json:$:Opaque0-" in work["active_item_ids"]
    proposed = work["reference_identity_advisor"]["items"][0]
    assert proposed["literal_family"] == "Opaque0-"
    assert not proposed["recipe_is_automatic_mapping"]
    assert proposed["proposed_object"]["reference_semantic_status"] == "unverified"
    assert plan.model_dump(mode="json") == before


@pytest.mark.parametrize(
    "disposition,basis",
    [
        ("excluded", "other"),
        ("excluded", "not_an_identity"),
        ("excluded", "outside_scope"),
        ("unresolved", "outside_scope"),
        ("unresolved", "not_an_identity"),
        ("excluded", "insufficient_identity_evidence"),
    ],
)
def test_grounded_negative_choices_not_reopened(
    agent3_evidence_fixture, tmp_path, disposition, basis
):
    context = _context(
        agent3_evidence_fixture, tmp_path, disposition=disposition, basis=basis
    )
    _mark_profiles_seen(context)
    assert not _reviews(context)
    _, schema, _, selection, plan, _, _ = context
    item = next(
        i
        for i in source_coverage(schema, plan.partial_blueprint_proposal, selection)[
            "items"
        ]
        if i["item_id"] == "reference:archive.refs_json:$:Opaque0-"
    )
    assert not item["needs_identity_decision"]


def test_completed_probe_does_not_discharge_interpretation_or_repeat_sql(
    agent3_evidence_fixture, tmp_path
):
    context = _context(agent3_evidence_fixture, tmp_path)
    coordinator, schema, catalog, selection, plan, policy, checkpoint = context
    _mark_profiles_seen(context)
    checkpoint.rounds.append(
        EvidenceRound(
            round_id="profile",
            stage=EvidenceStage.AGENT_3,
            round_number=1,
            status="completed",
            need_ids=["coverage-profile"],
            request_ids=["profile-request"],
            decision_item_ids=["reference:archive.refs_json:$:Opaque0-"],
            policy_snapshot=policy,
            budget_ledger=checkpoint.budget_ledger,
            completed_at=datetime.now(UTC),
        )
    )
    before = list(checkpoint.seen_request_signatures)
    scheduled = coordinator._coverage_plan(
        plan,
        schema,
        catalog,
        selection,
        checkpoint,
        policy,
        BlueprintAgent(MockProvider(), execution_mode="llm"),
        "test",
        "blueprint_fixture",
        "sha256:" + "a" * 64,
    )
    assert scheduled.evidence_needs
    assert all(
        n.requesting_component == "source_coverage_decision"
        for n in scheduled.evidence_needs
    )
    assert (
        "reference:archive.refs_json:$:Opaque0-"
        in scheduled.evidence_needs[0].decision_item_ids
    )
    requests = [
        request
        for need in scheduled.evidence_needs
        for request in coordinator.profiler.plan_tier2(
            need=need,
            catalog=catalog,
            policy=policy,
            run_id="test",
            dataset_id="blueprint_fixture",
            dataset_hash="sha256:" + "a" * 64,
        ).requests
    ]
    assert _new_requests(requests, checkpoint) == []
    assert checkpoint.seen_request_signatures == before


def test_once_reviewed_remains_partial_without_repeated_interpretation(
    agent3_evidence_fixture, tmp_path
):
    context = _context(agent3_evidence_fixture, tmp_path)
    _, schema, _, selection, plan, policy, checkpoint = context
    _mark_profiles_seen(context)
    assert _reviews(context)
    checkpoint.rounds.append(
        EvidenceRound(
            round_id="decision",
            stage=EvidenceStage.AGENT_3,
            round_number=1,
            status="completed",
            need_ids=["coverage-decision"],
            request_ids=[],
            decision_item_ids=["reference:archive.refs_json:$:Opaque0-"],
            policy_snapshot=policy,
            budget_ledger=checkpoint.budget_ledger,
            completed_at=datetime.now(UTC),
        )
    )
    assert not _reviews(context)
    assert (
        source_coverage(schema, plan.partial_blueprint_proposal, selection)[
            "accounting_status"
        ]
        == "partial"
    )


def test_uncached_profile_is_not_mislabeled_a_no_query_review(
    agent3_evidence_fixture, tmp_path
):
    context = _context(agent3_evidence_fixture, tmp_path)
    assert not _reviews(context)


def test_batch_matches_eight_family_advisor_cap_and_retains_deferred_ledger(
    agent3_evidence_fixture, tmp_path
):
    context = _context(agent3_evidence_fixture, tmp_path, families=12)
    _, schema, _, selection, plan, _, _ = context
    _mark_profiles_seen(context)
    needs = _reviews(context)
    active = {i for n in needs for i in n.decision_item_ids}
    assert len(active) == 8
    work = _coverage_decision_work(
        schema, plan.partial_blueprint_proposal, selection, evidence_needs=needs
    )
    assert len(work["reference_identity_advisor"]["items"]) == 8
    report = source_coverage(schema, plan.partial_blueprint_proposal, selection)
    assert report["counts"]["reference"]["unresolved"] == 12


def test_category_like_values_without_reference_context_stay_nonautomatic(
    agent3_evidence_fixture, tmp_path
):
    context = _context(agent3_evidence_fixture, tmp_path)
    _, schema, _, _, _, _, _ = context
    profile = describe_json(['["state-1", "state-2"]'])
    profile.update(column="occurred_at", evidence_id="json:archive:occurred_at")
    schema.get_table("archive").metadata["json_structure_profiles"] = [profile]
    _mark_profiles_seen(context)
    assert not _reviews(context)
