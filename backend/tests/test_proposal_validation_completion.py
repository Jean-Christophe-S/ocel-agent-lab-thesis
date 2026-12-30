"""Proposal metadata never passes gates; optional review never spends completion."""

import json
import sqlite3
from types import SimpleNamespace

import pytest
from test_agent3_evidence_loop import _policy, _run
from test_agent3_evidence_loop import (
    agent3_evidence_fixture as agent3_evidence_fixture,
)
from test_bounded_finalization_reservation import optional_need
from test_o2o_planning_review import _fixture
from test_o2o_recipes import _candidate, _endpoints
from test_planning_finalization_pass import DecisionAgent, incomplete

from app.agents.blueprint import BlueprintAgent
from app.agents.blueprint_delta import BlueprintDelta, merge_delta
from app.agents.o2o_planning import o2o_decision_work
from app.agents.o2o_recipes import json_co_reference_options
from app.domain.models import ExtractionBlueprint, ObjectObjectMapping
from app.evidence.agent1_loop import artifact_signature
from app.evidence.agent3_loop import (
    _guard_stop_reason,
    _is_finalization_pass,
    _o2o_review_needs,
    _reserve_final_blueprint_finalization,
    _reserve_final_payload_review,
)
from app.evidence.models import BlueprintPlanningEnvelope, CompactEvidenceBundle
from app.validation.json_relation_contract import validate_json_relation_contract
from app.validation.schema_evidence import build_schema_evidence_catalog


@pytest.mark.parametrize("ambiguous", [False, True])
def test_proposal_is_explicitly_before_validation_and_does_not_certify_gates(ambiguous):
    candidate = {**_candidate(), "ambiguous_sample_rows": int(ambiguous)}
    # One actual bounded pair suffices for a review choice, not a population claim.
    candidate["observed_pairs"] = candidate["observed_pairs"][:1]
    result = json_co_reference_options(candidate, _endpoints())
    option = result["options"][0]
    assert result["validation_phase"] == "after_proposal_before_export"
    assert not result["full_source_checks_passed"]
    assert option["validation_phase"] == "after_proposal_before_export"
    assert not option["full_source_checks_passed"]
    assert not option["automatic_mapping_eligible"]
    assert not option["business_semantics_established"]
    assert result["sampled_ambiguity_observed"] is ambiguous
    assert set(option["requires_verification"]) == {
        "full_source_no_ambiguous_endpoint_families",
        "missing_endpoint_rows_skipped_with_audit",
        "complete_materialized_endpoint_membership_and_type",
        "source_scope_and_sensitive_path_policy",
    }
    mapping = ObjectObjectMapping.model_validate(option["mapping_template"])
    validate_json_relation_contract(mapping)
    assert mapping.semantic_basis == "source_reference"
    assert mapping.qualifier == "observed_co_reference"
    assert mapping.canonical_direction is None
    assert "before export" in option["proposal_instruction"]
    assert "remain blocking" in option["proposal_instruction"]


def test_before_validation_metadata_does_not_create_a_missing_endpoint():
    result = json_co_reference_options(_candidate(), _endpoints(target_types=()))
    assert result["options"] == []
    assert result["missing_binding_sides"] == ["target"]
    assert not result["full_source_checks_passed"]


def test_inventory_instruction_distinguishes_unrun_gate_from_negative_evidence():
    schema, proposal, selection = _fixture()
    work = o2o_decision_work(schema, proposal, selection)
    assert work["items"]
    instruction = work["instructions"]
    assert "after proposal and before export" in instruction
    assert "not passed proofs or negative evidence" in instruction
    assert "failed gate" in instruction
    assert "Never" in instruction
    assert proposal.object_to_object_mappings == []


@pytest.mark.parametrize("executable", [False, True])
def test_last_round_keeps_one_relation_batch_and_explicit_completion(executable):
    schema, proposal, selection = _fixture()
    relation_needs = _o2o_review_needs(
        schema, proposal, selection, SimpleNamespace(rounds=[])
    )
    plan = BlueprintPlanningEnvelope(
        plan_id="last-relation-review",
        input_artifact_signature="sha256:" + "a" * 64,
        partial_blueprint_proposal=proposal,
        evidence_needs=[optional_need(), *relation_needs],
        rationale="Optional review must not remove the last completion decision.",
    )
    if executable:
        # Planning flags do not certify the compiler/full-result checks.
        draft = ExtractionBlueprint.model_validate(
            {**proposal.model_dump(), "extraction_scope": "Recorded source pairs."}
        )
        plan = plan.model_copy(update={"executable_blueprint": draft})
    reserved, audit = _reserve_final_blueprint_finalization(
        plan, round_number=8, maximum_rounds=8
    )
    assert _is_finalization_pass(reserved)
    assert reserved.evidence_needs[1] == relation_needs[0]
    assert len(reserved.evidence_needs) == 2
    assert len(reserved.evidence_needs[1].decision_item_ids) <= 24
    assert audit["retained_o2o_item_ids"] == relation_needs[0].decision_item_ids
    assert audit["executable_draft_present"] is executable
    assert audit["deferred_core_needs"] == [
        n.model_dump(mode="json") for n in plan.evidence_needs
    ]
    assert reserved.partial_blueprint_proposal == proposal
    assert reserved.executable_blueprint is plan.executable_blueprint
    assert _reserve_final_payload_review(
        reserved,
        schema,
        selection,
        SimpleNamespace(rounds=[]),
        round_number=8,
        maximum_rounds=8,
    ) == (reserved, None)


def test_mixed_completion_is_not_an_oscillation_or_a_blocker_bypass(
    agent3_evidence_fixture,
):
    plan = incomplete(agent3_evidence_fixture[-1])
    plan = merge_delta(
        plan,
        BlueprintDelta(finalize=True, rationale="Supported core."),
        plan.input_artifact_signature,
    )
    review = optional_need().model_copy(
        update={"requesting_component": "source_o2o_decision"}
    )
    plan = plan.model_copy(update={"evidence_needs": [review]})
    reserved, _ = _reserve_final_blueprint_finalization(
        plan, round_number=8, maximum_rounds=8
    )
    finalized = merge_delta(
        reserved,
        BlueprintDelta(finalize=True, rationale="Explicit completion."),
        artifact_signature(reserved),
    )
    checkpoint = SimpleNamespace(
        blueprint_planning_envelope=reserved,
        blueprint_state_signatures=["previous", "repeated", "current"],
        seen_triples=[],
        seen_decision_signatures=[],
    )
    assert (
        _guard_stop_reason(
            checkpoint,
            state_signature="repeated",
            decision_signature="new",
            triple="new",
            revised=finalized,
        )
        == "executable_blueprint_ready"
    )
    blocked = merge_delta(
        reserved,
        BlueprintDelta(
            finalize=False,
            evidence_needs=[optional_need(blocking=True)],
            rationale="A concrete blocker remains.",
        ),
        artifact_signature(reserved),
    )
    assert (
        _guard_stop_reason(
            checkpoint,
            state_signature="repeated",
            decision_signature="new",
            triple="new",
            revised=blocked,
        )
        == "artifact_oscillation"
    )


def _with_recorded_pair(fixture):
    manager, source, schema, _, selection = fixture
    with sqlite3.connect(source) as connection:
        connection.execute("ALTER TABLE orders ADD COLUMN l_ref TEXT")
        connection.execute("ALTER TABLE orders ADD COLUMN r_ref TEXT")
        connection.execute(
            "UPDATE orders SET l_ref='A-'||order_id, r_ref='B-'||order_id"
        )
        rows = connection.execute("SELECT * FROM orders ORDER BY order_id").fetchall()
        columns = [r[1] for r in connection.execute("PRAGMA table_info(orders)")]
    schema = manager.inspect_schema_tier0("blueprint_fixture")
    schema.get_table("orders").sample_rows = [
        dict(zip(columns, row, strict=True)) for row in rows
    ]
    return manager, source, schema, build_schema_evidence_catalog(schema), selection


@pytest.mark.parametrize("refuse", [False, True])
def test_real_loop_last_executable_optional_round_gets_completion_not_another_probe(
    agent3_evidence_fixture,
    tmp_path,
    refuse,
):
    fixture = _with_recorded_pair(agent3_evidence_fixture)
    plan = incomplete(fixture[-1]).model_copy(
        update={"evidence_needs": [optional_need()]}
    )
    relation_need = _o2o_review_needs(
        fixture[2],
        plan.partial_blueprint_proposal,
        fixture[-1],
        SimpleNamespace(rounds=[]),
    )[0]
    optional_work = [
        optional_need("distinct_count"),
        optional_need("representative_values"),
        relation_need,
    ]

    def revise(current, bundle, signature, number):
        if number == 1:
            assert bundle.items
            return merge_delta(
                current,
                BlueprintDelta(
                    finalize=True,
                    evidence_needs=optional_work,
                    unresolved_decisions=current.unresolved_decisions,
                    rationale="Supported core with optional source work.",
                ),
                signature,
            )
        assert number == 2
        assert current.executable_blueprint is not None
        assert _is_finalization_pass(current)
        assert current.evidence_needs[1] == relation_need
        assert not bundle.items and not bundle.probe_failures
        payload = BlueprintAgent._blueprint_revision_payload(
            current,
            bundle,
            fixture[2],
            fixture[3],
            fixture[-1],
            input_artifact_signature=signature,
            round_number=number,
        )
        assert payload["plan_completion_check"]["active"]
        assert [
            i["item_id"] for i in payload["o2o_decision_work"]["items"]
        ] == relation_need.decision_item_ids
        assert (
            "downstream checks remain mandatory"
            in current.evidence_needs[0].decision_to_support
        )
        return merge_delta(
            current,
            BlueprintDelta(
                finalize=not refuse,
                evidence_needs=[optional_need("distinct_count", blocking=True)]
                if refuse
                else [],
                unresolved_decisions=current.unresolved_decisions,
                rationale="Explicit completion or a concrete blocking refusal.",
            ),
            signature,
        )

    agent = DecisionAgent(revise)
    result = _run(
        fixture,
        tmp_path,
        agent,
        plan=plan,
        policy=_policy(max_rounds_per_stage=2, max_rounds_per_run=3),
    )
    assert agent.calls == 2
    assert len(result.checkpoint.rounds) == 2
    assert result.checkpoint.rounds[0].request_ids
    assert result.checkpoint.rounds[1].request_ids == []
    assert (
        result.checkpoint.rounds[1].decision_item_ids == relation_need.decision_item_ids
    )
    assert len([i for i in result.checkpoint.invocations if i.kind == "provider"]) == 2
    assert result.checkpoint.budget_ledger.consumed.queries == 1
    assert (result.executable_blueprint is None) is refuse
    assert (
        result.planning_envelope.partial_blueprint_proposal
        == plan.partial_blueprint_proposal
    )
    if refuse:
        assert result.checkpoint.pending_evidence_needs[0].blocking
        assert result.checkpoint.stop_reason == "max_rounds_reached"
    else:
        assert result.planning_envelope.evidence_needs == []
        assert result.checkpoint.stop_reason == "executable_blueprint_ready_partial"
    audit = json.loads(
        (
            tmp_path / "run/evidence/agent_3/round_02/finalization_scheduler.json"
        ).read_text()
    )
    assert audit["executable_draft_present"]
    assert audit["deferred_core_need_ids"] == [n.need_id for n in optional_work]
    assert audit["retained_o2o_item_ids"] == relation_need.decision_item_ids


def test_completion_payload_still_requires_a_new_explicit_model_decision(
    agent3_evidence_fixture,
):
    plan = incomplete(agent3_evidence_fixture[-1])
    plan = merge_delta(
        plan,
        BlueprintDelta(finalize=True, rationale="Supported core."),
        plan.input_artifact_signature,
    )
    plan = plan.model_copy(update={"evidence_needs": [optional_need()]})
    reserved, _ = _reserve_final_blueprint_finalization(
        plan, round_number=2, maximum_rounds=2
    )
    payload = BlueprintAgent._blueprint_revision_payload(
        reserved,
        CompactEvidenceBundle(
            bundle_id="last-round",
            stage="agent_3",
            round_number=2,
            items=[],
            selection_digest="sha256:" + "0" * 64,
        ),
        agent3_evidence_fixture[2],
        agent3_evidence_fixture[3],
        agent3_evidence_fixture[-1],
        input_artifact_signature=artifact_signature(reserved),
        round_number=2,
    )
    assert payload["plan_completion_check"]["active"]
    assert (
        "explicitly clear pending needs"
        in payload["plan_completion_check"]["instruction"]
    )
    assert reserved.executable_blueprint == plan.executable_blueprint
    assert reserved.partial_blueprint_proposal == plan.partial_blueprint_proposal
