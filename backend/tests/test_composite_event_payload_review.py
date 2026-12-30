"""Composite occurrence identity is not a substitute for typed payload."""

import sqlite3
from datetime import UTC, datetime

import pytest
from test_agent3_evidence_loop import _coordinator, _executable, _partial, _policy, _run
from test_agent3_evidence_loop import (
    agent3_evidence_fixture as agent3_evidence_fixture,
)
from test_planning_finalization_pass import DecisionAgent

from app.agents.blueprint import _coverage_decision_work
from app.agents.blueprint_delta import BlueprintDelta, BlueprintDraft, merge_delta
from app.domain.models import AttributeMapping, ColumnInfo, CoverageDecision
from app.evidence.agent1_loop import artifact_signature
from app.evidence.agent3_loop import (
    _new_checkpoint,
    _payload_review_needs,
    _reserve_final_payload_review,
)
from app.evidence.budget import EvidenceBudgetTracker
from app.evidence.models import (
    EvidenceNeed,
    EvidenceRequest,
    EvidenceRound,
    EvidenceStage,
    PartialBlueprintProposal,
)
from app.evidence.signatures import evidence_request_signature
from app.validation.coverage_evidence import coverage_evidence_needs
from app.validation.schema_evidence import build_schema_evidence_catalog
from app.validation.semantic_coverage import (
    coverage_issues,
    event_payload_items,
    source_coverage,
)


def composite_fixture(fixture):
    manager, source, _, _, selection = fixture
    with sqlite3.connect(source) as connection:
        connection.executescript("""
            DROP TABLE orders;
            CREATE TABLE orders (
                order_id INTEGER, code TEXT, magnitude REAL, occurred_at TEXT,
                PRIMARY KEY (order_id, code, magnitude)
            );
            INSERT INTO orders VALUES
                (1, 'X', 1.25, '2026-01-01T10:00:00Z'),
                (2, 'Y', 2.5, '2026-01-02T10:00:00Z');
        """)
    schema = manager.inspect_schema_tier0("blueprint_fixture")
    return manager, source, schema, build_schema_evidence_catalog(schema), selection


def plan_for(selection):
    return BlueprintDraft(
        partial_blueprint_proposal=PartialBlueprintProposal.from_blueprint(
            _executable(_partial())
        ),
        finalize=True,
        rationale="Core occurrences are mapped; payload needs a separate review.",
    ).to_envelope(artifact_signature(selection))


def test_composite_numeric_and_text_keys_are_payload_candidates(
    agent3_evidence_fixture,
):
    _, _, schema, _, selection = composite_fixture(agent3_evidence_fixture)
    proposal = plan_for(selection).partial_blueprint_proposal
    report = source_coverage(schema, proposal, selection)
    items = {item["source"]: item for item in event_payload_items(report, proposal)}
    assert items["orders.code"]["data_type"] == "TEXT"
    assert items["orders.magnitude"]["data_type"] == "REAL"
    assert all(item["composite_key_component"] for item in items.values())
    assert all(item["status"] == "unresolved" for item in items.values())
    # The existing event ID consumes order_id; that does not export a typed value.
    assert items["orders.order_id"]["status"] == "unresolved"
    proposal.attribute_mappings.append(
        AttributeMapping(
            target_scope="event",
            target_type="Order Occurred",
            attribute_name="magnitude",
            source_expression="orders.magnitude",
        )
    )
    proposal.coverage_decisions.append(
        CoverageDecision(
            item_id="attribute:orders.code",
            disposition="excluded",
            basis="other",
            rationale="Identity-only value outside the selected analysis payload.",
            evidence_references=["column:orders.code"],
        )
    )
    after = source_coverage(schema, proposal, selection)
    assert after["counts"]["attribute"] == {
        "unresolved": 1,
        "excluded": 1,
        "mapped": 1,
    }


def test_plain_id_does_not_become_payload_or_trigger_a_review(agent3_evidence_fixture):
    _, _, schema, _, selection = agent3_evidence_fixture
    proposal = plan_for(selection).partial_blueprint_proposal
    report = source_coverage(schema, proposal, selection)
    assert "attribute:orders.order_id" not in {
        item["item_id"] for item in report["items"]
    }
    assert event_payload_items(report, proposal) == []


@pytest.mark.parametrize("map_value", [False, True])
def test_one_payload_review_uses_no_queries_and_preserves_partial_accounting(
    agent3_evidence_fixture, tmp_path, map_value
):
    fixture = composite_fixture(agent3_evidence_fixture)
    plan = plan_for(fixture[-1])
    manager, source, schema, catalog, selection = fixture
    run_directory = tmp_path / "agent3-test"
    if map_value:
        request = EvidenceRequest(
            request_id="saved-payload",
            need_id="earlier-source-observation",
            stage=EvidenceStage.AGENT_1,
            run_id="agent3-test",
            dataset_id="blueprint_fixture",
            dataset_hash=manager.source_provenance("blueprint_fixture").sha256,
            probe_type="value_diverse_sample",
            policy_version="1.0",
            probe_version="1.0",
            tier=2,
            access_scope={"run_id": "agent3-test"},
            tables=["orders"],
            columns={"orders": ["magnitude"]},
            expected_result_shape="rows",
        )
        policy = _policy()
        _coordinator(manager, source, tmp_path).probe_service.execute(
            request,
            schema=schema,
            policy=policy,
            budget=EvidenceBudgetTracker(policy),
            run_directory=run_directory,
        )

    def revise(current, bundle, signature, number):
        assert bool(bundle.items) == map_value
        assert not bundle.probe_failures
        if map_value:
            assert bundle.items[0].columns == {"orders": ["magnitude"]}
        assert (
            current.evidence_needs[0].requesting_component == "source_payload_decision"
        )
        work = _coverage_decision_work(
            fixture[2],
            current.partial_blueprint_proposal,
            fixture[-1],
            evidence_bundle=bundle,
            evidence_needs=current.evidence_needs,
        )
        assert work["event_payload_review"]
        assert work["mode"] == "interpret_saved_evidence"
        assert len(work["items"]) == 3
        return merge_delta(
            current,
            BlueprintDelta(
                additions=[
                    {
                        "kind": "attribute",
                        "value": AttributeMapping(
                            target_scope="event",
                            target_type="Order Occurred",
                            attribute_name="magnitude",
                            source_expression="orders.magnitude",
                        ).model_dump(mode="json"),
                    }
                ]
                if map_value
                else [],
                finalize=True,
                evidence_ids=[item.evidence_id for item in bundle.items],
                summary_ids=[item.summary_id for item in bundle.items],
                rationale="Supported value binding or honest abstention; no new rows.",
            ),
            signature,
        )

    agent = DecisionAgent(revise)
    result = _coordinator(manager, source, tmp_path).run(
        schema=schema,
        catalog=catalog,
        process_selection=selection,
        initial_plan=plan,
        agent=agent,
        policy=_policy(soft_max_total_cost_usd=None),
        run_id="agent3-test",
        dataset_id="blueprint_fixture",
        dataset_hash=manager.source_provenance("blueprint_fixture").sha256,
        run_directory=run_directory,
    )
    assert agent.calls == 1
    assert result.checkpoint.budget_ledger.consumed.queries == 0
    assert len(result.checkpoint.rounds) == 1
    assert result.executable_blueprint is not None
    assert result.checkpoint.investigation_summary["status"] == "partial"
    assert result.checkpoint.investigation_summary["attribute_accounting"].get(
        "mapped", 0
    ) == int(map_value)
    assert (
        len(
            result.checkpoint.investigation_summary["payload_review_attempted_item_ids"]
        )
        == 3
    )
    assert result.checkpoint.stop_reason == "executable_blueprint_ready_partial"


def test_unvisited_payload_survives_24_item_batches(agent3_evidence_fixture):
    _, _, schema, _, selection = composite_fixture(agent3_evidence_fixture)
    table = schema.get_table("orders")
    for index in range(40):
        table.columns.append(ColumnInfo(name=f"detail{index}", data_type="TEXT"))
    plan = plan_for(selection)
    policy = _policy()
    checkpoint = _new_checkpoint(
        policy, plan, run_id="payload", initial_budget_ledger=None
    )
    report = source_coverage(schema, plan.partial_blueprint_proposal, selection)
    first = _payload_review_needs(report, plan.partial_blueprint_proposal, checkpoint)[
        0
    ]
    assert len(first.decision_item_ids) == 24
    checkpoint.rounds.append(
        EvidenceRound(
            round_id="payload-1",
            stage=EvidenceStage.AGENT_3,
            round_number=1,
            status="completed",
            need_ids=[first.need_id],
            decision_item_ids=first.decision_item_ids,
            policy_snapshot=policy,
            budget_ledger=checkpoint.budget_ledger,
            completed_at=datetime.now(UTC),
        )
    )
    second = _payload_review_needs(report, plan.partial_blueprint_proposal, checkpoint)[
        0
    ]
    assert len(second.decision_item_ids) == 19
    assert not set(first.decision_item_ids) & set(second.decision_item_ids)
    assert second.decision_item_ids[-1] == "attribute:orders.detail39"
    assert len(event_payload_items(report, plan.partial_blueprint_proposal)) == 43


def test_payload_review_respects_existing_provider_admission(
    agent3_evidence_fixture, tmp_path
):
    fixture = composite_fixture(agent3_evidence_fixture)
    agent = DecisionAgent(lambda *args: pytest.fail("Budget must stop before revision"))
    result = _run(
        fixture,
        tmp_path,
        agent,
        plan=plan_for(fixture[-1]),
        policy=_policy(soft_max_total_cost_usd=None, max_provider_calls_per_run=1),
    )
    assert agent.calls == 0
    assert result.checkpoint.budget_ledger.consumed.queries == 0
    assert result.checkpoint.investigation_summary["status"] == "partial"


def test_payload_is_lower_priority_than_uninvestigated_core(
    agent3_evidence_fixture, tmp_path
):
    fixture = composite_fixture(agent3_evidence_fixture)
    manager, source, schema, catalog, selection = fixture
    plan = plan_for(selection)
    plan.partial_blueprint_proposal.event_mappings = []
    plan.executable_blueprint = None
    policy = _policy()
    checkpoint = _new_checkpoint(
        policy, plan, run_id="priority", initial_budget_ledger=None
    )
    revised = _coordinator(manager, source, tmp_path)._coverage_plan(
        plan,
        schema,
        catalog,
        selection,
        checkpoint,
        policy,
        DecisionAgent(lambda *args: None),
        "priority",
        "blueprint_fixture",
        manager.source_provenance("blueprint_fixture").sha256,
    )
    assert revised.evidence_needs
    assert all(
        need.requesting_component != "source_payload_decision"
        for need in revised.evidence_needs
    )


def test_payload_receives_first_review_before_core_repeats(
    agent3_evidence_fixture, tmp_path
):
    manager, source, schema, _, selection = composite_fixture(agent3_evidence_fixture)
    schema.get_table("orders").columns.append(
        ColumnInfo(name="second_at", data_type="TEXT")
    )
    catalog = build_schema_evidence_catalog(schema)
    plan = plan_for(selection)
    policy = _policy(max_requests_per_round=1)
    checkpoint = _new_checkpoint(
        policy, plan, run_id="priority", initial_budget_ledger=None
    )
    coordinator = _coordinator(manager, source, tmp_path)
    report = source_coverage(schema, plan.partial_blueprint_proposal, selection)
    for issue in coverage_issues(report):
        for need in coverage_evidence_needs(issue, schema, stage=EvidenceStage.AGENT_3):
            for request in coordinator.profiler.plan_tier2(
                need=need,
                catalog=catalog,
                run_id="priority",
                dataset_id="blueprint_fixture",
                dataset_hash=manager.source_provenance("blueprint_fixture").sha256,
                policy=policy,
            ).requests:
                checkpoint.seen_request_signatures.append(
                    evidence_request_signature(request)
                )

    def seed(current):
        return coordinator._coverage_plan(
            current,
            schema,
            catalog,
            selection,
            checkpoint,
            policy,
            DecisionAgent(lambda *args: None),
            "priority",
            "blueprint_fixture",
            manager.source_provenance("blueprint_fixture").sha256,
        )

    first = seed(plan)
    assert first.evidence_needs[0].requesting_component == "source_coverage_decision"
    checkpoint.rounds.append(
        EvidenceRound(
            round_id="core-first",
            stage=EvidenceStage.AGENT_3,
            round_number=1,
            status="completed",
            need_ids=[first.evidence_needs[0].need_id],
            decision_item_ids=first.evidence_needs[0].decision_item_ids,
            policy_snapshot=policy,
            budget_ledger=checkpoint.budget_ledger,
            completed_at=datetime.now(UTC),
        )
    )
    second = seed(first)
    assert second.evidence_needs[0].requesting_component == "source_payload_decision"
    assert set(second.evidence_needs[0].decision_item_ids) == {
        "attribute:orders.order_id",
        "attribute:orders.code",
        "attribute:orders.magnitude",
    }


@pytest.mark.parametrize(
    "blocking,executable,round_number,maximum_rounds,reserved",
    [
        (False, True, 2, 2, True),
        (True, True, 2, 2, False),
        (False, False, 2, 2, False),
        (False, True, 1, 2, False),
        (False, True, 1, 1, False),
    ],
)
def test_final_round_reservation_never_displaces_blocking_or_incomplete_core(
    agent3_evidence_fixture,
    blocking,
    executable,
    round_number,
    maximum_rounds,
    reserved,
):
    _, _, schema, _, selection = composite_fixture(agent3_evidence_fixture)
    plan = plan_for(selection)
    checkpoint = _new_checkpoint(
        _policy(), plan, run_id="last-round", initial_budget_ledger=None
    )
    # model_copy deliberately constructs a blocking + executable guard fixture;
    # normal planning-envelope validation prevents this combination earlier.
    original_need = EvidenceNeed(
        need_id="optional-core-question",
        stage="agent_3",
        requesting_component="event:Order Occurred",
        question_type="timestamp_profile",
        question="Additional clock interpretation remains unresolved.",
        rationale="Do not pretend an optional source question was answered.",
        decision_to_support="Clarify the source clock without guessing.",
        tables=["orders"],
        columns={"orders": ["occurred_at"]},
        expected_result_shape="distribution",
        blocking=blocking,
    )
    plan = plan.model_copy(
        update={
            "evidence_needs": [original_need],
            "executable_blueprint": plan.executable_blueprint if executable else None,
        }
    )
    revised, audit = _reserve_final_payload_review(
        plan,
        schema,
        selection,
        checkpoint,
        round_number=round_number,
        maximum_rounds=maximum_rounds,
    )
    assert (audit is not None) == reserved
    if reserved:
        assert len(revised.evidence_needs) == 1
        assert (
            revised.evidence_needs[0].requesting_component == "source_payload_decision"
        )
        assert audit["deferred_core_need_ids"] == [original_need.need_id]
        assert audit["new_source_evidence"] is False
        assert audit["accounting_status"] == "partial"
        assert revised.partial_blueprint_proposal == plan.partial_blueprint_proposal
        assert checkpoint.rounds == []
    else:
        assert revised is plan
