"""Coverage gaps acquire typed evidence without relaxing extraction boundaries."""

import json
import sqlite3

from test_agent3_evidence_loop import (
    _coordinator,
    _executable,
    _partial,
    _policy,
)
from test_agent3_evidence_loop import (
    agent3_evidence_fixture as agent3_evidence_fixture,
)

from app.agents import BlueprintAgent, SQLGenerationAgent
from app.agents.blueprint_delta import BlueprintDraft
from app.domain.models import EventMapping, EventObjectMapping, ObjectMapping
from app.evidence.agent1_loop import artifact_signature
from app.evidence.agent3_loop import _new_checkpoint
from app.evidence.models import PartialBlueprintProposal
from app.evidence.signatures import evidence_request_signature
from app.llm.providers import MockProvider
from app.validation.coverage_evidence import coverage_evidence_needs
from app.validation.evidence_resolution import (
    EvidenceResolutionRouter,
    ResolutionAction,
)
from app.validation.schema_evidence import build_schema_evidence_catalog
from app.validation.semantic_coverage import coverage_issues, source_coverage
from app.validation.sql_execution import SQLExecutionTool


def _extended(fixture):
    manager, source, _, _, selection = fixture
    with sqlite3.connect(source) as connection:
        connection.executescript("""
            CREATE TABLE archive (
                id INTEGER PRIMARY KEY, occurred_at TEXT, refs_json TEXT
            );
            INSERT INTO archive VALUES (
                3, '2026-01-03T10:00:00Z', '["Asset:3", "User:4"]'
            );
        """)
    schema = manager.inspect_schema_discovery("blueprint_fixture")
    selection.selected_candidate.relevant_tables.append("archive")
    return manager, source, schema, build_schema_evidence_catalog(schema), selection


def _plan(selection):
    return BlueprintDraft(
        partial_blueprint_proposal=PartialBlueprintProposal.from_blueprint(
            _executable(_partial())
        ),
        finalize=True,
        rationale="Only the first selected source was mapped",
    ).to_envelope(artifact_signature(selection))


def test_coverage_routes_unknown_table_and_collapses_json_families(
    agent3_evidence_fixture,
):
    _, _, schema, _, selection = _extended(agent3_evidence_fixture)
    blueprint = _plan(selection).partial_blueprint_proposal
    issues = coverage_issues(source_coverage(schema, blueprint, selection))
    table_issue = next(i for i in issues if i.code == "semantic_table_unaccounted")
    route = EvidenceResolutionRouter().route_issue(table_issue, schema_context=schema)
    assert route.action == ResolutionAction.ACQUIRE_EVIDENCE
    assert route.evidence_needs[0].columns == {
        "archive": ["id", "refs_json", "occurred_at"]
    }
    assert route.evidence_needs[0].question_type == "value_diverse_sample"
    reference_issue = next(
        i for i in issues if i.code == "semantic_reference_unaccounted"
    )
    needs = coverage_evidence_needs(reference_issue, schema)
    assert len(reference_issue.observed["items"]) == 2
    assert len(needs) == 1
    assert needs[0].question_type == "json_profile"
    assert needs[0].columns == {"archive": ["refs_json"]}
    assert coverage_evidence_needs(reference_issue, None) == []


def test_split_clock_probe_preserves_both_columns(agent3_evidence_fixture):
    _, _, schema, _, _ = _extended(agent3_evidence_fixture)
    table = schema.get_table("archive")
    # Use existing schema columns to exercise the pair contract independent of names.
    table.metadata["composite_time_candidates"] = [
        {"date_column": "occurred_at", "time_column": "id"}
    ]
    from app.domain.models import ValidationIssue

    issue = ValidationIssue(
        issue_id="clock",
        code="semantic_event_unaccounted",
        category="blueprint_consistency_validation",
        severity="warning",
        message="Clock gap",
        observed={
            "items": [
                {
                    "item_id": "event:archive.occurred_at",
                    "kind": "event",
                    "source": "archive.occurred_at",
                }
            ]
        },
    )
    assert coverage_evidence_needs(issue, schema)[0].columns == {
        "archive": ["occurred_at", "id"]
    }


def test_automatic_coverage_respects_seen_probes_exclusions_and_policy(
    agent3_evidence_fixture, tmp_path
):
    manager, source, schema, catalog, selection = _extended(agent3_evidence_fixture)
    coordinator = _coordinator(manager, source, tmp_path)
    agent = BlueprintAgent(MockProvider(), execution_mode="llm")
    plan = _plan(selection)
    policy = _policy(soft_max_total_cost_usd=None, max_requests_per_round=1)
    checkpoint = _new_checkpoint(
        policy, plan, run_id="test", initial_budget_ledger=None
    )

    def seed(current=plan, config=policy):
        return coordinator._coverage_plan(
            current,
            schema,
            catalog,
            selection,
            checkpoint,
            config,
            agent,
            "test",
            "blueprint_fixture",
            "sha256:" + "a" * 64,
        )

    seeded = seed()
    assert len(seeded.evidence_needs) == 1
    assert (
        seed(config=policy.model_copy(update={"adaptive_evidence_enabled": False}))
        is plan
    )
    assert seed(seeded) is seeded  # Explicit agent needs take precedence.
    for issue in coverage_issues(
        source_coverage(schema, plan.partial_blueprint_proposal, selection)
    ):
        for need in coverage_evidence_needs(issue, schema):
            requests = coordinator.profiler.plan_tier2(
                need=need,
                catalog=catalog,
                run_id="test",
                dataset_id="blueprint_fixture",
                dataset_hash="sha256:" + "a" * 64,
                policy=policy,
            ).requests
            checkpoint.seen_request_signatures.extend(
                evidence_request_signature(r) for r in requests
            )
    reconsidered = seed()
    assert reconsidered is not plan
    assert all(
        need.requesting_component in {"source_coverage_decision", "source_o2o_decision"}
        for need in reconsidered.evidence_needs
    )  # Profile acquisition does not count as a mapping decision.
    checkpoint.seen_request_signatures = []
    from app.domain.models import CoverageDecision

    excluded = plan.model_copy(deep=True)
    excluded.partial_blueprint_proposal.coverage_decisions = [
        CoverageDecision(
            item_id=i["item_id"],
            disposition="excluded",
            rationale="Outside extraction purpose",
            evidence_references=["column:archive.id"],
        )
        for i in source_coverage(schema, plan.partial_blueprint_proposal, selection)[
            "items"
        ]
        if i["kind"] in {"table", "reference", "event"} and i["status"] == "unresolved"
    ]
    assert seed(
        excluded
    ).evidence_needs  # Reference families need examination before exclusion.


def test_ignored_source_is_probed_revised_and_materialized(
    agent3_evidence_fixture, tmp_path
):
    manager, source, schema, catalog, selection = _extended(agent3_evidence_fixture)
    plan = _plan(selection)
    # Table/clock discovery here; JSON family handling is verified separately.
    schema.get_table("archive").metadata["json_structure_profiles"] = []

    class SourceGroundedProvider(MockProvider):
        def generate(self, request):
            payload = json.loads(request.prompt.split("Input artifact JSON:\n", 1)[1])
            items = payload["new_evidence_bundle"]["items"]
            assert items and any("archive" in json.dumps(item) for item in items)
            delta = {
                "additions": [
                    {
                        "kind": "object",
                        "value": ObjectMapping(
                            object_type="Archive",
                            source_table="archive",
                            object_id_expression="archive.id",
                            object_role="primary",
                        ).model_dump(mode="json"),
                    },
                    {
                        "kind": "event",
                        "value": EventMapping(
                            event_type="Archive Occurred",
                            activity_label="Archive Occurred",
                            source_table="archive",
                            event_id_expression=(
                                "'archive-' || CAST(archive.id AS TEXT)"
                            ),
                            timestamp_expression="archive.occurred_at",
                        ).model_dump(mode="json"),
                    },
                    {
                        "kind": "e2o",
                        "value": EventObjectMapping(
                            event_type="Archive Occurred",
                            object_type="Archive",
                            object_id_expression="archive.id",
                            qualifier="updates",
                        ).model_dump(mode="json"),
                    },
                ],
                "evidence_ids": [i["evidence_id"] for i in items],
                "summary_ids": [i["summary_id"] for i in items],
                "finalize": True,
                "rationale": "Observed the ignored selected source",
            }
            self.responses = [json.dumps(delta)]
            return super().generate(request)

    provider = SourceGroundedProvider()
    result = _coordinator(manager, source, tmp_path).run(
        schema=schema,
        catalog=catalog,
        process_selection=selection,
        initial_plan=plan,
        agent=BlueprintAgent(provider, execution_mode="llm"),
        policy=_policy(soft_max_total_cost_usd=None),
        run_id="coverage-test",
        dataset_id="blueprint_fixture",
        dataset_hash=manager.source_provenance("blueprint_fixture").sha256,
        run_directory=tmp_path / "run",
    )
    assert result.checkpoint.stop_reason == "executable_blueprint_ready_partial"
    assert len(provider.requests) == 1
    assert result.checkpoint.budget_ledger.consumed.queries <= 3
    assert {"Order", "Archive"} == {
        m.object_type for m in result.executable_blueprint.object_mappings
    }
    assert len(plan.partial_blueprint_proposal.object_mappings) == 1
    sql = SQLGenerationAgent().run(schema, result.executable_blueprint)
    outputs = SQLExecutionTool(manager).execute_generated_sql("blueprint_fixture", sql)
    assert all(o.success for o in outputs)
    events = next(
        o.materialized_rows for o in outputs if o.intermediate_table_name == "events"
    )
    assert len(events) == 3  # Both original rows plus the newly discovered source row.


def test_controller_does_not_starve_later_reference_columns(
    agent3_evidence_fixture, tmp_path
):
    manager, source, schema, catalog, selection = _extended(agent3_evidence_fixture)
    table = schema.get_table("archive")
    profile = table.metadata["json_structure_profiles"][0]
    profile["reference_family_hypotheses"] = [
        {"array_path": "$", "value_prefix": f"F{n}:"} for n in range(60)
    ]
    # Another real schema column with a reference profile, outside the display cap.
    table.metadata["json_structure_profiles"].append(
        {
            "column": "occurred_at",
            "reference_family_hypotheses": [
                {"array_path": "$", "value_prefix": "Later:"}
            ],
        }
    )
    plan = _plan(selection)
    policy = _policy()
    checkpoint = _new_checkpoint(
        policy, plan, run_id="test", initial_budget_ledger=None
    )
    coordinator = _coordinator(manager, source, tmp_path)
    issue = next(
        i
        for i in coverage_issues(
            source_coverage(schema, plan.partial_blueprint_proposal, selection),
            item_limit=None,
        )
        if i.code == "semantic_reference_unaccounted"
    )
    first_need = coverage_evidence_needs(issue, schema)[0]
    requests = coordinator.profiler.plan_tier2(
        need=first_need,
        catalog=catalog,
        run_id="test",
        dataset_id="blueprint_fixture",
        dataset_hash="sha256:" + "a" * 64,
        policy=policy,
    ).requests
    checkpoint.seen_request_signatures = [
        evidence_request_signature(r) for r in requests
    ]

    class Agent:
        execution_mode = "llm"

    seeded = coordinator._coverage_plan(
        plan,
        schema,
        catalog,
        selection,
        checkpoint,
        policy,
        Agent(),
        "test",
        "blueprint_fixture",
        "sha256:" + "a" * 64,
    )
    assert any(
        n.question_type == "json_profile" and n.columns == {"archive": ["occurred_at"]}
        for n in seeded.evidence_needs
    )


def test_profiled_sources_receive_a_budgeted_decision_round_without_new_queries(
    agent3_evidence_fixture,
    tmp_path,
    monkeypatch,
):
    from app.domain.models import CoverageDecision
    from app.evidence import agent3_loop

    manager, source, schema, catalog, selection = _extended(agent3_evidence_fixture)
    plan = _plan(selection)
    coordinator = _coordinator(manager, source, tmp_path)
    pairs = []
    execute = coordinator.probe_service.execute

    def capture(request, **kwargs):
        outcome = execute(request, **kwargs)
        pairs.append((request, outcome))
        return outcome

    coordinator.probe_service.execute = capture
    monkeypatch.setattr(agent3_loop, "_saved_probe_outcomes", lambda *a, **kw: pairs)

    class DeferredProvider(MockProvider):
        def generate(self, request):
            payload = json.loads(request.prompt.split("Input artifact JSON:\n", 1)[1])
            bundle = payload["new_evidence_bundle"]
            items = bundle["items"]
            delta = {
                "evidence_ids": [i["evidence_id"] for i in items],
                "summary_ids": [i["summary_id"] for i in items],
                "finalize": True,
                "rationale": "Inspect first; decide on saved evidence next.",
            }
            if self.requests:
                if not bundle["bundle_id"].startswith("agent3-decision-"):
                    self.responses = [json.dumps(delta)]
                    return super().generate(request)
                assert (
                    payload["coverage_decision_work"]["mode"]
                    == "interpret_saved_evidence"
                )
                decisions = [
                    CoverageDecision(
                        item_id=item["item_id"],
                        disposition="unresolved",
                        rationale=(
                            "Observed references are stable; "
                            "the analysis scope still needs review."
                        ),
                        evidence_references=[items[0]["evidence_id"]]
                        if items
                        else ["column:archive.refs_json"],
                        basis="other",
                    )
                    for item in payload["coverage_decision_work"]["items"]
                ]
                if decisions and not items:
                    delta["evidence_ids"] = ["column:archive.refs_json"]
                delta["additions"] = [
                    {"kind": "coverage_decision", "value": d.model_dump(mode="json")}
                    for d in decisions
                ]
            self.responses = [json.dumps(delta)]
            return super().generate(request)

    provider = DeferredProvider()
    result = coordinator.run(
        schema=schema,
        catalog=catalog,
        process_selection=selection,
        initial_plan=plan,
        agent=BlueprintAgent(provider, execution_mode="llm"),
        policy=_policy(
            max_rounds_per_stage=4,
            max_requests_per_round=30,
            soft_max_total_cost_usd=None,
        ),
        run_id="coverage-test",
        dataset_id="blueprint_fixture",
        dataset_hash=manager.source_provenance("blueprint_fixture").sha256,
        run_directory=tmp_path / "run",
    )
    assert 2 <= len(provider.requests) <= 4
    assert len(result.checkpoint.rounds) == len(provider.requests)
    assert result.checkpoint.rounds[0].request_ids
    # A pure O2O controller decision may cite already inspected schema facts
    # without inventing a raw-result/summary pair or executing another query.
    assert any(not r.request_ids for r in result.checkpoint.rounds)
    assert result.checkpoint.budget_ledger.consumed.queries == len(pairs)
    assert result.checkpoint.budget_ledger.consumed.provider_calls == len(
        provider.requests
    )
    assert result.checkpoint.stop_reason == "executable_blueprint_ready_partial"
    assert result.checkpoint.investigation_summary["status"] == "partial"
    assert result.checkpoint.investigation_summary["cached_interpretation_rounds"] >= 1


def test_reference_object_accounting_does_not_hide_missing_event_links(
    agent3_evidence_fixture,
):
    from app.domain.models import JsonReferenceSource

    _, _, schema, _, selection = _extended(agent3_evidence_fixture)
    blueprint = _plan(selection).partial_blueprint_proposal
    blueprint.object_mappings.append(
        ObjectMapping(
            object_type="Asset",
            source_table="archive",
            object_id_expression="archive.refs_json",
            object_role="context",
            reference_sources=[
                JsonReferenceSource(
                    source_table="archive",
                    json_column="refs_json",
                    array_path="$",
                    value_prefix="Asset:",
                    evidence_references=["json:archive.refs_json"],
                )
            ],
        )
    )
    blueprint.event_mappings.append(
        EventMapping(
            event_type="Archive Occurred",
            activity_label="Archive Occurred",
            source_table="archive",
            event_id_expression="archive.id",
            timestamp_expression="archive.occurred_at",
        )
    )
    report = source_coverage(schema, blueprint, selection)
    missing = [i for i in report["items"] if i["item_id"].startswith("reference_link:")]
    assert len(missing) == 1 and missing[0]["status"] == "unresolved"
    issue = next(
        i for i in coverage_issues(report) if i.code == "semantic_relation_unaccounted"
    )
    assert coverage_evidence_needs(issue, schema)[0].question_type == "json_profile"
    blueprint.event_to_object_mappings.append(
        EventObjectMapping(
            event_type="Archive Occurred",
            object_type="Asset",
            object_id_expression="archive.refs_json",
            qualifier="observed_reference",
        )
    )
    after = source_coverage(schema, blueprint, selection)
    assert (
        next(i for i in after["items"] if i["item_id"] == missing[0]["item_id"])[
            "status"
        ]
        == "mapped"
    )


def test_cached_interpretation_requires_all_composite_clock_profiles(
    agent3_evidence_fixture,
    tmp_path,
    monkeypatch,
):
    from types import SimpleNamespace

    from test_agent3_evidence_loop import _initial_plan, _need

    from app.evidence import agent3_loop
    from app.evidence.budget import EvidenceBudgetTracker

    manager, source, schema, catalog, selection = agent3_evidence_fixture
    coordinator = _coordinator(manager, source, tmp_path)
    policy = _policy()
    dataset_hash = manager.source_provenance("blueprint_fixture").sha256
    need = _need().model_copy(
        update={
            "requesting_component": "source_coverage_decision",
            "columns": {"orders": ["occurred_at", "status"]},
        }
    )
    requests = coordinator.profiler.plan_tier2(
        need=need,
        catalog=catalog,
        run_id="cached-pair",
        dataset_id="blueprint_fixture",
        dataset_hash=dataset_hash,
        policy=policy,
    ).requests
    budget = EvidenceBudgetTracker(policy)
    pairs = [
        (
            r,
            coordinator.probe_service.execute(
                r,
                schema=schema,
                policy=policy,
                budget=budget,
                run_directory=tmp_path / "run",
            ),
        )
        for r in requests
    ]
    checkpoint = SimpleNamespace(
        rounds=[
            SimpleNamespace(
                evidence_ids=[o.summary.evidence_id for _, o in pairs],
                summary_ids=[o.summary.summary_id for _, o in pairs],
            )
        ]
    )
    plan = _initial_plan(selection).model_copy(update={"evidence_needs": [need]})
    monkeypatch.setattr(agent3_loop, "_saved_probe_outcomes", lambda *a, **kw: pairs)
    selected = agent3_loop._cached_decision_evidence(
        plan,
        checkpoint,
        tmp_path / "run",
        schema,
        "blueprint_fixture",
        dataset_hash,
        policy,
    )
    assert len(selected) == 2
    assert budget.ledger.consumed.queries == 2
    monkeypatch.setattr(
        agent3_loop,
        "_saved_probe_outcomes",
        lambda *a, **kw: pairs[:1],
    )
    assert not agent3_loop._cached_decision_evidence(
        plan,
        checkpoint,
        tmp_path / "run",
        schema,
        "blueprint_fixture",
        dataset_hash,
        policy,
    )
    assert budget.ledger.consumed.queries == 2


def test_coarse_activity_is_investigated_before_a3_finalization(
    agent3_evidence_fixture,
    tmp_path,
):
    from app.agents.blueprint import _coverage_decision_work

    manager, source, schema, catalog, selection = agent3_evidence_fixture
    schema.get_table("orders").metadata["activity_discriminator_profiles"] = [
        {
            "column": "status",
            "role_hint": "activity_hypothesis",
            "sample_values": ["A1", "A2"],
        }
    ]
    plan = _plan(selection)
    policy = _policy()
    checkpoint = _new_checkpoint(
        policy,
        plan,
        run_id="activities",
        initial_budget_ledger=None,
    )
    seeded = _coordinator(manager, source, tmp_path)._coverage_plan(
        plan,
        schema,
        catalog,
        selection,
        checkpoint,
        policy,
        BlueprintAgent(MockProvider(), execution_mode="llm"),
        "activities",
        "blueprint_fixture",
        manager.source_provenance("blueprint_fixture").sha256,
    )
    assert seeded.evidence_needs
    assert seeded.evidence_needs[0].columns == {"orders": ["status"]}
    assert seeded.evidence_needs[0].question_type == "top_values"
    work = _coverage_decision_work(schema, plan.partial_blueprint_proposal, selection)
    assert work["semantic_correctness"] == "not_established_by_source_accounting"


def test_coverage_omission_rejects_fabricated_evidence(agent3_evidence_fixture):
    import pytest

    from app.domain.models import CoverageDecision
    from app.evidence.agent3_loop import (
        Agent3EvidenceCoordinator,
        Agent3PlanValidationError,
    )

    _, _, schema, catalog, selection = agent3_evidence_fixture
    plan = _plan(selection)
    plan.partial_blueprint_proposal.coverage_decisions = [
        CoverageDecision(
            item_id="attribute:orders.status",
            disposition="unresolved",
            rationale="Its meaning is not yet established from the inspected column.",
            evidence_references=["column:orders.status"],
        )
    ]
    plan.executable_blueprint = plan.executable_blueprint.model_copy(
        update={
            "coverage_decisions": plan.partial_blueprint_proposal.coverage_decisions,
        }
    )
    kwargs = dict(
        expected_input_signature=artifact_signature(selection),
        previous=None,
        schema=schema,
        catalog=catalog,
        process_selection=selection,
        outcomes=[],
    )
    Agent3EvidenceCoordinator._validate_plan(plan, **kwargs)
    plan.partial_blueprint_proposal.coverage_decisions[0].evidence_references = [
        "evidence-ffffffffffffffffffffffff",
    ]
    with pytest.raises(Agent3PlanValidationError) as failure:
        Agent3EvidenceCoordinator._validate_plan(plan, **kwargs)
    assert failure.value.code == "coverage_decision_evidence_unavailable"


def test_cached_queue_rotates_source_groups_and_retains_items_beyond_batch(
    agent3_evidence_fixture,
    tmp_path,
):
    from datetime import UTC, datetime

    from app.agents.blueprint import _coverage_decision_work
    from app.domain.models import CoverageDecision
    from app.evidence.models import EvidenceRound, EvidenceStage

    manager, source, schema, catalog, selection = _extended(agent3_evidence_fixture)
    table = schema.get_table("archive")
    table.metadata["json_structure_profiles"] = [
        {
            "column": column,
            "reference_family_hypotheses": [
                {"array_path": "$", "value_prefix": f"{column}-{i}:"} for i in range(40)
            ],
        }
        for column in ("refs_json", "occurred_at", "id")
    ]
    plan = _plan(selection)
    policy = _policy(max_requests_per_round=1)
    checkpoint = _new_checkpoint(
        policy,
        plan,
        run_id="fair",
        initial_budget_ledger=None,
    )
    coordinator = _coordinator(manager, source, tmp_path)
    for issue in coverage_issues(
        source_coverage(
            schema,
            plan.partial_blueprint_proposal,
            selection,
        ),
        item_limit=None,
    ):
        for need in coverage_evidence_needs(issue, schema):
            for request in coordinator.profiler.plan_tier2(
                need=need,
                catalog=catalog,
                run_id="fair",
                dataset_id="blueprint_fixture",
                dataset_hash=manager.source_provenance("blueprint_fixture").sha256,
                policy=policy,
            ).requests:
                signature = evidence_request_signature(request)
                if signature not in checkpoint.seen_request_signatures:
                    checkpoint.seen_request_signatures.append(signature)

    def next_group(current):
        return coordinator._coverage_plan(
            current,
            schema,
            catalog,
            selection,
            checkpoint,
            policy,
            BlueprintAgent(MockProvider(), execution_mode="llm"),
            "fair",
            "blueprint_fixture",
            manager.source_provenance("blueprint_fixture").sha256,
        )

    visited = []
    for index in range(3):
        plan = next_group(plan)
        need = plan.evidence_needs[0]
        visited.append(need.columns["archive"][0])
        assert len(need.decision_item_ids) == 24
        work = _coverage_decision_work(
            schema,
            plan.partial_blueprint_proposal,
            selection,
            evidence_needs=plan.evidence_needs,
        )
        assert len(work["items"]) == 24
        assert work["total_pending_count"] >= 108
        assert work["omitted_pending_count"] >= 84
        checkpoint.rounds.append(
            EvidenceRound(
                round_id=f"cached-{index}",
                stage=EvidenceStage.AGENT_3,
                round_number=index + 1,
                status="completed",
                need_ids=[need.need_id],
                decision_item_ids=need.decision_item_ids,
                request_ids=[],
                policy_snapshot=policy,
                budget_ledger=checkpoint.budget_ledger,
                completed_at=datetime.now(UTC),
            )
        )
        if index == 0:
            # A partial response cannot keep the first source at the front.
            plan.partial_blueprint_proposal.coverage_decisions = [
                CoverageDecision(
                    item_id=item_id,
                    disposition="unresolved",
                    rationale="Stable source reference still needs a scope decision.",
                    evidence_references=["column:archive.refs_json"],
                )
                for item_id in need.decision_item_ids[:12]
            ]
    assert visited == ["refs_json", "occurred_at", "id"]
    # Table and clock groups also receive a first attempt before a reference
    # group receives its second attempt.
    for index in range(3, 5):
        plan = next_group(plan)
        need = plan.evidence_needs[0]
        checkpoint.rounds.append(
            EvidenceRound(
                round_id=f"cached-{index}",
                stage=EvidenceStage.AGENT_3,
                round_number=index + 1,
                status="completed",
                need_ids=[need.need_id],
                decision_item_ids=need.decision_item_ids,
                request_ids=[],
                policy_snapshot=policy,
                budget_ledger=checkpoint.budget_ledger,
                completed_at=datetime.now(UTC),
            )
        )
    next_plan = next_group(plan)
    assert next_plan.evidence_needs[0].columns == {"archive": ["refs_json"]}
    assert not set(next_plan.evidence_needs[0].decision_item_ids) & {
        d.item_id for d in plan.partial_blueprint_proposal.coverage_decisions
    }
    assert any(
        item_id.endswith("refs_json-39:")
        for item_id in next_plan.evidence_needs[0].decision_item_ids
    )  # Item rotation reaches families beyond the first 24-item batch.
    assert (
        source_coverage(schema, plan.partial_blueprint_proposal, selection)["counts"][
            "reference"
        ]["unresolved"]
        == 120
    )  # Explicit unresolved is not mapped.


def test_no_change_in_one_cached_group_does_not_stop_other_groups(
    agent3_evidence_fixture,
    tmp_path,
):
    manager, source, _, _, selection = _extended(agent3_evidence_fixture)
    with sqlite3.connect(source) as connection:
        for index in range(3):
            column = f"other_refs_{index}"
            connection.execute(f"ALTER TABLE archive ADD COLUMN {column} TEXT")
            connection.execute(
                f"UPDATE archive SET {column} = ?",
                (f'["R{index}:1"]',),
            )
    schema = manager.inspect_schema_discovery("blueprint_fixture")
    catalog = build_schema_evidence_catalog(schema)
    proposal = _plan(selection).partial_blueprint_proposal
    proposal.object_mappings.append(
        ObjectMapping(
            object_type="Archive",
            source_table="archive",
            object_id_expression="archive.id",
            object_role="primary",
        )
    )
    proposal.event_mappings.append(
        EventMapping(
            event_type="Archive Occurred",
            activity_label="Archive Occurred",
            source_table="archive",
            event_id_expression="archive.id",
            timestamp_expression="archive.occurred_at",
        )
    )
    proposal.event_to_object_mappings.append(
        EventObjectMapping(
            event_type="Archive Occurred",
            object_type="Archive",
            object_id_expression="archive.id",
            qualifier="record",
        )
    )
    plan = BlueprintDraft(
        partial_blueprint_proposal=proposal,
        finalize=True,
        rationale="Events are mapped; embedded reference identities need decisions.",
    ).to_envelope(artifact_signature(selection))

    class NoChangeProvider(MockProvider):
        def generate(self, request):
            payload = json.loads(request.prompt.split("Input artifact JSON:\n", 1)[1])
            items = payload["new_evidence_bundle"]["items"]
            self.responses = [
                json.dumps(
                    {
                        "finalize": True,
                        "rationale": "No supported mapping decision made.",
                        "evidence_ids": [i["evidence_id"] for i in items],
                        "summary_ids": [i["summary_id"] for i in items],
                    }
                )
            ]
            return super().generate(request)

    provider = NoChangeProvider()
    result = _coordinator(manager, source, tmp_path).run(
        schema=schema,
        catalog=catalog,
        process_selection=selection,
        initial_plan=plan,
        agent=BlueprintAgent(provider, execution_mode="llm"),
        policy=_policy(
            max_rounds_per_stage=10,
            max_rounds_per_run=12,
            max_requests_per_round=1,
            soft_max_total_cost_usd=None,
        ),
        run_id="fair-live-test",
        dataset_id="blueprint_fixture",
        dataset_hash=manager.source_provenance("blueprint_fixture").sha256,
        run_directory=tmp_path / "fair-live-test",
    )
    reused = [r for r in result.checkpoint.rounds if not r.request_ids]
    assert len(reused) >= 4
    assert len({r.need_ids[0] for r in reused}) == len(reused)
    assert result.checkpoint.budget_ledger.consumed.queries == 5
    assert result.checkpoint.budget_ledger.consumed.provider_calls <= 10
    assert result.checkpoint.investigation_summary["status"] == "partial"
    assert result.executable_blueprint is not None
    # Completion shares the final existing call with the last cached source
    # group. Counting a completion-only packet as an interpretation is not enough.
    reviewed_reference_ids = {
        item_id for r in reused for item_id in r.decision_item_ids
        if item_id.startswith("reference:")
    }
    assert reviewed_reference_ids == {
        "reference:archive.refs_json:$:Asset:",
        "reference:archive.refs_json:$:User:",
        *(f"reference:archive.other_refs_{i}:$:R{i}:" for i in range(3)),
    }
    assert result.checkpoint.stop_reason == "executable_blueprint_ready_partial"


def test_decision_batch_cannot_hide_work_using_unknown_item_ids(
    agent3_evidence_fixture,
):
    import pytest
    from test_agent3_evidence_loop import _initial_plan, _need

    from app.evidence.agent3_loop import Agent3PlanValidationError, _validate_needs

    _, _, schema, catalog, selection = agent3_evidence_fixture
    plan = _initial_plan(selection)
    plan.evidence_needs = [
        _need().model_copy(
            update={
                "decision_item_ids": ["reference:missing_table.payload:$:MadeUp:"],
            }
        )
    ]
    with pytest.raises(Agent3PlanValidationError) as failure:
        _validate_needs(plan, schema, catalog, selection)
    assert failure.value.code == "unknown_coverage_decision_item"
