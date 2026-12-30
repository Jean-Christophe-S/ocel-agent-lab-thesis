"""Existing rounds acquire complete tuple proofs without sacrificing ordinary work."""

# Parametrized native source fixture is imported for pytest argument injection.
# ruff: noqa: F811

import json
import sqlite3
from types import SimpleNamespace

import pytest
from test_occurrence_associations import observations  # noqa: F401

from app.agents.sql_generation import SQLGenerationAgent
from app.evidence.agent1_loop import artifact_signature
from app.evidence.agent3_loop import Agent3EvidenceCoordinator, _component_payloads
from app.evidence.association_proofs import supplement_association_proofs
from app.evidence.budget import EvidenceBudgetTracker
from app.evidence.models import (
    BlueprintPlanningEnvelope,
    EvidenceLoopCheckpoint,
    EvidenceNeed,
    EvidencePolicy,
    PartialBlueprintProposal,
)
from app.evidence.profiling import EvidenceProfiler, EvidenceProfilingError
from app.evidence.service import EvidenceProbeService
from app.evidence.signatures import evidence_request_signature, stable_signature
from app.evidence.sql_sandbox import (
    EvidenceDatasetChangedError,
    EvidenceExecutionError,
    EvidenceSecurityError,
    EvidenceSQLSandbox,
)
from app.evidence.store import EvidenceStore
from app.llm.providers import MockProvider
from app.validation.schema_evidence import build_schema_evidence_catalog
from app.validation.sql_execution import SQLExecutionTool
from app.validation.verified_associations import apply_verified_occurrence_associations
from app.workflow.evidence_observability import evidence_round_detail


def _inputs(fixture, **updates):
    manager, schema, source, selection, blueprint, names, columns, _ = fixture
    policy = EvidencePolicy(enabled=True, adaptive_evidence_enabled=True, **updates)
    budget = EvidenceBudgetTracker(policy)
    checkpoint = EvidenceLoopCheckpoint(
        loop_id="proof-test",
        stage="agent_3",
        policy_snapshot=policy,
        budget_ledger=budget.snapshot(),
    )
    catalog = build_schema_evidence_catalog(schema)
    need = EvidenceNeed(
        need_id="ordinary-clock",
        stage="agent_3",
        requesting_component="event:Reading",
        question_type="timestamp_profile",
        tables=[names[0]],
        columns={names[0]: [columns[2]]},
        expected_result_shape="distribution",
        question="Inspect this existing event clock.",
        rationale="Ordinary work first.",
        decision_to_support="Review the mapped source clock.",
    )
    common = dict(
        catalog=catalog,
        policy=policy,
        run_id="queue-native",
        dataset_id="unfamiliar",
        dataset_hash=manager.source_provenance("unfamiliar").sha256,
    )
    ordinary_plan = EvidenceProfiler().plan_tier2(need=need, **common)
    args = dict(
        schema=schema,
        selection=selection,
        proposal=blueprint,
        profiler=EvidenceProfiler(),
        checkpoint=checkpoint,
        budget=budget,
        ordinary_requests=ordinary_plan.requests,
        **common,
    )
    return args, need, ordinary_plan


def _acquire(fixture, args, requests):
    manager, schema, source, selection, _, _, _, _ = fixture
    run_dir = source.parent / args["run_id"]
    service = EvidenceProbeService(
        datasets=manager,
        sandbox=EvidenceSQLSandbox([source.parent.parent]),
        store=EvidenceStore(source.parent / "cache"),
    )
    for request in requests:
        outcome = service.execute(
            request,
            schema=schema,
            policy=args["policy"],
            budget=args["budget"],
            run_directory=run_dir,
        )
        assert outcome.execution.status == "completed"
    state = SimpleNamespace(
        schema_context=schema,
        process_selection=selection,
        dataset_id="unfamiliar",
        dataset_provenance=manager.source_provenance("unfamiliar"),
    )
    return state, run_dir


def test_native_queue_recovers_reference_union_without_events_or_provider_calls(
    observations,
):
    manager, schema, source, _, blueprint, _, _, _ = observations
    original_source = source.read_bytes()
    args, _, _ = _inputs(observations)
    plans, needs, audit = supplement_association_proofs(**args)
    assert len(plans) == len(needs) == 4
    assert all(n.requesting_component == "occurrence_association_proof" for n in needs)
    assert audit["provider_calls_added"] == 0 and not audit["source_identity_certified"]
    assert {p.requests[0].probe_type.value for p in plans} == {
        "candidate_key",
        "source_overlap",
        "join_cardinality",
    }
    before = SQLExecutionTool(manager).execute_generated_sql(
        "unfamiliar", SQLGenerationAgent().run(schema, blueprint)
    )
    state, run_dir = _acquire(
        observations, args, args["ordinary_requests"] + [p.requests[0] for p in plans]
    )
    updated, certification = apply_verified_occurrence_associations(
        state, blueprint, run_dir
    )
    assert len(certification["bindings"]) == 1
    after = SQLExecutionTool(manager).execute_generated_sql(
        "unfamiliar", SQLGenerationAgent().run(schema, updated)
    )
    for table in ("events", "objects"):
        original = next(
            r.materialized_rows for r in before if r.intermediate_table_name == table
        )
        revised = next(
            r.materialized_rows for r in after if r.intermediate_table_name == table
        )
        assert revised == original
    links = next(
        r.materialized_rows
        for r in after
        if r.intermediate_table_name == "event_object_relations"
    )
    assert len([r for r in links if r["qualifier"] == "reference"]) == 4
    assert args["budget"].snapshot().consumed.provider_calls == 0
    assert source.read_bytes() == original_source


@pytest.mark.parametrize("constraint", ["budget", "slots", "no_round", "disabled"])
def test_queue_never_steals_ordinary_admission_or_opens_extra_round(
    observations, constraint
):
    changes = {"max_queries_per_run": 1} if constraint == "budget" else {}
    if constraint == "slots":
        changes["max_requests_per_round"] = 1
    args, _, _ = _inputs(observations, **changes)
    original = [r.model_dump(mode="json") for r in args["ordinary_requests"]]
    if constraint == "no_round":
        args["ordinary_requests"] = []
    if constraint == "disabled":
        args["policy"].adaptive_evidence_enabled = False
    plans, _, audit = supplement_association_proofs(**args)
    assert not plans
    if constraint not in {"no_round", "disabled"}:
        assert [
            r.model_dump(mode="json") for r in args["ordinary_requests"]
        ] == original
    if constraint != "disabled":
        expected = {
            "budget": "deferred_hard_budget",
            "slots": "deferred_request_cap",
            "no_round": "deferred_no_fresh_acquisition_round",
        }[constraint]
        assert all(
            e["status"] == expected and e["unmet_reason"] for e in audit["obligations"]
        )
    assert args["budget"].snapshot().consumed.queries == 0


def test_saved_signatures_deduplicate_but_cannot_certify_without_native_pairs(
    observations,
):
    args, _, _ = _inputs(observations)
    first, _, _ = supplement_association_proofs(**args)
    args["checkpoint"].seen_request_signatures = [
        evidence_request_signature(p.requests[0]) for p in first
    ]
    plans, _, audit = supplement_association_proofs(**args)
    assert not plans and all(
        e["status"] == "previously_attempted" for e in audit["obligations"]
    )
    state, run_dir = _acquire(observations, args, args["ordinary_requests"])
    updated, certification = apply_verified_occurrence_associations(
        state, observations[4], run_dir
    )
    assert updated == observations[4] and not certification["bindings"]


@pytest.mark.parametrize("fault", ["ambiguous_tuple", "truncated_proof"])
def test_acquired_ambiguous_or_truncated_proofs_cannot_add_links(observations, fault):
    _, schema, source, _, blueprint, names, _, _ = observations
    if fault == "ambiguous_tuple":
        with sqlite3.connect(source) as db:
            row = db.execute(f"SELECT * FROM {names[0]} LIMIT 1").fetchone()
            db.execute(f"INSERT INTO {names[0]} VALUES (?,?,?,?,?,?)", (*row[:-1], 1))
        schema.get_table(names[0]).row_count = 4
    args, _, _ = _inputs(
        observations,
        **({"max_rows_per_query": 1} if fault == "truncated_proof" else {}),
    )
    plans, _, _ = supplement_association_proofs(**args)
    state, run_dir = _acquire(
        observations, args, args["ordinary_requests"] + [p.requests[0] for p in plans]
    )
    updated, certification = apply_verified_occurrence_associations(
        state, blueprint, run_dir
    )
    assert updated == blueprint and not certification["bindings"]


def test_rejected_supplemental_planning_is_deferred_without_losing_ordinary_work(
    observations,
):
    args, _, _ = _inputs(observations)

    class RejectSupplemental(EvidenceProfiler):
        def plan_tier2(self, **kwargs):
            raise EvidenceProfilingError("Typed proof is unsupported by this profiler.")

    args["profiler"] = RejectSupplemental()
    plans, _, audit = supplement_association_proofs(**args)
    assert not plans and args["ordinary_requests"]
    assert all(
        e["status"] == "deferred_unsupported_probe" for e in audit["obligations"]
    )
    assert args["budget"].snapshot().consumed.queries == 0


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "oversized",
        "timeout",
        "source_changed",
        "security",
        "ordinary_timeout",
        "unexpected",
        "summary_cap",
        "tight_prompt",
        "stale_ordinary",
        "stale_timeout",
    ],
)
def test_existing_round_preserves_ordinary_work_and_surfaces_proof_attempts(
    observations,
    fault,
):
    manager, schema, source, selection, blueprint, _, _, _ = observations
    # Native clock profile has 39 AST nodes; tuple proofs have 85--112.
    changes = {"max_ast_nodes": 50} if fault == "oversized" else {}
    if fault == "summary_cap":
        changes["max_evidence_bundle_summaries"] = 1
    if fault == "tight_prompt":
        changes["max_prompt_tokens"] = 6_000
    args, need, _ = _inputs(observations, max_rounds_per_stage=1, **changes)
    initial = BlueprintPlanningEnvelope(
        plan_id="before",
        input_artifact_signature=artifact_signature(selection),
        partial_blueprint_proposal=PartialBlueprintProposal.from_blueprint(blueprint),
        executable_blueprint=blueprint,
        evidence_needs=[need],
        rationale="Inspect ordinary clock.",
    )

    class ScriptedAgent:
        execution_mode = "llm" if fault == "tight_prompt" else "mock"
        last_trace = None
        calls = 0
        llm_provider = MockProvider()

        def evidence_revision_prompt_upper_bound(
            self, _current, bundle, *_args, **_kwargs
        ):
            assert len(bundle.items) == 1
            return len(bundle.to_json().encode("utf-8"))

        def revise_evidence_plan(
            self, current, bundle, *_args, input_artifact_signature, round_number
        ):
            self.calls += 1
            assert len(bundle.items) == 1
            assert bundle.items[0].evidence_id == (
                "evidence-"
                + evidence_request_signature(args["ordinary_requests"][0]).removeprefix(
                    "sha256:"
                )[:24]
            )
            assert not bundle.probe_failures
            return BlueprintPlanningEnvelope(
                plan_id="after",
                input_artifact_signature=input_artifact_signature,
                partial_blueprint_proposal=current.partial_blueprint_proposal,
                executable_blueprint=blueprint,
                preserved_component_keys=list(
                    _component_payloads(current.partial_blueprint_proposal)
                ),
                evidence_ids=[i.evidence_id for i in bundle.items],
                summary_ids=[i.summary_id for i in bundle.items],
                rationale=(
                    "Keep mappings while acquired source proofs "
                    "remain separately certified."
                ),
            )

    agent = ScriptedAgent()
    run_dir = source.parent / args["run_id"]
    native_service = EvidenceProbeService(
        datasets=manager,
        sandbox=EvidenceSQLSandbox([source.parent.parent]),
        store=EvidenceStore(source.parent / "cache"),
    )

    class Service:
        def execute(self, request, **kwargs):
            supplemental = request.need_id.startswith("association-proof-")
            if supplemental and request.probe_type.value == "join_cardinality":
                if fault == "source_changed":
                    raise EvidenceDatasetChangedError(
                        "dataset_changed", "Source changed during proof."
                    )
                if fault == "security":
                    raise EvidenceSecurityError(
                        "source_forbidden", "Source access denied."
                    )
                if fault in {"timeout", "stale_timeout"}:
                    raise EvidenceExecutionError(
                        "query_timeout", "Bounded proof timeout."
                    )
                if fault == "unexpected":
                    raise RuntimeError("Unexpected programmer error.")
            if not supplemental and fault == "ordinary_timeout":
                raise EvidenceExecutionError(
                    "query_timeout", "Ordinary request timeout."
                )
            return native_service.execute(request, **kwargs)

    coordinator = Agent3EvidenceCoordinator(
        profiler=EvidenceProfiler(),
        probe_service=Service(),
    )
    kwargs = dict(
        schema=schema,
        catalog=args["catalog"],
        process_selection=selection,
        initial_plan=initial,
        agent=agent,
        policy=args["policy"],
        run_id=args["run_id"],
        dataset_id="unfamiliar",
        dataset_hash=args["dataset_hash"],
        run_directory=run_dir,
    )
    if fault in {"stale_ordinary", "stale_timeout"}:
        request = args["ordinary_requests"][0]
        outcome = native_service.execute(
            request,
            schema=schema,
            policy=args["policy"],
            budget=args["budget"],
            run_directory=run_dir,
        )
        checkpoint = args["checkpoint"]
        checkpoint.blueprint_planning_envelope = initial
        checkpoint.artifact_signatures = [artifact_signature(initial)]
        checkpoint.budget_ledger = args["budget"].snapshot()
        checkpoint.seen_result_digests = [
            stable_signature(
                {
                    "request": evidence_request_signature(request),
                    "method": outcome.summary.method,
                    "metrics": outcome.summary.metrics,
                    "raw_result_digest": outcome.summary.raw_result_digest,
                }
            )
        ]
        kwargs["checkpoint"] = checkpoint
    if fault in {"source_changed", "security", "unexpected"}:
        with pytest.raises(
            (EvidenceDatasetChangedError, EvidenceSecurityError, RuntimeError)
        ):
            coordinator.run(**kwargs)
        assert agent.calls == 0
        return
    result = coordinator.run(**kwargs)
    if fault in {"stale_ordinary", "stale_timeout"}:
        assert agent.calls == 0
        assert result.checkpoint.stop_reason == "no_new_evidence"
        assert len(result.checkpoint.seen_result_digests) >= 4
        detail = evidence_round_detail(
            args["run_id"], run_dir, "agent_3", result.checkpoint.rounds[0].round_id
        )
        assert len(detail.controller_proofs) == 4
        assert detail.statistical_summaries
        return
    if fault == "ordinary_timeout":
        assert agent.calls == 0
        assert result.checkpoint.stop_reason == "optional_probe_failed:query_timeout"
        return
    assert agent.calls == len(result.checkpoint.rounds) == 1
    round_ = result.checkpoint.rounds[0]
    assert len(round_.request_ids) == 5
    detail = evidence_round_detail(args["run_id"], run_dir, "agent_3", round_.round_id)
    assert len(detail.probes) == 5 and len(detail.controller_proofs) == 4
    assert all(
        p["origin"] == "deterministic_controller" for p in detail.controller_proofs
    )
    if fault in {"oversized", "timeout"}:
        failed = [p for p in detail.controller_proofs if p["status"] == "probe_failed"]
        assert failed and all(p["error_code"] for p in failed)
        assert all("Ordinary work continues" in p["unmet_reason"] for p in failed)
        assert result.executable_blueprint == blueprint
        state = SimpleNamespace(
            schema_context=schema,
            process_selection=selection,
            dataset_id="unfamiliar",
            dataset_provenance=manager.source_provenance("unfamiliar"),
        )
        updated, audit = apply_verified_occurrence_associations(
            state, blueprint, run_dir
        )
        assert updated == blueprint and not audit["bindings"]
    else:
        assert all(
            p["execution_status"] == "completed" for p in detail.controller_proofs
        )
        assert all(
            "separate controller" in p["unmet_reason"] for p in detail.controller_proofs
        )
    assert any(
        q["requesting_component"] == "occurrence_association_proof"
        for q in detail.questions
    )
    saved = json.loads(
        (run_dir / "evidence/agent_3/round_01/evidence_needs.json").read_text()
    )
    query_needs = [
        item
        for item in saved["needs"]
        if item["requesting_component"] != "source_o2o_decision"
    ]
    o2o_needs = [
        item
        for item in saved["needs"]
        if item["requesting_component"] == "source_o2o_decision"
    ]
    # A free controller review shares this round; it must not acquire SQL or
    # displace the ordinary clock request or any of the four tuple proofs.
    assert len(query_needs) == 5
    assert {item["need_id"] for item in query_needs} == {
        item["need_id"] for item in detail.probes
    }
    assert (
        sum(
            item["requesting_component"] == "occurrence_association_proof"
            for item in query_needs
        )
        == 4
    )
    assert any(item["need_id"] == need.need_id for item in query_needs)
    assert len(o2o_needs) <= 1
    assert all(item["decision_item_ids"] for item in o2o_needs)
    assert not (
        {item["need_id"] for item in o2o_needs}
        & {item["need_id"] for item in detail.probes}
    )
    assert {item["request_id"] for item in detail.probes} == set(round_.request_ids)
    assert len(set(round_.request_ids)) == 5
    assert result.checkpoint.budget_ledger.consumed.queries <= 5
    assert "raw_probe_results" not in detail.model_dump_json()
    assert detail.provider["calls"] == 0
    assert not agent.llm_provider.requests
    assert (
        result.checkpoint.investigation_summary["association_proof_queue"][
            "queued_request_count"
        ]
        == 4
    )
