import sqlite3
from pathlib import Path

import pytest

from app.agents.candidate_process import CandidateProcessAgent
from app.datasets.manager import DatasetManager
from app.domain.models import (
    ProcessCandidate,
    ProcessCandidateList,
    SchemaContext,
    SchemaEvidenceCatalog,
)
from app.evidence.agent1_loop import (
    Agent1EvidenceCoordinator,
    Agent1EvidenceLoopError,
    CandidateRevisionApplicator,
    _guard_stop_reason,
    artifact_signature,
)
from app.evidence.budget import EvidenceBudgetTracker
from app.evidence.models import (
    CandidateEvidenceRevisionEnvelope,
    CandidateRevisionOperation,
    CandidateRevisionPlan,
    CompactEvidenceBundle,
    EvidenceAccessScope,
    EvidenceBudgetRequest,
    EvidenceInvocationRecord,
    EvidenceInvocationStatus,
    EvidenceLoopCheckpoint,
    EvidenceLoopStatus,
    EvidenceNeed,
    EvidencePolicy,
    EvidenceQuestionType,
    EvidenceRequest,
    EvidenceResultShape,
    EvidenceStage,
)
from app.evidence.profiling import EvidenceProfiler
from app.evidence.service import EvidenceProbeService
from app.evidence.signatures import stable_signature
from app.evidence.sql_sandbox import EvidenceExecutionError, EvidenceSQLSandbox
from app.evidence.store import EvidenceStore
from app.llm.providers import MockProvider
from app.validation.schema_evidence import build_schema_evidence_catalog
from app.workflow.runner import WorkflowRunner
from app.workflow.schemas import WorkflowRunRequest


@pytest.fixture
def agent1_evidence_fixture(
    tmp_path: Path,
) -> tuple[
    DatasetManager,
    Path,
    SchemaContext,
    SchemaEvidenceCatalog,
    ProcessCandidateList,
]:
    registry = tmp_path / "registry"
    external = tmp_path / "external"
    dataset = registry / "bounded_fixture"
    dataset.mkdir(parents=True)
    (dataset / "dataset.yaml").write_text(
        "\n".join(
            [
                "id: bounded_fixture",
                "name: Bounded Evidence Fixture",
                "description: Generic provider-free Agent 1 fixture.",
                "database: source.sqlite",
                "source_type: sqlite",
                "relative_source_path: bounded_fixture/source.sqlite",
                "development_only: false",
                "tags: [test]",
                "tables: {}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    source = external / "bounded_fixture" / "source.sqlite"
    source.parent.mkdir(parents=True)
    with sqlite3.connect(source) as connection:
        connection.executescript(
            """
            CREATE TABLE orders (
                order_id INTEGER PRIMARY KEY,
                status TEXT,
                occurred_at TEXT
            );
            INSERT INTO orders VALUES
                (1, 'new', '2026-01-01T10:00:00Z'),
                (2, 'done', '2026-01-02T10:00:00Z');
            """
        )
    manager = DatasetManager(registry, external)
    schema = manager.inspect_schema_tier0("bounded_fixture")
    catalog = build_schema_evidence_catalog(schema)
    candidates = ProcessCandidateList(
        candidates=[
            ProcessCandidate(
                name="Order Handling",
                description="Handle orders through a recorded status change.",
                relevant_tables=["orders"],
                main_object_types=["Order"],
                possible_event_types=[],
                confidence=0.6,
                assumptions=[],
                risks=[],
            )
        ]
    )
    return manager, source, schema, catalog, candidates


class _ScriptedRevisionAgent:
    execution_mode = "mock"
    last_trace = None

    def __init__(self, actions: list[str]) -> None:
        self.actions = actions
        self.bundles = []
        self.calls = 0
        self.current_candidate_id = ""

    def propose_evidence_revision(
        self,
        candidates,
        evidence_bundle,
        *,
        input_artifact_signature,
        round_number,
    ):
        del candidates
        self.calls += 1
        self.bundles.append(evidence_bundle)
        action = self.actions[self.calls - 1]
        operations = []
        needs = []
        if action == "add_event":
            evidence = next(
                item
                for item in evidence_bundle.items
                if item.probe_type is EvidenceQuestionType.TIMESTAMP_PROFILE
            )
            operations = [
                CandidateRevisionOperation(
                    operation_id=f"add-event-{round_number}",
                    action="add_event_hint",
                    candidate_id=self.current_candidate_id,
                    evidence_ids=[evidence.evidence_id],
                    summary_ids=[evidence.summary_id],
                    rationale="A populated occurrence timestamp supports the hint.",
                    event_type="Order Occurred",
                    source_table="orders",
                    timestamp_column="occurred_at",
                    confidence=0.9,
                )
            ]
        elif action == "request_status_values":
            needs = [
                EvidenceNeed(
                    need_id="status-values",
                    stage=EvidenceStage.AGENT_1,
                    requesting_component="candidate:order-handling",
                    question_type=EvidenceQuestionType.TOP_VALUES,
                    question="Which bounded status values occur?",
                    rationale="Status diversity may reveal lifecycle boundaries.",
                    decision_to_support="Whether to revise the event vocabulary.",
                    tables=["orders"],
                    columns={"orders": ["status"]},
                    expected_result_shape=EvidenceResultShape.DISTRIBUTION,
                )
            ]
        elif action == "request_timestamp_again":
            needs = [
                EvidenceNeed(
                    need_id="timestamp-again",
                    stage=EvidenceStage.AGENT_1,
                    requesting_component="candidate:order-handling",
                    question_type=EvidenceQuestionType.TIMESTAMP_PROFILE,
                    question="Repeat the occurrence timestamp profile?",
                    rationale="Used to verify request-signature deduplication.",
                    decision_to_support="Whether duplicate work is prevented.",
                    tables=["orders"],
                    columns={"orders": ["occurred_at"]},
                    expected_result_shape=EvidenceResultShape.DISTRIBUTION,
                )
            ]
        return CandidateEvidenceRevisionEnvelope(
            revision_plan=CandidateRevisionPlan(
                plan_id=f"plan-{round_number}",
                input_artifact_signature=input_artifact_signature,
                operations=operations,
                triggering_evidence_ids=[
                    item.evidence_id for item in evidence_bundle.items
                ],
                triggering_summary_ids=[
                    item.summary_id for item in evidence_bundle.items
                ],
            ),
            evidence_needs=needs,
            unresolved_decisions=(
                ["Status semantics remain unresolved."] if needs else []
            ),
            rationale="Apply only evidence-linked additive changes.",
        )


class _FailOnceProbeService:
    def __init__(self, delegate: EvidenceProbeService) -> None:
        self.delegate = delegate
        self.failed = False

    def execute(self, *args, **kwargs):
        if not self.failed:
            self.failed = True
            raise EvidenceExecutionError(
                "query_timeout",
                "Simulated transient deterministic probe timeout.",
            )
        return self.delegate.execute(*args, **kwargs)


def _coordinator(
    manager: DatasetManager,
    source: Path,
    tmp_path: Path,
) -> Agent1EvidenceCoordinator:
    return Agent1EvidenceCoordinator(
        profiler=EvidenceProfiler(),
        probe_service=EvidenceProbeService(
            datasets=manager,
            sandbox=EvidenceSQLSandbox([source.parent]),
            store=EvidenceStore(tmp_path / "cache"),
        ),
    )


def _policy(**updates) -> EvidencePolicy:
    return EvidencePolicy(
        enabled=True,
        enhanced_profiling_enabled=True,
        adaptive_evidence_enabled=True,
        max_requests_per_round=3,
    ).model_copy(update=updates)


def test_targeted_candidate_revision_uses_timestamp_evidence(
    agent1_evidence_fixture,
    tmp_path: Path,
) -> None:
    manager, source, schema, catalog, candidates = agent1_evidence_fixture
    agent = _ScriptedRevisionAgent(["add_event"])
    agent.current_candidate_id = candidates.candidates[0].candidate_id

    result = _coordinator(manager, source, tmp_path).run(
        schema=schema,
        catalog=catalog,
        initial_candidates=candidates,
        agent=agent,
        policy=_policy(),
        run_id="targeted-revision",
        dataset_id="bounded_fixture",
        dataset_hash=manager.source_provenance("bounded_fixture").sha256,
        run_directory=tmp_path / "run",
    )

    revised = result.candidates.candidates[0]
    assert revised.possible_event_types == ["Order Occurred"]
    assert revised.event_hints[0].timestamp_column == "occurred_at"
    assert result.checkpoint.stop_reason == "issue_resolved"
    assert result.checkpoint.candidate_lineage[0].changed is True
    assert result.checkpoint.budget_ledger.consumed.queries == 3


def test_second_round_contains_only_new_targeted_evidence(
    agent1_evidence_fixture,
    tmp_path: Path,
) -> None:
    manager, source, schema, catalog, candidates = agent1_evidence_fixture
    agent = _ScriptedRevisionAgent(["request_status_values", "no_change"])
    agent.current_candidate_id = candidates.candidates[0].candidate_id

    result = _coordinator(manager, source, tmp_path).run(
        schema=schema,
        catalog=catalog,
        initial_candidates=candidates,
        agent=agent,
        policy=_policy(),
        run_id="two-rounds",
        dataset_id="bounded_fixture",
        dataset_hash=manager.source_provenance("bounded_fixture").sha256,
        run_directory=tmp_path / "run",
    )

    assert agent.calls == 2
    assert len(agent.bundles[0].items) == 3
    assert len(agent.bundles[1].items) == 1
    assert agent.bundles[1].items[0].probe_type is EvidenceQuestionType.TOP_VALUES
    assert not (
        {item.summary_id for item in agent.bundles[0].items}
        & {item.summary_id for item in agent.bundles[1].items}
    )
    assert result.checkpoint.stop_reason == "no_op_revision"
    assert len(result.checkpoint.rounds) == 2


def test_enhanced_only_mode_does_not_execute_adaptive_round(
    agent1_evidence_fixture,
    tmp_path: Path,
) -> None:
    manager, source, schema, catalog, candidates = agent1_evidence_fixture
    agent = _ScriptedRevisionAgent(["request_status_values"])
    agent.current_candidate_id = candidates.candidates[0].candidate_id

    result = _coordinator(manager, source, tmp_path).run(
        schema=schema,
        catalog=catalog,
        initial_candidates=candidates,
        agent=agent,
        policy=_policy(adaptive_evidence_enabled=False),
        run_id="enhanced-only",
        dataset_id="bounded_fixture",
        dataset_hash=manager.source_provenance("bounded_fixture").sha256,
        run_directory=tmp_path / "run",
    )

    assert agent.calls == 1
    assert result.checkpoint.stop_reason == "adaptive_evidence_disabled"
    assert result.checkpoint.budget_ledger.consumed.queries == 3


def test_identical_request_signature_never_repeats_a_query(
    agent1_evidence_fixture,
    tmp_path: Path,
) -> None:
    manager, source, schema, catalog, candidates = agent1_evidence_fixture
    agent = _ScriptedRevisionAgent(["request_timestamp_again"])
    agent.current_candidate_id = candidates.candidates[0].candidate_id

    result = _coordinator(manager, source, tmp_path).run(
        schema=schema,
        catalog=catalog,
        initial_candidates=candidates,
        agent=agent,
        policy=_policy(),
        run_id="deduplicated-request",
        dataset_id="bounded_fixture",
        dataset_hash=manager.source_provenance("bounded_fixture").sha256,
        run_directory=tmp_path / "run",
    )

    assert agent.calls == 1
    assert result.checkpoint.stop_reason == "identical_request_signature"
    assert result.checkpoint.budget_ledger.consumed.queries == 3


def test_completed_candidate_revision_resumes_from_signed_round_artifact(
    agent1_evidence_fixture,
    tmp_path: Path,
) -> None:
    manager, source, schema, catalog, candidates = agent1_evidence_fixture
    first_agent = _ScriptedRevisionAgent(["add_event"])
    first_agent.current_candidate_id = candidates.candidates[0].candidate_id
    coordinator = _coordinator(manager, source, tmp_path)
    run_directory = tmp_path / "run"
    first = coordinator.run(
        schema=schema,
        catalog=catalog,
        initial_candidates=candidates,
        agent=first_agent,
        policy=_policy(),
        run_id="signed-resume",
        dataset_id="bounded_fixture",
        dataset_hash=manager.source_provenance("bounded_fixture").sha256,
        run_directory=run_directory,
    )
    resumed_agent = _ScriptedRevisionAgent(["no_change"])
    resumed_agent.current_candidate_id = candidates.candidates[0].candidate_id

    resumed = coordinator.run(
        schema=schema,
        catalog=catalog,
        initial_candidates=candidates,
        agent=resumed_agent,
        policy=_policy(),
        run_id="signed-resume",
        dataset_id="bounded_fixture",
        dataset_hash=manager.source_provenance("bounded_fixture").sha256,
        run_directory=run_directory,
        checkpoint=first.checkpoint,
    )

    assert resumed.candidates == first.candidates
    assert resumed_agent.calls == 0
    assert resumed.checkpoint.stop_reason == "no_evidence_needs"


def test_invalid_probe_stops_optional_exploration_preserving_candidates(
    agent1_evidence_fixture, tmp_path, monkeypatch
):
    from app.evidence.probes import EvidenceProbeCompilerError

    manager, source, schema, catalog, candidates = agent1_evidence_fixture
    coordinator = _coordinator(manager, source, tmp_path)

    def rejected(*args, **kwargs):
        raise EvidenceProbeCompilerError("Probe requires exactly one table.")

    monkeypatch.setattr(coordinator.probe_service, "execute", rejected)
    agent = _ScriptedRevisionAgent(["no_change"])
    result = coordinator.run(
        schema=schema,
        catalog=catalog,
        initial_candidates=candidates,
        agent=agent,
        policy=_policy(),
        run_id="invalid-probe",
        dataset_id="bounded_fixture",
        dataset_hash=manager.source_provenance("bounded_fixture").sha256,
        run_directory=tmp_path / "run",
    )
    assert result.candidates == candidates
    assert result.checkpoint.status is EvidenceLoopStatus.STOPPED
    assert result.checkpoint.stop_reason == "invalid_probe_request"
    assert result.checkpoint.invocations[-1].status is EvidenceInvocationStatus.FAILED
    assert agent.calls == 0


def test_legacy_interrupted_deterministic_probe_round_resumes_without_provider_call(
    agent1_evidence_fixture,
    tmp_path: Path,
    monkeypatch,
) -> None:
    manager, source, schema, catalog, candidates = agent1_evidence_fixture
    delegate = _coordinator(manager, source, tmp_path).probe_service
    coordinator = Agent1EvidenceCoordinator(
        profiler=EvidenceProfiler(),
        probe_service=_FailOnceProbeService(delegate),
    )
    agent = _ScriptedRevisionAgent(["no_change"])
    agent.current_candidate_id = candidates.candidates[0].candidate_id
    checkpoints = []
    run_directory = tmp_path / "run"

    # Emulate a persisted pre-fix interruption; new bounded failures stop safely.
    with monkeypatch.context() as legacy:
        legacy.setattr(
            "app.evidence.agent1_loop.is_recoverable_probe_failure", lambda _: False
        )
        with pytest.raises(EvidenceExecutionError, match="transient"):
            coordinator.run(
                schema=schema,
                catalog=catalog,
                initial_candidates=candidates,
                agent=agent,
                policy=_policy(),
                run_id="probe-resume",
                dataset_id="bounded_fixture",
                dataset_hash=manager.source_provenance("bounded_fixture").sha256,
                run_directory=run_directory,
                on_checkpoint=lambda checkpoint: checkpoints.append(
                    checkpoint.model_copy(deep=True)
                ),
            )

    interrupted = checkpoints[-1]
    assert interrupted.status is EvidenceLoopStatus.INTERRUPTED
    assert interrupted.invocations[-1].error_code == "query_timeout"
    resumed = coordinator.run(
        schema=schema,
        catalog=catalog,
        initial_candidates=candidates,
        agent=agent,
        policy=_policy(),
        run_id="probe-resume",
        dataset_id="bounded_fixture",
        dataset_hash=manager.source_provenance("bounded_fixture").sha256,
        run_directory=run_directory,
        checkpoint=interrupted,
    )

    assert len(resumed.checkpoint.rounds) == 2
    assert resumed.checkpoint.rounds[0].status == "interrupted"
    assert resumed.checkpoint.rounds[1].round_id.endswith("resume-02")
    assert resumed.checkpoint.rounds[1].status == "completed"
    assert resumed.checkpoint.budget_ledger.consumed.queries == 3
    assert agent.calls == 1


def test_artifact_a_b_a_oscillation_is_detected() -> None:
    policy = _policy()
    signature_a = stable_signature({"artifact": "a"})
    signature_b = stable_signature({"artifact": "b"})
    checkpoint = EvidenceLoopCheckpoint(
        loop_id="oscillation",
        stage=EvidenceStage.AGENT_1,
        status=EvidenceLoopStatus.RUNNING,
        policy_snapshot=policy,
        budget_ledger=EvidenceBudgetTracker(policy).snapshot(),
        artifact_signatures=[signature_a, signature_b],
    )

    reason = _guard_stop_reason(
        checkpoint,
        input_signature=signature_b,
        output_signature=signature_a,
        decision_signature=stable_signature({"decision": "return-to-a"}),
        triple=stable_signature({"triple": "return-to-a"}),
        changed=True,
        has_needs=True,
    )

    assert reason == "artifact_oscillation"


def test_budget_exhaustion_stops_without_discarding_candidates(
    agent1_evidence_fixture,
    tmp_path: Path,
) -> None:
    manager, source, schema, catalog, candidates = agent1_evidence_fixture
    agent = _ScriptedRevisionAgent(["no_change"])
    agent.current_candidate_id = candidates.candidates[0].candidate_id

    result = _coordinator(manager, source, tmp_path).run(
        schema=schema,
        catalog=catalog,
        initial_candidates=candidates,
        agent=agent,
        policy=_policy(max_queries_per_run=1),
        run_id="budget-stop",
        dataset_id="bounded_fixture",
        dataset_hash=manager.source_provenance("bounded_fixture").sha256,
        run_directory=tmp_path / "run",
    )

    assert result.candidates == candidates
    assert result.checkpoint.status is EvidenceLoopStatus.STOPPED
    assert result.checkpoint.stop_reason == "budget_queries"
    assert agent.calls == 0


def test_no_permitted_probe_stops_without_mutating_candidate(
    agent1_evidence_fixture,
    tmp_path: Path,
) -> None:
    manager, source, schema, catalog, _candidates = agent1_evidence_fixture
    candidates = ProcessCandidateList(
        candidates=[
            ProcessCandidate(
                name="Unavailable Scope",
                description="A provider proposed only an unknown source table.",
                relevant_tables=["unknown_table"],
                main_object_types=["Unknown"],
                possible_event_types=[],
                confidence=0.1,
            )
        ]
    )
    agent = _ScriptedRevisionAgent(["no_change"])
    agent.current_candidate_id = candidates.candidates[0].candidate_id

    result = _coordinator(manager, source, tmp_path).run(
        schema=schema,
        catalog=catalog,
        initial_candidates=candidates,
        agent=agent,
        policy=_policy(),
        run_id="no-probe",
        dataset_id="bounded_fixture",
        dataset_hash=manager.source_provenance("bounded_fixture").sha256,
        run_directory=tmp_path / "run",
    )

    assert result.candidates == candidates
    assert result.checkpoint.stop_reason == "no_permitted_probe"
    assert result.checkpoint.budget_ledger.consumed.queries == 0
    assert agent.calls == 0


def test_unknown_in_flight_provider_call_is_never_repeated(
    agent1_evidence_fixture,
    tmp_path: Path,
) -> None:
    manager, source, schema, catalog, candidates = agent1_evidence_fixture
    policy = _policy()
    signature = stable_signature({"provider": "unknown-outcome"})
    checkpoint = EvidenceLoopCheckpoint(
        loop_id="agent1-evidence-resume",
        stage=EvidenceStage.AGENT_1,
        status=EvidenceLoopStatus.INTERRUPTED,
        policy_snapshot=policy,
        budget_ledger=EvidenceBudgetTracker(policy).snapshot(),
        artifact_signatures=[artifact_signature(candidates)],
        invocations=[
            EvidenceInvocationRecord(
                invocation_id="provider-in-flight",
                kind="provider",
                signature=signature,
                status=EvidenceInvocationStatus.IN_FLIGHT,
                round_number=1,
                provider="mocked-provider",
                model="mocked-model",
            )
        ],
    )
    agent = _ScriptedRevisionAgent(["no_change"])
    agent.current_candidate_id = candidates.candidates[0].candidate_id

    result = _coordinator(manager, source, tmp_path).run(
        schema=schema,
        catalog=catalog,
        initial_candidates=candidates,
        agent=agent,
        policy=policy,
        run_id="resume",
        dataset_id="bounded_fixture",
        dataset_hash=manager.source_provenance("bounded_fixture").sha256,
        run_directory=tmp_path / "run",
        checkpoint=checkpoint,
    )

    assert agent.calls == 0
    assert result.checkpoint.stop_reason == "unknown_provider_outcome"


def test_candidate_patch_cannot_expand_scope_without_timestamp_profile(
    agent1_evidence_fixture,
) -> None:
    manager, _source, schema, catalog, candidates = agent1_evidence_fixture
    provenance = manager.source_provenance("bounded_fixture")
    request = EvidenceRequest(
        request_id="wrong-probe",
        need_id="wrong-probe",
        run_id="invalid-plan",
        stage=EvidenceStage.AGENT_1,
        dataset_id="bounded_fixture",
        dataset_hash=provenance.sha256,
        policy_version="1.0",
        probe_version="1.0",
        probe_type=EvidenceQuestionType.NULL_DISTRIBUTION,
        tier=1,
        tables=["orders"],
        columns={"orders": ["occurred_at"]},
        expected_result_shape=EvidenceResultShape.DISTRIBUTION,
        access_scope=EvidenceAccessScope(run_id="invalid-plan"),
        budget_request=EvidenceBudgetRequest(),
    )
    evidence_id = "evidence-" + "1" * 24
    summary_id = "summary-" + "2" * 24
    envelope = CandidateEvidenceRevisionEnvelope(
        revision_plan=CandidateRevisionPlan(
            plan_id="invalid-plan",
            input_artifact_signature=artifact_signature(candidates),
            operations=[
                CandidateRevisionOperation(
                    operation_id="unsupported-addition",
                    action="add_event_hint",
                    candidate_id=candidates.candidates[0].candidate_id or "",
                    evidence_ids=[evidence_id],
                    summary_ids=[summary_id],
                    rationale="The wrong probe cannot support an event hint.",
                    event_type="Order Occurred",
                    source_table="orders",
                    timestamp_column="occurred_at",
                    confidence=0.7,
                )
            ],
        ),
        rationale="Invalid test patch.",
    )
    outcome = _fake_outcome(request, evidence_id, summary_id)

    with pytest.raises(Agent1EvidenceLoopError, match="timestamp-profile"):
        CandidateRevisionApplicator().apply(
            candidates=candidates,
            envelope=envelope,
            schema=schema,
            catalog=catalog,
            requests=[request],
            outcomes=[outcome],
            policy=_policy(),
        )


def test_workflow_flags_preserve_manual_selection_and_use_no_real_provider(
    tmp_path: Path,
) -> None:
    provider = MockProvider()
    runner = WorkflowRunner(output_root=tmp_path / "runs", llm_provider=provider)

    state = runner.create_run(
        WorkflowRunRequest(
            run_id="evidence-manual",
            manual_process_selection=True,
            enable_evidence=True,
            enable_enhanced_profiling=True,
            enable_adaptive_evidence=True,
        )
    )

    assert state.status == "waiting_for_process_selection"
    assert state.agent_1_evidence_checkpoint is not None
    assert state.agent_1_evidence_checkpoint["stop_reason"] == "no_op_revision"
    assert state.process_candidates is not None
    assert len(provider.requests) == 0
    assert state.config["evidence"]["enabled"] is True
    assert state.config_snapshot["evidence"]["adaptive_evidence_enabled"] is True
    run_dir = tmp_path / "runs" / state.run_id
    assert (run_dir / "evidence" / "agent_1" / "checkpoint.json").is_file()
    assert (run_dir / "evidence" / "agent_1" / "final_candidates.json").is_file()


def test_candidate_revision_agent_returns_only_structured_patch() -> None:
    candidates = ProcessCandidateList(
        candidates=[
            ProcessCandidate(
                name="Single Table Process",
                description="A bounded structured-response fixture.",
                relevant_tables=["orders"],
                main_object_types=["Order"],
                possible_event_types=[],
                confidence=0.5,
            )
        ]
    )
    bundle = CompactEvidenceBundle(
        bundle_id="bundle-1",
        stage=EvidenceStage.AGENT_1,
        round_number=1,
        items=[],
        selection_digest=stable_signature({"bundle": 1}),
    )
    expected = CandidateEvidenceRevisionEnvelope(
        revision_plan=CandidateRevisionPlan(
            plan_id="structured-plan",
            input_artifact_signature=artifact_signature(candidates),
            operations=[],
        ),
        rationale="No bounded change is supported.",
    )
    provider = MockProvider(response=expected.to_json())
    agent = CandidateProcessAgent(provider, execution_mode="llm")

    result = agent.propose_evidence_revision(
        candidates,
        bundle,
        input_artifact_signature=artifact_signature(candidates),
        round_number=1,
    )

    assert result == expected
    assert len(provider.requests) == 1
    assert "targeted_candidate_evidence_revision" in provider.requests[0].prompt
    assert "return_patch_not_candidate_list" in provider.requests[0].prompt


def _fake_outcome(request, evidence_id: str, summary_id: str):
    from app.evidence.models import (
        EvidenceBudgetLedger,
        EvidenceCacheStatus,
        EvidenceProbeExecution,
        EvidenceProbeStatus,
        EvidenceResourceUsage,
        StatisticalEvidenceSummary,
    )
    from app.evidence.service import EvidenceProbeOutcome

    summary = StatisticalEvidenceSummary(
        summary_id=summary_id,
        evidence_id=evidence_id,
        raw_result_digest="sha256:" + "0" * 64,
        method="test",
        method_version="1.0",
        metrics={},
    )
    execution = EvidenceProbeExecution(
        execution_id="test-execution",
        request_id=request.request_id,
        request_signature="sha256:" + "3" * 64,
        status=EvidenceProbeStatus.COMPLETED,
        cache_status=EvidenceCacheStatus.MISS,
        evidence_id=evidence_id,
        summary_id=summary_id,
        budget_ledger=EvidenceBudgetLedger(policy_version="1.0"),
        remaining_budget=EvidenceResourceUsage(),
    )
    return EvidenceProbeOutcome(execution=execution, summary=summary, raw_result=None)
