import json

import pytest
from test_agent1_evidence_loop import (
    _coordinator as a1_coordinator,
)
from test_agent1_evidence_loop import (
    _policy as a1_policy,
)
from test_agent1_evidence_loop import (
    _ScriptedRevisionAgent,
)
from test_agent1_evidence_loop import (
    agent1_evidence_fixture as agent1_evidence_fixture,
)
from test_agent3_evidence_loop import (
    _coordinator as a3_coordinator,
)
from test_agent3_evidence_loop import (
    _initial_plan,
    _ScriptedBlueprintAgent,
)
from test_agent3_evidence_loop import (
    _policy as a3_policy,
)
from test_agent3_evidence_loop import (
    agent3_evidence_fixture as agent3_evidence_fixture,
)
from test_evidence_probes import (
    _hash,
    _policy,
    _request,
)
from test_evidence_probes import (
    evidence_dataset as evidence_dataset,
)

from app.evidence.agent1_loop import artifact_signature
from app.evidence.agent3_loop import _component_payloads
from app.evidence.budget import EvidenceBudgetExceeded, EvidenceBudgetTracker
from app.evidence.models import (
    EvidenceInvocationStatus,
    EvidenceLoopCheckpoint,
    EvidenceLoopStatus,
    EvidenceNeed,
    EvidenceQuestionType,
    EvidenceResultShape,
    EvidenceStage,
)
from app.evidence.service import EvidenceProbeService, is_recoverable_probe_failure
from app.evidence.sql_sandbox import (
    EvidenceDatasetChangedError,
    EvidenceExecutionError,
    EvidenceSecurityError,
    EvidenceSQLSandbox,
)
from app.evidence.store import EvidenceStore


@pytest.mark.parametrize("code", ["query_timeout", "query_execution_failed"])
def test_failed_sql_is_charged_and_persisted_without_evidence(
    evidence_dataset, tmp_path, monkeypatch, code
):
    manager, external, source = evidence_dataset
    sandbox = EvidenceSQLSandbox([external])
    calls = []

    def failed(*args, **kwargs):
        calls.append(kwargs)
        raise EvidenceExecutionError(code, "Bounded SQL could not complete.")

    monkeypatch.setattr(sandbox, "execute", failed)
    clock = iter([1000.0, 1000.125])
    monkeypatch.setattr("app.evidence.service.monotonic", lambda: next(clock))
    policy = _policy(max_queries_per_run=1)
    budget = EvidenceBudgetTracker(policy)
    service = EvidenceProbeService(
        datasets=manager, sandbox=sandbox, store=EvidenceStore(tmp_path / "cache")
    )
    request = _request(
        EvidenceQuestionType.TOP_VALUES,
        ["orders"],
        {"orders": ["status"]},
        _hash(source),
    )
    schema = manager.inspect_schema_tier0("forgeflow")
    run = tmp_path / "run"
    with pytest.raises(EvidenceExecutionError, match="could not complete"):
        service.execute(
            request, schema=schema, policy=policy, budget=budget, run_directory=run
        )

    report = json.loads(next(run.glob("evidence/probes/*/execution.json")).read_text())
    assert report["status"] == "failed"
    assert report["error_code"] == code
    assert report["query_signature"].startswith("sha256:")
    assert report["evidence_id"] is None and report["summary_id"] is None
    assert report["actual_usage"]["queries"] == 1
    assert report["actual_usage"]["database_milliseconds"] == 125
    assert report["actual_usage"]["rows"] == 0
    assert budget.snapshot().consumed.queries == 1
    assert budget.snapshot().consumed.database_milliseconds == 125
    assert not budget.snapshot().reservations
    assert not list(run.glob("evidence/probes/*/raw_result.json"))
    assert not list(run.glob("evidence/probes/*/summary.json"))
    assert not list((tmp_path / "cache").glob("**/*.json"))

    another = request.model_copy(update={"parameters": {"limit": 9}})
    with pytest.raises(EvidenceBudgetExceeded, match="queries"):
        service.execute(
            another, schema=schema, policy=policy, budget=budget, run_directory=run
        )
    assert len(calls) == 1  # A failed query cannot open an uncharged retry path.


def test_timeout_overrun_retains_reservation_and_truthful_measured_usage(
    evidence_dataset, tmp_path, monkeypatch
):
    manager, external, source = evidence_dataset
    sandbox = EvidenceSQLSandbox([external])
    monkeypatch.setattr(
        sandbox,
        "execute",
        lambda *a, **k: (_ for _ in ()).throw(
            EvidenceExecutionError("query_timeout", "Time gate stopped the query.")
        ),
    )
    clock = iter([1000.0, 1000.25])
    monkeypatch.setattr("app.evidence.service.monotonic", lambda: next(clock))
    policy = _policy(
        max_queries_per_run=1,
        max_database_milliseconds=100,
        query_timeout_milliseconds=100,
    )
    budget = EvidenceBudgetTracker(policy)
    service = EvidenceProbeService(
        datasets=manager, sandbox=sandbox, store=EvidenceStore(tmp_path / "cache")
    )
    request = _request(
        EvidenceQuestionType.TOP_VALUES,
        ["orders"],
        {"orders": ["status"]},
        _hash(source),
    )
    run = tmp_path / "run"
    with pytest.raises(EvidenceExecutionError):
        service.execute(
            request,
            schema=manager.inspect_schema_tier0("forgeflow"),
            policy=policy,
            budget=budget,
            run_directory=run,
        )
    report = json.loads(next(run.glob("evidence/probes/*/execution.json")).read_text())
    assert report["actual_usage"]["database_milliseconds"] == 250
    assert budget.remaining().database_milliseconds == 0
    assert budget.remaining().queries == 0
    assert len(budget.snapshot().reservations) == 1
    assert policy.max_database_milliseconds == 100


@pytest.mark.parametrize(
    "error",
    [
        EvidenceDatasetChangedError("query_timeout", "Source changed."),
        EvidenceExecutionError("unexpected_execution_failure", "Unknown fault."),
        EvidenceSecurityError("query_timeout", "Rejected SQL."),
        RuntimeError("query_timeout"),
    ],
)
def test_nonrecoverable_failures_cannot_be_reclassified_by_message_or_code(error):
    assert not is_recoverable_probe_failure(error)


def test_a1_timeout_preserves_candidates_pending_work_and_audited_cost(
    agent1_evidence_fixture, tmp_path, monkeypatch
):
    manager, source, schema, catalog, candidates = agent1_evidence_fixture
    coordinator = a1_coordinator(manager, source, tmp_path)
    clock = iter([1000.0, 1000.125])
    monkeypatch.setattr("app.evidence.service.monotonic", lambda: next(clock))

    def failed(*a, **k):
        raise EvidenceExecutionError("query_timeout", "No new source proof.")

    monkeypatch.setattr(coordinator.probe_service.sandbox, "execute", failed)
    agent = _ScriptedRevisionAgent(["no_change"])
    policy = a1_policy()
    pending = EvidenceNeed(
        need_id="saved-source-clock",
        stage=EvidenceStage.AGENT_1,
        requesting_component="candidate",
        question_type=EvidenceQuestionType.TIMESTAMP_PROFILE,
        question="Which observed clock supports this candidate?",
        rationale="The source unit remains unknown.",
        decision_to_support="Retain only evidenced occurrence hints.",
        tables=["orders"],
        columns={"orders": ["occurred_at"]},
        expected_result_shape=EvidenceResultShape.DISTRIBUTION,
    )
    checkpoint = EvidenceLoopCheckpoint(
        loop_id="saved-a1-loop",
        stage=EvidenceStage.AGENT_1,
        policy_snapshot=policy,
        budget_ledger=EvidenceBudgetTracker(policy).snapshot(),
        artifact_signatures=[artifact_signature(candidates)],
        pending_evidence_needs=[pending],
    )
    result = coordinator.run(
        schema=schema,
        catalog=catalog,
        initial_candidates=candidates,
        agent=agent,
        policy=policy,
        run_id="a1-failed-probe",
        dataset_id="bounded_fixture",
        dataset_hash=manager.source_provenance("bounded_fixture").sha256,
        run_directory=tmp_path / "run",
        checkpoint=checkpoint,
    )
    assert result.candidates == candidates
    assert result.checkpoint.status is EvidenceLoopStatus.STOPPED
    assert result.checkpoint.stop_reason == "optional_probe_failed:query_timeout"
    invocation = result.checkpoint.invocations[-1]
    assert invocation.status is EvidenceInvocationStatus.FAILED
    assert invocation.evidence_id is None
    assert invocation.actual_usage.queries == 1
    assert invocation.actual_usage.database_milliseconds == 125
    assert result.checkpoint.rounds[0].evidence_ids == []
    assert result.checkpoint.budget_ledger.consumed.queries == 1
    assert result.checkpoint.pending_evidence_needs == [pending]
    assert agent.calls == 0
    saved = list(
        (tmp_path / "run").glob("evidence/agent_1/round_*/*failed-execution.json")
    )
    assert len(saved) == 1


@pytest.mark.parametrize("code", ["query_timeout", "query_execution_failed"])
def test_a3_known_failed_blocking_probe_is_diagnostic_and_remains_unresolved(
    agent3_evidence_fixture, tmp_path, monkeypatch, code
):
    manager, source, schema, catalog, selection = agent3_evidence_fixture
    coordinator = a3_coordinator(manager, source, tmp_path)

    def failed(*a, **k):
        raise EvidenceExecutionError(
            code, "Bounded probe could not establish the clock."
        )

    monkeypatch.setattr(coordinator.probe_service.sandbox, "execute", failed)

    def preserve_unresolved(current, bundle, signature, round_number):
        assert not bundle.items  # Diagnostics are never supplied as source facts.
        assert bundle.probe_failures[0].code == code
        assert current.executable_blueprint is None
        return current.model_copy(
            update={
                "input_artifact_signature": signature,
                "preserved_component_keys": list(
                    _component_payloads(current.partial_blueprint_proposal)
                ),
            }
        )

    agent = _ScriptedBlueprintAgent(preserve_unresolved)
    result = coordinator.run(
        schema=schema,
        catalog=catalog,
        process_selection=selection,
        initial_plan=_initial_plan(selection),
        agent=agent,
        policy=a3_policy(),
        run_id="a3-failed-probe",
        dataset_id="blueprint_fixture",
        dataset_hash=manager.source_provenance("blueprint_fixture").sha256,
        run_directory=tmp_path / "run",
    )
    assert result.executable_blueprint is None
    assert agent.calls == 1
    assert result.planning_envelope.evidence_needs[0].blocking
    assert result.checkpoint.budget_ledger.consumed.queries == 1
    assert result.checkpoint.invocations[0].status is EvidenceInvocationStatus.FAILED
    assert result.checkpoint.invocations[0].evidence_id is None
    assert not result.checkpoint.rounds[0].evidence_ids
    assert result.checkpoint.stop_reason == "no_op_revision"


@pytest.mark.parametrize(
    "error",
    [
        EvidenceExecutionError("unknown_fault", "Unexpected failure."),
        EvidenceSecurityError("sqlite_authorizer_rejected", "Unsafe query."),
        EvidenceDatasetChangedError("dataset_changed", "Source changed."),
        RuntimeError("Unknown application failure."),
        KeyboardInterrupt("User cancelled the probe."),
    ],
)
def test_a1_fatal_faults_still_abort_without_provider_calls(
    agent1_evidence_fixture, tmp_path, monkeypatch, error
):
    manager, source, schema, catalog, candidates = agent1_evidence_fixture
    coordinator = a1_coordinator(manager, source, tmp_path)

    def failed(*a, **k):
        raise error

    monkeypatch.setattr(coordinator.probe_service.sandbox, "execute", failed)
    agent = _ScriptedRevisionAgent(["no_change"])
    with pytest.raises(type(error), match=str(error)):
        coordinator.run(
            schema=schema,
            catalog=catalog,
            initial_candidates=candidates,
            agent=agent,
            policy=a1_policy(),
            run_id="a1-fatal-probe",
            dataset_id="bounded_fixture",
            dataset_hash=manager.source_provenance("bounded_fixture").sha256,
            run_directory=tmp_path / "run",
        )
    assert agent.calls == 0


def test_compiler_change_cannot_reuse_old_raw_or_statistics_cache(
    evidence_dataset, tmp_path
):
    manager, external, source = evidence_dataset
    service = EvidenceProbeService(
        datasets=manager,
        sandbox=EvidenceSQLSandbox([external]),
        store=EvidenceStore(tmp_path / "cache"),
    )
    request = _request(
        EvidenceQuestionType.TOP_VALUES,
        ["orders"],
        {"orders": ["status"]},
        _hash(source),
    )
    schema = manager.inspect_schema_tier0("forgeflow")
    policy = _policy(cache_enabled=True, cache_raw_results=True, cache_statistics=True)
    budget = EvidenceBudgetTracker(policy)
    run = tmp_path / "run"
    first = service.execute(
        request, schema=schema, policy=policy, budget=budget, run_directory=run
    )
    cached = service.execute(
        request, schema=schema, policy=policy, budget=budget, run_directory=run
    )
    assert cached.execution.actual_usage.queries == 0

    compiler = service.compiler

    class RevisedCompiler:
        def compile(self, *args):
            query = compiler.compile(*args)
            return query.model_copy(update={"sql": query.sql.replace("DESC", "ASC")})

    service.compiler = RevisedCompiler()
    changed = service.execute(
        request, schema=schema, policy=policy, budget=budget, run_directory=run
    )
    assert changed.execution.query_signature != first.execution.query_signature
    assert changed.execution.actual_usage.queries == 1
    assert budget.snapshot().consumed.queries == 2
    assert changed.raw_result is not None
    assert changed.raw_result.normalized_query != first.raw_result.normalized_query
