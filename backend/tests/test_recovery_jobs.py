import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from types import SimpleNamespace

import pytest

from app.domain.models import WorkflowRunState
from app.workflow.execution import isolated_execution
from app.workflow.jobs import JobQueue
from app.workflow.runner import WorkflowConfigurationError, WorkflowRunner
from app.workflow.schemas import RecoveryRequest, WorkflowRunRequest


def stopped_run(tmp_path):
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    state = runner.create_run(
        WorkflowRunRequest(run_id="parent", manual_process_selection=False)
    )
    assert state.status == "completed"
    state.status = "failed"
    state.failure_reason = "Simulated interruption after blueprint checkpoint"
    state.to_json_file(tmp_path / "runs/parent/workflow_state.json")
    return runner, state


def test_recovery_preserves_parent_and_skips_saved_llm_work(tmp_path, monkeypatch):
    runner, parent = stopped_run(tmp_path)
    original = (tmp_path / "runs/parent/workflow_state.json").read_bytes()
    monkeypatch.setattr(
        "app.agents.BlueprintAgent.run",
        lambda *a, **k: pytest.fail("Saved blueprint must be reused"),
    )
    child = runner.recover_run("parent", RecoveryRequest(acknowledge_new_attempt=True))
    assert child.status == "completed", child.failure_reason
    assert child.recovery_parent_run_id == "parent"
    assert child.recovery_depth == 1
    assert not any(t.llm_call_attempted for t in child.agent_traces)
    assert not any(
        t.agent_name in {"agent_1_candidate_processes", "agent_3_blueprint"}
        for t in child.agent_traces
    )
    assert child.extraction_blueprint == parent.extraction_blueprint
    assert (tmp_path / "runs/parent/workflow_state.json").read_bytes() == original
    assert (tmp_path / "runs" / child.run_id / "recovery.json").exists()


def test_recovery_requires_explicit_ack_and_unchanged_source(tmp_path, monkeypatch):
    runner, parent = stopped_run(tmp_path)
    with pytest.raises(WorkflowConfigurationError, match="Acknowledge"):
        runner.recover_run("parent", RecoveryRequest())
    changed = parent.dataset_provenance.model_copy(update={"sha256": "0" * 64})
    monkeypatch.setattr(runner.dataset_manager, "source_provenance", lambda *a: changed)
    with pytest.raises(WorkflowConfigurationError, match="Source changed"):
        runner.recover_run("parent", RecoveryRequest(acknowledge_new_attempt=True))


def test_recovery_depth_and_missing_checkpoint_are_bounded(tmp_path):
    runner, state = stopped_run(tmp_path)
    state.recovery_depth = 2
    state.to_json_file(tmp_path / "runs/parent/workflow_state.json")
    with pytest.raises(WorkflowConfigurationError, match="limit of two"):
        runner.recover_run("parent", RecoveryRequest(acknowledge_new_attempt=True))
    state.recovery_depth = 0
    state.process_selection = None
    state.to_json_file(tmp_path / "runs/parent/workflow_state.json")
    with pytest.raises(WorkflowConfigurationError, match="No accepted process"):
        runner.recover_run("parent", RecoveryRequest(acknowledge_new_attempt=True))


def test_execution_context_isolates_concurrent_configuration_and_trace():
    barrier = Barrier(2)

    class Runner:
        def __init__(self):
            for name in (
                "candidate_process_agent",
                "candidate_repair_agent",
                "process_selection_agent",
                "blueprint_agent",
                "sql_generation_agent",
                "validation_repair_agent",
            ):
                setattr(self, name, SimpleNamespace(last_trace=None))
            self.locks = {}

        @isolated_execution
        def execute(self, model):
            self.blueprint_agent.model = model
            self.blueprint_agent.last_trace = model
            self._llm_max_retries = len(model)
            barrier.wait(timeout=5)
            return (
                self.blueprint_agent.model,
                self.blueprint_agent.last_trace,
                self._llm_max_retries,
                self.locks,
            )

    runner = Runner()
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(runner.execute, ["first", "second"]))
    assert [r[:3] for r in results] == [("first", "first", 5), ("second", "second", 6)]
    assert all(r[3] is runner.locks for r in results)
    assert runner.blueprint_agent.last_trace is None


def test_job_receipt_persists_and_restart_never_replays_unknown_outcome(tmp_path):
    queue = JobQueue(workers=1, capacity=1)
    gate = Event()
    calls = []

    def work():
        calls.append(1)
        gate.wait(timeout=5)
        return SimpleNamespace(status="completed")

    try:
        receipt = queue.submit(tmp_path, "run", "create", {}, work)
        with pytest.raises(ValueError, match="active job"):
            queue.submit(tmp_path, "run", "create", {}, work)
        with pytest.raises(ValueError, match="capacity"):
            queue.submit(tmp_path, "other", "create", {}, work)
        queue.instance = "restarted"
        assert queue.get(tmp_path, receipt["job_id"])["status"] == "interrupted"
    finally:
        gate.set()
        queue.executor.shutdown(wait=True)
    assert calls == [1]
    assert queue.get(tmp_path, receipt["job_id"])["status"] == "finished"
    assert (
        json.loads((tmp_path / ".jobs" / f"{receipt['job_id']}.json").read_text())[
            "run_status"
        ]
        == "completed"
    )


def test_review_pause_does_not_export_invalid_blueprint(tmp_path):
    runner, state = stopped_run(tmp_path)
    # A real blocking validator finding, not a renamed successful export.
    from test_grounded_patches import time_fixture

    from app.domain.models import ValidationReport
    from app.validation.grounded_patches import declared_time_issues

    schema, blueprint = time_fixture()
    state.schema_context, state.extraction_blueprint = schema, blueprint
    state.config["enable_review_pause"] = True
    state.validation_report = ValidationReport(
        blueprint_consistency_validation=declared_time_issues(schema, blueprint)
    )
    # Exercise the real failed-stage snapshot, not only legacy runs without progress.
    progress = state.progress.model_dump()
    progress["workflow_status"] = "failed"
    progress["current_stage_id"] = progress["stages"][0]["stage_id"]
    progress["stages"][0]["status"] = "failed"
    state.progress = type(state.progress).model_validate(progress)
    runner._finalize_and_write_state(tmp_path / "runs/parent", state.config, state)
    reloaded = WorkflowRunState.from_json_file(
        tmp_path / "runs/parent/workflow_state.json"
    )
    assert reloaded.status == "waiting_for_review"
    assert reloaded.progress.workflow_status == "waiting_for_review"
    assert reloaded.progress.stages[0].status == "waiting"
    assert reloaded.validation_report.has_blocking_issues


def test_rejected_review_response_keeps_trace_without_approving_patch(tmp_path):
    from app.workflow.recovery import _request_review_with_audit

    runner = SimpleNamespace(_run_dir=lambda run_id: tmp_path / run_id)

    class Agent:
        last_trace = SimpleNamespace(model_dump=lambda **kwargs: {"total_tokens": 123})

        def _request_structured_output(self, *args, **kwargs):
            raise ValueError("Rejected fixture response")

    with pytest.raises(ValueError, match="Rejected"):
        _request_review_with_audit(runner, "test", Agent(), {})
    records = list((tmp_path / "test/review/requests").glob("*.json"))
    assert len(records) == 1
    assert json.loads(records[0].read_text())["trace"]["total_tokens"] == 123
    assert not json.loads(records[0].read_text())["approved"]


def test_manual_continuation_restores_both_repair_provider_configs(
    tmp_path, monkeypatch
):
    calls = []
    monkeypatch.setattr(
        WorkflowRunner,
        "_configure_candidate_repair_agent",
        lambda self, config, strategy: calls.append(("candidate", config.model)),
    )
    monkeypatch.setattr(
        WorkflowRunner,
        "_configure_hybrid_blueprint_repair_agent",
        lambda self, config: calls.append(("blueprint", config.model)),
    )
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    state = runner.create_run(
        WorkflowRunRequest(
            manual_process_selection=True,
            enable_candidate_repair=True,
            blueprint_repair_strategy="hybrid",
            enable_repair=True,
        )
    )
    calls.clear()
    state.config["agent_1"]["model"] = "saved-candidate-model"
    state.config["agent_3"]["model"] = "saved-blueprint-model"
    state.to_json_file(tmp_path / "runs" / state.run_id / "workflow_state.json")
    runner.select_process(
        state.run_id,
        selected_candidate_id=state.process_candidates.candidates[0].candidate_id,
    )
    assert calls == [
        ("candidate", "saved-candidate-model"),
        ("blueprint", "saved-blueprint-model"),
    ]


def test_recovery_api_rejects_exhausted_lineage_before_job_submission(monkeypatch):
    import importlib

    from fastapi import HTTPException

    from app.workflow.jobs import jobs

    router = importlib.import_module("app.workflow.router")
    monkeypatch.setattr(
        router.runner, "get_run", lambda _: SimpleNamespace(recovery_depth=2)
    )
    monkeypatch.setattr(jobs, "submit", lambda *args: pytest.fail("Must not enqueue"))
    with pytest.raises(HTTPException) as error:
        router.recover_workflow_run(
            "parent", RecoveryRequest(acknowledge_new_attempt=True)
        )
    assert error.value.status_code == 409
    assert "two explicit recovery attempts" in error.value.detail
