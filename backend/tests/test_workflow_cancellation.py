from pathlib import Path
from threading import Event, Thread

import pytest
from fastapi.testclient import TestClient

from app.agents import CandidateProcessAgent
from app.llm.providers import MockProvider
from app.main import app
from app.workflow import router as workflow_router
from app.workflow.runner import (
    WorkflowCancellationConflictError,
    WorkflowRunCancelledError,
    WorkflowRunner,
)
from app.workflow.schemas import WorkflowRunRequest


class _DelayedCandidateAgent:
    def __init__(self, entered: Event, release: Event) -> None:
        self.entered = entered
        self.release = release
        self.delegate = CandidateProcessAgent(
            MockProvider(),
            execution_mode="mock",
        )
        self.last_trace = None

    def run(self, schema_context):
        self.entered.set()
        if not self.release.wait(timeout=5):
            raise TimeoutError("test did not release delayed Agent 1")
        result = self.delegate.run(schema_context)
        self.last_trace = self.delegate.last_trace
        return result


def test_running_workflow_cancels_at_next_safe_checkpoint(tmp_path: Path) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    entered = Event()
    release = Event()
    runner.candidate_process_agent = _DelayedCandidateAgent(entered, release)
    runner._configure_candidate_process_agent = lambda _config: None
    outcomes: list[object] = []

    def execute() -> None:
        try:
            outcomes.append(
                runner.create_run(
                    WorkflowRunRequest(
                        run_id="cancel-running",
                        manual_process_selection=False,
                        enable_repair=False,
                    )
                )
            )
        except Exception as exc:  # noqa: BLE001 - assert cooperative signal below
            outcomes.append(exc)

    thread = Thread(target=execute)
    thread.start()
    assert entered.wait(timeout=5)

    cancelled = runner.cancel_run("cancel-running")

    assert cancelled.status == "cancelled"
    assert cancelled.failure_reason is None
    assert cancelled.failure_details is not None
    assert cancelled.failure_details["category"] == "user_cancelled"
    assert cancelled.progress is not None
    assert cancelled.progress.workflow_status == "cancelled"
    assert cancelled.progress.current_stage_id is None
    assert cancelled.progress.finished_at is not None
    stages = {stage.stage_id: stage for stage in cancelled.progress.stages}
    assert stages["agent_1_candidate_processes"].status == "cancelled"

    release.set()
    thread.join(timeout=10)
    assert not thread.is_alive()
    assert len(outcomes) == 1
    assert isinstance(outcomes[0], WorkflowRunCancelledError)
    persisted = runner.get_run("cancel-running")
    assert persisted.status == "cancelled"
    assert persisted.current_step == "agent_1_candidate_processes"


def test_cancel_endpoint_confirms_waiting_run_and_is_idempotent(
    tmp_path: Path,
    monkeypatch,
) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    monkeypatch.setattr(workflow_router, "runner", runner)
    paused = runner.create_run(
        WorkflowRunRequest(
            run_id="cancel-waiting",
            manual_process_selection=True,
            enable_repair=False,
        )
    )
    assert paused.status == "waiting_for_process_selection"
    client = TestClient(app)

    first = client.post("/workflow/runs/cancel-waiting/cancel")
    second = client.post("/workflow/runs/cancel-waiting/cancel")
    status = client.get("/workflow/runs/cancel-waiting/status")

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["status"] == "cancelled"
    assert second.json()["status"] == "cancelled"
    assert status.json()["status"] == "cancelled"


def test_completed_run_cannot_be_cancelled(tmp_path: Path) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    completed = runner.create_run(
        WorkflowRunRequest(
            run_id="already-completed",
            manual_process_selection=False,
            enable_repair=False,
        )
    )
    assert completed.status == "completed"

    with pytest.raises(WorkflowCancellationConflictError):
        runner.cancel_run(completed.run_id)
