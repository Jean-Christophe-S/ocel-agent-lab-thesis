from datetime import timedelta
from pathlib import Path
from threading import Event, Thread

from app.agents import BlueprintAgent, CandidateProcessAgent
from app.llm.providers import MockProvider
from app.workflow.progress import activate_stage, fail_active_stage
from app.workflow.runner import WorkflowRunner
from app.workflow.schemas import WorkflowRunRequest


def test_controller_can_activate_previously_skipped_stage_and_persist_failure(tmp_path):
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    state = runner.create_run(
        WorkflowRunRequest(
            run_id="reenter-stage", manual_process_selection=False, enable_repair=False
        )
    )
    assert state.status == "completed"
    previous_finish = state.updated_at
    activate_stage(
        state, "agent_3_evidence", now=previous_finish + timedelta(seconds=1)
    )
    assert state.progress.current_stage_id == "agent_3_evidence"
    assert state.progress.workflow_status == "running"
    assert (
        next(
            s for s in state.progress.stages if s.stage_id == "agent_3_evidence"
        ).finished_at
        is None
    )
    fail_active_stage(
        state,
        description="preserve the actual failure",
        now=previous_finish + timedelta(seconds=2),
    )
    assert state.status == "failed"
    assert state.progress.workflow_status == "failed"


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


class _DelayedBlueprintAgent:
    def __init__(self, entered: Event, release: Event) -> None:
        self.entered = entered
        self.release = release
        self.delegate = BlueprintAgent(
            MockProvider(),
            execution_mode="deterministic",
        )
        self.last_trace = None

    def run(self, schema_context, process_selection):
        self.entered.set()
        if not self.release.wait(timeout=5):
            raise TimeoutError("test did not release delayed Agent 3")
        result = self.delegate.run(schema_context, process_selection)
        self.last_trace = self.delegate.last_trace
        return result


class _FailingBlueprintAgent:
    last_trace = None

    def run(self, _schema_context, _process_selection):
        raise RuntimeError("simulated Agent 3 failure")


def test_agent_1_running_checkpoint_precedes_later_stages(tmp_path: Path) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    entered = Event()
    release = Event()
    runner.candidate_process_agent = _DelayedCandidateAgent(entered, release)
    runner._configure_candidate_process_agent = lambda _config: None
    results: list[object] = []

    thread = Thread(
        target=lambda: results.append(
            runner.create_run(
                WorkflowRunRequest(
                    run_id="delayed-agent-1",
                    manual_process_selection=False,
                    enable_repair=False,
                )
            )
        )
    )
    thread.start()
    assert entered.wait(timeout=5)

    persisted = runner.get_run("delayed-agent-1")
    assert persisted.progress is not None
    assert persisted.progress.current_stage_id == "agent_1_candidate_processes"
    assert persisted.progress.workflow_status == "running"
    stages = {stage.stage_id: stage for stage in persisted.progress.stages}
    assert stages["schema_context"].status == "completed"
    assert stages["agent_1_candidate_processes"].status == "running"
    assert stages["process_selection"].status == "pending"
    assert stages["agent_3_blueprint"].status == "pending"
    assert stages["agent_4_sql_generation"].status == "pending"
    running_revision = persisted.progress.revision

    release.set()
    thread.join(timeout=10)
    assert not thread.is_alive()
    assert len(results) == 1
    completed = runner.get_run("delayed-agent-1")
    assert completed.status == "completed"
    assert completed.progress is not None
    assert completed.progress.revision > running_revision
    assert completed.progress.current_stage_id is None
    assert completed.progress.finished_at is not None


def test_manual_resume_persists_waiting_then_agent_3_running(
    tmp_path: Path,
) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    paused = runner.create_run(
        WorkflowRunRequest(
            run_id="delayed-manual-resume",
            manual_process_selection=True,
            enable_repair=False,
        )
    )
    assert paused.progress is not None
    assert paused.progress.current_stage_id == "manual_process_selection"
    assert paused.progress.workflow_status == "waiting_for_process_selection"
    paused_revision = paused.progress.revision

    entered = Event()
    release = Event()
    runner.blueprint_agent = _DelayedBlueprintAgent(entered, release)
    runner._configure_blueprint_agent = lambda _config: None
    results: list[object] = []
    thread = Thread(
        target=lambda: results.append(
            runner.select_process(paused.run_id, "Order-to-Cash")
        )
    )
    thread.start()
    assert entered.wait(timeout=5)

    persisted = runner.get_run(paused.run_id)
    assert persisted.progress is not None
    assert persisted.progress.revision > paused_revision
    assert persisted.progress.current_stage_id == "agent_3_blueprint"
    stages = {stage.stage_id: stage for stage in persisted.progress.stages}
    assert stages["manual_process_selection"].status == "completed"
    assert stages["process_selection"].status == "completed"
    assert stages["candidate_coverage_validation"].status == "completed"
    assert stages["agent_3_blueprint"].status == "running"
    assert stages["agent_4_sql_generation"].status == "pending"

    release.set()
    thread.join(timeout=10)
    assert not thread.is_alive()
    assert len(results) == 1
    completed = runner.get_run(paused.run_id)
    assert completed.status == "completed"
    assert completed.progress is not None
    assert completed.progress.workflow_status == "completed"


def test_agent_failure_is_terminal_and_does_not_activate_later_stages(
    tmp_path: Path,
) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    paused = runner.create_run(
        WorkflowRunRequest(
            run_id="failed-progress",
            manual_process_selection=True,
            enable_repair=False,
        )
    )
    runner.blueprint_agent = _FailingBlueprintAgent()
    runner._configure_blueprint_agent = lambda _config: None

    failed = runner.select_process(paused.run_id, "Order-to-Cash")

    assert failed.status == "failed"
    assert failed.progress is not None
    assert failed.progress.workflow_status == "failed"
    assert failed.progress.current_stage_id == "agent_3_blueprint"
    assert failed.progress.finished_at is not None
    stages = {stage.stage_id: stage for stage in failed.progress.stages}
    assert stages["agent_3_blueprint"].status == "failed"
    assert stages["agent_4_sql_generation"].status == "pending"
    assert stages["sql_execution"].status == "pending"
    assert not any(
        stage.status in {"running", "waiting"} for stage in failed.progress.stages
    )
    assert runner.get_run(paused.run_id).progress == failed.progress
