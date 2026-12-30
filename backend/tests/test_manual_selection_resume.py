import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.agents import BlueprintAgent
from app.config import load_config
from app.domain.models import WorkflowRunMetadata, WorkflowRunState
from app.llm.types import LLMProviderError, LLMRequest
from app.main import app
from app.workflow import router as workflow_router
from app.workflow.runner import (
    WorkflowConfigurationError,
    WorkflowRunner,
    _effective_agent_configs,
)
from app.workflow.schemas import WorkflowRunRequest


class FailingProvider:
    provider_name = "xai"
    model = "grok-4.5"
    temperature = 0.0
    max_tokens = 8192

    def __init__(self, category: str = "timeout") -> None:
        self.category = category
        self.calls = 0

    def generate(self, request: LLMRequest):
        self.calls += 1
        if self.category == "model_unavailable_or_no_access":
            raise LLMProviderError(
                "The requested xAI model is unavailable or inaccessible.",
                provider="xai",
                model=self.model,
                status_code=404,
                category="model_unavailable_or_no_access",
                retryable=False,
                attempt_count=1,
            )
        raise LLMProviderError(
            "xAI request timed out. Try again later.",
            provider="xai",
            model=self.model,
            category="timeout",
            retryable=True,
            attempt_count=2,
        )


def _runner_with_failing_agent_3(
    tmp_path: Path,
    category: str = "timeout",
) -> tuple[WorkflowRunner, FailingProvider]:
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    provider = FailingProvider(category)
    runner.blueprint_agent = BlueprintAgent(provider, execution_mode="llm")
    runner._configure_blueprint_agent = lambda _config: None  # type: ignore[method-assign]
    return runner, provider


def test_agent_3_timeout_after_manual_selection_is_terminal_and_persisted(
    tmp_path: Path,
) -> None:
    runner, provider = _runner_with_failing_agent_3(tmp_path)
    paused = runner.create_run(
        WorkflowRunRequest(manual_process_selection=True, run_id="timeout-resume")
    )

    failed = runner.select_process(paused.run_id, "Order-to-Cash")

    assert provider.calls == 1
    assert failed.status == "failed"
    assert failed.current_step == "agent_3_blueprint"
    assert failed.failure_details is not None
    assert failed.failure_details["category"] == "timeout"
    assert failed.failure_details["retryable"] is True
    assert failed.failure_details["attempt_count"] == 2
    assert failed.failure_details["stage"] == "agent_3_blueprint"
    assert failed.agent_traces[-1].provider_error is not None
    assert failed.agent_traces[-1].provider_attempt_count == 2

    reloaded = runner.get_run(paused.run_id)
    assert reloaded.status == "failed"
    assert reloaded.failure_details == failed.failure_details
    assert reloaded.process_selection is not None
    assert reloaded.manual_process_selection_consumed is True


def test_model_not_found_after_manual_selection_is_terminal(
    tmp_path: Path,
) -> None:
    runner, provider = _runner_with_failing_agent_3(
        tmp_path,
        "model_unavailable_or_no_access",
    )
    paused = runner.create_run(
        WorkflowRunRequest(manual_process_selection=True, run_id="model-not-found")
    )

    failed = runner.select_process(paused.run_id, "Order-to-Cash")

    assert provider.calls == 1
    assert failed.status == "failed"
    assert failed.failure_details is not None
    assert failed.failure_details["category"] == "model_unavailable_or_no_access"
    assert failed.failure_details["retryable"] is False


def test_selection_api_returns_persisted_failed_run_instead_of_500(
    tmp_path: Path,
    monkeypatch,
) -> None:
    runner, _provider = _runner_with_failing_agent_3(tmp_path)
    monkeypatch.setattr(workflow_router, "runner", runner)
    client = TestClient(app)
    client.post(
        "/workflow/runs",
        json={"manual_process_selection": True, "run_id": "api-timeout"},
    )

    response = client.post(
        "/workflow/runs/api-timeout/select-process",
        json={"selected_process_name": "Order-to-Cash"},
    )

    assert response.status_code == 200
    assert response.json()["status"] == "failed"
    assert response.json()["failure_details"]["category"] == "timeout"


def test_repeated_same_selection_after_failure_is_idempotent(tmp_path: Path) -> None:
    runner, provider = _runner_with_failing_agent_3(tmp_path)
    paused = runner.create_run(
        WorkflowRunRequest(manual_process_selection=True, run_id="failed-idempotent")
    )

    failed = runner.select_process(paused.run_id, "Order-to-Cash")
    duplicate = runner.select_process(paused.run_id, "Order-to-Cash")

    assert duplicate == failed
    assert provider.calls == 1


def test_concurrent_same_selection_runs_agent_3_once(tmp_path: Path) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    paused = runner.create_run(
        WorkflowRunRequest(manual_process_selection=True, run_id="concurrent-resume")
    )
    original_agent = runner.blueprint_agent

    class CountingBlueprintAgent:
        last_trace = None

        def __init__(self) -> None:
            self.calls = []

        def run(self, schema_context, process_selection):
            self.calls.append(1)
            time.sleep(0.05)
            result = original_agent.run(schema_context, process_selection)
            self.last_trace = original_agent.last_trace
            return result

    counting_agent = CountingBlueprintAgent()
    runner.blueprint_agent = counting_agent  # type: ignore[assignment]
    runner._configure_blueprint_agent = lambda _config: None  # type: ignore[method-assign]

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(runner.select_process, paused.run_id, "Order-to-Cash")
            for _ in range(2)
        ]
        results = [future.result() for future in futures]

    assert [result.status for result in results] == ["completed", "completed"]
    assert len(counting_agent.calls) == 1
    assert sum(
        trace.agent_name == "agent_3_blueprint"
        for trace in results[0].agent_traces
    ) == 1


def test_legacy_orphan_checkpoint_resumes_without_repeating_selection(
    tmp_path: Path,
) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    state = runner.create_run(
        WorkflowRunRequest(manual_process_selection=True, run_id="legacy-orphan")
    )
    assert state.process_candidates is not None
    selection = runner.process_selection_agent.run(
        state.process_candidates,
        selected_process_name="Order-to-Cash",
        human_in_the_loop=True,
    )
    state.process_selection = selection
    state.manual_process_selection_consumed = True
    state.status = "running"
    state.current_step = "candidate_coverage_validation"
    state.config["selected_process_name"] = "Order-to-Cash"
    runner._finalize_and_write_state(
        runner.get_run_output_directory(state.run_id),
        state.config,
        state,
    )

    recovered = WorkflowRunner(output_root=tmp_path / "runs").select_process(
        state.run_id,
        "Order-to-Cash",
    )

    assert recovered.status == "completed"
    assert recovered.process_selection == selection
    assert sum(
        trace.agent_name == "agent_3_blueprint" for trace in recovered.agent_traces
    ) == 1


def test_automatic_selection_agent_3_failure_never_becomes_manual_wait(
    tmp_path: Path,
) -> None:
    runner, _provider = _runner_with_failing_agent_3(tmp_path)

    failed = runner.create_run(
        WorkflowRunRequest(manual_process_selection=False, run_id="automatic-failure")
    )

    assert failed.status == "failed"
    assert failed.manual_process_selection is False
    assert failed.current_step == "agent_3_blueprint"
    assert failed.process_selection is not None
    assert failed.process_selection.selection_mode == "automatic"


def test_grok_4_6_agent_overrides_remain_exact_and_allowlisted() -> None:
    runner = WorkflowRunner()
    config = load_config(runner.config_path)
    effective = _effective_agent_configs(
        WorkflowRunRequest(
            agent_1_mode="llm",
            agent_3_mode="llm",
            agent_1_model="grok-4.6",
            agent_3_model="grok-4.6",
        ),
        config,
    )

    assert effective.agent_1.model == "grok-4.6"
    assert effective.agent_3.model == "grok-4.6"
    assert config.llm.default_model == "grok-4.6"
    assert {"grok-4.5", "grok-4.6", "grok-4.3"}.issubset(
        config.llm.available_models
    )


def test_grok_4_6_override_is_persisted_in_config_snapshot_and_metadata(
    tmp_path: Path,
) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")

    state = runner.create_run(
        WorkflowRunRequest(
            run_id="grok-4-6-snapshot",
            manual_process_selection=True,
            agent_1_mode="mock",
            agent_3_mode="llm",
            agent_3_model="grok-4.6",
        )
    )
    metadata = WorkflowRunMetadata.from_json_file(
        tmp_path / "runs" / state.run_id / "metadata.json"
    )

    assert state.config["agent_3"]["model"] == "grok-4.6"
    assert state.config["agent_3_model_override"] == "grok-4.6"
    assert state.config_snapshot["agents"]["agent_3"]["model"] == "grok-4.6"
    assert metadata.config_snapshot["agents"]["agent_3"]["model"] == "grok-4.6"


def test_unknown_xai_model_override_remains_rejected(tmp_path: Path) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")

    with pytest.raises(WorkflowConfigurationError, match="available models"):
        runner.create_run(
            WorkflowRunRequest(
                run_id="unknown-model",
                manual_process_selection=True,
                agent_3_mode="llm",
                agent_3_model="grok-4.6-preview",
            )
        )


def test_legacy_run_without_failure_details_still_loads(tmp_path: Path) -> None:
    state = WorkflowRunState(
        run_id="legacy-model-run",
        dataset_id="mock_order_to_cash",
        config={"agent_1": {"model": "grok-4.3"}},
        current_step="completed",
        status="completed",
    )

    loaded = WorkflowRunState.from_json(state.to_json())

    assert loaded.failure_details is None
    assert loaded.config["agent_1"]["model"] == "grok-4.3"
