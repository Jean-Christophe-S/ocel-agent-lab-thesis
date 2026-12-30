import io
import json
import time
from pathlib import Path
from urllib.error import HTTPError

import pytest

from app.agents import BlueprintAgent
from app.domain.models import WorkflowRunMetadata, WorkflowRunState
from app.llm.providers import MockProvider
from app.workflow.runner import WorkflowRunner
from app.workflow.schemas import WorkflowRunRequest


class _HTTPResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self.payload = payload

    def __enter__(self) -> "_HTTPResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self) -> bytes:
        return json.dumps(self.payload).encode("utf-8")


def test_delayed_agent_3_resume_completes_without_replaying_upstream_agents(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner, paused, provider_response = _paused_llm_agent_3_run(
        tmp_path,
        max_retries=0,
        request_timeout_seconds=30,
    )
    calls = 0

    def delayed_response(_request: object, timeout: int) -> _HTTPResponse:
        nonlocal calls
        calls += 1
        assert timeout == 30
        time.sleep(0.02)
        return _HTTPResponse(provider_response)

    monkeypatch.setenv("XAI_API_KEY", "test-key-not-real")
    monkeypatch.setattr("app.llm.providers.request.urlopen", delayed_response)

    completed = runner.select_process(paused.run_id, "Order-to-Cash")

    assert calls == 1
    assert completed.status == "completed"
    assert completed.manual_process_selection_consumed is True
    assert completed.failure_details is None
    assert completed.config["llm_request_timeout_seconds"] == 30
    assert completed.config["llm_max_retries"] == 0
    assert completed.config_snapshot["llm"]["request_timeout_seconds"] == 30
    metadata = WorkflowRunMetadata.from_json_file(
        runner.get_run_output_directory(paused.run_id) / "metadata.json"
    )
    assert metadata.config_snapshot["llm"]["request_timeout_seconds"] == 30
    assert _trace_count(completed, "agent_1_candidate_processes") == 1
    assert _trace_count(completed, "agent_2_process_selection") == 1
    assert _trace_count(completed, "agent_3_blueprint") == 1
    agent_3_trace = next(
        trace
        for trace in completed.agent_traces
        if trace.step_name == "agent_3_blueprint"
    )
    assert agent_3_trace.provider_attempt_count == 1
    agent_4_trace = next(
        trace
        for trace in completed.agent_traces
        if trace.step_name == "agent_4_sql_generation"
    )
    assert agent_4_trace.provider == "deterministic"
    assert agent_4_trace.llm_call_attempted is False


def test_agent_3_transient_server_error_retries_and_completes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner, paused, provider_response = _paused_llm_agent_3_run(
        tmp_path,
        max_retries=1,
        request_timeout_seconds=900,
    )
    calls = 0

    def timeout_then_success(_request: object, timeout: int) -> _HTTPResponse:
        nonlocal calls
        calls += 1
        assert timeout == 900
        if calls == 1:
            raise HTTPError(
                "https://api.x.ai/v1/chat/completions",
                503,
                "Unavailable",
                {},
                io.BytesIO(b'{"error":"unavailable"}'),
            )
        return _HTTPResponse(provider_response)

    monkeypatch.setenv("XAI_API_KEY", "test-key-not-real")
    monkeypatch.setattr("app.llm.providers.request.urlopen", timeout_then_success)

    completed = runner.select_process(paused.run_id, "Order-to-Cash")

    assert calls == 2
    assert completed.status == "completed"
    agent_3_trace = next(
        trace
        for trace in completed.agent_traces
        if trace.step_name == "agent_3_blueprint"
    )
    assert agent_3_trace.provider_attempt_count == 2
    assert _trace_count(completed, "agent_1_candidate_processes") == 1
    assert _trace_count(completed, "agent_2_process_selection") == 1


def test_agent_3_unknown_timeout_is_not_replayed_and_has_safe_diagnostics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner, paused, _provider_response = _paused_llm_agent_3_run(
        tmp_path,
        max_retries=1,
        request_timeout_seconds=900,
    )
    calls = 0

    def always_timeout(_request: object, timeout: int) -> None:
        nonlocal calls
        calls += 1
        assert timeout == 900
        raise TimeoutError("simulated transport deadline")

    monkeypatch.setenv("XAI_API_KEY", "test-key-not-real")
    monkeypatch.setattr("app.llm.providers.request.urlopen", always_timeout)

    failed = runner.select_process(paused.run_id, "Order-to-Cash")

    assert calls == 1
    assert failed.status == "failed"
    assert failed.current_step == "agent_3_blueprint"
    assert failed.failure_details is not None
    assert failed.failure_details["stage"] == "agent_3_blueprint"
    assert failed.failure_details["category"] == "timeout"
    assert failed.failure_details["request_timeout_seconds"] == 900
    assert failed.failure_details["attempt_count"] == 1
    assert failed.failure_details["safe_details"]["request_outcome"] == "unknown"
    assert failed.failure_details["max_attempts"] == 2
    assert failed.failure_details["timeout_kind"] == ("connect_or_response_headers")
    assert isinstance(failed.failure_details["elapsed_seconds"], float)
    assert "test-key-not-real" not in json.dumps(failed.failure_details)
    assert _trace_count(failed, "agent_1_candidate_processes") == 1
    assert _trace_count(failed, "agent_2_process_selection") == 1
    assert not any(
        trace.step_name == "agent_4_sql_generation" for trace in failed.agent_traces
    )

    reloaded = runner.get_run(paused.run_id)
    assert reloaded.status == "failed"
    assert reloaded.failure_details == failed.failure_details


def _paused_llm_agent_3_run(
    tmp_path: Path,
    *,
    max_retries: int,
    request_timeout_seconds: int,
) -> tuple[WorkflowRunner, WorkflowRunState, dict[str, object]]:
    config_path = tmp_path / "timeout-test.yaml"
    config_path.write_text(
        f"""
llm:
  default_provider: xai
  default_model: grok-4.5
  available_models: [grok-4.5]
  max_retries: {max_retries}
  request_timeout_seconds: {request_timeout_seconds}
  temperature: 0
  max_tokens: 4000
agents:
  agent_1:
    mode: mock
    provider: xai
    model: grok-4.5
    temperature: 0
    max_tokens: 4000
  agent_3:
    mode: llm
    provider: xai
    model: grok-4.5
    temperature: 0
    max_tokens: 4000
workflow:
  human_in_the_loop: true
  enable_repair: false
  max_repair_attempts: 1
  enable_candidate_repair: false
  max_candidate_repair_attempts: 1
  candidate_repair_strategy: targeted_llm
  blueprint_repair_strategy: deterministic_only
  enable_post_sql_repair: false
  max_post_sql_repair_attempts: 1
  materialized_fanout_ratio_threshold: 10
""".strip()
        + "\n",
        encoding="utf-8",
    )
    runner = WorkflowRunner(
        output_root=tmp_path / "runs",
        config_path=config_path,
    )
    paused = runner.create_run(
        WorkflowRunRequest(
            run_id=f"timeout-{max_retries}-{request_timeout_seconds}",
            manual_process_selection=True,
            sample_limit=3,
        )
    )
    assert paused.schema_context is not None
    assert paused.process_candidates is not None
    selection = runner.process_selection_agent.run(
        paused.process_candidates,
        selected_process_name="Order-to-Cash",
        human_in_the_loop=True,
    )
    blueprint = BlueprintAgent(
        MockProvider(),
        execution_mode="deterministic",
    ).run(paused.schema_context, selection)
    provider_response: dict[str, object] = {
        "choices": [{"message": {"content": blueprint.model_dump_json()}}],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "total_tokens": 30,
        },
    }
    return runner, paused, provider_response


def _trace_count(state: WorkflowRunState, step_name: str) -> int:
    return sum(trace.step_name == step_name for trace in state.agent_traces)
