"""Recovery must not silently replace frozen settings with current defaults."""

from types import SimpleNamespace

import pytest
from test_recovery_jobs import stopped_run
from test_recovery_probe_citations import native_review as native_review

from app.config import LLMConfig
from app.workflow import recovery
from app.workflow.runner import WorkflowConfigurationError, WorkflowRunner
from app.workflow.schemas import RecoveryRequest


def _default_transport():
    return LLMConfig(
        default_provider="mock",
        default_model="mock",
        temperature=0,
        max_tokens=1024,
        reasoning_effort="low",
        native_structured_output=True,
        max_retries=1,
        request_timeout_seconds=60,
    )


def _saved_settings():
    return {
        "llm_reasoning_effort": "medium",
        "llm_native_structured_output": False,
        "llm_max_retries": 0,
        "llm_request_timeout_seconds": 1800,
    }


def test_saved_transport_wins_over_changed_current_defaults(monkeypatch):
    defaults = _default_transport()
    monkeypatch.setattr(
        recovery, "load_config", lambda _: SimpleNamespace(llm=defaults)
    )
    runner = SimpleNamespace(config_path="unused")
    state = SimpleNamespace(config=_saved_settings())
    restored = recovery._restore_saved_llm_transport(runner, state)
    assert restored.reasoning_effort == "medium"
    assert not restored.native_structured_output
    assert runner._llm_max_retries == 0
    assert runner._llm_request_timeout_seconds == 1800
    assert defaults.reasoning_effort == "low"
    assert state.config == _saved_settings()


def test_legacy_transport_uses_defaults_only_for_missing_keys(monkeypatch):
    defaults = _default_transport()
    monkeypatch.setattr(
        recovery, "load_config", lambda _: SimpleNamespace(llm=defaults)
    )
    runner = SimpleNamespace(config_path="unused")
    state = SimpleNamespace(config={"llm_reasoning_effort": None})
    restored = recovery._restore_saved_llm_transport(runner, state)
    assert restored.reasoning_effort is None
    assert restored.native_structured_output
    assert restored.request_timeout_seconds == 60


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("llm_reasoning_effort", "unknown"),
        ("llm_reasoning_effort", []),
        ("llm_native_structured_output", "false"),
        ("llm_max_retries", True),
        ("llm_request_timeout_seconds", 0),
    ],
)
def test_corrupt_saved_transport_is_not_silently_replaced(monkeypatch, field, value):
    monkeypatch.setattr(
        recovery, "load_config", lambda _: SimpleNamespace(llm=_default_transport())
    )
    with pytest.raises(WorkflowConfigurationError, match=field):
        recovery._restore_saved_llm_transport(
            SimpleNamespace(config_path="unused"),
            SimpleNamespace(config={field: value}),
        )


def test_linked_recovery_keeps_medium_and_timeout_before_continuation(
    tmp_path, monkeypatch
):
    runner, parent = stopped_run(tmp_path)
    parent.config.update(_saved_settings())
    path = tmp_path / "runs/parent/workflow_state.json"
    parent.to_json_file(path)
    original = path.read_bytes()
    captured = []

    def continue_run(self, **kwargs):
        captured.append(
            (
                self._llm_options.reasoning_effort,
                self._llm_options.native_structured_output,
                self._llm_max_retries,
                self._llm_request_timeout_seconds,
            )
        )
        return kwargs["state"]

    monkeypatch.setattr(WorkflowRunner, "_continue_run_safely", continue_run)
    child = runner.recover_run(
        "parent", RecoveryRequest(acknowledge_new_attempt=True)
    )
    assert captured == [("medium", False, 0, 1800)]
    assert all(child.config[key] == value for key, value in _saved_settings().items())
    assert path.read_bytes() == original


def test_diagnostic_proposal_uses_saved_medium_before_provider_creation(
    native_review, monkeypatch
):
    _, state, runner, _ = native_review
    state.config.update(_saved_settings())
    state.config["llm_max_retries"] = 2
    monkeypatch.setattr(
        recovery, "load_config", lambda _: SimpleNamespace(llm=_default_transport())
    )

    def capture_provider(_):
        assert runner._llm_options.reasoning_effort == "medium"
        assert not runner._llm_options.native_structured_output
        assert runner._llm_request_timeout_seconds == 1800
        assert runner._llm_max_retries == 0
        raise RuntimeError("Stopped before provider invocation")

    monkeypatch.setattr(runner, "_create_agent_3_llm_provider", capture_provider)
    with pytest.raises(RuntimeError, match="Stopped before provider invocation"):
        recovery.propose_review(runner, state.run_id, "")
