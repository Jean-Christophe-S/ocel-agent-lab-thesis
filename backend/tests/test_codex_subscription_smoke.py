"""The subscription smoke bridge must never silently become an API/tool agent."""

import hashlib
import json
from pathlib import Path

import pytest
from experiments.codex_subscription_smoke import (
    MailboxProvider,
    child_environment,
    cli_command,
    parse_events,
)

from app.llm.types import LLMRequest


def test_subscription_child_does_not_receive_api_credentials(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "not-a-real-key")
    monkeypatch.setenv("XAI_API_KEY", "not-a-real-key")
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-key")
    monkeypatch.setenv("SSLKEYLOGFILE", "not-a-real-path")
    monkeypatch.setenv("CODEX_THREAD_ID", "parent-session")
    env = child_environment()
    assert not any("API_KEY" in key for key in env)
    assert "SSLKEYLOGFILE" not in env
    assert "CODEX_THREAD_ID" not in env


def test_cli_is_fresh_text_only_and_forces_subscription_auth():
    command = cli_command("codex", Path("empty"), Path("system.txt"),
                          Path("audit"), Path("result.txt"), "configured-model")
    assert "--ephemeral" in command
    assert "--ignore-user-config" in command
    assert "resume" not in command
    assert "forced_login_method=\"chatgpt\"" in command
    assert "web_search=\"disabled\"" in command
    assert "read-only" in command
    for name in ("shell_tool", "multi_agent", "plugins", "apps", "browser_use"):
        assert command[command.index(name) - 1] == "--disable"


@pytest.mark.parametrize("action", [
    "command_execution", "mcp_tool_call", "web_search", "file_change",
    "unknown_future_tool",
])
def test_rejects_any_non_text_action(action):
    event = json.dumps({"type": "item.started", "item": {"type": action}})
    with pytest.raises(RuntimeError, match="Non-text"):
        parse_events(event)


def test_incomplete_turn_is_never_accepted_as_success():
    with pytest.raises(RuntimeError, match="No completed"):
        parse_events('{"type":"thread.started","thread_id":"new"}')


def test_completed_turn_preserves_usage_and_fresh_thread_id():
    events = [
        {"type": "thread.started", "thread_id": "new"},
        {"type": "item.completed", "item": {"type": "agent_message", "text": "{}"}},
        {"type": "turn.completed", "usage": {"input_tokens": 20, "output_tokens": 3}},
    ]
    usage, thread_id = parse_events("\n".join(json.dumps(e) for e in events))
    assert thread_id == "new"
    assert usage == {"input_tokens": 20, "output_tokens": 3}


@pytest.mark.parametrize("tampered", [False, True])
def test_mailbox_preserves_request_and_checks_response_digest(
    tmp_path, monkeypatch, tampered
):
    from experiments import codex_subscription_smoke as bridge

    provider = MailboxProvider(tmp_path / "calls", "inherited", max_calls=1)
    request = LLMRequest(prompt="only this input", system_prompt="only this system")
    def respond(_):
        call = tmp_path / "calls/call_01"
        response = '{"answer": 1}'
        (call / "response.txt").write_text(response, encoding="utf-8")
        manifest = {"fork_turns": "none", "agent_id": "fresh-test-agent",
                    "response_sha256": hashlib.sha256(response.encode()).hexdigest()}
        if tampered:
            manifest["response_sha256"] = "wrong"
        (call / "ready.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(bridge.time, "sleep", respond)
    if tampered:
        with pytest.raises(RuntimeError, match="digest"):
            provider.generate(request)
    else:
        response = provider.generate(request)
        assert response.content == '{"answer": 1}'
        assert response.response_id == "fresh-test-agent"
    saved = json.loads((tmp_path / "calls/call_01/request.json").read_text("utf-8"))
    assert saved["prompt"] == request.prompt
    assert saved["system_prompt"] == request.system_prompt
    with pytest.raises(RuntimeError, match="cap"):
        provider.generate(request)


@pytest.mark.parametrize("changed", [False, True])
def test_replay_only_accepts_identical_inputs_without_new_inference(tmp_path, changed):
    from dataclasses import asdict

    from experiments.codex_subscription_smoke import ReplayMailboxProvider

    request = LLMRequest(prompt="the exact saved input", system_prompt="frozen")
    call = tmp_path / "call_01"
    call.mkdir()
    saved = call / "request.json"
    saved.write_text(json.dumps(asdict(request)), encoding="utf-8")
    content = '{"saved":true}'
    (call / "response.txt").write_text(content, encoding="utf-8")
    (call / "ready.json").write_text(json.dumps({
        "agent_id": "/root/fresh-original-agent", "fork_turns": "none",
        "response_sha256": hashlib.sha256(content.encode()).hexdigest(),
        "request_sha256": hashlib.sha256(saved.read_bytes()).hexdigest(),
    }), encoding="utf-8")
    provider = ReplayMailboxProvider(tmp_path, "inherited", max_calls=1)
    original_bytes = saved.read_bytes()
    if changed:
        with pytest.raises(RuntimeError, match="replay mismatch"):
            provider.generate(
                LLMRequest(prompt="changed input", system_prompt="frozen")
            )
        assert provider.calls == 0
    else:
        assert provider.generate(request).content == content
        with pytest.raises(RuntimeError, match="cap"):
            provider.generate(request)
    assert saved.read_bytes() == original_bytes


def test_resume_refuses_unadmitted_run_without_creating_an_output(tmp_path):
    from experiments.codex_subscription_smoke import resume_mailbox_run

    (tmp_path / "mailbox_ledger.json").write_text(
        json.dumps({"attempts": []}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="existing admission"):
        resume_mailbox_run(tmp_path, "not-admitted", "forgeflow")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["mailbox_ledger.json"]


@pytest.mark.parametrize("identifier", ["../parent", "..\\parent", "bad/name"])
def test_resume_rejects_path_traversal_before_reading_ledger(tmp_path, identifier):
    from experiments.codex_subscription_smoke import resume_mailbox_run

    with pytest.raises(ValueError, match="identifier"):
        resume_mailbox_run(tmp_path, identifier, "forgeflow")
    assert not list(tmp_path.iterdir())
