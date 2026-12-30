"""Offline tests: no subscription/API model is called."""

import json
import shutil
import sqlite3
from dataclasses import asdict
from datetime import UTC, datetime, timedelta

import experiments.subscription_pipeline as transport
import pytest
from experiments.subscription_pipeline import (
    MODEL,
    AuditedSubscriptionMailbox,
    digest,
    prepare_sources,
    release_response,
    remaining,
    validate_preflight,
)

from app.llm.types import LLMRequest


def deadline():
    return (datetime.now(UTC) + timedelta(minutes=1)).isoformat()


def envelope(tmp_path, *, text="{}", **updates):
    request = LLMRequest(prompt="task", system_prompt="JSON only")
    call = tmp_path / "call_01"
    call.mkdir()
    data = json.dumps(asdict(request), ensure_ascii=False).encode()
    (call / "request.json").write_bytes(data)
    (call / "response.txt").write_bytes(text.encode())
    audit = {
        "model": MODEL,
        "reasoning_effort": "medium",
        "fork_turns": "none",
        "request_sha256": digest(data),
        "response_sha256": digest(text.encode()),
        "external_api_calls": 0,
        "agent_id": "fresh-context-1",
        "request_response_only_instructions": True,
        "isolation": "instruction_scoped_shared_filesystem",
        "spawn_args": {
            "model": MODEL,
            "reasoning_effort": "medium",
            "fork_turns": "none",
        },
        **updates,
    }
    (call / "ready.json").write_text(json.dumps(audit), "utf8")
    return request, call


def test_exact_reconstruction_reuses_and_preserves_accepted_answer(tmp_path):
    request, call = envelope(tmp_path)
    first = AuditedSubscriptionMailbox(tmp_path, deadline()).generate(request)
    original = (call / "accepted.json").read_bytes()
    second = AuditedSubscriptionMailbox(tmp_path, deadline()).generate(request)
    assert first.content == second.content == "{}"
    assert second.requested_model == MODEL
    assert (call / "accepted.json").read_bytes() == original


@pytest.mark.parametrize(
    "updates",
    [
        {"model": "gpt-5.5"},
        {"reasoning_effort": "high"},
        {"fork_turns": "all"},
        {"agent_id": ""},
        {"external_api_calls": 1},
        {"request_sha256": "bad"},
        {"response_sha256": "bad"},
    ],
)
def test_rejects_unaudited_or_wrong_runtime_answer(tmp_path, updates):
    request, call = envelope(tmp_path, **updates)
    with pytest.raises(RuntimeError, match="mismatch"):
        AuditedSubscriptionMailbox(tmp_path, deadline()).generate(request)
    assert not (call / "accepted.json").exists()


def test_changed_request_cannot_reuse_completed_inference(tmp_path):
    _, call = envelope(tmp_path)
    before = (call / "request.json").read_bytes()
    with pytest.raises(RuntimeError, match="continuation mismatch"):
        AuditedSubscriptionMailbox(tmp_path, deadline()).generate(
            LLMRequest(prompt="different task", system_prompt="JSON only")
        )
    assert (call / "request.json").read_bytes() == before


def test_changed_accepted_audit_is_rejected(tmp_path):
    request, call = envelope(tmp_path)
    provider = AuditedSubscriptionMailbox(tmp_path, deadline())
    provider.generate(request)
    audit = json.loads((call / "ready.json").read_text("utf8"))
    audit["agent_id"] = "replacement"
    (call / "ready.json").write_text(json.dumps(audit), "utf8")
    with pytest.raises(RuntimeError, match="audit changed"):
        AuditedSubscriptionMailbox(tmp_path, deadline()).generate(request)


def test_exhausted_attempt_refuses_even_replay(tmp_path):
    request, _ = envelope(tmp_path)
    expired = (datetime.now(UTC) - timedelta(seconds=1)).isoformat()
    with pytest.raises(TimeoutError):
        AuditedSubscriptionMailbox(tmp_path, expired).generate(request)
    with pytest.raises(TimeoutError):
        remaining(expired)


def test_call_cap_applies_to_replayed_calls(tmp_path):
    request, _ = envelope(tmp_path)
    provider = AuditedSubscriptionMailbox(tmp_path, deadline(), max_calls=1)
    provider.generate(request)
    with pytest.raises(RuntimeError, match="calls per attempt"):
        provider.generate(request)


def test_result_first_wall_time_has_no_abort_but_retains_call_and_identity_guards(
    tmp_path,
):
    request, call = envelope(tmp_path)
    provider = AuditedSubscriptionMailbox(tmp_path, None, max_calls=1)
    assert remaining(None) == float("inf")
    assert provider.generate(request).content == "{}"
    assert (call / "accepted.json").exists()
    with pytest.raises(RuntimeError, match="calls per attempt"):
        provider.generate(request)


def test_preflight_must_observe_exact_model_and_isolation(tmp_path):
    path = tmp_path / "preflight.json"
    record = {
        "passed": True,
        "model": MODEL,
        "reasoning_effort": "medium",
        "fresh_context": True,
        "request_response_only_instructions": True,
        "external_api_calls": 0,
        "isolation": "instruction_scoped_shared_filesystem",
        "subscription_auth": True,
    }
    path.write_text(json.dumps(record), "utf8")
    assert validate_preflight(path) == record
    record["model"] = "gpt-5.5"
    path.write_text(json.dumps(record), "utf8")
    with pytest.raises(ValueError):
        validate_preflight(path)


def test_release_seals_existing_response_without_editing_bytes(tmp_path):
    request, call = envelope(tmp_path, text='{"answer": "原文"}\n')
    (call / "ready.json").unlink()
    original = (call / "response.txt").read_bytes()
    release_response(
        call,
        "actual-spawn-id",
        {"fork_turns": "none", "model": MODEL, "reasoning_effort": "medium"},
    )
    assert (call / "response.txt").read_bytes() == original
    assert (
        AuditedSubscriptionMailbox(tmp_path, deadline()).generate(request).response_id
        == "actual-spawn-id"
    )


def test_release_refuses_wrong_actual_spawn_selection(tmp_path):
    _, call = envelope(tmp_path)
    (call / "ready.json").unlink()
    with pytest.raises(ValueError):
        release_response(
            call,
            "id",
            {"fork_turns": "all", "model": MODEL, "reasoning_effort": "medium"},
        )
    assert not (call / "ready.json").exists()


def test_each_request_requires_distinct_runtime_context(tmp_path):
    request, call = envelope(tmp_path)
    shutil.copytree(call, tmp_path / "call_02")
    provider = AuditedSubscriptionMailbox(tmp_path, deadline())
    provider.generate(request)
    with pytest.raises(RuntimeError, match="fresh agent identity"):
        provider.generate(request)


def test_offline_source_plan_registers_all_eight_slots_without_hints(tmp_path):
    external = tmp_path / "external"
    for dataset in ("forgeflow", "trialversion", "procurechange"):
        folder = external / dataset
        folder.mkdir(parents=True)
        with sqlite3.connect(folder / "source.sqlite") as connection:
            connection.execute("CREATE TABLE event (id INTEGER PRIMARY KEY)")
    source = external / "forgeflow" / "source.sqlite"
    destination = tmp_path / "plan"
    plan = prepare_sources(
        destination, external, openf1_source=source, councilmatic_source=source
    )
    assert len(plan["slots"]) == 8
    assert plan["inference_calls"] == plan["attempts_reserved"] == 0
    assert not (destination / "ledger.json").exists()
    expected = digest(source.read_bytes())
    for entry in plan["slots"].values():
        assert entry["source"]["sha256"].removeprefix("sha256:") == expected
    registrations = destination / "datasets"
    assert (
        registrations / "openf1_abu_dhabi_2025" / "source.sqlite"
    ).read_bytes() == source.read_bytes()
    with pytest.raises(FileExistsError):
        prepare_sources(
            destination, external, openf1_source=source, councilmatic_source=source
        )


def test_windows_newline_correction_preserves_immutable_admission(
    tmp_path, monkeypatch
):
    lf = b"llm:\n  model: gpt-6.1-sol\n"
    crlf = lf.replace(b"\n", b"\r\n")
    (tmp_path / "config.yaml").write_bytes(crlf)
    manifest = {
        "config_sha256": digest(lf),
        "implementation_sha256": {"experiments/subscription_pipeline.py": "old"},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), "utf8")
    original = (tmp_path / "manifest.json").read_bytes()
    monkeypatch.setattr(
        transport,
        "implementation_hashes",
        lambda: {"experiments/subscription_pipeline.py": "new"},
    )
    transport.declare_preinference_newline_correction(tmp_path)
    assert (tmp_path / "manifest.json").read_bytes() == original
    assert (tmp_path / "config.yaml").read_bytes() == crlf
    assert transport.load_manifest(tmp_path)["config_sha256"] == digest(crlf)


def test_newline_correction_rejects_semantic_config_changes(tmp_path):
    (tmp_path / "config.yaml").write_bytes(b"model: other\r\n")
    (tmp_path / "manifest.json").write_text(
        json.dumps({"config_sha256": digest(b"model: original\n")}), "utf8"
    )
    with pytest.raises(ValueError, match="never semantic"):
        transport.declare_preinference_newline_correction(tmp_path)


def test_all_subscription_provider_factories_ignore_api_configuration(monkeypatch):
    from experiments.codex_subscription_smoke import SubscriptionRunner

    import app.workflow.runner as runtime

    def forbidden(*args, **kwargs):
        raise AssertionError("External API provider factory must never be invoked")

    monkeypatch.setattr(runtime, "create_llm_provider", forbidden)
    runner = object.__new__(SubscriptionRunner)
    mailbox = object()
    runner._injected_llm_provider = mailbox
    for factory in (
        runner._create_agent_1_llm_provider,
        runner._create_agent_3_llm_provider,
    ):
        assert factory(object()) is mailbox
