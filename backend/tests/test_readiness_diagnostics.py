import hashlib
import json
import sys
from collections import Counter
from types import SimpleNamespace

import pytest
import yaml
from experiments import run_readiness_attempt as readiness
from experiments.evaluation.reference_diagnostics import counter_score
from experiments.run_readiness_attempt import attempt_configuration, metadata_stability


def test_duplicate_predictions_are_penalized_and_additions_are_disclosed():
    score = counter_score(
        Counter({"a": 2, "extra": 1}), Counter({"a": 1, "missing": 1})
    )
    assert score["tp"] == 1
    assert score["precision"] == pytest.approx(1 / 3)
    assert score["recall"] == 0.5
    assert "extra" in score["additional_unmatched_examples"]


def test_changed_or_missing_clock_context_cannot_count_as_frozen_input(tmp_path):
    database = tmp_path / "source.sqlite"
    database.write_bytes(b"unchanged source fixture")
    source_digest = hashlib.sha256(database.read_bytes()).hexdigest()
    metadata = tmp_path / "dataset.yaml"
    metadata.write_text("tables: {}\n", encoding="utf-8")
    original = hashlib.sha256(metadata.read_bytes()).hexdigest()
    assert metadata_stability(metadata, original)["dataset_metadata_unchanged"]
    metadata.write_text("tables: {observations: {clock: declared}}\n", encoding="utf-8")
    assert not metadata_stability(metadata, original)["dataset_metadata_unchanged"]
    assert hashlib.sha256(database.read_bytes()).hexdigest() == source_digest
    metadata.unlink()
    assert metadata_stability(metadata, original) == {
        "dataset_metadata_sha256_after": None,
        "dataset_metadata_unchanged": False,
    }


def test_real_attempt_configuration_cannot_admit_unapproved_models():
    with pytest.raises(ValueError, match="authorized"):
        attempt_configuration("other/model", repair="hybrid", condition="adaptive")
    config = attempt_configuration(
        "anthropic/claude-sonnet-5.5", repair="off", condition="static"
    )
    assert not config["workflow"]["enable_repair"]
    assert not config["workflow"]["enable_post_sql_repair"]
    assert not config["evidence"]["enabled"]
    assert all(agent["mode"] == "llm" for agent in config["agents"].values())


@pytest.mark.parametrize(
    "model", ["anthropic/claude-sonnet-5.5", "anthropic/claude-opus-5.5"]
)
def test_complex_plan_ceiling_preserves_bounded_revisions_and_cost_policy(model):
    config = attempt_configuration(model, repair="hybrid", condition="adaptive")
    assert config["agents"]["agent_1"]["max_tokens"] == 16384
    assert config["agents"]["agent_3"]["max_tokens"] == 49152
    assert config["evidence"]["max_rounds_per_stage"] == 8
    assert config["evidence"]["max_rounds_per_run"] == 12
    assert config["evidence"]["soft_max_total_cost_usd"] == 15.0
    assert config["llm"]["max_retries"] == 0


@pytest.mark.parametrize(
    ("provider", "model"),
    [
        ("openrouter", "grok-4.6"),
        ("xai", "anthropic/claude-sonnet-5.5"),
        ("xai", "grok-not-configured"),
        ("unsupported", "anthropic/claude-opus-5.5"),
    ],
)
def test_readiness_rejects_mismatched_or_unapproved_provider_model(provider, model):
    with pytest.raises(ValueError, match="authorized"):
        attempt_configuration(
            model, provider=provider, repair="hybrid", condition="adaptive"
        )


def test_xai_uses_only_its_configured_exact_allowlist(tmp_path, monkeypatch):
    raw = yaml.safe_load(
        (readiness.ROOT / "configs/default.yaml").read_text(encoding="utf-8")
    )
    raw["llm"].update(
        default_provider="xai",
        default_model="grok-configured",
        available_models=["grok-configured", "grok-other-configured"],
    )
    config_path = tmp_path / "configs/default.yaml"
    config_path.parent.mkdir()
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    monkeypatch.setattr(readiness, "ROOT", tmp_path)
    config = attempt_configuration(
        None, provider="xai", repair="hybrid", condition="adaptive"
    )
    assert config["llm"]["default_model"] == "grok-configured"
    assert config["llm"]["available_models"] == raw["llm"]["available_models"]
    assert config["llm"]["default_provider"] == "xai"
    assert config["llm"]["max_retries"] == 0
    assert config["llm"]["request_timeout_seconds"] == 900
    assert not config["llm"]["native_structured_output"]
    for name, limit in (("agent_1", 16384), ("agent_3", 49152)):
        assert config["agents"][name]["provider"] == "xai"
        assert config["agents"][name]["model"] == "grok-configured"
        assert config["agents"][name]["max_tokens"] == limit
    assert config["evidence"]["max_rounds_per_stage"] == 8
    assert config["evidence"]["max_rounds_per_run"] == 12
    assert config["evidence"]["soft_max_total_cost_usd"] == 15.0
    with pytest.raises(ValueError, match="authorized"):
        attempt_configuration(
            "grok-configured-preview",
            provider="xai",
            repair="hybrid",
            condition="adaptive",
        )
    raw["llm"]["default_provider"] = "openrouter"
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="authorized"):
        attempt_configuration(
            "grok-configured", provider="xai", repair="hybrid", condition="adaptive"
        )


def test_existing_claude_callers_keep_openrouter_default_and_exact_models():
    for model in readiness.MODELS:
        config = attempt_configuration(model, repair="hybrid", condition="adaptive")
        assert config["llm"]["default_provider"] == "openrouter"
        assert config["llm"]["available_models"] == list(readiness.MODELS)
        assert all(
            agent["provider"] == "openrouter" and agent["model"] == model
            for agent in config["agents"].values()
        )
    assert (
        attempt_configuration(None, repair="off", condition="static")["llm"][
            "default_model"
        ]
        == readiness.MODELS[0]
    )


@pytest.mark.parametrize("effort", ["medium", "high"])
def test_authorized_reasoning_and_output_ceilings_are_not_silently_reset(effort):
    config = attempt_configuration(
        "grok-4.6",
        provider="xai",
        repair="hybrid",
        condition="adaptive",
        reasoning_effort=effort,
        agent1_output_tokens=32768,
        agent3_output_tokens=98304,
        request_timeout_seconds=1800,
    )
    assert config["llm"]["reasoning_effort"] == effort
    assert config["llm"]["max_tokens"] >= 65536
    assert config["agents"]["agent_1"]["max_tokens"] == 32768
    assert config["agents"]["agent_3"]["max_tokens"] == 98304
    assert config["llm"]["request_timeout_seconds"] == 1800
    assert config["evidence"]["soft_max_total_cost_usd"] == 15.0


@pytest.mark.parametrize(
    "options",
    [
        dict(reasoning_effort="extreme"),
        dict(agent3_output_tokens=0),
        dict(agent1_output_tokens=999999),
        dict(request_timeout_seconds=0),
        dict(request_timeout_seconds=999999),
    ],
)
def test_readiness_rejects_invalid_explicit_inference_settings(options):
    with pytest.raises(ValueError):
        attempt_configuration(
            "grok-4.6", provider="xai", repair="hybrid", condition="adaptive", **options
        )


def _stub_main(tmp_path, monkeypatch, *, provider, model=None):
    """Exercise real admission/config/request wiring without a provider or Git."""
    datasets = tmp_path / "datasets"
    metadata = datasets / "available_fixture" / "dataset.yaml"
    metadata.parent.mkdir(parents=True)
    metadata.write_text("tables: {}\n", encoding="utf-8")
    calls = []

    class Manager:
        datasets_root = datasets

        def check_availability(self, dataset, *, quick_check):
            assert dataset == "available_fixture" and quick_check
            return SimpleNamespace(available=True)

    class Runner:
        def __init__(self, *, dataset_manager, config_path):
            self.configuration = yaml.safe_load(config_path.read_text(encoding="utf-8"))

        def create_run(self, request):
            calls.append((self.configuration, request))
            return SimpleNamespace(
                status="failed",
                current_step="provider_free_fixture",
                failure_reason="Controlled fixture failure still consumes admission.",
                total_tokens=0,
                agent_traces=[],
                ocel_quality_report=None,
                process_selection=None,
            )

    monkeypatch.setattr(readiness, "load_environment", lambda: None)
    monkeypatch.setattr(readiness, "DatasetManager", Manager)
    monkeypatch.setattr(readiness, "WorkflowRunner", Runner)
    monkeypatch.setattr(
        readiness.subprocess,
        "check_output",
        lambda *a, **k: "fixture-commit\n" if k.get("text") else b"",
    )
    args = [
        "run_readiness_attempt",
        "--dataset",
        "available_fixture",
        "--provider",
        provider,
        "--label",
        "provider-free-wiring",
        "--experiment-root",
        str(tmp_path / "experiment"),
    ]
    if model:
        args.extend(["--model", model])
    monkeypatch.setattr(sys, "argv", args)
    return calls, tmp_path / "experiment" / "ledger.json"


@pytest.mark.parametrize("provider", ["openrouter", "xai"])
def test_cli_provider_matches_config_run_request_and_persisted_ledger(
    tmp_path, monkeypatch, provider
):
    calls, ledger_path = _stub_main(tmp_path, monkeypatch, provider=provider)
    readiness.main()
    assert len(calls) == 1
    config, request = calls[0]
    assert config["llm"]["default_provider"] == provider
    assert request.agent_1_provider == request.agent_3_provider == provider
    assert (
        request.agent_1_model == request.agent_3_model == config["llm"]["default_model"]
    )
    assert all(agent["provider"] == provider for agent in config["agents"].values())
    assert config["agents"]["agent_1"]["max_tokens"] == 16384
    assert config["agents"]["agent_3"]["max_tokens"] == 49152
    assert config["llm"]["max_retries"] == 0
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert ledger["max_end_to_end_llm_runs"] == 10
    assert ledger["attempts"][0]["provider"] == provider
    assert ledger["attempts"][0]["model"] == request.agent_1_model
    assert ledger["attempts"][0]["status"] == "failed"
    assert ledger["attempts"][0]["selection"] == "highest-confidence"
    assert ledger["attempts"][0]["dataset_metadata_unchanged"]
    assert "ground_truth" not in json.dumps(config) + request.model_dump_json()


@pytest.mark.parametrize("persisted_limit", [2, 10])
def test_provider_change_cannot_reset_or_raise_persisted_run_cap(
    tmp_path, monkeypatch, persisted_limit
):
    calls, ledger_path = _stub_main(tmp_path, monkeypatch, provider="xai")
    ledger_path.parent.mkdir()
    previous = {
        "max_end_to_end_llm_runs": persisted_limit,
        "attempts": [
            {"run_id": f"previous-{i}", "provider": "openrouter", "status": "failed"}
            for i in range(persisted_limit)
        ],
    }
    ledger_path.write_text(json.dumps(previous), encoding="utf-8")
    with pytest.raises(
        RuntimeError, match=f"Hard run limit reached \\({persisted_limit}\\)"
    ):
        readiness.main()
    assert not calls
    assert json.loads(ledger_path.read_text(encoding="utf-8")) == previous


def test_widest_scope_resumes_only_this_runs_saved_candidate_once():
    candidates = [
        SimpleNamespace(
            candidate_id="narrow",
            relevant_tables=["a", "a", "a"],
            confidence=0.99,
        ),
        SimpleNamespace(
            candidate_id="broad-low",
            relevant_tables=["a", "b"],
            confidence=0.7,
        ),
        SimpleNamespace(
            candidate_id="broad",
            relevant_tables=["a", "b"],
            confidence=0.8,
        ),
    ]
    calls = []
    final = SimpleNamespace(status="completed")

    class Runner:
        def create_run(self, request):
            calls.append(("create", request))
            return SimpleNamespace(
                run_id="saved-run",
                status="waiting_for_process_selection",
                process_candidates=SimpleNamespace(candidates=candidates),
            )

        def select_process(self, run_id, *, selected_candidate_id):
            calls.append(("select", run_id, selected_candidate_id))
            return final

    request = readiness.WorkflowRunRequest(
        run_id="saved-run",
        manual_process_selection=False,
    )
    result = readiness.execute_attempt(Runner(), request, selection="widest")
    assert result is final
    assert len(calls) == 2
    assert calls[0][1].manual_process_selection
    assert calls[0][1].human_in_the_loop
    assert not request.manual_process_selection
    assert calls[1] == ("select", "saved-run", "broad")


@pytest.mark.parametrize(
    "status", ["failed", "waiting_for_review", "cancelled", "completed"]
)
def test_widest_scope_never_recovers_or_restarts_a_terminal_or_review_attempt(status):
    state = SimpleNamespace(status=status)
    calls = []

    class Runner:
        def create_run(self, request):
            calls.append(request)
            return state

        def select_process(self, *args, **kwargs):
            pytest.fail("Scope selection must not restart or recover this attempt.")

    assert (
        readiness.execute_attempt(
            Runner(), readiness.WorkflowRunRequest(), selection="widest"
        )
        is state
    )
    assert len(calls) == 1


def test_unknown_scope_policy_is_rejected_before_creating_a_run():
    with pytest.raises(ValueError, match="selection policy"):
        readiness.execute_attempt(
            None,
            readiness.WorkflowRunRequest(),
            selection="unknown",
        )
