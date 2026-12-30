from pathlib import Path

import pytest

from app.config import load_config


def test_default_config_can_be_loaded() -> None:
    config = load_config()

    assert config.llm.default_provider == "xai"
    assert config.llm.default_model == "grok-4.6"
    assert config.llm.temperature == 0.0
    assert config.llm.max_tokens == 32768
    assert config.llm.available_models == ("grok-4.6", "grok-4.5", "grok-4.3")
    assert config.llm.max_retries == 1
    assert config.llm.request_timeout_seconds == 900
    assert config.agents.agent_1.mode == "mock"
    assert config.agents.agent_1.provider == "xai"
    assert config.agents.agent_1.model == "grok-4.6"
    assert config.agents.agent_1.temperature == 0.0
    assert config.agents.agent_1.max_tokens == 16384
    assert config.agents.agent_3.mode == "deterministic"
    assert config.agents.agent_3.provider == "xai"
    assert config.agents.agent_3.model == "grok-4.6"
    assert config.agents.agent_3.temperature == 0.0
    assert config.agents.agent_3.max_tokens == 32768
    assert config.workflow.human_in_the_loop is True
    assert config.workflow.enable_repair is True
    assert config.workflow.max_repair_attempts == 3
    assert config.workflow.enable_candidate_repair is False
    assert config.workflow.max_candidate_repair_attempts == 1
    assert config.workflow.candidate_repair_strategy == "targeted_llm"
    assert config.workflow.blueprint_repair_strategy == "deterministic_only"
    assert config.workflow.enable_post_sql_repair is False
    assert config.workflow.max_post_sql_repair_attempts == 1
    assert config.workflow.materialized_fanout_ratio_threshold == 10.0
    assert config.workflow.max_repair_iterations == 1
    assert config.evidence.enabled is False
    assert config.evidence.enhanced_profiling_enabled is False
    assert config.evidence.adaptive_evidence_enabled is False
    assert config.evidence.sql_preview_enabled is False
    assert config.evidence.max_queries_per_run == 120
    assert config.evidence.cache_enabled is False


@pytest.mark.parametrize(
    ("available_models", "message"),
    [
        ("[]", "non-empty YAML list"),
        ("[grok-4.3, grok-4.3]", "Duplicate model"),
        ("[other-model]", "must be included"),
        ("[grok-4.3, 'bad model']", "Invalid model identifier"),
    ],
)
def test_invalid_available_models_are_rejected(
    tmp_path: Path,
    available_models: str,
    message: str,
) -> None:
    config_path = tmp_path / "invalid-models.yaml"
    config_path.write_text(
        f"""
llm:
  default_provider: xai
  default_model: grok-4.3
  available_models: {available_models}
  temperature: 0
  max_tokens: 100
workflow:
  human_in_the_loop: false
""".strip()
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=message):
        load_config(config_path)


def test_agent_specific_models_are_added_to_available_models(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "agent-models.yaml"
    config_path.write_text(
        """
llm:
  default_provider: xai
  default_model: grok-4.3
  available_models: [grok-4.3]
  temperature: 0
  max_tokens: 100
agents:
  agent_1:
    mode: mock
    model: agent-one-model
  agent_3:
    mode: deterministic
    model: agent-three-model
workflow:
  human_in_the_loop: false
""".strip()
        + "\n",
        encoding="utf-8",
    )

    config = load_config(config_path)

    assert config.llm.available_models == (
        "grok-4.3",
        "agent-one-model",
        "agent-three-model",
    )


@pytest.mark.parametrize("max_retries", [-1, 4, "many"])
def test_invalid_llm_retry_budget_is_rejected(
    tmp_path: Path,
    max_retries: object,
) -> None:
    config_path = tmp_path / "invalid-retries.yaml"
    config_path.write_text(
        f"""
llm:
  default_provider: xai
  default_model: grok-4.5
  available_models: [grok-4.5, grok-4.6, grok-4.3]
  max_retries: {max_retries}
  temperature: 0
  max_tokens: 100
workflow:
  human_in_the_loop: false
""".strip()
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="llm.max_retries"):
        load_config(config_path)


def test_legacy_config_without_request_timeout_uses_compatible_default(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "legacy-no-timeout.yaml"
    config_path.write_text(
        """
llm:
  default_provider: xai
  default_model: grok-4.5
  temperature: 0
  max_tokens: 100
workflow:
  human_in_the_loop: false
""".strip()
        + "\n",
        encoding="utf-8",
    )

    config = load_config(config_path)

    assert config.llm.request_timeout_seconds == 60


@pytest.mark.parametrize("request_timeout", [29, 3601, 30.5, True])
def test_invalid_llm_request_timeout_is_rejected(
    tmp_path: Path,
    request_timeout: object,
) -> None:
    config_path = tmp_path / "invalid-timeout.yaml"
    config_path.write_text(
        f"""
llm:
  default_provider: xai
  default_model: grok-4.5
  request_timeout_seconds: {str(request_timeout).lower()}
  temperature: 0
  max_tokens: 100
workflow:
  human_in_the_loop: false
""".strip()
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="llm.request_timeout_seconds"):
        load_config(config_path)


@pytest.mark.parametrize(
    ("workflow_lines", "message"),
    [
        (
            "  max_candidate_repair_attempts: -1",
            "max_candidate_repair_attempts",
        ),
        (
            "  candidate_repair_strategy: regenerate",
            "candidate_repair_strategy",
        ),
        (
            "  blueprint_repair_strategy: regenerate",
            "blueprint_repair_strategy",
        ),
        (
            "  max_post_sql_repair_attempts: -1",
            "max_post_sql_repair_attempts",
        ),
        (
            "  materialized_fanout_ratio_threshold: 1",
            "materialized_fanout_ratio_threshold",
        ),
    ],
)
def test_invalid_candidate_repair_config_is_rejected(
    tmp_path: Path,
    workflow_lines: str,
    message: str,
) -> None:
    config_path = tmp_path / "candidate-repair-invalid.yaml"
    config_path.write_text(
        f"""
llm:
  default_provider: xai
  default_model: grok-4.3
  temperature: 0
  max_tokens: 100
workflow:
  human_in_the_loop: false
{workflow_lines}
""".strip()
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=message):
        load_config(config_path)


def test_legacy_max_repair_iterations_normalizes_to_post_sql_budget(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "legacy-post-sql.yaml"
    config_path.write_text(
        """
llm:
  default_provider: xai
  default_model: grok-4.3
  temperature: 0
  max_tokens: 100
workflow:
  human_in_the_loop: false
  max_repair_iterations: 4
""".strip()
        + "\n",
        encoding="utf-8",
    )

    config = load_config(config_path)

    assert config.workflow.max_post_sql_repair_attempts == 4
    assert config.workflow.max_repair_iterations == 4
    assert config.evidence.enabled is False


def test_invalid_evidence_config_is_rejected(tmp_path: Path) -> None:
    config_path = tmp_path / "invalid-evidence.yaml"
    config_path.write_text(
        """
llm:
  default_provider: xai
  default_model: grok-4.3
  temperature: 0
  max_tokens: 100
workflow:
  human_in_the_loop: false
evidence:
  max_rows_per_query: 100
  max_rows_returned: 10
""".strip()
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Per-query rows"):
        load_config(config_path)
