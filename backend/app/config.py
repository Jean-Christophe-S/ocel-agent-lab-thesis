import os
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

from app.evidence.models import EvidencePolicy

REPO_ROOT = Path(__file__).resolve().parents[2]
REPO_ENV_PATH = REPO_ROOT / ".env"
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"
DEFAULT_GROK_MODEL = "grok-4.3"
MODEL_ID_PATTERN_TEXT = r"^[A-Za-z0-9~][A-Za-z0-9._:/@~+-]{0,199}$"
MODEL_ID_PATTERN = re.compile(MODEL_ID_PATTERN_TEXT)


@dataclass(frozen=True)
class LLMConfig:
    default_provider: str
    default_model: str
    temperature: float
    max_tokens: int
    available_models: tuple[str, ...] = ()
    max_retries: int = 1
    request_timeout_seconds: int = 60
    reasoning_effort: str | None = None
    native_structured_output: bool = True


@dataclass(frozen=True)
class ProviderSettings:
    """Server-only provider settings. Secrets never enter AppConfig snapshots."""

    xai_api_key: str | None
    xai_base_url: str
    openrouter_api_key: str | None
    openrouter_base_url: str
    openrouter_http_referer: str | None
    openrouter_title: str | None
    openrouter_model_cache_ttl_seconds: int


@dataclass(frozen=True)
class DatasetSettings:
    """Server-only filesystem settings for externally stored datasets."""

    external_datasets_root: Path | None


@dataclass(frozen=True)
class AgentConfig:
    mode: str
    provider: str
    model: str
    temperature: float
    max_tokens: int


@dataclass(frozen=True)
class AgentsConfig:
    agent_1: AgentConfig
    agent_3: AgentConfig


@dataclass(frozen=True)
class WorkflowConfig:
    human_in_the_loop: bool
    enable_repair: bool
    max_repair_attempts: int
    enable_candidate_repair: bool
    max_candidate_repair_attempts: int
    candidate_repair_strategy: str
    blueprint_repair_strategy: str
    enable_post_sql_repair: bool
    max_post_sql_repair_attempts: int
    materialized_fanout_ratio_threshold: float
    max_repair_iterations: int
    local_clock_policy: str = "strict"


@dataclass(frozen=True)
class AppConfig:
    llm: LLMConfig
    agents: AgentsConfig
    workflow: WorkflowConfig
    evidence: EvidencePolicy


def load_environment(path: str | Path = REPO_ENV_PATH) -> bool:
    """Load the repository .env without replacing terminal-provided values."""
    return load_dotenv(dotenv_path=Path(path), override=False)


def load_provider_settings() -> ProviderSettings:
    """Read provider environment variables in one server-side location."""
    return ProviderSettings(
        xai_api_key=_optional_environment_value("XAI_API_KEY"),
        xai_base_url=(
            _optional_environment_value("XAI_BASE_URL") or "https://api.x.ai/v1"
        ),
        openrouter_api_key=_optional_environment_value("OPENROUTER_API_KEY"),
        openrouter_base_url=(
            _optional_environment_value("OPENROUTER_BASE_URL")
            or "https://openrouter.ai/api/v1"
        ),
        openrouter_http_referer=_optional_environment_value("OPENROUTER_HTTP_REFERER"),
        openrouter_title=_optional_environment_value("OPENROUTER_TITLE"),
        openrouter_model_cache_ttl_seconds=_environment_int(
            "OPENROUTER_MODEL_CACHE_TTL_SECONDS",
            default=300,
            minimum=30,
            maximum=3600,
        ),
    )


def load_dataset_settings() -> DatasetSettings:
    """Read dataset paths separately from provider credentials and snapshots."""
    configured_root = _optional_environment_value("EXTERNAL_DATASETS_ROOT")
    return DatasetSettings(
        external_datasets_root=(
            Path(configured_root).expanduser() if configured_root else None
        )
    )


def _optional_environment_value(name: str) -> str | None:
    value = os.environ.get(name, "").strip()
    return value or None


def _environment_int(
    name: str,
    *,
    default: int,
    minimum: int,
    maximum: int,
) -> int:
    raw_value = _optional_environment_value(name)
    if raw_value is None:
        return default
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return value


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> AppConfig:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as file:
        raw_config = yaml.safe_load(file) or {}

    if not isinstance(raw_config, dict):
        raise ValueError(
            f"Configuration file must contain a YAML mapping: {config_path}"
        )

    return _parse_config(raw_config, config_path)


def _parse_config(raw_config: dict[str, Any], config_path: Path) -> AppConfig:
    llm_raw = _required_mapping(raw_config, "llm", config_path)
    workflow_raw = _required_mapping(raw_config, "workflow", config_path)
    evidence_raw = raw_config.get("evidence") or {}
    if not isinstance(evidence_raw, dict):
        raise ValueError(f"Missing or invalid 'evidence' section in {config_path}")
    try:
        evidence = EvidencePolicy.model_validate(evidence_raw)
    except ValueError as exc:
        raise ValueError(f"Invalid 'evidence' section in {config_path}: {exc}") from exc

    default_model = validate_model_id(
        _required_value(llm_raw, "default_model", config_path),
        "llm.default_model",
        config_path,
    )
    llm = LLMConfig(
        default_provider=str(_required_value(llm_raw, "default_provider", config_path)),
        default_model=default_model,
        temperature=float(_required_value(llm_raw, "temperature", config_path)),
        max_tokens=int(_required_value(llm_raw, "max_tokens", config_path)),
        available_models=_parse_available_models(
            llm_raw.get("available_models"),
            default_model,
            config_path,
        ),
        max_retries=_parse_max_retries(llm_raw.get("max_retries", 1), config_path),
        request_timeout_seconds=_parse_request_timeout_seconds(
            llm_raw.get("request_timeout_seconds", 60),
            config_path,
        ),
    )
    effort = llm_raw.get("reasoning_effort")
    native = llm_raw.get("native_structured_output", True)
    if effort not in {None, "none", "minimal", "low", "medium", "high"}:
        raise ValueError("Unsupported llm.reasoning_effort")
    if not isinstance(native, bool):
        raise ValueError("llm.native_structured_output must be boolean")
    llm = replace(llm, reasoning_effort=effort, native_structured_output=native)
    agents = _parse_agents_config(raw_config, llm, config_path)
    available_models = list(llm.available_models)
    for agent_model in (agents.agent_1.model, agents.agent_3.model):
        if agent_model not in available_models:
            available_models.append(agent_model)
    llm = replace(llm, available_models=tuple(available_models))

    max_candidate_repair_attempts = int(
        workflow_raw.get("max_candidate_repair_attempts", 1)
    )
    if not 0 <= max_candidate_repair_attempts <= 10:
        raise ValueError(
            "workflow.max_candidate_repair_attempts must be between 0 and 10 "
            f"in {config_path}"
        )
    candidate_repair_strategy = str(
        workflow_raw.get("candidate_repair_strategy", "targeted_llm")
    ).strip()
    if candidate_repair_strategy != "targeted_llm":
        raise ValueError(
            "workflow.candidate_repair_strategy must be 'targeted_llm' "
            f"in {config_path}"
        )

    blueprint_repair_strategy = str(
        workflow_raw.get("blueprint_repair_strategy", "deterministic_only")
    ).strip()
    if blueprint_repair_strategy not in {"deterministic_only", "hybrid"}:
        raise ValueError(
            "workflow.blueprint_repair_strategy must be "
            f"'deterministic_only' or 'hybrid' in {config_path}"
        )

    max_post_sql_repair_attempts = int(
        workflow_raw.get(
            "max_post_sql_repair_attempts",
            workflow_raw.get("max_repair_iterations", 1),
        )
    )
    if not 0 <= max_post_sql_repair_attempts <= 10:
        raise ValueError(
            "workflow.max_post_sql_repair_attempts must be between 0 and 10 "
            f"in {config_path}"
        )
    fanout_ratio_threshold = float(
        workflow_raw.get("materialized_fanout_ratio_threshold", 10.0)
    )
    if fanout_ratio_threshold <= 1.0:
        raise ValueError(
            "workflow.materialized_fanout_ratio_threshold must be greater "
            f"than 1 in {config_path}"
        )

    local_clock_policy = str(workflow_raw.get("local_clock_policy", "strict"))
    if local_clock_policy not in {"strict", "preserve_local"}:
        raise ValueError("workflow.local_clock_policy must be strict or preserve_local")

    return AppConfig(
        llm=llm,
        agents=agents,
        evidence=evidence,
        workflow=WorkflowConfig(
            local_clock_policy=local_clock_policy,
            human_in_the_loop=bool(
                _required_value(workflow_raw, "human_in_the_loop", config_path)
            ),
            enable_repair=bool(workflow_raw.get("enable_repair", True)),
            max_repair_attempts=int(workflow_raw.get("max_repair_attempts", 3)),
            enable_candidate_repair=bool(
                workflow_raw.get("enable_candidate_repair", False)
            ),
            max_candidate_repair_attempts=max_candidate_repair_attempts,
            candidate_repair_strategy=candidate_repair_strategy,
            blueprint_repair_strategy=blueprint_repair_strategy,
            enable_post_sql_repair=bool(
                workflow_raw.get("enable_post_sql_repair", False)
            ),
            max_post_sql_repair_attempts=max_post_sql_repair_attempts,
            materialized_fanout_ratio_threshold=fanout_ratio_threshold,
            max_repair_iterations=max_post_sql_repair_attempts,
        ),
    )


def _parse_agents_config(
    raw_config: dict[str, Any],
    llm: LLMConfig,
    config_path: Path,
) -> AgentsConfig:
    agents_raw = raw_config.get("agents") or {}
    if not isinstance(agents_raw, dict):
        raise ValueError(f"Missing or invalid 'agents' section in {config_path}")

    agent_1_raw = agents_raw.get("agent_1") or {}
    if not isinstance(agent_1_raw, dict):
        raise ValueError(
            f"Missing or invalid 'agents.agent_1' section in {config_path}"
        )

    mode = str(agent_1_raw.get("mode", "mock")).lower().strip()
    if mode not in {"mock", "llm"}:
        raise ValueError(
            f"agents.agent_1.mode must be 'mock' or 'llm' in {config_path}"
        )

    agent_1 = AgentConfig(
        mode=mode,
        provider=str(agent_1_raw.get("provider", llm.default_provider)),
        model=validate_model_id(
            agent_1_raw.get("model", llm.default_model or DEFAULT_GROK_MODEL),
            "agents.agent_1.model",
            config_path,
        ),
        temperature=float(agent_1_raw.get("temperature", llm.temperature)),
        max_tokens=int(agent_1_raw.get("max_tokens", llm.max_tokens)),
    )

    agent_3_raw = agents_raw.get("agent_3") or {}
    if not isinstance(agent_3_raw, dict):
        raise ValueError(
            f"Missing or invalid 'agents.agent_3' section in {config_path}"
        )
    agent_3_mode = str(agent_3_raw.get("mode", "deterministic")).lower().strip()
    if agent_3_mode not in {"deterministic", "mock", "llm"}:
        raise ValueError(
            "agents.agent_3.mode must be 'deterministic', 'mock', or 'llm' "
            f"in {config_path}"
        )

    return AgentsConfig(
        agent_1=agent_1,
        agent_3=AgentConfig(
            mode=agent_3_mode,
            provider=str(agent_3_raw.get("provider", llm.default_provider)),
            model=validate_model_id(
                agent_3_raw.get("model", llm.default_model or DEFAULT_GROK_MODEL),
                "agents.agent_3.model",
                config_path,
            ),
            temperature=float(agent_3_raw.get("temperature", llm.temperature)),
            max_tokens=int(agent_3_raw.get("max_tokens", llm.max_tokens)),
        ),
    )


def validate_model_id(value: object, key: str, config_path: Path) -> str:
    if not isinstance(value, str) or not MODEL_ID_PATTERN.fullmatch(value):
        raise ValueError(
            f"Invalid model identifier for '{key}' in {config_path}. "
            "Use 1-200 model-ID characters without whitespace."
        )
    return value


def _parse_available_models(
    raw_models: object,
    default_model: str,
    config_path: Path,
) -> tuple[str, ...]:
    if raw_models is None:
        return (default_model,)
    if not isinstance(raw_models, list) or not raw_models:
        raise ValueError(
            f"'llm.available_models' must be a non-empty YAML list in {config_path}"
        )

    models: list[str] = []
    for index, raw_model in enumerate(raw_models):
        model = validate_model_id(
            raw_model,
            f"llm.available_models[{index}]",
            config_path,
        )
        if model in models:
            raise ValueError(
                f"Duplicate model '{model}' in 'llm.available_models' in {config_path}"
            )
        models.append(model)

    if default_model not in models:
        raise ValueError(
            f"'llm.default_model' must be included in 'llm.available_models' "
            f"in {config_path}"
        )
    return tuple(models)


def _parse_max_retries(raw_value: object, config_path: Path) -> int:
    try:
        max_retries = int(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"'llm.max_retries' must be an integer in {config_path}"
        ) from exc
    if not 0 <= max_retries <= 3:
        raise ValueError(f"'llm.max_retries' must be between 0 and 3 in {config_path}")
    return max_retries


def _parse_request_timeout_seconds(
    raw_value: object,
    config_path: Path,
) -> int:
    if isinstance(raw_value, bool) or not isinstance(raw_value, int):
        raise ValueError(
            f"'llm.request_timeout_seconds' must be an integer number of seconds "
            f"in {config_path}"
        )
    if not 30 <= raw_value <= 3600:
        raise ValueError(
            f"'llm.request_timeout_seconds' must be between 30 and 3600 seconds "
            f"in {config_path}"
        )
    return raw_value


def _required_mapping(
    raw_config: dict[str, Any], key: str, config_path: Path
) -> dict[str, Any]:
    value = raw_config.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"Missing or invalid '{key}' section in {config_path}")
    return value


def _required_value(raw_config: dict[str, Any], key: str, config_path: Path) -> Any:
    if key not in raw_config:
        raise ValueError(f"Missing required configuration key '{key}' in {config_path}")
    return raw_config[key]
