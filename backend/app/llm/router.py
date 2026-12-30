from urllib import parse

from fastapi import APIRouter, HTTPException, Query

from app.config import DEFAULT_CONFIG_PATH, load_config, load_provider_settings
from app.llm.openrouter import get_openrouter_catalog
from app.llm.providers import XAI_DEFAULT_BASE_URL
from app.llm.schemas import LLMModelCatalogResponse, LLMStatusResponse
from app.llm.types import LLMProviderError

router = APIRouter(prefix="/llm", tags=["llm"])


@router.get("/status", response_model=LLMStatusResponse)
def llm_status() -> LLMStatusResponse:
    """Return sanitized LLM configuration for frontend diagnostics."""
    config = load_config(DEFAULT_CONFIG_PATH)
    settings = load_provider_settings()
    agent_1 = config.agents.agent_1
    agent_3 = config.agents.agent_3
    return LLMStatusResponse(
        default_provider=config.llm.default_provider,
        default_model=config.llm.default_model,
        available_models=list(config.llm.available_models),
        agent_1={
            "mode": agent_1.mode,
            "provider": agent_1.provider,
            "model": agent_1.model,
            "temperature": agent_1.temperature,
            "max_tokens": agent_1.max_tokens,
        },
        agent_3={
            "mode": agent_3.mode,
            "provider": agent_3.provider,
            "model": agent_3.model,
            "temperature": agent_3.temperature,
            "max_tokens": agent_3.max_tokens,
        },
        xai_api_key_present=bool(settings.xai_api_key),
        xai_base_url=_sanitize_base_url(
            settings.xai_base_url or XAI_DEFAULT_BASE_URL
        ),
        openrouter_api_key_present=bool(settings.openrouter_api_key),
        openrouter_base_url=_sanitize_base_url(settings.openrouter_base_url),
        env_file=".env",
        env_restart_required=True,
    )


@router.get("/models", response_model=LLMModelCatalogResponse)
def llm_models(
    provider: str = Query(min_length=1),
    refresh: bool = False,
) -> LLMModelCatalogResponse:
    """Return a sanitized dynamic model catalog without exposing credentials."""
    normalized = provider.lower().strip()
    if normalized != "openrouter":
        raise HTTPException(
            status_code=400,
            detail="Dynamic model catalogs are currently available for openrouter.",
        )
    try:
        return get_openrouter_catalog().list_models(refresh=refresh)
    except LLMProviderError as exc:
        status_code = exc.status_code or (504 if exc.category == "timeout" else 502)
        raise HTTPException(status_code=status_code, detail=exc.to_dict()) from exc


def _sanitize_base_url(base_url: str) -> str:
    parsed = parse.urlsplit(base_url)
    hostname = parsed.hostname or ""
    if ":" in hostname:
        hostname = f"[{hostname}]"
    try:
        port = parsed.port
    except ValueError:
        port = None
    netloc = f"{hostname}:{port}" if port is not None else hostname
    return parse.urlunsplit(
        (parsed.scheme, netloc, parsed.path.rstrip("/"), "", "")
    )
