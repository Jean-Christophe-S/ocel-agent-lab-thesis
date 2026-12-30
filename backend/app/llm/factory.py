from app.config import LLMConfig
from app.llm.openrouter import OpenRouterProvider
from app.llm.providers import GrokProvider, MockProvider
from app.llm.types import LLMProvider


def create_llm_provider(
    config: LLMConfig, provider_name: str | None = None
) -> LLMProvider:
    provider = (provider_name or config.default_provider).lower().strip()

    match provider:
        case "mock":
            return MockProvider(
                model=config.default_model,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
            )
        case "xai":
            return GrokProvider(config)
        case "openrouter":
            return OpenRouterProvider(config)
        case _:
            supported = "mock, xai, openrouter"
            raise ValueError(
                f"Unsupported LLM provider '{provider}'. "
                f"Supported providers: {supported}."
            )
