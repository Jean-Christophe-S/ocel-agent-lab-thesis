from datetime import datetime

from pydantic import BaseModel, Field


class AgentLLMStatus(BaseModel):
    mode: str
    provider: str
    model: str
    temperature: float
    max_tokens: int = Field(ge=1)


class LLMStatusResponse(BaseModel):
    default_provider: str
    default_model: str
    available_models: list[str]
    agent_1: AgentLLMStatus
    agent_3: AgentLLMStatus
    xai_api_key_present: bool
    xai_base_url: str
    openrouter_api_key_present: bool = False
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    supported_providers: list[str] = Field(
        default_factory=lambda: ["mock", "xai", "openrouter"]
    )
    env_file: str
    env_restart_required: bool


class LLMModelCatalogEntry(BaseModel):
    id: str
    name: str
    description: str | None = None
    model_provider: str
    context_length: int | None = None
    input_price_per_token: str | None = None
    output_price_per_token: str | None = None
    request_price: str | None = None
    cache_read_price_per_token: str | None = None
    cache_write_price_per_token: str | None = None
    free: bool = False
    supported_parameters: list[str] = Field(default_factory=list)
    input_modalities: list[str] = Field(default_factory=list)
    output_modalities: list[str] = Field(default_factory=list)
    max_completion_tokens: int | None = None
    expiration_date: str | None = None
    compatible: bool
    incompatibility_reason: str | None = None


class LLMModelCatalogResponse(BaseModel):
    provider: str
    models: list[LLMModelCatalogEntry] = Field(default_factory=list)
    source: str
    fetched_at: datetime | None = None
    stale: bool = False
    key_present: bool
    error: str | None = None
