from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal, Protocol

LLMProviderErrorCategory = Literal[
    "context_budget_exceeded",
    "missing_api_key",
    "authentication_failed",
    "insufficient_credits",
    "model_unavailable_or_no_access",
    "endpoint_not_found",
    "rate_limited",
    "provider_server_error",
    "timeout",
    "network_error",
    "invalid_provider_response",
    "output_limit_reached",
    "unknown_provider_error",
]


@dataclass(frozen=True)
class LLMProviderErrorDetails:
    """Sanitized provider failure details safe for API responses and traces."""

    provider: str
    model: str | None
    status_code: int | None
    category: LLMProviderErrorCategory
    user_message: str
    technical_message: str | None
    retryable: bool
    attempt_count: int = 1
    max_attempts: int = 1
    request_timeout_seconds: int | None = None
    elapsed_seconds: float | None = None
    timeout_kind: str | None = None
    safe_details: dict[str, Any] = field(default_factory=dict)
    type: Literal["llm_provider_error"] = "llm_provider_error"

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "provider": self.provider,
            "model": self.model,
            "status_code": self.status_code,
            "category": self.category,
            "user_message": self.user_message,
            "technical_message": self.technical_message,
            "retryable": self.retryable,
            "attempt_count": self.attempt_count,
            "max_attempts": self.max_attempts,
            "request_timeout_seconds": self.request_timeout_seconds,
            "elapsed_seconds": self.elapsed_seconds,
            "timeout_kind": self.timeout_kind,
            "safe_details": self.safe_details,
        }


class LLMProviderError(RuntimeError):
    """Structured provider failure with redacted, user-facing diagnostics."""

    def __init__(
        self,
        user_message: str,
        *,
        provider: str,
        category: LLMProviderErrorCategory,
        model: str | None = None,
        status_code: int | None = None,
        technical_message: str | None = None,
        retryable: bool = False,
        attempt_count: int = 1,
        max_attempts: int = 1,
        request_timeout_seconds: int | None = None,
        elapsed_seconds: float | None = None,
        timeout_kind: str | None = None,
        safe_details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(user_message)
        self.provider = provider
        self.model = model
        self.status_code = status_code
        self.category = category
        self.user_message = user_message
        self.technical_message = technical_message
        self.retryable = retryable
        self.attempt_count = attempt_count
        self.max_attempts = max_attempts
        self.request_timeout_seconds = request_timeout_seconds
        self.elapsed_seconds = elapsed_seconds
        self.timeout_kind = timeout_kind
        self.safe_details = safe_details or {}
        self.endpoint_url = self.safe_details.get("endpoint")
        self.details = LLMProviderErrorDetails(
            provider=provider,
            model=model,
            status_code=status_code,
            category=category,
            user_message=user_message,
            technical_message=technical_message,
            retryable=retryable,
            attempt_count=attempt_count,
            max_attempts=max_attempts,
            request_timeout_seconds=request_timeout_seconds,
            elapsed_seconds=elapsed_seconds,
            timeout_kind=timeout_kind,
            safe_details=self.safe_details,
        )

    def to_dict(self) -> dict[str, Any]:
        return self.details.to_dict()


@dataclass(frozen=True)
class LLMRequest:
    """Provider-neutral request used by agents before provider-specific mapping."""

    prompt: str
    system_prompt: str | None = None
    response_format: dict[str, Any] | None = None
    response_schema: dict[str, Any] | None = None


@dataclass(frozen=True)
class LLMResponse:
    """Provider-neutral response plus optional raw payload for reproducibility."""

    content: str
    raw_response: dict[str, Any] | None = None
    provider_attempt_count: int = 1
    requested_model: str | None = None
    actual_model: str | None = None
    model_provider: str | None = None
    upstream_provider: str | None = None
    response_id: str | None = None
    cost_usd: float | None = None
    cost_source: Literal["actual", "estimated", "unavailable"] = "unavailable"
    pricing_snapshot: dict[str, str | None] | None = None
    response_timestamp: datetime | None = None


class LLMProvider(Protocol):
    def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate text or a structured response from an LLM request."""
