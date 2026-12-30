import json
import re
import socket
from time import perf_counter, sleep
from typing import Any
from urllib import error, parse, request

from app.config import LLMConfig, load_provider_settings
from app.llm.types import LLMProviderError, LLMRequest, LLMResponse
from app.llm.xai_catalog import XAICatalog

XAI_DEFAULT_BASE_URL = "https://api.x.ai/v1"
XAI_CHAT_COMPLETIONS_PATH = "/chat/completions"
MAX_SAFE_PROVIDER_TEXT_LENGTH = 500
REASONING_EFFORT_MODELS = frozenset(("grok-4.5", "grok-4.6", "grok-4.7"))

UUID_PATTERN = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
SECRET_PATTERNS = [
    re.compile(r"Bearer\s+[A-Za-z0-9._~+/=-]+", re.IGNORECASE),
    re.compile(r"\bxai-[A-Za-z0-9_-]+\b", re.IGNORECASE),
    re.compile(r"\bsk-[A-Za-z0-9_-]+\b", re.IGNORECASE),
]


class MockProvider:
    """Deterministic provider used by tests and local non-LLM workflow runs."""

    provider_name = "mock"

    def __init__(
        self,
        response: str | list[str] = "mock response",
        raw_response: dict[str, Any] | list[dict[str, Any] | None] | None = None,
        model: str = "mock",
        temperature: float = 0.0,
        max_tokens: int = 0,
    ) -> None:
        self.responses = [response] if isinstance(response, str) else list(response)
        if not self.responses:
            self.responses = ["mock response"]
        if raw_response is None or isinstance(raw_response, dict):
            self.raw_responses = [raw_response]
        else:
            self.raw_responses = list(raw_response)
        if not self.raw_responses:
            self.raw_responses = [None]
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.requests: list[LLMRequest] = []

    @property
    def response(self) -> str:
        return self.responses[0]

    def generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        response_index = min(len(self.requests) - 1, len(self.responses) - 1)
        raw_response_index = min(len(self.requests) - 1, len(self.raw_responses) - 1)
        return LLMResponse(
            content=self.responses[response_index],
            raw_response=self.raw_responses[raw_response_index],
        )


class GrokProvider:
    """xAI/Grok chat-completions provider behind the generic LLM interface."""

    def __init__(
        self,
        config: LLMConfig,
        api_key: str | None = None,
        base_url: str | None = None,
        api_url: str | None = None,
    ) -> None:
        self.config = config
        self.provider_name = "xai"
        self.model = config.default_model
        self.temperature = config.temperature
        self.max_tokens = config.max_tokens
        provider_settings = load_provider_settings()
        self.api_key = api_key or provider_settings.xai_api_key
        self.base_url = _normalize_base_url(
            base_url or provider_settings.xai_base_url or XAI_DEFAULT_BASE_URL
        )
        self.api_url = api_url or _chat_completions_url(self.base_url)

        if not self.api_key:
            raise LLMProviderError(
                "Missing XAI_API_KEY. Set it in the backend environment and "
                "restart the backend.",
                provider="xai",
                model=self.model,
                category="missing_api_key",
                technical_message="XAI_API_KEY is not set in the backend process.",
                retryable=False,
                safe_details={"env_var": "XAI_API_KEY"},
            )

        # Metadata is loaded only when an evidence cost reservation needs it;
        # ordinary generation and constructor validation make no catalog call.
        self.catalog = XAICatalog(api_key=self.api_key, base_url=self.base_url)

    def generate(self, request_data: LLMRequest) -> LLMResponse:
        """Send an OpenAI-style chat completion request and normalize the response."""
        last_error: LLMProviderError | None = None
        max_attempts = self.config.max_retries + 1
        operation_started = perf_counter()
        for attempt_count in range(1, max_attempts + 1):
            try:
                response = self._generate_once(request_data)
                return LLMResponse(
                    content=response.content,
                    raw_response=response.raw_response,
                    provider_attempt_count=attempt_count,
                )
            except LLMProviderError as exc:
                last_error = exc
                if not exc.retryable or attempt_count > self.config.max_retries:
                    raise _with_attempt_metadata(
                        exc,
                        attempt_count=attempt_count,
                        max_attempts=max_attempts,
                        elapsed_seconds=_elapsed_seconds(operation_started),
                    ) from exc

                sleep(min(2 ** (attempt_count - 1), 8))

        # The bounded loop always returns or raises. This guard keeps that invariant
        # explicit for type checkers without hiding an inconsistent state.
        if last_error is not None:
            raise _with_attempt_metadata(
                last_error,
                attempt_count=max_attempts,
                max_attempts=max_attempts,
                elapsed_seconds=_elapsed_seconds(operation_started),
            )
        raise RuntimeError("xAI provider retry loop terminated without a result")

    def _generate_once(self, request_data: LLMRequest) -> LLMResponse:
        payload = self._build_payload(request_data)
        http_request = request.Request(
            self.api_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        attempt_started = perf_counter()
        timeout_kind = "connect_or_response_headers"
        try:
            with request.urlopen(
                http_request,
                timeout=self.config.request_timeout_seconds,
            ) as response:
                timeout_kind = "read"
                raw_body = response.read().decode("utf-8")
        except error.HTTPError as exc:
            raise _provider_error_from_http_error(
                exc,
                endpoint_url=self.api_url,
                model=self.model,
            ) from exc
        except TimeoutError as exc:
            raise _provider_timeout_error(
                self.model,
                self.api_url,
                request_timeout_seconds=self.config.request_timeout_seconds,
                elapsed_seconds=_elapsed_seconds(attempt_started),
                timeout_kind=timeout_kind,
            ) from exc
        except error.URLError as exc:
            if _is_timeout_reason(exc.reason):
                raise _provider_timeout_error(
                    self.model,
                    self.api_url,
                    request_timeout_seconds=self.config.request_timeout_seconds,
                    elapsed_seconds=_elapsed_seconds(attempt_started),
                    timeout_kind=timeout_kind,
                ) from exc
            raise LLMProviderError(
                "xAI network request failed. Check connectivity and XAI_BASE_URL.",
                provider="xai",
                model=self.model,
                category="network_error",
                technical_message=_redact_sensitive(_safe_error_reason(exc.reason)),
                retryable=False,
                safe_details={
                    "endpoint": _safe_endpoint(self.api_url),
                    "request_outcome": "unknown",
                },
            ) from exc

        try:
            raw_response = json.loads(raw_body)
        except json.JSONDecodeError as exc:
            raise _invalid_provider_response_error(
                model=self.model,
                endpoint_url=self.api_url,
                technical_message="xAI response was not valid JSON.",
            ) from exc

        return LLMResponse(
            content=_extract_message_content(
                raw_response,
                model=self.model,
                endpoint_url=self.api_url,
            ),
            raw_response=raw_response,
        )

    def _build_payload(self, request_data: LLMRequest) -> dict[str, Any]:
        # Agents stay provider-neutral; only this adapter knows the xAI chat schema.
        messages: list[dict[str, str]] = []
        if request_data.system_prompt:
            messages.append({"role": "system", "content": request_data.system_prompt})
        messages.append({"role": "user", "content": request_data.prompt})

        payload: dict[str, Any] = {
            "model": self.config.default_model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }

        if request_data.response_format is not None:
            payload["response_format"] = request_data.response_format

        if (
            self.config.reasoning_effort is not None
            and self.model in REASONING_EFFORT_MODELS
        ):
            payload["reasoning_effort"] = self.config.reasoning_effort

        return payload


def _normalize_base_url(base_url: str) -> str:
    return base_url.rstrip("/")


def _chat_completions_url(base_url: str) -> str:
    return f"{_normalize_base_url(base_url)}{XAI_CHAT_COMPLETIONS_PATH}"


def _provider_error_from_http_error(
    exc: error.HTTPError,
    endpoint_url: str,
    model: str,
) -> LLMProviderError:
    status_code = exc.code
    body_text = _read_http_error_body(exc)
    body_payload = _json_object_or_none(body_text)
    provider_code = _provider_error_code(body_payload)
    provider_text = _provider_error_text(body_payload, fallback=exc.reason)
    safe_provider_text = _truncate(_redact_sensitive(provider_text))

    safe_details: dict[str, Any] = {
        "endpoint": _safe_endpoint(endpoint_url),
    }
    if provider_code:
        safe_details["provider_error_code"] = _truncate(
            _redact_sensitive(provider_code)
        )
    if safe_provider_text:
        safe_details["provider_error_text"] = safe_provider_text

    if status_code in {401, 403}:
        return LLMProviderError(
            "xAI authentication failed. Check that XAI_API_KEY is valid and "
            "available to the backend process.",
            provider="xai",
            model=model,
            status_code=status_code,
            category="authentication_failed",
            technical_message=safe_provider_text or f"HTTP {status_code}: {exc.reason}",
            retryable=False,
            safe_details=safe_details,
        )

    if status_code == 404 and _looks_like_model_access_error(safe_provider_text):
        return LLMProviderError(
            "The requested xAI model is unavailable or the current API key does "
            "not have access to it. Check the configured model name and API key "
            "permissions.",
            provider="xai",
            model=model,
            status_code=status_code,
            category="model_unavailable_or_no_access",
            technical_message=safe_provider_text,
            retryable=False,
            safe_details=safe_details,
        )

    if status_code == 404:
        return LLMProviderError(
            "xAI endpoint not found. Check XAI_BASE_URL and the chat "
            "completions path.",
            provider="xai",
            model=model,
            status_code=status_code,
            category="endpoint_not_found",
            technical_message=safe_provider_text or f"HTTP 404: {exc.reason}",
            retryable=False,
            safe_details=safe_details,
        )

    if status_code == 429:
        return LLMProviderError(
            "xAI rate limit reached. Try again later.",
            provider="xai",
            model=model,
            status_code=status_code,
            category="rate_limited",
            technical_message=safe_provider_text,
            retryable=True,
            safe_details=safe_details,
        )

    if 500 <= status_code <= 599:
        return LLMProviderError(
            "xAI upstream provider error. Try again later.",
            provider="xai",
            model=model,
            status_code=status_code,
            category="provider_server_error",
            technical_message=safe_provider_text or f"HTTP {status_code}: {exc.reason}",
            retryable=True,
            safe_details=safe_details,
        )

    return LLMProviderError(
        "xAI request failed with an unknown provider error.",
        provider="xai",
        model=model,
        status_code=status_code,
        category="unknown_provider_error",
        technical_message=safe_provider_text or f"HTTP {status_code}: {exc.reason}",
        retryable=False,
        safe_details=safe_details,
    )


def _provider_timeout_error(
    model: str,
    endpoint_url: str,
    *,
    request_timeout_seconds: int,
    elapsed_seconds: float,
    timeout_kind: str,
) -> LLMProviderError:
    return LLMProviderError(
        "xAI request reached the configured request timeout. Try again later.",
        provider="xai",
        model=model,
        category="timeout",
        technical_message=(
            "The xAI HTTP operation exceeded its configured blocking-operation timeout."
        ),
        retryable=False,
        request_timeout_seconds=request_timeout_seconds,
        elapsed_seconds=elapsed_seconds,
        timeout_kind=timeout_kind,
        safe_details={
            "endpoint": _safe_endpoint(endpoint_url),
            "attempt_elapsed_seconds": elapsed_seconds,
            "request_outcome": "unknown",
        },
    )


def _with_attempt_metadata(
    exc: LLMProviderError,
    *,
    attempt_count: int,
    max_attempts: int,
    elapsed_seconds: float,
) -> LLMProviderError:
    """Copy a sanitized provider failure with its bounded transport attempt count."""
    return LLMProviderError(
        exc.user_message,
        provider=exc.provider,
        category=exc.category,
        model=exc.model,
        status_code=exc.status_code,
        technical_message=exc.technical_message,
        retryable=exc.retryable,
        attempt_count=attempt_count,
        max_attempts=max_attempts,
        request_timeout_seconds=exc.request_timeout_seconds,
        elapsed_seconds=elapsed_seconds,
        timeout_kind=exc.timeout_kind,
        safe_details=dict(exc.safe_details),
    )


def _elapsed_seconds(started: float) -> float:
    return round(max(0.0, perf_counter() - started), 3)


def _invalid_provider_response_error(
    model: str | None,
    endpoint_url: str | None,
    technical_message: str,
) -> LLMProviderError:
    safe_details: dict[str, Any] = {}
    if endpoint_url:
        safe_details["endpoint"] = _safe_endpoint(endpoint_url)
    return LLMProviderError(
        "xAI returned an invalid response format.",
        provider="xai",
        model=model,
        category="invalid_provider_response",
        technical_message=_redact_sensitive(technical_message),
        retryable=False,
        safe_details=safe_details,
    )


def _read_http_error_body(exc: error.HTTPError) -> str | None:
    try:
        body = exc.read()
    except (OSError, ValueError):
        return None
    if not body:
        return None
    if isinstance(body, bytes):
        return body.decode("utf-8", errors="replace")
    return str(body)


def _json_object_or_none(text: str | None) -> dict[str, Any] | None:
    if not text:
        return None
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def _provider_error_code(payload: dict[str, Any] | None) -> str | None:
    if not payload:
        return None
    for key in ("code", "type"):
        value = payload.get(key)
        if isinstance(value, str):
            return value
    error_value = payload.get("error")
    if isinstance(error_value, dict):
        value = error_value.get("code") or error_value.get("type")
        if isinstance(value, str):
            return value
    return None


def _provider_error_text(
    payload: dict[str, Any] | None,
    fallback: object | None,
) -> str:
    if payload:
        for key in ("error", "message", "detail"):
            value = payload.get(key)
            if isinstance(value, str):
                return value
            if isinstance(value, dict):
                nested = value.get("message") or value.get("error")
                if isinstance(nested, str):
                    return nested
    return _safe_error_reason(fallback)


def _looks_like_model_access_error(text: str) -> bool:
    normalized = text.lower()
    if "model" not in normalized:
        return False
    return any(
        phrase in normalized
        for phrase in (
            "does not exist",
            "no access",
            "does not have access",
            "not have access",
            "not found",
            "unavailable",
        )
    )


def _safe_endpoint(endpoint_url: str) -> str:
    parsed = parse.urlsplit(endpoint_url)
    return parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", ""))


def _safe_error_reason(reason: object) -> str:
    text = str(reason).strip()
    return text or "unknown network error"


def _redact_sensitive(text: str) -> str:
    redacted = UUID_PATTERN.sub("[redacted-team-id]", text)
    for pattern in SECRET_PATTERNS:
        replacement = (
            "Bearer [redacted-secret]"
            if "Bearer" in pattern.pattern
            else "[redacted-secret]"
        )
        redacted = pattern.sub(replacement, redacted)
    return redacted


def _truncate(text: str, limit: int = MAX_SAFE_PROVIDER_TEXT_LENGTH) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def _is_timeout_reason(reason: object) -> bool:
    return isinstance(reason, (TimeoutError, socket.timeout))


def _extract_message_content(
    raw_response: dict[str, Any],
    *,
    model: str | None = None,
    endpoint_url: str | None = None,
) -> str:
    try:
        content = raw_response["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise _invalid_provider_response_error(
            model=model,
            endpoint_url=endpoint_url,
            technical_message=(
                "xAI response did not contain choices[0].message.content."
            ),
        ) from exc

    if not isinstance(content, str):
        raise _invalid_provider_response_error(
            model=model,
            endpoint_url=endpoint_url,
            technical_message="xAI response message content was not a string.",
        )

    return content
