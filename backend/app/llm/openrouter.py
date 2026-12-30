from __future__ import annotations

import json
import socket
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from http.client import IncompleteRead
from threading import Lock
from time import monotonic, perf_counter, sleep
from typing import Any
from urllib import error, parse, request

from app.config import LLMConfig, ProviderSettings, load_provider_settings
from app.llm.schemas import LLMModelCatalogEntry, LLMModelCatalogResponse
from app.llm.types import LLMProviderError, LLMRequest, LLMResponse

OPENROUTER_DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_CHAT_COMPLETIONS_PATH = "/chat/completions"
OPENROUTER_USER_MODELS_PATH = "/models/user"
OPENROUTER_PUBLIC_MODELS_PATH = "/models"
MAX_CATALOG_PAGES = 20


@dataclass
class _CatalogCache:
    response: LLMModelCatalogResponse
    expires_at: float


class OpenRouterModelCatalog:
    """Key-aware model catalog with bounded TTL and stale-cache fallback."""

    def __init__(
        self,
        settings: ProviderSettings | None = None,
        *,
        clock=monotonic,
    ) -> None:
        self.settings = settings or load_provider_settings()
        self._clock = clock
        self._cache: _CatalogCache | None = None
        self._lock = Lock()

    def list_models(self, *, refresh: bool = False) -> LLMModelCatalogResponse:
        if not self.settings.openrouter_api_key:
            return LLMModelCatalogResponse(
                provider="openrouter",
                source="none",
                key_present=False,
                error=(
                    "OPENROUTER_API_KEY is not configured in the backend environment."
                ),
            )

        with self._lock:
            now = self._clock()
            if self._cache and not refresh and self._cache.expires_at > now:
                return self._cache.response.model_copy(deep=True)
            try:
                raw_models, source = self._fetch_preferred_catalog()
                response = LLMModelCatalogResponse(
                    provider="openrouter",
                    models=[_parse_model(item) for item in raw_models],
                    source=source,
                    fetched_at=datetime.now(UTC),
                    stale=False,
                    key_present=True,
                )
                response.models.sort(
                    key=lambda item: (
                        not item.compatible,
                        item.model_provider.lower(),
                        item.name.lower(),
                        item.id.lower(),
                    )
                )
                self._cache = _CatalogCache(
                    response=response,
                    expires_at=(now + self.settings.openrouter_model_cache_ttl_seconds),
                )
                return response.model_copy(deep=True)
            except LLMProviderError as exc:
                if self._cache:
                    return self._cache.response.model_copy(
                        update={"stale": True, "error": exc.user_message},
                        deep=True,
                    )
                raise

    def require_compatible_model(self, model_id: str) -> LLMModelCatalogEntry:
        catalog = self.list_models()
        model = next((item for item in catalog.models if item.id == model_id), None)
        if model is None:
            raise LLMProviderError(
                "The selected OpenRouter model is not available for this API key.",
                provider="openrouter",
                model=model_id,
                category="model_unavailable_or_no_access",
                retryable=False,
                safe_details={"catalog_source": catalog.source},
            )
        if not model.compatible:
            raise LLMProviderError(
                "The selected OpenRouter model cannot provide the structured text "
                "output required by this agent.",
                provider="openrouter",
                model=model_id,
                category="model_unavailable_or_no_access",
                technical_message=model.incompatibility_reason,
                retryable=False,
                safe_details={"catalog_source": catalog.source},
            )
        return model

    def _fetch_preferred_catalog(self) -> tuple[list[dict[str, Any]], str]:
        try:
            return self._fetch_pages(OPENROUTER_USER_MODELS_PATH), "models/user"
        except LLMProviderError as exc:
            if exc.status_code not in {404, 405}:
                raise
        return self._fetch_pages(OPENROUTER_PUBLIC_MODELS_PATH), "models"

    def _fetch_pages(self, initial_path: str) -> list[dict[str, Any]]:
        url = _url(self.settings.openrouter_base_url, initial_path)
        models: list[dict[str, Any]] = []
        visited: set[str] = set()
        for _ in range(MAX_CATALOG_PAGES):
            if url in visited:
                raise _catalog_response_error(
                    "Model catalog pagination repeated a URL."
                )
            visited.add(url)
            payload = self._get_json(url)
            data = payload.get("data")
            if not isinstance(data, list):
                raise _catalog_response_error(
                    "Model catalog did not contain a data list."
                )
            models.extend(item for item in data if isinstance(item, dict))
            next_value = _next_page_value(payload)
            if not next_value:
                return models
            url = _safe_next_url(
                base_url=self.settings.openrouter_base_url,
                current_url=url,
                next_value=next_value,
            )
        raise _catalog_response_error("Model catalog exceeded the pagination limit.")

    def _get_json(self, url: str) -> dict[str, Any]:
        http_request = request.Request(
            url,
            headers=_headers(self.settings),
            method="GET",
        )
        try:
            with request.urlopen(http_request, timeout=30) as response:
                raw_body = response.read().decode("utf-8")
        except error.HTTPError as exc:
            raise _openrouter_http_error(exc, url, model=None) from exc
        except TimeoutError as exc:
            raise LLMProviderError(
                "OpenRouter model catalog request timed out.",
                provider="openrouter",
                model=None,
                category="timeout",
                retryable=True,
                request_timeout_seconds=30,
                timeout_kind="catalog",
                safe_details={"endpoint": _safe_endpoint(url)},
            ) from exc
        except error.URLError as exc:
            raise LLMProviderError(
                "OpenRouter model catalog could not be reached.",
                provider="openrouter",
                model=None,
                category="network_error",
                technical_message=_safe_text(exc.reason),
                retryable=True,
                safe_details={"endpoint": _safe_endpoint(url)},
            ) from exc
        try:
            payload = json.loads(raw_body)
        except json.JSONDecodeError as exc:
            raise _catalog_response_error(
                "Model catalog returned invalid JSON."
            ) from exc
        if not isinstance(payload, dict):
            raise _catalog_response_error("Model catalog response was not an object.")
        return payload


class OpenRouterProvider:
    """OpenAI-compatible OpenRouter adapter behind the generic LLM interface."""

    provider_name = "openrouter"

    def __init__(
        self,
        config: LLMConfig,
        *,
        settings: ProviderSettings | None = None,
        catalog: OpenRouterModelCatalog | None = None,
    ) -> None:
        self.config = config
        self.settings = settings or load_provider_settings()
        self.model = config.default_model
        self.temperature = config.temperature
        self.max_tokens = config.max_tokens
        self.catalog = catalog or get_openrouter_catalog(self.settings)
        self.api_url = _url(
            self.settings.openrouter_base_url,
            OPENROUTER_CHAT_COMPLETIONS_PATH,
        )
        if not self.settings.openrouter_api_key:
            raise LLMProviderError(
                "Missing OPENROUTER_API_KEY. Set it in the backend environment "
                "and restart the backend.",
                provider="openrouter",
                model=self.model,
                category="missing_api_key",
                technical_message=(
                    "OPENROUTER_API_KEY is not set in the backend process."
                ),
                retryable=False,
                safe_details={"env_var": "OPENROUTER_API_KEY"},
            )

    def generate(self, request_data: LLMRequest) -> LLMResponse:
        model = self.catalog.require_compatible_model(self.model)
        max_attempts = self.config.max_retries + 1
        operation_started = perf_counter()
        last_error: LLMProviderError | None = None
        for attempt_count in range(1, max_attempts + 1):
            try:
                response = self._generate_once(request_data, model)
                return replace(response, provider_attempt_count=attempt_count)
            except LLMProviderError as exc:
                last_error = exc
                if not exc.retryable or attempt_count >= max_attempts:
                    raise _with_attempts(
                        exc,
                        attempt_count=attempt_count,
                        max_attempts=max_attempts,
                        elapsed_seconds=_elapsed(operation_started),
                    ) from exc
                sleep(min(2 ** (attempt_count - 1), 8))
        if last_error:
            raise last_error
        raise RuntimeError("OpenRouter retry loop terminated without a result")

    def _generate_once(
        self,
        request_data: LLMRequest,
        model: LLMModelCatalogEntry,
    ) -> LLMResponse:
        payload = self._build_payload(request_data, model)
        http_request = request.Request(
            self.api_url,
            data=json.dumps(payload).encode("utf-8"),
            headers=_headers(self.settings),
            method="POST",
        )
        started = perf_counter()
        timeout_kind = "connect_or_response_headers"
        try:
            with request.urlopen(
                http_request,
                timeout=self.config.request_timeout_seconds,
            ) as response:
                timeout_kind = "read"
                raw_body = response.read().decode("utf-8")
        except IncompleteRead as exc:
            raise LLMProviderError(
                "OpenRouter disconnected before its HTTP response was complete.",
                provider="openrouter",
                model=self.model,
                category="network_error",
                technical_message=(
                    "Incomplete HTTP response body; no partial JSON accepted."
                ),
                retryable=False,
                request_timeout_seconds=self.config.request_timeout_seconds,
                elapsed_seconds=_elapsed(started),
                safe_details={
                    "endpoint": _safe_endpoint(self.api_url),
                    "partial_bytes_received": len(exc.partial),
                    "expected_remaining_bytes": exc.expected,
                    "request_outcome": "unknown",
                },
            ) from exc
        except error.HTTPError as exc:
            raise _openrouter_http_error(exc, self.api_url, self.model) from exc
        except TimeoutError as exc:
            raise _timeout_error(
                self.model,
                self.api_url,
                self.config.request_timeout_seconds,
                _elapsed(started),
                timeout_kind,
            ) from exc
        except error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise _timeout_error(
                    self.model,
                    self.api_url,
                    self.config.request_timeout_seconds,
                    _elapsed(started),
                    timeout_kind,
                ) from exc
            raise LLMProviderError(
                "OpenRouter network request failed. Check connectivity and the "
                "configured base URL.",
                provider="openrouter",
                model=self.model,
                category="network_error",
                technical_message=_safe_text(exc.reason),
                retryable=False,
                safe_details={
                    "endpoint": _safe_endpoint(self.api_url),
                    "request_outcome": "unknown",
                },
            ) from exc
        try:
            raw_response = json.loads(raw_body)
        except json.JSONDecodeError as exc:
            raise _invalid_response("OpenRouter response was not valid JSON.") from exc
        if not isinstance(raw_response, dict):
            raise _invalid_response("OpenRouter response was not an object.")
        raw_response = _redact_payload(
            raw_response,
            self.settings.openrouter_api_key,
        )
        try:
            content = _message_content(raw_response)
        except LLMProviderError as exc:
            # A reasoning-only or truncated response can have null content.
            # Retain diagnostics without accepting it as a usable completion or
            # persisting provider reasoning/message text in an error payload.
            choices = raw_response.get("choices")
            choice = choices[0] if isinstance(choices, list) and choices else {}
            choice = choice if isinstance(choice, dict) else {}
            usage = raw_response.get("usage")
            usage = usage if isinstance(usage, dict) else {}
            safe_usage = {
                key: value
                for key, value in usage.items()
                if key in {"prompt_tokens", "completion_tokens", "total_tokens", "cost"}
                and isinstance(value, (int, float))
                and not isinstance(value, bool)
            }
            message = choice.get("message")
            message = message if isinstance(message, dict) else {}
            finish = _safe_text(choice.get("finish_reason"))
            raise LLMProviderError(
                str(exc),
                provider="openrouter",
                model=self.model,
                category="output_limit_reached" if finish == "length" else exc.category,
                technical_message=exc.details.technical_message,
                retryable=False,
                request_timeout_seconds=self.config.request_timeout_seconds,
                elapsed_seconds=_elapsed(started),
                safe_details={
                    "response_id": _safe_text(raw_response.get("id")),
                    "actual_model": _safe_text(raw_response.get("model")),
                    "upstream_provider": _safe_text(_upstream_provider(raw_response)),
                    "finish_reason": finish,
                    "native_finish_reason": _safe_text(
                        choice.get("native_finish_reason")
                    ),
                    "content_type": type(message.get("content")).__name__,
                    "usage": safe_usage,
                },
            ) from exc
        usage = raw_response.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        cost, source = _cost_from_usage(usage, model)
        actual_model = _optional_string(raw_response.get("model"))
        upstream_provider = _upstream_provider(raw_response)
        return LLMResponse(
            content=content,
            raw_response=raw_response,
            requested_model=self.model,
            actual_model=actual_model,
            model_provider=_model_provider(actual_model or self.model),
            upstream_provider=upstream_provider,
            response_id=_optional_string(raw_response.get("id")),
            cost_usd=float(cost) if cost is not None else None,
            cost_source=source,
            pricing_snapshot=_pricing_snapshot(model),
            response_timestamp=datetime.now(UTC),
        )

    def _build_payload(
        self,
        request_data: LLMRequest,
        model: LLMModelCatalogEntry,
    ) -> dict[str, Any]:
        messages: list[dict[str, str]] = []
        if request_data.system_prompt:
            messages.append({"role": "system", "content": request_data.system_prompt})
        messages.append({"role": "user", "content": request_data.prompt})
        supported = set(model.supported_parameters)
        # Include the reserved completion in the conservative preflight bound.
        prompt_bound = sum(
            len(message["content"].encode("utf-8")) for message in messages
        )
        if (
            model.context_length
            and prompt_bound + self.max_tokens + 64 > model.context_length
        ):
            raise LLMProviderError(
                "Prompt plus reserved output exceeds the model context upper bound.",
                provider="openrouter",
                model=self.model,
                category="context_budget_exceeded",
                retryable=False,
                safe_details={
                    "prompt_utf8_upper_bound": prompt_bound,
                    "reserved_output_tokens": self.max_tokens,
                    "context_length": model.context_length,
                },
            )
        if (
            model.max_completion_tokens
            and self.max_tokens > model.max_completion_tokens
        ):
            raise LLMProviderError(
                "Requested output budget exceeds the model completion limit.",
                provider="openrouter",
                model=self.model,
                category="context_budget_exceeded",
                retryable=False,
            )
        payload: dict[str, Any] = {"model": self.model, "messages": messages}
        if self.config.reasoning_effort:
            if "reasoning" not in supported:
                raise LLMProviderError(
                    "The selected OpenRouter model does not support the explicitly "
                    "requested reasoning effort.",
                    provider="openrouter",
                    model=self.model,
                    category="model_unavailable_or_no_access",
                    retryable=False,
                )
            payload["reasoning"] = {"effort": self.config.reasoning_effort}
            # JSON-only requests must retain their effort setting too. Otherwise
            # routing may silently select an endpoint that ignores reasoning.
            payload["provider"] = {"require_parameters": True}
        if "temperature" in supported:
            payload["temperature"] = self.temperature
        if "max_tokens" in supported:
            payload["max_tokens"] = self.max_tokens
        elif "max_completion_tokens" in supported:
            payload["max_completion_tokens"] = self.max_tokens
        if request_data.response_format is not None:
            if not ({"response_format", "structured_outputs"} & supported):
                raise LLMProviderError(
                    "The selected OpenRouter model does not support structured "
                    "response formatting required by this agent.",
                    provider="openrouter",
                    model=self.model,
                    category="model_unavailable_or_no_access",
                    retryable=False,
                )
            payload["response_format"] = request_data.response_format
            payload.setdefault("provider", {})["require_parameters"] = True
            if (
                self.config.native_structured_output
                and request_data.response_schema
                and "structured_outputs" in supported
            ):
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "agent_artifact",
                        "strict": False,
                        "schema": request_data.response_schema,
                    },
                }
                payload["provider"] = {"require_parameters": True}
        return payload


_catalog_instances: dict[tuple[str, bool, int], OpenRouterModelCatalog] = {}
_catalog_instances_lock = Lock()


def get_openrouter_catalog(
    settings: ProviderSettings | None = None,
) -> OpenRouterModelCatalog:
    resolved = settings or load_provider_settings()
    key = (
        resolved.openrouter_base_url,
        bool(resolved.openrouter_api_key),
        resolved.openrouter_model_cache_ttl_seconds,
    )
    with _catalog_instances_lock:
        catalog = _catalog_instances.get(key)
        if catalog is None:
            catalog = OpenRouterModelCatalog(resolved)
            _catalog_instances[key] = catalog
        return catalog


def _parse_model(raw: dict[str, Any]) -> LLMModelCatalogEntry:
    model_id = str(raw.get("id") or "").strip()
    architecture = raw.get("architecture")
    architecture = architecture if isinstance(architecture, dict) else {}
    top_provider = raw.get("top_provider")
    top_provider = top_provider if isinstance(top_provider, dict) else {}
    pricing = raw.get("pricing")
    pricing = pricing if isinstance(pricing, dict) else {}
    supported = [
        str(item)
        for item in raw.get("supported_parameters", [])
        if isinstance(item, str)
    ]
    input_modalities = _string_list(architecture.get("input_modalities"))
    output_modalities = _string_list(architecture.get("output_modalities"))
    compatible, reason = _compatibility(
        input_modalities,
        output_modalities,
        supported,
        raw.get("expiration_date"),
    )
    prompt_price = _price(pricing, "prompt")
    completion_price = _price(pricing, "completion")
    request_price = _price(pricing, "request")
    free = all(
        value is not None and _decimal(value) == 0
        for value in (prompt_price, completion_price, request_price)
    )
    return LLMModelCatalogEntry(
        id=model_id,
        name=str(raw.get("name") or model_id),
        description=_optional_string(raw.get("description")),
        model_provider=_model_provider(model_id),
        context_length=_optional_int(raw.get("context_length")),
        input_price_per_token=prompt_price,
        output_price_per_token=completion_price,
        request_price=request_price,
        cache_read_price_per_token=(
            _price(pricing, "input_cache_read") or _price(pricing, "cache_read")
        ),
        cache_write_price_per_token=(
            _price(pricing, "input_cache_write") or _price(pricing, "cache_write")
        ),
        free=free,
        supported_parameters=supported,
        input_modalities=input_modalities,
        output_modalities=output_modalities,
        max_completion_tokens=_optional_int(top_provider.get("max_completion_tokens")),
        expiration_date=_optional_string(raw.get("expiration_date")),
        compatible=compatible,
        incompatibility_reason=reason,
    )


def _compatibility(
    inputs: list[str],
    outputs: list[str],
    supported: list[str],
    expiration_date: object,
) -> tuple[bool, str | None]:
    if inputs and "text" not in inputs:
        return False, "Agent prompts require text input."
    if outputs and "text" not in outputs:
        return False, "Agent responses require text output."
    if not ({"response_format", "structured_outputs"} & set(supported)):
        return False, "Structured JSON response formatting is not advertised."
    if isinstance(expiration_date, str):
        try:
            expiry = datetime.fromisoformat(expiration_date.replace("Z", "+00:00"))
        except ValueError:
            expiry = None
        if expiry is not None:
            # OpenRouter currently returns both timezone-aware timestamps and
            # date-only/naive ISO values. Treat naive catalog dates as UTC so
            # comparing them with the current UTC time is always well-defined.
            if expiry.tzinfo is None:
                expiry = expiry.replace(tzinfo=UTC)
            if expiry <= datetime.now(UTC):
                return False, "The model is expired."
    return True, None


def _cost_from_usage(
    usage: dict[str, Any],
    model: LLMModelCatalogEntry,
) -> tuple[Decimal | None, str]:
    actual = _decimal(usage.get("cost"))
    if actual is not None:
        return actual, "actual"
    prompt = _decimal(usage.get("prompt_tokens"))
    completion = _decimal(usage.get("completion_tokens"))
    if prompt is None and completion is None:
        return None, "unavailable"
    prompt_details = usage.get("prompt_tokens_details")
    prompt_details = prompt_details if isinstance(prompt_details, dict) else {}
    cached = _decimal(prompt_details.get("cached_tokens")) or Decimal(0)
    cache_write = _decimal(prompt_details.get("cache_write_tokens")) or Decimal(0)
    prompt = prompt or Decimal(0)
    completion = completion or Decimal(0)
    prompt_price = _decimal(model.input_price_per_token)
    completion_price = _decimal(model.output_price_per_token)
    request_price = _decimal(model.request_price) or Decimal(0)
    if prompt_price is None or completion_price is None:
        return None, "unavailable"
    cache_read_price = _decimal(model.cache_read_price_per_token)
    cache_write_price = _decimal(model.cache_write_price_per_token)
    uncached = max(prompt - cached, Decimal(0))
    total = uncached * prompt_price + completion * completion_price + request_price
    total += cached * (cache_read_price or prompt_price)
    if cache_write_price is not None:
        total += cache_write * cache_write_price
    return total, "estimated"


def _openrouter_http_error(
    exc: error.HTTPError,
    endpoint: str,
    model: str | None,
) -> LLMProviderError:
    status = exc.code
    payload = _read_error_payload(exc)
    provider_text = _safe_text(_nested_error_value(payload, "message") or exc.reason)
    provider_code = _safe_text(_nested_error_value(payload, "code"))
    metadata = _nested_error_metadata(payload)
    raw = metadata.get("raw")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (ValueError, TypeError):
            raw = None
    upstream_error = raw.get("error") if isinstance(raw, dict) else None
    upstream_message = (
        _safe_text(upstream_error.get("message"))
        if isinstance(upstream_error, dict)
        else None
    )
    upstream = _optional_string(metadata.get("provider_name"))
    safe_details: dict[str, Any] = {"endpoint": _safe_endpoint(endpoint)}
    if provider_code:
        safe_details["provider_error_code"] = provider_code[:100]
    if provider_text:
        safe_details["provider_error_text"] = provider_text[:500]
    if upstream:
        safe_details["upstream_provider"] = upstream[:100]
    if upstream_message:
        safe_details["upstream_error_message"] = upstream_message[:500]
    if status == 401:
        category = "authentication_failed"
        message = "OpenRouter authentication failed. Check OPENROUTER_API_KEY."
        retryable = False
    elif status == 402:
        category = "insufficient_credits"
        message = "OpenRouter reports insufficient credits for this request."
        retryable = False
    elif status == 403:
        category = "model_unavailable_or_no_access"
        message = "OpenRouter denied access to the requested model or operation."
        retryable = False
    elif status == 404:
        category = "model_unavailable_or_no_access" if model else "endpoint_not_found"
        message = (
            "The requested OpenRouter model is unavailable or inaccessible."
            if model
            else "The requested OpenRouter endpoint is unavailable."
        )
        retryable = False
    elif status in {408, 429}:
        category = "timeout" if status == 408 else "rate_limited"
        message = (
            "OpenRouter request timed out upstream."
            if status == 408
            else "OpenRouter rate limit reached. Try again later."
        )
        retryable = status == 429  # upstream timeout has an unknown generation outcome
    elif 500 <= status <= 599:
        category = "provider_server_error"
        message = "OpenRouter or its upstream provider failed temporarily."
        retryable = True
    else:
        category = "unknown_provider_error"
        message = "OpenRouter request failed."
        retryable = False
    return LLMProviderError(
        message,
        provider="openrouter",
        model=model,
        status_code=status,
        category=category,
        technical_message=provider_text or None,
        retryable=retryable,
        safe_details=safe_details,
    )


def _timeout_error(
    model: str,
    endpoint: str,
    timeout: int,
    elapsed: float,
    kind: str,
) -> LLMProviderError:
    return LLMProviderError(
        "OpenRouter request reached the configured request timeout.",
        provider="openrouter",
        model=model,
        category="timeout",
        technical_message="The OpenRouter HTTP operation timed out.",
        retryable=False,
        request_timeout_seconds=timeout,
        elapsed_seconds=elapsed,
        timeout_kind=kind,
        safe_details={
            "endpoint": _safe_endpoint(endpoint),
            "request_outcome": "unknown",
        },
    )


def _with_attempts(
    exc: LLMProviderError,
    *,
    attempt_count: int,
    max_attempts: int,
    elapsed_seconds: float,
) -> LLMProviderError:
    return LLMProviderError(
        exc.user_message,
        provider=exc.provider,
        model=exc.model,
        status_code=exc.status_code,
        category=exc.category,
        technical_message=exc.technical_message,
        retryable=exc.retryable,
        attempt_count=attempt_count,
        max_attempts=max_attempts,
        request_timeout_seconds=exc.request_timeout_seconds,
        elapsed_seconds=elapsed_seconds,
        timeout_kind=exc.timeout_kind,
        safe_details=dict(exc.safe_details),
    )


def _invalid_response(message: str) -> LLMProviderError:
    return LLMProviderError(
        "OpenRouter returned an invalid response format.",
        provider="openrouter",
        model=None,
        category="invalid_provider_response",
        technical_message=message,
        retryable=False,
    )


def _catalog_response_error(message: str) -> LLMProviderError:
    return LLMProviderError(
        "OpenRouter returned an invalid model catalog.",
        provider="openrouter",
        model=None,
        category="invalid_provider_response",
        technical_message=message,
        retryable=False,
    )


def _message_content(payload: dict[str, Any]) -> str:
    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise _invalid_response(
            "Response did not contain choices[0].message.content."
        ) from exc
    if not isinstance(content, str):
        raise _invalid_response("Response message content was not a string.")
    return content


def _headers(settings: ProviderSettings) -> dict[str, str]:
    headers = {
        "Authorization": f"Bearer {settings.openrouter_api_key}",
        "Content-Type": "application/json",
    }
    if settings.openrouter_http_referer:
        headers["HTTP-Referer"] = settings.openrouter_http_referer
    if settings.openrouter_title:
        headers["X-OpenRouter-Title"] = settings.openrouter_title
    return headers


def _url(base_url: str, path: str) -> str:
    return f"{base_url.rstrip('/')}/{path.lstrip('/')}"


def _safe_endpoint(url: str) -> str:
    parts = parse.urlsplit(url)
    return parse.urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


def _safe_next_url(*, base_url: str, current_url: str, next_value: str) -> str:
    candidate = parse.urljoin(current_url, next_value)
    base = parse.urlsplit(base_url)
    parsed = parse.urlsplit(candidate)
    if parsed.scheme != base.scheme or parsed.netloc != base.netloc:
        raise _catalog_response_error("Model catalog pagination left OpenRouter.")
    return candidate


def _next_page_value(payload: dict[str, Any]) -> str | None:
    for key in ("next", "next_page"):
        value = payload.get(key)
        if isinstance(value, str) and value:
            return value
    meta = payload.get("meta")
    if isinstance(meta, dict):
        value = meta.get("next") or meta.get("next_page")
        if isinstance(value, str) and value:
            return value
        cursor = meta.get("next_cursor")
        if isinstance(cursor, str) and cursor:
            return f"?cursor={parse.quote(cursor)}"
    return None


def _read_error_payload(exc: error.HTTPError) -> dict[str, Any]:
    try:
        body = exc.read()
        raw = (
            body.decode("utf-8", errors="replace") if isinstance(body, bytes) else body
        )
        value = json.loads(raw) if raw else {}
    except (OSError, ValueError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _nested_error_value(payload: dict[str, Any], key: str) -> object:
    error_value = payload.get("error")
    if isinstance(error_value, dict):
        return error_value.get(key)
    return payload.get(key)


def _nested_error_metadata(payload: dict[str, Any]) -> dict[str, Any]:
    error_value = payload.get("error")
    if isinstance(error_value, dict) and isinstance(error_value.get("metadata"), dict):
        return error_value["metadata"]
    return {}


def _upstream_provider(payload: dict[str, Any]) -> str | None:
    direct = _optional_string(payload.get("provider"))
    if direct:
        return direct
    usage = payload.get("usage")
    if isinstance(usage, dict):
        details = usage.get("cost_details")
        if isinstance(details, dict):
            return _optional_string(details.get("provider"))
    return None


def _pricing_snapshot(model: LLMModelCatalogEntry) -> dict[str, str | None]:
    return {
        "model_id": model.id,
        "prompt_per_token": model.input_price_per_token,
        "completion_per_token": model.output_price_per_token,
        "request": model.request_price,
        "cache_read_per_token": model.cache_read_price_per_token,
        "cache_write_per_token": model.cache_write_price_per_token,
    }


def _model_provider(model_id: str) -> str:
    return model_id.split("/", 1)[0] if "/" in model_id else "unknown"


def _string_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if isinstance(item, str)]


def _optional_string(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _optional_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _price(pricing: dict[str, Any], key: str) -> str | None:
    value = pricing.get(key)
    if isinstance(value, int | float | str) and _decimal(value) is not None:
        return str(value)
    return None


def _decimal(value: object) -> Decimal | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None


def _safe_text(value: object) -> str:
    text = str(value or "").strip()
    for marker in ("Bearer ", "sk-or-", "sk-", "xai-"):
        if marker.lower() in text.lower():
            return "[redacted provider message]"
    return text[:500]


def _redact_payload(value: Any, secret: str | None) -> Any:
    if isinstance(value, dict):
        return {key: _redact_payload(item, secret) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact_payload(item, secret) for item in value]
    if isinstance(value, str) and secret:
        return value.replace(secret, "[redacted-secret]")
    return value


def _elapsed(started: float) -> float:
    return round(max(0.0, perf_counter() - started), 3)
