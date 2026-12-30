import json
import time
from dataclasses import replace
from io import BytesIO
from urllib import error

import pytest

from app.config import LLMConfig
from app.llm.factory import create_llm_provider
from app.llm.providers import GrokProvider, LLMProviderError, MockProvider
from app.llm.types import LLMRequest


class FakeHTTPResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self.payload = payload

    def __enter__(self) -> "FakeHTTPResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self) -> bytes:
        return json.dumps(self.payload).encode("utf-8")


class UrlopenRecorder:
    def __init__(self, payload: dict[str, object]) -> None:
        self.payload = payload
        self.calls: list[tuple[object, int]] = []

    def __call__(self, http_request: object, timeout: int) -> FakeHTTPResponse:
        self.calls.append((http_request, timeout))
        return FakeHTTPResponse(self.payload)


VALID_XAI_RESPONSE = {
    "choices": [
        {
            "message": {
                "content": '{"candidates": []}',
            }
        }
    ],
    "usage": {
        "prompt_tokens": 12,
        "completion_tokens": 7,
        "total_tokens": 19,
        "completion_tokens_details": {"reasoning_tokens": 2},
        "cost_in_usd_ticks": 123456,
    },
}


MODEL_ACCESS_ERROR = {
    "code": "Some requested entity was not found",
    "error": (
        "The model grok-4.3 does not exist or your team "
        "e5654d7c-29df-4ace-a50d-0209d3bdd6e9 does not have access to it. "
        "Leaked key xai-secret-test-value should be redacted."
    ),
}


def test_mock_provider_generates_configured_response() -> None:
    provider = MockProvider(response="structured mock")
    request_data = LLMRequest(
        prompt="Return JSON",
        response_format={"type": "json_object"},
    )

    response = provider.generate(request_data)

    assert response.content == "structured mock"
    assert provider.requests == [request_data]


def test_provider_factory_returns_mock_provider() -> None:
    config = _llm_config(default_provider="mock")

    provider = create_llm_provider(config)

    assert isinstance(provider, MockProvider)


def test_provider_factory_returns_grok_provider_without_api_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    config = _llm_config(default_provider="xai")

    provider = create_llm_provider(config)

    assert isinstance(provider, GrokProvider)
    assert provider.api_key == "test-key"
    assert provider.api_url == "https://api.x.ai/v1/chat/completions"


def test_grok_provider_uses_default_chat_completions_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    provider = GrokProvider(_llm_config(default_provider="xai"))

    assert provider.api_url == "https://api.x.ai/v1/chat/completions"


def test_grok_provider_handles_trailing_slash_base_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    monkeypatch.setenv("XAI_BASE_URL", "https://api.x.ai/v1/")
    provider = GrokProvider(_llm_config(default_provider="xai"))

    assert provider.api_url == "https://api.x.ai/v1/chat/completions"


def test_grok_provider_sends_chat_completion_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    recorder = UrlopenRecorder(VALID_XAI_RESPONSE)
    monkeypatch.setattr("app.llm.providers.request.urlopen", recorder)
    provider = GrokProvider(_llm_config(default_provider="xai"))

    provider.generate(
        LLMRequest(
            system_prompt="System instructions",
            prompt="User prompt",
            response_format={"type": "json_object"},
        )
    )

    http_request, timeout = recorder.calls[0]
    payload = json.loads(http_request.data.decode("utf-8"))
    assert http_request.full_url == "https://api.x.ai/v1/chat/completions"
    assert timeout == 60
    assert payload == {
        "model": "grok-4.3",
        "messages": [
            {"role": "system", "content": "System instructions"},
            {"role": "user", "content": "User prompt"},
        ],
        "temperature": 0.0,
        "max_tokens": 4000,
        "response_format": {"type": "json_object"},
    }


def test_grok_provider_passes_configured_timeout_to_actual_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    recorder = UrlopenRecorder(VALID_XAI_RESPONSE)
    monkeypatch.setattr("app.llm.providers.request.urlopen", recorder)
    provider = GrokProvider(
        _llm_config(default_provider="xai", request_timeout_seconds=900)
    )

    provider.generate(LLMRequest(prompt="User prompt"))

    assert recorder.calls[0][1] == 900


def test_artificially_delayed_response_before_timeout_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    calls = 0

    def delayed_success(
        _http_request: object,
        timeout: int,
    ) -> FakeHTTPResponse:
        nonlocal calls
        calls += 1
        assert timeout == 30
        time.sleep(0.01)
        return FakeHTTPResponse(VALID_XAI_RESPONSE)

    monkeypatch.setattr("app.llm.providers.request.urlopen", delayed_success)
    provider = GrokProvider(
        _llm_config(
            default_provider="xai",
            max_retries=0,
            request_timeout_seconds=30,
        )
    )

    response = provider.generate(LLMRequest(prompt="User prompt"))

    assert response.content == '{"candidates": []}'
    assert response.provider_attempt_count == 1
    assert calls == 1


def test_grok_provider_sends_exact_grok_4_6_model_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    recorder = UrlopenRecorder(VALID_XAI_RESPONSE)
    monkeypatch.setattr("app.llm.providers.request.urlopen", recorder)
    provider = GrokProvider(_llm_config(default_provider="xai", model="grok-4.6"))

    provider.generate(LLMRequest(prompt="User prompt"))

    payload = json.loads(recorder.calls[0][0].data.decode("utf-8"))
    assert payload["model"] == "grok-4.6"


@pytest.mark.parametrize("model", ["grok-4.5", "grok-4.6", "grok-4.7"])
@pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh"])
def test_grok_transport_honors_configured_reasoning_effort(monkeypatch, model, effort):
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    recorder = UrlopenRecorder(VALID_XAI_RESPONSE)
    monkeypatch.setattr("app.llm.providers.request.urlopen", recorder)
    config = replace(
        _llm_config(default_provider="xai", model=model), reasoning_effort=effort
    )
    provider = GrokProvider(config)
    provider.generate(LLMRequest(prompt="User prompt"))
    assert len(recorder.calls) == 1
    payload = json.loads(recorder.calls[0][0].data.decode("utf-8"))
    assert payload["model"] == model
    assert payload["reasoning_effort"] == effort
    assert payload["max_tokens"] == 4000


@pytest.mark.parametrize(
    ("model", "effort"), [("grok-4.6", None), ("grok-4.3", "low"), ("legacy", "low")]
)
def test_grok_leaves_unset_or_undocumented_reasoning_parameter_unchanged(
    monkeypatch, model, effort
):
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    recorder = UrlopenRecorder(VALID_XAI_RESPONSE)
    monkeypatch.setattr("app.llm.providers.request.urlopen", recorder)
    provider = GrokProvider(replace(
        _llm_config(default_provider="xai", model=model), reasoning_effort=effort
    ))
    provider.generate(LLMRequest(prompt="User prompt"))
    payload = json.loads(recorder.calls[0][0].data.decode("utf-8"))
    assert "reasoning_effort" not in payload


def test_grok_provider_returns_content_and_raw_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    monkeypatch.setattr(
        "app.llm.providers.request.urlopen",
        UrlopenRecorder(VALID_XAI_RESPONSE),
    )
    provider = GrokProvider(_llm_config(default_provider="xai"))

    response = provider.generate(LLMRequest(prompt="User prompt"))

    assert response.content == "{\"candidates\": []}"
    assert response.raw_response == VALID_XAI_RESPONSE
    assert response.raw_response["usage"]["prompt_tokens"] == 12
    assert response.raw_response["usage"]["completion_tokens"] == 7
    assert response.raw_response["usage"]["completion_tokens_details"] == {
        "reasoning_tokens": 2
    }
    assert response.raw_response["usage"]["cost_in_usd_ticks"] == 123456


def test_grok_provider_requires_xai_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    config = _llm_config(default_provider="xai")

    with pytest.raises(LLMProviderError) as exc_info:
        GrokProvider(config)

    assert exc_info.value.category == "missing_api_key"
    assert exc_info.value.status_code is None
    assert "XAI_API_KEY" in exc_info.value.user_message
    assert exc_info.value.to_dict()["category"] == "missing_api_key"


def test_grok_provider_maps_401_and_403_to_authentication_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    provider = GrokProvider(_llm_config(default_provider="xai"))

    for status_code in (401, 403):
        monkeypatch.setattr(
            "app.llm.providers.request.urlopen",
            _raise_http(status_code, payload={"error": "invalid xai-test-secret"}),
        )

        with pytest.raises(LLMProviderError) as exc_info:
            provider.generate(LLMRequest(prompt="User prompt"))

        assert exc_info.value.category == "authentication_failed"
        assert exc_info.value.status_code == status_code
        assert exc_info.value.retryable is False
        assert "xai-test-secret" not in str(exc_info.value.to_dict())


def test_grok_provider_maps_model_access_404(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    monkeypatch.setattr(
        "app.llm.providers.request.urlopen",
        _raise_http(404, payload=MODEL_ACCESS_ERROR),
    )
    provider = GrokProvider(_llm_config(default_provider="xai"))

    with pytest.raises(LLMProviderError) as exc_info:
        provider.generate(LLMRequest(prompt="User prompt"))

    error_payload = exc_info.value.to_dict()
    assert error_payload["category"] == "model_unavailable_or_no_access"
    assert error_payload["model"] == "grok-4.3"
    assert "model is unavailable" in error_payload["user_message"]
    assert "[redacted-team-id]" in str(error_payload)
    assert "e5654d7c" not in str(error_payload)
    assert "xai-secret-test-value" not in str(error_payload)
    assert "[redacted-secret]" in str(error_payload)


def test_grok_provider_maps_plain_404_to_endpoint_not_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    monkeypatch.setattr(
        "app.llm.providers.request.urlopen",
        _raise_http(404, reason="Not Found"),
    )
    provider = GrokProvider(_llm_config(default_provider="xai"))

    with pytest.raises(LLMProviderError) as exc_info:
        provider.generate(LLMRequest(prompt="User prompt"))

    assert exc_info.value.category == "endpoint_not_found"
    assert exc_info.value.status_code == 404
    assert exc_info.value.safe_details["endpoint"] == (
        "https://api.x.ai/v1/chat/completions"
    )
    assert "endpoint not found" in exc_info.value.user_message


def test_grok_provider_maps_rate_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    monkeypatch.setattr(
        "app.llm.providers.request.urlopen",
        _raise_http(429, payload={"error": "too many requests"}),
    )
    provider = GrokProvider(_llm_config(default_provider="xai"))

    with pytest.raises(LLMProviderError) as exc_info:
        provider.generate(LLMRequest(prompt="User prompt"))

    assert exc_info.value.category == "rate_limited"
    assert exc_info.value.status_code == 429
    assert exc_info.value.retryable is True


def test_grok_provider_maps_server_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    monkeypatch.setattr(
        "app.llm.providers.request.urlopen",
        _raise_http(503, payload={"error": "provider unavailable"}),
    )
    provider = GrokProvider(_llm_config(default_provider="xai"))

    with pytest.raises(LLMProviderError) as exc_info:
        provider.generate(LLMRequest(prompt="User prompt"))

    assert exc_info.value.category == "provider_server_error"
    assert exc_info.value.status_code == 503
    assert exc_info.value.retryable is True


def test_grok_provider_maps_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XAI_API_KEY", "test-key")

    def raise_timeout(_http_request: object, timeout: int) -> None:
        raise TimeoutError("timed out")

    monkeypatch.setattr("app.llm.providers.request.urlopen", raise_timeout)
    provider = GrokProvider(_llm_config(default_provider="xai"))

    with pytest.raises(LLMProviderError) as exc_info:
        provider.generate(LLMRequest(prompt="User prompt"))

    assert exc_info.value.category == "timeout"
    assert exc_info.value.retryable is False
    assert exc_info.value.attempt_count == 1
    assert exc_info.value.safe_details["request_outcome"] == "unknown"
    assert exc_info.value.max_attempts == 2
    assert exc_info.value.request_timeout_seconds == 60
    assert exc_info.value.timeout_kind == "connect_or_response_headers"


def test_grok_provider_classifies_connect_stage_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XAI_API_KEY", "test-key")

    def raise_connect_timeout(_http_request: object, timeout: int) -> None:
        assert timeout == 900
        raise error.URLError(TimeoutError("timed out"))

    monkeypatch.setattr("app.llm.providers.request.urlopen", raise_connect_timeout)
    provider = GrokProvider(
        _llm_config(
            default_provider="xai",
            max_retries=0,
            request_timeout_seconds=900,
        )
    )

    with pytest.raises(LLMProviderError) as exc_info:
        provider.generate(LLMRequest(prompt="User prompt"))

    assert exc_info.value.timeout_kind == "connect_or_response_headers"
    assert exc_info.value.attempt_count == 1
    assert exc_info.value.max_attempts == 1


def test_grok_provider_classifies_read_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XAI_API_KEY", "test-key")

    class ReadTimeoutResponse(FakeHTTPResponse):
        def read(self) -> bytes:
            raise TimeoutError("timed out")

    monkeypatch.setattr(
        "app.llm.providers.request.urlopen",
        lambda _request, timeout: ReadTimeoutResponse(VALID_XAI_RESPONSE),
    )
    provider = GrokProvider(
        _llm_config(default_provider="xai", max_retries=0)
    )

    with pytest.raises(LLMProviderError) as exc_info:
        provider.generate(LLMRequest(prompt="User prompt"))

    assert exc_info.value.timeout_kind == "read"


def test_grok_provider_zero_retries_makes_exactly_one_timeout_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    calls = 0

    def raise_timeout(_http_request: object, timeout: int) -> None:
        nonlocal calls
        calls += 1
        raise TimeoutError("timed out")

    monkeypatch.setattr("app.llm.providers.request.urlopen", raise_timeout)
    provider = GrokProvider(
        _llm_config(default_provider="xai", max_retries=0)
    )

    with pytest.raises(LLMProviderError) as exc_info:
        provider.generate(LLMRequest(prompt="User prompt"))

    assert calls == 1
    assert exc_info.value.attempt_count == 1
    assert exc_info.value.max_attempts == 1
    assert exc_info.value.elapsed_seconds is not None


def test_grok_provider_records_attempt_and_total_elapsed_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    clock = iter([10.0, 20.0, 25.0, 26.0])
    monkeypatch.setattr("app.llm.providers.perf_counter", lambda: next(clock))
    monkeypatch.setattr(
        "app.llm.providers.request.urlopen",
        lambda _request, timeout: (_ for _ in ()).throw(TimeoutError("timed out")),
    )
    provider = GrokProvider(
        _llm_config(default_provider="xai", max_retries=0)
    )

    with pytest.raises(LLMProviderError) as exc_info:
        provider.generate(LLMRequest(prompt="User prompt"))

    assert exc_info.value.elapsed_seconds == 16.0
    assert exc_info.value.safe_details["attempt_elapsed_seconds"] == 5.0


def test_grok_provider_retries_one_server_error_then_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    calls = 0

    def timeout_then_success(
        _http_request: object,
        timeout: int,
    ) -> FakeHTTPResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return _raise_http(503, payload={"error": "unavailable"})(
                _http_request, timeout
            )
        return FakeHTTPResponse(VALID_XAI_RESPONSE)

    monkeypatch.setattr("app.llm.providers.request.urlopen", timeout_then_success)
    provider = GrokProvider(_llm_config(default_provider="xai", max_retries=1))

    response = provider.generate(LLMRequest(prompt="User prompt"))

    assert calls == 2
    assert response.provider_attempt_count == 2


def test_grok_provider_does_not_retry_non_retryable_model_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    calls = 0

    def raise_model_error(http_request: object, timeout: int) -> None:
        nonlocal calls
        calls += 1
        return _raise_http(404, payload=MODEL_ACCESS_ERROR)(http_request, timeout)

    monkeypatch.setattr("app.llm.providers.request.urlopen", raise_model_error)
    provider = GrokProvider(_llm_config(default_provider="xai", max_retries=3))

    with pytest.raises(LLMProviderError) as exc_info:
        provider.generate(LLMRequest(prompt="User prompt"))

    assert calls == 1
    assert exc_info.value.attempt_count == 1


def test_grok_provider_maps_malformed_provider_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XAI_API_KEY", "test-key")

    class BadJSONResponse:
        def __enter__(self) -> "BadJSONResponse":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return b"not json"

    def return_bad_json(_http_request: object, timeout: int) -> BadJSONResponse:
        return BadJSONResponse()

    monkeypatch.setattr("app.llm.providers.request.urlopen", return_bad_json)
    provider = GrokProvider(_llm_config(default_provider="xai"))

    with pytest.raises(LLMProviderError) as exc_info:
        provider.generate(LLMRequest(prompt="User prompt"))

    assert exc_info.value.category == "invalid_provider_response"
    assert "not valid JSON" in (exc_info.value.technical_message or "")


def test_grok_provider_maps_missing_message_content(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    monkeypatch.setattr(
        "app.llm.providers.request.urlopen",
        UrlopenRecorder({"choices": []}),
    )
    provider = GrokProvider(_llm_config(default_provider="xai"))

    with pytest.raises(LLMProviderError) as exc_info:
        provider.generate(LLMRequest(prompt="User prompt"))

    assert exc_info.value.category == "invalid_provider_response"
    assert "choices[0].message.content" in (exc_info.value.technical_message or "")


def test_provider_factory_rejects_unsupported_provider() -> None:
    config = _llm_config(default_provider="unsupported")

    with pytest.raises(ValueError, match="Unsupported LLM provider 'unsupported'"):
        create_llm_provider(config)


def _raise_http(
    status_code: int,
    reason: str = "Provider error",
    payload: dict[str, object] | None = None,
):
    def raise_error(http_request: object, timeout: int) -> None:
        body = json.dumps(payload).encode("utf-8") if payload is not None else b""
        raise error.HTTPError(
            http_request.full_url,
            status_code,
            reason,
            hdrs=None,
            fp=BytesIO(body),
        )

    return raise_error


def _llm_config(
    default_provider: str,
    *,
    model: str = "grok-4.3",
    max_retries: int = 1,
    request_timeout_seconds: int = 60,
) -> LLMConfig:
    return LLMConfig(
        default_provider=default_provider,
        default_model=model,
        temperature=0.0,
        max_tokens=4000,
        max_retries=max_retries,
        request_timeout_seconds=request_timeout_seconds,
    )
