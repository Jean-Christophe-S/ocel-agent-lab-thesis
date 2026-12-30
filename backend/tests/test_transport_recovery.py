import io
import json
from dataclasses import replace
from urllib.error import HTTPError

import pytest
from test_openrouter import StubCatalog, catalog_model, config, settings

from app.llm.openrouter import OpenRouterProvider, _openrouter_http_error
from app.llm.types import LLMProviderError, LLMRequest


def test_unknown_timeout_is_not_replayed_even_with_retry_budget(monkeypatch):
    calls = []

    def timeout(*args, **kwargs):
        calls.append(1)
        raise TimeoutError("deadline")

    monkeypatch.setattr("app.llm.openrouter.request.urlopen", timeout)
    provider = OpenRouterProvider(
        replace(config(), max_retries=3),
        settings=settings(),
        catalog=StubCatalog(catalog_model()),
    )
    with pytest.raises(LLMProviderError) as caught:
        provider.generate(LLMRequest(prompt="fixture"))
    assert len(calls) == 1
    assert not caught.value.retryable
    assert caught.value.safe_details["request_outcome"] == "unknown"


def test_transient_rate_limit_has_bounded_backoff(monkeypatch):
    sleeps = []
    calls = []

    def limited(*args, **kwargs):
        calls.append(1)
        raise HTTPError(
            "https://openrouter.ai/api/v1/chat/completions",
            429,
            "rate limit",
            {},
            io.BytesIO(b"{}"),
        )

    monkeypatch.setattr("app.llm.openrouter.request.urlopen", limited)
    monkeypatch.setattr("app.llm.openrouter.sleep", sleeps.append)
    provider = OpenRouterProvider(
        replace(config(), max_retries=2),
        settings=settings(),
        catalog=StubCatalog(catalog_model()),
    )
    with pytest.raises(LLMProviderError):
        provider.generate(LLMRequest(prompt="fixture"))
    assert len(calls) == 3
    assert sleeps == [1, 2]


def test_schema_compatibility_setting_retains_local_json_format():
    model = catalog_model()
    model.supported_parameters += ["structured_outputs", "reasoning"]
    provider = OpenRouterProvider(
        replace(config(), native_structured_output=False, reasoning_effort="low"),
        settings=settings(),
        catalog=StubCatalog(model),
    )
    payload = provider._build_payload(
        LLMRequest(
            prompt="fixture",
            response_format={"type": "json_object"},
            response_schema={"type": "object"},
        ),
        model,
    )
    assert payload["response_format"] == {"type": "json_object"}
    assert payload["reasoning"] == {"effort": "low"}


@pytest.mark.parametrize(
    "message", ["Unsupported schema keyword", "private sk-or-secret"]
)
def test_upstream_schema_diagnostic_is_whitelisted_and_secret_safe(message):
    body = {
        "error": {
            "message": "Provider returned error",
            "metadata": {
                "raw": json.dumps(
                    {"error": {"message": message}, "prompt": "never persist this"}
                )
            },
        }
    }
    exc = HTTPError(
        "https://openrouter.ai", 400, "bad", {}, io.BytesIO(json.dumps(body).encode())
    )
    result = _openrouter_http_error(exc, "https://openrouter.ai", "test")
    text = json.dumps(result.to_dict())
    assert "never persist this" not in text
    assert "sk-or-secret" not in text
    assert not result.retryable
    if message.startswith("Unsupported"):
        assert message in text
