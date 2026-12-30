import io
import json
from dataclasses import replace
from datetime import UTC, datetime
from http.client import IncompleteRead
from urllib import error

import pytest
from fastapi.testclient import TestClient

from app.agents import CandidateProcessAgent
from app.config import (
    DEFAULT_CONFIG_PATH,
    LLMConfig,
    ProviderSettings,
    load_config,
    load_provider_settings,
)
from app.datasets.manager import DatasetManager
from app.domain.models import AgentStepTrace, ProcessCandidate, ProcessCandidateList
from app.llm.openrouter import OpenRouterModelCatalog, OpenRouterProvider
from app.llm.schemas import LLMModelCatalogEntry
from app.llm.types import LLMProviderError, LLMRequest
from app.main import app
from app.workflow.runner import _effective_agent_configs
from app.workflow.schemas import WorkflowRunRequest


class HTTPResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self) -> bytes:
        return json.dumps(self.payload).encode()


class StubCatalog:
    def __init__(self, model: LLMModelCatalogEntry) -> None:
        self.model = model

    def require_compatible_model(self, model_id: str) -> LLMModelCatalogEntry:
        assert model_id == self.model.id
        return self.model


def test_native_schema_only_when_supported_and_context_is_checked_before_post():
    model = catalog_model()
    model.supported_parameters.append("structured_outputs")
    provider = OpenRouterProvider(
        config(), settings=settings(), catalog=StubCatalog(model)
    )
    request_data = LLMRequest(
        prompt="Short",
        response_format={"type": "json_object"},
        response_schema={"type": "object"},
    )
    payload = provider._build_payload(request_data, model)
    assert payload["response_format"]["type"] == "json_schema"
    assert payload["provider"]["require_parameters"] is True
    model.supported_parameters.remove("structured_outputs")
    assert provider._build_payload(request_data, model)["response_format"] == {
        "type": "json_object"
    }
    model.context_length = 10
    with pytest.raises(LLMProviderError) as raised:
        provider._build_payload(request_data, model)
    assert raised.value.category == "context_budget_exceeded"


def test_json_only_medium_effort_requires_upstream_parameter_support():
    model = catalog_model()
    model.supported_parameters.append("reasoning")
    provider = OpenRouterProvider(
        replace(config(), native_structured_output=False, reasoning_effort="medium"),
        settings=settings(), catalog=StubCatalog(model),
    )
    payload = provider._build_payload(
        LLMRequest(prompt="Short", response_format={"type": "json_object"}), model
    )
    assert payload["reasoning"] == {"effort": "medium"}
    assert payload["response_format"] == {"type": "json_object"}
    assert payload["provider"]["require_parameters"] is True


def test_explicit_effort_is_not_silently_dropped_for_unsupported_model():
    model = catalog_model()
    model.supported_parameters = [
        p for p in model.supported_parameters if p != "reasoning"
    ]
    provider = OpenRouterProvider(
        replace(config(), reasoning_effort="medium"),
        settings=settings(), catalog=StubCatalog(model),
    )
    with pytest.raises(LLMProviderError) as raised:
        provider._build_payload(LLMRequest(prompt="Short"), model)
    assert raised.value.category == "model_unavailable_or_no_access"
    assert raised.value.retryable is False


@pytest.mark.parametrize(
    "finish,category",
    [("length", "output_limit_reached"), ("stop", "invalid_provider_response")],
)
def test_null_content_preserves_safe_diagnostics_without_accepting_reasoning(
    monkeypatch, finish, category
):
    payload = {
        "id": "generation-123",
        "model": "anthropic/claude-test:free",
        "provider": "test-upstream",
        "choices": [
            {
                "finish_reason": finish,
                "message": {"content": None, "reasoning": "private sk-or-test-secret"},
            }
        ],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 1234,
            "total_tokens": 1334,
            "cost": 0.2,
            "secret": "sk-or-test-secret",
        },
    }
    calls = []

    def respond(*args, **kwargs):
        calls.append(1)
        return HTTPResponse(payload)

    monkeypatch.setattr("app.llm.openrouter.request.urlopen", respond)
    provider = OpenRouterProvider(
        config(), settings=settings(), catalog=StubCatalog(catalog_model())
    )
    with pytest.raises(LLMProviderError) as raised:
        provider.generate(LLMRequest(prompt="offline fixture"))
    assert len(calls) == 1
    assert raised.value.category == category
    details = raised.value.details.to_dict()
    assert details["model"] == "anthropic/claude-test:free"
    assert details["safe_details"]["usage"]["total_tokens"] == 1334
    assert details["safe_details"]["finish_reason"] == finish
    assert "private" not in json.dumps(details)
    assert "sk-or-test-secret" not in json.dumps(details)


def test_incomplete_http_body_is_sanitized_and_respects_no_transport_retry(monkeypatch):
    calls = []

    class BrokenResponse(HTTPResponse):
        def read(self):
            raise IncompleteRead(b"sk-or-test-secret private response", 99)

    def broken(*args, **kwargs):
        calls.append(1)
        return BrokenResponse({})

    monkeypatch.setattr("app.llm.openrouter.request.urlopen", broken)
    provider = OpenRouterProvider(
        replace(config(), max_retries=0),
        settings=settings(),
        catalog=StubCatalog(catalog_model()),
    )
    with pytest.raises(LLMProviderError) as raised:
        provider.generate(LLMRequest(prompt="offline stub"))
    assert len(calls) == 1
    assert raised.value.category == "network_error"
    assert raised.value.attempt_count == 1
    details = raised.value.details.to_dict()
    assert details["safe_details"]["expected_remaining_bytes"] == 99
    assert "sk-or-test-secret" not in json.dumps(details)


def test_failed_format_retry_keeps_both_provider_attempts_and_first_usage():
    from app.agents.base import BaseAgent
    from app.llm.types import LLMResponse

    class Provider:
        def __init__(self):
            self.calls = 0

        def generate(self, request):
            self.calls += 1
            if self.calls == 1:
                return LLMResponse(
                    content="{",
                    raw_response={
                        "usage": {"total_tokens": 123},
                        "choices": [{"finish_reason": "length"}],
                    },
                )
            raise LLMProviderError(
                "Disconnected",
                provider="openrouter",
                category="network_error",
                attempt_count=1,
            )

    provider = Provider()
    agent = CandidateProcessAgent(provider, execution_mode="llm")
    with pytest.raises(LLMProviderError):
        BaseAgent._request_structured_output(
            agent, {}, ProcessCandidateList, retry_on_parse_failure=True
        )
    assert agent.last_trace.provider_attempt_count == 2
    assert agent.last_trace.token_usage["total_tokens"] == 123


def settings(**updates: object) -> ProviderSettings:
    values = {
        "xai_api_key": None,
        "xai_base_url": "https://api.x.ai/v1",
        "openrouter_api_key": "sk-or-test-secret",
        "openrouter_base_url": "https://openrouter.test/api/v1",
        "openrouter_http_referer": None,
        "openrouter_title": None,
        "openrouter_model_cache_ttl_seconds": 300,
    }
    values.update(updates)
    return ProviderSettings(**values)


def config(model: str = "anthropic/claude-test:free") -> LLMConfig:
    return LLMConfig(
        default_provider="openrouter",
        default_model=model,
        temperature=0.2,
        max_tokens=1234,
        available_models=(model,),
        max_retries=1,
        request_timeout_seconds=60,
    )


def raw_model(
    model_id: str = "anthropic/claude-test:free",
    *,
    supported: list[str] | None = None,
    expiration_date: str | None = None,
) -> dict[str, object]:
    return {
        "id": model_id,
        "name": "Claude Test Free",
        "description": "test model",
        "context_length": 200000,
        "architecture": {
            "input_modalities": ["text"],
            "output_modalities": ["text"],
        },
        "supported_parameters": supported
        if supported is not None
        else ["temperature", "max_tokens", "response_format"],
        "top_provider": {"max_completion_tokens": 8192},
        "pricing": {
            "prompt": "0",
            "completion": "0",
            "request": "0",
            "input_cache_read": "0",
        },
        "expiration_date": expiration_date,
    }


def catalog_model(
    *,
    supported: list[str] | None = None,
    prompt_price: str = "0.000001",
    completion_price: str = "0.000002",
) -> LLMModelCatalogEntry:
    return LLMModelCatalogEntry(
        id="anthropic/claude-test:free",
        name="Claude Test Free",
        model_provider="anthropic",
        context_length=200000,
        input_price_per_token=prompt_price,
        output_price_per_token=completion_price,
        request_price="0",
        cache_read_price_per_token="0.0000005",
        cache_write_price_per_token="0.0000015",
        free=False,
        supported_parameters=supported
        if supported is not None
        else ["temperature", "max_tokens", "response_format"],
        input_modalities=["text"],
        output_modalities=["text"],
        compatible=True,
    )


def http_error(status: int, payload: dict[str, object]) -> error.HTTPError:
    return error.HTTPError(
        "https://openrouter.test/api/v1/chat/completions",
        status,
        "error",
        {},
        io.BytesIO(json.dumps(payload).encode()),
    )


def test_provider_settings_load_openrouter_environment(monkeypatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-local")
    monkeypatch.setenv("OPENROUTER_HTTP_REFERER", "https://example.test")
    monkeypatch.setenv("OPENROUTER_TITLE", "OCEL Lab")
    loaded = load_provider_settings()
    assert loaded.openrouter_api_key == "sk-or-local"
    assert loaded.openrouter_http_referer == "https://example.test"
    assert loaded.openrouter_title == "OCEL Lab"


def test_missing_key_is_clear_and_does_not_affect_other_providers() -> None:
    missing = settings(openrouter_api_key=None)
    response = OpenRouterModelCatalog(missing).list_models()
    assert response.key_present is False
    assert "OPENROUTER_API_KEY" in (response.error or "")
    with pytest.raises(LLMProviderError, match="OPENROUTER_API_KEY"):
        OpenRouterProvider(config(), settings=missing)


def test_workflow_accepts_exact_dynamic_model_per_agent() -> None:
    effective = _effective_agent_configs(
        WorkflowRunRequest(
            agent_1_mode="llm",
            agent_3_mode="llm",
            agent_1_provider="openrouter",
            agent_3_provider="openrouter",
            agent_1_model="anthropic/claude-test:free",
            agent_3_model="~openai/gpt-test:alias",
        ),
        load_config(DEFAULT_CONFIG_PATH),
    )
    assert effective.agent_1.provider == "openrouter"
    assert effective.agent_1.model == "anthropic/claude-test:free"
    assert effective.agent_3.provider == "openrouter"
    assert effective.agent_3.model == "~openai/gpt-test:alias"


def test_catalog_prefers_user_endpoint_and_parses_metadata(monkeypatch) -> None:
    seen: list[str] = []

    def fake_urlopen(http_request, timeout):
        seen.append(http_request.full_url)
        assert timeout == 30
        return HTTPResponse({"data": [raw_model()]})

    monkeypatch.setattr("app.llm.openrouter.request.urlopen", fake_urlopen)
    result = OpenRouterModelCatalog(settings()).list_models()
    assert seen == ["https://openrouter.test/api/v1/models/user"]
    assert result.source == "models/user"
    assert result.models[0].id == "anthropic/claude-test:free"
    assert result.models[0].model_provider == "anthropic"
    assert result.models[0].free is True
    assert result.models[0].context_length == 200000


def test_catalog_falls_back_paginates_and_caches(monkeypatch) -> None:
    seen: list[str] = []

    def fake_urlopen(http_request, timeout):
        url = http_request.full_url
        seen.append(url)
        if url.endswith("/models/user"):
            raise http_error(404, {"error": {"message": "not supported"}})
        if url.endswith("/models"):
            return HTTPResponse(
                {"data": [raw_model("openai/model-a")], "next": "?cursor=2"}
            )
        return HTTPResponse({"data": [raw_model("x-ai/model-b")]})

    monkeypatch.setattr("app.llm.openrouter.request.urlopen", fake_urlopen)
    catalog = OpenRouterModelCatalog(settings())
    first = catalog.list_models()
    second = catalog.list_models()
    assert first.source == "models"
    assert {item.id for item in first.models} == {"openai/model-a", "x-ai/model-b"}
    assert second.model_dump() == first.model_dump()
    assert len(seen) == 3


def test_incompatible_models_remain_visible(monkeypatch) -> None:
    monkeypatch.setattr(
        "app.llm.openrouter.request.urlopen",
        lambda *_args, **_kwargs: HTTPResponse(
            {"data": [raw_model(supported=["temperature"])]}
        ),
    )
    result = OpenRouterModelCatalog(settings()).list_models()
    assert len(result.models) == 1
    assert result.models[0].compatible is False
    assert "Structured JSON" in (result.models[0].incompatibility_reason or "")


@pytest.mark.parametrize(
    ("expiration_date", "compatible"),
    [
        ("2999-12-31", True),
        ("2000-01-01", False),
        ("2999-12-31T23:59:59+00:00", True),
        ("2000-01-01T00:00:00+00:00", False),
    ],
)
def test_catalog_handles_naive_and_aware_expiration_dates(
    monkeypatch,
    expiration_date: str,
    compatible: bool,
) -> None:
    monkeypatch.setattr(
        "app.llm.openrouter.request.urlopen",
        lambda *_args, **_kwargs: HTTPResponse(
            {"data": [raw_model(expiration_date=expiration_date)]}
        ),
    )

    model = OpenRouterModelCatalog(settings()).list_models().models[0]

    assert model.compatible is compatible
    assert (model.incompatibility_reason == "The model is expired.") is (not compatible)


def test_expired_cache_is_returned_as_stale_on_temporary_error(monkeypatch) -> None:
    now = [0.0]
    calls = [0]

    def fake_urlopen(*_args, **_kwargs):
        calls[0] += 1
        if calls[0] == 1:
            return HTTPResponse({"data": [raw_model()]})
        raise http_error(500, {"error": {"message": "temporary"}})

    monkeypatch.setattr("app.llm.openrouter.request.urlopen", fake_urlopen)
    catalog = OpenRouterModelCatalog(settings(), clock=lambda: now[0])
    fresh = catalog.list_models()
    now[0] = 301
    stale = catalog.list_models()
    assert fresh.stale is False
    assert stale.stale is True
    assert stale.models[0].id == fresh.models[0].id
    assert stale.error


def test_structured_completion_filters_parameters_and_records_actual_usage(
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}

    def fake_urlopen(http_request, timeout):
        captured.update(json.loads(http_request.data))
        return HTTPResponse(
            {
                "id": "gen-123",
                "model": "anthropic/claude-actual",
                "provider": "Anthropic",
                "choices": [{"message": {"content": '{"ok": true}'}}],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "total_tokens": 120,
                    "completion_tokens_details": {"reasoning_tokens": 7},
                    "prompt_tokens_details": {
                        "cached_tokens": 30,
                        "cache_write_tokens": 10,
                    },
                    "cost": 0.0042,
                },
            }
        )

    monkeypatch.setattr("app.llm.openrouter.request.urlopen", fake_urlopen)
    model = catalog_model(supported=["max_tokens", "response_format"])
    provider = OpenRouterProvider(
        config(), settings=settings(), catalog=StubCatalog(model)
    )
    response = provider.generate(
        LLMRequest(prompt="hello", response_format={"type": "json_object"})
    )
    assert captured["model"] == "anthropic/claude-test:free"
    assert captured["max_tokens"] == 1234
    assert "temperature" not in captured
    assert response.cost_usd == pytest.approx(0.0042)
    assert response.cost_source == "actual"
    assert response.actual_model == "anthropic/claude-actual"
    assert response.model_provider == "anthropic"
    assert response.upstream_provider == "Anthropic"
    assert response.response_id == "gen-123"


def test_cost_is_estimated_from_pricing_snapshot_when_actual_missing(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "app.llm.openrouter.request.urlopen",
        lambda *_args, **_kwargs: HTTPResponse(
            {
                "choices": [{"message": {"content": "{}"}}],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "prompt_tokens_details": {
                        "cached_tokens": 40,
                        "cache_write_tokens": 10,
                    },
                },
            }
        ),
    )
    provider = OpenRouterProvider(
        config(), settings=settings(), catalog=StubCatalog(catalog_model())
    )
    response = provider.generate(LLMRequest(prompt="hello"))
    # 60 input + 40 cache reads + 20 output + 10 cache writes.
    assert response.cost_usd == pytest.approx(0.000135)
    assert response.cost_source == "estimated"
    assert response.pricing_snapshot is not None


def test_agent_trace_aggregates_json_repair_without_double_counting(
    monkeypatch,
) -> None:
    expected = ProcessCandidateList(
        candidates=[
            ProcessCandidate(
                name="OpenRouter candidate",
                description="Structured provider response.",
                relevant_tables=["orders"],
                main_object_types=["Order"],
                possible_event_types=["Order Created"],
                confidence=0.9,
            )
        ]
    )
    responses = iter(
        [
            {
                "id": "gen-invalid",
                "model": "anthropic/claude-test:free",
                "choices": [{"message": {"content": "not json"}}],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 2,
                    "total_tokens": 12,
                    "cost": 0.001,
                },
            },
            {
                "id": "gen-repaired",
                "model": "anthropic/claude-test:free",
                "choices": [{"message": {"content": expected.to_json()}}],
                "usage": {
                    "prompt_tokens": 20,
                    "completion_tokens": 5,
                    "total_tokens": 25,
                    "prompt_tokens_details": {
                        "cached_tokens": 4,
                        "cache_write_tokens": 3,
                    },
                    "completion_tokens_details": {"reasoning_tokens": 2},
                    "cost": 0.002,
                },
            },
        ]
    )
    monkeypatch.setattr(
        "app.llm.openrouter.request.urlopen",
        lambda *_args, **_kwargs: HTTPResponse(next(responses)),
    )
    provider = OpenRouterProvider(
        config(), settings=settings(), catalog=StubCatalog(catalog_model())
    )
    agent = CandidateProcessAgent(provider)
    agent.run(DatasetManager().inspect_schema("mock_order_to_cash"))
    trace = agent.last_trace
    assert trace is not None
    assert trace.provider == "openrouter"
    assert trace.requested_model == "anthropic/claude-test:free"
    assert trace.actual_model == "anthropic/claude-test:free"
    assert trace.model_provider == "anthropic"
    assert trace.provider_response_id == "gen-repaired"
    assert trace.cost_usd == pytest.approx(0.003)
    assert trace.cost_source == "actual"
    assert trace.provider_attempt_count == 2
    assert trace.token_usage is not None


@pytest.mark.parametrize(
    ("status", "category", "retryable"),
    [
        (401, "authentication_failed", False),
        (402, "insufficient_credits", False),
        (403, "model_unavailable_or_no_access", False),
        (408, "timeout", False),
        (429, "rate_limited", True),
        (500, "provider_server_error", True),
    ],
)
def test_http_errors_are_structured_and_sanitized(
    monkeypatch,
    status: int,
    category: str,
    retryable: bool,
) -> None:
    def fail(*_args, **_kwargs):
        raise http_error(
            status,
            {
                "error": {
                    "message": "failed with Bearer sk-or-secret",
                    "metadata": {"provider_name": "upstream"},
                }
            },
        )

    monkeypatch.setattr("app.llm.openrouter.request.urlopen", fail)
    provider = OpenRouterProvider(
        config(), settings=settings(), catalog=StubCatalog(catalog_model())
    )
    with pytest.raises(LLMProviderError) as caught:
        provider.generate(LLMRequest(prompt="hello"))
    assert caught.value.category == category
    assert caught.value.retryable is retryable
    assert "sk-or-secret" not in json.dumps(caught.value.to_dict())


def test_legacy_trace_loads_without_openrouter_fields() -> None:
    trace = AgentStepTrace.model_validate(
        {
            "step_name": "agent_1_candidate_processes",
            "agent_name": "agent_1_candidate_processes",
            "provider": "xai",
            "model": "grok-4.3",
            "prompt_template_path": "prompts/agent_1.md",
            "rendered_prompt": "test",
            "started_at": datetime.now(UTC),
            "finished_at": datetime.now(UTC),
            "duration_ms": 1,
        }
    )
    assert trace.requested_model is None
    assert trace.cost_source == "unavailable"


def test_status_endpoint_never_returns_api_key(monkeypatch) -> None:
    secret = "sk-or-never-return-this"
    monkeypatch.setenv("OPENROUTER_API_KEY", secret)
    payload = TestClient(app).get("/llm/status").json()
    assert payload["openrouter_api_key_present"] is True
    assert secret not in json.dumps(payload)
    assert "api_key" not in json.dumps(payload).lower().replace("api_key_present", "")
