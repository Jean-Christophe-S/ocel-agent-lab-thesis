import copy
import json
from decimal import Decimal
from types import SimpleNamespace

import pytest

from app.evidence.agent1_loop import _provider_worst_case_usd
from app.evidence.budget import EvidenceBudgetExceeded, EvidenceBudgetTracker
from app.evidence.models import EvidenceBudgetRequest, EvidencePolicy
from app.llm.xai_catalog import XAICatalog


class Response:
    def __init__(self, payload):
        self.raw = (
            payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        )

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, size=-1):
        return self.raw[:size] if size >= 0 else self.raw


def model(**updates):
    return {
        "id": "grok-test",
        "prompt_text_token_price": 20000,
        "completion_text_token_price": 60000,
        "long_context_threshold": 200000,
        "prompt_text_token_price_long_context": 40000,
        "completion_text_token_price_long_context": 120000,
        "cached_prompt_text_token_price": 1,
        **updates,
    }


def catalog(monkeypatch, payload):
    calls = []

    def respond(message, *, timeout):
        calls.append((message, timeout))
        return Response(payload)

    monkeypatch.setattr("app.llm.xai_catalog.request.urlopen", respond)
    return XAICatalog("fixture-secret-key", "https://configured.example/v1/"), calls


def test_lazy_configured_endpoint_conservative_units_and_instance_cache(monkeypatch):
    selected = model()
    instance, calls = catalog(monkeypatch, {"models": [selected]})
    assert calls == []
    priced = instance.require_compatible_model("grok-test")
    assert priced.input_price_per_token == Decimal("0.000004")
    assert priced.output_price_per_token == Decimal("0.000012")
    assert priced.request_price == 0
    assert instance.require_compatible_model("grok-test") == priced
    assert len(calls) == 1
    message, timeout = calls[0]
    assert message.full_url == "https://configured.example/v1/language-models"
    assert message.method == "GET"
    assert message.get_header("Authorization") == "Bearer fixture-secret-key"
    assert timeout <= 20
    another = XAICatalog("fixture-secret-key", "https://configured.example/v1/")
    another.require_compatible_model("grok-test")
    assert len(calls) == 2


def test_explicit_no_tier_uses_normal_rates_not_cached_discount(monkeypatch):
    selected = model(long_context_threshold=0)
    selected.pop("prompt_text_token_price_long_context")
    selected.pop("completion_text_token_price_long_context")
    instance, _ = catalog(monkeypatch, {"models": [selected]})
    priced = instance.require_compatible_model("grok-test")
    assert priced.input_price_per_token == Decimal("0.000002")
    assert priced.output_price_per_token == Decimal("0.000006")


def test_explicit_zero_tiers_are_valid_normal_only_metadata(monkeypatch):
    instance, _ = catalog(
        monkeypatch,
        {
            "models": [
                model(
                    long_context_threshold=0,
                    prompt_text_token_price_long_context=0,
                    completion_text_token_price_long_context=0,
                )
            ]
        },
    )
    priced = instance.require_compatible_model("grok-test")
    assert priced.input_price_per_token == Decimal("0.000002")
    assert priced.output_price_per_token == Decimal("0.000006")


@pytest.mark.parametrize(
    "field",
    [
        "prompt_text_token_price",
        "completion_text_token_price",
        "long_context_threshold",
        "prompt_text_token_price_long_context",
        "completion_text_token_price_long_context",
    ],
)
@pytest.mark.parametrize("invalid", [None, True, -1, "NaN", "Infinity", "not-a-price"])
def test_missing_malformed_negative_nonfinite_required_metadata_fails_closed(
    monkeypatch, field, invalid
):
    selected = model(**{field: invalid})
    instance, calls = catalog(monkeypatch, {"models": [selected]})
    for _ in range(2):
        with pytest.raises(ValueError, match="unavailable or invalid"):
            instance.require_compatible_model("grok-test")
    assert len(calls) == 1


@pytest.mark.parametrize(
    "field",
    [
        "prompt_text_token_price",
        "completion_text_token_price",
        "long_context_threshold",
        "prompt_text_token_price_long_context",
        "completion_text_token_price_long_context",
    ],
)
def test_absent_required_metadata_never_assumes_a_lower_tariff(monkeypatch, field):
    selected = model()
    del selected[field]
    instance, _ = catalog(monkeypatch, {"models": [selected]})
    with pytest.raises(ValueError):
        instance.require_compatible_model("grok-test")


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"models": None},
        {"models": [None]},
        {"models": [{"id": None}]},
        {"models": [model(), copy.deepcopy(model())]},
        b"invalid-json fixture-secret-key",
        b"x" * (2 * 1024 * 1024 + 1),
    ],
    ids=[
        "missing",
        "null-list",
        "null-item",
        "null-id",
        "duplicates",
        "bad-json",
        "oversize",
    ],
)
def test_bad_catalog_is_sticky_and_sanitized(monkeypatch, payload):
    instance, calls = catalog(monkeypatch, payload)
    for _ in range(2):
        with pytest.raises(ValueError) as raised:
            instance.require_compatible_model("grok-test")
        assert "fixture-secret-key" not in str(raised.value)
        assert "invalid-json" not in str(raised.value)
    assert len(calls) == 1


def test_model_selection_is_exact_unknown_id_does_not_refetch(monkeypatch):
    instance, calls = catalog(monkeypatch, {"models": [model()]})
    for unknown in ("GROK-TEST", "grok-test:alias", "grok-test "):
        with pytest.raises(ValueError):
            instance.require_compatible_model(unknown)
    assert instance.require_compatible_model("grok-test").id == "grok-test"
    assert len(calls) == 1


def test_network_failure_is_not_refetched_or_leaked(monkeypatch):
    calls = []

    def fail(*args, **kwargs):
        calls.append(1)
        raise OSError("Bearer fixture-secret-key provider-private-response")

    monkeypatch.setattr("app.llm.xai_catalog.request.urlopen", fail)
    instance = XAICatalog("fixture-secret-key", "https://configured.example/v1")
    for _ in range(2):
        with pytest.raises(ValueError) as raised:
            instance.require_compatible_model("grok-test")
        assert "fixture-secret-key" not in str(raised.value)
        assert "provider-private-response" not in str(raised.value)
    assert len(calls) == 1


def test_existing_evidence_estimate_covers_format_repair_transport_retries_and_15_usd(
    monkeypatch,
):
    instance, calls = catalog(monkeypatch, {"models": [model()]})
    provider = SimpleNamespace(
        provider_name="xai",
        catalog=instance,
        model="grok-test",
        max_tokens=250000,
        config=SimpleNamespace(max_retries=0),
    )
    agent = SimpleNamespace(llm_provider=provider)
    # One initial + one format repair: (1m*4e-6 + 250k*12e-6) * 2.
    estimate = _provider_worst_case_usd(agent, 1000000)
    assert estimate == 14.0
    policy = EvidencePolicy()
    assert policy.soft_max_total_cost_usd == 15.0
    budget = EvidenceBudgetTracker(policy)
    signature = "sha256:" + "0" * 64
    budget.reserve(
        "one", signature, EvidenceBudgetRequest(provider_worst_case_usd=estimate)
    )
    with pytest.raises(EvidenceBudgetExceeded, match="soft_provider_cost_estimate"):
        budget.reserve(
            "two", signature, EvidenceBudgetRequest(provider_worst_case_usd=2.0)
        )
    provider.config.max_retries = 1
    assert _provider_worst_case_usd(agent, 1000000) == 28.0
    with pytest.raises(EvidenceBudgetExceeded, match="soft_provider_cost_estimate"):
        EvidenceBudgetTracker(policy).reserve(
            "retry", signature, EvidenceBudgetRequest(provider_worst_case_usd=28.0)
        )
    assert len(calls) == 1


def test_existing_evidence_estimate_fails_closed_when_metadata_unavailable(monkeypatch):
    instance, _ = catalog(monkeypatch, {"models": [model()]})
    agent = SimpleNamespace(
        llm_provider=SimpleNamespace(
            provider_name="xai", catalog=instance, model="unknown", max_tokens=10
        )
    )
    assert _provider_worst_case_usd(agent, 100) is None
