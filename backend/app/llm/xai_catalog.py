"""Lazy, conservative token-price metadata for evidence admission only."""

from __future__ import annotations

import json
from dataclasses import dataclass
from decimal import Decimal
from urllib import request


@dataclass(frozen=True)
class XAIPricedModel:
    id: str
    input_price_per_token: Decimal
    output_price_per_token: Decimal
    # Ordinary chat token rates do not include a separate request/search fee.
    request_price: Decimal = Decimal("0")


class XAICatalog:
    """Fetch once per provider instance, including sticky failure, never eagerly."""

    def __init__(self, api_key: str | None, base_url: str) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._attempted = False
        self._models: dict[str, dict] | None = None

    def require_compatible_model(self, model_id: str) -> XAIPricedModel:
        if not self._attempted:
            self._load()
        try:
            if self._models is None or model_id not in self._models:
                raise ValueError
            item = self._models[model_id]
            input_rate = _rate(item["prompt_text_token_price"])
            output_rate = _rate(item["completion_text_token_price"])
            threshold = _rate(item["long_context_threshold"])
            if threshold > 0:
                input_rate = max(
                    input_rate, _rate(item["prompt_text_token_price_long_context"])
                )
                output_rate = max(
                    output_rate, _rate(item["completion_text_token_price_long_context"])
                )
            else:
                # A declared normal-only tariff can report explicit zero tiers.
                for key in (
                    "prompt_text_token_price_long_context",
                    "completion_text_token_price_long_context",
                ):
                    if key in item and _rate(item[key]) != 0:
                        raise ValueError
            # Official rates: USD cents per 100 million tokens.
            scale = Decimal("10000000000")
            return XAIPricedModel(model_id, input_rate / scale, output_rate / scale)
        except Exception:
            raise ValueError("xAI token pricing is unavailable or invalid.") from None

    def _load(self) -> None:
        self._attempted = True
        try:
            if not self._api_key:
                raise ValueError
            message = request.Request(
                self._base_url + "/language-models",
                headers={"Authorization": f"Bearer {self._api_key}"},
                method="GET",
            )
            with request.urlopen(message, timeout=20) as response:
                raw = response.read(2 * 1024 * 1024 + 1)
            if len(raw) > 2 * 1024 * 1024:
                raise ValueError
            items = json.loads(raw)["models"]
            if not isinstance(items, list):
                raise ValueError
            models = {}
            for item in items:
                if not isinstance(item, dict):
                    raise ValueError
                identifier = item["id"]
                if (
                    not isinstance(identifier, str)
                    or not identifier
                    or identifier in models
                ):
                    raise ValueError
                models[identifier] = item
            self._models = models
        except Exception:
            # Never retain raw responses, credential-bearing URLs or exceptions.
            self._models = None


def _rate(value: object) -> Decimal:
    if isinstance(value, bool) or value is None:
        raise ValueError
    result = Decimal(str(value))
    if not result.is_finite() or result < 0:
        raise ValueError
    return result
