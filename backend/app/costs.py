from dataclasses import dataclass
from typing import Any

from app.domain.models import AgentStepTrace, JsonValue

USD_PER_COST_TICK = 1e-10


@dataclass(frozen=True)
class CostSummary:
    total_estimated_cost_usd: float | None
    total_cost_usd: float | None
    total_actual_cost_usd: float
    total_prompt_tokens: int
    total_completion_tokens: int
    total_reasoning_tokens: int
    total_cached_tokens: int
    total_cache_write_tokens: int
    total_tokens: int


def estimate_cost_from_usage(token_usage: dict[str, JsonValue] | None) -> float | None:
    if not token_usage:
        return None
    ticks, found = _sum_numeric_float_values(token_usage, "cost_in_usd_ticks")
    if not found:
        return None
    return ticks * USD_PER_COST_TICK


def summarize_trace_costs(traces: list[AgentStepTrace]) -> CostSummary:
    total_cost = 0.0
    has_cost = False
    actual_cost = 0.0
    prompt_tokens = 0
    completion_tokens = 0
    reasoning_tokens = 0
    cached_tokens = 0
    cache_write_tokens = 0
    total_tokens = 0

    for trace in traces:
        trace_cost = trace.cost_usd
        if trace_cost is None:
            trace_cost = trace.estimated_cost_usd
        if trace_cost is not None:
            total_cost += trace_cost
            has_cost = True
            if trace.cost_source == "actual":
                actual_cost += trace_cost
        token_usage = trace.token_usage or {}
        prompt_tokens += _sum_numeric_values(token_usage, "prompt_tokens")
        completion_tokens += _sum_numeric_values(token_usage, "completion_tokens")
        reasoning_tokens += _sum_numeric_values(token_usage, "reasoning_tokens")
        cached_tokens += _sum_numeric_values(token_usage, "cached_tokens")
        cache_write_tokens += _sum_numeric_values(
            token_usage, "cache_write_tokens"
        )
        total_tokens += _sum_numeric_values(token_usage, "total_tokens")

    return CostSummary(
        # Keep the legacy aggregate populated for existing reports; new readers
        # use total_cost_usd/total_actual_cost_usd and per-trace cost_source.
        total_estimated_cost_usd=total_cost if has_cost else None,
        total_cost_usd=total_cost if has_cost else None,
        total_actual_cost_usd=actual_cost,
        total_prompt_tokens=prompt_tokens,
        total_completion_tokens=completion_tokens,
        total_reasoning_tokens=reasoning_tokens,
        total_cached_tokens=cached_tokens,
        total_cache_write_tokens=cache_write_tokens,
        total_tokens=total_tokens,
    )


def _sum_numeric_float_values(value: Any, key: str) -> tuple[float, bool]:
    if isinstance(value, dict):
        total = 0.0
        found_any = False
        found = value.get(key)
        if isinstance(found, int | float):
            total += float(found)
            found_any = True
        for item in value.values():
            nested_total, nested_found = _sum_numeric_float_values(item, key)
            total += nested_total
            found_any = found_any or nested_found
        return total, found_any
    if isinstance(value, list):
        total = 0.0
        found_any = False
        for item in value:
            nested_total, nested_found = _sum_numeric_float_values(item, key)
            total += nested_total
            found_any = found_any or nested_found
        return total, found_any
    return 0.0, False


def _sum_numeric_values(value: Any, key: str) -> int:
    if isinstance(value, dict):
        total = 0
        found = value.get(key)
        if isinstance(found, int | float):
            total += int(found)
        for item in value.values():
            total += _sum_numeric_values(item, key)
        return total
    if isinstance(value, list):
        return sum(_sum_numeric_values(item, key) for item in value)
    return 0
