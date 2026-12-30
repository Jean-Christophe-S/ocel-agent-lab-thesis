"""Actionable relative-clock errors preserve the existing temporal contracts."""

import pytest
from pydantic import ValidationError

from app.domain.models import TimeContract
from app.validation.timestamps import normalize_timestamp


@pytest.mark.parametrize("basis", ["source", "local_coordinate"])
def test_both_failed_relative_calendar_flag_patterns_get_same_actionable_hint(basis):
    raw = {
        "encoding": "relative_seconds",
        "origin": "2000-01-01T00:00:00Z",
        "timezone": None,
        "timezone_basis": basis,
        "serialization_coordinate": "UTC",
        "justification": "Documented elapsed seconds; anchor is not acquisition date.",
    }
    before = dict(raw)
    with pytest.raises(ValidationError) as error:
        TimeContract.model_validate(raw)
    message = str(error.value)
    assert "relative_seconds uses its documented RFC3339 origin" in message
    assert "keep timezone_basis='source'" in message
    assert (
        "omit serialization_coordinate" in message
        and "never use local_coordinate" in message
    )
    assert raw == before  # No silent normalization inside a validation hook.


def test_relative_local_basis_is_invalid_even_without_serialization_coordinate():
    with pytest.raises(ValidationError, match="never use local_coordinate"):
        TimeContract(
            encoding="relative_seconds",
            origin="2000-01-01T00:00:00Z",
            timezone_basis="local_coordinate",
            justification="Elapsed seconds",
        )


def test_valid_relative_origin_and_numeric_values_are_unchanged():
    contract = TimeContract(
        encoding="relative_seconds",
        origin="2000-01-01T00:00:00Z",
        justification="Documented elapsed experiment seconds, not a calendar date.",
    )
    assert (
        contract.timezone_basis == "source"
        and contract.serialization_coordinate is None
    )
    assert normalize_timestamp(0, contract.model_dump_json()) == "2000-01-01T00:00:00Z"
    assert (
        normalize_timestamp(60.25, contract.model_dump_json())
        == "2000-01-01T00:01:00.250000Z"
    )


@pytest.mark.parametrize(
    "origin", [None, "2000-01-01", "unknown", "2000-01-01T00:00:00"]
)
def test_missing_or_unzoned_relative_origin_is_still_rejected(origin):
    with pytest.raises(ValidationError):
        TimeContract(
            encoding="relative_seconds", origin=origin, justification="Elapsed"
        )


@pytest.mark.parametrize(
    "encoding,format", [("iso8601", None), ("formatted", "%Y-%m-%d %H:%M:%S")]
)
def test_valid_calendar_local_coordinates_remain_supported(encoding, format):
    contract = TimeContract(
        encoding=encoding,
        format=format,
        timezone=None,
        timezone_basis="local_coordinate",
        serialization_coordinate="UTC",
        justification="Inspected local calendar with a complete date.",
    )
    assert contract.serialization_coordinate == "UTC"
    value = "2024-01-01T00:00:00" if encoding == "iso8601" else "2024-01-01 00:00:00"
    assert (
        normalize_timestamp(value, contract.model_dump_json()) == "2024-01-01T00:00:00Z"
    )


@pytest.mark.parametrize(
    "updates",
    [
        {"timezone": "UTC"},
        {"serialization_coordinate": None},
        {"encoding": "epoch_seconds"},
        {"encoding": "formatted", "format": "%H:%M:%S"},
    ],
)
def test_invalid_local_calendar_contracts_remain_rejected(updates):
    raw = {
        "encoding": "iso8601",
        "timezone": None,
        "timezone_basis": "local_coordinate",
        "serialization_coordinate": "UTC",
        "justification": "Inspected local calendar",
    }
    raw.update(updates)
    with pytest.raises(ValidationError):
        TimeContract.model_validate(raw)
