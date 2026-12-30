"""Explicit, deterministic time conversion. Never infer units or an epoch."""

import json
import re
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation

RFC3339 = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|[+-]\d{2}:\d{2})$"
)


def parse_timestamp(value: object) -> datetime:
    if not isinstance(value, str) or not RFC3339.fullmatch(value):
        raise ValueError("Expected an RFC3339 timestamp with an explicit timezone.")
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def normalize_timestamp(value: object, contract_json: str) -> str | None:
    """SQLite UDF: invalid non-null input stays observable in the row audit."""
    if value is None:
        return None
    try:
        contract = json.loads(contract_json)
        encoding = contract["encoding"]
        if encoding == "iso8601":
            text = str(value)
            # Naive timestamps require an explicit UTC assumption in the contract.
            if (
                contract.get("timezone") == "UTC" or _local_coordinate(contract)
            ) and not re.search(
                r"(?:Z|[+-]\d{2}:\d{2})$", text
            ):
                text = text.replace(" ", "T") + "Z"
            parsed = parse_timestamp(text)
        elif encoding == "formatted":
            parsed = datetime.strptime(str(value), contract["format"])
            if parsed.tzinfo is None:
                if (
                    contract.get("timezone") != "UTC"
                    and not _local_coordinate(contract)
                ):
                    return None
                parsed = parsed.replace(tzinfo=UTC)
        else:
            origin = (
                parse_timestamp(contract["origin"])
                if encoding == "relative_seconds"
                else datetime(1970, 1, 1, tzinfo=UTC)
            )
            scale = {
                "epoch_seconds": 1_000_000,
                "epoch_milliseconds": 1000,
                "epoch_microseconds": 1,
                "relative_seconds": 1_000_000,
            }[encoding]
            micros = Decimal(str(value)) * scale
            if not micros.is_finite() or micros != micros.to_integral_value():
                return None  # no silent sub-microsecond truncation
            parsed = origin + timedelta(microseconds=int(micros))
        return parsed.astimezone(UTC).isoformat().replace("+00:00", "Z")
    except (ValueError, TypeError, KeyError, OverflowError, InvalidOperation):
        return None


def _local_coordinate(contract: dict) -> bool:
    """Explicit serialization policy, never evidence of the source timezone."""
    return (
        contract.get("timezone_basis") == "local_coordinate"
        and contract.get("serialization_coordinate") == "UTC"
        and contract.get("timezone") is None
        and contract.get("encoding") in {"formatted", "iso8601"}
    )
