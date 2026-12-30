import hashlib
import json
from datetime import date, datetime
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from app.evidence.models import EvidenceRequest


def stable_signature(value: Any) -> str:
    """Return a deterministic signature for artifacts, requests, and decisions."""
    encoded = json.dumps(
        _canonicalize(value),
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


def evidence_request_signature(request: EvidenceRequest) -> str:
    """Identify equivalent database work independently of workflow invocation."""
    payload = {
        "dataset_id": request.dataset_id,
        "dataset_hash": request.dataset_hash,
        "policy_version": request.policy_version,
        "probe_version": request.probe_version,
        "probe_type": request.probe_type,
        "tables": request.tables,
        "columns": request.columns,
        "parameters": request.parameters,
    }
    if request.join_key_columns is not None:
        payload["join_key_columns"] = request.join_key_columns
    return stable_signature(payload)


def _canonicalize(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return _canonicalize(value.model_dump(mode="python"))
    if isinstance(value, dict):
        return {
            str(key): _canonicalize(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_canonicalize(item) for item in value]
    if isinstance(value, (set, frozenset)):
        items = [_canonicalize(item) for item in value]
        return sorted(
            items,
            key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":")),
        )
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, bytes):
        return {"sha256": hashlib.sha256(value).hexdigest(), "size": len(value)}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported signature value: {type(value).__name__}")
