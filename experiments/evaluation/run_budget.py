"""Persistent, concurrency-safe admission ledger for at most 30 live E2E attempts."""

import json
import os
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from app.workflow.storage import atomic_write_text


class RunBudget:
    def __init__(self, path: Path, limit: int = 30):
        if not 1 <= limit <= 30:
            raise ValueError("The hard E2E run limit is 30.")
        self.path = Path(path)
        self.limit = limit

    @contextmanager
    def _locked(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock = self.path.with_suffix(".lock")
        try:
            descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            raise RuntimeError(
                "Ledger is locked; inspect an interrupted writer before retrying."
            ) from exc
        try:
            os.close(descriptor)
            yield
        finally:
            lock.unlink()

    def reserve(self, entry: dict) -> int:
        with self._locked():
            data = self._read()
            attempts = data.setdefault("attempts", [])
            limit = min(self.limit, data.get("max_end_to_end_llm_runs", self.limit), 30)
            if len(attempts) >= limit:
                raise RuntimeError(
                    f"Hard run limit reached ({limit}); no provider call admitted."
                )
            if any(item["run_id"] == entry["run_id"] for item in attempts):
                raise ValueError("Attempt ID already exists.")
            attempts.append(
                {
                    **entry,
                    "status": "started",
                    "started_at": datetime.now(UTC).isoformat(),
                }
            )
            data["max_end_to_end_llm_runs"] = limit
            atomic_write_text(self.path, json.dumps(data, indent=2, ensure_ascii=False))
            return len(attempts)

    def finish(self, run_id: str, result: dict):
        with self._locked():
            data = self._read()
            entry = next(item for item in data["attempts"] if item["run_id"] == run_id)
            entry.update(result, finished_at=datetime.now(UTC).isoformat())
            atomic_write_text(self.path, json.dumps(data, indent=2, ensure_ascii=False))

    def _read(self):
        return (
            json.loads(self.path.read_text(encoding="utf-8"))
            if self.path.exists()
            else {"attempts": []}
        )
