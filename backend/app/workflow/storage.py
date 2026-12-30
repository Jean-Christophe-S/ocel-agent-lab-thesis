from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from collections.abc import Iterable, Iterator
from pathlib import Path
from time import sleep
from uuid import uuid4

from app.domain.models import (
    JsonValue,
    MaterializedRowsReference,
    SQLExecutionResult,
)

MATERIALIZED_ROWS_FILENAME = "materialized_rows.sqlite"
MATERIALIZED_ROWS_FORMAT = "sqlite-json-v1"
_REPLACE_RETRY_DELAYS = (0.025, 0.05, 0.1, 0.2)


class StreamingMaterializationWriter:
    """Write query batches directly to a run-owned SQLite staging artifact."""

    def __init__(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.database_path = directory / MATERIALIZED_ROWS_FILENAME
        self.temporary_path = self.database_path.with_name(
            f".{uuid4().hex[:12]}.tmp"
        )
        self.connection = sqlite3.connect(self.temporary_path)
        self.connection.execute("PRAGMA journal_mode = OFF")
        self.connection.execute("PRAGMA synchronous = OFF")
        self.connection.execute(
            "CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        self.connection.execute(
            """
            CREATE TABLE materialized_rows (
                statement_index INTEGER NOT NULL,
                row_index INTEGER NOT NULL,
                row_json TEXT NOT NULL,
                PRIMARY KEY (statement_index, row_index)
            ) WITHOUT ROWID
            """
        )
        self._row_indexes: dict[int, int] = {}
        self._closed = False

    def append(
        self,
        statement_index: int,
        rows: list[dict[str, JsonValue]],
    ) -> None:
        start = self._row_indexes.get(statement_index, 0)
        self.connection.executemany(
            """
            INSERT INTO materialized_rows
                (statement_index, row_index, row_json)
            VALUES (?, ?, ?)
            """,
            (
                (
                    statement_index,
                    start + offset,
                    json.dumps(row, ensure_ascii=False, separators=(",", ":")),
                )
                for offset, row in enumerate(rows)
            ),
        )
        self._row_indexes[statement_index] = start + len(rows)

    def finalize(self, results: list[SQLExecutionResult]) -> None:
        if self._closed:
            raise RuntimeError("Materialization writer is already closed.")
        self.connection.executemany(
            "INSERT INTO metadata (key, value) VALUES (?, ?)",
            (
                ("format", MATERIALIZED_ROWS_FORMAT),
                ("signature", _materialization_signature(results)),
            ),
        )
        self.connection.commit()
        self.connection.close()
        self._closed = True
        atomic_replace(self.temporary_path, self.database_path)

    def abort(self) -> None:
        if not self._closed:
            self.connection.close()
            self._closed = True
        self.temporary_path.unlink(missing_ok=True)


def atomic_write_text(path: Path, text: str) -> None:
    """Publish text atomically and tolerate short Windows reader locks."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{uuid4().hex[:12]}.tmp")
    try:
        temporary_path.write_text(text, encoding="utf-8")
        atomic_replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def atomic_replace(source: Path, destination: Path) -> None:
    for delay in (*_REPLACE_RETRY_DELAYS, None):
        try:
            if os.name == "nt" and not destination.exists():
                # First publication needs no replacement. Some Windows filesystems
                # reject MOVEFILE_REPLACE_EXISTING for a not-yet-existing target.
                # rename is atomic and refuses to overwrite a racing publisher.
                try:
                    source.rename(destination)
                except FileExistsError:
                    source.replace(destination)
            else:
                source.replace(destination)
            return
        except OSError as exc:
            if not _is_transient_windows_file_lock(exc) or delay is None:
                raise
            sleep(delay)


def write_sql_execution_artifacts(
    directory: Path,
    descriptor_path: Path,
    results: list[SQLExecutionResult],
) -> list[SQLExecutionResult]:
    """Persist complete rows in SQLite and compact JSON descriptors separately."""

    directory.mkdir(parents=True, exist_ok=True)
    database_path = directory / MATERIALIZED_ROWS_FILENAME
    signature = _materialization_signature(results)
    if not _database_matches(database_path, signature):
        _write_materialization_database(database_path, results, signature)
    compact_results = compact_sql_execution_results(directory, results)
    atomic_write_text(
        descriptor_path,
        json.dumps(
            [result.model_dump(mode="json") for result in compact_results],
            indent=2,
        )
        + "\n",
    )
    return compact_results


def compact_sql_execution_results(
    directory: Path,
    results: Iterable[SQLExecutionResult],
) -> list[SQLExecutionResult]:
    database_path = directory / MATERIALIZED_ROWS_FILENAME
    database_available = database_path.is_file()
    compact: list[SQLExecutionResult] = []
    for result in results:
        reference = result.materialized_rows_reference
        if database_available:
            reference = MaterializedRowsReference(
                path=MATERIALIZED_ROWS_FILENAME,
                statement_index=result.statement_index,
                row_count=result.row_count,
            )
        compact.append(
            result.model_copy(
                update={
                    "materialized_rows": [],
                    "materialized_rows_reference": reference,
                }
            )
        )
    return compact


def load_sql_execution_results(
    directory: Path,
    descriptor_path: Path,
    *,
    hydrate: bool = False,
) -> list[SQLExecutionResult]:
    payload = json.loads(descriptor_path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("SQL execution result artifact must contain a JSON list.")
    results = [SQLExecutionResult.model_validate(item) for item in payload]
    if not hydrate:
        return results
    return [
        result.model_copy(
            update={
                "materialized_rows": list(
                    iter_materialized_rows(directory, result)
                )
            }
        )
        for result in results
    ]


def iter_materialized_rows(
    directory: Path,
    result: SQLExecutionResult,
) -> Iterator[dict[str, JsonValue]]:
    if result.materialized_rows:
        yield from result.materialized_rows
        return
    reference = result.materialized_rows_reference
    if reference is None:
        return
    database_path = _resolve_reference_path(directory, reference.path)
    connection = sqlite3.connect(database_path)
    try:
        rows = connection.execute(
            """
            SELECT row_json
            FROM materialized_rows
            WHERE statement_index = ?
            ORDER BY row_index
            """,
            (reference.statement_index,),
        )
        for (row_json,) in rows:
            value = json.loads(row_json)
            if not isinstance(value, dict):
                raise ValueError("Materialized row must be a JSON object.")
            yield value
    finally:
        connection.close()


def _write_materialization_database(
    database_path: Path,
    results: list[SQLExecutionResult],
    signature: str,
) -> None:
    temporary_path = database_path.with_name(
        f".{uuid4().hex[:12]}.tmp"
    )
    connection: sqlite3.Connection | None = None
    try:
        connection = sqlite3.connect(temporary_path)
        connection.execute("PRAGMA journal_mode = OFF")
        connection.execute("PRAGMA synchronous = OFF")
        connection.execute(
            "CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        connection.execute(
            """
            CREATE TABLE materialized_rows (
                statement_index INTEGER NOT NULL,
                row_index INTEGER NOT NULL,
                row_json TEXT NOT NULL,
                PRIMARY KEY (statement_index, row_index)
            ) WITHOUT ROWID
            """
        )
        connection.executemany(
            "INSERT INTO metadata (key, value) VALUES (?, ?)",
            (
                ("format", MATERIALIZED_ROWS_FORMAT),
                ("signature", signature),
            ),
        )
        for result in results:
            connection.executemany(
                """
                INSERT INTO materialized_rows
                    (statement_index, row_index, row_json)
                VALUES (?, ?, ?)
                """,
                _serialized_rows(result),
            )
        connection.commit()
        connection.close()
        connection = None
        atomic_replace(temporary_path, database_path)
    finally:
        if connection is not None:
            connection.close()
        temporary_path.unlink(missing_ok=True)


def _serialized_rows(
    result: SQLExecutionResult,
) -> Iterator[tuple[int, int, str]]:
    for row_index, row in enumerate(result.materialized_rows):
        yield (
            result.statement_index,
            row_index,
            json.dumps(row, ensure_ascii=False, separators=(",", ":")),
        )


def _materialization_signature(results: list[SQLExecutionResult]) -> str:
    payload = [
        {
            "statement_index": result.statement_index,
            "sql": result.sql,
            "columns": result.columns,
            "row_count": result.row_count,
            "success": result.success,
        }
        for result in results
    ]
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


def _database_matches(path: Path, signature: str) -> bool:
    if not path.is_file():
        return False
    try:
        connection = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
        try:
            row = connection.execute(
                "SELECT value FROM metadata WHERE key = 'signature'"
            ).fetchone()
        finally:
            connection.close()
    except sqlite3.DatabaseError:
        return False
    return row is not None and row[0] == signature


def _resolve_reference_path(directory: Path, relative_path: str) -> Path:
    root = directory.resolve()
    path = (directory / relative_path).resolve()
    if path == root or root not in path.parents:
        raise ValueError("Materialized-row reference escapes its run directory.")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _is_transient_windows_file_lock(exc: OSError) -> bool:
    return isinstance(exc, PermissionError) or getattr(exc, "winerror", None) in {
        5,
        32,
    }
