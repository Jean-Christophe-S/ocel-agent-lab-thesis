"""A valid final Windows path must not fail because staging repeats its basename."""

import sqlite3
from pathlib import Path

import pytest

from app.domain.models import SQLExecutionResult
from app.workflow import storage


def _near_windows_limit(tmp_path, filename):
    # The final filename fits; the old basename-copying staging name does not.
    padding = 251 - len(str(tmp_path.resolve())) - len(filename) - 2
    assert padding > 0, "Use a short pytest --basetemp for path boundary tests."
    directory = tmp_path / ("d" * padding)
    directory.mkdir()
    destination = directory / filename
    old_temporary = destination.with_name("." + filename + "-12345678.tmp")
    assert len(str(destination.resolve())) == 251
    assert len(str(old_temporary.resolve())) > 260
    return destination


def _result():
    return SQLExecutionResult(
        statement_index=0,
        sql="SELECT id FROM source",
        success=True,
        columns=["id"],
        materialized_rows=[{"id": 1}, {"id": 2}],
        row_count=2,
        execution_time_ms=0,
    )


@pytest.mark.parametrize("writer", ["text", "materialization", "streaming"])
def test_short_staging_name_keeps_near_limit_target_atomic(
    tmp_path, monkeypatch, writer
):
    filename = (
        "tier2-plan-0123456789abcdef01234567.json"
        if writer == "text"
        else storage.MATERIALIZED_ROWS_FILENAME
    )
    destination = _near_windows_limit(tmp_path, filename)
    before = b"Previous checkpoint must survive until atomic publication."
    destination.write_bytes(before)
    original_replace = storage.atomic_replace
    publications = []

    def checked_replace(source, target):
        assert target == destination
        assert source.parent == target.parent
        assert len(str(source.resolve())) <= len(str(target.resolve())) < 260
        assert destination.read_bytes() == before
        assert source.is_file()
        publications.append(source)
        return original_replace(source, target)

    monkeypatch.setattr(storage, "atomic_replace", checked_replace)
    if writer == "text":
        storage.atomic_write_text(destination, "New complete checkpoint")
        assert destination.read_text(encoding="utf-8") == "New complete checkpoint"
    elif writer == "materialization":
        storage._write_materialization_database(destination, [_result()], "test")
    else:
        stream = storage.StreamingMaterializationWriter(destination.parent)
        try:
            stream.append(0, _result().materialized_rows)
            stream.finalize([_result()])
        finally:
            stream.abort()
    assert len(publications) == 1
    assert not publications[0].exists()
    assert not list(destination.parent.glob(".*.tmp"))
    if writer != "text":
        with sqlite3.connect(destination) as connection:
            assert connection.execute(
                "SELECT row_json FROM materialized_rows ORDER BY row_index"
            ).fetchall() == [('{"id":1}',), ('{"id":2}',)]


def test_failed_text_publication_preserves_target_and_removes_short_temp(
    tmp_path, monkeypatch
):
    destination = tmp_path / "workflow_state.json"
    destination.write_text("Previous checkpoint", encoding="utf-8")

    def fail_publication(source: Path, target: Path):
        assert source.parent == target.parent
        assert source.is_file()
        raise OSError("Simulated publication failure")

    monkeypatch.setattr(storage, "atomic_replace", fail_publication)
    with pytest.raises(OSError, match="publication failure"):
        storage.atomic_write_text(destination, "New checkpoint")
    assert destination.read_text(encoding="utf-8") == "Previous checkpoint"
    assert not list(tmp_path.glob(".*.tmp"))
