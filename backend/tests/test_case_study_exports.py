"""Check the published OCELs without a model, API keys or the original databases."""

import hashlib
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

CASE_STUDIES = Path(__file__).resolve().parents[2] / "case-studies"


@pytest.mark.parametrize(
    ("dataset", "digest", "counts"),
    [
        (
            "openf1",
            "5c73da5707de8d15282e68ddd71139b0977566a3fdc89d7087a0048c329bde42",
            (1446, 1225, 5274, 3657),
        ),
        (
            "chicago-councilmatic",
            "d9a0c354cfbe95f4993c9a3767d9c7afc913e9e7d64d34ebdbdfc344c1546529",
            (1560, 7939, 14337, 20241),
        ),
    ],
)
def test_archived_export(dataset, digest, counts):
    path = CASE_STUDIES / dataset / "ocel2.sqlite"
    with path.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == digest
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        assert db.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
        tables = ("event", "object", "event_object", "object_object")
        assert tuple(
            db.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
            for table in tables
        ) == counts
