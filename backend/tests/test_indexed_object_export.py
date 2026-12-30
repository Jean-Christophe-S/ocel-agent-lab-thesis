"""Lossless object export and a deterministic non-quadratic work check."""

import sqlite3

from app.ocel.exporters import (
    OCELExporter,
    _create_and_insert_object_type_tables,
)
from app.ocel.models import (
    IntermediateEvent,
    IntermediateEventObjectRelation,
    IntermediateObject,
    IntermediateObjectAttribute,
    IntermediateTables,
)


def _attribute(object_id, name, value, kind="initial", **kwargs):
    return IntermediateObjectAttribute(
        object_id=object_id,
        attribute_name=name,
        attribute_value=value,
        temporal_kind=kind,
        **kwargs,
    )


def test_indexed_export_preserves_types_empty_initial_rows_and_temporal_semantics(
    tmp_path,
):
    tables = IntermediateTables(
        events=[
            IntermediateEvent(
                event_id="e", activity="Observed", timestamp="2026-01-01T00:00:00Z"
            )
        ],
        objects=[
            IntermediateObject(object_id=key, object_type=typ)
            for key, typ in [
                ("a3", "Record"),
                ("z2", "Other"),
                ("a1", "Record"),
                ("z1", "Other"),
                ("a2", "Record"),
            ]
        ],
        event_object_relations=[
            IntermediateEventObjectRelation(
                event_id="e", object_id="a1", qualifier="observed"
            )
        ],
        object_attributes=[
            _attribute("a1", "identifier", "001", "static"),
            _attribute("a1", "quantity", 1.25, object_type="Record"),
            _attribute("a2", "flag", True),
            _attribute("a2", "quantity", None),
            _attribute("a3", "status", "snapshot only", "snapshot"),
            _attribute("a1", "quantity", 99.0, "snapshot"),
            _attribute("z1", "quantity", 7, "static", object_type="Other"),
            _attribute("z2", "label", "untimed", "static"),
            _attribute(
                "a1",
                "quantity",
                2.5,
                "change",
                attribute_time="2026-01-01T00:00:01Z",
                source_evidence=["history:1"],
            ),
            _attribute(
                "a1",
                "quantity",
                2.5,
                "change",
                object_type="Record",
                attribute_time="2026-01-01T00:00:01Z",
                source_evidence=["history:2"],
            ),
            _attribute(
                "a1",
                "quantity",
                4.0,
                "change",
                attribute_time="2026-01-01T00:00:02Z",
                source_evidence=["history:3"],
            ),
        ],
    )
    original = tables.model_dump(mode="json")
    path = OCELExporter().export_ocel2_sqlite(tables, tmp_path / "indexed.sqlite")
    with sqlite3.connect(path) as connection:
        assert connection.execute("SELECT * FROM object_Record").fetchall() == [
            ("a1", "1970-01-01 00:00:00", None, None, "001", 1.25),
            ("a2", "1970-01-01 00:00:00", None, 1, None, None),
            ("a3", "1970-01-01 00:00:00", None, None, None, None),
            ("a1", "2026-01-01T00:00:01+00:00", "quantity", None, None, 2.5),
            ("a1", "2026-01-01T00:00:02+00:00", "quantity", None, None, 4.0),
        ]
        assert connection.execute("SELECT * FROM object_Other").fetchall() == [
            ("z1", "1970-01-01 00:00:00", None, None, 7),
            ("z2", "1970-01-01 00:00:00", None, "untimed", None),
        ]
        record_types = {
            row[1]: row[2]
            for row in connection.execute("PRAGMA table_info(object_Record)")
        }
        other_types = {
            row[1]: row[2]
            for row in connection.execute("PRAGMA table_info(object_Other)")
        }
        assert record_types["quantity"] == "REAL"
        assert other_types["quantity"] == "INTEGER"
        assert record_types["identifier"] == "TEXT"
        assert record_types["flag"] == "BOOLEAN"
        assert "status" not in record_types
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
    assert tables.model_dump(mode="json") == original


class _CountingAttribute:
    def __init__(self, object_id, value, reads):
        self._object_id = object_id
        self.attribute_name = "value"
        self.attribute_value = value
        self.object_type = None
        self.temporal_kind = "static"
        self.reads = reads

    @property
    def object_id(self):
        self.reads[0] += 1
        return self._object_id


def test_object_attribute_access_is_linear_in_records_not_cartesian():
    # An operation-count assertion is stable on slow CI and detects the former
    # per-object full attribute scan without depending on wall-clock thresholds.
    count = 4000
    reads = [0]
    tables = IntermediateTables.model_construct(
        objects=[
            IntermediateObject(object_id=f"r:{i:05}", object_type="Record")
            for i in range(count)
        ],
        object_attributes=[
            _CountingAttribute(f"r:{i:05}", i, reads) for i in range(count)
        ],
    )
    with sqlite3.connect(":memory:") as connection:
        connection.execute("CREATE TABLE object(ocel_id TEXT PRIMARY KEY)")
        _create_and_insert_object_type_tables(
            connection,
            tables,
            {"Record": "Record"},
            {"Record": {"value": "value"}},
        )
        assert connection.execute("SELECT COUNT(*) FROM object_Record").fetchone() == (
            count,
        )
        assert connection.execute(
            "SELECT ocel_id,value FROM object_Record ORDER BY rowid LIMIT 1"
        ).fetchone() == ("r:00000", 0)
        assert connection.execute(
            "SELECT ocel_id,value FROM object_Record ORDER BY rowid DESC LIMIT 1"
        ).fetchone() == ("r:03999", 3999)
    assert reads[0] <= 3 * count
