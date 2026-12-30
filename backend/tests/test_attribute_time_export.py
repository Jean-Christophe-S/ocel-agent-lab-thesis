import json
import sqlite3
from types import SimpleNamespace

import pytest

from app.agents.sql_generation import _attribute_text, _object_attributes_sql
from app.domain.models import (
    AttributeMapping,
    JoinPath,
    JoinStep,
    ObjectMapping,
    TimeContract,
)
from app.ocel.builder import OCELBuilder, _object_attribute_from_row
from app.ocel.exporters import OCEL2ExportError, OCELExporter
from app.ocel.models import (
    IntermediateEvent,
    IntermediateEventAttribute,
    IntermediateEventObjectRelation,
    IntermediateObject,
    IntermediateObjectAttribute,
    IntermediateTables,
)
from app.validation.timestamps import normalize_timestamp


def fixture():
    return IntermediateTables(
        events=[
            IntermediateEvent(
                event_id="e", activity="Observe", timestamp="2026-01-01T00:00:00Z"
            )
        ],
        objects=[IntermediateObject(object_id="o", object_type="Thing")],
        event_object_relations=[
            IntermediateEventObjectRelation(
                event_id="e", object_id="o", qualifier="primary"
            )
        ],
    )


def test_snapshot_and_changes_are_not_initial_values(tmp_path):
    t = fixture()
    t.object_attributes = [
        IntermediateObjectAttribute(
            object_id="o",
            attribute_name="label",
            attribute_value="A",
            temporal_kind="static",
        ),
        IntermediateObjectAttribute(
            object_id="o",
            attribute_name="status",
            attribute_value="done",
            temporal_kind="snapshot",
        ),
        IntermediateObjectAttribute(
            object_id="o",
            attribute_name="quantity",
            attribute_value=2,
            temporal_kind="change",
            attribute_time="2026-01-01T00:00:01Z",
            source_evidence=["audit:1"],
        ),
        IntermediateObjectAttribute(
            object_id="o",
            attribute_name="quantity",
            attribute_value=3,
            temporal_kind="change",
            attribute_time="2026-01-01T00:00:02Z",
            source_evidence=["audit:2"],
        ),
    ]
    log = OCELBuilder().build(t)
    assert log.objects[0].attributes == {"label": "A"}
    assert len(log.objects[0].attribute_changes) == 2
    assert log.metadata["snapshot_attributes"][0]["attribute_value"] == "done"
    path = OCELExporter().export_ocel2_sqlite(t, tmp_path / "test.sqlite")
    with sqlite3.connect(path) as c:
        rows = c.execute(
            "select ocel_time,ocel_changed_field,label,quantity "
            "from object_Thing order by ocel_time"
        ).fetchall()
        assert rows[0] == ("1970-01-01 00:00:00", None, "A", None)
        assert [r[3] for r in rows[1:]] == [2, 3]
        assert all(r[1] == "quantity" for r in rows[1:])
        assert "status" not in [
            r[1] for r in c.execute("pragma table_info(object_Thing)")
        ]


def test_export_bundle_advertises_lossless_untimed_snapshot_sidecar(tmp_path):
    tables = fixture()
    tables.object_attributes = [
        IntermediateObjectAttribute(
            object_id="o", attribute_name="measure", attribute_value=2.5,
            temporal_kind="snapshot", source_evidence=["column:source.measure"],
        )
    ]
    log = OCELBuilder().build(tables)
    paths = OCELExporter().export_all(log, tmp_path / "bundle", tables)
    snapshots = json.loads(paths["ocel_snapshot_attributes_json"].read_text())
    assert snapshots == log.metadata["snapshot_attributes"]
    assert snapshots[0]["attribute_value"] == 2.5
    assert snapshots[0]["attribute_time"] is None
    with sqlite3.connect(paths["ocel2_sqlite"]) as db:
        assert "measure" not in [
            row[1] for row in db.execute("PRAGMA table_info(object_Thing)")
        ]


@pytest.mark.parametrize(
    "value,typ", [(42, "INTEGER"), (0.3542, "REAL"), (True, "BOOLEAN"), ("001", "TEXT")]
)
def test_native_attribute_roundtrip(tmp_path, value, typ):
    t = fixture()
    t.event_attributes = [
        IntermediateEventAttribute(
            event_id="e", attribute_name="measure", attribute_value=value
        )
    ]
    path = OCELExporter().export_ocel2_sqlite(t, tmp_path / "typed.sqlite")
    with sqlite3.connect(path) as c:
        assert c.execute("select measure from event_Observe").fetchone()[0] == value
        assert c.execute("pragma table_info(event_Observe)").fetchall()[-1][2] == typ


def test_compiler_preserves_numeric_and_blob_values():
    with sqlite3.connect(":memory:") as c:
        for expr, expected in [("42", 42), ("0.125", 0.125), ("x'00ff'", "0x00ff")]:
            assert (
                c.execute("select " + _attribute_text(expr)).fetchone()[0] == expected
            )


def test_conflicting_changes_rejected(tmp_path):
    t = fixture()
    t.object_attributes = [
        IntermediateObjectAttribute(
            object_id="o",
            attribute_name="x",
            attribute_value=v,
            temporal_kind="change",
            attribute_time="2026-01-01T00:00:01Z",
            source_evidence=["audit"],
        )
        for v in [1, 2]
    ]
    with pytest.raises(OCEL2ExportError, match="Conflicting"):
        OCELExporter().export_ocel2_sqlite(t, tmp_path / "conflict.sqlite")


def test_history_join_survives_compilation_and_sqlite_export(tmp_path):
    blueprint = SimpleNamespace(
        object_mappings=[
            ObjectMapping(
                object_type="Thing",
                source_table="items",
                object_id_expression="items.id",
            )
        ],
        attribute_mappings=[
            AttributeMapping(
                target_scope="object",
                target_type="Thing",
                attribute_name="quantity",
                source_expression="history.value",
                temporal_kind="change",
                attribute_time_expression="history.changed",
                attribute_time_contract=TimeContract(
                    encoding="epoch_milliseconds",
                    timezone="UTC",
                    justification="Audit contract",
                ),
                evidence_references=["history:contract"],
            )
        ],
        join_paths=[
            JoinPath(
                name="history",
                base_table="items",
                joins=[
                    JoinStep(table="history", condition="items.id = history.item_id")
                ],
            )
        ],
    )
    with sqlite3.connect(":memory:") as c:
        c.row_factory = sqlite3.Row
        c.create_function("ocel_timestamp", 2, normalize_timestamp)
        c.executescript(
            "CREATE TABLE items(id TEXT); INSERT INTO items VALUES ('o');"
            "CREATE TABLE history(item_id TEXT, value REAL, changed INTEGER);"
            "INSERT INTO history VALUES ('o',2.5,1000),('o',3.5,2000);"
        )
        rows = c.execute(_object_attributes_sql(blueprint)).fetchall()
    t = fixture()
    t.object_attributes = [_object_attribute_from_row(dict(row)) for row in rows]
    assert len(OCELBuilder().build(t).objects[0].attribute_changes) == 2
    path = OCELExporter().export_ocel2_sqlite(t, tmp_path / "history.sqlite")
    with sqlite3.connect(path) as c:
        assert c.execute(
            "SELECT quantity FROM object_Thing WHERE ocel_changed_field = 'quantity' "
            "ORDER BY ocel_time"
        ).fetchall() == [(2.5,), (3.5,)]
