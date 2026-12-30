"""Object-row lineage and baseline values survive both deterministic exports."""

import json
import sqlite3
from types import SimpleNamespace

import pytest

from app.agents.sql_generation import _objects_sql
from app.domain.models import ObjectMapping
from app.ocel.builder import OCELBuilder, OCELConstructionError, _object_from_row
from app.ocel.exporters import OCEL2ExportError, OCELExporter
from app.ocel.models import (
    IntermediateEvent,
    IntermediateEventObjectRelation,
    IntermediateObjectAttribute,
    IntermediateObjectObjectRelation,
    IntermediateTables,
)


def _tables():
    blueprint = SimpleNamespace(
        object_mappings=[
            ObjectMapping(
                object_type=name,
                source_table="records",
                object_id_expression="records.id",
                namespace_id=True,
            )
            for name in ("Item", "Batch")
        ]
    )
    with sqlite3.connect(":memory:") as source:
        source.row_factory = sqlite3.Row
        source.executescript(
            "CREATE TABLE records(id TEXT); INSERT INTO records VALUES('001');"
        )
        objects = [
            _object_from_row(dict(row))
            for row in source.execute(_objects_sql(blueprint))
        ]
    return IntermediateTables(
        events=[
            IntermediateEvent(
                event_id="e", activity="Observe", timestamp="2026-01-01T00:00:00Z"
            )
        ],
        objects=objects,
        event_object_relations=[
            IntermediateEventObjectRelation(
                event_id="e",
                object_id=objects[0].object_id,
                qualifier="observed",
            )
        ],
        object_object_relations=[
            IntermediateObjectObjectRelation(
                object_id_1=objects[0].object_id,
                object_id_2=objects[1].object_id,
                qualifier="belongs_to",
            )
        ],
    )


def test_namespaced_object_lineage_and_embedded_types_survive_sqlite_and_json(tmp_path):
    tables = _tables()
    obj = tables.objects[0]
    obj.attributes.update(
        count=3, amount=1.25, enabled=True, missing=None, label="embedded"
    )
    # Untyped static values override typed ones in any input order, as in the builder.
    tables.object_attributes = [
        IntermediateObjectAttribute(
            object_id=obj.object_id,
            object_type=typ,
            attribute_name="label",
            attribute_value=value,
            temporal_kind="static",
        )
        for typ, value in [(None, "untyped"), ("Item", "typed")]
    ]
    original = tables.model_dump(mode="json")
    log = OCELBuilder().build(tables)
    paths = OCELExporter().export_all(log, tmp_path / "bundle", tables)
    exported = json.loads(paths["ocel_json"].read_text(encoding="utf-8"))
    exported_obj = next(
        row for row in exported["objects"] if row["object_type"] == "Item"
    )
    assert exported_obj["attributes"] == {
        "source_table": "records",
        "source_pk": "001",
        "count": 3,
        "amount": 1.25,
        "enabled": True,
        "missing": None,
        "label": "untyped",
    }
    assert exported_obj["attribute_changes"] == []
    with sqlite3.connect(paths["ocel2_sqlite"]) as db:
        assert db.execute(
            "SELECT ocel_id,source_pk,source_table,ocel_changed_field,count,"
            "amount,enabled,missing,label FROM object_Item"
        ).fetchall() == [
            ("4:Item:001", "001", "records", None, 3, 1.25, 1, None, "untyped"),
        ]
        types = {row[1]: row[2] for row in db.execute("PRAGMA table_info(object_Item)")}
        assert {
            name: types[name] for name in ("source_pk", "count", "amount", "enabled")
        } == {
            "source_pk": "TEXT",
            "count": "INTEGER",
            "amount": "REAL",
            "enabled": "BOOLEAN",
        }
        assert db.execute("SELECT * FROM event_object").fetchall() == [
            ("e", "4:Item:001", "observed"),
        ]
        assert db.execute("SELECT * FROM object_object").fetchall() == [
            ("4:Item:001", "5:Batch:001", "belongs_to"),
        ]
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
    assert tables.model_dump(mode="json") == original


@pytest.mark.parametrize("name", ["source_pk", "source_table"])
@pytest.mark.parametrize("kind", ["static", "initial", "snapshot", "change"])
def test_conflicting_reserved_provenance_blocks_both_export_paths(tmp_path, name, kind):
    tables = _tables()
    tables.object_attributes = [
        IntermediateObjectAttribute(
            object_id=tables.objects[0].object_id,
            attribute_name=name,
            attribute_value="conflicting",
            temporal_kind=kind,
            attribute_time="2026-01-01T00:00:01Z" if kind == "change" else None,
            source_evidence=["synthetic observation"],
        )
    ]
    with pytest.raises(
        OCELConstructionError, match="Conflicting reserved object provenance"
    ):
        OCELBuilder().build(tables)
    with pytest.raises(
        OCEL2ExportError, match="Conflicting reserved object provenance"
    ):
        OCELExporter().export_ocel2_sqlite(tables, tmp_path / "conflict.sqlite")
    assert not (tmp_path / "conflict.sqlite").exists()


def test_embedded_baseline_is_not_replaced_by_snapshot_or_change(tmp_path):
    tables = _tables()
    obj = tables.objects[0]
    obj.attributes["quantity"] = 2
    tables.object_attributes = [
        IntermediateObjectAttribute(
            object_id=obj.object_id,
            attribute_name="quantity",
            attribute_value=3,
            temporal_kind="change",
            attribute_time="2026-01-01T00:00:01Z",
            source_evidence=["synthetic history"],
        ),
        IntermediateObjectAttribute(
            object_id=obj.object_id,
            attribute_name="quantity",
            attribute_value=9,
            temporal_kind="snapshot",
        ),
    ]
    log = OCELBuilder().build(tables)
    assert log.objects[0].attributes["quantity"] == 2
    assert log.objects[0].attribute_changes[0].attribute_value == 3
    assert log.metadata["snapshot_attributes"][0]["attribute_value"] == 9
    path = OCELExporter().export_ocel2_sqlite(tables, tmp_path / "history.sqlite")
    with sqlite3.connect(path) as db:
        assert db.execute(
            "SELECT ocel_changed_field,quantity,source_pk FROM object_Item "
            "ORDER BY ocel_time"
        ).fetchall() == [
            (None, 2, "001"),
            ("quantity", 3, None),
        ]


def test_type_inference_uses_effective_baseline_and_equal_provenance_is_allowed(
    tmp_path,
):
    tables = _tables()
    obj = tables.objects[0]
    obj.attributes["quantity"] = "superseded"
    tables.object_attributes = [
        IntermediateObjectAttribute(
            object_id=obj.object_id,
            object_type="Item",
            attribute_name=name,
            attribute_value=value,
            temporal_kind="initial",
        )
        for name, value in [("quantity", 7), ("source_pk", "001")]
    ]
    assert OCELBuilder().build(tables).objects[0].attributes["quantity"] == 7
    path = OCELExporter().export_ocel2_sqlite(tables, tmp_path / "types.sqlite")
    with sqlite3.connect(path) as db:
        assert db.execute(
            "SELECT quantity,typeof(quantity),source_pk FROM object_Item"
        ).fetchall() == [
            (7, "integer", "001"),
        ]
