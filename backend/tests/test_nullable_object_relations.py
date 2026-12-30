import sqlite3

from app.agents.sql_generation import (
    _attribute_text,
    _event_object_relations_sql,
    _object_object_relations_sql,
)
from app.domain.models import (
    EventMapping,
    EventObjectMapping,
    ExtractionBlueprint,
    ObjectMapping,
    ObjectObjectMapping,
    SchemaContext,
)


def test_optional_relations_skip_null_but_keep_unknown_non_null_targets():
    """Absent daughter cells must not become links; unknown IDs still need review."""
    blueprint = ExtractionBlueprint(
        target_process="Cell tracking",
        extraction_scope="Recorded daughter links",
        object_mappings=[
            ObjectMapping(
                object_type="Cell",
                source_table="lineage",
                object_id_expression="'Cell:' || CAST(lineage.id AS TEXT)",
            )
        ],
        event_mappings=[],
        event_to_object_mappings=[],
        object_to_object_mappings=[
            ObjectObjectMapping(
                source_object_type="Cell",
                target_object_type="Cell",
                source_object_id_expression="'Cell:' || CAST(lineage.id AS TEXT)",
                target_object_id_expression="'Cell:' || CAST(lineage.daughter AS TEXT)",
                qualifier="daughter",
            )
        ],
        attribute_mappings=[],
        join_paths=[],
        filters=[],
        assumptions=[],
        uncertainties=[],
    )
    sql, _ = _object_object_relations_sql(SchemaContext(tables=[]), blueprint)
    with sqlite3.connect(":memory:") as conn:
        conn.executescript(
            "CREATE TABLE lineage(id INTEGER, daughter INTEGER);"
            "INSERT INTO lineage VALUES (1,2),(2,NULL),(3,999),(NULL,2);"
        )
        rows = conn.execute(sql).fetchall()
    assert rows == [
        ("Cell:1", "Cell", "Cell:2", "Cell", "daughter"),
        ("Cell:3", "Cell", "Cell:999", "Cell", "daughter"),
    ]


def test_optional_e2o_skips_missing_fk_but_preserves_dangling_ids():
    blueprint = ExtractionBlueprint(
        target_process="Observation",
        extraction_scope="Optional context objects",
        object_mappings=[
            ObjectMapping(
                object_type="Context",
                source_table="contexts",
                object_id_expression="'Context:' || contexts.id",
            )
        ],
        event_mappings=[
            EventMapping(
                event_type="Observed",
                activity_label="Observed",
                source_table="observations",
                event_id_expression="observations.id",
                timestamp_expression="observations.at",
            )
        ],
        event_to_object_mappings=[
            EventObjectMapping(
                event_type="Observed",
                object_type="Context",
                object_id_expression="'Context:' || observations.context_id",
                qualifier="context",
            )
        ],
        object_to_object_mappings=[],
        attribute_mappings=[],
        join_paths=[],
        filters=[],
        assumptions=[],
        uncertainties=[],
    )
    with sqlite3.connect(":memory:") as conn:
        conn.executescript(
            "CREATE TABLE observations(id TEXT, at TEXT, context_id TEXT);"
            "INSERT INTO observations VALUES ('1','2026-09-23T10:00:00Z','2'),"
            "('2','2026-09-23T10:00:00Z',NULL),"
            "('3','2026-09-23T10:00:00Z','999'),('4',NULL,'2');"
        )
        rows = conn.execute(_event_object_relations_sql(blueprint)).fetchall()
    assert rows == [
        ("1", "Context:2", "Context", "context"),
        ("3", "Context:999", "Context", "context"),
    ]


def test_binary_attribute_encoding_is_lossless_and_preserves_other_values():
    with sqlite3.connect(":memory:") as conn:
        conn.execute("CREATE TABLE attributes(value)")
        conn.executemany(
            "INSERT INTO attributes VALUES (?)",
            [(b"\x00\xff\x80",), (b"",), (None,), ("text",), (123,)],
        )
        rows = conn.execute(
            "SELECT " + _attribute_text("attributes.value") + " FROM attributes"
        ).fetchall()
    assert rows == [("0x00ff80",), ("0x",), (None,), ("text",), (123,)]
