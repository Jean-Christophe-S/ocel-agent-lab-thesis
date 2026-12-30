"""Physical SQL factoring must preserve source values, rows and event scope."""

import sqlite3
from collections import Counter

import pytest
from sqlglot import exp, parse_one

from app.agents.sql_generation import _event_attributes_sql
from app.domain.models import (
    AttributeMapping,
    ColumnInfo,
    EventMapping,
    ExtractionBlueprint,
    JoinPath,
    JoinStep,
    SchemaContext,
    TableInfo,
)
from app.domain.source_identity import source_key_expression
from app.validation.sql_execution import _read_only_query


def _blueprint(*, attributes=14, source="observations"):
    event = EventMapping(
        event_type="Observed",
        activity_label="Observed",
        source_table=source,
        event_id_expression=(
            "'observed:' || " + source_key_expression(source, ["id", "clock_id"])
        ),
        timestamp_expression=(
            f"(SELECT clock.elapsed FROM clock WHERE clock.id={source}.clock_id)"
        ),
        where_condition=f"{source}.id <= 3",
    )
    return ExtractionBlueprint(
        target_process="Observed measurements",
        extraction_scope="Recorded rows only",
        object_mappings=[],
        event_mappings=[event],
        event_to_object_mappings=[],
        object_to_object_mappings=[],
        attribute_mappings=[
            AttributeMapping(
                target_scope="event",
                target_type=event.event_type,
                attribute_name=f"measurement_{index}",
                source_expression=f"{source}."
                + ["amount", "quantity", "code", "opaque"][index % 4],
            )
            for index in range(attributes)
        ],
        join_paths=[],
        filters=[],
        assumptions=[],
        uncertainties=[],
    )


def _legacy_query(blueprint):
    # An independent pre-factoring query is the executable equivalence oracle;
    # the assertions below additionally check native types and selected rows.
    event = blueprint.event_mappings[0]
    return " UNION ALL ".join(
        f"SELECT CAST({event.event_id_expression} AS TEXT), "
        f"'{attr.attribute_name}', "
        f"CASE WHEN typeof({attr.source_expression})='blob' "
        f"THEN '0x' || lower(hex({attr.source_expression})) "
        f"ELSE {attr.source_expression} END "
        f"FROM {event.source_table} "
        f"WHERE ({event.where_condition}) AND {event.timestamp_expression} IS NOT NULL"
        for attr in blueprint.attribute_mappings
    )


def _database(source="observations"):
    db = sqlite3.connect(":memory:")
    db.executescript(f"""
        CREATE TABLE clock(id INTEGER PRIMARY KEY, elapsed REAL);
        INSERT INTO clock VALUES (1,0), (2,1.5);
        CREATE TABLE {source}(id INTEGER, clock_id INTEGER, amount REAL,
            quantity INTEGER, code TEXT, opaque BLOB);
        INSERT INTO {source} VALUES
            (1,1,0.5,0,'first',X'ff00'),
            (2,2,NULL,2,'second',NULL),
            (2,2,NULL,2,'second',NULL),
            (3,99,99,99,'missing-clock',X'01'),
            (4,1,100,100,'outside-filter',X'02');
    """)
    return db


def test_factoring_keeps_native_values_nulls_multiplicity_and_scalar_clock_scope():
    blueprint = _blueprint()
    sql = _event_attributes_sql(blueprint)
    assert _read_only_query(sql).startswith("SELECT")
    tree = parse_one(sql, read="sqlite")
    assert len(list(tree.find_all(exp.CTE))) == 1
    assert len([node for node in tree.walk() if not isinstance(node, exp.Paren)]) < 1000
    legacy_tree = parse_one(_legacy_query(blueprint), read="sqlite")
    assert (
        len([node for node in legacy_tree.walk() if not isinstance(node, exp.Paren)])
        > 2000
    )
    with _database() as db:
        rows = db.execute(sql).fetchall()
        original_rows = db.execute(_legacy_query(blueprint)).fetchall()
    assert Counter(rows) == Counter(original_rows)
    assert len(rows) == 3 * len(blueprint.attribute_mappings)
    assert len({row[0] for row in rows}) == 2  # No DISTINCT hides repeated source rows.
    assert {row[2] for row in rows if row[1] == "measurement_0"} == {None, 0.5}
    assert {row[2] for row in rows if row[1] == "measurement_1"} == {0, 2}
    assert {row[2] for row in rows if row[1] == "measurement_2"} == {"first", "second"}
    assert {row[2] for row in rows if row[1] == "measurement_3"} == {"0xff00", None}
    assert all(
        row[2] not in {99, 100, "missing-clock", "outside-filter"} for row in rows
    )


def test_different_join_contexts_keep_their_original_fanout():
    blueprint = _blueprint(attributes=6)
    blueprint.join_paths = [
        JoinPath(
            name="tags",
            base_table="observations",
            joins=[
                JoinStep(
                    table="tags",
                    condition="tags.owner_id=observations.id",
                    join_type="left",
                )
            ],
        )
    ]
    for attribute in blueprint.attribute_mappings[3:]:
        attribute.source_expression = "tags.tag"
    sql = _event_attributes_sql(blueprint)
    assert len(list(parse_one(sql, read="sqlite").find_all(exp.CTE))) == 2
    with _database() as db:
        db.executescript("""
            CREATE TABLE tags(owner_id INTEGER, tag TEXT);
            INSERT INTO tags VALUES (1,'a'),(1,'b');
        """)
        rows = db.execute(sql).fetchall()
    count = Counter(row[1] for row in rows)
    assert all(count[f"measurement_{index}"] == 3 for index in range(3))
    assert all(count[f"measurement_{index}"] == 4 for index in range(3, 6))
    assert {row[2] for row in rows if row[1] == "measurement_3"} == {"a", "b", None}


def test_generated_context_alias_does_not_shadow_real_source_tables():
    source = "__ocel_attribute_rows_0001"
    blueprint = _blueprint(attributes=3, source=source)
    schema = SchemaContext(
        tables=[
            TableInfo(
                name=source,
                columns=[ColumnInfo(name="id", data_type="INTEGER")],
            )
        ]
    )
    sql = _event_attributes_sql(blueprint, schema_context=schema)
    assert "__ocel_attribute_rows_0002 AS" in sql
    with _database(source=source) as db:
        assert len(db.execute(sql).fetchall()) == 9


@pytest.mark.parametrize("attributes", [0, 1, 2])
def test_small_attribute_groups_keep_simple_selects(attributes):
    blueprint = _blueprint(attributes=attributes)
    sql = _event_attributes_sql(blueprint)
    assert not list(parse_one(sql, read="sqlite").find_all(exp.CTE))


def test_many_event_groups_retain_all_attributes_with_bounded_context_count():
    blueprint = _blueprint(attributes=3)
    event = blueprint.event_mappings[0]
    attributes = list(blueprint.attribute_mappings)
    for index in range(1, 6):
        name = f"Observed {index}"
        blueprint.event_mappings.append(
            event.model_copy(
                update={
                    "event_type": name,
                    "activity_label": name,
                    "event_id_expression": f"'event-{index}:' || observations.id",
                }
            )
        )
        blueprint.attribute_mappings.extend(
            attr.model_copy(update={"target_type": name}) for attr in attributes
        )
    sql = _event_attributes_sql(blueprint)
    assert len(list(parse_one(sql, read="sqlite").find_all(exp.CTE))) == 3
    with _database() as db:
        assert len(db.execute(sql).fetchall()) == 6 * 3 * 3
