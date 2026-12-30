"""Independent normalized-facts-to-OCEL 2.0 SQLite construction.

This module intentionally uses only the Python standard library while building
the reference database.  It does not import the production workflow, agents,
repair code, intermediate-table builder, or OCEL exporter.  PM4Py is imported
only by the independent conformance/import functions.
"""

from __future__ import annotations

import csv
import math
import re
import sqlite3
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

FACT_FILES = {
    "objects": "objects.csv",
    "events": "events.csv",
    "e2o": "e2o.csv",
    "o2o": "o2o.csv",
    "event_attributes": "event_attributes.csv",
    "object_attributes": "object_attributes.csv",
}


def load_facts(facts_dir: Path) -> dict[str, list[dict[str, str]]]:
    return {
        category: _read_csv(facts_dir / filename)
        for category, filename in FACT_FILES.items()
    }


def build_reference_ocel(facts_dir: Path, output_path: Path) -> Path:
    """Build an OCEL 2.0 SQLite file directly from normalized CSV facts."""

    facts = load_facts(facts_dir)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()

    event_type_by_id = {
        row["event_id"]: row["event_type"] for row in facts["events"]
    }
    object_type_by_id = {
        row["object_id"]: row["object_type"] for row in facts["objects"]
    }
    event_type_map = {
        event_type: _type_table_suffix(event_type)
        for event_type in sorted(set(event_type_by_id.values()))
    }
    object_type_map = {
        object_type: _type_table_suffix(object_type)
        for object_type in sorted(set(object_type_by_id.values()))
    }

    with sqlite3.connect(output_path) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        _create_core_tables(connection)
        connection.executemany(
            "INSERT INTO event_map_type VALUES (?, ?)",
            sorted(event_type_map.items()),
        )
        connection.executemany(
            "INSERT INTO object_map_type VALUES (?, ?)",
            sorted(object_type_map.items()),
        )
        connection.executemany(
            'INSERT INTO "event" VALUES (?, ?)',
            sorted(event_type_by_id.items()),
        )
        connection.executemany(
            'INSERT INTO "object" VALUES (?, ?)',
            sorted(object_type_by_id.items()),
        )
        connection.executemany(
            "INSERT INTO event_object VALUES (?, ?, ?)",
            [
                (row["event_id"], row["object_id"], row["qualifier"])
                for row in facts["e2o"]
            ],
        )
        connection.executemany(
            "INSERT INTO object_object VALUES (?, ?, ?)",
            [
                (
                    row["source_object_id"],
                    row["target_object_id"],
                    row["qualifier"],
                )
                for row in facts["o2o"]
            ],
        )
        _create_event_type_tables(
            connection,
            facts,
            event_type_by_id,
            event_type_map,
        )
        _create_object_type_tables(
            connection,
            facts,
            object_type_by_id,
            object_type_map,
        )
        connection.execute("PRAGMA optimize")
    return output_path


def pm4py_conformance(path: Path) -> dict[str, Any]:
    """Validate and import the reference with the pinned independent library."""

    import pm4py
    from pm4py.objects.ocel.validation import ocel20_rel_validation

    satisfied, unsatisfied = ocel20_rel_validation.apply(str(path))
    ocel = pm4py.read_ocel2_sqlite(str(path))
    return {
        "library": "pm4py",
        "version": pm4py.__version__,
        "function": "pm4py.read_ocel2_sqlite",
        "relational_constraints_satisfied": len(satisfied),
        "relational_constraints_unsatisfied": sorted(unsatisfied),
        "imported_counts": {
            "objects": len(ocel.objects),
            "events": len(ocel.events),
            "e2o": len(ocel.relations),
            "o2o": 0 if ocel.o2o is None else len(ocel.o2o),
        },
        "passed": not unsatisfied,
    }


def import_facts_with_pm4py(path: Path) -> dict[str, list[dict[str, str]]]:
    """Normalize an independent PM4Py import back to benchmark fact rows."""

    import pm4py

    ocel = pm4py.read_ocel2_sqlite(str(path))
    events = []
    event_attributes = []
    for row in ocel.events.to_dict("records"):
        event_id = str(row["ocel:eid"])
        event_type = str(row["ocel:activity"])
        events.append(
            {
                "event_id": event_id,
                "event_type": event_type,
                "timestamp": _canonical_timestamp(row["ocel:timestamp"]),
            }
        )
        for name, value in row.items():
            if name in {"ocel:eid", "ocel:activity", "ocel:timestamp"}:
                continue
            if _is_missing(value):
                continue
            event_attributes.append(
                {
                    "event_id": event_id,
                    "event_type": event_type,
                    "attribute_name": str(name),
                    "attribute_value": str(value),
                }
            )

    objects = []
    object_attributes = []
    for row in ocel.objects.to_dict("records"):
        object_id = str(row["ocel:oid"])
        object_type = str(row["ocel:type"])
        objects.append({"object_id": object_id, "object_type": object_type})
        for name, value in row.items():
            if name in {"ocel:oid", "ocel:type"} or _is_missing(value):
                continue
            object_attributes.append(
                {
                    "object_id": object_id,
                    "object_type": object_type,
                    "attribute_name": str(name),
                    "attribute_value": str(value),
                }
            )

    e2o = [
        {
            "event_id": str(row["ocel:eid"]),
            "object_id": str(row["ocel:oid"]),
            "qualifier": str(row["ocel:qualifier"]),
        }
        for row in ocel.relations.to_dict("records")
    ]
    o2o = []
    if ocel.o2o is not None:
        o2o = [
            {
                "source_object_id": str(row["ocel:oid"]),
                "target_object_id": str(row["ocel:oid_2"]),
                "qualifier": str(row["ocel:qualifier"]),
            }
            for row in ocel.o2o.to_dict("records")
        ]
    return {
        "objects": _sorted_rows(objects),
        "events": _sorted_rows(events),
        "e2o": _sorted_rows(e2o),
        "o2o": _sorted_rows(o2o),
        "event_attributes": _sorted_rows(event_attributes),
        "object_attributes": _sorted_rows(object_attributes),
    }


def _create_core_tables(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE event_map_type (
            ocel_type TEXT PRIMARY KEY,
            ocel_type_map TEXT NOT NULL UNIQUE
        );
        CREATE TABLE object_map_type (
            ocel_type TEXT PRIMARY KEY,
            ocel_type_map TEXT NOT NULL UNIQUE
        );
        CREATE TABLE event (
            ocel_id TEXT PRIMARY KEY,
            ocel_type TEXT NOT NULL REFERENCES event_map_type(ocel_type)
        );
        CREATE TABLE object (
            ocel_id TEXT PRIMARY KEY,
            ocel_type TEXT NOT NULL REFERENCES object_map_type(ocel_type)
        );
        CREATE TABLE event_object (
            ocel_event_id TEXT NOT NULL REFERENCES event(ocel_id),
            ocel_object_id TEXT NOT NULL REFERENCES object(ocel_id),
            ocel_qualifier TEXT NOT NULL,
            PRIMARY KEY (ocel_event_id, ocel_object_id, ocel_qualifier)
        );
        CREATE TABLE object_object (
            ocel_source_id TEXT NOT NULL REFERENCES object(ocel_id),
            ocel_target_id TEXT NOT NULL REFERENCES object(ocel_id),
            ocel_qualifier TEXT NOT NULL,
            PRIMARY KEY (ocel_source_id, ocel_target_id, ocel_qualifier)
        );
        """
    )


def _create_event_type_tables(
    connection: sqlite3.Connection,
    facts: dict[str, list[dict[str, str]]],
    event_type_by_id: dict[str, str],
    event_type_map: dict[str, str],
) -> None:
    attributes: dict[str, dict[str, str]] = defaultdict(dict)
    names_by_type: dict[str, set[str]] = defaultdict(set)
    for row in facts["event_attributes"]:
        attributes[row["event_id"]][row["attribute_name"]] = row["attribute_value"]
        names_by_type[row["event_type"]].add(row["attribute_name"])
    events_by_type: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in facts["events"]:
        events_by_type[row["event_type"]].append(row)

    for event_type, suffix in sorted(event_type_map.items()):
        attribute_names = sorted(names_by_type[event_type])
        columns = [
            "ocel_id TEXT PRIMARY KEY REFERENCES event(ocel_id)",
            "ocel_time TIMESTAMP NOT NULL",
            *[f"{_quote(name)} TEXT" for name in attribute_names],
        ]
        table_name = f"event_{suffix}"
        connection.execute(
            f"CREATE TABLE {_quote(table_name)} ({', '.join(columns)})"
        )
        insert_columns = ["ocel_id", "ocel_time", *attribute_names]
        placeholders = ", ".join("?" for _ in insert_columns)
        connection.executemany(
            f"INSERT INTO {_quote(table_name)} "
            f"({', '.join(_quote(name) for name in insert_columns)}) "
            f"VALUES ({placeholders})",
            [
                (
                    row["event_id"],
                    row["timestamp"],
                    *[
                        attributes[row["event_id"]].get(name)
                        for name in attribute_names
                    ],
                )
                for row in events_by_type[event_type]
            ],
        )


def _create_object_type_tables(
    connection: sqlite3.Connection,
    facts: dict[str, list[dict[str, str]]],
    object_type_by_id: dict[str, str],
    object_type_map: dict[str, str],
) -> None:
    del object_type_by_id
    attributes: dict[str, dict[str, str]] = defaultdict(dict)
    names_by_type: dict[str, set[str]] = defaultdict(set)
    for row in facts["object_attributes"]:
        attributes[row["object_id"]][row["attribute_name"]] = row["attribute_value"]
        names_by_type[row["object_type"]].add(row["attribute_name"])
    objects_by_type: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in facts["objects"]:
        objects_by_type[row["object_type"]].append(row)

    for object_type, suffix in sorted(object_type_map.items()):
        attribute_names = sorted(names_by_type[object_type])
        columns = [
            "ocel_id TEXT PRIMARY KEY REFERENCES object(ocel_id)",
            "ocel_time TIMESTAMP NOT NULL",
            "ocel_changed_field TEXT",
            *[f"{_quote(name)} TEXT" for name in attribute_names],
        ]
        table_name = f"object_{suffix}"
        connection.execute(
            f"CREATE TABLE {_quote(table_name)} ({', '.join(columns)})"
        )
        insert_columns = [
            "ocel_id",
            "ocel_time",
            "ocel_changed_field",
            *attribute_names,
        ]
        placeholders = ", ".join("?" for _ in insert_columns)
        connection.executemany(
            f"INSERT INTO {_quote(table_name)} "
            f"({', '.join(_quote(name) for name in insert_columns)}) "
            f"VALUES ({placeholders})",
            [
                (
                    row["object_id"],
                    "1970-01-01 00:00:00",
                    None,
                    *[
                        attributes[row["object_id"]].get(name)
                        for name in attribute_names
                    ],
                )
                for row in objects_by_type[object_type]
            ],
        )


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return _sorted_rows(list(csv.DictReader(handle)))


def _sorted_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return sorted(rows, key=lambda row: tuple(row[key] for key in sorted(row)))


def _type_table_suffix(value: str) -> str:
    suffix = re.sub(r"[^A-Za-z0-9]", "", value)
    if not suffix:
        raise ValueError(f"OCEL type has no usable table suffix: {value!r}")
    return suffix


def _quote(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _canonical_timestamp(value: Any) -> str:
    if hasattr(value, "to_pydatetime"):
        value = value.to_pydatetime()
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=UTC)
        return value.astimezone(UTC).isoformat().replace("+00:00", "Z")
    return str(value).replace("+00:00", "Z")


def _is_missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))
