from __future__ import annotations

import csv
import json
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

from app.domain.models import JsonValue
from app.ocel.models import IntermediateEvent, IntermediateTables, OCELLog
from app.validation.timestamps import parse_timestamp

DEFAULT_OBJECT_ATTRIBUTE_TIME = "1970-01-01 00:00:00"


class OCEL2ExportError(ValueError):
    def __init__(self, issues: list[str]) -> None:
        self.issues = issues
        super().__init__("; ".join(issues))


class OCELExportIOError(OCEL2ExportError):
    """Filesystem or SQLite failure with safe, actionable diagnostics."""

    def __init__(
        self,
        *,
        operation: str,
        path: Path,
        cause: OSError | sqlite3.Error,
    ) -> None:
        self.operation = operation
        self.path = path
        self.error_type = type(cause).__name__
        self.errno = getattr(cause, "errno", None)
        self.winerror = getattr(cause, "winerror", None)
        details = [
            f"OCEL export failed while attempting to {operation}",
            f"path={path}",
            f"error_type={self.error_type}",
        ]
        if self.errno is not None:
            details.append(f"errno={self.errno}")
        if self.winerror is not None:
            details.append(f"winerror={self.winerror}")
        details.append(f"error={cause}")
        super().__init__(["; ".join(details)])


class OCELExporter:
    """Writes internal inspection exports and official OCEL 2.0 SQLite."""

    def export_all(
        self,
        ocel_log: OCELLog,
        output_dir: Path | str,
        intermediate_tables: IntermediateTables | None = None,
    ) -> dict[str, Path]:
        output_path = Path(output_dir)
        try:
            output_path.mkdir(parents=True, exist_ok=True)

            json_path = output_path / "ocel.json"
            internal_json_path = output_path / "ocel_internal.json"
            snapshot_attributes_path = output_path / "snapshot_attributes.json"
            csv_dir = output_path / "csv"
            pm4py_placeholder = output_path / "pm4py_compatible_export_placeholder.md"

            self.export_json(ocel_log, json_path)
            self.export_json(ocel_log, internal_json_path)
            self.export_csv_folder(ocel_log, csv_dir)
            snapshot_attributes_path.write_text(
                json.dumps(ocel_log.metadata.get("snapshot_attributes", []), indent=2),
                encoding="utf-8",
            )
            self.write_pm4py_placeholder(pm4py_placeholder)

            paths = {
                "ocel_directory": output_path,
                "ocel_json": json_path,
                "ocel_internal_json": internal_json_path,
                "ocel_snapshot_attributes_json": snapshot_attributes_path,
                "ocel_csv_directory": csv_dir,
                "ocel_pm4py_placeholder": pm4py_placeholder,
            }
            if intermediate_tables is not None:
                paths["ocel2_sqlite"] = self.export_ocel2_sqlite(
                    intermediate_tables,
                    output_path / "ocel2.sqlite",
                )
            return paths
        except OCEL2ExportError:
            raise
        except (OSError, sqlite3.Error) as exc:
            raise OCELExportIOError(
                operation="write the export bundle",
                path=output_path,
                cause=exc,
            ) from exc

    def export_json(self, ocel_log: OCELLog, path: Path | str) -> Path:
        export_path = Path(path)
        export_path.parent.mkdir(parents=True, exist_ok=True)
        ocel_log.to_json_file(export_path)
        return export_path

    def export_csv_folder(self, ocel_log: OCELLog, output_dir: Path | str) -> Path:
        export_dir = Path(output_dir)
        export_dir.mkdir(parents=True, exist_ok=True)

        _write_csv(
            export_dir / "events.csv",
            ["event_id", "activity", "timestamp", "attributes"],
            [
                {
                    "event_id": event.event_id,
                    "activity": event.activity,
                    "timestamp": event.timestamp,
                    "attributes": _json_cell(event.attributes),
                }
                for event in ocel_log.events
            ],
        )
        _write_csv(
            export_dir / "objects.csv",
            ["object_id", "object_type", "attributes"],
            [
                {
                    "object_id": object_row.object_id,
                    "object_type": object_row.object_type,
                    "attributes": _json_cell(object_row.attributes),
                }
                for object_row in ocel_log.objects
            ],
        )
        _write_csv(
            export_dir / "event_object_relations.csv",
            ["event_id", "object_id", "qualifier"],
            [
                relation.model_dump(mode="json")
                for relation in ocel_log.event_object_relations
            ],
        )
        _write_csv(
            export_dir / "object_object_relations.csv",
            ["object_id_1", "object_id_2", "qualifier"],
            [
                relation.model_dump(mode="json")
                for relation in ocel_log.object_object_relations
            ],
        )
        return export_dir

    def write_pm4py_placeholder(self, path: Path | str) -> Path:
        export_path = Path(path)
        export_path.parent.mkdir(parents=True, exist_ok=True)
        export_path.write_text(
            "# PM4Py-compatible OCEL export placeholder\n\n"
            "This research prototype writes an internal JSON/CSV export for "
            "inspection and an official OCEL 2.0 SQLite export at "
            "`ocel2.sqlite`. Use the SQLite file for standards-oriented tool "
            "import. The internal JSON is not an official OCEL interchange file.\n",
            encoding="utf-8",
        )
        return export_path

    def export_ocel2_sqlite(
        self,
        intermediate_tables: IntermediateTables,
        path: Path | str,
    ) -> Path:
        issues = validate_ocel2_export_input(intermediate_tables)
        if issues:
            raise OCEL2ExportError(issues)

        export_path = Path(path)
        try:
            export_path.parent.mkdir(parents=True, exist_ok=True)
            if export_path.exists():
                export_path.unlink()
        except OSError as exc:
            raise OCELExportIOError(
                operation="prepare the OCEL 2.0 SQLite destination",
                path=export_path,
                cause=exc,
            ) from exc

        event_type_by_id = _event_type_by_id(intermediate_tables)
        event_type_map = _mapped_type_names(event_type_by_id.values())
        object_type_map = _mapped_type_names(
            object_row.object_type for object_row in intermediate_tables.objects
        )
        event_attribute_maps = _attribute_maps_by_event_type(
            intermediate_tables,
            event_type_by_id,
        )
        object_attribute_maps = _attribute_maps_by_object_type(intermediate_tables)

        connection: sqlite3.Connection | None = None
        try:
            connection = sqlite3.connect(export_path)
            try:
                connection.execute("PRAGMA foreign_keys = ON")
                _create_core_tables(connection)
                _insert_core_rows(
                    connection,
                    intermediate_tables,
                    event_type_by_id,
                    event_type_map,
                    object_type_map,
                )
                _create_and_insert_event_type_tables(
                    connection,
                    intermediate_tables,
                    event_type_by_id,
                    event_type_map,
                    event_attribute_maps,
                )
                _create_and_insert_object_type_tables(
                    connection,
                    intermediate_tables,
                    object_type_map,
                    object_attribute_maps,
                )
                foreign_key_violations = connection.execute(
                    "PRAGMA foreign_key_check"
                ).fetchall()
                if foreign_key_violations:
                    raise sqlite3.IntegrityError(
                        "foreign_key_check reported "
                        f"{len(foreign_key_violations)} violation(s)"
                    )
                connection.execute("PRAGMA optimize")
                connection.commit()
            finally:
                connection.close()
        except (OSError, sqlite3.Error) as exc:
            raise OCELExportIOError(
                operation="create the OCEL 2.0 SQLite database",
                path=export_path,
                cause=exc,
            ) from exc
        return export_path


def validate_ocel2_export_input(tables: IntermediateTables) -> list[str]:
    from app.ocel.builder import validate_intermediate_tables

    issues = validate_intermediate_tables(tables)
    event_ids = {event.event_id for event in tables.events}
    object_ids = {object_row.object_id for object_row in tables.objects}
    object_keys = {
        (object_row.object_type, object_row.object_id) for object_row in tables.objects
    }

    for relation in tables.event_object_relations:
        if relation.event_id not in event_ids:
            issues.append(
                "OCEL 2.0 export relation references unknown event ID: "
                f"{relation.event_id}"
            )
        if relation.object_id not in object_ids:
            issues.append(
                "OCEL 2.0 export relation references unknown object ID: "
                f"{relation.object_id}"
            )

    for relation in tables.object_object_relations:
        if relation.object_id_1 not in object_ids:
            issues.append(
                "OCEL 2.0 export object-object relation references unknown "
                f"source object ID: {relation.object_id_1}"
            )
        if relation.object_id_2 not in object_ids:
            issues.append(
                "OCEL 2.0 export object-object relation references unknown "
                f"target object ID: {relation.object_id_2}"
            )

    for attribute in tables.event_attributes:
        if attribute.event_id not in event_ids:
            issues.append(
                "OCEL 2.0 export event attribute references unknown event ID: "
                f"{attribute.event_id}"
            )

    for attribute in tables.object_attributes:
        if attribute.object_id not in object_ids:
            issues.append(
                "OCEL 2.0 export object attribute references unknown object ID: "
                f"{attribute.object_id}"
            )
        if (
            attribute.object_type is not None
            and (attribute.object_type, attribute.object_id) not in object_keys
        ):
            issues.append(
                "OCEL 2.0 export object attribute references unknown object key: "
                f"{attribute.object_type}:{attribute.object_id}"
            )
    from app.ocel.builder import validate_intermediate_tables

    issues.extend(validate_intermediate_tables(tables))
    return issues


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


def _insert_core_rows(
    connection: sqlite3.Connection,
    tables: IntermediateTables,
    event_type_by_id: dict[str, str],
    event_type_map: dict[str, str],
    object_type_map: dict[str, str],
) -> None:
    connection.executemany(
        "INSERT INTO event_map_type (ocel_type, ocel_type_map) VALUES (?, ?)",
        sorted(event_type_map.items()),
    )
    connection.executemany(
        "INSERT INTO object_map_type (ocel_type, ocel_type_map) VALUES (?, ?)",
        sorted(object_type_map.items()),
    )
    connection.executemany(
        'INSERT INTO "event" (ocel_id, ocel_type) VALUES (?, ?)',
        [
            (event.event_id, event_type_by_id[event.event_id])
            for event in sorted(tables.events, key=lambda item: item.event_id)
        ],
    )
    connection.executemany(
        'INSERT INTO "object" (ocel_id, ocel_type) VALUES (?, ?)',
        [
            (object_row.object_id, object_row.object_type)
            for object_row in sorted(
                tables.objects,
                key=lambda item: (item.object_type, item.object_id),
            )
        ],
    )
    connection.executemany(
        "INSERT INTO event_object "
        "(ocel_event_id, ocel_object_id, ocel_qualifier) VALUES (?, ?, ?)",
        [
            (relation.event_id, relation.object_id, relation.qualifier)
            for relation in sorted(
                tables.event_object_relations,
                key=lambda item: (item.event_id, item.object_id, item.qualifier or ""),
            )
        ],
    )
    connection.executemany(
        "INSERT INTO object_object "
        "(ocel_source_id, ocel_target_id, ocel_qualifier) VALUES (?, ?, ?)",
        [
            (relation.object_id_1, relation.object_id_2, relation.qualifier)
            for relation in sorted(
                tables.object_object_relations,
                key=lambda item: (
                    item.object_id_1,
                    item.object_id_2,
                    item.qualifier or "",
                ),
            )
        ],
    )


def _create_and_insert_event_type_tables(
    connection: sqlite3.Connection,
    tables: IntermediateTables,
    event_type_by_id: dict[str, str],
    event_type_map: dict[str, str],
    event_attribute_maps: dict[str, dict[str, str]],
) -> None:
    event_attributes = _event_attributes_by_id(tables)
    events_by_type: defaultdict[str, list[object]] = defaultdict(list)
    for event in tables.events:
        events_by_type[event_type_by_id[event.event_id]].append(event)

    for event_type in sorted(event_type_map):
        attr_map = event_attribute_maps[event_type]
        columns = [
            'ocel_id TEXT PRIMARY KEY REFERENCES "event"(ocel_id)',
            "ocel_time TIMESTAMP NOT NULL",
        ]
        columns.extend(
            f"{_quote_identifier(column)} "
            + _sqlite_attribute_type(
                [
                    event_attributes[e.event_id].get(name)
                    for e in events_by_type[event_type]
                ]
            )
            for name, column in attr_map.items()
        )
        table_name = f"event_{event_type_map[event_type]}"
        connection.execute(
            f"CREATE TABLE {_quote_identifier(table_name)} ({', '.join(columns)})"
        )
        insert_columns = ["ocel_id", "ocel_time", *attr_map.values()]
        placeholders = ", ".join("?" for _ in insert_columns)
        connection.executemany(
            f"INSERT INTO {_quote_identifier(table_name)} "
            f"({', '.join(_quote_identifier(column) for column in insert_columns)}) "
            f"VALUES ({placeholders})",
            [
                (
                    event.event_id,
                    event.timestamp,
                    *[
                        _sqlite_value(
                            event_attributes[event.event_id].get(attribute_name)
                        )
                        for attribute_name in attr_map
                    ],
                )
                for event in sorted(
                    events_by_type[event_type],
                    key=lambda item: item.event_id,
                )
            ],
        )


def _create_and_insert_object_type_tables(
    connection: sqlite3.Connection,
    tables: IntermediateTables,
    object_type_map: dict[str, str],
    object_attribute_maps: dict[str, dict[str, str]],
) -> None:
    objects_by_type = defaultdict(list)
    object_type_by_id = {}
    for obj in tables.objects:
        objects_by_type[obj.object_type].append(obj)
        object_type_by_id[obj.object_id] = obj.object_type
    # Index each attribute once. Scanning every attribute for every object is
    # quadratic for large, record-shaped object types with one value per row.
    initial_by_key = defaultdict(dict)
    values_by_type = defaultdict(lambda: defaultdict(list))
    changes_by_type = defaultdict(list)
    for attr in tables.object_attributes:
        if attr.temporal_kind == "snapshot":
            continue
        object_type = attr.object_type or object_type_by_id[attr.object_id]
        if attr.temporal_kind in {"static", "initial"}:
            initial_by_key[(attr.object_type, attr.object_id)][attr.attribute_name] = (
                attr.attribute_value
            )
        elif attr.temporal_kind == "change":
            changes_by_type[object_type].append(attr)
            values_by_type[object_type][attr.attribute_name].append(attr.attribute_value)

    initial_by_id = {}
    for obj in tables.objects:
        # Match OCELBuilder: embedded baseline, typed values, then untyped values.
        baseline = {
            **obj.attributes,
            **initial_by_key[(obj.object_type, obj.object_id)],
            **initial_by_key[(None, obj.object_id)],
        }
        initial_by_id[obj.object_id] = baseline
        for name, value in baseline.items():
            values_by_type[obj.object_type][name].append(value)

    for object_type, mapped in sorted(object_type_map.items()):
        attr_map = object_attribute_maps[object_type]
        objects = objects_by_type[object_type]
        columns = [
            'ocel_id TEXT NOT NULL REFERENCES "object"(ocel_id)',
            "ocel_time TIMESTAMP NOT NULL",
            "ocel_changed_field TEXT",
        ]
        columns += [
            f"{_quote_identifier(column)} "
            + _sqlite_attribute_type(values_by_type[object_type][name])
            for name, column in attr_map.items()
        ]
        table = _quote_identifier(f"object_{mapped}")
        connection.execute(f"CREATE TABLE {table} ({', '.join(columns)})")
        names = ["ocel_id", "ocel_time", "ocel_changed_field", *attr_map.values()]
        insert = (
            f"INSERT INTO {table} "
            f"({', '.join(_quote_identifier(n) for n in names)}) "
            f"VALUES ({', '.join('?' for _ in names)})"
        )
        connection.executemany(
            insert,
            (
                (
                    obj.object_id,
                    DEFAULT_OBJECT_ATTRIBUTE_TIME,
                    None,
                    *[
                        _sqlite_value(initial_by_id.get(obj.object_id, {}).get(n))
                        for n in attr_map
                    ],
                )
                for obj in sorted(objects, key=lambda o: o.object_id)
            ),
        )
        seen = {}
        for attr in changes_by_type[object_type]:
            time = parse_timestamp(attr.attribute_time).isoformat()
            key = (attr.object_id, time, attr.attribute_name)
            if key in seen:
                if seen[key] != attr.attribute_value:
                    raise OCEL2ExportError(
                        ["Conflicting simultaneous attribute changes."]
                    )
                continue
            seen[key] = attr.attribute_value
            connection.execute(
                insert,
                [
                    attr.object_id,
                    time,
                    attr_map[attr.attribute_name],
                    *[
                        _sqlite_value(attr.attribute_value)
                        if n == attr.attribute_name
                        else None
                        for n in attr_map
                    ],
                ],
            )


def _sqlite_attribute_type(values) -> str:
    kinds = {type(v) for v in values if v is not None}
    if not kinds or kinds == {str}:
        return "TEXT"
    if kinds == {bool}:
        return "BOOLEAN"
    if kinds <= {int, bool}:
        return "INTEGER"
    if kinds <= {int, float, bool}:
        return "REAL"
    raise OCEL2ExportError(
        ["Conflicting or unsupported attribute types; explicit conversion required."]
    )


def _sqlite_value(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise OCEL2ExportError(
        ["Non-scalar attribute requires an explicit serialization mapping."]
    )


def _write_csv(
    path: Path,
    fieldnames: list[str],
    rows: list[dict[str, object]],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _json_cell(value: object) -> str:
    return json.dumps(value, sort_keys=True)


def _event_type_by_id(tables: IntermediateTables) -> dict[str, str]:
    return {event.event_id: _event_type(event) for event in tables.events}


def _event_type(event: IntermediateEvent) -> str:
    # OCEL activity must preserve the materialized label, including opaque codes.
    # attributes.event_type records the blueprint mapping, not a replacement label.
    return str(event.activity)


def _mapped_type_names(values: object) -> dict[str, str]:
    unique_values = sorted({str(value) for value in values})
    used_names: set[str] = set()
    mapped: dict[str, str] = {}
    for value in unique_values:
        base_name = _safe_type_name(value)
        name = base_name
        suffix = 2
        while name in used_names:
            name = f"{base_name}_{suffix}"
            suffix += 1
        used_names.add(name)
        mapped[value] = name
    return mapped


def _safe_type_name(value: str) -> str:
    parts = re.findall(r"[A-Za-z0-9]+", value)
    if not parts:
        return "Type"
    name = "".join(part[:1].upper() + part[1:] for part in parts)
    if not name[0].isalpha():
        name = f"Type{name}"
    return name


def _attribute_maps_by_event_type(
    tables: IntermediateTables,
    event_type_by_id: dict[str, str],
) -> dict[str, dict[str, str]]:
    attributes_by_type: defaultdict[str, set[str]] = defaultdict(set)
    for event in tables.events:
        attributes_by_type[event_type_by_id[event.event_id]].update(event.attributes)
    for attribute in tables.event_attributes:
        attributes_by_type[event_type_by_id[attribute.event_id]].add(
            attribute.attribute_name
        )
    return {
        event_type: _safe_attribute_names(attribute_names)
        for event_type, attribute_names in attributes_by_type.items()
    } | {
        event_type: {}
        for event_type in set(event_type_by_id.values()) - set(attributes_by_type)
    }


def _attribute_maps_by_object_type(
    tables: IntermediateTables,
) -> dict[str, dict[str, str]]:
    object_type_by_id = {
        object_row.object_id: object_row.object_type for object_row in tables.objects
    }
    attributes_by_type: defaultdict[str, set[str]] = defaultdict(set)
    for obj in tables.objects:
        attributes_by_type[obj.object_type].update(obj.attributes)
    for attribute in tables.object_attributes:
        if attribute.temporal_kind == "snapshot":
            continue
        object_type = attribute.object_type or object_type_by_id[attribute.object_id]
        attributes_by_type[object_type].add(attribute.attribute_name)
    return {
        object_type: _safe_attribute_names(attribute_names)
        for object_type, attribute_names in attributes_by_type.items()
    } | {
        object_type: {}
        for object_type in set(object_type_by_id.values()) - set(attributes_by_type)
    }


def _safe_attribute_names(attribute_names: set[str]) -> dict[str, str]:
    reserved_names = {"ocel_id", "ocel_time", "ocel_changed_field"}
    used_names = set(reserved_names)
    mapped: dict[str, str] = {}
    for attribute_name in sorted(attribute_names):
        base_name = _safe_column_name(attribute_name)
        name = base_name
        suffix = 2
        while name in used_names:
            name = f"{base_name}_{suffix}"
            suffix += 1
        used_names.add(name)
        mapped[attribute_name] = name
    return mapped


def _safe_column_name(value: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_]+", "_", value).strip("_").lower()
    if not name:
        name = "attribute"
    if not re.match(r"[A-Za-z_]", name):
        name = f"attribute_{name}"
    return name


def _event_attributes_by_id(
    tables: IntermediateTables,
) -> defaultdict[str, dict[str, JsonValue]]:
    attributes: defaultdict[str, dict[str, JsonValue]] = defaultdict(dict)
    for event in tables.events:
        attributes[event.event_id].update(event.attributes)
    for attribute in tables.event_attributes:
        attributes[attribute.event_id][attribute.attribute_name] = (
            attribute.attribute_value
        )
    return attributes


def _object_attributes_by_key(
    tables: IntermediateTables,
) -> defaultdict[tuple[str | None, str], dict[str, JsonValue]]:
    attributes: defaultdict[tuple[str | None, str], dict[str, JsonValue]] = defaultdict(
        dict
    )
    for attribute in tables.object_attributes:
        attributes[(attribute.object_type, attribute.object_id)][
            attribute.attribute_name
        ] = attribute.attribute_value
    return attributes


def _text_value(value: JsonValue) -> str | None:
    if value is None:
        return None
    return str(value)


def _quote_identifier(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'
