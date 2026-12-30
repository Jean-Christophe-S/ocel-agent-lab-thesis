from __future__ import annotations

import json
from collections import defaultdict

from app.domain.models import JsonValue, SQLExecutionResult
from app.ocel.models import (
    IntermediateEvent,
    IntermediateEventAttribute,
    IntermediateEventObjectRelation,
    IntermediateObject,
    IntermediateObjectAttribute,
    IntermediateObjectObjectRelation,
    IntermediateTables,
    OCELAttributeChange,
    OCELEvent,
    OCELEventObjectRelation,
    OCELLog,
    OCELObject,
    OCELObjectObjectRelation,
)
from app.ocel.relation_identity import (
    e2o_occurrence_locator,
    o2o_occurrence_locator,
    reconcile_e2o_rows,
    reconcile_o2o_rows,
)
from app.validation.timestamps import parse_timestamp


class OCELConstructionError(ValueError):
    def __init__(self, issues: list[str]) -> None:
        self.issues = issues
        super().__init__("; ".join(issues))


class OCELBuilder:
    """Builds an OCEL-like log deterministically from intermediate tables."""

    def build_from_sql_execution_results(
        self,
        execution_results: list[SQLExecutionResult],
        metadata: dict[str, JsonValue] | None = None,
    ) -> OCELLog:
        intermediate_tables = intermediate_tables_from_sql_execution_results(
            execution_results,
            metadata=metadata,
        )
        return self.build(intermediate_tables)

    def build(self, intermediate_tables: IntermediateTables) -> OCELLog:
        issues = validate_intermediate_tables(intermediate_tables)
        if issues:
            raise OCELConstructionError(issues)

        event_attributes = _event_attributes_by_id(intermediate_tables)
        object_attributes = _object_attributes_by_key(intermediate_tables)
        changes_by_object = defaultdict(list)
        for attribute in intermediate_tables.object_attributes:
            if attribute.temporal_kind == "change":
                changes_by_object[(attribute.object_type, attribute.object_id)].append(
                    OCELAttributeChange(
                        attribute_name=attribute.attribute_name,
                        attribute_value=attribute.attribute_value,
                        timestamp=str(attribute.attribute_time),
                        source_evidence=attribute.source_evidence,
                    )
                )

        events = [
            OCELEvent(
                event_id=event.event_id,
                activity=str(event.activity),
                timestamp=str(event.timestamp),
                attributes={**event.attributes, **event_attributes[event.event_id]},
            )
            for event in intermediate_tables.events
        ]
        objects = [
            OCELObject(
                object_id=object_row.object_id,
                object_type=object_row.object_type,
                attribute_changes=[
                    *changes_by_object[(object_row.object_type, object_row.object_id)],
                    *changes_by_object[(None, object_row.object_id)],
                ],
                attributes={
                    **object_row.attributes,
                    **object_attributes[(object_row.object_type, object_row.object_id)],
                    **object_attributes[(None, object_row.object_id)],
                },
            )
            for object_row in intermediate_tables.objects
        ]

        return OCELLog(
            events=events,
            objects=objects,
            event_object_relations=[
                OCELEventObjectRelation(
                    event_id=relation.event_id,
                    object_id=relation.object_id,
                    qualifier=relation.qualifier,
                )
                for relation in intermediate_tables.event_object_relations
            ],
            object_object_relations=[
                OCELObjectObjectRelation(
                    object_id_1=relation.object_id_1,
                    object_id_2=relation.object_id_2,
                    qualifier=relation.qualifier,
                )
                for relation in intermediate_tables.object_object_relations
            ],
            metadata={
                **intermediate_tables.metadata,
                "snapshot_attributes": [
                    a.model_dump(mode="json")
                    for a in intermediate_tables.object_attributes
                    if a.temporal_kind == "snapshot"
                ],
                "event_count": len(events),
                "object_count": len(objects),
                "event_object_relation_count": len(
                    intermediate_tables.event_object_relations
                ),
                "object_object_relation_count": len(
                    intermediate_tables.object_object_relations
                ),
            },
        )


def validate_intermediate_tables(tables: IntermediateTables) -> list[str]:
    """Check only the scaffold invariants needed for deterministic export."""
    issues: list[str] = []
    e2o_audit = tables.metadata.get("qualified_e2o_reconciliation", {})
    if e2o_audit.get("conflicting_fact_count"):
        issues.append("Qualified E2O source rows contain conflicting type claims.")
    if e2o_audit.get("invalid_type_claim_fact_count"):
        issues.append("Qualified E2O source rows contain malformed type claims.")
    if not tables.events:
        issues.append("OCEL export requires at least one event row.")
    if not tables.objects:
        issues.append("OCEL export requires at least one object row.")

    event_ids_with_objects = {
        relation.event_id for relation in tables.event_object_relations
    }
    for event in tables.events:
        if not _has_text(event.activity):
            issues.append(f"Event '{event.event_id}' is missing activity.")
        if not _has_text(event.timestamp):
            issues.append(f"Event '{event.event_id}' is missing timestamp.")
        else:
            try:
                parse_timestamp(event.timestamp)
            except ValueError:
                issues.append(f"Event '{event.event_id}' has an invalid timestamp.")
        if event.event_id not in event_ids_with_objects:
            issues.append(f"Event '{event.event_id}' has no event-object relation.")

    seen_object_keys: set[tuple[str, str]] = set()
    object_types_by_id = defaultdict(set)
    provenance = {}
    reserved_provenance = {"source_table", "source_pk"}
    for object_row in tables.objects:
        if not _has_text(object_row.object_id):
            issues.append("Object row is missing object_id.")
            continue
        if not _has_text(object_row.object_type):
            issues.append(f"Object '{object_row.object_id}' is missing object_type.")
            continue
        object_key = (object_row.object_type, object_row.object_id)
        if object_key in seen_object_keys:
            issues.append(
                "Object IDs must be unique per object type; duplicate found for "
                f"{object_row.object_type}:{object_row.object_id}."
            )
        seen_object_keys.add(object_key)
        object_types_by_id[object_row.object_id].add(object_row.object_type)
        for name in reserved_provenance & object_row.attributes.keys():
            provenance[(object_row.object_type, object_row.object_id, name)] = (
                object_row.attributes[name]
            )
    seen_attributes = {}
    for attribute in tables.object_attributes:
        if attribute.attribute_name in reserved_provenance:
            types = (
                [attribute.object_type] if attribute.object_type is not None
                else object_types_by_id[attribute.object_id]
            )
            for object_type in types:
                provenance_key = (
                    object_type, attribute.object_id, attribute.attribute_name,
                )
                if (
                    provenance_key in provenance
                    and provenance[provenance_key] != attribute.attribute_value
                ):
                    issues.append(
                        "Conflicting reserved object provenance attribute "
                        f"'{attribute.attribute_name}' for '{attribute.object_id}'."
                    )
                provenance[provenance_key] = attribute.attribute_value
        key = (
            attribute.object_type,
            attribute.object_id,
            attribute.attribute_name,
            attribute.temporal_kind,
            attribute.attribute_time,
        )
        if key in seen_attributes and seen_attributes[key] != attribute.attribute_value:
            issues.append(
                "Conflicting object attribute observations need source review."
            )
        seen_attributes[key] = attribute.attribute_value
        if attribute.temporal_kind == "change":
            try:
                parse_timestamp(attribute.attribute_time)
                if not attribute.source_evidence:
                    raise ValueError("Missing source evidence")
            except (ValueError, TypeError):
                issues.append(
                    f"Attribute change '{attribute.attribute_name}' "
                    "requires valid time and source evidence."
                )
    return issues


def intermediate_tables_from_sql_execution_results(
    execution_results: list[SQLExecutionResult],
    metadata: dict[str, JsonValue] | None = None,
) -> IntermediateTables:
    """Convert SQL preview rows into the internal intermediate-table objects."""
    rows_by_table: dict[str, list[dict[str, JsonValue]]] = defaultdict(list)
    for result in execution_results:
        if not result.success or not result.intermediate_table_name:
            continue
        rows_by_table[result.intermediate_table_name].extend(
            result.materialized_rows or result.preview_rows
        )

    e2o_rows, e2o_audit = reconcile_e2o_rows(
        rows_by_table["event_object_relations"],
        e2o_occurrence_locator(execution_results),
    )
    o2o_rows, relation_audit = reconcile_o2o_rows(
        rows_by_table["object_object_relations"],
        o2o_occurrence_locator(execution_results),
    )

    return IntermediateTables(
        events=[_event_from_row(row) for row in rows_by_table["events"]],
        objects=[_object_from_row(row) for row in rows_by_table["objects"]],
        event_object_relations=[
            _event_object_relation_from_row(row)
            for row in e2o_rows
        ],
        object_object_relations=[
            _object_object_relation_from_row(row)
            for row in o2o_rows
        ],
        event_attributes=[
            _event_attribute_from_row(row) for row in rows_by_table["event_attributes"]
        ],
        object_attributes=[
            _object_attribute_from_row(row)
            for row in rows_by_table["object_attributes"]
        ],
        metadata={
            **(metadata or {}),
            "qualified_e2o_reconciliation": e2o_audit,
            "qualified_o2o_reconciliation": relation_audit,
        },
    )


def _event_from_row(row: dict[str, JsonValue]) -> IntermediateEvent:
    excluded = {"event_id", "activity", "timestamp"}
    return IntermediateEvent(
        event_id=_as_text(row.get("event_id")),
        activity=_optional_text(row.get("activity")),
        timestamp=_optional_text(row.get("timestamp")),
        attributes=_attributes(row, excluded),
    )


def _object_from_row(row: dict[str, JsonValue]) -> IntermediateObject:
    excluded = {"object_id", "object_type"}
    return IntermediateObject(
        object_id=_as_text(row.get("object_id")),
        object_type=_as_text(row.get("object_type")),
        attributes=_attributes(row, excluded),
    )


def _event_object_relation_from_row(
    row: dict[str, JsonValue],
) -> IntermediateEventObjectRelation:
    excluded = {"event_id", "object_id", "qualifier"}
    return IntermediateEventObjectRelation(
        event_id=_as_text(row.get("event_id")),
        object_id=_as_text(row.get("object_id")),
        qualifier=_optional_text(row.get("qualifier")),
        attributes=_attributes(row, excluded),
    )


def _object_object_relation_from_row(
    row: dict[str, JsonValue],
) -> IntermediateObjectObjectRelation:
    excluded = {"object_id_1", "object_id_2", "qualifier"}
    return IntermediateObjectObjectRelation(
        object_id_1=_as_text(row.get("object_id_1")),
        object_id_2=_as_text(row.get("object_id_2")),
        qualifier=_optional_text(row.get("qualifier")),
        attributes=_attributes(row, excluded),
    )


def _event_attribute_from_row(row: dict[str, JsonValue]) -> IntermediateEventAttribute:
    return IntermediateEventAttribute(
        event_id=_as_text(row.get("event_id")),
        attribute_name=_as_text(row.get("attribute_name")),
        attribute_value=row.get("attribute_value", row.get("value")),
    )


def _object_attribute_from_row(
    row: dict[str, JsonValue],
) -> IntermediateObjectAttribute:
    return IntermediateObjectAttribute(
        object_id=_as_text(row.get("object_id")),
        object_type=_optional_text(row.get("object_type")),
        attribute_name=_as_text(row.get("attribute_name")),
        attribute_value=row.get("attribute_value", row.get("value")),
        temporal_kind=row.get("temporal_kind") or "initial",
        attribute_time=_optional_text(row.get("attribute_time")),
        source_evidence=json.loads(str(row.get("source_evidence") or "[]")),
    )


def _event_attributes_by_id(
    tables: IntermediateTables,
) -> defaultdict[str, dict[str, JsonValue]]:
    attributes: defaultdict[str, dict[str, JsonValue]] = defaultdict(dict)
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
        if attribute.temporal_kind not in {"initial", "static"}:
            continue
        attributes[(attribute.object_type, attribute.object_id)][
            attribute.attribute_name
        ] = attribute.attribute_value
    return attributes


def _attributes(
    row: dict[str, JsonValue],
    excluded_columns: set[str],
) -> dict[str, JsonValue]:
    return {
        column: value
        for column, value in row.items()
        if column not in excluded_columns and value is not None
    }


def _has_text(value: str | None) -> bool:
    return value is not None and value.strip() != ""


def _optional_text(value: JsonValue) -> str | None:
    if value is None:
        return None
    return str(value)


def _as_text(value: JsonValue) -> str:
    return "" if value is None else str(value)
