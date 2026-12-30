from __future__ import annotations

import hashlib
import json
from collections import defaultdict

from app.domain.models import (
    CardinalityEvidence,
    ForeignKeyEdgeEvidence,
    ForeignKeyInfo,
    ForeignKeyPathCandidate,
    ForeignKeyPathStepEvidence,
    InferredRelationEvidence,
    SchemaContext,
    SchemaEvidenceCatalog,
    SourceKeyEvidence,
    TableInfo,
    TableSchemaEvidence,
    TimestampEvidence,
    TimestampEvidenceKind,
)
from app.validation.validators import _event_label_tokens

MAX_REVIEW_PATH_EDGES = 4
MAX_PATH_CANDIDATES_PER_PAIR = 3
MAX_AUTOMATIC_REPAIR_PATH_EDGES = 3

_TIMESTAMP_SUFFIXES = (
    "_at",
    "_date",
    "_day",
    "_clock",
    "_epoch",
    "_time",
    "_timestamp",
    "_ts",
)
_PLANNED_MARKERS = (
    "deadline",
    "due",
    "expected",
    "planned",
    "scheduled",
)
_TECHNICAL_MARKERS = (
    "etl",
    "exported",
    "extracted",
    "imported",
    "ingested",
    "loaded",
    "replicated",
    "synced",
    "technical",
)
_STATE_BOUNDARY_MARKERS = (
    "effective_from",
    "effective_to",
    "expires",
    "expiry",
    "valid_from",
    "valid_to",
)
_GENERIC_EVIDENCE_TOKENS = {
    "at",
    "column",
    "date",
    "occurred",
    "recorded",
    "time",
    "timestamp",
    "when",
}


def build_schema_evidence_catalog(
    schema_context: SchemaContext,
) -> SchemaEvidenceCatalog:
    """Build deterministic, reference-free evidence from one schema snapshot."""

    source_keys = _source_key_evidence(schema_context)
    cardinalities = [
        *_cardinality_evidence(schema_context),
        *_inferred_cardinality_evidence(schema_context.inferred_relations),
    ]
    edges = [
        *_foreign_key_edges(schema_context, cardinalities),
        *_inferred_relation_edges(schema_context.inferred_relations),
    ]
    paths = _path_candidates(schema_context, edges)
    timestamps = [
        evidence
        for table in sorted(schema_context.tables, key=lambda item: item.name)
        for evidence in _timestamp_evidence(table)
    ]
    return SchemaEvidenceCatalog(
        table_evidence=[
            TableSchemaEvidence(
                evidence_id=f"table:{table.name}",
                source_table=table.name,
                column_names=sorted(column.name for column in table.columns),
                table_row_count=table.row_count,
                inspected_row_count=len(table.sample_rows or []),
            )
            for table in sorted(schema_context.tables, key=lambda item: item.name)
        ],
        json_structure_evidence=[
            {**p, "source_table": t.name}
            for t in schema_context.tables
            for p in t.metadata.get("json_structure_profiles", [])
            if "evidence_id" in p
        ],
        timestamp_evidence=timestamps,
        source_keys=source_keys,
        cardinalities=cardinalities,
        inferred_relations=schema_context.inferred_relations,
        foreign_key_edges=edges,
        path_candidates=paths,
        max_review_path_edges=MAX_REVIEW_PATH_EDGES,
        max_candidates_per_table_pair=MAX_PATH_CANDIDATES_PER_PAIR,
    )


def _timestamp_evidence(table: TableInfo) -> list[TimestampEvidence]:
    result = []
    for column in sorted(table.columns, key=lambda item: item.name):
        if not _timestamp_like(column.name, column.data_type, column.description):
            continue
        kind, level, rationale = _classify_timestamp(
            table,
            column.name,
            column.data_type,
            column.description,
        )
        sample_rows = table.sample_rows or []
        sample_values = [
            row[column.name]
            for row in sample_rows
            if row.get(column.name) is not None
        ]
        tokens = sorted(
            (
                _event_label_tokens(column.name)
                | _event_label_tokens(column.description or "")
            )
            - _GENERIC_EVIDENCE_TOKENS
        )
        result.append(
            TimestampEvidence(
                evidence_id=f"timestamp:{table.name}:{column.name}",
                source_table=table.name,
                timestamp_column=column.name,
                data_type=column.data_type,
                kind=kind,
                evidence_level=level,
                rationale=rationale,
                table_row_count=table.row_count,
                inspected_row_count=len(sample_rows),
                non_null_count=len(sample_values),
                sample_values=sample_values[:5],
                normalized_action_tokens=tokens,
            )
        )
    return result


def _timestamp_like(
    name: str,
    data_type: str,
    description: str | None,
) -> bool:
    normalized_name = name.casefold()
    # A unit suffix identifies a candidate only, never a proven time encoding.
    for unit in ("_milliseconds", "_microseconds", "_seconds", "_ms", "_us", "_ns"):
        if normalized_name.endswith(unit):
            normalized_name = normalized_name[: -len(unit)]
            break
    normalized_type = data_type.casefold()
    normalized_description = (description or "").casefold()
    return (
        normalized_name in {"timestamp", "time", "date", "ts"}
        or normalized_name.endswith(_TIMESTAMP_SUFFIXES)
        or "date" in normalized_type
        or "time" in normalized_type
        or "timestamp" in normalized_description
    )


def _classify_timestamp(
    table: TableInfo,
    name: str,
    data_type: str,
    description: str | None,
) -> tuple[TimestampEvidenceKind, str, list[str]]:
    text = " ".join(
        (table.name, table.description or "", name, description or "")
    ).casefold()
    normalized_name = name.casefold()
    if normalized_name in {"recorded_at", "ingested_at", "loaded_at"} and any(
        c.name.casefold()
        in {"effective_at", "occurred_at", "event_time", "event_timestamp"}
        for c in table.columns
    ):
        return (
            "technical",
            "low",
            [
                "A separate occurrence/effective clock exists; this may be "
                "recording time, not another event."
            ],
        )
    if any(marker in text for marker in _TECHNICAL_MARKERS):
        return (
            "technical",
            "low",
            ["Technical ingestion or synchronization terminology was detected."],
        )
    if any(marker in normalized_name for marker in _PLANNED_MARKERS):
        level = (
            "low"
            if any(
                marker in normalized_name for marker in ("deadline", "due", "expected")
            )
            else "medium"
        )
        return (
            "planned",
            level,
            ["The column describes a planned or expected time boundary."],
        )
    if any(marker in normalized_name for marker in _STATE_BOUNDARY_MARKERS):
        return (
            "state_boundary",
            "low",
            ["The column describes a validity or state boundary."],
        )
    if "master" in text or "reference data" in text:
        return (
            "master_data",
            "low",
            ["The table is described as master or reference data."],
        )
    normalized_description = (description or "").casefold()
    if (
        normalized_name.endswith("_at")
        or "occurred" in normalized_description
        or "when" in normalized_description
        or "timestamp recorded" in normalized_description
    ):
        return (
            "observed_occurrence",
            "high",
            ["The column is timestamp-like and describes a recorded occurrence."],
        )
    if "date" in data_type.casefold() and "time" not in data_type.casefold():
        return (
            "uncertain",
            "medium",
            ["A date without explicit occurrence semantics requires review."],
        )
    return (
        "uncertain",
        "medium",
        ["Timestamp semantics are not uniquely determined from schema evidence."],
    )


def _source_key_evidence(
    schema_context: SchemaContext,
) -> list[SourceKeyEvidence]:
    result = []
    for table in sorted(schema_context.tables, key=lambda item: item.name):
        columns = _primary_key_columns(table)
        if not columns:
            continue
        result.append(
            SourceKeyEvidence(
                evidence_id=f"source-key:{table.name}:{'+'.join(columns)}",
                source_table=table.name,
                columns=columns,
                composite=len(columns) > 1,
            )
        )
    return result


def _primary_key_columns(table: TableInfo) -> list[str]:
    if table.primary_key:
        return list(table.primary_key)
    return [column.name for column in table.columns if column.is_primary_key]


def _cardinality_evidence(
    schema_context: SchemaContext,
) -> list[CardinalityEvidence]:
    table_by_name = {table.name: table for table in schema_context.tables}
    result = []
    for foreign_key in _deduplicated_foreign_keys(schema_context):
        source = table_by_name[foreign_key.source_table]
        source_unique, rationale = _columns_are_unique(
            source,
            foreign_key.source_columns,
        )
        relationship = "one_to_one" if source_unique else "many_to_one"
        identifier = _cardinality_id(foreign_key)
        result.append(
            CardinalityEvidence(
                evidence_id=identifier,
                source_table=foreign_key.source_table,
                source_columns=foreign_key.source_columns,
                target_table=foreign_key.target_table,
                target_columns=foreign_key.target_columns,
                relationship=relationship,
                source_columns_unique=source_unique,
                reverse_expansion_possible=not source_unique,
                rationale=rationale,
            )
        )
    return sorted(result, key=lambda item: item.evidence_id)


def _columns_are_unique(
    table: TableInfo,
    columns: list[str],
) -> tuple[bool, str]:
    primary_key = _primary_key_columns(table)
    if tuple(columns) == tuple(primary_key) and primary_key:
        return True, "The foreign-key columns equal the declared primary key."
    if len(columns) != 1 or table.row_count is None:
        return (
            False,
            "No primary-key or complete single-column uniqueness evidence exists.",
        )
    column = next((item for item in table.columns if item.name == columns[0]), None)
    profile = column.profile if column is not None else None
    if profile is None:
        return False, "No deterministic column profile establishes uniqueness."
    non_null_rows = table.row_count - profile.null_count
    if profile.distinct_count == non_null_rows:
        return True, "The complete column profile is unique for all non-null rows."
    return False, "The complete column profile contains repeated foreign-key values."


def _foreign_key_edges(
    schema_context: SchemaContext,
    cardinalities: list[CardinalityEvidence],
) -> list[ForeignKeyEdgeEvidence]:
    cardinality_by_id = {item.evidence_id: item for item in cardinalities}
    result = []
    for foreign_key in _deduplicated_foreign_keys(schema_context):
        cardinality_id = _cardinality_id(foreign_key)
        cardinality = cardinality_by_id[cardinality_id]
        condition = _foreign_key_condition(foreign_key)
        for source, target, direction, expansion in (
            (
                foreign_key.source_table,
                foreign_key.target_table,
                "forward",
                False,
            ),
            (
                foreign_key.target_table,
                foreign_key.source_table,
                "reverse",
                cardinality.reverse_expansion_possible,
            ),
        ):
            result.append(
                ForeignKeyEdgeEvidence(
                    evidence_id=(
                        f"fk-edge:{source}:{target}:{direction}:"
                        f"{_digest(condition)}"
                    ),
                    source_table=source,
                    target_table=target,
                    condition=condition,
                    direction=direction,
                    cardinality_evidence_id=cardinality_id,
                    expansion_possible=expansion,
                    relation_basis="declared_foreign_key",
                    confidence="high",
                )
            )
    return sorted(result, key=lambda item: item.evidence_id)


def _inferred_cardinality_evidence(
    relations: list[InferredRelationEvidence],
) -> list[CardinalityEvidence]:
    return [
        CardinalityEvidence(
            evidence_id=f"cardinality:{relation.evidence_id}",
            source_table=relation.source_table,
            source_columns=relation.source_columns,
            target_table=relation.target_table,
            target_columns=relation.target_columns,
            relationship=relation.relationship,
            source_columns_unique=relation.source_unique,
            reverse_expansion_possible=not relation.source_unique,
            rationale=" ".join(relation.rationale),
        )
        for relation in relations
    ]


def _inferred_relation_edges(
    relations: list[InferredRelationEvidence],
) -> list[ForeignKeyEdgeEvidence]:
    result = []
    for relation in relations:
        if not relation.automatic_path_eligible:
            continue
        condition = " AND ".join(
            f"{relation.source_table}.{source_column} = "
            f"{relation.target_table}.{target_column}"
            for source_column, target_column in zip(
                relation.source_columns,
                relation.target_columns,
                strict=True,
            )
        )
        cardinality_id = f"cardinality:{relation.evidence_id}"
        for source, target, direction, expansion in (
            (
                relation.source_table,
                relation.target_table,
                "forward",
                relation.potential_fan_out_risk,
            ),
            (
                relation.target_table,
                relation.source_table,
                "reverse",
                not relation.source_unique,
            ),
        ):
            result.append(
                ForeignKeyEdgeEvidence(
                    evidence_id=(
                        f"inferred-edge:{source}:{target}:{direction}:"
                        f"{_digest(condition)}"
                    ),
                    source_table=source,
                    target_table=target,
                    condition=condition,
                    direction=direction,
                    cardinality_evidence_id=cardinality_id,
                    expansion_possible=expansion,
                    relation_basis="inferred_value_profile",
                    relation_evidence_id=relation.evidence_id,
                    confidence=relation.confidence,
                )
            )
    return sorted(result, key=lambda item: item.evidence_id)


def _path_candidates(
    schema_context: SchemaContext,
    edges: list[ForeignKeyEdgeEvidence],
) -> list[ForeignKeyPathCandidate]:
    graph: dict[str, list[ForeignKeyEdgeEvidence]] = defaultdict(list)
    for edge in edges:
        graph[edge.source_table].append(edge)
    raw_by_pair: dict[
        tuple[str, str],
        list[tuple[ForeignKeyPathStepEvidence, ...]],
    ] = defaultdict(list)

    def visit(
        origin: str,
        current: str,
        visited: tuple[str, ...],
        steps: tuple[ForeignKeyPathStepEvidence, ...],
    ) -> None:
        if len(steps) >= MAX_REVIEW_PATH_EDGES:
            return
        for edge in sorted(
            graph.get(current, []),
            key=lambda item: (item.target_table, item.direction, item.condition),
        ):
            if edge.target_table in visited:
                continue
            next_step = ForeignKeyPathStepEvidence(
                source_table=current,
                target_table=edge.target_table,
                condition=edge.condition,
                direction=edge.direction,
                cardinality_evidence_id=edge.cardinality_evidence_id,
                expansion_possible=edge.expansion_possible,
                relation_basis=edge.relation_basis,
                relation_evidence_id=edge.relation_evidence_id,
                confidence=edge.confidence,
            )
            next_steps = (*steps, next_step)
            raw_by_pair[(origin, edge.target_table)].append(next_steps)
            visit(
                origin,
                edge.target_table,
                (*visited, edge.target_table),
                next_steps,
            )

    for source_table in sorted(schema_context.table_names):
        visit(source_table, source_table, (source_table,), ())

    result = []
    for (source_table, target_table), raw_paths in sorted(raw_by_pair.items()):
        unique_paths = {
            tuple(
                (
                    step.source_table,
                    step.target_table,
                    step.condition,
                    step.direction,
                )
                for step in path
            ): path
            for path in raw_paths
        }
        ordered = sorted(
            unique_paths.values(),
            key=lambda path: (
                len(path),
                tuple(
                    (step.target_table, step.direction, step.condition)
                    for step in path
                ),
            ),
        )
        shortest_length = len(ordered[0])
        shortest_count = sum(len(path) == shortest_length for path in ordered)
        for steps in ordered[:MAX_PATH_CANDIDATES_PER_PAIR]:
            path_tables = [source_table, *(step.target_table for step in steps)]
            shortest = len(steps) == shortest_length
            fan_out = any(step.expansion_possible for step in steps)
            inferred_step_count = sum(
                step.relation_basis == "inferred_value_profile" for step in steps
            )
            confidence_order = {"low": 0, "medium": 1, "high": 2}
            minimum_confidence = min(
                (step.confidence for step in steps),
                key=confidence_order.__getitem__,
            )
            payload = [step.model_dump(mode="json") for step in steps]
            result.append(
                ForeignKeyPathCandidate(
                    evidence_id=(
                        f"fk-path:{source_table}:{target_table}:{_digest(payload)}"
                    ),
                    source_table=source_table,
                    target_table=target_table,
                    steps=list(steps),
                    path_tables=path_tables,
                    path_length=len(steps),
                    shortest_path=shortest,
                    equal_shortest_path_count=shortest_count,
                    ambiguous=shortest_count > 1,
                    potential_fan_out_risk=fan_out,
                    automatic_repair_eligible=(
                        shortest
                        and shortest_count == 1
                        and len(steps) <= MAX_AUTOMATIC_REPAIR_PATH_EDGES
                        and not fan_out
                        and minimum_confidence == "high"
                    ),
                    inferred_step_count=inferred_step_count,
                    minimum_confidence=minimum_confidence,
                )
            )
    return sorted(
        result,
        key=lambda item: (
            item.source_table,
            item.target_table,
            item.path_length,
            item.evidence_id,
        ),
    )


def _deduplicated_foreign_keys(
    schema_context: SchemaContext,
) -> list[ForeignKeyInfo]:
    values = {
        (
            foreign_key.source_table,
            tuple(foreign_key.source_columns),
            foreign_key.target_table,
            tuple(foreign_key.target_columns),
        ): foreign_key
        for foreign_key in [
            *schema_context.foreign_keys,
            *(
                foreign_key
                for table in schema_context.tables
                for foreign_key in table.foreign_keys
            ),
        ]
    }
    return [values[key] for key in sorted(values)]


def _cardinality_id(foreign_key: ForeignKeyInfo) -> str:
    columns = "+".join(foreign_key.source_columns)
    targets = "+".join(foreign_key.target_columns)
    return (
        f"cardinality:{foreign_key.source_table}:{columns}:"
        f"{foreign_key.target_table}:{targets}"
    )


def _foreign_key_condition(foreign_key: ForeignKeyInfo) -> str:
    return " AND ".join(
        f"{foreign_key.source_table}.{source_column} = "
        f"{foreign_key.target_table}.{target_column}"
        for source_column, target_column in zip(
            foreign_key.source_columns,
            foreign_key.target_columns,
            strict=True,
        )
    )


def _digest(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
