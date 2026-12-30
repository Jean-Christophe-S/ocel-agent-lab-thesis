"""Move an authored scalar reference population only with exact source witnesses.

This does not create an object type or reinterpret a dangling foreign key.
Authoritative keyed entities, transformed identities, attributes and implicit
joins are deliberately outside this small deterministic repair.
"""

import json
import re
from time import monotonic

from app.datasets.manager import DatasetError
from app.domain.models import RepairPlan, ReviseBlueprintComponentsOperation
from app.evidence.signatures import stable_signature

DANGLING_OBJECT_CODES = frozenset(
    {
        "dangling_materialized_e2o_object",
        "dangling_materialized_o2o_source",
        "dangling_materialized_o2o_target",
    }
)
WITNESS_VERSION = "object-domain-repair:1"
_DIRECT_COLUMN = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)$")
MAX_CANDIDATES = 12
MAX_DOMAIN_IDS = 100_000
MAX_DOMAIN_BYTES = 4 * 1024 * 1024
MAX_SECONDS = 60


def complete_rows(results):
    rows = {}
    for result in results:
        values = result.materialized_rows or result.preview_rows
        if (
            not result.success
            or len(values) != result.row_count
            or result.intermediate_table_name in rows
        ):
            return None
        rows[result.intermediate_table_name] = values
    required = {"objects", "event_object_relations", "object_object_relations"}
    return rows if required <= rows.keys() else None


def object_identity_domain(rows, object_type):
    """Use full materialized typed identities, including previously kept objects."""
    values = [
        row.get("object_id")
        for row in rows["objects"]
        if row.get("object_type") == object_type
    ]
    values.extend(
        row.get("object_id")
        for row in rows["event_object_relations"]
        if row.get("object_type") == object_type
    )
    for row in rows["object_object_relations"]:
        for suffix in ("1", "2"):
            if row.get("object_type_" + suffix) == object_type:
                values.append(row.get("object_id_" + suffix))
    if any(not isinstance(value, str) or not value for value in values):
        return None
    return set(values)


def _scalar(schema, scope, expression):
    match = _DIRECT_COLUMN.fullmatch(expression.strip())
    if not match:
        return None
    table, column = match.groups()
    if table not in scope or table not in schema.table_names:
        return None
    inspected = schema.get_table(table)
    value = next((c for c in inspected.columns if c.name == column), None)
    if value is None or value.data_type.upper() in {"BLOB", "JSON", "JSONB"}:
        return None
    if any(
        p.get("column") == column
        for p in inspected.metadata.get("json_structure_profiles", [])
        if isinstance(p, dict)
    ):
        return None
    return table, column


def _candidates(schema, selection, blueprint, obj):
    scope = set(selection.selected_candidate.relevant_tables)
    old = _scalar(schema, scope, obj.object_id_expression)
    if old is None or old[0] != obj.source_table or obj.reference_sources:
        return []
    # A missing member of a real keyed entity remains an orphan, not a license
    # to materialize that ID from whichever reference happened to mention it.
    old_table = schema.get_table(old[0])
    if old[1] in old_table.primary_key or any(
        c.name == old[1] and c.is_primary_key for c in old_table.columns
    ):
        return []
    foreign_keys = [
        *schema.foreign_keys,
        *(f for table in schema.tables for f in table.foreign_keys),
    ]
    if any(
        (f.target_table == old[0] and old[1] in f.target_columns)
        or (f.source_table == old[0] and old[1] in f.source_columns)
        for f in foreign_keys
    ):
        return []
    if any(
        a.target_scope == "object" and a.target_type == obj.object_type
        for a in blueprint.attribute_mappings
    ):
        return []
    events = {event.event_type: event for event in blueprint.event_mappings}
    candidates = set()
    for relation in blueprint.event_to_object_mappings:
        if relation.object_type != obj.object_type:
            continue
        source = _scalar(schema, scope, relation.object_id_expression)
        if (
            source is None
            or relation.join_path is not None
            or source[0] != events[relation.event_type].source_table
        ):
            return []
        candidates.add(source)
    from app.validation.explicit_o2o import validate_explicit_relation_source

    for relation in blueprint.object_to_object_mappings:
        if obj.object_type not in (
            relation.source_object_type,
            relation.target_object_type,
        ):
            continue
        if relation.relation_source is None:
            return []  # Existing implicit/JSON joins may depend on canonical source.
        try:
            validate_explicit_relation_source(schema, relation)
        except (ValueError, KeyError):
            return []
        expression = (
            relation.source_object_id_expression
            if relation.source_object_type == obj.object_type
            else relation.target_object_id_expression
        )
        source = _scalar(schema, scope, expression)
        if source is None:
            return []
        candidates.add(source)
    return sorted(
        source
        for source in candidates - {old}
        if not any(
            f.source_table == source[0] and source[1] in f.source_columns
            for f in foreign_keys
        )
    )


def _literal(value):
    return "'" + value.replace("'", "''") + "'"


def _domain_query(obj, source, domain_json):
    table, column = source
    expression = f'CAST("{table}"."{column}" AS TEXT)'
    if obj.namespace_id:
        expression = (
            _literal(f"{len(obj.object_type)}:{obj.object_type}:") + " || " + expression
        )
    return (
        "SELECT * FROM (WITH expected AS "
        f"(SELECT value AS id FROM json_each({_literal(domain_json)})), "
        f'candidate AS (SELECT DISTINCT {expression} AS id FROM "{table}" '
        f'WHERE "{column}" IS NOT NULL) '
        "SELECT (SELECT COUNT(*) FROM expected) AS expected_count, "
        "(SELECT COUNT(*) FROM candidate) AS candidate_count, "
        "(SELECT COUNT(*) FROM (SELECT id FROM expected "
        "EXCEPT SELECT id FROM candidate)) AS missing_count, "
        "(SELECT COUNT(*) FROM (SELECT id FROM candidate "
        "EXCEPT SELECT id FROM expected)) AS extra_count, "
        f'(SELECT COUNT(*) FROM "{table}" WHERE "{column}" IS NOT NULL AND '
        f"(typeof(\"{column}\") NOT IN ('integer', 'real', 'text') OR "
        f'length(CAST("{column}" AS TEXT)) = 0)) AS invalid_values)'
    )


def object_domain_repair_plan(
    *,
    datasets,
    dataset_id,
    schema,
    selection,
    blueprint,
    execution_results,
    issues,
    witness_path=None,
):
    """Return one exact-domain-backed source correction, or no safe operation."""
    from app.validation.blueprint_repair import apply_blueprint_repair_plan

    audit = {
        "version": WITNESS_VERSION,
        "verified": False,
        "candidates": [],
        "limits": {
            "candidates": MAX_CANDIDATES,
            "total_seconds": MAX_SECONDS,
            "query_milliseconds": 15_000,
            "domain_ids": MAX_DOMAIN_IDS,
            "domain_bytes": MAX_DOMAIN_BYTES,
            "returned_rows": 1,
            "returned_bytes": 4096,
            "returned_cells": 8,
        },
        "basis": (
            "Complete materialized typed references and read-only source "
            "aggregates; no ground truth."
        ),
    }
    plan = None
    rows = complete_rows(execution_results)
    relevant = [issue for issue in issues if issue.code in DANGLING_OBJECT_CODES]
    if rows is None or not relevant:
        return None, audit
    affected = {name for issue in relevant for name in issue.affected_object_types}
    for issue in relevant:  # Read compatible older persisted diagnostics too.
        for sample in (issue.observed or {}).get("sample", []):
            for key in ("object_type", "object_type_1", "object_type_2"):
                if isinstance(sample.get(key), str):
                    affected.add(sample[key])
    started = monotonic()
    source_hash = datasets.source_provenance(dataset_id).sha256
    audit.update(
        dataset_id=dataset_id,
        source_sha256=source_hash,
        before_signature=stable_signature(blueprint),
    )
    for obj in blueprint.object_mappings:
        if obj.object_type not in affected:
            continue
        candidates = _candidates(schema, selection, blueprint, obj)
        domain = object_identity_domain(rows, obj.object_type)
        if (
            not candidates
            or domain is None
            or not domain
            or len(domain) > MAX_DOMAIN_IDS
        ):
            continue
        if not obj.namespace_id and any(
            row.get("object_type") != obj.object_type and row.get("object_id") in domain
            for row in rows["objects"]
        ):
            continue
        domain_json = json.dumps(
            sorted(domain), ensure_ascii=False, separators=(",", ":")
        )
        if len(domain_json.encode("utf-8")) > MAX_DOMAIN_BYTES:
            continue
        chosen = None
        for source in candidates:
            remaining = MAX_SECONDS - (monotonic() - started)
            if len(audit["candidates"]) >= MAX_CANDIDATES or remaining <= 0:
                break
            query = _domain_query(obj, source, domain_json)
            record = {
                "object_type": obj.object_type,
                "source_table": source[0],
                "source_column": source[1],
                "query_sha256": stable_signature(query),
                "sql": query,
                "expected_domain_sha256": stable_signature(sorted(domain)),
            }
            query_started = monotonic()
            try:
                result = datasets.execute_readonly_query(
                    dataset_id,
                    query,
                    limit=1,
                    timeout_milliseconds=min(15_000, max(1, int(remaining * 1000))),
                    max_bytes=4096,
                    max_cells=8,
                )
            except DatasetError as exc:
                record.update(status="query_rejected", error_type=type(exc).__name__)
                audit["candidates"].append(record)
                continue
            metrics = result.rows[0] if len(result.rows) == 1 else {}
            record.update(status="checked", metrics=metrics)
            record["execution_milliseconds"] = (monotonic() - query_started) * 1000
            audit["candidates"].append(record)
            if metrics.get("expected_count") == metrics.get("candidate_count") == len(
                domain
            ) and all(
                metrics.get(key) == 0
                for key in ("missing_count", "extra_count", "invalid_values")
            ):
                chosen = record
                break
        if chosen is None:
            continue
        revised = obj.model_copy(
            update={
                "source_table": chosen["source_table"],
                "object_id_expression": chosen["source_table"]
                + "."
                + chosen["source_column"],
            },
            deep=True,
        )
        plan = RepairPlan(
            target_artifact="extraction_blueprint",
            triggering_issue_ids=[issue.issue_id for issue in relevant],
            reason=(
                "Correct one incomplete non-key scalar reference population "
                "using its exact full authored identity domain."
            ),
            operations=[
                ReviseBlueprintComponentsOperation(
                    operation="revise_blueprint_components",
                    before_signature=stable_signature(blueprint),
                    replacements=[
                        {
                            "component_key": "object:" + obj.object_type,
                            "value": revised.model_dump(mode="json"),
                        }
                    ],
                    evidence_ids=["column:" + revised.object_id_expression],
                    reason=(
                        "An existing authored endpoint source exactly covers "
                        "every referenced and previously retained typed ID; "
                        "no new interpretation."
                    ),
                )
            ],
        )
        after, _ = apply_blueprint_repair_plan(blueprint, plan)
        if datasets.source_provenance(dataset_id).sha256 != source_hash:
            plan = None
            audit["stop_reason"] = "source_changed"
            break
        audit.update(
            verified=True,
            object_type=obj.object_type,
            after_signature=stable_signature(after),
            mapping_before_signature=stable_signature(obj),
            mapping_after_signature=stable_signature(revised),
            expected_domain_sha256=stable_signature(sorted(domain)),
            chosen=chosen,
        )
        break
    if witness_path is not None:
        from app.workflow.storage import atomic_write_text

        atomic_write_text(witness_path, json.dumps(audit, indent=2) + "\n")
    return plan, audit


def witnessed_provenance_move(
    rows, before, after, witness, source_sha256, after_rows=None
):
    """Authorize only this exact proven source move; no general provenance bypass."""
    if (
        not isinstance(witness, dict)
        or not witness.get("verified")
        or witness.get("version") != WITNESS_VERSION
        or not source_sha256
        or witness.get("source_sha256") != source_sha256
        or witness.get("before_signature") != stable_signature(before)
        or witness.get("after_signature") != stable_signature(after)
    ):
        return set()
    name = witness.get("object_type")
    old = next((obj for obj in before.object_mappings if obj.object_type == name), None)
    new = next((obj for obj in after.object_mappings if obj.object_type == name), None)
    if old is None or new is None:
        return set()
    domain = object_identity_domain(rows, name)
    if (
        after_rows is None
        or {
            row.get("object_id")
            for row in after_rows["objects"]
            if row.get("object_type") == name
        }
        != domain
    ):
        return set()
    chosen = witness.get("chosen", {})
    metrics = chosen.get("metrics", {})
    if (
        domain is None
        or witness.get("expected_domain_sha256") != stable_signature(sorted(domain))
        or witness.get("mapping_before_signature") != stable_signature(old)
        or witness.get("mapping_after_signature") != stable_signature(new)
        or new.source_table != chosen.get("source_table")
        or new.object_id_expression
        != chosen.get("source_table", "") + "." + chosen.get("source_column", "")
        or metrics.get("expected_count") != metrics.get("candidate_count")
        or metrics.get("expected_count") != len(domain)
        or any(
            metrics.get(key) != 0
            for key in ("missing_count", "extra_count", "invalid_values")
        )
    ):
        return set()
    expected = before.model_dump(mode="json")
    candidate = after.model_dump(mode="json")
    for obj in candidate["object_mappings"]:
        if obj["object_type"] == name:
            obj.update(
                source_table=old.source_table,
                object_id_expression=old.object_id_expression,
            )
    return {name} if candidate == expected else set()
