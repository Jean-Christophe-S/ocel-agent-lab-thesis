"""Recognize explicitly mapped FK cohorts without hiding their high fan-out."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

from sqlglot import exp, parse_one
from sqlglot.errors import ParseError

from app.domain.relation_semantics import E2O_OBJECT_ROLE_KEYS
from app.validation.schema_evidence import build_schema_evidence_catalog


def grounded_cohort_mappings(schema, blueprint, sql_result, execution_results):
    """Return narrow source-bound E2O proofs; no SQL, profiles or provider calls.

    This is a cardinality classification, not proof of business semantics.
    Only complete deterministic execution of the authored E2O SELECT qualifies.
    Ordinary endpoint, identity and semantic validation still applies.
    """
    from app.agents.sql_generation import _event_object_relations_sql

    if sql_result.mode != "deterministic":
        return {}
    if not any(
        m.path_candidate_id and m.join_path for m in blueprint.event_to_object_mappings
    ):
        return {}
    results = [
        r
        for r in execution_results
        if r.intermediate_table_name == "event_object_relations"
    ]
    if len(results) != 1:
        return {}
    result = results[0]
    if (
        not result.success
        or result.row_count != len(result.materialized_rows)
        or result.diagnostics.get("materialization_complete") is not True
    ):
        return {}
    try:
        expected = _event_object_relations_sql(blueprint)
    except (KeyError, ValueError, StopIteration):
        return {}
    expected_signature = _sql_signature(expected)
    if expected_signature is None or _sql_signature(result.sql) != expected_signature:
        return {}
    try:
        catalog = build_schema_evidence_catalog(schema)
    except (KeyError, ValueError):
        return {}
    paths = {p.evidence_id: p for p in catalog.path_candidates}
    cardinalities = {c.evidence_id: c for c in catalog.cardinalities}
    tables = {t.name: t for t in schema.tables}
    numeric_targets = _numeric_target_domains(blueprint, execution_results, tables)
    proofs = {}
    for mapping in blueprint.event_to_object_mappings:
        key = (mapping.event_type, mapping.object_type)
        siblings = [
            m
            for m in blueprint.event_to_object_mappings
            if (m.event_type, m.object_type) == key
        ]
        events = [
            m for m in blueprint.event_mappings if m.event_type == mapping.event_type
        ]
        objects = [
            m for m in blueprint.object_mappings if m.object_type == mapping.object_type
        ]
        joins = [p for p in blueprint.join_paths if p.name == mapping.join_path]
        candidate = paths.get(mapping.path_candidate_id)
        if (
            len(siblings) != 1
            or len(events) != 1
            or len(objects) != 1
            or len(joins) != 1
            or candidate is None
            or mapping.qualifier_kind != "object_role"
            or mapping.role_namespace_version != "1.0"
            or mapping.role_key not in E2O_OBJECT_ROLE_KEYS
            or mapping.qualifier != mapping.role_key
            or not (mapping.qualifier_description or "").strip()
        ):
            continue
        event, obj, path = events[0], objects[0], joins[0]
        if (
            obj.reference_sources
            or candidate.source_table != event.source_table
            or candidate.target_table != obj.source_table
            or path.base_table != event.source_table
            or len(path.joins) != len(candidate.steps)
            or not candidate.steps
            or candidate.steps[0].direction != "reverse"
            or any(s.direction != "forward" for s in candidate.steps[1:])
        ):
            continue
        if not (
            _pk_identity(event.event_id_expression, tables.get(event.source_table))
            and _pk_identity(obj.object_id_expression, tables.get(obj.source_table))
            and _sql_signature(mapping.object_id_expression)
            == _sql_signature(obj.object_id_expression)
        ):
            continue
        hops = []
        for authored, step in zip(path.joins, candidate.steps, strict=True):
            cardinality = cardinalities.get(step.cardinality_evidence_id)
            if (
                step.relation_basis != "declared_foreign_key"
                or cardinality is None
                or cardinality.target_table not in numeric_targets
                or not _numeric_declared_columns(cardinality, tables)
                or authored.table != step.target_table
                or authored.join_type not in {None, "inner"}
                or _join_signature(authored.condition)
                != _join_signature(step.condition)
                or not _target_is_primary_key(cardinality, tables)
            ):
                break
            hops.append(step.cardinality_evidence_id)
        else:
            proofs[key] = {
                "basis": "explicit_declared_fk_cohort",
                "path_candidate_id": candidate.evidence_id,
                "declared_fk_hops": hops,
                "unique_referenced_target_keys": True,
                "complete_rendered_target_keys_use_ascii_numeric_grammar": True,
                "sqlite_storage_types_independently_verified": False,
                "reverse_expansion_hops": 1,
                "explicit_source_role": mapping.qualifier_description,
                "catalog_alternative_paths": candidate.equal_shortest_path_count,
                "authored_path_disambiguates_catalog_alternatives": candidate.ambiguous,
                "complete_deterministic_e2o_execution": True,
                "business_semantics_independently_verified": False,
            }
    return proofs


def _target_is_primary_key(cardinality, tables):
    target = tables.get(cardinality.target_table)
    keys = _primary_key(target)
    return bool(keys) and tuple(cardinality.target_columns) == tuple(keys)


def _numeric_declared_columns(cardinality, tables):
    for table_name, columns in [
        (cardinality.source_table, cardinality.source_columns),
        (cardinality.target_table, cardinality.target_columns),
    ]:
        table = tables.get(table_name)
        if table is None:
            return False
        declared = {c.name: c.data_type.upper().strip() for c in table.columns}
        if any(declared.get(c) not in {"INTEGER", "REAL"} for c in columns):
            return False
    return True


def _numeric_target_domains(blueprint, execution_results, tables):
    """Check all rendered PKs; affinity alone is insufficient, storage types unknown."""
    from app.agents.sql_generation import _objects_sql

    results = [r for r in execution_results if r.intermediate_table_name == "objects"]
    if len(results) != 1:
        return set()
    result = results[0]
    try:
        expected = _objects_sql(blueprint)
    except (KeyError, ValueError, StopIteration):
        return set()
    if (
        not result.success
        or result.row_count != len(result.materialized_rows)
        or result.diagnostics.get("materialization_complete") is not True
        or _sql_signature(expected) is None
        or _sql_signature(result.sql) != _sql_signature(expected)
    ):
        return set()
    rows_by_type = {}
    for row in result.materialized_rows:
        rows_by_type.setdefault(row.get("object_type"), []).append(row)
    source_counts = {
        audit.get("object_type"): audit.get("source_rows")
        for audit in result.diagnostics.get("row_accounting", [])
        if not audit.get("reference_source")
    }
    targets = set()
    for obj in blueprint.object_mappings:
        table = tables.get(obj.source_table)
        if obj.reference_sources or not _pk_identity(obj.object_id_expression, table):
            continue
        pk_columns = {c.name: c for c in table.columns}
        if pk_columns[_primary_key(table)[0]].data_type.upper().strip() not in {
            "INTEGER",
            "REAL",
        }:
            continue
        try:
            parts = _identity_parts(parse_one(obj.object_id_expression, read="sqlite"))
        except ParseError:
            continue
        if parts is None or parts.count(None) != 1:
            continue
        index = parts.index(None)
        prefix, suffix = "".join(parts[:index]), "".join(parts[index + 1 :])
        rows = rows_by_type.get(obj.object_type, [])
        if (
            rows
            and source_counts.get(obj.object_type) == len(rows)
            and all(
                row.get("source_table") == obj.source_table
                and _finite_numeric_key(row.get("source_pk"), prefix, suffix)
                for row in rows
            )
        ):
            targets.add(obj.source_table)
    return targets


def _identity_parts(node):
    if isinstance(node, (exp.Cast, exp.Paren)):
        return _identity_parts(node.this)
    if isinstance(node, exp.DPipe):
        left, right = _identity_parts(node.left), _identity_parts(node.right)
        return None if left is None or right is None else left + right
    if isinstance(node, exp.Column):
        return [None]
    if isinstance(node, exp.Literal) and node.is_string:
        return [node.this]
    return None


def _finite_numeric_key(value, prefix, suffix):
    if (
        not isinstance(value, str)
        or not value.startswith(prefix)
        or not value.endswith(suffix)
    ):
        return False
    end = len(value) - len(suffix) if suffix else len(value)
    raw = value[len(prefix) : end]
    if not re.fullmatch(
        r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", raw
    ):
        return False
    try:
        return Decimal(raw).is_finite()
    except InvalidOperation:
        return False


def _primary_key(table):
    if table is None:
        return []
    return list(table.primary_key) or [
        c.name for c in table.columns if c.is_primary_key
    ]


def _pk_identity(expression, table):
    """Allow a scalar PK, text cast and fixed literal namespace, not lossy functions."""
    keys = _primary_key(table)
    if len(keys) != 1:
        return False
    try:
        parsed = parse_one(expression, read="sqlite")
    except ParseError:
        return False
    allowed = (
        exp.Column,
        exp.Identifier,
        exp.Literal,
        exp.Cast,
        exp.DataType,
        exp.Paren,
        exp.DPipe,
    )
    if any(not isinstance(n, allowed) for n in parsed.walk()):
        return False
    columns = list(parsed.find_all(exp.Column))
    if len(columns) != 1:
        return False
    column = columns[0]
    if column.table != table.name or column.name != keys[0]:
        return False
    return all(
        n.to.is_type(exp.DataType.Type.TEXT, exp.DataType.Type.VARCHAR)
        for n in parsed.find_all(exp.Cast)
    )


def _sql_signature(sql):
    try:
        parsed = parse_one(sql, read="sqlite")
    except (ParseError, TypeError):
        return None
    for identifier in parsed.find_all(exp.Identifier):
        identifier.set("quoted", False)
    return parsed.sql(dialect="sqlite")


def _join_signature(condition):
    """Equality direction and AND order do not change a declared composite FK."""
    try:
        parsed = parse_one(condition, read="sqlite")
    except (ParseError, TypeError):
        return None
    terms = list(parsed.flatten()) if isinstance(parsed, exp.And) else [parsed]
    result = []
    for term in terms:
        if not (
            isinstance(term, exp.EQ)
            and isinstance(term.left, exp.Column)
            and isinstance(term.right, exp.Column)
        ):
            return None
        result.append(
            tuple(
                sorted(
                    (_sql_signature(term.left.sql()), _sql_signature(term.right.sql()))
                )
            )
        )
    return tuple(sorted(result))
