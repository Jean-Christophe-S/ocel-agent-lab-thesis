"""Typed JSON expansion shared by deterministic object and E2O compilation."""

import json
import re
from collections import Counter


def describe_json(values, *, frequencies=None):
    """Bounded identity observations. Prefixes never prove business meanings.

    Frequencies describe repeated source cells when the caller profiles grouped
    values; duplicate strings inside one array do not establish repeated rows.
    """
    paths, families = Counter(), Counter()
    family_values, identity_cells, weighted_cells = {}, {}, Counter()
    valid = invalid = 0

    def walk(value, path, cell_id, weight, depth=0):
        if depth > 4:
            return
        if isinstance(value, list):
            paths[path] += 1
            for item in value[:100]:
                if isinstance(item, str):
                    match = re.fullmatch(
                        r"([A-Za-z][A-Za-z0-9._:/-]*[-:/_])[0-9]+", item
                    )
                    if match and len(item) <= 256:
                        key = (path, match[1])
                        families[key] += 1
                        family_values.setdefault(key, set()).add(item)
                        identity_cells.setdefault((key, item), set()).add(cell_id)
                        weighted_cells[(key, item, cell_id)] = weight
                elif isinstance(item, dict):
                    walk(item, path + "[]", cell_id, weight, depth + 1)
        elif isinstance(value, dict):
            for key, item in list(value.items())[:64]:
                if any(
                    s in key.lower()
                    for s in ("password", "secret", "token", "private_key")
                ):
                    continue
                if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
                    walk(item, path + "." + key, cell_id, weight, depth + 1)

    for cell_id, value in enumerate(values[:100]):
        if not isinstance(value, str) or len(value) > 16384:
            continue
        try:
            parsed = json.loads(value)
        except (TypeError, ValueError):
            invalid += 1
            continue
        valid += 1
        frequency = (
            frequencies[cell_id] if frequencies and cell_id < len(frequencies) else 1
        )
        weight = min(1_000_000, max(1, frequency)) if type(frequency) is int else 1
        walk(parsed, "$", cell_id, weight)
    return {
        "valid_samples": valid,
        "invalid_samples": invalid,
        "array_paths": sorted(paths)[:32],
        "reference_family_hypotheses": [
            {
                "array_path": path,
                "value_prefix": prefix,
                "sample_occurrences": count,
                "distinct_sample_id_count": len(family_values[(path, prefix)]),
                "sample_ids": sorted(family_values[(path, prefix)])[:4],
                "repeated_sample_id_count": sum(
                    sum(weighted_cells[(key, value, cell)] for cell in cells) > 1
                    for (key, value), cells in identity_cells.items()
                    if key == (path, prefix)
                ),
                "observed_cell_count": len(
                    set().union(
                        *(
                            cells
                            for (key, _), cells in identity_cells.items()
                            if key == (path, prefix)
                        )
                    )
                ),
                "business_meaning": "unverified",
            }
            for (path, prefix), count in families.most_common(32)
        ],
        "complete": False,
        "interpretation": (
            "Bounded literal identity observations; inspect reference context. "
            "Identity preservation and business-name verification are separate "
            "decisions. Counts are sampled, not complete source counts."
        ),
    }


def reference_sql(source):
    """Compile a guarded array expansion with a literal prefix filter."""
    from app.agents.sql_generation import _literal

    col = f'"{source.source_table}"."{source.json_column}"'
    path = _literal(source.array_path)
    safe = f"CASE WHEN json_valid({col}) THEN {col} ELSE 'null' END"
    array = (
        f"CASE WHEN json_type({safe}, {path}) = 'array' "
        f"THEN json_extract({safe}, {path}) ELSE '[]' END"
    )
    join = f"JOIN json_each({array}) AS __ocel_reference ON 1=1"
    where = "__ocel_reference.type = 'text' AND length(__ocel_reference.value) > 0"
    if source.value_prefix is not None:
        prefix = _literal(source.value_prefix)
        where += f" AND substr(__ocel_reference.value, 1, length({prefix})) = {prefix}"
    return join, where


def scalar_reference_column(obj, link):
    """A literal scalar binding into an existing JSON identity union.

    This recognizes syntax only, not endpoint membership or business semantics.
    Never reinterpret an array column or computed expression as a scalar ID.
    """
    if not obj.reference_sources:
        return None
    from sqlglot import exp, parse_one
    from sqlglot.errors import ParseError

    try:
        column = parse_one(link.object_id_expression, read="sqlite")
    except ParseError:
        return None
    if not isinstance(column, exp.Column) or len(column.parts) != 2:
        return None
    result = (column.table, column.name)
    if result in {(s.source_table, s.json_column) for s in obj.reference_sources}:
        return None
    return result


def validate_reference_mappings(schema, blueprint, *, citation_errors=None):
    """Reject unsupported combinations instead of silently changing their meaning."""
    from app.domain.object_identity import validate_identity_aliases
    from app.evidence.registry import validate_activity_abstraction_citations
    from app.validation.explicit_o2o import (
        ExplicitRelationCitationError,
        validate_explicit_relation_source,
    )
    from app.validation.json_o2o import validate_json_relation_source
    from app.validation.json_relation_contract import sensitive_json_path

    validate_identity_aliases(schema, blueprint)

    deferred_error = None
    for relation in blueprint.object_to_object_mappings:
        try:
            validate_explicit_relation_source(schema, relation)
        except ExplicitRelationCitationError as exc:
            # Only the reporting validator may collect scoped failures. Compiler
            # callers stay strict and immediately reject the same source contract.
            if citation_errors is None:
                raise
            citation_errors.append(exc)
        except (ValueError, KeyError) as exc:
            if citation_errors is None:
                raise
            # Reporting one unrelated source-contract error must not hide later
            # addressable citation failures. Preserve the original failure too.
            if deferred_error is None:
                deferred_error = exc
    if deferred_error is not None:
        raise deferred_error
    for relation in blueprint.object_to_object_mappings:
        validate_json_relation_source(schema, relation)
    validate_activity_abstraction_citations(schema, blueprint)
    events = {e.event_type: e for e in blueprint.event_mappings}
    known = None
    for obj in blueprint.object_mappings:
        if not obj.reference_sources:
            continue
        first = obj.reference_sources[0]
        if (
            obj.source_table != first.source_table
            or obj.object_id_expression != f"{first.source_table}.{first.json_column}"
        ):
            raise ValueError(
                "Reference object source/id must identify its first JSON source column."
            )
        for source in obj.reference_sources:
            # Saved artifacts/model_copy updates also need the runtime guard.
            if len(source.array_path) > 256 or sensitive_json_path(source.array_path):
                raise ValueError(
                    "JSON references cannot use sensitive or overlong paths."
                )
            if source.json_column not in schema.column_names(source.source_table):
                raise ValueError("JSON reference source column does not exist.")
            from app.validation.schema_evidence import build_schema_evidence_catalog

            if known is None:
                known = build_schema_evidence_catalog(schema).available_evidence_ids
                known.update(
                    f"column:{t.name}.{c.name}"
                    for t in schema.tables
                    for c in t.columns
                )
            from app.evidence.registry import trusted_probe_ids

            scoped_known = known | trusted_probe_ids(
                schema,
                source_table=source.source_table,
                source_column=source.json_column,
            )
            if not set(source.evidence_references) <= scoped_known:
                raise ValueError("JSON reference mapping cites unknown evidence.")
        if any(
            a.target_scope == "object" and a.target_type == obj.object_type
            for a in blueprint.attribute_mappings
        ):
            raise ValueError(
                "JSON reference object attributes require an explicit enrichment "
                "mapping; not yet supported."
            )
        if any(
            obj.object_type in (r.source_object_type, r.target_object_type)
            and r.relation_source is None
            and r.json_relation_source is None
            for r in blueprint.object_to_object_mappings
        ):
            raise ValueError(
                "JSON co-occurrence does not establish O2O semantics; "
                "reference O2O enrichment is not yet supported."
            )
        for link in blueprint.event_to_object_mappings:
            if link.object_type != obj.object_type:
                continue
            event = events[link.event_type]
            scalar = scalar_reference_column(obj, link)
            if scalar is not None:
                table, column = scalar
                if (table not in schema.table_names
                        or column not in schema.column_names(table)):
                    raise ValueError(
                        "Scalar reference E2O source column does not exist."
                    )
                if table != event.source_table and not link.join_path:
                    raise ValueError(
                        "Cross-table scalar reference E2O needs a join path."
                    )
                # Actual catalog path/steps are checked by the normal relation
                # validator. Full materialization must find every scalar ID in
                # the existing object union; no implicit objects or orphan filter.
                continue
            sources = [
                s for s in obj.reference_sources if s.source_table == event.source_table
            ]
            if (
                not sources
                or link.join_path
                or link.object_id_expression
                not in {f"{s.source_table}.{s.json_column}" for s in sources}
            ):
                raise ValueError(
                    "Reference E2O must name a JSON column on the event's source row "
                    "without a join path, or a direct existing scalar identity "
                    "column with a checked path for cross-table bindings."
                )
