"""Schema-only relationship intent, never factual edges from empty tables."""

from __future__ import annotations

import hashlib
import json
import re
from itertools import product

from app.domain.models import SchemaContext

_SENSITIVE = ("password", "secret", "token", "private_key", "credential", "api_key")
_KEY_SUFFIXES = {"id", "no", "key", "ref", "uuid", "number"}
_MAX_TABLE_PAIRS = 4096
_MAX_COLUMNS_PER_TABLE = 128
_MAX_KEY_WIDTH = 6
_MAX_BINDINGS_PER_TARGET = 8


def _sensitive(name):
    return any(word in name.casefold() for word in _SENSITIVE)


def _tokens(name):
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    return [token.casefold() for token in re.split(r"[^A-Za-z0-9]+", name) if token]


def _affinity(data_type):
    value = data_type.upper()
    if "INT" in value:
        return "integer"
    if any(token in value for token in ("CHAR", "CLOB", "TEXT")):
        return "text"
    if any(token in value for token in ("REAL", "FLOA", "DOUB")):
        return "real"
    if "BLOB" in value or not value:
        return "unknown"
    return "numeric"


def _compatible(left, right):
    a, b = _affinity(left), _affinity(right)
    if "unknown" in (a, b):
        return False
    return a == b or {a, b} <= {"integer", "real", "numeric"}


def _role_aliases(table_name, key_name):
    """Only table-qualified identifier names, not arbitrary suffix equality."""
    table, key = _tokens(table_name), _tokens(key_name)
    if not table or not key or key[-1] not in _KEY_SUFFIXES:
        return set()
    stem, suffix = key[:-1], key[-1]
    if not stem:
        return {"_".join([*table, suffix])}
    if len(table) >= len(stem) and table[-len(stem) :] == stem:
        return {"_".join([*table, suffix])}
    return set()


def _id(source, columns, target, keys):
    recipe = json.dumps([source, columns, target, keys], separators=(",", ":"))
    return "schema_relation_hint:" + hashlib.sha256(recipe.encode()).hexdigest()[:20]


def build_schema_relation_hints(schema: SchemaContext, maximum_hints: int = 80) -> dict:
    """Bounded schema-context appendix, independent of extraction scope and data.

    Empty tables can describe intended roles and composite keys. They establish
    no populated endpoint, association occurrence, join coverage or business
    predicate. Source-bound data proof remains required for every real mapping.
    """
    if type(maximum_hints) is not int or maximum_hints < 1:
        raise ValueError("maximum_hints must be a positive integer")
    tables = sorted(schema.tables, key=lambda table: table.name)
    records = {}
    deferred = []
    considered_pairs = 0
    candidate_binding_count = 0
    search_truncated = False
    declared = [*schema.foreign_keys, *(fk for t in tables for fk in t.foreign_keys)]
    declared_recipes = {
        (
            fk.source_table,
            tuple(fk.source_columns),
            fk.target_table,
            tuple(fk.target_columns),
        )
        for fk in declared
    }

    for source in tables:
        if _sensitive(source.name):
            deferred.append(
                {"source_table": source.name, "reason": "sensitive_schema_context"}
            )
            continue
        eligible_columns = [
            column
            for column in sorted(source.columns, key=lambda c: c.name)
            if not _sensitive(column.name)
        ]
        if len(eligible_columns) > _MAX_COLUMNS_PER_TABLE:
            deferred.append(
                {
                    "source_table": source.name,
                    "reason": "source_column_budget_exhausted",
                }
            )
            search_truncated = True
        columns = eligible_columns[:_MAX_COLUMNS_PER_TABLE]
        for target in tables:
            if (
                source.name == target.name
                or _sensitive(target.name)
                or not target.primary_key
            ):
                continue
            if considered_pairs >= _MAX_TABLE_PAIRS:
                search_truncated = True
                break
            considered_pairs += 1
            keys = list(target.primary_key)
            if len(keys) > _MAX_KEY_WIDTH or any(_sensitive(key) for key in keys):
                deferred.append(
                    {
                        "target_table": target.name,
                        "reason": "target_key_not_interpreted",
                    }
                )
                search_truncated = True
                continue
            target_columns = {column.name: column for column in target.columns}
            choices = []
            for key in keys:
                aliases = _role_aliases(target.name, key)
                declared_columns = {
                    fk.source_columns[fk.target_columns.index(key)]
                    for fk in declared
                    if fk.source_table == source.name
                    and fk.target_table == target.name
                    and set(fk.target_columns) == set(keys)
                }
                options = []
                for column in columns:
                    normalized = "_".join(_tokens(column.name))
                    exact = column.name.casefold() == key.casefold()
                    alias = normalized in aliases or any(
                        normalized.endswith("_" + name) for name in aliases
                    )
                    if (
                        exact or alias or column.name in declared_columns
                    ) and _compatible(column.data_type, target_columns[key].data_type):
                        options.append(
                            (
                                column.name,
                                "declared_foreign_key_column"
                                if column.name in declared_columns
                                else "exact_column_name"
                                if exact
                                else "table_qualified_role_alias",
                            )
                        )
                if not options:
                    break
                choices.append(options)
            if len(choices) != len(keys):
                continue
            combinations = 1
            for options in choices:
                combinations *= len(options)
            candidate_binding_count += combinations
            if combinations > _MAX_BINDINGS_PER_TARGET:
                deferred.append(
                    {
                        "source_table": source.name,
                        "target_table": target.name,
                        "reason": "endpoint_binding_budget_exhausted",
                        "candidate_bindings": combinations,
                    }
                )
                search_truncated = True
            for index, binding in enumerate(product(*choices)):
                if index >= _MAX_BINDINGS_PER_TARGET:
                    break
                source_columns = [name for name, _ in binding]
                if len(source_columns) != len(set(source_columns)):
                    continue
                recipe = (source.name, tuple(source_columns), target.name, tuple(keys))
                containment = set(source_columns) < set(source.primary_key)
                shared_pk = set(source_columns) == set(source.primary_key)
                exact = all(basis == "exact_column_name" for _, basis in binding)
                declared_key = recipe in declared_recipes
                item = {
                    "hint_id": _id(source.name, source_columns, target.name, keys),
                    "source_table": source.name,
                    "source_columns": source_columns,
                    "target_table": target.name,
                    "target_columns": keys,
                    "basis": "declared_foreign_key_schema"
                    if declared_key
                    else "complete_primary_key_containment"
                    if containment and exact
                    else "shared_complete_primary_key"
                    if shared_pk and exact
                    else "exact_column_to_complete_primary_key"
                    if exact
                    else "table_qualified_identifier_role_alias",
                    "source_row_count": source.row_count,
                    "target_row_count": target.row_count,
                    "empty_schema_context": source.row_count == 0
                    or target.row_count == 0,
                    "endpoint_binding_bases": [basis for _, basis in binding],
                    "source_primary_key": list(source.primary_key),
                    "target_primary_key_complete": True,
                    "evidence_references": sorted(
                        {
                            f"table:{source.name}",
                            f"table:{target.name}",
                            *(
                                f"column:{source.name}.{column}"
                                for column in source_columns
                            ),
                            *(f"column:{target.name}.{column}" for column in keys),
                        }
                    ),
                    "ambiguous_target_tables": [],
                    "alternative_endpoint_bindings": [],
                    "factual_relation_established": False,
                    "automatic_mapping_eligible": False,
                    "business_meaning": "unverified",
                    "join_coverage": "not_measured",
                    "requires_verification": [
                        "align_schema_concepts_with_observed_source_identity_families",
                        "populated_source_endpoint_and_role_evidence",
                        "complete_composite_identity_and_context_binding",
                    ],
                    "interpretation": (
                        "Schema relationship-intent hypothesis only. This table may "
                        "be empty; do not instantiate objects or events from it. "
                        "A shared ordinal column can refer to a different local "
                        "line or revision context. Verify actual populated-source "
                        "identities and roles before using any extraction mapping."
                    ),
                }
                records[recipe] = item
        if considered_pairs >= _MAX_TABLE_PAIRS:
            break

    hints = list(records.values())
    for item in hints:
        item["ambiguous_target_tables"] = sorted(
            {
                other["target_table"]
                for other in hints
                if other["source_table"] == item["source_table"]
                and other["source_columns"] == item["source_columns"]
                and other["target_table"] != item["target_table"]
            }
        )
        item["alternative_endpoint_bindings"] = sorted(
            [
                other["source_columns"]
                for other in hints
                if other["source_table"] == item["source_table"]
                and other["target_table"] == item["target_table"]
                and other["source_columns"] != item["source_columns"]
            ]
        )
        item["role_alias_caution"] = bool(
            item["alternative_endpoint_bindings"]
            or item["ambiguous_target_tables"]
            or "table_qualified_role_alias" in item["endpoint_binding_bases"]
        )
    hints.sort(
        key=lambda item: (
            item["basis"] != "declared_foreign_key_schema",
            item["basis"] != "complete_primary_key_containment",
            item["hint_id"],
        )
    )
    return {
        "policy_version": "schema-relation-intent:1.0",
        "hints": hints[:maximum_hints],
        "schema_table_count": len(tables),
        "empty_schema_table_count": sum(table.row_count == 0 for table in tables),
        "considered_table_pair_count": considered_pairs,
        "candidate_endpoint_binding_count": candidate_binding_count,
        "total_hint_count": len(hints),
        "returned_hint_count": min(len(hints), maximum_hints),
        "truncated_hint_count": max(0, len(hints) - maximum_hints),
        "search_truncated": search_truncated,
        "search_complete": not search_truncated,
        "complete_factual_relation_coverage": False,
        "deferred_schema_context": deferred,
        "budgets": {
            "maximum_hints": maximum_hints,
            "table_pairs": _MAX_TABLE_PAIRS,
            "columns_per_table": _MAX_COLUMNS_PER_TABLE,
            "primary_key_width": _MAX_KEY_WIDTH,
            "endpoint_bindings_per_target": _MAX_BINDINGS_PER_TARGET,
        },
        "queries": 0,
        "provider_calls": 0,
        "scope_policy": "context_only_does_not_expand_selected_extraction_scope",
        "interpretation": (
            "Schema context can guide sparse source-grounded relation investigation, "
            "including denormalized sources whose typed tables are empty. It proves "
            "no populated object, event, relationship or business predicate."
        ),
    }
