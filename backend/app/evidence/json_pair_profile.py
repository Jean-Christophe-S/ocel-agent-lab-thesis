"""Bounded literal JSON family-pair statistics, never business O2O assertions.

This probe samples distinct source JSON cells. It preserves same-cell/path
membership and only counts a pair when each family has exactly one distinct
literal ID. Observed FD/cardinality statistics are descriptive, not evidence of
global persistence or a business relationship. Query and return budgets remain
enforced by EvidenceSQLSandbox.
"""

import json
import re
from collections import Counter, defaultdict

from app.evidence.focused_reference import observed_reference_focus
from app.evidence.models import JsonReferencePairFocus

MAX_CELL_BYTES = 16_384
MAX_ARRAY_ELEMENTS = 100
MAX_RESULT_CELLS = 10_000


def observed_pair_focus(schema, table_name, column, value):
    focus = JsonReferencePairFocus.model_validate(value)
    for prefix in (focus.left_value_prefix, focus.right_value_prefix):
        observed_reference_focus(
            schema,
            table_name,
            column,
            {
                "array_path": focus.array_path,
                "value_prefix": prefix,
            },
        )
    return focus


def json_pair_sql(table, column, limit):
    quoted = '"' + column.replace('"', '""') + '"'
    source = '"' + table.replace('"', '""') + '"'
    return (
        f"SELECT {quoted} AS json_value, COUNT(*) AS frequency, "
        f"(SELECT COUNT({quoted}) AS total_non_null_rows FROM {source} LIMIT 1) "
        "AS total_non_null_rows, "
        f"(SELECT COUNT(DISTINCT {quoted}) AS distinct_non_null_cells "
        f"FROM {source} LIMIT 1) "
        "AS distinct_non_null_cells "
        f"FROM {source} WHERE {quoted} IS NOT NULL GROUP BY {quoted} "
        f"ORDER BY frequency DESC, {quoted} ASC LIMIT {limit}"
    )


def json_pair_metrics(raw):
    focus = raw.reference_pair_focus
    if focus is None:
        raise ValueError("JSON pair statistics require verified typed pair focus.")
    counts = Counter()
    pairs = Counter()
    left_targets, right_sources = defaultdict(set), defaultdict(set)
    weighted_pairs = Counter()
    declared_total = {r.get("total_non_null_rows") for r in raw.rows}
    declared_distinct = {r.get("distinct_non_null_cells") for r in raw.rows}
    total = next(iter(declared_total)) if len(declared_total) == 1 else None
    distinct = next(iter(declared_distinct)) if len(declared_distinct) == 1 else None
    limits_reached = len(raw.rows) > MAX_RESULT_CELLS
    left_pattern = re.compile(re.escape(focus.left_value_prefix) + r"[0-9]+")
    right_pattern = re.compile(re.escape(focus.right_value_prefix) + r"[0-9]+")
    for row in raw.rows[:MAX_RESULT_CELLS]:
        weight = row.get("frequency")
        if isinstance(weight, bool) or not isinstance(weight, int) or weight < 1:
            counts["invalid_frequency_cells"] += 1
            continue
        counts["rows_in_bounded_result"] += weight
        value = row.get("json_value")
        if not isinstance(value, str) or len(value.encode("utf-8")) > MAX_CELL_BYTES:
            counts["oversized_or_non_text_cells"] += 1
            limits_reached = True
            continue
        try:
            array = json.loads(value)
        except (TypeError, ValueError):
            counts["invalid_json_cells"] += 1
            continue
        for key in focus.array_path.removeprefix("$").split(".")[1:]:
            array = array.get(key) if isinstance(array, dict) else None
        if not isinstance(array, list):
            counts["wrong_path_or_non_array_cells"] += 1
            continue
        if len(array) > MAX_ARRAY_ELEMENTS:
            counts["over_element_limit_cells"] += 1
            limits_reached = True
            continue
        left = {
            v
            for v in array
            if isinstance(v, str) and len(v) <= 256 and left_pattern.fullmatch(v)
        }
        right = {
            v
            for v in array
            if isinstance(v, str) and len(v) <= 256 and right_pattern.fullmatch(v)
        }
        counts["exact_array_cells"] += 1
        counts["left_present_source_rows"] += weight * bool(left)
        counts["right_present_source_rows"] += weight * bool(right)
        if not left or not right:
            counts["missing_endpoint_source_rows"] += weight
            continue
        if len(left) != 1 or len(right) != 1:
            counts["ambiguous_endpoint_source_rows"] += weight
            continue
        a, b = next(iter(left)), next(iter(right))
        counts["exact_one_per_family_source_rows"] += weight
        pairs[a, b] += 1
        weighted_pairs[a, b] += weight
        left_targets[a].add(b)
        right_sources[b].add(a)
    complete = (
        not raw.truncated
        and not limits_reached
        and isinstance(total, int)
        and not isinstance(total, bool)
        and isinstance(distinct, int)
        and not isinstance(distinct, bool)
        and distinct == len(raw.rows)
        and total == counts["rows_in_bounded_result"]
        and not counts["invalid_frequency_cells"]
        and not counts["invalid_json_cells"]
        and not counts["wrong_path_or_non_array_cells"]
    )
    left_violating = {a for a, targets in left_targets.items() if len(targets) > 1}
    right_violating = {b for b, sources in right_sources.items() if len(sources) > 1}
    metrics = {
        "reference_pair_focus": focus.model_dump(mode="json"),
        "cells_returned": len(raw.rows),
        "source_non_null_rows": total,
        "source_distinct_non_null_cells": distinct,
        **dict(counts),
        "distinct_exact_pairs_in_bounded_result": len(pairs),
        "distinct_left_ids_in_bounded_result": len(left_targets),
        "distinct_right_ids_in_bounded_result": len(right_sources),
        "left_to_right_violating_ids_in_bounded_result": len(left_violating),
        "right_to_left_violating_ids_in_bounded_result": len(right_violating),
        "left_to_right_violation_source_rows_in_bounded_result": sum(
            n for (a, b), n in weighted_pairs.items() if a in left_violating
        ),
        "right_to_left_violation_source_rows_in_bounded_result": sum(
            n for (a, b), n in weighted_pairs.items() if b in right_violating
        ),
        "maximum_targets_per_left_in_bounded_result": max(
            map(len, left_targets.values()), default=0
        ),
        "maximum_sources_per_right_in_bounded_result": max(
            map(len, right_sources.values()), default=0
        ),
        "pair_examples": [
            {"left_id": a, "right_id": b, "source_rows": weighted_pairs[a, b]}
            for a, b in sorted(pairs)[:4]
        ],
        "complete_source_profile": complete,
        "complete_unambiguous_pair_profile": complete
        and not counts["ambiguous_endpoint_source_rows"],
        "truncated": raw.truncated,
        "interpretation_limits_reached": limits_reached,
        "business_meaning": "unverified",
        "persistent_relationship_proven": False,
        "interpretation": (
            "Same-row/path literal associations only. FD/cardinality counts cover "
            "the bounded observations; no global FD or persistent business "
            "relationship is asserted. Missing endpoints and multiple endpoints "
            "remain explicit; no clique pairs are manufactured."
        ),
    }
    for key in (
        "rows_in_bounded_result",
        "exact_one_per_family_source_rows",
        "ambiguous_endpoint_source_rows",
        "missing_endpoint_source_rows",
    ):
        metrics.setdefault(key, 0)
    return metrics


def merge_pair_summary(schema, request, summary):
    value = request.parameters.get("reference_pair_focus")
    if value is None:
        return
    table_name, column = request.tables[0], request.columns[request.tables[0]][0]
    focus = observed_pair_focus(schema, table_name, column, value)
    if summary.metrics.get("reference_pair_focus") != focus.model_dump(mode="json"):
        raise ValueError("Pair summary does not match the verified request.")
    index = next(i for i, table in enumerate(schema.tables) if table.name == table_name)
    table = schema.tables[index].model_copy(deep=True)
    profiles = list(table.metadata.get("json_pair_dependency_profiles", []))
    profiles = [
        p
        for p in profiles
        if not (
            p.get("column") == column
            and p.get("reference_pair_focus") == focus.model_dump(mode="json")
        )
    ]
    profiles.append(
        {
            "column": column,
            **summary.metrics,
            "evidence_id": summary.evidence_id,
            "summary_id": summary.summary_id,
        }
    )
    table.metadata["json_pair_dependency_profiles"] = profiles
    schema.tables = list(schema.tables)
    schema.tables[index] = table
