"""Controller-owned rare-family evidence; no semantic mappings or free SQL."""

import json
import re

from app.evidence.models import JsonReferenceFocus
from app.validation.json_references import describe_json

_SENSITIVE = ("password", "secret", "token", "private_key", "credential", "api_key")


def observed_reference_focus(schema, table_name, column, value):
    focus = JsonReferenceFocus.model_validate(value)
    if any(word in (table_name + "." + column).lower() for word in _SENSITIVE):
        raise ValueError("Sensitive columns cannot receive a focused JSON probe.")
    profiles = schema.get_table(table_name).metadata.get("json_structure_profiles", [])
    if not any(
        profile.get("column") == column
        and any(
            family.get("array_path") == focus.array_path
            and family.get("value_prefix") == focus.value_prefix
            and family.get("sample_ids")
            for family in profile.get("reference_family_hypotheses", [])
        )
        for profile in profiles
    ):
        raise ValueError(
            "Reference focus must match an observed family on this column/path."
        )
    return focus


def focused_json_sql(table, column, limit):
    quoted = '"' + column.replace('"', '""') + '"'
    source = '"' + table.replace('"', '""') + '"'
    return (
        f"SELECT {quoted} AS json_value, COUNT(*) AS frequency "
        f"FROM {source} WHERE {quoted} IS NOT NULL AND {quoted} LIKE ? ESCAPE ? "
        f"GROUP BY {quoted} ORDER BY frequency DESC, {quoted} ASC LIMIT {limit}"
    )


def focused_json_parameters(focus):
    prefix = (
        focus.value_prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    )
    # Lexical candidate filter only. The summarizer verifies the exact array path
    # and literal family; other paths, malformed JSON and categories earn no IDs.
    return ['%"' + prefix + "%", "\\"]


def focused_json_metrics(raw):
    focus = raw.reference_focus
    assert focus is not None
    values, weights = [], []
    exact_cells = lexical_false_positives = oversized = 0
    element_limit_reached = False
    for row in raw.rows[:100]:
        value, weight = row.get("json_value"), row.get("frequency", 1)
        if not isinstance(value, str) or len(value.encode("utf-8")) > 16384:
            oversized += 1
            continue
        try:
            payload = json.loads(value)
        except (TypeError, ValueError):
            lexical_false_positives += 1
            continue
        array = payload
        for key in focus.array_path.removeprefix("$").split(".")[1:]:
            array = array.get(key) if isinstance(array, dict) else None
        if not isinstance(array, list):
            lexical_false_positives += 1
            continue
        element_limit_reached |= len(array) > 100
        ids = [
            item
            for item in array[:100]
            if isinstance(item, str)
            and item.startswith(focus.value_prefix)
            and len(item) <= 256
            and re.fullmatch(re.escape(focus.value_prefix) + r"[0-9]+", item)
        ]
        if not ids:
            lexical_false_positives += 1
            continue
        exact_cells += 1
        wrapped = ids
        for key in reversed(focus.array_path.removeprefix("$").split(".")[1:]):
            wrapped = {key: wrapped}
        values.append(json.dumps(wrapped, separators=(",", ":")))
        weights.append(weight)
    structure = describe_json(values, frequencies=weights)
    for family in structure["reference_family_hypotheses"]:
        family["focused_probe_completed"] = True
    return {
        "reference_focus": focus.model_dump(mode="json"),
        "values_returned": len(raw.rows),
        "exact_path_cells_in_bounded_result": exact_cells,
        "lexical_false_positive_cells": lexical_false_positives,
        "oversized_cells_not_interpreted": oversized,
        "truncated": raw.truncated,
        "interpretation_limits_reached": len(raw.rows) > 100
        or element_limit_reached
        or bool(oversized),
        "complete_source_identity_coverage": False,
        "structure": structure,
        "interpretation": (
            "Focused bounded literal-ID observations, not complete cardinalities "
            "or proof of business meaning. The lexical SQL filter is verified at the "
            "exact array path; an empty result does not prove source absence."
        ),
    }


def merge_focused_reference_summary(schema, request, summary):
    """Merge only after registry verification; retain every unrelated observation.

    Copy the table/list before mutation, so validation-only shallow schema copies
    used by the saved-outcome loader cannot mutate the caller's schema profiles.
    """
    value = request.parameters.get("reference_focus")
    if value is None:
        return
    table_name = request.tables[0]
    column = request.columns[table_name][0]
    focus = observed_reference_focus(schema, table_name, column, value)
    metrics = summary.metrics
    if metrics.get("reference_focus") != focus.model_dump(mode="json"):
        raise ValueError("Focused summary does not match the verified request.")
    incoming = next(
        (
            family
            for family in metrics.get("structure", {}).get(
                "reference_family_hypotheses", []
            )
            if family["array_path"] == focus.array_path
            and family["value_prefix"] == focus.value_prefix
        ),
        None,
    )
    index = next(i for i, table in enumerate(schema.tables) if table.name == table_name)
    table = schema.tables[index].model_copy(deep=True)
    profile = next(
        p for p in table.metadata["json_structure_profiles"] if p["column"] == column
    )
    family = next(
        f
        for f in profile["reference_family_hypotheses"]
        if f["array_path"] == focus.array_path
        and f["value_prefix"] == focus.value_prefix
    )
    if incoming:
        for key in (
            "distinct_sample_id_count",
            "repeated_sample_id_count",
            "observed_cell_count",
            "sample_occurrences",
        ):
            family[key] = max(family.get(key, 0), incoming.get(key, 0))
        family["sample_ids"] = sorted(
            set(family.get("sample_ids", [])) | set(incoming.get("sample_ids", []))
        )[:4]
    family.update(
        focused_probe_completed=True,
        focused_probe_evidence_id=summary.evidence_id,
        focused_probe_summary_id=summary.summary_id,
        complete_source_identity_coverage=False,
    )
    profile["complete"] = False
    schema.tables = list(schema.tables)
    schema.tables[index] = table
