"""Regression guard for repair: retain source events and unaffected facts."""

import json
from collections import Counter


def compare_repair_facts(
    before_results, after_results, before_blueprint, after_blueprint,
    *, object_domain_witness=None, source_sha256=None,
):
    if any(
        r.success and len(r.materialized_rows or r.preview_rows) != r.row_count
        for r in [*before_results, *after_results]
    ):
        return {
            "passed": False,
            "reason": (
                "Complete materialized rows are required; "
                "previews cannot prove preservation."
            ),
        }

    def tables(results):
        return {
            r.intermediate_table_name: r.materialized_rows or r.preview_rows
            for r in results
            if r.success
        }

    before, after = tables(before_results), tables(after_results)
    provenance_moves = set()
    if object_domain_witness is not None:
        from app.validation.object_domain_repair import (
            complete_rows,
            witnessed_provenance_move,
        )

        rows = complete_rows(before_results)
        if rows is not None:
            provenance_moves = witnessed_provenance_move(
                rows, before_blueprint, after_blueprint,
                object_domain_witness, source_sha256,
                after_rows=complete_rows(after_results),
            )
    old = {
        m.event_type: m.model_dump(mode="json") for m in before_blueprint.event_mappings
    }
    new = {
        m.event_type: m.model_dump(mode="json") for m in after_blueprint.event_mappings
    }
    affected = {key for key in set(old) | set(new) if old.get(key) != new.get(key)}

    def identities(rows):
        return {
            (
                row.get("event_type"),
                row.get("source_table"),
                row.get("source_pk", row.get("event_id")),
            )
            for row in rows
        }

    lost_events = identities(before.get("events", [])) - identities(
        after.get("events", [])
    )
    ignored_before = {
        row.get("event_id")
        for row in before.get("events", [])
        if row.get("event_type") in affected
    }
    ignored_after = {
        row.get("event_id")
        for row in after.get("events", [])
        if row.get("event_type") in affected
    }

    def facts(rows, ignored, table):
        def comparable(row):
            if table == "objects" and row.get("object_type") in provenance_moves:
                return {key: value for key, value in row.items()
                        if key not in {"source_table", "source_pk"}}
            return row

        return Counter(
            json.dumps(comparable(row), sort_keys=True, default=str)
            for row in rows
            if "event_id" not in row or row.get("event_id") not in ignored
        )

    lost = {}
    for name, rows in before.items():
        removed = facts(rows, ignored_before, name) - facts(
            after.get(name, []), ignored_after, name
        )
        if removed:
            lost[name] = sum(removed.values())
    additions = {
        name: sum((facts(rows, set(), name) - facts(
            before.get(name, []), set(), name)).values())
        for name, rows in after.items()
    }
    return {
        "added_fact_counts": additions,
        "warning_reduction_is_not_information_gain": True,
        "passed": not lost_events and not lost,
        "lost_source_event_count": len(lost_events),
        "lost_unaffected_facts": lost,
        "affected_event_types": sorted(affected),
        "witnessed_object_provenance_moves": sorted(provenance_moves),
        "basis": "Full source-event identity and unchanged-fact checks; no GT",
    }
