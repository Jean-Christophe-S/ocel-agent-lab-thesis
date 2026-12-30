"""Keep earlier source observations visible when bounded samples change."""

from collections import Counter

from app.validation.o2o_inventory import build_o2o_candidate_inventory


def current_o2o_candidate_inventory(schema, *, scope_tables=None):
    requested = set(schema.table_names if scope_tables is None else scope_tables)
    unknown = requested - set(schema.table_names)
    scope = requested & set(schema.table_names)
    current = build_o2o_candidate_inventory(schema, scope_tables=scope)
    current["unknown_scope_tables"] = sorted(unknown)
    current["deferred_sources"].extend(
        {"source_table": table, "reason": "unknown_scope_table_not_inspected"}
        for table in sorted(unknown)
    )
    stored = schema.metadata.get("o2o_candidate_inventory", {})
    prior = stored.get("items", []) if isinstance(stored, dict) else []
    fresh = {item["item_id"]: item for item in current["items"]}
    for item in prior:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("item_id"), str)
            or item.get("source_table") not in scope
        ):
            continue
        if item.get("target_table") and item["target_table"] not in scope:
            continue
        # Persist only previously observed source recipes; this does not import
        # arbitrary metadata claims of semantic correctness or verification.
        if item.get("item_id") not in fresh and item.get("status") == "candidate":
            fresh[item["item_id"]] = {**item, "historical_source_observation": True}
    union = list(fresh.values())
    current["truncated_candidate_count"] += max(0, len(union) - 200)
    current["truncated"] = current["truncated_candidate_count"] > 0
    current["items"] = union[:200]
    current["counts"] = dict(Counter(i["kind"] for i in current["items"]))
    current["returned_candidate_count"] = len(current["items"])
    current["historical_candidate_count"] = sum(
        bool(i.get("historical_source_observation")) for i in current["items"]
    )
    current["candidate_total_count"] = (
        len(current["items"]) + current["truncated_candidate_count"]
    )
    return current
