"""Offline source-identity diagnostics, without business-label equivalence.

Global object IDs require an explicit protocol assumption. Otherwise objects
require source-table/key provenance. Missing provenance never matches by accident.
Relations compare unique directed endpoint pairs, not qualifier meanings.
"""

import sqlite3
from collections import Counter
from datetime import UTC
from pathlib import Path

from app.validation.timestamps import parse_timestamp


def _quoted(value):
    return '"' + value.replace('"', '""') + '"'


def _present(value):
    return value is not None and value != ""


def _object_key(row, *, global_object_ids, partition):
    source_key = row.get("source_pk")
    if global_object_ids:
        # Never strip a label prefix or infer equivalence from numeric suffixes.
        value = source_key if _present(source_key) else row["ocel_id"]
        return ("global_object", str(value))
    if _present(row.get("source_table")) and _present(source_key):
        return ("source_object", str(row["source_table"]), str(source_key))
    return ("unprovenanced_object", partition, str(row["ocel_id"]))


def _aligned(key):
    return key[0] in {"global_object", "source_object", "source_event"}


def _aligned_fact(name, key):
    return (
        all(_aligned(endpoint) for endpoint in key)
        if name in {"e2o", "o2o"}
        else _aligned(key)
    )


def read_facts(path: Path, *, global_object_ids: bool = False):
    """Read facts without asserting order between equal timestamps.

    Opt-in global IDs require an established shared source namespace (ForgeFlow).
    Numeric primary keys from unrelated tables are not globally unique IDs.
    """
    path = path.resolve()
    partition = str(path)
    facts = {name: Counter() for name in ("objects", "events", "e2o", "o2o")}
    object_ids, event_ids, object_types, activities = {}, {}, Counter(), Counter()
    object_identity_groups, object_source_keys, event_times = {}, {}, Counter()
    objects_with_provenance = set()
    audit, relations = Counter(), {}
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as connection:
        connection.row_factory = sqlite3.Row
        for label, mapped in connection.execute("SELECT * FROM object_map_type"):
            for row in connection.execute(
                "SELECT * FROM " + _quoted("object_" + mapped)
            ):
                row = dict(row)
                object_id = str(row["ocel_id"])
                key = _object_key(
                    row, global_object_ids=global_object_ids, partition=partition
                )
                has_source_key = _present(row.get("source_pk"))
                has_full_provenance = has_source_key and _present(
                    row.get("source_table")
                )
                if has_full_provenance:
                    objects_with_provenance.add(object_id)
                if has_full_provenance or (global_object_ids and has_source_key):
                    object_source_keys.setdefault(object_id, set()).add(key)
                if object_id in object_ids:
                    audit["additional_object_attribute_rows"] += 1
                    continue
                object_ids[object_id] = key
                object_types[label] += 1
        for object_id, fallback_key in object_ids.items():
            keys = object_source_keys.get(object_id, set())
            if len(keys) > 1:
                audit["objects_with_inconsistent_provenance"] += 1
                key = ("ambiguous_object", partition, object_id)
            else:
                key = next(iter(keys)) if keys else fallback_key
            object_ids[object_id] = key
            object_identity_groups.setdefault(key, set()).add(object_id)
        audit["objects_without_source_provenance"] = len(object_ids) - len(
            objects_with_provenance
        )
        # Different IDs sharing one source/global identity cannot align safely.
        for key, ids in object_identity_groups.items():
            if len(ids) > 1:
                audit["object_identity_collision_groups"] += 1
                for object_id in ids:
                    object_ids[object_id] = ("ambiguous_object", partition, object_id)
        facts["objects"].update(object_ids.values())
        for label, mapped in connection.execute("SELECT * FROM event_map_type"):
            for row in connection.execute(
                "SELECT * FROM " + _quoted("event_" + mapped)
            ):
                row = dict(row)
                event_id = str(row["ocel_id"])
                record = row.get("source_record_id")
                if not _present(record):
                    record = row.get("source_pk")
                table = row.get("source_table")
                try:
                    # Accept SQLite's space separator, retain explicit timezone.
                    time = (
                        parse_timestamp(str(row["ocel_time"]).replace(" ", "T", 1))
                        .astimezone(UTC)
                        .isoformat()
                    )
                    event_times[time] += 1
                    key = (
                        ("source_event", str(table), str(record), time)
                        if _present(table) and _present(record)
                        else ("unprovenanced_event", partition, event_id, time)
                    )
                except ValueError:
                    audit["events_with_invalid_or_naive_timestamps"] += 1
                    key = ("invalid_timestamp", partition, event_id)
                if not (_present(table) and _present(record)):
                    audit["events_without_source_provenance"] += 1
                if event_id in event_ids:
                    audit["duplicate_event_id_rows"] += 1
                event_ids[event_id] = key
                facts["events"][key] += 1
                activities[label] += 1
        for name, sql, left_ids, right_ids in (
            (
                "e2o",
                "SELECT ocel_event_id, ocel_object_id, ocel_qualifier FROM event_object",
                event_ids,
                object_ids,
            ),
            (
                "o2o",
                "SELECT ocel_source_id, ocel_target_id, ocel_qualifier FROM object_object",
                object_ids,
                object_ids,
            ),
        ):
            raw_pairs, qualified_rows, canonical_pairs = Counter(), Counter(), {}
            missing = 0
            for left, right, qualifier in connection.execute(sql):
                left, right = str(left), str(right)
                missing += left not in left_ids or right not in right_ids
                pair = (left, right)
                canonical_pairs[pair] = (
                    left_ids.get(left, ("missing_endpoint", partition, name, left)),
                    right_ids.get(right, ("missing_endpoint", partition, name, right)),
                )
                raw_pairs[pair] += 1
                qualified_rows[(pair, qualifier)] += 1
            # Several qualifiers are not several structural endpoint facts.
            facts[name].update(canonical_pairs[pair] for pair in raw_pairs)
            relations[name] = {
                "raw_qualified_rows": sum(raw_pairs.values()),
                "unique_endpoint_pairs": len(raw_pairs),
                "unique_qualified_rows": len(qualified_rows),
                "additional_rows_for_same_endpoints": sum(raw_pairs.values())
                - len(raw_pairs),
                "exact_duplicate_qualified_rows": sum(qualified_rows.values())
                - len(qualified_rows),
                "rows_with_missing_endpoints": missing,
            }
    audit["events_sharing_timestamp"] = sum(n for n in event_times.values() if n > 1)
    audit["tied_timestamp_groups"] = sum(n > 1 for n in event_times.values())
    audit["source_event_keys_with_multiple_events"] = sum(
        n > 1 for key, n in facts["events"].items() if _aligned(key)
    )
    aligned_counts = {
        name: sum(n for key, n in counter.items() if _aligned_fact(name, key))
        for name, counter in facts.items()
    }
    return facts, {
        "object_types": dict(object_types),
        "activities": dict(activities),
        "alignment_audit": dict(audit),
        "aligned_fact_counts": aligned_counts,
        "relation_audit": relations,
        "global_object_ids_assumed": global_object_ids,
        "ordering_assumption": "none; timestamp ties are preserved",
    }


def counter_score(predicted, reference):
    matched = sum((predicted & reference).values())
    n_pred, n_ref = sum(predicted.values()), sum(reference.values())
    precision = matched / n_pred if n_pred else 0.0
    recall = matched / n_ref if n_ref else 0.0
    return {
        "tp": matched,
        "predicted": n_pred,
        "reference": n_ref,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0,
        "additional_unmatched_examples": [
            str(k) for k in (predicted - reference).keys()
        ][:10],
        "missing_examples": [str(k) for k in (reference - predicted).keys()][:10],
    }


def compare_reference(
    prediction: Path, reference: Path, *, global_object_ids: bool = False
):
    predicted, prediction_inventory = read_facts(
        prediction, global_object_ids=global_object_ids
    )
    expected, reference_inventory = read_facts(
        reference, global_object_ids=global_object_ids
    )
    components = {}
    for name in expected:
        score = counter_score(predicted[name], expected[name])
        score["alignment_complete"] = (
            prediction_inventory["aligned_fact_counts"][name] == score["predicted"]
            and reference_inventory["aligned_fact_counts"][name] == score["reference"]
        )
        score["score_available"] = score["alignment_complete"] and bool(
            score["predicted"] or score["reference"]
        )
        if not score["alignment_complete"]:
            # Metadata gaps are not evidence of zero semantic precision/recall.
            score.update(
                precision=None,
                recall=None,
                f1=None,
                unavailable_reason="Missing or ambiguous source identity/time provenance.",
            )
            aligned_predicted = Counter(
                {
                    key: n
                    for key, n in predicted[name].items()
                    if _aligned_fact(name, key)
                }
            )
            aligned_reference = Counter(
                {
                    key: n
                    for key, n in expected[name].items()
                    if _aligned_fact(name, key)
                }
            )
            score["tp"] = sum((aligned_predicted & aligned_reference).values())
        elif not score["score_available"]:
            score.update(
                precision=None,
                recall=None,
                f1=None,
                unavailable_reason="No facts in either log for this component.",
            )
        components[name] = score
    return {
        "protocol": "source-identity-diagnostics-v2",
        "scope": "Structural identity/time and unique directed endpoint pairs only; no activity, type, attribute, qualifier or temporal-relation meaning credit. Unmatched facts require adjudication.",
        "global_object_ids_assumed": global_object_ids,
        "components": components,
        "prediction_inventory": prediction_inventory,
        "reference_inventory": reference_inventory,
    }
