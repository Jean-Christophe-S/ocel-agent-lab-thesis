"""Non-destructive temporal diagnostics; equal times never assert a real order."""

from collections import defaultdict

from app.validation.local_clocks import LOCAL_CLOCK_LIMIT, TIME_BASIS
from app.validation.timestamps import parse_timestamp


def temporal_diagnostics(log, tables, blueprint):
    events = {e.event_id: e for e in log.events}
    times = {eid: parse_timestamp(e.timestamp) for eid, e in events.items()}
    local_ids = {
        eid
        for eid, event in events.items()
        if event.attributes.get(TIME_BASIS) == "local_coordinate"
    }
    global_groups = defaultdict(list)
    for e in log.events:
        global_groups[times[e.event_id]].append(e.event_id)
    by_object = defaultdict(set)
    for relation in log.event_object_relations:
        by_object[relation.object_id].add(relation.event_id)
    tied_objects, definite, coordinate_edges, ambiguous = [], [], [], 0
    spans = {}
    for object_id, ids in by_object.items():
        groups = defaultdict(list)
        for eid in ids:
            groups[times[eid]].append(eid)
        ordered = sorted(groups.items())
        spans[object_id] = (ordered[0][0], ordered[-1][0])
        for time, group in ordered:
            if len(group) > 1:
                tied_objects.append(
                    {
                        "object_id": object_id,
                        "time": time.isoformat(),
                        "event_ids": sorted(group),
                    }
                )
        for (_, left), (_, right) in zip(ordered, ordered[1:], strict=False):
            if len(left) == len(right) == 1:
                target = coordinate_edges if ids & local_ids else definite
                target.append(
                    {"object_id": object_id, "source": left[0], "target": right[0]}
                )
            else:
                ambiguous += 1
    out_of_span, unassessed_attribute_spans = [], 0
    for attr in tables.object_attributes:
        if attr.temporal_kind != "change" or not by_object[attr.object_id]:
            continue  # Epoch initialization and unknown-time snapshots are not changes.
        if by_object[attr.object_id] & local_ids:
            unassessed_attribute_spans += 1
            continue  # Local coordinates cannot bound an absolute change clock.
        start, end = spans[attr.object_id]
        time = parse_timestamp(attr.attribute_time)
        if not start <= time <= end:
            out_of_span.append(
                {
                    "object_id": attr.object_id,
                    "attribute": attr.attribute_name,
                    "time": attr.attribute_time,
                }
            )
    return {
        "local_coordinate_event_count": len(local_ids),
        "local_coordinate_event_examples": sorted(local_ids)[:50],
        "coordinate_directly_follows_count": len(coordinate_edges),
        "coordinate_directly_follows_examples": coordinate_edges[:50],
        "cross_clock_ordering_assessed": not bool(local_ids),
        "absolute_time_durations_assessed": False,
        "local_clock_interpretation": LOCAL_CLOCK_LIMIT if local_ids else None,
        "attribute_span_checks_unassessed_local_clock_count": (
            unassessed_attribute_spans
        ),
        "global_tied_event_count": sum(
            len(g) for g in global_groups.values() if len(g) > 1
        ),
        "object_tie_group_count": len(tied_objects),
        "object_tie_examples": tied_objects[:50],
        "definite_directly_follows_count": len(definite),
        "definite_directly_follows_examples": definite[:50],
        "ambiguous_adjacent_group_count": ambiguous,
        "attribute_changes_outside_span_count": len(out_of_span),
        "attribute_change_examples": out_of_span[:50],
        "snapshot_attribute_count": len(log.metadata.get("snapshot_attributes", [])),
        "last_update_snapshot_event_types": [
            m.event_type
            for m in blueprint.event_mappings
            if m.occurrence_kind == "last_update_snapshot"
        ],
        "ordering_policy": (
            "Equal times are unordered; no ID sort or timestamp shift "
            "asserts causality."
        ),
        "interpretation": (
            "Outside-span changes need review, not automatic deletion; "
            "the event window may be incomplete."
        ),
    }
