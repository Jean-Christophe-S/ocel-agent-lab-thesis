"""Bounded semantic decisions inside existing A3 turns, with no automatic labels."""

from app.domain.relation_semantics import E2O_OBJECT_ROLE_KEYS


def qualifier_decision_work(proposal, *, round_number=0, maximum_items=16):
    """Expose concrete editable links for semantic review, never reference answers.

    Half the batch is reserved for each relation kind. Rotating batches prevents
    a large E2O list from starving O2O. Source operators and the existing normal
    validators remain authoritative; this helper neither queries nor edits them.
    """
    from app.evidence.agent3_loop import _component_payloads

    if maximum_items < 2 or round_number < 0:
        raise ValueError("Review needs at least two items and a nonnegative round.")
    components = _component_payloads(proposal)
    objects = {obj.object_type: obj for obj in proposal.object_mappings}
    events = {event.event_type: event for event in proposal.event_mappings}
    groups = {kind: [] for kind in ("e2o", "o2o")}
    for key, value in components.items():
        kind = key.split(":", 1)[0]
        if kind not in groups:
            continue
        item = {
            "component_key": key,
            "current_qualifier": value.get("role_key") or value.get("qualifier"),
            "has_interpretation": bool(value.get("semantic_interpretation")),
        }
        if kind == "e2o":
            obj = objects.get(value["object_type"])
            event = events.get(value["event_type"])
            item.update(
                event_component="event:" + value["event_type"],
                object_component="object:" + value["object_type"],
                source_table=event.source_table if event else None,
                authored_object_role=obj.object_role if obj else "unknown",
                object_role_is_source_proof=False,
                conditional_role_count=len(
                    value.get("activity_role_interpretations", [])
                ),
            )
        else:
            item.update(
                source_object_component="object:" + value["source_object_type"],
                target_object_component="object:" + value["target_object_type"],
                semantic_basis=value.get("semantic_basis"),
                source_operator=(
                    "json_relation_source" if value.get("json_relation_source")
                    else "relation_source" if value.get("relation_source")
                    else "join_path"
                ),
            )
        groups[kind].append(item)
    batch = []
    for kind, items in groups.items():
        size = maximum_items // 2
        # Review each component once per cycle, without new model/query rounds.
        start = (round_number * size) % len(items) if items else 0
        chosen = (items[start:] + items[:start])[:size]
        batch.extend({"kind": kind, **item} for item in chosen)
    return {
        "method": "contrastive_qualifier_review@1",
        "items": batch,
        "total_by_kind": {kind: len(items) for kind, items in groups.items()},
        "maximum_items": maximum_items,
        "batch_is_complete_review": len(batch) == sum(map(len, groups.values())),
        "allowed_e2o_roles": sorted(E2O_OBJECT_ROLE_KEYS),
        "instructions": (
            "For each supplied editable link, compare its current qualifier with "
            "the strongest defensible alternative. Use concrete field roles, the "
            "event's meaning, identity binding and relationship structure together; "
            "a type name, shared array or authored object_role alone is not proof. "
            "Written business documentation is not required for a justified "
            "model_inferred interpretation. Explain the source clues and what "
            "would make the interpretation wrong. If defensible, use a complete "
            "typed replacement with semantic_interpretation and uncertainty. "
            "Otherwise retain the literal reference/co-reference and its specific "
            "limitation. Do not copy one role across all links, infer semantics "
            "from array order, or require a source dictionary to consider any "
            "stronger role. E2O concerns this event's object roles; O2O concerns "
            "this exact source operator's predicate and direction. For inferred "
            "O2O preserve the operator/endpoints, use semantic_basis=model_inferred "
            "and domain:1.0 with inverse, direction and explanation. Do not add a "
            "second identical relation merely to retain two labels. Source-only "
            "claims stay source-only. Semantic uncertainty alone adds no blocking "
            "evidence need or extra round; real identity/source blockers still do. "
            "No benchmark terms or target score are available or relevant."
            " If a dynamic raw activity column describes different occurrences, "
            "a single role need not fit all codes. Use optional "
            "activity_role_interpretations with exact source_value, role_key "
            "and the full interpretation fields. Preserve the base role as "
            "fallback for all other values. Each code-specific role needs its "
            "own justification and must cite the actual raw activity column. "
            "Do not decode an opaque code or change identities to fit a role."
        ),
        "automatic_qualifier_assignment": False,
        "self_reported_confidence_is_calibrated": False,
    }
