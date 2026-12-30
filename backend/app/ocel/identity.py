"""Explicit reconciliation of representations; never fuzzy deduplication."""

import json
from collections import defaultdict

from app.ocel.builder import OCELConstructionError
from app.ocel.models import IntermediateTables
from app.validation.timestamps import parse_timestamp


def reconcile_event_identity(tables: IntermediateTables, rules) -> IntermediateTables:
    if not rules:
        return tables
    result = tables.model_copy(deep=True)
    objects = {o.object_id: o.object_type for o in result.objects}
    attributes = defaultdict(dict)
    for a in result.event_attributes:
        previous = attributes[a.event_id]
        if (
            a.attribute_name in previous
            and previous[a.attribute_name] != a.attribute_value
        ):
            raise OCELConstructionError(
                ["Conflicting event attribute before reconciliation."]
            )
        previous[a.attribute_name] = a.attribute_value
    links = defaultdict(set)
    for link in result.event_object_relations:
        links[link.event_id].add(link.object_id)
    replacements, lineage = {}, []
    for rule in rules:
        groups = defaultdict(list)
        for event in result.events:
            typ = event.attributes.get("event_type", event.activity)
            if typ not in rule.event_types:
                continue
            values = attributes[event.event_id]
            if any(values.get(name) is None for name in rule.identity_attributes):
                raise OCELConstructionError(
                    ["Identity attributes are missing; cannot merge."]
                )
            context = sorted(
                (objects[o], o)
                for o in links[event.event_id]
                if objects.get(o) in rule.context_object_types
            )
            if {typ for typ, _ in context} != set(rule.context_object_types):
                raise OCELConstructionError(
                    ["Identity context is incomplete; cannot merge."]
                )
            key = json.dumps(
                [context, [values[n] for n in rule.identity_attributes]], sort_keys=True
            )
            groups[key].append(event)
        for group in groups.values():
            if len(group) < 2:
                # Preserve unmatched representations; do not pretend full equivalence.
                continue
            types = [e.attributes.get("event_type", e.activity) for e in group]
            for typ in set(types):
                repeated = [
                    event
                    for event, event_type in zip(group, types, strict=True)
                    if event_type == typ
                ]
                if len(repeated) <= 1:
                    continue
                association_types = set(rule.association_object_types)
                fixed_contexts, association_sets = [], []
                for event in repeated:
                    associations = {
                        object_id
                        for object_id in links[event.event_id]
                        if objects.get(object_id) in association_types
                    }
                    fixed_contexts.append(links[event.event_id] - associations)
                    association_sets.append(associations)
                # Multiple association rows can describe one occurrence, but
                # repeated measurements with the same association remain events.
                if (
                    not association_types
                    or any(not values for values in association_sets)
                    or any(values != fixed_contexts[0] for values in fixed_contexts)
                    or any(
                        left & right
                        for index, left in enumerate(association_sets)
                        for right in association_sets[index + 1 :]
                    )
                ):
                    raise OCELConstructionError(
                        [
                            "Identity rule collapses multiple occurrences from one "
                            "representation without distinct evidenced associations."
                        ]
                    )
            if len({parse_timestamp(e.timestamp) for e in group}) != 1:
                raise OCELConstructionError(
                    ["Equivalent event representations disagree on time."]
                )
            canonical = next(
                (
                    e
                    for e in group
                    if e.attributes.get("event_type", e.activity)
                    == rule.canonical_event_type
                ),
                None,
            )
            if canonical is None:
                continue
            merged = {}
            for event in group:
                for name, value in attributes[event.event_id].items():
                    if name in merged and merged[name] != value:
                        raise OCELConstructionError(
                            [
                                "Equivalent event representations "
                                "have conflicting values."
                            ]
                        )
                    merged[name] = value
                replacements[event.event_id] = canonical.event_id
            lineage.append(
                {
                    "canonical_event_id": canonical.event_id,
                    "representations": [
                        {"event_id": e.event_id, **e.attributes} for e in group
                    ],
                    "evidence_references": rule.evidence_references,
                    "rationale": rule.rationale,
                    "association_object_types": rule.association_object_types,
                }
            )
    result.events = [
        e
        for e in result.events
        if replacements.get(e.event_id, e.event_id) == e.event_id
    ]
    for collection in [result.event_object_relations, result.event_attributes]:
        for item in collection:
            item.event_id = replacements.get(item.event_id, item.event_id)
        unique = {
            (item.event_id, item.object_id, item.qualifier)
            if hasattr(item, "object_id")
            else item.to_json(): item
            for item in collection
        }
        collection[:] = list(unique.values())
    result.metadata["event_identity_lineage"] = lineage
    result.metadata["event_identity_removed_representations"] = len(
        tables.events
    ) - len(result.events)
    return result
