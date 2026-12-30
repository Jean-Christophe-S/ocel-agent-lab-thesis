"""Bounded reference proposals: observed identity is separate from business meaning.

This advisor never runs SQL, creates mappings, reads a reference log, or declares
that a prefix proves an entity. A3 must interpret the supplied source context.
"""

import re

from app.domain.models import EventObjectMapping, ObjectMapping


def identity_observation(profile, family):
    prefix = family["value_prefix"]
    samples = family.get("sample_ids", []) or [
        value
        for value in profile.get("reference_identity_samples", [])
        if isinstance(value, str) and value.startswith(prefix)
    ]
    samples = sorted({value for value in samples if _literal_id(value, prefix)})[:4]
    distinct = max(len(samples), family.get("distinct_sample_id_count", 0))
    repeated = family.get("repeated_sample_id_count", 0)
    name_hint = bool(
        re.search(
            r"(?:^|[._ -])(?:ref(?:erence)?s?|object[_-]?ids?|"
            r"entity[_-]?ids?|identifiers)(?:$|[._ -])",
            profile.get("column", "") + " " + family["array_path"],
            re.IGNORECASE,
        )
    )
    multiple_families = len(profile.get("reference_family_hypotheses", [])) >= 2
    reference_context = name_hint or multiple_families
    supported_path = bool(
        re.fullmatch(r"\$(?:\.[A-Za-z_][A-Za-z0-9_]*)*", family["array_path"])
    )
    return {
        "sample_ids": samples,
        "distinct_sample_id_count": distinct,
        "repeated_sample_id_count": repeated,
        "observed_cell_count": family.get("observed_cell_count"),
        "reference_context_hint": reference_context,
        "reference_context_basis": "source_label_hint"
        if name_hint
        else "multiple_observed_id_families"
        if multiple_families
        else "not_established",
        "literal_identity_candidate": bool(
            supported_path
            and reference_context
            and samples
            and (distinct >= 2 or repeated >= 1)
        ),
        "business_meaning": "unverified",
        "complete_source_identity_coverage": False,
        "focused_probe_completed": bool(family.get("focused_probe_completed")),
        "focused_probe_evidence_id": family.get("focused_probe_evidence_id"),
        "focused_probe_summary_id": family.get("focused_probe_summary_id"),
    }


def _literal_id(value, prefix):
    return (
        isinstance(value, str)
        and len(value) <= 256
        and value.startswith(prefix)
        and bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9._:/-]*[-:/_][0-9]+", value))
    )


def reference_identity_advice(
    schema,
    blueprint,
    selection=None,
    *,
    evidence_bundle=None,
    active_item_ids=None,
    maximum_families=8,
):
    """Offer typed recipes only for source-observed, reference-like ID arrays.

    Exact ID overlap is reported independently of shared prefixes. Recipes are
    proposals for interpretation, never automatic acceptance of identity scope.
    """
    scope = (
        set(selection.selected_candidate.relevant_tables)
        if selection
        else {
            m.source_table
            for m in [*blueprint.object_mappings, *blueprint.event_mappings]
        }
    )
    if selection is None:
        scope.update(
            s.source_table
            for obj in blueprint.object_mappings
            for s in obj.reference_sources
        )
    observations = {}
    for table in schema.tables:
        if table.name not in scope or table.row_count == 0:
            continue
        for profile in table.metadata.get("json_structure_profiles", []):
            if profile.get("column") not in schema.column_names(table.name):
                continue
            for family in profile.get("reference_family_hypotheses", []):
                key = (
                    table.name,
                    profile["column"],
                    family["array_path"],
                    family["value_prefix"],
                )
                observations[key] = (profile, family)
    # Fresh summaries can improve a family observation without querying again.
    # The coordinator verifies these bundles against persisted probe outcomes.
    for item in evidence_bundle.items if evidence_bundle else []:
        if item.probe_type != "json_profile" or len(item.tables) != 1:
            continue
        table = item.tables[0]
        columns = item.columns.get(table, [])
        if (
            table not in scope
            or len(columns) != 1
            or columns[0] not in schema.column_names(table)
        ):
            continue
        profile = {
            **item.metrics.get("structure", {}),
            "column": columns[0],
            "evidence_id": item.evidence_id,
        }
        for family in profile.get("reference_family_hypotheses", []):
            observations[
                (table, columns[0], family["array_path"], family["value_prefix"])
            ] = (profile, family)

    groups = {}
    active_prefixes = set()
    for (table, column, path, prefix), (profile, family) in observations.items():
        item_id = f"reference:{table}.{column}:{path}:{prefix}"
        if (
            active_item_ids is None
            or item_id in active_item_ids
            or any(
                active.startswith(f"reference_link:{table}.{column}:{path}:{prefix}:")
                for active in active_item_ids or []
            )
        ):
            active_prefixes.add(prefix)
        observed = identity_observation(profile, family)
        groups.setdefault(prefix, []).append(
            {
                "item_id": item_id,
                "source_table": table,
                "json_column": column,
                "array_path": path,
                "value_prefix": prefix,
                "evidence_references": [
                    profile.get("evidence_id") or f"column:{table}.{column}"
                ],
                **observed,
            }
        )

    candidates = []
    for prefix, sources in groups.items():
        if prefix not in active_prefixes:
            continue
        proposed = [s for s in sources if s["literal_identity_candidate"]]
        if not proposed:
            continue
        previous = next(
            (
                obj
                for obj in blueprint.object_mappings
                if any(
                    source.value_prefix == prefix for source in obj.reference_sources
                )
            ),
            None,
        )
        object_type = previous.object_type if previous else "Reference:" + prefix
        proposed_sources = [
            {
                k: source[k]
                for k in (
                    "source_table",
                    "json_column",
                    "array_path",
                    "value_prefix",
                    "evidence_references",
                )
            }
            for source in proposed
        ]
        reference_sources = (
            [source.model_dump(mode="json") for source in previous.reference_sources]
            if previous
            else []
        )
        source_keys = {
            (
                source["source_table"],
                source["json_column"],
                source.get("array_path", "$"),
                source.get("value_prefix"),
            )
            for source in reference_sources
        }
        for source in proposed_sources:
            key = (
                source["source_table"],
                source["json_column"],
                source.get("array_path", "$"),
                source.get("value_prefix"),
            )
            if key not in source_keys:
                reference_sources.append(source)
                source_keys.add(key)
        omitted_sources = max(0, len(reference_sources) - 64)
        reference_sources = reference_sources[:64]
        first = reference_sources[0]
        proposed_object = (
            previous.model_dump(mode="json")
            if previous
            else {
                "object_type": object_type,
                "source_table": first["source_table"],
                "object_id_expression": (
                    f"{first['source_table']}.{first['json_column']}"
                ),
                "object_role": "reference",
            }
        )
        proposed_object.update(
            reference_sources=reference_sources,
            reference_semantic_status=previous.reference_semantic_status or "unverified"
            if previous
            else "unverified",
        )
        proposed_object = ObjectMapping.model_validate(proposed_object).model_dump(
            mode="json"
        )
        links = [
            EventObjectMapping.model_validate(
                {
                    "event_type": event.event_type,
                    "object_type": object_type,
                    "object_id_expression": (
                        f"{source['source_table']}.{source['json_column']}"
                    ),
                    "qualifier": "reference",
                    "qualifier_kind": "object_role",
                    "role_namespace_version": "1.0",
                    "role_key": "reference",
                }
            ).model_dump(mode="json")
            for source in reference_sources
            for event in blueprint.event_mappings
            if event.source_table == source["source_table"]
        ]
        overlap = []
        for index, source in enumerate(proposed):
            for other in proposed[index + 1 :]:
                shared = sorted(set(source["sample_ids"]) & set(other["sample_ids"]))
                if shared:
                    overlap.append(
                        {
                            "sources": [
                                f"{s['source_table']}.{s['json_column']}:{s['array_path']}"
                                for s in (source, other)
                            ],
                            "exact_matching_sample_ids": shared[:2],
                        }
                    )
        candidates.append(
            {
                "literal_family": prefix,
                "business_meaning": "unverified",
                "identity_observations": [
                    {
                        "item_id": source["item_id"],
                        "sample_ids": source["sample_ids"][:2],
                        "distinct_sample_id_count": source["distinct_sample_id_count"],
                        "repeated_sample_id_count": source["repeated_sample_id_count"],
                        "literal_identity_candidate": source[
                            "literal_identity_candidate"
                        ],
                    }
                    for source in sources
                ],
                "exact_sample_overlap": overlap[:8],
                "proposed_object": proposed_object,
                "omitted_supported_source_count": omitted_sources,
                "proposed_same_row_links": links,
                "recipe_is_automatic_mapping": False,
            }
        )
    return {
        "method": "bounded_literal_reference_advisor_v1",
        "items": candidates[:maximum_families],
        "omitted_candidate_family_count": max(0, len(candidates) - maximum_families),
        "deferred_literal_families": [
            item["literal_family"] for item in candidates[maximum_families:]
        ],
        "instructions": (
            "Interpret these proposals using source context. "
            "The proposed neutral label is not a required display name. Prefer "
            "a readable source-supported name when its identity binding and "
            "meaning are independently evidenced; preserve raw IDs and prefixes. "
            "Observed identity and business-label meaning are independent: "
            "preserve justified literal "
            "reference objects with reference_semantic_status unverified. A source "
            "without an event clock may still contribute object IDs. Review every "
            "contributing source; link only mapped events on the same source row. "
            "Exact overlap supports shared identity scope; a prefix alone does not. "
            "Never turn category codes into objects, technical messages into business "
            "events, or JSON co-occurrence into business O2O predicates. Reviewed "
            "neutral source associations require the separate typed operator and "
            "explicitly weaker interpretation. Use coverage_decision.basis for "
            "outside_scope, not_an_identity, or insufficient_identity_evidence when "
            "the proposal is unsupported. Unknown business meaning alone is not "
            "missing identity evidence. A reference-bearing record's key is "
            "not automatically an ID of a referenced object. For direct source "
            "pairs or explicit JSON roles consult o2o_decision_work independently; "
            "its source-field relation may remain semantically unverified without "
            "discarding supported endpoints. Counts describe bounded observations."
        ),
    }
