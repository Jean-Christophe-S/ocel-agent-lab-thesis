"""Bounded cached identity proposals for missing reviewed O2O endpoints.

This context helper never queries, changes mappings or certifies business meaning.
Timestamp-focused evidence does not erase independent inspected literal identities.
"""

from __future__ import annotations

import re

from app.domain.models import ObjectMapping
from app.validation.json_relation_contract import sensitive_json_path
from app.validation.reference_identity import identity_observation


def missing_endpoint_identity_work(
    schema,
    proposal,
    selection,
    relation_items,
    *,
    maximum_families=8,
    maximum_sources=8,
):
    """Offer existing typed reference recipes only after exact cached-value overlap."""
    maximum_families = min(8, max(0, maximum_families))
    maximum_sources = min(8, max(0, maximum_sources))
    scope = (
        set(selection.selected_candidate.relevant_tables)
        if selection
        else {
            m.source_table
            for m in [*proposal.object_mappings, *proposal.event_mappings]
        }
    )
    if selection is None:
        scope.update(
            s.source_table
            for obj in proposal.object_mappings
            for s in obj.reference_sources
        )
    inspected, observed = _safe_profiles(schema, scope)
    decisions = {d.item_id: d for d in proposal.coverage_decisions}
    relation_items = relation_items if isinstance(relation_items, list) else []
    obligations, supported_keys = {}, {}
    for candidate in relation_items[:24]:
        if (
            not isinstance(candidate, dict)
            or candidate.get("kind") != "json_family_pair"
            or not isinstance(candidate.get("item_id"), str)
        ):
            continue
        table = candidate.get("source_table")
        column = candidate.get("json_column")
        path = candidate.get("array_path", "$")
        prefixes = [candidate.get("source_prefix"), candidate.get("target_prefix")]
        if (
            not all(isinstance(v, str) for v in (table, column, path))
            or table not in scope
            or not isinstance(candidate.get("existing_endpoint_candidates", []), list)
            or not isinstance(candidate.get("observed_pairs", []), list)
            or not all(isinstance(p, str) and p for p in prefixes)
            or prefixes[0].startswith(prefixes[1])
            or prefixes[1].startswith(prefixes[0])
        ):
            continue
        for endpoint in candidate.get("existing_endpoint_candidates", []):
            if not isinstance(endpoint, dict):
                continue
            side = endpoint.get("side")
            if (
                not isinstance(side, str)
                or side not in {"source", "target"}
                or endpoint.get("missing_binding") is not True
                or endpoint.get("objects")
            ):
                continue
            prefix = candidate[side + "_prefix"]
            key = (table, column, path, prefix)
            observation = observed.get(key)
            source_reference_id = f"reference:{table}.{column}:{path}:{prefix}"
            if observation is None or _excluded_identity(
                decisions.get(source_reference_id)
            ):
                continue
            values = {
                pair.get(side + "_id")
                for pair in candidate.get("observed_pairs", [])
                if isinstance(pair, dict) and isinstance(pair.get(side + "_id"), str)
            }
            overlap = sorted(values & set(observation["sample_ids"]))
            if not overlap:
                continue  # Prefix equality alone is not inspected endpoint identity.
            side_obligation = None
            for (
                support_table,
                support_column,
                support_path,
                support_prefix,
            ), support in inspected.items():
                shared = sorted(set(overlap) & set(support["sample_ids"]))
                if support_prefix != prefix or not shared:
                    continue
                reference_id = (
                    f"reference:{support_table}.{support_column}:{support_path}:{prefix}"
                )
                if _excluded_identity(decisions.get(reference_id)):
                    continue
                supported_keys.setdefault(prefix, set()).add(
                    (support_table, support_column, support_path, prefix)
                )
                if side_obligation is None:
                    side_obligation = {
                        "relation_item_id": candidate["item_id"],
                        "side": side,
                        "reference_item_id": reference_id,
                        "exact_matching_sample_ids": shared[:2],
                    }
            if side_obligation is not None:
                obligations.setdefault(prefix, []).append(side_obligation)
    # Reuse the already inspected identity observation, including its original
    # multi-family context. Re-grouping all profiles by prefix would reintroduce
    # disjoint namespaces; re-profiling only one missing family would lose real
    # context in columns whose labels are opaque. Proposals use the ordinary
    # typed object model and still require explicit interpretation and validation.
    families = list(obligations)
    packages, scope_reviews = [], []
    authored_names = {obj.object_type for obj in proposal.object_mappings}
    for prefix in families[:maximum_families]:
        keys = supported_keys[prefix]
        sources = [
            {
                "source_table": table,
                "json_column": column,
                "array_path": path,
                "value_prefix": prefix,
                "evidence_references": [f"json:{table}:{column}"],
            }
            for table, column, path, _ in sorted(keys)
        ]
        previous = [
            obj
            for obj in proposal.object_mappings
            if obj.source_table in scope
            and any(_source_key(s.model_dump()) in keys for s in obj.reference_sources)
        ]
        proposed_name = previous[0].object_type if previous else "Reference:" + prefix
        if len(previous) > 1 or (not previous and proposed_name in authored_names):
            scope_reviews.append(
                {
                    "literal_family": prefix,
                    "reason": "object_identity_scope_requires_review",
                    "endpoint_obligations": obligations[prefix],
                    "automatic_mapping_eligible": False,
                }
            )
            # Ambiguous or occupied names must not merge authored identities.
            continue
        proposed = (
            previous[0].model_dump(mode="json")
            if previous
            else ObjectMapping(
                object_type=proposed_name,
                source_table=sources[0]["source_table"],
                object_id_expression=f"{sources[0]['source_table']}.{sources[0]['json_column']}",
                object_role="reference",
                reference_sources=sources[:maximum_sources],
                reference_semantic_status="unverified",
            ).model_dump(mode="json")
        )
        identity_template = {
            k: v for k, v in proposed.items() if k != "reference_sources"
        }
        packages.append(
            {
                "literal_family": prefix,
                "endpoint_obligations": obligations[prefix],
                "object_identity_template": identity_template,
                "reference_source_options": sources[:maximum_sources],
                "supported_source_count": len(keys),
                "omitted_source_count": max(0, len(keys) - maximum_sources),
                "complete_source_identity_coverage": False,
                "automatic_mapping_eligible": False,
                "business_meaning": "unverified",
            }
        )
    return {
        "method": "cached_o2o_endpoint_identity_proposals@1",
        "items": packages,
        "returned_family_count": len(packages),
        "omitted_family_count": max(0, len(families) - maximum_families),
        "deferred_literal_families": families[maximum_families:],
        "identity_scope_review": scope_reviews,
        "maximum_families": maximum_families,
        "maximum_source_options_per_family": maximum_sources,
        "truncated": bool(
            max(0, len(families) - maximum_families)
            or scope_reviews
            or any(p["omitted_source_count"] for p in packages)
            or len(relation_items) > 24
        ),
        "review_required": True,
        "automatic_mapping_changes": False,
        "provider_calls_added": 0,
        "source_queries_added": 0,
        "instructions": (
            "These are cached, inspected literal-identity proposals for currently "
            "missing O2O endpoints, independent of a timestamp-focused evidence "
            "batch. Explicitly review the object identity template and exact "
            "reference_source options; add or extend a justified reference "
            "object, or record a grounded identity decision. Preserve existing "
            "object identity definitions and reference sources when extending. Do "
            "not treat the neutral proposed name as mandatory: a readable name "
            "needs independent source support and must retain the same literal "
            "IDs, reference sources and identity scope. Do "
            "not infer a business type from its prefix or create objects only to "
            "satisfy a relation. An object needs no event clock. Pending full- "
            "source identity, endpoint membership and pair-multiplicity checks "
            "remain mandatory before export. Recipes are not completed checks; "
            "omitted options remain pending review."
        ),
    }


def _source_key(source):
    return (
        source.get("source_table"),
        source.get("json_column"),
        source.get("array_path", "$"),
        source.get("value_prefix"),
    )


def _excluded_identity(decision):
    return (
        decision is not None
        and decision.disposition == "excluded"
        and decision.basis not in {"business_meaning_unverified", "no_event_clock"}
    )


def _safe_profiles(schema, scope):
    """Restrict advice to canonical inspected JSON facts and supported safe paths."""
    inspected, observed = {}, {}
    for table in schema.tables:
        raw_profiles = table.metadata.get("json_structure_profiles", [])
        if (
            table.name in scope
            and table.row_count != 0
            and not sensitive_json_path(table.name)
            and isinstance(raw_profiles, list)
        ):
            for profile in raw_profiles:
                if not isinstance(profile, dict):
                    continue
                column = profile.get("column")
                if (
                    not isinstance(column, str)
                    or column not in schema.column_names(table.name)
                    or sensitive_json_path(str(column))
                    or profile.get("evidence_id") != f"json:{table.name}:{column}"
                ):
                    continue
                families = []
                raw_families = profile.get("reference_family_hypotheses", [])
                if not isinstance(raw_families, list):
                    continue
                for family in raw_families:
                    if not isinstance(family, dict):
                        continue
                    prefix, path = family.get("value_prefix"), family.get("array_path")
                    if (
                        not isinstance(prefix, str)
                        or not prefix
                        or len(prefix) > 256
                        or not isinstance(path, str)
                        or sensitive_json_path(path)
                        or not re.fullmatch(r"\$(?:\.[A-Za-z_][A-Za-z0-9_]*)*", path)
                        or not isinstance(family.get("sample_ids", []), list)
                        or not any(
                            isinstance(v, str) for v in family.get("sample_ids", [])
                        )
                        or any(
                            not isinstance(family.get(k, 0), int)
                            or isinstance(family.get(k, 0), bool)
                            or family.get(k, 0) < 0
                            for k in (
                                "distinct_sample_id_count",
                                "repeated_sample_id_count",
                            )
                        )
                    ):
                        continue
                    families.append(family)
                safe = {**profile, "reference_family_hypotheses": families}
                for family in families:
                    observation = identity_observation(safe, family)
                    key = (
                        table.name,
                        column,
                        family["array_path"],
                        family["value_prefix"],
                    )
                    observed[key] = observation
                    if observation["literal_identity_candidate"]:
                        inspected[key] = observation
    return inspected, observed
