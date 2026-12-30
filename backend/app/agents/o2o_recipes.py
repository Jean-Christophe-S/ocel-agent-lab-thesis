"""Compact review options for observed JSON pairs, never automatic mappings."""

from __future__ import annotations

from itertools import product

from pydantic import ValidationError

from app.domain.models import JsonRelationSource
from app.validation.json_relation_contract import (
    JSON_COREFERENCE_NAMESPACE,
    JSON_COREFERENCE_QUALIFIER,
    sensitive_json_path,
)

_VALUE_OVERLAP_BASES = {
    "exact_bounded_reference_value_overlap",
    "exact_bounded_identity_value_overlap",
}
_MAXIMUM_OPTIONS = 4


def json_co_reference_options(candidate, endpoint_candidates, maximum_options=4):
    """Scaffold neutral recipes using already observed, source-bound identities.

    The caller supplies the independent inventory and existing endpoint-candidate
    helper's output. No source query, name-to-type inference, blueprint mutation
    or coverage decision occurs here. Bounded overlap is a review suggestion;
    complete endpoint membership and row multiplicity remain downstream checks.
    """
    if (
        not isinstance(maximum_options, int)
        or isinstance(maximum_options, bool)
        or maximum_options < 0
    ):
        raise ValueError("maximum_options must be a non-negative integer.")
    limit = min(maximum_options, _MAXIMUM_OPTIONS)
    result = {
        "method": "neutral_json_co_reference_options@1",
        "options": [],
        "total_option_count": 0,
        "returned_option_count": 0,
        "omitted_option_count": 0,
        "maximum_options": limit,
        "truncated": False,
        "missing_binding_sides": [],
        "unavailable_reason": None,
        "automatic_mapping_eligible": False,
        "complete_endpoint_coverage_verified": False,
        "business_semantics_established": False,
        "validation_phase": "after_proposal_before_export",
        "full_source_checks_passed": False,
        "source_target_order": "serialization_only_not_business_direction",
        "sampled_ambiguity_observed": False,
    }
    if not isinstance(candidate, dict) or candidate.get("kind") != "json_family_pair":
        result["unavailable_reason"] = "not_an_observed_json_family_pair"
        return result
    column = candidate.get("json_column")
    columns = candidate.get("source_columns")
    if not column or columns != [column]:
        result["unavailable_reason"] = "json_source_column_not_exactly_bound"
        return result
    table = candidate.get("source_table")
    if candidate.get("target_table", table) != table:
        result["unavailable_reason"] = "json_endpoints_not_on_same_source"
        return result
    if candidate.get("target_columns", [column]) != [column]:
        result["unavailable_reason"] = "json_endpoints_not_on_same_source"
        return result
    recipe = {
        key: candidate.get(key)
        for key in (
            "source_table",
            "json_column",
            "array_path",
            "source_prefix",
            "target_prefix",
        )
    }
    citation = f"column:{table}.{column}"
    references = candidate.get("evidence_references", [])
    if not isinstance(references, list) or citation not in references:
        result["unavailable_reason"] = "source_column_has_no_observed_citation"
        return result
    recipe["evidence_references"] = [citation]
    if any(
        isinstance(value, str) and sensitive_json_path(value)
        for value in (
            recipe["source_table"], recipe["json_column"], recipe["array_path"]
        )
    ):
        result["unavailable_reason"] = "sensitive_source_not_available_for_review"
        return result
    try:
        typed_source = JsonRelationSource.model_validate(recipe)
    except (ValidationError, TypeError):
        result["unavailable_reason"] = "invalid_or_overlapping_json_pair_recipe"
        return result

    result["sampled_ambiguity_observed"] = bool(candidate.get("ambiguous_sample_rows"))
    observed = {"source": set(), "target": set()}
    pairs = candidate.get("observed_pairs", [])
    for pair in pairs if isinstance(pairs, list) else []:
        if not isinstance(pair, dict):
            continue
        left, right = pair.get("source_id"), pair.get("target_id")
        if (
            isinstance(left, str)
            and left.startswith(typed_source.source_prefix)
            and isinstance(right, str)
            and right.startswith(typed_source.target_prefix)
        ):
            observed["source"].add(left)
            observed["target"].add(right)

    bindings = {
        side: _bound_types(endpoint_candidates, side, observed[side])
        for side in ("source", "target")
    }
    result["missing_binding_sides"] = [
        side for side in ("source", "target") if not bindings[side]
    ]
    if result["missing_binding_sides"]:
        result["unavailable_reason"] = "missing_exact_observed_endpoint_binding"
        return result

    total = len(bindings["source"]) * len(bindings["target"])
    result.update(
        total_option_count=total,
        returned_option_count=min(total, limit),
        omitted_option_count=max(0, total - limit),
        truncated=total > limit,
    )
    identity_expression = f"{typed_source.source_table}.{typed_source.json_column}"
    for source, target in product(bindings["source"], bindings["target"]):
        if len(result["options"]) >= limit:
            break
        result["options"].append(
            {
                "mapping_template": {
                    "source_object_type": source["object_type"],
                    "target_object_type": target["object_type"],
                    "source_object_id_expression": identity_expression,
                    "target_object_id_expression": identity_expression,
                    "json_relation_source": typed_source.model_dump(mode="json"),
                    "semantic_basis": "source_reference",
                    "qualifier": JSON_COREFERENCE_QUALIFIER,
                    "relation_type": JSON_COREFERENCE_QUALIFIER,
                    "predicate_namespace_version": JSON_COREFERENCE_NAMESPACE,
                },
                "existing_endpoint_bindings": [source, target],
                "review_required": True,
                "automatic_mapping_eligible": False,
                "complete_endpoint_coverage_verified": False,
                "business_semantics_established": False,
                "validation_phase": "after_proposal_before_export",
                "full_source_checks_passed": False,
                "missing_endpoint_policy": "skip_with_audit",
                "proposal_instruction": (
                    "This is an exact typed option for explicit review, not an "
                    "approved relation. A grounded neutral option may be proposed "
                    "while full-source checks are pending; those checks run after "
                    "proposal and before export. Unknown business meaning or "
                    "a not-yet-run check is not evidence that the neutral recipe "
                    "is invalid. Rows missing either family are absent optional "
                    "pairs: they are skipped with counts retained in the audit. "
                    "Exactly one distinct ID from each family is required only "
                    "on emitted pair rows. Multiple distinct IDs in either "
                    "family anywhere in the source, failed membership "
                    "or sensitive-source restrictions remain blocking. Do not "
                    "claim these gates passed, select all pairs automatically "
                    "or invent a business predicate or direction."
                ),
                "requires_verification": [
                    "full_source_no_ambiguous_endpoint_families",
                    "missing_endpoint_rows_skipped_with_audit",
                    "complete_materialized_endpoint_membership_and_type",
                    "source_scope_and_sensitive_path_policy",
                ],
            }
        )
    return result


def _bound_types(endpoint_candidates, side, observed):
    """Deduplicate types; identity expressions or prefixes alone are insufficient."""
    matches = {}
    for endpoint in (
        endpoint_candidates if isinstance(endpoint_candidates, list) else []
    ):
        if not isinstance(endpoint, dict) or endpoint.get("side") != side:
            continue
        raw_values = endpoint.get("observed_values", [])
        values = (
            {
                value
                for value in raw_values
                if isinstance(value, str)
            }
            if isinstance(raw_values, list)
            else set()
        )
        overlap = observed & values
        if not overlap:
            continue
        objects = endpoint.get("objects", [])
        for obj in objects if isinstance(objects, list) else []:
            if not isinstance(obj, dict):
                continue
            name = obj.get("object_type")
            reasons = obj.get("basis", [])
            if (
                not isinstance(name, str)
                or not name.strip()
                or not isinstance(reasons, list)
                or not all(isinstance(reason, str) for reason in reasons)
                or not _VALUE_OVERLAP_BASES.intersection(reasons)
                or not isinstance(obj.get("object_id_expression"), str)
                or not obj["object_id_expression"].strip()
            ):
                continue
            match = matches.setdefault(
                name,
                {
                    "side": side,
                    "object_type": name,
                    "basis": [],
                    "complete_endpoint_coverage_verified": False,
                },
            )
            match["basis"] = sorted(
                set(match["basis"]) | _VALUE_OVERLAP_BASES.intersection(reasons)
            )
    return [matches[name] for name in sorted(matches)]
