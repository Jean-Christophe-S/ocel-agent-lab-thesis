"""Complete missing technical metadata on an already authored source-field pair.

This is serialization normalization, not relation discovery or semantic repair.
It neither creates mappings nor alters literal endpoints, qualifiers or scope.
"""

import hashlib
import json

from app.domain.relation_semantics import normalize_relation_key
from app.validation.explicit_o2o import (
    validate_explicit_relation_scope,
    validate_explicit_relation_source,
)
from app.validation.json_relation_contract import sensitive_json_path


def _eligible(mapping):
    source = mapping.relation_source
    return bool(
        source is not None
        and source.source_columns is None
        and source.target_columns is None
        and mapping.json_relation_source is None
        and mapping.semantic_basis == "source_reference"
        and mapping.qualifier
        in {
            source.source_column,
            source.target_column,
            source.source_column + "_to_" + source.target_column,
        }
        and mapping.predicate_namespace_version is None
        and mapping.relation_type is None
        and mapping.inverse_relation_type is None
        and mapping.relation_description is None
        and mapping.canonical_direction in {None, "unresolved"}
        and not any(
            sensitive_json_path(name)
            for name in (
                source.source_table,
                source.source_column,
                source.target_column,
            )
        )
    )


def complete_authored_scalar_reference_metadata(schema, blueprint, selection):
    """Return a cloned blueprint and audit; no queries, calls or input mutation.

    Eligibility admits only an exact source-field label with absent semantic
    metadata. Contradictory or partially authored claims remain unchanged and
    must face normal validation. Generated metadata is checked using existing
    source-scope, expression, column, citation and predicate guards. These checks
    do not prove complete endpoint membership; full materialization still must.
    """
    mappings = list(blueprint.object_to_object_mappings)
    records = []
    for index, mapping in enumerate(mappings):
        if not _eligible(mapping):
            continue
        source = mapping.relation_source
        recipe = (
            source.source_table,
            source.source_column,
            source.target_column,
            mapping.qualifier,
        )
        digest = hashlib.sha256(
            json.dumps(recipe, separators=(",", ":")).encode()
        ).hexdigest()[:12]
        role = (
            normalize_relation_key(
                source.source_column + "_to_" + source.target_column
            )[:64]
            or "fields"
        )
        updates = {
            "predicate_namespace_version": "domain:1.0",
            "relation_type": f"source_pair_via_{role}_{digest}",
            "inverse_relation_type": f"source_pair_inverse_via_{role}_{digest}",
            "canonical_direction": "forward",
            "relation_description": (
                f"Technical source-field pair {source.source_table}."
                f"{source.source_column} -> {source.source_table}."
                f"{source.target_column}, as explicitly authored. Direction is "
                "the stored source-column to target-column order only. Business "
                "predicate and temporal persistence are unknown. No object, "
                "event or additional relation is inferred. Full-source endpoint "
                "membership and type still require materialized validation."
            ),
        }
        completed = mapping.model_copy(update=updates, deep=True)
        record = {
            "mapping_index": index,
            "mapping_key": updates["relation_type"],
            "source_table": source.source_table,
            "source_column": source.source_column,
            "target_column": source.target_column,
            "source_object_type": mapping.source_object_type,
            "target_object_type": mapping.target_object_type,
            "qualifier_preserved": mapping.qualifier,
            "evidence_references_preserved": list(source.evidence_references),
            "status": "unchanged",
            "changed_fields": [],
        }
        try:
            if selection is None:
                raise ValueError(
                    "Selected process scope is required for metadata completion."
                )
            # Validate this one candidate independently. An unrelated invalid
            # authored mapping must neither gain rights nor suppress this check.
            candidate = blueprint.model_copy(
                update={"object_to_object_mappings": [completed]}
            )
            validate_explicit_relation_scope(candidate, selection)
            validate_explicit_relation_source(schema, completed)
        except (ValueError, KeyError) as exc:
            record["reason"] = "existing_source_contract_rejected_completion"
            record["validation_error"] = str(exc)
        else:
            mappings[index] = completed
            record.update(
                status="completed",
                reason="absent_technical_source_field_metadata",
                changed_fields=sorted(updates),
            )
        records.append(record)
    result = blueprint.model_copy(update={"object_to_object_mappings": mappings})
    return result, {
        "policy_version": "authored-scalar-source-metadata:1.0",
        "completed_this_pass_count": sum(r["status"] == "completed" for r in records),
        "rejected_completion_count": sum(r["status"] == "unchanged" for r in records),
        "decisions": records,
        "semantic_correctness": "source_field_order_only_business_meaning_unverified",
        "complete_endpoint_membership_verified": False,
        "queries": 0,
        "provider_calls": 0,
    }
