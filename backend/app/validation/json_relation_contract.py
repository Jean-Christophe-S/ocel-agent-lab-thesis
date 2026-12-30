"""Separate source-bound JSON observations from annotated interpretations.

These helpers neither infer a relationship nor alter a proposed mapping. The
operator may establish literal same-row support; it cannot establish a business
predicate, a business direction or temporal persistence. Callers must separately
validate source scope, pair multiplicity and complete endpoint membership.
Rows missing either family are absent optional pairs, skipped with audit counts;
multiple distinct IDs in either family and malformed rows remain blocking.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.domain.models import ObjectObjectMapping


JSON_COREFERENCE_QUALIFIER = "observed_co_reference"
JSON_COREFERENCE_NAMESPACE = "source_co_reference@1"
JSON_COREFERENCE_DESCRIPTION = (
    "Two literal object IDs observed in the same source array and source row. "
    "No business predicate, direction or temporal persistence is established."
)

_SENSITIVE_JSON_PATH_TERMS = (
    "password",
    "secret",
    "token",
    "private_key",
    "credential",
    "api_key",
)


class JsonRelationContractError(ValueError):
    """A proposal satisfied neither the neutral nor the interpretation contract."""

    code = "json_o2o_neutral_contract_invalid"

    def __init__(self, invalid_fields: list[str]) -> None:
        self.invalid_fields = tuple(invalid_fields)
        super().__init__(
            "JSON O2O requires the exact observed_co_reference contract or an "
            "explicit model_inferred interpretation with complete domain metadata; "
            "a business predicate is not proven by co-reference alone. "
            "Revise these fields explicitly: " + ", ".join(invalid_fields) + "."
        )


def validate_json_relation_contract(mapping: ObjectObjectMapping) -> None:
    """Reject incompatible metadata without silently normalizing interpretations.

    Neutral observations permit omitted metadata or exact controller-owned values.
    Model interpretations require separate complete metadata and an annotation.
    Neutral serialization order is not a business-direction assertion.
    No source query, mapping mutation or semantic-word blacklist is involved.
    """
    if mapping.semantic_basis == "model_inferred":
        from app.domain.relation_semantics import domain_predicate_metadata_valid

        annotation = getattr(mapping, "semantic_interpretation", None)
        if (
            annotation is not None
            and annotation.status == "model_inferred"
            and mapping.predicate_namespace_version == "domain:1.0"
            and mapping.qualifier == mapping.relation_type
            and domain_predicate_metadata_valid(
                relation_type=mapping.relation_type,
                inverse_relation_type=mapping.inverse_relation_type,
                canonical_direction=mapping.canonical_direction,
                relation_description=mapping.relation_description,
            )
        ):
            # Only the interpretation contract changes. The same source scope,
            # exact endpoint binding, ambiguity and full-membership gates apply.
            return
        raise JsonRelationContractError(
            ["semantic_interpretation", "predicate_metadata"]
        )
    expected = {
        "semantic_basis": ("source_reference",),
        "qualifier": (JSON_COREFERENCE_QUALIFIER,),
        "relation_type": (None, JSON_COREFERENCE_QUALIFIER),
        "predicate_namespace_version": (None, JSON_COREFERENCE_NAMESPACE),
        "inverse_relation_type": (None,),
        "canonical_direction": (None,),
        "relation_description": (None, JSON_COREFERENCE_DESCRIPTION),
    }
    invalid = [
        field
        for field, allowed in expected.items()
        if getattr(mapping, field) not in allowed
    ]
    if invalid:
        raise JsonRelationContractError(invalid)


def sensitive_json_path(path: str) -> bool:
    """Use the existing evidence boundary's sensitive field policy on a path.

    Path syntax is a separate typed-model responsibility. Checking the complete
    path also covers nested sensitive fields that a safe table/column name alone
    cannot protect. This function does not inspect or return source values.
    """
    folded = path.casefold()
    return any(term in folded for term in _SENSITIVE_JSON_PATH_TERMS)
