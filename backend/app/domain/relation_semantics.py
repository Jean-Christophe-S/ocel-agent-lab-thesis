"""Versioned relation-semantic namespaces shared by validation and scoring."""

from __future__ import annotations

import re

E2O_OBJECT_ROLE_NAMESPACE_VERSION = "1.0"
O2O_PREDICATE_NAMESPACE_VERSION = "1.0"
O2O_DOMAIN_PREDICATE_NAMESPACE_VERSION = "domain:1.0"

E2O_OBJECT_ROLE_KEYS = frozenset(
    {
        "actor",
        "context",
        "location",
        "participant",
        "primary",
        "reference",
        "resource",
        "subject",
    }
)

# A subject is the focal object of this occurrence; a participant is any other
# actively involved object. Neither is synonymous with the process-scope root.
E2O_ROLE_ALIASES = {
    "focal_object": "subject",
    "focal": "subject",
    "primary_object": "primary",
    "participating": "participant",
    "participating_object": "participant",
    "context_object": "context",
    "referenced_object": "reference",
}


def canonical_e2o_role(value: str | None) -> str | None:
    """Resolve an explicitly supplied role, never infer it from an endpoint."""
    if not isinstance(value, str):
        return None
    key = normalize_relation_key(value or "")
    key = E2O_ROLE_ALIASES.get(key, key)
    return key if key in E2O_OBJECT_ROLE_KEYS else None

# The first predicate in each pair is the canonical forward representation.
O2O_INVERSE_PREDICATE_PAIRS = (
    ("assigned_to", "has_assignment"),
    ("contains", "part_of"),
    ("located_at", "location_of"),
    ("member_of", "has_member"),
    ("participates_in", "has_participant"),
    ("references", "referenced_by"),
)

O2O_INVERSE_BY_PREDICATE = {
    predicate: inverse
    for forward, inverse in O2O_INVERSE_PREDICATE_PAIRS
    for predicate, inverse in ((forward, inverse), (inverse, forward))
}
O2O_CANONICAL_DIRECTION_BY_PREDICATE = {
    predicate: direction
    for forward, inverse in O2O_INVERSE_PREDICATE_PAIRS
    for predicate, direction in ((forward, "forward"), (inverse, "inverse"))
}


def normalize_relation_key(value: str) -> str:
    """Normalize a machine key without silently resolving unknown semantics."""

    return re.sub(r"[^a-z0-9]+", "_", value.casefold()).strip("_")


def registered_inverse(predicate: str) -> str | None:
    return O2O_INVERSE_BY_PREDICATE.get(normalize_relation_key(predicate))


def canonical_predicate_direction(predicate: str) -> str | None:
    return O2O_CANONICAL_DIRECTION_BY_PREDICATE.get(
        normalize_relation_key(predicate)
    )


def domain_predicate_metadata_valid(
    *,
    relation_type: str | None,
    inverse_relation_type: str | None,
    canonical_direction: str | None,
    relation_description: str | None,
) -> bool:
    """Validate explicit domain predicates without registering dataset terms."""

    relation = normalize_relation_key(relation_type or "")
    inverse = normalize_relation_key(inverse_relation_type or "")
    return bool(
        relation
        and inverse
        and relation != inverse
        and canonical_direction in {"forward", "inverse"}
        and relation_description
        and relation_description.strip()
    )
