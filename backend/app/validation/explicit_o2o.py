"""Complete same-row source tuples, never a Cartesian product of references."""

from app.domain.relation_semantics import (
    O2O_DOMAIN_PREDICATE_NAMESPACE_VERSION,
    O2O_PREDICATE_NAMESPACE_VERSION,
    canonical_predicate_direction,
    domain_predicate_metadata_valid,
    registered_inverse,
)
from app.evidence.registry import trusted_probe_ids
from app.validation.o2o_endpoints import expressions_equivalent


def explicit_relation_source_tables(blueprint):
    return {
        source.source_table
        for mapping in blueprint.object_to_object_mappings
        for source in (mapping.relation_source, mapping.json_relation_source)
        if source is not None
    }


def validate_explicit_relation_scope(blueprint, selection):
    """Inspection/citation does not authorize expanding the selected process."""
    scope = set(selection.selected_candidate.relevant_tables)
    outside = explicit_relation_source_tables(blueprint) - scope
    if outside:
        raise ValueError(
            "Explicit O2O source is outside the selected process scope: "
            + ", ".join(sorted(outside))
        )


def explicit_endpoint_columns(source):
    """Ordered raw components; scalar recipes keep their original shape."""
    get = (
        source.get
        if isinstance(source, dict)
        else lambda key: getattr(source, key, None)
    )
    return (
        get("source_columns") or [get("source_column")],
        get("target_columns") or [get("target_column")],
    )


def explicit_endpoint_expressions(mapping):
    from app.domain.source_identity import source_key_expression

    source = mapping.relation_source
    table = (
        source.get("source_table") if isinstance(source, dict) else source.source_table
    )
    get = (
        source.get
        if isinstance(source, dict)
        else lambda key: getattr(source, key, None)
    )
    return tuple(
        "json_array(" + ", ".join(f"{table}.{column}" for column in columns) + ")"
        if get(side + "_tuple_encoding") == "json_array"
        else source_key_expression(table, columns)
        for side, columns in zip(
            ("source", "target"), explicit_endpoint_columns(source), strict=True
        )
    )


def explicit_endpoint_matches(mapping):
    """Check endpoints independently; tuples require the complete serializer AST."""
    from sqlglot import parse, parse_one
    from sqlglot.errors import ParseError

    expected = explicit_endpoint_expressions(mapping)
    authored = (
        mapping.source_object_id_expression,
        mapping.target_object_id_expression,
    )
    matches = []
    for columns, actual, required in zip(
        explicit_endpoint_columns(mapping.relation_source), authored, expected,
        strict=True,
    ):
        if len(columns) == 1:
            matches.append(expressions_equivalent(actual, required))
        else:
            try:
                parsed = parse(actual, read="sqlite")
                matches.append(
                    len(parsed) == 1 and parsed[0] == parse_one(required, read="sqlite")
                )
            except ParseError:
                matches.append(False)
    return tuple(matches)


def explicit_expressions_match(mapping):
    return all(explicit_endpoint_matches(mapping))


class ExplicitRelationCitationError(ValueError):
    """A concrete source-contract failure, not an anonymous JSON error."""

    def __init__(self, message, mapping, details):
        super().__init__(message)
        from app.evidence.signatures import stable_signature

        self.mapping = mapping
        self.mapping_id = (
            f"o2o:{mapping.source_object_type}:{mapping.target_object_type}"
        )
        self.details = {**details, "mapping_signature": stable_signature(mapping)}


def explicit_relation_citation_details(schema, source):
    from app.validation.explicit_endpoint_citations import inspected_source_key_columns

    keys = inspected_source_key_columns(schema, source.source_table)
    allowed = {f"table:{source.source_table}", *keys}
    per_column = {}
    for column in dict.fromkeys(sum(explicit_endpoint_columns(source), [])):
        scoped = {
            f"column:{source.source_table}.{column}",
            *(key for key, columns in keys.items() if column in columns),
            *trusted_probe_ids(
                schema, source_table=source.source_table, source_column=column
            ),
        }
        allowed.update(scoped)
        per_column[column] = scoped
    citations = set(source.evidence_references)
    return {
        "contract_kind": "explicit_scalar_o2o_citations",
        "source_table": source.source_table,
        "endpoint_columns": sum(explicit_endpoint_columns(source), []),
        "invalid_citations": sorted(citations - allowed),
        "missing_endpoint_columns": [
            column for column, scoped in per_column.items() if not citations & scoped
        ],
        "allowed_citations": sorted(allowed),
        "required_local_column_citations": [
            f"column:{source.source_table}.{column}"
            for column in dict.fromkeys(sum(explicit_endpoint_columns(source), []))
        ],
    }


def validate_explicit_relation_source(schema, mapping):
    """Prove inspected row/column scope; full materialization proves membership.

    Citations are schema handles or acquired source-bound probes, not evidence
    that the LLM's business interpretation or relationship duration is correct.
    """
    source = mapping.relation_source
    if source is None:
        return
    # Recheck copied/saved models as model_copy can bypass typed validation.
    from app.domain.models import ExplicitRelationSource

    ExplicitRelationSource.model_validate(source.model_dump())
    if source.source_table not in schema.table_names:
        raise ValueError("Explicit O2O source table does not exist.")
    columns = {c.name: c for c in schema.get_table(source.source_table).columns}
    endpoint_columns = sum(explicit_endpoint_columns(source), [])
    if any(c not in columns for c in endpoint_columns):
        raise ValueError("Explicit O2O endpoint column does not exist.")
    if any(
        columns[c].data_type.upper() in {"BLOB", "JSON", "JSONB"}
        for c in endpoint_columns
    ):
        raise ValueError("Explicit O2O endpoints require scalar ID columns.")
    if mapping.join_path is not None or mapping.path_candidate_id is not None:
        raise ValueError("Explicit O2O source pairs must not add a join path.")
    if not explicit_expressions_match(mapping):
        raise ValueError(
            "Explicit O2O expressions must name exactly its two columns for "
            "scalar endpoints, or match the complete endpoint serializer for tuples."
        )
    details = explicit_relation_citation_details(schema, source)
    if details["invalid_citations"]:
        raise ExplicitRelationCitationError(
            "Explicit O2O cites unavailable or unrelated endpoint evidence; "
            "inspect citations for both endpoints.", mapping, details,
        )
    if details["missing_endpoint_columns"]:
        raise ExplicitRelationCitationError(
            "Explicit O2O must cite inspected evidence for both endpoints.",
            mapping, details,
        )
    if not mapping.qualifier or not mapping.relation_description:
        raise ValueError("Explicit O2O requires a qualifier and source interpretation.")
    if mapping.predicate_namespace_version == O2O_DOMAIN_PREDICATE_NAMESPACE_VERSION:
        valid = domain_predicate_metadata_valid(
            relation_type=mapping.relation_type,
            inverse_relation_type=mapping.inverse_relation_type,
            canonical_direction=mapping.canonical_direction,
            relation_description=mapping.relation_description,
        )
    else:
        inverse = registered_inverse(mapping.relation_type or "")
        valid = bool(
            mapping.predicate_namespace_version == O2O_PREDICATE_NAMESPACE_VERSION
            and inverse
            and mapping.inverse_relation_type == inverse
            and mapping.canonical_direction
            == canonical_predicate_direction(mapping.relation_type)
        )
    if not valid:
        raise ValueError("Explicit O2O requires complete directed predicate metadata.")


def explicit_pair_conditions(blueprint, mapping):
    """Only declared JSON family prefixes can narrow an explicit pair source.

    No membership join/filter removes orphan IDs. Unknown non-null endpoints in
    the declared family must survive into the full materialized validator.
    """
    from app.agents.sql_generation import _literal

    objects = {o.object_type: o for o in blueprint.object_mappings}
    source_expression, target_expression = explicit_endpoint_expressions(mapping)
    present = " AND ".join(
        f"{mapping.relation_source.source_table}.{column} IS NOT NULL"
        for column in sum(explicit_endpoint_columns(mapping.relation_source), [])
    )
    family_filters = []
    for (object_type, expression), columns in zip(
        (
            (mapping.source_object_type, source_expression),
            (mapping.target_object_type, target_expression),
        ),
        explicit_endpoint_columns(mapping.relation_source),
        strict=True,
    ):
        # Literal prefix scopes apply to scalar IDs only. Never drop serialized
        # tuples before complete materialized membership/type validation.
        if len(columns) > 1:
            continue
        sources = objects[object_type].reference_sources
        if not sources or any(s.value_prefix is None for s in sources):
            continue
        prefix_filters = [
            f"substr(CAST({expression} AS TEXT), 1, length({_literal(prefix)})) "
            f"= {_literal(prefix)}"
            for prefix in sorted({s.value_prefix for s in sources})
        ]
        family_filters.append("(" + " OR ".join(prefix_filters) + ")")
    return present, " AND ".join(family_filters) or "1=1"
