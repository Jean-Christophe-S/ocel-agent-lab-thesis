from __future__ import annotations

import re
from dataclasses import dataclass

from app.domain.models import (
    ForeignKeyInfo,
    ForeignKeyPathCandidate,
    ObjectMapping,
    ObjectObjectMapping,
    SchemaContext,
    SchemaEvidenceCatalog,
)

COLUMN_REFERENCE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)\b")


@dataclass(frozen=True)
class O2OEndpointAnalysis:
    """Compatibility of one O2O relation with its declared object identities."""

    source_expression_compatible: bool
    target_expression_compatible: bool
    expected_source_expression: str
    canonical_target_expression: str
    direct_fk_target_expressions: tuple[str, ...]
    referenced_target_tables: tuple[str, ...]

    @property
    def requires_join_path(self) -> bool:
        return bool(self.referenced_target_tables)

    @property
    def unique_direct_fk_target_expression(self) -> str | None:
        if len(self.direct_fk_target_expressions) != 1:
            return None
        return self.direct_fk_target_expressions[0]


def analyze_o2o_endpoints(
    schema_context: SchemaContext,
    mapping: ObjectObjectMapping,
    source_object: ObjectMapping,
    target_object: ObjectMapping,
) -> O2OEndpointAnalysis:
    """Resolve direct-FK and joined representations without process-name rules."""

    if mapping.json_relation_source is not None:
        source = mapping.json_relation_source
        expected = f"{source.source_table}.{source.json_column}"
        return O2OEndpointAnalysis(
            source_expression_compatible=expressions_equivalent(
                mapping.source_object_id_expression, expected
            ),
            target_expression_compatible=expressions_equivalent(
                mapping.target_object_id_expression, expected
            ),
            expected_source_expression=expected,
            canonical_target_expression=expected,
            direct_fk_target_expressions=(),
            referenced_target_tables=(),
        )
    if mapping.relation_source is not None:
        from app.validation.explicit_o2o import (
            explicit_endpoint_expressions,
            explicit_endpoint_matches,
        )

        expected_source, expected_target = explicit_endpoint_expressions(mapping)
        source_compatible, target_compatible = explicit_endpoint_matches(mapping)
        # This is the serialization contract, not a membership/semantic proof.
        # Independent source validation and complete materialized membership
        # remain mandatory before export.
        return O2OEndpointAnalysis(
            source_expression_compatible=source_compatible,
            target_expression_compatible=target_compatible,
            expected_source_expression=expected_source,
            canonical_target_expression=expected_target,
            direct_fk_target_expressions=(),
            referenced_target_tables=(),
        )

    direct_targets = direct_fk_target_id_expressions(
        schema_context,
        source_object=source_object,
        target_object=target_object,
    )
    target_expression = mapping.target_object_id_expression
    target_compatible = expressions_equivalent(
        target_expression,
        target_object.object_id_expression,
    ) or any(
        expressions_equivalent(target_expression, expression)
        for expression in direct_targets
    )
    referenced_tables = referenced_expression_tables(target_expression)
    return O2OEndpointAnalysis(
        source_expression_compatible=expressions_equivalent(
            mapping.source_object_id_expression,
            source_object.object_id_expression,
        ),
        target_expression_compatible=target_compatible,
        expected_source_expression=source_object.object_id_expression,
        canonical_target_expression=target_object.object_id_expression,
        direct_fk_target_expressions=direct_targets,
        referenced_target_tables=tuple(
            sorted(referenced_tables - {source_object.source_table})
        ),
    )


def direct_fk_target_id_expressions(
    schema_context: SchemaContext,
    *,
    source_object: ObjectMapping,
    target_object: ObjectMapping,
) -> tuple[str, ...]:
    """Rewrite a target object ID through forward FKs held by the source row."""

    rewritten: set[str] = set()
    for foreign_key in identity_key_relations(schema_context):
        if (
            foreign_key.source_table != source_object.source_table
            or foreign_key.target_table != target_object.source_table
        ):
            continue
        expression = _rewrite_target_expression_through_fk(
            target_object.object_id_expression,
            target_object.source_table,
            foreign_key,
        )
        if expression is not None:
            rewritten.add(expression)
    return tuple(sorted(rewritten, key=normalized_expression))


def explicit_composite_source_row_target(
    schema_context: SchemaContext,
    mapping: ObjectObjectMapping,
    source_object: ObjectMapping,
    target_object: ObjectMapping,
    candidate: ForeignKeyPathCandidate,
    catalog: SchemaEvidenceCatalog,
) -> str | None:
    """Restore a misdeclared scalar operator only from a complete source PK/FK.

    No explicit bridge is reinterpreted, and no scalar key fragment replaces
    a composite identity. The existing source-row operator retains full IDs.
    """
    from app.domain.source_identity import source_key_expression
    from app.evidence.registry import available_evidence_ids

    recipe = mapping.relation_source
    if (recipe is None or source_object.reference_sources
            or recipe.source_columns is not None or recipe.target_columns is not None):
        return None
    if recipe.source_table != source_object.source_table:
        return None
    table = schema_context.get_table(source_object.source_table)
    primary_key = table.primary_key
    if len(primary_key) < 2 or recipe.source_column not in primary_key:
        return None
    complete_id = source_key_expression(table.name, primary_key)
    if not (
        expressions_equivalent(source_object.object_id_expression, complete_id)
        and expressions_equivalent(mapping.source_object_id_expression, complete_id)
        and mapping.join_path is None
        and mapping.path_candidate_id is None
        and expressions_equivalent(
            mapping.target_object_id_expression,
            f"{table.name}.{recipe.target_column}",
        )
    ):
        return None
    if not (
        candidate.source_table == table.name
        and candidate.target_table == target_object.source_table
        and candidate.path_length == 1
        and len(candidate.steps) == 1
        and candidate.steps[0].direction == "forward"
        and candidate.shortest_path
        and candidate.equal_shortest_path_count == 1
        and not candidate.ambiguous
        and candidate.automatic_repair_eligible
        and not candidate.potential_fan_out_risk
    ):
        return None
    target_table = schema_context.get_table(target_object.source_table)
    if len(target_table.primary_key) != 1 or target_object.reference_sources:
        return None
    target_column = target_table.primary_key[0]
    if not expressions_equivalent(
        target_object.object_id_expression,
        f"{target_table.name}.{target_column}",
    ):
        return None
    declared = [
        fk
        for fk in schema_foreign_keys(schema_context)
        if fk.source_table == table.name
        and fk.target_table == target_table.name
        and fk.source_columns == [recipe.target_column]
        and fk.target_columns == [target_column]
        and _foreign_key_condition(fk) == candidate.steps[0].condition
    ]
    if len(declared) != 1:
        return None
    citations = set(recipe.evidence_references)
    required = {
        f"column:{table.name}.{column}"
        for column in (recipe.source_column, recipe.target_column)
    }
    if not required <= citations or not citations <= available_evidence_ids(
        schema_context, catalog
    ):
        return None
    return f"{table.name}.{recipe.target_column}"


def direct_fk_target_expression_for_candidate(
    schema_context: SchemaContext,
    *,
    source_object: ObjectMapping,
    target_object: ObjectMapping,
    candidate: ForeignKeyPathCandidate,
) -> str | None:
    """Resolve the target-ID rewrite represented by one direct forward path."""

    if (
        candidate.path_length != 1
        or len(candidate.steps) != 1
        or candidate.steps[0].direction != "forward"
    ):
        return None
    step = candidate.steps[0]
    for foreign_key in identity_key_relations(schema_context):
        if (
            foreign_key.source_table != source_object.source_table
            or foreign_key.target_table != target_object.source_table
            or _foreign_key_condition(foreign_key) != step.condition
        ):
            continue
        return _rewrite_target_expression_through_fk(
            target_object.object_id_expression,
            target_object.source_table,
            foreign_key,
        )
    return None


def expressions_equivalent(left: str, right: str) -> bool:
    return normalized_expression(left) == normalized_expression(right)


def normalized_expression(expression: str) -> str:
    return re.sub(r"\s+", " ", expression.strip()).casefold()


def referenced_expression_tables(expression: str) -> set[str]:
    return {match.group(1) for match in COLUMN_REFERENCE.finditer(expression)}


def schema_foreign_keys(schema_context: SchemaContext) -> list[ForeignKeyInfo]:
    foreign_keys = list(schema_context.foreign_keys)
    for table in schema_context.tables:
        foreign_keys.extend(table.foreign_keys)
    deduped: dict[
        tuple[str, tuple[str, ...], str, tuple[str, ...]], ForeignKeyInfo
    ] = {}
    for foreign_key in foreign_keys:
        key = (
            foreign_key.source_table,
            tuple(foreign_key.source_columns),
            foreign_key.target_table,
            tuple(foreign_key.target_columns),
        )
        deduped[key] = foreign_key
    return list(deduped.values())


def identity_key_relations(schema_context: SchemaContext) -> list[ForeignKeyInfo]:
    """Declared keys and fully included, safe inferred identity substitutions.

    Inferred evidence remains distinct in the persisted schema. Reusing its
    column pairs here only proves serialization compatibility; it does not
    establish business semantics or bypass materialized endpoint validation.
    """
    relations = schema_foreign_keys(schema_context)
    for relation in schema_context.inferred_relations:
        if not (
            relation.automatic_path_eligible
            and relation.confidence == "high"
            and relation.value_inclusion_ratio == 1.0
            and relation.target_unique
            and relation.composite_key_compatible
            and not relation.potential_fan_out_risk
            and relation.relationship in {"one_to_one", "many_to_one"}
        ):
            continue
        relations.append(
            ForeignKeyInfo(
                source_table=relation.source_table,
                source_columns=relation.source_columns,
                target_table=relation.target_table,
                target_columns=relation.target_columns,
                metadata={
                    "relation_basis": "inferred_value_profile",
                    "relation_evidence_id": relation.evidence_id,
                },
            )
        )
    # Run-owned, full-coverage probes are identity evidence only. They are not
    # inserted into foreign_keys or the automatic join-path catalog.
    for proof in schema_context.metadata.get("verified_identity_pairs", []):
        relations.append(ForeignKeyInfo.model_validate(proof))
    return relations


def _foreign_key_condition(foreign_key: ForeignKeyInfo) -> str:
    return " AND ".join(
        f"{foreign_key.source_table}.{source_column} = "
        f"{foreign_key.target_table}.{target_column}"
        for source_column, target_column in zip(
            foreign_key.source_columns,
            foreign_key.target_columns,
            strict=True,
        )
    )


def _rewrite_target_expression_through_fk(
    expression: str,
    target_table: str,
    foreign_key: ForeignKeyInfo,
) -> str | None:
    references = list(COLUMN_REFERENCE.finditer(expression))
    if not references or any(match.group(1) != target_table for match in references):
        return None
    source_by_target = dict(
        zip(
            foreign_key.target_columns,
            foreign_key.source_columns,
            strict=True,
        )
    )
    if any(match.group(2) not in source_by_target for match in references):
        return None

    def replace(match: re.Match[str]) -> str:
        return (
            f"{foreign_key.source_table}."
            f"{source_by_target[match.group(2)]}"
        )

    return COLUMN_REFERENCE.sub(replace, expression)
