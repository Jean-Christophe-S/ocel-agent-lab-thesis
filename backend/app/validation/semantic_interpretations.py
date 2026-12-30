"""Validate interpretation provenance without certifying model semantics.

Interpretations do not certify identities, clocks, joins or source populations.
The normal technical validators still own those decisions.
"""

from app.domain.models import ValidationIssue


def interpretation_entries(blueprint):
    if blueprint is None:
        return
    events = {m.event_type: m for m in blueprint.event_mappings}
    objects = {m.object_type: m for m in blueprint.object_mappings}
    joins = {path.name: set(path.tables) for path in blueprint.join_paths}
    for obj in blueprint.object_mappings:
        if obj.identity_alias_interpretation:
            owner = objects.get(obj.identity_alias_of)
            yield (
                "identity_alias", f"object:{obj.object_type}",
                obj.identity_alias_interpretation,
                {obj.source_table,
                 *(source.source_table for source in obj.reference_sources),
                 owner.source_table if owner else ""}, obj,
            )
    for event in blueprint.event_mappings:
        if event.time_contract and event.time_contract.semantic_interpretation:
            yield (
                "time_encoding", f"event-time:{event.event_type}",
                event.time_contract.semantic_interpretation,
                {event.source_table}, event,
            )
        if event.calendar_composition:
            yield (
                "calendar_composition", f"event-calendar:{event.event_type}",
                event.calendar_composition, {event.source_table}, event,
            )
        for item in event.activity_interpretations:
            yield (
                "activity",
                f"event:{event.event_type}",
                item,
                {event.source_table},
                event,
            )
    for relation in blueprint.event_to_object_mappings:
        variants = getattr(relation, "activity_role_interpretations", [])
        if relation.semantic_interpretation or variants:
            tables = {
                events[relation.event_type].source_table
                if relation.event_type in events
                else "",
                objects[relation.object_type].source_table
                if relation.object_type in objects
                else "",
            }
            tables.update(joins.get(relation.join_path, set()))
            if relation.semantic_interpretation:
                yield (
                    "e2o", f"e2o:{relation.event_type}:{relation.object_type}",
                    relation.semantic_interpretation, tables, relation,
                )
            for item in variants:
                yield (
                    "e2o_activity",
                    f"e2o:{relation.event_type}:{relation.object_type}:{item.source_value}",
                    item, tables, relation,
                )
    for relation in blueprint.object_to_object_mappings:
        if relation.semantic_interpretation:
            source = relation.relation_source or relation.json_relation_source
            tables = (
                {source.source_table}
                if source
                else {
                    objects[name].source_table
                    for name in (
                        relation.source_object_type,
                        relation.target_object_type,
                    )
                    if name in objects
                }
            )
            tables.update(joins.get(relation.join_path, set()))
            yield (
                "o2o",
                f"o2o:{relation.source_object_type}:{relation.target_object_type}",
                relation.semantic_interpretation,
                tables,
                relation,
            )
    for attribute in blueprint.attribute_mappings:
        contract = attribute.attribute_time_contract
        if contract and contract.semantic_interpretation:
            from app.validation.expression_joins import qualified_references

            yield (
                "attribute_time_encoding",
                f"attribute-time:{attribute.target_type}:{attribute.attribute_name}",
                contract.semantic_interpretation,
                {table for table, _ in qualified_references(
                    attribute.attribute_time_expression or ""
                )},
                attribute,
            )


def interpretation_errors(schema, blueprint):
    entries = list(interpretation_entries(blueprint))
    errors = []
    from app.domain.object_identity import validate_identity_aliases

    try:
        validate_identity_aliases(schema, blueprint)
    except (ValueError, KeyError) as exc:
        errors.append(("identity_alias", str(exc)))
    for relation in blueprint.object_to_object_mappings:
        if (relation.semantic_basis == "model_inferred") != bool(
            relation.semantic_interpretation
        ):
            errors.append(
                (
                    f"o2o:{relation.source_object_type}:{relation.target_object_type}",
                    "An inferred O2O needs semantic_basis=model_inferred and a "
                    "semantic_interpretation together; "
                    "it is not a source-proven predicate.",
                )
            )
    if not entries:
        return errors
    from app.evidence.registry import available_evidence_ids, trusted_probe_ids

    known = available_evidence_ids(schema)
    for kind, key, item, tables, mapping in entries:
        citations = set(item.evidence_references)
        scoped = {
            f"column:{table.name}.{column.name}"
            for table in schema.tables
            if table.name in tables
            for column in table.columns
        }
        for table in tables:
            scoped.update(trusted_probe_ids(schema, source_table=table))
        if not citations <= known or not citations & scoped:
            errors.append(
                (
                    key,
                    "Interpretation must cite available evidence and "
                    "at least one inspected column/probe in its source scope.",
                )
            )
        if kind in {"time_encoding", "attribute_time_encoding"}:
            from app.validation.expression_joins import (
                qualified_references,
                untransformed_value_column,
            )

            expression = (mapping.timestamp_expression if kind == "time_encoding"
                          else mapping.attribute_time_expression or "")
            contract = (mapping.time_contract if kind == "time_encoding"
                        else mapping.attribute_time_contract)
            clock_columns = {
                f"column:{table}.{column}"
                for table, column in qualified_references(expression)
            }
            if not clock_columns or not clock_columns <= citations:
                errors.append((
                    key, "Inferred time encoding must cite its actual source "
                    "clock columns.",
                ))
            reference = untransformed_value_column(expression)
            declaration = schema.metadata.get("declared_time_contracts", {}).get(
                ".".join(reference) if reference else ""
            )
            if declaration:
                from app.domain.models import TimeContract

                declared = TimeContract.model_validate(declaration)
                fields = {"encoding", "timezone", "format", "origin"}
                if declared.model_dump(include=fields) != contract.model_dump(
                    include=fields
                ):
                    errors.append((key, "A model interpretation cannot override "
                                   "the declared source clock contract."))
        if kind == "calendar_composition":
            from app.validation.calendar_compositions import (
                matched_calendar_composition,
            )

            if matched_calendar_composition(schema, mapping) is None:
                errors.append((
                    key, "Inferred calendar composition needs exact source inputs, "
                    "inspected parseable values and both column citations.",
                ))
        if kind in {"e2o", "e2o_activity"} and (
            mapping.qualifier_kind != "object_role"
            or mapping.role_namespace_version != "1.0"
        ):
            errors.append(
                (key, "Interpreted E2O roles still require the typed role contract.")
            )
        if kind == "e2o_activity":
            event = next(
                (m for m in blueprint.event_mappings
                 if m.event_type == mapping.event_type), None,
            )
            if event is None or not contextual_activity_column(event):
                errors.append((key, "Per-activity roles need a qualified raw column."))
            else:
                from sqlglot import parse_one

                column = parse_one(event.activity_expression, read="sqlite")
                citation = f"column:{column.table}.{column.name}"
                if (column.table != event.source_table
                        or column.name not in schema.column_names(event.source_table)
                        or citation not in citations):
                    errors.append((
                        key, "Per-activity roles must cite their existing raw "
                        "activity column on the event source table.",
                    ))
        if kind == "o2o":
            from app.domain.relation_semantics import domain_predicate_metadata_valid

            if (
                mapping.predicate_namespace_version != "domain:1.0"
                or mapping.qualifier != mapping.relation_type
                or not domain_predicate_metadata_valid(
                    relation_type=mapping.relation_type,
                    inverse_relation_type=mapping.inverse_relation_type,
                    canonical_direction=mapping.canonical_direction,
                    relation_description=mapping.relation_description,
                )
            ):
                errors.append(
                    (
                        key,
                        "Interpreted O2O requires an explicit domain:1.0 "
                        "predicate, matching qualifier, inverse and direction.",
                    )
                )
    for event in blueprint.event_mappings:
        items = event.activity_interpretations
        if not items:
            continue
        key = f"event:{event.event_type}"
        values = [item.source_value for item in items]
        if len(values) != len(set(values)):
            errors.append((key, "Activity interpretations cannot repeat a raw value."))
        if not event.activity_expression:
            if len(items) != 1 or values != [None]:
                errors.append(
                    (
                        key,
                        "A static activity needs one interpretation "
                        "with source_value=null.",
                    )
                )
            continue
        from sqlglot import exp, parse_one
        from sqlglot.errors import ParseError

        try:
            column = parse_one(event.activity_expression, read="sqlite")
            direct = (
                isinstance(column, exp.Column)
                and column.table == event.source_table
                and column.name in schema.column_names(event.source_table)
            )
        except (ValueError, KeyError, ParseError):
            direct = False
        if not direct or any(value is None for value in values):
            errors.append(
                (
                    key,
                    "Dynamic interpretations require one existing qualified "
                    "raw source column and explicit non-null source_value keys.",
                )
            )
        if not event.activity_label.strip() or any(
            c in event.activity_label for c in "[]\r\n"
        ):
            errors.append(
                (
                    key,
                    "The fallback activity label must be nonblank "
                    "and contain no brackets/newlines.",
                )
            )
    return errors


def validate_semantic_interpretations(schema, blueprint):
    errors = interpretation_errors(schema, blueprint)
    if errors:
        raise ValueError("; ".join(f"{key}: {message}" for key, message in errors))


def semantic_interpretation_issues(schema, blueprint):
    return [
        ValidationIssue(
            issue_id=f"semantic-interpretation-{index}",
            code="semantic_interpretation_invalid",
            category="blueprint_consistency_validation",
            severity="error",
            stage="agent3_blueprint",
            affected_artifact="extraction_blueprint",
            message=message,
            location=key,
            affected_mapping_ids=[key],
            blocking=True,
            suggested_repair_target="agent3_blueprint",
            supported_repair_strategies=["targeted_llm_patch", "human_review"],
        )
        for index, (key, message) in enumerate(interpretation_errors(schema, blueprint))
    ]


def interpreted_activity_sql(event):
    from app.agents.sql_generation import _literal

    items = event.activity_interpretations
    raw = event.activity_expression
    if not items:
        if contextual_activity_column(event):
            # Wrap every value of this raw column, including readable values.
            # Conditional wrapping of codes alone could collide with a literal
            # source value already spelled "Context [code]".
            expression = f"CAST(({raw}) AS TEXT)"
            return (
                f"{_literal(activity_display_context(event))}"
                f" || ' [' || {expression} || ']'"
            )
        return raw or _literal(event.activity_label)
    if not raw:
        return _literal(items[0].label)
    # Labels cannot contain brackets. The untouched raw suffix distinguishes
    # all values, including unseen ones and two codes with the same proposal.
    expression = f"CAST(({raw}) AS TEXT)"
    choices = " ".join(
        f"WHEN {_literal(item.source_value)} THEN {_literal(item.label)}"
        for item in items
    )
    return (
        f"(CASE {expression} {choices} ELSE {_literal(event.activity_label)} END)"
        f" || ' [' || {expression} || ']'"
    )


def contextual_activity_column(event):
    """Only a raw qualified column gets a contextual presentation by default.

    Computed expressions and source label lookups keep their authored result.
    This changes presentation, not activity grouping or source semantics.
    """
    if not event.activity_expression:
        return False
    from sqlglot import exp, parse_one
    from sqlglot.errors import ParseError

    try:
        expression = parse_one(event.activity_expression, read="sqlite")
    except ParseError:
        return False
    return isinstance(expression, exp.Column) and bool(expression.table)


def activity_display_context(event):
    import re

    def readable(value):
        text = " ".join(value.replace("[", "(").replace("]", ")").split())
        opaque = not any(c.isalpha() for c in text) or (
            not any(c.isspace() for c in text) and any(c.isdigit() for c in text)
        )
        return None if opaque else text

    for label in (event.activity_label, event.event_type):
        if label := readable(label):
            return label
    # No codebook is inferred from the table name: it supplies context only.
    table = re.sub(r"([a-z])([A-Z])", r"\1 \2", event.source_table)
    table = re.sub(r"[_\W]+", " ", table).strip()
    return f"{table or 'Source record'} observation"
