import json
import re
from datetime import UTC, datetime
from time import perf_counter

from app.domain.models import (
    AgentStepTrace,
    EventMapping,
    EventObjectMapping,
    ExtractionBlueprint,
    ForeignKeyInfo,
    JoinPath,
    JoinStep,
    ObjectMapping,
    ObjectObjectMapping,
    SchemaContext,
    SQLExtractionPlan,
    SQLExtractionStatement,
    SQLGenerationResult,
    standardized_intermediate_tables,
)
from app.domain.object_identity import canonical_object_mapping, canonical_object_type
from app.validation.expression_joins import expression_joins

COLUMN_REFERENCE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)\b")


class SQLGenerationAgent:
    """Agent 4: deterministically compile a Blueprint into read-only SQL."""

    agent_name = "agent_4_sql_generation"

    def __init__(self) -> None:
        self.last_trace: AgentStepTrace | None = None

    def run(
        self,
        schema_context: SchemaContext,
        extraction_blueprint: ExtractionBlueprint,
    ) -> SQLGenerationResult:
        """Compile the supported Blueprint subset without an LLM dependency."""
        started_at = datetime.now(UTC)
        started = perf_counter()
        output = _deterministic_sql(schema_context, extraction_blueprint)
        finished_at = datetime.now(UTC)
        output_json = output.model_dump(mode="json")
        self.last_trace = AgentStepTrace(
            step_name=self.agent_name,
            agent_name=self.agent_name,
            provider="deterministic",
            model="blueprint-to-sql-compiler",
            prompt_template_path="backend/app/agents/sql_generation.py",
            rendered_prompt="",
            input_snapshot={
                "schema_context": schema_context.model_dump(mode="json"),
                "extraction_blueprint": extraction_blueprint.model_dump(mode="json"),
            },
            raw_response=output_json,
            parsed_output=output_json,
            execution_mode="deterministic",
            output_source="deterministic_generator",
            parsing_skipped=True,
            llm_call_attempted=False,
            parsing_success=None,
            fallback_used=False,
            validation_errors=[],
            started_at=started_at,
            finished_at=finished_at,
            duration_ms=max((perf_counter() - started) * 1000, 0.0),
            token_usage=None,
        )
        return output


def _deterministic_sql(
    schema_context: SchemaContext,
    blueprint: ExtractionBlueprint,
) -> SQLGenerationResult:
    from app.validation.calendar_compositions import (
        validate_calendar_composition_authorization,
    )
    from app.validation.json_references import validate_reference_mappings
    from app.validation.local_clocks import validate_local_clock_authorization
    from app.validation.verified_associations import (
        validate_verified_association_bindings,
    )

    validate_calendar_composition_authorization(schema_context, blueprint)
    validate_local_clock_authorization(schema_context, blueprint)
    validate_verified_association_bindings(schema_context, blueprint)
    validate_reference_mappings(schema_context, blueprint)
    from app.validation.semantic_interpretations import (
        validate_semantic_interpretations,
    )

    validate_semantic_interpretations(schema_context, blueprint)
    object_object_relations_sql, object_object_warnings = _object_object_relations_sql(
        schema_context, blueprint
    )
    statements = [
        SQLExtractionStatement(
            intermediate_table="events",
            row_audits=_event_row_audits(blueprint),
            sql=_events_sql(schema_context, blueprint),
            purpose="Extract one row per blueprint event mapping.",
            blueprint_mapping="event_mappings",
        ),
        SQLExtractionStatement(
            intermediate_table="objects",
            row_audits=_object_row_audits(blueprint),
            sql=_objects_sql(blueprint),
            purpose="Extract one row per blueprint object mapping.",
            blueprint_mapping="object_mappings",
        ),
        SQLExtractionStatement(
            intermediate_table="event_object_relations",
            sql=_event_object_relations_sql(blueprint),
            purpose="Extract event-object links from blueprint E2O mappings.",
            blueprint_mapping="event_to_object_mappings",
        ),
        SQLExtractionStatement(
            intermediate_table="object_object_relations",
            row_audits=_explicit_o2o_row_audits(blueprint),
            sql=object_object_relations_sql,
            purpose="Extract object-object links from blueprint O2O mappings.",
            blueprint_mapping="object_to_object_mappings",
        ),
        SQLExtractionStatement(
            intermediate_table="event_attributes",
            sql=_event_attributes_sql(blueprint, schema_context=schema_context),
            purpose="Extract event-scoped attributes from blueprint mappings.",
            blueprint_mapping="attribute_mappings[event]",
        ),
        SQLExtractionStatement(
            intermediate_table="object_attributes",
            sql=_object_attributes_sql(blueprint),
            purpose="Extract object-scoped attributes from blueprint mappings.",
            blueprint_mapping="attribute_mappings[object]",
        ),
    ]
    extraction_plan = SQLExtractionPlan(
        statements=statements,
        assumptions=[
            "Generated SQL is deterministic SQLite SELECT SQL.",
        ],
        warnings=[
            *object_object_warnings,
            *(
                ["Local calendar clocks use explicitly marked UTC-shaped coordinates; "
                 "source UTC and cross-clock ordering are not established."]
                if any(
                    m.time_contract
                    and m.time_contract.timezone_basis == "local_coordinate"
                    for m in blueprint.event_mappings
                ) else []
            ),
        ],
    )
    return SQLGenerationResult(
        mode="deterministic",
        generated_sql_statements=[
            statement.sql for statement in extraction_plan.statements
        ],
        intermediate_tables=standardized_intermediate_tables(),
        extraction_plan=extraction_plan,
        assumptions=extraction_plan.assumptions,
        warnings=extraction_plan.warnings,
    )


def _events_sql(
    schema_context: SchemaContext,
    blueprint: ExtractionBlueprint,
) -> str:
    from app.validation.semantic_interpretations import interpreted_activity_sql

    branches = [
        _select_sql(
            columns={
                "event_id": _text(mapping.event_id_expression),
                "event_type": _literal(mapping.event_type),
                "activity": interpreted_activity_sql(mapping),
                "timestamp": _timestamp_expression(mapping),
                "source_table": _literal(mapping.source_table),
                "source_pk": _text(
                    _event_source_key_expression(schema_context, mapping)
                ),
            },
            from_table=mapping.source_table,
            joins=_event_joins(blueprint, mapping),
            where=_event_where(mapping, blueprint),
        )
        for mapping in blueprint.event_mappings
    ]
    return _intermediate_sql("events", branches, _columns("events"))


def _event_source_key_expression(
    schema_context: SchemaContext,
    mapping: EventMapping,
) -> str:
    if mapping.event_source_key_expression:
        return mapping.event_source_key_expression
    table = schema_context.get_table(mapping.source_table)
    primary_key = table.primary_key or [
        column.name for column in table.columns if column.is_primary_key
    ]
    if not primary_key:
        return f"{mapping.source_table}.rowid"
    qualified = [f"{mapping.source_table}.{column}" for column in primary_key]
    if len(qualified) == 1:
        return qualified[0]
    return " || ':' || ".join(f"CAST({column} AS TEXT)" for column in qualified)


def _e2o_qualifier(mapping: EventObjectMapping) -> str:
    if mapping.qualifier_kind == "object_role" and mapping.role_key:
        from app.domain.relation_semantics import canonical_e2o_role

        role = canonical_e2o_role(mapping.role_key)
        if role is None:
            raise ValueError("Cannot compile an unregistered typed E2O role.")
        return role
    return mapping.qualifier


def _e2o_qualifier_sql(mapping, event):
    fallback = _literal(_e2o_qualifier(mapping))
    items = getattr(mapping, "activity_role_interpretations", [])
    if not items:
        return fallback
    choices = " ".join(
        f"WHEN {_literal(item.source_value)} THEN {_literal(item.role_key)}"
        for item in items
    )
    return (
        f"CASE CAST(({event.activity_expression}) AS TEXT) {choices} "
        f"ELSE {fallback} END"
    )


def _object_id(blueprint, object_type, expression):
    mapping = canonical_object_mapping(blueprint, object_type)
    if not mapping.namespace_id:
        return _text(expression)
    # Length-prefixed type names are injective; SQLite || preserves NULL IDs.
    prefix = f"{len(mapping.object_type)}:{mapping.object_type}:"
    return f"{_literal(prefix)} || {_text(expression)}"


def _event_joins(blueprint, event, extra_expression=None):
    expressions = [
        event.activity_expression,
        event.timestamp_expression,
        event.event_id_expression,
        event.event_source_key_expression,
        _event_where(event, blueprint),
        extra_expression,
    ]
    combined = "COALESCE(" + ", ".join(f"({e})" for e in expressions if e) + ", NULL)"
    return [
        _join_step_sql(step)
        for step in expression_joins(blueprint, event.source_table, combined)
    ]


def _objects_sql(blueprint: ExtractionBlueprint) -> str:
    branches = [
        _select_sql(
            columns={
                "object_id": _object_id(
                    blueprint, mapping.object_type, mapping.object_id_expression
                ),
                "object_type": _literal(mapping.object_type),
                "source_table": _literal(mapping.source_table),
                "source_pk": _text(mapping.object_id_expression),
            },
            from_table=mapping.source_table,
            distinct=True,
        )
        for mapping in blueprint.object_mappings
        if not mapping.reference_sources and not mapping.identity_alias_of
    ]
    from app.validation.json_references import reference_sql

    for mapping in blueprint.object_mappings:
        if not mapping.reference_sources or mapping.identity_alias_of:
            continue
        sources = []
        for source in mapping.reference_sources:
            join, where = reference_sql(source)
            sources.append(
                _select_sql(
                    columns={
                        "object_id": _object_id(
                            blueprint, mapping.object_type, "__ocel_reference.value"
                        ),
                        "source_table": _literal(source.source_table),
                        "source_pk": "__ocel_reference.value",
                    },
                    from_table=source.source_table,
                    joins=[join],
                    where=where,
                    distinct=True,
                )
            )
        # The reference identifies the object across source tables. Keep one stable
        # provenance representative; all contributing sources remain in the blueprint.
        branches.append(
            f"SELECT object_id, {_literal(mapping.object_type)} AS object_type, "
            "MIN(source_table) AS source_table, source_pk FROM ("
            + _union_all_sql(sources)
            + ") GROUP BY object_id, source_pk"
        )
    return _intermediate_sql("objects", branches, _columns("objects"))


def _object_row_audits(blueprint):
    audits = []
    for obj in blueprint.object_mappings:
        if not obj.reference_sources:
            audits.append(
                {
                    "object_type": obj.object_type,
                    "sql": f"SELECT COUNT(*) AS source_rows FROM {obj.source_table}",
                }
            )
        for source in obj.reference_sources:
            if obj.identity_alias_of:
                from app.domain.object_identity import identity_alias_row_audit

                audits.append(identity_alias_row_audit(blueprint, obj, source))
                continue
            col = f'"{source.source_table}"."{source.json_column}"'
            path = _literal(source.array_path)
            safe = f"CASE WHEN json_valid({col}) THEN {col} ELSE 'null' END"
            array = (
                f"CASE WHEN json_type({safe}, {path}) = 'array' "
                f"THEN json_extract({safe}, {path}) ELSE '[]' END"
            )
            audits.append(
                {
                    "object_type": obj.object_type,
                    "reference_source": (
                        f"{source.source_table}.{source.json_column}:"
                        f"{source.array_path}"
                    ),
                    "sql": f"SELECT COUNT(*) AS source_rows, "
                    f"SUM(CASE WHEN {col} IS NOT NULL AND "
                    f"(json_valid({col}) = 0 OR "
                    f"COALESCE(json_type({safe}, {path}), '') <> 'array') "
                    f"THEN 1 ELSE 0 END) AS invalid_reference_rows, "
                    f"SUM(CASE WHEN EXISTS (SELECT 1 FROM json_each({array}) "
                    f"WHERE type <> 'text' OR length(value) = 0) "
                    f"THEN 1 ELSE 0 END) AS unsupported_reference_rows "
                    f"FROM {source.source_table}",
                }
            )
    return audits


def _event_object_relations_sql(blueprint: ExtractionBlueprint) -> str:
    event_by_type = {
        mapping.event_type: mapping for mapping in blueprint.event_mappings
    }
    branches = []
    for mapping in blueprint.event_to_object_mappings:
        event_mapping = event_by_type[mapping.event_type]
        obj = next(
            o for o in blueprint.object_mappings if o.object_type == mapping.object_type
        )
        from app.validation.json_references import (
            reference_sql,
            scalar_reference_column,
        )

        if obj.reference_sources and scalar_reference_column(obj, mapping) is None:
            for source in obj.reference_sources:
                if (
                    source.source_table != event_mapping.source_table
                    or mapping.object_id_expression
                    != f"{source.source_table}.{source.json_column}"
                ):
                    continue
                join, where = reference_sql(source)
                branches.append(
                    _select_sql(
                        columns={
                            "event_id": _text(event_mapping.event_id_expression),
                            "object_id": _object_id(
                                blueprint, obj.object_type, "__ocel_reference.value"
                            ),
                            "object_type": _literal(
                                canonical_object_type(blueprint, obj.object_type)
                            ),
                            "qualifier": _e2o_qualifier_sql(mapping, event_mapping),
                        },
                        from_table=event_mapping.source_table,
                        joins=[*_event_joins(blueprint, event_mapping), join],
                        where=(
                            f"({_event_where(event_mapping, blueprint)}) AND ({where})"
                        ),
                        distinct=True,
                    )
                )
            continue
        from_table, joins = _from_and_joins(
            blueprint,
            event_mapping.source_table,
            mapping.join_path,
        )
        joins = list(dict.fromkeys([*joins, *_event_joins(blueprint, event_mapping)]))
        branches.append(
            _select_sql(
                columns={
                    "event_id": _text(event_mapping.event_id_expression),
                    "object_id": _object_id(
                        blueprint, mapping.object_type, mapping.object_id_expression
                    ),
                    "object_type": _literal(
                        canonical_object_type(blueprint, mapping.object_type)
                    ),
                    "qualifier": _e2o_qualifier_sql(mapping, event_mapping),
                },
                from_table=from_table,
                joins=joins,
                where=(
                    f"({_event_where(event_mapping, blueprint)}) AND "
                    f"({mapping.object_id_expression}) IS NOT NULL"
                ),
                distinct=bool(obj.reference_sources),
            )
        )
    return _intermediate_sql(
        "event_object_relations",
        branches,
        _columns("event_object_relations"),
    )


def _object_object_relations_sql(
    schema_context: SchemaContext,
    blueprint: ExtractionBlueprint,
) -> tuple[str, list[str]]:
    object_by_type = {
        mapping.object_type: mapping for mapping in blueprint.object_mappings
    }
    branches = []
    warnings: list[str] = []
    for mapping in blueprint.object_to_object_mappings:
        source_object = object_by_type[mapping.source_object_type]
        if mapping.json_relation_source is not None:
            from app.validation.json_o2o import json_relation_binding_sql

            binding = json_relation_binding_sql(mapping.json_relation_source)
            branches.append(_select_sql(
                columns={
                    "object_id_1": _object_id(
                        blueprint, mapping.source_object_type,
                        binding["source_expression"],
                    ),
                    "object_type_1": _literal(
                        canonical_object_type(blueprint, mapping.source_object_type)
                    ),
                    "object_id_2": _object_id(
                        blueprint, mapping.target_object_type,
                        binding["target_expression"],
                    ),
                    "object_type_2": _literal(
                        canonical_object_type(blueprint, mapping.target_object_type)
                    ),
                    "qualifier": _literal(mapping.relation_type or mapping.qualifier),
                },
                from_table=mapping.json_relation_source.source_table,
                where=f"({binding['present']}) AND ({binding['valid']})",
                distinct=True,
            ))
            continue
        if mapping.relation_source is not None:
            from app.validation.explicit_o2o import (
                explicit_endpoint_expressions,
                explicit_pair_conditions,
            )

            source_expression, target_expression = explicit_endpoint_expressions(
                mapping
            )
            present, family = explicit_pair_conditions(blueprint, mapping)
            branches.append(_select_sql(
                columns={
                    "object_id_1": _object_id(
                        blueprint, mapping.source_object_type, source_expression
                    ),
                    "object_type_1": _literal(
                        canonical_object_type(blueprint, mapping.source_object_type)
                    ),
                    "object_id_2": _object_id(
                        blueprint, mapping.target_object_type, target_expression
                    ),
                    "object_type_2": _literal(
                        canonical_object_type(blueprint, mapping.target_object_type)
                    ),
                    "qualifier": _literal(mapping.relation_type or mapping.qualifier),
                },
                from_table=mapping.relation_source.source_table,
                where=f"({present}) AND ({family})",
            ))
            continue
        from_table, joins = _from_and_joins(
            blueprint,
            source_object.source_table,
            mapping.join_path,
        )
        available_tables = _available_tables(from_table, joins)
        if (
            mapping.source_object_id_expression.strip()
            != source_object.object_id_expression.strip()
        ):
            warnings.append(
                "O2O mapping "
                f"{mapping.source_object_type}->{mapping.target_object_type} "
                "uses source_object_id_expression "
                f"'{mapping.source_object_id_expression}' instead of the "
                f"{mapping.source_object_type} object ID expression "
                f"'{source_object.object_id_expression}'. Agent 4 uses the "
                "declared source object mapping for object_id_1."
            )
        source_expression, joins, available_tables, source_warnings = (
            _resolve_o2o_expression(
                schema_context=schema_context,
                mapping=mapping,
                source_object=source_object,
                expression=source_object.object_id_expression,
                expression_role="source_object_id_expression",
                joins=joins,
                available_tables=available_tables,
            )
        )
        target_expression, joins, available_tables, target_warnings = (
            _resolve_o2o_expression(
                schema_context=schema_context,
                mapping=mapping,
                source_object=source_object,
                expression=mapping.target_object_id_expression,
                expression_role="target_object_id_expression",
                joins=joins,
                available_tables=available_tables,
            )
        )
        warnings.extend(source_warnings)
        warnings.extend(target_warnings)
        branches.append(
            _select_sql(
                columns={
                    "object_id_1": _object_id(
                        blueprint, mapping.source_object_type, source_expression
                    ),
                    "object_type_1": _literal(
                        canonical_object_type(blueprint, mapping.source_object_type)
                    ),
                    "object_id_2": _object_id(
                        blueprint, mapping.target_object_type, target_expression
                    ),
                    "object_type_2": _literal(
                        canonical_object_type(blueprint, mapping.target_object_type)
                    ),
                    "qualifier": _literal(mapping.relation_type or mapping.qualifier),
                },
                from_table=from_table,
                joins=joins,
                # A nullable FK denotes an absent relationship, not a dangling
                # object. Keep non-null unknown IDs for structural validation.
                where=(
                    f"({source_expression}) IS NOT NULL AND "
                    f"({target_expression}) IS NOT NULL"
                ),
            )
        )
    return _intermediate_sql(
        "object_object_relations",
        branches,
        _columns("object_object_relations"),
    ), _dedupe(warnings)


def _explicit_o2o_row_audits(blueprint):
    from app.validation.explicit_o2o import (
        explicit_endpoint_columns,
        explicit_endpoint_expressions,
        explicit_pair_conditions,
    )

    audits = []
    for mapping in blueprint.object_to_object_mappings:
        if mapping.json_relation_source is not None:
            from app.validation.json_o2o import json_relation_row_audit

            audits.append(json_relation_row_audit(mapping))
            continue
        source = mapping.relation_source
        if source is None:
            continue
        left, right = explicit_endpoint_expressions(mapping)
        present, family = explicit_pair_conditions(blueprint, mapping)
        malformed = " OR ".join(
            f"(typeof({col}) NOT IN ('null', 'text', 'integer', 'real') "
            f"OR ({col} IS NOT NULL AND length(CAST({col} AS TEXT)) = 0))"
            for col in (
                f"{source.source_table}.{column}"
                for column in sum(explicit_endpoint_columns(source), [])
            )
        )
        audits.append({
            "origin": "explicit_scalar_o2o_source",
            "source_table": source.source_table,
            "source_column": ",".join(explicit_endpoint_columns(source)[0]),
            "target_column": ",".join(explicit_endpoint_columns(source)[1]),
            "source_columns": json.dumps(explicit_endpoint_columns(source)[0]),
            "target_columns": json.dumps(explicit_endpoint_columns(source)[1]),
            "source_object_type": mapping.source_object_type,
            "target_object_type": mapping.target_object_type,
            "qualifier": mapping.relation_type or mapping.qualifier,
            "evidence_references": json.dumps(source.evidence_references),
            "sql": f"SELECT COUNT(*) AS source_rows, "
            f"COALESCE(SUM(CASE WHEN NOT ({present}) THEN 1 ELSE 0 END), 0) "
            f"AS null_endpoint_rows, "
            f"COALESCE(SUM(CASE WHEN {malformed} THEN 1 ELSE 0 END), 0) "
            f"AS malformed_endpoint_rows, "
            f"COALESCE(SUM(CASE WHEN ({present}) AND NOT ({family}) "
            f"THEN 1 ELSE 0 END), 0) AS other_family_rows, "
            f"COALESCE(SUM(CASE WHEN ({present}) AND ({family}) "
            f"THEN 1 ELSE 0 END), 0) AS selected_pair_rows "
            f"FROM {source.source_table}",
        })
    return audits


def _event_attributes_sql(
    blueprint: ExtractionBlueprint, *, schema_context: SchemaContext | None = None
) -> str:
    event_by_type = {
        mapping.event_type: mapping for mapping in blueprint.event_mappings
    }
    grouped = {}
    ordered = []
    for mapping in blueprint.attribute_mappings:
        if mapping.target_scope != "event":
            continue
        event = event_by_type[mapping.target_type]
        joins = tuple(_event_joins(blueprint, event, mapping.source_expression))
        where = _event_where(event, blueprint)
        key = (event.event_type, event.source_table, joins, where)
        grouped.setdefault(key, []).append(mapping)
        ordered.append((key, mapping))
    from app.domain.models import AttributeMapping
    from app.validation.calendar_compositions import (
        RAW_DATE,
        RAW_SECONDS,
        matched_calendar_composition,
    )
    from app.validation.local_clocks import CLOCK_SCOPE, RAW_CLOCK, TIME_BASIS

    for event in blueprint.event_mappings:
        from app.validation.semantic_interpretations import contextual_activity_column

        if not event.activity_interpretations and not contextual_activity_column(event):
            continue
        name = "ocel_raw_activity"
        if any(
            key[0] == event.event_type and m.attribute_name == name
            for key, m in ordered
        ):
            raise ValueError(
                "Reserved interpretation provenance attribute conflicts with blueprint."
            )
        expression = event.activity_expression or _literal(event.activity_label)
        mapping = AttributeMapping(
            target_scope="event",
            target_type=event.event_type,
            attribute_name=name,
            source_expression=expression,
        )
        joins = tuple(_event_joins(blueprint, event, expression))
        key = (
            event.event_type, event.source_table, joins, _event_where(event, blueprint)
        )
        grouped.setdefault(key, []).append(mapping)
        ordered.append((key, mapping))

    for event in blueprint.event_mappings:
        if (
            not event.time_contract
            or event.time_contract.timezone_basis != "local_coordinate"
        ):
            continue
        raw = event.timestamp_expression
        text = f"trim(CAST(({raw}) AS TEXT))"
        basis = (
            f"CASE WHEN {text} GLOB '*Z' OR "
            f"{text} GLOB '*[+-][0-9][0-9]:[0-9][0-9]' "
            "THEN 'offset_aware' ELSE 'local_coordinate' END"
            if event.time_contract.encoding == "iso8601"
            else "'local_coordinate'"
        )
        additions = {
            RAW_CLOCK: raw,
            TIME_BASIS: basis,
            CLOCK_SCOPE: _literal(event.source_table + "|" + raw),
        }
        composition = (
            matched_calendar_composition(schema_context, event)
            if schema_context else None
        )
        if composition is not None:
            additions[RAW_DATE] = f'{event.source_table}.{composition.date_column}'
            additions[RAW_SECONDS] = f'{event.source_table}.{composition.time_column}'
        if any(
            key[0] == event.event_type and mapping.attribute_name in additions
            for key, mapping in ordered
        ):
            raise ValueError(
                "Reserved local-clock provenance attribute conflicts with blueprint."
            )
        for name, expression in additions.items():
            mapping = AttributeMapping(
                target_scope="event", target_type=event.event_type,
                attribute_name=name, source_expression=expression,
            )
            joins = tuple(_event_joins(blueprint, event, expression))
            key = (
                event.event_type, event.source_table,
                joins, _event_where(event, blueprint),
            )
            grouped.setdefault(key, []).append(mapping)
            ordered.append((key, mapping))
    # Sharing a costly occurrence key/filter avoids repeating its AST and source
    # scan per attribute. Bound compiler-owned CTEs to the standard three-CTE
    # preview allowance; keep every remaining branch in its original form.
    candidates = sorted(
        (key for key, mappings in grouped.items() if len(mappings) >= 3),
        key=lambda key: -(
            (len(grouped[key]) - 1)
            * (len(event_by_type[key[0]].event_id_expression) + len(key[3]))
        ),
    )[:3]
    reserved = set(schema_context.table_names) if schema_context else {
        *[event.source_table for event in blueprint.event_mappings],
        *[obj.source_table for obj in blueprint.object_mappings],
        *[table for path in blueprint.join_paths for table in path.tables],
    }
    ctes, shared = [], {}
    ordinal = 0
    for key in candidates:
        while True:
            ordinal += 1
            name = f"__ocel_attribute_rows_{ordinal:04d}"
            if name.lower() not in {table.lower() for table in reserved}:
                break
        reserved.add(name)
        event = event_by_type[key[0]]
        columns = {"event_id": _text(event.event_id_expression)}
        for index, mapping in enumerate(grouped[key]):
            column = f"attribute_value_{index:04d}"
            columns[column] = _attribute_text(mapping.source_expression)
            shared[id(mapping)] = (name, column)
        body = _select_sql(
            columns=columns,
            from_table=event.source_table,
            joins=list(key[2]),
            where=key[3],
        )
        ctes.append(f"{name} AS ({body})")
    branches = []
    for key, mapping in ordered:
        if id(mapping) in shared:
            name, column = shared[id(mapping)]
            branches.append(_select_sql(
                columns={
                    "event_id": "event_id",
                    "attribute_name": _literal(mapping.attribute_name),
                    "attribute_value": column,
                },
                from_table=name,
            ))
            continue
        event_mapping = event_by_type[mapping.target_type]
        branches.append(
            _select_sql(
                columns={
                    "event_id": _text(event_mapping.event_id_expression),
                    "attribute_name": _literal(mapping.attribute_name),
                    "attribute_value": _attribute_text(mapping.source_expression),
                },
                from_table=event_mapping.source_table,
                joins=list(key[2]),
                where=key[3],
            )
        )
    sql = _intermediate_sql("event_attributes", branches, _columns("event_attributes"))
    if ctes:
        header, _, body = sql.partition("\n")
        # Retain the existing top-level SELECT execution boundary. The compiler
        # owns these nonrecursive CTEs; all ordinary query gates still apply.
        sql = (
            header + "\nSELECT * FROM (WITH " + ",\n".join(ctes)
            + "\n" + body + ")"
        )
    return sql


def _object_attributes_sql(blueprint: ExtractionBlueprint) -> str:
    object_by_type = {
        mapping.object_type: mapping for mapping in blueprint.object_mappings
    }
    branches = []
    for mapping in blueprint.attribute_mappings:
        if mapping.target_scope != "object":
            continue
        object_mapping = object_by_type[mapping.target_type]
        branches.append(
            _select_sql(
                columns={
                    "object_id": _object_id(
                        blueprint,
                        mapping.target_type,
                        object_mapping.object_id_expression,
                    ),
                    "object_type": _literal(mapping.target_type),
                    "attribute_name": _literal(mapping.attribute_name),
                    "attribute_value": _attribute_text(mapping.source_expression),
                    "temporal_kind": _literal(
                        mapping.temporal_kind
                        or (
                            "static"
                            if mapping.temporal_behavior == "stable"
                            else "snapshot"
                        )
                    ),
                    "attribute_time": _attribute_time_sql(mapping),
                    "source_evidence": _literal(
                        json.dumps(mapping.evidence_references)
                    ),
                },
                from_table=object_mapping.source_table,
                joins=[
                    _join_step_sql(step)
                    for step in expression_joins(
                        blueprint,
                        object_mapping.source_table,
                        f"COALESCE({mapping.source_expression}, "
                        f"{mapping.attribute_time_expression or 'NULL'})",
                    )
                ],
            )
        )
    return _intermediate_sql(
        "object_attributes",
        branches,
        _columns("object_attributes"),
    )


def _resolve_o2o_expression(
    *,
    schema_context: SchemaContext,
    mapping: ObjectObjectMapping,
    source_object: ObjectMapping,
    expression: str,
    expression_role: str,
    joins: list[str],
    available_tables: set[str],
) -> tuple[str, list[str], set[str], list[str]]:
    warnings: list[str] = []
    referenced_tables = _referenced_tables(expression)
    missing_tables = referenced_tables - available_tables
    if not missing_tables:
        return expression, joins, available_tables, warnings

    if expression_role == "target_object_id_expression":
        source_fk_expression = _direct_fk_source_expression(
            schema_context,
            source_table=source_object.source_table,
            target_expression=expression,
        )
        if source_fk_expression is not None:
            return source_fk_expression, joins, available_tables, warnings

    updated_joins = list(joins)
    updated_available_tables = set(available_tables)
    for missing_table in sorted(missing_tables):
        inferred_join = _direct_fk_join_sql(
            schema_context,
            joined_tables=updated_available_tables,
            target_table=missing_table,
        )
        if inferred_join is None:
            continue
        updated_joins.append(inferred_join)
        updated_available_tables.add(missing_table)

    unresolved_tables = _referenced_tables(expression) - updated_available_tables
    if not unresolved_tables:
        return expression, updated_joins, updated_available_tables, warnings

    warnings.append(
        "O2O mapping "
        f"{mapping.source_object_type}->{mapping.target_object_type} "
        f"{expression_role} references unreachable table(s) "
        f"{', '.join(sorted(unresolved_tables))}. "
        "No named join path or direct FK path was available, so Agent 4 emitted "
        "NULL for this expression to keep generated SQL executable."
    )
    return "NULL", updated_joins, updated_available_tables, warnings


def _direct_fk_source_expression(
    schema_context: SchemaContext,
    *,
    source_table: str,
    target_expression: str,
) -> str | None:
    reference = _single_column_reference(target_expression)
    if reference is None:
        return None
    target_table, target_column = reference
    for foreign_key in _foreign_keys(schema_context):
        if (
            foreign_key.source_table == source_table
            and foreign_key.target_table == target_table
            and len(foreign_key.source_columns) == 1
            and len(foreign_key.target_columns) == 1
            and foreign_key.target_columns[0] == target_column
        ):
            return f"{source_table}.{foreign_key.source_columns[0]}"
    return None


def _direct_fk_join_sql(
    schema_context: SchemaContext,
    *,
    joined_tables: set[str],
    target_table: str,
) -> str | None:
    for joined_table in sorted(joined_tables):
        for foreign_key in _foreign_keys(schema_context):
            if (
                foreign_key.source_table == joined_table
                and foreign_key.target_table == target_table
            ):
                return _join_sql_from_foreign_key(
                    join_table=target_table,
                    foreign_key=foreign_key,
                )
            if (
                foreign_key.target_table == joined_table
                and foreign_key.source_table == target_table
            ):
                return _join_sql_from_foreign_key(
                    join_table=target_table,
                    foreign_key=foreign_key,
                )
    return None


def _join_sql_from_foreign_key(
    *,
    join_table: str,
    foreign_key: ForeignKeyInfo,
) -> str:
    conditions = [
        f"{foreign_key.source_table}.{source_column} = "
        f"{foreign_key.target_table}.{target_column}"
        for source_column, target_column in zip(
            foreign_key.source_columns,
            foreign_key.target_columns,
            strict=True,
        )
    ]
    return f"INNER JOIN {join_table} ON {' AND '.join(conditions)}"


def _available_tables(from_table: str, joins: list[str]) -> set[str]:
    tables = {from_table}
    for join in joins:
        match = re.search(
            r"\bJOIN\s+([A-Za-z_][A-Za-z0-9_]*)\b",
            join,
            re.IGNORECASE,
        )
        if match:
            tables.add(match.group(1))
    return tables


def _referenced_tables(expression: str) -> set[str]:
    return {match.group(1) for match in COLUMN_REFERENCE.finditer(expression)}


def _single_column_reference(expression: str) -> tuple[str, str] | None:
    stripped = expression.strip()
    match = COLUMN_REFERENCE.fullmatch(stripped)
    if match is None:
        return None
    return match.group(1), match.group(2)


def _foreign_keys(schema_context: SchemaContext) -> list[ForeignKeyInfo]:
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


def _dedupe(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))


def _select_sql(
    columns: dict[str, str],
    from_table: str,
    joins: list[str] | None = None,
    where: str | None = None,
    distinct: bool = False,
) -> str:
    select_list = ", ".join(
        f"{expression} AS {column}" for column, expression in columns.items()
    )
    sql = f"SELECT {'DISTINCT ' if distinct else ''}{select_list} FROM {from_table}"
    for join in joins or []:
        sql = f"{sql} {join}"
    if where:
        sql = f"{sql} WHERE {where}"
    return sql


def _event_where(
    mapping: EventMapping, blueprint: ExtractionBlueprint | None = None
) -> str:
    if mapping.time_contract and mapping.time_contract.invalid_policy == "exclude":
        expression = _timestamp_expression(mapping)
    else:
        expression = mapping.timestamp_expression
    from app.validation.calendar_compositions import calendar_input_presence

    presence = calendar_input_presence(mapping)
    non_null_timestamp = (
        f"({presence})"
        if presence and not (
            mapping.time_contract and mapping.time_contract.invalid_policy == "exclude"
        )
        else f"{expression} IS NOT NULL"
    )
    if mapping.exclude_if_coincident_with:
        if blueprint is None:
            raise ValueError("Coincidence exclusion requires the full blueprint.")
        reference = next(
            m
            for m in blueprint.event_mappings
            if m.event_type == mapping.exclude_if_coincident_with
        )
        ref_time = _timestamp_expression(reference)
        # Keep the event if the reference is absent or outside its selected scope.
        selected = reference.where_condition or "1=1"
        non_null_timestamp += (
            f" AND NOT (COALESCE(({selected}), 0) AND {ref_time} IS NOT NULL "
            f"AND {_timestamp_expression(mapping)} = {ref_time})"
        )
    if mapping.where_condition:
        return f"({mapping.where_condition}) AND {non_null_timestamp}"
    return non_null_timestamp


def _from_and_joins(
    blueprint: ExtractionBlueprint,
    default_table: str,
    join_path_name: str | None,
) -> tuple[str, list[str]]:
    if join_path_name is None:
        return default_table, []
    join_path = _join_path_by_name(blueprint)[join_path_name]
    return join_path.base_table, [_join_step_sql(join) for join in join_path.joins]


def _join_step_sql(join: JoinStep) -> str:
    join_type = join.join_type or "inner"
    sql_join_type = {
        "inner": "INNER",
        "left": "LEFT",
        "left outer": "LEFT OUTER",
    }[join_type]
    return f"{sql_join_type} JOIN {join.table} ON {join.condition}"


def _intermediate_sql(
    table_name: str,
    branches: list[str],
    columns: list[str],
) -> str:
    body = _union_all_sql(branches) if branches else _empty_select(columns)
    return f"-- intermediate_table: {table_name}\n{body}"


def _union_all_sql(branches: list[str]) -> str:
    """Keep each compound below SQLite's default 500-term limit.

    Transparent SELECT wrappers preserve column names, native values and row
    multiplicity. A 250-term fanout also bounds the depth of left-associated
    UNION syntax traversed by the parser and preview complexity analysis.
    Ordinary subquery-depth and resource gates still apply to the result.
    """
    fanout = 250
    level = list(branches)
    while len(level) > fanout:
        level = [
            "SELECT * FROM (" + "\nUNION ALL\n".join(level[start:start + fanout]) + ")"
            for start in range(0, len(level), fanout)
        ]
    return "\nUNION ALL\n".join(level)


def _empty_select(columns: list[str]) -> str:
    select_list = ", ".join(f"CAST(NULL AS TEXT) AS {column}" for column in columns)
    return f"SELECT {select_list} WHERE 0"


def _columns(table_name: str) -> list[str]:
    for table in standardized_intermediate_tables():
        if table.name == table_name:
            return table.columns
    raise ValueError(f"Unknown intermediate table: {table_name}")


def _join_path_by_name(blueprint: ExtractionBlueprint) -> dict[str, JoinPath]:
    return {path.name: path for path in blueprint.join_paths}


def _literal(value: str) -> str:
    escaped = value.replace("'", "''")
    return f"'{escaped}'"


def _text(expression: str) -> str:
    return f"CAST({expression} AS TEXT)"


def _timestamp_expression(mapping: EventMapping) -> str:
    if mapping.time_contract is None:
        return mapping.timestamp_expression
    contract = json.dumps(mapping.time_contract.model_dump(), separators=(",", ":"))
    return f"ocel_timestamp({mapping.timestamp_expression}, {_literal(contract)})"


def _event_row_audits(blueprint: ExtractionBlueprint) -> list[dict[str, str]]:
    from app.validation.calendar_compositions import calendar_input_presence

    audits = []
    for mapping in blueprint.event_mappings:
        raw = mapping.timestamp_expression
        normalized = _timestamp_expression(mapping)
        condition = mapping.where_condition or "1=1"
        present = calendar_input_presence(mapping) or f"({raw}) IS NOT NULL"
        audits.append(
            {
                "event_type": mapping.event_type,
                "invalid_policy": (
                    mapping.time_contract.invalid_policy
                    if mapping.time_contract
                    else "reject"
                ),
                "sql": (
                    f"SELECT (SELECT COUNT(*) FROM {mapping.source_table}) "
                    "AS source_rows, "
                    f"SUM(CASE WHEN {condition} THEN 1 ELSE 0 END) AS selected_rows, "
                    f"SUM(CASE WHEN ({condition}) AND NOT ({present}) "
                    "THEN 1 ELSE 0 END) AS missing_time_rows, "
                    f"SUM(CASE WHEN ({condition}) AND ({present}) "
                    f"AND ({normalized}) IS NULL "
                    "THEN 1 ELSE 0 END) AS invalid_time_rows, "
                    f"SUM(CASE WHEN {_event_where(mapping, blueprint)} "
                    "THEN 1 ELSE 0 END) AS produced_rows "
                    f"FROM {mapping.source_table} "
                    + " ".join(_event_joins(blueprint, mapping))
                ),
            }
        )
    return audits


def _attribute_text(expression: str) -> str:
    """Preserve opaque bytes; skip repeated checks only with a static proof."""
    from app.agents.attribute_expression import compact_attribute_input

    expression, nonblob, constant = compact_attribute_input(expression)
    if constant:
        return expression
    blob_branch = "NULL" if nonblob else f"'0x' || lower(hex({expression}))"
    return (
        f"CASE WHEN typeof({expression}) = 'blob' "
        f"THEN {blob_branch} "
        f"ELSE {expression} END"
    )


def _attribute_time_sql(mapping) -> str:
    if mapping.temporal_kind != "change":
        return "NULL"
    if not mapping.attribute_time_expression or not mapping.attribute_time_contract:
        raise ValueError(
            "Attribute changes require a source timestamp and time contract."
        )
    if not mapping.evidence_references:
        raise ValueError("Attribute changes require source evidence.")
    contract = json.dumps(
        mapping.attribute_time_contract.model_dump(), separators=(",", ":")
    )
    return f"ocel_timestamp({mapping.attribute_time_expression}, {_literal(contract)})"
