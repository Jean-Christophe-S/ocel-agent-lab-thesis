from __future__ import annotations

import re
from collections import Counter, defaultdict

from app.domain.models import (
    EventMapping,
    ExtractionBlueprint,
    ForeignKeyPathCandidate,
    JoinPath,
    ObjectObjectMapping,
    ProcessSelection,
    SchemaContext,
    SQLExecutionResult,
    SQLGenerationResult,
    ValidationIssue,
    ValidationReport,
)
from app.domain.relation_semantics import (
    E2O_OBJECT_ROLE_KEYS,
    E2O_OBJECT_ROLE_NAMESPACE_VERSION,
    O2O_DOMAIN_PREDICATE_NAMESPACE_VERSION,
    O2O_PREDICATE_NAMESPACE_VERSION,
    canonical_predicate_direction,
    domain_predicate_metadata_valid,
    normalize_relation_key,
    registered_inverse,
)
from app.validation.attribute_scope import AttributeScopeValidator
from app.validation.expression_joins import is_scalar_expression, qualified_references
from app.validation.o2o_endpoints import (
    analyze_o2o_endpoints,
    direct_fk_target_expression_for_candidate,
    expressions_equivalent,
)

EXPECTED_INTERMEDIATE_TABLE_COLUMNS: dict[str, set[str]] = {
    "events": {"event_id", "activity", "timestamp"},
    "objects": {"object_id", "object_type"},
    "event_object_relations": {"event_id", "object_id"},
    "object_object_relations": {"object_id_1", "object_id_2"},
}
COLUMN_REFERENCE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)\b")
# Small, explicit synonym groups keep semantic matching explainable and auditable.
EVENT_ACTION_GROUPS: dict[str, frozenset[str]] = {
    "approval": frozenset({"approval", "approve", "approved"}),
    "assignment": frozenset({"assign", "assigned", "assignment"}),
    "completion": frozenset({"complete", "completed", "completion"}),
    "creation": frozenset({"create", "created", "creation"}),
    "dispatch": frozenset(
        {"dispatch", "dispatched", "send", "sent", "ship", "shipped"}
    ),
    "addition": frozenset({"add", "added", "addition"}),
    "issuance": frozenset({"issue", "issued", "issuance"}),
    "receipt": frozenset({"paid", "receipt", "receive", "received"}),
    "delivery": frozenset({"deliver", "delivered", "delivery"}),
    "departure": frozenset({"depart", "departed", "departure"}),
    "participation": frozenset({"participate", "participated", "participation"}),
    "registration": frozenset({"register", "registered", "registration"}),
    "scheduling": frozenset({"schedule", "scheduled", "scheduling"}),
}
# Generic creation hints may be refined to source-backed start/recording actions,
# but not to terminal lifecycle actions such as delivery.
CREATION_REFINEMENT_GROUPS = frozenset({"dispatch", "addition", "issuance", "receipt"})
EVENT_ACTION_TOKENS = frozenset(
    token for tokens in EVENT_ACTION_GROUPS.values() for token in tokens
)
EVENT_LABEL_STOP_WORDS = frozenset({"at", "event", "on", "the"})


class SQLValidator:
    """Checks generated SQL metadata against read-only execution previews."""

    def validate(
        self,
        sql_result: SQLGenerationResult,
        execution_results: list[SQLExecutionResult],
    ) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []
        if not sql_result.generated_sql_statements:
            issues.append(
                _issue(
                    issue_id="sql-missing-statements",
                    category="sql_validation",
                    severity="error",
                    message="SQL generation produced no statements.",
                    suggested_fix=(
                        "Regenerate SQL for the expected intermediate tables."
                    ),
                )
            )
            return issues

        expected_columns = {
            table.name: set(table.columns) for table in sql_result.intermediate_tables
        }
        for result in execution_results:
            if not result.success:
                issues.append(
                    _issue(
                        issue_id=f"sql-execution-{result.statement_index}",
                        category="sql_validation",
                        severity="error",
                        message=(
                            "Generated SQL failed during read-only execution: "
                            f"{result.error_message}"
                        ),
                        location=result.intermediate_table_name,
                        suggested_fix="Regenerate the SQL statement for this table.",
                    )
                )
                continue

            table_name = result.intermediate_table_name
            if table_name == "events":
                issues.extend(_duplicate_intermediate_event_id_issues(result))
            if not table_name or table_name not in expected_columns:
                continue
            missing_columns = expected_columns[table_name] - set(result.columns)
            for column in sorted(missing_columns):
                issues.append(
                    _issue(
                        issue_id=f"sql-result-missing-column-{table_name}-{column}",
                        category="sql_validation",
                        severity="error",
                        message=(
                            f"Executed SQL for {table_name} did not return "
                            f"expected column '{column}'."
                        ),
                        location=table_name,
                        suggested_fix=(
                            "Update the SELECT list for this intermediate table."
                        ),
                    )
                )
        return issues


class IntermediateTableValidator:
    """Enforces the minimal intermediate table contract before OCEL export."""

    def validate(self, sql_result: SQLGenerationResult) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []
        tables = {table.name: table for table in sql_result.intermediate_tables}
        for table_name, required_columns in EXPECTED_INTERMEDIATE_TABLE_COLUMNS.items():
            table = tables.get(table_name)
            if table is None:
                issues.append(
                    _issue(
                        issue_id=f"intermediate-missing-table-{table_name}",
                        category="ocel_structural_validation",
                        severity="error",
                        message=(
                            f"Expected intermediate table is missing: {table_name}."
                        ),
                        location=table_name,
                        suggested_fix="Regenerate SQL metadata for all OCEL tables.",
                    )
                )
                continue
            for column in sorted(required_columns - set(table.columns)):
                issues.append(
                    _issue(
                        issue_id=f"intermediate-missing-column-{table_name}-{column}",
                        category="ocel_structural_validation",
                        severity="error",
                        message=(
                            f"Intermediate table {table_name} is missing required "
                            f"column '{column}'."
                        ),
                        location=table_name,
                        suggested_fix=(
                            "Regenerate SQL for the intermediate table schema."
                        ),
                    )
                )
        return issues


class BlueprintConsistencyValidator:
    """Validates blueprint references against the inspected relational schema."""

    def validate(
        self,
        schema_context: SchemaContext,
        blueprint: ExtractionBlueprint,
        process_selection: ProcessSelection | None = None,
    ) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []
        known_tables = set(schema_context.table_names)
        known_columns = {
            table.name: {column.name for column in table.columns}
            for table in schema_context.tables
        }
        event_type_names = {mapping.event_type for mapping in blueprint.event_mappings}
        object_type_names = {
            mapping.object_type for mapping in blueprint.object_mappings
        }
        join_path_names = {path.name for path in blueprint.join_paths}
        linked_event_types = {
            mapping.event_type for mapping in blueprint.event_to_object_mappings
        }

        issues.extend(_duplicate_event_id_expression_issues(blueprint))
        from app.validation.grounded_patches import declared_time_issues

        issues.extend(declared_time_issues(schema_context, blueprint))
        from app.validation.time_consistency import inconsistent_time_contracts

        issues.extend(inconsistent_time_contracts(blueprint))

        for mapping in blueprint.object_mappings:
            if not mapping.object_id_expression.strip():
                issues.append(
                    _issue(
                        issue_id=(
                            f"blueprint-missing-object-id-{_slug(mapping.object_type)}"
                        ),
                        category="blueprint_consistency_validation",
                        severity="error",
                        message=(
                            f"Object type '{mapping.object_type}' has no ID expression."
                        ),
                        location=mapping.object_type,
                        suggested_fix="Add a non-empty object_id_expression.",
                    )
                )
            issues.extend(
                _validate_table_reference(
                    known_tables,
                    mapping.source_table,
                    issue_prefix="blueprint-invalid-object-source-table",
                    location=mapping.object_type,
                )
            )
            issues.extend(
                _validate_expression_references(
                    known_tables,
                    known_columns,
                    mapping.object_id_expression,
                    issue_prefix="blueprint-invalid-object-id-column",
                    location=mapping.object_type,
                )
            )

        for mapping in blueprint.event_mappings:
            if not mapping.event_id_expression.strip():
                issues.append(
                    _issue(
                        issue_id=(
                            f"blueprint-missing-event-id-{_slug(mapping.event_type)}"
                        ),
                        category="blueprint_consistency_validation",
                        severity="error",
                        message=(
                            f"Event type '{mapping.event_type}' has no ID expression."
                        ),
                        location=mapping.event_type,
                        suggested_fix="Add a non-empty event_id_expression.",
                    )
                )
            if not mapping.timestamp_expression.strip():
                issues.append(
                    _issue(
                        issue_id=(
                            f"blueprint-missing-timestamp-{_slug(mapping.event_type)}"
                        ),
                        category="blueprint_consistency_validation",
                        severity="error",
                        message=(
                            f"Event type '{mapping.event_type}' has no timestamp "
                            "expression."
                        ),
                        location=mapping.event_type,
                        suggested_fix="Add a non-empty timestamp_expression.",
                    )
                )
            if mapping.event_type not in linked_event_types:
                issues.append(
                    _issue(
                        issue_id=(
                            "blueprint-missing-event-object-"
                            f"{_slug(mapping.event_type)}"
                        ),
                        category="blueprint_consistency_validation",
                        severity="error",
                        message=(
                            f"Event type '{mapping.event_type}' is not linked to "
                            "an object mapping."
                        ),
                        location=mapping.event_type,
                        suggested_fix=(
                            "Add at least one event-to-object mapping for this event."
                        ),
                    )
                )
            issues.extend(
                _validate_table_reference(
                    known_tables,
                    mapping.source_table,
                    issue_prefix="blueprint-invalid-event-source-table",
                    location=mapping.event_type,
                )
            )
            for field_name, expression, issue_prefix in (
                (
                    "event_id_expression",
                    mapping.event_id_expression,
                    "blueprint-invalid-event-id-column",
                ),
                (
                    "timestamp_expression",
                    mapping.timestamp_expression,
                    "blueprint-invalid-timestamp-column",
                ),
                (
                    "activity_expression",
                    mapping.activity_expression or "",
                    "blueprint-invalid-activity-column",
                ),
                (
                    "event_source_key_expression",
                    mapping.event_source_key_expression or "",
                    "blueprint-invalid-event-source-key-column",
                ),
                (
                    "where_condition",
                    mapping.where_condition or "",
                    "blueprint-invalid-event-filter-column",
                ),
            ):
                issues.extend(
                    _validate_expression_references(
                        known_tables,
                        known_columns,
                        expression,
                        issue_prefix=issue_prefix,
                        location=f"{mapping.event_type}.{field_name}",
                    )
                )

        for join_path in blueprint.join_paths:
            issues.extend(
                _validate_table_reference(
                    known_tables,
                    join_path.base_table,
                    issue_prefix="blueprint-invalid-join-table",
                    location=join_path.name,
                )
            )
            for join in join_path.joins:
                issues.extend(
                    _validate_table_reference(
                        known_tables,
                        join.table,
                        issue_prefix="blueprint-invalid-join-table",
                        location=join_path.name,
                    )
                )
                issues.extend(
                    _validate_expression_references(
                        known_tables,
                        known_columns,
                        join.condition,
                        issue_prefix="blueprint-invalid-join-column",
                        location=join_path.name,
                    )
                )

        for mapping in blueprint.attribute_mappings:
            known_target_types = (
                event_type_names
                if mapping.target_scope == "event"
                else object_type_names
            )
            if mapping.target_type not in known_target_types:
                issues.append(
                    _issue(
                        issue_id=(
                            "blueprint-unknown-attribute-target-"
                            f"{_slug(mapping.target_type)}"
                        ),
                        category="blueprint_consistency_validation",
                        severity="error",
                        message=(
                            f"{mapping.target_scope.title()} attribute mapping "
                            f"references unknown target type '{mapping.target_type}'."
                        ),
                        location=mapping.target_type,
                        suggested_fix=("Use a target type defined in the blueprint."),
                    )
                )
            issues.extend(
                _validate_expression_references(
                    known_tables,
                    known_columns,
                    mapping.source_expression,
                    issue_prefix="blueprint-invalid-attribute-column",
                    location=(
                        f"{mapping.target_scope}:{mapping.target_type}."
                        f"{mapping.attribute_name}"
                    ),
                )
            )

        for mapping in blueprint.event_to_object_mappings:
            if mapping.event_type not in event_type_names:
                issues.append(
                    _issue(
                        issue_id=(
                            "blueprint-unknown-event-relation-"
                            f"{_slug(mapping.event_type)}"
                        ),
                        category="blueprint_consistency_validation",
                        severity="error",
                        message=(
                            "Event-object mapping references unknown event type "
                            f"'{mapping.event_type}'."
                        ),
                        location=mapping.event_type,
                        suggested_fix="Use an event type defined in the blueprint.",
                    )
                )
            if mapping.object_type not in object_type_names:
                issues.append(
                    _issue(
                        issue_id=(
                            "blueprint-unknown-object-relation-"
                            f"{_slug(mapping.object_type)}"
                        ),
                        category="blueprint_consistency_validation",
                        severity="error",
                        message=(
                            "Event-object mapping references unknown object type "
                            f"'{mapping.object_type}'."
                        ),
                        location=mapping.object_type,
                        suggested_fix="Use an object type defined in the blueprint.",
                    )
                )
            issues.extend(
                _validate_join_path_reference(
                    mapping.join_path,
                    join_path_names,
                    location=f"{mapping.event_type}:{mapping.object_type}",
                )
            )
            issues.extend(
                _validate_expression_references(
                    known_tables,
                    known_columns,
                    mapping.object_id_expression,
                    issue_prefix="blueprint-invalid-event-object-column",
                    location=f"{mapping.event_type}:{mapping.object_type}",
                )
            )

        for mapping in blueprint.object_to_object_mappings:
            for role, object_type in (
                ("source", mapping.source_object_type),
                ("target", mapping.target_object_type),
            ):
                if object_type in object_type_names:
                    continue
                issues.append(
                    _issue(
                        issue_id=(
                            f"blueprint-unknown-{role}-object-relation-"
                            f"{_slug(object_type)}"
                        ),
                        category="blueprint_consistency_validation",
                        severity="error",
                        message=(
                            f"Object-object mapping references unknown {role} "
                            f"object type '{object_type}'."
                        ),
                        location=object_type,
                        suggested_fix="Use an object type defined in the blueprint.",
                    )
                )
            issues.extend(
                _validate_join_path_reference(
                    mapping.join_path,
                    join_path_names,
                    location=(
                        f"{mapping.source_object_type}:{mapping.target_object_type}"
                    ),
                )
            )
            for field_name, expression in (
                (
                    "source_object_id_expression",
                    mapping.source_object_id_expression,
                ),
                (
                    "target_object_id_expression",
                    mapping.target_object_id_expression,
                ),
            ):
                issues.extend(
                    _validate_expression_references(
                        known_tables,
                        known_columns,
                        expression,
                        issue_prefix="blueprint-invalid-object-relation-column",
                        location=(
                            f"{mapping.source_object_type}:"
                            f"{mapping.target_object_type}.{field_name}"
                        ),
                    )
                )

        for index, expression in enumerate(blueprint.filters):
            issues.extend(
                _validate_expression_references(
                    known_tables,
                    known_columns,
                    expression,
                    issue_prefix="blueprint-invalid-filter-column",
                    location=f"filters[{index}]",
                )
            )
            if not _is_structured_sql_filter(expression):
                issues.append(
                    _issue(
                        issue_id=f"blueprint-filter-not-sql-{index}",
                        category="blueprint_consistency_validation",
                        severity="warning",
                        stage="agent3_blueprint",
                        code="filter_not_structured_sql_predicate",
                        message=(
                            f"Blueprint filter {index} is not an inspectable SQL "
                            "predicate. Narrative scope decisions belong in "
                            "assumptions or uncertainties."
                        ),
                        location=f"filters[{index}]",
                        affected_artifact="extraction_blueprint",
                        affected_mapping_ids=[f"filter:{index}"],
                        suggested_repair_target="agent3_blueprint",
                        observed={"filter": expression},
                        expected={
                            "qualified_column_reference": True,
                            "sql_predicate_operator": True,
                            "prose": False,
                        },
                        likely_root_cause="agent3_mapping",
                        supported_repair_strategies=[
                            "targeted_llm_patch",
                            "human_review",
                        ],
                        suggested_fix=(
                            "Write a qualified SQL predicate such as "
                            "orders.is_test = 0, or move prose to assumptions."
                        ),
                        blocking=False,
                    )
                )

        issues.extend(
            _unused_process_timestamp_issues(
                schema_context,
                blueprint,
                process_selection,
            )
        )
        issues.extend(_context_object_e2o_coverage_issues(blueprint))
        issues.extend(_relation_semantics_issues(schema_context, blueprint))
        from app.validation.semantic_interpretations import (
            semantic_interpretation_issues,
        )

        issues.extend(semantic_interpretation_issues(schema_context, blueprint))
        issues.extend(AttributeScopeValidator().validate(schema_context, blueprint))
        from app.validation.complex_semantics import complex_semantic_issues

        if all(m.source_table in known_tables for m in blueprint.event_mappings):
            issues.extend(complex_semantic_issues(schema_context, blueprint))
        from app.validation.json_references import validate_reference_mappings

        citation_errors = []
        try:
            from app.domain.object_identity import validate_identity_aliases

            validate_identity_aliases(schema_context, blueprint, process_selection)
            validate_reference_mappings(
                schema_context, blueprint, citation_errors=citation_errors
            )
        except (ValueError, KeyError) as exc:
            issues.append(
                _issue(
                    issue_id="json-reference-contract",
                    code="json_reference_contract_invalid",
                    category="blueprint_consistency_validation",
                    severity="error",
                    stage="agent3_blueprint",
                    message=str(exc),
                    likely_root_cause="agent3_mapping",
                    supported_repair_strategies=["targeted_llm_patch", "human_review"],
                )
            )
        from app.validation.explicit_citation_repair import explicit_o2o_components

        component_keys = {
            id(mapping): key for key, mapping in explicit_o2o_components(blueprint)
        }
        for exc in citation_errors:
            handle = component_keys[id(exc.mapping)]
            issues.append(
                _issue(
                    issue_id="json-reference-contract:" + handle,
                    code="json_reference_contract_invalid",
                    category="blueprint_consistency_validation",
                    severity="error",
                    stage="agent3_blueprint",
                    message=str(exc),
                    affected_mapping_ids=[handle],
                    observed=exc.details,
                    expected={
                        "endpoint_local_citations": exc.details[
                            "required_local_column_citations"
                        ]
                    },
                    likely_root_cause="agent3_mapping",
                    suggested_fix=(
                        "Correct only this relation_source.evidence_references; "
                        "retain source, identities, predicate and all other mappings."
                    ),
                    supported_repair_strategies=[
                        "deterministic_patch", "targeted_llm_patch", "human_review"
                    ],
                )
            )
        if process_selection is not None:
            from app.validation.explicit_o2o import validate_explicit_relation_scope

            try:
                validate_explicit_relation_scope(blueprint, process_selection)
            except ValueError as exc:
                issues.append(
                    _issue(
                        issue_id="explicit-o2o-source-outside-scope",
                        code="explicit_o2o_source_outside_scope",
                        category="blueprint_consistency_validation",
                        severity="error",
                        stage="agent3_blueprint",
                        message=str(exc),
                        likely_root_cause="agent3_mapping",
                        supported_repair_strategies=["human_review"],
                    )
                )
        from app.validation.semantic_coverage import coverage_issues, source_coverage

        issues.extend(
            coverage_issues(
                source_coverage(schema_context, blueprint, process_selection)
            )
        )
        from app.validation.expression_joins import (
            expression_joins,
            value_expression_inputs,
        )

        for location, source, expression in value_expression_inputs(blueprint):
            try:
                expression_joins(blueprint, source, expression)
            except ValueError as exc:
                affected = [
                    f"attribute:{a.target_scope}:{a.target_type}:{a.attribute_name}"
                    for a in blueprint.attribute_mappings
                    if location in {
                        f"attribute:{a.target_scope}:{a.target_type}:{a.attribute_name}",
                        f"attribute-time:{a.target_type}:{a.attribute_name}",
                    }
                ]
                affected.extend(
                    f"event:{e.event_type}"
                    for e in blueprint.event_mappings
                    if location in {
                        f"event:{e.event_type}:{field}"
                        for field in (
                            "timestamp_expression", "where_condition",
                            "event_id_expression", "event_source_key_expression",
                            "activity",
                        )
                    }
                )
                issues.append(
                    _issue(
                        issue_id="expression-join-" + location,
                        category="blueprint_consistency_validation",
                        severity="error",
                        code="value_expression_join_unresolved",
                        stage="agent3_blueprint",
                        location=location,
                        message=str(exc),
                        affected_mapping_ids=affected,
                        likely_root_cause="agent3_mapping",
                        suggested_repair_target="agent3_blueprint",
                        observed={
                            "table": source,
                            "expression": expression,
                            "component_handles": affected,
                            "scope": "unresolved_value_binding",
                        },
                        suggested_fix=(
                            "Supply one schema-grounded value binding. Check "
                            "cardinality: a multi-row child collection must "
                            "preserve every source key/value rather than use "
                            "an arbitrary scalar or fan out its owner."
                        ),
                        supported_repair_strategies=[
                            "targeted_llm_patch",
                            "human_review",
                        ],
                    )
                )

        if not blueprint.assumptions and not blueprint.uncertainties:
            issues.append(
                _issue(
                    issue_id="blueprint-undocumented-uncertainty",
                    category="blueprint_consistency_validation",
                    severity="warning",
                    message=(
                        "Blueprint contains no explicit assumptions or uncertainties."
                    ),
                    location="assumptions",
                    suggested_fix=(
                        "Record mapping assumptions or uncertainties explicitly."
                    ),
                    blocking=False,
                )
            )
        return issues


class BlueprintInformationLossValidator:
    """Warns when candidate semantics disappear from the extraction blueprint."""

    def validate(
        self,
        process_selection: ProcessSelection | None,
        blueprint: ExtractionBlueprint,
    ) -> list[ValidationIssue]:
        if process_selection is None:
            return []

        selected = process_selection.selected_candidate
        blueprint_objects = {
            _canonical_name(item.name) for item in blueprint.object_types
        }
        issues: list[ValidationIssue] = []

        for object_type in selected.main_object_types:
            if _canonical_name(object_type) not in blueprint_objects:
                issues.append(
                    _issue(
                        issue_id=f"blueprint-info-loss-object-{_slug(object_type)}",
                        category="blueprint_consistency_validation",
                        severity="warning",
                        stage="agent3_blueprint",
                        code="candidate_object_missing_in_blueprint",
                        message=(
                            f"Object type '{object_type}' was identified by the "
                            "selected process candidate but is missing from the "
                            "extraction blueprint."
                        ),
                        location="extraction_blueprint.object_types",
                        affected_artifact="extraction_blueprint",
                        affected_object_types=[object_type],
                        affected_mapping_ids=[f"candidate_object:{object_type}"],
                        suggested_repair_target="agent3_blueprint",
                        likely_root_cause="agent3_mapping",
                        observed={
                            "object_type": object_type,
                            "candidate_object_present": True,
                            "blueprint_object_present": False,
                        },
                        expected={"candidate_object_reviewed": True},
                        evidence=[
                            {
                                "evidence_type": "artifact_reference",
                                "source_artifact": "process_selection",
                                "location": "selected_candidate.main_object_types",
                                "value": {
                                    "object_type": object_type,
                                    "candidate_is_hypothesis": True,
                                },
                            }
                        ],
                        supported_repair_strategies=[
                            "targeted_llm_patch",
                            "human_review",
                        ],
                        suggested_fix=(
                            "Review whether this object type should be represented "
                            "in the blueprint or explicitly documented as excluded."
                        ),
                        blocking=False,
                    )
                )

        for event_type in selected.possible_event_types:
            if not _has_plausible_event_mapping(event_type, blueprint):
                streams = _candidate_dynamic_source_streams(
                    selected, event_type, blueprint
                )
                if streams:
                    issues.append(
                        _issue(
                            issue_id=f"blueprint-source-stream-event-{_slug(event_type)}",
                            category="blueprint_consistency_validation",
                            severity="info",
                            stage="agent3_blueprint",
                            code="candidate_event_source_stream_covered",
                            message=(
                                f"Candidate event '{event_type}' has a structured "
                                "source clock covered by an unfiltered dynamic "
                                "activity stream. Its business label remains "
                                "unverified."
                            ),
                            location="extraction_blueprint.event_mappings",
                            affected_artifact="extraction_blueprint",
                            affected_mapping_ids=[f"candidate_event:{event_type}"],
                            suggested_repair_target="none",
                            supported_repair_strategies=["no_repair"],
                            observed={
                                "event_type": event_type,
                                "source_stream_covered": True,
                                "semantic_equivalence_verified": False,
                                "candidate_is_hypothesis": True,
                                "source_streams": streams,
                            },
                            suggested_fix=(
                                "Keep the candidate interpretation open. A label "
                                "mismatch alone does not justify another event "
                                "mapping or partition."
                            ),
                            blocking=False,
                        )
                    )
                    continue
                issues.append(
                    _issue(
                        issue_id=f"blueprint-info-loss-event-{_slug(event_type)}",
                        category="blueprint_consistency_validation",
                        severity="warning",
                        stage="agent3_blueprint",
                        code="candidate_event_missing_in_blueprint",
                        message=(
                            f"Event type '{event_type}' was identified by the "
                            "selected process candidate but is missing from the "
                            "extraction blueprint."
                        ),
                        location="extraction_blueprint.event_types",
                        affected_artifact="extraction_blueprint",
                        affected_mapping_ids=[f"candidate_event:{event_type}"],
                        suggested_repair_target="agent3_blueprint",
                        observed={
                            "event_type": event_type,
                            "candidate_event_present": True,
                            "blueprint_event_present": False,
                            "event_hints": [
                                hint.model_dump(mode="json")
                                for hint in selected.event_hints
                                if hint.event_type == event_type
                            ],
                        },
                        expected={"blueprint_event_present": True},
                        evidence=[
                            {
                                "evidence_type": "artifact_reference",
                                "source_artifact": "process_selection",
                                "location": (
                                    f"selected_candidate.possible_event_types:"
                                    f"{event_type}"
                                ),
                                "value": {
                                    "event_type": event_type,
                                    "event_hints": [
                                        hint.model_dump(mode="json")
                                        for hint in selected.event_hints
                                        if hint.event_type == event_type
                                    ],
                                },
                            }
                        ],
                        likely_root_cause="agent3_mapping",
                        supported_repair_strategies=[
                            "targeted_llm_patch",
                            "human_review",
                        ],
                        acceptance_criteria=[
                            {
                                "criterion_id": "candidate-event-reviewed",
                                "description": (
                                    "The candidate event is mapped in the Blueprint "
                                    "or its exclusion is explicitly accepted."
                                ),
                                "artifact": "extraction_blueprint",
                                "expected": True,
                            }
                        ],
                        suggested_fix=(
                            "Review whether this event type should be represented "
                            "in the blueprint or explicitly documented as excluded."
                        ),
                        blocking=False,
                    )
                )
        return issues


class SemanticProcessValidator:
    """Applies lightweight process-semantics diagnostics for early evaluation."""

    def validate(self, blueprint: ExtractionBlueprint) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []
        timestamp_event_types = {
            mapping.event_type for mapping in blueprint.timestamp_mappings
        }
        relation_event_types = {
            relation.event_type for relation in blueprint.event_to_object_relations
        }
        event_names = [event_type.name for event_type in blueprint.event_types]

        for index, event_type in enumerate(blueprint.event_types):
            if not event_type.name.strip():
                issues.append(
                    _issue(
                        issue_id=f"semantic-empty-activity-name-{index}",
                        category="semantic_process_validation",
                        severity="error",
                        message="Event type has an empty activity name.",
                        location=f"event_types[{index}]",
                        suggested_fix="Provide a non-empty event type name.",
                    )
                )
            if event_type.name not in timestamp_event_types:
                issues.append(
                    _issue(
                        issue_id=f"semantic-missing-timestamp-{_slug(event_type.name)}",
                        category="semantic_process_validation",
                        severity="warning",
                        message=f"Event type '{event_type.name}' has no timestamp.",
                        location=event_type.name,
                        suggested_fix="Add a timestamp mapping for this event type.",
                        blocking=False,
                    )
                )
            if event_type.name not in relation_event_types:
                issues.append(
                    _issue(
                        issue_id=(
                            "semantic-missing-event-object-relation-"
                            f"{_slug(event_type.name)}"
                        ),
                        category="semantic_process_validation",
                        severity="warning",
                        message=(
                            f"Event type '{event_type.name}' has no event-object "
                            "relation."
                        ),
                        location=event_type.name,
                        suggested_fix=(
                            "Link the event type to at least one object type."
                        ),
                        blocking=False,
                    )
                )

        for event_name, count in Counter(event_names).items():
            if event_name and count > 1:
                issues.append(
                    _issue(
                        issue_id=f"semantic-duplicate-event-type-{_slug(event_name)}",
                        category="semantic_process_validation",
                        severity="warning",
                        message=(f"Event type '{event_name}' appears {count} times."),
                        location=event_name,
                        suggested_fix=(
                            "Confirm whether duplicate event types are intended."
                        ),
                        blocking=False,
                    )
                )

        issues.extend(_timestamp_order_warnings(event_names))
        return issues


class ValidationPipeline:
    """Runs all validation layers and returns a categorized report artifact."""

    def __init__(
        self,
        sql_validator: SQLValidator | None = None,
        intermediate_table_validator: IntermediateTableValidator | None = None,
        blueprint_consistency_validator: BlueprintConsistencyValidator | None = None,
        semantic_process_validator: SemanticProcessValidator | None = None,
        information_loss_validator: BlueprintInformationLossValidator | None = None,
    ) -> None:
        self.sql_validator = sql_validator or SQLValidator()
        self.intermediate_table_validator = (
            intermediate_table_validator or IntermediateTableValidator()
        )
        self.blueprint_consistency_validator = (
            blueprint_consistency_validator or BlueprintConsistencyValidator()
        )
        self.semantic_process_validator = (
            semantic_process_validator or SemanticProcessValidator()
        )
        self.information_loss_validator = (
            information_loss_validator or BlueprintInformationLossValidator()
        )

    def validate(
        self,
        schema_context: SchemaContext,
        blueprint: ExtractionBlueprint,
        sql_result: SQLGenerationResult,
        execution_results: list[SQLExecutionResult],
        process_selection: ProcessSelection | None = None,
    ) -> ValidationReport:
        blueprint_issues = self.blueprint_consistency_validator.validate(
            schema_context,
            blueprint,
            process_selection,
        )
        blueprint_issues.extend(
            self.information_loss_validator.validate(process_selection, blueprint)
        )
        return ValidationReport(
            sql_validation=self.sql_validator.validate(sql_result, execution_results),
            ocel_structural_validation=self.intermediate_table_validator.validate(
                sql_result
            ),
            semantic_process_validation=self.semantic_process_validator.validate(
                blueprint
            ),
            blueprint_consistency_validation=blueprint_issues,
        )


_LEGACY_E2O_VERB_TOKENS = frozenset(
    {
        "affect",
        "affects",
        "belong",
        "belongs",
        "bill",
        "bills",
        "contain",
        "contains",
        "create",
        "creates",
        "fulfill",
        "fulfills",
        "pay",
        "paid",
        "record",
        "records",
        "reference",
        "references",
        "settle",
        "settles",
        "update",
        "updates",
    }
)


def _relation_semantics_issues(
    schema_context: SchemaContext,
    blueprint: ExtractionBlueprint,
) -> list[ValidationIssue]:
    """Validate typed E2O/O2O semantics without rewriting legacy mappings."""

    from app.validation.schema_evidence import build_schema_evidence_catalog

    catalog = build_schema_evidence_catalog(schema_context)
    path_by_id = {path.evidence_id: path for path in catalog.path_candidates}
    event_by_type = {
        mapping.event_type: mapping for mapping in blueprint.event_mappings
    }
    object_by_type = {
        mapping.object_type: mapping for mapping in blueprint.object_mappings
    }
    join_by_name = {path.name: path for path in blueprint.join_paths}
    issues: list[ValidationIssue] = []

    for event_mapping in blueprint.event_mappings:
        mapping_id = f"event_mapping:{event_mapping.event_type}"
        try:
            table = schema_context.get_table(event_mapping.source_table)
        except KeyError:
            continue
        primary_key = table.primary_key or [
            column.name for column in table.columns if column.is_primary_key
        ]
        if event_mapping.event_source_key_expression is None:
            issues.append(
                _relation_issue(
                    issue_id=(
                        "event-source-identity-missing-"
                        f"{_slug(event_mapping.event_type)}"
                    ),
                    code="event_source_identity_missing",
                    message=(
                        f"Event mapping '{event_mapping.event_type}' does not "
                        "declare event_source_key_expression. Agent 4 can derive "
                        "source provenance, but the Blueprint is not explicit."
                    ),
                    location=(
                        f"event_mappings.{event_mapping.event_type}."
                        "event_source_key_expression"
                    ),
                    mapping_id=mapping_id,
                    observed={"event_source_key_expression": None},
                    expected={"source_primary_key_columns": primary_key},
                )
            )
        else:
            source_key = event_mapping.event_source_key_expression
            if source_key.strip() == event_mapping.event_id_expression.strip():
                issues.append(
                    _relation_issue(
                        issue_id=(
                            "event-source-identity-not-separated-"
                            f"{_slug(event_mapping.event_type)}"
                        ),
                        code="event_source_identity_not_separate",
                        message=(
                            f"Event mapping '{event_mapping.event_type}' reuses its "
                            "serialized event ID as source provenance."
                        ),
                        location=(
                            f"event_mappings.{event_mapping.event_type}."
                            "event_source_key_expression"
                        ),
                        mapping_id=mapping_id,
                        observed={"expression": source_key},
                        expected={"separate_from_event_id_expression": True},
                    )
                )
            expected_references = {
                (event_mapping.source_table, column) for column in primary_key
            }
            actual_references = set(COLUMN_REFERENCE.findall(source_key))
            scalar_source_key = is_scalar_expression(source_key)
            if expected_references and (
                actual_references != expected_references or not scalar_source_key
            ):
                issues.append(
                    _relation_issue(
                        issue_id=(
                            "event-source-identity-not-primary-key-"
                            f"{_slug(event_mapping.event_type)}"
                        ),
                        code="event_source_identity_not_primary_key",
                        message=(
                            f"Event mapping '{event_mapping.event_type}' source "
                            "identity must be one scalar expression referencing "
                            "exactly the source primary key columns."
                        ),
                        location=(
                            f"event_mappings.{event_mapping.event_type}."
                            "event_source_key_expression"
                        ),
                        mapping_id=mapping_id,
                        observed={"referenced_columns": sorted(actual_references)},
                        expected={"referenced_columns": sorted(expected_references)},
                        blocking=not scalar_source_key,
                    )
                )

    for mapping in blueprint.event_to_object_mappings:
        location = f"e2o:{mapping.event_type}:{mapping.object_type}"
        mapping_id = location
        if mapping.qualifier_kind == "legacy_untyped":
            qualifier_tokens = set(normalize_relation_key(mapping.qualifier).split("_"))
            code = (
                "e2o_qualifier_namespace_invalid"
                if qualifier_tokens & _LEGACY_E2O_VERB_TOKENS
                else "e2o_qualifier_legacy_untyped"
            )
            issues.append(
                _relation_issue(
                    issue_id=f"{code}-{_slug(location)}",
                    code=code,
                    message=(
                        f"E2O mapping '{mapping.event_type}' -> "
                        f"'{mapping.object_type}' uses legacy free-text qualifier "
                        f"'{mapping.qualifier}' instead of an object-role key."
                    ),
                    location=location,
                    mapping_id=mapping_id,
                    observed={
                        "qualifier": mapping.qualifier,
                        "qualifier_kind": mapping.qualifier_kind,
                    },
                    expected={
                        "qualifier_kind": "object_role",
                        "namespace_version": E2O_OBJECT_ROLE_NAMESPACE_VERSION,
                    },
                )
            )
        else:
            if not mapping.role_key:
                issues.append(
                    _relation_issue(
                        issue_id=f"e2o-role-key-missing-{_slug(location)}",
                        code="e2o_role_key_missing",
                        message=f"Typed E2O mapping '{location}' has no role_key.",
                        location=location,
                        mapping_id=mapping_id,
                        observed={"role_key": mapping.role_key},
                        expected={"allowed_role_keys": sorted(E2O_OBJECT_ROLE_KEYS)},
                    )
                )
            elif normalize_relation_key(mapping.role_key) not in E2O_OBJECT_ROLE_KEYS:
                issues.append(
                    _relation_issue(
                        issue_id=f"e2o-role-key-unknown-{_slug(location)}",
                        code="e2o_role_key_unknown",
                        message=(
                            f"E2O role_key '{mapping.role_key}' is not registered in "
                            "the object-role namespace."
                        ),
                        location=location,
                        mapping_id=mapping_id,
                        observed={"role_key": mapping.role_key},
                        expected={"allowed_role_keys": sorted(E2O_OBJECT_ROLE_KEYS)},
                    )
                )
            if mapping.role_namespace_version != E2O_OBJECT_ROLE_NAMESPACE_VERSION:
                issues.append(
                    _relation_issue(
                        issue_id=f"e2o-role-namespace-version-{_slug(location)}",
                        code="e2o_role_namespace_version_invalid",
                        message=(
                            f"Typed E2O mapping '{location}' does not declare the "
                            "supported object-role namespace version."
                        ),
                        location=location,
                        mapping_id=mapping_id,
                        observed={"namespace_version": mapping.role_namespace_version},
                        expected={
                            "namespace_version": E2O_OBJECT_ROLE_NAMESPACE_VERSION
                        },
                    )
                )
        event_mapping = event_by_type.get(mapping.event_type)
        object_mapping = object_by_type.get(mapping.object_type)
        if event_mapping is not None and object_mapping is not None:
            from app.validation.json_references import scalar_reference_column

            scalar = scalar_reference_column(object_mapping, mapping)
            issues.extend(
                _relation_path_issues(
                    location=location,
                    mapping_id=mapping_id,
                    source_table=event_mapping.source_table,
                    target_table=scalar[0] if scalar else object_mapping.source_table,
                    relation_expression=mapping.object_id_expression,
                    join_path_name=mapping.join_path,
                    path_candidate_id=mapping.path_candidate_id,
                    path_by_id=path_by_id,
                    join_by_name=join_by_name,
                    cross_table_expression_requires_join=(
                        scalar[0] != event_mapping.source_table if scalar else None
                    ),
                )
            )

    for mapping in blueprint.object_to_object_mappings:
        location = f"o2o:{mapping.source_object_type}:{mapping.target_object_type}"
        mapping_id = location
        relation_type = (
            normalize_relation_key(mapping.relation_type)
            if mapping.relation_type
            else None
        )
        expected_inverse = (
            registered_inverse(relation_type) if relation_type is not None else None
        )
        if mapping.json_relation_source is not None:
            # The observed source pair and any model-interpreted predicate have
            # separate contracts. Both retain the same endpoint, source-scope
            # and full materialization checks.
            from app.validation.json_relation_contract import (
                JSON_COREFERENCE_NAMESPACE,
                JSON_COREFERENCE_QUALIFIER,
                JsonRelationContractError,
                validate_json_relation_contract,
            )

            try:
                validate_json_relation_contract(mapping)
            except JsonRelationContractError as exc:
                issues.append(
                    _relation_issue(
                        issue_id=f"json-o2o-neutral-contract-{_slug(location)}",
                        code=exc.code,
                        message=str(exc),
                        location=location,
                        mapping_id=mapping_id,
                        observed={"invalid_fields": list(exc.invalid_fields)},
                        expected={
                            "alternative": (
                                "model_inferred with semantic_interpretation and "
                                "complete domain:1.0 predicate metadata"
                            ),
                            "semantic_basis": "source_reference",
                            "qualifier": JSON_COREFERENCE_QUALIFIER,
                            "relation_type": [None, JSON_COREFERENCE_QUALIFIER],
                            "predicate_namespace_version": [
                                None,
                                JSON_COREFERENCE_NAMESPACE,
                            ],
                            "inverse_relation_type": None,
                            "canonical_direction": None,
                            "relation_description": (
                                "omit or use exact controller description"
                            ),
                        },
                        blocking=True,
                    )
                )
        elif relation_type is None:
            issues.append(
                _relation_issue(
                    issue_id=f"o2o-predicate-legacy-untyped-{_slug(location)}",
                    code="o2o_predicate_legacy_untyped",
                    message=(
                        f"O2O mapping '{location}' uses legacy qualifier "
                        f"'{mapping.qualifier}' without a typed directed predicate."
                    ),
                    location=location,
                    mapping_id=mapping_id,
                    observed={"qualifier": mapping.qualifier},
                    expected={
                        "predicate_namespace_version": (O2O_PREDICATE_NAMESPACE_VERSION)
                    },
                )
            )
        elif (
            mapping.predicate_namespace_version
            == O2O_DOMAIN_PREDICATE_NAMESPACE_VERSION
        ):
            source_object = object_by_type.get(mapping.source_object_type)
            target_object = object_by_type.get(mapping.target_object_type)
            same_source_table = (
                source_object is not None
                and target_object is not None
                and source_object.source_table == target_object.source_table
            )
            grounded = bool(
                mapping.path_candidate_id
                or mapping.join_path
                or same_source_table
                or mapping.relation_source is not None
                or mapping.json_relation_source is not None
            )
            if not grounded or not domain_predicate_metadata_valid(
                relation_type=mapping.relation_type,
                inverse_relation_type=mapping.inverse_relation_type,
                canonical_direction=mapping.canonical_direction,
                relation_description=mapping.relation_description,
            ):
                issues.append(
                    _relation_issue(
                        issue_id=(f"o2o-domain-predicate-evidence-{_slug(location)}"),
                        code="o2o_domain_predicate_evidence_insufficient",
                        message=(
                            f"Domain-defined O2O predicate for '{location}' "
                            "requires schema grounding, a distinct inverse, "
                            "explicit direction, and an evidence-bearing "
                            "description."
                        ),
                        location=location,
                        mapping_id=mapping_id,
                        observed={
                            "relation_type": mapping.relation_type,
                            "inverse_relation_type": (mapping.inverse_relation_type),
                            "canonical_direction": mapping.canonical_direction,
                            "relation_description": mapping.relation_description,
                            "path_candidate_id": mapping.path_candidate_id,
                            "join_path": mapping.join_path,
                        },
                        expected={
                            "predicate_namespace_version": (
                                O2O_DOMAIN_PREDICATE_NAMESPACE_VERSION
                            ),
                            "complete_domain_predicate_metadata": True,
                            "schema_grounding_reference": True,
                        },
                        repair_target="human_review",
                    )
                )
        elif expected_inverse is None:
            issues.append(
                _relation_issue(
                    issue_id=f"o2o-predicate-unknown-{_slug(location)}",
                    code="o2o_predicate_unknown",
                    message=(
                        f"O2O predicate '{mapping.relation_type}' is not registered; "
                        "its semantics require human review."
                    ),
                    location=location,
                    mapping_id=mapping_id,
                    observed={"relation_type": mapping.relation_type},
                    expected={"registered_predicate": True},
                    repair_target="human_review",
                )
            )
        else:
            if mapping.predicate_namespace_version != O2O_PREDICATE_NAMESPACE_VERSION:
                issues.append(
                    _relation_issue(
                        issue_id=f"o2o-predicate-version-{_slug(location)}",
                        code="o2o_predicate_namespace_version_invalid",
                        message=(
                            f"O2O mapping '{location}' does not declare the "
                            "supported predicate namespace version."
                        ),
                        location=location,
                        mapping_id=mapping_id,
                        observed={
                            "namespace_version": mapping.predicate_namespace_version
                        },
                        expected={"namespace_version": O2O_PREDICATE_NAMESPACE_VERSION},
                    )
                )
            if mapping.inverse_relation_type != expected_inverse:
                issues.append(
                    _relation_issue(
                        issue_id=f"o2o-inverse-mismatch-{_slug(location)}",
                        code="o2o_inverse_predicate_mismatch",
                        message=(
                            f"O2O mapping '{location}' does not declare the "
                            "registered inverse predicate."
                        ),
                        location=location,
                        mapping_id=mapping_id,
                        observed={
                            "inverse_relation_type": mapping.inverse_relation_type
                        },
                        expected={"inverse_relation_type": expected_inverse},
                    )
                )
            expected_direction = canonical_predicate_direction(relation_type)
            if mapping.canonical_direction != expected_direction:
                issues.append(
                    _relation_issue(
                        issue_id=f"o2o-direction-mismatch-{_slug(location)}",
                        code="o2o_direction_predicate_mismatch",
                        message=(
                            f"O2O mapping '{location}' direction metadata is "
                            "inconsistent with its registered predicate."
                        ),
                        location=location,
                        mapping_id=mapping_id,
                        observed={"canonical_direction": mapping.canonical_direction},
                        expected={"canonical_direction": expected_direction},
                    )
                )
        if relation_type in {"references", "referenced_by"}:
            issues.append(_generic_o2o_predicate_issue(mapping, location))
        source_object = object_by_type.get(mapping.source_object_type)
        target_object = object_by_type.get(mapping.target_object_type)
        if source_object is not None and target_object is not None:
            endpoint_analysis = analyze_o2o_endpoints(
                schema_context,
                mapping,
                source_object,
                target_object,
            )
            if not endpoint_analysis.source_expression_compatible:
                issues.append(
                    _relation_issue(
                        issue_id=(
                            f"o2o-source-object-id-incompatible-{_slug(location)}"
                        ),
                        code="o2o_source_object_id_incompatible",
                        message=(
                            f"O2O mapping '{location}' does not serialize the "
                            "declared source object's identity."
                        ),
                        location=location,
                        mapping_id=mapping_id,
                        observed={
                            "source_object_id_expression": (
                                mapping.source_object_id_expression
                            )
                        },
                        expected={
                            "source_object_id_expression": (
                                endpoint_analysis.expected_source_expression
                            )
                        },
                        blocking=True,
                    )
                )
            if not endpoint_analysis.target_expression_compatible:
                issues.append(
                    _relation_issue(
                        issue_id=(
                            f"o2o-target-object-id-incompatible-{_slug(location)}"
                        ),
                        code="o2o_target_object_id_incompatible",
                        message=(
                            f"O2O mapping '{location}' does not serialize an ID "
                            "compatible with the declared target object."
                        ),
                        location=location,
                        mapping_id=mapping_id,
                        observed={
                            "target_object_id_expression": (
                                mapping.target_object_id_expression
                            )
                        },
                        expected={
                            "target_object_id_expression": (
                                endpoint_analysis.canonical_target_expression
                            ),
                            "direct_fk_target_id_expressions": list(
                                endpoint_analysis.direct_fk_target_expressions
                            ),
                        },
                        blocking=True,
                    )
                )
            if mapping.relation_source is None and mapping.json_relation_source is None:
                issues.extend(
                    _relation_path_issues(
                        location=location,
                        mapping_id=mapping_id,
                        source_table=source_object.source_table,
                        target_table=target_object.source_table,
                        relation_expression=mapping.target_object_id_expression,
                        join_path_name=mapping.join_path,
                        path_candidate_id=mapping.path_candidate_id,
                        path_by_id=path_by_id,
                        join_by_name=join_by_name,
                        cross_table_expression_requires_join=(
                            endpoint_analysis.requires_join_path
                        ),
                    )
                )
            selected_path = path_by_id.get(mapping.path_candidate_id or "")
            if selected_path is not None and not endpoint_analysis.requires_join_path:
                candidate_target = direct_fk_target_expression_for_candidate(
                    schema_context,
                    source_object=source_object,
                    target_object=target_object,
                    candidate=selected_path,
                )
                if candidate_target is None or not expressions_equivalent(
                    mapping.target_object_id_expression,
                    candidate_target,
                ):
                    issues.append(
                        _relation_issue(
                            issue_id=(
                                "relation-path-candidate-direct-target-"
                                f"{_slug(location)}"
                            ),
                            code="relation_path_candidate_join_mismatch",
                            message=(
                                f"O2O mapping '{location}' target identity does "
                                "not match its selected direct FK-path evidence."
                            ),
                            location=location,
                            mapping_id=mapping_id,
                            observed={
                                "target_object_id_expression": (
                                    mapping.target_object_id_expression
                                ),
                                "path_candidate_id": mapping.path_candidate_id,
                            },
                            expected={"target_object_id_expression": candidate_target},
                            blocking=True,
                        )
                    )
    return issues


def _generic_o2o_predicate_issue(
    mapping: ObjectObjectMapping,
    location: str,
) -> ValidationIssue:
    return _issue(
        issue_id=f"o2o-predicate-generic-{_slug(location)}",
        category="blueprint_consistency_validation",
        severity="warning",
        stage="agent3_blueprint",
        code="o2o_predicate_generic",
        message=(
            f"O2O mapping '{location}' uses the generic fallback predicate "
            f"'{mapping.relation_type}'. A schema-grounded domain predicate may "
            "preserve more process meaning."
        ),
        location=location,
        affected_artifact="extraction_blueprint",
        affected_mapping_ids=[location],
        suggested_repair_target="agent3_blueprint",
        observed={
            "source_object_type": mapping.source_object_type,
            "target_object_type": mapping.target_object_type,
            "relation_type": mapping.relation_type,
            "inverse_relation_type": mapping.inverse_relation_type,
            "path_candidate_id": mapping.path_candidate_id,
        },
        expected={
            "most_specific_evidence_grounded_predicate_or_accepted_fallback": True,
        },
        evidence=[
            {
                "evidence_type": "artifact_reference",
                "source_artifact": "extraction_blueprint",
                "location": location,
                "value": {
                    "confidence": "medium",
                    "relation_description": mapping.relation_description,
                    "path_candidate_id": mapping.path_candidate_id,
                    "generic_fallback": True,
                },
            }
        ],
        likely_root_cause="agent3_mapping",
        supported_repair_strategies=[
            "targeted_llm_patch",
            "human_review",
        ],
        acceptance_criteria=[
            {
                "criterion_id": "specific-o2o-semantics",
                "description": (
                    "The mapping uses a registered predicate, a complete "
                    "domain-defined predicate, or an explicitly accepted fallback."
                ),
                "artifact": "extraction_blueprint",
                "expected": True,
            }
        ],
        blocking=False,
    )


def _relation_path_issues(
    *,
    location: str,
    mapping_id: str,
    source_table: str,
    target_table: str,
    relation_expression: str,
    join_path_name: str | None,
    path_candidate_id: str | None,
    path_by_id: dict[str, ForeignKeyPathCandidate],
    join_by_name: dict[str, JoinPath],
    cross_table_expression_requires_join: bool | None = None,
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    expression_tables = {
        table for table, _column in COLUMN_REFERENCE.findall(relation_expression)
    }
    requires_join_path = (
        bool(expression_tables - {source_table})
        if cross_table_expression_requires_join is None
        else cross_table_expression_requires_join
    )
    if requires_join_path and join_path_name is None:
        issues.append(
            _relation_issue(
                issue_id=f"relation-join-path-required-{_slug(location)}",
                code="relation_join_path_required",
                message=(
                    f"Relation '{location}' references columns outside its source "
                    "table without a join path."
                ),
                location=location,
                mapping_id=mapping_id,
                observed={"expression_tables": sorted(expression_tables)},
                expected={"join_path_required": True},
                blocking=True,
            )
        )
    if join_path_name is not None and path_candidate_id is None:
        issues.append(
            _relation_issue(
                issue_id=f"relation-path-candidate-missing-{_slug(location)}",
                code="relation_path_candidate_missing",
                message=(
                    f"Relation '{location}' uses join path '{join_path_name}' but "
                    "does not reference deterministic path evidence."
                ),
                location=location,
                mapping_id=mapping_id,
                observed={"join_path": join_path_name},
                expected={"path_candidate_id": "known catalog evidence ID"},
            )
        )
    if path_candidate_id is None:
        return issues
    path = path_by_id.get(path_candidate_id)
    if path is None:
        issues.append(
            _relation_issue(
                issue_id=f"relation-path-candidate-unknown-{_slug(location)}",
                code="relation_path_candidate_unknown",
                message=(
                    f"Relation '{location}' references unknown path candidate "
                    f"'{path_candidate_id}'."
                ),
                location=location,
                mapping_id=mapping_id,
                observed={"path_candidate_id": path_candidate_id},
                expected={"path_candidate_known": True},
                blocking=True,
            )
        )
        return issues
    path_source = path.source_table
    path_target = path.target_table
    if path_source != source_table or path_target != target_table:
        issues.append(
            _relation_issue(
                issue_id=f"relation-path-candidate-endpoints-{_slug(location)}",
                code="relation_path_candidate_endpoint_mismatch",
                message=(
                    f"Relation '{location}' path evidence does not connect its "
                    "declared source and target tables."
                ),
                location=location,
                mapping_id=mapping_id,
                observed={
                    "source_table": path_source,
                    "target_table": path_target,
                },
                expected={
                    "source_table": source_table,
                    "target_table": target_table,
                },
                blocking=True,
            )
        )
    if join_path_name is not None and join_path_name in join_by_name:
        join_path = join_by_name[join_path_name]
        declared_tables = join_path.tables
        evidence_tables = path.path_tables
        from app.validation.grounded_patches import join_matches_candidate

        if declared_tables != evidence_tables or not join_matches_candidate(
            join_path, path
        ):
            issues.append(
                _relation_issue(
                    issue_id=f"relation-path-candidate-steps-{_slug(location)}",
                    code="relation_path_candidate_join_mismatch",
                    message=(
                        f"Relation '{location}' named join path does not match the "
                        "selected path candidate."
                    ),
                    location=location,
                    mapping_id=mapping_id,
                    observed={"join_path_tables": declared_tables},
                    expected={"path_candidate_tables": evidence_tables},
                    blocking=True,
                )
            )
    return issues


def _relation_issue(
    *,
    issue_id: str,
    code: str,
    message: str,
    location: str,
    mapping_id: str,
    observed: object,
    expected: object,
    blocking: bool = False,
    repair_target: str = "agent3_blueprint",
) -> ValidationIssue:
    deterministic_codes = {
        "event_source_identity_missing",
        "event_source_identity_not_separate",
        "event_source_identity_not_primary_key",
        "e2o_role_key_missing",
        "e2o_role_key_unknown",
        "e2o_role_namespace_version_invalid",
        "o2o_inverse_predicate_mismatch",
        "o2o_direction_predicate_mismatch",
        "o2o_predicate_namespace_version_invalid",
        "o2o_source_object_id_incompatible",
        "o2o_target_object_id_incompatible",
        "relation_join_path_required",
        "relation_path_candidate_missing",
    }
    strategies = (
        ["deterministic_patch", "targeted_llm_patch", "human_review"]
        if code in deterministic_codes
        else ["human_review"]
        if repair_target == "human_review"
        else ["targeted_llm_patch", "human_review"]
    )
    return _issue(
        issue_id=issue_id,
        category="blueprint_consistency_validation",
        severity="error" if blocking else "warning",
        stage="agent3_blueprint",
        code=code,
        message=message,
        location=location,
        affected_artifact="extraction_blueprint",
        affected_mapping_ids=[mapping_id],
        suggested_repair_target=repair_target,
        observed=observed,
        expected=expected,
        likely_root_cause="agent3_mapping",
        supported_repair_strategies=strategies,
        blocking=blocking,
    )


def _duplicate_event_id_expression_issues(
    blueprint: ExtractionBlueprint,
) -> list[ValidationIssue]:
    mappings_by_expression: defaultdict[str, list[EventMapping]] = defaultdict(list)
    for mapping in blueprint.event_mappings:
        expression = mapping.event_id_expression.strip()
        if expression:
            mappings_by_expression[expression].append(mapping)

    issues: list[ValidationIssue] = []
    for expression, mappings in sorted(mappings_by_expression.items()):
        event_types = sorted({mapping.event_type for mapping in mappings})
        if len(event_types) < 2:
            continue
        issues.append(
            _issue(
                issue_id=(
                    "blueprint-duplicate-event-id-expression-"
                    f"{_slug('-'.join(event_types))}"
                ),
                category="blueprint_consistency_validation",
                severity="error",
                stage="agent3_blueprint",
                code="duplicate_event_id_expression",
                message=(
                    "Multiple event mappings use the same event_id_expression "
                    f"'{expression}', so generated events can collide across "
                    f"event types: {', '.join(event_types)}."
                ),
                location="event_mappings.event_id_expression",
                affected_artifact="extraction_blueprint",
                affected_mapping_ids=[
                    f"event_mapping:{event_type}" for event_type in event_types
                ],
                suggested_repair_target="agent3_blueprint",
                observed={
                    "event_id_expression": expression,
                    "event_types": event_types,
                },
                expected={
                    "event_id_expression_unique_across_event_types": True,
                },
                evidence=[
                    {
                        "evidence_type": "artifact_reference",
                        "source_artifact": "extraction_blueprint",
                        "location": "event_mappings.event_id_expression",
                        "value": {
                            "event_id_expression": expression,
                            "event_types": event_types,
                        },
                    }
                ],
                likely_root_cause="agent3_mapping",
                supported_repair_strategies=["deterministic_patch"],
                acceptance_criteria=[
                    {
                        "criterion_id": "unique-event-id-expressions",
                        "description": (
                            "Affected event mappings use globally distinct event "
                            "ID expressions."
                        ),
                        "artifact": "extraction_blueprint",
                        "expected": True,
                    }
                ],
                suggested_fix=(
                    "Give each event mapping a globally unique event ID expression, "
                    "for example by including an event-type or activity prefix."
                ),
            )
        )
    return issues


def _duplicate_intermediate_event_id_issues(
    result: SQLExecutionResult,
) -> list[ValidationIssue]:
    diagnostic_rows = result.diagnostics.get("duplicate_event_ids")
    if isinstance(diagnostic_rows, list):
        duplicates = {
            str(row.get("event_id")): int(row.get("duplicate_count", 0))
            for row in diagnostic_rows
            if isinstance(row, dict)
            and row.get("event_id") is not None
            and int(row.get("duplicate_count", 0)) > 1
        }
    else:
        duplicates = _duplicate_event_ids_from_preview(result)

    if not duplicates:
        return []

    examples = [
        f"{event_id} ({count} rows)"
        for event_id, count in sorted(duplicates.items())[:5]
    ]
    return [
        _issue(
            issue_id="intermediate-duplicate-event-ids",
            category="sql_validation",
            severity="error",
            stage="intermediate_tables",
            code="duplicate_intermediate_event_ids",
            message=(
                "Intermediate events contain duplicate event_id values. "
                f"Examples: {', '.join(examples)}."
            ),
            location="events.event_id",
            affected_artifact="intermediate_tables.events",
            suggested_repair_target="agent3_blueprint",
            observed={"duplicate_event_ids": duplicates},
            expected={"duplicate_event_id_count": 0},
            evidence=[
                {
                    "evidence_type": "execution_result",
                    "source_artifact": "sql_execution_results",
                    "location": "events.event_id",
                    "value": {"duplicate_event_ids": duplicates},
                }
            ],
            likely_root_cause="agent3_mapping",
            supported_repair_strategies=["deterministic_patch"],
            acceptance_criteria=[
                {
                    "criterion_id": "unique-intermediate-event-ids",
                    "description": (
                        "The events intermediate table contains no duplicate "
                        "event_id values."
                    ),
                    "artifact": "intermediate_tables.events",
                    "expected": {"duplicate_event_id_count": 0},
                }
            ],
            suggested_fix=(
                "Update the blueprint event_id_expression values so every event "
                "type emits globally unique IDs, for example by including an "
                "event-type or activity prefix."
            ),
        )
    ]


def _duplicate_event_ids_from_preview(
    result: SQLExecutionResult,
) -> dict[str, int]:
    if "event_id" not in result.columns:
        return {}

    counts: Counter[str] = Counter()
    for row in result.preview_rows:
        event_id = row.get("event_id")
        if event_id is not None:
            counts[str(event_id)] += 1

    return {event_id: count for event_id, count in counts.items() if count > 1}


def _validate_table_reference(
    known_tables: set[str],
    table: str,
    issue_prefix: str,
    location: str,
) -> list[ValidationIssue]:
    if table not in known_tables:
        return [
            _issue(
                issue_id=f"{issue_prefix}-unknown-table-{_slug(table)}",
                category="blueprint_consistency_validation",
                severity="error",
                message=f"Referenced table '{table}' does not exist.",
                location=location,
                suggested_fix="Use a table from the inspected schema.",
            )
        ]
    return []


def _validate_expression_references(
    known_tables: set[str],
    known_columns: dict[str, set[str]],
    expression: str,
    issue_prefix: str,
    location: str,
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    references = dict.fromkeys(qualified_references(expression))
    for table, column in references:
        issues.extend(
            _validate_table_column(
                known_tables,
                known_columns,
                table,
                column,
                issue_prefix,
                location,
            )
        )
    return issues


def _validate_join_path_reference(
    join_path: str | None,
    known_join_paths: set[str],
    location: str,
) -> list[ValidationIssue]:
    if join_path is None or join_path in known_join_paths:
        return []
    return [
        _issue(
            issue_id=f"blueprint-unknown-join-path-{_slug(join_path)}",
            category="blueprint_consistency_validation",
            severity="error",
            message=f"Mapping references unknown join path '{join_path}'.",
            location=location,
            suggested_fix="Use a join path defined in the blueprint.",
        )
    ]


def _validate_table_column(
    known_tables: set[str],
    known_columns: dict[str, set[str]],
    table: str,
    column: str,
    issue_prefix: str,
    location: str,
) -> list[ValidationIssue]:
    if table not in known_tables:
        return [
            _issue(
                issue_id=f"{issue_prefix}-unknown-table-{_slug(table)}",
                category="blueprint_consistency_validation",
                severity="error",
                message=f"Referenced table '{table}' does not exist.",
                location=location,
                suggested_fix="Use a table from the inspected schema.",
            )
        ]
    if column not in known_columns[table]:
        return [
            _issue(
                issue_id=f"{issue_prefix}-{_slug(table)}-{_slug(column)}",
                category="blueprint_consistency_validation",
                severity="error",
                message=f"Referenced column '{table}.{column}' does not exist.",
                location=location,
                suggested_fix="Use a column from the inspected schema.",
            )
        ]
    return []


def _context_object_e2o_coverage_issues(
    blueprint: ExtractionBlueprint,
) -> list[ValidationIssue]:
    from app.domain.object_identity import canonical_object_type

    try:
        canonical_types = {
            m.object_type: canonical_object_type(blueprint, m.object_type)
            for m in blueprint.object_mappings
        }
    except (KeyError, ValueError):
        # The identity contract validator reports malformed aliases.
        return []
    object_source_table = {
        canonical_types[mapping.object_type]: mapping.source_table
        for mapping in blueprint.object_mappings
        if not mapping.identity_alias_of
    }
    object_role_by_type = {
        canonical_types[mapping.object_type]: mapping.object_role
        for mapping in blueprint.object_mappings
        if not mapping.identity_alias_of
    }
    event_source_tables = {mapping.source_table for mapping in blueprint.event_mappings}
    event_bearing_objects = {
        object_type
        for object_type, source_table in object_source_table.items()
        if source_table in event_source_tables
    }
    connected_to_event_bearing_objects: defaultdict[str, set[str]] = defaultdict(set)
    for mapping in blueprint.object_to_object_mappings:
        source = canonical_types.get(
            mapping.source_object_type, mapping.source_object_type
        )
        target = canonical_types.get(
            mapping.target_object_type, mapping.target_object_type
        )
        if source in event_bearing_objects:
            connected_to_event_bearing_objects[target].add(
                source
            )
        if target in event_bearing_objects:
            connected_to_event_bearing_objects[source].add(
                target
            )

    activities_by_object: defaultdict[str, set[str]] = defaultdict(set)
    for mapping in blueprint.event_to_object_mappings:
        object_type = canonical_types.get(mapping.object_type, mapping.object_type)
        activities_by_object[object_type].add(mapping.event_type)

    issues: list[ValidationIssue] = []
    for object_type in sorted(connected_to_event_bearing_objects):
        activity_count = len(activities_by_object[object_type])
        if activity_count > 1:
            continue
        connected_objects = ", ".join(
            sorted(connected_to_event_bearing_objects[object_type])
        )
        issues.append(
            _issue(
                issue_id=f"blueprint-context-object-low-e2o-{_slug(object_type)}",
                category="blueprint_consistency_validation",
                severity="warning",
                stage="agent3_blueprint",
                code="context_object_low_e2o",
                message=(
                    f"Object type '{object_type}' is connected by object-object "
                    f"relations to event-bearing object type(s) {connected_objects}, "
                    f"but receives only {activity_count} event-to-object connected "
                    "activities."
                ),
                location=f"event_to_object_mappings:{object_type}",
                affected_artifact="extraction_blueprint",
                affected_object_types=[object_type],
                suggested_repair_target="agent3_blueprint",
                observed={
                    "object_type": object_type,
                    "object_role": object_role_by_type.get(object_type, "unknown"),
                    "event_to_object_activity_count": activity_count,
                    "connected_event_bearing_object_types": sorted(
                        connected_to_event_bearing_objects[object_type]
                    ),
                },
                expected={"minimum_event_to_object_activity_count": 2},
                evidence=[
                    {
                        "evidence_type": "artifact_reference",
                        "source_artifact": "extraction_blueprint",
                        "location": f"event_to_object_mappings:{object_type}",
                        "value": {
                            "event_to_object_activity_count": activity_count,
                        },
                    }
                ],
                likely_root_cause="agent3_mapping",
                supported_repair_strategies=[
                    "deterministic_patch",
                    "targeted_llm_patch",
                    "human_review",
                ],
                acceptance_criteria=[
                    {
                        "criterion_id": "context-object-event-coverage",
                        "description": (
                            "The context object has explicit schema-grounded "
                            "event-to-object mappings where paths exist."
                        ),
                        "artifact": "extraction_blueprint",
                        "expected": True,
                    }
                ],
                suggested_fix=(
                    "If this object is important process context, add explicit "
                    "schema-grounded event-to-object mappings through direct foreign "
                    "keys or named join paths."
                ),
                blocking=False,
            )
        )
    return issues


def _unused_process_timestamp_issues(
    schema_context: SchemaContext,
    blueprint: ExtractionBlueprint,
    process_selection: ProcessSelection | None = None,
) -> list[ValidationIssue]:
    used_timestamp_columns = {
        reference
        for mapping in blueprint.event_mappings
        for reference in qualified_references(mapping.timestamp_expression)
    }
    blueprint_tables = _blueprint_referenced_tables(blueprint)
    selected_relevant_tables = (
        set(process_selection.selected_candidate.relevant_tables)
        if process_selection is not None
        else set()
    )
    scope = f"{blueprint.target_process} {blueprint.extraction_scope}".lower()
    issues: list[ValidationIssue] = []

    for table in schema_context.tables:
        if _is_master_data_table(table.name, table.description, scope):
            continue
        relevance_reason = _timestamp_table_relevance_reason(
            table.name,
            blueprint_tables,
            selected_relevant_tables,
        )
        if relevance_reason is None:
            continue

        for column in table.columns:
            reference = (table.name, column.name)
            if reference in used_timestamp_columns or not _is_process_timestamp_column(
                column.name,
                column.data_type,
                column.description,
            ):
                continue
            qualified_name = f"{table.name}.{column.name}"
            issues.append(
                _issue(
                    issue_id=(
                        "blueprint-unused-process-timestamp-"
                        f"{_slug(table.name)}-{_slug(column.name)}"
                    ),
                    category="blueprint_consistency_validation",
                    severity="warning",
                    message=(
                        f"Process-like timestamp column '{qualified_name}' is not "
                        f"used by any event mapping. It appears relevant because "
                        f"{relevance_reason}."
                    ),
                    location=qualified_name,
                    suggested_fix=(
                        "Add an event mapping if this timestamp represents a process "
                        "occurrence, or record an explicit uncertainty explaining "
                        "why it is excluded."
                    ),
                    blocking=False,
                )
            )
    return issues


def _blueprint_referenced_tables(blueprint: ExtractionBlueprint) -> set[str]:
    tables = {
        *(mapping.source_table for mapping in blueprint.object_mappings),
        *(mapping.source_table for mapping in blueprint.event_mappings),
        *(path.base_table for path in blueprint.join_paths),
        *(join.table for path in blueprint.join_paths for join in path.joins),
    }
    expressions = [
        *(mapping.object_id_expression for mapping in blueprint.object_mappings),
        *(
            expression
            for mapping in blueprint.event_mappings
            for expression in (
                mapping.event_id_expression,
                mapping.timestamp_expression,
                mapping.activity_expression or "",
                mapping.where_condition or "",
            )
        ),
        *(
            mapping.object_id_expression
            for mapping in blueprint.event_to_object_mappings
        ),
        *(
            expression
            for mapping in blueprint.object_to_object_mappings
            for expression in (
                mapping.source_object_id_expression,
                mapping.target_object_id_expression,
            )
        ),
        *(mapping.source_expression for mapping in blueprint.attribute_mappings),
        *(join.condition for path in blueprint.join_paths for join in path.joins),
        *blueprint.filters,
    ]
    tables.update(
        table
        for expression in expressions
        for table, _column in COLUMN_REFERENCE.findall(expression)
    )
    return tables


def _timestamp_table_relevance_reason(
    table_name: str,
    blueprint_tables: set[str],
    selected_relevant_tables: set[str],
) -> str | None:
    if table_name in selected_relevant_tables:
        return (
            f"the selected process candidate lists table '{table_name}' in "
            "relevant_tables"
        )
    if table_name in blueprint_tables:
        return f"table '{table_name}' is referenced by the extraction blueprint"
    return None


def _is_master_data_table(
    table_name: str,
    description: str | None,
    scope: str,
) -> bool:
    if not description or "master data" not in description.lower():
        return False
    entity_name = table_name.lower().removesuffix("s").replace("_", " ")
    explicitly_in_scope = any(
        marker in scope
        for marker in (
            "master data",
            "master-data",
            f"{entity_name} creation",
            f"creation of {entity_name}",
            f"{entity_name} onboarding",
            f"{entity_name} registration",
        )
    )
    return not explicitly_in_scope


def _is_process_timestamp_column(
    name: str,
    data_type: str,
    description: str | None,
) -> bool:
    normalized_name = name.lower()
    normalized_type = data_type.lower()
    normalized_description = (description or "").lower()
    timestamp_like = (
        normalized_name.endswith("_at")
        or normalized_name.endswith(("_date", "_time", "_timestamp"))
        or "date" in normalized_type
        or "time" in normalized_type
        or "timestamp" in normalized_type
        or "timestamp" in normalized_description
    )
    if not timestamp_like:
        return False
    non_event_markers = (
        "due",
        "deadline",
        "expected",
        "expiry",
        "expires",
        "planned",
        "scheduled",
        "valid_from",
        "valid_to",
    )
    return not any(marker in normalized_name for marker in non_event_markers)


def _candidate_dynamic_source_streams(selected, event_type, blueprint):
    """Recognize source-row coverage, never candidate-label equivalence.

    Only exact qualified column expressions count. Functions, CASE expressions,
    partitions and alternate clocks need their own evidence and stay unresolved.
    """
    hints = [hint for hint in selected.event_hints if hint.event_type == event_type]
    if not hints or blueprint.filters:
        return []
    streams = []
    for hint in hints:
        matches = []
        for mapping in blueprint.event_mappings:
            activity = COLUMN_REFERENCE.fullmatch(
                (mapping.activity_expression or "").strip()
            )
            clock = COLUMN_REFERENCE.fullmatch(mapping.timestamp_expression.strip())
            if (
                mapping.source_table != hint.source_table
                or mapping.where_condition is not None
                or mapping.exclude_if_coincident_with is not None
                or mapping.calendar_composition is not None
                or mapping.activity_abstraction is not None
                or activity is None
                or clock is None
                or activity.group(1) != hint.source_table
                or clock.groups() != (hint.source_table, hint.timestamp_column)
                or activity.groups() == clock.groups()
            ):
                continue
            matches.append(
                {
                    "mapping_event_type": mapping.event_type,
                    "source_table": hint.source_table,
                    "timestamp_column": hint.timestamp_column,
                    "activity_column": activity.group(2),
                }
            )
        if not matches:
            return []
        streams.extend(matches)
    return streams


def _has_plausible_event_mapping(
    candidate_event_type: str,
    blueprint: ExtractionBlueprint,
) -> bool:
    candidate_name = _canonical_name(candidate_event_type)
    for mapping in blueprint.event_mappings:
        for mapped_label in {mapping.event_type, mapping.activity_label}:
            if candidate_name == _canonical_name(mapped_label):
                return True
            if _is_source_grounded_event_equivalent(
                candidate_event_type,
                mapped_label,
                mapping,
            ):
                return True
    return False


def _is_source_grounded_event_equivalent(
    candidate_event_type: str,
    mapped_label: str,
    mapping: EventMapping,
) -> bool:
    """Match a renamed event only when label semantics agree with its timestamp."""
    candidate_tokens = _event_label_tokens(candidate_event_type)
    mapped_tokens = _event_label_tokens(mapped_label)
    if not (
        _event_subject_tokens(candidate_tokens) & _event_subject_tokens(mapped_tokens)
    ):
        return False

    candidate_actions = _event_action_groups(candidate_tokens)
    mapped_actions = _event_action_groups(mapped_tokens)
    timestamp_actions = _timestamp_action_groups(mapping)
    grounded_mapped_actions = mapped_actions & timestamp_actions
    if not grounded_mapped_actions:
        return False
    if candidate_actions & grounded_mapped_actions:
        return True
    return "creation" in candidate_actions and bool(
        grounded_mapped_actions & CREATION_REFINEMENT_GROUPS
    )


def _event_label_tokens(label: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", label.lower()))


def _event_subject_tokens(tokens: set[str]) -> set[str]:
    return tokens - EVENT_ACTION_TOKENS - EVENT_LABEL_STOP_WORDS


def _event_action_groups(tokens: set[str]) -> set[str]:
    return {
        group_name
        for group_name, action_tokens in EVENT_ACTION_GROUPS.items()
        if tokens & action_tokens
    }


def _timestamp_action_groups(mapping: EventMapping) -> set[str]:
    timestamp_tokens = {
        token
        for _table, column in COLUMN_REFERENCE.findall(mapping.timestamp_expression)
        for token in _event_label_tokens(column)
        if token != "at"
    }
    return _event_action_groups(timestamp_tokens)


def _timestamp_order_warnings(event_names: list[str]) -> list[ValidationIssue]:
    order_rules = [
        ("Invoice Issued", "Payment Received"),
        ("Shipment Created", "Shipment Delivered"),
        ("Order Created", "Invoice Issued"),
    ]
    issues: list[ValidationIssue] = []
    positions = {event_name: index for index, event_name in enumerate(event_names)}
    for earlier, later in order_rules:
        if (
            earlier in positions
            and later in positions
            and positions[later] < positions[earlier]
        ):
            issues.append(
                _issue(
                    issue_id=(
                        f"semantic-order-warning-{_slug(later)}-before-{_slug(earlier)}"
                    ),
                    category="semantic_process_validation",
                    severity="warning",
                    message=(
                        f"'{later}' appears before '{earlier}' in the blueprint "
                        "event order."
                    ),
                    location="event_types",
                    suggested_fix="Review event ordering assumptions.",
                    blocking=False,
                )
            )
    return issues


def _issue(
    issue_id: str,
    category: str,
    severity: str,
    message: str,
    location: str | None = None,
    suggested_fix: str | None = None,
    blocking: bool = True,
    stage: str | None = None,
    code: str | None = None,
    affected_artifact: str | None = None,
    affected_mapping_ids: list[str] | None = None,
    affected_object_types: list[str] | None = None,
    suggested_repair_target: str | None = None,
    observed: object | None = None,
    expected: object | None = None,
    evidence: list[dict[str, object]] | None = None,
    likely_root_cause: str | None = None,
    supported_repair_strategies: list[str] | None = None,
    acceptance_criteria: list[dict[str, object]] | None = None,
) -> ValidationIssue:
    payload = {
        "issue_id": issue_id,
        "category": category,
        "severity": severity,
        "message": message,
        "location": location,
        "suggested_fix": suggested_fix,
        "blocking": blocking,
    }
    if stage is not None:
        payload["stage"] = stage
    if code is not None:
        payload["code"] = code
    if affected_artifact is not None:
        payload["affected_artifact"] = affected_artifact
    if affected_mapping_ids is not None:
        payload["affected_mapping_ids"] = affected_mapping_ids
    if affected_object_types is not None:
        payload["affected_object_types"] = affected_object_types
    if suggested_repair_target is not None:
        payload["suggested_repair_target"] = suggested_repair_target
    if observed is not None:
        payload["observed"] = observed
    if expected is not None:
        payload["expected"] = expected
    if evidence is not None:
        payload["evidence"] = evidence
    if likely_root_cause is not None:
        payload["likely_root_cause"] = likely_root_cause
    if supported_repair_strategies is not None:
        payload["supported_repair_strategies"] = supported_repair_strategies
    if acceptance_criteria is not None:
        payload["acceptance_criteria"] = acceptance_criteria
    return ValidationIssue(**payload)


def _is_structured_sql_filter(expression: str) -> bool:
    normalized = expression.strip()
    if not normalized or ";" in normalized or "--" in normalized or "/*" in normalized:
        return False
    if COLUMN_REFERENCE.search(normalized) is None:
        return False
    return bool(
        re.search(
            r"(?:<>|!=|<=|>=|=|<|>|\bIS\s+(?:NOT\s+)?NULL\b|"
            r"\bIN\s*\(|\bLIKE\b|\bBETWEEN\b)",
            normalized,
            flags=re.IGNORECASE,
        )
    )


def _canonical_name(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "", value).lower()


def _slug(value: str) -> str:
    normalized = re.sub(r"[^a-zA-Z0-9]+", "-", value.strip().lower()).strip("-")
    return normalized or "unnamed"
