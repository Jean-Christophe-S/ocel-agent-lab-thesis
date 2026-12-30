from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from app.domain.models import (
    AcceptWarningOperation,
    AddAssumptionOperation,
    AddE2OMappingOperation,
    AddEventMappingOperation,
    AddJoinPathOperation,
    AttachJoinPathCandidateOperation,
    AttributeMapping,
    BlueprintRepairExpressionChange,
    BlueprintRepairHistoryEntry,
    BlueprintRepairResult,
    EventMapping,
    EventObjectMapping,
    ExtractionBlueprint,
    ForeignKeyPathCandidate,
    InvertO2ORelationOperation,
    JoinPath,
    JoinStep,
    NamespaceObjectIdsOperation,
    NormalizeO2OEndpointsOperation,
    ObjectMapping,
    ObjectObjectMapping,
    ProcessSelection,
    RepairPlan,
    SchemaContext,
    SchemaEvidenceCatalog,
    UpdateE2OObjectRoleOperation,
    UpdateEventIdExpressionOperation,
    UpdateEventSourceIdentityOperation,
    UpdateO2ORelationSemanticsOperation,
    ValidationIssue,
)
from app.domain.relation_semantics import (
    E2O_OBJECT_ROLE_KEYS,
    E2O_OBJECT_ROLE_NAMESPACE_VERSION,
    O2O_PREDICATE_NAMESPACE_VERSION,
    canonical_predicate_direction,
    normalize_relation_key,
    registered_inverse,
)
from app.validation.o2o_endpoints import (
    analyze_o2o_endpoints,
    explicit_composite_source_row_target,
    referenced_expression_tables,
)
from app.validation.schema_evidence import build_schema_evidence_catalog
from app.validation.validators import BlueprintConsistencyValidator

DUPLICATE_EVENT_ID_EXPRESSION_CODE = "duplicate_event_id_expression"
CONTEXT_OBJECT_LOW_E2O_CODE = "context_object_low_e2o"
EXPECTED_LIFECYCLE_EVENT_MISSING_CODE = "expected_lifecycle_event_missing"
CONTEXT_OBJECT_LOW_E2O_PREFIX = "blueprint-context-object-low-e2o-"
STRING_PREFIX_EXPRESSION = re.compile(r"^\s*'[^']*'\s*\|\|\s*(?P<suffix>.+)$")


@dataclass(frozen=True)
class _PathStep:
    table: str
    condition: str


class DeterministicBlueprintRepairer:
    """Conservative blueprint-only repair functions without LLM calls."""

    def __init__(
        self,
        validator: BlueprintConsistencyValidator | None = None,
    ) -> None:
        self.validator = validator or BlueprintConsistencyValidator()

    def repair_duplicate_event_id_expressions(
        self,
        schema_context: SchemaContext,
        blueprint: ExtractionBlueprint,
        issues: list[ValidationIssue],
    ) -> BlueprintRepairResult:
        issue = _first_duplicate_event_id_issue(issues)
        if issue is None:
            raise ValueError("No duplicate event ID expression issue was provided.")

        repair_plan = duplicate_event_id_expression_repair_plan(blueprint, issue)
        repaired_blueprint, expression_changes = apply_blueprint_repair_plan(
            blueprint,
            repair_plan,
        )
        validation_issues = self.validator.validate(
            schema_context,
            repaired_blueprint,
        )
        history_entry = BlueprintRepairHistoryEntry(
            issue_id=issue.issue_id,
            issue_code=issue.code,
            operations_applied=repair_plan.operations,
            expression_changes=expression_changes,
            validation_passed_after_repair=not any(
                issue.blocking for issue in validation_issues
            ),
        )
        return BlueprintRepairResult(
            repaired_blueprint=repaired_blueprint,
            repair_plan=repair_plan,
            history_entry=history_entry,
            validation_issues_after_repair=validation_issues,
        )

    def repair_context_object_e2o_mappings(
        self,
        schema_context: SchemaContext,
        blueprint: ExtractionBlueprint,
        issues: list[ValidationIssue],
    ) -> BlueprintRepairResult:
        context_issues = _context_object_e2o_issues(issues)
        if not context_issues:
            raise ValueError("No context-object E2O issue was provided.")

        repair_plan = context_object_e2o_repair_plan(
            schema_context,
            blueprint,
            context_issues,
        )
        repaired_blueprint, expression_changes = apply_blueprint_repair_plan(
            blueprint,
            repair_plan,
        )
        validation_issues = self.validator.validate(
            schema_context,
            repaired_blueprint,
        )
        history_entry = BlueprintRepairHistoryEntry(
            issue_id=", ".join(issue.issue_id for issue in context_issues),
            issue_code=CONTEXT_OBJECT_LOW_E2O_CODE,
            operations_applied=repair_plan.operations,
            expression_changes=expression_changes,
            validation_passed_after_repair=not any(
                issue.blocking for issue in validation_issues
            ),
        )
        return BlueprintRepairResult(
            repaired_blueprint=repaired_blueprint,
            repair_plan=repair_plan,
            history_entry=history_entry,
            validation_issues_after_repair=validation_issues,
        )

    def repair_deterministic_safe_lifecycle_e2o(
        self,
        schema_context: SchemaContext,
        blueprint: ExtractionBlueprint,
        issues: list[ValidationIssue],
    ) -> BlueprintRepairResult:
        repair_plan = deterministic_safe_lifecycle_e2o_repair_plan(
            blueprint,
            issues,
        )
        if not repair_plan.operations:
            raise ValueError("No deterministic-safe lifecycle E2O issue was provided.")
        repaired_blueprint, expression_changes = apply_blueprint_repair_plan(
            blueprint,
            repair_plan,
        )
        validation_issues = self.validator.validate(
            schema_context,
            repaired_blueprint,
        )
        addressed = [
            issue
            for issue in issues
            if issue.issue_id in repair_plan.triggering_issue_ids
        ]
        history_entry = BlueprintRepairHistoryEntry(
            issue_id=", ".join(issue.issue_id for issue in addressed),
            issue_code=EXPECTED_LIFECYCLE_EVENT_MISSING_CODE,
            operations_applied=repair_plan.operations,
            expression_changes=expression_changes,
            validation_passed_after_repair=not any(
                issue.blocking for issue in validation_issues
            ),
        )
        return BlueprintRepairResult(
            repaired_blueprint=repaired_blueprint,
            repair_plan=repair_plan,
            history_entry=history_entry,
            validation_issues_after_repair=validation_issues,
        )

    def repair_evidence_guided_semantics(
        self,
        schema_context: SchemaContext,
        blueprint: ExtractionBlueprint,
        issues: list[ValidationIssue],
        process_selection: ProcessSelection | None = None,
    ) -> BlueprintRepairResult:
        repair_plan = deterministic_evidence_guided_repair_plan(
            schema_context,
            blueprint,
            issues,
            process_selection=process_selection,
        )
        if not repair_plan.operations:
            raise ValueError(
                "No deterministic evidence-guided Blueprint operation is safe."
            )
        repaired_blueprint, expression_changes = apply_blueprint_repair_plan(
            blueprint,
            repair_plan,
        )
        validation_issues = self.validator.validate(
            schema_context,
            repaired_blueprint,
            process_selection=process_selection,
        )
        addressed = [
            issue
            for issue in issues
            if issue.issue_id in repair_plan.triggering_issue_ids
        ]
        history_entry = BlueprintRepairHistoryEntry(
            issue_id=", ".join(issue.issue_id for issue in addressed),
            issue_code=(addressed[0].code if addressed else "evidence_guided_repair"),
            operations_applied=repair_plan.operations,
            expression_changes=expression_changes,
            validation_passed_after_repair=not any(
                issue.blocking for issue in validation_issues
            ),
        )
        return BlueprintRepairResult(
            repaired_blueprint=repaired_blueprint,
            repair_plan=repair_plan,
            history_entry=history_entry,
            validation_issues_after_repair=validation_issues,
        )


def duplicate_event_id_expression_repair_plan(
    blueprint: ExtractionBlueprint,
    issue: ValidationIssue,
) -> RepairPlan:
    if issue.code != DUPLICATE_EVENT_ID_EXPRESSION_CODE:
        raise ValueError(
            "Only duplicate_event_id_expression issues are supported by this repair."
        )

    affected_event_types = _affected_event_types(issue)
    event_mappings = {
        mapping.event_type: mapping for mapping in blueprint.event_mappings
    }
    missing_event_types = affected_event_types - set(event_mappings)
    if missing_event_types:
        missing = ", ".join(sorted(missing_event_types))
        raise ValueError(f"Repair issue references unknown event type(s): {missing}.")

    operations = [
        UpdateEventIdExpressionOperation(
            operation="update_event_id_expression",
            event_type=event_type,
            event_id_expression=_prefixed_event_id_expression(
                event_type,
                event_mappings[event_type].event_id_expression,
            ),
            reason=(
                "Duplicate event ID expression repair: add an event-type prefix "
                "while preserving the original row identifier suffix."
            ),
        )
        for event_type in sorted(affected_event_types)
    ]
    return RepairPlan(
        target_artifact="extraction_blueprint",
        reason=(
            "Event mappings share an event_id_expression and may emit colliding "
            "OCEL event identifiers."
        ),
        operations=operations,
    )


def context_object_e2o_repair_plan(
    schema_context: SchemaContext,
    blueprint: ExtractionBlueprint,
    issues: list[ValidationIssue],
) -> RepairPlan:
    context_issues = _context_object_e2o_issues(issues)
    if not context_issues:
        raise ValueError("No context-object E2O issue was provided.")

    object_by_type = {
        mapping.object_type: mapping for mapping in blueprint.object_mappings
    }
    existing_e2o = {
        (mapping.event_type, mapping.object_type)
        for mapping in blueprint.event_to_object_mappings
    }
    existing_join_paths = {path.name: path for path in blueprint.join_paths}
    planned_join_paths: dict[tuple[str, str, tuple[_PathStep, ...]], str] = {}
    evidence_catalog = build_schema_evidence_catalog(schema_context)
    operations = []
    assumptions: list[str] = []
    accepted_warnings: list[str] = []

    for issue in context_issues:
        context_object_type = _context_object_type(issue)
        if context_object_type is None:
            accepted_warnings.append(issue.issue_id)
            operations.append(
                AcceptWarningOperation(
                    operation="accept_warning",
                    issue_id=issue.issue_id,
                    rationale="Could not identify the context object type.",
                )
            )
            continue
        context_object = object_by_type.get(context_object_type)
        if context_object is None:
            accepted_warnings.append(issue.issue_id)
            operations.append(
                AcceptWarningOperation(
                    operation="accept_warning",
                    issue_id=issue.issue_id,
                    rationale=(
                        f"Object type '{context_object_type}' is not defined in "
                        "object_mappings."
                    ),
                )
            )
            continue

        added_for_issue = 0
        for event_mapping in blueprint.event_mappings:
            if (event_mapping.event_type, context_object_type) in existing_e2o:
                continue
            path_match = _find_join_path(
                evidence_catalog,
                event_mapping.source_table,
                context_object.source_table,
            )
            if path_match is None:
                continue
            path_steps, path_candidate_id = path_match
            join_path_name = _join_path_name_for_steps(
                blueprint,
                existing_join_paths,
                planned_join_paths,
                event_mapping.source_table,
                context_object.source_table,
                path_steps,
                operations,
            )
            operations.append(
                AddE2OMappingOperation(
                    operation="add_e2o_mapping",
                    mapping=EventObjectMapping(
                        event_type=event_mapping.event_type,
                        object_type=context_object_type,
                        object_id_expression=context_object.object_id_expression,
                        qualifier=_context_qualifier(context_object_type),
                        join_path=join_path_name,
                        path_candidate_id=path_candidate_id,
                        qualifier_kind="object_role",
                        role_namespace_version=(E2O_OBJECT_ROLE_NAMESPACE_VERSION),
                        role_key="context",
                        qualifier_description=(
                            "Context-object participation supported by the "
                            "validator issue and a schema-grounded FK path."
                        ),
                    ),
                    reason=(
                        "Schema-grounded context-object repair from event source "
                        f"table '{event_mapping.source_table}' to object table "
                        f"'{context_object.source_table}'."
                    ),
                )
            )
            existing_e2o.add((event_mapping.event_type, context_object_type))
            added_for_issue += 1

        if added_for_issue:
            assumption = (
                f"Added explicit event-to-object mappings to {context_object_type} "
                "where a foreign-key path connects the event source table to the "
                "context object table."
            )
            assumptions.append(assumption)
            operations.append(
                AddAssumptionOperation(
                    operation="add_assumption",
                    assumption=assumption,
                    reason="Document deterministic context-object E2O repair.",
                )
            )
        else:
            accepted_warnings.append(issue.issue_id)
            operations.append(
                AcceptWarningOperation(
                    operation="accept_warning",
                    issue_id=issue.issue_id,
                    rationale=(
                        "No missing context-object event mapping with a concrete "
                        "foreign-key path was found."
                    ),
                )
            )

    return RepairPlan(
        target_artifact="extraction_blueprint",
        reason=(
            "Add explicit schema-grounded event-to-object mappings for high-level "
            "context objects with low event coverage."
        ),
        operations=operations,
        assumptions_added=assumptions,
        warnings_accepted=accepted_warnings,
    )


def deterministic_safe_lifecycle_e2o_repair_plan(
    blueprint: ExtractionBlueprint,
    issues: list[ValidationIssue],
) -> RepairPlan:
    events = {mapping.event_type: mapping for mapping in blueprint.event_mappings}
    objects = {mapping.object_type: mapping for mapping in blueprint.object_mappings}
    existing_pairs = {
        (mapping.event_type, mapping.object_type)
        for mapping in blueprint.event_to_object_mappings
    }
    existing_path_names = {path.name for path in blueprint.join_paths}
    operations = []
    addressed_issue_ids: list[str] = []

    for issue in issues:
        if issue.code != EXPECTED_LIFECYCLE_EVENT_MISSING_CODE:
            continue
        candidate = _reachable_candidate_evidence(issue)
        if candidate is None:
            continue
        event_type = candidate.get("event_type")
        object_type = candidate.get("object_type")
        paths = candidate.get("discovered_fk_paths")
        if (
            not isinstance(event_type, str)
            or not isinstance(object_type, str)
            or event_type not in events
            or object_type not in objects
            or (event_type, object_type) in existing_pairs
            or candidate.get("deterministic_repair_safe") is not True
            or candidate.get("plausible_fk_path_count") != 1
            or candidate.get("potential_fan_out_risk") is True
            or not isinstance(paths, list)
            or len(paths) != 1
            or event_type not in objects[object_type].expected_lifecycle_coverage
        ):
            continue
        path_payload = paths[0]
        if not isinstance(path_payload, dict):
            continue
        path_tables = path_payload.get("path_tables")
        join_conditions = path_payload.get("join_conditions")
        if not isinstance(path_tables, list) or not isinstance(
            join_conditions,
            list,
        ):
            continue
        if (
            not path_tables
            or path_tables[0] != events[event_type].source_table
            or path_tables[-1] != objects[object_type].source_table
            or len(join_conditions) != len(path_tables) - 1
        ):
            continue
        join_path_name = None
        if len(path_tables) > 1:
            join_path_name = (
                f"lifecycle_{_slug(event_type)}_to_{_slug(object_type)}"
            ).replace("-", "_")
            if join_path_name not in existing_path_names:
                operations.append(
                    AddJoinPathOperation(
                        operation="add_join_path",
                        join_path=JoinPath(
                            name=join_path_name,
                            base_table=path_tables[0],
                            joins=[
                                JoinStep(
                                    table=table_name,
                                    condition=condition,
                                    join_type="inner",
                                )
                                for table_name, condition in zip(
                                    path_tables[1:],
                                    join_conditions,
                                    strict=True,
                                )
                            ],
                        ),
                        reason=(
                            "Materialize the unique non-fan-out FK path from "
                            "lifecycle coverage evidence."
                        ),
                    )
                )
                existing_path_names.add(join_path_name)
        operations.append(
            AddE2OMappingOperation(
                operation="add_e2o_mapping",
                mapping=EventObjectMapping(
                    event_type=event_type,
                    object_type=object_type,
                    object_id_expression=objects[object_type].object_id_expression,
                    qualifier="lifecycle",
                    join_path=join_path_name,
                    qualifier_kind="object_role",
                    role_namespace_version=E2O_OBJECT_ROLE_NAMESPACE_VERSION,
                    role_key=(
                        _e2o_role_key(objects[object_type].object_role) or "participant"
                    ),
                    qualifier_description=(
                        "Explicit lifecycle expectation with one safe FK path."
                    ),
                    path_candidate_id=path_payload.get("path_candidate_id"),
                ),
                reason=(
                    "Explicit lifecycle expectation and one non-fan-out FK path "
                    "make this relation deterministic-safe."
                ),
            )
        )
        existing_pairs.add((event_type, object_type))
        addressed_issue_ids.append(issue.issue_id)

    return RepairPlan(
        target_artifact="extraction_blueprint",
        reason=(
            "Add only lifecycle-expected E2O relations with one validated "
            "non-fan-out FK path."
        ),
        triggering_issue_ids=addressed_issue_ids,
        operations=operations,
    )


def deterministic_evidence_guided_repair_plan(
    schema_context: SchemaContext,
    blueprint: ExtractionBlueprint,
    issues: list[ValidationIssue],
    *,
    process_selection: ProcessSelection | None = None,
) -> RepairPlan:
    """Build only schema-grounded, unambiguous semantic normalization patches."""
    from app.validation.explicit_citation_repair import citation_only_repair_plan
    citation_plan = citation_only_repair_plan(schema_context, blueprint, issues)
    if citation_plan is not None:
        return citation_plan

    from app.validation.endpoint_extension import endpoint_extension_repair_plan
    endpoint_plan = endpoint_extension_repair_plan(schema_context, blueprint, issues)
    if endpoint_plan is not None:
        return endpoint_plan

    catalog = build_schema_evidence_catalog(schema_context)
    events = {mapping.event_type: mapping for mapping in blueprint.event_mappings}
    objects = {mapping.object_type: mapping for mapping in blueprint.object_mappings}
    from app.validation.grounded_patches import unambiguous_relation_mappings

    relations = unambiguous_relation_mappings(blueprint)
    e2o = {key: value for key, value in relations.items() if key.startswith("e2o:")}
    o2o = {key: value for key, value in relations.items() if key.startswith("o2o:")}
    operations = []
    triggering_issue_ids: list[str] = []

    for issue in sorted(issues, key=lambda item: (item.code, item.issue_id)):
        if issue.code == "invalid_materialized_timestamp":
            from app.validation.grounded_patches import timestamp_correction_operations

            patches = timestamp_correction_operations(schema_context, blueprint, issue)
            if patches:
                operations.extend(patches)
                triggering_issue_ids.append(issue.issue_id)
            continue
        operation = None
        additional_operations = []
        mapping_id = issue.affected_mapping_ids[0] if issue.affected_mapping_ids else ""
        if issue.code in {
            "declared_time_contract_mismatch",
            "relation_path_candidate_unknown",
        }:
            from app.validation.grounded_patches import (
                declared_time_correction,
                matching_existing_path,
            )

            if issue.code == "declared_time_contract_mismatch":
                event = events.get(mapping_id.removeprefix("event_mapping:"))
                operation = (
                    declared_time_correction(schema_context, event) if event else None
                )
            else:
                match = matching_existing_path(schema_context, blueprint, issue)
                if match:
                    _, join, candidate = match
                    operation = AttachJoinPathCandidateOperation(
                        operation="attach_join_path_candidate",
                        relation_mapping_id=mapping_id,
                        path_candidate_id=candidate.evidence_id,
                        join_path=join,
                        reason="Correct the ID; preserve the verified join.",
                    )
            if operation is not None:
                operations.append(operation)
                triggering_issue_ids.append(issue.issue_id)
            continue
        if issue.code in {
            "event_source_identity_missing",
            "event_source_identity_not_separate",
            "event_source_identity_not_primary_key",
        }:
            event_type = mapping_id.removeprefix("event_mapping:")
            event = events.get(event_type)
            if event is not None:
                table = schema_context.get_table(event.source_table)
                primary_key = table.primary_key or [
                    column.name for column in table.columns if column.is_primary_key
                ]
                if primary_key:
                    source_key_expression = _source_key_expression(
                        event.source_table,
                        primary_key,
                    )
                    operation = UpdateEventSourceIdentityOperation(
                        operation="update_event_source_identity",
                        event_type=event_type,
                        event_source_key_expression=source_key_expression,
                        reason=(
                            "Derive source identity from the complete declared "
                            "source primary key."
                        ),
                    )
                    if event.event_id_expression.strip() == source_key_expression:
                        additional_operations.append(
                            UpdateEventIdExpressionOperation(
                                operation="update_event_id_expression",
                                event_type=event_type,
                                event_id_expression=_prefixed_event_id_expression(
                                    event_type,
                                    event.event_id_expression,
                                ),
                                reason=(
                                    "Keep serialized event identity distinct from "
                                    "the source-row provenance key."
                                ),
                            )
                        )
        elif issue.code in {
            "e2o_qualifier_legacy_untyped",
            "e2o_role_key_missing",
            "e2o_role_key_unknown",
            "e2o_role_namespace_version_invalid",
        }:
            relation = e2o.get(mapping_id)
            if relation is not None:
                object_mapping = objects.get(relation.object_type)
                role_key = (
                    _explicit_e2o_role(relation)
                    or _e2o_role_key(object_mapping.object_role)
                    if object_mapping is not None
                    else _explicit_e2o_role(relation)
                )
                if role_key is not None:
                    operation = UpdateE2OObjectRoleOperation(
                        operation="update_e2o_object_role",
                        event_type=relation.event_type,
                        object_type=relation.object_type,
                        role_key=role_key,
                        qualifier_description=(
                            "Preserved an explicit relation role, or the existing "
                            "typed object-role fallback; no endpoint-based "
                            "role inference."
                        ),
                        reason=(
                            "Normalize an empty, legacy, or invalid E2O role at "
                            "an unambiguous relation target."
                        ),
                    )
        elif issue.code in {
            "o2o_inverse_predicate_mismatch",
            "o2o_direction_predicate_mismatch",
            "o2o_predicate_namespace_version_invalid",
        }:
            relation = o2o.get(mapping_id)
            if (
                relation is not None
                and registered_inverse(relation.relation_type or "") is not None
            ):
                operation = InvertO2ORelationOperation(
                    operation="invert_o2o_relation",
                    source_object_type=relation.source_object_type,
                    target_object_type=relation.target_object_type,
                    swap_endpoints=False,
                    reason=(
                        "Normalize metadata from the registered unique predicate "
                        "and inverse pair."
                    ),
                )
        elif issue.code in {
            "o2o_source_object_id_incompatible",
            "o2o_target_object_id_incompatible",
            "relation_join_path_required",
        }:
            relation = o2o.get(mapping_id)
            if relation is not None:
                operation = _safe_o2o_endpoint_normalization(
                    schema_context,
                    blueprint,
                    relation,
                    mapping_id,
                    catalog,
                    objects,
                    process_selection,
                )
        elif issue.code == "relation_path_candidate_missing":
            from app.validation.grounded_patches import matching_existing_path

            relation = e2o.get(mapping_id) or o2o.get(mapping_id)
            endpoints = _relation_source_target_tables(
                relation,
                events,
                objects,
            )
            match = matching_existing_path(schema_context, blueprint, issue)
            if match is not None:
                _, existing_join, candidate = match
                operation = AttachJoinPathCandidateOperation(
                    operation="attach_join_path_candidate",
                    relation_mapping_id=mapping_id,
                    path_candidate_id=candidate.evidence_id,
                    join_path=existing_join,
                    reason="Attach exact catalog evidence; preserve the existing join.",
                )
            elif relation is not None and endpoints is not None:
                source_table, target_table = endpoints
                expression = getattr(relation, "object_id_expression", None) or (
                    relation.target_object_id_expression
                )
                required_tables = referenced_expression_tables(expression)
                candidates = [
                    candidate
                    for candidate in catalog.paths_between(
                        source_table,
                        target_table,
                    )
                    if candidate.shortest_path
                    and candidate.automatic_repair_eligible
                    and not candidate.potential_fan_out_risk
                    and required_tables <= set(candidate.path_tables)
                ]
                if len(candidates) == 1:
                    candidate = candidates[0]
                    operation = AttachJoinPathCandidateOperation(
                        operation="attach_join_path_candidate",
                        relation_mapping_id=mapping_id,
                        path_candidate_id=candidate.evidence_id,
                        join_path=_catalog_join_path(candidate, mapping_id),
                        reason=(
                            "Attach the sole shortest, cardinality-safe catalog "
                            "path already materialized by this relation."
                        ),
                    )

        if operation is not None:
            operations.append(operation)
            operations.extend(additional_operations)
            triggering_issue_ids.append(issue.issue_id)

    unique_operations = []
    seen_operation_targets: set[tuple[object, ...]] = set()
    for operation in operations:
        target = _repair_operation_target(operation)
        if target in seen_operation_targets:
            continue
        seen_operation_targets.add(target)
        unique_operations.append(operation)

    return RepairPlan(
        target_artifact="extraction_blueprint",
        reason=(
            "Apply deterministic semantic normalization only where schema evidence "
            "and registered namespaces leave one safe result."
        ),
        triggering_issue_ids=triggering_issue_ids,
        operations=unique_operations,
    )


def _source_key_expression(table_name: str, primary_key: list[str]) -> str:
    from app.domain.source_identity import source_key_expression

    return source_key_expression(table_name, primary_key)


def _repair_operation_target(operation: object) -> tuple[object, ...]:
    name = operation.operation
    if name in {"update_event_id_expression", "update_event_source_identity"}:
        return name, operation.event_type
    if name == "update_e2o_object_role":
        return name, operation.event_type, operation.object_type
    if name in {
        "invert_o2o_relation",
        "update_o2o_relation_semantics",
        "normalize_o2o_endpoints",
    }:
        return name, operation.source_object_type, operation.target_object_type
    if name == "attach_join_path_candidate":
        return name, operation.relation_mapping_id
    return name, repr(operation)


def _e2o_role_key(object_role: str) -> str | None:
    return {
        "primary": "primary",
        "participating": "participant",
        "context": "context",
        "resource": "resource",
        "reference": "reference",
    }.get(object_role)


def _explicit_e2o_role(relation: EventObjectMapping) -> str | None:
    from app.domain.relation_semantics import canonical_e2o_role

    # Preserve a link-specific role before consulting the coarser object role.
    return (
        canonical_e2o_role(relation.role_key)
        or canonical_e2o_role(relation.qualifier)
    )


def _relation_source_target_tables(
    relation: object,
    events: dict[str, EventMapping],
    objects: dict[str, object],
) -> tuple[str, str] | None:
    if isinstance(relation, EventObjectMapping):
        event = events.get(relation.event_type)
        object_mapping = objects.get(relation.object_type)
        if event is not None and object_mapping is not None:
            return event.source_table, object_mapping.source_table
        return None
    if relation is not None and hasattr(relation, "source_object_type"):
        source = objects.get(relation.source_object_type)
        target = objects.get(relation.target_object_type)
        if source is not None and target is not None:
            return source.source_table, target.source_table
    return None


def _catalog_join_path(
    candidate: ForeignKeyPathCandidate,
    mapping_id: str,
) -> JoinPath:
    return JoinPath(
        name=f"repair_{_slug(mapping_id).replace('-', '_')}",
        base_table=candidate.path_tables[0],
        joins=[
            JoinStep(
                table=step.target_table,
                condition=step.condition,
                join_type="inner",
            )
            for step in candidate.steps
        ],
    )


def _safe_o2o_endpoint_normalization(
    schema_context: SchemaContext,
    blueprint: ExtractionBlueprint,
    relation: ObjectObjectMapping,
    mapping_id: str,
    catalog: SchemaEvidenceCatalog,
    objects: dict[str, ObjectMapping],
    process_selection: ProcessSelection | None,
) -> NormalizeO2OEndpointsOperation | None:
    source = objects.get(relation.source_object_type)
    target = objects.get(relation.target_object_type)
    if source is None or target is None:
        return None
    candidates = [
        candidate
        for candidate in catalog.paths_between(
            source.source_table,
            target.source_table,
        )
        if candidate.shortest_path
        and candidate.equal_shortest_path_count == 1
        and not candidate.ambiguous
        and candidate.automatic_repair_eligible
        and not candidate.potential_fan_out_risk
    ]
    if len(candidates) != 1:
        return None
    candidate = candidates[0]
    if relation.relation_source is not None:
        if process_selection is None or not {
            relation.relation_source.source_table,
            source.source_table,
            target.source_table,
        } <= set(process_selection.selected_candidate.relevant_tables):
            return None
        direct_target = explicit_composite_source_row_target(
            schema_context, relation, source, target, candidate, catalog
        )
        if direct_target is None:
            return None
        return NormalizeO2OEndpointsOperation(
            operation="normalize_o2o_endpoints",
            source_object_type=relation.source_object_type,
            target_object_type=relation.target_object_type,
            source_object_id_expression=source.object_id_expression,
            target_object_id_expression=direct_target,
            path_candidate_id=candidate.evidence_id,
            clear_relation_source=True,
            reason=(
                "Retain the complete declared composite source identity and "
                "unique direct FK; replace the incompatible scalar-source "
                "operator with the existing source-row operator without a join."
            ),
        )
    analysis = analyze_o2o_endpoints(
        schema_context,
        relation,
        source,
        target,
    )
    direct_target = analysis.unique_direct_fk_target_expression
    if direct_target is not None and candidate.path_length == 1:
        target_expression = direct_target
        join_path = None
    else:
        target_expression = target.object_id_expression
        join_path = _matching_or_catalog_join_path(
            blueprint,
            candidate,
            mapping_id,
        )
    return NormalizeO2OEndpointsOperation(
        operation="normalize_o2o_endpoints",
        source_object_type=relation.source_object_type,
        target_object_type=relation.target_object_type,
        source_object_id_expression=source.object_id_expression,
        target_object_id_expression=target_expression,
        path_candidate_id=candidate.evidence_id,
        join_path=join_path,
        reason=(
            "Normalize both O2O endpoint identities from their declared object "
            "mappings and the sole shortest non-fan-out FK path."
        ),
    )


def _matching_or_catalog_join_path(
    blueprint: ExtractionBlueprint,
    candidate: ForeignKeyPathCandidate,
    mapping_id: str,
) -> JoinPath:
    catalog_path = _catalog_join_path(candidate, mapping_id)
    for existing in blueprint.join_paths:
        if (
            existing.base_table == catalog_path.base_table
            and existing.joins == catalog_path.joins
        ):
            return existing
    return catalog_path


def execution_guided_blueprint_repair_plan(
    schema_context: SchemaContext,
    process_selection: ProcessSelection,
    blueprint: ExtractionBlueprint,
    issues: list[ValidationIssue],
) -> RepairPlan:
    """Build a conservative additive patch from materialized execution evidence."""
    from app.validation.lifecycle_coverage import (  # Avoid module import cycle.
        BlueprintLifecycleCoverageValidator,
    )

    operations = []
    triggering_issue_ids: list[str] = []
    event_by_type = {
        mapping.event_type: mapping for mapping in blueprint.event_mappings
    }
    object_by_source = {}
    for mapping in blueprint.object_mappings:
        object_by_source.setdefault(mapping.source_table, mapping)
    hint_by_event = {
        hint.event_type: hint
        for hint in process_selection.selected_candidate.event_hints
    }

    for issue in issues:
        if issue.code == "invalid_materialized_timestamp":
            from app.validation.grounded_patches import timestamp_correction_operations

            patches = timestamp_correction_operations(schema_context, blueprint, issue)
            if patches:
                operations.extend(patches)
                triggering_issue_ids.append(issue.issue_id)
            continue
        if issue.code == "duplicate_materialized_object_id":
            operations.append(
                NamespaceObjectIdsOperation(
                    operation="namespace_object_ids",
                    reason=(
                        "Namespace all object types after an observed ID collision; "
                        "retain source keys and all relations."
                    ),
                )
            )
            triggering_issue_ids.append(issue.issue_id)
            continue
        if issue.code == "duplicate_materialized_event_id":
            affected_types = issue.observed.get("affected_types", [])
            if not isinstance(affected_types, list):
                continue
            for event_type in affected_types:
                mapping = event_by_type.get(event_type)
                if mapping is None:
                    continue
                operations.append(
                    UpdateEventIdExpressionOperation(
                        operation="update_event_id_expression",
                        event_type=event_type,
                        event_id_expression=(
                            f"'{_slug(event_type)}-' || "
                            f"CAST({mapping.event_id_expression} AS TEXT)"
                        ),
                        reason=(
                            "Namespace the materialized event ID with its event "
                            "type after an observed cross-mapping collision."
                        ),
                    )
                )
            if affected_types:
                triggering_issue_ids.append(issue.issue_id)
            continue

        if issue.code == "expected_event_type_zero_rows":
            event_type = issue.observed.get("event_type")
            mapping_present = issue.observed.get("blueprint_mapping_present")
            hint = hint_by_event.get(event_type)
            if (
                not isinstance(event_type, str)
                or mapping_present is not False
                or hint is None
            ):
                continue
            table = schema_context.get_table(hint.source_table)
            if not table.primary_key:
                continue
            object_mapping = object_by_source.get(hint.source_table)
            if object_mapping is None:
                continue
            event_mapping = EventMapping(
                event_type=event_type,
                activity_label=event_type,
                source_table=hint.source_table,
                event_id_expression=(
                    f"'{_slug(event_type)}-' || "
                    "CAST(("
                    + _source_key_expression(hint.source_table, table.primary_key)
                    + ") AS TEXT)"
                ),
                event_source_key_expression=_source_key_expression(
                    hint.source_table,
                    table.primary_key,
                ),
                timestamp_expression=(f"{hint.source_table}.{hint.timestamp_column}"),
                where_condition=(
                    f"{hint.source_table}.{hint.timestamp_column} IS NOT NULL"
                ),
            )
            operations.extend(
                [
                    AddEventMappingOperation(
                        operation="add_event_mapping",
                        mapping=event_mapping,
                        reason="Restore selected-candidate timestamp evidence.",
                    ),
                    AddE2OMappingOperation(
                        operation="add_e2o_mapping",
                        mapping=EventObjectMapping(
                            event_type=event_type,
                            object_type=object_mapping.object_type,
                            object_id_expression=(object_mapping.object_id_expression),
                            qualifier="source object",
                            qualifier_kind="object_role",
                            role_namespace_version=(E2O_OBJECT_ROLE_NAMESPACE_VERSION),
                            role_key=(
                                _e2o_role_key(object_mapping.object_role) or "primary"
                            ),
                            qualifier_description=(
                                "Same-source participation restored from "
                                "materialized execution evidence."
                            ),
                        ),
                        reason=(
                            "Every execution-guided event mapping requires an "
                            "explicit same-source E2O relation."
                        ),
                    ),
                ]
            )
            triggering_issue_ids.append(issue.issue_id)
            continue

        if issue.code == "expected_e2o_pair_zero_rows":
            event_type = issue.observed.get("event_type")
            object_type = issue.observed.get("object_type")
            if not isinstance(event_type, str) or not isinstance(object_type, str):
                continue
            lifecycle_issues = (
                BlueprintLifecycleCoverageValidator()
                .validate(
                    schema_context,
                    blueprint,
                    process_selection,
                )
                .issues
            )
            matching = [
                lifecycle_issue
                for lifecycle_issue in lifecycle_issues
                if lifecycle_issue.code == EXPECTED_LIFECYCLE_EVENT_MISSING_CODE
                and lifecycle_issue.observed.get("event_type") == event_type
                and lifecycle_issue.observed.get("object_type") == object_type
                and _reachable_candidate_evidence(lifecycle_issue) is not None
            ]
            if len(matching) != 1:
                continue
            lifecycle_plan = deterministic_safe_lifecycle_e2o_repair_plan(
                blueprint,
                matching,
            )
            if not lifecycle_plan.operations:
                continue
            operations.extend(lifecycle_plan.operations)
            triggering_issue_ids.append(issue.issue_id)

    return RepairPlan(
        target_artifact="extraction_blueprint",
        reason=(
            "Apply only deterministic Blueprint operations supported by complete "
            "materialized execution evidence."
        ),
        triggering_issue_ids=triggering_issue_ids,
        operations=operations,
    )


def validate_component_scope(blueprint, selection):
    from app.validation.explicit_o2o import explicit_relation_source_tables

    scope = set(selection.selected_candidate.relevant_tables)
    tables = {
        m.source_table for m in [*blueprint.object_mappings, *blueprint.event_mappings]
    }
    tables.update(t for path in blueprint.join_paths for t in path.tables)
    tables.update(
        s.source_table for m in blueprint.object_mappings for s in m.reference_sources
    )
    tables.update(explicit_relation_source_tables(blueprint))
    if not tables <= scope:
        raise ValueError("Component repair cannot expand the selected process scope.")


def _qualified_o2o_mapping_key(mapping):
    from app.evidence.signatures import stable_signature

    return (
        mapping.source_object_type, mapping.target_object_type,
        mapping.source_object_id_expression, mapping.target_object_id_expression,
        mapping.join_path, mapping.relation_type or mapping.qualifier,
        stable_signature(getattr(mapping, "relation_source", None)),
        stable_signature(getattr(mapping, "json_relation_source", None)),
    )


def apply_blueprint_repair_plan(
    blueprint: ExtractionBlueprint,
    repair_plan: RepairPlan,
) -> tuple[ExtractionBlueprint, list[BlueprintRepairExpressionChange]]:
    if any(op.operation == "namespace_object_ids" for op in repair_plan.operations):
        updated = blueprint.model_copy(deep=True)
        for mapping in updated.object_mappings:
            mapping.namespace_id = True
        remaining = repair_plan.model_copy(
            update={
                "operations": [
                    op
                    for op in repair_plan.operations
                    if op.operation != "namespace_object_ids"
                ]
            }
        )
        return apply_blueprint_repair_plan(updated, remaining)
    component_patches = [
        op
        for op in repair_plan.operations
        if op.operation == "revise_blueprint_components"
    ]
    if component_patches:
        from app.agents.blueprint_delta import (
            BlueprintDelta,
            BlueprintDraft,
            merge_delta,
        )
        from app.evidence.models import PartialBlueprintProposal
        from app.evidence.signatures import stable_signature

        if len(component_patches) != 1 or any(
            op.operation not in {"revise_blueprint_components", "accept_warning"}
            for op in repair_plan.operations
        ):
            raise ValueError(
                "Use one atomic component patch, not overlapping patch paths."
            )
        patch = component_patches[0]
        signature = stable_signature(blueprint.model_dump(mode="json"))
        if patch.before_signature != signature:
            raise ValueError("Stale Blueprint component patch.")
        data = blueprint.model_dump(mode="python")
        current = BlueprintDraft(
            partial_blueprint_proposal=PartialBlueprintProposal.model_validate(data),
            rationale=patch.reason,
        ).to_envelope(signature)
        delta = BlueprintDelta(
            replacements=patch.replacements,
            additions=patch.additions,
            removals=patch.removals,
            evidence_ids=patch.evidence_ids,
            finalize=True,
            rationale=patch.reason,
        )
        result = merge_delta(current, delta, signature).executable_blueprint
        return result, []
    field_patches = [
        op for op in repair_plan.operations if op.operation == "update_event_fields"
    ]
    if field_patches:
        from app.evidence.signatures import stable_signature

        data = blueprint.model_dump(mode="json")
        touched = set()
        for patch in field_patches:
            if patch.event_type in touched:
                raise ValueError(
                    "Multiple field patches for the same event are not allowed."
                )
            touched.add(patch.event_type)
            mapping = next(
                (
                    m
                    for m in data["event_mappings"]
                    if m["event_type"] == patch.event_type
                ),
                None,
            )
            if mapping is None or stable_signature(mapping) != patch.before_signature:
                raise ValueError("Stale or unknown event mapping patch.")
            mapping.update(patch.changes)
        updated = ExtractionBlueprint.model_validate(data)
        remaining = repair_plan.model_copy(
            update={
                "operations": [
                    op
                    for op in repair_plan.operations
                    if op.operation != "update_event_fields"
                ]
            }
        )
        return apply_blueprint_repair_plan(updated, remaining)
    replacement_by_event_type: dict[str, str] = {}
    event_types = {mapping.event_type for mapping in blueprint.event_mappings}
    join_paths_by_name = {path.name: path for path in blueprint.join_paths}
    event_to_object_keys = {
        (
            mapping.event_type,
            mapping.object_type,
            mapping.object_id_expression,
            mapping.join_path,
        )
        for mapping in blueprint.event_to_object_mappings
    }
    object_to_object_keys = {
        _qualified_o2o_mapping_key(mapping)
        for mapping in blueprint.object_to_object_mappings
    }
    added_join_paths = []
    added_event_mappings = []
    added_event_to_object_mappings = []
    added_object_to_object_mappings = []
    added_attribute_mappings = []
    added_assumptions = []
    source_identity_by_event_type: dict[str, str] = {}
    role_updates: dict[tuple[str, str], object] = {}
    attached_paths: dict[str, object] = {}
    endpoint_updates: dict[tuple[str, str], NormalizeO2OEndpointsOperation] = {}
    o2o_inversions: dict[tuple[str, str], object] = {}
    o2o_semantic_updates: dict[
        tuple[str, str], UpdateO2ORelationSemanticsOperation
    ] = {}
    o2o_pair_counts = Counter(
        (mapping.source_object_type, mapping.target_object_type)
        for mapping in blueprint.object_to_object_mappings
    )
    e2o_pair_counts = Counter(
        (mapping.event_type, mapping.object_type)
        for mapping in blueprint.event_to_object_mappings
    )
    attribute_moves: dict[tuple[str, str, str], object] = {}
    removed_e2o_pairs: set[tuple[str, str]] = set()
    for operation in repair_plan.operations:
        if operation.operation in {
            "normalize_o2o_endpoints", "invert_o2o_relation",
            "update_o2o_relation_semantics",
        } and o2o_pair_counts[
            (operation.source_object_type, operation.target_object_type)
        ] > 1:
            raise ValueError(
                "O2O type pair has multiple qualified mappings; use an exact "
                "revise_blueprint_components patch to preserve individual field roles."
            )
        if operation.operation == "attach_join_path_candidate" and any(
            count > 1
            and operation.relation_mapping_id == f"o2o:{source}:{target}"
            for (source, target), count in o2o_pair_counts.items()
        ):
            raise ValueError(
                "O2O path attachment addresses an ambiguous type pair; use an "
                "exact revise_blueprint_components patch."
            )
        if operation.operation == "attach_join_path_candidate" and any(
            count > 1
            and operation.relation_mapping_id == f"e2o:{event}:{obj}"
            for (event, obj), count in e2o_pair_counts.items()
        ):
            raise ValueError(
                "E2O path attachment addresses an ambiguous type pair; use an "
                "exact revise_blueprint_components patch."
            )
        if operation.operation == "add_attribute_mapping":
            key = (
                operation.mapping.target_scope,
                operation.mapping.target_type,
                operation.mapping.attribute_name,
            )
            if any(
                (m.target_scope, m.target_type, m.attribute_name) == key
                for m in [*blueprint.attribute_mappings, *added_attribute_mappings]
            ):
                raise ValueError(
                    "Attribute already exists; additive repair cannot replace it."
                )
            added_attribute_mappings.append(operation.mapping)
            continue
        if operation.operation == "add_event_mapping":
            if operation.mapping.event_type not in event_types:
                event_types.add(operation.mapping.event_type)
                added_event_mappings.append(operation.mapping)
            continue
        if operation.operation == "update_event_id_expression":
            replacement_by_event_type[operation.event_type] = (
                operation.event_id_expression
            )
            continue
        if operation.operation == "update_event_source_identity":
            source_identity_by_event_type[operation.event_type] = (
                operation.event_source_key_expression
            )
            continue
        if operation.operation == "add_join_path":
            if operation.join_path.name not in join_paths_by_name:
                join_paths_by_name[operation.join_path.name] = operation.join_path
                added_join_paths.append(operation.join_path)
            continue
        if operation.operation == "attach_join_path_candidate":
            existing = join_paths_by_name.get(operation.join_path.name)
            if existing is not None and existing != operation.join_path:
                raise ValueError(
                    "Join-path candidate attachment conflicts with existing path "
                    f"'{operation.join_path.name}'."
                )
            if existing is None:
                join_paths_by_name[operation.join_path.name] = operation.join_path
                added_join_paths.append(operation.join_path)
            if operation.relation_mapping_id in attached_paths:
                raise ValueError(
                    "Repair plan attaches multiple path candidates to relation "
                    f"'{operation.relation_mapping_id}'."
                )
            attached_paths[operation.relation_mapping_id] = operation
            continue
        if operation.operation == "normalize_o2o_endpoints":
            key = (operation.source_object_type, operation.target_object_type)
            if key in endpoint_updates:
                raise ValueError(f"Repair plan normalizes O2O endpoints {key!r} twice.")
            if operation.join_path is not None:
                existing = join_paths_by_name.get(operation.join_path.name)
                if existing is not None and existing != operation.join_path:
                    raise ValueError(
                        "O2O endpoint normalization conflicts with existing join "
                        f"path '{operation.join_path.name}'."
                    )
                if existing is None:
                    join_paths_by_name[operation.join_path.name] = operation.join_path
                    added_join_paths.append(operation.join_path)
            endpoint_updates[key] = operation
            continue
        if operation.operation == "update_e2o_object_role":
            role_key = normalize_relation_key(operation.role_key)
            if role_key not in E2O_OBJECT_ROLE_KEYS:
                raise ValueError(f"Unknown E2O object-role key: {operation.role_key}.")
            key = (operation.event_type, operation.object_type)
            if key in role_updates:
                raise ValueError(f"Repair plan updates E2O role {key!r} twice.")
            role_updates[key] = operation
            continue
        if operation.operation == "invert_o2o_relation":
            key = (operation.source_object_type, operation.target_object_type)
            if key in o2o_inversions:
                raise ValueError(f"Repair plan inverts O2O relation {key!r} twice.")
            o2o_inversions[key] = operation
            continue
        if operation.operation == "update_o2o_relation_semantics":
            key = (operation.source_object_type, operation.target_object_type)
            if key in o2o_semantic_updates:
                raise ValueError(f"Repair plan updates O2O semantics {key!r} twice.")
            o2o_semantic_updates[key] = operation
            continue
        if operation.operation == "move_attribute_scope":
            key = (
                operation.source_scope,
                operation.source_target_type,
                operation.attribute_name,
            )
            if key in attribute_moves:
                raise ValueError(f"Repair plan moves attribute {key!r} twice.")
            target_types = (
                event_types
                if operation.target_scope == "event"
                else {mapping.object_type for mapping in blueprint.object_mappings}
            )
            if operation.target_type not in target_types:
                raise ValueError(
                    "Attribute-scope repair references unknown target "
                    f"'{operation.target_scope}:{operation.target_type}'."
                )
            attribute_moves[key] = operation
            continue
        if operation.operation == "add_e2o_mapping":
            key = (
                operation.mapping.event_type,
                operation.mapping.object_type,
                operation.mapping.object_id_expression,
                operation.mapping.join_path,
            )
            if key not in event_to_object_keys:
                event_to_object_keys.add(key)
                added_event_to_object_mappings.append(operation.mapping)
            continue
        if operation.operation == "remove_e2o_mapping":
            key = (operation.event_type, operation.object_type)
            if key in removed_e2o_pairs:
                raise ValueError(f"Repair plan removes E2O relation {key!r} twice.")
            removed_e2o_pairs.add(key)
            continue
        if operation.operation == "add_o2o_mapping":
            key = _qualified_o2o_mapping_key(operation.mapping)
            if key not in object_to_object_keys:
                object_to_object_keys.add(key)
                added_object_to_object_mappings.append(operation.mapping)
            continue
        if operation.operation == "add_assumption":
            if operation.assumption not in blueprint.assumptions:
                added_assumptions.append(operation.assumption)
            continue
        if operation.operation == "accept_warning":
            continue
        raise ValueError(
            f"Unsupported blueprint repair operation: {operation.operation}."
        )

    expression_changes: list[BlueprintRepairExpressionChange] = []
    repaired_event_mappings = []
    for mapping in blueprint.event_mappings:
        replacement = replacement_by_event_type.get(mapping.event_type)
        source_identity = source_identity_by_event_type.get(mapping.event_type)
        if replacement is None and source_identity is None:
            repaired_event_mappings.append(mapping)
            continue
        if replacement is not None:
            expression_changes.append(
                BlueprintRepairExpressionChange(
                    event_type=mapping.event_type,
                    before_expression=mapping.event_id_expression,
                    after_expression=replacement,
                )
            )
        repaired_event_mappings.append(
            mapping.model_copy(
                update={
                    **(
                        {"event_id_expression": replacement}
                        if replacement is not None
                        else {}
                    ),
                    **(
                        {"event_source_key_expression": source_identity}
                        if source_identity is not None
                        else {}
                    ),
                }
            )
        )

    unknown_event_types = (
        set(replacement_by_event_type) | set(source_identity_by_event_type)
    ) - {mapping.event_type for mapping in blueprint.event_mappings}
    if unknown_event_types:
        unknown = ", ".join(sorted(unknown_event_types))
        raise ValueError(f"Repair plan references unknown event type(s): {unknown}.")

    repaired_e2o = []
    matched_role_updates: set[tuple[str, str]] = set()
    matched_removals: set[tuple[str, str]] = set()
    matched_attachments: set[str] = set()
    for mapping in blueprint.event_to_object_mappings:
        pair = (mapping.event_type, mapping.object_type)
        if pair in removed_e2o_pairs:
            matched_removals.add(pair)
            continue
        update: dict[str, object] = {}
        role_operation = role_updates.get(pair)
        if role_operation is not None:
            matched_role_updates.add(pair)
            update.update(
                {
                    "qualifier": role_operation.role_key,
                    "qualifier_kind": "object_role",
                    "role_namespace_version": E2O_OBJECT_ROLE_NAMESPACE_VERSION,
                    "role_key": normalize_relation_key(role_operation.role_key),
                    "qualifier_description": (role_operation.qualifier_description),
                }
            )
        mapping_id = f"e2o:{mapping.event_type}:{mapping.object_type}"
        path_operation = attached_paths.get(mapping_id)
        if path_operation is not None:
            matched_attachments.add(mapping_id)
            update.update(
                {
                    "join_path": path_operation.join_path.name,
                    "path_candidate_id": path_operation.path_candidate_id,
                }
            )
        repaired_e2o.append(mapping.model_copy(update=update) if update else mapping)

    missing_roles = set(role_updates) - matched_role_updates
    missing_removals = removed_e2o_pairs - matched_removals
    missing_e2o_attachments = {
        mapping_id for mapping_id in attached_paths if mapping_id.startswith("e2o:")
    } - matched_attachments
    missing_e2o = missing_roles | missing_removals
    if missing_e2o or missing_e2o_attachments:
        missing = ", ".join(
            [
                *(repr(key) for key in sorted(missing_e2o)),
                *sorted(missing_e2o_attachments),
            ]
        )
        raise ValueError(f"Repair plan references unknown E2O mapping(s): {missing}.")

    repaired_o2o = []
    matched_inversions: set[tuple[str, str]] = set()
    matched_semantic_updates: set[tuple[str, str]] = set()
    matched_endpoint_updates: set[tuple[str, str]] = set()
    for mapping in blueprint.object_to_object_mappings:
        key = (mapping.source_object_type, mapping.target_object_type)
        update: dict[str, object] = {}
        inversion = o2o_inversions.get(key)
        semantic_update = o2o_semantic_updates.get(key)
        endpoint_update = endpoint_updates.get(key)
        if endpoint_update is not None:
            matched_endpoint_updates.add(key)
            if inversion is not None and inversion.swap_endpoints:
                raise ValueError(
                    f"Repair plan both swaps and normalizes O2O endpoints {key!r}."
                )
            update.update(
                {
                    "source_object_id_expression": (
                        endpoint_update.source_object_id_expression
                    ),
                    "target_object_id_expression": (
                        endpoint_update.target_object_id_expression
                    ),
                    "join_path": (
                        endpoint_update.join_path.name
                        if endpoint_update.join_path is not None
                        else None
                    ),
                    "path_candidate_id": endpoint_update.path_candidate_id,
                }
            )
            if endpoint_update.clear_relation_source:
                update["relation_source"] = None
        if inversion is not None and semantic_update is not None:
            raise ValueError(
                f"Repair plan both inverts and rewrites O2O relation {key!r}."
            )
        if semantic_update is not None:
            matched_semantic_updates.add(key)
            update.update(
                {
                    "qualifier": semantic_update.relation_type,
                    "predicate_namespace_version": (
                        semantic_update.predicate_namespace_version
                    ),
                    "relation_type": semantic_update.relation_type,
                    "inverse_relation_type": semantic_update.inverse_relation_type,
                    "canonical_direction": semantic_update.canonical_direction,
                    "relation_description": semantic_update.relation_description,
                }
            )
        if inversion is not None:
            relation_type = normalize_relation_key(mapping.relation_type or "")
            inverse = registered_inverse(relation_type)
            if inverse is None:
                raise ValueError(
                    f"O2O predicate '{mapping.relation_type}' has no registered "
                    "inverse."
                )
            matched_inversions.add(key)
            if inversion.swap_endpoints:
                update.update(
                    {
                        "source_object_type": mapping.target_object_type,
                        "target_object_type": mapping.source_object_type,
                        "source_object_id_expression": (
                            mapping.target_object_id_expression
                        ),
                        "target_object_id_expression": (
                            mapping.source_object_id_expression
                        ),
                        "relation_type": inverse,
                        "inverse_relation_type": relation_type,
                        "canonical_direction": (canonical_predicate_direction(inverse)),
                    }
                )
            else:
                update.update(
                    {
                        "relation_type": relation_type,
                        "inverse_relation_type": inverse,
                        "canonical_direction": (
                            canonical_predicate_direction(relation_type)
                        ),
                    }
                )
            update["predicate_namespace_version"] = O2O_PREDICATE_NAMESPACE_VERSION
        mapping_id = f"o2o:{mapping.source_object_type}:{mapping.target_object_type}"
        path_operation = attached_paths.get(mapping_id)
        if path_operation is not None:
            matched_attachments.add(mapping_id)
            update.update(
                {
                    "join_path": path_operation.join_path.name,
                    "path_candidate_id": path_operation.path_candidate_id,
                }
            )
        repaired_o2o.append(mapping.model_copy(update=update) if update else mapping)
    missing_inversions = set(o2o_inversions) - matched_inversions
    missing_semantic_updates = set(o2o_semantic_updates) - matched_semantic_updates
    missing_endpoint_updates = set(endpoint_updates) - matched_endpoint_updates
    missing_o2o_attachments = {
        mapping_id for mapping_id in attached_paths if mapping_id.startswith("o2o:")
    } - matched_attachments
    if (
        missing_inversions
        or missing_semantic_updates
        or missing_endpoint_updates
        or missing_o2o_attachments
    ):
        missing = ", ".join(
            [
                *(repr(key) for key in sorted(missing_inversions)),
                *(repr(key) for key in sorted(missing_semantic_updates)),
                *(repr(key) for key in sorted(missing_endpoint_updates)),
                *sorted(missing_o2o_attachments),
            ]
        )
        raise ValueError(f"Repair plan references unknown O2O mapping(s): {missing}.")

    repaired_attributes: list[AttributeMapping] = []
    matched_attribute_moves: set[tuple[str, str, str]] = set()
    for mapping in blueprint.attribute_mappings:
        key = (mapping.target_scope, mapping.target_type, mapping.attribute_name)
        operation = attribute_moves.get(key)
        if operation is None:
            repaired_attributes.append(mapping)
            continue
        matched_attribute_moves.add(key)
        repaired_attributes.append(
            mapping.model_copy(
                update={
                    "target_scope": operation.target_scope,
                    "target_type": operation.target_type,
                    "semantic_role": operation.semantic_role,
                    "temporal_behavior": operation.temporal_behavior,
                    "scope_rationale": operation.scope_rationale,
                    "evidence_references": operation.evidence_references,
                }
            )
        )
    missing_attributes = set(attribute_moves) - matched_attribute_moves
    if missing_attributes:
        missing = ", ".join(repr(key) for key in sorted(missing_attributes))
        raise ValueError(
            f"Repair plan references unknown attribute mapping(s): {missing}."
        )

    return (
        blueprint.model_copy(
            update={
                "event_mappings": [
                    *repaired_event_mappings,
                    *added_event_mappings,
                ],
                "event_to_object_mappings": [
                    *repaired_e2o,
                    *added_event_to_object_mappings,
                ],
                "object_to_object_mappings": [
                    *repaired_o2o,
                    *added_object_to_object_mappings,
                ],
                "attribute_mappings": [*repaired_attributes, *added_attribute_mappings],
                "join_paths": [*blueprint.join_paths, *added_join_paths],
                "assumptions": [*blueprint.assumptions, *added_assumptions],
            }
        ),
        expression_changes,
    )


def _first_duplicate_event_id_issue(
    issues: list[ValidationIssue],
) -> ValidationIssue | None:
    for issue in issues:
        if issue.code == DUPLICATE_EVENT_ID_EXPRESSION_CODE:
            return issue
    return None


def _context_object_e2o_issues(
    issues: list[ValidationIssue],
) -> list[ValidationIssue]:
    return [
        issue
        for issue in issues
        if issue.code == CONTEXT_OBJECT_LOW_E2O_CODE
        or issue.issue_id.startswith(CONTEXT_OBJECT_LOW_E2O_PREFIX)
    ]


def _context_object_type(issue: ValidationIssue) -> str | None:
    if issue.affected_object_types:
        return issue.affected_object_types[0]
    if issue.location and issue.location.startswith("event_to_object_mappings:"):
        return issue.location.split(":", maxsplit=1)[1]
    return None


def _reachable_candidate_evidence(
    issue: ValidationIssue,
) -> dict[str, object] | None:
    for evidence in issue.evidence:
        value = evidence.value
        if isinstance(value, dict) and "event_type" in value and "object_type" in value:
            return value
    return None


def _affected_event_types(issue: ValidationIssue) -> set[str]:
    event_types = {
        mapping_id.removeprefix("event_mapping:")
        for mapping_id in issue.affected_mapping_ids
        if mapping_id.startswith("event_mapping:")
    }
    if event_types:
        return event_types

    # Fallback for older issue payloads: infer names from the location/message only
    # when the validator did not provide explicit affected mapping IDs.
    return set(
        re.findall(
            r"\b[A-Z][A-Za-z]+(?: [A-Z][A-Za-z]+)+\b",
            issue.message,
        )
    )


def _prefixed_event_id_expression(event_type: str, expression: str) -> str:
    prefix = _event_type_prefix(event_type)
    match = STRING_PREFIX_EXPRESSION.match(expression)
    if match:
        return f"'{prefix}-' || {match.group('suffix').strip()}"
    return f"'{prefix}-' || CAST({expression} AS TEXT)"


def _event_type_prefix(event_type: str) -> str:
    prefix = re.sub(r"[^A-Za-z0-9]+", "_", event_type.upper()).strip("_")
    return prefix or "EVENT"


def _join_path_name_for_steps(
    blueprint: ExtractionBlueprint,
    existing_join_paths: dict[str, JoinPath],
    planned_join_paths: dict[tuple[str, str, tuple[_PathStep, ...]], str],
    base_table: str,
    target_table: str,
    path_steps: tuple[_PathStep, ...],
    operations: list[object],
) -> str | None:
    if not path_steps:
        return None

    for join_path in blueprint.join_paths:
        if _same_join_path(join_path, base_table, path_steps):
            return join_path.name

    key = (base_table, target_table, path_steps)
    planned_name = planned_join_paths.get(key)
    if planned_name is not None:
        return planned_name

    name = _unique_join_path_name(
        existing_join_paths,
        f"{base_table}_to_{target_table}",
    )
    join_path = JoinPath(
        name=name,
        base_table=base_table,
        joins=[
            JoinStep(table=step.table, condition=step.condition, join_type="inner")
            for step in path_steps
        ],
    )
    existing_join_paths[name] = join_path
    planned_join_paths[key] = name
    operations.append(
        AddJoinPathOperation(
            operation="add_join_path",
            join_path=join_path,
            reason=("Schema-grounded path for context-object event-to-object repair."),
        )
    )
    return name


def _same_join_path(
    join_path: JoinPath,
    base_table: str,
    path_steps: tuple[_PathStep, ...],
) -> bool:
    return (
        join_path.base_table == base_table
        and len(join_path.joins) == len(path_steps)
        and all(
            join.table == step.table and join.condition == step.condition
            for join, step in zip(join_path.joins, path_steps, strict=True)
        )
    )


def _unique_join_path_name(
    existing_join_paths: dict[str, JoinPath],
    base_name: str,
) -> str:
    name = base_name
    suffix = 2
    while name in existing_join_paths:
        name = f"{base_name}_{suffix}"
        suffix += 1
    return name


def _find_join_path(
    evidence_catalog: SchemaEvidenceCatalog,
    source_table: str,
    target_table: str,
) -> tuple[tuple[_PathStep, ...], str | None] | None:
    if source_table == target_table:
        return (), None
    candidates = [
        candidate
        for candidate in evidence_catalog.paths_between(source_table, target_table)
        if candidate.shortest_path
        and candidate.automatic_repair_eligible
        and not candidate.potential_fan_out_risk
    ]
    if len(candidates) != 1:
        return None
    selected = candidates[0]
    return (
        tuple(
            _PathStep(table=step.target_table, condition=step.condition)
            for step in selected.steps
        ),
        selected.evidence_id,
    )


def _context_qualifier(object_type: str) -> str:
    return f"{object_type.lower()} context"


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-") or "unnamed"
