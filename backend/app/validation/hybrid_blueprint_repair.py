from __future__ import annotations

import re
from dataclasses import dataclass

from app.domain.models import (
    EventMapping,
    EventObjectMapping,
    ExtractionBlueprint,
    ForeignKeyPathCandidate,
    JoinPath,
    ProcessSelection,
    RepairPlan,
    SchemaContext,
    ValidationIssue,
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
from app.validation.blueprint_repair import apply_blueprint_repair_plan
from app.validation.o2o_endpoints import (
    analyze_o2o_endpoints,
    direct_fk_target_expression_for_candidate,
    explicit_composite_source_row_target,
    expressions_equivalent,
)
from app.validation.schema_evidence import build_schema_evidence_catalog
from app.validation.validators import BlueprintConsistencyValidator

COLUMN_REFERENCE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)\b")
ALLOWED_HYBRID_OPERATIONS = {
    "revise_blueprint_components",
    "add_event_mapping",
    "add_join_path",
    "attach_join_path_candidate",
    "normalize_o2o_endpoints",
    "update_e2o_object_role",
    "invert_o2o_relation",
    "update_o2o_relation_semantics",
    "move_attribute_scope",
    "add_e2o_mapping",
    "remove_e2o_mapping",
    "add_assumption",
    "add_attribute_mapping",
    "add_o2o_mapping",
    "accept_warning",
}
SUPPORTED_HYBRID_ISSUES = {
    "semantic_interpretation_invalid",
    "json_o2o_neutral_contract_invalid",
    "semantic_event_unaccounted",
    "semantic_table_unaccounted",
    "semantic_reference_unaccounted",
    "candidate_object_missing_in_blueprint",
    "json_reference_contract_invalid",
    "activity_discriminator_unused",
    "activity_abstraction_undocumented",
    "activity_abstraction_invalid",
    "recording_time_as_business_event",
    "value_expression_join_unresolved",
    "sql_preview_compilation_error",
    "source_time_contract_conflict",
    "primary_object_reachable_e2o_missing",
    "semantic_attribute_unaccounted",
    "semantic_relation_unaccounted",
    "candidate_event_missing_in_blueprint",
    "reachable_context_e2o_missing",
    "expected_lifecycle_event_missing",
    "lifecycle_object_without_events",
    "attribute_scope_suspicious",
    "attribute_scope_rationale_missing",
    "attribute_temporal_behavior_unresolved",
    "e2o_relation_potentially_overbroad",
    "o2o_predicate_generic",
    "o2o_source_object_id_incompatible",
    "o2o_target_object_id_incompatible",
    "relation_join_path_required",
    "relation_path_candidate_endpoint_mismatch",
}


@dataclass(frozen=True)
class HybridBlueprintRepairApplication:
    repaired_blueprint: ExtractionBlueprint
    changes_made: list[str]


def validate_and_apply_hybrid_blueprint_plan(
    schema_context: SchemaContext,
    process_selection: ProcessSelection,
    blueprint: ExtractionBlueprint,
    issues: list[ValidationIssue],
    plan: RepairPlan,
) -> HybridBlueprintRepairApplication:
    if plan.target_artifact != "extraction_blueprint":
        raise ValueError(
            "Hybrid Blueprint repair plan must target extraction_blueprint."
        )
    issue_by_id = {
        issue.issue_id: issue
        for issue in issues
        if issue.code in SUPPORTED_HYBRID_ISSUES
    }
    if set(plan.triggering_issue_ids) != set(issue_by_id):
        raise ValueError(
            "Hybrid Blueprint repair plan must address exactly the supplied "
            "supported issue IDs."
        )
    unsupported_operations = {
        operation.operation
        for operation in plan.operations
        if operation.operation not in ALLOWED_HYBRID_OPERATIONS
    }
    if unsupported_operations:
        names = ", ".join(sorted(unsupported_operations))
        raise ValueError(f"Unsupported hybrid Blueprint operation(s): {names}.")

    accepted_issue_ids = {
        operation.issue_id
        for operation in plan.operations
        if operation.operation == "accept_warning"
    }
    unknown_accepted = accepted_issue_ids - set(issue_by_id)
    if unknown_accepted:
        unknown = ", ".join(sorted(unknown_accepted))
        raise ValueError(f"Repair plan accepts unknown warning(s): {unknown}.")

    _validate_catalog_e2o_path_repairs(
        schema_context, process_selection, blueprint, issues, plan
    )

    if any(op.operation == "revise_blueprint_components" for op in plan.operations):
        return _apply_component_repair(
            schema_context, process_selection, blueprint, plan, issues
        )

    added_events = [
        operation.mapping
        for operation in plan.operations
        if operation.operation == "add_event_mapping"
    ]
    added_e2o = [
        operation.mapping
        for operation in plan.operations
        if operation.operation == "add_e2o_mapping"
    ]
    _validate_added_events(
        schema_context,
        process_selection,
        blueprint,
        added_events,
    )
    _validate_e2o_evidence(
        blueprint,
        added_events,
        added_e2o,
        issues,
    )
    _validate_issue_coverage(
        issues,
        added_events,
        added_e2o,
        accepted_issue_ids,
        plan,
    )
    _validate_o2o_semantic_updates(blueprint, issues, plan)
    _validate_o2o_endpoint_updates(
        schema_context, process_selection, blueprint, issues, plan
    )
    _validate_destructive_operations(issues, plan)

    repaired, _expression_changes = apply_blueprint_repair_plan(blueprint, plan)
    if any(i.code == "relation_path_candidate_endpoint_mismatch" for i in issues):
        from app.validation.blueprint_repair import validate_component_scope

        validate_component_scope(repaired, process_selection)
    from app.validation.expression_joins import qualified_references
    from app.validation.semantic_coverage import source_coverage

    eligible = [
        item
        for issue in issues
        if issue.code
        in {"semantic_attribute_unaccounted", "semantic_relation_unaccounted"}
        for item in issue.observed.get("items", [])
    ]
    for operation in plan.operations:
        if operation.operation == "add_attribute_mapping":
            referenced = {
                t + "." + c
                for t, c in qualified_references(operation.mapping.source_expression)
            }
            allowed = {
                item["source"] for item in eligible if item["kind"] == "attribute"
            }
            if not referenced or not referenced <= allowed:
                raise ValueError(
                    "Added attribute must reference only supplied coverage items."
                )
        elif operation.operation == "add_o2o_mapping":
            objects = {m.object_type: m.source_table for m in blueprint.object_mappings}
            mapping = operation.mapping
            pair = (
                objects.get(mapping.source_object_type),
                objects.get(mapping.target_object_type),
            )
            allowed = {
                (i["source_table"], i["target_table"])
                for i in eligible
                if i["kind"] == "relation"
            }
            if pair not in allowed and pair[::-1] not in allowed:
                raise ValueError(
                    "Added relation is outside supplied coverage findings."
                )
    before_coverage = source_coverage(schema_context, blueprint, process_selection)
    after_coverage = source_coverage(schema_context, repaired, process_selection)
    before_mapped = {
        i["item_id"] for i in before_coverage["items"] if i["status"] == "mapped"
    }
    after_mapped = {
        i["item_id"] for i in after_coverage["items"] if i["status"] == "mapped"
    }
    eligible_items = {
        i["item_id"]
        for issue in issues
        if issue.code
        in {"semantic_attribute_unaccounted", "semantic_relation_unaccounted"}
        for i in issue.observed.get("items", [])
    }
    if any(
        op.operation in {"add_attribute_mapping", "add_o2o_mapping"}
        for op in plan.operations
    ):
        if not eligible_items or not ((after_mapped - before_mapped) & eligible_items):
            raise ValueError("Additive coverage repair must map a supplied finding.")
        if not before_mapped <= after_mapped:
            raise ValueError("Coverage repair must preserve existing mappings.")
    validator = BlueprintConsistencyValidator()
    blocking_before = {
        issue.issue_id
        for issue in validator.validate(schema_context, blueprint)
        if issue.blocking
    }
    validation_issues = validator.validate(
        schema_context,
        repaired,
    )
    path_trigger_ids = {
        issue.issue_id for issue in issues
        if issue.code == "relation_path_candidate_endpoint_mismatch"
    }
    if any(issue.blocking and issue.issue_id in path_trigger_ids
           for issue in validation_issues):
        raise ValueError(
            "E2O path attachment did not resolve its endpoint mismatch."
        )
    blocking = [
        issue
        for issue in validation_issues
        if issue.blocking and issue.issue_id not in blocking_before
    ]
    if blocking:
        codes = ", ".join(sorted({issue.code for issue in blocking}))
        raise ValueError(
            f"Hybrid Blueprint repair plan failed deterministic validation: {codes}."
        )
    return HybridBlueprintRepairApplication(
        repaired_blueprint=repaired,
        changes_made=[
            f"operation: {operation.operation}" for operation in plan.operations
        ],
    )


def _validate_catalog_e2o_path_repairs(schema, selection, blueprint, issues, plan):
    from app.validation.grounded_patches import (
        e2o_endpoint_repair_candidates,
        join_matches_candidate,
    )

    path_issues = [i for i in issues
                   if i.code == "relation_path_candidate_endpoint_mismatch"]
    if not path_issues:
        return
    eligible = {}
    for issue in path_issues:
        match = e2o_endpoint_repair_candidates(schema, blueprint, issue)
        if match is None:
            raise ValueError(
                "E2O endpoint mismatch lacks an existing declared identity binding."
            )
        eligible[issue.affected_mapping_ids[0]] = match[1]
    if (len(plan.operations) == 1
        and plan.operations[0].operation == "revise_blueprint_components"):
        _validate_catalog_e2o_component_repair(
            schema, selection, blueprint, path_issues, plan, eligible,
        )
        return
    from app.validation.endpoint_extension import exact_endpoint_extension

    if any(
        exact_endpoint_extension(schema, blueprint, i) is not None for i in path_issues
    ):
        raise ValueError(
            "Exact endpoint extensions require their fully bound atomic component form."
        )
    if any(op.operation != "attach_join_path_candidate" for op in plan.operations):
        raise ValueError(
            "E2O endpoint path repair permits only catalog path attachment."
        )
    scope = set(selection.selected_candidate.relevant_tables)
    for operation in plan.operations:
        candidates = eligible.get(operation.relation_mapping_id, ())
        selected = next((p for p in candidates
                         if p.evidence_id == operation.path_candidate_id), None)
        if (selected is None or operation.join_path.tables != selected.path_tables
            or not join_matches_candidate(operation.join_path, selected)
            or any(step.join_type not in {None, "inner"}
                   for step in operation.join_path.joins)):
            raise ValueError(
                "Path attachment must preserve the exact catalog identity binding."
            )
        if not set(selected.path_tables) <= scope:
            raise ValueError(
                "E2O path attachment cannot expand the selected process scope."
            )


def _validate_catalog_e2o_component_repair(
    schema, selection, blueprint, path_issues, plan, eligible,
):
    """Admit the exact catalog correction in atomic component-patch form.

    The previous source identity is already certified by the candidate helper.
    An endpoint expression may retain that equivalent FK field or use the
    existing object's exact canonical identity. No new relation, event, object,
    row filter or business-role change is admitted by this technical permission.
    """
    from app.validation.blueprint_repair import validate_component_scope
    from app.validation.endpoint_extension import exact_endpoint_extension
    from app.validation.grounded_patches import join_matches_candidate
    extensions = {
        issue.affected_mapping_ids[0]: proof
        for issue in path_issues
        if (proof := exact_endpoint_extension(schema, blueprint, issue)) is not None
    }
    patch = plan.operations[0]
    if (patch.removals or plan.assumptions_added or plan.warnings_accepted
        or any(addition.kind != "join" for addition in patch.additions)):
        raise ValueError("Catalog E2O correction cannot remove or add unrelated facts.")
    if any(not change.component_key.startswith(("e2o:", "join:"))
           for change in patch.replacements):
        raise ValueError("Catalog E2O correction changes only its relation and joins.")
    repaired, _ = apply_blueprint_repair_plan(blueprint, plan)
    before = blueprint.model_dump(mode="json")
    after = repaired.model_dump(mode="json")
    if any(after[key] != value for key, value in before.items()
           if key not in {"join_paths", "event_to_object_mappings"}):
        raise ValueError("Catalog E2O correction must preserve all other components.")
    if len(repaired.event_to_object_mappings) != len(
        blueprint.event_to_object_mappings
    ):
        raise ValueError("Catalog E2O correction cannot add or remove relations.")
    joins = {join.name: join for join in repaired.join_paths}
    old_joins = {join.name: join for join in blueprint.join_paths}
    if (len(joins) != len(repaired.join_paths)
        or len(old_joins) != len(blueprint.join_paths)
        or not old_joins.keys() <= joins.keys()):
        raise ValueError("Catalog E2O correction requires unique retained join names.")
    changed_ids, permitted_joins = set(), set()
    allowed_fields = {
        "object_id_expression", "join_path", "path_candidate_id",
        "qualifier_description",
    }
    scope = set(selection.selected_candidate.relevant_tables)
    for old, new in zip(
        blueprint.event_to_object_mappings, repaired.event_to_object_mappings,
        strict=True,
    ):
        if old == new:
            continue
        key = f"e2o:{old.event_type}:{old.object_type}"
        if key not in eligible or any(
            getattr(old, field) != getattr(new, field)
            for field in type(old).model_fields if field not in allowed_fields
        ):
            raise ValueError(
                "Catalog E2O correction must preserve types and qualifiers."
            )
        objects = [m for m in blueprint.object_mappings
                   if m.object_type == old.object_type]
        if len(objects) != 1 or not any(
            expressions_equivalent(new.object_id_expression, expression)
            for expression in (
                old.object_id_expression, objects[0].object_id_expression,
            )
        ):
            raise ValueError(
                "Catalog E2O correction requires the bound object identity."
            )
        selected = next((candidate for candidate in eligible[key]
                         if candidate.evidence_id == new.path_candidate_id), None)
        join = joins.get(new.join_path)
        if (selected is None or join is None
            or new.path_candidate_id not in patch.evidence_ids
            or join.tables != selected.path_tables
            or not join_matches_candidate(join, selected)):
            raise ValueError(
                "Catalog E2O correction requires its exact cited inner path."
            )
        extension = extensions.get(key)
        if extension is not None:
            expected = extension["relation"].model_copy(deep=True, update={
                "join_path": extension["join"].name,
                "path_candidate_id": extension["candidate"].evidence_id,
            })
            if (
                old != extension["relation"]
                or new != expected
                or join != extension["join"]
            ):
                raise ValueError(
                    "Endpoint extension must preserve the exact defective "
                    "mapping and authored join prefix."
                )
        elif any(step.join_type not in {None, "inner"} for step in join.joins):
            raise ValueError(
                "Catalog E2O correction requires its exact cited inner path."
            )
        if not set(selected.path_tables) <= scope:
            raise ValueError("Catalog E2O correction cannot expand the selected scope.")
        changed_ids.add(key)
        permitted_joins.add(join.name)
    changed_joins = {
        name for name, join in joins.items() if old_joins.get(name) != join
    }
    if not changed_ids or not changed_joins <= permitted_joins:
        raise ValueError("Catalog E2O correction cannot change unrelated joins.")
    # Replacing a shared join could silently change untouched E2O/O2O/attribute
    # facts. A new, separately named exact path remains available instead.
    for field in ("event_to_object_mappings", "object_to_object_mappings",
                  "attribute_mappings", "object_mappings", "event_mappings"):
        for mapping in getattr(blueprint, field):
            if (getattr(mapping, "join_path", None) in changed_joins
                and not (field == "event_to_object_mappings"
                         and f"e2o:{mapping.event_type}:{mapping.object_type}"
                         in changed_ids)):
                raise ValueError("Catalog E2O correction cannot mutate a shared join.")
    validate_component_scope(repaired, selection)
    triggers = {issue.issue_id for issue in path_issues}
    if any(issue.blocking and issue.issue_id in triggers for issue in
           BlueprintConsistencyValidator().validate(schema, repaired, selection)):
        raise ValueError(
            "Catalog E2O correction did not resolve its endpoint mismatch."
        )


def _validate_added_events(
    schema_context: SchemaContext,
    process_selection: ProcessSelection,
    blueprint: ExtractionBlueprint,
    added_events: list[EventMapping],
) -> None:
    selected = process_selection.selected_candidate
    selected_event_types = set(selected.possible_event_types)
    hints_by_event = {hint.event_type: hint for hint in selected.event_hints}
    existing_event_types = {
        mapping.event_type.casefold() for mapping in blueprint.event_mappings
    }
    existing_id_expressions = {
        mapping.event_id_expression for mapping in blueprint.event_mappings
    }
    planned_event_types: set[str] = set()
    planned_id_expressions: set[str] = set()

    for mapping in added_events:
        normalized_event = mapping.event_type.strip().casefold()
        if not normalized_event:
            raise ValueError("Hybrid repair event type must not be empty.")
        if mapping.event_type not in selected_event_types:
            raise ValueError(
                f"Added event '{mapping.event_type}' is not present in the "
                "selected process candidate."
            )
        if (
            normalized_event in existing_event_types
            or normalized_event in planned_event_types
        ):
            raise ValueError(f"Added event type '{mapping.event_type}' already exists.")
        if (
            mapping.event_id_expression in existing_id_expressions
            or mapping.event_id_expression in planned_id_expressions
        ):
            raise ValueError(
                f"Added event '{mapping.event_type}' duplicates an event ID expression."
            )
        table = _table(schema_context, mapping.source_table)
        timestamp_reference = _single_column_reference(
            mapping.timestamp_expression,
            "timestamp expression",
        )
        if timestamp_reference[0] != mapping.source_table:
            raise ValueError(
                "Added event timestamp expression must reference its source table."
            )
        timestamp_column = _column(table, timestamp_reference[1])
        if not _looks_timestamp_grounded(
            timestamp_column.name,
            timestamp_column.data_type,
        ):
            raise ValueError(
                "Added event timestamp expression must reference an existing "
                "timestamp-like column."
            )
        id_references = COLUMN_REFERENCE.findall(mapping.event_id_expression)
        if not id_references:
            raise ValueError(
                "Added event ID expression must contain a schema-grounded column."
            )
        for table_name, column_name in id_references:
            _column(_table(schema_context, table_name), column_name)
        if not any(
            table_name == mapping.source_table and column_name in set(table.primary_key)
            for table_name, column_name in id_references
        ):
            raise ValueError(
                "Added event ID expression must reference a primary-key column "
                "from its source table."
            )
        source_key_references = set(
            COLUMN_REFERENCE.findall(mapping.event_source_key_expression or "")
        )
        expected_source_key_references = {
            (mapping.source_table, column_name) for column_name in table.primary_key
        }
        if (
            not expected_source_key_references
            or source_key_references != expected_source_key_references
        ):
            raise ValueError(
                "Added event must declare event_source_key_expression using "
                "exactly the complete source primary key."
            )
        hint = hints_by_event.get(mapping.event_type)
        if hint is not None and (
            hint.source_table != mapping.source_table
            or hint.timestamp_column != timestamp_column.name
        ):
            raise ValueError(
                f"Added event '{mapping.event_type}' conflicts with its selected "
                "candidate event hint."
            )
        planned_event_types.add(normalized_event)
        planned_id_expressions.add(mapping.event_id_expression)


def _validate_e2o_evidence(
    blueprint: ExtractionBlueprint,
    added_events: list[EventMapping],
    added_e2o: list,
    issues: list[ValidationIssue],
    *,
    replacement_pairs: set[tuple[str, str]] | None = None,
) -> None:
    events = {
        mapping.event_type: mapping
        for mapping in [*blueprint.event_mappings, *added_events]
    }
    objects = {mapping.object_type: mapping for mapping in blueprint.object_mappings}
    allowed_pairs = _issue_e2o_pairs(issues)
    existing_pairs = {
        (mapping.event_type, mapping.object_type)
        for mapping in blueprint.event_to_object_mappings
    }
    planned_pairs: set[tuple[str, str]] = set()
    replacement_pairs = replacement_pairs or set()

    def exact_key(mapping):
        return (
            mapping.event_type, mapping.object_type, mapping.object_id_expression,
            mapping.join_path, mapping.role_key or mapping.qualifier,
        )

    existing_keys = {exact_key(m) for m in blueprint.event_to_object_mappings}
    planned_keys = set()
    for mapping in added_e2o:
        pair = (mapping.event_type, mapping.object_type)
        if mapping.event_type not in events:
            raise ValueError(
                f"Added E2O references unknown event '{mapping.event_type}'."
            )
        if mapping.object_type not in objects:
            raise ValueError(
                f"Added E2O references unknown object '{mapping.object_type}'."
            )
        if (
            pair not in replacement_pairs
            and (pair in existing_pairs or pair in planned_pairs)
        ) or exact_key(mapping) in existing_keys | planned_keys:
            raise ValueError(f"Added E2O relation {pair!r} already exists.")
        if (
            mapping.qualifier_kind != "object_role"
            or mapping.role_namespace_version != E2O_OBJECT_ROLE_NAMESPACE_VERSION
            or not mapping.role_key
            or normalize_relation_key(mapping.role_key) not in E2O_OBJECT_ROLE_KEYS
        ):
            raise ValueError(
                f"Added E2O relation {pair!r} must use a registered object-role "
                "qualifier."
            )
        same_source_table = (
            events[mapping.event_type].source_table
            == objects[mapping.object_type].source_table
        )
        reference_source = any(
            s.source_table == events[mapping.event_type].source_table
            and mapping.object_id_expression == f"{s.source_table}.{s.json_column}"
            for s in objects[mapping.object_type].reference_sources
        )
        if (
            pair not in allowed_pairs
            and pair not in replacement_pairs
            and not same_source_table
            and not reference_source
        ):
            raise ValueError(
                f"Added E2O relation {pair!r} is not supported by supplied "
                "validator evidence."
            )
        planned_pairs.add(pair)
        planned_keys.add(exact_key(mapping))

    added_event_types = {mapping.event_type for mapping in added_events}
    connected_added_events = {mapping.event_type for mapping in added_e2o}
    missing_connections = added_event_types - connected_added_events
    if missing_connections:
        missing = ", ".join(sorted(missing_connections))
        raise ValueError(
            f"Every added event requires explicit downstream E2O mapping: {missing}."
        )


def _validate_issue_coverage(
    issues: list[ValidationIssue],
    added_events: list[EventMapping],
    added_e2o: list,
    accepted_issue_ids: set[str],
    plan: RepairPlan,
) -> None:
    added_event_types = {mapping.event_type for mapping in added_events}
    added_pairs = {(mapping.event_type, mapping.object_type) for mapping in added_e2o}
    unaddressed = []
    removed_e2o_pairs = {
        (operation.event_type, operation.object_type)
        for operation in plan.operations
        if operation.operation == "remove_e2o_mapping"
    }
    moved_attribute_ids = {
        (
            f"attribute_mapping:{operation.source_scope}:"
            f"{operation.source_target_type}:{operation.attribute_name}"
        )
        for operation in plan.operations
        if operation.operation == "move_attribute_scope"
    }
    updated_e2o_ids = {
        f"e2o:{operation.event_type}:{operation.object_type}"
        for operation in plan.operations
        if operation.operation == "update_e2o_object_role"
    }
    attached_relation_ids = {
        operation.relation_mapping_id
        for operation in plan.operations
        if operation.operation == "attach_join_path_candidate"
    }
    updated_o2o_ids = {
        f"o2o:{operation.source_object_type}:{operation.target_object_type}"
        for operation in plan.operations
        if operation.operation == "update_o2o_relation_semantics"
    }
    normalized_o2o_ids = {
        f"o2o:{operation.source_object_type}:{operation.target_object_type}"
        for operation in plan.operations
        if operation.operation == "normalize_o2o_endpoints"
    }
    for issue in issues:
        if issue.issue_id in accepted_issue_ids:
            continue
        if issue.code == "semantic_attribute_unaccounted" and any(
            op.operation == "add_attribute_mapping" for op in plan.operations
        ):
            continue
        if issue.code == "semantic_relation_unaccounted" and any(
            op.operation == "add_o2o_mapping" for op in plan.operations
        ):
            continue
        if issue.code == "candidate_event_missing_in_blueprint":
            if issue.observed.get("event_type") in added_event_types:
                continue
        elif issue.code in {
            "primary_object_reachable_e2o_missing",
            "reachable_context_e2o_missing",
            "expected_lifecycle_event_missing",
        }:
            pair = _issue_e2o_pair(issue)
            if pair is not None and pair in added_pairs:
                continue
        elif issue.code.startswith("attribute_") and (
            set(issue.affected_mapping_ids) & moved_attribute_ids
        ):
            continue
        elif issue.code.startswith("e2o_") and (
            set(issue.affected_mapping_ids) & updated_e2o_ids
        ):
            continue
        elif issue.code.startswith("relation_path_") and (
            set(issue.affected_mapping_ids) & attached_relation_ids
        ):
            continue
        elif issue.code == "e2o_relation_potentially_overbroad":
            pair = _issue_e2o_pair(issue)
            if pair is not None and pair in removed_e2o_pairs:
                continue
        elif issue.code == "o2o_predicate_generic" and (
            set(issue.affected_mapping_ids) & updated_o2o_ids
        ):
            continue
        elif issue.code in {
            "o2o_source_object_id_incompatible",
            "o2o_target_object_id_incompatible",
            "relation_join_path_required",
        } and (set(issue.affected_mapping_ids) & normalized_o2o_ids):
            continue
        unaddressed.append(issue.issue_id)
    if unaddressed:
        missing = ", ".join(sorted(unaddressed))
        raise ValueError(
            f"Hybrid Blueprint plan does not address triggering issues: {missing}."
        )


def _validate_o2o_semantic_updates(
    blueprint: ExtractionBlueprint,
    issues: list[ValidationIssue],
    plan: RepairPlan,
) -> None:
    updates = [
        operation
        for operation in plan.operations
        if operation.operation == "update_o2o_relation_semantics"
    ]
    if not updates:
        return
    mappings = {
        (mapping.source_object_type, mapping.target_object_type): mapping
        for mapping in blueprint.object_to_object_mappings
    }
    eligible = {
        tuple(mapping_id.split(":", maxsplit=2)[1:])
        for issue in issues
        if issue.code == "o2o_predicate_generic"
        for mapping_id in issue.affected_mapping_ids
        if mapping_id.startswith("o2o:")
    }
    seen: set[tuple[str, str]] = set()
    for update in updates:
        pair = (update.source_object_type, update.target_object_type)
        if pair in seen:
            raise ValueError(f"O2O semantics are updated twice for {pair!r}.")
        seen.add(pair)
        if pair not in mappings or pair not in eligible:
            raise ValueError(
                f"O2O semantic update {pair!r} lacks matching validator evidence."
            )
        relation_type = normalize_relation_key(update.relation_type)
        inverse_type = normalize_relation_key(update.inverse_relation_type)
        if update.predicate_namespace_version == O2O_PREDICATE_NAMESPACE_VERSION:
            if (
                registered_inverse(relation_type) != inverse_type
                or canonical_predicate_direction(relation_type)
                != update.canonical_direction
            ):
                raise ValueError(
                    f"Registered O2O semantic update {pair!r} has inconsistent "
                    "inverse or direction metadata."
                )
        elif (
            update.predicate_namespace_version == O2O_DOMAIN_PREDICATE_NAMESPACE_VERSION
        ):
            original = mappings[pair]
            objects = {
                mapping.object_type: mapping for mapping in blueprint.object_mappings
            }
            source_object = objects.get(update.source_object_type)
            target_object = objects.get(update.target_object_type)
            grounded = bool(
                original.path_candidate_id
                or original.join_path
                or (
                    source_object is not None
                    and target_object is not None
                    and source_object.source_table == target_object.source_table
                )
            )
            if not grounded or not domain_predicate_metadata_valid(
                relation_type=relation_type,
                inverse_relation_type=inverse_type,
                canonical_direction=update.canonical_direction,
                relation_description=update.relation_description,
            ):
                raise ValueError(
                    f"Domain-defined O2O semantic update {pair!r} lacks complete "
                    "evidence metadata."
                )
        else:
            raise ValueError(
                f"Unsupported O2O predicate namespace for {pair!r}: "
                f"{update.predicate_namespace_version}."
            )


def _validate_o2o_endpoint_updates(
    schema_context: SchemaContext,
    process_selection: ProcessSelection,
    blueprint: ExtractionBlueprint,
    issues: list[ValidationIssue],
    plan: RepairPlan,
) -> None:
    updates = [
        operation
        for operation in plan.operations
        if operation.operation == "normalize_o2o_endpoints"
    ]
    if not updates:
        return
    mappings = {
        (mapping.source_object_type, mapping.target_object_type): mapping
        for mapping in blueprint.object_to_object_mappings
    }
    objects = {mapping.object_type: mapping for mapping in blueprint.object_mappings}
    eligible = {
        tuple(mapping_id.split(":", maxsplit=2)[1:])
        for issue in issues
        if issue.code
        in {
            "o2o_source_object_id_incompatible",
            "o2o_target_object_id_incompatible",
            "relation_join_path_required",
        }
        for mapping_id in issue.affected_mapping_ids
        if mapping_id.startswith("o2o:")
    }
    catalog = build_schema_evidence_catalog(schema_context)
    candidates = {
        candidate.evidence_id: candidate for candidate in catalog.path_candidates
    }
    seen: set[tuple[str, str]] = set()
    for update in updates:
        pair = (update.source_object_type, update.target_object_type)
        if pair in seen:
            raise ValueError(f"O2O endpoints are normalized twice for {pair!r}.")
        seen.add(pair)
        mapping = mappings.get(pair)
        source = objects.get(update.source_object_type)
        target = objects.get(update.target_object_type)
        if mapping is None or source is None or target is None or pair not in eligible:
            raise ValueError(
                f"O2O endpoint normalization {pair!r} lacks validator evidence."
            )
        if update.path_candidate_id is None:
            raise ValueError(
                f"O2O endpoint normalization {pair!r} requires path_candidate_id."
            )
        candidate = candidates.get(update.path_candidate_id)
        if candidate is None:
            raise ValueError(
                f"O2O endpoint normalization {pair!r} references unknown path "
                f"candidate '{update.path_candidate_id}'."
            )
        if (
            candidate.source_table != source.source_table
            or candidate.target_table != target.source_table
        ):
            raise ValueError(
                f"O2O endpoint normalization {pair!r} uses path evidence for "
                "different object tables."
            )
        if candidate.potential_fan_out_risk:
            raise ValueError(
                f"O2O endpoint normalization {pair!r} has fan-out risk and "
                "requires human review."
            )
        if update.clear_relation_source:
            scope = set(process_selection.selected_candidate.relevant_tables)
            if (
                mapping.relation_source is None
                or not {
                    mapping.relation_source.source_table,
                    source.source_table,
                    target.source_table,
                }
                <= scope
            ):
                raise ValueError(
                    "Explicit source-row conversion cannot expand the selected scope."
                )
            expected = explicit_composite_source_row_target(
                schema_context, mapping, source, target, candidate, catalog
            )
            if (
                expected is None
                or not expressions_equivalent(
                    update.target_object_id_expression, expected
                )
                or not expressions_equivalent(
                    update.source_object_id_expression, source.object_id_expression
                )
            ):
                raise ValueError(
                    "Explicit source-row conversion lacks complete declared "
                    "source identity and unique direct FK evidence."
                )
        elif mapping.relation_source is not None:
            raise ValueError(
                "Explicit scalar O2O sources must not receive FK endpoint joins."
            )
        proposed = mapping.model_copy(
            update={
                "source_object_id_expression": update.source_object_id_expression,
                "target_object_id_expression": update.target_object_id_expression,
                "join_path": (
                    update.join_path.name if update.join_path is not None else None
                ),
                "path_candidate_id": update.path_candidate_id,
                **({"relation_source": None} if update.clear_relation_source else {}),
            }
        )
        analysis = analyze_o2o_endpoints(
            schema_context,
            proposed,
            source,
            target,
        )
        if not analysis.source_expression_compatible:
            raise ValueError(
                f"O2O endpoint normalization {pair!r} does not serialize the "
                "declared source object identity."
            )
        if not analysis.target_expression_compatible:
            raise ValueError(
                f"O2O endpoint normalization {pair!r} does not serialize the "
                "declared target object identity."
            )
        if analysis.requires_join_path:
            if update.join_path is None:
                raise ValueError(
                    f"Cross-table O2O endpoint normalization {pair!r} requires "
                    "a join path."
                )
            _validate_join_path_matches_candidate(update.join_path, candidate, pair)
        else:
            if update.join_path is not None:
                raise ValueError(
                    f"Direct O2O endpoint normalization {pair!r} must not add an "
                    "unnecessary join path."
                )
            candidate_target = direct_fk_target_expression_for_candidate(
                schema_context,
                source_object=source,
                target_object=target,
                candidate=candidate,
            )
            if candidate_target is None or not expressions_equivalent(
                update.target_object_id_expression,
                candidate_target,
            ):
                raise ValueError(
                    f"Direct O2O endpoint normalization {pair!r} target ID does "
                    "not match its selected FK-path candidate."
                )


def _validate_join_path_matches_candidate(
    join_path: JoinPath,
    candidate: ForeignKeyPathCandidate,
    pair: tuple[str, str],
) -> None:
    expected = [(step.target_table, step.condition) for step in candidate.steps]
    observed = [(step.table, step.condition) for step in join_path.joins]
    if join_path.base_table != candidate.source_table or observed != expected:
        raise ValueError(
            f"O2O endpoint normalization {pair!r} join path does not exactly "
            "match its schema-evidence candidate."
        )


def _validate_destructive_operations(
    issues: list[ValidationIssue],
    plan: RepairPlan,
) -> None:
    removals = [
        operation
        for operation in plan.operations
        if operation.operation == "remove_e2o_mapping"
    ]
    if not removals:
        return
    eligible_pairs: set[tuple[str, str]] = set()
    for issue in issues:
        if issue.code != "e2o_relation_potentially_overbroad":
            continue
        pair = _issue_e2o_pair(issue)
        confidence = next(
            (
                evidence.value.get("confidence")
                for evidence in issue.evidence
                if isinstance(evidence.value, dict)
                and evidence.value.get("confidence") in {"high", "medium"}
            ),
            None,
        )
        fanout = (
            isinstance(issue.observed, dict)
            and issue.observed.get("potential_fan_out_risk") is True
        )
        if pair is not None and confidence is not None and not fanout:
            eligible_pairs.add(pair)
    unsafe = {
        (operation.event_type, operation.object_type)
        for operation in removals
        if (operation.event_type, operation.object_type) not in eligible_pairs
    }
    if unsafe:
        rendered = ", ".join(repr(pair) for pair in sorted(unsafe))
        raise ValueError(
            "Unsafe E2O removal requires human review; no strong matching "
            f"evidence exists for: {rendered}."
        )


def _issue_e2o_pairs(
    issues: list[ValidationIssue],
) -> set[tuple[str, str]]:
    return {
        pair
        for issue in issues
        for pair in [_issue_e2o_pair(issue)]
        if pair is not None
    }


def _issue_e2o_pair(
    issue: ValidationIssue,
) -> tuple[str, str] | None:
    observed = issue.observed or {}
    event_type = observed.get("event_type")
    object_type = observed.get("object_type")
    if isinstance(event_type, str) and isinstance(object_type, str):
        return event_type, object_type
    for evidence in issue.evidence:
        if isinstance(evidence.value, dict):
            event_type = evidence.value.get("event_type")
            object_type = evidence.value.get("object_type")
            if isinstance(event_type, str) and isinstance(object_type, str):
                return event_type, object_type
    return None


def _table(schema_context: SchemaContext, table_name: str):
    try:
        return schema_context.get_table(table_name)
    except KeyError as exc:
        raise ValueError(
            f"Hybrid repair references unknown table '{table_name}'."
        ) from exc


def _column(table, column_name: str):
    for column in table.columns:
        if column.name == column_name:
            return column
    raise ValueError(
        f"Hybrid repair references unknown column '{table.name}.{column_name}'."
    )


def _single_column_reference(
    expression: str,
    label: str,
) -> tuple[str, str]:
    references = COLUMN_REFERENCE.findall(expression)
    if len(references) != 1:
        raise ValueError(
            f"Added event {label} must contain exactly one table.column reference."
        )
    return references[0]


def _looks_timestamp_grounded(name: str, data_type: str) -> bool:
    lowered_type = data_type.lower()
    return (
        name.lower().endswith(("_at", "_date", "_time", "_timestamp"))
        or "date" in lowered_type
        or "time" in lowered_type
    )


def _preserve_catalog_e2o_descriptions(blueprint, mappings, issues):
    """Technical path permission cannot introduce a new narrative role claim."""
    ids = {key for issue in issues
           if issue.code == "relation_path_candidate_endpoint_mismatch"
           for key in issue.affected_mapping_ids}
    originals = {f"e2o:{m.event_type}:{m.object_type}": m
                 for m in blueprint.event_to_object_mappings}
    normalized, changes = [], []
    for mapping in mappings:
        key = f"e2o:{mapping.event_type}:{mapping.object_type}"
        original = originals.get(key)
        if (key in ids and original is not None
            and mapping.qualifier_description != original.qualifier_description):
            mapping = mapping.model_copy(update={
                "qualifier_description": original.qualifier_description,
            })
            changes.append("controller_preserved_original_e2o_role_description: " + key)
        normalized.append(mapping)
    return normalized, changes


def _apply_component_repair(schema, selection, blueprint, plan, issues):
    """Broader artifact authority; source scope and downstream gates still apply."""
    from app.evidence.registry import trusted_probe_ids
    from app.evidence.signatures import stable_signature
    from app.validation.blueprint_repair import validate_component_scope

    catalog = build_schema_evidence_catalog(schema)
    known = set(catalog.available_evidence_ids)
    if any(i.code == "relation_path_candidate_endpoint_mismatch" for i in issues):
        # The narrowly validated catalog correction may also cite exact supplied
        # cardinality summaries. These are source observations, not full-source
        # membership proof; their classification and downstream gates stay intact.
        known.update(catalog.available_summary_ids)
    known.update(trusted_probe_ids(schema))
    known.update(f"column:{t.name}.{c.name}" for t in schema.tables for c in t.columns)
    known.update(
        p["evidence_id"]
        for t in schema.tables
        for p in t.metadata.get("json_structure_profiles", [])
        if "evidence_id" in p
    )
    patch = next(
        op for op in plan.operations if op.operation == "revise_blueprint_components"
    )
    if not set(patch.evidence_ids) <= known:
        raise ValueError("Component repair cites unknown source evidence.")
    repaired, _ = apply_blueprint_repair_plan(blueprint, plan)
    from app.validation.explicit_citation_repair import (
        validate_citation_only_component_change,
    )
    validate_citation_only_component_change(schema, blueprint, repaired, issues)
    normalized, description_changes = _preserve_catalog_e2o_descriptions(
        blueprint, repaired.event_to_object_mappings, issues,
    )
    repaired = repaired.model_copy(update={"event_to_object_mappings": normalized})
    validate_component_scope(repaired, selection)
    # Investigating a missing family must not remove the families already found.
    if any(i.code == "candidate_object_missing_in_blueprint" for i in issues):
        before_types = {m.object_type for m in blueprint.object_mappings}
        after_types = {m.object_type for m in repaired.object_mappings}
        if not before_types <= after_types:
            raise ValueError(
                "Object coverage repair must preserve existing object types."
            )
        accepted = {
            op.issue_id for op in plan.operations if op.operation == "accept_warning"
        }
        for issue in issues:
            if (
                issue.code == "candidate_object_missing_in_blueprint"
                and issue.observed.get("object_type") not in after_types
                and issue.issue_id not in accepted
            ):
                raise ValueError(
                    "Missing candidate object requires a mapping or "
                    "explicit unresolved warning."
                )
    from app.validation.semantic_coverage import source_coverage

    # A coverage repair cannot succeed by dropping a previously mapped source.
    if any(
        i.code.startswith("semantic_") and i.code.endswith("_unaccounted")
        for i in issues
    ):

        def mapped_sources(artifact):
            return {
                i["item_id"]
                for i in source_coverage(schema, artifact, selection)["items"]
                if i["kind"] in {"table", "reference"} and i["status"] == "mapped"
            }

        if not mapped_sources(blueprint) <= mapped_sources(repaired):
            raise ValueError(
                "Coverage repair cannot discard previously mapped sources "
                "or reference families."
            )
    if any(
        i.code in {"sql_preview_compilation_error", "value_expression_join_unresolved"}
        for i in issues
    ):
        # Fixing a SQL binding must not turn into suppressing the affected facts.
        for field, key in (
            ("event_mappings", "event_type"),
            ("object_mappings", "object_type"),
        ):
            before_mappings = {getattr(m, key): m for m in getattr(blueprint, field)}
            after_mappings = {getattr(m, key): m for m in getattr(repaired, field)}
            if before_mappings.keys() != after_mappings.keys():
                raise ValueError(
                    "Technical repair must preserve event and object types."
                )
            for name, old in before_mappings.items():
                new_mapping = after_mappings[name]
                if old.source_table != new_mapping.source_table or getattr(
                    old, "where_condition", None
                ) != getattr(new_mapping, "where_condition", None):
                    raise ValueError(
                        "Technical repair cannot change source scope or exclude rows."
                    )
    from app.evidence.citation_tokens import unresolved_citations

    for field in ("event_identity_rules", "coverage_decisions"):
        for item in getattr(repaired, field):
            if (
                item not in getattr(blueprint, field)
                and (
                    bool(unresolved_citations(item.evidence_references, known))
                    if field == "coverage_decisions"
                    else not set(item.evidence_references) <= known
                )
            ):
                raise ValueError("Component metadata cites unknown source evidence.")
    changed_e2o = [
        m
        for m in repaired.event_to_object_mappings
        if m not in blueprint.event_to_object_mappings
    ]
    # Validate edited relations against the final object/event set, while keeping
    # unchanged relations out of the additive duplicate check.
    relation_context = repaired.model_copy(
        update={
            "event_to_object_mappings": [
                m for m in repaired.event_to_object_mappings if m not in changed_e2o
            ]
        }
    )
    replacement_values = [
        EventObjectMapping.model_validate(change.value)
        for change in patch.replacements
        if change.component_key.startswith("e2o:")
    ]
    replacement_values, _ = _preserve_catalog_e2o_descriptions(
        blueprint, replacement_values, issues,
    )
    replaced_e2o = [m for m in changed_e2o if m in replacement_values]
    added_e2o = [m for m in changed_e2o if m not in replacement_values]
    _validate_e2o_evidence(
        relation_context, [], replaced_e2o, issues,
        replacement_pairs={(m.event_type, m.object_type) for m in replaced_e2o},
    )
    addition_context = relation_context.model_copy(update={
        "event_to_object_mappings": [
            *relation_context.event_to_object_mappings, *replaced_e2o,
        ],
    })
    # In-place edits of certified existing component handles are not additions.
    # New additions retain the ordinary duplicate-pair and source-evidence gates.
    _validate_e2o_evidence(addition_context, [], added_e2o, issues)
    validator = BlueprintConsistencyValidator()
    before = {i.issue_id for i in validator.validate(schema, blueprint) if i.blocking}
    new = [
        i
        for i in validator.validate(schema, repaired)
        if i.blocking and i.issue_id not in before
    ]
    if new:
        raise ValueError(
            "Component repair introduced blocking issues: "
            + ", ".join(i.code for i in new)
        )
    if stable_signature(repaired) == stable_signature(blueprint):
        raise ValueError("Component repair made no change.")
    return HybridBlueprintRepairApplication(
        repaired,
        [
            *description_changes,
            *["replace: " + x.component_key for x in patch.replacements],
            *["add: " + x.kind for x in patch.additions],
            *["remove: " + x.component_key + ": " + x.reason for x in patch.removals],
        ],
    )
