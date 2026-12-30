from __future__ import annotations

import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any

from app.domain.models import (
    BlueprintCoverageReport,
    DistributionSummary,
    ExtractionBlueprint,
    LifecycleCoverageMetric,
    OCELCountMetrics,
    OCELCoverageMetrics,
    OCELQualityIssueCounts,
    OCELQualityReport,
    OCELRepairEffect,
    OCELStructuralQuality,
    ProcessCandidateCoverageReport,
    ProcessSelection,
    RepairHistory,
    RuntimeQualityLayer,
    ValidationCategory,
    ValidationIssue,
    ValidationReport,
    ValidationSeverity,
)
from app.domain.object_identity import canonical_object_type
from app.domain.relation_semantics import (
    E2O_OBJECT_ROLE_KEYS,
    E2O_OBJECT_ROLE_NAMESPACE_VERSION,
    O2O_DOMAIN_PREDICATE_NAMESPACE_VERSION,
    O2O_PREDICATE_NAMESPACE_VERSION,
    domain_predicate_metadata_valid,
    normalize_relation_key,
    registered_inverse,
)
from app.ocel.models import IntermediateTables, OCELLog

REQUIRED_SQLITE_TABLES = {
    "event",
    "object",
    "event_object",
    "object_object",
    "event_map_type",
    "object_map_type",
}


class OCELQualityReporter:
    """Produce non-destructive structural, semantic, and repair evidence."""

    def __init__(
        self,
        *,
        qualifier_coverage_warning_threshold: float = 0.8,
        fanout_warning_ratio_threshold: float = 10.0,
    ) -> None:
        if not 0.0 <= qualifier_coverage_warning_threshold <= 1.0:
            raise ValueError(
                "qualifier_coverage_warning_threshold must be between 0 and 1."
            )
        if fanout_warning_ratio_threshold <= 1.0:
            raise ValueError("fanout_warning_ratio_threshold must be greater than 1.")
        self.qualifier_threshold = qualifier_coverage_warning_threshold
        self.fanout_threshold = fanout_warning_ratio_threshold

    def generate(
        self,
        *,
        ocel_log: OCELLog,
        intermediate_tables: IntermediateTables,
        blueprint: ExtractionBlueprint,
        process_selection: ProcessSelection,
        candidate_coverage_report: ProcessCandidateCoverageReport | None,
        blueprint_coverage_report: BlueprintCoverageReport | None,
        candidate_repair_history: RepairHistory,
        blueprint_repair_history: RepairHistory,
        sqlite_path: Path | str,
        original_blueprint: ExtractionBlueprint | None = None,
        validation_report: ValidationReport | None = None,
        schema_context=None,
    ) -> OCELQualityReport:
        event_type_by_id = {
            event.event_id: str(event.attributes.get("event_type") or event.activity)
            for event in ocel_log.events
        }
        object_type_by_id = {
            object_row.object_id: object_row.object_type
            for object_row in ocel_log.objects
        }
        activity_by_id = {event.event_id: event.activity for event in ocel_log.events}
        activity_counts = Counter(activity_by_id.values())
        activity_e2o_pairs: Counter[tuple[str, str]] = Counter()
        concrete_activities: defaultdict[str, set[str]] = defaultdict(set)
        event_ids = [event.event_id for event in ocel_log.events]
        object_ids = [object_row.object_id for object_row in ocel_log.objects]
        e2o_pairs: Counter[tuple[str, str]] = Counter()
        activities_by_object_type: defaultdict[str, set[str]] = defaultdict(set)
        event_ids_by_object: defaultdict[str, set[str]] = defaultdict(set)
        dangling_e2o = 0
        for relation in ocel_log.event_object_relations:
            event_type = event_type_by_id.get(relation.event_id)
            object_type = object_type_by_id.get(relation.object_id)
            if event_type is None or object_type is None:
                dangling_e2o += 1
                continue
            e2o_pairs[(event_type, object_type)] += 1
            activities_by_object_type[object_type].add(event_type)
            activity = activity_by_id[relation.event_id]
            activity_e2o_pairs[(activity, object_type)] += 1
            concrete_activities[object_type].add(activity)
            event_ids_by_object[relation.object_id].add(relation.event_id)

        o2o_pairs: Counter[tuple[str, str]] = Counter()
        dangling_o2o = 0
        disconnected_o2o = 0
        both_disconnected_o2o = 0
        for relation in ocel_log.object_object_relations:
            source_type = object_type_by_id.get(relation.object_id_1)
            target_type = object_type_by_id.get(relation.object_id_2)
            if source_type is None or target_type is None:
                dangling_o2o += 1
                continue
            o2o_pairs[(source_type, target_type)] += 1
            source_disconnected = relation.object_id_1 not in event_ids_by_object
            target_disconnected = relation.object_id_2 not in event_ids_by_object
            disconnected_o2o += source_disconnected or target_disconnected
            both_disconnected_o2o += source_disconnected and target_disconnected

        all_relations = [
            *ocel_log.event_object_relations,
            *ocel_log.object_object_relations,
        ]
        semantically_valid_qualifiers = _semantic_qualifier_count(
            ocel_log=ocel_log,
            blueprint=blueprint,
            event_type_by_id=event_type_by_id,
            object_type_by_id=object_type_by_id,
        )
        neutral_json_relations = _neutral_json_o2o_relation_count(
            ocel_log=ocel_log,
            blueprint=blueprint,
            object_type_by_id=object_type_by_id,
        )
        qualifier_coverage = (
            semantically_valid_qualifiers / len(all_relations) if all_relations else 1.0
        )
        sqlite_created, sqlite_valid, sqlite_issues = _sqlite_contract(sqlite_path)

        object_event_counts = [
            len(event_ids_by_object.get(object_id, set())) for object_id in object_ids
        ]
        object_types = sorted(set(object_type_by_id.values()))
        materialized_event_types = set(event_type_by_id.values())
        blueprint_event_types = {
            mapping.event_type for mapping in blueprint.event_mappings
        }
        blueprint_object_types = {
            canonical_object_type(blueprint, mapping.object_type)
            for mapping in blueprint.object_mappings
        }
        event_type_counts = Counter(event_type_by_id.values())
        object_type_counts = Counter(object_type_by_id.values())
        object_types_with_e2o = {object_type for _, object_type in e2o_pairs}

        counts = OCELCountMetrics(
            events_per_event_type=dict(sorted(activity_counts.items())),
            events_per_mapping_type=dict(sorted(event_type_counts.items())),
            objects_per_object_type=dict(sorted(object_type_counts.items())),
            e2o_per_event_object_type_pair={
                _pair_key(*pair): value
                for pair, value in sorted(activity_e2o_pairs.items())
            },
            o2o_per_object_type_pair={
                _pair_key(*pair): value for pair, value in sorted(o2o_pairs.items())
            },
            distinct_activities_per_object_type={
                object_type: len(concrete_activities[object_type])
                for object_type in object_types
            },
            events_per_object_instance=_distribution(object_event_counts),
            isolated_object_count=sum(count == 0 for count in object_event_counts),
            event_disconnected_objects_per_object_type=dict(
                sorted(
                    Counter(
                        object_type
                        for identifier, object_type in object_type_by_id.items()
                        if identifier not in event_ids_by_object
                    ).items()
                )
            ),
            o2o_relations_touching_event_disconnected_objects=disconnected_o2o,
            o2o_relations_between_event_disconnected_objects=both_disconnected_o2o,
            object_instances_with_one_event=sum(
                count == 1 for count in object_event_counts
            ),
            object_types_with_no_e2o=sorted(set(object_types) - object_types_with_e2o),
            event_types_with_no_e2o=sorted(
                set(activity_counts) - {activity for activity, _ in activity_e2o_pairs}
            ),
            total_events=len(ocel_log.events),
            total_objects=len(ocel_log.objects),
            total_e2o=len(ocel_log.event_object_relations),
            total_o2o=len(ocel_log.object_object_relations),
        )
        coverage = _coverage_metrics(
            process_selection,
            candidate_coverage_report,
            blueprint,
            materialized_event_types,
            e2o_pairs,
            activities_by_object_type,
            blueprint_coverage_report,
        )
        structural = OCELStructuralQuality(
            unique_event_ids=len(set(event_ids)) == len(event_ids),
            unique_object_ids=len(set(object_ids)) == len(object_ids),
            dangling_e2o_count=dangling_e2o,
            dangling_o2o_count=dangling_o2o,
            event_type_references_valid=all(
                event_type in blueprint_event_types
                for event_type in materialized_event_types
            ),
            object_type_references_valid=all(
                object_type in blueprint_object_types for object_type in object_types
            ),
            qualifier_coverage=qualifier_coverage,
            qualifier_semantic_valid_count=semantically_valid_qualifiers,
            neutral_json_o2o_relation_count=neutral_json_relations,
            qualifier_relation_count=len(all_relations),
            sqlite_export_created=sqlite_created,
            sqlite_import_contract_valid=sqlite_valid,
            sqlite_contract_issues=sqlite_issues,
        )
        effects = _repair_effects(
            candidate_repair_history,
            blueprint_repair_history,
            original_blueprint,
            blueprint,
        )
        issues = _quality_issues(
            structural,
            counts,
            coverage,
            e2o_pairs,
            event_type_counts,
            blueprint_coverage_report,
            self.qualifier_threshold,
            self.fanout_threshold,
            blueprint,
        )
        from app.ocel.temporal import temporal_diagnostics

        temporal = temporal_diagnostics(ocel_log, intermediate_tables, blueprint)
        if temporal["local_coordinate_event_count"]:
            from app.validation.local_clocks import LOCAL_CLOCK_LIMIT

            issues.append(
                _quality_issue(
                    code="temporal_local_clock_coordinates",
                    message=LOCAL_CLOCK_LIMIT,
                    location="temporal_diagnostics",
                    observed={
                        "event_count": temporal["local_coordinate_event_count"],
                        "source_timezone": None,
                        "timezone_basis": "local_coordinate",
                        "serialization_coordinate": "UTC",
                        "raw_clock_attribute": "ocel_raw_local_clock",
                    },
                    expected=(
                        "Establish source zones before interpreting cross-clock "
                        "order or durations."
                    ),
                    target="human_review",
                    root_cause="ambiguous",
                )
            )
        for code, count in (
            ("temporal_tied_object_events", temporal["object_tie_group_count"]),
            (
                "temporal_attribute_change_outside_span",
                temporal["attribute_changes_outside_span_count"],
            ),
            ("temporal_snapshot_attributes", temporal["snapshot_attribute_count"]),
        ):
            if count:
                issues.append(
                    _quality_issue(
                        code=code,
                        message=f"{code}: {count}; review temporal evidence.",
                        location="temporal_diagnostics",
                        observed=temporal,
                        expected="Do not invent an order or effective time.",
                        target="human_review",
                        root_cause="ambiguous",
                    )
                )
        issues = _aggregate_issues(
            _runtime_validation_issues(validation_report, process_selection),
            _selected_candidate_issues(
                candidate_coverage_report,
                process_selection,
            ),
            blueprint_coverage_report.issues
            if blueprint_coverage_report is not None
            else [],
            issues,
        )
        layers = _layered_quality_assessment(
            structural=structural,
            counts=counts,
            coverage=coverage,
            issues=issues,
            repair_effects=effects,
        )
        from app.validation.activity_granularity import activity_preservation_report
        from app.validation.semantic_coverage import source_coverage

        semantic_coverage = (
            source_coverage(schema_context, blueprint, process_selection)
            if schema_context
            else {"status": "not_assessed", "reason": "Schema context unavailable"}
        )
        semantic_coverage["occurrence_identity"] = {
            "removed_representations": intermediate_tables.metadata.get(
                "event_identity_removed_representations", 0
            ),
            "reconciled_occurrences": len(
                intermediate_tables.metadata.get("event_identity_lineage", [])
            ),
            "basis": "Explicit identity rules; additional links and lineage retained.",
        }
        semantic_coverage["relation_reconciliation"] = {
            key: value
            for key, value in intermediate_tables.metadata.get(
                "qualified_o2o_reconciliation", {}
            ).items()
            if key != "duplicate_lineage"
        }
        semantic_coverage["event_object_relation_reconciliation"] = {
            key: value
            for key, value in intermediate_tables.metadata.get(
                "qualified_e2o_reconciliation", {}
            ).items()
            if key not in {"duplicate_lineage", "conflicting_facts"}
        }
        semantic_coverage["occurrence_association_controller"] = (
            intermediate_tables.metadata.get("occurrence_association_audit")
            or {"status": "not_assessed"}
        )
        return OCELQualityReport(
            activity_preservation=(
                activity_preservation_report(schema_context, blueprint)
                if schema_context
                else {"status": "not_assessed", "reason": "Schema context unavailable"}
            ),
            semantic_coverage=semantic_coverage,
            temporal_diagnostics=temporal,
            structural=structural,
            counts=counts,
            coverage=coverage,
            repair_effects=effects,
            issues=issues,
            structural_validity=layers["structural_validity"],
            schema_grounding=layers["schema_grounding"],
            mapping_completeness=layers["mapping_completeness"],
            semantic_plausibility=layers["semantic_plausibility"],
            ambiguity_and_uncertainty=layers["ambiguity_and_uncertainty"],
            issue_counts=_issue_counts(issues),
            unassessed_dimensions=[
                "benchmark_accuracy",
                "domain_expert_semantic_correctness",
                "discovered_model_usefulness",
                "precision_recall_against_reference_ground_truth",
            ],
            interpretation_limits=[
                "Runtime checks provide evidence and warnings, not benchmark accuracy.",
                "checks_passed means only that implemented checks found no issue.",
                "Schema reachability supports a mapping but does not prove "
                "business semantics.",
                "OCDFG/OCPN usefulness requires separate evaluation or human review.",
            ],
        )


def _coverage_metrics(
    selection: ProcessSelection,
    candidate_report: ProcessCandidateCoverageReport | None,
    blueprint: ExtractionBlueprint,
    materialized_event_types: set[str],
    e2o_pairs: Counter[tuple[str, str]],
    activities_by_object_type: dict[str, set[str]],
    blueprint_coverage_report: BlueprintCoverageReport | None,
) -> OCELCoverageMetrics:
    candidate_events = set(selection.selected_candidate.possible_event_types)
    blueprint_events = {mapping.event_type for mapping in blueprint.event_mappings}
    blueprint_pairs = {
        (mapping.event_type, canonical_object_type(blueprint, mapping.object_type))
        for mapping in blueprint.event_to_object_mappings
    }
    materialized_pairs = set(e2o_pairs)
    timestamp_evidence = []
    if candidate_report is not None:
        selected_entries = [
            entry
            for entry in candidate_report.entries
            if entry.selected or entry.candidate_name == selection.selected_process_name
        ]
        if selected_entries:
            timestamp_evidence = [
                evidence
                for evidence in selected_entries[0].schema_event_candidates
                if evidence.table_in_candidate
            ]
    represented_evidence = sorted(
        f"{evidence.source_table}.{evidence.timestamp_column}"
        for evidence in timestamp_evidence
        if evidence.represented
        and evidence.represented_event_type in materialized_event_types
    )
    missing_evidence = sorted(
        f"{evidence.source_table}.{evidence.timestamp_column}"
        for evidence in timestamp_evidence
        if not (
            evidence.represented
            and evidence.represented_event_type in materialized_event_types
        )
    )
    lifecycle_evidence = {
        coverage.object_type: coverage
        for coverage in (
            blueprint_coverage_report.object_coverages
            if blueprint_coverage_report is not None
            else []
        )
    }
    lifecycle = []
    for object_mapping in blueprint.object_mappings:
        declared_expected = set(object_mapping.expected_lifecycle_coverage)
        independent_expected: set[str] = set()
        object_evidence = lifecycle_evidence.get(object_mapping.object_type)
        if object_evidence is not None and object_mapping.object_role in {
            "primary",
            "participating",
        }:
            independent_expected = {
                candidate.event_type
                for candidate in object_evidence.reachable_candidates
                if candidate.deterministic_repair_safe
                and not candidate.ambiguous
                and not candidate.potential_fan_out_risk
            }
        expected = declared_expected | independent_expected
        materialized = activities_by_object_type.get(
            canonical_object_type(blueprint, object_mapping.object_type),
            set(),
        )
        lifecycle.append(
            LifecycleCoverageMetric(
                object_type=object_mapping.object_type,
                expected_activities=sorted(expected),
                declared_expected_activities=sorted(declared_expected),
                evidence_supported_expected_activities=sorted(independent_expected),
                expectation_sources=[
                    source
                    for source, present in (
                        (
                            "blueprint_declared_lifecycle",
                            bool(declared_expected),
                        ),
                        (
                            "schema_grounded_reachable_e2o",
                            bool(independent_expected),
                        ),
                    )
                    if present
                ],
                expectation_assessed=bool(expected),
                materialized_activities=sorted(materialized),
                missing_activities=sorted(expected - materialized),
                coverage_ratio=(
                    len(expected & materialized) / len(expected) if expected else None
                ),
            )
        )
    return OCELCoverageMetrics(
        selected_candidate_events_total=len(candidate_events),
        selected_candidate_events_represented=sorted(
            candidate_events & materialized_event_types
        ),
        selected_candidate_events_missing=sorted(
            candidate_events - materialized_event_types
        ),
        blueprint_events_total=len(blueprint_events),
        blueprint_events_materialized=sorted(
            blueprint_events & materialized_event_types
        ),
        blueprint_events_missing=sorted(blueprint_events - materialized_event_types),
        blueprint_e2o_pairs_total=len(blueprint_pairs),
        blueprint_e2o_pairs_materialized=sorted(
            _pair_key(*pair) for pair in blueprint_pairs & materialized_pairs
        ),
        blueprint_e2o_pairs_missing=sorted(
            _pair_key(*pair) for pair in blueprint_pairs - materialized_pairs
        ),
        candidate_timestamp_evidence_total=len(timestamp_evidence),
        candidate_timestamp_evidence_represented=represented_evidence,
        candidate_timestamp_evidence_missing=missing_evidence,
        lifecycle_coverage=lifecycle,
    )


def _repair_effects(
    candidate_history: RepairHistory,
    blueprint_history: RepairHistory,
    original_blueprint: ExtractionBlueprint | None,
    final_blueprint: ExtractionBlueprint,
) -> list[OCELRepairEffect]:
    original_counts = (
        _blueprint_counts(original_blueprint) if original_blueprint is not None else {}
    )
    final_counts = _blueprint_counts(final_blueprint)
    effects = []
    histories = [
        ("agent1_candidate", candidate_history),
        ("blueprint_or_post_sql", blueprint_history),
    ]
    for stage, history in histories:
        for attempt in history.attempts:
            added = []
            removed = []
            fanout_warnings = []
            for operation in attempt.operations_applied:
                if not isinstance(operation, dict):
                    continue
                name = str(operation.get("operation", "unknown"))
                if name.startswith("add_"):
                    added.append(name)
                if name.startswith(("remove_", "delete_")):
                    removed.append(name)
                mapping = operation.get("mapping")
                if (
                    name == "add_e2o_mapping"
                    and isinstance(mapping, dict)
                    and mapping.get("join_path")
                ):
                    fanout_warnings.append(
                        "Added E2O mapping uses a join path; review cardinality."
                    )
            has_blueprint_counts = (
                attempt.repair_target.value == "agent3_blueprint"
                and bool(original_counts)
            )
            effects.append(
                OCELRepairEffect(
                    stage=stage,
                    attempt=attempt.repair_iteration,
                    issue_codes=attempt.issue_codes,
                    strategy=attempt.repair_strategy,
                    before_counts=original_counts if has_blueprint_counts else {},
                    after_counts=final_counts if has_blueprint_counts else {},
                    mappings_added=added,
                    mappings_removed=removed,
                    event_count_delta=(
                        final_counts["events"] - original_counts["events"]
                        if has_blueprint_counts
                        else None
                    ),
                    object_count_delta=(
                        final_counts["objects"] - original_counts["objects"]
                        if has_blueprint_counts
                        else None
                    ),
                    e2o_delta=(
                        final_counts["e2o"] - original_counts["e2o"]
                        if has_blueprint_counts
                        else None
                    ),
                    o2o_delta=(
                        final_counts["o2o"] - original_counts["o2o"]
                        if has_blueprint_counts
                        else None
                    ),
                    potential_fanout_warnings=fanout_warnings,
                    termination_reason=attempt.termination_reason,
                )
            )
    return effects


def _quality_issues(
    structural: OCELStructuralQuality,
    counts: OCELCountMetrics,
    coverage: OCELCoverageMetrics,
    e2o_pairs: Counter[tuple[str, str]],
    event_type_counts: Counter[str],
    blueprint_coverage_report: BlueprintCoverageReport | None,
    qualifier_threshold: float,
    fanout_threshold: float,
    blueprint: ExtractionBlueprint,
) -> list[ValidationIssue]:
    issues = []
    structural_failures = {
        "unique_event_ids": structural.unique_event_ids,
        "unique_object_ids": structural.unique_object_ids,
        "no_dangling_e2o": structural.dangling_e2o_count == 0,
        "no_dangling_o2o": structural.dangling_o2o_count == 0,
        "event_type_references_valid": structural.event_type_references_valid,
        "object_type_references_valid": structural.object_type_references_valid,
        "sqlite_export_created": structural.sqlite_export_created,
        "sqlite_import_contract_valid": structural.sqlite_import_contract_valid,
    }
    failed_structural_checks = sorted(
        check for check, passed in structural_failures.items() if not passed
    )
    if failed_structural_checks:
        issues.append(
            _quality_issue(
                code="structural_ocel_invalid",
                message="One or more structural OCEL checks failed.",
                location="ocel.structural_validity",
                observed={"failed_checks": failed_structural_checks},
                expected={"failed_checks": []},
                target="agent4_translation",
                root_cause="ocel_export",
                severity="error",
                category="ocel_structural_validation",
            )
        )
    if counts.event_disconnected_objects_per_object_type:
        issues.append(
            _quality_issue(
                code="downstream_importer_event_disconnected_objects",
                message=(
                    f"{counts.isolated_object_count} stored objects have no valid "
                    "event-to-object link. Some downstream importers filter these "
                    "objects or do not retain object-to-object relations. Compare "
                    "stored and imported counts for the actual importer version "
                    "and options. These objects can be intentional context; "
                    "do not invent event links to make them visible. "
                    "This warning does not invalidate the OCEL export."
                ),
                location="ocel.counts.event_connectivity",
                observed={
                    "event_disconnected_object_count": counts.isolated_object_count,
                    "objects_by_type": (
                        counts.event_disconnected_objects_per_object_type
                    ),
                    "o2o_relations_touching_disconnected_objects": (
                        counts.o2o_relations_touching_event_disconnected_objects
                    ),
                    "o2o_relations_between_disconnected_objects": (
                        counts.o2o_relations_between_event_disconnected_objects
                    ),
                    "importer_behavior_assessed": False,
                },
                expected={
                    "action": (
                        "Check downstream importer retention against stored counts; "
                        "retain source-supported objects and relations."
                    )
                },
                target="human_review",
                root_cause="ambiguous",
                object_types=sorted(counts.event_disconnected_objects_per_object_type),
            )
        )
    for object_type in counts.object_types_with_no_e2o:
        issues.append(
            _quality_issue(
                code="isolated_object_type",
                message=f"Object type '{object_type}' has no materialized E2O.",
                location=f"objects.object_type:{object_type}",
                observed={"object_type": object_type, "e2o_count": 0},
                expected={"minimum_e2o_count": 1},
                target="agent3_blueprint",
                root_cause="agent3_mapping",
                object_types=[object_type],
            )
        )
    for lifecycle in coverage.lifecycle_coverage:
        object_mapping = next(
            (
                mapping
                for mapping in blueprint.object_mappings
                if mapping.object_type == lifecycle.object_type
            ),
            None,
        )
        if (
            not lifecycle.expectation_assessed
            and object_mapping is not None
            and object_mapping.object_role in {"primary", "participating"}
        ):
            issues.append(
                _quality_issue(
                    code="lifecycle_expectation_unassessed",
                    message=(
                        f"Object type '{lifecycle.object_type}' declares no "
                        "lifecycle expectation and no independent safe lifecycle "
                        "evidence was available."
                    ),
                    location=f"object_mapping:{lifecycle.object_type}",
                    observed={
                        "object_role": object_mapping.object_role,
                        "declared_expected_activities": [],
                        "evidence_supported_expected_activities": [],
                    },
                    expected={"lifecycle_expectation_assessed": True},
                    target="human_review",
                    root_cause="ambiguous",
                    object_types=[lifecycle.object_type],
                )
            )
            continue
        if lifecycle.coverage_ratio is None or lifecycle.coverage_ratio >= 1.0:
            continue
        issues.append(
            _quality_issue(
                code="lifecycle_activity_coverage_low",
                message=(
                    f"Object type '{lifecycle.object_type}' materializes "
                    f"{lifecycle.coverage_ratio:.1%} of its declared lifecycle."
                ),
                location=f"object_mapping:{lifecycle.object_type}",
                observed=lifecycle.model_dump(mode="json"),
                expected={"coverage_ratio": 1.0},
                target="agent3_blueprint",
                root_cause="agent3_mapping",
                object_types=[lifecycle.object_type],
            )
        )
    if structural.qualifier_coverage < qualifier_threshold:
        issues.append(
            _quality_issue(
                code="qualifier_coverage_low",
                message=(
                    "Materialized relations have low coverage by declared business "
                    "qualifier semantics. "
                    f"{structural.neutral_json_o2o_relation_count} relations serialize "
                    "neutral JSON co-reference observations, counted separately; "
                    "they do not assert business roles, direction or persistence."
                ),
                location="event_object_relations.qualifier",
                observed={
                    "coverage": structural.qualifier_coverage,
                    "semantically_valid": (structural.qualifier_semantic_valid_count),
                    "neutral_json_o2o_relation_count": (
                        structural.neutral_json_o2o_relation_count
                    ),
                    "relation_count": structural.qualifier_relation_count,
                    "validation_basis": structural.qualifier_validation_basis,
                },
                expected={"coverage_gte": qualifier_threshold},
                target="human_review",
                root_cause="ambiguous",
            )
        )
    if coverage.selected_candidate_events_missing:
        issues.append(
            _quality_issue(
                code="candidate_to_ocel_event_loss",
                message="Selected candidate events are absent from the OCEL.",
                location="events.event_type",
                observed={"missing": coverage.selected_candidate_events_missing},
                expected={"missing": []},
                target="agent1_candidates",
                root_cause="agent1_scope",
            )
        )
    if coverage.blueprint_events_missing or coverage.blueprint_e2o_pairs_missing:
        issues.append(
            _quality_issue(
                code="blueprint_to_ocel_mapping_loss",
                message="Blueprint mappings are absent from materialized OCEL data.",
                location="ocel",
                observed={
                    "missing_events": coverage.blueprint_events_missing,
                    "missing_e2o_pairs": coverage.blueprint_e2o_pairs_missing,
                },
                expected={"missing_events": [], "missing_e2o_pairs": []},
                target="agent3_blueprint",
                root_cause="agent3_mapping",
            )
        )
    for (event_type, object_type), relation_count in e2o_pairs.items():
        ratio = relation_count / max(event_type_counts[event_type], 1)
        if ratio <= fanout_threshold:
            continue
        issues.append(
            _quality_issue(
                code="suspicious_relation_growth",
                message=(
                    f"E2O pair {event_type}->{object_type} has relative "
                    f"growth {ratio:.2f}."
                ),
                location=f"event_object_relations:{event_type}:{object_type}",
                observed={
                    "relation_count": relation_count,
                    "event_count": event_type_counts[event_type],
                    "ratio": ratio,
                },
                expected={"ratio_lte": fanout_threshold},
                target="human_review",
                root_cause="ambiguous",
                object_types=[object_type],
            )
        )
    if blueprint_coverage_report is not None:
        # Preserve the distinction between absent upstream events and missing E2O.
        for event_type in blueprint_coverage_report.event_types_absent_from_blueprint:
            if event_type not in coverage.selected_candidate_events_missing:
                continue
            # The candidate-loss issue already carries the machine-readable list;
            # no duplicate issue is required.
            break
    return issues


def _quality_issue(
    *,
    code: str,
    message: str,
    location: str,
    observed: Any,
    expected: Any,
    target: str,
    root_cause: str,
    object_types: list[str] | None = None,
    severity: ValidationSeverity = "warning",
    category: ValidationCategory = "semantic_process_validation",
) -> ValidationIssue:
    return ValidationIssue(
        issue_id=f"ocel-quality-{code}-{_slug(location)}",
        category=category,
        severity=severity,
        stage="ocel_export",
        code=code,
        message=message,
        affected_artifact="ocel_quality_report",
        affected_object_types=object_types or [],
        location=location,
        observed=observed,
        expected=expected,
        evidence=[
            {
                "evidence_type": "statistical_summary",
                "source_artifact": "ocel_quality_report",
                "location": location,
                "value": observed,
            }
        ],
        likely_root_cause=root_cause,
        suggested_repair_target=target,
        supported_repair_strategies=["human_review"],
        acceptance_criteria=[
            {
                "criterion_id": f"review-{code}",
                "description": (
                    "Review the evidence and either improve the responsible "
                    "upstream artifact or explicitly accept the warning."
                ),
                "artifact": "ocel_quality_report",
                "expected": expected,
            }
        ],
        blocking=False,
    )


def _neutral_json_o2o_relation_count(
    *,
    ocel_log: OCELLog,
    blueprint: ExtractionBlueprint,
    object_type_by_id: dict[str, str],
) -> int:
    """Count serialized limited observations, without business-semantic credit.

    Exact neutral metadata and a typed JSON source operator must appear in the
    frozen blueprint. Match its ordered object-type pair and the exact output
    qualifier. This report does not query the source: the upstream source scope,
    multiplicity and full membership gates remain necessary before export.
    """
    from app.validation.json_relation_contract import (
        JSON_COREFERENCE_QUALIFIER,
        JsonRelationContractError,
        validate_json_relation_contract,
    )

    pairs = set()
    for mapping in blueprint.object_to_object_mappings:
        if (
            mapping.json_relation_source is None
            or mapping.semantic_basis != "source_reference"
        ):
            continue
        try:
            validate_json_relation_contract(mapping)
        except JsonRelationContractError:
            continue
        pairs.add((
            canonical_object_type(blueprint, mapping.source_object_type),
            canonical_object_type(blueprint, mapping.target_object_type),
        ))
    return sum(
        relation.qualifier == JSON_COREFERENCE_QUALIFIER
        and (
            object_type_by_id.get(relation.object_id_1),
            object_type_by_id.get(relation.object_id_2),
        )
        in pairs
        for relation in ocel_log.object_object_relations
    )


def _semantic_qualifier_count(
    *,
    ocel_log: OCELLog,
    blueprint: ExtractionBlueprint,
    event_type_by_id: dict[str, str],
    object_type_by_id: dict[str, str],
) -> int:
    """Count qualifiers supported by a registered Blueprint namespace.

    A non-empty free-text qualifier is deliberately insufficient: the materialized
    value must match a typed E2O role or a declared directed O2O predicate.
    A literal source-reference annotation establishes endpoint identity only;
    complete namespace metadata must not promote it to business-semantic coverage.
    """

    valid_e2o: defaultdict[tuple[str, str], set[str]] = defaultdict(set)
    conditional_e2o = defaultdict(list)
    for mapping in blueprint.event_to_object_mappings:
        role_key = normalize_relation_key(mapping.role_key or "")
        if (
            mapping.qualifier_kind == "object_role"
            and mapping.role_namespace_version == E2O_OBJECT_ROLE_NAMESPACE_VERSION
            and role_key in E2O_OBJECT_ROLE_KEYS
        ):
            pair = (mapping.event_type,
                    canonical_object_type(blueprint, mapping.object_type))
            variants = getattr(mapping, "activity_role_interpretations", [])
            if variants:
                conditional_e2o[pair].append((
                    role_key, {item.source_value: item.role_key for item in variants},
                ))
            else:
                valid_e2o[pair].add(role_key)

    valid_o2o: defaultdict[tuple[str, str], set[str]] = defaultdict(set)
    for mapping in blueprint.object_to_object_mappings:
        if mapping.semantic_basis == "source_reference":
            continue
        predicate = normalize_relation_key(mapping.relation_type or "")
        if (
            mapping.predicate_namespace_version == O2O_PREDICATE_NAMESPACE_VERSION
            and registered_inverse(predicate) is not None
        ) or (
            mapping.predicate_namespace_version
            == O2O_DOMAIN_PREDICATE_NAMESPACE_VERSION
            and domain_predicate_metadata_valid(
                relation_type=mapping.relation_type,
                inverse_relation_type=mapping.inverse_relation_type,
                canonical_direction=mapping.canonical_direction,
                relation_description=mapping.relation_description,
            )
        ):
            valid_o2o[(
                canonical_object_type(blueprint, mapping.source_object_type),
                canonical_object_type(blueprint, mapping.target_object_type),
            )].add(
                predicate
            )

    valid_count = 0
    raw_activities = {
        event.event_id: event.attributes.get("ocel_raw_activity")
        for event in ocel_log.events
    } if conditional_e2o else {}
    for relation in ocel_log.event_object_relations:
        pair = (
            event_type_by_id.get(relation.event_id),
            object_type_by_id.get(relation.object_id),
        )
        qualifier = normalize_relation_key(relation.qualifier or "")
        raw = raw_activities.get(relation.event_id)
        conditional_match = raw is not None and any(
            rules.get(str(raw), fallback) == qualifier
            for fallback, rules in conditional_e2o.get(pair, [])
        )
        if (
            pair[0] is not None
            and pair[1] is not None
            and (qualifier in valid_e2o[(pair[0], pair[1])] or conditional_match)
        ):
            valid_count += 1
    for relation in ocel_log.object_object_relations:
        pair = (
            object_type_by_id.get(relation.object_id_1),
            object_type_by_id.get(relation.object_id_2),
        )
        if (
            pair[0] is not None
            and pair[1] is not None
            and normalize_relation_key(relation.qualifier or "")
            in valid_o2o[(pair[0], pair[1])]
        ):
            valid_count += 1
    return valid_count


def _aggregate_issues(*issue_groups: list[ValidationIssue]) -> list[ValidationIssue]:
    by_id: dict[str, ValidationIssue] = {}
    for issue in (issue for group in issue_groups for issue in group):
        by_id.setdefault(issue.issue_id, issue)
    return [by_id[issue_id] for issue_id in sorted(by_id)]


def _selected_candidate_issues(
    report: ProcessCandidateCoverageReport | None,
    selection: ProcessSelection,
) -> list[ValidationIssue]:
    if report is None:
        return []
    candidate_id = selection.selected_candidate.candidate_id
    return [
        issue
        for issue in report.issues
        if not issue.affected_mapping_ids or candidate_id in issue.affected_mapping_ids
    ]


def _runtime_validation_issues(
    report: ValidationReport | None,
    selection: ProcessSelection,
) -> list[ValidationIssue]:
    if report is None:
        return []
    candidate_id = selection.selected_candidate.candidate_id
    return [
        issue
        for issue in report.all_issues
        if issue.stage != "agent1_process_candidates"
        or not issue.affected_mapping_ids
        or candidate_id in issue.affected_mapping_ids
    ]


def _issue_counts(issues: list[ValidationIssue]) -> OCELQualityIssueCounts:
    return OCELQualityIssueCounts(
        total=len(issues),
        by_severity=dict(sorted(Counter(issue.severity for issue in issues).items())),
        by_stage=dict(sorted(Counter(issue.stage for issue in issues).items())),
    )


def _layered_quality_assessment(
    *,
    structural: OCELStructuralQuality,
    counts: OCELCountMetrics,
    coverage: OCELCoverageMetrics,
    issues: list[ValidationIssue],
    repair_effects: list[OCELRepairEffect],
) -> dict[str, RuntimeQualityLayer]:
    structural_issues = [
        issue
        for issue in issues
        if issue.category == "ocel_structural_validation"
        or issue.code == "structural_ocel_invalid"
    ]
    schema_issues = [issue for issue in issues if _is_schema_grounding_issue(issue)]
    mapping_issues = [issue for issue in issues if _is_mapping_issue(issue)]
    semantic_issues = [issue for issue in issues if _is_semantic_issue(issue)]
    ambiguity_issues = [issue for issue in issues if _is_ambiguity_issue(issue)]
    return {
        "structural_validity": _layer(
            structural_issues,
            metrics={
                "unique_event_ids": structural.unique_event_ids,
                "unique_object_ids": structural.unique_object_ids,
                "dangling_e2o_count": structural.dangling_e2o_count,
                "dangling_o2o_count": structural.dangling_o2o_count,
                "sqlite_import_contract_valid": (
                    structural.sqlite_import_contract_valid
                ),
            },
            interpretation=(
                "Checks technical OCEL identifiers, references, dangling relations, "
                "and the SQLite import contract."
            ),
            limitations=[
                "Structural validity does not establish semantic correctness."
            ],
        ),
        "schema_grounding": _layer(
            schema_issues,
            metrics={
                "event_type_references_valid": (structural.event_type_references_valid),
                "object_type_references_valid": (
                    structural.object_type_references_valid
                ),
                "schema_grounding_issue_count": len(schema_issues),
            },
            interpretation=(
                "Checks whether mappings, identities, join paths, and relation "
                "semantics are supported by source-schema evidence."
            ),
            limitations=[
                "Schema reachability is evidence, not proof of business meaning."
            ],
        ),
        "mapping_completeness": _layer(
            mapping_issues,
            metrics={
                "selected_candidate_events_missing": (
                    coverage.selected_candidate_events_missing
                ),
                "blueprint_events_missing": coverage.blueprint_events_missing,
                "blueprint_e2o_pairs_missing": (coverage.blueprint_e2o_pairs_missing),
                "isolated_object_count": counts.isolated_object_count,
                "event_disconnected_objects_per_object_type": (
                    counts.event_disconnected_objects_per_object_type
                ),
                "o2o_relations_touching_event_disconnected_objects": (
                    counts.o2o_relations_touching_event_disconnected_objects
                ),
                "o2o_relations_between_event_disconnected_objects": (
                    counts.o2o_relations_between_event_disconnected_objects
                ),
            },
            interpretation=(
                "Checks candidate, Blueprint, materialized mapping, and independently "
                "supported lifecycle coverage."
            ),
            limitations=[
                "Completeness is bounded by selected scope and available evidence."
            ],
        ),
        "semantic_plausibility": _layer(
            semantic_issues,
            metrics={
                "qualifier_semantic_coverage": structural.qualifier_coverage,
                "qualifier_semantic_valid_count": (
                    structural.qualifier_semantic_valid_count
                ),
                "qualifier_relation_count": structural.qualifier_relation_count,
                "neutral_json_o2o_relation_count": (
                    structural.neutral_json_o2o_relation_count
                ),
                "semantic_issue_count": len(semantic_issues),
                "repair_effect_count": len(repair_effects),
            },
            interpretation=(
                "Reports evidence-based plausibility checks for scope, relation "
                "semantics, lifecycle, and suspicious materialization growth."
            ),
            limitations=[
                "Checks passing is not a claim of domain-expert correctness.",
                "This layer contains no reference-ground-truth accuracy metric.",
                "Literal source references do not increase semantic qualifier "
                "coverage.",
                "Neutral JSON counts match serialized qualifiers to the frozen "
                "neutral mapping contract; quality reporting alone does not "
                "verify source support.",
            ],
        ),
        "ambiguity_and_uncertainty": _layer(
            ambiguity_issues,
            metrics={
                "ambiguity_issue_count": len(ambiguity_issues),
                "human_review_issue_count": sum(
                    any(
                        getattr(strategy, "value", strategy) == "human_review"
                        for strategy in issue.supported_repair_strategies
                    )
                    for issue in issues
                ),
            },
            interpretation=(
                "Surfaces unresolved choices, competing paths, fan-out risks, and "
                "evidence routed to human review."
            ),
            limitations=[
                "An empty warning set means no implemented ambiguity check fired."
            ],
        ),
    }


def _layer(
    issues: list[ValidationIssue],
    *,
    metrics: dict[str, Any],
    interpretation: str,
    limitations: list[str],
) -> RuntimeQualityLayer:
    severity_order = {"info": 0, "warning": 1, "error": 2, "blocking": 3}
    highest = (
        max((issue.severity for issue in issues), key=severity_order.__getitem__)
        if issues
        else None
    )
    return RuntimeQualityLayer(
        status="issues_detected" if issues else "checks_passed",
        assessed=True,
        highest_severity=highest,
        issue_count=len(issues),
        issue_ids=sorted(issue.issue_id for issue in issues),
        metrics=metrics,
        interpretation=interpretation,
        limitations=limitations,
    )


def _is_schema_grounding_issue(issue: ValidationIssue) -> bool:
    markers = (
        "schema",
        "source_identity",
        "join_path",
        "path_",
        "unknown_table",
        "unknown_column",
        "predicate_namespace",
        "qualifier_namespace",
    )
    return any(marker in issue.code for marker in markers)


def _is_mapping_issue(issue: ValidationIssue) -> bool:
    if issue.code.startswith("semantic_") and issue.code.endswith("_unaccounted"):
        return True
    markers = (
        "candidate_",
        "mapping",
        "e2o",
        "lifecycle",
        "isolated_object",
        "reachable_",
        "event_loss",
    )
    return any(marker in issue.code for marker in markers)


def _is_semantic_issue(issue: ValidationIssue) -> bool:
    markers = (
        "activity_discriminator",
        "recording_time_as_business_event",
        "attribute_",
        "qualifier",
        "predicate",
        "relation",
        "lifecycle",
        "fanout",
        "context_object",
        "scope",
    )
    return issue.category == "semantic_process_validation" or any(
        marker in issue.code for marker in markers
    )


def _is_ambiguity_issue(issue: ValidationIssue) -> bool:
    root_cause = getattr(issue.likely_root_cause, "value", issue.likely_root_cause)
    return (
        root_cause in {"ambiguous", "unknown"}
        or any(
            marker in issue.code
            for marker in ("ambiguous", "uncertain", "unresolved", "fanout")
        )
        or any(
            getattr(strategy, "value", strategy) == "human_review"
            for strategy in issue.supported_repair_strategies
        )
    )


def _sqlite_contract(path: Path | str) -> tuple[bool, bool, list[str]]:
    sqlite_path = Path(path)
    if not sqlite_path.is_file():
        return False, False, ["SQLite export file does not exist."]
    issues = []
    try:
        connection = sqlite3.connect(f"file:{sqlite_path.as_posix()}?mode=ro", uri=True)
        try:
            tables = {
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
            missing = sorted(REQUIRED_SQLITE_TABLES - tables)
            if missing:
                issues.append(
                    "Missing required OCEL 2.0 SQLite tables: " + ", ".join(missing)
                )
            connection.execute("SELECT COUNT(*) FROM event").fetchone()
            connection.execute("SELECT COUNT(*) FROM object").fetchone()
            if not missing:
                expected_primary_keys = {
                    "event_map_type": ["ocel_type"],
                    "object_map_type": ["ocel_type"],
                    "event": ["ocel_id"],
                    "object": ["ocel_id"],
                    "event_object": [
                        "ocel_event_id",
                        "ocel_object_id",
                        "ocel_qualifier",
                    ],
                    "object_object": [
                        "ocel_source_id",
                        "ocel_target_id",
                        "ocel_qualifier",
                    ],
                }
                for table_name, expected in expected_primary_keys.items():
                    actual = _sqlite_primary_key_columns(connection, table_name)
                    if actual != expected:
                        issues.append(
                            f"Table {table_name} primary key is {actual}; "
                            f"expected {expected}."
                        )
                expected_fk_counts = {
                    "event": 1,
                    "object": 1,
                    "event_object": 2,
                    "object_object": 2,
                }
                for table_name, expected in expected_fk_counts.items():
                    actual = _sqlite_foreign_key_count(connection, table_name)
                    if actual != expected:
                        issues.append(
                            f"Table {table_name} has {actual} foreign keys; "
                            f"expected {expected}."
                        )
                for prefix, map_table in (
                    ("event", "event_map_type"),
                    ("object", "object_map_type"),
                ):
                    mappings = connection.execute(
                        f"SELECT ocel_type_map FROM {map_table}"
                    ).fetchall()
                    for (type_suffix,) in mappings:
                        table_name = f"{prefix}_{type_suffix}"
                        if table_name not in tables:
                            issues.append(f"Mapped type table {table_name} is missing.")
                            continue
                        if prefix == "event" and _sqlite_primary_key_columns(
                            connection, table_name
                        ) != ["ocel_id"]:
                            issues.append(
                                f"Mapped type table {table_name} must use "
                                "ocel_id as its primary key."
                            )
                        if _sqlite_foreign_key_count(connection, table_name) != 1:
                            issues.append(
                                f"Mapped type table {table_name} must reference "
                                f"the core {prefix} table."
                            )
                foreign_key_violations = connection.execute(
                    "PRAGMA foreign_key_check"
                ).fetchall()
                if foreign_key_violations:
                    issues.append(
                        "SQLite foreign_key_check reported "
                        f"{len(foreign_key_violations)} violation(s)."
                    )
        finally:
            connection.close()
    except sqlite3.DatabaseError as exc:
        issues.append(f"SQLite import-contract check failed: {exc}")
    return True, not issues, issues


def _sqlite_primary_key_columns(
    connection: sqlite3.Connection,
    table_name: str,
) -> list[str]:
    rows = connection.execute(
        f"PRAGMA table_info({_sqlite_string_literal(table_name)})"
    ).fetchall()
    return [row[1] for row in sorted(rows, key=lambda row: row[5]) if row[5]]


def _sqlite_foreign_key_count(
    connection: sqlite3.Connection,
    table_name: str,
) -> int:
    return len(
        connection.execute(
            f"PRAGMA foreign_key_list({_sqlite_string_literal(table_name)})"
        ).fetchall()
    )


def _sqlite_string_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _distribution(values: list[int]) -> DistributionSummary:
    if not values:
        return DistributionSummary()
    return DistributionSummary(
        count=len(values),
        minimum=min(values),
        maximum=max(values),
        mean=mean(values),
        median=median(values),
        values=sorted(values),
    )


def _blueprint_counts(blueprint: ExtractionBlueprint) -> dict[str, int]:
    return {
        "events": len(blueprint.event_mappings),
        "objects": len(blueprint.object_mappings),
        "e2o": len(blueprint.event_to_object_mappings),
        "o2o": len(blueprint.object_to_object_mappings),
    }


def _pair_key(left: str, right: str) -> str:
    return f"{left} -> {right}"


def _slug(value: str) -> str:
    return "-".join(
        part for part in value.lower().replace("_", "-").split("-") if part
    ).replace(":", "-")
