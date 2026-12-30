from __future__ import annotations

from app.domain.models import (
    BlueprintCoverageReport,
    ExtractionBlueprint,
    ForeignKeyPathEvidence,
    ObjectLifecycleCoverage,
    ProcessSelection,
    ReachableEventObjectCandidate,
    SchemaContext,
    SchemaEvidenceCatalog,
    ValidationIssue,
)
from app.domain.object_identity import canonical_object_type
from app.validation.schema_evidence import build_schema_evidence_catalog
from app.validation.validators import _slug


class BlueprintLifecycleCoverageValidator:
    """Report schema reachability as evidence, not semantic proof."""

    def validate(
        self,
        schema_context: SchemaContext,
        blueprint: ExtractionBlueprint,
        process_selection: ProcessSelection | None = None,
        evidence_catalog: SchemaEvidenceCatalog | None = None,
    ) -> BlueprintCoverageReport:
        event_types = {mapping.event_type for mapping in blueprint.event_mappings}
        candidate_events = (
            set(process_selection.selected_candidate.possible_event_types)
            if process_selection is not None
            else set()
        )
        absent_candidate_events = sorted(candidate_events - event_types)
        canonical_types = {}
        for obj in blueprint.object_mappings:
            try:
                canonical_types[obj.object_type] = canonical_object_type(
                    blueprint, obj.object_type
                )
            except (KeyError, ValueError):
                # Consistency validation owns the blocking identity-contract issue.
                canonical_types[obj.object_type] = obj.object_type
        existing_pairs = {
            (mapping.event_type,
             canonical_types.get(mapping.object_type, mapping.object_type))
            for mapping in blueprint.event_to_object_mappings
        }
        catalog = evidence_catalog or build_schema_evidence_catalog(schema_context)
        coverages: list[ObjectLifecycleCoverage] = []
        issues: list[ValidationIssue] = []

        for object_mapping in blueprint.object_mappings:
            canonical_type = canonical_types[object_mapping.object_type]
            current_activities = sorted(
                event_type
                for event_type, object_type in existing_pairs
                if object_type == canonical_type
            )
            expected = list(object_mapping.expected_lifecycle_coverage)
            absent_expected = sorted(set(expected) - event_types)
            reachable_candidates: list[ReachableEventObjectCandidate] = []

            for event_mapping in blueprint.event_mappings:
                paths = _find_fk_paths(
                    catalog,
                    event_mapping.source_table,
                    object_mapping.source_table,
                )
                pair = (event_mapping.event_type, canonical_type)
                if not paths and pair not in existing_pairs:
                    continue
                candidate = _reachable_candidate(
                    event_type=event_mapping.event_type,
                    event_source_table=event_mapping.source_table,
                    object_type=object_mapping.object_type,
                    object_source_table=object_mapping.source_table,
                    object_role=object_mapping.object_role,
                    expected=event_mapping.event_type in expected,
                    existing=pair in existing_pairs,
                    paths=paths,
                )
                reachable_candidates.append(candidate)
                if candidate.existing_mapping:
                    existing_issue = _existing_mapping_issue(
                        candidate,
                        object_mapping.object_role,
                    )
                    if existing_issue is not None:
                        issues.append(existing_issue)
                    continue
                issue = _candidate_issue(candidate, object_mapping.object_role)
                if issue is not None:
                    issues.append(issue)

            missing_expected_e2o = sorted(
                event_type
                for event_type in expected
                if event_type in event_types
                and (event_type, canonical_type) not in existing_pairs
            )
            issues.extend(
                _absent_expected_event_issue(
                    object_mapping.object_type,
                    object_mapping.object_role,
                    event_type,
                    current_activities,
                )
                for event_type in absent_expected
            )
            if not current_activities and (
                expected
                or object_mapping.object_role in {"primary", "participating", "context"}
            ):
                issues.append(
                    _object_without_events_issue(
                        object_mapping.object_type,
                        object_mapping.object_role,
                        expected,
                    )
                )
            coverages.append(
                ObjectLifecycleCoverage(
                    object_type=object_mapping.object_type,
                    object_source_table=object_mapping.source_table,
                    object_role=object_mapping.object_role,
                    expected_lifecycle_coverage=expected,
                    current_connected_activities=current_activities,
                    reachable_candidates=sorted(
                        reachable_candidates,
                        key=lambda candidate: candidate.event_type,
                    ),
                    expected_events_absent_from_blueprint=absent_expected,
                    expected_events_missing_e2o=missing_expected_e2o,
                )
            )

        return BlueprintCoverageReport(
            object_coverages=coverages,
            event_types_absent_from_blueprint=absent_candidate_events,
            issues=_deduplicate_issues(issues),
        )


def _reachable_candidate(
    *,
    event_type: str,
    event_source_table: str,
    object_type: str,
    object_source_table: str,
    object_role: str,
    expected: bool,
    existing: bool,
    paths: list[ForeignKeyPathEvidence],
) -> ReachableEventObjectCandidate:
    semantic_ambiguity = (
        not expected
        and not existing
        and object_role in {"participating", "resource", "reference", "unknown"}
    )
    ambiguous = len(paths) > 1 or semantic_ambiguity
    fan_out = any(path.potential_fan_out_risk for path in paths)
    deterministic_safe = (
        not existing
        and len(paths) == 1
        and not fan_out
        and paths[0].automatic_repair_eligible
        and (expected or object_role in {"primary", "context"})
    )
    supporting_evidence = [
        f"{len(paths)} schema-grounded FK path(s) connect the source tables."
    ]
    if expected:
        supporting_evidence.append(
            "The object mapping explicitly expects this lifecycle event."
        )
    if object_role != "unknown":
        supporting_evidence.append(f"The object role is '{object_role}'.")
    weakening_evidence = []
    if ambiguous:
        if len(paths) > 1:
            weakening_evidence.append("Multiple plausible FK paths exist.")
        if semantic_ambiguity:
            weakening_evidence.append(
                "The object role does not establish that the reachable event "
                "belongs to this object's lifecycle."
            )
    if fan_out:
        weakening_evidence.append(
            "At least one path traverses a foreign key in reverse and may fan out."
        )
    if not expected and object_role in {"resource", "reference", "unknown"}:
        weakening_evidence.append(
            "The object role does not imply end-to-end lifecycle coverage."
        )
    if existing:
        reason = "An explicit event-to-object mapping already exists."
    elif deterministic_safe:
        reason = (
            "One non-fan-out FK path and explicit lifecycle semantics provide "
            "high-confidence evidence."
        )
    else:
        reason = (
            "Reachability is inspectable evidence, but semantic ownership remains "
            "ambiguous or carries fan-out risk."
        )
    return ReachableEventObjectCandidate(
        event_type=event_type,
        event_source_table=event_source_table,
        object_type=object_type,
        object_source_table=object_source_table,
        existing_mapping=existing,
        discovered_fk_paths=paths,
        plausible_fk_path_count=len(paths),
        join_direction=_join_direction(paths),
        ambiguous=ambiguous,
        potential_fan_out_risk=fan_out,
        supporting_evidence=supporting_evidence,
        weakening_evidence=weakening_evidence,
        deterministic_repair_safe=deterministic_safe,
        reason=reason,
    )


def _candidate_issue(
    candidate: ReachableEventObjectCandidate,
    object_role: str,
) -> ValidationIssue | None:
    if candidate.ambiguous:
        code = "ambiguous_reachable_e2o"
        message = (
            f"Event '{candidate.event_type}' can reach object "
            f"'{candidate.object_type}' through multiple FK paths."
        )
        strategies = ["human_review"]
    elif any(
        "explicitly expects this lifecycle event" in evidence
        for evidence in candidate.supporting_evidence
    ):
        code = "expected_lifecycle_event_missing"
        message = (
            f"Expected lifecycle event '{candidate.event_type}' has no explicit "
            f"E2O mapping to object '{candidate.object_type}'."
        )
        strategies = (
            [
                "deterministic_patch",
                "targeted_llm_patch",
                "human_review",
            ]
            if candidate.deterministic_repair_safe
            else ["targeted_llm_patch", "human_review"]
        )
    elif object_role == "context":
        code = "reachable_context_e2o_missing"
        message = (
            f"Context object '{candidate.object_type}' is schema-reachable from "
            f"event '{candidate.event_type}' but has no explicit E2O mapping."
        )
        strategies = ["targeted_llm_patch", "human_review"]
    elif object_role == "primary" and candidate.deterministic_repair_safe:
        code = "primary_object_reachable_e2o_missing"
        message = (
            f"Primary object '{candidate.object_type}' is reachable through one "
            f"non-fan-out path from event '{candidate.event_type}', but the "
            "Blueprint has no explicit E2O mapping."
        )
        # A safe join permits semantic review by the bounded repair planner,
        # not automatic deterministic insertion based on reachability alone.
        strategies = ["targeted_llm_patch", "human_review"]
    else:
        return None
    return ValidationIssue(
        issue_id=(
            f"blueprint-{code.replace('_', '-')}-"
            f"{_slug(candidate.event_type)}-{_slug(candidate.object_type)}"
        ),
        category="blueprint_consistency_validation",
        severity="warning",
        stage="agent3_blueprint",
        code=code,
        message=message,
        affected_artifact="extraction_blueprint",
        affected_mapping_ids=[
            f"event_mapping:{candidate.event_type}",
            f"object_mapping:{candidate.object_type}",
        ],
        affected_object_types=[candidate.object_type],
        location=(
            f"event_to_object_mappings:{candidate.event_type}:{candidate.object_type}"
        ),
        suggested_repair_target="agent3_blueprint",
        observed={
            "event_type": candidate.event_type,
            "object_type": candidate.object_type,
            "existing_mapping": False,
            "candidate_join_paths": [
                path.model_dump(mode="json") for path in candidate.discovered_fk_paths
            ],
            "ambiguity_count": candidate.plausible_fk_path_count,
            "object_role": object_role,
            "potential_fan_out_risk": candidate.potential_fan_out_risk,
        },
        expected={"explicit_e2o_mapping": True},
        evidence=[
            {
                "evidence_type": "source_schema",
                "source_artifact": "schema_context",
                "location": (
                    f"{candidate.event_source_table}->{candidate.object_source_table}"
                ),
                "value": candidate.model_dump(mode="json"),
            }
        ],
        likely_root_cause=("ambiguous" if candidate.ambiguous else "agent3_mapping"),
        supported_repair_strategies=strategies,
        acceptance_criteria=[
            {
                "criterion_id": "review-reachable-e2o",
                "description": (
                    "The relation is explicitly mapped or its exclusion is "
                    "accepted with evidence."
                ),
                "artifact": "extraction_blueprint",
                "expected": True,
            }
        ],
        blocking=False,
    )


def _existing_mapping_issue(
    candidate: ReachableEventObjectCandidate,
    object_role: str,
) -> ValidationIssue | None:
    """Flag context propagation over multi-hop paths without deleting it."""

    path_lengths = [len(path.path_tables) for path in candidate.discovered_fk_paths]
    multi_hop = bool(path_lengths) and min(path_lengths) > 2
    if (
        object_role != "context"
        or not multi_hop
        or candidate.ambiguous
        or candidate.potential_fan_out_risk
    ):
        return None
    location = f"e2o:{candidate.event_type}:{candidate.object_type}"
    evidence_value = candidate.model_dump(mode="json") | {
        "confidence": "medium",
        "multi_hop_context_propagation": True,
    }
    return ValidationIssue(
        issue_id=(
            "blueprint-e2o-relation-potentially-overbroad-"
            f"{_slug(candidate.event_type)}-{_slug(candidate.object_type)}"
        ),
        category="blueprint_consistency_validation",
        severity="warning",
        stage="agent3_blueprint",
        code="e2o_relation_potentially_overbroad",
        message=(
            f"Context object '{candidate.object_type}' is propagated to event "
            f"'{candidate.event_type}' through a multi-hop FK path. The path "
            "proves reachability, not event participation."
        ),
        affected_artifact="extraction_blueprint",
        affected_mapping_ids=[location],
        affected_object_types=[candidate.object_type],
        location=location,
        suggested_repair_target="agent3_blueprint",
        observed={
            "event_type": candidate.event_type,
            "object_type": candidate.object_type,
            "object_role": object_role,
            "existing_mapping": True,
            "path_table_counts": path_lengths,
            "potential_fan_out_risk": False,
        },
        expected={
            "semantic_participation_evidence_or_explicit_exclusion": True,
        },
        evidence=[
            {
                "evidence_type": "source_schema",
                "source_artifact": "schema_evidence_catalog",
                "location": (
                    f"{candidate.event_source_table}->"
                    f"{candidate.object_source_table}"
                ),
                "value": evidence_value,
            }
        ],
        likely_root_cause="agent3_mapping",
        supported_repair_strategies=[
            "targeted_llm_patch",
            "human_review",
        ],
        acceptance_criteria=[
            {
                "criterion_id": "review-multihop-context-propagation",
                "description": (
                    "Keep the relation only with supplied semantic participation "
                    "evidence; otherwise remove precisely this mapping."
                ),
                "artifact": "extraction_blueprint",
                "expected": True,
            }
        ],
        blocking=False,
    )


def _absent_expected_event_issue(
    object_type: str,
    object_role: str,
    event_type: str,
    current_activities: list[str],
) -> ValidationIssue:
    return ValidationIssue(
        issue_id=(
            "blueprint-expected-lifecycle-event-absent-"
            f"{_slug(event_type)}-{_slug(object_type)}"
        ),
        category="blueprint_consistency_validation",
        severity="warning",
        stage="agent3_blueprint",
        code="expected_lifecycle_event_missing",
        message=(
            f"Object '{object_type}' expects lifecycle event '{event_type}', but "
            "the event mapping is absent from the Blueprint."
        ),
        affected_artifact="extraction_blueprint",
        affected_mapping_ids=[f"object_mapping:{object_type}"],
        affected_object_types=[object_type],
        location=f"event_mappings:{event_type}",
        suggested_repair_target="agent3_blueprint",
        observed={
            "event_type": event_type,
            "object_type": object_type,
            "event_mapping_present": False,
            "object_role": object_role,
            "current_connected_activities": current_activities,
        },
        expected={"event_mapping_present": True},
        likely_root_cause="agent3_mapping",
        supported_repair_strategies=["targeted_llm_patch", "human_review"],
        blocking=False,
    )


def _object_without_events_issue(
    object_type: str,
    object_role: str,
    expected: list[str],
) -> ValidationIssue:
    return ValidationIssue(
        issue_id=f"blueprint-lifecycle-object-without-events-{_slug(object_type)}",
        category="blueprint_consistency_validation",
        severity="warning",
        stage="agent3_blueprint",
        code="lifecycle_object_without_events",
        message=(
            f"Lifecycle-relevant object '{object_type}' has no explicit E2O "
            "connections."
        ),
        affected_artifact="extraction_blueprint",
        affected_mapping_ids=[f"object_mapping:{object_type}"],
        affected_object_types=[object_type],
        location=f"event_to_object_mappings:{object_type}",
        suggested_repair_target="agent3_blueprint",
        observed={
            "object_role": object_role,
            "current_connected_activities": [],
            "expected_lifecycle_coverage": expected,
        },
        expected={"minimum_connected_activity_count": 1},
        likely_root_cause="agent3_mapping",
        supported_repair_strategies=["targeted_llm_patch", "human_review"],
        blocking=False,
    )


def _find_fk_paths(
    evidence_catalog: SchemaEvidenceCatalog,
    source_table: str,
    target_table: str,
) -> list[ForeignKeyPathEvidence]:
    if source_table == target_table:
        return [
            ForeignKeyPathEvidence(
                path_tables=[source_table],
                automatic_repair_eligible=True,
            )
        ]
    return [
        ForeignKeyPathEvidence(
            path_tables=candidate.path_tables,
            join_conditions=[step.condition for step in candidate.steps],
            directions=[step.direction for step in candidate.steps],
            potential_fan_out_risk=candidate.potential_fan_out_risk,
            path_candidate_id=candidate.evidence_id,
            automatic_repair_eligible=candidate.automatic_repair_eligible,
        )
        for candidate in evidence_catalog.paths_between(source_table, target_table)
        if candidate.shortest_path
    ]


def _join_direction(paths: list[ForeignKeyPathEvidence]) -> str:
    if not paths:
        return "none"
    if all(not path.directions for path in paths):
        return "same_table"
    directions = {direction for path in paths for direction in path.directions}
    if directions == {"forward"}:
        return "forward"
    if directions == {"reverse"}:
        return "reverse"
    return "mixed"


def _deduplicate_issues(issues: list[ValidationIssue]) -> list[ValidationIssue]:
    return list({issue.issue_id: issue for issue in issues}.values())
