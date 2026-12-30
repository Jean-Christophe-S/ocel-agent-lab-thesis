"""Evidence-based repair disposition shared by routing and workflow coordination."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from app.domain.models import (
    ExtractionBlueprint,
    RepairStrategy,
    SchemaContext,
    ValidationIssue,
)
from app.domain.relation_semantics import registered_inverse
from app.validation.schema_evidence import build_schema_evidence_catalog

EvidenceConfidence = Literal["high", "medium", "low", "unresolved"]


@dataclass(frozen=True)
class RepairDecision:
    strategy: RepairStrategy
    automatic: bool
    confidence: EvidenceConfidence
    reason: str


_STRUCTURAL_SOURCE_CODES = frozenset(
    {
        "duplicate_event_id_expression",
        "duplicate_materialized_event_id",
        "duplicate_materialized_object_id",
        "event_source_identity_missing",
        "event_source_identity_not_separate",
        "event_source_identity_not_primary_key",
    }
)
_E2O_ROLE_CODES = frozenset(
    {
        "e2o_role_key_missing",
        "e2o_role_key_unknown",
        "e2o_role_namespace_version_invalid",
    }
)
_O2O_REGISTERED_CODES = frozenset(
    {
        "o2o_inverse_predicate_mismatch",
        "o2o_direction_predicate_mismatch",
        "o2o_predicate_namespace_version_invalid",
    }
)
_O2O_ENDPOINT_CODES = frozenset(
    {
        "o2o_source_object_id_incompatible",
        "o2o_target_object_id_incompatible",
        "relation_join_path_required",
    }
)
_TARGETED_LLM_CODES = frozenset(
    {
        "semantic_interpretation_invalid",
        "json_o2o_neutral_contract_invalid",
        "activity_discriminator_unused",
        "activity_abstraction_undocumented",
        "activity_abstraction_unproven",
        "activity_abstraction_invalid",
        "value_expression_join_unresolved",
        "sql_preview_compilation_error",
        "source_time_contract_conflict",
        "semantic_attribute_unaccounted",
        "semantic_relation_unaccounted",
        "semantic_event_unaccounted",
        "semantic_table_unaccounted",
        "semantic_reference_unaccounted",
        "candidate_object_missing_in_blueprint",
        "candidate_event_missing_in_blueprint",
        "reachable_context_e2o_missing",
        "lifecycle_object_without_events",
        "attribute_scope_suspicious",
        "attribute_scope_rationale_missing",
        "attribute_temporal_behavior_unresolved",
        "e2o_relation_potentially_overbroad",
        "o2o_predicate_generic",
    }
)
_HUMAN_REVIEW_CODES = frozenset(
    {
        "ambiguous_reachable_e2o",
        "o2o_predicate_unknown",
        "relation_path_candidate_unknown",
        "relation_path_candidate_endpoint_mismatch",
        "relation_path_candidate_join_mismatch",
        "mapping_excessive_fanout",
    }
)


def blueprint_repair_decision(
    issue: ValidationIssue,
    *,
    schema_context: SchemaContext | None = None,
    blueprint: ExtractionBlueprint | None = None,
) -> RepairDecision:
    """Choose automatic versus review disposition without dataset-name rules."""

    confidence = issue_evidence_confidence(issue)
    if issue.code == "invalid_materialized_timestamp":
        from app.validation.grounded_patches import timestamp_correction_operations

        safe = False
        if schema_context is not None and blueprint is not None:
            try:
                safe = bool(timestamp_correction_operations(
                    schema_context, blueprint, issue
                ))
            except ValueError:
                pass
        if safe:
            return RepairDecision(
                RepairStrategy.DETERMINISTIC_PATCH, True, "high",
                "Existing source clock evidence and the explicit time policy "
                "determine a correction.",
            )
        return _human(confidence, "No grounded clock correction; never guess "
                      "units, zones or drop source events.")
    if schema_context is not None and blueprint is not None:
        from app.validation.explicit_citation_repair import (
            citation_only_correction,
            scoped_citation_mapping,
        )

        mapping = scoped_citation_mapping(schema_context, blueprint, issue)
        if mapping is not None:
            deterministic = (
                citation_only_correction(schema_context, mapping) is not None
            )
            return RepairDecision(
                RepairStrategy.DETERMINISTIC_PATCH
                if deterministic
                else RepairStrategy.TARGETED_LLM_PATCH,
                True,
                "high",
                "Both exact local endpoint citations are present; "
                "remove only unrelated citations."
                if deterministic
                else "One inspected explicit source contract needs targeted "
                "citation correction; preserve all mapping semantics.",
            )
    if schema_context is not None and blueprint is not None:
        from app.validation.grounded_patches import (
            declared_time_correction,
            matching_existing_path,
        )

        safe = False
        if issue.code == "declared_time_contract_mismatch":
            affected = set(issue.affected_mapping_ids)
            safe = any(
                "event_mapping:" + m.event_type in affected
                and declared_time_correction(schema_context, m) is not None
                for m in blueprint.event_mappings
            )
        elif issue.code == "relation_path_candidate_unknown":
            safe = matching_existing_path(schema_context, blueprint, issue) is not None
        if safe:
            return RepairDecision(
                RepairStrategy.DETERMINISTIC_PATCH,
                True,
                "high",
                "Exactly one declared contract or existing join match.",
            )
    if (
        issue.code == "relation_path_candidate_endpoint_mismatch"
        and schema_context is not None
        and blueprint is not None
    ):
        from app.validation.endpoint_extension import exact_endpoint_extension
        if exact_endpoint_extension(schema_context, blueprint, issue) is not None:
            return RepairDecision(
                RepairStrategy.DETERMINISTIC_PATCH,
                True,
                "high",
                "Exactly authored join prefix and one LEFT terminal declared FK "
                "to unique PK; identities and row multiplicity unchanged.",
            )
    if _has_fanout_or_ambiguity(issue):
        return _human(confidence, "Ambiguity or fan-out evidence prevents automation.")
    if issue.code == "relation_path_candidate_endpoint_mismatch":
        from app.validation.grounded_patches import e2o_endpoint_repair_candidates

        if (schema_context is not None and blueprint is not None
            and e2o_endpoint_repair_candidates(schema_context, blueprint, issue)):
            return RepairDecision(
                RepairStrategy.TARGETED_LLM_PATCH,
                True,
                "high",
                "Existing E2O identity has a declared catalog binding; a targeted "
                "proposal may select a complete path without changing that identity.",
            )
    if issue.code == "primary_object_reachable_e2o_missing":
        if _deterministic_lifecycle_evidence(issue):
            return RepairDecision(
                RepairStrategy.TARGETED_LLM_PATCH,
                True,
                confidence,
                "One safe path permits a focused semantic E2O proposal; "
                "reachability alone does not authorize deterministic insertion.",
            )
        return _human(confidence, "A unique non-fan-out path is required.")
    if issue.code in _HUMAN_REVIEW_CODES:
        return _human(confidence, "The issue taxonomy requires semantic review.")
    if issue.code in {
        "e2o_qualifier_legacy_untyped",
        "e2o_qualifier_namespace_invalid",
    }:
        return _human(
            confidence,
            "Legacy free text does not uniquely identify a registered object role.",
        )
    if issue.code in _STRUCTURAL_SOURCE_CODES:
        return RepairDecision(
            strategy=RepairStrategy.DETERMINISTIC_PATCH,
            automatic=True,
            confidence="high",
            reason="The repair is a structural identity normalization.",
        )
    if issue.code == "context_object_low_e2o":
        if _affected_object_role(issue, blueprint) == "context" and (
            _context_has_safe_missing_path(issue, schema_context, blueprint)
        ):
            return RepairDecision(
                strategy=RepairStrategy.DETERMINISTIC_PATCH,
                automatic=True,
                confidence="high",
                reason=(
                    "The typed context role and one safe schema path agree; the "
                    "coarse legacy heuristic alone is not sufficient."
                ),
            )
        return _human(
            confidence,
            "Low E2O count alone does not establish lifecycle participation.",
        )
    if issue.code == "expected_lifecycle_event_missing":
        if _deterministic_lifecycle_evidence(issue):
            return RepairDecision(
                strategy=RepairStrategy.DETERMINISTIC_PATCH,
                automatic=True,
                confidence="high",
                reason="One non-fan-out path and explicit lifecycle intent agree.",
            )
        if confidence in {"high", "medium"}:
            return RepairDecision(
                strategy=RepairStrategy.TARGETED_LLM_PATCH,
                automatic=True,
                confidence=confidence,
                reason="Lifecycle semantics require a bounded semantic patch.",
            )
        return _human(
            confidence,
            "Lifecycle intent lacks sufficient relation evidence for automation.",
        )
    if issue.code in _E2O_ROLE_CODES:
        role = _affected_object_role(issue, blueprint)
        if role in {"primary", "participating", "context", "resource", "reference"}:
            return RepairDecision(
                strategy=RepairStrategy.DETERMINISTIC_PATCH,
                automatic=True,
                confidence="high",
                reason="A typed object role uniquely determines the E2O role key.",
            )
        return _human(confidence, "The target object's semantic role is unresolved.")
    if issue.code in _O2O_REGISTERED_CODES:
        predicate = _affected_o2o_predicate(issue, blueprint)
        if predicate is not None and registered_inverse(predicate) is not None:
            return RepairDecision(
                strategy=RepairStrategy.DETERMINISTIC_PATCH,
                automatic=True,
                confidence="high",
                reason="The versioned predicate registry contains one inverse.",
            )
        return _human(confidence, "No unique registered inverse is available.")
    if issue.code in _O2O_ENDPOINT_CODES:
        disposition = _o2o_endpoint_path_disposition(
            issue,
            schema_context,
            blueprint,
        )
        if disposition == "deterministic":
            return RepairDecision(
                strategy=RepairStrategy.DETERMINISTIC_PATCH,
                automatic=True,
                confidence="high",
                reason=(
                    "The declared object identities and exactly one shortest "
                    "non-fan-out FK path determine a unique normalization."
                ),
            )
        if disposition == "targeted":
            return RepairDecision(
                strategy=RepairStrategy.TARGETED_LLM_PATCH,
                automatic=True,
                confidence="medium",
                reason=(
                    "Schema paths exist, but endpoint or path choice requires a "
                    "bounded evidence review."
                ),
            )
        return _human(
            confidence,
            "O2O endpoint identity or path evidence is absent or unsafe.",
        )
    if issue.code == "relation_path_candidate_missing":
        if _one_safe_path(issue, schema_context, blueprint):
            return RepairDecision(
                strategy=RepairStrategy.DETERMINISTIC_PATCH,
                automatic=True,
                confidence="high",
                reason="Exactly one shortest non-fan-out path candidate exists.",
            )
        return _human(
            confidence,
            "Relation component or path evidence is absent, ambiguous, or unsafe.",
        )
    if issue.code in _TARGETED_LLM_CODES:
        return RepairDecision(
            strategy=RepairStrategy.TARGETED_LLM_PATCH,
            automatic=confidence in {"high", "medium"},
            confidence=confidence,
            reason=(
                "The issue needs a bounded semantic decision from supplied evidence."
            ),
        )
    return RepairDecision(
        strategy=RepairStrategy.NO_REPAIR,
        automatic=False,
        confidence=confidence,
        reason="No supported repair operation is registered for this issue code.",
    )


def issue_evidence_confidence(issue: ValidationIssue) -> EvidenceConfidence:
    if issue.code in {
        "invalid_materialized_timestamp",
        "value_expression_join_unresolved",
        "sql_preview_compilation_error",
        "source_time_contract_conflict",
    }:
        # Confidence in the reproducible technical finding, not in any guessed join.
        return "high"
    for evidence in issue.evidence:
        if isinstance(evidence.value, dict):
            confidence = evidence.value.get("confidence")
            if confidence in {"high", "medium", "low"}:
                return confidence
            if evidence.value.get("deterministic_repair_safe") is True:
                return "high"
            if (
                evidence.value.get("plausible_fk_path_count") == 1
                and evidence.value.get("potential_fan_out_risk") is not True
            ):
                return "medium"
    if issue.code in (
        _STRUCTURAL_SOURCE_CODES
        | _E2O_ROLE_CODES
        | _O2O_REGISTERED_CODES
        | _O2O_ENDPOINT_CODES
    ):
        return "high"
    if (
        issue.code
        in {
            "candidate_event_missing_in_blueprint",
            "candidate_object_missing_in_blueprint",
        }
        and isinstance(issue.observed, dict)
        and isinstance(
            issue.observed.get("event_type") or issue.observed.get("object_type"), str
        )
    ):
        return "medium"
    if (
        issue.code == "context_object_low_e2o"
        and isinstance(issue.observed, dict)
        and issue.observed.get("object_role") == "context"
    ):
        return "high"
    return "unresolved"


def _has_fanout_or_ambiguity(issue: ValidationIssue) -> bool:
    if "ambigu" in issue.code or "fanout" in issue.code or "fan_out" in issue.code:
        return True
    if isinstance(issue.observed, dict):
        ambiguity_count = issue.observed.get("ambiguity_count")
        if issue.observed.get("potential_fan_out_risk") is True or (
            isinstance(ambiguity_count, (int, float)) and ambiguity_count > 1
        ):
            return True
    return any(
        isinstance(evidence.value, dict)
        and (
            evidence.value.get("potential_fan_out_risk") is True
            or evidence.value.get("ambiguous") is True
        )
        for evidence in issue.evidence
    )


def _deterministic_lifecycle_evidence(issue: ValidationIssue) -> bool:
    return any(
        isinstance(evidence.value, dict)
        and evidence.value.get("deterministic_repair_safe") is True
        and evidence.value.get("plausible_fk_path_count") == 1
        and evidence.value.get("potential_fan_out_risk") is not True
        for evidence in issue.evidence
    )


def _affected_object_role(
    issue: ValidationIssue,
    blueprint: ExtractionBlueprint | None,
) -> str | None:
    if blueprint is None:
        return None
    object_type = next(iter(issue.affected_object_types), None)
    if object_type is None and issue.affected_mapping_ids:
        mapping_id = issue.affected_mapping_ids[0]
        if mapping_id.startswith("e2o:"):
            parts = mapping_id.split(":", maxsplit=2)
            object_type = parts[2] if len(parts) == 3 else None
    mapping = next(
        (
            candidate
            for candidate in blueprint.object_mappings
            if candidate.object_type == object_type
        ),
        None,
    )
    return mapping.object_role if mapping is not None else None


def _affected_o2o_predicate(
    issue: ValidationIssue,
    blueprint: ExtractionBlueprint | None,
) -> str | None:
    if blueprint is None or not issue.affected_mapping_ids:
        return None
    mapping_id = issue.affected_mapping_ids[0]
    for mapping in blueprint.object_to_object_mappings:
        if (
            mapping_id
            == f"o2o:{mapping.source_object_type}:{mapping.target_object_type}"
        ):
            return mapping.relation_type
    return None


def _one_safe_path(
    issue: ValidationIssue,
    schema_context: SchemaContext | None,
    blueprint: ExtractionBlueprint | None,
) -> bool:
    if (
        schema_context is None
        or blueprint is None
        or len(issue.affected_mapping_ids) != 1
    ):
        return False
    mapping_id = issue.affected_mapping_ids[0]
    from app.validation.grounded_patches import unambiguous_relation_mappings

    # The legacy operation identifies its target by type pair. A unique schema
    # path cannot disambiguate parallel qualified relation components. Keep
    # those findings for an exact component edit rather than spending the
    # deterministic attempt on an operation which must reject that target.
    if mapping_id not in unambiguous_relation_mappings(blueprint):
        return False
    endpoints = None
    if mapping_id.startswith("e2o:"):
        _, event_type, object_type = mapping_id.split(":", maxsplit=2)
        event = next(
            (
                item
                for item in blueprint.event_mappings
                if item.event_type == event_type
            ),
            None,
        )
        obj = next(
            (
                item
                for item in blueprint.object_mappings
                if item.object_type == object_type
            ),
            None,
        )
        if event is not None and obj is not None:
            endpoints = (event.source_table, obj.source_table)
    elif mapping_id.startswith("o2o:"):
        _, source_type, target_type = mapping_id.split(":", maxsplit=2)
        objects = {item.object_type: item for item in blueprint.object_mappings}
        source = objects.get(source_type)
        target = objects.get(target_type)
        if source is not None and target is not None:
            endpoints = (source.source_table, target.source_table)
    if endpoints is None:
        return False
    paths = [
        path
        for path in build_schema_evidence_catalog(schema_context).paths_between(
            *endpoints
        )
        if path.shortest_path
        and path.automatic_repair_eligible
        and not path.potential_fan_out_risk
    ]
    return len(paths) == 1


def _o2o_endpoint_path_disposition(
    issue: ValidationIssue,
    schema_context: SchemaContext | None,
    blueprint: ExtractionBlueprint | None,
) -> Literal["deterministic", "targeted", "human"]:
    if schema_context is None or blueprint is None or not issue.affected_mapping_ids:
        return "human"
    mapping_id = issue.affected_mapping_ids[0]
    if not mapping_id.startswith("o2o:"):
        return "human"
    _, source_type, target_type = mapping_id.split(":", maxsplit=2)
    objects = {item.object_type: item for item in blueprint.object_mappings}
    relation = next(
        (
            item
            for item in blueprint.object_to_object_mappings
            if item.source_object_type == source_type
            and item.target_object_type == target_type
        ),
        None,
    )
    source = objects.get(source_type)
    target = objects.get(target_type)
    if relation is None or source is None or target is None:
        return "human"
    catalog = build_schema_evidence_catalog(schema_context)
    paths = catalog.paths_between(
        source.source_table,
        target.source_table,
    )
    safe = [
        path
        for path in paths
        if path.shortest_path
        and path.equal_shortest_path_count == 1
        and not path.ambiguous
        and path.automatic_repair_eligible
        and not path.potential_fan_out_risk
    ]
    # A sole, high-confidence path is enough to restore both endpoint identities
    # from their declared object mappings. Requiring the *broken* target endpoint
    # to already be compatible made safe inferred paths unreachable here.
    if len(safe) == 1:
        if relation.relation_source is not None:
            from app.validation.grounded_patches import unambiguous_relation_mappings
            from app.validation.o2o_endpoints import (
                explicit_composite_source_row_target,
            )

            if mapping_id not in unambiguous_relation_mappings(blueprint):
                return "human"
            if (
                explicit_composite_source_row_target(
                    schema_context, relation, source, target, safe[0], catalog
                )
                is None
            ):
                return "human"
        return "deterministic"
    reviewable = [
        path for path in paths if path.shortest_path and not path.potential_fan_out_risk
    ]
    return "targeted" if reviewable else "human"


def _context_has_safe_missing_path(
    issue: ValidationIssue,
    schema_context: SchemaContext | None,
    blueprint: ExtractionBlueprint | None,
) -> bool:
    if schema_context is None or blueprint is None:
        return False
    object_type = next(iter(issue.affected_object_types), None)
    object_mapping = next(
        (item for item in blueprint.object_mappings if item.object_type == object_type),
        None,
    )
    if object_mapping is None:
        return False
    existing_pairs = {
        (item.event_type, item.object_type)
        for item in blueprint.event_to_object_mappings
    }
    catalog = build_schema_evidence_catalog(schema_context)
    for event in blueprint.event_mappings:
        if (event.event_type, object_mapping.object_type) in existing_pairs:
            continue
        if event.source_table == object_mapping.source_table:
            return True
        candidates = [
            path
            for path in catalog.paths_between(
                event.source_table,
                object_mapping.source_table,
            )
            if path.shortest_path
            and path.automatic_repair_eligible
            and not path.potential_fan_out_risk
        ]
        if len(candidates) == 1:
            return True
    return False


def _human(confidence: EvidenceConfidence, reason: str) -> RepairDecision:
    return RepairDecision(
        strategy=RepairStrategy.HUMAN_REVIEW,
        automatic=False,
        confidence=confidence,
        reason=reason,
    )
