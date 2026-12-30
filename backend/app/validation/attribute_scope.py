"""Generic evidence-based lint for Blueprint attribute scope decisions."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from app.domain.models import (
    AttributeMapping,
    AttributeSemanticRole,
    AttributeTemporalBehavior,
    ExtractionBlueprint,
    SchemaContext,
    ValidationIssue,
)

_COLUMN_REFERENCE = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)\b"
)
_ACTION_TOKENS = frozenset(
    {
        "approve",
        "approved",
        "confirm",
        "confirmed",
        "dispatch",
        "dispatched",
        "execute",
        "executed",
        "issue",
        "issued",
        "receive",
        "received",
        "register",
        "registered",
        "send",
        "sent",
    }
)
_CHANNEL_TOKENS = frozenset({"channel", "method", "mode", "via"})
_LOCATION_TOKENS = frozenset({"facility", "location", "site", "station", "warehouse"})
_MEASURE_TOKENS = frozenset(
    {"amount", "currency", "price", "quantity", "total", "value"}
)
_REFERENCE_TOKENS = frozenset({"item", "material", "product", "reference"})
_STATE_TOKENS = frozenset({"phase", "state", "status"})


@dataclass(frozen=True)
class AttributeScopeAssessment:
    expected_scope: Literal["event", "object"] | None
    semantic_role: AttributeSemanticRole
    temporal_behavior: AttributeTemporalBehavior
    confidence: Literal["high", "medium", "low"]
    rationale: str
    evidence_references: tuple[str, ...]


class AttributeScopeValidator:
    """Lint attribute semantics without dataset-specific table/column allowlists."""

    def validate(
        self,
        schema_context: SchemaContext,
        blueprint: ExtractionBlueprint,
    ) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []
        for mapping in blueprint.attribute_mappings:
            assessment = _assess_attribute(mapping, blueprint)
            mapping_id = _mapping_id(mapping)
            location = (
                f"attribute:{mapping.target_scope}:{mapping.target_type}:"
                f"{mapping.attribute_name}"
            )
            if not mapping.scope_rationale:
                issues.append(
                    _issue(
                        issue_id=f"attribute-scope-rationale-missing-{_slug(location)}",
                        code="attribute_scope_rationale_missing",
                        message=(
                            f"Attribute '{mapping.attribute_name}' has no explicit "
                            "scope rationale."
                        ),
                        location=location,
                        mapping_id=mapping_id,
                        observed={"scope_rationale": None},
                        expected={"scope_rationale_recorded": True},
                        assessment=assessment,
                    )
                )
            if mapping.temporal_behavior == "unresolved":
                issues.append(
                    _issue(
                        issue_id=(
                            f"attribute-temporal-behavior-unresolved-{_slug(location)}"
                        ),
                        code="attribute_temporal_behavior_unresolved",
                        message=(
                            f"Attribute '{mapping.attribute_name}' does not declare "
                            "stable, time-varying, or event-specific behavior."
                        ),
                        location=location,
                        mapping_id=mapping_id,
                        observed={"temporal_behavior": "unresolved"},
                        expected={"temporal_behavior": assessment.temporal_behavior},
                        assessment=assessment,
                    )
                )

            scope_mismatch = (
                assessment.expected_scope is not None
                and assessment.expected_scope != mapping.target_scope
                and assessment.confidence in {"high", "medium"}
            )
            temporal_mismatch = (
                mapping.temporal_behavior != "unresolved"
                and assessment.temporal_behavior != "unresolved"
                and mapping.temporal_behavior != assessment.temporal_behavior
                and assessment.confidence == "high"
            )
            if scope_mismatch or temporal_mismatch:
                issues.append(
                    _issue(
                        issue_id=f"attribute-scope-suspicious-{_slug(location)}",
                        code="attribute_scope_suspicious",
                        message=(
                            f"Attribute '{mapping.attribute_name}' is mapped as "
                            f"{mapping.target_scope}, while generic schema evidence "
                            f"supports {assessment.expected_scope or 'unresolved'} "
                            "scope or different temporal behavior."
                        ),
                        location=location,
                        mapping_id=mapping_id,
                        observed={
                            "target_scope": mapping.target_scope,
                            "semantic_role": mapping.semantic_role,
                            "temporal_behavior": mapping.temporal_behavior,
                        },
                        expected={
                            "target_scope": assessment.expected_scope,
                            "semantic_role": assessment.semantic_role,
                            "temporal_behavior": assessment.temporal_behavior,
                        },
                        assessment=assessment,
                    )
                )
        return issues


def _assess_attribute(
    mapping: AttributeMapping,
    blueprint: ExtractionBlueprint,
) -> AttributeScopeAssessment:
    references = _COLUMN_REFERENCE.findall(mapping.source_expression)
    evidence = tuple(f"schema:{table}.{column}" for table, column in references)
    if len(references) != 1:
        return AttributeScopeAssessment(
            expected_scope=None,
            semantic_role="unresolved",
            temporal_behavior="unresolved",
            confidence="low",
            rationale=(
                "The source expression does not identify exactly one source column."
            ),
            evidence_references=evidence,
        )
    source_table, source_column = references[0]
    tokens = set(_tokens(f"{mapping.attribute_name} {source_column}"))
    action_bound = bool(tokens & _ACTION_TOKENS)
    object_targets = sorted(
        object_mapping.object_type
        for object_mapping in blueprint.object_mappings
        if object_mapping.source_table == source_table
    )
    event_targets = sorted(
        event_mapping.event_type
        for event_mapping in blueprint.event_mappings
        if event_mapping.source_table == source_table
    )
    evidence = (
        *evidence,
        *(f"object_mapping:{target}" for target in object_targets),
        *(f"event_mapping:{target}" for target in event_targets),
    )

    # A literal identifier already attached to this occurrence through E2O may
    # also be retained as event payload. The presence of objects anchored on the
    # same stream (including embedded references) is not evidence against that
    # explicit use. This does not validate the E2O endpoint or infer persistence.
    if (
        mapping.target_scope == "event"
        and mapping.target_type in event_targets
        and mapping.semantic_role == "reference"
        and mapping.temporal_behavior == "event_specific"
        and _COLUMN_REFERENCE.fullmatch(mapping.source_expression.strip())
    ):
        for relation in blueprint.event_to_object_mappings:
            if (
                relation.event_type == mapping.target_type
                and relation.join_path is None
                and relation.object_type
                in {item.object_type for item in blueprint.object_mappings}
                and _COLUMN_REFERENCE.fullmatch(relation.object_id_expression.strip())
                and _COLUMN_REFERENCE.findall(relation.object_id_expression)
                == references
            ):
                return AttributeScopeAssessment(
                    expected_scope="event",
                    semantic_role="reference",
                    temporal_behavior="event_specific",
                    confidence="high",
                    rationale=(
                        "The event payload retains the exact scalar object "
                        "reference already attached to this event by a direct "
                        "E2O mapping; no object history is asserted."
                    ),
                    evidence_references=(
                        *evidence,
                        f"e2o_mapping:{relation.event_type}:{relation.object_type}",
                    ),
                )

    if source_column.casefold().endswith("_by"):
        return _event_assessment(
            "actor",
            "An *_by column identifies the actor of a recorded operation.",
            evidence,
            event_targets,
        )
    if "via" in tokens or (action_bound and tokens & _CHANNEL_TOKENS):
        return _event_assessment(
            "channel",
            "The action-bound channel describes how one operation occurred.",
            evidence,
            event_targets,
        )
    if action_bound and tokens & _LOCATION_TOKENS:
        return _event_assessment(
            "location",
            "The action-bound location describes where one operation occurred.",
            evidence,
            event_targets,
        )
    if tokens & _STATE_TOKENS:
        return _object_assessment(
            "state",
            "State/status is an entity property that may change over time.",
            evidence,
            object_targets,
            temporal_behavior="time_varying",
        )
    if tokens & _MEASURE_TOKENS:
        return _object_assessment(
            "measure",
            "A business measure belongs to the persistent source entity unless "
            "operation-specific evidence says otherwise.",
            evidence,
            object_targets,
        )
    if tokens & _REFERENCE_TOKENS:
        return _object_assessment(
            "reference",
            "The value describes or references the persistent source entity.",
            evidence,
            object_targets,
        )
    if object_targets:
        return AttributeScopeAssessment(
            expected_scope="object",
            semantic_role="descriptive_property",
            temporal_behavior="stable",
            confidence="medium",
            rationale=(
                "A same-table object mapping exists and no occurrence-specific "
                "actor, channel, location, or action evidence was found."
            ),
            evidence_references=evidence,
        )
    return AttributeScopeAssessment(
        expected_scope=None,
        semantic_role="unresolved",
        temporal_behavior="event_specific" if action_bound else "unresolved",
        confidence="low",
        rationale="Schema evidence does not uniquely determine attribute scope.",
        evidence_references=evidence,
    )


def _event_assessment(
    role: AttributeSemanticRole,
    rationale: str,
    evidence: tuple[str, ...],
    event_targets: list[str],
) -> AttributeScopeAssessment:
    return AttributeScopeAssessment(
        expected_scope="event" if event_targets else None,
        semantic_role=role,
        temporal_behavior="event_specific",
        confidence="high" if event_targets else "medium",
        rationale=rationale,
        evidence_references=evidence,
    )


def _object_assessment(
    role: AttributeSemanticRole,
    rationale: str,
    evidence: tuple[str, ...],
    object_targets: list[str],
    *,
    temporal_behavior: AttributeTemporalBehavior = "stable",
) -> AttributeScopeAssessment:
    return AttributeScopeAssessment(
        expected_scope="object" if object_targets else None,
        semantic_role=role,
        temporal_behavior=temporal_behavior,
        confidence="high" if object_targets else "medium",
        rationale=rationale,
        evidence_references=evidence,
    )


def _issue(
    *,
    issue_id: str,
    code: str,
    message: str,
    location: str,
    mapping_id: str,
    observed: dict[str, object],
    expected: dict[str, object],
    assessment: AttributeScopeAssessment,
) -> ValidationIssue:
    return ValidationIssue(
        issue_id=issue_id,
        category="blueprint_consistency_validation",
        severity="warning",
        stage="agent3_blueprint",
        code=code,
        message=message,
        location=location,
        affected_artifact="extraction_blueprint",
        affected_mapping_ids=[mapping_id],
        suggested_repair_target="agent3_blueprint",
        observed=observed,
        expected=expected,
        evidence=[
            {
                "evidence_type": "source_schema",
                "source_artifact": "schema_context",
                "location": mapping_id,
                "value": {
                    "confidence": assessment.confidence,
                    "rationale": assessment.rationale,
                    "evidence_references": list(assessment.evidence_references),
                },
            }
        ],
        likely_root_cause="agent3_mapping",
        supported_repair_strategies=["targeted_llm_patch", "human_review"],
        blocking=False,
    )


def _mapping_id(mapping: AttributeMapping) -> str:
    return (
        f"attribute_mapping:{mapping.target_scope}:{mapping.target_type}:"
        f"{mapping.attribute_name}"
    )


def _tokens(value: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", value.casefold())


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.casefold()).strip("-") or "unnamed"
