"""Evidence-first disposition for validation issues.

Resolution is deliberately separate from repair.  In particular,
``acquire_evidence`` describes a prerequisite for a later decision and is not a
``RepairStrategy``.
"""

from __future__ import annotations

import re
from enum import StrEnum

from pydantic import Field

from app.domain.models import (
    ArtifactModel,
    ExtractionBlueprint,
    RepairStrategy,
    SchemaContext,
    ValidationIssue,
)
from app.evidence.models import (
    EvidenceNeed,
    EvidencePriority,
    EvidenceQuestionType,
    EvidenceResultShape,
    EvidenceStage,
)
from app.evidence.signatures import stable_signature
from app.validation.coverage_evidence import coverage_evidence_needs
from app.validation.repair_taxonomy import (
    EvidenceConfidence,
    blueprint_repair_decision,
    issue_evidence_confidence,
)


class ResolutionAction(StrEnum):
    ACQUIRE_EVIDENCE = "acquire_evidence"
    DETERMINISTIC_REPAIR = "deterministic_repair"
    TARGETED_LLM_REPAIR = "targeted_llm_repair"
    FUTURE_HUMAN_REVIEW = "future_human_review"
    TERMINAL_BLOCKER = "terminal_blocker"
    ACCEPT_WARNING = "accept_warning"


class EvidenceSufficiency(StrEnum):
    NOT_REQUIRED = "not_required"
    SUFFICIENT = "sufficient"
    INSUFFICIENT = "insufficient"
    UNAVAILABLE = "unavailable"


class EvidenceResolutionRoute(ArtifactModel):
    issue_id: str
    issue_code: str
    action: ResolutionAction
    evidence_sufficiency: EvidenceSufficiency
    evidence_confidence: EvidenceConfidence
    repair_strategy: RepairStrategy | None = None
    evidence_needs: list[EvidenceNeed] = Field(default_factory=list)
    reason: str
    automatic: bool = False


class EvidenceResolutionReport(ArtifactModel):
    routes: list[EvidenceResolutionRoute] = Field(default_factory=list)
    taxonomy_version: str = "1.0"

    @property
    def repairable_issue_ids(self) -> set[str]:
        return {
            route.issue_id
            for route in self.routes
            if route.action
            in {
                ResolutionAction.DETERMINISTIC_REPAIR,
                ResolutionAction.TARGETED_LLM_REPAIR,
            }
        }

    @property
    def pending_evidence_needs(self) -> list[EvidenceNeed]:
        return [
            need
            for route in self.routes
            if route.action is ResolutionAction.ACQUIRE_EVIDENCE
            for need in route.evidence_needs
        ]


_ALWAYS_REVIEW_CODES = frozenset(
    {
        "ambiguous_reachable_e2o",
        "mapping_excessive_fanout",
        "o2o_predicate_unknown",
        "primary_object_reachable_e2o_missing",
        "relation_path_candidate_endpoint_mismatch",
        "relation_path_candidate_join_mismatch",
        "relation_path_candidate_unknown",
    }
)

_RELATION_EVIDENCE_CODES = frozenset(
    {
        "context_object_low_e2o",
        "e2o_relation_potentially_overbroad",
        "expected_lifecycle_event_missing",
        "lifecycle_object_without_events",
        "reachable_context_e2o_missing",
        "relation_join_path_required",
        "relation_path_candidate_missing",
    }
)

_ATTRIBUTE_EVIDENCE_CODES = frozenset(
    {
        "attribute_scope_suspicious",
        "attribute_scope_rationale_missing",
        "attribute_temporal_behavior_unresolved",
    }
)

_TABLE_KEYS = frozenset(
    {
        "event_source_table",
        "object_source_table",
        "source_table",
        "target_table",
    }
)
_COLUMN_REFERENCE = re.compile(
    r"(?<![A-Za-z0-9_])([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)"
)


class EvidenceResolutionRouter:
    """Route validation issues without weakening validator conclusions."""

    def route_report(
        self,
        issues: list[ValidationIssue],
        *,
        schema_context: SchemaContext | None = None,
        blueprint: ExtractionBlueprint | None = None,
    ) -> EvidenceResolutionReport:
        return EvidenceResolutionReport(
            routes=[
                self.route_issue(
                    issue,
                    schema_context=schema_context,
                    blueprint=blueprint,
                )
                for issue in issues
            ]
        )

    def route_issue(
        self,
        issue: ValidationIssue,
        *,
        schema_context: SchemaContext | None = None,
        blueprint: ExtractionBlueprint | None = None,
    ) -> EvidenceResolutionRoute:
        confidence = issue_evidence_confidence(issue)
        decision = blueprint_repair_decision(
            issue,
            schema_context=schema_context,
            blueprint=blueprint,
        )

        catalog_e2o_path_repair = (
            issue.code == "relation_path_candidate_endpoint_mismatch"
            and decision.strategy is RepairStrategy.TARGETED_LLM_PATCH
            and decision.automatic
        )
        if catalog_e2o_path_repair:
            confidence = decision.confidence
        if (issue.code in _ALWAYS_REVIEW_CODES and not catalog_e2o_path_repair
            or _has_ambiguity_or_fanout(issue)):
            return self._route(
                issue,
                ResolutionAction.FUTURE_HUMAN_REVIEW,
                confidence,
                EvidenceSufficiency.INSUFFICIENT,
                reason=(
                    "Ambiguity or fan-out remains a strict semantic abstention; "
                    "the future Human Review capability is not implemented."
                ),
            )

        if (
            decision.strategy is RepairStrategy.DETERMINISTIC_PATCH
            and decision.automatic
        ):
            return self._route(
                issue,
                ResolutionAction.DETERMINISTIC_REPAIR,
                confidence,
                EvidenceSufficiency.NOT_REQUIRED,
                repair_strategy=RepairStrategy.DETERMINISTIC_PATCH,
                reason=decision.reason,
                automatic=True,
            )

        if decision.strategy is RepairStrategy.TARGETED_LLM_PATCH:
            if decision.automatic and _evidence_is_sufficient(issue, confidence):
                return self._route(
                    issue,
                    ResolutionAction.TARGETED_LLM_REPAIR,
                    confidence,
                    EvidenceSufficiency.SUFFICIENT,
                    repair_strategy=RepairStrategy.TARGETED_LLM_PATCH,
                    reason=(
                        "Bounded semantic repair is permitted because the issue "
                        "contains sufficient decision evidence."
                    ),
                    automatic=True,
                )
            needs = coverage_evidence_needs(issue, schema_context)
            if not needs:
                need = _compile_evidence_need(issue, schema_context, blueprint)
                needs = [need] if need is not None else []
            if needs:
                return self._route(
                    issue,
                    ResolutionAction.ACQUIRE_EVIDENCE,
                    confidence,
                    EvidenceSufficiency.INSUFFICIENT,
                    evidence_needs=needs,
                    reason=(
                        "The semantic patch lacks sufficient evidence; acquire the "
                        "typed deterministic probe before considering LLM repair."
                    ),
                )
            return self._route(
                issue,
                (
                    ResolutionAction.TERMINAL_BLOCKER
                    if issue.blocking
                    else ResolutionAction.FUTURE_HUMAN_REVIEW
                ),
                confidence,
                EvidenceSufficiency.UNAVAILABLE,
                reason=(
                    "No safe deterministic evidence request can be compiled from "
                    "the issue; targeted LLM repair is therefore not permitted."
                ),
            )

        if decision.strategy is RepairStrategy.HUMAN_REVIEW:
            return self._route(
                issue,
                ResolutionAction.FUTURE_HUMAN_REVIEW,
                confidence,
                EvidenceSufficiency.INSUFFICIENT,
                reason=decision.reason,
            )

        if issue.blocking:
            return self._route(
                issue,
                ResolutionAction.TERMINAL_BLOCKER,
                confidence,
                EvidenceSufficiency.UNAVAILABLE,
                reason=(
                    "The blocking issue has no safe automatic evidence or repair route."
                ),
            )
        return self._route(
            issue,
            ResolutionAction.ACCEPT_WARNING,
            confidence,
            EvidenceSufficiency.NOT_REQUIRED,
            reason="The non-blocking warning has no supported automatic action.",
        )

    @staticmethod
    def _route(
        issue: ValidationIssue,
        action: ResolutionAction,
        confidence: EvidenceConfidence,
        sufficiency: EvidenceSufficiency,
        *,
        reason: str,
        repair_strategy: RepairStrategy | None = None,
        evidence_needs: list[EvidenceNeed] | None = None,
        automatic: bool = False,
    ) -> EvidenceResolutionRoute:
        return EvidenceResolutionRoute(
            issue_id=issue.issue_id,
            issue_code=issue.code,
            action=action,
            evidence_sufficiency=sufficiency,
            evidence_confidence=confidence,
            repair_strategy=repair_strategy,
            evidence_needs=evidence_needs or [],
            reason=reason,
            automatic=automatic,
        )


def _evidence_is_sufficient(
    issue: ValidationIssue,
    confidence: EvidenceConfidence,
) -> bool:
    if confidence == "high":
        return True
    if (
        issue.code
        in {
            "candidate_event_missing_in_blueprint",
            "candidate_object_missing_in_blueprint",
        }
        and confidence == "medium"
    ):
        return True
    if confidence != "medium":
        return False
    return any(
        evidence.evidence_type
        in {"source_data", "execution_result", "statistical_summary", "human_input"}
        for evidence in issue.evidence
    )


def _compile_evidence_need(
    issue: ValidationIssue,
    schema_context: SchemaContext | None,
    blueprint: ExtractionBlueprint | None,
) -> EvidenceNeed | None:
    if issue.code not in _RELATION_EVIDENCE_CODES | _ATTRIBUTE_EVIDENCE_CODES:
        return None
    tables, columns, path_candidate_ids = _issue_sources(
        issue,
        schema_context,
        blueprint,
    )
    if not tables:
        return None
    question_type = (
        EvidenceQuestionType.TOP_VALUES
        if issue.code in _ATTRIBUTE_EVIDENCE_CODES
        else EvidenceQuestionType.FAN_OUT
        if "fanout" in issue.code or "overbroad" in issue.code
        else EvidenceQuestionType.RELATION_COVERAGE
    )
    result_shape = (
        EvidenceResultShape.DISTRIBUTION
        if question_type is EvidenceQuestionType.TOP_VALUES
        else EvidenceResultShape.RELATION_METRICS
    )
    signature = stable_signature(
        {
            "issue_id": issue.issue_id,
            "question_type": question_type,
            "tables": tables,
            "columns": columns,
            "path_candidate_ids": path_candidate_ids,
        }
    )
    return EvidenceNeed(
        need_id=f"validation-{signature.removeprefix('sha256:')[:24]}",
        stage=EvidenceStage.VALIDATION,
        requesting_component="validation_resolution_router",
        question_type=question_type,
        question=f"What bounded database evidence resolves '{issue.code}'?",
        rationale=issue.message,
        triggering_issue_ids=[issue.issue_id],
        decision_to_support=(
            "Determine whether a later bounded Blueprint repair is evidence-backed."
        ),
        tables=tables,
        columns=columns,
        join_path_candidate_ids=path_candidate_ids,
        expected_result_shape=result_shape,
        priority=(
            EvidencePriority.BLOCKING if issue.blocking else EvidencePriority.HIGH
        ),
        confidence_before=(
            {"high": 0.9, "medium": 0.6, "low": 0.3}.get(
                issue_evidence_confidence(issue)
            )
        ),
        blocking=issue.blocking,
    )


def _issue_sources(
    issue: ValidationIssue,
    schema_context: SchemaContext | None,
    blueprint: ExtractionBlueprint | None,
) -> tuple[list[str], dict[str, list[str]], list[str]]:
    known_tables = (
        {table.name for table in schema_context.tables}
        if schema_context is not None
        else set()
    )
    tables: set[str] = set()
    columns: dict[str, set[str]] = {}
    path_ids: set[str] = set()

    def inspect(value: object) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                if key in _TABLE_KEYS and isinstance(item, str):
                    tables.add(item)
                elif key == "path_tables" and isinstance(item, list):
                    tables.update(str(table) for table in item)
                elif key in {"path_candidate_id", "evidence_id"} and isinstance(
                    item, str
                ):
                    if item.startswith("path-") or "path" in item:
                        path_ids.add(item)
                inspect(item)
        elif isinstance(value, list):
            for item in value:
                inspect(item)
        elif isinstance(value, str):
            for table, column in _COLUMN_REFERENCE.findall(value):
                tables.add(table)
                columns.setdefault(table, set()).add(column)

    inspect(issue.observed)
    for evidence in issue.evidence:
        inspect(evidence.value)
        inspect(evidence.location)

    if blueprint is not None:
        observed = issue.observed if isinstance(issue.observed, dict) else {}
        event_type = observed.get("event_type")
        object_type = observed.get("object_type")
        for mapping in blueprint.event_mappings:
            if event_type == mapping.event_type:
                tables.add(mapping.source_table)
                inspect(mapping.event_id_expression)
                inspect(mapping.timestamp_expression)
        for mapping in blueprint.object_mappings:
            if object_type == mapping.object_type or (
                object_type is None
                and mapping.object_type in issue.affected_object_types
            ):
                tables.add(mapping.source_table)
                inspect(mapping.object_id_expression)
        for mapping in blueprint.attribute_mappings:
            mapping_id = (
                f"attribute_mapping:{mapping.target_scope}:"
                f"{mapping.target_type}:{mapping.attribute_name}"
            )
            if mapping_id in issue.affected_mapping_ids:
                inspect(mapping.source_expression)

    if known_tables:
        tables &= known_tables
        columns = {
            table: values for table, values in columns.items() if table in known_tables
        }
    ordered_tables = sorted(tables)
    return (
        ordered_tables,
        {
            table: sorted(columns.get(table, set()))
            for table in ordered_tables
            if columns.get(table)
        },
        sorted(path_ids),
    )


def _has_ambiguity_or_fanout(issue: ValidationIssue) -> bool:
    normalized = issue.code.casefold()
    if "ambigu" in normalized or "fanout" in normalized or "fan_out" in normalized:
        return True
    observed = issue.observed if isinstance(issue.observed, dict) else {}
    ambiguity_count = observed.get("ambiguity_count", 0)
    try:
        multiple_paths = int(ambiguity_count or 0) > 1
    except (TypeError, ValueError):
        multiple_paths = True
    return bool(observed.get("potential_fan_out_risk") or multiple_paths)
