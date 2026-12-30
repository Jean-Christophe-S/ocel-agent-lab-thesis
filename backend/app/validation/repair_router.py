from enum import StrEnum

from app.domain.models import (
    ArtifactModel,
    RepairStrategy,
    RepairTarget,
    RootCauseCategory,
    ValidationIssue,
    ValidationReport,
)
from app.validation.repair_taxonomy import issue_evidence_confidence


class RoutingSource(StrEnum):
    ROOT_CAUSE = "root_cause"
    EXPLICIT_TARGET = "explicit_target"
    ISSUE_CODE = "issue_code"
    ISSUE_CATEGORY = "issue_category"
    LEGACY_TEXT_FALLBACK = "legacy_text_fallback"
    SAFETY_FALLBACK = "safety_fallback"


class RepairRoute(ArtifactModel):
    """Typed routing decision; it does not imply that a repair is implemented."""

    issue_id: str
    repair_target: RepairTarget
    repair_strategy: RepairStrategy
    reason: str
    automatic_repair_supported: bool
    routing_source: RoutingSource


class RepairRouter:
    """Route evidence-bearing issues by root cause before legacy heuristics."""

    _priority = {
        RepairTarget.AGENT4_TRANSLATION: 0,
        RepairTarget.AGENT3_BLUEPRINT: 1,
        RepairTarget.AGENT2_SELECTION: 2,
        RepairTarget.AGENT1_CANDIDATES: 3,
        RepairTarget.OCEL_EXPORT: 4,
        RepairTarget.SOURCE_DATA_REVIEW: 5,
        RepairTarget.HUMAN_REVIEW: 6,
        RepairTarget.NONE: 7,
    }
    _root_cause_targets = {
        RootCauseCategory.AGENT1_SCOPE: RepairTarget.AGENT1_CANDIDATES,
        RootCauseCategory.AGENT2_SELECTION: RepairTarget.AGENT2_SELECTION,
        RootCauseCategory.AGENT3_MAPPING: RepairTarget.AGENT3_BLUEPRINT,
        RootCauseCategory.AGENT4_TRANSLATION: RepairTarget.AGENT4_TRANSLATION,
        RootCauseCategory.SOURCE_DATA: RepairTarget.SOURCE_DATA_REVIEW,
        RootCauseCategory.OCEL_EXPORT: RepairTarget.OCEL_EXPORT,
        RootCauseCategory.AMBIGUOUS: RepairTarget.HUMAN_REVIEW,
    }

    def route_issue(self, issue: ValidationIssue) -> RepairRoute:
        if issue.likely_root_cause != RootCauseCategory.UNKNOWN:
            target = self._root_cause_targets[issue.likely_root_cause]
            reason = f"explicit root cause: {issue.likely_root_cause.value}"
            if issue.likely_root_cause == RootCauseCategory.AMBIGUOUS:
                reason = "explicit root cause is ambiguous; human review required"
            return self._route(
                issue,
                target,
                reason,
                RoutingSource.ROOT_CAUSE,
            )

        if issue.repair_target_is_explicit:
            return self._route(
                issue,
                issue.suggested_repair_target,
                "validator supplied an explicit repair target",
                RoutingSource.EXPLICIT_TARGET,
            )

        code_route = self._route_from_code(issue)
        if code_route is not None:
            return code_route

        category_route = self._route_from_category(issue)
        if category_route is not None:
            return category_route

        # Compatibility only: persisted issues created before typed root causes and
        # targets may contain routing clues solely in their ID, message, or location.
        legacy_route = self._route_from_legacy_text(issue)
        if legacy_route is not None:
            return legacy_route

        return self._route(
            issue,
            RepairTarget.HUMAN_REVIEW,
            "no safe typed or legacy route was found",
            RoutingSource.SAFETY_FALLBACK,
        )

    def route_report(self, validation_report: ValidationReport) -> list[RepairRoute]:
        routes = [self.route_issue(issue) for issue in validation_report.all_issues]
        return sorted(
            routes,
            key=lambda route: (
                self._priority.get(route.repair_target, 99),
                route.issue_id,
            ),
        )

    def primary_target(self, validation_report: ValidationReport) -> RepairTarget:
        routes = self.route_report(validation_report)
        if not routes:
            return RepairTarget.HUMAN_REVIEW
        return routes[0].repair_target

    def _route_from_code(self, issue: ValidationIssue) -> RepairRoute | None:
        if issue.code in {
            "duplicate_event_id_expression",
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
        }:
            return self._route(
                issue,
                RepairTarget.AGENT3_BLUEPRINT,
                "typed structural or semantic normalization belongs to Agent 3",
                RoutingSource.ISSUE_CODE,
                default_strategy=RepairStrategy.DETERMINISTIC_PATCH,
            )
        if issue.code == "context_object_low_e2o":
            return self._route(
                issue,
                RepairTarget.AGENT3_BLUEPRINT,
                "context-object E2O coverage is an Agent 3 mapping concern",
                RoutingSource.ISSUE_CODE,
                default_strategy=RepairStrategy.DETERMINISTIC_PATCH,
            )
        if issue.code == "duplicate_intermediate_event_ids":
            return self._route(
                issue,
                RepairTarget.AGENT3_BLUEPRINT,
                "intermediate duplicate IDs originate in event ID mappings",
                RoutingSource.ISSUE_CODE,
                default_strategy=RepairStrategy.DETERMINISTIC_PATCH,
            )

        if issue.code in {
            "ambiguous_reachable_e2o",
            "o2o_predicate_unknown",
            "relation_path_candidate_unknown",
            "relation_path_candidate_endpoint_mismatch",
            "relation_path_candidate_join_mismatch",
            "mapping_excessive_fanout",
            "e2o_qualifier_legacy_untyped",
            "e2o_qualifier_namespace_invalid",
        }:
            return self._route(
                issue,
                RepairTarget.HUMAN_REVIEW,
                "ambiguity, unknown semantics, or fan-out prevents safe repair",
                RoutingSource.ISSUE_CODE,
            )
        if issue.code in {
            "candidate_event_missing_in_blueprint",
            "reachable_context_e2o_missing",
            "primary_object_reachable_e2o_missing",
            "expected_lifecycle_event_missing",
            "lifecycle_object_without_events",
            "attribute_scope_suspicious",
            "attribute_scope_rationale_missing",
            "attribute_temporal_behavior_unresolved",
            "e2o_relation_potentially_overbroad",
            "o2o_predicate_generic",
        }:
            return self._route(
                issue,
                RepairTarget.AGENT3_BLUEPRINT,
                "semantic evidence supports only a bounded targeted patch",
                RoutingSource.ISSUE_CODE,
                default_strategy=RepairStrategy.TARGETED_LLM_PATCH,
            )

        normalized_code = issue.code.lower()
        if "ambigu" in normalized_code or "uncertain" in normalized_code:
            return self._route(
                issue,
                RepairTarget.HUMAN_REVIEW,
                "issue code identifies unresolved ambiguity",
                RoutingSource.ISSUE_CODE,
            )
        if "semantic-order-warning" in normalized_code:
            return self._route(
                issue,
                RepairTarget.HUMAN_REVIEW,
                "semantic order warnings require review",
                RoutingSource.ISSUE_CODE,
            )
        if "missing-timestamp" in normalized_code or "invalid-join" in normalized_code:
            return self._route(
                issue,
                RepairTarget.AGENT3_BLUEPRINT,
                "issue code identifies an Agent 3 mapping defect",
                RoutingSource.ISSUE_CODE,
            )
        if "missing-column" in normalized_code and "intermediate" in normalized_code:
            return self._route(
                issue,
                RepairTarget.AGENT4_TRANSLATION,
                "issue code identifies an intermediate SQL translation defect",
                RoutingSource.ISSUE_CODE,
            )
        if "sql-execution" in normalized_code:
            return self._route(
                issue,
                RepairTarget.AGENT4_TRANSLATION,
                "issue code identifies SQL execution or translation",
                RoutingSource.ISSUE_CODE,
            )
        if "ocel-export" in normalized_code:
            return self._route(
                issue,
                RepairTarget.OCEL_EXPORT,
                "issue code identifies deterministic OCEL export",
                RoutingSource.ISSUE_CODE,
            )
        return None

    def _route_from_category(self, issue: ValidationIssue) -> RepairRoute | None:
        if issue.category == "sql_validation":
            return self._route(
                issue,
                RepairTarget.AGENT4_TRANSLATION,
                "SQL validation category",
                RoutingSource.ISSUE_CATEGORY,
            )
        if issue.category == "blueprint_consistency_validation":
            return self._route(
                issue,
                RepairTarget.AGENT3_BLUEPRINT,
                "blueprint consistency category",
                RoutingSource.ISSUE_CATEGORY,
            )
        if issue.category == "ocel_structural_validation":
            return self._route(
                issue,
                RepairTarget.AGENT4_TRANSLATION,
                "intermediate OCEL structure category",
                RoutingSource.ISSUE_CATEGORY,
            )
        if issue.category == "semantic_process_validation":
            return self._route(
                issue,
                RepairTarget.HUMAN_REVIEW,
                "semantic process validation requires review",
                RoutingSource.ISSUE_CATEGORY,
            )
        return None

    def _route_from_legacy_text(self, issue: ValidationIssue) -> RepairRoute | None:
        issue_text = f"{issue.issue_id} {issue.message} {issue.location or ''}".lower()
        if "ambigu" in issue_text or "uncertain" in issue_text:
            return self._route(
                issue,
                RepairTarget.HUMAN_REVIEW,
                "legacy text indicates unresolved ambiguity",
                RoutingSource.LEGACY_TEXT_FALLBACK,
            )
        if "activity order" in issue_text:
            return self._route(
                issue,
                RepairTarget.HUMAN_REVIEW,
                "legacy text indicates semantic order review",
                RoutingSource.LEGACY_TEXT_FALLBACK,
            )
        if "syntax" in issue_text or "execution" in issue_text:
            return self._route(
                issue,
                RepairTarget.AGENT4_TRANSLATION,
                "legacy text indicates SQL syntax or execution",
                RoutingSource.LEGACY_TEXT_FALLBACK,
            )
        if "timestamp mapping" in issue_text or "join path" in issue_text:
            return self._route(
                issue,
                RepairTarget.AGENT3_BLUEPRINT,
                "legacy text indicates an Agent 3 mapping defect",
                RoutingSource.LEGACY_TEXT_FALLBACK,
            )
        if "missing intermediate column" in issue_text:
            return self._route(
                issue,
                RepairTarget.AGENT4_TRANSLATION,
                "legacy text indicates an intermediate SQL column defect",
                RoutingSource.LEGACY_TEXT_FALLBACK,
            )
        return None

    def _route(
        self,
        issue: ValidationIssue,
        target: RepairTarget,
        reason: str,
        source: RoutingSource,
        *,
        default_strategy: RepairStrategy | None = None,
    ) -> RepairRoute:
        strategy = self._choose_strategy(issue, target, default_strategy)
        return RepairRoute(
            issue_id=issue.issue_id,
            repair_target=target,
            repair_strategy=strategy,
            reason=reason,
            automatic_repair_supported=self._automatic_repair_supported(
                issue,
                target,
                strategy,
            ),
            routing_source=source,
        )

    @staticmethod
    def _choose_strategy(
        issue: ValidationIssue,
        target: RepairTarget,
        default_strategy: RepairStrategy | None,
    ) -> RepairStrategy:
        if target == RepairTarget.HUMAN_REVIEW:
            return RepairStrategy.HUMAN_REVIEW
        if target in {RepairTarget.NONE, RepairTarget.SOURCE_DATA_REVIEW}:
            return RepairStrategy.NO_REPAIR
        if issue.supported_repair_strategies:
            return issue.supported_repair_strategies[0]
        return default_strategy or RepairStrategy.REGENERATE_ARTIFACT

    @staticmethod
    def _automatic_repair_supported(
        issue: ValidationIssue,
        target: RepairTarget,
        strategy: RepairStrategy,
    ) -> bool:
        if target != RepairTarget.AGENT3_BLUEPRINT:
            return False
        if issue.code in {
            "ambiguous_reachable_e2o",
            "o2o_predicate_unknown",
            "mapping_excessive_fanout",
        }:
            return False
        confidence = issue_evidence_confidence(issue)
        if strategy == RepairStrategy.DETERMINISTIC_PATCH:
            return confidence == "high"
        if strategy == RepairStrategy.TARGETED_LLM_PATCH:
            return confidence in {"high", "medium"}
        return False
