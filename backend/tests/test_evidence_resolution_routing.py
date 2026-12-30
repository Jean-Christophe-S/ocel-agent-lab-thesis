from app.domain.models import ValidationIssue
from app.validation import (
    EvidenceResolutionReport,
    EvidenceResolutionRouter,
    ResolutionAction,
)


def test_missing_semantic_evidence_routes_to_acquisition_not_llm_repair() -> None:
    issue = _issue(
        code="reachable_context_e2o_missing",
        strategies=["targeted_llm_patch", "human_review"],
        evidence=[
            {
                "evidence_type": "source_schema",
                "source_artifact": "blueprint_coverage_report",
                "value": {
                    "confidence": "low",
                    "event_source_table": "events",
                    "object_source_table": "orders",
                    "discovered_fk_paths": [
                        {
                            "path_candidate_id": "path-events-orders",
                            "path_tables": ["events", "orders"],
                            "join_conditions": [
                                "events.order_id = orders.order_id"
                            ],
                        }
                    ],
                },
            }
        ],
    )

    route = EvidenceResolutionRouter().route_issue(issue)

    assert route.action == ResolutionAction.ACQUIRE_EVIDENCE
    assert route.repair_strategy is None
    assert route.automatic is False
    assert route.evidence_sufficiency == "insufficient"
    assert len(route.evidence_needs) == 1
    need = route.evidence_needs[0]
    assert need.stage == "validation"
    assert need.question_type == "relation_coverage"
    assert need.tables == ["events", "orders"]
    assert need.join_path_candidate_ids == ["path-events-orders"]
    assert need.triggering_issue_ids == [issue.issue_id]


def test_sufficient_data_evidence_allows_bounded_targeted_llm_repair() -> None:
    issue = _issue(
        code="reachable_context_e2o_missing",
        strategies=["targeted_llm_patch", "human_review"],
        evidence=[
            {
                "evidence_type": "statistical_summary",
                "source_artifact": "evidence/summary.json",
                "value": {
                    "confidence": "medium",
                    "event_source_table": "events",
                    "object_source_table": "orders",
                },
            }
        ],
    )

    route = EvidenceResolutionRouter().route_issue(issue)

    assert route.action == ResolutionAction.TARGETED_LLM_REPAIR
    assert route.repair_strategy == "targeted_llm_patch"
    assert route.evidence_sufficiency == "sufficient"
    assert route.automatic is True
    assert route.evidence_needs == []


def test_structural_normalization_remains_deterministic() -> None:
    issue = _issue(
        code="duplicate_event_id_expression",
        strategies=["deterministic_patch"],
        blocking=True,
    )

    route = EvidenceResolutionRouter().route_issue(issue)

    assert route.action == ResolutionAction.DETERMINISTIC_REPAIR
    assert route.repair_strategy == "deterministic_patch"
    assert route.evidence_sufficiency == "not_required"


def test_fanout_and_ambiguity_remain_strict_future_review_abstentions() -> None:
    issue = _issue(
        code="ambiguous_reachable_e2o",
        strategies=["targeted_llm_patch", "human_review"],
        observed={"ambiguity_count": 2, "potential_fan_out_risk": True},
    )

    route = EvidenceResolutionRouter().route_issue(issue)

    assert route.action == ResolutionAction.FUTURE_HUMAN_REVIEW
    assert route.automatic is False
    assert route.repair_strategy is None


def test_unsupported_blocker_and_warning_have_distinct_terminal_routes() -> None:
    router = EvidenceResolutionRouter()
    blocker = _issue(code="compiler_capability_gap", blocking=True)
    warning = _issue(code="informational_quality_signal", blocking=False)

    assert router.route_issue(blocker).action == ResolutionAction.TERMINAL_BLOCKER
    assert router.route_issue(warning).action == ResolutionAction.ACCEPT_WARNING


def test_resolution_report_serializes_and_exposes_only_repairable_issues() -> None:
    issues = [
        _issue(
            code="duplicate_event_id_expression",
            strategies=["deterministic_patch"],
            blocking=True,
        ),
        _issue(code="informational_quality_signal", blocking=False),
    ]
    report = EvidenceResolutionRouter().route_report(issues)

    restored = EvidenceResolutionReport.from_json(report.to_json())

    assert restored == report
    assert restored.repairable_issue_ids == {issues[0].issue_id}
    assert restored.pending_evidence_needs == []


def _issue(
    *,
    code: str,
    strategies: list[str] | None = None,
    evidence: list[dict[str, object]] | None = None,
    observed: object = None,
    blocking: bool = False,
) -> ValidationIssue:
    return ValidationIssue(
        issue_id=f"issue-{code}",
        category="blueprint_consistency_validation",
        severity="error" if blocking else "warning",
        stage="agent3_blueprint",
        code=code,
        message=f"Synthetic {code} issue.",
        affected_artifact="extraction_blueprint",
        suggested_repair_target="agent3_blueprint",
        observed=observed,
        evidence=evidence or [],
        likely_root_cause="agent3_mapping",
        supported_repair_strategies=strategies or [],
        blocking=blocking,
    )
