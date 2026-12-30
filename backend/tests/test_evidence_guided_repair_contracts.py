import json

from app.domain.models import RepairAttempt, ValidationIssue
from app.validation import RepairRouter


def test_old_validation_issue_json_still_loads() -> None:
    legacy_json = json.dumps(
        {
            "issue_id": "sql-execution-legacy",
            "category": "sql_validation",
            "severity": "error",
            "message": "SQL execution failed with a syntax error.",
            "location": "statement:0",
            "suggested_fix": "Regenerate the statement.",
            "blocking": True,
        }
    )

    issue = ValidationIssue.from_json(legacy_json)

    assert issue.stage == "agent4_sql"
    assert issue.code == "sql-execution-legacy"
    assert issue.suggested_repair_target == "agent4_translation"
    assert issue.repair_target_is_explicit is False
    assert issue.likely_root_cause == "unknown"
    assert issue.evidence == []
    assert issue.supported_repair_strategies == []


def test_validation_issue_evidence_fields_round_trip() -> None:
    issue = ValidationIssue(
        issue_id="blueprint-duplicate-event-id-expression",
        category="blueprint_consistency_validation",
        severity="error",
        message="Two mappings use the same event ID expression.",
        observed={
            "event_id_expression": "shipments.shipment_id",
            "event_types": ["Shipment Sent", "Shipment Delivered"],
        },
        expected={"unique_across_event_types": True},
        evidence=[
            {
                "evidence_type": "artifact_reference",
                "source_artifact": "extraction_blueprint",
                "location": "event_mappings.event_id_expression",
                "value": "shipments.shipment_id",
            }
        ],
        likely_root_cause="agent3_mapping",
        supported_repair_strategies=["deterministic_patch"],
        acceptance_criteria=[
            {
                "criterion_id": "unique-event-identifiers",
                "description": "Every affected event mapping emits distinct IDs.",
                "artifact": "extraction_blueprint",
                "expected": True,
            }
        ],
    )

    restored = ValidationIssue.from_json(issue.to_json())

    assert restored == issue
    assert restored.evidence[0].source_artifact == "extraction_blueprint"
    assert restored.acceptance_criteria[0].criterion_id == (
        "unique-event-identifiers"
    )


def test_explicit_root_cause_overrides_legacy_string_heuristics() -> None:
    issue = ValidationIssue(
        issue_id="legacy-syntax-looking-issue",
        category="sql_validation",
        severity="error",
        message="The message says syntax error but mapping evidence is conclusive.",
        likely_root_cause="agent3_mapping",
        supported_repair_strategies=["regenerate_artifact"],
    )

    route = RepairRouter().route_issue(issue)

    assert route.repair_target == "agent3_blueprint"
    assert route.repair_strategy == "regenerate_artifact"
    assert route.routing_source == "root_cause"


def test_ambiguous_root_cause_routes_to_human_review() -> None:
    issue = ValidationIssue(
        issue_id="ambiguous-business-meaning",
        category="blueprint_consistency_validation",
        severity="warning",
        message="Two process interpretations remain plausible.",
        likely_root_cause="ambiguous",
        supported_repair_strategies=["targeted_llm_patch"],
        blocking=False,
    )

    route = RepairRouter().route_issue(issue)

    assert route.repair_target == "human_review"
    assert route.repair_strategy == "human_review"
    assert route.automatic_repair_supported is False


def test_agent4_translation_is_distinct_from_agent3_mapping() -> None:
    mapping_issue = ValidationIssue(
        issue_id="mapping-defect",
        category="blueprint_consistency_validation",
        severity="error",
        message="The mapping references the wrong source column.",
        likely_root_cause="agent3_mapping",
    )
    translation_issue = ValidationIssue(
        issue_id="translation-defect",
        category="sql_validation",
        severity="error",
        message="The mapping is valid but the generated SQL translated it wrongly.",
        likely_root_cause="agent4_translation",
    )

    router = RepairRouter()

    assert router.route_issue(mapping_issue).repair_target == "agent3_blueprint"
    assert (
        router.route_issue(translation_issue).repair_target
        == "agent4_translation"
    )


def test_legacy_target_alias_and_category_route_as_before() -> None:
    explicit_legacy_issue = ValidationIssue.model_validate(
        {
            "issue_id": "legacy-sql-target",
            "category": "sql_validation",
            "severity": "error",
            "message": "Execution failed.",
            "suggested_repair_target": "agent4_sql",
        }
    )
    implicit_legacy_issue = ValidationIssue.model_validate(
        {
            "issue_id": "blueprint-missing-timestamp-order-created",
            "category": "blueprint_consistency_validation",
            "severity": "error",
            "message": "Missing timestamp mapping.",
        }
    )

    router = RepairRouter()

    explicit_route = router.route_issue(explicit_legacy_issue)
    implicit_route = router.route_issue(implicit_legacy_issue)
    assert explicit_route.repair_target == "agent4_translation"
    assert explicit_route.routing_source == "explicit_target"
    assert implicit_route.repair_target == "agent3_blueprint"
    assert implicit_route.routing_source == "issue_code"


def test_repair_attempt_records_strategy_and_termination_reason() -> None:
    attempt = RepairAttempt(
        repair_iteration=1,
        issue_ids=["blueprint-duplicate-event-id-expression"],
        issue_codes=["duplicate_event_id_expression"],
        repair_target="agent3_blueprint",
        repair_strategy="deterministic_patch",
        input_artifact_type="extraction_blueprint",
        output_artifact_type="extraction_blueprint",
        operation_signature="deterministic_blueprint:update_event_id_expression",
        validation_passed_after_repair=True,
        termination_reason="validation_passed",
        invalidates_downstream_artifacts=True,
        no_op=False,
        changes_made=["Prefixed two event ID expressions."],
        success=True,
    )

    restored = RepairAttempt.from_json(attempt.to_json())

    assert restored.repair_strategy == "deterministic_patch"
    assert restored.termination_reason == "validation_passed"
    assert restored.invalidates_downstream_artifacts is True
    assert restored.no_op is False
