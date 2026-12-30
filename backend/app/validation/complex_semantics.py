"""Diagnostics for lossy event abstractions, without using an extraction oracle."""

from app.domain.models import ValidationIssue
from app.validation.activity_granularity import activity_preservation_issues
from app.validation.expression_joins import qualified_references


def complex_semantic_issues(schema, blueprint):
    issues = []
    for event in blueprint.event_mappings:
        table = schema.get_table(event.source_table)
        refs = set(qualified_references(event.timestamp_expression))
        evidence = {"source_table": table.name, "event_type": event.event_type}
        code = None
        message = ""
        if any(
            c in {"recorded_at", "loaded_at", "ingested_at"}
            for t, c in refs
            if t == table.name
        ):
            if any(
                c.name in {"effective_at", "occurred_at", "event_time"}
                for c in table.columns
            ):
                code = "recording_time_as_business_event"
                message = (
                    "A recording-time event coexists with an occurrence clock; "
                    "justify its separate business meaning or preserve it "
                    "as an attribute."
                )
        if code:
            issues.append(_issue(event, code, message, evidence))
    issues.extend(activity_preservation_issues(schema, blueprint))
    return issues


def _issue(event, code, message, observed):
    return ValidationIssue(
        issue_id=f"{code}:{event.event_type}",
        code=code,
        message=message,
        category="blueprint_consistency_validation",
        severity="warning",
        stage="agent3_blueprint",
        affected_artifact="extraction_blueprint",
        observed=observed,
        likely_root_cause="agent3_mapping",
        suggested_repair_target="agent3_blueprint",
        supported_repair_strategies=["targeted_llm_patch", "human_review"],
        blocking=False,
    )
