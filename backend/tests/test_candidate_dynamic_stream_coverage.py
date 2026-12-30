"""A covered dynamic source stream is not evidence of candidate-label equivalence."""

from types import SimpleNamespace

import pytest
from test_relation_coverage_representation import fixture

from app.domain.models import EventMapping, ProcessEventHint, RepairStrategy
from app.validation.repair_dispatch import semantic_repair_dispatch
from app.validation.repair_router import RepairRouter
from app.validation.repair_taxonomy import blueprint_repair_decision
from app.validation.validators import BlueprintInformationLossValidator


def stream_case():
    schema, blueprint = fixture()
    mapping = EventMapping(
        event_type="Raw source occurrence",
        activity_label="Raw source occurrence",
        source_table="events",
        event_id_expression="events.id",
        timestamp_expression="events.observed_at",
        activity_expression="events.kind",
    )
    blueprint.event_mappings = [mapping]
    hint = ProcessEventHint(
        event_type="Review completed",
        source_table="events",
        timestamp_column="observed_at",
        confidence=0.7,
        rationale="Unverified candidate interpretation, not a raw activity code.",
    )
    selection = SimpleNamespace(
        selected_candidate=SimpleNamespace(
            main_object_types=[],
            possible_event_types=[hint.event_type],
            event_hints=[hint],
        )
    )
    return schema, selection, blueprint, mapping


def test_structured_hint_gets_informational_stream_coverage_without_semantic_claim():
    schema, selection, blueprint, mapping = stream_case()
    before = mapping.model_dump()
    [issue] = BlueprintInformationLossValidator().validate(selection, blueprint)
    assert issue.code == "candidate_event_source_stream_covered"
    assert issue.severity == "info" and not issue.blocking
    assert issue.observed["source_stream_covered"] is True
    assert issue.observed["semantic_equivalence_verified"] is False
    assert issue.observed["candidate_is_hypothesis"] is True
    assert issue.observed["source_streams"] == [
        {
            "mapping_event_type": "Raw source occurrence",
            "source_table": "events",
            "timestamp_column": "observed_at",
            "activity_column": "kind",
        }
    ]
    decision = blueprint_repair_decision(
        issue, schema_context=schema, blueprint=blueprint
    )
    assert decision.strategy == RepairStrategy.NO_REPAIR and not decision.automatic
    assert not semantic_repair_dispatch(issue, schema, blueprint).actionable
    assert not RepairRouter().route_issue(issue).automatic_repair_supported
    assert mapping.model_dump() == before


@pytest.mark.parametrize(
    "damage",
    [
        "filtered",
        "tautology_filter",
        "empty_filter",
        "global_filter",
        "different_clock",
        "different_source",
        "foreign_activity",
        "activity_is_clock",
        "literal",
        "case",
        "concatenation",
        "cast",
        "subquery",
        "extra_statement",
        "clock_function",
        "missing_hint",
        "mismatched_hint",
        "uncovered_second_hint",
        "coincidence_filter",
        "label_code_only",
        "rationale_code_only",
    ],
)
def test_uncertain_or_filtered_streams_keep_missing_candidate_warning(damage):
    _, selection, blueprint, mapping = stream_case()
    selected = selection.selected_candidate
    hint = selected.event_hints[0]
    if damage in {"filtered", "tautology_filter", "empty_filter"}:
        mapping.where_condition = {
            "filtered": "events.kind = 'x'",
            "tautology_filter": "1=1",
            "empty_filter": "",
        }[damage]
    elif damage == "global_filter":
        blueprint.filters = ["events.kind = 'x'"]
    elif damage == "different_clock":
        mapping.timestamp_expression = "events.closed_at"
    elif damage == "different_source":
        mapping.source_table = "other_events"
    elif damage == "foreign_activity":
        mapping.activity_expression = "other_events.kind"
    elif damage == "activity_is_clock":
        mapping.activity_expression = "events.observed_at"
    elif damage in {
        "literal",
        "case",
        "concatenation",
        "cast",
        "subquery",
        "extra_statement",
    }:
        mapping.activity_expression = {
            "literal": "'done'",
            "case": "CASE WHEN events.kind = 'x' THEN 'Done' ELSE 'Other' END",
            "concatenation": "'Phase ' || events.kind",
            "cast": "CAST(events.kind AS TEXT)",
            "subquery": "(SELECT events.kind)",
            "extra_statement": "events.kind; SELECT 1",
        }[damage]
    elif damage == "clock_function":
        mapping.timestamp_expression = "datetime(events.observed_at)"
    elif damage == "missing_hint":
        selected.event_hints = []
    elif damage == "mismatched_hint":
        hint.timestamp_column = "closed_at"
    elif damage == "uncovered_second_hint":
        selected.event_hints.append(
            hint.model_copy(update={"timestamp_column": "closed_at"})
        )
    elif damage == "coincidence_filter":
        mapping.exclude_if_coincident_with = "Other occurrence"
    elif damage == "label_code_only":
        selected.possible_event_types = ["Review completed (events.kind=x)"]
        selected.event_hints = []
    elif damage == "rationale_code_only":
        hint.source_table = "unknown"
        hint.rationale = "events.kind=x at events.observed_at"
    [issue] = BlueprintInformationLossValidator().validate(selection, blueprint)
    assert issue.code == "candidate_event_missing_in_blueprint"
    assert issue.severity == "warning"


def test_literal_label_mapping_keeps_existing_behavior_without_stream_diagnostic():
    _, selection, blueprint, mapping = stream_case()
    mapping.activity_label = "Review completed"
    mapping.activity_expression = None
    assert BlueprintInformationLossValidator().validate(selection, blueprint) == []
