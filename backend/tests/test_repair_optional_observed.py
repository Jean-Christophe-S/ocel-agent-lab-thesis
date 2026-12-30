"""Technical findings may legitimately have no structured observed payload."""

import pytest
from test_context_contracts import inputs

from app.agents.validation_repair import ValidationRepairAgent, _relevant_table_names
from app.domain.models import AttributeMapping, RepairPlan, ValidationIssue
from app.llm.providers import MockProvider
from app.validation.validators import BlueprintConsistencyValidator


@pytest.mark.parametrize("observed", [None, "legacy diagnostic", [], 3])
def test_optional_observed_payload_does_not_crash_repair_context(observed):
    _, selection, _ = inputs()
    issue = ValidationIssue(
        issue_id="unresolved-value",
        code="value_expression_join_unresolved",
        category="blueprint_consistency_validation",
        severity="error",
        message="A value needs an explicit source binding.",
        observed=observed,
        evidence=[
            {"evidence_type": "source_data", "value": {"object_source_table": "extra"}}
        ],
    )
    assert _relevant_table_names(selection, [issue]) == {
        *selection.selected_candidate.relevant_tables,
        "extra",
    }


def test_legacy_null_diagnostic_reaches_mock_repair_provider_once():
    schema, selection, blueprint = inputs()
    issue = ValidationIssue(
        issue_id="unresolved-value",
        code="value_expression_join_unresolved",
        category="blueprint_consistency_validation",
        severity="error",
        message="A value needs an explicit source binding.",
        observed=None,
    )
    response = RepairPlan(
        target_artifact="extraction_blueprint",
        reason="Provider-free regression",
        triggering_issue_ids=[issue.issue_id],
        operations=[],
    )
    provider = MockProvider(response=response.to_json())
    result = ValidationRepairAgent(provider).run_hybrid_blueprint_repair(
        schema, selection, blueprint, [issue]
    )
    assert result == response
    assert len(provider.requests) == 1  # Local mock only, never an API call.


def test_unbound_attribute_identifies_its_exact_component_and_owner():
    schema, selection, blueprint = inputs()
    owner = blueprint.object_mappings[0]
    attribute = AttributeMapping(
        target_scope="object",
        target_type=owner.object_type,
        attribute_name="child_values",
        source_expression="unbound_children.value",
    )
    blueprint.attribute_mappings.append(attribute)
    issues = BlueprintConsistencyValidator().validate(schema, blueprint, selection)
    handle = f"attribute:object:{owner.object_type}:child_values"
    finding = next(i for i in issues if i.issue_id == "expression-join-" + handle)
    assert finding.blocking
    assert finding.affected_mapping_ids == [handle]
    assert finding.observed["table"] == owner.source_table
    assert finding.observed["expression"] == attribute.source_expression
    assert finding.suggested_repair_target.value == "agent3_blueprint"
    assert finding.likely_root_cause.value == "agent3_mapping"
    assert "cardinality" in finding.suggested_fix
    assert _relevant_table_names(selection, [finding]) >= {owner.source_table}


def test_unbound_event_expression_identifies_the_event_component():
    schema, selection, blueprint = inputs()
    event = blueprint.event_mappings[0]
    event.activity_expression = "unbound_labels.label"
    finding = next(
        i
        for i in BlueprintConsistencyValidator().validate(schema, blueprint, selection)
        if i.issue_id == f"expression-join-event:{event.event_type}:activity"
    )
    assert finding.affected_mapping_ids == [f"event:{event.event_type}"]
    assert finding.observed["table"] == event.source_table
