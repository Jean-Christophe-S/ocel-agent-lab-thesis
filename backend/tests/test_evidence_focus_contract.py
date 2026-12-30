"""Focused JSON probe prerequisites must be visible in the model's schema."""

import json

import pytest
from pydantic import BaseModel, ValidationError

from app.agents.blueprint import BlueprintAgent
from app.evidence.models import EvidenceNeed
from app.llm.providers import MockProvider


def need(**updates):
    return {
        "need_id": "check",
        "stage": "agent_1",
        "requesting_component": "agent_1",
        "question_type": "json_profile",
        "question": "Inspect the literal array.",
        "rationale": "Resolve an observed identity family.",
        "decision_to_support": "Choose a grounded mapping.",
        "tables": ["observations"],
        "columns": {"observations": ["refs"]},
        "expected_result_shape": "distribution",
        **updates,
    }


def test_exported_schema_explains_conditional_probe_fields():
    fields = EvidenceNeed.model_json_schema()["properties"]
    assert "joint scalar-column" in fields["question_type"]["description"]
    assert "question_type=json_profile" in fields["reference_focus"]["description"]
    assert "exactly one JSON column" in fields["reference_focus"]["description"]
    assert (
        "question_type=value_cooccurrence"
        in fields["reference_pair_focus"]["description"]
    )
    assert "separate supported probe" in fields["reference_pair_focus"]["description"]


def test_focused_profile_accepts_one_json_column_but_rejects_extra_context():
    focus = {"array_path": "$", "value_prefix": "ENTITY-"}
    assert EvidenceNeed.model_validate(need(reference_focus=focus)).reference_focus
    with pytest.raises(ValidationError, match="single-column JSON profile"):
        EvidenceNeed.model_validate(
            need(
                reference_focus=focus, columns={"observations": ["refs", "occurred_at"]}
            )
        )


def test_new_scalar_cooccurrence_is_corrected_without_breaking_old_artifacts():
    class Plan(BaseModel):
        evidence_needs: list[EvidenceNeed]

    invalid = need(
        question_type="value_cooccurrence",
        columns={"observations": ["kind", "identifier"]},
    )
    # Previously persisted failures remain inspectable. Only fresh inference
    # gets the bounded correction, without rewriting its intended query.
    assert Plan.model_validate({"evidence_needs": [invalid]})
    valid = {**invalid, "question_type": "value_distribution"}
    provider = MockProvider(
        response=[
            json.dumps({"evidence_needs": [invalid]}),
            json.dumps({"evidence_needs": [valid]}),
        ]
    )
    agent = BlueprintAgent(provider)
    result = agent._request_structured_output({}, Plan, retry_on_parse_failure=True)
    assert result.evidence_needs[0].question_type == "value_distribution"
    assert len(provider.requests) == 2
    assert "do not invent JSON focus" in provider.requests[1].prompt
    assert agent.last_trace.validation_errors


def test_pair_focus_keeps_exact_probe_contract():
    focus = {
        "array_path": "$",
        "left_value_prefix": "LEFT-",
        "right_value_prefix": "RIGHT-",
    }
    assert EvidenceNeed.model_validate(
        need(question_type="value_cooccurrence", reference_pair_focus=focus)
    ).reference_pair_focus
    with pytest.raises(ValidationError, match="single-column value cooccurrence"):
        EvidenceNeed.model_validate(
            need(
                question_type="value_cooccurrence",
                reference_pair_focus=focus,
                columns={"observations": ["refs", "state"]},
            )
        )
