import json
import sqlite3

import pytest
from pydantic import BaseModel

from app.agents.blueprint import BlueprintAgent
from app.domain.models import SchemaContext
from app.evidence.models import EvidenceNeed
from app.evidence.profiling import SUPPORTED_PROBES
from app.llm.providers import MockProvider


class Plan(BaseModel):
    evidence_needs: list[EvidenceNeed]


def schema():
    return SchemaContext.model_validate(
        {
            "tables": [
                {
                    "name": "observations",
                    "columns": [{"name": "refs", "data_type": "TEXT"}],
                    "metadata": {
                        "json_structure_profiles": [
                            {
                                "column": "refs",
                                "reference_family_hypotheses": [
                                    {
                                        "array_path": "$",
                                        "value_prefix": "LEFT-",
                                        "sample_ids": ["LEFT-1"],
                                    },
                                    {
                                        "array_path": "$",
                                        "value_prefix": "RIGHT-",
                                        "sample_ids": ["RIGHT-1"],
                                    },
                                ],
                            }
                        ]
                    },
                }
            ]
        }
    )


def need(**updates):
    return {
        "need_id": "inspect",
        "stage": "agent_3",
        "requesting_component": "agent_3",
        "question_type": "representative_values",
        "question": "Inspect values.",
        "rationale": "Inspect observed source.",
        "decision_to_support": "Resolve mapping uncertainty.",
        "tables": ["observations"],
        "columns": {"observations": ["refs"]},
        "expected_result_shape": "rows",
        **updates,
    }


@pytest.mark.parametrize(
    "invalid,diagnostic",
    [
        (
            need(question_type="version_sequence"),
            "no deterministic probe supports version_sequence",
        ),
        (
            need(question_type="status_transition"),
            "no deterministic probe supports status_transition",
        ),
        (
            need(
                question_type="value_cooccurrence",
                reference_pair_focus={
                    "array_path": "$",
                    "left_value_prefix": "LEFT-",
                    "right_value_prefix": "UNSEEN-",
                },
            ),
            "Reference focus must match an observed family",
        ),
        (
            need(question_type="distinct_count", columns={"observations": []}),
            "Evidence columns must be non-empty and unique",
        ),
    ],
)
def test_invalid_probe_gets_existing_single_correction(
    invalid, diagnostic, monkeypatch
):
    def forbidden(*args, **kwargs):
        pytest.fail("Inference validation must not open a database")

    monkeypatch.setattr(sqlite3, "connect", forbidden)
    valid = need()
    provider = MockProvider(
        response=[json.dumps({"evidence_needs": [n]}) for n in (invalid, valid)]
    )
    agent = BlueprintAgent(provider)
    result = agent._request_structured_output(
        {},
        Plan,
        retry_on_parse_failure=True,
        evidence_validation_context=(schema(), None),
    )
    assert result.evidence_needs == [EvidenceNeed.model_validate(valid)]
    assert len(provider.requests) == 2
    assert diagnostic in provider.requests[1].prompt
    assert "source evidence" in provider.requests[1].prompt


def test_supported_focus_is_unchanged_and_repeated_failure_stops(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Inference validation must not open a database")

    monkeypatch.setattr(sqlite3, "connect", forbidden)
    valid = need(
        question_type="value_cooccurrence",
        reference_pair_focus={
            "array_path": "$",
            "left_value_prefix": "LEFT-",
            "right_value_prefix": "RIGHT-",
        },
    )
    provider = MockProvider(response=json.dumps({"evidence_needs": [valid]}))
    agent = BlueprintAgent(provider)
    result = agent._request_structured_output(
        {"schema_context": schema()},
        Plan,
        retry_on_parse_failure=True,
    )
    assert result.evidence_needs == [EvidenceNeed.model_validate(valid)]
    assert len(provider.requests) == 1
    invalid = json.dumps({"evidence_needs": [need(question_type="change_detection")]})
    provider = MockProvider(response=[invalid, invalid])
    agent = BlueprintAgent(provider)
    assert (
        agent._request_structured_output({}, Plan, retry_on_parse_failure=True) is None
    )
    assert len(provider.requests) == 2


def test_initial_and_repair_schemas_advertise_only_executable_probes():
    legacy = {"evidence_needs": [need(question_type="version_sequence")]}
    assert (
        Plan.model_validate(legacy).evidence_needs[0].question_type
        == "version_sequence"
    )
    provider = MockProvider(
        response=[json.dumps(legacy), json.dumps({"evidence_needs": [need()]})]
    )
    agent = BlueprintAgent(provider)
    assert agent._request_structured_output({}, Plan, retry_on_parse_failure=True)
    assert len(provider.requests) == 2
    expected = {item.value for item in SUPPORTED_PROBES}
    for request, heading in zip(
        provider.requests, ("Response schema:", "Required schema:"), strict=True
    ):
        rendered_schema = json.JSONDecoder().raw_decode(
            request.prompt.split(heading + "\n", 1)[1]
        )[0]
        assert rendered_schema == request.response_schema
        choices = rendered_schema["$defs"]["EvidenceQuestionType"]["enum"]
        assert set(choices) == expected
        assert not {"version_sequence", "status_transition", "change_detection"} & set(
            choices
        )
    # Exported artifact schemas retain legacy enums after inference rendering.
    assert (
        "version_sequence"
        in Plan.model_json_schema()["$defs"]["EvidenceQuestionType"]["enum"]
    )


def test_non_evidence_response_schema_is_unchanged():
    from app.agents.base import _inference_response_schema

    class PlainResponse(BaseModel):
        answer: str

    assert (
        _inference_response_schema(PlainResponse) == PlainResponse.model_json_schema()
    )
