"""A single bounded retry sees every conflict and the actual preserved values."""

import json
from copy import deepcopy

import pytest

from app.agents.base import StructuredOutputValidationError
from app.agents.blueprint import BlueprintAgent
from app.agents.blueprint_delta import BlueprintDelta, BlueprintDraft, merge_delta
from app.evidence.agent3_loop import _component_payloads
from app.evidence.models import PartialBlueprintProposal
from app.llm.providers import MockProvider

SIGNATURE = "sha256:" + "a" * 64


def source(table, prefix):
    return {
        "source_table": table,
        "json_column": "refs",
        "value_prefix": prefix,
        "evidence_references": [f"column:{table}.refs"],
    }


def current_plan():
    return BlueprintDraft(
        partial_blueprint_proposal=PartialBlueprintProposal(
            target_process="Observed source records",
            extraction_scope="Both supplied streams",
            object_mappings=[
                {
                    "object_type": name,
                    "source_table": "stream_a",
                    "object_id_expression": "stream_a.refs",
                    "reference_sources": [source("stream_a", prefix)],
                    "description": "Keep the original source and identity",
                }
                for name, prefix in (("Reference:Unit", "U-"), ("Place", "P-"))
            ],
            assumptions=["An unrelated supported assumption"],
        ),
        rationale="Accepted draft",
    ).to_envelope(SIGNATURE)


def duplicate_additions(current):
    additions = []
    for obj in current.partial_blueprint_proposal.object_mappings:
        value = obj.model_dump(mode="json")
        value["source_table"] = "stream_b"
        value["object_id_expression"] = "stream_b.refs"
        prefix = value["reference_sources"][0]["value_prefix"]
        value["reference_sources"] = [source("stream_b", prefix)]
        additions.append({"kind": "object", "value": value})
    return BlueprintDelta(
        additions=additions, rationale="Preserve another observed source"
    )


def test_merge_reports_all_existing_key_collisions_and_keeps_input_immutable():
    current = current_plan()
    before = current.model_dump(mode="json")
    with pytest.raises(StructuredOutputValidationError) as caught:
        merge_delta(current, duplicate_additions(current), SIGNATURE)

    exc = caught.value
    assert len(exc.validation_errors) == 2
    context = exc.correction_context
    assert set(context["conflicting_component_keys"]) == {
        "object:Reference:Unit",
        "object:Place",
    }
    components = _component_payloads(current.partial_blueprint_proposal)
    assert context["current_component_keys"] == sorted(components)
    assert context["current_components"] == {
        key: value for key, value in components.items() if key.startswith("object:")
    }
    assert current.model_dump(mode="json") == before


def test_one_retry_can_extend_both_sources_without_silent_upserts_or_fact_loss():
    current = current_plan()
    before = current.model_dump(mode="json")
    bad = duplicate_additions(current)
    replacements = []
    for obj in current.partial_blueprint_proposal.object_mappings:
        value = obj.model_dump(mode="json")
        prefix = value["reference_sources"][0]["value_prefix"]
        value["reference_sources"].append(source("stream_b", prefix))
        replacements.append(
            {"component_key": "object:" + obj.object_type, "value": value}
        )
    corrected = BlueprintDelta(
        replacements=replacements, rationale="Extend existing identities"
    )
    provider = MockProvider(
        response=[bad.model_dump_json(), corrected.model_dump_json()]
    )
    agent = BlueprintAgent(provider, execution_mode="llm")
    result = agent._request_structured_output(
        {"current_components": _component_payloads(current.partial_blueprint_proposal)},
        BlueprintDelta,
        retry_on_parse_failure=True,
        validate_output=lambda delta: merge_delta(current, delta, SIGNATURE),
    )

    assert result == corrected
    assert len(provider.requests) == 2
    retry = provider.requests[1].prompt
    context = json.loads(
        retry.split("Correction context JSON:\n", 1)[1].split(
            "\n\nValidation errors:\n", 1
        )[0]
    )
    assert set(context["current_components"]) == {
        "object:Reference:Unit",
        "object:Place",
    }
    assert "assumption:" in " ".join(context["current_component_keys"])
    errors = json.loads(
        retry.split("Validation errors:\n", 1)[1].split("\n\nRequired schema:\n", 1)[0]
    )
    assert len(errors) == 2
    assert all(
        any(key in error for error in errors) for key in context["current_components"]
    )
    merged = merge_delta(current, result, SIGNATURE)
    for obj in merged.partial_blueprint_proposal.object_mappings:
        assert [entry.source_table for entry in obj.reference_sources] == [
            "stream_a",
            "stream_b",
        ]
        assert obj.source_table == "stream_a"
        assert obj.description == "Keep the original source and identity"
    assert (
        merged.partial_blueprint_proposal.assumptions
        == current.partial_blueprint_proposal.assumptions
    )
    assert current.model_dump(mode="json") == before
    assert agent.last_trace.parsing_success is True
    assert len(agent.last_trace.raw_response["attempts"]) == 2
    assert len(agent.last_trace.validation_errors) == 2


def test_repeated_invalid_response_still_fails_after_one_retry():
    current = current_plan()
    bad = duplicate_additions(current).model_dump_json()
    provider = MockProvider(response=[bad, bad])
    agent = BlueprintAgent(provider, execution_mode="llm")
    result = agent._request_structured_output(
        {"current_components": _component_payloads(current.partial_blueprint_proposal)},
        BlueprintDelta,
        retry_on_parse_failure=True,
        validate_output=lambda delta: merge_delta(current, delta, SIGNATURE),
    )
    assert result is None
    assert len(provider.requests) == 2
    assert agent.last_trace.parsing_success is False
    assert len(agent.last_trace.validation_errors) == 4
    assert len(current.partial_blueprint_proposal.object_mappings) == 2


def test_duplicate_new_keys_are_not_recast_as_existing_replacements():
    current = current_plan()
    value = {
        "object_type": "New",
        "source_table": "new_rows",
        "object_id_expression": "new_rows.id",
    }
    delta = BlueprintDelta(
        additions=[{"kind": "object", "value": value}] * 2,
        rationale="Duplicate new key",
    )
    with pytest.raises(StructuredOutputValidationError) as caught:
        merge_delta(current, delta, SIGNATURE)
    assert caught.value.correction_context["conflicting_component_keys"] == [
        "object:New"
    ]
    assert caught.value.correction_context["current_components"] == {}
    assert "object:New" not in caught.value.correction_context["current_component_keys"]


def test_mixed_component_conflicts_are_collected_in_one_validation_result():
    current = current_plan()
    event = {
        "event_type": "Observed",
        "activity_label": "Observed",
        "source_table": "stream_a",
        "event_id_expression": "stream_a.id",
        "timestamp_expression": "stream_a.time",
    }
    delta = BlueprintDelta(
        additions=[
            *duplicate_additions(current).additions,
            {"kind": "filter", "value": "stream_a.deleted = 0"},
            {"kind": "filter", "value": "stream_a.deleted = 0"},
            {"kind": "event", "value": event},
            {"kind": "event", "value": event},
            {
                "kind": "assumption",
                "value": current.partial_blueprint_proposal.assumptions[0],
            },
        ],
        rationale="Several component families conflict at once",
    )
    with pytest.raises(StructuredOutputValidationError) as caught:
        merge_delta(current, delta, SIGNATURE)
    keys = caught.value.correction_context["conflicting_component_keys"]
    assert len(keys) == 4
    assert {"event:Observed", "object:Reference:Unit", "object:Place"} <= set(keys)
    assert any(key.startswith("filter:") for key in keys)
    # Repeating an existing note is idempotent, unlike a duplicate filter.
    assert not any(key.startswith("assumption:") for key in keys)


def test_parallel_relations_stay_distinct_but_all_identical_duplicates_are_reported():
    current = current_plan()
    left = {
        "source_object_type": "Reference:Unit",
        "target_object_type": "Place",
        "source_object_id_expression": "stream_a.unit_id",
        "target_object_id_expression": "stream_a.left_place_id",
        "qualifier": "left",
    }
    right = {
        **left,
        "target_object_id_expression": "stream_a.right_place_id",
        "qualifier": "right",
    }
    delta = BlueprintDelta(
        additions=[{"kind": "o2o", "value": value} for value in (left, right)],
        rationale="Two distinct source roles",
    )
    merged = merge_delta(current, delta, SIGNATURE)
    assert len(merged.partial_blueprint_proposal.object_to_object_mappings) == 2
    before = merged.model_dump(mode="json")
    duplicates = BlueprintDelta(
        additions=[{"kind": "o2o", "value": value} for value in (left, right)],
        rationale="Invalid duplicate roles",
    )
    with pytest.raises(StructuredOutputValidationError) as caught:
        merge_delta(merged, duplicates, SIGNATURE)
    assert set(caught.value.correction_context["conflicting_component_keys"]) == {
        "o2o:Reference:Unit:Place",
        "o2o:Reference:Unit:Place:2",
    }
    assert merged.model_dump(mode="json") == before


def test_explicit_removal_then_addition_keeps_existing_supported_contract():
    current = current_plan()
    obj = deepcopy(
        current.partial_blueprint_proposal.object_mappings[0].model_dump(mode="json")
    )
    delta = BlueprintDelta(
        removals=[
            {
                "component_key": "object:Reference:Unit",
                "reason": "Explicit atomic rebind",
            }
        ],
        additions=[{"kind": "object", "value": obj}],
        rationale="Preserve the established explicit remove/add path",
    )
    assert (
        len(
            merge_delta(
                current, delta, SIGNATURE
            ).partial_blueprint_proposal.object_mappings
        )
        == 2
    )
