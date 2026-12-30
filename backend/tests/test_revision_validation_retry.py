"""Component and merge errors share the existing bounded JSON correction attempt."""

import json

import pytest
from test_context_contracts import inputs

from app.agents import AgentExecutionError, BlueprintAgent
from app.agents.blueprint_delta import BlueprintDraft
from app.evidence.models import CompactEvidenceBundle, PartialBlueprintProposal
from app.evidence.signatures import stable_signature
from app.llm.providers import MockProvider
from app.validation.schema_evidence import build_schema_evidence_catalog


def revision_inputs():
    schema, selection, blueprint = inputs()
    current = BlueprintDraft(
        partial_blueprint_proposal=PartialBlueprintProposal.from_blueprint(blueprint),
        rationale="Saved plan",
    ).to_envelope(stable_signature(blueprint))
    bundle = CompactEvidenceBundle(
        bundle_id="bundle",
        stage="agent_3",
        round_number=1,
        items=[],
        selection_digest=stable_signature(current),
    )
    decision = {
        "item_id": "table:orders",
        "disposition": "unresolved",
        "rationale": "Review source coverage",
        "evidence_references": ["column:orders.order_id"],
    }
    valid = {
        "additions": [{"kind": "coverage_decision", "value": decision}],
        "rationale": "Record uncertainty",
    }
    return schema, selection, current, bundle, valid


@pytest.mark.parametrize("failure", ["component", "merge", "duplicate"])
def test_invalid_revision_is_corrected_and_saved_components_are_preserved(failure):
    schema, selection, current, bundle, valid = revision_inputs()
    bad = json.loads(json.dumps(valid))
    if failure == "component":
        bad["additions"][0]["value"]["decision"] = bad["additions"][0]["value"].pop(
            "disposition"
        )
    elif failure == "duplicate":
        bad["additions"] *= 2
    else:
        bad["replacements"] = [
            {
                "component_key": "event:Absent",
                "value": current.partial_blueprint_proposal.event_mappings[
                    0
                ].model_dump(mode="json"),
            }
        ]
    provider = MockProvider(response=[json.dumps(bad), json.dumps(valid)])
    agent = BlueprintAgent(provider, execution_mode="llm")
    before = current.model_dump_json()
    updated = agent.revise_evidence_plan(
        current,
        bundle,
        schema,
        build_schema_evidence_catalog(schema),
        selection,
        input_artifact_signature=stable_signature(current),
        round_number=1,
    )
    assert len(provider.requests) == 2
    assert agent.last_trace.parsing_success
    assert agent.last_trace.provider_attempt_count == 2
    assert agent.last_trace.validation_errors
    message = {
        "component": "disposition",
        "merge": "supplied component key",
        "duplicate": "not unique",
    }[failure]
    assert message in provider.requests[1].prompt
    assert (
        updated.partial_blueprint_proposal.coverage_decisions[0].disposition
        == "unresolved"
    )
    assert (
        updated.partial_blueprint_proposal.event_mappings
        == current.partial_blueprint_proposal.event_mappings
    )
    assert before == current.model_dump_json()


def test_repeated_invalid_revision_stops_after_one_correction_without_mutating_plan():
    schema, selection, current, bundle, bad = revision_inputs()
    bad["additions"][0]["value"]["decision"] = bad["additions"][0]["value"].pop(
        "disposition"
    )
    provider = MockProvider(response=json.dumps(bad))
    agent = BlueprintAgent(provider, execution_mode="llm")
    before = current.model_dump_json()
    with pytest.raises(AgentExecutionError, match="valid structured plan"):
        agent.revise_evidence_plan(
            current,
            bundle,
            schema,
            build_schema_evidence_catalog(schema),
            selection,
            input_artifact_signature=stable_signature(current),
            round_number=1,
        )
    assert len(provider.requests) == 2
    assert not agent.last_trace.parsing_success
    assert before == current.model_dump_json()
