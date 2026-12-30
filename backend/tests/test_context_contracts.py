import json

import pytest

from app.agents import BlueprintAgent, CandidateProcessAgent, ProcessSelectionAgent
from app.agents.blueprint_delta import BlueprintDelta, BlueprintDraft, merge_delta
from app.agents.context import scoped_payload
from app.datasets.manager import DatasetManager
from app.domain.models import ProcessCandidateList
from app.evidence.models import PartialBlueprintProposal
from app.llm.providers import MockProvider
from app.validation.schema_evidence import build_schema_evidence_catalog


def inputs():
    schema = DatasetManager().inspect_schema("mock_order_to_cash")
    provider = MockProvider()
    candidates = CandidateProcessAgent(provider, execution_mode="mock").run(schema)
    selection = ProcessSelectionAgent(provider).run(candidates, human_in_the_loop=False)
    blueprint = BlueprintAgent(provider).run(schema, selection)
    return schema, selection, blueprint


def test_small_revision_preserves_unaffected_values_and_controller_owns_hashes():
    _, _, blueprint = inputs()
    signature = "sha256:" + "a" * 64
    current = BlueprintDraft(
        partial_blueprint_proposal=PartialBlueprintProposal.from_blueprint(blueprint),
        finalize=True,
        rationale="Grounded draft",
    ).to_envelope(signature)
    changed = blueprint.event_mappings[0].model_dump()
    changed["description"] = "Confirmed with a source probe"
    key = "event:" + changed["event_type"]
    delta = BlueprintDelta(
        replacements=[{"component_key": key, "value": changed}],
        finalize=True,
        rationale="Probe result",
    )
    updated = merge_delta(current, delta, signature)
    assert updated.revised_component_keys == [key]
    assert (
        updated.partial_blueprint_proposal.object_mappings == blueprint.object_mappings
    )
    assert (
        current.partial_blueprint_proposal.event_mappings[0].description
        != changed["description"]
    )
    assert updated.executable_blueprint is not None
    assert len(delta.model_dump_json()) < len(current.model_dump_json()) / 4
    changed["event_type"] = "Renamed"
    with pytest.raises(ValueError, match="identity"):
        merge_delta(
            current,
            BlueprintDelta(
                replacements=[{"component_key": key, "value": changed}],
                rationale="Bad rename",
            ),
            signature,
        )


def test_context_view_is_smaller_and_does_not_mutate_complete_artifacts():
    schema, selection, _ = inputs()
    catalog = build_schema_evidence_catalog(schema)
    original = catalog.model_dump_json()
    payload = {"schema_context": schema, "schema_evidence_catalog": catalog}
    view = scoped_payload(payload, "agent_1_candidate_processes")
    assert len(view["schema_evidence_catalog"].path_candidates) < len(
        catalog.path_candidates
    )
    assert catalog.model_dump_json() == original
    assert view["context_view"]["complete_artifacts_persisted"] is True
    agent = CandidateProcessAgent(MockProvider())
    prompt = agent._build_prompt(payload, ProcessCandidateList)
    assert len(prompt) < len(json.dumps(schema.model_dump())) + len(original) + 20000
    scoped = scoped_payload(
        {**payload, "process_selection": selection}, "agent_3_blueprint"
    )
    for path in scoped["schema_evidence_catalog"].path_candidates:
        assert set(path.path_tables) <= set(scoped["context_view"]["included_tables"])
        for step in path.steps:
            assert step.cardinality_evidence_id in {
                item.evidence_id
                for item in scoped["schema_evidence_catalog"].cardinalities
            }
    assert (
        sum(
            not relation.automatic_path_eligible
            for relation in scoped["schema_evidence_catalog"].inferred_relations
        )
        <= 12
    )


def test_annotation_revision_keeps_executable_components_and_tracks_both_hashes():
    from app.evidence.agent3_loop import _component_payloads

    _, _, blueprint = inputs()
    blueprint.assumptions = ["Population unknown"]
    blueprint.filters = ["orders.order_id > 0"]
    signature = "sha256:" + "b" * 64
    current = BlueprintDraft(
        partial_blueprint_proposal=PartialBlueprintProposal.from_blueprint(blueprint),
        finalize=True,
        rationale="Initial source view",
    ).to_envelope(signature)
    before = _component_payloads(current.partial_blueprint_proposal)
    key = next(k for k in before if k.startswith("assumption:"))
    delta = BlueprintDelta(
        replacements=[{"component_key": key, "value": "Population confirmed"}],
        finalize=True,
        rationale="Source probe",
    )
    updated = merge_delta(current, delta, signature)
    after = _component_payloads(updated.partial_blueprint_proposal)
    assert key in updated.revised_component_keys
    assert len(updated.revised_component_keys) == 2
    assert all(before[k] == after[k] for k in updated.preserved_component_keys)
    assert updated.executable_blueprint.event_mappings == blueprint.event_mappings
    assert current.partial_blueprint_proposal.assumptions == ["Population unknown"]
    filter_key = next(k for k in before if k.startswith("filter:"))
    delta.replacements[0].component_key = filter_key
    delta.replacements[0].value = "orders.order_id > 100"
    with pytest.raises(ValueError, match="identity"):
        merge_delta(current, delta, signature)
