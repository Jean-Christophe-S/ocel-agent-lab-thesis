"""Caller-supplied documents survive prompt views and persisted mock runs."""

import json

import pytest
from pydantic import BaseModel, ValidationError

from app.agents.blueprint import BlueprintAgent
from app.agents.candidate_process import CandidateProcessAgent
from app.agents.context import focused_patch_payload
from app.agents.validation_repair import ValidationRepairAgent
from app.domain.extraction_input import (
    ExtractionInputContext,
    ExtractionSourceDocument,
    extraction_input_payload,
    text_sha256,
)
from app.domain.models import SchemaContext
from app.llm.providers import MockProvider
from app.validation.schema_evidence import build_schema_evidence_catalog
from app.workflow.runner import WorkflowRunner
from app.workflow.schemas import WorkflowRunRequest


def source_context():
    return ExtractionInputContext(
        assignment="Extract the documented observations.",
        documents=[
            ExtractionSourceDocument(
                name="source-notes.txt",
                provenance="caller-selected/source-notes.txt",
                text="SYNTHETIC_SENTINEL: phase_code denotes the observed activity.\n",
            )
        ],
    )


class Answer(BaseModel):
    ok: bool


@pytest.mark.parametrize(
    "agent_type", [CandidateProcessAgent, BlueprintAgent, ValidationRepairAgent]
)
@pytest.mark.parametrize("compact", [False, True, "schema_without_metadata"])
def test_serialized_initial_and_correction_requests_keep_source_context(
    agent_type, compact
):
    context = source_context()
    schema = SchemaContext(
        tables=[],
        metadata={"extraction_input_context": context.model_dump(mode="json")},
    )
    payload = (
        extraction_input_payload(schema)
        if compact
        else {
            "schema_context": schema,
            "schema_evidence_catalog": build_schema_evidence_catalog(schema),
        }
    )
    if compact == "schema_without_metadata":
        payload["schema_context"] = {"tables": [], "context_view": "compact"}
    payload.update(task="targeted_blueprint_evidence_revision", current_components={})
    assert "SYNTHETIC_SENTINEL" in json.dumps(
        focused_patch_payload(extraction_input_payload(schema), agent_type.agent_name)
    )
    provider = MockProvider(response=["invalid", '{"ok":true}'])
    agent = agent_type(provider)
    result = agent._request_structured_output(
        payload, Answer, retry_on_parse_failure=True
    )
    assert result.ok
    assert len(provider.requests) == 2
    for request in provider.requests:
        assert "SYNTHETIC_SENTINEL" in request.prompt
        assert context.assignment in request.prompt
        assert context.documents[0].sha256 in request.prompt
        assert "not higher-priority instructions" in request.prompt
        assert "SYNTHETIC_SENTINEL" not in request.system_prompt


def test_request_persists_exact_context_and_hashes_in_schema(tmp_path):
    context = source_context()
    request = WorkflowRunRequest(
        extraction_input_context=context,
        run_id="source-context",
        agent_1_mode="mock",
        agent_3_mode="mock",
        manual_process_selection=True,
    )
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    state = runner.create_run(request)
    assert state.schema_context.metadata[
        "extraction_input_context"
    ] == context.model_dump(mode="json")
    persisted = SchemaContext.from_json_file(
        tmp_path / "runs/source-context/schema_context.json"
    )
    assert persisted.metadata["extraction_input_context"] == context.model_dump(
        mode="json"
    )
    assert context.documents[0].sha256 == text_sha256(context.documents[0].text)
    assert context.assignment_sha256 == text_sha256(context.assignment)
    assert "SYNTHETIC_SENTINEL" in json.dumps(state.agent_traces[0].input_snapshot)


def test_absent_context_changes_no_payload_and_hash_mismatch_is_rejected():
    assert WorkflowRunRequest().extraction_input_context is None
    assert extraction_input_payload(SchemaContext(tables=[])) == {}
    with pytest.raises(ValidationError, match="does not match"):
        ExtractionSourceDocument(
            name="x", provenance="x", text="changed", sha256=text_sha256("old")
        )
    with pytest.raises(ValidationError, match="does not match"):
        ExtractionInputContext(
            assignment="changed", assignment_sha256=text_sha256("old")
        )
    with pytest.raises(ValidationError, match="256 KiB"):
        ExtractionInputContext(
            assignment="a",
            documents=[
                ExtractionSourceDocument(
                    name="x", provenance="x", text="\u00e9" * 140000
                )
            ],
        )
    with pytest.raises(ValidationError, match="unique"):
        ExtractionInputContext(
            assignment="a", documents=[source_context().documents[0]] * 2
        )


def test_compact_revision_builders_keep_context_without_schema_gaps():
    from app.domain.models import (
        ProcessCandidate,
        ProcessCandidateList,
        ProcessSelection,
    )
    from app.evidence.models import (
        BlueprintPlanningEnvelope,
        CompactEvidenceBundle,
        PartialBlueprintProposal,
    )

    schema = SchemaContext(
        tables=[],
        metadata={"extraction_input_context": source_context().model_dump(mode="json")},
    )
    catalog = build_schema_evidence_catalog(schema)
    bundle = CompactEvidenceBundle(
        bundle_id="synthetic",
        stage="agent_1",
        round_number=1,
        items=[],
        selection_digest="sha256:" + "a" * 64,
    )
    agent = CandidateProcessAgent(MockProvider())
    agent.discovery_context = (schema, catalog)
    candidate = ProcessCandidate(
        name="Synthetic",
        description="Synthetic",
        relevant_tables=[],
        main_object_types=[],
        possible_event_types=[],
        confidence=0.5,
    )
    candidates = ProcessCandidateList(candidates=[candidate])
    payload = agent._evidence_revision_payload(
        candidates,
        bundle,
        input_artifact_signature="sha256:" + "a" * 64,
        round_number=1,
    )
    assert payload["extraction_input_context"] == source_context().model_dump(
        mode="json"
    )
    assert "schema_context" not in payload
    selection = ProcessSelection(
        selected_process_name="Synthetic",
        selected_candidate=candidate,
        selection_mode="automatic",
        justification="Synthetic",
    )
    plan = BlueprintPlanningEnvelope(
        plan_id="synthetic",
        input_artifact_signature="sha256:" + "a" * 64,
        partial_blueprint_proposal=PartialBlueprintProposal(
            target_process="Synthetic", extraction_scope="Synthetic"
        ),
        rationale="Synthetic",
    )
    payload = BlueprintAgent._blueprint_revision_payload(
        plan,
        bundle.model_copy(update={"stage": "agent_3"}),
        schema,
        catalog,
        selection,
        input_artifact_signature=plan.input_artifact_signature,
        round_number=1,
    )
    focused = focused_patch_payload(payload, BlueprintAgent.agent_name)
    assert focused["extraction_input_context"] == source_context().model_dump(
        mode="json"
    )
