import json
from pathlib import Path

from app.agents import CandidateProcessAgent, ProcessSelectionAgent
from app.datasets.manager import DatasetManager
from app.domain.models import (
    ProcessCandidate,
    ProcessCandidateList,
    SchemaContext,
)
from app.llm.providers import MockProvider
from app.validation import CandidateCoverageValidator, build_schema_evidence_catalog
from app.workflow.runner import WorkflowRunner
from app.workflow.schemas import WorkflowRunRequest


def _candidate(name: str, tables: list[str] | None = None) -> ProcessCandidate:
    return ProcessCandidate(
        name=name,
        description=f"Display description for {name}.",
        relevant_tables=tables or ["orders"],
        main_object_types=["Order"],
        possible_event_types=["Order Created"],
        confidence=0.8,
    )


def test_scope_signature_is_label_independent_and_structural() -> None:
    first = _candidate("Order flow")
    relabeled = _candidate("Sales lifecycle")
    different_scope = _candidate("Order flow", ["orders", "order_items"])

    assert first.process_scope_signature == relabeled.process_scope_signature
    assert first.candidate_id != relabeled.candidate_id
    assert first.process_scope_signature != different_scope.process_scope_signature


def test_legacy_candidate_derives_identity_and_keeps_empty_dispositions() -> None:
    payload = _candidate("Legacy").model_dump(mode="json")
    payload.pop("candidate_id")
    payload.pop("process_scope_signature")
    payload.pop("timestamp_dispositions")

    restored = ProcessCandidate.model_validate_json(json.dumps(payload))

    assert restored.candidate_id is not None
    assert restored.process_scope_signature is not None
    assert restored.timestamp_dispositions == []


def test_mock_agent_disposes_every_timestamp_without_ground_truth() -> None:
    schema = DatasetManager().inspect_schema("pilot_order_to_cash")
    catalog = build_schema_evidence_catalog(schema)
    candidates = CandidateProcessAgent(
        MockProvider(),
        execution_mode="mock",
    ).run(schema)
    candidate = candidates.candidates[0]

    assert {item.evidence_id for item in candidate.timestamp_dispositions} == {
        item.evidence_id for item in catalog.timestamp_evidence
    }
    due_date = next(
        item
        for item in candidate.timestamp_dispositions
        if item.evidence_id == "timestamp:invoices:due_date"
    )
    assert due_date.disposition == "excluded_planned"


def test_missing_in_scope_timestamp_disposition_is_reported_precisely() -> None:
    schema = DatasetManager().inspect_schema("mock_order_to_cash")
    candidate = _candidate("Legacy scope")

    report = CandidateCoverageValidator().validate(
        schema,
        ProcessCandidateList(candidates=[candidate]),
    )

    missing = [
        issue
        for issue in report.issues
        if issue.code == "candidate_timestamp_disposition_missing"
    ]
    assert missing
    assert all(issue.blocking is False for issue in missing)
    assert not any(
        issue.location and issue.location.startswith("website_sessions.")
        for issue in missing
    )


def test_agent_2_and_manual_resume_select_by_candidate_id(tmp_path: Path) -> None:
    schema = DatasetManager().inspect_schema("mock_order_to_cash")
    candidates = CandidateProcessAgent(
        MockProvider(),
        execution_mode="mock",
    ).run(schema)
    target = next(
        candidate
        for candidate in candidates.candidates
        if candidate.name == "Shipment Handling"
    )
    selection = ProcessSelectionAgent(MockProvider()).run(
        candidates,
        selected_candidate_id=target.candidate_id,
        human_in_the_loop=True,
    )
    assert selection.selected_candidate_id == target.candidate_id
    assert selection.selected_process_name == target.name

    runner = WorkflowRunner(output_root=tmp_path / "runs")
    paused = runner.create_run(
        WorkflowRunRequest(
            manual_process_selection=True,
            run_id="candidate-id-selection",
        )
    )
    persisted_target = next(
        candidate
        for candidate in paused.process_candidates.candidates
        if candidate.name == "Shipment Handling"
    )
    completed = runner.select_process(
        paused.run_id,
        selected_candidate_id=persisted_target.candidate_id,
    )

    assert completed.status == "completed"
    assert completed.process_selection.selected_candidate_id == (
        persisted_target.candidate_id
    )
    assert completed.config["selected_candidate_id"] == persisted_target.candidate_id
    assert completed.config_snapshot["run"]["selected_candidate_id"] == (
        persisted_target.candidate_id
    )


def test_candidate_coverage_selects_by_id() -> None:
    schema = SchemaContext(tables=[])
    first = _candidate("First")
    second = _candidate("Second", ["different"])
    report = CandidateCoverageValidator().validate(
        schema,
        ProcessCandidateList(candidates=[first, second]),
        selected_candidate_id=second.candidate_id,
    )

    assert report.selected_candidate_id == second.candidate_id
    assert report.selected_candidate_name == second.name
    assert [entry.selected for entry in report.entries] == [False, True]
