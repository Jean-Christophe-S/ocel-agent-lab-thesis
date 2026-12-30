from pathlib import Path

from app.agents import CandidateProcessAgent
from app.datasets.manager import DatasetManager
from app.domain.models import (
    ColumnInfo,
    ProcessCandidate,
    ProcessCandidateCoverageReport,
    ProcessCandidateList,
    ProcessEventHint,
    SchemaContext,
    TableInfo,
    TimestampDisposition,
)
from app.llm.providers import MockProvider
from app.validation import CandidateCoverageValidator
from app.workflow.runner import WorkflowRunner
from app.workflow.schemas import WorkflowRunRequest


def test_venue_transport_scheduled_omission_is_reported_with_evidence() -> None:
    schema = DatasetManager().inspect_schema("venue_operations_relational")
    candidate = _venue_end_to_end_candidate(schema)
    candidate = candidate.model_copy(
        update={
            "possible_event_types": [
                event_type
                for event_type in candidate.possible_event_types
                if event_type != "Transport Scheduled"
            ],
            "event_hints": [
                hint
                for hint in candidate.event_hints
                if hint.event_type != "Transport Scheduled"
            ],
        }
    )

    report = CandidateCoverageValidator().validate(
        schema,
        ProcessCandidateList(candidates=[candidate]),
        selected_candidate_name=candidate.name,
    )

    issue = next(
        issue
        for issue in report.issues
        if issue.code == "candidate_timestamp_uncovered"
        and issue.location == "competition_sessions.transport_scheduled_at"
    )
    assert issue.blocking is False
    assert issue.likely_root_cause == "agent1_scope"
    assert issue.suggested_repair_target == "agent1_candidates"
    assert issue.observed == {
        "table": "competition_sessions",
        "column": "transport_scheduled_at",
        "non_null_count": 5,
        "represented": False,
        "evidence_level": "medium",
    }


def test_semantic_event_matching_covers_venue_mock_candidate() -> None:
    schema = DatasetManager().inspect_schema("venue_operations_relational")
    candidate = _venue_end_to_end_candidate(schema)

    report = CandidateCoverageValidator().validate(
        schema,
        ProcessCandidateList(candidates=[candidate]),
    )
    entry = report.entries[0]

    assert {
        "Transport Scheduled",
        "Shuttle Departed",
        "Competition Participated",
    } <= set(entry.represented_event_types)
    assert not any(
        issue.code == "candidate_timestamp_uncovered"
        and issue.location == "competition_sessions.transport_scheduled_at"
        for issue in report.issues
    )


def test_unknown_candidate_table_is_blocking() -> None:
    schema = DatasetManager().inspect_schema("mock_order_to_cash")
    candidate = ProcessCandidate(
        name="Unknown scope",
        description="References a table that is not present.",
        relevant_tables=["orders", "missing_table"],
        main_object_types=["Order"],
        possible_event_types=["Order Created"],
        confidence=0.5,
    )

    report = CandidateCoverageValidator().validate(
        schema,
        ProcessCandidateList(candidates=[candidate]),
    )

    issue = next(
        issue
        for issue in report.issues
        if issue.code == "candidate_unknown_table_reference"
    )
    assert issue.blocking is True
    assert issue.observed == {"unknown_table": "missing_table"}


def test_disconnected_candidate_tables_are_blocking() -> None:
    schema = SchemaContext(
        tables=[
            TableInfo(
                name="left_events",
                columns=[ColumnInfo(name="created_at", data_type="timestamp")],
            ),
            TableInfo(
                name="right_events",
                columns=[ColumnInfo(name="completed_at", data_type="timestamp")],
            ),
        ]
    )
    candidate = ProcessCandidate(
        name="Disconnected",
        description="Two unrelated tables.",
        relevant_tables=["left_events", "right_events"],
        main_object_types=["Left", "Right"],
        possible_event_types=["Created", "Completed"],
        confidence=0.4,
    )

    report = CandidateCoverageValidator().validate(
        schema,
        ProcessCandidateList(candidates=[candidate]),
    )

    assert any(
        issue.code == "candidate_relevant_tables_disconnected" and issue.blocking
        for issue in report.issues
    )


def test_empty_tables_are_schema_context_not_materialized_event_evidence() -> None:
    schema = SchemaContext(
        tables=[
            TableInfo(
                name="observed_events",
                columns=[ColumnInfo(name="occurred_at", data_type="timestamp")],
                sample_rows=[{"occurred_at": "2026-01-01T00:00:00Z"}],
                row_count=10,
            ),
            TableInfo(
                name="empty_orders",
                columns=[ColumnInfo(name="created_at", data_type="timestamp")],
                sample_rows=[],
                row_count=0,
            ),
            TableInfo(
                name="empty_shipments",
                columns=[ColumnInfo(name="shipped_at", data_type="timestamp")],
                sample_rows=[],
                row_count=0,
            ),
        ]
    )
    candidate = ProcessCandidate(
        name="Schema-heavy candidate",
        description="One observed table and two schema-only tables.",
        relevant_tables=[
            "observed_events",
            "empty_orders",
            "empty_shipments",
        ],
        main_object_types=["Order"],
        possible_event_types=["Occurred", "Created", "Shipped"],
        confidence=0.55,
    )

    report = CandidateCoverageValidator().validate(
        schema,
        ProcessCandidateList(candidates=[candidate]),
    )

    entry = report.entries[0]
    assert entry.populated_relevant_tables == ["observed_events"]
    assert entry.empty_relevant_tables == ["empty_orders", "empty_shipments"]
    assert "Created" not in entry.represented_event_types
    assert "Shipped" not in entry.represented_event_types
    codes = {issue.code for issue in report.issues}
    assert "candidate_scope_dominated_by_empty_tables" in codes
    assert "candidate_selection_confidence_low" in codes
    assert not any(
        issue.code == "candidate_timestamp_disposition_missing"
        and issue.location in {"empty_orders.created_at", "empty_shipments.shipped_at"}
        for issue in report.issues
    )


def test_compact_timestamp_output_keeps_in_scope_accounting_and_uncertainty() -> None:
    schema = SchemaContext(
        tables=[
            TableInfo(
                name="records",
                columns=[
                    ColumnInfo(
                        name="record_id", data_type="INTEGER", is_primary_key=True
                    ),
                    ColumnInfo(name="occurred_at", data_type="timestamp"),
                    ColumnInfo(name="updated_at", data_type="timestamp"),
                ],
                sample_rows=[{
                    "record_id": 1,
                    "occurred_at": "2026-01-01T00:00:00Z",
                    "updated_at": "2026-01-02T00:00:00Z",
                }],
                row_count=1,
            ),
            TableInfo(
                name="unrelated",
                columns=[ColumnInfo(name="created_at", data_type="timestamp")],
                sample_rows=[{"created_at": "2026-01-03T00:00:00Z"}],
                row_count=1,
            ),
        ]
    )
    candidate = ProcessCandidate(
        name="Record observations",
        description="One populated source table, with its update meaning unresolved.",
        relevant_tables=["records"],
        main_object_types=["Record"],
        possible_event_types=["Record Occurred"],
        event_hints=[ProcessEventHint(
            event_type="Record Occurred", source_table="records",
            timestamp_column="occurred_at", confidence=0.8,
            rationale="Observed occurrence field.",
        )],
        timestamp_dispositions=[
            TimestampDisposition(
                evidence_id="timestamp:records:occurred_at",
                disposition="mapped_to_event", event_type="Record Occurred",
                rationale="Observed occurrence field.", evidence_level="medium",
            ),
            TimestampDisposition(
                evidence_id="timestamp:records:updated_at", disposition="unresolved",
                rationale="A last update does not prove a complete change history.",
                evidence_level="medium",
            ),
        ],
        confidence=0.8,
    )
    validator = CandidateCoverageValidator()
    report = validator.validate(schema, ProcessCandidateList(candidates=[candidate]))
    assert not any(issue.location == "unrelated.created_at" for issue in report.issues)
    assert any(
        issue.code == "candidate_timestamp_unresolved"
        and issue.location == "records.updated_at"
        for issue in report.issues
    )
    assert not any(
        issue.code == "candidate_timestamp_disposition_missing"
        for issue in report.issues
    )
    missing = candidate.model_copy(
        update={"timestamp_dispositions": candidate.timestamp_dispositions[:1]}
    )
    missing_report = validator.validate(
        schema, ProcessCandidateList(candidates=[missing])
    )
    assert any(
        issue.code == "candidate_timestamp_disposition_missing"
        and issue.location == "records.updated_at"
        for issue in missing_report.issues
    )


def test_automatic_selection_abstains_before_agent3_for_weak_scope(
    tmp_path: Path,
) -> None:
    candidate = ProcessCandidate(
        name="Disconnected weak scope",
        description="Populated tables with no direct accepted relation.",
        relevant_tables=["orders", "payments"],
        main_object_types=["Order", "Payment"],
        possible_event_types=["Order Created", "Payment Received"],
        confidence=0.55,
    )
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    runner._configure_candidate_process_agent = lambda _config: None
    runner.candidate_process_agent = _StaticCandidateAgent(candidate)
    blueprint_spy = _BlueprintSpy()
    runner._configure_blueprint_agent = lambda _config: None
    runner.blueprint_agent = blueprint_spy

    state = runner.create_run(
        WorkflowRunRequest(
            dataset_id="mock_order_to_cash",
            manual_process_selection=False,
            enable_candidate_repair=False,
            run_id="automatic-selection-abstention",
        )
    )

    assert state.status == "waiting_for_process_selection"
    assert state.selection_review_required is True
    assert state.selection_review_issue_ids
    assert state.extraction_blueprint is None
    assert blueprint_spy.call_count == 0
    selected_issue_codes = {
        issue.code
        for issue in state.candidate_coverage_report.issues
        if candidate.candidate_id in issue.affected_mapping_ids
    }
    assert "candidate_relevant_tables_disconnected" in selected_issue_codes
    assert "candidate_selection_confidence_low" in selected_issue_codes


def test_order_to_cash_end_to_end_has_no_uncovered_process_timestamp() -> None:
    schema = DatasetManager().inspect_schema("mock_order_to_cash")
    candidate = _order_to_cash_candidate(schema)

    report = CandidateCoverageValidator().validate(
        schema,
        ProcessCandidateList(candidates=[candidate]),
    )

    assert not [
        issue
        for issue in report.issues
        if issue.code == "candidate_timestamp_uncovered"
    ]


def test_low_self_reported_confidence_alone_does_not_stop_grounded_automatic_scope(
    tmp_path,
):
    schema = DatasetManager().inspect_schema("mock_order_to_cash")
    candidate = _order_to_cash_candidate(schema).model_copy(update={"confidence": 0.55})
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    runner._configure_candidate_process_agent = lambda _config: None
    runner.candidate_process_agent = _StaticCandidateAgent(candidate)
    state = runner.create_run(
        WorkflowRunRequest(
            dataset_id="mock_order_to_cash",
            run_id="confidence-advisory",
            manual_process_selection=False,
            enable_candidate_repair=False,
            enable_repair=False,
        )
    )
    assert state.status == "completed"
    assert not state.selection_review_required
    assert any(
        i.code == "candidate_selection_confidence_low"
        for i in state.candidate_coverage_report.issues
    )


def test_candidate_coverage_report_serialization_and_workflow_artifact(
    tmp_path: Path,
) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")

    state = runner.create_run(
        WorkflowRunRequest(
            dataset_id="venue_operations_relational",
            manual_process_selection=True,
            run_id="candidate-coverage",
        )
    )

    report_path = (
        tmp_path / "runs" / "candidate-coverage" / "candidate_coverage_report.json"
    )
    restored = ProcessCandidateCoverageReport.from_json_file(report_path)
    assert state.candidate_coverage_report == restored
    assert state.agent_traces[0].llm_call_attempted is False
    assert restored.selected_candidate_name is None


def _venue_end_to_end_candidate(schema: SchemaContext) -> ProcessCandidate:
    candidates = CandidateProcessAgent(
        MockProvider(),
        execution_mode="mock",
    ).run(schema)
    return next(
        candidate
        for candidate in candidates.candidates
        if candidate.name == "Venue Operations End-to-End"
    )


def _order_to_cash_candidate(schema: SchemaContext) -> ProcessCandidate:
    candidates = CandidateProcessAgent(
        MockProvider(),
        execution_mode="mock",
    ).run(schema)
    return next(
        candidate
        for candidate in candidates.candidates
        if candidate.name == "Order-to-Cash"
    )


class _StaticCandidateAgent:
    last_trace = None

    def __init__(self, candidate: ProcessCandidate) -> None:
        self.candidate = candidate

    def run(self, _schema_context: SchemaContext) -> ProcessCandidateList:
        return ProcessCandidateList(candidates=[self.candidate])


class _BlueprintSpy:
    last_trace = None

    def __init__(self) -> None:
        self.call_count = 0

    def run(self, _schema_context, _process_selection):
        self.call_count += 1
        raise AssertionError("Agent 3 must not run before explicit scope review")
