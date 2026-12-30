from pathlib import Path

import pytest
from pydantic import ValidationError

from app.agents import (
    AgentExecutionError,
    BlueprintAgent,
    CandidateProcessAgent,
    CandidateRepairAgent,
)
from app.datasets.manager import DatasetManager
from app.domain.models import (
    AcceptCandidateWarningOperation,
    AddCandidateEventOperation,
    AddRelevantTableOperation,
    AddTimestampDispositionOperation,
    CandidateRepairPlan,
    ColumnInfo,
    EventMapping,
    EventObjectMapping,
    ExtractionBlueprint,
    ObjectMapping,
    ProcessCandidate,
    ProcessCandidateList,
    ProcessEventHint,
    SchemaContext,
    TableInfo,
    TimestampDisposition,
    ValidationIssue,
)
from app.llm.providers import MockProvider
from app.llm.types import LLMProviderError
from app.validation import apply_candidate_repair_plan
from app.workflow.runner import WorkflowRunner
from app.workflow.schemas import WorkflowRunRequest


def test_legacy_process_candidate_loads_without_event_hints() -> None:
    candidate = ProcessCandidate.model_validate(
        {
            "name": "Legacy",
            "description": "Historical candidate artifact.",
            "relevant_tables": ["competition_sessions"],
            "main_object_types": ["CompetitionSession"],
            "possible_event_types": ["Session Assigned"],
            "confidence": 0.7,
        }
    )

    assert candidate.event_hints == []


def test_successful_add_candidate_event_preserves_existing_scope() -> None:
    schema = DatasetManager().inspect_schema("venue_operations_relational")
    candidate = _weak_venue_candidate()
    issue = _timestamp_issue(candidate)

    application = apply_candidate_repair_plan(
        schema,
        candidate,
        [issue],
        _transport_scheduled_plan(candidate, issue),
    )

    repaired = application.repaired_candidate
    assert candidate.relevant_tables == repaired.relevant_tables
    assert candidate.main_object_types == repaired.main_object_types
    assert candidate.description == repaired.description
    assert candidate.assumptions == repaired.assumptions
    assert repaired.possible_event_types[-1] == "Transport Scheduled"
    assert repaired.event_hints[:-1] == candidate.event_hints
    assert repaired.event_hints[-1] == ProcessEventHint(
        event_type="Transport Scheduled",
        source_table="competition_sessions",
        timestamp_column="transport_scheduled_at",
        confidence=0.95,
        rationale="Populated timestamp evidence is in the selected scope.",
        originating_issue_ids=[issue.issue_id],
    )


def test_candidate_repair_batch_accepts_new_event_in_either_operation_order() -> None:
    schema = DatasetManager().inspect_schema("venue_operations_relational")
    candidate = _weak_venue_candidate()
    issue = _timestamp_issue(candidate)
    candidate_before = candidate.model_dump(mode="json")
    event_operation = _transport_scheduled_plan(candidate, issue).operations[0]
    disposition_operation = _transport_scheduled_disposition(issue)
    results = []

    for operations in (
        [disposition_operation, event_operation],
        [event_operation, disposition_operation],
    ):
        plan = CandidateRepairPlan(
            target_candidate_name=candidate.name,
            triggering_issue_ids=[issue.issue_id],
            reason="Bind supplied timestamp evidence to an explicitly added hint.",
            operations=operations,
        )
        plan_before = plan.model_dump(mode="json")
        repaired = apply_candidate_repair_plan(
            schema, candidate, [issue], plan
        ).repaired_candidate
        results.append(repaired.model_dump(mode="json"))
        assert repaired.possible_event_types[-1] == "Transport Scheduled"
        assert repaired.event_hints[-1].timestamp_column == "transport_scheduled_at"
        assert next(
            item
            for item in repaired.timestamp_dispositions
            if item.evidence_id
            == "timestamp:competition_sessions:transport_scheduled_at"
        ).event_type == "Transport Scheduled"
        assert candidate.model_dump(mode="json") == candidate_before
        assert plan.model_dump(mode="json") == plan_before

    assert results[0] == results[1]


def test_candidate_repair_disposition_can_still_bind_an_existing_event() -> None:
    schema = DatasetManager().inspect_schema("venue_operations_relational")
    candidate = _weak_venue_candidate()
    candidate = candidate.model_copy(
        update={
            "possible_event_types": [
                *candidate.possible_event_types,
                "Transport Scheduled",
            ]
        }
    )
    issue = _timestamp_issue(candidate)
    plan = CandidateRepairPlan(
        target_candidate_name=candidate.name,
        triggering_issue_ids=[issue.issue_id],
        reason="Record supplied evidence for an existing event name.",
        operations=[_transport_scheduled_disposition(issue)],
    )

    repaired = apply_candidate_repair_plan(
        schema, candidate, [issue], plan
    ).repaired_candidate

    assert repaired.possible_event_types == candidate.possible_event_types
    assert repaired.event_hints == candidate.event_hints
    assert repaired.timestamp_dispositions[-1].event_type == "Transport Scheduled"


def test_candidate_repair_disposition_alone_cannot_create_event() -> None:
    schema = DatasetManager().inspect_schema("venue_operations_relational")
    candidate = _weak_venue_candidate()
    issue = _timestamp_issue(candidate)
    before = candidate.model_dump(mode="json")
    plan = CandidateRepairPlan(
        target_candidate_name=candidate.name,
        triggering_issue_ids=[issue.issue_id],
        reason="A mapped name alone is not an event hint.",
        operations=[_transport_scheduled_disposition(issue)],
    )

    with pytest.raises(ValueError, match="event outside the candidate scope"):
        apply_candidate_repair_plan(schema, candidate, [issue], plan)

    assert candidate.model_dump(mode="json") == before


@pytest.mark.parametrize(
    ("invalid_field", "invalid_value", "error"),
    [
        ("source_table", "missing_table", "unknown table"),
        ("timestamp_column", "missing_at", "unknown timestamp column"),
        ("source_table", "inspected_outside_scope", "included in relevant_tables"),
        ("event_type", "   ", "event name must not be empty"),
    ],
)
def test_candidate_repair_batch_invalid_hint_rolls_back_all_operations(
    invalid_field: str, invalid_value: str, error: str
) -> None:
    schema = DatasetManager().inspect_schema("venue_operations_relational")
    schema = schema.model_copy(
        update={
            "tables": [
                *schema.tables,
                TableInfo(
                    name="inspected_outside_scope",
                    columns=[
                        ColumnInfo(name="transport_scheduled_at", data_type="TEXT")
                    ],
                ),
            ]
        }
    )
    candidate = _weak_venue_candidate()
    issue = _timestamp_issue(candidate)
    event_operation = _transport_scheduled_plan(candidate, issue).operations[0]
    assert event_operation.operation == "add_candidate_event"
    invalid_operation = event_operation.model_copy(
        update={
            "hint": event_operation.hint.model_copy(
                update={invalid_field: invalid_value}
            )
        }
    )
    plan = CandidateRepairPlan(
        target_candidate_name=candidate.name,
        triggering_issue_ids=[issue.issue_id],
        reason="The entire patch must fail when a new hint is invalid.",
        operations=[_transport_scheduled_disposition(issue), invalid_operation],
    )
    before = candidate.model_dump(mode="json")
    plan_before = plan.model_dump(mode="json")

    with pytest.raises(ValueError, match=error):
        apply_candidate_repair_plan(schema, candidate, [issue], plan)

    assert candidate.model_dump(mode="json") == before
    assert plan.model_dump(mode="json") == plan_before


def test_candidate_repair_batch_unknown_evidence_rolls_back_valid_event() -> None:
    schema = DatasetManager().inspect_schema("venue_operations_relational")
    candidate = _weak_venue_candidate()
    issue = _timestamp_issue(candidate)
    event_operation = _transport_scheduled_plan(candidate, issue).operations[0]
    disposition = _transport_scheduled_disposition(issue)
    disposition = disposition.model_copy(
        update={
            "disposition": disposition.disposition.model_copy(
                update={"evidence_id": "timestamp:competition_sessions:missing_at"}
            )
        }
    )
    plan = CandidateRepairPlan(
        target_candidate_name=candidate.name,
        triggering_issue_ids=[issue.issue_id],
        reason="An otherwise valid event cannot admit unavailable evidence.",
        operations=[event_operation, disposition],
    )
    before = candidate.model_dump(mode="json")

    with pytest.raises(ValueError, match="unknown schema evidence"):
        apply_candidate_repair_plan(schema, candidate, [issue], plan)

    assert candidate.model_dump(mode="json") == before


def test_candidate_repair_batch_conflicting_new_hint_rolls_back_valid_hint() -> None:
    schema = DatasetManager().inspect_schema("venue_operations_relational")
    candidate = _weak_venue_candidate()
    issue = _timestamp_issue(candidate)
    event_operation = _transport_scheduled_plan(candidate, issue).operations[0]
    assert event_operation.operation == "add_candidate_event"
    conflict = event_operation.model_copy(
        update={
            "hint": event_operation.hint.model_copy(
                update={"timestamp_column": "shuttle_departure_at"}
            )
        }
    )
    plan = CandidateRepairPlan(
        target_candidate_name=candidate.name,
        triggering_issue_ids=[issue.issue_id],
        reason="A later conflict must roll back the earlier valid new hint.",
        operations=[
            event_operation,
            _transport_scheduled_disposition(issue),
            conflict,
        ],
    )
    before = candidate.model_dump(mode="json")
    plan_before = plan.model_dump(mode="json")

    with pytest.raises(ValueError, match="conflicts"):
        apply_candidate_repair_plan(schema, candidate, [issue], plan)

    assert candidate.model_dump(mode="json") == before
    assert plan.model_dump(mode="json") == plan_before


def _transport_scheduled_disposition(
    issue: ValidationIssue,
) -> AddTimestampDispositionOperation:
    return AddTimestampDispositionOperation(
        operation="add_timestamp_disposition",
        disposition=TimestampDisposition(
            evidence_id="timestamp:competition_sessions:transport_scheduled_at",
            disposition="mapped_to_event",
            event_type="Transport Scheduled",
            rationale="The same patch supplies its source/time event hint.",
            evidence_level="high",
        ),
        originating_issue_ids=[issue.issue_id],
        reason="Bind supplied timestamp evidence to the event hint.",
    )


def test_candidate_repair_rejects_unknown_table() -> None:
    schema = DatasetManager().inspect_schema("venue_operations_relational")
    candidate = _weak_venue_candidate()
    issue = _timestamp_issue(candidate)
    plan = CandidateRepairPlan(
        target_candidate_name=candidate.name,
        triggering_issue_ids=[issue.issue_id],
        reason="Invalid table test.",
        operations=[
            AddRelevantTableOperation(
                operation="add_relevant_table",
                table_name="missing_table",
                originating_issue_ids=[issue.issue_id],
                reason="Synthetic invalid operation.",
            )
        ],
    )

    with pytest.raises(ValueError, match="unknown table"):
        apply_candidate_repair_plan(schema, candidate, [issue], plan)


def test_candidate_repair_rejects_unknown_timestamp_column() -> None:
    schema = DatasetManager().inspect_schema("venue_operations_relational")
    candidate = _weak_venue_candidate()
    issue = _timestamp_issue(candidate)
    plan = _transport_scheduled_plan(candidate, issue)
    operation = plan.operations[0]
    assert operation.operation == "add_candidate_event"
    plan = plan.model_copy(
        update={
            "operations": [
                operation.model_copy(
                    update={
                        "hint": operation.hint.model_copy(
                            update={"timestamp_column": "missing_at"}
                        )
                    }
                )
            ]
        }
    )

    with pytest.raises(ValueError, match="unknown timestamp column"):
        apply_candidate_repair_plan(schema, candidate, [issue], plan)


def test_candidate_repair_enriches_existing_event_without_duplicating_name() -> None:
    schema = DatasetManager().inspect_schema("venue_operations_relational")
    candidate = _weak_venue_candidate().model_copy(
        update={
            "possible_event_types": [
                *_weak_venue_candidate().possible_event_types,
                "Transport Scheduled",
            ]
        }
    )
    issue = _timestamp_issue(candidate)

    application = apply_candidate_repair_plan(
        schema, candidate, [issue], _transport_scheduled_plan(candidate, issue)
    )
    assert (
        application.repaired_candidate.possible_event_types
        == candidate.possible_event_types
    )
    assert (
        application.repaired_candidate.event_hints[-1].event_type
        == "Transport Scheduled"
    )


def test_identical_candidate_event_hint_replay_is_non_mutating():
    schema = DatasetManager().inspect_schema("venue_operations_relational")
    candidate = _weak_venue_candidate()
    issue = _timestamp_issue(candidate)
    plan = _transport_scheduled_plan(candidate, issue)
    first = apply_candidate_repair_plan(schema, candidate, [issue], plan)
    second = apply_candidate_repair_plan(
        schema, first.repaired_candidate, [issue], plan
    )
    assert second.repaired_candidate is first.repaired_candidate
    assert second.changes_made == []


def test_conflicting_candidate_event_hint_cannot_overwrite_source_clock():
    schema = DatasetManager().inspect_schema("venue_operations_relational")
    candidate = _weak_venue_candidate()
    issue = _timestamp_issue(candidate)
    plan = _transport_scheduled_plan(candidate, issue)
    first = apply_candidate_repair_plan(
        schema, candidate, [issue], plan
    ).repaired_candidate
    plan.operations[0].hint.timestamp_column = "shuttle_departure_at"
    with pytest.raises(ValueError, match="conflicts"):
        apply_candidate_repair_plan(schema, first, [issue], plan)
    assert first.event_hints[-1].timestamp_column == "transport_scheduled_at"


def test_candidate_repair_rejects_disconnected_added_table() -> None:
    venue = DatasetManager().inspect_schema("venue_operations_relational")
    schema = SchemaContext(
        tables=[
            *venue.tables,
            TableInfo(
                name="isolated",
                columns=[ColumnInfo(name="id", data_type="INTEGER")],
            ),
        ],
        foreign_keys=venue.foreign_keys,
    )
    candidate = _weak_venue_candidate()
    issue = _timestamp_issue(candidate)
    plan = CandidateRepairPlan(
        target_candidate_name=candidate.name,
        triggering_issue_ids=[issue.issue_id],
        reason="Invalid connectivity test.",
        operations=[
            AddRelevantTableOperation(
                operation="add_relevant_table",
                table_name="isolated",
                originating_issue_ids=[issue.issue_id],
                reason="Synthetic invalid operation.",
            )
        ],
    )

    with pytest.raises(ValueError, match="schema-disconnected"):
        apply_candidate_repair_plan(schema, candidate, [issue], plan)


def test_candidate_repair_requires_every_triggering_issue_to_be_addressed() -> None:
    schema = DatasetManager().inspect_schema("venue_operations_relational")
    candidate = _weak_venue_candidate()
    issue = _timestamp_issue(candidate)
    plan = CandidateRepairPlan(
        target_candidate_name=candidate.name,
        triggering_issue_ids=[issue.issue_id],
        reason="Unaddressed issue test.",
        operations=[],
    )

    with pytest.raises(ValueError, match="does not address"):
        apply_candidate_repair_plan(schema, candidate, [issue], plan)


def test_accept_warning_plan_is_non_mutating() -> None:
    schema = DatasetManager().inspect_schema("venue_operations_relational")
    candidate = _weak_venue_candidate()
    issue = _timestamp_issue(candidate)
    plan = CandidateRepairPlan(
        target_candidate_name=candidate.name,
        triggering_issue_ids=[issue.issue_id],
        reason="Keep ambiguous timestamp out of scope.",
        operations=[
            AcceptCandidateWarningOperation(
                operation="accept_candidate_warning",
                issue_id=issue.issue_id,
                rationale="Semantic evidence is insufficient.",
            )
        ],
    )

    application = apply_candidate_repair_plan(
        schema,
        candidate,
        [issue],
        plan,
    )

    assert application.repaired_candidate == candidate


def test_unsupported_candidate_operation_is_rejected_by_schema() -> None:
    candidate = _weak_venue_candidate()
    issue = _timestamp_issue(candidate)

    with pytest.raises(ValidationError):
        CandidateRepairPlan.model_validate(
            {
                "target_candidate_name": candidate.name,
                "triggering_issue_ids": [issue.issue_id],
                "reason": "Unsupported mutation.",
                "operations": [
                    {
                        "operation": "replace_description",
                        "description": "Silently replaced scope.",
                    }
                ],
            }
        )


def test_candidate_repair_json_retry_is_separate_from_workflow_attempts() -> None:
    schema = DatasetManager().inspect_schema("venue_operations_relational")
    candidate = _weak_venue_candidate()
    issue = _timestamp_issue(candidate)
    valid_plan = _transport_scheduled_plan(candidate, issue)
    provider = MockProvider(response=["not-json", valid_plan.to_json()])
    agent = CandidateRepairAgent(provider)

    result = agent.run(schema, candidate, [issue])

    assert result == valid_plan
    assert len(provider.requests) == 2
    assert agent.last_trace is not None
    assert len(agent.last_trace.raw_response["attempts"]) == 2


def test_candidate_repair_rejects_malformed_plan_after_format_retry() -> None:
    schema = DatasetManager().inspect_schema("venue_operations_relational")
    candidate = _weak_venue_candidate()
    issue = _timestamp_issue(candidate)
    provider = MockProvider(response=["not-json", "still-not-json"])
    agent = CandidateRepairAgent(provider)

    with pytest.raises(
        AgentExecutionError,
        match="invalid structured JSON twice",
    ):
        agent.run(schema, candidate, [issue])

    assert len(provider.requests) == 2
    assert agent.last_trace is not None
    assert agent.last_trace.parsing_success is False


def test_candidate_repair_feature_disabled_makes_no_provider_call(
    tmp_path: Path,
) -> None:
    provider = MockProvider(response="not valid JSON")
    runner = WorkflowRunner(
        output_root=tmp_path / "runs",
        llm_provider=provider,
    )

    state = runner.create_run(
        WorkflowRunRequest(
            human_in_the_loop=False,
            enable_candidate_repair=False,
            run_id="candidate-repair-disabled",
        )
    )

    assert state.status == "completed"
    assert state.enable_candidate_repair is False
    assert state.candidate_repair_history.attempts == []
    assert provider.requests == []


def test_candidate_repair_zero_attempts_makes_no_provider_call(
    tmp_path: Path,
) -> None:
    provider = MockProvider(response="not valid JSON")
    runner, _capture = _venue_runner_with_omitted_event(tmp_path, provider)

    state = runner.create_run(
        WorkflowRunRequest(
            dataset_id="venue_operations_relational",
            human_in_the_loop=False,
            enable_candidate_repair=True,
            max_candidate_repair_attempts=0,
            run_id="candidate-repair-zero",
        )
    )

    assert state.final_selected_process_candidate is not None
    assert "Transport Scheduled" not in (
        state.final_selected_process_candidate.possible_event_types
    )
    assert state.candidate_repair_history.attempts == []
    assert provider.requests == []


def test_candidate_repair_zero_attempts_does_not_require_provider_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    runner = WorkflowRunner(output_root=tmp_path / "runs")

    state = runner.create_run(
        WorkflowRunRequest(
            human_in_the_loop=False,
            enable_candidate_repair=True,
            max_candidate_repair_attempts=0,
            run_id="candidate-repair-zero-no-key",
        )
    )

    assert state.status == "completed"
    assert state.candidate_repair_history.attempts == []


def test_candidate_repair_requires_provider_configuration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    runner = WorkflowRunner(output_root=tmp_path / "runs")

    with pytest.raises(LLMProviderError, match="Missing XAI_API_KEY"):
        runner.create_run(
            WorkflowRunRequest(
                human_in_the_loop=False,
                enable_candidate_repair=True,
                run_id="candidate-repair-missing-key",
            )
        )

    assert not (tmp_path / "runs" / "candidate-repair-missing-key").exists()


def test_venue_targeted_repair_revalidates_and_reaches_agent_3(
    tmp_path: Path,
) -> None:
    original = _weak_venue_candidate()
    issue = _timestamp_issue(original)
    plan = _transport_scheduled_plan(original, issue)
    provider = MockProvider(
        response=plan.to_json(),
        raw_response={
            "usage": {
                "prompt_tokens": 20,
                "completion_tokens": 10,
                "reasoning_tokens": 5,
                "total_tokens": 35,
                "cost_in_usd_ticks": 10000000,
            }
        },
        model="mock-candidate-repair",
        temperature=0.0,
        max_tokens=500,
    )
    runner, capture = _venue_runner_with_omitted_event(tmp_path, provider)

    state = runner.create_run(
        WorkflowRunRequest(
            dataset_id="venue_operations_relational",
            human_in_the_loop=False,
            enable_candidate_repair=True,
            max_candidate_repair_attempts=1,
            run_id="venue-candidate-repaired",
        )
    )

    assert state.status == "completed"
    assert state.enable_candidate_repair is True
    assert state.max_candidate_repair_attempts == 1
    assert state.candidate_repair_strategy == "targeted_llm"
    assert len(provider.requests) == 1
    assert state.original_selected_process_candidate is not None
    assert "Transport Scheduled" not in (
        state.original_selected_process_candidate.possible_event_types
    )
    assert state.final_selected_process_candidate is not None
    assert "Transport Scheduled" in (
        state.final_selected_process_candidate.possible_event_types
    )
    assert state.repaired_selected_process_candidate == (
        state.final_selected_process_candidate
    )
    assert len(state.candidate_repair_history.attempts) == 1
    assert state.candidate_repair_history.attempts[0].success is True
    assert state.process_selection is not None
    assert state.process_selection.selected_candidate == (
        state.final_selected_process_candidate
    )
    assert capture.received_candidates == [state.final_selected_process_candidate]
    assert all(
        not (
            issue.code == "candidate_timestamp_uncovered"
            and issue.observed.get("column") == "transport_scheduled_at"
            and "candidate:Venue Operations End-to-End" in issue.affected_mapping_ids
        )
        for issue in state.candidate_coverage_report.issues
    )
    assert state.total_prompt_tokens == 20
    assert state.total_completion_tokens == 10
    assert state.total_reasoning_tokens == 5
    assert state.total_tokens == 35
    assert state.total_estimated_cost_usd == pytest.approx(0.001)
    assert any(
        trace.agent_name == "agent_1_candidate_repair" and trace.llm_call_attempted
        for trace in state.agent_traces
    )
    run_dir = tmp_path / "runs" / "venue-candidate-repaired"
    assert (run_dir / "original_selected_process_candidate.json").exists()
    assert (run_dir / "repaired_selected_process_candidate.json").exists()
    assert (run_dir / "final_selected_process_candidate.json").exists()
    assert (run_dir / "candidate_repair_history.json").exists()
    assert (
        run_dir / "repair" / "agent1_candidates" / "attempt_01" / "repair_plan.json"
    ).exists()


def _transport_scheduled_plan(
    candidate: ProcessCandidate,
    issue: ValidationIssue,
) -> CandidateRepairPlan:
    return CandidateRepairPlan(
        target_candidate_name=candidate.name,
        triggering_issue_ids=[issue.issue_id],
        reason="Represent populated transport scheduling timestamp evidence.",
        operations=[
            AddCandidateEventOperation(
                operation="add_candidate_event",
                hint=ProcessEventHint(
                    event_type="Transport Scheduled",
                    source_table="competition_sessions",
                    timestamp_column="transport_scheduled_at",
                    confidence=0.95,
                    rationale=(
                        "Populated timestamp evidence is in the selected scope."
                    ),
                    originating_issue_ids=[issue.issue_id],
                ),
                reason="Add only the missing timestamp-backed event.",
            )
        ],
    )


def _timestamp_issue(candidate: ProcessCandidate) -> ValidationIssue:
    return ValidationIssue(
        issue_id=(
            "candidate-timestamp-uncovered-venue-operations-end-to-end-"
            "competition-sessions-transport-scheduled-at"
        ),
        category="semantic_process_validation",
        severity="warning",
        stage="agent1_process_candidates",
        code="candidate_timestamp_uncovered",
        message="Transport scheduling timestamp is not represented.",
        affected_artifact="process_candidates",
        affected_mapping_ids=[f"candidate:{candidate.name}"],
        location="competition_sessions.transport_scheduled_at",
        suggested_repair_target="agent1_candidates",
        observed={
            "table": "competition_sessions",
            "column": "transport_scheduled_at",
            "represented": False,
        },
        expected={"represented": True},
        supported_repair_strategies=["targeted_llm_patch", "human_review"],
        blocking=False,
    )


def _weak_venue_candidate() -> ProcessCandidate:
    schema = DatasetManager().inspect_schema("venue_operations_relational")
    candidates = CandidateProcessAgent(
        MockProvider(),
        execution_mode="mock",
    ).run(schema)
    original = next(
        candidate
        for candidate in candidates.candidates
        if candidate.name == "Venue Operations End-to-End"
    )
    return original.model_copy(
        update={
            "possible_event_types": [
                event_type
                for event_type in original.possible_event_types
                if event_type != "Transport Scheduled"
            ],
            "event_hints": [
                hint
                for hint in original.event_hints
                if hint.event_type != "Transport Scheduled"
            ],
        }
    )


def _venue_runner_with_omitted_event(
    tmp_path: Path,
    provider: MockProvider,
):
    schema = DatasetManager().inspect_schema("venue_operations_relational")
    generated = CandidateProcessAgent(
        MockProvider(),
        execution_mode="mock",
    ).run(schema)
    weak = _weak_venue_candidate()
    candidates = ProcessCandidateList(
        candidates=[
            weak if candidate.name == weak.name else candidate
            for candidate in generated.candidates
        ]
    )
    runner = WorkflowRunner(
        output_root=tmp_path / "runs",
        llm_provider=provider,
    )
    runner._configure_candidate_process_agent = lambda _config: None
    runner.candidate_process_agent = _StaticCandidateAgent(candidates)
    capture = _CapturingBlueprintAgent()
    runner._configure_blueprint_agent = lambda _config: None
    runner.blueprint_agent = capture
    return runner, capture


class _StaticCandidateAgent:
    def __init__(self, candidates: ProcessCandidateList) -> None:
        self.candidates = candidates
        self.last_trace = None

    def run(self, _schema_context: SchemaContext) -> ProcessCandidateList:
        return self.candidates


class _CapturingBlueprintAgent:
    def __init__(self) -> None:
        self.received_candidates: list[ProcessCandidate] = []
        self.last_trace = None

    def run(self, schema_context, process_selection):
        self.received_candidates.append(process_selection.selected_candidate)
        agent = BlueprintAgent(MockProvider(), execution_mode="deterministic")
        # Record the same deterministic no-LLM trace contract while returning a
        # schema-valid Venue blueprint for this focused workflow regression.
        agent._record_generated_output(
            input_payload={
                "schema_context": schema_context,
                "process_selection": process_selection,
            },
            output=_venue_blueprint(),
            execution_mode="deterministic",
            output_source="deterministic_generator",
        )
        self.last_trace = agent.last_trace
        return _venue_blueprint()


def _venue_blueprint() -> ExtractionBlueprint:
    events = [
        EventMapping(
            event_type="Athlete Registered",
            activity_label="Athlete Registered",
            source_table="athletes",
            event_id_expression=("'athlete-' || CAST(athletes.athlete_id AS TEXT)"),
            timestamp_expression="athletes.registered_at",
        ),
        EventMapping(
            event_type="Transport Scheduled",
            activity_label="Transport Scheduled",
            source_table="competition_sessions",
            event_id_expression=(
                "'scheduled-' || CAST(competition_sessions.session_id AS TEXT)"
            ),
            timestamp_expression="competition_sessions.transport_scheduled_at",
        ),
        EventMapping(
            event_type="Shuttle Departed",
            activity_label="Shuttle Departed",
            source_table="competition_sessions",
            event_id_expression=(
                "'shuttle-' || CAST(competition_sessions.session_id AS TEXT)"
            ),
            timestamp_expression="competition_sessions.shuttle_departure_at",
        ),
        EventMapping(
            event_type="Competition Participated",
            activity_label="Competition Participated",
            source_table="competition_sessions",
            event_id_expression=(
                "'participated-' || CAST(competition_sessions.session_id AS TEXT)"
            ),
            timestamp_expression=("competition_sessions.competition_participated_at"),
        ),
    ]
    return ExtractionBlueprint(
        target_process="Venue Operations End-to-End",
        extraction_scope="Focused candidate-repair regression.",
        object_mappings=[
            ObjectMapping(
                object_type="Athlete",
                source_table="athletes",
                object_id_expression="athletes.athlete_id",
            ),
            ObjectMapping(
                object_type="CompetitionSession",
                source_table="competition_sessions",
                object_id_expression="competition_sessions.session_id",
            ),
        ],
        event_mappings=events,
        event_to_object_mappings=[
            EventObjectMapping(
                event_type="Athlete Registered",
                object_type="Athlete",
                object_id_expression="athletes.athlete_id",
                qualifier="registers",
            ),
            *[
                EventObjectMapping(
                    event_type=event.event_type,
                    object_type="CompetitionSession",
                    object_id_expression="competition_sessions.session_id",
                    qualifier="session lifecycle",
                )
                for event in events
                if event.source_table == "competition_sessions"
            ],
        ],
        object_to_object_mappings=[],
        attribute_mappings=[],
        join_paths=[],
        filters=[],
        assumptions=[],
        uncertainties=[],
    )
