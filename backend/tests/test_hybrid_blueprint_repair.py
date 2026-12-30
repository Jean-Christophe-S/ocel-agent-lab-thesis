from pathlib import Path

import pytest

from app.agents import BlueprintAgent, CandidateProcessAgent, ProcessSelectionAgent
from app.agents.base import AgentExecutionError
from app.agents.validation_repair import ValidationRepairAgent
from app.datasets.manager import DatasetManager
from app.domain.models import (
    AddE2OMappingOperation,
    AddEventMappingOperation,
    EventMapping,
    EventObjectMapping,
    ExtractionBlueprint,
    ObjectMapping,
    ProcessSelection,
    RepairPlan,
    UpdateO2ORelationSemanticsOperation,
)
from app.domain.relation_semantics import O2O_DOMAIN_PREDICATE_NAMESPACE_VERSION
from app.llm.providers import MockProvider
from app.validation import (
    BlueprintInformationLossValidator,
    BlueprintLifecycleCoverageValidator,
    blueprint_repair_decision,
    build_schema_evidence_catalog,
    validate_and_apply_hybrid_blueprint_plan,
)
from app.validation.repair_dispatch import semantic_repair_dispatch
from app.validation.validators import BlueprintConsistencyValidator
from app.workflow.runner import WorkflowRunner
from app.workflow.schemas import WorkflowRunRequest


def test_hybrid_plan_adds_missing_venue_event_but_leaves_fanout_for_review() -> None:
    schema, selection, blueprint, issues = _venue_hybrid_case()
    plan = _venue_hybrid_plan(issues)

    application = validate_and_apply_hybrid_blueprint_plan(
        schema,
        selection,
        blueprint,
        issues,
        plan,
    )

    repaired = application.repaired_blueprint
    assert "Transport Scheduled" in {
        mapping.event_type for mapping in repaired.event_mappings
    }
    competition_session_pairs = {
        (mapping.event_type, mapping.object_type)
        for mapping in repaired.event_to_object_mappings
        if mapping.object_type == "CompetitionSession"
    }
    assert ("Transport Scheduled", "CompetitionSession") in competition_session_pairs
    remaining = _supported_issues(selection, repaired)
    assert {
        (issue.observed.get("event_type"), issue.observed.get("object_type"))
        for issue in remaining
        if issue.code == "expected_lifecycle_event_missing"
    } >= {
        ("Transport Scheduled", "Athlete"),
        ("Shuttle Departed", "Athlete"),
        ("Competition Participated", "Athlete"),
    }
    assert all(
        blueprint_repair_decision(issue).strategy == "human_review"
        for issue in remaining
        if issue.code == "expected_lifecycle_event_missing"
    )


def test_hybrid_agent_returns_only_structured_plan_and_records_usage() -> None:
    schema, selection, blueprint, issues = _venue_hybrid_case()
    plan = _venue_hybrid_plan(issues)
    provider = MockProvider(
        response=plan.to_json(),
        raw_response={
            "usage": {
                "prompt_tokens": 17,
                "completion_tokens": 11,
                "reasoning_tokens": 3,
                "total_tokens": 31,
                "cost_in_usd_ticks": 2000000,
            }
        },
        model="mock-blueprint-repair",
    )
    agent = ValidationRepairAgent(provider)

    generated = agent.run_hybrid_blueprint_repair(
        schema,
        selection,
        blueprint,
        issues,
    )

    assert generated == plan
    assert len(provider.requests) == 1
    properties = provider.requests[0].response_schema["properties"]
    target_schema = properties["target_artifact"]
    assert target_schema["const"] == "extraction_blueprint"
    assert agent.last_trace is not None
    assert agent.last_trace.llm_call_attempted is True
    assert agent.last_trace.token_usage is not None
    assert agent.last_trace.token_usage["prompt_tokens"] == 17
    assert agent.last_trace.token_usage["completion_tokens"] == 11
    assert agent.last_trace.token_usage["reasoning_tokens"] == 3
    assert agent.last_trace.token_usage["total_tokens"] == 31
    relevant_tables = set(selection.selected_candidate.relevant_tables)
    relevant_tables.update(
        mapping.source_table for mapping in blueprint.object_mappings
    )
    relevant_tables.update(mapping.source_table for mapping in blueprint.event_mappings)
    expected_path_ids = {
        candidate.evidence_id
        for candidate in build_schema_evidence_catalog(schema).path_candidates
        if candidate.source_table in relevant_tables
        and candidate.target_table in relevant_tables
    }
    supplied_candidates = agent.last_trace.input_snapshot["relevant_evidence_catalog"][
        "path_candidates"
    ]
    supplied_path_ids = {candidate["evidence_id"] for candidate in supplied_candidates}
    assert supplied_path_ids == expected_path_ids
    assert supplied_path_ids
    assert supplied_path_ids <= set(agent.last_trace.rendered_prompt.split('"'))


def test_hybrid_plan_can_replace_generic_o2o_with_evidenced_domain_semantics() -> None:
    schema = DatasetManager().inspect_schema("mock_order_to_cash")
    candidates = CandidateProcessAgent(MockProvider(), execution_mode="mock").run(
        schema
    )
    selection = ProcessSelectionAgent(MockProvider()).run(
        candidates,
        human_in_the_loop=False,
    )
    blueprint = BlueprintAgent(MockProvider(), execution_mode="deterministic").run(
        schema, selection
    )
    original = blueprint.object_to_object_mappings[0]
    generic = original.model_copy(
        update={
            "qualifier": "references",
            "predicate_namespace_version": "1.0",
            "relation_type": "references",
            "inverse_relation_type": "referenced_by",
            "canonical_direction": "forward",
        }
    )
    blueprint = blueprint.model_copy(
        update={
            "object_to_object_mappings": [
                generic,
                *blueprint.object_to_object_mappings[1:],
            ]
        }
    )
    issues = [
        issue
        for issue in BlueprintConsistencyValidator().validate(schema, blueprint)
        if issue.code == "o2o_predicate_generic"
    ]
    assert len(issues) == 1
    plan = RepairPlan(
        target_artifact="extraction_blueprint",
        reason="Replace one validator-identified generic fallback.",
        triggering_issue_ids=[issues[0].issue_id],
        operations=[
            UpdateO2ORelationSemanticsOperation(
                operation="update_o2o_relation_semantics",
                source_object_type=generic.source_object_type,
                target_object_type=generic.target_object_type,
                predicate_namespace_version=(O2O_DOMAIN_PREDICATE_NAMESPACE_VERSION),
                relation_type="belongs_to_account",
                inverse_relation_type="owns_business_record",
                canonical_direction="forward",
                relation_description=(
                    "The supplied direct foreign key grounds this business relation."
                ),
                reason="Preserve specific semantics without changing endpoints.",
            )
        ],
    )

    application = validate_and_apply_hybrid_blueprint_plan(
        schema,
        selection,
        blueprint,
        issues,
        plan,
    )

    repaired = application.repaired_blueprint.object_to_object_mappings[0]
    assert repaired.relation_type == "belongs_to_account"
    assert repaired.predicate_namespace_version == "domain:1.0"
    assert generic.relation_type == "references"


def test_hybrid_agent_rejects_malformed_plan_after_json_retry() -> None:
    schema, selection, blueprint, issues = _venue_hybrid_case()
    provider = MockProvider(response=["not-json", "still-not-json"])
    agent = ValidationRepairAgent(provider)

    with pytest.raises(
        AgentExecutionError,
        match="invalid structured JSON twice",
    ):
        agent.run_hybrid_blueprint_repair(
            schema,
            selection,
            blueprint,
            issues,
        )

    assert len(provider.requests) == 2
    assert agent.last_trace is not None
    assert agent.last_trace.parsing_success is False


def test_hybrid_plan_rejects_unknown_event_source_table() -> None:
    schema, selection, blueprint, issues = _venue_hybrid_case()
    plan = _venue_hybrid_plan(issues)
    operations = list(plan.operations)
    added_event = operations[0]
    assert added_event.operation == "add_event_mapping"
    operations[0] = added_event.model_copy(
        update={
            "mapping": added_event.mapping.model_copy(
                update={"source_table": "invented_table"}
            )
        }
    )

    with pytest.raises(ValueError, match="unknown table"):
        validate_and_apply_hybrid_blueprint_plan(
            schema,
            selection,
            blueprint,
            issues,
            plan.model_copy(update={"operations": operations}),
        )


def test_hybrid_plan_rejects_invalid_added_relation_expression() -> None:
    schema, selection, blueprint, issues = _venue_hybrid_case()
    plan = _venue_hybrid_plan(issues)
    operations = list(plan.operations)
    added_relation = operations[1]
    assert added_relation.operation == "add_e2o_mapping"
    operations[1] = added_relation.model_copy(
        update={
            "mapping": added_relation.mapping.model_copy(
                update={"object_id_expression": "competition_sessions.missing_id"}
            )
        }
    )

    with pytest.raises(ValueError, match="deterministic validation"):
        validate_and_apply_hybrid_blueprint_plan(
            schema,
            selection,
            blueprint,
            issues,
            plan.model_copy(update={"operations": operations}),
        )


def test_hybrid_workflow_is_disabled_by_default_and_makes_no_llm_call(
    tmp_path: Path,
) -> None:
    provider = MockProvider(response="not-json")
    runner = WorkflowRunner(
        output_root=tmp_path / "runs",
        llm_provider=provider,
    )

    state = runner.create_run(
        WorkflowRunRequest(
            human_in_the_loop=False,
            enable_repair=True,
            run_id="hybrid-default-disabled",
        )
    )

    assert state.status == "completed"
    assert state.blueprint_repair_strategy == "deterministic_only"
    assert provider.requests == []


def test_hybrid_zero_attempt_budget_does_not_configure_or_call_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    runner = WorkflowRunner(output_root=tmp_path / "runs")

    state = runner.create_run(
        WorkflowRunRequest(
            human_in_the_loop=False,
            enable_repair=True,
            max_repair_attempts=0,
            blueprint_repair_strategy="hybrid",
            run_id="hybrid-zero-attempts",
        )
    )

    assert state.status == "completed"
    assert state.repair_history.attempts == []


def test_venue_hybrid_workflow_repairs_targeted_semantic_gaps(
    tmp_path: Path,
) -> None:
    _schema, _selection, blueprint, issues = _venue_hybrid_case()
    plan = _venue_workflow_plan(_schema, _selection, blueprint, issues)
    provider = MockProvider(
        response=plan.to_json(),
        raw_response={
            "usage": {
                "prompt_tokens": 23,
                "completion_tokens": 13,
                "reasoning_tokens": 5,
                "total_tokens": 41,
                "cost_in_usd_ticks": 3000000,
            }
        },
        model="mock-blueprint-repair",
    )
    runner = WorkflowRunner(
        output_root=tmp_path / "runs",
        llm_provider=provider,
    )
    runner.blueprint_agent = _StaticBlueprintAgent(blueprint)
    runner._configure_blueprint_agent = lambda _agent_config: None

    state = runner.create_run(
        WorkflowRunRequest(
            dataset_id="venue_operations_relational",
            human_in_the_loop=False,
            enable_repair=True,
            max_repair_attempts=2,
            blueprint_repair_strategy="hybrid",
            run_id="venue-hybrid-blueprint",
        )
    )

    assert state.status == "completed"
    assert len(provider.requests) == 1
    assert state.extraction_blueprint is not None
    assert "Transport Scheduled" in {
        mapping.event_type for mapping in state.extraction_blueprint.event_mappings
    }
    assert state.repair_history.attempts[-1].repair_strategy == "targeted_llm_patch"
    assert state.repair_history.attempts[-1].downstream_artifacts_invalidated == [
        "sql_generation_result",
        "sql_execution_results",
        "validation_report",
        "ocel_export",
    ]
    assert state.total_prompt_tokens == 23
    assert state.total_completion_tokens == 13
    assert state.total_reasoning_tokens == 5
    assert state.total_tokens == 41
    assert state.total_estimated_cost_usd == pytest.approx(0.0003)
    assert state.blueprint_coverage_report is not None
    assert state.repair_history.attempts[-1].patch_applied is True
    assert state.repair_history.attempts[-1].trigger_issue_resolved is True
    assert any(
        issue.code == "ambiguous_reachable_e2o"
        and "TransportAssignment" in issue.affected_object_types
        for issue in state.blueprint_coverage_report.issues
    )
    assert any(
        trace.agent_name == "agent_5_validation_repair" and trace.llm_call_attempted
        for trace in state.agent_traces
    )


@pytest.mark.parametrize("corrected", [False, True])
def test_hybrid_rejection_feedback_allows_correction_but_stops_repetition(
    tmp_path: Path,
    corrected: bool,
) -> None:
    _schema, _selection, blueprint, issues = _venue_hybrid_case()
    valid_plan = _venue_workflow_plan(_schema, _selection, blueprint, issues)
    operations = list(valid_plan.operations)
    added_event = operations[0]
    assert added_event.operation == "add_event_mapping"
    operations[0] = added_event.model_copy(
        update={
            "mapping": added_event.mapping.model_copy(
                update={"source_table": "invented_table"}
            )
        }
    )
    invalid_plan = valid_plan.model_copy(update={"operations": operations})
    provider = MockProvider(
        response=[
            invalid_plan.to_json(),
            valid_plan.to_json() if corrected else invalid_plan.to_json(),
        ]
    )
    runner = WorkflowRunner(
        output_root=tmp_path / "runs",
        llm_provider=provider,
    )
    runner.blueprint_agent = _StaticBlueprintAgent(blueprint)
    runner._configure_blueprint_agent = lambda _agent_config: None

    state = runner.create_run(
        WorkflowRunRequest(
            dataset_id="venue_operations_relational",
            human_in_the_loop=False,
            enable_repair=True,
            max_repair_attempts=3,
            blueprint_repair_strategy="hybrid",
            run_id="hybrid-invalid-plan-no-repeat",
        )
    )

    # The triggering Venue gap is a warning, so the workflow may continue with
    # the last valid Blueprint even though the rejected repair itself terminates.
    assert state.status == "completed"
    assert len(provider.requests) == 2
    assert "previous_rejection" in provider.requests[1].prompt
    assert "invented_table" in provider.requests[1].prompt
    targeted_attempts = [
        attempt
        for attempt in state.repair_history.attempts
        if attempt.repair_strategy == "targeted_llm_patch"
    ]
    assert len(targeted_attempts) == 2
    assert targeted_attempts[0].termination_reason == "operation_failed"
    if corrected:
        assert targeted_attempts[1].patch_applied
        assert targeted_attempts[1].quality_gate_passed
    else:
        assert not targeted_attempts[1].patch_applied


def _venue_workflow_plan(schema, selection, blueprint, issues):
    """Acknowledge actionable findings; advisories stay outside the patch task."""
    from app.validation.source_reference_o2o import apply_source_reference_o2o

    # The ordinary controller now represents exact source keys before repair.
    # Build the mock response for that actual input, retaining strict rejection
    # of nonexistent trigger IDs and the invalid-source-table negative tests.
    blueprint, _ = apply_source_reference_o2o(
        schema, blueprint, selection, build_schema_evidence_catalog(schema)
    )
    plan = _venue_hybrid_plan(issues).model_dump()
    additional = [
        issue
        for issue in [
            *BlueprintConsistencyValidator().validate(schema, blueprint, selection),
            *BlueprintLifecycleCoverageValidator()
            .validate(schema, blueprint, selection)
            .issues,
        ]
        if issue.code
        in {
            "semantic_attribute_unaccounted",
            "semantic_relation_unaccounted",
            "semantic_event_unaccounted",
            "semantic_table_unaccounted",
            "semantic_reference_unaccounted",
            "primary_object_reachable_e2o_missing",
        }
        and semantic_repair_dispatch(issue, schema, blueprint).actionable
    ]
    for issue in additional:
        plan["triggering_issue_ids"].append(issue.issue_id)
        plan["operations"].append(
            {
                "operation": "accept_warning",
                "issue_id": issue.issue_id,
                "rationale": "Separate source coverage review remains open.",
            }
        )
    return RepairPlan.model_validate(plan)


class _StaticBlueprintAgent:
    def __init__(self, blueprint: ExtractionBlueprint) -> None:
        self.blueprint = blueprint
        self.last_trace = None

    def run(self, *_args, **_kwargs) -> ExtractionBlueprint:
        return self.blueprint


def _venue_hybrid_case():
    schema = DatasetManager().inspect_schema("venue_operations_relational")
    candidates = CandidateProcessAgent(MockProvider(), execution_mode="mock").run(
        schema
    )
    selection = ProcessSelectionAgent(MockProvider()).run(
        candidates,
        human_in_the_loop=False,
    )
    blueprint = _venue_blueprint_without_transport()
    issues = [
        issue
        for issue in _supported_issues(selection, blueprint)
        if (
            (decision := blueprint_repair_decision(issue)).automatic
            and decision.strategy == "targeted_llm_patch"
        )
    ]
    assert [issue.code for issue in issues] == ["candidate_event_missing_in_blueprint"]
    return schema, selection, blueprint, issues


def _supported_issues(
    selection: ProcessSelection,
    blueprint: ExtractionBlueprint,
):
    schema = DatasetManager().inspect_schema("venue_operations_relational")
    all_issues = [
        *BlueprintInformationLossValidator().validate(selection, blueprint),
        *BlueprintLifecycleCoverageValidator()
        .validate(schema, blueprint, selection)
        .issues,
    ]
    return [
        issue
        for issue in all_issues
        if issue.code
        in {
            "candidate_event_missing_in_blueprint",
            "reachable_context_e2o_missing",
            "expected_lifecycle_event_missing",
        }
        and issue.likely_root_cause != "ambiguous"
    ]


def _venue_hybrid_plan(issues) -> RepairPlan:
    event_mapping = EventMapping(
        event_type="Transport Scheduled",
        activity_label="Transport Scheduled",
        source_table="competition_sessions",
        event_id_expression=(
            "'transport-scheduled-' || CAST(competition_sessions.session_id AS TEXT)"
        ),
        timestamp_expression="competition_sessions.transport_scheduled_at",
        event_source_key_expression="competition_sessions.session_id",
    )
    return RepairPlan(
        target_artifact="extraction_blueprint",
        reason="Add only validator-supported Venue mappings.",
        triggering_issue_ids=[issue.issue_id for issue in issues],
        operations=[
            AddEventMappingOperation(
                operation="add_event_mapping",
                mapping=event_mapping,
                reason="Selected candidate contains timestamp-grounded evidence.",
            ),
            AddE2OMappingOperation(
                operation="add_e2o_mapping",
                mapping=EventObjectMapping(
                    event_type="Transport Scheduled",
                    object_type="CompetitionSession",
                    object_id_expression="competition_sessions.session_id",
                    qualifier="primary",
                    qualifier_kind="object_role",
                    role_namespace_version="1.0",
                    role_key="primary",
                    qualifier_description=(
                        "The session is the same-source primary object."
                    ),
                ),
                reason="Every new event receives an explicit E2O mapping.",
            ),
        ],
    )


def _venue_blueprint_without_transport() -> ExtractionBlueprint:
    event_specs = [
        ("Athlete Registered", "athletes", "athlete_id", "registered_at", "Athlete"),
        (
            "Session Assigned",
            "competition_sessions",
            "session_id",
            "session_assigned_at",
            "CompetitionSession",
        ),
        (
            "Transport Assigned",
            "transport_assignments",
            "assignment_id",
            "transport_assigned_at",
            "TransportAssignment",
        ),
        (
            "Fast Logistics Approved",
            "athletes",
            "athlete_id",
            "fast_logistics_approved_at",
            "Athlete",
        ),
        (
            "Logistics Briefing Completed",
            "athletes",
            "athlete_id",
            "logistics_briefing_at",
            "Athlete",
        ),
        (
            "Shuttle Departed",
            "competition_sessions",
            "session_id",
            "shuttle_departure_at",
            "CompetitionSession",
        ),
        (
            "Competition Participated",
            "competition_sessions",
            "session_id",
            "competition_participated_at",
            "CompetitionSession",
        ),
    ]
    events = [
        EventMapping(
            event_type=event_type,
            activity_label=event_type,
            source_table=table,
            event_id_expression=(
                f"'{event_type.lower().replace(' ', '-')}-' || "
                f"CAST({table}.{identifier} AS TEXT)"
            ),
            timestamp_expression=f"{table}.{timestamp}",
        )
        for event_type, table, identifier, timestamp, _object_type in event_specs
    ]
    return ExtractionBlueprint(
        target_process="Venue Operations End-to-End",
        extraction_scope="Venue lifecycle with one intentionally omitted event.",
        object_mappings=[
            ObjectMapping(
                object_type="Athlete",
                source_table="athletes",
                object_id_expression="athletes.athlete_id",
                object_role="participating",
                expected_lifecycle_coverage=[
                    "Transport Scheduled",
                    "Shuttle Departed",
                    "Competition Participated",
                ],
            ),
            ObjectMapping(
                object_type="CompetitionSession",
                source_table="competition_sessions",
                object_id_expression="competition_sessions.session_id",
                object_role="primary",
            ),
            ObjectMapping(
                object_type="TransportAssignment",
                source_table="transport_assignments",
                object_id_expression="transport_assignments.assignment_id",
                object_role="participating",
            ),
        ],
        event_mappings=events,
        event_to_object_mappings=[
            EventObjectMapping(
                event_type=event_type,
                object_type=object_type,
                object_id_expression=f"{table}.{identifier}",
                qualifier="source object",
            )
            for event_type, table, identifier, _timestamp, object_type in event_specs
        ],
        object_to_object_mappings=[],
        attribute_mappings=[],
        join_paths=[],
        filters=[],
        assumptions=[],
        uncertainties=[],
    )


def test_quality_gate_feedback_reaches_next_real_agent_request(tmp_path, monkeypatch):
    from app.domain.models import AddAssumptionOperation
    from app.validation import repair_coordinator as coordinator

    schema, selection, blueprint, issues = _venue_hybrid_case()
    plan = _venue_workflow_plan(schema, selection, blueprint, issues)
    corrected = plan.model_copy(update={"operations": [
        *plan.operations,
        AddAssumptionOperation(
            operation="add_assumption", assumption="Reviewed correction",
            reason="Different bounded retry",
        ),
    ]})
    provider = MockProvider(response=[plan.to_json(), corrected.to_json()])
    runner = WorkflowRunner(output_root=tmp_path / "runs", llm_provider=provider)
    runner.blueprint_agent = _StaticBlueprintAgent(blueprint)
    runner._configure_blueprint_agent = lambda _config: None
    actual_gate = coordinator.evaluate_repair_quality_gate
    calls = 0

    def gate(**kwargs):
        nonlocal calls
        if any(issue.code == "event_source_identity_missing"
               for issue in kwargs["validation_before"]):
            return actual_gate(**kwargs)
        calls += 1
        if calls == 1:
            return coordinator.RepairQualityGateResult(
                passed=False, failures=["regression-specific feedback"],
                severity_weight_before=1, severity_weight_after=2,
            )
        return actual_gate(**kwargs)

    monkeypatch.setattr(coordinator, "evaluate_repair_quality_gate", gate)
    state = runner.create_run(WorkflowRunRequest(
        dataset_id="venue_operations_relational", human_in_the_loop=False,
        enable_repair=True, max_repair_attempts=3,
        blueprint_repair_strategy="hybrid", run_id="quality-feedback",
    ))
    assert state.status == "completed", state.failure_reason
    assert len(provider.requests) == 2
    assert "regression-specific feedback" in provider.requests[1].prompt
    assert "rejected_plan" in provider.requests[1].prompt
    attempts = [a for a in state.repair_history.attempts
                if a.repair_strategy == "targeted_llm_patch"]
    assert attempts[0].patch_applied is False
    assert attempts[1].patch_applied is True
