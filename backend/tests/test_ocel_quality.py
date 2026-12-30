from pathlib import Path

from app.agents import BlueprintAgent, CandidateProcessAgent, ProcessSelectionAgent
from app.datasets.manager import DatasetManager
from app.domain.models import (
    BlueprintCoverageReport,
    EventMapping,
    EventObjectMapping,
    ExtractionBlueprint,
    ObjectLifecycleCoverage,
    ObjectMapping,
    OCELQualityReport,
    ReachableEventObjectCandidate,
    WorkflowRunState,
)
from app.llm.providers import MockProvider
from app.ocel import (
    OCELEventObjectRelation,
    OCELQualityReporter,
    intermediate_tables_from_sql_execution_results,
)
from app.workflow.runner import WorkflowRunner
from app.workflow.schemas import WorkflowRunRequest


def test_quality_report_is_persisted_serializable_and_structurally_valid(
    tmp_path: Path,
) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")

    state = runner.create_run(
        WorkflowRunRequest(
            human_in_the_loop=False,
            run_id="quality-default",
        )
    )

    assert state.status == "completed"
    assert state.ocel_quality_report is not None
    report = state.ocel_quality_report
    assert report.structural.unique_event_ids is True
    assert report.structural.unique_object_ids is True
    assert report.structural.dangling_e2o_count == 0
    assert report.structural.dangling_o2o_count == 0
    assert report.structural.sqlite_export_created is True
    assert report.structural.sqlite_import_contract_valid is True
    assert report.counts.total_events > 0
    assert report.counts.total_objects > 0
    assert report.counts.total_e2o > 0
    report_path = tmp_path / "runs" / "quality-default" / "ocel_quality_report.json"
    assert report_path.exists()
    assert WorkflowRunState.from_json_file(
        tmp_path / "runs" / "quality-default" / "workflow_state.json"
    ).ocel_quality_report == report
    assert type(report).from_json_file(report_path) == report
    assert report.structural_validity.status == "checks_passed"
    assert report.semantic_plausibility.status == "issues_detected"
    assert report.issue_counts.total == len(report.issues)
    assert sum(report.issue_counts.by_severity.values()) == len(report.issues)
    assert report.benchmark_accuracy_included is False
    assert "benchmark_accuracy" in report.unassessed_dimensions
    assert any(
        issue.code == "attribute_scope_suspicious" for issue in report.issues
    )


def test_quality_report_loads_legacy_payload_with_unassessed_layers(
    tmp_path: Path,
) -> None:
    state = WorkflowRunner(output_root=tmp_path / "runs").create_run(
        WorkflowRunRequest(human_in_the_loop=False, run_id="quality-legacy")
    )
    assert state.ocel_quality_report is not None
    payload = state.ocel_quality_report.model_dump(mode="json")
    for field in (
        "structural_validity",
        "schema_grounding",
        "mapping_completeness",
        "semantic_plausibility",
        "ambiguity_and_uncertainty",
        "issue_counts",
        "unassessed_dimensions",
        "interpretation_limits",
        "benchmark_accuracy_included",
    ):
        payload.pop(field)

    loaded = OCELQualityReport.model_validate(payload)

    assert loaded.structural_validity.status == "unassessed"
    assert loaded.semantic_plausibility.assessed is False
    assert loaded.structural == state.ocel_quality_report.structural


def test_nonempty_legacy_qualifiers_do_not_count_as_semantic_coverage(
    tmp_path: Path,
) -> None:
    state = WorkflowRunner(output_root=tmp_path / "runs").create_run(
        WorkflowRunRequest(human_in_the_loop=False, run_id="quality-qualifiers")
    )
    assert state.ocel_quality_report is not None
    report = state.ocel_quality_report

    assert report.counts.total_e2o > 0
    assert report.structural.qualifier_relation_count > 0
    assert report.structural.qualifier_semantic_valid_count == 0
    assert report.structural.qualifier_coverage == 0.0
    assert {issue.code for issue in report.issues} >= {
        "e2o_qualifier_namespace_invalid",
        "qualifier_coverage_low",
    }


def test_lifecycle_coverage_uses_independent_safe_reachability_evidence(
    tmp_path: Path,
) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    state = runner.create_run(
        WorkflowRunRequest(human_in_the_loop=False, run_id="quality-lifecycle")
    )
    assert state.extraction_blueprint is not None
    assert state.process_selection is not None
    blueprint = state.extraction_blueprint.model_copy(
        update={
            "object_mappings": [
                mapping.model_copy(update={"expected_lifecycle_coverage": []})
                if mapping.object_type == "Order"
                else mapping
                for mapping in state.extraction_blueprint.object_mappings
            ]
        }
    )
    coverage_evidence = BlueprintCoverageReport(
        object_coverages=[
            ObjectLifecycleCoverage(
                object_type="Order",
                object_source_table="orders",
                object_role="primary",
                reachable_candidates=[
                    ReachableEventObjectCandidate(
                        event_type="Order Created",
                        event_source_table="orders",
                        object_type="Order",
                        object_source_table="orders",
                        existing_mapping=True,
                        plausible_fk_path_count=1,
                        join_direction="same_table",
                        deterministic_repair_safe=True,
                        reason="Same-table source identity is unambiguous.",
                    )
                ],
            )
        ]
    )
    report = OCELQualityReporter().generate(
        ocel_log=runner.get_ocel(state.run_id),
        intermediate_tables=intermediate_tables_from_sql_execution_results(
            state.sql_execution_results
        ),
        blueprint=blueprint,
        process_selection=state.process_selection,
        candidate_coverage_report=state.candidate_coverage_report,
        blueprint_coverage_report=coverage_evidence,
        candidate_repair_history=state.candidate_repair_history,
        blueprint_repair_history=state.repair_history,
        sqlite_path=tmp_path / "runs" / state.run_id / "ocel" / "ocel2.sqlite",
        original_blueprint=state.original_extraction_blueprint,
        validation_report=state.validation_report,
    )

    order = next(
        metric
        for metric in report.coverage.lifecycle_coverage
        if metric.object_type == "Order"
    )
    assert order.declared_expected_activities == []
    assert order.evidence_supported_expected_activities == ["Order Created"]
    assert order.expectation_sources == ["schema_grounded_reachable_e2o"]
    assert order.coverage_ratio == 1.0
    assert not any(
        issue.code == "lifecycle_expectation_unassessed"
        and issue.affected_object_types == ["Order"]
        for issue in report.issues
    )


def test_empty_primary_lifecycle_expectation_is_explicitly_unassessed(
    tmp_path: Path,
) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    state = runner.create_run(
        WorkflowRunRequest(human_in_the_loop=False, run_id="quality-empty-lifecycle")
    )
    assert state.extraction_blueprint is not None
    assert state.process_selection is not None
    blueprint = state.extraction_blueprint.model_copy(
        update={
            "object_mappings": [
                mapping.model_copy(update={"expected_lifecycle_coverage": []})
                if mapping.object_type == "Order"
                else mapping
                for mapping in state.extraction_blueprint.object_mappings
            ]
        }
    )
    report = OCELQualityReporter().generate(
        ocel_log=runner.get_ocel(state.run_id),
        intermediate_tables=intermediate_tables_from_sql_execution_results(
            state.sql_execution_results
        ),
        blueprint=blueprint,
        process_selection=state.process_selection,
        candidate_coverage_report=state.candidate_coverage_report,
        blueprint_coverage_report=BlueprintCoverageReport(),
        candidate_repair_history=state.candidate_repair_history,
        blueprint_repair_history=state.repair_history,
        sqlite_path=tmp_path / "runs" / state.run_id / "ocel" / "ocel2.sqlite",
        original_blueprint=state.original_extraction_blueprint,
        validation_report=state.validation_report,
    )

    issue = next(
        issue
        for issue in report.issues
        if issue.code == "lifecycle_expectation_unassessed"
        and issue.affected_object_types == ["Order"]
    )
    assert issue.blocking is False
    assert report.mapping_completeness.status == "issues_detected"


def test_runtime_candidate_issues_are_limited_to_selected_scope(
    tmp_path: Path,
) -> None:
    state = WorkflowRunner(output_root=tmp_path / "runs").create_run(
        WorkflowRunRequest(human_in_the_loop=False, run_id="quality-selected-scope")
    )
    assert state.process_selection is not None
    assert state.ocel_quality_report is not None
    selected_id = state.process_selection.selected_candidate.candidate_id
    candidate_issues = [
        issue
        for issue in state.ocel_quality_report.issues
        if issue.stage == "agent1_process_candidates"
    ]

    assert candidate_issues
    assert all(
        not issue.affected_mapping_ids
        or selected_id in issue.affected_mapping_ids
        for issue in candidate_issues
    )


def test_order_to_cash_quality_shows_customer_repair_effect(
    tmp_path: Path,
) -> None:
    blueprint = _weak_customer_blueprint()
    off_runner = _static_runner(tmp_path / "off", blueprint)
    on_runner = _static_runner(tmp_path / "on", blueprint)

    repair_off = off_runner.create_run(
        WorkflowRunRequest(
            human_in_the_loop=False,
            enable_repair=False,
            run_id="o2c-repair-off",
        )
    )
    repair_on = on_runner.create_run(
        WorkflowRunRequest(
            human_in_the_loop=False,
            enable_repair=True,
            max_repair_attempts=2,
            run_id="o2c-repair-on",
        )
    )

    assert repair_off.status == repair_on.status == "completed"
    off = repair_off.ocel_quality_report
    on = repair_on.ocel_quality_report
    assert off is not None and on is not None
    assert off.counts.total_events == on.counts.total_events
    assert off.counts.total_objects == on.counts.total_objects
    assert on.counts.total_e2o > off.counts.total_e2o
    assert (
        on.counts.distinct_activities_per_object_type["Customer"]
        > off.counts.distinct_activities_per_object_type["Customer"]
    )
    assert on.structural.unique_event_ids is True
    assert off.mapping_completeness.status == "issues_detected"
    assert {
        issue.code for issue in off.issues
    } & {"reachable_context_e2o_missing", "context_object_low_e2o"}
    assert any(
        effect.e2o_delta and effect.e2o_delta > 0
        for effect in on.repair_effects
    )


def test_venue_quality_distinguishes_missing_event_and_missing_athlete_e2o(
    tmp_path: Path,
) -> None:
    blueprint = _weak_venue_blueprint()
    runner = _static_runner(tmp_path, blueprint)

    state = runner.create_run(
        WorkflowRunRequest(
            dataset_id="venue_operations_relational",
            human_in_the_loop=False,
            enable_repair=False,
            enable_post_sql_repair=False,
            run_id="venue-quality",
        )
    )

    assert state.status == "completed"
    report = state.ocel_quality_report
    assert report is not None
    assert "Transport Scheduled" in report.coverage.selected_candidate_events_missing
    athlete = next(
        metric
        for metric in report.coverage.lifecycle_coverage
        if metric.object_type == "Athlete"
    )
    assert {
        "Transport Scheduled",
        "Shuttle Departed",
        "Competition Participated",
    } <= set(athlete.missing_activities)
    assert report.structural.dangling_e2o_count == 0
    assert report.structural.sqlite_import_contract_valid is True
    codes = {issue.code for issue in report.issues}
    assert "candidate_to_ocel_event_loss" in codes
    assert "lifecycle_activity_coverage_low" in codes


def test_quality_warnings_cover_qualifiers_and_relative_relation_growth(
    tmp_path: Path,
) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    state = runner.create_run(
        WorkflowRunRequest(
            human_in_the_loop=False,
            run_id="quality-growth-source",
        )
    )
    assert state.process_selection is not None
    assert state.extraction_blueprint is not None
    assert state.ocel_quality_report is not None
    ocel = runner.get_ocel(state.run_id)
    customer_ids = [
        object_row.object_id
        for object_row in ocel.objects
        if object_row.object_type == "Customer"
    ]
    event = ocel.events[0]
    added_relations = [
        OCELEventObjectRelation(
            event_id=event.event_id,
            object_id=object_id,
            qualifier=None,
        )
        for object_id in customer_ids
    ]
    modified = ocel.model_copy(
        update={
            "event_object_relations": [
                relation.model_copy(update={"qualifier": None})
                for relation in ocel.event_object_relations
            ]
            + added_relations
        }
    )
    intermediate = intermediate_tables_from_sql_execution_results(
        state.sql_execution_results
    )
    report = OCELQualityReporter(
        qualifier_coverage_warning_threshold=0.9,
        fanout_warning_ratio_threshold=1.1,
    ).generate(
        ocel_log=modified,
        intermediate_tables=intermediate,
        blueprint=state.extraction_blueprint,
        process_selection=state.process_selection,
        candidate_coverage_report=state.candidate_coverage_report,
        blueprint_coverage_report=state.blueprint_coverage_report,
        candidate_repair_history=state.candidate_repair_history,
        blueprint_repair_history=state.repair_history,
        sqlite_path=tmp_path / "runs" / state.run_id / "ocel" / "ocel2.sqlite",
        original_blueprint=state.original_extraction_blueprint,
    )

    codes = {issue.code for issue in report.issues}
    assert "qualifier_coverage_low" in codes
    assert "suspicious_relation_growth" in codes
    assert all(issue.blocking is False for issue in report.issues)


class _StaticBlueprintAgent:
    def __init__(self, blueprint: ExtractionBlueprint) -> None:
        self.blueprint = blueprint
        self.last_trace = None

    def run(self, *_args, **_kwargs) -> ExtractionBlueprint:
        return self.blueprint


def _static_runner(tmp_path: Path, blueprint: ExtractionBlueprint) -> WorkflowRunner:
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    runner.blueprint_agent = _StaticBlueprintAgent(blueprint)
    runner._configure_blueprint_agent = lambda _agent_config: None
    return runner


def _blueprint(dataset_id: str) -> ExtractionBlueprint:
    schema = DatasetManager().inspect_schema(dataset_id)
    provider = MockProvider()
    candidates = CandidateProcessAgent(provider, execution_mode="mock").run(schema)
    selection = ProcessSelectionAgent(provider).run(
        candidates,
        human_in_the_loop=False,
    )
    return BlueprintAgent(provider).run(schema, selection)


def _weak_customer_blueprint() -> ExtractionBlueprint:
    blueprint = _blueprint("mock_order_to_cash")
    return blueprint.model_copy(
        update={
            "object_mappings": [
                mapping.model_copy(
                    update={
                        "object_role": "context",
                        "expected_lifecycle_coverage": [],
                    }
                )
                if mapping.object_type == "Customer"
                else mapping
                for mapping in blueprint.object_mappings
            ],
            "event_to_object_mappings": [
                mapping
                for mapping in blueprint.event_to_object_mappings
                if mapping.object_type != "Customer"
                or mapping.event_type == "Order Created"
            ],
        }
    )


def _weak_venue_blueprint() -> ExtractionBlueprint:
    schema = DatasetManager().inspect_schema("venue_operations_relational")
    provider = MockProvider()
    candidates = CandidateProcessAgent(provider, execution_mode="mock").run(schema)
    selection = ProcessSelectionAgent(provider).run(
        candidates,
        human_in_the_loop=False,
    )
    source_objects = {
        "athletes": (
            "Athlete",
            "'athlete-' || CAST(athletes.athlete_id AS TEXT)",
            "athlete_id",
        ),
        "competition_sessions": (
            "CompetitionSession",
            "'session-' || CAST(competition_sessions.session_id AS TEXT)",
            "session_id",
        ),
        "transport_assignments": (
            "TransportAssignment",
            "'assignment-' || "
            "CAST(transport_assignments.assignment_id AS TEXT)",
            "assignment_id",
        ),
    }
    hints = [
        hint
        for hint in selection.selected_candidate.event_hints
        if hint.event_type != "Transport Scheduled"
    ]
    events = [
        EventMapping(
            event_type=hint.event_type,
            activity_label=hint.event_type,
            source_table=hint.source_table,
            event_id_expression=(
                f"'{hint.event_type.lower().replace(' ', '-')}-' || "
                f"CAST({hint.source_table}."
                f"{source_objects[hint.source_table][2]} AS TEXT)"
            ),
            timestamp_expression=(
                f"{hint.source_table}.{hint.timestamp_column}"
            ),
            where_condition=(
                f"{hint.source_table}.{hint.timestamp_column} IS NOT NULL"
            ),
        )
        for hint in hints
    ]
    return ExtractionBlueprint(
        target_process=selection.selected_process_name,
        extraction_scope="Venue regression with semantic omissions.",
        object_mappings=[
            ObjectMapping(
                object_type=object_type,
                source_table=source_table,
                object_id_expression=id_expression,
                object_role=(
                    "participating"
                    if object_type in {"Athlete", "TransportAssignment"}
                    else "primary"
                ),
                expected_lifecycle_coverage=(
                    [
                        "Transport Scheduled",
                        "Shuttle Departed",
                        "Competition Participated",
                    ]
                    if object_type == "Athlete"
                    else []
                ),
            )
            for source_table, (
                object_type,
                id_expression,
                _identifier,
            ) in source_objects.items()
        ],
        event_mappings=events,
        event_to_object_mappings=[
            EventObjectMapping(
                event_type=event.event_type,
                object_type=source_objects[event.source_table][0],
                object_id_expression=source_objects[event.source_table][1],
                qualifier="source object",
            )
            for event in events
        ],
        object_to_object_mappings=[],
        attribute_mappings=[],
        join_paths=[],
        filters=[],
        assumptions=[],
        uncertainties=[],
    )
