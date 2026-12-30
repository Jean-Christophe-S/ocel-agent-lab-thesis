from pathlib import Path

from app.agents import BlueprintAgent, CandidateProcessAgent, ProcessSelectionAgent
from app.datasets.manager import DatasetManager
from app.domain.models import (
    EventMapping,
    EventObjectMapping,
    ExtractionBlueprint,
    JoinPath,
    JoinStep,
    ObjectMapping,
    ObjectObjectMapping,
    WorkflowRunState,
)
from app.llm.providers import MockProvider
from app.workflow.runner import WorkflowRunner
from app.workflow.schemas import WorkflowRunRequest


def test_workflow_with_repair_disabled_keeps_previous_artifact_shape(
    tmp_path: Path,
) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")

    state = runner.create_run(
        WorkflowRunRequest(
            human_in_the_loop=False,
            enable_repair=False,
            run_id="repair-disabled",
        )
    )
    run_dir = tmp_path / "runs" / "repair-disabled"

    assert state.status == "completed"
    assert state.enable_repair is False
    assert state.repair_history.attempts == []
    assert (run_dir / "extraction_blueprint.json").exists()
    assert not (run_dir / "original_extraction_blueprint.json").exists()
    assert not (run_dir / "final_extraction_blueprint.json").exists()
    assert not (run_dir / "repaired_extraction_blueprint.json").exists()


def test_repair_disabled_still_blocks_invalid_blueprint_before_sql(tmp_path):
    _, blueprint = _duplicate_order_to_cash_blueprint()
    runner = _runner_with_static_blueprint(tmp_path, blueprint)
    state = runner.create_run(
        WorkflowRunRequest(
            human_in_the_loop=False, enable_repair=False, run_id="invalid-no-repair"
        )
    )
    assert state.status == "failed"
    assert state.sql_generation_result is None
    assert state.validation_report.has_blocking_issues


def test_workflow_repairs_duplicate_event_ids_before_agent4(tmp_path: Path) -> None:
    schema_context, duplicate_blueprint = _duplicate_order_to_cash_blueprint()
    runner = _runner_with_static_blueprint(tmp_path, duplicate_blueprint)

    state = runner.create_run(
        WorkflowRunRequest(
            human_in_the_loop=False,
            enable_repair=True,
            max_repair_attempts=2,
            run_id="duplicate-repaired",
        )
    )

    assert state.status == "completed"
    assert state.sql_generation_result is not None
    assert state.extraction_blueprint is not None
    event_ids = {
        mapping.event_type: mapping.event_id_expression
        for mapping in state.extraction_blueprint.event_mappings
    }
    assert event_ids["Shipment Sent"].startswith("'SHIPMENT_SENT-'")
    assert event_ids["Shipment Delivered"].startswith("'SHIPMENT_DELIVERED-'")
    assert len(set(event_ids.values())) == len(event_ids)
    assert state.repair_history.attempts
    assert state.repair_history.attempts[0].issue_codes == [
        "duplicate_event_id_expression"
    ]
    assert any(
        operation["operation"] == "update_event_id_expression"
        for operation in state.repair_history.attempts[0].operations_applied
    )
    assert (
        tmp_path
        / "runs"
        / "duplicate-repaired"
        / "repaired_extraction_blueprint.json"
    ).exists()
    attempt_dir = (
        tmp_path
        / "runs"
        / "duplicate-repaired"
        / "repair"
        / "agent3_blueprint"
        / "attempt_01"
    )
    assert {path.name for path in attempt_dir.iterdir()} == {
        "input_artifact.json",
        "validation_before.json",
        "repair_plan.json",
        "output_artifact.json",
        "validation_after.json",
        "attempt_metadata.json",
        "repair_trace.json",
        "context_state.json",
    }
    assert state.repair_history.attempts[0].attempt_artifact_paths[
        "input_artifact"
    ] == "repair/agent3_blueprint/attempt_01/input_artifact.json"
    assert schema_context.table_names


def test_workflow_repairs_missing_customer_context_before_agent4(
    tmp_path: Path,
) -> None:
    underconnected_blueprint = _customer_underconnected_blueprint()
    runner = _runner_with_static_blueprint(tmp_path, underconnected_blueprint)

    state = runner.create_run(
        WorkflowRunRequest(
            human_in_the_loop=False,
            enable_repair=True,
            max_repair_attempts=2,
            run_id="customer-context-repaired",
        )
    )

    assert state.status == "completed"
    assert state.extraction_blueprint is not None
    customer_e2o = {
        (mapping.event_type, mapping.object_type)
        for mapping in state.extraction_blueprint.event_to_object_mappings
        if mapping.object_type == "Customer"
    }
    assert {
        ("Item Added", "Customer"),
        ("Shipment Sent", "Customer"),
        ("Shipment Delivered", "Customer"),
        ("Invoice Issued", "Customer"),
        ("Payment Received", "Customer"),
    } <= customer_e2o
    assert any(
        attempt.issue_codes == ["context_object_low_e2o"]
        for attempt in state.repair_history.attempts
    )
    _assert_sql_execution_has_e2o(state, "Customer", {"Payment Received"})


def test_workflow_leaves_athlete_reverse_fanout_context_for_review(
    tmp_path: Path,
) -> None:
    runner = _runner_with_static_blueprint(
        tmp_path,
        _venue_athlete_underconnected_blueprint(),
    )

    state = runner.create_run(
        WorkflowRunRequest(
            dataset_id="venue_operations_relational",
            human_in_the_loop=False,
            enable_repair=True,
            max_repair_attempts=2,
            run_id="athlete-context-repaired",
        )
    )

    assert state.status == "completed"
    assert state.extraction_blueprint is not None
    athlete_e2o = {
        (mapping.event_type, mapping.object_type)
        for mapping in state.extraction_blueprint.event_to_object_mappings
        if mapping.object_type == "Athlete"
    }
    assert not {
        ("Transport Scheduled", "Athlete"),
        ("Shuttle Departure", "Athlete"),
        ("Competition Participation", "Athlete"),
    } & athlete_e2o
    assert state.blueprint_coverage_report is not None
    assert any(
        issue.code in {"ambiguous_reachable_e2o", "expected_lifecycle_event_missing"}
        and "Athlete" in issue.affected_object_types
        for issue in state.blueprint_coverage_report.issues
    )


def test_workflow_max_repair_attempts_stops_before_infinite_loop(
    tmp_path: Path,
) -> None:
    _, duplicate_blueprint = _duplicate_order_to_cash_blueprint()
    runner = _runner_with_static_blueprint(tmp_path, duplicate_blueprint)

    state = runner.create_run(
        WorkflowRunRequest(
            human_in_the_loop=False,
            enable_repair=True,
            max_repair_attempts=0,
            run_id="repair-attempts-zero",
        )
    )

    assert state.status == "failed"
    assert state.sql_generation_result is None
    assert state.repair_history.attempts == []
    assert state.validation_report is not None
    assert any(
        issue.code == "duplicate_event_id_expression"
        for issue in state.validation_report.blueprint_consistency_validation
    )


def _runner_with_static_blueprint(
    tmp_path: Path,
    blueprint: ExtractionBlueprint,
) -> WorkflowRunner:
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    runner.blueprint_agent = _StaticBlueprintAgent(blueprint)
    runner._configure_blueprint_agent = lambda _agent_config: None
    return runner


class _StaticBlueprintAgent:
    def __init__(self, blueprint: ExtractionBlueprint) -> None:
        self.blueprint = blueprint
        self.last_trace = None

    def run(self, *_args, **_kwargs) -> ExtractionBlueprint:
        return self.blueprint


def _duplicate_order_to_cash_blueprint():
    schema_context = DatasetManager().inspect_schema("mock_order_to_cash")
    provider = MockProvider()
    candidates = CandidateProcessAgent(provider, execution_mode="mock").run(
        schema_context
    )
    selection = ProcessSelectionAgent(provider).run(candidates, human_in_the_loop=False)
    blueprint = BlueprintAgent(provider).run(schema_context, selection)
    duplicate_expression = "'SHIP-' || CAST(shipments.shipment_id AS TEXT)"
    return schema_context, blueprint.model_copy(
        update={
            "event_mappings": [
                mapping.model_copy(update={"event_id_expression": duplicate_expression})
                if mapping.event_type in {"Shipment Sent", "Shipment Delivered"}
                else mapping
                for mapping in blueprint.event_mappings
            ]
        }
    )


def _customer_underconnected_blueprint() -> ExtractionBlueprint:
    _, blueprint = _duplicate_order_to_cash_blueprint()
    repaired_event_mappings = [
        mapping.model_copy(
            update={
                "event_id_expression": (
                    "'shipment-sent-' || CAST(shipments.shipment_id AS TEXT)"
                )
            }
        )
        if mapping.event_type == "Shipment Sent"
        else mapping.model_copy(
            update={
                "event_id_expression": (
                    "'shipment-delivered-' || CAST(shipments.shipment_id AS TEXT)"
                )
            }
        )
        if mapping.event_type == "Shipment Delivered"
        else mapping
        for mapping in blueprint.event_mappings
    ]
    customer_join_path_names = {
        "item_to_customer",
        "shipment_to_customer",
        "invoice_to_customer",
        "payment_to_customer",
    }
    return blueprint.model_copy(
        update={
            "event_mappings": repaired_event_mappings,
            "event_to_object_mappings": [
                mapping
                for mapping in blueprint.event_to_object_mappings
                if mapping.object_type != "Customer"
                or mapping.event_type == "Order Created"
            ],
            "join_paths": [
                path
                for path in blueprint.join_paths
                if path.name not in customer_join_path_names
            ],
        }
    )


def _venue_athlete_underconnected_blueprint() -> ExtractionBlueprint:
    return ExtractionBlueprint(
        target_process="Venue Operations End-to-End",
        extraction_scope="Athlete registration through session operations.",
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
            ObjectMapping(
                object_type="TransportAssignment",
                source_table="transport_assignments",
                object_id_expression="transport_assignments.assignment_id",
            ),
        ],
        event_mappings=[
            EventMapping(
                event_type="Athlete Registered",
                activity_label="Athlete Registered",
                source_table="athletes",
                event_id_expression=(
                    "'athlete-registered-' || CAST(athletes.athlete_id AS TEXT)"
                ),
                timestamp_expression="athletes.registered_at",
            ),
            EventMapping(
                event_type="Transport Scheduled",
                activity_label="Transport Scheduled",
                source_table="competition_sessions",
                event_id_expression=(
                    "'transport-scheduled-' || "
                    "CAST(competition_sessions.session_id AS TEXT)"
                ),
                timestamp_expression="competition_sessions.transport_scheduled_at",
            ),
            EventMapping(
                event_type="Shuttle Departure",
                activity_label="Shuttle Departure",
                source_table="competition_sessions",
                event_id_expression=(
                    "'shuttle-departure-' || "
                    "CAST(competition_sessions.session_id AS TEXT)"
                ),
                timestamp_expression="competition_sessions.shuttle_departure_at",
            ),
            EventMapping(
                event_type="Competition Participation",
                activity_label="Competition Participation",
                source_table="competition_sessions",
                event_id_expression=(
                    "'competition-participation-' || "
                    "CAST(competition_sessions.session_id AS TEXT)"
                ),
                timestamp_expression=(
                    "competition_sessions.competition_participated_at"
                ),
            ),
        ],
        event_to_object_mappings=[
            EventObjectMapping(
                event_type="Athlete Registered",
                object_type="Athlete",
                object_id_expression="athletes.athlete_id",
                qualifier="registers",
            ),
            EventObjectMapping(
                event_type="Transport Scheduled",
                object_type="CompetitionSession",
                object_id_expression="competition_sessions.session_id",
                qualifier="schedules transport for",
            ),
            EventObjectMapping(
                event_type="Shuttle Departure",
                object_type="CompetitionSession",
                object_id_expression="competition_sessions.session_id",
                qualifier="departs for",
            ),
            EventObjectMapping(
                event_type="Competition Participation",
                object_type="CompetitionSession",
                object_id_expression="competition_sessions.session_id",
                qualifier="participates in",
            ),
        ],
        object_to_object_mappings=[
            ObjectObjectMapping(
                source_object_type="Athlete",
                target_object_type="CompetitionSession",
                source_object_id_expression="athletes.athlete_id",
                target_object_id_expression="athletes.session_id",
                qualifier="assigned to",
                join_path="athlete_to_session",
            ),
            ObjectObjectMapping(
                source_object_type="TransportAssignment",
                target_object_type="Athlete",
                source_object_id_expression="transport_assignments.assignment_id",
                target_object_id_expression="transport_assignments.athlete_id",
                qualifier="assigned athlete",
            ),
            ObjectObjectMapping(
                source_object_type="TransportAssignment",
                target_object_type="CompetitionSession",
                source_object_id_expression="transport_assignments.assignment_id",
                target_object_id_expression="transport_assignments.session_id",
                qualifier="assigned session",
            ),
        ],
        attribute_mappings=[],
        join_paths=[
            JoinPath(
                name="athlete_to_session",
                base_table="athletes",
                joins=[
                    JoinStep(
                        table="competition_sessions",
                        condition=(
                            "athletes.session_id = "
                            "competition_sessions.session_id"
                        ),
                        join_type="inner",
                    )
                ],
            )
        ],
        filters=[],
        assumptions=["Session-level events initially omit athlete context."],
        uncertainties=[],
    )


def _assert_sql_execution_has_e2o(
    state: WorkflowRunState,
    object_type: str,
    event_types: set[str],
) -> None:
    event_rows = next(
        result.preview_rows
        for result in state.sql_execution_results
        if result.intermediate_table_name == "events"
    )
    e2o_rows = next(
        result.preview_rows
        for result in state.sql_execution_results
        if result.intermediate_table_name == "event_object_relations"
    )
    event_type_by_id = {
        row["event_id"]: row["event_type"] for row in event_rows
    }
    actual = {
        event_type_by_id[row["event_id"]]
        for row in e2o_rows
        if row["object_type"] == object_type
    }
    assert event_types <= actual
