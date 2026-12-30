from app.agents import BlueprintAgent, CandidateProcessAgent, ProcessSelectionAgent
from app.agents.sql_generation import SQLGenerationAgent
from app.datasets.manager import DatasetManager
from app.domain.models import (
    EventMapping,
    EventObjectMapping,
    ExtractionBlueprint,
    JoinPath,
    JoinStep,
    ObjectMapping,
    ObjectObjectMapping,
)
from app.llm.providers import MockProvider
from app.validation import (
    BlueprintConsistencyValidator,
    DeterministicBlueprintRepairer,
    SQLExecutionTool,
    apply_blueprint_repair_plan,
    context_object_e2o_repair_plan,
    duplicate_event_id_expression_repair_plan,
)


def test_duplicate_event_id_issue_becomes_repair_plan() -> None:
    schema_context, blueprint = _schema_and_duplicate_blueprint()
    issue = _duplicate_issue(schema_context, blueprint)

    plan = duplicate_event_id_expression_repair_plan(blueprint, issue)

    assert plan.target_artifact == "extraction_blueprint"
    assert [operation.operation for operation in plan.operations] == [
        "update_event_id_expression",
        "update_event_id_expression",
    ]
    operations_by_event = {
        operation.event_type: operation for operation in plan.operations
    }
    assert operations_by_event["Shipment Sent"].event_id_expression == (
        "'SHIPMENT_SENT-' || CAST(shipments.shipment_id AS TEXT)"
    )
    assert operations_by_event["Shipment Delivered"].event_id_expression == (
        "'SHIPMENT_DELIVERED-' || CAST(shipments.shipment_id AS TEXT)"
    )


def test_repair_plan_updates_only_affected_event_mappings() -> None:
    schema_context, blueprint = _schema_and_duplicate_blueprint()
    issue = _duplicate_issue(schema_context, blueprint)
    plan = duplicate_event_id_expression_repair_plan(blueprint, issue)

    repaired, changes = apply_blueprint_repair_plan(blueprint, plan)

    original_by_event = {
        mapping.event_type: mapping for mapping in blueprint.event_mappings
    }
    repaired_by_event = {
        mapping.event_type: mapping for mapping in repaired.event_mappings
    }
    assert {
        change.event_type for change in changes
    } == {"Shipment Sent", "Shipment Delivered"}
    assert repaired_by_event["Shipment Sent"].event_id_expression.startswith(
        "'SHIPMENT_SENT-'"
    )
    assert repaired_by_event["Shipment Delivered"].event_id_expression.startswith(
        "'SHIPMENT_DELIVERED-'"
    )
    for event_type, original_mapping in original_by_event.items():
        if event_type in {"Shipment Sent", "Shipment Delivered"}:
            continue
        assert repaired_by_event[event_type] == original_mapping
    assert repaired.object_mappings == blueprint.object_mappings
    assert repaired.event_to_object_mappings == blueprint.event_to_object_mappings
    assert repaired.object_to_object_mappings == blueprint.object_to_object_mappings
    assert repaired.attribute_mappings == blueprint.attribute_mappings
    assert repaired.join_paths == blueprint.join_paths
    assert repaired.filters == blueprint.filters
    assert repaired.assumptions == blueprint.assumptions
    assert repaired.uncertainties == blueprint.uncertainties


def test_repaired_blueprint_passes_duplicate_event_id_validation() -> None:
    schema_context, blueprint = _schema_and_duplicate_blueprint()
    issues = BlueprintConsistencyValidator().validate(schema_context, blueprint)

    result = DeterministicBlueprintRepairer().repair_duplicate_event_id_expressions(
        schema_context,
        blueprint,
        issues,
    )
    remaining_duplicate_issues = [
        issue
        for issue in result.validation_issues_after_repair
        if issue.code == "duplicate_event_id_expression"
    ]

    assert remaining_duplicate_issues == []
    assert result.history_entry.validation_passed_after_repair is True


def test_duplicate_event_id_repair_history_is_recorded() -> None:
    schema_context, blueprint = _schema_and_duplicate_blueprint()
    issues = BlueprintConsistencyValidator().validate(schema_context, blueprint)

    result = DeterministicBlueprintRepairer().repair_duplicate_event_id_expressions(
        schema_context,
        blueprint,
        issues,
    )

    history = result.history_entry
    assert history.issue_code == "duplicate_event_id_expression"
    assert history.issue_id.startswith("blueprint-duplicate-event-id-expression")
    assert [operation.operation for operation in history.operations_applied] == [
        "update_event_id_expression",
        "update_event_id_expression",
    ]
    assert {
        (
            change.event_type,
            change.before_expression,
            change.after_expression,
        )
        for change in history.expression_changes
    } == {
        (
            "Shipment Sent",
            "'SHIP-' || CAST(shipments.shipment_id AS TEXT)",
            "'SHIPMENT_SENT-' || CAST(shipments.shipment_id AS TEXT)",
        ),
        (
            "Shipment Delivered",
            "'SHIP-' || CAST(shipments.shipment_id AS TEXT)",
            "'SHIPMENT_DELIVERED-' || CAST(shipments.shipment_id AS TEXT)",
        ),
    }


def test_order_to_cash_context_repair_adds_customer_downstream_e2o() -> None:
    schema_context, blueprint = _schema_and_customer_underconnected_blueprint()
    issues = BlueprintConsistencyValidator().validate(schema_context, blueprint)
    issue = _context_low_e2o_issue(issues, "Customer")

    result = DeterministicBlueprintRepairer().repair_context_object_e2o_mappings(
        schema_context,
        blueprint,
        [issue],
    )
    repaired = result.repaired_blueprint
    repaired_customer_e2o = {
        (mapping.event_type, mapping.object_type, mapping.join_path)
        for mapping in repaired.event_to_object_mappings
        if mapping.object_type == "Customer"
    }

    assert {
        ("Item Added", "Customer", "order_items_to_customers"),
        ("Shipment Sent", "Customer", "shipments_to_customers"),
        ("Shipment Delivered", "Customer", "shipments_to_customers"),
        ("Invoice Issued", "Customer", "invoices_to_customers"),
        ("Payment Received", "Customer", "payments_to_customers"),
    } <= repaired_customer_e2o
    assert {
        operation.operation for operation in result.repair_plan.operations
    } >= {"add_join_path", "add_e2o_mapping", "add_assumption"}
    assert result.history_entry.issue_code == "context_object_low_e2o"
    assert result.history_entry.validation_passed_after_repair is True
    assert not any(
        _is_context_low_e2o_issue(issue, "Customer")
        for issue in result.validation_issues_after_repair
    )
    _assert_agent4_executes_e2o(
        "mock_order_to_cash",
        schema_context,
        repaired,
        expected_object_type="Customer",
        expected_event_types={
            "Item Added",
            "Shipment Sent",
            "Shipment Delivered",
            "Invoice Issued",
            "Payment Received",
        },
    )


def test_context_repair_plan_preserves_order_to_cash_unrelated_fields() -> None:
    schema_context, blueprint = _schema_and_customer_underconnected_blueprint()
    issue = _context_low_e2o_issue(
        BlueprintConsistencyValidator().validate(schema_context, blueprint),
        "Customer",
    )

    plan = context_object_e2o_repair_plan(schema_context, blueprint, [issue])
    repaired, changes = apply_blueprint_repair_plan(blueprint, plan)

    assert changes == []
    assert repaired.object_mappings == blueprint.object_mappings
    assert repaired.event_mappings == blueprint.event_mappings
    assert repaired.object_to_object_mappings == blueprint.object_to_object_mappings
    assert repaired.attribute_mappings == blueprint.attribute_mappings
    assert repaired.filters == blueprint.filters
    assert repaired.uncertainties == blueprint.uncertainties


def test_venue_context_repair_leaves_reverse_fanout_path_for_review() -> None:
    schema_context = DatasetManager().inspect_schema("venue_operations_relational")
    blueprint = _venue_athlete_underconnected_blueprint()
    issues = BlueprintConsistencyValidator().validate(schema_context, blueprint)
    issue = _context_low_e2o_issue(issues, "Athlete")

    result = DeterministicBlueprintRepairer().repair_context_object_e2o_mappings(
        schema_context,
        blueprint,
        [issue],
    )
    repaired = result.repaired_blueprint
    athlete_e2o = {
        (mapping.event_type, mapping.object_type, mapping.join_path)
        for mapping in repaired.event_to_object_mappings
        if mapping.object_type == "Athlete"
    }

    assert athlete_e2o == {("Athlete Registered", "Athlete", None)}
    assert not any(
        path.name == "competition_sessions_to_athletes"
        for path in repaired.join_paths
    )
    assert [
        operation.operation for operation in result.repair_plan.operations
    ] == ["accept_warning"]
    assert result.history_entry.validation_passed_after_repair is True
    assert any(
        _is_context_low_e2o_issue(issue, "Athlete")
        for issue in result.validation_issues_after_repair
    )


def _schema_and_duplicate_blueprint():
    schema_context = DatasetManager().inspect_schema("mock_order_to_cash")
    provider = MockProvider()
    candidates = CandidateProcessAgent(provider, execution_mode="mock").run(
        schema_context
    )
    selection = ProcessSelectionAgent(provider).run(candidates, human_in_the_loop=False)
    blueprint = BlueprintAgent(provider).run(schema_context, selection)
    duplicate_expression = "'SHIP-' || CAST(shipments.shipment_id AS TEXT)"
    blueprint = blueprint.model_copy(
        update={
            "event_mappings": [
                mapping.model_copy(update={"event_id_expression": duplicate_expression})
                if mapping.event_type in {"Shipment Sent", "Shipment Delivered"}
                else mapping
                for mapping in blueprint.event_mappings
            ]
        }
    )
    return schema_context, blueprint


def _schema_and_customer_underconnected_blueprint():
    schema_context = DatasetManager().inspect_schema("mock_order_to_cash")
    provider = MockProvider()
    candidates = CandidateProcessAgent(provider, execution_mode="mock").run(
        schema_context
    )
    selection = ProcessSelectionAgent(provider).run(candidates, human_in_the_loop=False)
    blueprint = BlueprintAgent(provider).run(schema_context, selection)
    customer_join_path_names = {
        "item_to_customer",
        "shipment_to_customer",
        "invoice_to_customer",
        "payment_to_customer",
    }
    return schema_context, blueprint.model_copy(
        update={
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
        extraction_scope=(
            "Athlete registration and session operations through transport and "
            "competition participation."
        ),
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


def _duplicate_issue(schema_context, blueprint):
    return next(
        issue
        for issue in BlueprintConsistencyValidator().validate(
            schema_context,
            blueprint,
        )
        if issue.code == "duplicate_event_id_expression"
    )


def _context_low_e2o_issue(issues, object_type: str):
    return next(
        issue for issue in issues if _is_context_low_e2o_issue(issue, object_type)
    )


def _is_context_low_e2o_issue(issue, object_type: str) -> bool:
    return (
        issue.code == "context_object_low_e2o"
        and issue.location == f"event_to_object_mappings:{object_type}"
    )


def _assert_agent4_executes_e2o(
    dataset_id: str,
    schema_context,
    blueprint: ExtractionBlueprint,
    *,
    expected_object_type: str,
    expected_event_types: set[str],
) -> None:
    sql_result = SQLGenerationAgent().run(schema_context, blueprint)
    execution_results = SQLExecutionTool(DatasetManager()).execute_generated_sql(
        dataset_id,
        sql_result,
        preview_limit=1000,
    )
    rows_by_table = {
        result.intermediate_table_name: result.preview_rows
        for result in execution_results
    }
    event_type_by_id = {
        row["event_id"]: row["event_type"] for row in rows_by_table["events"]
    }
    repaired_event_types = {
        event_type_by_id[row["event_id"]]
        for row in rows_by_table["event_object_relations"]
        if row["object_type"] == expected_object_type
    }

    assert all(result.success for result in execution_results)
    assert expected_event_types <= repaired_event_types
