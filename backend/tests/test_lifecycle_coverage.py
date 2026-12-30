from app.agents import BlueprintAgent, CandidateProcessAgent, ProcessSelectionAgent
from app.datasets.manager import DatasetManager
from app.domain.models import (
    ColumnInfo,
    EventMapping,
    EventObjectMapping,
    ExtractionBlueprint,
    ForeignKeyInfo,
    ObjectMapping,
    ProcessSelection,
    SchemaContext,
    TableInfo,
)
from app.llm.providers import MockProvider
from app.validation import BlueprintLifecycleCoverageValidator


def test_legacy_object_mapping_defaults_to_unknown_role() -> None:
    mapping = ObjectMapping.model_validate(
        {
            "object_type": "Order",
            "source_table": "orders",
            "object_id_expression": "orders.order_id",
        }
    )

    assert mapping.object_role == "unknown"
    assert mapping.expected_lifecycle_coverage == []


def test_explicit_object_role_round_trips() -> None:
    mapping = ObjectMapping(
        object_type="Customer",
        source_table="customers",
        object_id_expression="customers.customer_id",
        object_role="context",
        expected_lifecycle_coverage=["Order Created", "Payment Received"],
    )

    assert ObjectMapping.from_json(mapping.to_json()) == mapping


def test_order_to_cash_customer_reports_missing_downstream_e2o_candidates() -> None:
    schema, selection, blueprint = _order_to_cash()
    weak_blueprint = blueprint.model_copy(
        update={
            "event_to_object_mappings": [
                mapping
                for mapping in blueprint.event_to_object_mappings
                if mapping.object_type != "Customer"
                or mapping.event_type == "Order Created"
            ]
        }
    )

    report = BlueprintLifecycleCoverageValidator().validate(
        schema,
        weak_blueprint,
        selection,
    )
    customer = _coverage(report, "Customer")
    missing = {
        candidate.event_type
        for candidate in customer.reachable_candidates
        if not candidate.existing_mapping
    }

    assert {
        "Item Added",
        "Shipment Sent",
        "Shipment Delivered",
        "Invoice Issued",
        "Payment Received",
    } <= missing
    payment = next(
        candidate
        for candidate in customer.reachable_candidates
        if candidate.event_type == "Payment Received"
    )
    assert payment.plausible_fk_path_count >= 1
    assert payment.discovered_fk_paths[0].path_tables[0] == "payments"
    assert payment.discovered_fk_paths[0].path_tables[-1] == "customers"
    assert payment.deterministic_repair_safe is True


def test_venue_athlete_reports_late_lifecycle_gaps_and_fanout() -> None:
    schema = DatasetManager().inspect_schema("venue_operations_relational")
    selection = _venue_selection(schema)
    blueprint = _venue_lifecycle_blueprint(include_transport_scheduled=False)

    report = BlueprintLifecycleCoverageValidator().validate(
        schema,
        blueprint,
        selection,
    )
    athlete = _coverage(report, "Athlete")
    missing = {
        candidate.event_type: candidate
        for candidate in athlete.reachable_candidates
        if not candidate.existing_mapping
    }

    assert {"Shuttle Departure", "Competition Participation"} <= set(missing)
    assert missing["Shuttle Departure"].join_direction == "reverse"
    assert missing["Shuttle Departure"].potential_fan_out_risk is True
    assert missing["Shuttle Departure"].deterministic_repair_safe is False
    assert {
        issue.code
        for issue in report.issues
        if "Athlete" in issue.affected_object_types
    } >= {"expected_lifecycle_event_missing"}


def test_absent_event_mapping_is_distinct_from_missing_e2o() -> None:
    schema = DatasetManager().inspect_schema("venue_operations_relational")
    selection = _venue_selection(schema)
    blueprint = _venue_lifecycle_blueprint(include_transport_scheduled=False)

    report = BlueprintLifecycleCoverageValidator().validate(
        schema,
        blueprint,
        selection,
    )
    athlete = _coverage(report, "Athlete")

    assert "Transport Scheduled" in report.event_types_absent_from_blueprint
    assert "Transport Scheduled" in athlete.expected_events_absent_from_blueprint
    assert all(
        candidate.event_type != "Transport Scheduled"
        for candidate in athlete.reachable_candidates
    )
    issue = next(
        issue
        for issue in report.issues
        if issue.code == "expected_lifecycle_event_missing"
        and issue.location == "event_mappings:Transport Scheduled"
    )
    assert issue.observed["event_mapping_present"] is False


def test_transport_assignment_multiple_paths_are_ambiguous() -> None:
    schema = DatasetManager().inspect_schema("venue_operations_relational")
    blueprint = _venue_lifecycle_blueprint(include_transport_scheduled=True)

    report = BlueprintLifecycleCoverageValidator().validate(schema, blueprint)
    assignment = _coverage(report, "TransportAssignment")
    shuttle = next(
        candidate
        for candidate in assignment.reachable_candidates
        if candidate.event_type == "Shuttle Departure"
    )

    assert shuttle.plausible_fk_path_count >= 1
    assert shuttle.ambiguous is True
    assert shuttle.deterministic_repair_safe is False
    assert any(
        issue.code == "ambiguous_reachable_e2o"
        and "TransportAssignment" in issue.affected_object_types
        for issue in report.issues
    )


def test_equal_length_fk_paths_record_structural_ambiguity() -> None:
    schema = SchemaContext(
        tables=[
            TableInfo(
                name="event_rows",
                columns=[
                    ColumnInfo(name="event_id", data_type="INTEGER"),
                    ColumnInfo(name="bridge_a_id", data_type="INTEGER"),
                    ColumnInfo(name="bridge_b_id", data_type="INTEGER"),
                    ColumnInfo(name="occurred_at", data_type="TEXT"),
                ],
            ),
            TableInfo(
                name="bridge_a",
                columns=[
                    ColumnInfo(name="id", data_type="INTEGER"),
                    ColumnInfo(name="object_id", data_type="INTEGER"),
                ],
            ),
            TableInfo(
                name="bridge_b",
                columns=[
                    ColumnInfo(name="id", data_type="INTEGER"),
                    ColumnInfo(name="object_id", data_type="INTEGER"),
                ],
            ),
            TableInfo(
                name="objects",
                columns=[ColumnInfo(name="id", data_type="INTEGER")],
            ),
        ],
        foreign_keys=[
            ForeignKeyInfo(
                source_table="event_rows",
                source_columns=["bridge_a_id"],
                target_table="bridge_a",
                target_columns=["id"],
            ),
            ForeignKeyInfo(
                source_table="event_rows",
                source_columns=["bridge_b_id"],
                target_table="bridge_b",
                target_columns=["id"],
            ),
            ForeignKeyInfo(
                source_table="bridge_a",
                source_columns=["object_id"],
                target_table="objects",
                target_columns=["id"],
            ),
            ForeignKeyInfo(
                source_table="bridge_b",
                source_columns=["object_id"],
                target_table="objects",
                target_columns=["id"],
            ),
        ],
    )
    blueprint = ExtractionBlueprint(
        target_process="Ambiguous path example",
        extraction_scope="Test equal-length FK path discovery.",
        object_mappings=[
            ObjectMapping(
                object_type="Case",
                source_table="objects",
                object_id_expression="objects.id",
                object_role="primary",
            )
        ],
        event_mappings=[
            EventMapping(
                event_type="Observed",
                activity_label="Observed",
                source_table="event_rows",
                event_id_expression="event_rows.event_id",
                timestamp_expression="event_rows.occurred_at",
            )
        ],
        event_to_object_mappings=[],
        object_to_object_mappings=[],
        attribute_mappings=[],
        join_paths=[],
        filters=[],
        assumptions=[],
        uncertainties=[],
    )

    report = BlueprintLifecycleCoverageValidator().validate(schema, blueprint)
    candidate = _coverage(report, "Case").reachable_candidates[0]

    assert candidate.plausible_fk_path_count == 2
    assert candidate.ambiguous is True
    assert {
        tuple(path.path_tables) for path in candidate.discovered_fk_paths
    } == {
        ("event_rows", "bridge_a", "objects"),
        ("event_rows", "bridge_b", "objects"),
    }


def test_lifecycle_validator_is_diagnostic_only() -> None:
    schema, selection, blueprint = _order_to_cash()
    before = blueprint.to_json()

    report = BlueprintLifecycleCoverageValidator().validate(
        schema,
        blueprint,
        selection,
    )

    assert blueprint.to_json() == before
    assert all(issue.blocking is False for issue in report.issues)


def test_multihop_context_propagation_and_primary_gap_are_distinguished() -> None:
    schema = SchemaContext(
        tables=[
            TableInfo(
                name="occurrences",
                columns=[
                    ColumnInfo(name="id", data_type="INTEGER"),
                    ColumnInfo(name="bridge_id", data_type="INTEGER"),
                    ColumnInfo(name="occurred_at", data_type="TIMESTAMP"),
                ],
                primary_key=["id"],
            ),
            TableInfo(
                name="bridges",
                columns=[
                    ColumnInfo(name="id", data_type="INTEGER"),
                    ColumnInfo(name="case_id", data_type="INTEGER"),
                ],
                primary_key=["id"],
            ),
            TableInfo(
                name="cases",
                columns=[ColumnInfo(name="id", data_type="INTEGER")],
                primary_key=["id"],
            ),
        ],
        foreign_keys=[
            ForeignKeyInfo(
                source_table="occurrences",
                source_columns=["bridge_id"],
                target_table="bridges",
                target_columns=["id"],
            ),
            ForeignKeyInfo(
                source_table="bridges",
                source_columns=["case_id"],
                target_table="cases",
                target_columns=["id"],
            ),
        ],
    )
    blueprint = ExtractionBlueprint(
        target_process="Neutral chain",
        extraction_scope="Distinguish reachability from participation.",
        object_mappings=[
            ObjectMapping(
                object_type="ContextCase",
                source_table="cases",
                object_id_expression="cases.id",
                object_role="context",
                expected_lifecycle_coverage=["Observed"],
            ),
            ObjectMapping(
                object_type="PrimaryCase",
                source_table="cases",
                object_id_expression="cases.id",
                object_role="primary",
            ),
        ],
        event_mappings=[
            EventMapping(
                event_type="Observed",
                activity_label="Observed",
                source_table="occurrences",
                event_id_expression="occurrences.id",
                timestamp_expression="occurrences.occurred_at",
            )
        ],
        event_to_object_mappings=[
            EventObjectMapping(
                event_type="Observed",
                object_type="ContextCase",
                object_id_expression="cases.id",
                qualifier="context",
            )
        ],
        object_to_object_mappings=[],
        attribute_mappings=[],
        join_paths=[],
        filters=[],
        assumptions=[],
        uncertainties=[],
    )

    report = BlueprintLifecycleCoverageValidator().validate(schema, blueprint)
    by_code = {issue.code: issue for issue in report.issues}

    assert by_code["e2o_relation_potentially_overbroad"].observed == {
        "event_type": "Observed",
        "object_type": "ContextCase",
        "object_role": "context",
        "existing_mapping": True,
        "path_table_counts": [3],
        "potential_fan_out_risk": False,
    }
    primary = by_code["primary_object_reachable_e2o_missing"]
    assert primary.observed["object_type"] == "PrimaryCase"
    assert primary.supported_repair_strategies == ["targeted_llm_patch", "human_review"]
    from app.validation.repair_taxonomy import blueprint_repair_decision

    assert blueprint_repair_decision(primary).strategy == "targeted_llm_patch"
    assert blueprint_repair_decision(primary).automatic
    unsafe = primary.model_copy(deep=True)
    unsafe.observed["potential_fan_out_risk"] = True
    assert blueprint_repair_decision(unsafe).strategy == "human_review"
    assert all(issue.blocking is False for issue in report.issues)


def _order_to_cash():
    schema = DatasetManager().inspect_schema("mock_order_to_cash")
    provider = MockProvider()
    candidates = CandidateProcessAgent(provider, execution_mode="mock").run(schema)
    selection = ProcessSelectionAgent(provider).run(
        candidates,
        human_in_the_loop=False,
    )
    blueprint = BlueprintAgent(provider, execution_mode="deterministic").run(
        schema,
        selection,
    )
    return schema, selection, blueprint


def _venue_selection(schema) -> ProcessSelection:
    candidates = CandidateProcessAgent(
        MockProvider(),
        execution_mode="mock",
    ).run(schema)
    selected = next(
        candidate
        for candidate in candidates.candidates
        if candidate.name == "Venue Operations End-to-End"
    )
    return ProcessSelection(
        selected_process_name=selected.name,
        selection_mode="human",
        justification="Lifecycle coverage regression.",
        selected_candidate=selected,
    )


def _venue_lifecycle_blueprint(
    *,
    include_transport_scheduled: bool,
) -> ExtractionBlueprint:
    events = [
        EventMapping(
            event_type="Shuttle Departure",
            activity_label="Shuttle Departure",
            source_table="competition_sessions",
            event_id_expression=(
                "'shuttle-' || CAST(competition_sessions.session_id AS TEXT)"
            ),
            timestamp_expression="competition_sessions.shuttle_departure_at",
        ),
        EventMapping(
            event_type="Competition Participation",
            activity_label="Competition Participation",
            source_table="competition_sessions",
            event_id_expression=(
                "'competition-' || "
                "CAST(competition_sessions.session_id AS TEXT)"
            ),
            timestamp_expression=(
                "competition_sessions.competition_participated_at"
            ),
        ),
    ]
    if include_transport_scheduled:
        events.insert(
            0,
            EventMapping(
                event_type="Transport Scheduled",
                activity_label="Transport Scheduled",
                source_table="competition_sessions",
                event_id_expression=(
                    "'scheduled-' || "
                    "CAST(competition_sessions.session_id AS TEXT)"
                ),
                timestamp_expression=(
                    "competition_sessions.transport_scheduled_at"
                ),
            ),
        )
    return ExtractionBlueprint(
        target_process="Venue Operations End-to-End",
        extraction_scope="Athlete transport through competition participation.",
        object_mappings=[
            ObjectMapping(
                object_type="Athlete",
                source_table="athletes",
                object_id_expression="athletes.athlete_id",
                object_role="participating",
                expected_lifecycle_coverage=[
                    "Transport Scheduled",
                    "Shuttle Departure",
                    "Competition Participation",
                ],
            ),
            ObjectMapping(
                object_type="CompetitionSession",
                source_table="competition_sessions",
                object_id_expression="competition_sessions.session_id",
                object_role="primary",
                expected_lifecycle_coverage=[
                    "Transport Scheduled",
                    "Shuttle Departure",
                    "Competition Participation",
                ],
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
                event_type=event.event_type,
                object_type="CompetitionSession",
                object_id_expression="competition_sessions.session_id",
                qualifier="session lifecycle",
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


def _coverage(report, object_type: str):
    return next(
        coverage
        for coverage in report.object_coverages
        if coverage.object_type == object_type
    )
