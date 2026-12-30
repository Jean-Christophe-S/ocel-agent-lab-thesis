from pathlib import Path

from app.agents import BlueprintAgent, CandidateProcessAgent, ProcessSelectionAgent
from app.datasets.manager import DatasetManager
from app.domain.models import (
    AttributeMapping,
    EventObjectMapping,
    IntermediateTable,
    JoinPath,
    JoinStep,
    SQLExecutionResult,
    SQLGenerationResult,
    ValidationIssue,
)
from app.llm.providers import MockProvider
from app.validation import (
    BlueprintConsistencyValidator,
    BlueprintInformationLossValidator,
    RepairRouter,
    SemanticProcessValidator,
    SQLExecutionTool,
    SQLValidator,
)
from app.workflow.runner import WorkflowRunner
from app.workflow.schemas import WorkflowRunRequest


def test_sql_execution_success() -> None:
    manager = DatasetManager()
    tool = SQLExecutionTool(manager)
    sql_result = SQLGenerationResult(
        mode="deterministic",
        generated_sql_statements=[
            "-- intermediate_table: events\n"
            "SELECT CAST(order_id AS TEXT) AS event_id, "
            "'Order Created' AS activity, order_created_at AS timestamp "
            "FROM orders"
        ],
        intermediate_tables=[
            IntermediateTable(
                name="events",
                purpose="test events",
                columns=["event_id", "activity", "timestamp"],
            )
        ],
    )

    results = tool.execute_generated_sql("mock_order_to_cash", sql_result)

    assert len(results) == 1
    assert results[0].success is True
    assert results[0].intermediate_table_name == "events"
    assert {"event_id", "activity", "timestamp"}.issubset(results[0].columns)
    assert results[0].execution_time_ms >= 0
    assert results[0].preview_rows


def test_sql_execution_failure() -> None:
    manager = DatasetManager()
    tool = SQLExecutionTool(manager)
    sql_result = SQLGenerationResult(
        mode="deterministic",
        generated_sql_statements=[
            "-- intermediate_table: events\nSELECT missing_column FROM orders"
        ],
        intermediate_tables=[
            IntermediateTable(
                name="events",
                purpose="test events",
                columns=["event_id", "activity", "timestamp"],
            )
        ],
    )

    results = tool.execute_generated_sql("mock_order_to_cash", sql_result)

    assert results[0].success is False
    assert "missing_column" in (results[0].error_message or "")


def test_valid_blueprint_has_no_blocking_consistency_issues() -> None:
    schema_context, blueprint = _schema_and_blueprint()

    issues = BlueprintConsistencyValidator().validate(schema_context, blueprint)

    assert [issue for issue in issues if issue.blocking] == []


def test_blueprint_filters_require_sql_predicates_not_narrative_prose() -> None:
    schema_context, blueprint = _schema_and_blueprint()
    blueprint = blueprint.model_copy(
        update={
            "filters": [
                "Only include real customer orders",
                "orders.order_id IS NOT NULL",
            ]
        }
    )

    issues = BlueprintConsistencyValidator().validate(schema_context, blueprint)

    prose_issue = next(
        issue
        for issue in issues
        if issue.code == "filter_not_structured_sql_predicate"
    )
    assert prose_issue.location == "filters[0]"
    assert prose_issue.blocking is False
    assert not any(
        issue.code == "filter_not_structured_sql_predicate"
        and issue.location == "filters[1]"
        for issue in issues
    )


def test_blueprint_validator_detects_unknown_table() -> None:
    schema_context, blueprint = _schema_and_blueprint()
    invalid_object = blueprint.object_mappings[0].model_copy(
        update={"source_table": "missing_orders"}
    )
    blueprint = blueprint.model_copy(
        update={"object_mappings": [invalid_object, *blueprint.object_mappings[1:]]}
    )

    issues = BlueprintConsistencyValidator().validate(schema_context, blueprint)

    assert any(
        issue.issue_id.startswith("blueprint-invalid-object-source-table")
        and "missing_orders" in issue.message
        for issue in issues
    )


def test_blueprint_validator_detects_unknown_column_in_expression() -> None:
    schema_context, blueprint = _schema_and_blueprint()
    invalid_object = blueprint.object_mappings[0].model_copy(
        update={"object_id_expression": "orders.missing_order_id"}
    )
    blueprint = blueprint.model_copy(
        update={"object_mappings": [invalid_object, *blueprint.object_mappings[1:]]}
    )

    issues = BlueprintConsistencyValidator().validate(schema_context, blueprint)

    assert any(
        issue.issue_id.startswith("blueprint-invalid-object-id-column")
        and "orders.missing_order_id" in issue.message
        for issue in issues
    )


def test_blueprint_validator_detects_missing_timestamp_expression() -> None:
    schema_context, blueprint = _schema_and_blueprint()
    invalid_event = blueprint.event_mappings[0].model_copy(
        update={"timestamp_expression": ""}
    )
    blueprint = blueprint.model_copy(
        update={"event_mappings": [invalid_event, *blueprint.event_mappings[1:]]}
    )

    issues = BlueprintConsistencyValidator().validate(schema_context, blueprint)

    assert any(
        issue.issue_id == "blueprint-missing-timestamp-order-created"
        and issue.blocking
        for issue in issues
    )


def test_blueprint_validator_detects_missing_identifier_expressions() -> None:
    schema_context, blueprint = _schema_and_blueprint()
    invalid_object = blueprint.object_mappings[0].model_copy(
        update={"object_id_expression": ""}
    )
    invalid_event = blueprint.event_mappings[0].model_copy(
        update={"event_id_expression": ""}
    )
    blueprint = blueprint.model_copy(
        update={
            "object_mappings": [
                invalid_object,
                *blueprint.object_mappings[1:],
            ],
            "event_mappings": [
                invalid_event,
                *blueprint.event_mappings[1:],
            ],
        }
    )

    issues = BlueprintConsistencyValidator().validate(schema_context, blueprint)
    issue_ids = {issue.issue_id for issue in issues}

    assert "blueprint-missing-object-id-order" in issue_ids
    assert "blueprint-missing-event-id-order-created" in issue_ids


def test_blueprint_validator_detects_duplicate_event_id_expressions() -> None:
    schema_context, blueprint = _schema_and_blueprint()
    shared_expression = "'SHIP-' || CAST(shipments.shipment_id AS TEXT)"
    blueprint = blueprint.model_copy(
        update={
            "event_mappings": [
                mapping.model_copy(update={"event_id_expression": shared_expression})
                if mapping.event_type in {"Shipment Sent", "Shipment Delivered"}
                else mapping
                for mapping in blueprint.event_mappings
            ]
        }
    )

    issues = BlueprintConsistencyValidator().validate(schema_context, blueprint)

    duplicate_issue = next(
        issue
        for issue in issues
        if issue.code == "duplicate_event_id_expression"
    )
    assert duplicate_issue.blocking is True
    assert duplicate_issue.severity == "error"
    assert duplicate_issue.stage == "agent3_blueprint"
    assert duplicate_issue.suggested_repair_target == "agent3_blueprint"
    assert duplicate_issue.affected_artifact == "extraction_blueprint"
    assert set(duplicate_issue.affected_mapping_ids) == {
        "event_mapping:Shipment Delivered",
        "event_mapping:Shipment Sent",
    }
    assert shared_expression in duplicate_issue.message
    assert "event-type or activity prefix" in (duplicate_issue.suggested_fix or "")


def test_blueprint_validator_detects_event_without_object_mapping() -> None:
    schema_context, blueprint = _schema_and_blueprint()
    event_type = blueprint.event_mappings[0].event_type
    blueprint = blueprint.model_copy(
        update={
            "event_to_object_mappings": [
                mapping
                for mapping in blueprint.event_to_object_mappings
                if mapping.event_type != event_type
            ]
        }
    )

    issues = BlueprintConsistencyValidator().validate(schema_context, blueprint)

    assert any(
        issue.issue_id == "blueprint-missing-event-object-order-created"
        and issue.blocking
        for issue in issues
    )


def test_blueprint_validator_detects_relation_with_unknown_object_type() -> None:
    schema_context, blueprint = _schema_and_blueprint()
    invalid_relation = blueprint.event_to_object_mappings[0].model_copy(
        update={"object_type": "UnknownObject"}
    )
    blueprint = blueprint.model_copy(
        update={
            "event_to_object_mappings": [
                invalid_relation,
                *blueprint.event_to_object_mappings[1:],
            ]
        }
    )

    issues = BlueprintConsistencyValidator().validate(schema_context, blueprint)

    assert any(
        issue.issue_id == "blueprint-unknown-object-relation-unknownobject"
        and issue.blocking
        for issue in issues
    )


def test_blueprint_validator_warns_for_timestamp_from_omitted_relevant_table() -> None:
    schema_context, selection, blueprint = _schema_selection_and_blueprint()
    blueprint = blueprint.model_copy(
        update={
            "object_mappings": [
                mapping
                for mapping in blueprint.object_mappings
                if mapping.source_table != "order_items"
            ],
            "event_mappings": [
                mapping
                for mapping in blueprint.event_mappings
                if mapping.source_table != "order_items"
            ],
            "event_to_object_mappings": [
                mapping
                for mapping in blueprint.event_to_object_mappings
                if mapping.event_type != "Item Added"
                and mapping.object_type != "Item"
            ],
            "object_to_object_mappings": [
                mapping
                for mapping in blueprint.object_to_object_mappings
                if mapping.source_object_type != "Item"
                and mapping.target_object_type != "Item"
            ],
            "attribute_mappings": [
                mapping
                for mapping in blueprint.attribute_mappings
                if "order_items." not in mapping.source_expression
                and mapping.target_type not in {"Item", "Item Added"}
            ],
            "join_paths": [
                path
                for path in blueprint.join_paths
                if path.base_table != "order_items"
                and all(join.table != "order_items" for join in path.joins)
            ],
        }
    )

    issues = BlueprintConsistencyValidator().validate(
        schema_context,
        blueprint,
        selection,
    )

    assert any(
        issue.issue_id
        == "blueprint-unused-process-timestamp-order-items-item-created-at"
        and "order_items.item_created_at" in issue.message
        and "relevant_tables" in issue.message
        and "explicit uncertainty" in (issue.suggested_fix or "")
        and issue.severity == "warning"
        and issue.blocking is False
        for issue in issues
    )


def test_blueprint_validator_does_not_flag_master_data_timestamp() -> None:
    schema_context, selection, blueprint = _schema_selection_and_blueprint()

    issues = BlueprintConsistencyValidator().validate(
        schema_context,
        blueprint,
        selection,
    )

    assert not any(
        "customers.created_at" in issue.message
        or issue.location == "customers.created_at"
        for issue in issues
    )
    assert not any(
        (issue.location or "").startswith("products.")
        for issue in issues
    )


def test_blueprint_validator_warns_for_unused_delivery_timestamp() -> None:
    schema_context, blueprint = _schema_and_blueprint()
    blueprint = blueprint.model_copy(
        update={
            "event_mappings": [
                mapping
                for mapping in blueprint.event_mappings
                if mapping.event_type != "Shipment Delivered"
            ],
            "event_to_object_mappings": [
                mapping
                for mapping in blueprint.event_to_object_mappings
                if mapping.event_type != "Shipment Delivered"
            ],
            "attribute_mappings": [
                mapping
                for mapping in blueprint.attribute_mappings
                if mapping.target_type != "Shipment Delivered"
            ],
        }
    )

    issues = BlueprintConsistencyValidator().validate(schema_context, blueprint)

    assert any(
        issue.issue_id
        == "blueprint-unused-process-timestamp-shipments-delivered-at"
        and "shipments.delivered_at" in issue.message
        and "referenced by the extraction blueprint" in issue.message
        and issue.blocking is False
        for issue in issues
    )


def test_blueprint_validator_does_not_warn_for_mapped_process_timestamps() -> None:
    schema_context, selection, blueprint = _schema_selection_and_blueprint()

    issues = BlueprintConsistencyValidator().validate(
        schema_context,
        blueprint,
        selection,
    )
    issue_ids = {issue.issue_id for issue in issues}

    assert (
        "blueprint-unused-process-timestamp-order-items-item-created-at"
        not in issue_ids
    )
    assert (
        "blueprint-unused-process-timestamp-shipments-delivered-at"
        not in issue_ids
    )


def test_blueprint_validator_accepts_valid_multihop_join_path() -> None:
    schema_context, blueprint = _schema_and_blueprint()
    multihop_join_paths = {
        path.name: path
        for path in blueprint.join_paths
        if len(path.joins) > 1
    }

    issues = BlueprintConsistencyValidator().validate(schema_context, blueprint)

    assert {
        "payment_to_order",
        "shipment_to_customer",
        "item_to_customer",
    } <= set(multihop_join_paths)
    assert not any(
        issue.location in multihop_join_paths
        and issue.category == "blueprint_consistency_validation"
        and issue.blocking
        for issue in issues
    )


def test_blueprint_validator_flags_unknown_table_in_join_path() -> None:
    schema_context, blueprint = _schema_and_blueprint()
    invalid_join_path = JoinPath(
        name="payment_to_missing_table",
        base_table="payments",
        joins=[
            JoinStep(
                table="missing_invoices",
                condition="payments.invoice_id = missing_invoices.invoice_id",
                join_type="inner",
            )
        ],
    )
    blueprint = blueprint.model_copy(
        update={"join_paths": [*blueprint.join_paths, invalid_join_path]}
    )

    issues = BlueprintConsistencyValidator().validate(schema_context, blueprint)

    assert any(
        issue.issue_id
        == "blueprint-invalid-join-table-unknown-table-missing-invoices"
        and issue.location == "payment_to_missing_table"
        and issue.blocking
        for issue in issues
    )


def test_blueprint_validator_flags_unknown_column_in_join_condition() -> None:
    schema_context, blueprint = _schema_and_blueprint()
    invalid_join_path = JoinPath(
        name="payment_to_order_with_bad_column",
        base_table="payments",
        joins=[
            JoinStep(
                table="invoices",
                condition="payments.missing_invoice_id = invoices.invoice_id",
                join_type="inner",
            )
        ],
    )
    blueprint = blueprint.model_copy(
        update={"join_paths": [*blueprint.join_paths, invalid_join_path]}
    )

    issues = BlueprintConsistencyValidator().validate(schema_context, blueprint)

    assert any(
        issue.issue_id == "blueprint-invalid-join-column-payments-missing-invoice-id"
        and issue.location == "payment_to_order_with_bad_column"
        and issue.blocking
        for issue in issues
    )


def test_blueprint_validator_allows_direct_fk_mappings_without_join_paths() -> None:
    schema_context, blueprint = _schema_and_blueprint()
    multi_hop_paths = {
        "item_to_customer",
        "shipment_to_customer",
        "payment_to_order",
    }
    blueprint = blueprint.model_copy(
        update={
            "join_paths": [],
            "event_to_object_mappings": [
                mapping.model_copy(update={"join_path": None})
                for mapping in blueprint.event_to_object_mappings
                if mapping.join_path not in multi_hop_paths
            ],
            "object_to_object_mappings": [
                mapping.model_copy(update={"join_path": None})
                for mapping in blueprint.object_to_object_mappings
            ],
        }
    )

    issues = BlueprintConsistencyValidator().validate(schema_context, blueprint)

    assert not any(
        issue.issue_id.startswith("blueprint-unknown-join-path")
        or issue.issue_id.startswith("blueprint-invalid-join")
        for issue in issues
    )


def test_blueprint_validator_accepts_schema_grounded_event_attributes() -> None:
    schema_context, blueprint = _schema_and_blueprint()
    event_attributes = [
        mapping
        for mapping in blueprint.attribute_mappings
        if mapping.target_scope == "event"
    ]

    issues = BlueprintConsistencyValidator().validate(schema_context, blueprint)

    assert {
        (mapping.target_type, mapping.attribute_name, mapping.source_expression)
        for mapping in event_attributes
    } >= {
        ("Payment Received", "amount", "payments.amount"),
        ("Payment Received", "payment_method", "payments.payment_method"),
        ("Shipment Sent", "carrier", "shipments.carrier"),
        ("Shipment Sent", "tracking_number", "shipments.tracking_number"),
        ("Item Added", "quantity", "order_items.quantity"),
        ("Item Added", "unit_price", "order_items.unit_price"),
    }
    assert not any(
        issue.issue_id.startswith("blueprint-invalid-attribute")
        or issue.issue_id.startswith("blueprint-unknown-attribute-target")
        for issue in issues
    )


def test_blueprint_event_attributes_reference_defined_event_types() -> None:
    _, blueprint = _schema_and_blueprint()
    event_types = {mapping.event_type for mapping in blueprint.event_mappings}
    event_attributes = [
        mapping
        for mapping in blueprint.attribute_mappings
        if mapping.target_scope == "event"
    ]

    assert event_attributes
    assert all(mapping.target_type in event_types for mapping in event_attributes)


def test_blueprint_object_attributes_reference_defined_object_types() -> None:
    _, blueprint = _schema_and_blueprint()
    object_types = {mapping.object_type for mapping in blueprint.object_mappings}
    object_attributes = [
        mapping
        for mapping in blueprint.attribute_mappings
        if mapping.target_scope == "object"
    ]

    assert {
        (mapping.target_type, mapping.attribute_name, mapping.source_expression)
        for mapping in object_attributes
    } >= {
        ("Customer", "segment", "customers.segment"),
        ("Product", "category", "products.category"),
        ("Order", "order_status", "orders.order_status"),
        ("Invoice", "invoice_status", "invoices.invoice_status"),
    }
    assert all(mapping.target_type in object_types for mapping in object_attributes)


def test_blueprint_validator_flags_invalid_attribute_target_type() -> None:
    schema_context, blueprint = _schema_and_blueprint()
    invalid_attribute = AttributeMapping(
        target_scope="event",
        target_type="Missing Event",
        attribute_name="amount",
        source_expression="payments.amount",
    )
    blueprint = blueprint.model_copy(
        update={
            "attribute_mappings": [
                *blueprint.attribute_mappings,
                invalid_attribute,
            ]
        }
    )

    issues = BlueprintConsistencyValidator().validate(schema_context, blueprint)

    assert any(
        issue.issue_id == "blueprint-unknown-attribute-target-missing-event"
        and issue.location == "Missing Event"
        and issue.blocking
        for issue in issues
    )


def test_semantic_validator_reports_missing_event_object_relation() -> None:
    _, blueprint = _schema_and_blueprint()
    blueprint = blueprint.model_copy(update={"event_to_object_mappings": []})

    issues = SemanticProcessValidator().validate(blueprint)

    assert any(
        issue.issue_id.startswith("semantic-missing-event-object-relation")
        for issue in issues
    )


def test_information_loss_diagnostics_detect_missing_object_types() -> None:
    _, selection, blueprint = _schema_selection_and_blueprint()
    blueprint = blueprint.model_copy(
        update={"object_mappings": blueprint.object_mappings[:1]}
    )

    issues = BlueprintInformationLossValidator().validate(selection, blueprint)

    assert any(
        issue.issue_id == "blueprint-info-loss-object-customer"
        and issue.category == "blueprint_consistency_validation"
        and issue.severity == "warning"
        and issue.blocking is False
        for issue in issues
    )


def test_information_loss_diagnostics_detect_missing_event_types() -> None:
    _, selection, blueprint = _schema_selection_and_blueprint()
    blueprint = blueprint.model_copy(
        update={"event_mappings": blueprint.event_mappings[:1]}
    )

    issues = BlueprintInformationLossValidator().validate(selection, blueprint)

    assert any(
        issue.issue_id == "blueprint-info-loss-event-item-added"
        and issue.category == "blueprint_consistency_validation"
        and issue.severity == "warning"
        and issue.blocking is False
        for issue in issues
    )


def test_blueprint_validator_warns_for_underconnected_context_object() -> None:
    schema_context, _, blueprint = _schema_selection_and_blueprint()
    blueprint = blueprint.model_copy(
        update={
            "event_to_object_mappings": [
                mapping
                for mapping in blueprint.event_to_object_mappings
                if mapping.object_type != "Customer"
            ]
            + [
                EventObjectMapping(
                    event_type="Order Created",
                    object_type="Customer",
                    object_id_expression="orders.customer_id",
                    qualifier="placed by",
                )
            ]
        }
    )

    issues = BlueprintConsistencyValidator().validate(schema_context, blueprint)

    assert any(
        issue.issue_id == "blueprint-context-object-low-e2o-customer"
        and issue.category == "blueprint_consistency_validation"
        and issue.severity == "warning"
        and issue.blocking is False
        for issue in issues
    )


def test_information_loss_accepts_schema_grounded_shipment_dispatch_rename() -> None:
    _, selection, blueprint = _schema_selection_and_blueprint()
    blueprint = blueprint.model_copy(
        update={
            "event_mappings": [
                mapping.model_copy(
                    update={
                        "event_type": "Shipment - Dispatched",
                        "activity_label": "Shipment - Dispatched",
                    }
                )
                if mapping.event_type == "Shipment Sent"
                else mapping
                for mapping in blueprint.event_mappings
            ]
        }
    )

    issues = BlueprintInformationLossValidator().validate(selection, blueprint)

    assert not any(
        issue.issue_id == "blueprint-info-loss-event-shipment-created"
        for issue in issues
    )


def test_information_loss_warns_for_truly_missing_payment_event() -> None:
    _, selection, blueprint = _schema_selection_and_blueprint()
    blueprint = blueprint.model_copy(
        update={
            "event_mappings": [
                mapping
                for mapping in blueprint.event_mappings
                if mapping.source_table != "payments"
            ]
        }
    )

    issues = BlueprintInformationLossValidator().validate(selection, blueprint)

    assert any(
        issue.issue_id == "blueprint-info-loss-event-payment-received"
        and issue.severity == "warning"
        and issue.blocking is False
        for issue in issues
    )


def test_information_loss_requires_matching_timestamp_evidence_for_rename() -> None:
    _, selection, blueprint = _schema_selection_and_blueprint()
    blueprint = blueprint.model_copy(
        update={
            "event_mappings": [
                mapping.model_copy(
                    update={
                        "event_type": "Shipment Dispatched",
                        "activity_label": "Shipment Dispatched",
                        "timestamp_expression": "shipments.delivered_at",
                    }
                )
                if mapping.event_type == "Shipment Sent"
                else mapping
                for mapping in blueprint.event_mappings
            ]
        }
    )

    issues = BlueprintInformationLossValidator().validate(selection, blueprint)

    assert any(
        issue.issue_id == "blueprint-info-loss-event-shipment-created"
        and issue.blocking is False
        for issue in issues
    )


def test_information_loss_rejects_unrelated_label_with_shipment_timestamp() -> None:
    _, selection, blueprint = _schema_selection_and_blueprint()
    blueprint = blueprint.model_copy(
        update={
            "event_mappings": [
                mapping.model_copy(
                    update={
                        "event_type": "Order Dispatched",
                        "activity_label": "Order Dispatched",
                    }
                )
                if mapping.event_type == "Shipment Sent"
                else mapping
                for mapping in blueprint.event_mappings
            ]
        }
    )

    issues = BlueprintInformationLossValidator().validate(selection, blueprint)

    assert any(
        issue.issue_id == "blueprint-info-loss-event-shipment-created"
        and issue.blocking is False
        for issue in issues
    )


def test_repair_router_maps_issue_types_to_targets() -> None:
    router = RepairRouter()

    assert (
        router.route_issue(
            _issue("sql-execution-0", "sql_validation", "syntax error")
        ).repair_target
        == "agent4_translation"
    )
    assert (
        router.route_issue(
            _issue(
                "blueprint-missing-timestamp-order-created",
                "blueprint_consistency_validation",
                "missing timestamp mapping",
            )
        ).repair_target
        == "agent3_blueprint"
    )
    assert (
        router.route_issue(
            _issue(
                "blueprint-invalid-join-table-order_to_items-unknown",
                "blueprint_consistency_validation",
                "invalid join path",
            )
        ).repair_target
        == "agent3_blueprint"
    )
    assert (
        router.route_issue(
            _issue(
                "intermediate-missing-column-events-timestamp",
                "ocel_structural_validation",
                "missing intermediate column",
            )
        ).repair_target
        == "agent4_translation"
    )
    assert (
        router.route_issue(
            _issue(
                "semantic-order-warning-payment-before-invoice",
                "semantic_process_validation",
                "semantic order warning",
                blocking=False,
            )
        ).repair_target
        == "human_review"
    )
    assert (
        router.route_issue(
            _issue(
                "blueprint-unresolved-ambiguity",
                "blueprint_consistency_validation",
                "unresolved ambiguity",
            )
        ).repair_target
        == "human_review"
    )


def test_sql_validator_detects_duplicate_intermediate_event_ids() -> None:
    sql_result = SQLGenerationResult(
        mode="deterministic",
        generated_sql_statements=[
            "-- intermediate_table: events\n"
            "SELECT 'SHIP-1' AS event_id, "
            "'Shipment Sent' AS activity, "
            "'2026-01-01T00:00:00Z' AS timestamp"
        ],
        intermediate_tables=[
            IntermediateTable(
                name="events",
                purpose="test events",
                columns=["event_id", "activity", "timestamp"],
            )
        ],
    )
    execution_results = [
        SQLExecutionResult(
            statement_index=0,
            sql=sql_result.generated_sql_statements[0],
            intermediate_table_name="events",
            success=True,
            columns=["event_id", "activity", "timestamp"],
            preview_rows=[
                {
                    "event_id": "SHIP-1",
                    "activity": "Shipment Sent",
                    "timestamp": "2026-01-01T00:00:00Z",
                },
                {
                    "event_id": "SHIP-1",
                    "activity": "Shipment Delivered",
                    "timestamp": "2026-01-02T00:00:00Z",
                },
                {
                    "event_id": "SHIP-2",
                    "activity": "Shipment Sent",
                    "timestamp": "2026-01-03T00:00:00Z",
                },
            ],
            row_count=3,
            execution_time_ms=1.0,
        )
    ]

    issues = SQLValidator().validate(sql_result, execution_results)

    duplicate_issue = next(
        issue
        for issue in issues
        if issue.code == "duplicate_intermediate_event_ids"
    )
    assert duplicate_issue.blocking is True
    assert duplicate_issue.severity == "error"
    assert duplicate_issue.stage == "intermediate_tables"
    assert duplicate_issue.suggested_repair_target == "agent3_blueprint"
    assert duplicate_issue.affected_artifact == "intermediate_tables.events"
    assert duplicate_issue.location == "events.event_id"
    assert "SHIP-1 (2 rows)" in duplicate_issue.message
    assert "event-type or activity prefix" in (duplicate_issue.suggested_fix or "")


def test_sql_execution_records_duplicate_event_id_diagnostics() -> None:
    manager = DatasetManager()
    sql_result = SQLGenerationResult(
        mode="deterministic",
        generated_sql_statements=[
            "-- intermediate_table: events\n"
            "SELECT 'SHIP-1' AS event_id, "
            "'Shipment Sent' AS activity, "
            "'2026-01-01T00:00:00Z' AS timestamp "
            "UNION ALL "
            "SELECT 'SHIP-1' AS event_id, "
            "'Shipment Delivered' AS activity, "
            "'2026-01-02T00:00:00Z' AS timestamp"
        ],
        intermediate_tables=[
            IntermediateTable(
                name="events",
                purpose="test events",
                columns=["event_id", "activity", "timestamp"],
            )
        ],
    )

    execution_results = SQLExecutionTool(manager).execute_generated_sql(
        "mock_order_to_cash",
        sql_result,
    )
    issues = SQLValidator().validate(sql_result, execution_results)

    assert execution_results[0].success is True
    assert execution_results[0].diagnostics["duplicate_event_ids"] == [
        {"event_id": "SHIP-1", "duplicate_count": 2}
    ]
    assert any(
        issue.code == "duplicate_intermediate_event_ids"
        and "SHIP-1 (2 rows)" in issue.message
        for issue in issues
    )


def test_workflow_respects_zero_max_repair_iterations(tmp_path: Path) -> None:
    config_path = tmp_path / "default.yaml"
    config_path.write_text(
        """
llm:
  default_provider: mock
  default_model: mock
  temperature: 0.0
  max_tokens: 1000
workflow:
  human_in_the_loop: false
  max_repair_iterations: 0
""".strip()
        + "\n",
        encoding="utf-8",
    )
    runner = WorkflowRunner(
        output_root=tmp_path / "runs",
        config_path=config_path,
    )
    runner.sql_generation_agent = _FailingSQLAgent()

    state = runner.create_run(
        WorkflowRunRequest(
            human_in_the_loop=False,
            run_id="no-repair-run",
        )
    )

    assert state.status == "failed"
    assert all(
        attempt.repair_target == "agent3_blueprint"
        for attempt in state.repair_history.attempts
    )
    assert not any(
        attempt.input_artifact_type == "sql_generation_result"
        for attempt in state.repair_history.attempts
    )
    assert state.validation_report is not None
    assert state.validation_report.has_blocking_issues is True
    assert (tmp_path / "runs" / "no-repair-run" / "repair_history.json").exists()


def _schema_selection_and_blueprint():
    schema_context = DatasetManager().inspect_schema("mock_order_to_cash")
    provider = MockProvider()
    candidates = CandidateProcessAgent(provider, execution_mode="mock").run(
        schema_context
    )
    selection = ProcessSelectionAgent(provider).run(candidates, human_in_the_loop=False)
    blueprint = BlueprintAgent(provider).run(schema_context, selection)
    return schema_context, selection, blueprint


def _schema_and_blueprint():
    schema_context = DatasetManager().inspect_schema("mock_order_to_cash")
    provider = MockProvider()
    candidates = CandidateProcessAgent(provider, execution_mode="mock").run(
        schema_context
    )
    selection = ProcessSelectionAgent(provider).run(candidates, human_in_the_loop=False)
    blueprint = BlueprintAgent(provider).run(schema_context, selection)
    return schema_context, blueprint


def _issue(
    issue_id: str,
    category: str,
    message: str,
    blocking: bool = True,
) -> ValidationIssue:
    return ValidationIssue(
        issue_id=issue_id,
        category=category,
        severity="error" if blocking else "warning",
        message=message,
        blocking=blocking,
    )


class _FailingSQLAgent:
    def run(self, *_args, **_kwargs) -> SQLGenerationResult:
        return SQLGenerationResult(
            mode="deterministic",
            generated_sql_statements=[
                "-- intermediate_table: events\nSELECT missing_column FROM orders"
            ],
            intermediate_tables=[
                IntermediateTable(
                    name="events",
                    purpose="broken events",
                    columns=["event_id", "activity"],
                ),
            ],
        )
