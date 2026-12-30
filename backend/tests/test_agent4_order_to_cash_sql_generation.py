import re
import sqlite3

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
from app.ocel import OCELExporter, intermediate_tables_from_sql_execution_results
from app.validation import SQLExecutionTool


def test_agent4_generates_executable_order_to_cash_intermediate_sql(tmp_path) -> None:
    manager = DatasetManager()
    schema_context = manager.inspect_schema("mock_order_to_cash")
    provider = MockProvider()
    candidates = CandidateProcessAgent(provider, execution_mode="mock").run(
        schema_context
    )
    selection = ProcessSelectionAgent(provider).run(
        candidates,
        human_in_the_loop=False,
    )
    blueprint = BlueprintAgent(provider, execution_mode="deterministic").run(
        schema_context,
        selection,
    )

    sql_result = SQLGenerationAgent().run(schema_context, blueprint)
    execution_results = SQLExecutionTool(manager).execute_generated_sql(
        "mock_order_to_cash",
        sql_result,
        preview_limit=1000,
    )
    rows = {
        result.intermediate_table_name: result.preview_rows
        for result in execution_results
    }

    assert provider.requests == []
    assert {table.name for table in sql_result.intermediate_tables} == {
        "events",
        "objects",
        "event_object_relations",
        "object_object_relations",
        "event_attributes",
        "object_attributes",
    }
    assert {
        statement.intermediate_table
        for statement in sql_result.extraction_plan.statements
    } == {
        "events",
        "objects",
        "event_object_relations",
        "object_object_relations",
        "event_attributes",
        "object_attributes",
    }
    assert len(sql_result.generated_sql_statements) == 6
    assert all(result.success for result in execution_results)

    assert {
        "Order Created",
        "Item Added",
        _shipment_dispatch_event(rows["events"]),
        "Shipment Delivered",
        "Invoice Issued",
        "Payment Received",
    } <= {row["event_type"] for row in rows["events"]}
    assert {
        "Customer",
        "Order",
        _item_object_type(rows["objects"]),
        "Product",
        "Shipment",
        "Invoice",
        "Payment",
    } <= {row["object_type"] for row in rows["objects"]}

    event_ids = {row["event_id"] for row in rows["events"]}
    related_event_ids = {
        row["event_id"] for row in rows["event_object_relations"]
    }
    assert event_ids <= related_event_ids
    event_type_by_id = {row["event_id"]: row["event_type"] for row in rows["events"]}
    customer_event_types = {
        event_type_by_id[row["event_id"]]
        for row in rows["event_object_relations"]
        if row["object_type"] == "Customer"
    }
    customer_event_object_pairs = {
        (row["event_id"], row["object_id"])
        for row in rows["event_object_relations"]
        if row["object_type"] == "Customer"
    }
    assert {
        "Order Created",
        "Item Added",
        _shipment_dispatch_event(rows["events"]),
        "Shipment Delivered",
        "Invoice Issued",
        "Payment Received",
    } <= customer_event_types

    assert {
        ("Order", "Customer"),
        (_item_object_type(rows["objects"]), "Order"),
        (_item_object_type(rows["objects"]), "Product"),
        ("Shipment", "Order"),
        ("Invoice", "Order"),
        ("Payment", "Invoice"),
    } <= {
        (row["object_type_1"], row["object_type_2"])
        for row in rows["object_object_relations"]
    }

    event_attributes = {
        (row["attribute_name"], row["attribute_value"])
        for row in rows["event_attributes"]
    }
    assert {"amount", "payment_method"} <= {
        row["attribute_name"]
        for row in rows["event_attributes"]
        if row["event_id"].startswith("payment-received-")
    }
    assert {"carrier", "tracking_number"} <= {
        row["attribute_name"]
        for row in rows["event_attributes"]
        if row["event_id"].startswith("shipment-sent-")
    }
    assert {"quantity", "unit_price"} <= {
        row["attribute_name"]
        for row in rows["event_attributes"]
        if row["event_id"].startswith("item-added-")
    }
    assert any(
        attribute_name == "payment_method" and attribute_value
        for attribute_name, attribute_value in event_attributes
    )

    object_attributes = {
        (row["object_type"], row["attribute_name"])
        for row in rows["object_attributes"]
    }
    assert {
        ("Customer", "segment"),
        ("Product", "category"),
        ("Order", "order_status"),
        ("Invoice", "invoice_status"),
    } <= object_attributes

    delivered_events = [
        row for row in rows["events"] if row["event_type"] == "Shipment Delivered"
    ]
    delivered_count = manager.execute_readonly_query(
        "mock_order_to_cash",
        "SELECT shipment_id FROM shipments WHERE delivered_at IS NOT NULL",
        limit=1000,
    ).row_count
    assert len(delivered_events) == delivered_count
    assert all(row["timestamp"] is not None for row in delivered_events)

    intermediate_tables = intermediate_tables_from_sql_execution_results(
        execution_results
    )
    sqlite_path = OCELExporter().export_ocel2_sqlite(
        intermediate_tables,
        tmp_path / "ocel2.sqlite",
    )
    with sqlite3.connect(sqlite_path) as connection:
        exported_event_object_pairs = {
            (event_id, object_id)
            for event_id, object_id in connection.execute(
                "SELECT ocel_event_id, ocel_object_id FROM event_object"
            )
        }
    assert customer_event_object_pairs <= exported_event_object_pairs


def test_agent4_o2o_sql_handles_llm_style_target_table_ids_without_join_paths() -> None:
    manager = DatasetManager()
    schema_context = manager.inspect_schema("mock_order_to_cash")
    blueprint = _llm_style_order_management_blueprint()

    sql_result = SQLGenerationAgent().run(schema_context, blueprint)
    execution_results = SQLExecutionTool(manager).execute_generated_sql(
        "mock_order_to_cash",
        sql_result,
        preview_limit=1000,
    )
    result_by_table = {
        result.intermediate_table_name: result for result in execution_results
    }
    object_object_result = result_by_table["object_object_relations"]
    object_object_sql = _statement_sql(sql_result, "object_object_relations")

    assert _table_reference_is_joined(
        object_object_sql,
        table_reference="products.product_id",
        table_name="products",
    )
    assert "order_items.product_id" in object_object_sql
    assert object_object_result.success, object_object_result.error_message
    assert object_object_result.row_count > 0
    assert {
        ("Order", "Customer"),
        ("OrderItem", "Order"),
        ("OrderItem", "Product"),
    } <= {
        (row["object_type_1"], row["object_type_2"])
        for row in object_object_result.preview_rows
    }
    assert all(result.success for result in execution_results)


def test_agent4_preserves_supported_left_outer_join_type() -> None:
    schema_context = DatasetManager().inspect_schema("mock_order_to_cash")
    blueprint = _llm_style_order_management_blueprint()
    blueprint = blueprint.model_copy(
        update={
            "join_paths": [
                JoinPath(
                    name="orders_to_customers",
                    base_table="orders",
                    joins=[
                        JoinStep(
                            table="customers",
                            condition=(
                                "orders.customer_id = customers.customer_id"
                            ),
                            join_type="left outer",
                        )
                    ],
                )
            ],
            "event_to_object_mappings": [
                *blueprint.event_to_object_mappings,
                EventObjectMapping(
                    event_type="Order Created",
                    object_type="Customer",
                    object_id_expression="customers.customer_id",
                    qualifier="customer",
                    join_path="orders_to_customers",
                ),
            ],
        }
    )

    sql_result = SQLGenerationAgent().run(schema_context, blueprint)
    event_object_sql = _statement_sql(sql_result, "event_object_relations")

    assert "LEFT OUTER JOIN customers" in event_object_sql


def test_agent4_o2o_plan_warns_for_unreachable_or_mismatched_llm_mappings() -> None:
    schema_context = DatasetManager().inspect_schema("mock_order_to_cash")
    blueprint = _llm_style_order_management_blueprint()
    blueprint = blueprint.model_copy(
        update={
            "object_to_object_mappings": [
                blueprint.object_to_object_mappings[0].model_copy(
                    update={"source_object_id_expression": "orders.order_number"}
                ),
                ObjectObjectMapping(
                    source_object_type="Order",
                    target_object_type="Product",
                    source_object_id_expression="orders.order_id",
                    target_object_id_expression="products.product_id",
                    qualifier="unreachable target",
                ),
            ]
        }
    )

    sql_result = SQLGenerationAgent().run(schema_context, blueprint)
    object_object_sql = _statement_sql(sql_result, "object_object_relations")

    assert any(
        "uses source_object_id_expression" in warning
        for warning in sql_result.warnings
    )
    assert any(
        "references unreachable table(s) products" in warning
        for warning in sql_result.warnings
    )
    assert "CAST(orders.order_number AS TEXT) AS object_id_1" not in object_object_sql
    assert "CAST(orders.order_id AS TEXT) AS object_id_1" in object_object_sql
    assert "CAST(NULL AS TEXT) AS object_id_2" in object_object_sql
    assert _table_reference_is_joined(
        object_object_sql,
        table_reference="products.product_id",
        table_name="products",
    )


def test_agent4_o2o_uses_declared_source_ids_for_direct_fk_relations(
    tmp_path,
) -> None:
    manager = DatasetManager()
    schema_context = manager.inspect_schema("mock_order_to_cash")
    provider = MockProvider()
    candidates = CandidateProcessAgent(provider, execution_mode="mock").run(
        schema_context
    )
    selection = ProcessSelectionAgent(provider).run(
        candidates,
        human_in_the_loop=False,
    )
    blueprint = BlueprintAgent(provider, execution_mode="deterministic").run(
        schema_context,
        selection,
    )
    item_type = next(
        mapping.object_type
        for mapping in blueprint.object_mappings
        if mapping.source_table == "order_items"
    )
    poisoned_sources = {
        ("Order", "Customer"): "orders.customer_id",
        (item_type, "Order"): "order_items.order_id",
        (item_type, "Product"): "order_items.product_id",
        ("Invoice", "Order"): "invoices.order_id",
        ("Payment", "Invoice"): "payments.invoice_id",
        ("Shipment", "Order"): "shipments.order_id",
    }
    blueprint = blueprint.model_copy(
        update={
            "object_to_object_mappings": [
                mapping.model_copy(
                    update={
                        "source_object_id_expression": poisoned_sources.get(
                            (
                                mapping.source_object_type,
                                mapping.target_object_type,
                            ),
                            mapping.source_object_id_expression,
                        )
                    }
                )
                for mapping in blueprint.object_to_object_mappings
            ]
        }
    )

    sql_result = SQLGenerationAgent().run(schema_context, blueprint)
    execution_results = SQLExecutionTool(manager).execute_generated_sql(
        "mock_order_to_cash",
        sql_result,
        preview_limit=1000,
    )
    result_by_table = {
        result.intermediate_table_name: result for result in execution_results
    }
    object_object_result = result_by_table["object_object_relations"]
    object_object_sql = _statement_sql(sql_result, "object_object_relations")

    assert object_object_result.success, object_object_result.error_message
    assert all(result.success for result in execution_results)
    assert "CAST(orders.customer_id AS TEXT) AS object_id_1" not in object_object_sql
    assert "CAST(order_items.order_id AS TEXT) AS object_id_1" not in object_object_sql
    assert "CAST(order_items.product_id AS TEXT) AS object_id_1" not in (
        object_object_sql
    )
    assert "CAST(invoices.order_id AS TEXT) AS object_id_1" not in object_object_sql
    assert "CAST(payments.invoice_id AS TEXT) AS object_id_1" not in (
        object_object_sql
    )
    assert "CAST(shipments.order_id AS TEXT) AS object_id_1" not in object_object_sql

    expected_pairs = {
        ("Order", "Customer"): _query_pairs(
            manager,
            """
            SELECT
                CAST(order_id AS TEXT) AS source_id,
                CAST(customer_id AS TEXT) AS target_id
            FROM orders
            """,
        ),
        (item_type, "Order"): _query_pairs(
            manager,
            """
            SELECT
                CAST(order_item_id AS TEXT) AS source_id,
                CAST(order_id AS TEXT) AS target_id
            FROM order_items
            """,
        ),
        (item_type, "Product"): _query_pairs(
            manager,
            """
            SELECT
                CAST(order_item_id AS TEXT) AS source_id,
                CAST(product_id AS TEXT) AS target_id
            FROM order_items
            """,
        ),
        ("Invoice", "Order"): _query_pairs(
            manager,
            """
            SELECT
                CAST(invoice_id AS TEXT) AS source_id,
                CAST(order_id AS TEXT) AS target_id
            FROM invoices
            """,
        ),
        ("Payment", "Invoice"): _query_pairs(
            manager,
            """
            SELECT
                CAST(payment_id AS TEXT) AS source_id,
                CAST(invoice_id AS TEXT) AS target_id
            FROM payments
            """,
        ),
        ("Shipment", "Order"): _query_pairs(
            manager,
            """
            SELECT
                CAST(shipment_id AS TEXT) AS source_id,
                CAST(order_id AS TEXT) AS target_id
            FROM shipments
            """,
        ),
    }
    relation_rows = object_object_result.preview_rows
    for type_pair, expected in expected_pairs.items():
        actual = _relation_pairs(relation_rows, *type_pair)
        assert expected <= actual

    intermediate_tables = intermediate_tables_from_sql_execution_results(
        execution_results
    )
    sqlite_path = OCELExporter().export_ocel2_sqlite(
        intermediate_tables,
        tmp_path / "ocel2.sqlite",
    )
    with sqlite3.connect(sqlite_path) as connection:
        exported_pairs = {
            (str(source_id), str(target_id))
            for source_id, target_id in connection.execute(
                "SELECT ocel_source_id, ocel_target_id FROM object_object"
            )
        }
    expected_export_pairs = set().union(*expected_pairs.values())
    assert expected_export_pairs <= exported_pairs


def _shipment_dispatch_event(event_rows: list[dict[str, object]]) -> str:
    variants = {"Shipment Sent", "Shipment Dispatched"}
    matches = variants & {str(row["event_type"]) for row in event_rows}
    assert matches
    return matches.pop()


def _item_object_type(object_rows: list[dict[str, object]]) -> str:
    variants = {"Item", "OrderItem"}
    matches = variants & {str(row["object_type"]) for row in object_rows}
    assert matches
    return matches.pop()


def _query_pairs(
    manager: DatasetManager,
    sql: str,
) -> set[tuple[str, str]]:
    return {
        (str(row["source_id"]), str(row["target_id"]))
        for row in manager.execute_readonly_query(
            "mock_order_to_cash",
            sql,
            limit=1000,
        ).rows
    }


def _relation_pairs(
    rows: list[dict[str, object]],
    source_type: str,
    target_type: str,
) -> set[tuple[str, str]]:
    return {
        (str(row["object_id_1"]), str(row["object_id_2"]))
        for row in rows
        if row["object_type_1"] == source_type and row["object_type_2"] == target_type
    }


def _llm_style_order_management_blueprint() -> ExtractionBlueprint:
    return ExtractionBlueprint(
        target_process="Order Management",
        extraction_scope="Orders, order items, customers, and products.",
        object_mappings=[
            ObjectMapping(
                object_type="Order",
                source_table="orders",
                object_id_expression="orders.order_id",
            ),
            ObjectMapping(
                object_type="OrderItem",
                source_table="order_items",
                object_id_expression="order_items.order_item_id",
            ),
            ObjectMapping(
                object_type="Customer",
                source_table="customers",
                object_id_expression="customers.customer_id",
            ),
            ObjectMapping(
                object_type="Product",
                source_table="products",
                object_id_expression="products.product_id",
            ),
        ],
        event_mappings=[
            EventMapping(
                event_type="Order Created",
                activity_label="Order Created",
                source_table="orders",
                event_id_expression="'order-created-' || CAST(orders.order_id AS TEXT)",
                timestamp_expression="orders.order_created_at",
            ),
            EventMapping(
                event_type="Order Item Added",
                activity_label="Order Item Added",
                source_table="order_items",
                event_id_expression=(
                    "'item-added-' || CAST(order_items.order_item_id AS TEXT)"
                ),
                timestamp_expression="order_items.item_created_at",
            ),
        ],
        event_to_object_mappings=[
            EventObjectMapping(
                event_type="Order Created",
                object_type="Order",
                object_id_expression="orders.order_id",
                qualifier="creates",
            ),
            EventObjectMapping(
                event_type="Order Item Added",
                object_type="OrderItem",
                object_id_expression="order_items.order_item_id",
                qualifier="creates",
            ),
            EventObjectMapping(
                event_type="Order Item Added",
                object_type="Order",
                object_id_expression="order_items.order_id",
                qualifier="belongs to",
            ),
        ],
        object_to_object_mappings=[
            ObjectObjectMapping(
                source_object_type="Order",
                target_object_type="Customer",
                source_object_id_expression="orders.order_id",
                target_object_id_expression="customers.customer_id",
                qualifier="placed by",
            ),
            ObjectObjectMapping(
                source_object_type="OrderItem",
                target_object_type="Order",
                source_object_id_expression="order_items.order_item_id",
                target_object_id_expression="orders.order_id",
                qualifier="part of",
            ),
            ObjectObjectMapping(
                source_object_type="OrderItem",
                target_object_type="Product",
                source_object_id_expression="order_items.order_item_id",
                target_object_id_expression="products.product_id",
                qualifier="refers to",
            ),
        ],
        attribute_mappings=[],
        join_paths=[],
        filters=[],
        assumptions=["LLM-style blueprint intentionally omits join paths."],
        uncertainties=[],
    )


def _statement_sql(sql_result, intermediate_table: str) -> str:
    assert sql_result.extraction_plan is not None
    return next(
        statement.sql
        for statement in sql_result.extraction_plan.statements
        if statement.intermediate_table == intermediate_table
    )


def _table_reference_is_joined(
    sql: str,
    *,
    table_reference: str,
    table_name: str,
) -> bool:
    for branch in sql.split("\nUNION ALL\n"):
        if table_reference not in branch:
            continue
        if re.search(rf"\b(?:FROM|JOIN)\s+{re.escape(table_name)}\b", branch):
            continue
        return False
    return True
