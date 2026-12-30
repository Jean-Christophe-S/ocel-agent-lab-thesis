from app.agents import BlueprintAgent, CandidateProcessAgent, ProcessSelectionAgent
from app.datasets.manager import DatasetManager
from app.llm.providers import MockProvider
from app.validation import BlueprintConsistencyValidator


def test_agent3_order_to_cash_minimum_quality_regression() -> None:
    schema_context = DatasetManager().inspect_schema("mock_order_to_cash")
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

    object_types = {mapping.object_type for mapping in blueprint.object_mappings}
    event_types = {mapping.event_type for mapping in blueprint.event_mappings}
    linked_event_types = {
        mapping.event_type for mapping in blueprint.event_to_object_mappings
    }
    object_relations = {
        (mapping.source_object_type, mapping.target_object_type)
        for mapping in blueprint.object_to_object_mappings
    }
    attributes = {
        (
            mapping.target_scope,
            mapping.target_type,
            mapping.attribute_name,
            mapping.source_expression,
        )
        for mapping in blueprint.attribute_mappings
    }
    event_object_mappings = {
        (mapping.event_type, mapping.object_type, mapping.join_path)
        for mapping in blueprint.event_to_object_mappings
    }
    dispatch_event = _shipment_dispatch_event(event_types)
    item_object = _item_object_type(object_types)

    assert {
        "Customer",
        "Order",
        item_object,
        "Product",
        "Shipment",
        "Invoice",
        "Payment",
    } <= object_types
    assert {
        "Order Created",
        "Item Added",
        dispatch_event,
        "Shipment Delivered",
        "Invoice Issued",
        "Payment Received",
    } <= event_types
    assert all(mapping.timestamp_expression for mapping in blueprint.event_mappings)
    assert event_types <= linked_event_types
    assert {
        ("Order", "Customer"),
        (item_object, "Order"),
        (item_object, "Product"),
        ("Shipment", "Order"),
        ("Invoice", "Order"),
        ("Payment", "Invoice"),
    } <= object_relations
    assert {
        ("Order Created", "Customer", None),
        ("Item Added", "Customer", "item_to_customer"),
        (dispatch_event, "Customer", "shipment_to_customer"),
        ("Shipment Delivered", "Customer", "shipment_to_customer"),
        ("Invoice Issued", "Customer", "invoice_to_customer"),
        ("Payment Received", "Customer", "payment_to_customer"),
    } <= event_object_mappings
    assert attributes >= {
        ("event", "Payment Received", "amount", "payments.amount"),
        (
            "event",
            "Payment Received",
            "payment_method",
            "payments.payment_method",
        ),
        ("event", dispatch_event, "carrier", "shipments.carrier"),
        (
            "event",
            dispatch_event,
            "tracking_number",
            "shipments.tracking_number",
        ),
        ("event", "Item Added", "quantity", "order_items.quantity"),
        ("event", "Item Added", "unit_price", "order_items.unit_price"),
        ("object", "Customer", "segment", "customers.segment"),
        ("object", "Product", "category", "products.category"),
        ("object", "Order", "order_status", "orders.order_status"),
        ("object", "Invoice", "invoice_status", "invoices.invoice_status"),
    }

    issues = BlueprintConsistencyValidator().validate(
        schema_context,
        blueprint,
        selection,
    )
    assert provider.requests == []
    assert [issue for issue in issues if issue.blocking] == []


def _shipment_dispatch_event(event_types: set[str]) -> str:
    variants = {"Shipment Sent", "Shipment Dispatched"}
    matches = variants & event_types
    assert matches
    return matches.pop()


def _item_object_type(object_types: set[str]) -> str:
    variants = {"Item", "OrderItem"}
    matches = variants & object_types
    assert matches
    return matches.pop()
