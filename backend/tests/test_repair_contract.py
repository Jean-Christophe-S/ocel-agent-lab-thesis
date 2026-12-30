import pytest
from pydantic import ValidationError

from app.domain.models import RepairPlan, ValidationIssue


def test_valid_blueprint_repair_plan_parses_structured_operations() -> None:
    plan = RepairPlan.model_validate(
        {
            "target_artifact": "extraction_blueprint",
            "reason": "Add schema-grounded customer context for shipment delivery.",
            "operations": [
                {
                    "operation": "update_event_id_expression",
                    "event_type": "Shipment Delivered",
                    "event_id_expression": (
                        "'shipment-delivered-' || "
                        "CAST(shipments.shipment_id AS TEXT)"
                    ),
                    "reason": "Use a deterministic event identifier.",
                },
                {
                    "operation": "add_join_path",
                    "join_path": {
                        "name": "shipment_to_customer",
                        "base_table": "shipments",
                        "joins": [
                            {
                                "table": "orders",
                                "condition": (
                                    "shipments.order_id = orders.order_id"
                                ),
                                "join_type": "inner",
                            },
                            {
                                "table": "customers",
                                "condition": (
                                    "orders.customer_id = customers.customer_id"
                                ),
                                "join_type": "inner",
                            },
                        ],
                    },
                },
                {
                    "operation": "add_e2o_mapping",
                    "mapping": {
                        "event_type": "Shipment Delivered",
                        "object_type": "Customer",
                        "object_id_expression": "orders.customer_id",
                        "qualifier": "delivered to",
                        "join_path": "shipment_to_customer",
                    },
                },
            ],
            "assumptions_added": [
                "Shipment delivery can be related to a customer through orders."
            ],
            "warnings_accepted": [],
        }
    )

    assert plan.target_artifact == "extraction_blueprint"
    assert plan.operations[0].operation == "update_event_id_expression"
    assert plan.operations[0].event_type == "Shipment Delivered"
    assert plan.operations[1].operation == "add_join_path"
    assert plan.operations[1].join_path.name == "shipment_to_customer"
    assert plan.operations[2].operation == "add_e2o_mapping"
    assert plan.operations[2].mapping.event_type == "Shipment Delivered"
    assert plan.operations[2].mapping.object_type == "Customer"
    assert plan.operations[2].mapping.join_path == "shipment_to_customer"


def test_repair_plan_rejects_unknown_operation_type() -> None:
    with pytest.raises(ValidationError, match="rewrite_blueprint"):
        RepairPlan.model_validate(
            {
                "target_artifact": "extraction_blueprint",
                "reason": "Unknown operations must not become free-form text.",
                "operations": [
                    {
                        "operation": "rewrite_blueprint",
                        "instructions": "Change whatever is needed.",
                    }
                ],
            }
        )


def test_repair_operations_require_operation_specific_fields() -> None:
    with pytest.raises(ValidationError, match="join_path"):
        RepairPlan.model_validate(
            {
                "target_artifact": "extraction_blueprint",
                "reason": "A join-path operation must include the path payload.",
                "operations": [{"operation": "add_join_path"}],
            }
        )

    with pytest.raises(ValidationError, match="event_id_expression"):
        RepairPlan.model_validate(
            {
                "target_artifact": "extraction_blueprint",
                "reason": "Event ID updates must include the replacement value.",
                "operations": [
                    {
                        "operation": "update_event_id_expression",
                        "event_type": "Shipment Delivered",
                    }
                ],
            }
        )


def test_blueprint_operations_require_blueprint_target_artifact() -> None:
    with pytest.raises(ValidationError, match="extraction_blueprint"):
        RepairPlan.model_validate(
            {
                "target_artifact": "sql_generation_result",
                "reason": "Blueprint operations cannot target SQL artifacts.",
                "operations": [
                    {
                        "operation": "add_assumption",
                        "assumption": "Shipment delivery is optional.",
                    }
                ],
            }
        )


def test_validation_issue_exposes_structured_repair_routing_fields() -> None:
    issue = ValidationIssue(
        issue_id="blueprint-invalid-event-object-column-shipment-customer",
        category="blueprint_consistency_validation",
        severity="blocking",
        message="Shipment Delivered to Customer references an invalid column.",
        affected_mapping_ids=["e2o:Shipment Delivered:Customer"],
        affected_object_types=["Customer"],
    )

    assert issue.blocking is True
    assert issue.stage == "agent3_blueprint"
    assert issue.code == issue.issue_id
    assert issue.affected_artifact == "extraction_blueprint"
    assert issue.affected_mapping_ids == ["e2o:Shipment Delivered:Customer"]
    assert issue.affected_object_types == ["Customer"]
    assert issue.suggested_repair_target == "agent3_blueprint"
