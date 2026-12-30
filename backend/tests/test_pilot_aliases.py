from __future__ import annotations

import copy
from typing import Any

import pytest
import yaml
from experiments.benchmarks.pilot_order_to_cash.scoring import (
    REFERENCE_ROOT,
    Canonicalizer,
    ConformanceScore,
    EvaluationMetadata,
    ExecutionScore,
    ReferenceBundle,
    score_prediction,
)

EXPECTED_ALIASES = {
    "processes": {
        "Order-to-Cash": [
            "O2C",
            "Order2Cash",
            "Order 2 Cash",
            "Sales Order to Cash",
        ],
    },
    "object_types": {
        "Customer": ["Client", "Business Customer"],
        "Order": [
            "SalesOrder",
            "Sales Order",
            "CustomerOrder",
            "Customer Order",
        ],
        "OrderItem": [
            "Order Item",
            "LineItem",
            "Line Item",
            "OrderLine",
            "Order Line",
            "SalesOrderItem",
            "Sales Order Item",
            "SalesOrderLine",
            "Sales Order Line",
        ],
        "Shipment": [
            "Delivery",
            "Delivery Object",
            "Shipping Order",
            "Consignment",
        ],
        "Invoice": [
            "SalesInvoice",
            "Sales Invoice",
            "CustomerInvoice",
            "Customer Invoice",
            "BillingDocument",
            "Billing Document",
        ],
        "Payment": [
            "IncomingPayment",
            "Incoming Payment",
            "Customer Payment",
            "Payment Transaction",
        ],
    },
    "event_types": {
        "Order Created": [
            "Create Order",
            "Order Creation",
            "Sales Order Created",
            "Create Sales Order",
            "Sales Order Creation",
            "Customer Order Created",
        ],
        "Order Confirmed": [
            "Confirm Order",
            "Order Confirmation",
            "Sales Order Confirmed",
            "Confirm Sales Order",
            "Sales Order Confirmation",
            "Customer Order Confirmed",
        ],
        "Item Added": [
            "Add Order Item",
            "Order Item Added",
            "Add Line Item",
            "Line Item Added",
            "Add Order Line",
            "Order Line Added",
            "Sales Order Item Added",
            "Sales Order Line Added",
        ],
        "Invoice Issued": [
            "Issue Invoice",
            "Invoice Issuance",
            "Sales Invoice Issued",
            "Issue Sales Invoice",
            "Customer Invoice Issued",
            "Billing Document Issued",
        ],
        "Shipment Created": [
            "Create Shipment",
            "Shipment Creation",
            "Delivery Created",
            "Create Delivery",
            "Delivery Creation",
            "Shipping Order Created",
        ],
        "Shipment Dispatched": [
            "Dispatch Shipment",
            "Shipment Dispatch",
            "Shipment Sent",
            "Send Shipment",
            "Delivery Dispatched",
            "Dispatch Delivery",
            "Delivery Sent",
        ],
        "Shipment Delivered": [
            "Deliver Shipment",
            "Shipment Delivery",
            "Shipment Delivery Completed",
            "Delivery Completed",
            "Delivery Confirmed",
            "Goods Delivered",
        ],
        "Payment Received": [
            "Receive Payment",
            "Payment Receipt",
            "Incoming Payment Received",
            "Receive Incoming Payment",
            "Customer Payment Received",
            "Payment Collected",
        ],
    },
    "qualifiers": {
        "customer": [
            "client",
            "business customer",
            "ordering customer",
            "order customer",
        ],
        "order": ["sales order", "customer order"],
        "order item": [
            "line item",
            "order line",
            "sales order item",
            "sales order line",
        ],
        "shipment": ["delivery", "shipping order", "consignment"],
        "invoice": ["sales invoice", "customer invoice", "billing document"],
        "payment": [
            "incoming payment",
            "customer payment",
            "payment transaction",
        ],
        "places": ["submits", "places order", "submits order"],
        "contains": [
            "includes",
            "comprises",
            "contains item",
            "contains line item",
        ],
        "fulfilled by": [
            "fulfilled through",
            "fulfilled via",
            "shipped in",
            "delivered through",
        ],
        "billed by": ["invoiced by", "billed through", "invoiced through"],
        "settled by": ["paid by", "settled through", "paid through"],
    },
}

ALIAS_CASES = [
    (category, canonical, alias)
    for category, mappings in EXPECTED_ALIASES.items()
    for canonical, aliases in mappings.items()
    for alias in aliases
]

REJECTED_ALIASES = [
    ("qualifiers", "payer", "customer"),
    ("object_types", "Purchase Order", "Order"),
    ("object_types", "Supplier", "Customer"),
    ("event_types", "Invoice Created", "Invoice Issued"),
    ("event_types", "Invoice Paid", "Payment Received"),
    ("event_types", "Payment Completed", "Payment Received"),
    ("event_types", "Shipment Completed", "Shipment Delivered"),
    ("event_types", "Goods Issue", "Shipment Dispatched"),
    ("qualifiers", "related to", "customer"),
]


@pytest.fixture(scope="module")
def reference() -> ReferenceBundle:
    return ReferenceBundle.load()


def _metadata(reference: ReferenceBundle) -> EvaluationMetadata:
    manifest = reference.manifest
    return EvaluationMetadata(
        evaluation_id="alias-test",
        run_id="alias-test-r01",
        condition="offline-test",
        repetition=1,
        dataset_id="pilot_order_to_cash",
        dataset_version=manifest["scenario_version"],
        reference_version=manifest["specification_version"],
        reference_review_state=manifest["reference_review_state"],
        scorer_version="1.0.0-rc1",
        seed=manifest["seed"],
    )


def _score(
    reference: ReferenceBundle,
    *,
    process: dict[str, Any] | None = None,
    blueprint: dict[str, Any] | None = None,
    facts: dict[str, list[dict[str, str]]] | None = None,
):
    return score_prediction(
        reference=reference,
        metadata=_metadata(reference),
        process_payload=(
            reference.process.model_dump(mode="json") if process is None else process
        ),
        blueprint_payload=(
            reference.blueprint.model_dump(mode="json")
            if blueprint is None
            else blueprint
        ),
        facts=copy.deepcopy(reference.facts) if facts is None else facts,
        sql_execution=ExecutionScore(available=True, success=True),
        conformance=ConformanceScore(available=True, checked=True, passed=True),
    )


def _first_aliases(category: str) -> dict[str, str]:
    return {
        canonical: aliases[0]
        for canonical, aliases in EXPECTED_ALIASES[category].items()
    }


def test_frozen_alias_file_contains_exactly_the_reviewed_aliases() -> None:
    alternatives = yaml.safe_load(
        (REFERENCE_ROOT / "accepted_alternatives.yaml").read_text(encoding="utf-8")
    )

    assert alternatives["version"] == "1.0-rc1"
    assert alternatives["frozen_before_experiment"] is True
    assert alternatives["aliases"] == EXPECTED_ALIASES


@pytest.mark.parametrize(
    ("category", "canonical", "alias"),
    ALIAS_CASES,
    ids=[f"{category}:{alias}" for category, _, alias in ALIAS_CASES],
)
def test_every_reviewed_alias_normalizes_to_its_canonical_name(
    reference: ReferenceBundle,
    category: str,
    canonical: str,
    alias: str,
) -> None:
    canonicalizer = reference.canonicalizer

    assert canonicalizer.name(alias, category) == canonicalizer.name(
        canonical, category
    )
    assert canonicalizer.name(alias.swapcase(), category) == canonicalizer.name(
        canonical, category
    )


@pytest.mark.parametrize(
    ("category", "variant", "canonical"),
    [
        ("processes", "  ORDER___2---CASH  ", "Order-to-Cash"),
        ("object_types", "  ORDER___ITEM  ", "OrderItem"),
        ("object_types", "SALES---ORDER", "Order"),
        ("event_types", "PAYMENT___RECEIPT", "Payment Received"),
        ("qualifiers", "  BILLING---DOCUMENT  ", "invoice"),
    ],
)
def test_format_normalization_precedes_category_alias_lookup(
    reference: ReferenceBundle,
    category: str,
    variant: str,
    canonical: str,
) -> None:
    assert reference.canonicalizer.name(
        variant, category
    ) == reference.canonicalizer.name(canonical, category)


def test_camel_case_and_separated_order_item_are_equivalent(
    reference: ReferenceBundle,
) -> None:
    canonicalizer = reference.canonicalizer

    assert canonicalizer.name("OrderItem", "object_types") == canonicalizer.name(
        "Order Item", "object_types"
    )


@pytest.mark.parametrize(
    ("alias", "wrong_category", "canonical"),
    [
        ("SalesOrder", "event_types", "Order"),
        ("Order Creation", "qualifiers", "Order Created"),
        ("ordering customer", "object_types", "customer"),
    ],
)
def test_alias_categories_do_not_leak(
    reference: ReferenceBundle,
    alias: str,
    wrong_category: str,
    canonical: str,
) -> None:
    canonicalizer = reference.canonicalizer

    assert canonicalizer.name(alias, wrong_category) != Canonicalizer._basic_name(
        canonical
    )


def test_alias_configuration_has_no_within_category_collisions() -> None:
    for category, mappings in EXPECTED_ALIASES.items():
        owners: dict[str, str] = {}
        for canonical, aliases in mappings.items():
            for candidate in (canonical, *aliases):
                normalized = Canonicalizer._basic_name(candidate)
                assert owners.get(normalized, canonical) == canonical, (
                    category,
                    candidate,
                    owners.get(normalized),
                    canonical,
                )
                owners[normalized] = canonical


def test_canonicalizer_rejects_collisions_and_unknown_categories() -> None:
    with pytest.raises(ValueError, match="Alias collision"):
        Canonicalizer(
            {
                "aliases": {
                    "object_types": {
                        "Customer": ["shared"],
                        "Order": [" Shared "],
                    }
                }
            }
        )
    with pytest.raises(ValueError, match="Unsupported alias categories"):
        Canonicalizer({"aliases": {"tables": {"orders": ["sales_orders"]}}})


def test_identifiers_remain_trimmed_but_case_sensitive(
    reference: ReferenceBundle,
) -> None:
    canonicalizer = reference.canonicalizer

    assert canonicalizer.identifier(" C001 ") == "C001"
    assert canonicalizer.identifier("c001") == "c001"
    assert canonicalizer.identifier("C001") != canonicalizer.identifier("c001")
    assert canonicalizer.name("SalesOrder", "tables") == "salesorder"
    assert canonicalizer.expression("SalesOrder") == "salesorder"


def test_full_alias_only_blueprint_reaches_perfect_scores(
    reference: ReferenceBundle,
) -> None:
    object_aliases = _first_aliases("object_types")
    event_aliases = _first_aliases("event_types")
    qualifier_aliases = _first_aliases("qualifiers")
    process = reference.process.model_dump(mode="json")
    process_alias = _first_aliases("processes")[process["selected_process_name"]]
    process["selected_process_name"] = process_alias
    process["selected_candidate"]["name"] = process_alias
    blueprint = reference.blueprint.model_dump(mode="json")
    for mapping in blueprint["object_mappings"]:
        mapping["object_type"] = object_aliases[mapping["object_type"]]
        mapping["expected_lifecycle_coverage"] = [
            event_aliases[event] for event in mapping["expected_lifecycle_coverage"]
        ]
    for mapping in blueprint["event_mappings"]:
        mapping["event_type"] = event_aliases[mapping["event_type"]]
        mapping["activity_label"] = event_aliases[mapping["activity_label"]]
    for mapping in blueprint["event_to_object_mappings"]:
        mapping["event_type"] = event_aliases[mapping["event_type"]]
        mapping["object_type"] = object_aliases[mapping["object_type"]]
        mapping["qualifier"] = qualifier_aliases[mapping["qualifier"]]
    for mapping in blueprint["object_to_object_mappings"]:
        mapping["source_object_type"] = object_aliases[mapping["source_object_type"]]
        mapping["target_object_type"] = object_aliases[mapping["target_object_type"]]
        mapping["qualifier"] = qualifier_aliases[mapping["qualifier"]]
    for mapping in blueprint["attribute_mappings"]:
        aliases = (
            object_aliases if mapping["target_scope"] == "object" else event_aliases
        )
        mapping["target_type"] = aliases[mapping["target_type"]]

    result = _score(reference, process=process, blueprint=blueprint)

    assert result.process_selection.exact_match
    assert result.blueprint_aggregate.exact_match
    assert result.blueprint_aggregate.macro_f1 == 1.0
    assert result.blueprint_aggregate.micro.f1 == 1.0


def test_full_alias_only_fact_set_reaches_perfect_scores(
    reference: ReferenceBundle,
) -> None:
    object_aliases = _first_aliases("object_types")
    event_aliases = _first_aliases("event_types")
    qualifier_aliases = _first_aliases("qualifiers")
    facts = copy.deepcopy(reference.facts)
    for row in facts["objects"] + facts["object_attributes"]:
        row["object_type"] = object_aliases[row["object_type"]]
    for row in facts["events"] + facts["event_attributes"]:
        row["event_type"] = event_aliases[row["event_type"]]
    for row in facts["e2o"] + facts["o2o"]:
        row["qualifier"] = qualifier_aliases[row["qualifier"]]

    result = _score(reference, facts=facts)

    assert result.extracted_fact_aggregate.exact_match
    assert result.extracted_fact_aggregate.macro_f1 == 1.0
    assert result.extracted_fact_aggregate.micro.f1 == 1.0


@pytest.mark.parametrize(
    ("category", "rejected", "canonical"),
    REJECTED_ALIASES,
    ids=[rejected for _, rejected, _ in REJECTED_ALIASES],
)
def test_semantically_distinct_terms_are_not_accepted_aliases(
    reference: ReferenceBundle,
    category: str,
    rejected: str,
    canonical: str,
) -> None:
    canonicalizer = reference.canonicalizer

    assert canonicalizer.name(rejected, category) != canonicalizer.name(
        canonical, category
    )


def test_website_session_is_not_a_relevant_object_type_alias(
    reference: ReferenceBundle,
) -> None:
    canonicalizer = reference.canonicalizer
    relevant = {
        canonicalizer.name(canonical, "object_types")
        for canonical in EXPECTED_ALIASES["object_types"]
    }

    assert canonicalizer.name("WebsiteSession", "object_types") not in relevant


def test_rejected_payer_qualifier_remains_a_false_positive_and_negative(
    reference: ReferenceBundle,
) -> None:
    blueprint = reference.blueprint.model_dump(mode="json")
    mapping = next(
        item
        for item in blueprint["event_to_object_mappings"]
        if item["qualifier"] == "customer"
    )
    mapping["qualifier"] = "payer"

    score = _score(reference, blueprint=blueprint).blueprint_components[
        "event_to_object_mappings"
    ]

    assert score.false_positives == 1
    assert score.false_negatives == 1
