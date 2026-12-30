"""Deterministically generate the pilot O2C dataset and reference facts."""

from __future__ import annotations

import csv
import hashlib
import json
import sqlite3
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml

from experiments.benchmarks.pilot_order_to_cash.reference_builder import (
    build_reference_ocel,
    pm4py_conformance,
)

SEED = 20260818
GENERATOR_VERSION = "1.0.0"
SCHEMA_VERSION = "1.0.0"
BENCHMARK_ROOT = Path(__file__).resolve().parent
REPO_ROOT = BENCHMARK_ROOT.parents[2]
DATASET_ROOT = REPO_ROOT / "datasets" / "pilot_order_to_cash"
EXPECTED_SOURCE_COUNTS = {
    "customers": 6,
    "orders": 10,
    "order_items": 20,
    "shipments": 13,
    "invoices": 10,
    "payments": 12,
    "website_sessions": 8,
}
EXPECTED_FACT_COUNTS = {
    "objects": 71,
    "events": 101,
    "e2o": 216,
    "o2o": 65,
    "object_attributes": 178,
    "event_attributes": 45,
}
FACT_FIELDS = {
    "objects": ["object_id", "object_type"],
    "events": ["event_id", "event_type", "timestamp"],
    "e2o": ["event_id", "object_id", "qualifier"],
    "o2o": ["source_object_id", "target_object_id", "qualifier"],
    "event_attributes": [
        "event_id",
        "event_type",
        "attribute_name",
        "attribute_value",
    ],
    "object_attributes": [
        "object_id",
        "object_type",
        "attribute_name",
        "attribute_value",
    ],
}
PROVENANCE_FIELDS = [
    "fact_category",
    "fact_id",
    "source_table",
    "source_primary_key",
    "source_column_or_expression",
    "join_path",
    "target_type",
    "target_id",
    "qualifier",
    "generator_version",
    "scenario_version",
]


def generate(
    *,
    benchmark_root: Path = BENCHMARK_ROOT,
    dataset_root: Path = DATASET_ROOT,
    scenario_path: Path | None = None,
) -> dict[str, Any]:
    """Generate all material artifacts from the reviewed scenario."""

    scenario_path = scenario_path or benchmark_root / "scenario.yaml"
    scenario = yaml.safe_load(scenario_path.read_text(encoding="utf-8"))
    _validate_scenario(scenario)
    _write_schema_descriptions(
        dataset_root / "dataset.yaml",
        benchmark_root / "schema_descriptions.yaml",
    )
    source_rows = _source_rows(scenario)
    facts, provenance = _reference_facts(scenario, source_rows)
    _validate_fact_counts(facts)

    dataset_root.mkdir(parents=True, exist_ok=True)
    facts_dir = benchmark_root / "reference" / "facts"
    facts_dir.mkdir(parents=True, exist_ok=True)
    ocel_dir = benchmark_root / "reference" / "ocel"
    ocel_dir.mkdir(parents=True, exist_ok=True)

    source_path = dataset_root / "source.sqlite"
    _write_source_database(source_path, source_rows)
    for category, rows in facts.items():
        _write_csv(facts_dir / f"{category}.csv", FACT_FIELDS[category], rows)

    blueprint_path = benchmark_root / "reference" / "blueprint.json"
    provenance.extend(
        _blueprint_provenance(
            blueprint_path,
            scenario_version=scenario["scenario_version"],
        )
    )
    _write_csv(
        benchmark_root / "reference" / "provenance.csv",
        PROVENANCE_FIELDS,
        provenance,
    )

    reference_ocel = build_reference_ocel(
        facts_dir,
        ocel_dir / "reference_ocel.sqlite",
    )
    conformance = pm4py_conformance(reference_ocel)
    if not conformance["passed"]:
        raise ValueError(
            "Independent OCEL conformance failed: "
            f"{conformance['relational_constraints_unsatisfied']}"
        )

    manifest = _manifest(
        benchmark_root=benchmark_root,
        dataset_root=dataset_root,
        scenario=scenario,
        source_path=source_path,
        conformance=conformance,
    )
    _write_json(benchmark_root / "manifest.json", manifest)
    return manifest


def _validate_scenario(scenario: dict[str, Any]) -> None:
    if scenario.get("seed") != SEED:
        raise ValueError(f"Scenario seed must be {SEED}.")
    if scenario.get("specification_version") != "1.0-rc1":
        raise ValueError("This generator requires specification 1.0-rc1.")
    if scenario["process"].get("payment_received_customer_qualifier") != "customer":
        raise ValueError(
            "Payment Received must qualify its participating Customer as customer."
        )
    counts = Counter(order["variant"] for order in scenario["orders"])
    if dict(counts) != scenario["process"]["variants"]:
        raise ValueError("Order variant distribution does not match the scenario.")
    if len(scenario["customers"]) != EXPECTED_SOURCE_COUNTS["customers"]:
        raise ValueError("Scenario must contain exactly six customers.")
    if len(scenario["orders"]) != EXPECTED_SOURCE_COUNTS["orders"]:
        raise ValueError("Scenario must contain exactly ten orders.")

    identifiers: list[str] = []
    for customer in scenario["customers"]:
        identifiers.append(customer["customer_id"])
    for order in scenario["orders"]:
        identifiers.append(order["order_id"])
        identifiers.extend(item["order_item_id"] for item in order["items"])
        identifiers.extend(
            shipment["shipment_id"] for shipment in order["shipments"]
        )
        identifiers.append(order["invoice"]["invoice_id"])
        identifiers.extend(payment["payment_id"] for payment in order["payments"])
        total = sum(
            Decimal(item["unit_price"]) * int(item["quantity"])
            for item in order["items"]
        )
        paid = sum(Decimal(payment["amount"]) for payment in order["payments"])
        shipped = sum(
            int(shipment["shipped_quantity"])
            for shipment in order["shipments"]
        )
        quantity = sum(int(item["quantity"]) for item in order["items"])
        if total != paid:
            raise ValueError(f"Payment total mismatch for {order['order_id']}.")
        if shipped != quantity:
            raise ValueError(f"Shipment quantity mismatch for {order['order_id']}.")
    identifiers.extend(
        session["session_id"] for session in scenario["website_sessions"]
    )
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Scenario identifiers must be globally unique.")


def _source_rows(scenario: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    rows: dict[str, list[dict[str, Any]]] = {
        "customers": [dict(row) for row in scenario["customers"]],
        "orders": [],
        "order_items": [],
        "shipments": [],
        "invoices": [],
        "payments": [],
        "website_sessions": [dict(row) for row in scenario["website_sessions"]],
    }
    for order in scenario["orders"]:
        total = sum(
            Decimal(item["unit_price"]) * int(item["quantity"])
            for item in order["items"]
        )
        rows["orders"].append(
            {
                "order_id": order["order_id"],
                "customer_id": order["customer_id"],
                "created_at": order["created_at"],
                "confirmed_at": order["confirmed_at"],
                "confirmed_by": order["confirmed_by"],
                "sales_channel": order["sales_channel"],
                "currency": scenario["currency"],
                "total_amount": _money(total),
            }
        )
        rows["order_items"].extend(
            {**item, "order_id": order["order_id"]} for item in order["items"]
        )
        rows["shipments"].extend(
            {**shipment, "order_id": order["order_id"]}
            for shipment in order["shipments"]
        )
        rows["invoices"].append(
            {
                **order["invoice"],
                "order_id": order["order_id"],
                "total_amount": _money(total),
            }
        )
        rows["payments"].extend(
            {**payment, "invoice_id": order["invoice"]["invoice_id"]}
            for payment in order["payments"]
        )
    actual_counts = {table: len(table_rows) for table, table_rows in rows.items()}
    if actual_counts != EXPECTED_SOURCE_COUNTS:
        raise ValueError(f"Unexpected source row counts: {actual_counts}")
    return rows


def _reference_facts(
    scenario: dict[str, Any],
    source_rows: dict[str, list[dict[str, Any]]],
) -> tuple[dict[str, list[dict[str, str]]], list[dict[str, str]]]:
    facts = {category: [] for category in FACT_FIELDS}
    provenance: list[dict[str, str]] = []
    object_types_by_id: dict[str, str] = {}
    scenario_version = scenario["scenario_version"]
    customers = {row["customer_id"]: row for row in source_rows["customers"]}

    def add_fact(
        category: str,
        fact: dict[str, Any],
        *,
        source_table: str,
        source_pk: str,
        source_expression: str,
        join_path: str = "",
        target_type: str = "",
        target_id: str = "",
        qualifier: str = "",
    ) -> None:
        normalized = {key: str(value) for key, value in fact.items()}
        facts[category].append(normalized)
        fact_id = "|".join(normalized[field] for field in FACT_FIELDS[category])
        provenance.append(
            {
                "fact_category": category,
                "fact_id": fact_id,
                "source_table": source_table,
                "source_primary_key": source_pk,
                "source_column_or_expression": source_expression,
                "join_path": join_path,
                "target_type": target_type,
                "target_id": target_id,
                "qualifier": qualifier,
                "generator_version": GENERATOR_VERSION,
                "scenario_version": scenario_version,
            }
        )

    def add_object(
        object_id: str,
        object_type: str,
        source_table: str,
        attributes: dict[str, Any],
    ) -> None:
        object_types_by_id[object_id] = object_type
        add_fact(
            "objects",
            {"object_id": object_id, "object_type": object_type},
            source_table=source_table,
            source_pk=object_id,
            source_expression=f"{source_table}.{_pk_column(source_table)}",
            target_type=object_type,
            target_id=object_id,
        )
        for name, value in attributes.items():
            add_fact(
                "object_attributes",
                {
                    "object_id": object_id,
                    "object_type": object_type,
                    "attribute_name": name,
                    "attribute_value": value,
                },
                source_table=source_table,
                source_pk=object_id,
                source_expression=f"{source_table}.{name}",
                target_type=object_type,
                target_id=object_id,
            )

    def add_event(
        event_id: str,
        event_type: str,
        timestamp: str,
        source_table: str,
        source_pk: str,
        timestamp_column: str,
        attributes: dict[str, Any] | None = None,
    ) -> None:
        add_fact(
            "events",
            {
                "event_id": event_id,
                "event_type": event_type,
                "timestamp": timestamp,
            },
            source_table=source_table,
            source_pk=source_pk,
            source_expression=(
                f"event_id={event_id}; timestamp={source_table}.{timestamp_column}"
            ),
            target_type=event_type,
            target_id=event_id,
        )
        for name, value in (attributes or {}).items():
            add_fact(
                "event_attributes",
                {
                    "event_id": event_id,
                    "event_type": event_type,
                    "attribute_name": name,
                    "attribute_value": value,
                },
                source_table=source_table,
                source_pk=source_pk,
                source_expression=f"{source_table}.{name}",
                target_type=event_type,
                target_id=event_id,
            )

    def add_e2o(
        event_id: str,
        object_id: str,
        qualifier: str,
        source_table: str,
        source_pk: str,
        expression: str,
        join_path: str = "",
    ) -> None:
        add_fact(
            "e2o",
            {
                "event_id": event_id,
                "object_id": object_id,
                "qualifier": qualifier,
            },
            source_table=source_table,
            source_pk=source_pk,
            source_expression=expression,
            join_path=join_path,
            target_type=object_types_by_id[object_id],
            target_id=object_id,
            qualifier=qualifier,
        )

    def add_o2o(
        source_id: str,
        target_id: str,
        qualifier: str,
        source_table: str,
        source_pk: str,
        expression: str,
        join_path: str,
    ) -> None:
        add_fact(
            "o2o",
            {
                "source_object_id": source_id,
                "target_object_id": target_id,
                "qualifier": qualifier,
            },
            source_table=source_table,
            source_pk=source_pk,
            source_expression=expression,
            join_path=join_path,
            target_type=object_types_by_id[target_id],
            target_id=target_id,
            qualifier=qualifier,
        )

    for customer in source_rows["customers"]:
        add_object(
            customer["customer_id"],
            "Customer",
            "customers",
            {name: customer[name] for name in ("name", "country", "segment")},
        )

    for order in scenario["orders"]:
        order_row = next(
            row for row in source_rows["orders"] if row["order_id"] == order["order_id"]
        )
        customer = customers[order["customer_id"]]
        order_id = order["order_id"]
        add_object(
            order_id,
            "Order",
            "orders",
            {
                "sales_channel": order_row["sales_channel"],
                "currency": order_row["currency"],
                "total_amount": order_row["total_amount"],
            },
        )
        created_id = f"order:{order_id}:created"
        confirmed_id = f"order:{order_id}:confirmed"
        add_event(
            created_id,
            "Order Created",
            order["created_at"],
            "orders",
            order_id,
            "created_at",
        )
        add_event(
            confirmed_id,
            "Order Confirmed",
            order["confirmed_at"],
            "orders",
            order_id,
            "confirmed_at",
            {"confirmed_by": order["confirmed_by"]},
        )
        add_e2o(
            created_id,
            customer["customer_id"],
            "customer",
            "orders",
            order_id,
            "orders.customer_id -> customers.customer_id",
            "orders_to_customers",
        )
        add_e2o(
            created_id,
            order_id,
            "order",
            "orders",
            order_id,
            "orders.order_id",
        )
        add_e2o(
            confirmed_id,
            order_id,
            "order",
            "orders",
            order_id,
            "orders.order_id",
        )
        add_o2o(
            customer["customer_id"],
            order_id,
            "places",
            "orders",
            order_id,
            "orders.customer_id -> orders.order_id",
            "customers_to_orders",
        )

        for item in order["items"]:
            item_id = item["order_item_id"]
            add_object(
                item_id,
                "OrderItem",
                "order_items",
                {
                    "product_name": item["product_name"],
                    "quantity": item["quantity"],
                    "unit_price": item["unit_price"],
                },
            )
            event_id = f"order_item:{item_id}:added"
            add_event(
                event_id,
                "Item Added",
                item["added_at"],
                "order_items",
                item_id,
                "added_at",
            )
            add_e2o(
                event_id,
                order_id,
                "order",
                "order_items",
                item_id,
                "order_items.order_id",
            )
            add_e2o(
                event_id,
                item_id,
                "order item",
                "order_items",
                item_id,
                "order_items.order_item_id",
            )
            add_o2o(
                order_id,
                item_id,
                "contains",
                "order_items",
                item_id,
                "order_items.order_id -> order_items.order_item_id",
                "orders_to_order_items",
            )

        invoice = order["invoice"]
        invoice_id = invoice["invoice_id"]
        add_object(
            invoice_id,
            "Invoice",
            "invoices",
            {
                "total_amount": order_row["total_amount"],
                "due_date": invoice["due_date"],
            },
        )
        invoice_event_id = f"invoice:{invoice_id}:issued"
        add_event(
            invoice_event_id,
            "Invoice Issued",
            invoice["issued_at"],
            "invoices",
            invoice_id,
            "issued_at",
            {"issued_by": invoice["issued_by"]},
        )
        add_e2o(
            invoice_event_id,
            order_id,
            "order",
            "invoices",
            invoice_id,
            "invoices.order_id",
        )
        add_e2o(
            invoice_event_id,
            invoice_id,
            "invoice",
            "invoices",
            invoice_id,
            "invoices.invoice_id",
        )
        add_o2o(
            order_id,
            invoice_id,
            "billed by",
            "invoices",
            invoice_id,
            "invoices.order_id -> invoices.invoice_id",
            "orders_to_invoices",
        )

        for shipment in order["shipments"]:
            shipment_id = shipment["shipment_id"]
            add_object(
                shipment_id,
                "Shipment",
                "shipments",
                {
                    "carrier": shipment["carrier"],
                    "shipped_quantity": shipment["shipped_quantity"],
                },
            )
            shipment_events = [
                ("created", "Shipment Created", "created_at", None),
                (
                    "dispatched",
                    "Shipment Dispatched",
                    "dispatched_at",
                    {"dispatch_warehouse": shipment["dispatch_warehouse"]},
                ),
                ("delivered", "Shipment Delivered", "delivered_at", None),
            ]
            for suffix, event_type, timestamp_column, attributes in shipment_events:
                event_id = f"shipment:{shipment_id}:{suffix}"
                add_event(
                    event_id,
                    event_type,
                    shipment[timestamp_column],
                    "shipments",
                    shipment_id,
                    timestamp_column,
                    attributes,
                )
                add_e2o(
                    event_id,
                    order_id,
                    "order",
                    "shipments",
                    shipment_id,
                    "shipments.order_id",
                )
                add_e2o(
                    event_id,
                    shipment_id,
                    "shipment",
                    "shipments",
                    shipment_id,
                    "shipments.shipment_id",
                )
            add_o2o(
                order_id,
                shipment_id,
                "fulfilled by",
                "shipments",
                shipment_id,
                "shipments.order_id -> shipments.shipment_id",
                "orders_to_shipments",
            )

        for payment in order["payments"]:
            payment_id = payment["payment_id"]
            add_object(
                payment_id,
                "Payment",
                "payments",
                {
                    "amount": payment["amount"],
                    "payment_method": payment["payment_method"],
                },
            )
            event_id = f"payment:{payment_id}:received"
            add_event(
                event_id,
                "Payment Received",
                payment["received_at"],
                "payments",
                payment_id,
                "received_at",
                {"received_via": payment["received_via"]},
            )
            add_e2o(
                event_id,
                customer["customer_id"],
                scenario["process"]["payment_received_customer_qualifier"],
                "payments",
                payment_id,
                "payments.invoice_id -> invoices.order_id -> orders.customer_id",
                "payments_to_invoices_orders_customers",
            )
            add_e2o(
                event_id,
                order_id,
                "order",
                "payments",
                payment_id,
                "payments.invoice_id -> invoices.order_id",
                "payments_to_invoices_orders",
            )
            add_e2o(
                event_id,
                invoice_id,
                "invoice",
                "payments",
                payment_id,
                "payments.invoice_id",
            )
            add_e2o(
                event_id,
                payment_id,
                "payment",
                "payments",
                payment_id,
                "payments.payment_id",
            )
            add_o2o(
                invoice_id,
                payment_id,
                "settled by",
                "payments",
                payment_id,
                "payments.invoice_id -> payments.payment_id",
                "invoices_to_payments",
            )

    for rows in facts.values():
        rows.sort(key=lambda row: tuple(row[field] for field in sorted(row)))
    provenance.sort(key=lambda row: (row["fact_category"], row["fact_id"]))
    return facts, provenance


def _write_source_database(
    path: Path, source_rows: dict[str, list[dict[str, Any]]]
) -> None:
    if path.exists():
        path.unlink()
    with sqlite3.connect(path) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.executescript(
            """
            CREATE TABLE customers (
                customer_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                country TEXT NOT NULL,
                segment TEXT NOT NULL
            );
            CREATE TABLE orders (
                order_id TEXT PRIMARY KEY,
                customer_id TEXT NOT NULL REFERENCES customers(customer_id),
                created_at TIMESTAMP NOT NULL,
                confirmed_at TIMESTAMP NOT NULL,
                confirmed_by TEXT NOT NULL,
                sales_channel TEXT NOT NULL,
                currency TEXT NOT NULL CHECK (currency = 'EUR'),
                total_amount DECIMAL(12,2) NOT NULL CHECK (total_amount > 0)
            );
            CREATE TABLE order_items (
                order_item_id TEXT PRIMARY KEY,
                order_id TEXT NOT NULL REFERENCES orders(order_id),
                added_at TIMESTAMP NOT NULL,
                product_name TEXT NOT NULL,
                quantity INTEGER NOT NULL CHECK (quantity > 0),
                unit_price DECIMAL(12,2) NOT NULL CHECK (unit_price > 0)
            );
            CREATE TABLE shipments (
                shipment_id TEXT PRIMARY KEY,
                order_id TEXT NOT NULL REFERENCES orders(order_id),
                created_at TIMESTAMP NOT NULL,
                dispatched_at TIMESTAMP NOT NULL,
                delivered_at TIMESTAMP NOT NULL,
                carrier TEXT NOT NULL,
                shipped_quantity INTEGER NOT NULL CHECK (shipped_quantity > 0),
                dispatch_warehouse TEXT NOT NULL
            );
            CREATE TABLE invoices (
                invoice_id TEXT PRIMARY KEY,
                order_id TEXT NOT NULL UNIQUE REFERENCES orders(order_id),
                issued_at TIMESTAMP NOT NULL,
                issued_by TEXT NOT NULL,
                total_amount DECIMAL(12,2) NOT NULL CHECK (total_amount > 0),
                due_date DATE NOT NULL
            );
            CREATE TABLE payments (
                payment_id TEXT PRIMARY KEY,
                invoice_id TEXT NOT NULL REFERENCES invoices(invoice_id),
                received_at TIMESTAMP NOT NULL,
                amount DECIMAL(12,2) NOT NULL CHECK (amount > 0),
                payment_method TEXT NOT NULL,
                received_via TEXT NOT NULL
            );
            CREATE TABLE website_sessions (
                session_id TEXT PRIMARY KEY,
                customer_id TEXT NOT NULL REFERENCES customers(customer_id),
                started_at TIMESTAMP NOT NULL,
                ended_at TIMESTAMP NOT NULL,
                device_type TEXT NOT NULL,
                campaign_source TEXT NOT NULL
            );
            """
        )
        for table, rows in source_rows.items():
            columns = list(rows[0])
            placeholders = ", ".join("?" for _ in columns)
            connection.executemany(
                f"INSERT INTO {_quote(table)} "
                f"({', '.join(_quote(column) for column in columns)}) "
                f"VALUES ({placeholders})",
                [[row[column] for column in columns] for row in rows],
            )
        violations = connection.execute("PRAGMA foreign_key_check").fetchall()
        if violations:
            raise ValueError(f"Generated database violates foreign keys: {violations}")
        connection.execute("PRAGMA optimize")


def _blueprint_provenance(
    blueprint_path: Path, *, scenario_version: str
) -> list[dict[str, str]]:
    blueprint = json.loads(blueprint_path.read_text(encoding="utf-8"))
    records = []
    categories = (
        "object_mappings",
        "event_mappings",
        "event_to_object_mappings",
        "object_to_object_mappings",
        "attribute_mappings",
        "join_paths",
    )
    target_type_fields = {
        "object_mappings": "object_type",
        "event_mappings": "event_type",
        "event_to_object_mappings": "object_type",
        "object_to_object_mappings": "target_object_type",
        "attribute_mappings": "target_type",
        "join_paths": None,
    }
    for category in categories:
        for index, mapping in enumerate(blueprint[category], start=1):
            target_type_field = target_type_fields[category]
            records.append(
                {
                    "fact_category": f"blueprint_{category}",
                    "fact_id": f"{category}:{index:02d}",
                    "source_table": str(
                        mapping.get("source_table", mapping.get("base_table", ""))
                    ),
                    "source_primary_key": "",
                    "source_column_or_expression": json.dumps(
                        mapping, sort_keys=True, separators=(",", ":")
                    ),
                    "join_path": str(mapping.get("join_path", "")),
                    "target_type": (
                        str(mapping.get(target_type_field, ""))
                        if target_type_field is not None
                        else ""
                    ),
                    "target_id": "",
                    "qualifier": str(mapping.get("qualifier", "")),
                    "generator_version": GENERATOR_VERSION,
                    "scenario_version": scenario_version,
                }
            )
    return records


def _manifest(
    *,
    benchmark_root: Path,
    dataset_root: Path,
    scenario: dict[str, Any],
    source_path: Path,
    conformance: dict[str, Any],
) -> dict[str, Any]:
    artifact_paths = [
        benchmark_root / "generator.py",
        benchmark_root / "reference_builder.py",
        benchmark_root / "scenario.yaml",
        benchmark_root / "schema_descriptions.yaml",
        benchmark_root / "pilot_order_to_cash_spec.md",
        benchmark_root / "reference" / "process.json",
        benchmark_root / "reference" / "blueprint.json",
        benchmark_root / "reference" / "provenance.csv",
        benchmark_root / "reference" / "accepted_alternatives.yaml",
        *[
            benchmark_root / "reference" / "facts" / f"{category}.csv"
            for category in FACT_FIELDS
        ],
        benchmark_root / "reference" / "ocel" / "reference_ocel.sqlite",
    ]
    checksums = {
        path.relative_to(benchmark_root).as_posix(): _sha256_file(path)
        for path in artifact_paths
    }
    checksums["runtime_dataset/source.sqlite"] = _sha256_file(source_path)
    checksums["runtime_dataset/dataset.yaml"] = _sha256_file(
        dataset_root / "dataset.yaml"
    )
    return {
        "specification_id": scenario["specification_id"],
        "specification_version": scenario["specification_version"],
        "scenario_version": scenario["scenario_version"],
        "generator_version": GENERATOR_VERSION,
        "seed": SEED,
        "schema_version": SCHEMA_VERSION,
        "blueprint_contract_version": "typed-extraction-blueprint-v1",
        "database_content_checksum": _database_content_checksum(source_path),
        "artifact_checksums": checksums,
        "source_row_counts": EXPECTED_SOURCE_COUNTS,
        "expected_fact_counts": EXPECTED_FACT_COUNTS,
        "reference_review_state": "pending_human_semantic_review",
        "release_state": "development_pilot_not_frozen",
        "independent_importer": {
            "library": conformance["library"],
            "version": conformance["version"],
            "function": conformance["function"],
        },
        "conformance": conformance,
    }


def _database_content_checksum(path: Path) -> str:
    decimal_columns = {
        ("orders", "total_amount"),
        ("order_items", "unit_price"),
        ("invoices", "total_amount"),
        ("payments", "amount"),
    }
    canonical: dict[str, list[list[Any]]] = {}
    with sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True) as connection:
        for table in EXPECTED_SOURCE_COUNTS:
            columns = [
                row[1]
                for row in connection.execute(
                    f"PRAGMA table_info({_quote_literal(table)})"
                ).fetchall()
            ]
            primary_key = columns[0]
            values = connection.execute(
                f"SELECT * FROM {_quote(table)} ORDER BY {_quote(primary_key)}"
            ).fetchall()
            canonical[table] = [
                [
                    _money(Decimal(str(value)))
                    if (table, column) in decimal_columns
                    else value
                    for column, value in zip(columns, row, strict=True)
                ]
                for row in values
            ]
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(payload.encode()).hexdigest()


def _validate_fact_counts(facts: dict[str, list[dict[str, str]]]) -> None:
    actual = {category: len(rows) for category, rows in facts.items()}
    if actual != EXPECTED_FACT_COUNTS:
        raise ValueError(f"Unexpected reference fact counts: {actual}")
    event_ids = [row["event_id"] for row in facts["events"]]
    if len(event_ids) != len(set(event_ids)):
        raise ValueError("Reference event identifiers must be unique.")
    related_objects = {row["object_id"] for row in facts["e2o"]}
    object_ids = {row["object_id"] for row in facts["objects"]}
    if related_objects != object_ids:
        raise ValueError("Every reference object must participate in E2O.")


def _write_csv(
    path: Path, fieldnames: list[str], rows: list[dict[str, str]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_schema_descriptions(metadata_path: Path, output_path: Path) -> None:
    metadata = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
    payload = {
        "version": SCHEMA_VERSION,
        "source": "neutral runtime dataset metadata",
        "tables": metadata["tables"],
        "notes": [
            "Descriptions intentionally avoid OCEL roles and relevance labels.",
            (
                "Runtime metadata contains no reference paths, accepted answers, "
                "or expected counts."
            ),
        ],
    }
    output_path.write_text(
        yaml.safe_dump(payload, allow_unicode=True, sort_keys=True),
        encoding="utf-8",
    )


def _money(value: Decimal) -> str:
    return format(value.quantize(Decimal("0.01")), "f")


def _pk_column(table: str) -> str:
    return {
        "customers": "customer_id",
        "orders": "order_id",
        "order_items": "order_item_id",
        "shipments": "shipment_id",
        "invoices": "invoice_id",
        "payments": "payment_id",
        "website_sessions": "session_id",
    }[table]


def _sha256_file(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _quote(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _quote_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def main() -> None:
    manifest = generate()
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
