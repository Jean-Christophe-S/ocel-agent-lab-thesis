from __future__ import annotations

import ast
import csv
import json
import shutil
import sqlite3
from collections import Counter
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

import yaml
from experiments.benchmarks.pilot_order_to_cash.generator import (
    BENCHMARK_ROOT,
    EXPECTED_FACT_COUNTS,
    EXPECTED_SOURCE_COUNTS,
    generate,
)
from experiments.benchmarks.pilot_order_to_cash.reference_builder import (
    import_facts_with_pm4py,
    load_facts,
    pm4py_conformance,
)

from app.agents.sql_generation import SQLGenerationAgent
from app.datasets.manager import DatasetManager
from app.domain.models import ExtractionBlueprint, ProcessSelection
from app.validation import SQLExecutionTool
from app.workflow.runner import WorkflowRunner
from app.workflow.schemas import WorkflowRunRequest

DATASET_ID = "pilot_order_to_cash"
REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = REPO_ROOT / "datasets" / DATASET_ID
FACTS_DIR = BENCHMARK_ROOT / "reference" / "facts"
REFERENCE_OCEL = BENCHMARK_ROOT / "reference" / "ocel" / "reference_ocel.sqlite"


def test_pilot_generation_is_deterministic(tmp_path: Path) -> None:
    first_benchmark = tmp_path / "first" / "benchmark"
    second_benchmark = tmp_path / "second" / "benchmark"
    first_dataset = tmp_path / "first" / "dataset"
    second_dataset = tmp_path / "second" / "dataset"
    shutil.copytree(BENCHMARK_ROOT, first_benchmark)
    shutil.copytree(BENCHMARK_ROOT, second_benchmark)
    first_dataset.mkdir(parents=True)
    second_dataset.mkdir(parents=True)
    shutil.copy2(DATASET_ROOT / "dataset.yaml", first_dataset / "dataset.yaml")
    shutil.copy2(DATASET_ROOT / "dataset.yaml", second_dataset / "dataset.yaml")

    first = generate(
        benchmark_root=first_benchmark,
        dataset_root=first_dataset,
    )
    second = generate(
        benchmark_root=second_benchmark,
        dataset_root=second_dataset,
    )

    assert first == second
    for relative_path in (
        "manifest.json",
        "reference/provenance.csv",
        "reference/facts/objects.csv",
        "reference/facts/events.csv",
        "reference/facts/e2o.csv",
        "reference/facts/o2o.csv",
        "reference/facts/event_attributes.csv",
        "reference/facts/object_attributes.csv",
    ):
        assert (first_benchmark / relative_path).read_bytes() == (
            second_benchmark / relative_path
        ).read_bytes()


def test_source_database_counts_keys_and_invariants() -> None:
    scenario = _scenario()
    source_path = DATASET_ROOT / "source.sqlite"
    with sqlite3.connect(source_path) as connection:
        connection.row_factory = sqlite3.Row
        assert {
            table: connection.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[
                0
            ]
            for table in EXPECTED_SOURCE_COUNTS
        } == EXPECTED_SOURCE_COUNTS
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
        for table in EXPECTED_SOURCE_COUNTS:
            columns = connection.execute(f'PRAGMA table_info("{table}")').fetchall()
            primary_key = next(row[1] for row in columns if row[5])
            total, distinct, nulls = connection.execute(
                f'SELECT COUNT(*), COUNT(DISTINCT "{primary_key}"), '
                f'SUM("{primary_key}" IS NULL) FROM "{table}"'
            ).fetchone()
            assert total == distinct
            assert nulls == 0

        orders = connection.execute("SELECT * FROM orders ORDER BY order_id").fetchall()
        for order in orders:
            assert _timestamp(order["created_at"]) < _timestamp(order["confirmed_at"])
            item_total = connection.execute(
                "SELECT SUM(quantity * unit_price) FROM order_items WHERE order_id = ?",
                (order["order_id"],),
            ).fetchone()[0]
            invoice = connection.execute(
                "SELECT * FROM invoices WHERE order_id = ?", (order["order_id"],)
            ).fetchone()
            payment_total = connection.execute(
                "SELECT SUM(amount) FROM payments WHERE invoice_id = ?",
                (invoice["invoice_id"],),
            ).fetchone()[0]
            item_quantity = connection.execute(
                "SELECT SUM(quantity) FROM order_items WHERE order_id = ?",
                (order["order_id"],),
            ).fetchone()[0]
            shipped_quantity = connection.execute(
                "SELECT SUM(shipped_quantity) FROM shipments WHERE order_id = ?",
                (order["order_id"],),
            ).fetchone()[0]
            assert _money(order["total_amount"]) == _money(item_total)
            assert _money(order["total_amount"]) == _money(invoice["total_amount"])
            assert _money(order["total_amount"]) == _money(payment_total)
            assert item_quantity == shipped_quantity
            assert _timestamp(invoice["issued_at"]).date() < date.fromisoformat(
                invoice["due_date"]
            )
            assert all(
                _timestamp(row[0]) >= _timestamp(invoice["issued_at"])
                for row in connection.execute(
                    "SELECT received_at FROM payments WHERE invoice_id = ?",
                    (invoice["invoice_id"],),
                )
            )

        for item in connection.execute("SELECT * FROM order_items"):
            order_created = connection.execute(
                "SELECT created_at FROM orders WHERE order_id = ?",
                (item["order_id"],),
            ).fetchone()[0]
            assert _timestamp(order_created) <= _timestamp(item["added_at"])
        for shipment in connection.execute("SELECT * FROM shipments"):
            assert (
                _timestamp(shipment["created_at"])
                < _timestamp(shipment["dispatched_at"])
                < _timestamp(shipment["delivered_at"])
            )
        for session in connection.execute("SELECT * FROM website_sessions"):
            assert _timestamp(session["started_at"]) < _timestamp(session["ended_at"])

        invoice_before = connection.execute(
            """
            SELECT COUNT(*) FROM invoices i
            WHERE i.issued_at < (
                SELECT MIN(s.created_at) FROM shipments s WHERE s.order_id = i.order_id
            )
            """
        ).fetchone()[0]
        shipment_before = connection.execute(
            """
            SELECT COUNT(*) FROM invoices i
            WHERE (
                SELECT MIN(s.created_at) FROM shipments s WHERE s.order_id = i.order_id
            ) < i.issued_at
            """
        ).fetchone()[0]
        assert invoice_before >= 4
        assert shipment_before >= 4
        assert _money(
            connection.execute("SELECT SUM(total_amount) FROM orders").fetchone()[0]
        ) == "1421.00"
        assert connection.execute(
            "SELECT SUM(shipped_quantity) FROM shipments"
        ).fetchone()[0] == 37
        for table, column in (
            ("customers", "country"),
            ("customers", "segment"),
            ("orders", "sales_channel"),
            ("shipments", "carrier"),
            ("shipments", "dispatch_warehouse"),
            ("payments", "payment_method"),
            ("payments", "received_via"),
            ("website_sessions", "device_type"),
            ("website_sessions", "campaign_source"),
        ):
            distinct = connection.execute(
                f'SELECT COUNT(DISTINCT "{column}") FROM "{table}"'
            ).fetchone()[0]
            assert distinct >= 2

    assert Counter(order["variant"] for order in scenario["orders"]) == Counter(
        scenario["process"]["variants"]
    )


def test_reference_fact_counts_semantics_and_qualifiers() -> None:
    facts = load_facts(FACTS_DIR)
    assert {category: len(rows) for category, rows in facts.items()} == (
        EXPECTED_FACT_COUNTS
    )
    assert Counter(row["object_type"] for row in facts["objects"]) == {
        "Customer": 6,
        "Order": 10,
        "OrderItem": 20,
        "Shipment": 13,
        "Invoice": 10,
        "Payment": 12,
    }
    assert Counter(row["event_type"] for row in facts["events"]) == {
        "Order Created": 10,
        "Order Confirmed": 10,
        "Item Added": 20,
        "Invoice Issued": 10,
        "Shipment Created": 13,
        "Shipment Dispatched": 13,
        "Shipment Delivered": 13,
        "Payment Received": 12,
    }
    event_ids = [row["event_id"] for row in facts["events"]]
    assert len(event_ids) == len(set(event_ids))
    assert all(row["qualifier"].strip() for row in facts["e2o"] + facts["o2o"])
    payment_customer_relations = [
        row
        for row in facts["e2o"]
        if row["event_id"].startswith("payment:")
        and row["object_id"].startswith("C")
    ]
    assert len(payment_customer_relations) == 12
    assert {row["qualifier"] for row in payment_customer_relations} == {"customer"}
    assert {row["object_id"] for row in facts["objects"]} == {
        row["object_id"] for row in facts["e2o"]
    }
    serialized = json.dumps(facts, sort_keys=True)
    assert "due_date" in {
        row["attribute_name"] for row in facts["object_attributes"]
    }
    assert all("due" not in row["event_type"].casefold() for row in facts["events"])
    assert "website" not in serialized.casefold()
    assert "WS001" not in serialized


def test_reference_ocel_passes_independent_import_and_matches_facts() -> None:
    conformance = pm4py_conformance(REFERENCE_OCEL)
    assert conformance == {
        "library": "pm4py",
        "version": "2.7.22",
        "function": "pm4py.read_ocel2_sqlite",
        "relational_constraints_satisfied": 24,
        "relational_constraints_unsatisfied": [],
        "imported_counts": {
            "objects": 71,
            "events": 101,
            "e2o": 216,
            "o2o": 65,
        },
        "passed": True,
    }
    assert import_facts_with_pm4py(REFERENCE_OCEL) == load_facts(FACTS_DIR)


def test_reference_process_and_blueprint_use_typed_contracts() -> None:
    process = ProcessSelection.from_json(
        (BENCHMARK_ROOT / "reference" / "process.json").read_text(encoding="utf-8")
    )
    blueprint = ExtractionBlueprint.from_json(
        (BENCHMARK_ROOT / "reference" / "blueprint.json").read_text(
            encoding="utf-8"
        )
    )

    assert process.selection_mode == "human"
    assert "website_sessions" not in process.selected_candidate.relevant_tables
    assert len(blueprint.object_mappings) == 6
    assert len(blueprint.event_mappings) == 8
    assert len(blueprint.event_to_object_mappings) == 17
    assert len(blueprint.object_to_object_mappings) == 5
    assert blueprint.filters == []
    assert blueprint.uncertainties == []
    event_id_expressions = {
        mapping.event_id_expression for mapping in blueprint.event_mappings
    }
    assert len(event_id_expressions) == 8


def test_agent4_compilation_matches_prebuilt_independent_reference() -> None:
    manager = DatasetManager()
    schema = manager.inspect_schema(DATASET_ID, sample_limit=3)
    blueprint = ExtractionBlueprint.from_json(
        (BENCHMARK_ROOT / "reference" / "blueprint.json").read_text(
            encoding="utf-8"
        )
    )
    sql_result = SQLGenerationAgent().run(schema, blueprint)
    results = SQLExecutionTool(manager).execute_generated_sql(
        DATASET_ID,
        sql_result,
        preview_limit=2000,
    )

    assert all(result.success for result in results)
    actual = _facts_from_execution(results)
    expected = load_facts(FACTS_DIR)
    assert _semantic_fact_sets(actual) == _semantic_fact_sets(expected)


def test_runtime_dataset_and_repair_state_cannot_discover_references(
    tmp_path: Path,
) -> None:
    manager = DatasetManager()
    metadata = manager.load_metadata(DATASET_ID)
    metadata_payload = metadata.model_dump(mode="json")
    schema_payload = manager.inspect_schema(DATASET_ID, sample_limit=3).model_dump(
        mode="json"
    )
    forbidden = {
        "reference_ocel",
        "accepted_alternatives",
        "expected_fact_counts",
        "provenance.csv",
        "reference/blueprint",
        "reference/process",
    }
    runtime_text = json.dumps(
        {"metadata": metadata_payload, "schema": schema_payload},
        sort_keys=True,
    ).casefold()
    assert not any(term in runtime_text for term in forbidden)
    raw_metadata = yaml.safe_load((DATASET_ROOT / "dataset.yaml").read_text())
    assert "ground_truth" not in raw_metadata
    assert not any(key.startswith("reference") for key in raw_metadata)

    runner = WorkflowRunner(output_root=tmp_path / "runs")
    state = runner.create_run(
        WorkflowRunRequest(
            dataset_id=DATASET_ID,
            human_in_the_loop=False,
            run_id="pilot-reference-isolation",
        )
    )
    repair_visible_state = state.to_json().casefold()
    assert not any(term in repair_visible_state for term in forbidden)


def test_reference_builder_has_no_production_imports() -> None:
    path = BENCHMARK_ROOT / "reference_builder.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
        elif isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
    assert not any(name.startswith("app.") or name == "app" for name in imported)


def test_manifest_and_provenance_record_versions_checksums_and_lineage() -> None:
    manifest = json.loads((BENCHMARK_ROOT / "manifest.json").read_text())
    assert manifest["seed"] == 20260818
    assert manifest["expected_fact_counts"] == EXPECTED_FACT_COUNTS
    assert manifest["reference_review_state"] == "pending_human_semantic_review"
    assert manifest["release_state"] == "development_pilot_not_frozen"
    assert manifest["database_content_checksum"].startswith("sha256:")
    assert manifest["conformance"]["passed"] is True

    with (BENCHMARK_ROOT / "reference" / "provenance.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        provenance = list(csv.DictReader(handle))
    emitted_fact_count = sum(EXPECTED_FACT_COUNTS.values())
    assert len(provenance) > emitted_fact_count
    assert all(row["source_column_or_expression"] for row in provenance)
    assert any(
        row["join_path"] == "payments_to_invoices_orders_customers"
        for row in provenance
    )
    provenance_ids = [row["fact_id"] for row in provenance]
    assert len(provenance_ids) == len(set(provenance_ids))

    facts = load_facts(FACTS_DIR)
    fact_provenance = [
        row for row in provenance if row["fact_category"] in EXPECTED_FACT_COUNTS
    ]
    assert len(fact_provenance) == sum(len(rows) for rows in facts.values())
    assert Counter(row["fact_category"] for row in fact_provenance) == Counter(
        {category: len(rows) for category, rows in facts.items()}
    )
    assert all(row["target_type"] for row in fact_provenance)

    event_to_object = [
        row
        for row in provenance
        if row["fact_category"] == "blueprint_event_to_object_mappings"
    ]
    object_to_object = [
        row
        for row in provenance
        if row["fact_category"] == "blueprint_object_to_object_mappings"
    ]
    join_paths = [
        row for row in provenance if row["fact_category"] == "blueprint_join_paths"
    ]
    assert event_to_object
    assert {row["target_type"] for row in event_to_object} <= {
        "Customer",
        "Order",
        "OrderItem",
        "Shipment",
        "Invoice",
        "Payment",
    }
    assert all(row["target_type"] for row in object_to_object)
    assert {row["target_type"] for row in object_to_object} == {
        "Order",
        "OrderItem",
        "Shipment",
        "Invoice",
        "Payment",
    }
    assert all(row["target_type"] == "" for row in join_paths)


def _facts_from_execution(results) -> dict[str, list[dict[str, str]]]:
    rows = {
        result.intermediate_table_name: result.preview_rows for result in results
    }
    return {
        "objects": [
            {"object_id": row["object_id"], "object_type": row["object_type"]}
            for row in rows["objects"]
        ],
        "events": [
            {
                "event_id": row["event_id"],
                "event_type": row["event_type"],
                "timestamp": row["timestamp"],
            }
            for row in rows["events"]
        ],
        "e2o": [
            {
                "event_id": row["event_id"],
                "object_id": row["object_id"],
                "qualifier": row["qualifier"],
            }
            for row in rows["event_object_relations"]
        ],
        "o2o": [
            {
                "source_object_id": row["object_id_1"],
                "target_object_id": row["object_id_2"],
                "qualifier": row["qualifier"],
            }
            for row in rows["object_object_relations"]
        ],
        "event_attributes": [
            {
                "event_id": row["event_id"],
                "event_type": _event_type_for_id(rows["events"], row["event_id"]),
                "attribute_name": row["attribute_name"],
                "attribute_value": row["attribute_value"],
            }
            for row in rows["event_attributes"]
        ],
        "object_attributes": [
            {
                "object_id": row["object_id"],
                "object_type": row["object_type"],
                "attribute_name": row["attribute_name"],
                "attribute_value": row["attribute_value"],
            }
            for row in rows["object_attributes"]
        ],
    }


def _semantic_fact_sets(
    facts: dict[str, list[dict[str, str]]],
) -> dict[str, set[tuple[tuple[str, str], ...]]]:
    decimal_attributes = {"amount", "total_amount", "unit_price"}
    normalized = {}
    for category, rows in facts.items():
        values = set()
        for row in rows:
            copy = {key: str(value) for key, value in row.items()}
            if copy.get("attribute_name") in decimal_attributes:
                copy["attribute_value"] = _money(copy["attribute_value"])
            values.add(tuple(sorted(copy.items())))
        normalized[category] = values
    return normalized


def _event_type_for_id(events: list[dict], event_id: str) -> str:
    return next(row["event_type"] for row in events if row["event_id"] == event_id)


def _scenario() -> dict:
    return yaml.safe_load((BENCHMARK_ROOT / "scenario.yaml").read_text())


def _timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(UTC)


def _money(value) -> str:
    return format(Decimal(str(value)).quantize(Decimal("0.01")), "f")
