from pathlib import Path

from app.datasets.manager import DatasetManager
from app.domain.models import (
    ColumnInfo,
    ForeignKeyInfo,
    ProcessCandidate,
    ProcessCandidateList,
    SchemaContext,
    SchemaEvidenceCatalog,
    TableInfo,
)
from app.validation import CandidateCoverageValidator, build_schema_evidence_catalog
from app.workflow.runner import WorkflowRunner
from app.workflow.schemas import WorkflowRunRequest


def test_numeric_ts_suffix_is_temporal_evidence_without_assuming_units():
    schema = SchemaContext(
        tables=[
            TableInfo(
                name="observations",
                columns=[
                    ColumnInfo(name="time_fired_ts", data_type="FLOAT"),
                    ColumnInfo(name="duration_seconds", data_type="INTEGER"),
                ],
                row_count=1,
                sample_rows=[{"time_fired_ts": 1680323970.25, "duration_seconds": 12}],
            )
        ]
    )
    evidence = build_schema_evidence_catalog(schema).timestamp_evidence
    assert len(evidence) == 1
    assert evidence[0].timestamp_column == "time_fired_ts"
    assert evidence[0].kind == "uncertain"
    assert evidence[0].evidence_level == "medium"
    assert evidence[0].sample_values == [1680323970.25]


def test_pilot_catalog_classifies_due_date_and_finds_multihop_path() -> None:
    schema = DatasetManager().inspect_schema("pilot_order_to_cash", sample_limit=3)
    catalog = build_schema_evidence_catalog(schema)

    due = next(
        item
        for item in catalog.timestamp_evidence
        if item.evidence_id == "timestamp:invoices:due_date"
    )
    assert due.kind == "planned"
    assert due.evidence_level == "low"

    paths = catalog.paths_between("payments", "customers")
    shortest = [path for path in paths if path.shortest_path]
    assert len(shortest) == 1
    assert shortest[0].path_tables == [
        "payments",
        "invoices",
        "orders",
        "customers",
    ]
    assert shortest[0].path_length == 3
    assert shortest[0].potential_fan_out_risk is False
    assert shortest[0].automatic_repair_eligible is True


def test_candidate_coverage_does_not_match_due_date_or_report_out_of_scope_table(
) -> None:
    schema = DatasetManager().inspect_schema("pilot_order_to_cash", sample_limit=3)
    candidate = ProcessCandidate(
        name="Commercial settlement",
        description="Orders, invoices, and incoming payments.",
        relevant_tables=["orders", "invoices", "payments"],
        main_object_types=["Order", "Invoice", "Payment"],
        possible_event_types=["Order Created", "Invoice Issued", "Payment Received"],
        confidence=0.9,
    )

    report = CandidateCoverageValidator().validate(
        schema,
        ProcessCandidateList(candidates=[candidate]),
        selected_candidate_name=candidate.name,
    )
    evidence = report.entries[0].schema_event_candidates
    due = next(
        item
        for item in evidence
        if item.source_table == "invoices" and item.timestamp_column == "due_date"
    )
    website = [item for item in evidence if item.source_table == "website_sessions"]

    assert due.timestamp_kind == "planned"
    assert due.represented is False
    assert due.represented_event_type is None
    assert website and all(item.table_in_candidate is False for item in website)
    assert not any(
        issue.location and issue.location.startswith("website_sessions.")
        for issue in report.issues
    )


def test_composite_source_keys_and_profile_backed_cardinality() -> None:
    schema = SchemaContext(
        tables=[
            TableInfo(
                name="parents",
                columns=[
                    ColumnInfo(name="id", data_type="INTEGER", is_primary_key=True)
                ],
                primary_key=["id"],
                row_count=2,
            ),
            TableInfo(
                name="children",
                columns=[
                    ColumnInfo(
                        name="parent_id",
                        data_type="INTEGER",
                        is_primary_key=True,
                    ),
                    ColumnInfo(
                        name="sequence",
                        data_type="INTEGER",
                        is_primary_key=True,
                    ),
                ],
                primary_key=["parent_id", "sequence"],
                row_count=4,
            ),
        ],
        foreign_keys=[
            ForeignKeyInfo(
                source_table="children",
                source_columns=["parent_id"],
                target_table="parents",
                target_columns=["id"],
            )
        ],
    )

    catalog = build_schema_evidence_catalog(schema)
    key = next(item for item in catalog.source_keys if item.source_table == "children")
    reverse = next(
        edge
        for edge in catalog.foreign_key_edges
        if edge.source_table == "parents" and edge.target_table == "children"
    )

    assert key.columns == ["parent_id", "sequence"]
    assert key.composite is True
    assert reverse.direction == "reverse"
    assert reverse.expansion_possible is True


def test_equal_shortest_paths_are_bounded_and_ambiguous() -> None:
    schema = _ambiguous_cycle_schema()
    catalog = build_schema_evidence_catalog(schema)
    candidates = [
        item
        for item in catalog.paths_between("events", "objects")
        if item.shortest_path
    ]

    assert len(candidates) == 2
    assert all(item.equal_shortest_path_count == 2 for item in candidates)
    assert all(item.ambiguous for item in candidates)
    assert all(not item.automatic_repair_eligible for item in candidates)
    assert all(
        len(item.path_tables) == len(set(item.path_tables)) for item in candidates
    )
    assert all(item.path_length <= 4 for item in catalog.path_candidates)
    pair_counts: dict[tuple[str, str], int] = {}
    for item in catalog.path_candidates:
        pair = (item.source_table, item.target_table)
        pair_counts[pair] = pair_counts.get(pair, 0) + 1
    assert max(pair_counts.values()) <= 3


def test_workflow_persists_catalog_and_legacy_state_remains_optional(
    tmp_path: Path,
) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    state = runner.create_run(
        WorkflowRunRequest(
            run_id="schema-evidence",
            manual_process_selection=True,
        )
    )

    catalog_path = tmp_path / "runs" / state.run_id / "schema_evidence_catalog.json"
    assert state.schema_evidence_catalog is not None
    assert SchemaEvidenceCatalog.from_json_file(catalog_path) == (
        state.schema_evidence_catalog
    )
    legacy_payload = state.model_dump(mode="json")
    legacy_payload.pop("schema_evidence_catalog")
    assert type(state).model_validate(legacy_payload).schema_evidence_catalog is None


def _ambiguous_cycle_schema() -> SchemaContext:
    tables = [
        TableInfo(
            name=name,
            columns=[ColumnInfo(name="id", data_type="INTEGER", is_primary_key=True)],
            primary_key=["id"],
        )
        for name in ("events", "bridge_a", "bridge_b", "objects")
    ]
    tables[0] = tables[0].model_copy(
        update={
            "columns": [
                ColumnInfo(name="id", data_type="INTEGER", is_primary_key=True),
                ColumnInfo(name="bridge_a_id", data_type="INTEGER"),
                ColumnInfo(name="bridge_b_id", data_type="INTEGER"),
            ]
        }
    )
    tables[1] = tables[1].model_copy(
        update={
            "columns": [
                ColumnInfo(name="id", data_type="INTEGER", is_primary_key=True),
                ColumnInfo(name="object_id", data_type="INTEGER"),
            ]
        }
    )
    tables[2] = tables[2].model_copy(
        update={
            "columns": [
                ColumnInfo(name="id", data_type="INTEGER", is_primary_key=True),
                ColumnInfo(name="object_id", data_type="INTEGER"),
            ]
        }
    )
    return SchemaContext(
        tables=tables,
        foreign_keys=[
            ForeignKeyInfo(
                source_table="events",
                source_columns=["bridge_a_id"],
                target_table="bridge_a",
                target_columns=["id"],
            ),
            ForeignKeyInfo(
                source_table="events",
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
