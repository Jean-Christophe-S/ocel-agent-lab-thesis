"""An audited intentional empty event branch is not a failed extraction."""

import hashlib
import sqlite3

import pytest

from app.agents.sql_generation import SQLGenerationAgent
from app.datasets.manager import DatasetManager
from app.domain.models import (
    EventMapping,
    EventObjectMapping,
    ExtractionBlueprint,
    ObjectMapping,
    TimeContract,
)
from app.evidence.models import EvidencePolicy
from app.validation.materialized_data import MaterializedDataValidator
from app.validation.sql_execution import SQLExecutionTool
from app.validation.sql_preview import SQLPreviewExecutor

T = 1_700_000_000_000


def _execute(tmp_path, rows, *, invalid_policy="reject"):
    dataset = tmp_path / "clock_records"
    dataset.mkdir()
    (dataset / "dataset.yaml").write_text(
        "id: clock_records\nname: Clock records\ndescription: Native test fixture\n"
        "database: source.sqlite\ntables: {}\n",
        encoding="utf-8",
    )
    source = dataset / "source.sqlite"
    with sqlite3.connect(source) as connection:
        connection.execute(
            "CREATE TABLE records("
            "id INTEGER PRIMARY KEY,created INTEGER,updated INTEGER)"
        )
        connection.executemany("INSERT INTO records VALUES(?,?,?)", rows)
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    manager = DatasetManager(datasets_root=tmp_path)
    schema = manager.inspect_schema("clock_records")
    contract = TimeContract(
        encoding="epoch_milliseconds",
        timezone="UTC",
        invalid_policy=invalid_policy,
        justification="Declared synthetic source clock for this integration fixture.",
    )
    events = [
        EventMapping(
            event_type="Created",
            activity_label="Created",
            source_table="records",
            event_id_expression="'created:' || records.id",
            timestamp_expression="records.created",
            time_contract=contract,
        ),
        EventMapping(
            event_type="Updated",
            activity_label="Updated",
            source_table="records",
            event_id_expression="'updated:' || records.id",
            timestamp_expression="records.updated",
            time_contract=contract,
            exclude_if_coincident_with="Created",
            coincidence_evidence=[
                "timestamp:records:created", "timestamp:records:updated",
            ],
            coincidence_rationale="Equal source values do not prove a later update.",
        ),
    ]
    blueprint = ExtractionBlueprint(
        target_process="Recorded lifecycle",
        extraction_scope="records",
        event_mappings=events,
        object_mappings=[
            ObjectMapping(
                object_type="Record", source_table="records",
                object_id_expression="records.id",
            )
        ],
        event_to_object_mappings=[
            EventObjectMapping(
                event_type=event.event_type, object_type="Record",
                object_id_expression="records.id", qualifier="primary",
            )
            for event in events
        ],
        object_to_object_mappings=[], attribute_mappings=[], join_paths=[], filters=[],
        assumptions=[], uncertainties=[],
    )
    sql = SQLGenerationAgent().run(schema, blueprint)
    results = SQLExecutionTool(manager).execute_generated_sql("clock_records", sql)
    assert all(result.success for result in results)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == source_hash
    return schema, blueprint, sql, results


def _events(results):
    return next(
        result for result in results if result.intermediate_table_name == "events"
    )


def _updated_zero_issue(schema, blueprint, sql, results):
    return next(
        issue
        for issue in MaterializedDataValidator().validate(
            schema, blueprint, sql, results
        )
        if issue.code == "expected_event_type_zero_rows"
        and issue.observed["event_type"] == "Updated"
    )


def test_complete_native_accounting_admits_only_intentional_coincidence_zero(tmp_path):
    schema, blueprint, sql, results = _execute(tmp_path, [(1, T, T), (2, T, T)])
    rows = _events(results).materialized_rows
    assert len(rows) == 2
    assert {row["event_type"] for row in rows} == {"Created"}
    issue = _updated_zero_issue(schema, blueprint, sql, results)
    assert not issue.blocking
    assert issue.severity == "warning"
    assert issue.observed["coincidence_exclusion_proven"]
    assert issue.observed["row_accounting"]["selected_rows"] == 2
    assert issue.observed["row_accounting"]["produced_rows"] == 0
    assert issue.expected == {"minimum_materialized_rows": 0}
    assert "Configured coincidence exclusion" in issue.message
    assert not any(
        item.blocking
        for item in MaterializedDataValidator().validate(
            schema, blueprint, sql, results
        )
    )


def test_later_update_survives_and_missing_execution_row_still_blocks(tmp_path):
    schema, blueprint, sql, results = _execute(tmp_path, [(1, T, T), (2, T, T + 500)])
    events = _events(results)
    updated = [
        row for row in events.materialized_rows if row["event_type"] == "Updated"
    ]
    assert len(updated) == 1
    assert updated[0]["source_pk"] == "2"
    assert not any(
        item.code == "expected_event_type_zero_rows"
        for item in MaterializedDataValidator().validate(
            schema, blueprint, sql, results
        )
    )
    events.materialized_rows = [
        row for row in events.materialized_rows if row["event_type"] != "Updated"
    ]
    events.preview_rows = list(events.materialized_rows)
    issue = _updated_zero_issue(schema, blueprint, sql, results)
    assert issue.blocking
    assert issue.observed["row_accounting"]["produced_rows"] == 1
    assert not issue.observed["coincidence_exclusion_proven"]


def test_native_bounded_preview_does_not_apply_full_materialized_zero_gate(tmp_path):
    schema, _blueprint, sql, _results = _execute(tmp_path, [(1, T, T), (2, T, T)])
    preview = SQLPreviewExecutor(DatasetManager(datasets_root=tmp_path)).run(
        "clock_records", schema, sql, EvidencePolicy(sql_preview_row_limit=1)
    )
    events = next(
        statement for statement in preview.statements
        if statement.intermediate_table == "events"
    )
    assert len(events.row_preview.rows) == 1
    assert events.aggregate_diagnostics.complete_for_reported_aggregates
    assert not events.row_preview.proves_complete_validity
    assert not any(issue.blocking for issue in preview.issues)


def test_missing_reference_events_still_block_an_empty_materialized_log(tmp_path):
    schema, blueprint, sql, results = _execute(tmp_path, [(1, T, T)])
    events = _events(results)
    events.materialized_rows = []
    events.preview_rows = []
    issues = MaterializedDataValidator().validate(schema, blueprint, sql, results)
    assert any(
        issue.code == "expected_event_type_zero_rows"
        and issue.observed["event_type"] == "Created"
        and issue.blocking
        for issue in issues
    )
    assert not _updated_zero_issue(schema, blueprint, sql, results).blocking


@pytest.mark.parametrize("updated", [None, "not-a-clock"])
def test_missing_or_invalid_clocks_are_not_proven_coincidence(tmp_path, updated):
    schema, blueprint, sql, results = _execute(
        tmp_path, [(1, T, updated)], invalid_policy="exclude"
    )
    issue = _updated_zero_issue(schema, blueprint, sql, results)
    assert issue.blocking
    assert not issue.observed["coincidence_exclusion_proven"]
    assert issue.expected == {"minimum_materialized_rows": 1}


@pytest.mark.parametrize(
    "fault",
    [
        "absent", "incomplete", "duplicate", "missing_count", "boolean_count",
        "negative_count", "source_less_than_selected", "source_count_mismatch",
        "wrong_policy", "produced_nonzero",
    ],
)
def test_unavailable_or_inconsistent_full_accounting_still_blocks(tmp_path, fault):
    schema, blueprint, sql, results = _execute(tmp_path, [(1, T, T), (2, T, T)])
    diagnostics = _events(results).diagnostics
    audit = next(
        row for row in diagnostics["row_accounting"] if row["event_type"] == "Updated"
    )
    if fault == "absent":
        diagnostics.pop("row_accounting")
    elif fault == "incomplete":
        diagnostics["materialization_complete"] = False
    elif fault == "duplicate":
        diagnostics["row_accounting"].append(dict(audit))
    elif fault == "missing_count":
        audit.pop("invalid_time_rows")
    elif fault == "boolean_count":
        audit["missing_time_rows"] = False
    elif fault == "negative_count":
        audit["missing_time_rows"] = -1
    elif fault == "source_less_than_selected":
        audit["source_rows"] = 1
    elif fault == "source_count_mismatch":
        schema.get_table("records").row_count = 3
    elif fault == "wrong_policy":
        audit["invalid_policy"] = "exclude"
    else:
        audit["produced_rows"] = 1
    assert _updated_zero_issue(schema, blueprint, sql, results).blocking


@pytest.mark.parametrize(
    "fault", ["no_rule", "missing_reference", "missing_evidence", "missing_contract"]
)
def test_zero_rows_without_valid_explicit_rule_still_blocks(tmp_path, fault):
    schema, blueprint, sql, results = _execute(tmp_path, [(1, T, T)])
    updated = blueprint.event_mappings[1]
    if fault == "no_rule":
        updated.exclude_if_coincident_with = None
    elif fault == "missing_reference":
        updated.exclude_if_coincident_with = "Not mapped"
    elif fault == "missing_evidence":
        updated.coincidence_evidence = []
    else:
        updated.time_contract = None
    assert _updated_zero_issue(schema, blueprint, sql, results).blocking
