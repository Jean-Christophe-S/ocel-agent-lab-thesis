import json
import sqlite3

import pytest

from app.agents.sql_generation import _event_where, _timestamp_expression
from app.domain.models import EventMapping, TimeContract
from app.ocel.builder import validate_intermediate_tables
from app.ocel.exporters import validate_ocel2_export_input
from app.ocel.models import IntermediateEvent, IntermediateTables
from app.validation.materialized_data import _timestamp_issues
from app.validation.timestamps import normalize_timestamp, parse_timestamp


@pytest.mark.parametrize(
    "value", ["2026-02-30T10:00:00Z", "2026-01-01", "0", "2026-01-01T00:00:00", "NaN"]
)
def test_export_blocks_invalid_calendar_and_unstated_timezone(value):
    tables = IntermediateTables(
        events=[
            IntermediateEvent(
                event_id="e",
                activity="Observe",
                timestamp=value,
            )
        ]
    )
    assert any("invalid timestamp" in s for s in validate_intermediate_tables(tables))
    assert any("invalid timestamp" in s for s in validate_ocel2_export_input(tables))


def test_epoch_conversion_preserves_microseconds_and_timezone():
    contract = json.dumps({"encoding": "epoch_seconds"})
    assert (
        normalize_timestamp("1700000000.123456", contract)
        == "2023-11-14T22:13:20.123456Z"
    )
    assert normalize_timestamp("1700000000.1234567", contract) is None
    assert normalize_timestamp("NaN", contract) is None
    assert normalize_timestamp("bad", contract) is None
    assert (
        parse_timestamp("2026-01-01T01:00:00+01:00").utcoffset().total_seconds() == 3600
    )


def test_relative_time_requires_declared_origin():
    with pytest.raises(ValueError):
        TimeContract(encoding="relative_seconds", justification="Measured duration")
    contract = TimeContract(
        encoding="relative_seconds",
        origin="1970-01-01T00:00:00Z",
        justification="Serialization origin; not a calendar date",
    )
    assert (
        normalize_timestamp("60.5", contract.model_dump_json())
        == "1970-01-01T00:01:00.500000Z"
    )


def test_default_keeps_bad_nonnull_time_for_validator_explicit_exclusion_is_auditable():
    mapping = EventMapping(
        event_type="Observed",
        activity_label="Observed",
        source_table="samples",
        event_id_expression="samples.id",
        timestamp_expression="samples.time",
        time_contract=TimeContract(
            encoding="epoch_seconds", justification="Source documentation"
        ),
    )
    connection = sqlite3.connect(":memory:")
    connection.create_function("ocel_timestamp", 2, normalize_timestamp)
    connection.executescript(
        "CREATE TABLE samples(id, time); INSERT INTO samples VALUES (1, 'bad'), (2, 0);"
    )
    expression = _timestamp_expression(mapping)
    rows = connection.execute(
        f"SELECT {expression} FROM samples WHERE {_event_where(mapping)}"
    ).fetchall()
    assert rows == [(None,), ("1970-01-01T00:00:00Z",)]
    assert _timestamp_issues([{"timestamp": rows[0][0], "event_type": "Observed"}], {})[
        0
    ].blocking
    mapping.time_contract.invalid_policy = "exclude"
    rows = connection.execute(
        f"SELECT {expression} FROM samples WHERE {_event_where(mapping)}"
    ).fetchall()
    assert len(rows) == 1
    connection.close()


def test_exclusions_are_visible_without_changing_them_into_success():
    issues = _timestamp_issues(
        [],
        {
            "events": {
                "diagnostics": {
                    "row_accounting": [
                        {
                            "event_type": "Observed",
                            "invalid_policy": "exclude",
                            "source_rows": 4,
                            "selected_rows": 3,
                            "missing_time_rows": 1,
                            "invalid_time_rows": 1,
                            "produced_rows": 1,
                        }
                    ]
                }
            }
        },
    )
    assert issues[0].code == "timestamp_rows_excluded"
    assert issues[0].observed["invalid_time_rows"] == 1
    assert issues[0].severity == "warning"


def test_preview_grouping_does_not_change_gate_but_operations_still_count():
    from app.datasets.manager import DatasetManager
    from app.evidence.models import EvidencePolicy
    from app.validation.sql_preview import SQLPreviewExecutor

    manager = DatasetManager()
    schema = manager.inspect_schema("mock_order_to_cash")
    executor = SQLPreviewExecutor(manager)
    policy = EvidencePolicy(max_sql_preview_ast_nodes=1)
    plain = executor._gate(
        "mock_order_to_cash", schema, "SELECT order_id FROM orders", policy
    )
    grouped = executor._gate(
        "mock_order_to_cash", schema, "SELECT ((order_id)) FROM orders", policy
    )
    assert plain.ast_node_count == grouped.ast_node_count
    assert plain.reason == grouped.reason == "preview_ast_node_budget_exceeded"
