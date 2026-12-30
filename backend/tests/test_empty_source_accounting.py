from types import SimpleNamespace

import pytest

from app.domain.models import EventMapping, ObjectMapping
from app.validation.materialized_data import (
    _expected_event_issues,
    _expected_object_issues,
)


@pytest.mark.parametrize(
    "audit,blocking",
    [
        ({"source_rows": 0, "selected_rows": None}, False),
        ({"source_rows": 6, "selected_rows": 0}, False),
        ({"source_rows": 6, "selected_rows": 3, "produced_rows": 3}, True),
        ({"source_rows": 6, "selected_rows": 3, "invalid_time_rows": 3}, True),
        ({}, True),
    ],
)
def test_zero_events_need_full_source_evidence_to_be_nonblocking(audit, blocking):
    schema = SimpleNamespace(get_table=lambda _: SimpleNamespace(row_count=None))
    blueprint = SimpleNamespace(
        event_mappings=[
            EventMapping(
                event_type="Deleted",
                activity_label="Deleted",
                source_table="runs",
                event_id_expression="runs.id",
                timestamp_expression="runs.deleted_at",
            )
        ]
    )
    provenance = {
        "events": {
            "diagnostics": {"row_accounting": [{"event_type": "Deleted", **audit}]}
        }
    }
    issues = _expected_event_issues(schema, blueprint, [], None, provenance)
    assert len(issues) == 1
    assert issues[0].blocking is blocking


@pytest.mark.parametrize("count,blocking", [(0, False), (3, True), (None, True)])
def test_zero_objects_distinguish_empty_source_from_lost_rows(count, blocking):
    schema = SimpleNamespace(get_table=lambda _: SimpleNamespace(row_count=None))
    blueprint = SimpleNamespace(
        object_mappings=[
            ObjectMapping(
                object_type="Issue",
                source_table="issues",
                object_id_expression="issues.id",
            )
        ]
    )
    provenance = {
        "objects": {
            "diagnostics": {
                "row_accounting": [{"object_type": "Issue", "source_rows": count}]
            }
        }
    }
    issues = _expected_object_issues(schema, blueprint, [], provenance)
    assert issues[0].blocking is blocking
