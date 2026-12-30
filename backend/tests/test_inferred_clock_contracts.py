"""An audited hypothesis is executable without becoming a verified clock."""

import sqlite3
from types import SimpleNamespace

import pytest
from test_declared_calendar_compositions import declared_seconds_source  # noqa: F401
from test_local_clock_coordinates import wall_clock_source  # noqa: F401

from app.agents.sql_generation import SQLGenerationAgent
from app.domain.models import (
    AttributeMapping,
    InferredCalendarComposition,
    SemanticInterpretation,
)
from app.ocel.uncertainties import uncertainty_report, uncertainty_text
from app.validation.calendar_compositions import calendar_expression
from app.validation.clock_hypotheses import clock_hypothesis_context
from app.validation.local_clocks import apply_local_clock_policy
from app.validation.materialized_data import _timestamp_issues
from app.validation.semantic_interpretations import interpretation_errors
from app.validation.sql_execution import SQLExecutionTool


def inferred_case(case):
    source, manager, schema, blueprint, (table, day, _), _ = case
    schema.metadata["declared_calendar_compositions"] = {}
    event = blueprint.event_mappings[0]
    event.calendar_composition = InferredCalendarComposition(
        date_column=day,
        time_column="untyped",
        date_format="%Y%m%d",
        time_unit="integer_seconds_since_midnight",
        status="model_inferred",
        rationale=(
            "Observed complete dates and changing integer clock parts support "
            "a seconds-of-day interpretation; the existing textual clock is "
            "a separate contextual clue."
        ),
        evidence_references=[f"column:{table}.{day}", f"column:{table}.untyped"],
        uncertainty=(
            "Milliseconds and other interpretations are not ruled out by parsing; "
            "source units and timezone remain unverified."
        ),
        confidence="low",
    )
    event.timestamp_expression = calendar_expression(table, event.calendar_composition)
    return source, manager, schema, blueprint, table, day


def test_inferred_composition_is_audited_preserves_raw_parts_and_full_row_gate(
    declared_seconds_source,  # noqa: F811
):
    source, manager, schema, blueprint, table, day = inferred_case(
        declared_seconds_source
    )
    assert not interpretation_errors(schema, blueprint)
    local, audit = apply_local_clock_policy(schema, blueprint, "preserve_local")
    decision = audit["decisions"][0]
    assert decision["applied"] and decision["source_timezone"] is None
    assert decision["inferred_calendar_composition"]["status"] == "model_inferred"
    assert "declared_calendar_composition" not in decision
    # The controller sampled only the initial rows; unseen invalid values still
    # reach the full-result validator instead of being silently filtered away.
    with sqlite3.connect(source) as connection:
        connection.execute(
            f"INSERT INTO {table}(id,{day},untyped) VALUES(4,?,86400)", ("20261009",)
        )
    sql = SQLGenerationAgent().run(schema, local)
    results = SQLExecutionTool(manager).execute_generated_sql("local_wall_clock", sql)
    assert results[0].success and len(results[0].materialized_rows) == 4
    assert any(
        issue.blocking for issue in _timestamp_issues(results[0].materialized_rows, {})
    )
    attributes = next(
        r.materialized_rows
        for r in results
        if r.intermediate_table_name == "event_attributes"
    )
    assert {row["attribute_name"] for row in attributes} >= {
        "ocel_raw_calendar_date",
        "ocel_raw_calendar_seconds",
        "ocel_time_basis",
    }
    report = uncertainty_report(
        SimpleNamespace(
            run_id="clock",
            status="waiting_for_review",
            extraction_blueprint=local,
            agent_3_evidence_checkpoint={},
            final_selected_process_candidate=None,
            process_selection=None,
            process_candidates=None,
            validation_report=None,
        )
    )
    assert report["interpretations"][0]["kind"] == "calendar_composition"
    assert "source units and timezone remain unverified" in uncertainty_text(report)


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_citation",
        "fake_citation",
        "shift",
        "invalid_sample",
        "declaration_conflict",
    ],
)
def test_annotation_cannot_authorize_unsupported_clock(
    mutation,
    declared_seconds_source,  # noqa: F811
):  # noqa: F811
    _, _, schema, blueprint, table, day = inferred_case(declared_seconds_source)
    event = blueprint.event_mappings[0]
    if mutation == "missing_citation":
        event.calendar_composition.evidence_references = [f"column:{table}.{day}"]
    elif mutation == "fake_citation":
        event.calendar_composition.evidence_references.append("column:invented.clock")
    elif mutation == "shift":
        event.timestamp_expression += " || 'Z'"
    elif mutation == "invalid_sample":
        schema.get_table(table).sample_rows[0]["untyped"] = 86400
    else:
        schema.metadata["declared_calendar_compositions"] = {
            table: [
                {
                    "date_column": day,
                    "time_column": "untyped",
                    "date_format": "%Y-%m-%d",
                }
            ]
        }
    assert interpretation_errors(schema, blueprint)
    with pytest.raises(ValueError, match="Calendar composition"):
        SQLGenerationAgent().run(schema, blueprint)


def test_numeric_encoding_annotation_and_competing_values_are_not_declarations(
    wall_clock_source,  # noqa: F811
):
    _, _, schema, blueprint, (table, _, _) = wall_clock_source
    event = blueprint.event_mappings[0]
    event.timestamp_expression = f"{table}.untyped"
    event.time_contract.encoding = "epoch_milliseconds"
    event.time_contract.semantic_interpretation = SemanticInterpretation(
        rationale=(
            "Independent observed calendar values provide a comparison "
            "against this proposed numeric epoch encoding."
        ),
        evidence_references=[f"column:{table}.untyped"],
        uncertainty=(
            "No external unit declaration is supplied; the epoch interpretation "
            "remains unverified."
        ),
        confidence="medium",
    )
    assert not interpretation_errors(schema, blueprint)
    # Provide an inspected clock candidate explicitly; its opaque field name is
    # irrelevant to the alternative conversions returned by the helper.
    catalog = SimpleNamespace(
        timestamp_evidence=[
            SimpleNamespace(
                source_table=table,
                timestamp_column="untyped",
                sample_values=[1791547200000],
            )
        ]
    )
    hints = clock_hypothesis_context(schema, catalog)
    assert set(hints[0]["competing_encodings"]) == {
        "epoch_seconds",
        "epoch_milliseconds",
        "epoch_microseconds",
    }
    assert hints[0]["competing_encodings"]["epoch_milliseconds"] == [
        "2026-10-09T12:00:00Z"
    ]
    assert schema.metadata["declared_time_contracts"] == {}
    schema.metadata["declared_time_contracts"] = {
        f"{table}.untyped": {
            "encoding": "epoch_seconds",
            "justification": "Source declaration",
        }
    }
    assert any(
        "cannot override" in message
        for _, message in interpretation_errors(schema, blueprint)
    )
    schema.metadata["declared_time_contracts"] = {}
    blueprint.attribute_mappings.append(
        AttributeMapping(
            target_scope="object",
            target_type="Entity",
            attribute_name="state",
            source_expression=f"{table}.id",
            temporal_kind="change",
            attribute_time_expression=event.timestamp_expression,
            attribute_time_contract=event.time_contract.model_copy(deep=True),
            evidence_references=[f"column:{table}.untyped"],
        )
    )
    assert not interpretation_errors(schema, blueprint)
    event.time_contract.semantic_interpretation.evidence_references = [
        f"column:{table}.id"
    ]
    assert interpretation_errors(schema, blueprint)
