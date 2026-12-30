"""Declared units allow one faithful converter, never arbitrary clock arithmetic."""

import sqlite3

import pytest
import yaml
from test_local_clock_coordinates import wall_clock_source  # noqa: F401

from app.agents.sql_generation import SQLGenerationAgent
from app.domain.models import TimeContract
from app.evidence.models import EvidencePolicy
from app.validation.calendar_compositions import calendar_clock
from app.validation.local_clocks import apply_local_clock_policy
from app.validation.materialized_data import _timestamp_issues
from app.validation.sql_execution import SQLExecutionTool
from app.validation.sql_preview import SQLPreviewExecutor


def test_direct_declared_primitive_is_valid_in_initial_and_revision_plans(
    declared_seconds_source,
):
    from app.domain.models import ProcessCandidate, ProcessSelection
    from app.evidence.agent1_loop import artifact_signature
    from app.evidence.agent3_loop import (
        Agent3EvidenceCoordinator,
        _component_payloads,
    )
    from app.evidence.models import BlueprintPlanningEnvelope, PartialBlueprintProposal
    from app.validation.calendar_compositions import (
        calendar_expression,
        matched_calendar_composition,
    )
    from app.validation.schema_evidence import build_schema_evidence_catalog
    from app.validation.validators import BlueprintConsistencyValidator

    _, manager, schema, blueprint, (table, _, _), _ = declared_seconds_source
    mapping = blueprint.event_mappings[0]
    mapping.timestamp_expression = calendar_expression(
        table, matched_calendar_composition(schema, mapping)
    )
    selection = ProcessSelection(
        selected_process_name=blueprint.target_process,
        selection_mode="human",
        justification="Test selection from observed source records.",
        selected_candidate=ProcessCandidate(
            name=blueprint.target_process,
            description="Observed source records.",
            relevant_tables=[table],
            main_object_types=["Entity"],
            possible_event_types=["Observed"],
            confidence=0.8,
        ),
    )
    initial = BlueprintPlanningEnvelope(
        plan_id="direct-calendar-initial",
        input_artifact_signature=artifact_signature(selection),
        partial_blueprint_proposal=PartialBlueprintProposal.from_blueprint(blueprint),
        executable_blueprint=blueprint,
        rationale="Use the documented date/seconds source composition.",
    )
    context = dict(
        schema=schema,
        catalog=build_schema_evidence_catalog(schema),
        process_selection=selection,
        outcomes=[],
    )
    Agent3EvidenceCoordinator._validate_plan(
        initial,
        expected_input_signature=artifact_signature(selection),
        previous=None,
        **context,
    )
    # A decision-only revision may retain the already grounded primitive.
    revision = initial.model_copy(
        update={
            "plan_id": "direct-calendar-revision",
            "input_artifact_signature": artifact_signature(initial),
            "preserved_component_keys": sorted(
                _component_payloads(initial.partial_blueprint_proposal)
            ),
        }
    )
    Agent3EvidenceCoordinator._validate_plan(
        revision,
        expected_input_signature=artifact_signature(initial),
        previous=initial,
        **context,
    )
    issues = BlueprintConsistencyValidator().validate(schema, blueprint, selection)
    assert not any("unknown" in issue.issue_id for issue in issues)
    local, audit = apply_local_clock_policy(schema, blueprint, "preserve_local")
    assert audit["decisions"][0]["applied"]
    assert local.event_mappings[0].time_contract.timezone is None
    compiled = SQLGenerationAgent().run(schema, local)
    gate = SQLPreviewExecutor(manager)._gate(
        "local_wall_clock",
        schema,
        compiled.generated_sql_statements[0].split("\n", 1)[1],
        EvidencePolicy(),
    )
    assert gate.allowed


@pytest.fixture
def declared_seconds_source(wall_clock_source):  # noqa: F811 - imported pytest fixture
    source, manager, _, blueprint, (table, day, clock) = wall_clock_source
    metadata_path = source.parent / "dataset.yaml"
    metadata = yaml.safe_load(metadata_path.read_text())
    declaration = {
        "date_column": day,
        "time_column": "untyped",
        "date_format": "%Y%m%d",
        "time_unit": "integer_seconds_since_midnight",
        "source_reference": "source_documentation.md",
        "source_sha256": "sha256:" + "a" * 64,
        "source_section": "Source clock contract",
    }
    metadata["tables"] = {table: {"calendar_compositions": [declaration]}}
    metadata_path.write_text(yaml.safe_dump(metadata))
    with sqlite3.connect(source) as connection:
        connection.execute(
            f"UPDATE {table} SET {day}=replace({day},'-',''),untyped=43200+id*60"
        )
    schema = manager.inspect_schema("local_wall_clock", sample_limit=3)
    blueprint.event_mappings[0].time_contract = TimeContract(
        encoding="iso8601",
        justification="Declared compact date plus integer seconds since midnight.",
    )
    blueprint.event_mappings[0].timestamp_expression = (
        f"substr({table}.{day},1,4)||'-'||substr({table}.{day},5,2)||'-'||"
        f"substr({table}.{day},7,2)||'T'||printf('%02d:%02d:%02d',"
        f"{table}.untyped/3600,({table}.untyped%3600)/60,{table}.untyped%60)"
    )
    return source, manager, schema, blueprint, (table, day, clock), declaration


@pytest.mark.parametrize(
    "day,seconds,expected",
    [
        ("20261009", 0, "2026-10-09T00:00:00"),
        ("20261009", 86399, "2026-10-09T23:59:59"),
        ("20260230", 1, None),
        ("2026109", 1, None),
        ("20261009", -1, None),
        ("20261009", 86400, None),
        ("20261009", "43200.5", None),
        ("20261009", "NaN", None),
        ("20261009", None, None),
    ],
)
def test_calendar_converter_never_invents_or_truncates_components(
    day, seconds, expected
):
    assert calendar_clock(day, seconds, "%Y%m%d") == expected


def test_documented_recipe_is_audited_and_raw_components_survive(
    declared_seconds_source,
):
    _, manager, schema, blueprint, (table, day, _), declaration = (
        declared_seconds_source
    )
    original = blueprint.model_dump(mode="json")
    local, audit = apply_local_clock_policy(schema, blueprint, "preserve_local")
    mapping = local.event_mappings[0]
    assert mapping.time_contract.timezone is None
    assert mapping.time_contract.timezone_basis == "local_coordinate"
    assert mapping.timestamp_expression.startswith("ocel_calendar_clock(")
    assert audit["decisions"][0]["declared_calendar_composition"] == declaration
    assert (
        audit["decisions"][0]["original_timestamp_expression"]
        == original["event_mappings"][0]["timestamp_expression"]
    )
    assert blueprint.model_dump(mode="json") == original
    sql = SQLGenerationAgent().run(schema, local)
    gate = SQLPreviewExecutor(manager)._gate(
        "local_wall_clock",
        schema,
        sql.generated_sql_statements[0].split("\n", 1)[1],
        EvidencePolicy(),
    )
    assert gate.allowed
    results = SQLExecutionTool(manager).execute_generated_sql("local_wall_clock", sql)
    assert all(result.success for result in results)
    events = results[0].materialized_rows
    assert [row["timestamp"] for row in events] == [
        "2026-10-09T12:01:00Z",
        "2026-10-09T12:02:00Z",
        "2026-10-09T12:03:00Z",
    ]
    attributes = next(
        r.materialized_rows
        for r in results
        if r.intermediate_table_name == "event_attributes"
    )
    assert {
        row["attribute_value"]
        for row in attributes
        if row["attribute_name"] == "ocel_raw_calendar_date"
    } == {"20261009"}
    assert {
        row["attribute_value"]
        for row in attributes
        if row["attribute_name"] == "ocel_raw_calendar_seconds"
    } == {43260, 43320, 43380}
    assert (
        manager.inspect_schema_tier0("local_wall_clock").metadata[
            "declared_calendar_compositions"
        ][table][0]
        == declaration
    )
    assert set(schema.column_names(table)) >= {day, "untyped"}


def test_unseen_invalid_components_remain_rows_and_fail_full_timestamp_validation(
    declared_seconds_source,
):
    source, manager, schema, blueprint, (table, day, clock), _ = declared_seconds_source
    local, _ = apply_local_clock_policy(schema, blueprint, "preserve_local")
    with sqlite3.connect(source) as connection:
        connection.executemany(
            f"INSERT INTO {table}(id,{day},{clock},untyped) VALUES(?,?,?,?)",
            [
                (4, "20261009", "13:00:00", 43200.5),
                (5, "20260230", "13:00:00", 1),
                (6, "20261009", "13:00:00", 86400),
            ],
        )
    sql = SQLGenerationAgent().run(schema, local)
    results = SQLExecutionTool(manager).execute_generated_sql("local_wall_clock", sql)
    assert results[0].success
    assert (
        len(results[0].materialized_rows) == 6
    )  # Invalid non-null inputs were not filtered.
    assert sum(row["timestamp"] is None for row in results[0].materialized_rows) == 3
    accounting = results[0].diagnostics["row_accounting"][0]
    assert accounting["invalid_time_rows"] == 3 and accounting["missing_time_rows"] == 0
    assert any(
        issue.blocking for issue in _timestamp_issues(results[0].materialized_rows, {})
    )


def test_a_name_hypothesis_or_missing_provenance_cannot_authorize_units(
    declared_seconds_source,
):
    _, _, schema, blueprint, (table, day, _), _ = declared_seconds_source
    schema.metadata["declared_calendar_compositions"] = {}
    schema.get_table(table).metadata["composite_time_candidates"] = [
        {"date_column": day, "time_column": "untyped"}
    ]
    unchanged, audit = apply_local_clock_policy(schema, blueprint, "preserve_local")
    assert not audit["decisions"][0]["applied"]
    assert unchanged.event_mappings[0].time_contract.timezone_basis == "source"
    schema.metadata["declared_calendar_compositions"] = {
        table: [
            {
                "date_column": day,
                "time_column": "untyped",
                "date_format": "%Y%m%d",
                "time_unit": "integer_seconds_since_midnight",
            }
        ]
    }
    unchanged, audit = apply_local_clock_policy(schema, blueprint, "preserve_local")
    assert not audit["decisions"][0]["applied"]


def test_arithmetic_shift_or_forged_primitive_is_not_a_declared_recipe(
    declared_seconds_source,
):
    _, _, schema, blueprint, (table, day, _), _ = declared_seconds_source
    blueprint.event_mappings[0].timestamp_expression = blueprint.event_mappings[
        0
    ].timestamp_expression.replace("untyped/3600", "(untyped+3600)/3600")
    unchanged, audit = apply_local_clock_policy(schema, blueprint, "preserve_local")
    assert not audit["decisions"][0]["applied"]
    unchanged.event_mappings[
        0
    ].timestamp_expression = f"ocel_calendar_clock({table}.{day},{table}.id,'%Y%m%d')"
    with pytest.raises(ValueError, match="exact declared source contract"):
        SQLGenerationAgent().run(schema, unchanged)
