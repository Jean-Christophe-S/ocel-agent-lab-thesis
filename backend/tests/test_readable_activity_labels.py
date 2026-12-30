"""Readable labels must retain observed distinctions without decoding codes."""

import sqlite3

import pytest
from test_activity_granularity import blueprint, source

from app.domain.models import AttributeMapping
from app.validation.activity_granularity import (
    activity_preservation_issues,
    activity_preservation_report,
)


def contextual_blueprint(expression, *, raw_attribute=True):
    result = blueprint()
    result.event_mappings[0].activity_expression = expression
    if raw_attribute:
        result.attribute_mappings.append(
            AttributeMapping(
                target_scope="event",
                target_type="Occurrence",
                attribute_name="source_action_code",
                source_expression="observations.action_code",
            )
        )
    return result


@pytest.mark.parametrize(
    "expression",
    [
        "'Observation [' || observations.action_code || ']'",
        "'Observation: ' || observations.action_code",
        "(observations.action_code) || ' (observation)'",
        "'Observation [' || (\"observations\".\"action_code\") || ']'",
    ],
)
def test_readable_literal_context_preserves_opaque_codes_and_nulls(expression):
    schema = source(values=("A1", "A2", "a1", " A1", None))
    result = contextual_blueprint(expression)
    assert activity_preservation_issues(schema, result) == []
    report = activity_preservation_report(schema, result)
    assert report["counts"] == {"contextual_raw_activity_preserved": 1}
    assert report["items"][0]["representation_support"]["business_meaning"] == (
        "unverified"
    )
    with sqlite3.connect(":memory:") as connection:
        connection.execute("CREATE TABLE observations(action_code TEXT)")
        connection.executemany(
            "INSERT INTO observations VALUES (?)",
            [(value,) for value in ("A1", "A2", "a1", " A1", None)],
        )
        labels = [
            row[0]
            for row in connection.execute("SELECT " + expression + " FROM observations")
        ]
    assert len(set(labels[:-1])) == 4
    assert labels[-1] is None


@pytest.mark.parametrize(
    "expression",
    [
        "'Observation [' || lower(observations.action_code) || ']'",
        "'Observation [' || trim(observations.action_code) || ']'",
        "'Observation [' || CAST(observations.action_code AS INTEGER) || ']'",
        "'Observation [' || substr(observations.action_code, 1, 1) || ']'",
        "'Observation [' || other.action_code || ']'",
        "'Observation [' || observations.action_code || observations.id",
        "CASE observations.action_code WHEN 'A1' THEN 'Approved' ELSE 'Approved' END",
    ],
)
def test_readability_never_certifies_lossy_or_unrelated_expressions(expression):
    codes = {
        issue.code
        for issue in activity_preservation_issues(
            source(), contextual_blueprint(expression)
        )
    }
    assert "activity_abstraction_undocumented" in codes


def test_contextual_code_requires_independent_raw_provenance_attribute():
    result = contextual_blueprint(
        "'Observation [' || observations.action_code || ']'", raw_attribute=False
    )
    assert "activity_discriminator_unused" in {
        issue.code for issue in activity_preservation_issues(source(), result)
    }


def test_contextual_activity_survives_sql_validation_and_ocel_export(tmp_path):
    """Exercise real compiler, source queries, validators and SQLite exporter."""
    from app.agents.sql_generation import SQLGenerationAgent
    from app.datasets.manager import DatasetManager
    from app.domain.models import ExtractionBlueprint
    from app.ocel.builder import intermediate_tables_from_sql_execution_results
    from app.ocel.exporters import OCELExporter
    from app.validation import (
        MaterializedDataValidator,
        SQLExecutionTool,
        ValidationPipeline,
    )

    folder = tmp_path / "readable_codes"
    folder.mkdir()
    (folder / "dataset.yaml").write_text(
        "id: readable_codes\nname: Readable codes regression\n"
        "description: Small synthetic regression fixture, not an evaluation dataset\n"
        "database: source.sqlite\nsource_type: sqlite\ntables: {}\n",
        encoding="utf-8",
    )
    with sqlite3.connect(folder / "source.sqlite") as connection:
        connection.executescript(
            "CREATE TABLE units(id TEXT PRIMARY KEY);"
            "CREATE TABLE observations("
            "id INTEGER PRIMARY KEY, unit_id TEXT REFERENCES units(id), "
            "action_code TEXT, when_at TEXT, measure REAL, counter INTEGER);"
            "INSERT INTO units VALUES ('unit-1');"
        )
        connection.executemany(
            "INSERT INTO observations VALUES (?, 'unit-1', ?, ?, ?, ?)",
            [
                (index, code, f"2026-01-01T00:00:0{index}Z", index + 0.25, index)
                for index, code in enumerate(("01", "1", "A1", "a1"), start=1)
            ],
        )
    manager = DatasetManager(datasets_root=tmp_path)
    schema = manager.inspect_schema("readable_codes")
    result = ExtractionBlueprint.model_validate(
        {
            "target_process": "Source observations",
            "extraction_scope": "All rows of the two source tables",
            "object_mappings": [
                {
                    "object_type": "Unit",
                    "source_table": "units",
                    "object_id_expression": "units.id",
                    "object_role": "primary",
                }
            ],
            "event_mappings": [
                {
                    "event_type": "Observation",
                    "activity_label": "Observation",
                    "source_table": "observations",
                    "event_id_expression": "'observation:' || observations.id",
                    "event_source_key_expression": "observations.id",
                    "timestamp_expression": "observations.when_at",
                    "time_contract": {
                        "encoding": "iso8601",
                        "timezone": "UTC",
                        "justification": "Every fixture timestamp explicitly carries Z",
                    },
                    "activity_expression": (
                        "'Observation [' || observations.action_code || ']'"
                    ),
                    "occurrence_kind": "observed",
                }
            ],
            "event_to_object_mappings": [
                {
                    "event_type": "Observation",
                    "object_type": "Unit",
                    "object_id_expression": "observations.unit_id",
                    "qualifier": "primary",
                    "qualifier_kind": "object_role",
                    "role_key": "primary",
                    "role_namespace_version": "1.0",
                }
            ],
            "object_to_object_mappings": [],
            "attribute_mappings": [
                {
                    "target_scope": "event",
                    "target_type": "Observation",
                    "attribute_name": name,
                    "source_expression": f"observations.{column}",
                    "semantic_role": role,
                    "temporal_behavior": "event_specific",
                    "scope_rationale": "Value recorded on this observation row",
                    "evidence_references": [f"column:observations.{column}"],
                }
                for name, column, role in [
                    ("source_action_code", "action_code", "descriptive_property"),
                    ("measure", "measure", "measure"),
                    ("counter", "counter", "measure"),
                ]
            ],
            "join_paths": [],
            "filters": [],
            "assumptions": [],
            "uncertainties": ["Source action code meanings are unverified"],
        }
    )
    sql = SQLGenerationAgent().run(schema, result)
    execution = SQLExecutionTool(manager).execute_generated_sql("readable_codes", sql)
    assert all(item.success for item in execution)
    issues = [
        *ValidationPipeline().validate(schema, result, sql, execution).all_issues,
        *MaterializedDataValidator().validate(schema, result, sql, execution),
    ]
    assert not [issue.model_dump() for issue in issues if issue.blocking]
    path = OCELExporter().export_ocel2_sqlite(
        intermediate_tables_from_sql_execution_results(execution),
        tmp_path / "readable_ocel.sqlite",
    )
    expected = {f"Observation [{code}]" for code in ("01", "1", "A1", "a1")}
    with sqlite3.connect(path) as connection:
        assert connection.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
        mapped_types = connection.execute(
            "SELECT ocel_type, ocel_type_map FROM event_map_type"
        ).fetchall()
        assert {name for name, _ in mapped_types} == expected
        assert connection.execute("SELECT COUNT(*) FROM event_object").fetchone() == (
            4,
        )
        exported = {}
        for label, mapped in mapped_types:
            quoted = '"' + ("event_" + mapped).replace('"', '""') + '"'
            raw_code, measure, counter, measure_type, counter_type = connection.execute(
                "SELECT source_action_code, measure, counter, "
                f"typeof(measure), typeof(counter) FROM {quoted}"
            ).fetchone()
            assert label == f"Observation [{raw_code}]"
            assert measure_type == "real" and counter_type == "integer"
            assert measure == counter + 0.25
            exported[raw_code] = (measure, counter)
        assert set(exported) == {"01", "1", "A1", "a1"}
