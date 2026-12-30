import sqlite3

import pytest
from test_context_contracts import inputs

from app.agents.sql_generation import _event_attributes_sql, _events_sql
from app.domain.models import AttributeMapping, JoinPath, JoinStep
from app.validation.expression_joins import expression_joins
from app.validation.validators import BlueprintConsistencyValidator


def test_planned_cross_table_activity_and_attribute_values_are_executable():
    schema, _, blueprint = inputs()
    event = blueprint.event_mappings[0]
    event.source_table = "observations"
    event.event_id_expression = "'event:' || observations.id"
    event.event_source_key_expression = "observations.id"
    event.timestamp_expression = "observations.time"
    event.where_condition = None
    event.activity_label = "Observation"
    event.activity_expression = "kinds.name"
    blueprint.event_to_object_mappings = []
    blueprint.object_to_object_mappings = []
    blueprint.attribute_mappings = []
    blueprint.event_mappings = [event]
    blueprint.join_paths = [
        JoinPath(
            name="kind",
            base_table="observations",
            joins=[
                JoinStep(
                    table="kinds",
                    condition="observations.kind_id = kinds.id",
                    join_type="left",
                )
            ],
        )
    ]
    blueprint.attribute_mappings = [
        AttributeMapping(
            target_scope="event",
            target_type=event.event_type,
            attribute_name="kind",
            source_expression="kinds.name",
        )
    ]
    with sqlite3.connect(":memory:") as db:
        db.executescript("""
            CREATE TABLE observations(id INTEGER, kind_id INTEGER, time TEXT);
            CREATE TABLE kinds(id INTEGER PRIMARY KEY, name TEXT);
            INSERT INTO kinds VALUES (1, 'Switch'), (2, 'Observe');
            INSERT INTO observations VALUES (1,1,'2026-01-01T00:00:00Z'),
                (2,2,'2026-01-01T00:00:01Z');
        """)
        rows = db.execute(_events_sql(schema, blueprint)).fetchall()
        assert [r[2] for r in rows] == ["Observation [Switch]", "Observation [Observe]"]
        assert len({r[0] for r in rows}) == 2
        attrs = db.execute(_event_attributes_sql(blueprint)).fetchall()
        assert sorted((r[1], r[2]) for r in attrs) == [
            ("kind", "Observe"),
            ("kind", "Switch"),
            ("ocel_raw_activity", "Observe"),
            ("ocel_raw_activity", "Switch"),
        ]
    assert (
        expression_joins(
            blueprint,
            "observations",
            "(SELECT name FROM kinds WHERE kinds.id = observations.kind_id)",
        )
        == []
    )
    competing = blueprint.join_paths[0].model_copy(deep=True)
    competing.name = "other"
    competing.joins[0].condition = "observations.id = kinds.id"
    blueprint.join_paths.append(competing)
    with pytest.raises(ValueError, match="one explicit"):
        expression_joins(blueprint, "observations", "kinds.name")
    schema, _, invalid_blueprint = inputs()
    invalid_blueprint.event_mappings[0].activity_expression = "unknown_labels.label"
    issues = BlueprintConsistencyValidator().validate(schema, invalid_blueprint)
    assert any(
        i.code == "value_expression_join_unresolved" and i.blocking for i in issues
    )


def test_alias_references_validate_actual_source_columns_and_ignore_literals():
    from app.validation.expression_joins import qualified_references
    from app.validation.validators import _validate_expression_references

    expression = "(SELECT f.time_sec FROM frames f WHERE f.frame = cells.frame)"
    references = qualified_references(expression)
    assert references == [
        ("cells", "frame"),
        ("frames", "frame"),
        ("frames", "time_sec"),
    ]
    assert qualified_references("'not_a_table.not_a_column'") == []
    kwargs = dict(
        known_tables={"frames", "cells"},
        known_columns={"frames": {"frame", "time_sec"}, "cells": {"frame"}},
        issue_prefix="clock",
        location="event.time",
    )
    assert not _validate_expression_references(expression=expression, **kwargs)
    issues = _validate_expression_references(
        expression=expression.replace("f.time_sec", "f.missing"), **kwargs
    )
    assert issues and all(i.blocking for i in issues)


def test_comma_separated_source_key_is_repaired_to_one_scalar_expression():
    from app.validation import (
        apply_blueprint_repair_plan,
        deterministic_evidence_guided_repair_plan,
    )
    from app.validation.expression_joins import is_scalar_expression

    schema, _, blueprint = inputs()
    event = blueprint.event_mappings[0]
    table = schema.get_table(event.source_table)
    keys = [column.name for column in table.columns][:2]
    table.primary_key = keys
    event.event_source_key_expression = ", ".join(f"{table.name}.{key}" for key in keys)
    issues = BlueprintConsistencyValidator().validate(schema, blueprint)
    assert any(
        i.code == "event_source_identity_not_primary_key" and i.blocking for i in issues
    )
    plan = deterministic_evidence_guided_repair_plan(schema, blueprint, issues)
    repaired, _ = apply_blueprint_repair_plan(blueprint, plan)
    assert is_scalar_expression(repaired.event_mappings[0].event_source_key_expression)
    assert not any(
        i.code == "event_source_identity_not_primary_key" and i.blocking
        for i in BlueprintConsistencyValidator().validate(schema, repaired)
    )
