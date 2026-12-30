"""Compiler grouping preserves every independent extraction arm in real SQLite."""

import sqlite3
from collections import Counter

import pytest
from sqlglot import exp, parse_one

from app.agents.sql_generation import SQLGenerationAgent, _intermediate_sql
from app.domain.models import (
    AttributeMapping,
    ColumnInfo,
    EventMapping,
    ExtractionBlueprint,
    SchemaContext,
    TableInfo,
)
from app.evidence.models import EvidencePolicy
from app.validation.sql_preview import SQLPreviewExecutor


@pytest.fixture
def context():
    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row
    connection.executescript("""
        CREATE TABLE items(id INTEGER, payload TEXT);
        INSERT INTO items VALUES(1, 'same'), (1, 'same'), (2, NULL), (NULL, 'skip');
    """)
    schema = SchemaContext(tables=[TableInfo(
        name="items", row_count=4,
        columns=[ColumnInfo(name="id", data_type="INTEGER"),
                 ColumnInfo(name="payload", data_type="TEXT")],
    )])

    class Manager:
        def explain_readonly_query_plan(self, dataset, query, **limits):
            return [
                dict(row) for row in connection.execute("EXPLAIN QUERY PLAN " + query)
            ]

    yield connection, schema, SQLPreviewExecutor(Manager())
    connection.close()


def test_over_500_arms_preserve_duplicates_names_nulls_and_native_values(context):
    connection, schema, preview = context
    branches = ["SELECT id AS identity, payload AS value FROM items"] * 601
    with pytest.raises(sqlite3.OperationalError, match="too many terms"):
        connection.execute(" UNION ALL ".join(branches))
    query = _intermediate_sql("synthetic", branches, ["identity", "value"])
    cursor = connection.execute(query)
    assert [column[0] for column in cursor.description] == ["identity", "value"]
    assert Counter(tuple(row) for row in cursor) == {
        (1, "same"): 1202, (2, None): 601, (None, "skip"): 601,
    }
    gate = preview._gate("synthetic", schema, query, EvidencePolicy())
    assert gate.allowed
    assert gate.independent_union_count == 600
    assert gate.maximum_unit_ast_nodes < 40
    assert gate.query_plan_step_count > 1000


@pytest.mark.parametrize("event_count,attribute_count", [(301, 2), (7, 86)])
def test_large_blueprint_compiles_all_mappings_with_default_preview_limits(
    context, event_count, attribute_count,
):
    connection, schema, preview = context
    events = [EventMapping(
        event_type=f"Event {index}", activity_label=f"Event {index}",
        source_table="items", event_id_expression=f"'{index}:' || items.id",
        timestamp_expression="items.id",
    ) for index in range(event_count)]
    attributes = [(f"attribute_{index}", ("id", "payload")[index % 2])
                  for index in range(attribute_count)]
    blueprint = ExtractionBlueprint(
        target_process="Synthetic observations", extraction_scope="All observed rows",
        object_mappings=[], event_mappings=events, event_to_object_mappings=[],
        object_to_object_mappings=[], join_paths=[], filters=[], assumptions=[],
        uncertainties=[], attribute_mappings=[AttributeMapping(
            target_scope="event", target_type=event.event_type,
            attribute_name=name, source_expression=f"items.{column}",
        ) for event in events for name, column in attributes],
    )
    result = SQLGenerationAgent().run(schema, blueprint)
    for statement in result.extraction_plan.statements:
        gate = preview._gate("synthetic", schema, statement.sql, EvidencePolicy())
        assert gate.allowed
    statement = next(s for s in result.extraction_plan.statements
                     if s.intermediate_table == "event_attributes")
    rows = Counter(tuple(row) for row in connection.execute(statement.sql))
    expected = Counter()
    for index in range(event_count):
        for identity, payload in [(1, "same"), (1, "same"), (2, None)]:
            for name, column in attributes:
                value = identity if column == "id" else payload
                expected[(f"{index}:{identity}", name, value)] += 1
    assert rows == expected
    assert len(list(parse_one(statement.sql, read="sqlite").find_all(exp.Union))) == 601


@pytest.mark.parametrize("violation", ["ast", "joins", "depth", "source_rows", "plan"])
def test_nested_compounds_keep_existing_gates(context, violation):
    _, schema, preview = context
    branch = "SELECT id FROM items"
    policies = {
        "ast": EvidencePolicy(max_sql_preview_ast_nodes=40),
        "joins": EvidencePolicy(max_sql_preview_joins=0),
        "depth": EvidencePolicy(max_subquery_depth=0),
        "source_rows": EvidencePolicy(max_sql_preview_estimated_source_rows=1),
        "plan": EvidencePolicy(max_sql_preview_plan_steps=1),
    }
    reasons = {
        "ast": "preview_ast_node_budget_exceeded",
        "joins": "preview_join_budget_exceeded",
        "depth": "preview_subquery_depth_exceeded",
        "source_rows": "preview_estimated_scan_budget_exceeded",
        "plan": "preview_query_plan_step_budget_exceeded",
    }
    branches = [branch] * 601
    if violation == "ast":
        branches[-1] = "SELECT " + " + ".join(["id"] * 30) + " FROM items"
    if violation == "joins":
        branches[-1] = "SELECT a.id FROM items a JOIN items b ON a.id=b.id"
    query = _intermediate_sql("synthetic", branches, ["id"])
    gate = preview._gate("synthetic", schema, query, policies[violation])
    assert not gate.allowed
    assert gate.reason == reasons[violation]
