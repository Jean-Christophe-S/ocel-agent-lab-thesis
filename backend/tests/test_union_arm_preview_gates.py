"""Independent extraction arms remain bounded without weakening shared work."""

import sqlite3

import pytest
from sqlglot import parse_one

from app.domain.models import ColumnInfo, SchemaContext, SQLGenerationResult, TableInfo
from app.evidence.models import EvidencePolicy
from app.validation.sql_preview import SQLPreviewExecutor
from app.validation.sql_preview_complexity import (
    maximum_plan_branch_steps,
    query_complexity,
)


@pytest.fixture
def context():
    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row
    connection.execute("CREATE TABLE items(id INTEGER PRIMARY KEY, payload TEXT)")
    connection.execute("INSERT INTO items VALUES(1, '[\"raw:01\"]')")
    schema = SchemaContext(
        tables=[
            TableInfo(
                name="items",
                row_count=100,
                columns=[
                    ColumnInfo(name="id", data_type="INTEGER"),
                    ColumnInfo(name="payload", data_type="TEXT"),
                ],
            )
        ]
    )

    class Manager:
        def __init__(self):
            self.queries = []

        def explain_readonly_query_plan(self, dataset, query, **limits):
            self.queries.append(query)
            return [
                dict(row) for row in connection.execute("EXPLAIN QUERY PLAN " + query)
            ]

    yield connection, schema, Manager()
    connection.close()


def test_many_simple_union_arms_pass_while_global_diagnostics_are_retained(context):
    connection, schema, manager = context
    query = " UNION ALL ".join(f"SELECT id, {i} AS part FROM items" for i in range(100))
    policy = EvidencePolicy(
        max_sql_preview_ast_nodes=40,
        max_sql_preview_joins=0,
        max_sql_preview_plan_steps=10,
    )
    gate = SQLPreviewExecutor(manager)._gate("fixture", schema, query, policy)
    assert gate.allowed
    assert gate.ast_node_count > policy.max_sql_preview_ast_nodes
    assert gate.query_plan_step_count > policy.max_sql_preview_plan_steps
    assert gate.maximum_unit_ast_nodes <= policy.max_sql_preview_ast_nodes
    assert gate.maximum_unit_plan_steps <= policy.max_sql_preview_plan_steps
    assert len(gate.query_plan) == gate.query_plan_step_count
    assert gate.independent_union_count == 99
    assert manager.queries == [query]  # Explain the unchanged query once.
    assert len(connection.execute(query).fetchall()) == 100


def test_one_complex_arm_is_not_hidden_by_many_simple_arms(context):
    _, schema, manager = context
    complex_expression = " + ".join("id" for _ in range(30))
    query = f"SELECT {complex_expression} FROM items UNION ALL SELECT id FROM items"
    gate = SQLPreviewExecutor(manager)._gate(
        "fixture",
        schema,
        query,
        EvidencePolicy(max_sql_preview_ast_nodes=40),
    )
    assert not gate.allowed
    assert gate.reason == "preview_ast_node_budget_exceeded"
    assert manager.queries == []


@pytest.mark.parametrize("location", ["arm", "outer", "cte", "chained_cte"])
def test_join_context_and_transitive_cte_work_remain_charged(context, location):
    _, schema, manager = context
    joined = (
        "SELECT a.id FROM items a JOIN items b ON a.id=b.id JOIN items c ON b.id=c.id"
    )
    queries = {
        "arm": joined + " UNION ALL SELECT id FROM items",
        "outer": "SELECT u.id FROM (SELECT id FROM items "
        "UNION ALL SELECT id FROM items) u "
        "JOIN items b ON u.id=b.id JOIN items c ON b.id=c.id",
        "cte": f"SELECT * FROM (WITH c AS({joined}) SELECT * FROM c "
        "UNION ALL SELECT id FROM items)",
        "chained_cte": "SELECT * FROM (WITH a AS(SELECT x.id FROM items x "
        "JOIN items y ON x.id=y.id),"
        "b AS(SELECT a.id FROM a JOIN items z ON a.id=z.id) "
        "SELECT * FROM b UNION ALL SELECT id FROM items)",
    }
    gate = SQLPreviewExecutor(manager)._gate(
        "fixture",
        schema,
        queries[location],
        EvidencePolicy(max_sql_preview_joins=1),
    )
    assert not gate.allowed
    assert gate.reason == "preview_join_budget_exceeded"
    assert gate.maximum_unit_joins == 2
    assert manager.queries == []


@pytest.mark.parametrize(
    "policy,query,reason",
    [
        (
            EvidencePolicy(max_sql_preview_estimated_source_rows=1),
            "SELECT id FROM items UNION ALL SELECT id FROM items LIMIT 1",
            "preview_estimated_scan_budget_exceeded",
        ),
        (
            EvidencePolicy(max_ctes_per_query=0),
            "SELECT * FROM(WITH c AS(SELECT id FROM items) SELECT * FROM c "
            "UNION ALL SELECT id FROM items)",
            "preview_cte_budget_exceeded",
        ),
        (
            EvidencePolicy(max_subquery_depth=0),
            "SELECT * FROM(SELECT id FROM items UNION ALL SELECT id FROM items)",
            "preview_subquery_depth_exceeded",
        ),
        (
            EvidencePolicy(),
            "SELECT a.id FROM items a CROSS JOIN items b "
            "UNION ALL SELECT id FROM items",
            "preview_cross_or_natural_join_rejected",
        ),
    ],
)
def test_global_noncomplexity_guards_still_apply(context, policy, query, reason):
    _, schema, manager = context
    gate = SQLPreviewExecutor(manager)._gate("fixture", schema, query, policy)
    assert not gate.allowed
    assert gate.reason == reason
    assert manager.queries == []


def test_compiler_json_each_is_virtual_and_literal_values_are_preserved(context):
    connection, schema, manager = context
    query = "SELECT r.value FROM items JOIN json_each(items.payload) r ON 1=1 "
    query += "UNION ALL SELECT 'unchanged'"
    gate = SQLPreviewExecutor(manager)._gate("fixture", schema, query, EvidencePolicy())
    assert gate.allowed
    assert gate.source_tables == ["items"]
    assert gate.virtual_table_functions == ["json_each"]
    assert [row[0] for row in connection.execute(query)] == ["raw:01", "unchanged"]


@pytest.mark.parametrize(
    "query,reason",
    [
        ("SELECT * FROM json_tree('[1]')", "preview_table_function_rejected"),
        (
            "SELECT * FROM unknown_table_function('x')",
            "preview_table_function_rejected",
        ),
        (
            "SELECT * FROM json_each('[]', id) JOIN items ON 1=1",
            "preview_table_function_rejected",
        ),
        (
            "SELECT id FROM hidden UNION ALL SELECT id FROM items",
            "preview_source_table_out_of_scope",
        ),
        (
            "SELECT * FROM(WITH hidden AS(SELECT id FROM items) "
            "SELECT * FROM hidden) UNION ALL SELECT * FROM hidden",
            "preview_source_table_out_of_scope",
        ),
        (
            "SELECT * FROM(WITH RECURSIVE c AS(SELECT 1 UNION ALL SELECT * FROM c) "
            "SELECT * FROM c)",
            "preview_recursive_cte_rejected",
        ),
    ],
)
def test_scope_and_virtual_function_rejections_precede_explain(context, query, reason):
    _, schema, manager = context
    with pytest.raises(ValueError, match=reason):
        SQLPreviewExecutor(manager)._gate("fixture", schema, query, EvidencePolicy())
    assert manager.queries == []


def test_distinct_union_has_no_independent_arm_discount(context):
    _, schema, manager = context
    query = " UNION ".join(f"SELECT id, {i} FROM items" for i in range(10))
    gate = SQLPreviewExecutor(manager)._gate(
        "fixture",
        schema,
        query,
        EvidencePolicy(max_sql_preview_ast_nodes=40),
    )
    assert not gate.allowed
    assert gate.complexity_accounting == "whole_statement"
    assert gate.maximum_unit_ast_nodes == gate.ast_node_count


def test_reachable_cte_expression_size_is_charged(context):
    _, schema, _ = context
    expression = " + ".join("id" for _ in range(30))
    complexity = query_complexity(
        parse_one(
            f"SELECT * FROM(WITH c AS(SELECT {expression} AS id FROM items) "
            "SELECT id FROM c UNION ALL SELECT id FROM items)",
            read="sqlite",
        ),
        schema,
    )
    assert complexity.maximum_ast_nodes > 100


def test_plan_discount_keeps_shared_work_and_refuses_distinct_discount():
    plan = [
        {"id": 1, "parent": 0, "detail": "MATERIALIZE c"},
        {"id": 2, "parent": 1, "detail": "SCAN items"},
        {"id": 3, "parent": 0, "detail": "COMPOUND QUERY"},
        {"id": 4, "parent": 3, "detail": "LEFT-MOST SUBQUERY"},
        {"id": 5, "parent": 4, "detail": "SCAN c"},
        {"id": 6, "parent": 3, "detail": "UNION ALL"},
        {"id": 7, "parent": 6, "detail": "SCAN items"},
    ]
    assert maximum_plan_branch_steps(plan) == 5  # Shared materialization + one arm.
    plan[5]["detail"] = "UNION USING TEMP B-TREE"
    assert maximum_plan_branch_steps(plan) == len(plan)


def test_truncated_or_expensive_plan_remains_blocking(context):
    _, schema, manager = context
    manager.explain_readonly_query_plan = lambda *_, **limits: (
        [{"detail": "SCAN items"}] * 2000
    )
    gate = SQLPreviewExecutor(manager)._gate(
        "fixture",
        schema,
        "SELECT id FROM items UNION ALL SELECT id FROM items",
        EvidencePolicy(),
    )
    assert not gate.allowed
    assert gate.reason == "preview_query_plan_incomplete"
    assert not gate.query_plan_complete


@pytest.mark.parametrize(
    "query",
    [
        "SELECT * FROM items a JOIN items a ON a.id=a.id UNION ALL SELECT * FROM items",
        "SELECT * FROM items WHERE (",
    ],
)
def test_invalid_syntax_or_duplicate_scope_becomes_a_blocking_report(context, query):
    _, schema, manager = context
    report = SQLPreviewExecutor(manager).run(
        "fixture",
        schema,
        SQLGenerationResult(mode="deterministic", generated_sql_statements=[query]),
        EvidencePolicy(),
    )
    assert not report.statements[0].gate.allowed
    assert report.issues[0].blocking
    assert manager.queries == []
