"""Synthetic expressions and boundary checks for the native size limit."""

import sqlite3

import pytest

from app.agents.attribute_expression import compact_attribute_input
from app.agents.sql_generation import _attribute_text


def original(expression):
    return (
        f"CASE WHEN typeof({expression}) = 'blob' THEN '0x' || "
        f"lower(hex({expression})) ELSE {expression} END"
    )


@pytest.fixture
def database():
    connection = sqlite3.connect(":memory:")
    connection.execute("CREATE TABLE x(id, value)")
    connection.executemany(
        "INSERT INTO x VALUES(?,?)",
        [(1, None), (2, "Text"), (3, 42), (4, 3.25), (5, b"Blob"), (6, "ä")],
    )
    yield connection
    connection.close()


@pytest.mark.parametrize(
    "expression",
    [
        "CAST(x.value AS TEXT)",
        "x.value || ''",
        "CASE WHEN x.id > 3 THEN CAST(x.value AS TEXT) ELSE NULL END",
        "CASE x.id WHEN 1 THEN 'one' WHEN 2 THEN 'two' ELSE 'other' END",
        "COALESCE(CAST(x.value AS TEXT), 'empty')",
        "typeof(x.value)",
        "hex(x.value)",
    ],
)
def test_text_or_null_proof_preserves_all_storage_values_and_condition_else(
    database, expression
):
    normalized, proven, constant = compact_attribute_input(expression)
    assert proven and not constant
    optimized = _attribute_text(expression)
    assert (
        optimized
        == f"CASE WHEN typeof({normalized}) = 'blob' THEN NULL ELSE {normalized} END"
    )
    assert (
        database.execute("SELECT " + original(expression) + " FROM x").fetchall()
        == database.execute("SELECT " + optimized + " FROM x").fetchall()
    )


@pytest.mark.parametrize(
    "expression",
    [
        "x.value",
        "substr(x.value,1,2)",
        "COALESCE(x.value, 'empty')",
        "CASE WHEN x.id=1 THEN 'text' ELSE x.value END",
    ],
)
def test_unknown_blob_capable_expression_keeps_full_conversion(database, expression):
    assert not compact_attribute_input(expression)[1]
    assert _attribute_text(expression) == original(expression)
    assert (
        database.execute("SELECT " + _attribute_text(expression) + " FROM x").fetchall()
        == database.execute("SELECT " + original(expression) + " FROM x").fetchall()
    )


@pytest.mark.parametrize(
    "expression",
    [
        "CAST(random() AS TEXT)",
        "datetime('now')",
        "custom_function(x.value) || ''",
        "CAST(CURRENT_TIMESTAMP AS TEXT)",
    ],
)
def test_unknown_and_volatile_functions_not_rewritten(expression):
    assert compact_attribute_input(expression) == (expression, False, False)
    assert _attribute_text(expression) == original(expression)


@pytest.mark.parametrize("expression", ["'constant'", "NULL", "42"])
def test_only_literal_constants_fold_without_source_or_function_evaluation(
    database, expression
):
    assert _attribute_text(expression) == expression
    assert (
        database.execute("SELECT " + original(expression)).fetchall()
        == database.execute("SELECT " + _attribute_text(expression)).fetchall()
    )


@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_ambiguous_scalar_lookup_choice_and_two_runtime_evaluations_unchanged(
    database, indexed, reverse
):
    database.execute("CREATE TABLE h(id, label)")
    database.executemany(
        "INSERT INTO h VALUES(?,?)", [(1, "First"), (1, "Second"), (2, "Third")]
    )
    if indexed:
        database.execute("CREATE INDEX lookup_desc ON h(id,label DESC)")
    database.execute("PRAGMA reverse_unordered_selects=" + ("ON" if reverse else "OFF"))
    observed = []

    # Test-only observation of builtin LOWER's calls; production uses SQLite's
    # builtin pure LOWER. The lookup is intentionally NOT unique or ordered.
    def lower(value):
        observed.append(value)
        return value.lower() if value is not None else None

    database.create_function("lower", 1, lower)
    expression = "LOWER(((SELECT h.label FROM h WHERE x.id=h.id)))"
    before = database.execute(
        "SELECT " + original(expression) + " FROM x ORDER BY x.id"
    ).fetchall()
    before_calls = list(observed)
    observed.clear()
    after = database.execute(
        "SELECT " + _attribute_text(expression) + " FROM x ORDER BY x.id"
    ).fetchall()
    assert after == before
    assert observed == before_calls and len(observed) == 12
    assert compact_attribute_input(expression)[1]


def test_redundant_scalar_parentheses_only_no_dropped_alias_or_modifiers():
    expression = "((SELECT 'x'))"
    revised, proven, constant = compact_attribute_input(expression)
    assert proven and not constant
    assert revised == "(SELECT 'x')"
    assert compact_attribute_input("((SELECT random()))") == (
        "((SELECT random()))",
        False,
        False,
    )


def test_multiple_statements_never_compacted():
    expression = "'safe'; SELECT 'unsafe'"
    assert compact_attribute_input(expression) == (expression, False, False)


@pytest.mark.parametrize(
    "expression", ["NULL", "'text'", "42", "0.125", "-1", "x'00ff'"]
)
def test_every_sqlite_constant_storage_type_including_blob_is_preserved(
    database, expression
):
    before = database.execute(
        "SELECT " + original(expression) + ", typeof(" + original(expression) + ")"
    ).fetchone()
    revised = _attribute_text(expression)
    after = database.execute(
        "SELECT " + revised + ", typeof(" + revised + ")"
    ).fetchone()
    assert after == before
    if expression.startswith("x'"):
        assert not compact_attribute_input(expression)[2]
        assert revised == original(expression)


def test_native_preview_cap_boundary_is_not_relaxed():
    from sqlglot import parse_one

    from app.domain.models import SchemaContext
    from app.evidence.models import EvidencePolicy
    from app.validation.sql_preview import SQLPreviewExecutor
    from app.validation.sql_preview_complexity import query_complexity

    schema = SchemaContext.model_validate(
        {
            "tables": [
                {"name": "items", "columns": [{"name": "value", "data_type": "TEXT"}]}
            ]
        }
    )
    query = "SELECT " + " + ".join(["items.value"] * 30) + " FROM items"
    exact_cap = query_complexity(
        parse_one(query, read="sqlite"), schema
    ).maximum_ast_nodes

    class ExplainOnly:
        calls = 0

        def explain_readonly_query_plan(self, *args, **kwargs):
            self.calls += 1
            return [{"id": 0, "parent": -1, "detail": "SCAN items"}]

    manager = ExplainOnly()
    executor = SQLPreviewExecutor(manager)
    rejected = executor._gate(
        "fixture",
        schema,
        query,
        EvidencePolicy(max_sql_preview_ast_nodes=exact_cap - 1),
    )
    assert (
        not rejected.allowed and rejected.reason == "preview_ast_node_budget_exceeded"
    )
    assert manager.calls == 0
    allowed = executor._gate(
        "fixture", schema, query, EvidencePolicy(max_sql_preview_ast_nodes=exact_cap)
    )
    assert allowed.allowed and manager.calls == 1
