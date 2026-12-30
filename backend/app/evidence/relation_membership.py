"""Canonical aggregate-only membership template for unindexed key projections."""


def _quoted(value):
    return '"' + value.replace('"', '""') + '"'


def relation_membership_sql(source, source_columns, target, target_columns):
    if not source_columns or len(source_columns) != len(target_columns):
        raise ValueError("Membership requires exact nonempty positional keys.")
    source_values = [f'"s".{_quoted(column)}' for column in source_columns]
    target_values = [f'"t".{_quoted(column)}' for column in target_columns]
    left = ", ".join(source_values)
    if len(source_values) > 1:
        left = f"({left})"
    present = " AND ".join(f"{value} IS NOT NULL" for value in source_values)
    return (
        "SELECT COUNT(*) AS source_non_null_rows, "
        f"COUNT(CASE WHEN {left} IN (SELECT {', '.join(target_values)} "
        f'FROM {_quoted(target)} AS "t") THEN {source_values[0]} END) '
        f'AS matched_source_rows FROM {_quoted(source)} AS "s" '
        f"WHERE {present} LIMIT 1"
    )


def full_membership_projection(query, tree):
    """Permit a full internal set only for the exact two-count compiler template.

    This cannot return raw target rows or add predicates, arbitrary expressions,
    joins, columns or subqueries. All ordinary AST/source/runtime gates still
    apply; only this one internal SELECT needs no output-row LIMIT.
    """
    from sqlglot import exp, parse_one

    if (
        query.probe_type.value not in {"source_overlap", "relation_coverage"}
        or len(query.tables) != 2
        or query.tables[0] == query.tables[1]
        or set(query.columns) != set(query.tables)
        or query.parameters
    ):
        return None
    source, target = query.tables
    try:
        expected = parse_one(
            relation_membership_sql(
                source, query.columns[source], target, query.columns[target]
            ),
            read="sqlite",
        )
    except (TypeError, ValueError):
        return None
    if tree.sql(dialect="sqlite", comments=False) != expected.sql(
        dialect="sqlite", comments=False
    ):
        return None
    selects = list(tree.find_all(exp.Select))
    if len(selects) != 2 or selects[0] is not tree:
        return None
    return selects[1]
