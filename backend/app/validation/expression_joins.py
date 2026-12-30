"""Use only unambiguous, already planned joins for activity and attribute values."""

from sqlglot import exp, parse_one
from sqlglot.errors import ParseError


def expression_joins(blueprint, source_table, expression):
    if not expression:
        return []
    try:
        parsed = parse_one(expression, read="sqlite")
    except ParseError as exc:
        raise ValueError(
            "Activity or attribute expression is not valid SQLite syntax."
        ) from exc
    # Tables in scalar subqueries have their own FROM scope.
    required = {
        c.table
        for c in parsed.find_all(exp.Column)
        if c.table and c.find_ancestor(exp.Select) is None
    } - {source_table}
    chosen = {}
    for target in sorted(required):
        candidates = [
            p
            for p in blueprint.join_paths
            if p.base_table == source_table and any(j.table == target for j in p.joins)
        ]
        # Even two valid alternatives may express different semantics: ask for review.
        alternatives = {
            tuple((j.table, j.condition, j.join_type) for j in p.joins): p
            for p in candidates
        }
        if len(alternatives) != 1:
            raise ValueError(
                f"Value from {target} requires one explicit join path "
                f"rooted at {source_table}."
            )
        path = next(iter(alternatives.values()))
        for step in path.joins:
            if step.table == source_table:
                raise ValueError(
                    "Expression join cannot alias the source table implicitly."
                )
            if step.table in chosen and chosen[step.table] != step:
                raise ValueError("Expression joins contain conflicting table bindings.")
            chosen[step.table] = step
    return list(chosen.values())


def value_expression_inputs(blueprint):
    events = {m.event_type: m for m in blueprint.event_mappings}
    objects = {m.object_type: m for m in blueprint.object_mappings}
    for event in events.values():
        for name in (
            "timestamp_expression",
            "where_condition",
            "event_id_expression",
            "event_source_key_expression",
        ):
            yield (
                f"event:{event.event_type}:{name}",
                event.source_table,
                getattr(event, name),
            )
        yield (
            f"event:{event.event_type}:activity",
            event.source_table,
            event.activity_expression,
        )
    for attribute in blueprint.attribute_mappings:
        owner = (events if attribute.target_scope == "event" else objects).get(
            attribute.target_type
        )
        if owner is not None:
            yield (
                f"attribute:{attribute.target_scope}:{attribute.target_type}:{attribute.attribute_name}",
                owner.source_table,
                attribute.source_expression,
            )
            if attribute.attribute_time_expression:
                yield (
                    "attribute-time:"
                    + attribute.target_type
                    + ":"
                    + attribute.attribute_name,
                    owner.source_table,
                    attribute.attribute_time_expression,
                )


def qualified_references(expression):
    """Resolve physical-table aliases in scalar SELECT scopes, including correlation."""
    try:
        tree = parse_one(expression, read="sqlite")
    except ParseError:
        # Preserve the legacy diagnostic for malformed expressions; execution
        # still has to pass the independent read-only SQL parser.
        import re

        return re.findall(
            r"\b([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)\b", expression
        )
    references = set()
    for column in tree.find_all(exp.Column):
        if not column.table:
            continue
        qualifier = column.table
        scope = column.find_ancestor(exp.Select)
        while scope is not None:
            aliases = {
                table.alias_or_name: table.name
                for table in scope.find_all(exp.Table)
                if table.find_ancestor(exp.Select) is scope
            }
            if qualifier in aliases:
                qualifier = aliases[qualifier]
                break
            scope = scope.find_ancestor(exp.Select)
        references.add((qualifier, column.name))
    return sorted(references)


def is_scalar_expression(expression):
    try:
        tree = parse_one("SELECT " + expression, read="sqlite")
        return isinstance(tree, exp.Select) and len(tree.expressions) == 1
    except ParseError:
        return False


def untransformed_value_column(expression):
    """Identify one physical clock column, including a scalar lookup projection.

    Correlation keys select the row and are not additional clocks. Transformed
    values deliberately return None because their resulting encoding can differ.
    """
    try:
        tree = parse_one(expression, read="sqlite")
    except ParseError:
        return None
    while isinstance(tree, (exp.Paren, exp.Subquery)):
        tree = tree.this
    if isinstance(tree, exp.Column):
        return (tree.table, tree.name) if tree.table else None
    if not isinstance(tree, exp.Select) or len(tree.expressions) != 1:
        return None
    projection = tree.expressions[0]
    if isinstance(projection, exp.Alias):
        projection = projection.this
    if not isinstance(projection, exp.Column) or not projection.table:
        return None
    tables = {
        table.alias_or_name: table.name
        for table in tree.find_all(exp.Table)
        if table.find_ancestor(exp.Select) is tree
    }
    physical_table = tables.get(projection.table)
    return (physical_table, projection.name) if physical_table else None


def value_references(expression):
    """Physical columns contributing to a value, without scalar lookup predicates.

    Lookup keys locate a row; they are not thereby exported as attribute values.
    Keep the general qualified_references helper for full table/key dependencies.
    """
    if not expression:
        return []
    try:
        tree = parse_one(expression, read="sqlite")
    except ParseError:
        return []
    references = set()
    for column in tree.find_all(exp.Column):
        if not column.table:
            continue
        scope = column.find_ancestor(exp.Select)
        if scope is not None and not any(
            projection is column or any(child is column for child in projection.walk())
            for projection in scope.expressions
        ):
            continue
        qualifier = column.table
        current = scope
        while current is not None:
            aliases = {
                table.alias_or_name: table.name
                for table in current.find_all(exp.Table)
                if table.find_ancestor(exp.Select) is current
            }
            if qualifier in aliases:
                qualifier = aliases[qualifier]
                break
            current = current.find_ancestor(exp.Select)
        references.add((qualifier, column.name))
    return sorted(references)
