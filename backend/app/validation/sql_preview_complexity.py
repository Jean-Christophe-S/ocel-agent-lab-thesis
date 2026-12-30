"""Bound independent UNION ALL arms together with their shared query context."""

from dataclasses import dataclass

from sqlglot import exp
from sqlglot.errors import OptimizeError
from sqlglot.optimizer.scope import Scope, traverse_scope


@dataclass(frozen=True)
class QueryComplexity:
    maximum_ast_nodes: int
    maximum_joins: int
    independent_union_count: int
    physical_sources: list[str]
    virtual_functions: list[str]


def query_complexity(tree, schema) -> QueryComplexity:
    references, definitions = {}, {}
    try:
        for scope in traverse_scope(tree):
            if scope.is_cte:
                definitions[id(scope)] = scope.expression.parent
            for node, source in scope.selected_sources.values():
                if (
                    isinstance(node, exp.Table)
                    and isinstance(source, Scope)
                    and source.is_cte
                ):
                    if not node.db and not node.catalog:
                        references[id(node)] = id(source)
    except OptimizeError as exc:
        raise ValueError("preview_source_resolution_failed: " + str(exc)[:200]) from exc
    physical, virtual = set(), set()
    known = {name.casefold(): name for name in schema.table_names}
    for table in tree.find_all(exp.Table):
        if id(table) in references:
            continue
        if isinstance(table.this, exp.Identifier):
            name = table.name.casefold()
            if (
                name not in known
                or table.catalog
                or table.db.casefold() not in {"", "main"}
            ):
                raise ValueError("preview_source_table_out_of_scope")
            physical.add(known[name])
        elif isinstance(table.this, exp.Anonymous):
            function = str(table.this.this).casefold()
            if (
                function != "json_each"
                or len(table.this.expressions) not in {1, 2}
                or table.db
                or table.catalog
                or (
                    len(table.this.expressions) == 2
                    and not isinstance(table.this.expressions[1], exp.Literal)
                )
            ):
                raise ValueError("preview_table_function_rejected")
            virtual.add(function)
        else:
            raise ValueError("preview_table_function_rejected")
    if any(with_.args.get("recursive") for with_ in tree.find_all(exp.With)):
        raise ValueError("preview_recursive_cte_rejected")

    def merge_alternatives(left, right):
        result = dict(left)
        for key, (nodes, joins) in right.items():
            previous = result.get(key, (0, 0))
            result[key] = (max(previous[0], nodes), max(previous[1], joins))
        return bounded(result)

    def bounded(profiles):
        # CTE subset combinations are normally at most 2**3. For intentionally
        # larger CTE policies, fall back to a conservative shared superset rather
        # than permitting an exponential analysis cost or silently dropping work.
        if len(profiles) <= 128:
            return profiles
        return {
            frozenset().union(*profiles): (
                max(value[0] for value in profiles.values()),
                max(value[1] for value in profiles.values()),
            )
        }

    def combine(left, right):
        result = {}
        for lhs, lvalues in left.items():
            for rhs, rvalues in right.items():
                key = lhs | rhs
                value = (lvalues[0] + rvalues[0], lvalues[1] + rvalues[1])
                previous = result.get(key, (0, 0))
                result[key] = (max(previous[0], value[0]), max(previous[1], value[1]))
        return bounded(result)

    def profiles(node):
        dependency = references.get(id(node))
        independent_union = (
            isinstance(node, exp.Union) and node.args.get("distinct") is False
        )
        current = {
            frozenset({dependency}) if dependency is not None else frozenset(): (
                0 if isinstance(node, exp.Paren) or independent_union else 1,
                int(isinstance(node, exp.Join)),
            )
        }
        if isinstance(node, exp.With):
            return current  # Charge only definitions reachable from actual refs.
        if independent_union:
            current = combine(
                current,
                merge_alternatives(profiles(node.this), profiles(node.expression)),
            )
            children = [
                child
                for child in node.iter_expressions()
                if child is not node.this and child is not node.expression
            ]
        else:
            children = node.iter_expressions()
        for child in children:
            current = combine(current, profiles(child))
        return current

    union_count = sum(
        node.args.get("distinct") is False for node in tree.find_all(exp.Union)
    )
    if not union_count:
        nodes = sum(not isinstance(node, exp.Paren) for node in tree.walk())
        joins = len(list(tree.find_all(exp.Join)))
    else:
        dependency_profiles = {
            key: profiles(value) for key, value in definitions.items()
        }
        nodes = joins = 0
        for dependencies, local in profiles(tree).items():
            reachable, pending = set(), list(dependencies)
            total_nodes, total_joins = local
            while pending:
                key = pending.pop()
                if key in reachable:
                    continue
                reachable.add(key)
                choices = dependency_profiles[key]
                # Charge each reachable definition once. Inner alternative CTE
                # dependencies use a conservative union, retaining shared work.
                total_nodes += max(value[0] for value in choices.values())
                total_joins += max(value[1] for value in choices.values())
                pending.extend(frozenset().union(*choices) - reachable)
            nodes, joins = max(nodes, total_nodes), max(joins, total_joins)
    return QueryComplexity(nodes, joins, union_count, sorted(physical), sorted(virtual))


def maximum_plan_branch_steps(plan) -> int:
    """Retain enclosing/shared plan work; UNION ALL sibling arms are alternatives."""
    rows = {row.get("id"): row for row in plan}
    if len(rows) != len(plan) or any(not isinstance(key, int) for key in rows):
        return len(plan)  # Unknown plan format must not reduce the global charge.
    children = {}
    for row in plan:
        children.setdefault(row.get("parent"), []).append(row)

    visited = set()

    def visit(row, active):
        key = row["id"]
        if key in active:
            raise ValueError("preview_query_plan_cycle")
        visited.add(key)
        successors = children.get(key, [])
        costs = [visit(child, active | {key}) for child in successors]
        if str(row.get("detail", "")).upper() == "COMPOUND QUERY" and successors:
            labels = [str(child.get("detail", "")).upper() for child in successors]
            if all(label in {"LEFT-MOST SUBQUERY", "UNION ALL"} for label in labels):
                return 1 + max(costs)
        return 1 + sum(costs)

    roots = [row for row in plan if row.get("parent") not in rows]
    if not roots and plan:
        return len(plan)
    total = sum(visit(row, set()) for row in roots)
    return total if len(visited) == len(plan) else len(plan)
