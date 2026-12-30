"""Opt-in serialization of grounded calendar wall clocks, never timezone inference."""

import re
import sqlite3
from datetime import datetime

from sqlglot import exp, parse_one

from app.evidence.signatures import stable_signature
from app.validation.calendar_compositions import (
    calendar_clock,
    calendar_expression,
    matched_calendar_composition,
)
from app.validation.timestamps import normalize_timestamp

RAW_CLOCK = "ocel_raw_local_clock"
TIME_BASIS = "ocel_time_basis"
CLOCK_SCOPE = "ocel_clock_scope"
LOCAL_CLOCK_LIMIT = (
    "UTC-shaped local coordinates do not establish source UTC. Cross-clock "
    "ordering and durations remain uncertain; DST and timezone changes are unknown."
)


def policy_context(policy):
    return {
        "policy": policy,
        "serialization_coordinate": "UTC" if policy == "preserve_local" else None,
        "interpretation": LOCAL_CLOCK_LIMIT,
        "constraints": (
            "Only already typed, source-grounded ISO/formatted calendar clocks "
            "with parseable inspected values are eligible. Do not guess numeric "
            "units, source zones, dates, lifecycle events or event ordering. "
            "Leave source timezone null; the controller applies and audits the policy."
        ),
    }


def clock_signature(mapping):
    return stable_signature(
        {
            "source_table": mapping.source_table,
            "timestamp_expression": mapping.timestamp_expression,
            "time_contract": mapping.time_contract.model_dump(mode="json"),
        }
    )


def apply_local_clock_policy(schema, blueprint, policy):
    """Copy a blueprint, record each decision, leave unsupported clocks untouched.

    Verification is bounded sample evidence, not proof that every row parses.
    The ordinary full-result row audit still rejects or reports invalid values.
    No queries are sent to the source database and no row predicate is changed.
    """
    result = blueprint.model_copy(deep=True)
    before = stable_signature(blueprint.model_dump(mode="json"))
    decisions, approved = [], {}
    for mapping in result.event_mappings:
        contract = mapping.time_contract
        if not contract or contract.encoding not in {"iso8601", "formatted"}:
            continue
        if contract.timezone is not None:
            continue  # Explicit source zones remain unchanged.
        if policy != "preserve_local":
            if contract.timezone_basis == "local_coordinate":
                raise ValueError(
                    "Local-clock coordinates are disabled by strict policy."
                )
            continue
        composition = matched_calendar_composition(schema, mapping)
        original_expression = mapping.timestamp_expression
        if composition is not None:
            mapping.timestamp_expression = calendar_expression(
                mapping.source_table, composition
            )
        # Recheck controller/LLM-supplied markers; markers are never evidence.
        values, reason = _inspected_clock_values(schema, mapping)
        if not values:
            mapping.timestamp_expression = original_expression
            decisions.append(
                {"event_type": mapping.event_type, "applied": False, "reason": reason}
            )
            if contract.timezone_basis == "local_coordinate":
                raise ValueError(
                    "Local-clock contract lacks inspected calendar evidence."
                )
            continue
        candidate = contract.model_copy(
            update={
                "timezone_basis": "local_coordinate",
                "serialization_coordinate": "UTC",
            }
        )
        naive = 0
        for value in values:
            try:
                parsed = (
                    datetime.strptime(str(value), candidate.format)
                    if candidate.encoding == "formatted"
                    else datetime.fromisoformat(str(value).replace("Z", "+00:00"))
                )
            except (ValueError, TypeError):
                parsed = None
            if (
                parsed is None
                or normalize_timestamp(value, candidate.model_dump_json()) is None
            ):
                reason = (
                    "An inspected non-null value does not match the declared "
                    "calendar format."
                )
                break
            naive += parsed.tzinfo is None
        else:
            if naive:
                mapping.time_contract = candidate
                approved[mapping.event_type] = clock_signature(mapping)
                decisions.append(
                    {
                        "event_type": mapping.event_type,
                        "applied": True,
                        "encoding": candidate.encoding,
                        "format": candidate.format,
                        "source_timezone": None,
                        "timezone_basis": "local_coordinate",
                        "serialization_coordinate": "UTC",
                        "sample_values_checked": len(values),
                        "sample_naive_values": naive,
                        "timestamp_expression": mapping.timestamp_expression,
                        "invalid_policy_unchanged": candidate.invalid_policy,
                        "clock_signature": approved[mapping.event_type],
                        **_lookup_clock_audit(schema, mapping),
                        **(
                            {
                                (
                                    "inferred_calendar_composition"
                                    if mapping.calendar_composition is not None
                                    else "declared_calendar_composition"
                                ): composition.model_dump(mode="json"),
                                "original_timestamp_expression": original_expression,
                                "full_row_invalid_values_rejected": True,
                            }
                            if composition is not None
                            else {}
                        ),
                        "reason": (
                            "Explicit run policy and inspected calendar values; "
                            "not source UTC evidence."
                        ),
                    }
                )
                continue
            reason = "Inspected values already carry explicit offsets; unchanged."
        decisions.append(
            {"event_type": mapping.event_type, "applied": False, "reason": reason}
        )
        mapping.timestamp_expression = original_expression
        if contract.timezone_basis == "local_coordinate":
            raise ValueError(
                "Local-clock contract is not supported by inspected values."
            )
    schema.metadata["local_clock_policy"] = policy_context(policy)
    schema.metadata["local_clock_contracts"] = approved
    audit = {
        "policy": policy,
        "controller": "local_clock_serialization_v2",
        "blueprint_before_signature": before,
        "blueprint_after_signature": stable_signature(result.model_dump(mode="json")),
        "decisions": decisions,
        "interpretation": LOCAL_CLOCK_LIMIT,
        "source_queries": 0,
        "row_predicates_changed": False,
    }
    return result, audit


def validate_local_clock_authorization(schema, blueprint):
    """The compiler requires opt-in policy plus controller-verified exact clock."""
    policy = schema.metadata.get("local_clock_policy", {})
    approved = schema.metadata.get("local_clock_contracts", {})
    for mapping in blueprint.event_mappings:
        if (
            mapping.time_contract
            and mapping.time_contract.timezone_basis == "local_coordinate"
        ):
            if (
                not isinstance(policy, dict)
                or policy.get("policy") != "preserve_local"
                or approved.get(mapping.event_type) != clock_signature(mapping)
            ):
                raise ValueError(
                    "Local-clock coordinates lack explicit controller authorization."
                )
    for attribute in blueprint.attribute_mappings:
        if (
            attribute.attribute_time_contract
            and attribute.attribute_time_contract.timezone_basis == "local_coordinate"
        ):
            raise ValueError(
                "Local-coordinate attribute change clocks are not supported."
            )


def _inspected_clock_values(schema, mapping):
    contract = mapping.time_contract
    if contract.encoding == "formatted":
        directives = set(re.findall(r"%[A-Za-z]", contract.format or ""))
        if not (
            directives & {"%Y", "%y"}
            and (
                "%j" in directives
                or (directives & {"%m", "%b", "%B"} and "%d" in directives)
            )
        ):
            return (
                [],
                "Format lacks calendar date components; no dates will be invented.",
            )
    try:
        tree = parse_one(
            "SELECT " + mapping.timestamp_expression, read="sqlite"
        ).expressions[0]
    except ValueError:
        return [], "Clock expression could not be inspected."
    lookup = _functional_calendar_lookup(schema, mapping, tree)
    if lookup is not None:
        table, projection = lookup
        # Inspect the existing parent clock, not a fabricated child sample or
        # a rewritten lookup. Full execution still checks missing/invalid rows.
        return _inspected_clock_values(
            schema,
            mapping.model_copy(update={
                "source_table": table.name,
                "timestamp_expression": projection.sql(dialect="sqlite"),
            }),
        )
    columns = list(tree.find_all(exp.Column))
    if not columns or any(
        c.table != mapping.source_table or c.name not in schema.column_names(c.table)
        for c in columns
    ):
        return [], "Clock must refer to inspected columns of its source table."
    if any(
        isinstance(node, (exp.Select, exp.Subquery, exp.AggFunc, exp.Case))
        for node in tree.walk()
    ):
        return [], "Row-choice and aggregate clocks require separate evidence."
    # Parsing a constructed date is not proof that its calendar components
    # came from the source. Permit only source components and structural
    # formatting; a partial literal year or midnight must not earn approval.
    composition = matched_calendar_composition(schema, mapping)
    if composition is None and not _source_calendar_assembly(tree):
        return (
            [],
            "Clock assembly must preserve source components without literal "
            "calendar values, clock arithmetic or invented timezone markers.",
        )
    samples = (schema.get_table(mapping.source_table).sample_rows or [])[:25]
    if not samples:
        return [], "No inspected source calendar values are available."
    if composition is not None and any(
        row.get(composition.date_column) is not None
        and row.get(composition.time_column) is not None
        and calendar_clock(
            row[composition.date_column],
            row[composition.time_column],
            composition.date_format,
        )
        is None
        for row in samples
    ):
        return (
            [],
            "An inspected declared calendar composition has invalid source components.",
        )
    refs = sorted({c.name for c in columns})

    def quote(value):
        return '"' + value.replace('"', '""') + '"'

    with sqlite3.connect(":memory:") as connection:
        connection.create_function(
            "ocel_calendar_clock", 3, calendar_clock, deterministic=True
        )
        connection.execute(
            f"CREATE TABLE {quote(mapping.source_table)} "
            f"({', '.join(map(quote, refs))})"
        )
        rows = [tuple(row.get(key) for key in refs) for row in samples]
        if any(isinstance(value, (dict, list)) for row in rows for value in row):
            return [], "Inspected source clock components are not scalar values."
        connection.executemany(
            f"INSERT INTO {quote(mapping.source_table)} "
            f"VALUES ({','.join('?' for _ in refs)})",
            rows,
        )
        # Only bounded inspected values, never the registered source connection.
        try:
            values = [
                row[0]
                for row in connection.execute(
                    f"SELECT {mapping.timestamp_expression} "
                    f"FROM {quote(mapping.source_table)}"
                )
                if row[0] is not None
            ]
        except sqlite3.Error:
            return [], "Clock composition is unsupported in the inspected sample."
    return values, "Only missing inspected clock values are available."


def _functional_calendar_lookup(schema, mapping, tree):
    """A calendar projection from exactly one parent selected by its whole PK.

    A declared FK is unnecessary for a pre-existing lookup: the complete target
    primary key proves at-most-one row. No LIMIT, aggregate, extra predicate,
    missing key, nested query or arbitrary first-row choice earns approval.
    """
    while isinstance(tree, (exp.Subquery, exp.Paren)):
        tree = tree.this
    if not isinstance(tree, exp.Select) or len(tree.expressions) != 1:
        return None
    if any(value for key, value in tree.args.items()
           if key not in {"expressions", "from_", "where"}):
        return None
    source = tree.args.get("from_")
    parent = source.this if isinstance(source, exp.From) else None
    where = tree.args.get("where")
    if (not isinstance(parent, exp.Table) or parent.db or parent.catalog
        or parent.name not in schema.table_names
        or parent.name == mapping.source_table
        or parent.alias_or_name == mapping.source_table
        or mapping.source_table not in schema.table_names
        or not isinstance(where, exp.Where)):
        return None
    target = schema.get_table(parent.name)
    if not target.primary_key:
        return None

    def terms(node):
        while isinstance(node, exp.Paren):
            node = node.this
        if isinstance(node, exp.And):
            return [*terms(node.this), *terms(node.expression)]
        return [node]

    bound = []
    for term in terms(where.this):
        if not isinstance(term, exp.EQ):
            return None
        left, right = term.this, term.expression
        if not isinstance(left, exp.Column) or not isinstance(right, exp.Column):
            return None
        if right.table == parent.alias_or_name:
            left, right = right, left
        if (left.table != parent.alias_or_name
            or right.table != mapping.source_table
            or left.name not in target.primary_key
            or right.name not in schema.column_names(mapping.source_table)):
            return None
        bound.append(left.name)
    if (len(bound) != len(target.primary_key)
        or set(bound) != set(target.primary_key)):
        return None
    projection = tree.expressions[0].copy()
    if isinstance(projection, exp.Alias):
        projection = projection.this
    columns = list(projection.find_all(exp.Column))
    if not columns or any(
        c.table != parent.alias_or_name
        or c.name not in schema.column_names(target.name)
        for c in columns
    ) or not _source_calendar_assembly(projection):
        return None
    for column in columns:
        column.set("table", exp.to_identifier(target.name))
    return target, projection


def _lookup_clock_audit(schema, mapping):
    tree = parse_one(
        "SELECT " + mapping.timestamp_expression, read="sqlite"
    ).expressions[0]
    lookup = _functional_calendar_lookup(schema, mapping, tree)
    if lookup is None:
        return {}
    table, projection = lookup
    return {"functional_parent_clock": {
        "table": table.name, "primary_key": table.primary_key,
        "projection": projection.sql(dialect="sqlite"),
        "row_choice": "complete_target_primary_key", "source_queries": 0,
        "missing_parent_rows": "remain subject to full-result validation",
    }}


def _source_calendar_assembly(node):
    """Recognize source-derived calendar formatting, not arbitrary SQL math.

    Source columns and substring indices can preserve observed components.
    Literal separators and printf widths arrange them. No literal may supply a
    year, date, time or timezone, and every printf value must contain a source
    column. Sample parsing remains bounded evidence, never full-row proof.
    """
    if isinstance(node, exp.Column):
        return True  # Exact source-table/column scope is checked by the caller.
    if isinstance(node, exp.Paren):
        return _source_calendar_assembly(node.this)
    if isinstance(node, exp.Literal):
        return _calendar_separator(node)
    if isinstance(node, exp.DPipe):
        return _source_calendar_assembly(node.this) and _source_calendar_assembly(
            node.expression
        )
    if isinstance(node, exp.Concat):
        return bool(node.expressions) and all(
            _source_calendar_assembly(value) for value in node.expressions
        )
    if isinstance(node, exp.Cast):
        return (
            str(node.args["to"].this).upper() in {"DTYPE.TEXT", "TYPE.TEXT", "TEXT"}
            and _source_calendar_assembly(node.this)
            and not any(node.args.get(key) for key in ("format", "default", "action"))
        )
    if isinstance(node, exp.Substring):
        return (
            _source_calendar_assembly(node.this)
            and _substring_index(node.args.get("start"))
            and (
                node.args.get("length") is None
                or _substring_index(node.args["length"], nonnegative=True)
            )
        )
    if isinstance(node, exp.Trim):
        return _source_calendar_assembly(node.this) and (
            node.args.get("expression") is None
            or _calendar_separator(node.args["expression"])
        )
    if isinstance(node, exp.Replace):
        return (
            _source_calendar_assembly(node.this)
            and _calendar_separator(node.args.get("expression"))
            and _calendar_separator(node.args.get("replacement"))
        )
    if isinstance(node, exp.Anonymous) and node.name.casefold() == "printf":
        values = node.expressions
        if len(values) < 2 or not isinstance(values[0], exp.Literal):
            return False
        format_ = values[0]
        if not format_.is_string:
            return False
        # Width digits belong to a format directive, not a calendar value.
        placeholders = re.findall(r"%(?:0?[1-9][0-9]?)?[ds]", format_.this)
        remaining = re.sub(r"%(?:0?[1-9][0-9]?)?[ds]", "", format_.this)
        if len(placeholders) != len(values) - 1 or not re.fullmatch(
            r"[Tt :/.,_-]*", remaining
        ):
            return False
        return all(
            any(value.find_all(exp.Column)) and _source_calendar_assembly(value)
            for value in values[1:]
        )
    return False


def _calendar_separator(node):
    return (
        isinstance(node, exp.Literal)
        and node.is_string
        and re.fullmatch(r"[Tt :/.,_-]*", node.this) is not None
    )


def _substring_index(node, *, nonnegative=False):
    sign = -1 if isinstance(node, exp.Neg) else 1
    value = node.this if isinstance(node, exp.Neg) else node
    if not isinstance(value, exp.Literal) or value.is_string:
        return False
    try:
        number = sign * int(value.this)
    except ValueError:
        return False
    return 0 <= number <= 4096 if nonnegative else -4096 <= number <= 4096
