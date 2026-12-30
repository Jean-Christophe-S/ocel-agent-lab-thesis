"""Lossless conversion of declared or explicitly annotated calendar compositions."""

from datetime import datetime, timedelta
from decimal import Decimal, InvalidOperation

from pydantic import ValidationError
from sqlglot import exp, parse_one

from app.datasets.models import DeclaredCalendarComposition

FUNCTION = "ocel_calendar_clock"
RAW_DATE = "ocel_raw_calendar_date"
RAW_SECONDS = "ocel_raw_calendar_seconds"


def calendar_clock(day, seconds, date_format):
    """Return a naive calendar string or NULL, without guessing a zone or unit."""
    if day is None or seconds is None or date_format not in {"%Y%m%d", "%Y-%m-%d"}:
        return None
    try:
        date = datetime.strptime(str(day), date_format)
        count = Decimal(str(seconds))
        if (
            date.strftime(date_format) != str(day)
            or not count.is_finite()
            or count != count.to_integral_value()
            or not 0 <= count < 86400
        ):
            return None
        return (date + timedelta(seconds=int(count))).isoformat(timespec="seconds")
    except (ValueError, TypeError, InvalidOperation, OverflowError):
        return None


def matched_calendar_composition(schema, mapping):
    """Match only the declared primitive or exact standard seconds-of-day recipe."""
    if not mapping.time_contract or not (
        mapping.time_contract.encoding == "iso8601"
        or (
            mapping.time_contract.encoding == "formatted"
            and mapping.time_contract.format == "%Y-%m-%dT%H:%M:%S"
        )
    ):
        return None
    try:
        actual = _expression_key(mapping.timestamp_expression)
    except ValueError:
        return None
    declarations = schema.metadata.get("declared_calendar_compositions", {})
    if not isinstance(declarations, dict):
        return None
    for value in declarations.get(mapping.source_table, []):
        try:
            contract = DeclaredCalendarComposition.model_validate(value)
        except ValidationError:
            continue
        if not {contract.date_column, contract.time_column} <= set(
            schema.column_names(mapping.source_table)
        ):
            continue
        canonical = calendar_expression(mapping.source_table, contract)
        if actual in {
            _expression_key(expression)
            for expression in [
                canonical,
                *_standard_recipes(mapping.source_table, contract),
            ]
        }:
            return contract
    return _matched_inferred_composition(schema, mapping, actual, declarations)


def _matched_inferred_composition(schema, mapping, actual, declarations):
    """Check source scope and observed inputs, without certifying inferred units."""
    contract = mapping.calendar_composition
    if contract is None:
        return None
    columns = {contract.date_column, contract.time_column}
    if len(columns) != 2 or not columns <= set(
        schema.column_names(mapping.source_table)
    ):
        return None
    # A hypothesis cannot replace an authoritative declaration for those inputs.
    if any(
        value.get("date_column") == contract.date_column
        and value.get("time_column") == contract.time_column
        for value in declarations.get(mapping.source_table, [])
        if isinstance(value, dict)
    ):
        return None
    from app.evidence.registry import available_evidence_ids

    citations = set(contract.evidence_references)
    if (
        not citations <= available_evidence_ids(schema)
        or not {f"column:{mapping.source_table}.{column}" for column in columns}
        <= citations
    ):
        return None
    # An inferred recipe authorizes only the exact primitive. No shifted clocks,
    # row choice, substituted inputs or arbitrary SQL conversion is admitted.
    if actual != _expression_key(calendar_expression(mapping.source_table, contract)):
        return None
    rows = (schema.get_table(mapping.source_table).sample_rows or [])[:25]
    values = [
        (row.get(contract.date_column), row.get(contract.time_column))
        for row in rows
        if row.get(contract.date_column) is not None
        and row.get(contract.time_column) is not None
    ]
    if not values or any(
        calendar_clock(day, seconds, contract.date_format) is None
        for day, seconds in values
    ):
        return None
    return contract


def calendar_expression(table, contract):
    return (
        f"{FUNCTION}({_column(table, contract.date_column)}, "
        f"{_column(table, contract.time_column)}, '{contract.date_format}')"
    )


def calendar_input_presence(mapping):
    """Compiler-owned primitive inputs; keep non-null invalid rows for rejection."""
    try:
        tree = parse_one(
            "SELECT " + mapping.timestamp_expression, read="sqlite"
        ).expressions[0]
    except ValueError:
        return None
    if not (
        isinstance(tree, exp.Anonymous)
        and tree.name.casefold() == FUNCTION
        and len(tree.expressions) == 3
        and all(isinstance(value, exp.Column) for value in tree.expressions[:2])
    ):
        return None
    return " AND ".join(
        f"({value.sql(dialect='sqlite')}) IS NOT NULL" for value in tree.expressions[:2]
    )


def validate_calendar_composition_authorization(schema, blueprint):
    for mapping in blueprint.event_mappings:
        try:
            tree = parse_one("SELECT " + mapping.timestamp_expression, read="sqlite")
        except ValueError:
            continue  # Existing expression validation owns other syntax errors.
        uses_primitive = any(
            isinstance(node, exp.Anonymous) and node.name.casefold() == FUNCTION
            for node in tree.walk()
        )
        if (
            uses_primitive or mapping.calendar_composition is not None
        ) and matched_calendar_composition(schema, mapping) is None:
            raise ValueError(
                "Calendar composition lacks an exact declared source contract "
                "or a supported, audited model_inferred source interpretation."
            )


def _standard_recipes(table, contract):
    day = _column(table, contract.date_column)
    seconds = _column(table, contract.time_column)
    dates = (
        [day]
        if contract.date_format == "%Y-%m-%d"
        else [
            f"substr({day},1,4) || '-' || substr({day},5,2) || '-' || substr({day},7,2)"
        ]
    )
    for date in dates:
        for minute in [f"({seconds}%3600)/60", f"({seconds}/60)%60"]:
            yield (
                f"{date} || 'T' || printf('%02d:%02d:%02d', "
                f"{seconds}/3600, {minute}, {seconds}%60)"
            )


def _column(table, column):
    def quote(value):
        return '"' + value.replace('"', '""') + '"'

    return quote(table) + "." + quote(column)


def _expression_key(sql):
    tree = parse_one("SELECT " + sql, read="sqlite").expressions[0]
    tree = tree.transform(
        lambda node: node.this if isinstance(node, exp.Paren) else node
    )
    for identifier in tree.find_all(exp.Identifier):
        identifier.set("quoted", False)
    return tree.sql(dialect="sqlite", normalize=True)
