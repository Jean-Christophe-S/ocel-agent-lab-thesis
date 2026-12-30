"""Conservative expression-shape compaction; never rewrite authored plans."""

from sqlglot import exp, parse
from sqlglot.errors import ParseError

PURE_FUNCTIONS = {
    "CAST",
    "COALESCE",
    "SUBSTRING",
    "TRIM",
    "LTRIM",
    "RTRIM",
    "LENGTH",
    "HEX",
    "TYPEOF",
    "LOWER",
    "UPPER",
    "PRINTF",
    "ABS",
    "ROUND",
}


def _nonblob(node):
    if isinstance(node, (exp.Paren, exp.Alias)):
        return _nonblob(node.this)
    if isinstance(node, exp.Literal):
        return node.is_string
    if isinstance(node, (exp.Null, exp.DPipe)):
        return True
    if isinstance(node, exp.Cast):
        return node.to.is_type(exp.DataType.Type.TEXT, exp.DataType.Type.VARCHAR)
    if isinstance(node, exp.Subquery):
        return _nonblob(node.this)
    if isinstance(node, exp.Select):
        return len(node.expressions) == 1 and _nonblob(node.expressions[0])
    if isinstance(node, exp.Case):
        return all(_nonblob(i.args["true"]) for i in node.args.get("ifs", [])) and (
            node.args.get("default") is None or _nonblob(node.args["default"])
        )
    if isinstance(node, exp.Coalesce):
        return all(_nonblob(n) for n in [node.this, *node.expressions])
    return isinstance(node, exp.Func) and node.sql_name().upper() in {
        "TYPEOF",
        "HEX",
        "TRIM",
        "LTRIM",
        "RTRIM",
        "LOWER",
        "UPPER",
        "PRINTF",
    }


def compact_attribute_input(expression):
    """Return SQL, a TEXT-or-NULL proof, and a literal-only constant flag.

    Column affinity does not prove storage: bare columns keep BLOB protection.
    Scalar lookups may be ambiguous: the caller MUST preserve the original
    TYPEOF condition and ELSE expression evaluation count/order. The proof only
    permits replacing an unreachable BLOB-conversion branch with NULL.
    """
    try:
        parsed = parse(expression, read="sqlite")
        if len(parsed) != 1 or parsed[0] is None:
            return expression, False, False
        tree = parsed[0]
        for function in tree.find_all(exp.Func):
            if isinstance(function, (exp.Case, exp.And, exp.Or)):
                continue
            if isinstance(function, exp.If) and isinstance(function.parent, exp.Case):
                continue
            if function.sql_name().upper() not in PURE_FUNCTIONS:
                return expression, False, False
        changed = False

        def flatten(node):
            nonlocal changed
            while (
                isinstance(node, exp.Subquery)
                and isinstance(node.this, exp.Subquery)
                and not any(v for k, v in node.args.items() if k != "this")
                and not any(v for k, v in node.this.args.items() if k != "this")
            ):
                node = node.this
                changed = True
            return node

        simplified = tree.transform(flatten)
        return (
            (simplified.sql(dialect="sqlite") if changed else expression),
            _nonblob(simplified),
            isinstance(simplified, (exp.Literal, exp.Null)),
        )
    except (ParseError, ValueError, KeyError, AttributeError, TypeError):
        return expression, False, False
