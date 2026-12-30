"""Deterministic scalar identities for complete SQLite source primary keys."""


def source_key_expression(table_name: str, primary_key: list[str]) -> str:
    if not primary_key:
        raise ValueError("A declared primary key is required.")
    references = [f"{table_name}.{column}" for column in primary_key]
    if len(references) == 1:
        return references[0]
    parts = []
    for ref in references:
        # Hex framing preserves delimiters, Unicode, embedded NULs and blobs.
        # SQLite's alternate-form-2 float rendering preserves close real values.
        value = (
            f"CASE WHEN typeof({ref}) = 'real' "
            f"THEN printf('%!.26g', {ref}) ELSE {ref} END"
        )
        payload = f"hex(CAST(({value}) AS BLOB))"
        parts.append(f"typeof({ref}) || ':' || length({payload}) || ':' || {payload}")
    return " || ';' || ".join(f"({part})" for part in parts)


def composite_key_recipes(schema_context, scope_tables):
    """Give planners executable identities; source identity does not prove an event."""
    return [
        {
            "source_table": table.name,
            "primary_key": table.primary_key,
            "event_source_key_expression": source_key_expression(
                table.name, table.primary_key
            ),
            "event_id_rule": "Prefix this complete scalar key with the event type.",
            "semantics": (
                "Key serialization only; establish event and timestamp "
                "evidence separately."
            ),
        }
        for table in schema_context.tables
        if table.name in scope_tables and len(table.primary_key) > 1
    ]
