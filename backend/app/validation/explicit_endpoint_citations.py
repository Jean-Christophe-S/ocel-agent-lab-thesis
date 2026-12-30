"""Scoped schema-key citations attest inspected columns, never relation truth."""

from app.validation.json_relation_contract import sensitive_json_path


def inspected_source_key_columns(schema, source_table):
    """Rebuild exact current key IDs and inspected member columns for one table.

    Provider-alleged IDs and arbitrary metadata cannot register a key. The
    current schema constructs its canonical ordered key. An unrelated endpoint
    column cannot borrow that key's authority merely because the table matches.
    """
    if source_table not in schema.table_names or sensitive_json_path(source_table):
        return {}
    columns = {
        column.name
        for column in schema.get_table(source_table).columns
        if column.data_type.upper() not in {"BLOB", "JSON", "JSONB"}
    }
    from app.validation.schema_evidence import _source_key_evidence

    return {
        key.evidence_id: set(key.columns)
        for key in _source_key_evidence(schema)
        if key.source_table == source_table
        and len(key.columns) == len(set(key.columns))
        and set(key.columns) <= columns
        and not any(sensitive_json_path(name) for name in key.columns)
    }


def inspected_pair_source_key_ids(schema, source_table, source_column, target_column):
    """Return keys covering both inspected endpoints, without membership proof."""
    endpoints = {source_column, target_column}
    return {
        key
        for key, columns in inspected_source_key_columns(schema, source_table).items()
        if endpoints <= columns
    }


def inspected_json_profile_ids(schema, source_table, json_column, array_path):
    """Accept only a canonical inspected JSON profile for its observed safe path.

    Cached inspection is bounded evidence, never a completed source certificate.
    Arbitrary profile/probe IDs and success flags cannot register new evidence.
    """
    import re

    from app.evidence.schema_citations import schema_json_citation_aliases

    if (
        not all(
            isinstance(value, str) for value in (source_table, json_column, array_path)
        )
        or source_table not in schema.table_names
        or json_column not in schema.column_names(source_table)
        or any(
            sensitive_json_path(value)
            for value in (source_table, json_column, array_path)
        )
        or not re.fullmatch(r"\$(?:\.[A-Za-z_][A-Za-z0-9_]*)*", array_path)
    ):
        return set()
    canonical = f"json:{source_table}:{json_column}"
    table = schema.get_table(source_table)
    profiles = table.metadata.get("json_structure_profiles", [])
    if not isinstance(profiles, list):
        return set()
    scoped_schema = schema.model_copy(update={"tables": [table]})
    if canonical not in schema_json_citation_aliases(scoped_schema, {canonical}):
        return set()
    return (
        {canonical}
        if any(
            isinstance(profile, dict)
            and profile.get("column") == json_column
            and profile.get("evidence_id") == canonical
            and profile.get("status") != "budget_exhausted_or_query_failed"
            and type(profile.get("valid_samples")) is int
            and profile["valid_samples"] > 0
            and isinstance(profile.get("array_paths"), list)
            and array_path in profile["array_paths"]
            for profile in profiles
        )
        else set()
    )
