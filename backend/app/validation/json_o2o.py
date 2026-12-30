"""Safe same-row typed JSON co-reference, with explicitly limited semantics."""

from app.evidence.registry import trusted_probe_ids
from app.validation.json_relation_contract import (
    sensitive_json_path,
    validate_json_relation_contract,
)
from app.validation.o2o_endpoints import expressions_equivalent


def validate_json_relation_source(schema, mapping):
    source = mapping.json_relation_source
    if source is None:
        return
    if len(source.array_path) > 256 or sensitive_json_path(source.array_path):
        raise ValueError("JSON O2O cannot use sensitive or overlong JSON paths.")
    if source.source_table not in schema.table_names:
        raise ValueError("JSON O2O source table does not exist.")
    columns = {c.name: c for c in schema.get_table(source.source_table).columns}
    if source.json_column not in columns:
        raise ValueError("JSON O2O source column does not exist.")
    if any(
        word in (source.source_table + "." + source.json_column).casefold()
        for word in (
            "password",
            "secret",
            "token",
            "private_key",
            "credential",
            "api_key",
        )
    ):
        raise ValueError("Sensitive source fields cannot supply JSON O2O.")
    if mapping.join_path is not None or mapping.path_candidate_id is not None:
        raise ValueError("JSON O2O uses one source row, not a join path.")
    expression = f"{source.source_table}.{source.json_column}"
    if not all(
        expressions_equivalent(value, expression)
        for value in (
            mapping.source_object_id_expression,
            mapping.target_object_id_expression,
        )
    ):
        raise ValueError("JSON O2O expressions must identify its exact JSON column.")
    from app.validation.explicit_endpoint_citations import inspected_json_profile_ids

    scoped = {
        f"column:{source.source_table}.{source.json_column}",
        *inspected_json_profile_ids(
            schema, source.source_table, source.json_column, source.array_path
        ),
        *trusted_probe_ids(
            schema,
            source_table=source.source_table,
            source_column=source.json_column,
        ),
    }
    citations = set(source.evidence_references)
    if not citations & scoped or not citations <= scoped | {
        f"table:{source.source_table}"
    }:
        raise ValueError("JSON O2O must cite inspected source-column evidence.")
    # Reject metadata outside this controller-owned observation contract.
    # Never silently rename a business assertion to make the export pass.
    validate_json_relation_contract(mapping)


def json_relation_binding_sql(source):
    """Return source-bound scalar expressions and complete ambiguity diagnostics.

    Array paths never contain [] and prefixes are disjoint. Repeated copies of
    one exact ID remain one endpoint. Multiple distinct IDs per side are not
    resolved by MIN: the count gate blocks their use and the audit blocks export.
    """
    from app.agents.sql_generation import _literal

    column = f'"{source.source_table}"."{source.json_column}"'
    safe = f"CASE WHEN json_valid({column}) THEN {column} ELSE 'null' END"
    path = _literal(source.array_path)
    array_type = f"json_type({safe}, {path})"
    array = (
        f"CASE WHEN {array_type} = 'array' THEN json_extract({safe}, {path}) "
        "ELSE '[]' END"
    )

    def endpoint(prefix):
        literal = _literal(prefix)
        condition = (
            "type = 'text' AND length(value) > 0 AND "
            f"substr(value, 1, length({literal})) = {literal}"
        )
        return (
            f"(SELECT MIN(value) FROM json_each({array}) WHERE {condition})",
            f"(SELECT COUNT(DISTINCT value) FROM json_each({array}) WHERE {condition})",
        )

    left, left_count = endpoint(source.source_prefix)
    right, right_count = endpoint(source.target_prefix)
    unsupported_members = (
        f"(SELECT COUNT(*) FROM json_each({array}) "
        "WHERE type != 'text' OR length(value) = 0)"
    )
    invalid = f"{column} IS NOT NULL AND NOT json_valid({column})"
    unsupported = (
        f"{column} IS NOT NULL AND json_valid({column}) AND "
        f"(COALESCE({array_type}, '') != 'array' OR {unsupported_members} > 0)"
    )
    present = f"{left_count} = 1 AND {right_count} = 1"
    return {
        "source_expression": left,
        "target_expression": right,
        "present": present,
        "valid": f"NOT ({invalid}) AND NOT ({unsupported})",
        "ambiguous": f"{left_count} > 1 OR {right_count} > 1",
        "absent": f"{left_count} = 0 OR {right_count} = 0",
        "invalid": invalid,
        "unsupported": unsupported,
    }


def json_relation_row_audit(mapping):
    source = mapping.json_relation_source
    binding = json_relation_binding_sql(source)
    terms = {
        "invalid_json_rows": binding["invalid"],
        "unsupported_json_rows": binding["unsupported"],
        "ambiguous_endpoint_rows": binding["ambiguous"],
        "absent_endpoint_rows": binding["absent"],
        "selected_pair_rows": f"({binding['present']}) AND ({binding['valid']})",
    }
    columns = [
        "COUNT(*) AS source_rows",
        *(
            f"COALESCE(SUM(CASE WHEN ({condition}) THEN 1 ELSE 0 END), 0) AS {name}"
            for name, condition in terms.items()
        ),
    ]
    return {
        "origin": "json_same_row_o2o_source",
        "source_table": source.source_table,
        "source_column": source.json_column,
        "target_column": source.json_column,
        "array_path": source.array_path,
        "source_prefix": source.source_prefix,
        "target_prefix": source.target_prefix,
        "missing_endpoint_policy": "skip_with_audit",
        "source_object_type": mapping.source_object_type,
        "target_object_type": mapping.target_object_type,
        "qualifier": mapping.relation_type or mapping.qualifier,
        "semantic_basis": mapping.semantic_basis,
        "interpretation": (
            "Same-row source-pair audit; business predicate and direction are "
            "model interpretations, not source-proven."
            if mapping.semantic_basis == "model_inferred" else (
                "Observed same-row co-reference only; "
                "business meaning and direction unverified."
            )
        ),
        "sql": "SELECT " + ", ".join(columns) + f' FROM "{source.source_table}"',
    }
