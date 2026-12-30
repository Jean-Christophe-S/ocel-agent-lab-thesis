"""Executable scalar lookup candidates grounded in direct functional catalog paths.

These recipes select a physical value, not an event or a business interpretation.
No source query, timestamp inference or automatic path choice occurs here.
"""

from app.validation.activity_granularity import observed_discriminators


def source_lookup_recipes(schema, catalog, scope_tables):
    scope = set(scope_tables)
    cardinalities = {item.evidence_id: item for item in catalog.cardinalities}
    clocks = {}
    for item in catalog.timestamp_evidence:
        clocks.setdefault(item.source_table, {})[item.timestamp_column] = {
            "evidence_references": [item.evidence_id],
            "time_contract": None,
        }
    for reference, contract in schema.metadata.get(
        "declared_time_contracts", {}
    ).items():
        table, _, column = reference.partition(".")
        if table in schema.table_names and column in schema.column_names(table):
            clocks.setdefault(table, {})[column] = {
                "evidence_references": ["column:" + reference],
                "time_contract": contract,
            }
    activity_columns = {
        table.name: {
            item["column"]
            for item in observed_discriminators(table)
            if item["role_hint"] == "activity_hypothesis"
        }
        for table in schema.tables
    }
    recipes = []
    for path in sorted(catalog.path_candidates, key=lambda item: item.evidence_id):
        if (
            path.source_table not in scope
            or path.target_table not in scope
            or len(path.steps) != 1
            or path.source_table == path.target_table
        ):
            continue
        step = path.steps[0]
        cardinality = cardinalities.get(step.cardinality_evidence_id)
        target = schema.get_table(path.target_table)
        # A scalar SELECT must not silently pick the first of multiple matches.
        # The complete target primary key is the conservative supported case.
        if (
            step.direction != "forward"
            or step.expansion_possible
            or step.confidence != "high"
            or step.relation_basis != "declared_foreign_key"
            or cardinality is None
            or not target.primary_key
            or set(cardinality.target_columns) != set(target.primary_key)
            or len(cardinality.target_columns) != len(target.primary_key)
        ):
            continue
        source = schema.get_table(path.source_table)
        if source.row_count == 0 or target.row_count == 0:
            continue
        common = {
            "source_table": source.name,
            "lookup_table": target.name,
            "source_key_columns": cardinality.source_columns,
            "target_key_columns": cardinality.target_columns,
            "path_candidate_id": path.evidence_id,
            "condition": step.condition,
            "alternative_path_selection_required": path.ambiguous,
            "evidence_references": [path.evidence_id, step.cardinality_evidence_id],
            "semantics": (
                "Functional value lookup only. Choose the evidenced source key "
                "for this occurrence; other paths remain alternatives. A lookup "
                "does not prove an event, time encoding or business meaning. "
                "Missing matches stay NULL; never use LIMIT, MIN or a guessed value."
            ),
        }
        for column, clock in sorted(clocks.get(target.name, {}).items()):
            recipes.append(
                {
                    **common,
                    "purpose": "clock_value_candidate",
                    "value_column": f"{target.name}.{column}",
                    "timestamp_expression": _scalar_lookup(
                        target.name, column, step.condition
                    ),
                    "time_contract": clock["time_contract"],
                    "evidence_references": common["evidence_references"]
                    + clock["evidence_references"],
                    "instruction": (
                        "Use only if this clock belongs to the observed occurrence. "
                        "A supplied contract describes the looked-up value, not "
                        "the source key. Indices remain indices. No contract means "
                        "encoding is unresolved, not that the lookup is unsupported."
                    ),
                }
            )
        if not set(cardinality.source_columns).intersection(
            activity_columns[source.name]
        ):
            continue
        for column in target.columns:
            if column.name in target.primary_key or not any(
                token in column.data_type.upper() for token in ("CHAR", "TEXT", "CLOB")
            ):
                continue
            values = sorted(
                {
                    row[column.name]
                    for row in target.sample_rows or []
                    if isinstance(row.get(column.name), str) and row[column.name]
                }
            )
            if not values:
                continue
            recipes.append(
                {
                    **common,
                    "purpose": "observed_activity_label_candidate",
                    "value_column": f"{target.name}.{column.name}",
                    "activity_expression": _scalar_lookup(
                        target.name, column.name, step.condition
                    ),
                    "observed_label_samples": values[:8],
                    "raw_id_attribute_expressions": [
                        f"{source.name}.{name}" for name in cardinality.source_columns
                    ],
                    "evidence_references": common["evidence_references"]
                    + [f"column:{target.name}.{column.name}"],
                    "instruction": (
                        "Prefer an observed label only when source semantics show "
                        "that it names this activity. Retain the raw source ID as "
                        "an event attribute and document activity_abstraction. "
                        "A textual description or status is not automatically "
                        "an activity."
                    ),
                }
            )
    return recipes


def _scalar_lookup(table, column, condition):
    def identifier(value):
        return '"' + value.replace('"', '""') + '"'

    return (
        f"(SELECT {identifier(table)}.{identifier(column)} "
        f"FROM {identifier(table)} WHERE {condition})"
    )
