"""Explicit reference identity aliases; never infer or transform source IDs."""


def canonical_object_mapping(blueprint, object_type):
    objects = {obj.object_type: obj for obj in blueprint.object_mappings}
    obj = objects[object_type]
    owner_type = getattr(obj, "identity_alias_of", None)
    if owner_type is None:
        return obj
    owner = objects.get(owner_type)
    if owner is None or owner is obj or getattr(owner, "identity_alias_of", None):
        raise ValueError(
            "Identity alias must name an existing non-alias owner; "
            "chains/cycles are forbidden."
        )
    if owner.reference_sources:
        raise ValueError("Identity alias owner must be a scalar object mapping.")
    return owner


def canonical_object_type(blueprint, object_type):
    return canonical_object_mapping(blueprint, object_type).object_type


def validate_identity_aliases(schema, blueprint, selection=None):
    """An authored hypothesis must bind exact inspected source columns and scope."""
    from sqlglot import exp, parse_one
    from sqlglot.errors import ParseError

    from app.evidence.registry import trusted_probe_ids

    for obj in blueprint.object_mappings:
        alias = getattr(obj, "identity_alias_of", None)
        interpretation = getattr(obj, "identity_alias_interpretation", None)
        if bool(alias) != bool(interpretation):
            raise ValueError(
                "Identity aliases require an owner and model_inferred "
                "interpretation together."
            )
        if not alias:
            continue
        if not obj.reference_sources or interpretation.status != "model_inferred":
            raise ValueError(
                "Identity alias requires reference sources and a "
                "model_inferred interpretation."
            )
        owner = canonical_object_mapping(blueprint, obj.object_type)
        table = schema.get_table(owner.source_table)
        try:
            expression = parse_one(owner.object_id_expression, read="sqlite")
        except ParseError as exc:
            raise ValueError(
                "Identity alias owner must use its exact single-column primary key."
            ) from exc
        if (
            len(table.primary_key) != 1
            or not isinstance(expression, exp.Column)
            or len(expression.parts) != 2
            or expression.table != table.name
            or expression.name != table.primary_key[0]
            or next(
                (
                    column.data_type.upper()
                    for column in table.columns
                    if column.name == expression.name
                ),
                "",
            )
            in {"BLOB", "JSON", "JSONB"}
        ):
            raise ValueError(
                "Identity alias owner must use its exact single-column primary "
                "key without transforms."
            )
        if any(
            a.target_scope == "object" and a.target_type == obj.object_type
            for a in blueprint.attribute_mappings
        ):
            raise ValueError(
                "Identity alias attributes are unsupported; "
                "enrich the scalar owner explicitly."
            )
        columns = {
            (owner.source_table, table.primary_key[0]),
            *(
                (source.source_table, source.json_column)
                for source in obj.reference_sources
            ),
        }
        required = {f"column:{name}.{column}" for name, column in columns}
        permitted = set(required)
        for name, column in columns:
            if name not in schema.table_names or column not in schema.column_names(
                name
            ):
                raise ValueError("Identity alias source column does not exist.")
            permitted.add(f"table:{name}")
            permitted.update(
                trusted_probe_ids(schema, source_table=name, source_column=column)
            )
        citations = set(interpretation.evidence_references)
        if not required <= citations or not citations <= permitted:
            raise ValueError(
                "Identity alias interpretation must cite its exact owner key and "
                "every reference column, within source scope."
            )
        if selection is not None:
            scope = set(selection.selected_candidate.relevant_tables)
            if {name for name, _ in columns} - scope:
                raise ValueError(
                    "Identity alias sources are outside the selected process scope."
                )


def identity_alias_row_audit(blueprint, obj, source):
    """Audit every selected JSON member, including rows without selected events."""
    from sqlglot import parse_one

    from app.agents.sql_generation import _literal

    owner = canonical_object_mapping(blueprint, obj.object_type)
    owner_key = parse_one(owner.object_id_expression, read="sqlite").name
    quoted_key = '"' + owner_key.replace('"', '""') + '"'
    quoted_table = '"' + owner.source_table.replace('"', '""') + '"'
    column = f'"{source.source_table}"."{source.json_column}"'
    path = _literal(source.array_path)
    safe = f"CASE WHEN json_valid({column}) THEN {column} ELSE 'null' END"
    array = (
        f"CASE WHEN json_type({safe}, {path}) = 'array' "
        f"THEN json_extract({safe}, {path}) ELSE '[]' END"
    )
    selected = "1=1"
    if source.value_prefix is not None:
        prefix = _literal(source.value_prefix)
        selected = f"substr(r.value, 1, length({prefix})) COLLATE BINARY = {prefix}"
    # Serialize/group the complete owner population once, retaining ambiguity.
    # MATERIALIZED gives SQLite an indexed equality lookup for each JSON member
    # instead of scanning a CAST-wrapped owner primary key for every reference.
    counts_name = "__ocel_alias_identities"
    while counts_name.casefold() in {
        owner.source_table.casefold(),
        source.source_table.casefold(),
    }:
        counts_name += "_"
    owner_counts = (
        f"WITH {counts_name} AS MATERIALIZED (SELECT "
        f"CAST({quoted_key} AS TEXT) COLLATE BINARY AS raw_id, "
        f"COUNT(*) AS owner_count FROM {quoted_table} "
        f"WHERE typeof({quoted_key}) IN ('text', 'integer', 'real') "
        f"GROUP BY CAST({quoted_key} AS TEXT) COLLATE BINARY) "
    )
    matches = (
        f"COALESCE((SELECT owner_count FROM {counts_name} "
        "WHERE raw_id = CAST(r.value AS TEXT) COLLATE BINARY), 0)"
    )
    return {
        "origin": "reference_identity_alias",
        "object_type": obj.object_type,
        "identity_alias_of": owner.object_type,
        "reference_source": (
            f"{source.source_table}.{source.json_column}:{source.array_path}"
        ),
        "sql": (
            "SELECT * FROM (" + owner_counts + "SELECT COUNT(*) AS source_rows, "
            f"COALESCE(SUM(CASE WHEN {column} IS NOT NULL AND "
            f"(json_valid({column}) = 0 OR "
            f"COALESCE(json_type({safe}, {path}), '') <> 'array') "
            "THEN 1 ELSE 0 END),0) AS invalid_reference_rows, "
            f"COALESCE(SUM((SELECT COUNT(*) FROM json_each({array}) AS r "
            "WHERE r.type <> 'text' OR length(r.value) = 0)),0) "
            "AS unsupported_reference_members, "
            f"COALESCE(SUM((SELECT COUNT(*) FROM json_each({array}) AS r "
            f"WHERE r.type = 'text' AND length(r.value)>0 AND ({selected}) "
            f"AND {matches} = 0)),0) AS unknown_reference_members, "
            f"COALESCE(SUM((SELECT COUNT(*) FROM json_each({array}) AS r "
            f"WHERE r.type = 'text' AND length(r.value)>0 AND ({selected}) "
            f"AND {matches} > 1)),0) AS ambiguous_reference_members "
            f'FROM "{source.source_table}")'
        ),
    }
