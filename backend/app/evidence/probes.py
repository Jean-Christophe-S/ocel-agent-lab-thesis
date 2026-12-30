from collections.abc import Callable

from app.domain.models import JsonValue, SchemaContext, TableInfo
from app.evidence.models import (
    EvidencePolicy,
    EvidenceQuestionType,
    EvidenceRequest,
    _validate_document_flow_join_keys,
)
from app.evidence.sql_sandbox import EvidenceQuery


class EvidenceProbeCompilerError(ValueError):
    code = "invalid_probe_request"


class DeterministicProbeCompiler:
    """Compile typed questions into a fixed library of bounded SQLite queries."""

    def compile(
        self,
        request: EvidenceRequest,
        schema: SchemaContext,
        policy: EvidencePolicy,
    ) -> EvidenceQuery:
        self._validate_request_schema(request, schema)
        compilers: dict[EvidenceQuestionType, Callable[..., EvidenceQuery]] = {
            EvidenceQuestionType.REPRESENTATIVE_VALUES: self._representative_values,
            EvidenceQuestionType.VALUE_DIVERSE_SAMPLE: self._value_diverse_sample,
            EvidenceQuestionType.VALUE_DISTRIBUTION: self._value_distribution,
            EvidenceQuestionType.TOP_VALUES: self._top_values,
            EvidenceQuestionType.RARE_VALUES: self._rare_values,
            EvidenceQuestionType.NULL_DISTRIBUTION: self._column_statistics,
            EvidenceQuestionType.DISTINCT_COUNT: self._column_statistics,
            EvidenceQuestionType.CANDIDATE_KEY: self._candidate_key,
            EvidenceQuestionType.TIMESTAMP_PROFILE: self._timestamp_profile,
            EvidenceQuestionType.JSON_PROFILE: self._json_profile,
            EvidenceQuestionType.VALUE_COOCCURRENCE: self._json_pair_profile,
            EvidenceQuestionType.RELATION_COVERAGE: self._relation_coverage,
            EvidenceQuestionType.ORPHANS: self._orphans,
            EvidenceQuestionType.JOIN_CARDINALITY: self._join_cardinality,
            EvidenceQuestionType.FAN_OUT: self._join_cardinality,
            EvidenceQuestionType.DUPLICATES: self._duplicates,
            EvidenceQuestionType.DUPLICATE_EVIDENCE: self._duplicates,
            EvidenceQuestionType.SOURCE_OVERLAP: self._relation_coverage,
            EvidenceQuestionType.DOCUMENT_FLOW: self._document_flow,
        }
        compiler = compilers.get(request.probe_type)
        if compiler is None:
            raise EvidenceProbeCompilerError(
                f"No deterministic compiler exists for {request.probe_type.value}."
            )
        return compiler(request, schema, policy)

    def _representative_values(
        self,
        request: EvidenceRequest,
        schema: SchemaContext,
        policy: EvidencePolicy,
    ) -> EvidenceQuery:
        table, columns = _single_table_columns(request, schema)
        limit = _limit(request, policy)
        sql = (
            f"SELECT {_columns(columns)} FROM {_identifier(table.name)} "
            f"ORDER BY {_columns(columns)} LIMIT {limit}"
        )
        return _query(request, sql)

    def _value_diverse_sample(
        self,
        request: EvidenceRequest,
        schema: SchemaContext,
        policy: EvidencePolicy,
    ) -> EvidenceQuery:
        table, columns = _single_table_columns(request, schema)
        selected = _columns(columns)
        sql = (
            f"SELECT {selected}, COUNT(*) AS occurrence_count "
            f"FROM {_identifier(table.name)} GROUP BY {selected} "
            f"ORDER BY occurrence_count ASC, {selected} "
            f"LIMIT {_limit(request, policy)}"
        )
        return _query(request, sql)

    def _value_distribution(
        self,
        request: EvidenceRequest,
        schema: SchemaContext,
        policy: EvidencePolicy,
    ) -> EvidenceQuery:
        order = request.parameters.get("order", "top")
        if order == "rare":
            return self._rare_values(request, schema, policy)
        if order != "top":
            raise EvidenceProbeCompilerError(
                "Value distribution order must be top or rare."
            )
        return self._top_values(request, schema, policy)

    def _top_values(
        self,
        request: EvidenceRequest,
        schema: SchemaContext,
        policy: EvidencePolicy,
    ) -> EvidenceQuery:
        return self._frequency_query(request, schema, policy, descending=True)

    def _rare_values(
        self,
        request: EvidenceRequest,
        schema: SchemaContext,
        policy: EvidencePolicy,
    ) -> EvidenceQuery:
        return self._frequency_query(request, schema, policy, descending=False)

    def _frequency_query(
        self,
        request: EvidenceRequest,
        schema: SchemaContext,
        policy: EvidencePolicy,
        *,
        descending: bool,
    ) -> EvidenceQuery:
        table, columns = _single_table_columns(request, schema)
        columns = list(dict.fromkeys(columns))
        direction = "DESC" if descending else "ASC"
        if len(columns) > 1:
            if any(column.casefold() == "frequency" for column in columns):
                raise EvidenceProbeCompilerError(
                    "Joint frequency dimensions cannot shadow the "
                    "frequency result column."
                )
            selected = _columns(columns)
            complete = " AND ".join(
                f"{_identifier(column)} IS NOT NULL" for column in columns
            )
            sql = (
                f"SELECT {selected}, COUNT(*) AS frequency "
                f"FROM {_identifier(table.name)} WHERE {complete} "
                f"GROUP BY {selected} ORDER BY frequency {direction}, {selected} "
                f"LIMIT {_limit(request, policy)}"
            )
            return _query(request, sql)
        column = columns[0]
        quoted = _identifier(column)
        sql = (
            f"SELECT {quoted} AS value, COUNT(*) AS frequency "
            f"FROM {_identifier(table.name)} WHERE {quoted} IS NOT NULL "
            f"GROUP BY {quoted} "
            f"ORDER BY frequency {direction}, {quoted} ASC "
            f"LIMIT {_limit(request, policy)}"
        )
        return _query(request, sql)

    def _column_statistics(
        self,
        request: EvidenceRequest,
        schema: SchemaContext,
        _policy: EvidencePolicy,
    ) -> EvidenceQuery:
        table, column = _single_column(request, schema)
        quoted = _identifier(column)
        sql = (
            "SELECT COUNT(*) AS total_rows, "
            f"COUNT({quoted}) AS non_null_rows, "
            f"COUNT(DISTINCT {quoted}) AS distinct_values, "
            f"MIN({quoted}) AS minimum, MAX({quoted}) AS maximum "
            f"FROM {_identifier(table.name)} LIMIT 1"
        )
        return _query(request, sql)

    def _timestamp_profile(
        self,
        request: EvidenceRequest,
        schema: SchemaContext,
        policy: EvidencePolicy,
    ) -> EvidenceQuery:
        table, column = _single_column(request, schema)
        quoted = _identifier(column)
        sql = (
            f"SELECT TYPEOF({quoted}) AS storage_class, "
            "COUNT(*) AS frequency, "
            f"MIN({quoted}) AS minimum, MAX({quoted}) AS maximum "
            f"FROM {_identifier(table.name)} WHERE {quoted} IS NOT NULL "
            f"GROUP BY TYPEOF({quoted}) ORDER BY storage_class "
            f"LIMIT {_limit(request, policy)}"
        )
        return _query(request, sql)

    def _json_profile(
        self,
        request: EvidenceRequest,
        schema: SchemaContext,
        policy: EvidencePolicy,
    ) -> EvidenceQuery:
        table, column = _single_column(request, schema)
        quoted = _identifier(column)
        if "reference_focus" in request.parameters:
            from app.evidence.focused_reference import (
                focused_json_parameters,
                focused_json_sql,
                observed_reference_focus,
            )

            if set(request.parameters) - {"limit", "reference_focus"}:
                raise EvidenceProbeCompilerError(
                    "Focused JSON parameters are not supported."
                )
            try:
                focus = observed_reference_focus(
                    schema, table.name, column, request.parameters["reference_focus"]
                )
            except ValueError as exc:
                raise EvidenceProbeCompilerError(str(exc)) from exc
            return EvidenceQuery(
                sql=focused_json_sql(table.name, column, _limit(request, policy)),
                parameters=focused_json_parameters(focus),
                tables=request.tables,
                columns=request.columns,
                probe_type=request.probe_type,
                reference_focus=focus,
            )
        sql = (
            f"SELECT {quoted} AS json_value, COUNT(*) AS frequency "
            f"FROM {_identifier(table.name)} WHERE {quoted} IS NOT NULL "
            f"GROUP BY {quoted} ORDER BY frequency DESC, {quoted} ASC "
            f"LIMIT {_limit(request, policy)}"
        )
        return _query(request, sql)

    def _duplicates(
        self,
        request: EvidenceRequest,
        schema: SchemaContext,
        policy: EvidencePolicy,
    ) -> EvidenceQuery:
        table, columns = _single_table_columns(request, schema)
        quoted_columns = [_identifier(column) for column in columns]
        present = " AND ".join(f"{column} IS NOT NULL" for column in quoted_columns)
        sql = (
            f"SELECT {', '.join(quoted_columns)}, COUNT(*) AS duplicate_count "
            f"FROM {_identifier(table.name)} WHERE {present} "
            f"GROUP BY {', '.join(quoted_columns)} HAVING COUNT(*) > ? "
            f"ORDER BY duplicate_count DESC, {', '.join(quoted_columns)} "
            f"LIMIT {_limit(request, policy)}"
        )
        return _query(request, sql, parameters=[1])

    def _candidate_key(self, request, schema, policy) -> EvidenceQuery:
        """One bounded result checks nullness and uniqueness together.

        Window aggregates are computed before the bounded CTE result. The outer
        aggregate also returns explicit zeros for an empty source. Use the
        separate duplicate-evidence probe when actual duplicate values are needed.
        Neither uniqueness nor non-nullness certifies business identity.
        """
        table, columns = _single_table_columns(request, schema)
        present = " AND ".join(
            f"{_identifier(column)} IS NOT NULL" for column in columns
        )
        sql = (
            "WITH key_statistics AS (SELECT SUM(COUNT(*)) OVER () AS total_rows, "
            f"SUM(CASE WHEN {present} THEN COUNT(*) ELSE ? END) OVER () "
            "AS non_null_key_rows, "
            f"SUM(CASE WHEN {present} AND COUNT(*) > ? THEN ? ELSE ? END) OVER () "
            "AS duplicate_groups_total, "
            f"SUM(CASE WHEN {present} AND COUNT(*) > ? "
            "THEN COUNT(*) - ? ELSE ? END) OVER () AS duplicate_excess_rows_total "
            f"FROM {_identifier(table.name)} GROUP BY {_columns(columns)} LIMIT 1) "
            "SELECT COALESCE(MAX(total_rows), ?) AS total_rows, "
            "COALESCE(MAX(non_null_key_rows), ?) AS non_null_key_rows, "
            "COALESCE(MAX(duplicate_groups_total), ?) AS duplicate_groups_total, "
            "COALESCE(MAX(duplicate_excess_rows_total), ?) "
            "AS duplicate_excess_rows_total "
            "FROM key_statistics LIMIT 1"
        )
        from sqlglot import parse_one

        if (
            policy.max_ctes_per_query < 1
            or table.name.casefold() == "key_statistics"
            or len(list(parse_one(sql, read="sqlite").walk())) > policy.max_ast_nodes
        ):
            # Keep the older bounded duplicate check available under restrictive
            # policies/wide composite keys; its summary explicitly says nullness
            # was not checked. Never relax SQL limits to gain richer statistics.
            return self._duplicates(request, schema, policy)
        return _query(request, sql, parameters=[0, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0])

    def _json_pair_profile(self, request, schema, policy) -> EvidenceQuery:
        from app.evidence.json_pair_profile import json_pair_sql, observed_pair_focus

        table, column = _single_column(request, schema)
        if (
            set(request.parameters) - {"limit", "reference_pair_focus"}
            or "reference_pair_focus" not in request.parameters
        ):
            raise EvidenceProbeCompilerError(
                "JSON pair probes require only typed reference_pair_focus "
                "and an optional limit."
            )
        try:
            focus = observed_pair_focus(
                schema, table.name, column, request.parameters["reference_pair_focus"]
            )
        except ValueError as exc:
            raise EvidenceProbeCompilerError(str(exc)) from exc
        return EvidenceQuery(
            sql=json_pair_sql(table.name, column, _limit(request, policy)),
            tables=request.tables,
            columns=request.columns,
            probe_type=request.probe_type,
            reference_pair_focus=focus,
        )

    def _relation_coverage(
        self,
        request: EvidenceRequest,
        schema: SchemaContext,
        _policy: EvidencePolicy,
    ) -> EvidenceQuery:
        source, source_columns, target, target_columns = _relation(request, schema)
        # A correlated EXISTS scans an unindexed target once per source row.
        # SQLite materializes an IN subquery as a membership set instead. It
        # preserves raw comparison affinity/collation, positional composite
        # keys, duplicate-insensitive membership and the original null policy.
        # A DISTINCT LEFT JOIN is insufficient: values distinct by storage type
        # can compare equal under the source column's SQLite affinity.
        from app.evidence.relation_membership import relation_membership_sql

        sql = relation_membership_sql(
            source.name, source_columns, target.name, target_columns
        )
        return _query(request, sql)

    def _orphans(
        self,
        request: EvidenceRequest,
        schema: SchemaContext,
        policy: EvidencePolicy,
    ) -> EvidenceQuery:
        source, source_columns, target, target_columns = _relation(request, schema)
        source_alias = "s"
        target_alias = "t"
        selected = ", ".join(
            f"{_qualified(source_alias, column)} AS "
            f"{_identifier(f'source_key_{index + 1}')}"
            for index, column in enumerate(source_columns)
        )
        source_present = " AND ".join(
            f"{_qualified(source_alias, column)} IS NOT NULL"
            for column in source_columns
        )
        condition = _join_condition(
            source_alias,
            source_columns,
            target_alias,
            target_columns,
        )
        target_missing = f"{_qualified(target_alias, target_columns[0])} IS NULL"
        order = ", ".join(_qualified(source_alias, column) for column in source_columns)
        sql = (
            f"SELECT {selected} FROM {_identifier(source.name)} AS {source_alias} "
            f"LEFT JOIN {_identifier(target.name)} AS {target_alias} ON {condition} "
            f"WHERE {source_present} AND {target_missing} "
            f"ORDER BY {order} LIMIT {_limit(request, policy)}"
        )
        return _query(request, sql)

    def _join_cardinality(
        self,
        request: EvidenceRequest,
        schema: SchemaContext,
        policy: EvidencePolicy,
    ) -> EvidenceQuery:
        _source, _source_columns, target, target_columns = _relation(request, schema)
        target_alias = "t"
        selected = ", ".join(
            f"{_qualified(target_alias, column)} AS "
            f"{_identifier(f'target_key_{index + 1}')}"
            for index, column in enumerate(target_columns)
        )
        target_present = " AND ".join(
            f"{_qualified(target_alias, column)} IS NOT NULL"
            for column in target_columns
        )
        group_by = ", ".join(
            _qualified(target_alias, column) for column in target_columns
        )
        sql = (
            f"SELECT {selected}, COUNT(*) AS target_rows "
            f"FROM {_identifier(target.name)} AS {target_alias} "
            f"WHERE {target_present} GROUP BY {group_by} "
            f"ORDER BY target_rows DESC, {group_by} "
            f"LIMIT {_limit(request, policy)}"
        )
        return _query(request, sql)

    def _document_flow(
        self,
        request: EvidenceRequest,
        schema: SchemaContext,
        policy: EvidencePolicy,
    ) -> EvidenceQuery:
        if request.join_key_columns is not None:
            return self._paired_document_context(request, schema, policy)
        source, source_columns, target, target_columns = _relation(request, schema)
        source_alias = "s"
        target_alias = "t"
        source_select = [
            f"{_qualified(source_alias, column)} AS "
            f"{_identifier(f'source_key_{index + 1}')}"
            for index, column in enumerate(source_columns)
        ]
        target_select = [
            f"{_qualified(target_alias, column)} AS "
            f"{_identifier(f'target_key_{index + 1}')}"
            for index, column in enumerate(target_columns)
        ]
        condition = _join_condition(
            source_alias,
            source_columns,
            target_alias,
            target_columns,
        )
        order = ", ".join(
            [
                *(_qualified(source_alias, column) for column in source_columns),
                *(_qualified(target_alias, column) for column in target_columns),
            ]
        )
        sql = (
            f"SELECT {', '.join([*source_select, *target_select])} "
            f"FROM {_identifier(source.name)} AS {source_alias} "
            f"JOIN {_identifier(target.name)} AS {target_alias} ON {condition} "
            f"ORDER BY {order} LIMIT {_limit(request, policy)}"
        )
        return _query(request, sql)

    def _paired_document_context(self, request, schema, policy):
        """One bounded equality-joined sample; payload does not define the join."""
        if set(request.parameters) - {"limit"}:
            raise EvidenceProbeCompilerError(
                "Paired document_flow accepts only the bounded limit parameter; "
                "raw SQL and filters are not supported."
            )
        source, target = request.tables
        selected, ordering, aliases = [], [], []
        for table, alias, prefix in ((source, "s", "source"), (target, "t", "target")):
            for index, column in enumerate(request.columns[table], start=1):
                value = _qualified(alias, column)
                selected.append(
                    f"{value} AS {_identifier(f'{prefix}_value_{index}_{column}')}"
                )
                ordering.append(value)
                aliases.append(_identifier(f'{prefix}_value_{index}_{column}'))
        condition = _join_condition(
            "s",
            request.join_key_columns[source],
            "t",
            request.join_key_columns[target],
        )
        sql = (
            f"SELECT {', '.join(selected)} FROM {_identifier(source)} AS s "
            f"JOIN {_identifier(target)} AS t ON {condition} "
            f"ORDER BY {', '.join(ordering)} LIMIT {_limit(request, policy)}"
        )
        # Same-name positional keys can use SQLite's exact INNER USING form.
        # All projections remain qualified, so neither payload side is merged.
        # Reusing explicit result aliases preserves each ordering expression's
        # affinity/collation without repeating its qualified AST. Keep existing
        # valid SQL bytes/cache signatures unchanged; never relax sandbox caps.
        from sqlglot import parse_one

        if (
            request.join_key_columns[source] == request.join_key_columns[target]
            and len(list(parse_one(sql, read="sqlite").walk())) > policy.max_ast_nodes
        ):
            compact = (
                f"SELECT {', '.join(selected)} FROM {_identifier(source)} AS s "
                f"JOIN {_identifier(target)} AS t "
                f"USING ({_columns(request.join_key_columns[source])}) "
                f"ORDER BY {', '.join(aliases)} LIMIT {_limit(request, policy)}"
            )
            if (
                len(list(parse_one(compact, read="sqlite").walk()))
                <= policy.max_ast_nodes
            ):
                sql = compact
        return _query(request, sql)

    def _validate_request_schema(
        self,
        request: EvidenceRequest,
        schema: SchemaContext,
    ) -> None:
        try:
            _validate_document_flow_join_keys(
                request.probe_type,
                request.tables,
                request.columns,
                request.join_key_columns,
                request.expected_result_shape,
            )
        except ValueError as exc:
            raise EvidenceProbeCompilerError(str(exc)) from exc
        if len(request.tables) != len(set(request.tables)):
            raise EvidenceProbeCompilerError("Evidence tables must be unique.")
        known_tables = set(schema.table_names)
        if set(request.tables) - known_tables:
            raise EvidenceProbeCompilerError(
                "Evidence request references an unknown table."
            )
        for table_name, columns in request.columns.items():
            if not columns or len(columns) != len(set(columns)):
                raise EvidenceProbeCompilerError(
                    "Evidence columns must be non-empty and unique."
                )
            known_columns = set(schema.column_names(table_name))
            if set(columns) - known_columns:
                raise EvidenceProbeCompilerError(
                    "Evidence request references an unknown column."
                )


def _query(
    request: EvidenceRequest,
    sql: str,
    *,
    parameters: list[JsonValue] | None = None,
) -> EvidenceQuery:
    return EvidenceQuery(
        sql=sql,
        parameters=list(parameters or []),
        tables=request.tables,
        columns=request.columns,
        probe_type=request.probe_type,
    )


def _single_table_columns(
    request: EvidenceRequest,
    schema: SchemaContext,
) -> tuple[TableInfo, list[str]]:
    if len(request.tables) != 1:
        raise EvidenceProbeCompilerError("Probe requires exactly one table.")
    table = schema.get_table(request.tables[0])
    columns = request.columns.get(table.name, [])
    if not columns:
        raise EvidenceProbeCompilerError("Probe requires at least one column.")
    return table, columns


def _single_column(
    request: EvidenceRequest,
    schema: SchemaContext,
) -> tuple[TableInfo, str]:
    table, columns = _single_table_columns(request, schema)
    if len(columns) != 1:
        raise EvidenceProbeCompilerError("Probe requires exactly one column.")
    return table, columns[0]


def _relation(
    request: EvidenceRequest,
    schema: SchemaContext,
) -> tuple[TableInfo, list[str], TableInfo, list[str]]:
    if len(request.tables) != 2:
        raise EvidenceProbeCompilerError(
            "Relation probe requires ordered source and target tables."
        )
    source = schema.get_table(request.tables[0])
    target = schema.get_table(request.tables[1])
    source_columns = request.columns.get(source.name, [])
    target_columns = request.columns.get(target.name, [])
    if not source_columns or len(source_columns) != len(target_columns):
        paired_count = min(len(source_columns), len(target_columns))
        raise EvidenceProbeCompilerError(
            "Relation probe requires equally sized, non-empty source and target "
            "keys with exact positional correspondence. "
            f"Source {source.name}: {len(source_columns)} columns; "
            f"target {target.name}: {len(target_columns)} columns. "
            f"Unpaired source columns: {source_columns[paired_count:]!r}; "
            f"unpaired target columns: {target_columns[paired_count:]!r}. "
            "Inspect unmatched key dimensions separately; do not drop identity "
            "fields or invent counterparts. Partial overlap alone is not "
            "occurrence identity evidence."
        )
    return source, source_columns, target, target_columns


def _limit(request: EvidenceRequest, policy: EvidencePolicy) -> int:
    value = request.parameters.get("limit", policy.max_rows_per_query)
    if isinstance(value, bool) or not isinstance(value, int):
        raise EvidenceProbeCompilerError("Probe limit must be an integer.")
    if not 1 <= value <= policy.max_rows_per_query:
        raise EvidenceProbeCompilerError("Probe limit exceeds the evidence policy.")
    return value


def _join_condition(
    source_alias: str,
    source_columns: list[str],
    target_alias: str,
    target_columns: list[str],
) -> str:
    return " AND ".join(
        f"{_qualified(source_alias, source)} = {_qualified(target_alias, target)}"
        for source, target in zip(
            source_columns,
            target_columns,
            strict=True,
        )
    )


def _identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def _qualified(alias: str, column: str) -> str:
    return f"{_identifier(alias)}.{_identifier(column)}"


def _columns(columns: list[str]) -> str:
    return ", ".join(_identifier(column) for column in columns)
