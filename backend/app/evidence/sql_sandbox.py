import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

from pydantic import Field, field_validator
from sqlglot import exp, parse
from sqlglot.errors import ParseError

from app.domain.models import ArtifactModel, JsonValue
from app.evidence.models import (
    EvidenceCacheStatus,
    EvidencePolicy,
    EvidenceQuestionType,
    JsonReferenceFocus,
    JsonReferencePairFocus,
    RawProbeResult,
)
from app.evidence.signatures import stable_signature

_FORBIDDEN_PATH_PARTS = {
    "ground_truth",
    "ground-truth",
    "oracle",
    "reference",
    "references",
    "semantic_equivalence",
    "semantic-equivalence",
    "registry",
}
_FORBIDDEN_AST_KEYS = {
    "alter",
    "attach",
    "command",
    "commit",
    "copy",
    "create",
    "delete",
    "detach",
    "drop",
    "execute",
    "grant",
    "insert",
    "load_data",
    "merge",
    "pragma",
    "rollback",
    "set",
    "transaction",
    "truncate",
    "union",
    "update",
    "use",
}
_FORBIDDEN_FUNCTIONS = {
    "load_extension",
    "readfile",
    "writefile",
}
_SQL_SYNTAX_FUNCTION_NODES = (
    exp.And,
    exp.Case,
    exp.Exists,
)


class EvidenceQuery(ArtifactModel):
    """Internal query emitted by deterministic probe compilers, never by an agent."""

    sql: str = Field(min_length=1, max_length=50_000)
    parameters: list[JsonValue] = Field(default_factory=list)
    tables: list[str] = Field(min_length=1)
    columns: dict[str, list[str]]
    probe_type: EvidenceQuestionType
    reference_focus: JsonReferenceFocus | None = None
    reference_pair_focus: JsonReferencePairFocus | None = None

    @field_validator("parameters")
    @classmethod
    def _parameters_are_sqlite_scalars(
        cls,
        values: list[JsonValue],
    ) -> list[JsonValue]:
        if any(isinstance(value, (dict, list)) for value in values):
            raise ValueError("Evidence query parameters must be SQLite scalars.")
        return values


class ValidatedEvidenceQuery(ArtifactModel):
    normalized_sql: str
    parameters: list[JsonValue]
    tables: list[str]
    columns: dict[str, list[str]]
    probe_type: EvidenceQuestionType
    reference_focus: JsonReferenceFocus | None = None
    reference_pair_focus: JsonReferencePairFocus | None = None
    ast_nodes: int = Field(ge=1)
    joins: int = Field(ge=0)
    ctes: int = Field(ge=0)
    subquery_depth: int = Field(ge=0)
    query_signature: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")


class EvidenceSecurityError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class EvidenceExecutionError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class EvidenceDatasetChangedError(EvidenceExecutionError):
    pass


class EvidenceSQLSandbox:
    """AST-gated, read-only SQLite execution with independent runtime guards."""

    def __init__(self, runtime_roots: list[Path | str]) -> None:
        if not runtime_roots:
            raise ValueError("At least one runtime dataset root is required.")
        self.runtime_roots = tuple(Path(root).resolve() for root in runtime_roots)
        self._verified_sources: dict[Path, tuple[str, int, int]] = {}

    def verify_dataset_source(
        self,
        database_path: Path | str,
        expected_dataset_hash: str,
    ) -> Path:
        """Verify and memoize one runtime source before query or cache reuse."""
        path = self._validate_runtime_path(Path(database_path))
        stat_signature = _stat_signature(path)
        self._verified_source_hash(
            path,
            stat_signature,
            expected_dataset_hash,
        )
        return path

    def validate(
        self,
        query: EvidenceQuery,
        policy: EvidencePolicy,
    ) -> ValidatedEvidenceQuery:
        try:
            expressions = parse(query.sql, read="sqlite")
        except ParseError as exc:
            raise EvidenceSecurityError(
                "invalid_sql",
                "Evidence query could not be parsed as SQLite SQL.",
            ) from exc
        if len(expressions) != 1:
            raise EvidenceSecurityError(
                "multiple_statements",
                "Exactly one evidence query is allowed.",
            )
        tree = expressions[0]
        if not isinstance(tree, exp.Select):
            raise EvidenceSecurityError(
                "select_required",
                "Evidence queries must be a single SELECT or non-recursive CTE SELECT.",
            )

        nodes = list(tree.walk())
        forbidden = sorted({node.key for node in nodes} & _FORBIDDEN_AST_KEYS)
        if forbidden:
            raise EvidenceSecurityError(
                "forbidden_sql_structure",
                f"Forbidden evidence SQL structure: {forbidden[0]}.",
            )
        if len(nodes) > policy.max_ast_nodes:
            raise EvidenceSecurityError(
                "ast_complexity_exceeded",
                "Evidence query exceeds the AST complexity limit.",
            )

        with_nodes = list(tree.find_all(exp.With))
        if any(bool(node.args.get("recursive")) for node in with_nodes):
            raise EvidenceSecurityError(
                "recursive_cte_forbidden",
                "Recursive evidence CTEs are not allowed.",
            )
        ctes = list(tree.find_all(exp.CTE))
        if len(ctes) > policy.max_ctes_per_query:
            raise EvidenceSecurityError(
                "cte_limit_exceeded",
                "Evidence query exceeds the CTE limit.",
            )

        joins = list(tree.find_all(exp.Join))
        if len(joins) > policy.max_joins_per_query:
            raise EvidenceSecurityError(
                "join_limit_exceeded",
                "Evidence query exceeds the join limit.",
            )
        for join in joins:
            kind = str(join.args.get("kind") or "").upper()
            method = str(join.args.get("method") or "").upper()
            if kind == "CROSS" or method == "NATURAL":
                raise EvidenceSecurityError(
                    "explosive_join_forbidden",
                    "CROSS and NATURAL joins are not allowed for evidence queries.",
                )

        subquery_depth = _maximum_subquery_depth(tree)
        if subquery_depth > policy.max_subquery_depth:
            raise EvidenceSecurityError(
                "subquery_depth_exceeded",
                "Evidence query exceeds the subquery-depth limit.",
            )

        from app.evidence.relation_membership import full_membership_projection

        membership_projection = full_membership_projection(query, tree)
        for select in tree.find_all(exp.Select):
            limit = select.args.get("limit")
            if select is membership_projection:
                continue
            if limit is None:
                raise EvidenceSecurityError(
                    "bounded_limit_required",
                    "Every evidence SELECT requires an explicit bounded LIMIT.",
                )
            limit_expression = limit.args.get("expression")
            if (
                not isinstance(limit_expression, exp.Literal)
                or not limit_expression.is_int
            ):
                raise EvidenceSecurityError(
                    "literal_limit_required",
                    "Evidence query LIMIT must be a positive integer literal.",
                )
            requested_limit = int(limit_expression.this)
            if not 1 <= requested_limit <= policy.max_rows_per_query:
                raise EvidenceSecurityError(
                    "row_limit_exceeded",
                    "Evidence query LIMIT exceeds the policy.",
                )

        placeholders = list(tree.find_all(exp.Placeholder))
        if len(placeholders) != len(query.parameters):
            raise EvidenceSecurityError(
                "parameter_count_mismatch",
                "Evidence query parameters do not match its placeholders.",
            )
        for literal in tree.find_all(exp.Literal):
            if not isinstance(literal.parent, exp.Limit):
                raise EvidenceSecurityError(
                    "unbound_literal_forbidden",
                    "Evidence filter values must use bound parameters.",
                )

        cte_names = {cte.alias_or_name.lower() for cte in ctes}
        allowed_tables = {table.lower(): table for table in query.tables}
        physical_tables: set[str] = set()
        aliases: dict[str, str] = {}
        for table in tree.find_all(exp.Table):
            if table.db or table.catalog:
                raise EvidenceSecurityError(
                    "qualified_table_forbidden",
                    "Evidence queries cannot address attached databases.",
                )
            name = table.name.lower()
            if name in cte_names:
                continue
            if name not in allowed_tables:
                raise EvidenceSecurityError(
                    "table_not_allowed",
                    "Evidence query references a table outside its allowlist.",
                )
            physical_tables.add(name)
            aliases[(table.alias_or_name or table.name).lower()] = name
        if not physical_tables:
            raise EvidenceSecurityError(
                "source_table_required",
                "Evidence queries must read at least one allowed source table.",
            )

        allowed_columns = {
            table.lower(): {column.lower() for column in columns}
            for table, columns in query.columns.items()
        }
        if set(allowed_columns) - set(allowed_tables):
            raise EvidenceSecurityError(
                "column_allowlist_invalid",
                "Column allowlists must reference allowed tables.",
            )
        # USING names are Identifier nodes, not Column nodes. SQLite also does
        # not reliably authorize these implicit key reads separately. Require
        # every physical input to explicitly allow the complete USING key;
        # ambiguous derived/CTE-only names fail closed rather than bypassing
        # the ordinary qualified-column checks below.
        for join in joins:
            for identifier in join.args.get("using") or []:
                if not isinstance(identifier, exp.Identifier) or any(
                    identifier.name.lower() not in allowed_columns.get(table, set())
                    for table in physical_tables
                ):
                    raise EvidenceSecurityError(
                        "column_not_allowed",
                        "Evidence USING key is outside its source column allowlist.",
                    )
        union_columns = set().union(
            *(allowed_columns.get(table, set()) for table in physical_tables)
        )
        select_aliases = {
            alias.alias_or_name.lower()
            for alias in tree.find_all(exp.Alias)
            if alias.alias_or_name
        }
        for column in tree.find_all(exp.Column):
            column_name = column.name.lower()
            qualifier = column.table.lower()
            if qualifier:
                if qualifier in cte_names:
                    continue
                table_name = aliases.get(qualifier, qualifier)
                if column_name not in allowed_columns.get(table_name, set()):
                    raise EvidenceSecurityError(
                        "column_not_allowed",
                        "Evidence query references a column outside its allowlist.",
                    )
            elif column_name not in union_columns and column_name not in select_aliases:
                raise EvidenceSecurityError(
                    "column_not_allowed",
                    "Evidence query references a column outside its allowlist.",
                )

        focused = _validate_focused_json_template(query, tree)
        pair_focused = _validate_json_pair_template(query, tree)
        allowed_functions = {name.lower() for name in policy.allowed_functions}
        if focused:
            allowed_functions.add("like")
        for function in tree.find_all(exp.Func):
            # SQLGlot models a small set of SQL grammar constructs as ``Func``
            # nodes even though they are not callable database functions. The
            # SQLite authorizer still independently gates every real function.
            if isinstance(function, _SQL_SYNTAX_FUNCTION_NODES):
                continue
            if isinstance(function, exp.If) and isinstance(function.parent, exp.Case):
                continue
            name = function.sql_name().lower()
            if name in _FORBIDDEN_FUNCTIONS or name not in allowed_functions:
                raise EvidenceSecurityError(
                    "function_not_allowed",
                    "Evidence query uses a function outside its allowlist.",
                )

        normalized = tree.sql(dialect="sqlite", comments=False, pretty=False)
        signature = stable_signature(
            {
                "sql": normalized,
                "parameter_digest": stable_signature(query.parameters),
                "tables": sorted(query.tables),
                "columns": query.columns,
                "policy_version": policy.policy_version,
                **(
                    {"reference_focus": query.reference_focus.model_dump(mode="json")}
                    if focused
                    else {}
                ),
                **(
                    {
                        "reference_pair_focus": query.reference_pair_focus.model_dump(
                            mode="json"
                        )
                    }
                    if pair_focused
                    else {}
                ),
            }
        )
        return ValidatedEvidenceQuery(
            normalized_sql=normalized,
            parameters=query.parameters,
            tables=query.tables,
            columns=query.columns,
            probe_type=query.probe_type,
            reference_focus=query.reference_focus if focused else None,
            reference_pair_focus=query.reference_pair_focus if pair_focused else None,
            ast_nodes=len(nodes),
            joins=len(joins),
            ctes=len(ctes),
            subquery_depth=subquery_depth,
            query_signature=signature,
        )

    def execute(
        self,
        database_path: Path | str,
        query: EvidenceQuery,
        policy: EvidencePolicy,
        *,
        request_id: str,
        request_signature: str,
        evidence_id: str,
        expected_dataset_hash: str,
    ) -> RawProbeResult:
        path = self._validate_runtime_path(Path(database_path))
        before_stat = _stat_signature(path)
        before_hash = self._verified_source_hash(
            path,
            before_stat,
            expected_dataset_hash,
        )
        validated = self.validate(query, policy)
        started = time.monotonic()
        deadline = started + policy.query_timeout_milliseconds / 1_000
        uri = f"file:{quote(path.as_posix(), safe=':/')}?mode=ro"
        connection: sqlite3.Connection | None = None
        rows: list[dict[str, JsonValue]] = []
        # Exact UTF-8 size of the JSON array returned to the caller, including
        # brackets and row separators.
        bytes_returned = 2
        cells_returned = 0
        truncated = False
        observed_rows = 0
        try:
            connection = sqlite3.connect(uri, uri=True)
            connection.row_factory = sqlite3.Row
            connection.enable_load_extension(False)
            connection.execute("PRAGMA query_only = ON")
            connection.set_authorizer(
                _authorizer(
                    validated.tables,
                    validated.columns,
                    [
                        *policy.allowed_functions,
                        *(["like"] if validated.reference_focus else []),
                    ],
                )
            )
            connection.set_progress_handler(
                lambda: 1 if time.monotonic() >= deadline else 0,
                500,
            )
            cursor = connection.execute(
                validated.normalized_sql,
                tuple(validated.parameters),
            )
            while row := cursor.fetchone():
                observed_rows += 1
                normalized_row = _json_row(row)
                row_cells = len(normalized_row)
                row_bytes = len(
                    json.dumps(
                        normalized_row,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ).encode("utf-8")
                )
                encoded_row_bytes = row_bytes + (1 if rows else 0)
                if (
                    len(rows) >= policy.max_rows_per_query
                    or cells_returned + row_cells > policy.max_cells_per_query
                    or bytes_returned + encoded_row_bytes > policy.max_bytes_per_query
                ):
                    truncated = True
                    break
                rows.append(normalized_row)
                cells_returned += row_cells
                bytes_returned += encoded_row_bytes
        except sqlite3.DatabaseError as exc:
            if time.monotonic() >= deadline or "interrupted" in str(exc).lower():
                raise EvidenceExecutionError(
                    "query_timeout",
                    "Evidence query exceeded its database-time limit.",
                ) from exc
            if "not authorized" in str(exc).lower():
                raise EvidenceSecurityError(
                    "sqlite_authorizer_rejected",
                    "SQLite rejected the evidence query under the read-only policy.",
                ) from exc
            raise EvidenceExecutionError(
                "query_execution_failed",
                "Evidence query could not be executed.",
            ) from exc
        finally:
            if connection is not None:
                connection.set_progress_handler(None, 0)
                connection.close()

        after_stat = _stat_signature(path)
        if after_stat != before_stat:
            self._verified_sources.pop(path, None)
            raise EvidenceDatasetChangedError(
                "dataset_changed",
                "Dataset content changed during evidence acquisition.",
            )
        elapsed_ms = max(0, round((time.monotonic() - started) * 1_000))
        result_digest = stable_signature(rows)
        return RawProbeResult(
            evidence_id=evidence_id,
            request_id=request_id,
            request_signature=request_signature,
            dataset_hash=before_hash,
            policy_version=policy.policy_version,
            probe_version=policy.probe_version,
            probe_type=validated.probe_type,
            reference_focus=validated.reference_focus,
            reference_pair_focus=validated.reference_pair_focus,
            normalized_query=validated.normalized_sql,
            parameter_digest=stable_signature(validated.parameters),
            tables=validated.tables,
            columns=[item for values in validated.columns.values() for item in values],
            rows=rows,
            row_count=max(observed_rows, len(rows)),
            rows_returned=len(rows),
            bytes_returned=bytes_returned,
            cells_returned=cells_returned,
            database_milliseconds=elapsed_ms,
            result_digest=result_digest,
            truncated=truncated,
            cache_status=EvidenceCacheStatus.MISS,
        )

    def _verified_source_hash(
        self,
        path: Path,
        stat_signature: tuple[int, int],
        expected_dataset_hash: str,
    ) -> str:
        cached = self._verified_sources.get(path)
        if cached == (expected_dataset_hash, *stat_signature):
            return expected_dataset_hash
        content_hash = _file_sha256(path)
        if content_hash != expected_dataset_hash:
            raise EvidenceDatasetChangedError(
                "dataset_changed",
                "Dataset content does not match the evidence request.",
            )
        self._verified_sources[path] = (content_hash, *stat_signature)
        return content_hash

    def _validate_runtime_path(self, path: Path) -> Path:
        if path.is_symlink():
            raise EvidenceSecurityError(
                "symlink_source_forbidden",
                "Evidence sources cannot be symbolic links.",
            )
        resolved = path.resolve()
        if not resolved.is_file():
            raise EvidenceSecurityError(
                "dataset_unavailable",
                "Evidence source is not an available regular file.",
            )
        if not any(
            resolved != root and resolved.is_relative_to(root)
            for root in self.runtime_roots
        ):
            raise EvidenceSecurityError(
                "runtime_root_violation",
                "Evidence source is outside the configured runtime roots.",
            )
        if any(
            forbidden in part.lower()
            for part in resolved.parts
            for forbidden in _FORBIDDEN_PATH_PARTS
        ):
            raise EvidenceSecurityError(
                "reference_source_forbidden",
                "Reference and oracle artifacts cannot be runtime evidence sources.",
            )
        return resolved


def _maximum_subquery_depth(tree: exp.Expression) -> int:
    maximum = 0
    for node in tree.find_all(exp.Subquery):
        depth = 1
        parent = node.parent
        while parent is not None:
            if isinstance(parent, exp.Subquery):
                depth += 1
            parent = parent.parent
        maximum = max(maximum, depth)
    return maximum


def _authorizer(
    tables: list[str],
    columns: dict[str, list[str]],
    functions: list[str],
):
    allowed_tables = {table.lower() for table in tables}
    allowed_columns = {
        table.lower(): {column.lower() for column in values}
        for table, values in columns.items()
    }
    allowed_functions = {function.lower() for function in functions}

    def authorize(
        action_code: int,
        param1: str | None,
        param2: str | None,
        _database_name: str | None,
        _trigger_or_view: str | None,
    ) -> int:
        if action_code == sqlite3.SQLITE_SELECT:
            return sqlite3.SQLITE_OK
        if action_code == sqlite3.SQLITE_READ:
            table = (param1 or "").lower()
            column = (param2 or "").lower()
            if table in allowed_tables and (
                not column or column in allowed_columns.get(table, set())
            ):
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY
        if action_code == sqlite3.SQLITE_FUNCTION:
            function = (param2 or param1 or "").lower()
            return (
                sqlite3.SQLITE_OK
                if function in allowed_functions
                else sqlite3.SQLITE_DENY
            )
        return sqlite3.SQLITE_DENY

    return authorize


def _validate_focused_json_template(query, tree):
    """Allow LIKE only in this exact compiler template, never as a policy change."""
    if query.reference_focus is None:
        return False
    from app.evidence.focused_reference import focused_json_parameters, focused_json_sql

    valid = (
        query.probe_type == EvidenceQuestionType.JSON_PROFILE and len(query.tables) == 1
    )
    table = query.tables[0]
    columns = query.columns.get(table, [])
    valid = valid and len(columns) == 1 and set(query.columns) == {table}
    if valid:
        limit = tree.args["limit"].expression
        expected = parse(
            focused_json_sql(table, columns[0], int(limit.this)), read="sqlite"
        )[0]
        valid = tree == expected and query.parameters == focused_json_parameters(
            query.reference_focus
        )
    if not valid:
        raise EvidenceSecurityError(
            "invalid_focused_json_template",
            "Focused JSON execution requires the exact bounded compiler template.",
        )
    return True


def _validate_json_pair_template(query, tree):
    """Pair statistics must originate from the fixed bounded compiler template."""
    if query.reference_pair_focus is None:
        if query.probe_type == EvidenceQuestionType.VALUE_COOCCURRENCE:
            raise EvidenceSecurityError(
                "missing_json_pair_focus",
                "Value cooccurrence requires verified typed JSON pair focus.",
            )
        return False
    from app.evidence.json_pair_profile import json_pair_sql

    valid = (
        query.probe_type == EvidenceQuestionType.VALUE_COOCCURRENCE
        and query.reference_focus is None
        and len(query.tables) == 1
    )
    table = query.tables[0]
    columns = query.columns.get(table, [])
    valid = valid and len(columns) == 1 and set(query.columns) == {table}
    if valid:
        limit = tree.args["limit"].expression
        expected = parse(
            json_pair_sql(table, columns[0], int(limit.this)), read="sqlite"
        )[0]
        valid = tree == expected and not query.parameters
    if not valid:
        raise EvidenceSecurityError(
            "invalid_json_pair_template",
            "JSON pair execution requires the exact bounded compiler template.",
        )
    return True


def _json_row(row: sqlite3.Row) -> dict[str, JsonValue]:
    result: dict[str, JsonValue] = {}
    for key in row.keys():
        value: Any = row[key]
        if isinstance(value, bytes):
            result[key] = f"<blob:{len(value)} bytes>"
        elif value is None or isinstance(value, (str, int, float, bool)):
            result[key] = value
        else:
            result[key] = str(value)
    return result


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def _stat_signature(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns
