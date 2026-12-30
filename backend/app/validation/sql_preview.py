"""Bounded SQL row previews and aggregate diagnostics before materialization."""

from __future__ import annotations

from math import ceil
from time import perf_counter

from pydantic import Field
from sqlglot import exp, parse
from sqlglot.errors import ParseError

from app.datasets.manager import DatasetError, DatasetManager, UnsafeQueryError
from app.domain.models import (
    ArtifactModel,
    JsonValue,
    SchemaContext,
    SQLGenerationResult,
    ValidationIssue,
)
from app.evidence.models import EvidencePolicy
from app.validation.sql_execution import (
    _infer_intermediate_table_name,
    _read_only_query,
)
from app.validation.sql_preview_complexity import (
    maximum_plan_branch_steps,
    query_complexity,
)


class SQLQueryGate(ArtifactModel):
    allowed: bool
    reason: str
    ast_node_count: int = Field(ge=0)
    join_count: int = Field(ge=0)
    cte_count: int = Field(ge=0)
    subquery_depth: int = Field(ge=0)
    source_tables: list[str] = Field(default_factory=list)
    estimated_source_rows: int = Field(ge=0)
    query_plan: list[dict[str, JsonValue]] = Field(default_factory=list)
    query_plan_step_count: int = Field(ge=0)
    limit_discounts_scan_cost: bool = False
    complexity_accounting: str = "whole_statement"
    independent_union_count: int = Field(default=0, ge=0)
    maximum_unit_ast_nodes: int | None = Field(default=None, ge=0)
    maximum_unit_joins: int | None = Field(default=None, ge=0)
    maximum_unit_plan_steps: int | None = Field(default=None, ge=0)
    virtual_table_functions: list[str] = Field(default_factory=list)
    query_plan_complete: bool | None = None
    resource_limits: dict[str, int] = Field(default_factory=dict)


class SQLRowPreview(ArtifactModel):
    statement_index: int = Field(ge=0)
    intermediate_table: str | None = None
    columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, JsonValue]] = Field(default_factory=list)
    row_limit: int = Field(ge=1)
    execution_time_ms: float = Field(ge=0)
    truncated_or_unknown: bool = True
    proves_complete_validity: bool = False


class SQLAggregateDiagnostics(ArtifactModel):
    statement_index: int = Field(ge=0)
    intermediate_table: str | None = None
    metrics: dict[str, JsonValue] = Field(default_factory=dict)
    duplicate_identifier_samples: list[dict[str, JsonValue]] = Field(
        default_factory=list
    )
    execution_time_ms: float = Field(ge=0)
    complete_for_reported_aggregates: bool = False
    proves_complete_validity: bool = False
    error: str | None = None


class SQLStatementPreview(ArtifactModel):
    statement_index: int = Field(ge=0)
    intermediate_table: str | None = None
    gate: SQLQueryGate
    row_preview: SQLRowPreview | None = None
    aggregate_diagnostics: SQLAggregateDiagnostics | None = None


class SQLPreviewRound(ArtifactModel):
    round_number: int = Field(ge=1)
    statements: list[SQLStatementPreview] = Field(default_factory=list)
    issues: list[ValidationIssue] = Field(default_factory=list)
    blueprint_signature: str | None = None
    sql_signature: str


class SQLPreviewReport(ArtifactModel):
    rounds: list[SQLPreviewRound] = Field(default_factory=list)
    recompile_count: int = Field(default=0, ge=0, le=1)
    maximum_recompiles: int = Field(default=1, ge=0, le=1)
    full_materialization_required: bool = True
    full_validation_required: bool = True
    stop_reason: str | None = None

    @property
    def latest_issues(self) -> list[ValidationIssue]:
        return self.rounds[-1].issues if self.rounds else []


class SQLPreviewExecutor:
    """Execute bounded previews without claiming complete extraction validity."""

    def __init__(self, dataset_manager: DatasetManager) -> None:
        self.dataset_manager = dataset_manager

    def run(
        self,
        dataset_id: str,
        schema: SchemaContext,
        sql_result: SQLGenerationResult,
        policy: EvidencePolicy,
        *,
        round_number: int = 1,
        fanout_ratio_threshold: float = 10.0,
        blueprint_signature: str | None = None,
    ) -> SQLPreviewRound:
        statements: list[SQLStatementPreview] = []
        issues: list[ValidationIssue] = []
        for index, statement in enumerate(sql_result.generated_sql_statements):
            statement_started = perf_counter()
            deadline = (
                statement_started + policy.sql_preview_timeout_milliseconds / 1000
            )
            table_name = _infer_intermediate_table_name(statement, sql_result, index)
            try:
                query = _read_only_query(statement)
                gate = self._gate(dataset_id, schema, query, policy, deadline=deadline)
            except (DatasetError, UnsafeQueryError, ValueError) as exc:
                gate = SQLQueryGate(
                    allowed=False,
                    reason=_safe_error(exc),
                    ast_node_count=0,
                    join_count=0,
                    cte_count=0,
                    subquery_depth=0,
                    estimated_source_rows=0,
                    query_plan_step_count=0,
                    resource_limits=_preview_limits(policy),
                )
                query = ""
            if not gate.allowed:
                statements.append(
                    SQLStatementPreview(
                        statement_index=index,
                        intermediate_table=table_name,
                        gate=gate,
                    )
                )
                issues.append(_gate_issue(index, table_name, gate))
                continue
            preview = None
            try:
                preview = self._row_preview(
                    dataset_id,
                    query,
                    index,
                    table_name,
                    policy.sql_preview_row_limit,
                    policy,
                    deadline,
                )
                diagnostics = self._aggregate_diagnostics(
                    dataset_id,
                    query,
                    index,
                    table_name,
                    policy,
                    deadline,
                )
            except (DatasetError, UnsafeQueryError, ValueError) as exc:
                diagnostics = SQLAggregateDiagnostics(
                    statement_index=index,
                    intermediate_table=table_name,
                    execution_time_ms=(perf_counter() - statement_started) * 1000,
                    error=_safe_error(exc),
                )
            if diagnostics.error and _resource_failure(diagnostics.error):
                gate = gate.model_copy(
                    update={"allowed": False, "reason": diagnostics.error}
                )
            statements.append(
                SQLStatementPreview(
                    statement_index=index,
                    intermediate_table=table_name,
                    gate=gate,
                    row_preview=preview,
                    aggregate_diagnostics=diagnostics,
                )
            )
            issues.extend(
                [_gate_issue(index, table_name, gate)]
                if not gate.allowed
                else _diagnostic_issues(
                    table_name,
                    diagnostics,
                    fanout_ratio_threshold,
                )
            )
        return SQLPreviewRound(
            round_number=round_number,
            statements=statements,
            issues=list({issue.issue_id: issue for issue in issues}.values()),
            blueprint_signature=blueprint_signature,
            sql_signature=_sql_signature(sql_result),
        )

    def _gate(
        self,
        dataset_id: str,
        schema: SchemaContext,
        query: str,
        policy: EvidencePolicy,
        *,
        deadline: float | None = None,
    ) -> SQLQueryGate:
        if deadline is None:
            deadline = perf_counter() + policy.sql_preview_timeout_milliseconds / 1000
        if len(query.encode("utf-8")) > policy.max_sql_preview_query_bytes:
            raise ValueError("preview_query_byte_budget_exceeded")
        try:
            trees = parse(query, read="sqlite")
        except ParseError as exc:
            raise ValueError("Preview SQL syntax error: " + str(exc)[:200]) from exc
        if len(trees) != 1:
            raise ValueError("Preview requires exactly one SQL AST.")
        tree = trees[0]
        if tree is None or not isinstance(tree, (exp.Select, exp.Union)):
            raise ValueError("Preview permits only SELECT/UNION query structures.")
        # Parentheses group existing expressions; they add no operation or scan.
        # Count semantic nodes so safety-preserving compiler parentheses do not
        # alone reject the same bounded query.
        nodes = [node for node in tree.walk() if not isinstance(node, exp.Paren)]
        joins = list(tree.find_all(exp.Join))
        ctes = list(tree.find_all(exp.CTE))
        subquery_depth = _maximum_subquery_depth(tree)
        complexity = query_complexity(tree, schema)
        source_tables = complexity.physical_sources
        schema_rows = {
            table.name: max(table.row_count or 0, 0) for table in schema.tables
        }
        estimated_rows = sum(schema_rows.get(table, 0) for table in source_tables)
        rejected_reason = None
        if complexity.maximum_ast_nodes > policy.max_sql_preview_ast_nodes:
            rejected_reason = "preview_ast_node_budget_exceeded"
        elif complexity.maximum_joins > policy.max_sql_preview_joins:
            rejected_reason = "preview_join_budget_exceeded"
        elif len(ctes) > policy.max_ctes_per_query:
            rejected_reason = "preview_cte_budget_exceeded"
        elif subquery_depth > policy.max_subquery_depth:
            rejected_reason = "preview_subquery_depth_exceeded"
        elif estimated_rows > policy.max_sql_preview_estimated_source_rows:
            rejected_reason = "preview_estimated_scan_budget_exceeded"
        elif any(_unsafe_join(join) for join in joins):
            rejected_reason = "preview_cross_or_natural_join_rejected"

        query_plan: list[dict[str, JsonValue]] = []
        maximum_plan_steps = None
        query_plan_complete = None
        if rejected_reason is None:
            query_plan = self.dataset_manager.explain_readonly_query_plan(
                dataset_id,
                query,
                **_preview_plan_limits(policy, deadline),
            )
            query_plan_complete = len(query_plan) < 2_000
            maximum_plan_steps = (
                maximum_plan_branch_steps(query_plan)
                if complexity.independent_union_count
                else len(query_plan)
            )
            if not query_plan_complete:
                rejected_reason = "preview_query_plan_incomplete"
            elif maximum_plan_steps > policy.max_sql_preview_plan_steps:
                rejected_reason = "preview_query_plan_step_budget_exceeded"
        return SQLQueryGate(
            allowed=rejected_reason is None,
            reason=rejected_reason or "bounded_preview_allowed",
            ast_node_count=len(nodes),
            join_count=len(joins),
            cte_count=len(ctes),
            subquery_depth=subquery_depth,
            source_tables=source_tables,
            estimated_source_rows=estimated_rows,
            query_plan=query_plan,
            query_plan_step_count=len(query_plan),
            complexity_accounting=(
                "union_all_arm_with_shared_context"
                if complexity.independent_union_count
                else "whole_statement"
            ),
            independent_union_count=complexity.independent_union_count,
            maximum_unit_ast_nodes=complexity.maximum_ast_nodes,
            maximum_unit_joins=complexity.maximum_joins,
            maximum_unit_plan_steps=maximum_plan_steps,
            virtual_table_functions=complexity.virtual_functions,
            query_plan_complete=query_plan_complete,
            resource_limits=_preview_limits(policy),
        )

    def _row_preview(
        self,
        dataset_id: str,
        query: str,
        statement_index: int,
        table_name: str | None,
        limit: int,
        policy: EvidencePolicy,
        deadline: float,
    ) -> SQLRowPreview:
        start = perf_counter()
        result = self.dataset_manager.execute_readonly_query(
            dataset_id,
            f"SELECT * FROM ({query}) AS bounded_preview LIMIT {int(limit)}",
            limit=limit,
            **_preview_query_limits(policy, deadline),
        )
        _preview_query_limits(policy, deadline)  # Do not publish an over-budget result.
        return SQLRowPreview(
            statement_index=statement_index,
            intermediate_table=table_name,
            columns=result.columns,
            rows=result.rows,
            row_limit=limit,
            execution_time_ms=(perf_counter() - start) * 1000,
            truncated_or_unknown=len(result.rows) >= limit,
        )

    def _aggregate_diagnostics(
        self,
        dataset_id: str,
        query: str,
        statement_index: int,
        table_name: str | None,
        policy: EvidencePolicy,
        deadline: float,
    ) -> SQLAggregateDiagnostics:
        start = perf_counter()
        try:
            aggregate_query = _aggregate_query(query, table_name)
            result = self.dataset_manager.execute_readonly_query(
                dataset_id,
                aggregate_query,
                limit=1,
                **_preview_query_limits(policy, deadline),
            )
            metrics = result.rows[0] if result.rows else {}
            # A complete COUNT/DISTINCT aggregate already proves uniqueness.
            # Do not rescan a large generated UNION merely to find no examples.
            proven_unique = (
                table_name in {"events", "objects"}
                and isinstance(metrics.get("row_count"), int)
                and metrics.get("row_count") == metrics.get("distinct_identifier_count")
                and metrics.get("null_identifier_count") in {0, None}
            )
            duplicates = [] if proven_unique else _duplicate_identifier_rows(
                self.dataset_manager, dataset_id, query, table_name, policy, deadline,
            )
            _preview_query_limits(policy, deadline)
            return SQLAggregateDiagnostics(
                statement_index=statement_index,
                intermediate_table=table_name,
                metrics=metrics,
                duplicate_identifier_samples=duplicates,
                execution_time_ms=(perf_counter() - start) * 1000,
                complete_for_reported_aggregates=True,
            )
        except (DatasetError, UnsafeQueryError, ValueError) as exc:
            return SQLAggregateDiagnostics(
                statement_index=statement_index,
                intermediate_table=table_name,
                execution_time_ms=(perf_counter() - start) * 1000,
                error=_safe_error(exc),
            )


def _aggregate_query(query: str, table_name: str | None) -> str:
    identifier_columns = {
        "events": ("event_id", "event_type"),
        "objects": ("object_id", "object_type"),
    }
    if table_name in identifier_columns:
        identifier, type_column = identifier_columns[table_name]
        return (
            "SELECT COUNT(*) AS row_count, "
            f"SUM(CASE WHEN {identifier} IS NULL OR {identifier} = '' "
            "THEN 1 ELSE 0 END) AS null_identifier_count, "
            f"COUNT(DISTINCT {identifier}) AS distinct_identifier_count, "
            f"COUNT(DISTINCT {type_column}) AS distinct_type_count "
            f"FROM ({query}) AS generated_rows"
        )
    if table_name == "event_object_relations":
        return (
            "SELECT COUNT(*) AS row_count, "
            "SUM(CASE WHEN event_id IS NULL OR event_id = '' THEN 1 ELSE 0 END) "
            "AS null_event_id_count, "
            "SUM(CASE WHEN object_id IS NULL OR object_id = '' THEN 1 ELSE 0 END) "
            "AS null_object_id_count, "
            "COUNT(DISTINCT event_id) AS distinct_event_id_count, "
            "COUNT(DISTINCT object_id) AS distinct_object_id_count "
            f"FROM ({query}) AS generated_rows"
        )
    if table_name == "object_object_relations":
        return (
            "SELECT COUNT(*) AS row_count, "
            "SUM(CASE WHEN object_id_1 IS NULL OR object_id_1 = '' THEN 1 ELSE 0 "
            "END) AS null_source_id_count, "
            "SUM(CASE WHEN object_id_2 IS NULL OR object_id_2 = '' THEN 1 ELSE 0 "
            "END) AS null_target_id_count, "
            "COUNT(DISTINCT object_id_1) AS distinct_source_id_count, "
            "COUNT(DISTINCT object_id_2) AS distinct_target_id_count "
            f"FROM ({query}) AS generated_rows"
        )
    return f"SELECT COUNT(*) AS row_count FROM ({query}) AS generated_rows"


def _duplicate_identifier_rows(
    manager: DatasetManager,
    dataset_id: str,
    query: str,
    table_name: str | None,
    policy: EvidencePolicy,
    deadline: float,
) -> list[dict[str, JsonValue]]:
    fields = {
        "events": ("event_id", "event_type"),
        "objects": ("object_id", "object_type"),
    }.get(table_name)
    if fields is None:
        return []
    identifier, type_column = fields
    result = manager.execute_readonly_query(
        dataset_id,
        (
            f"SELECT {identifier} AS identifier, "
            f"GROUP_CONCAT(DISTINCT {type_column}) AS affected_types, "
            "COUNT(*) AS duplicate_count "
            f"FROM ({query}) AS generated_rows "
            f"WHERE {identifier} IS NOT NULL AND {identifier} <> '' "
            f"GROUP BY {identifier} HAVING COUNT(*) > 1 "
            "ORDER BY duplicate_count DESC, identifier LIMIT 10"
        ),
        limit=10,
        **_preview_query_limits(policy, deadline),
    )
    return result.rows


def _diagnostic_issues(
    table_name: str | None,
    diagnostics: SQLAggregateDiagnostics,
    fanout_threshold: float,
) -> list[ValidationIssue]:
    if diagnostics.error is not None:
        return [
            _preview_issue(
                table_name,
                "sql_preview_diagnostics_failed",
                "SQL aggregate diagnostics could not be executed.",
                {"error": diagnostics.error},
                blocking=True,
                root_cause="agent4_translation",
            )
        ]
    metrics = diagnostics.metrics
    issues: list[ValidationIssue] = []
    row_count = int(metrics.get("row_count", 0) or 0)
    if row_count == 0:
        issues.append(
            _preview_issue(
                table_name,
                "sql_preview_zero_rows",
                "Aggregate preview diagnostics observed zero generated rows.",
                {"row_count": 0},
                blocking=False,
                root_cause="unknown",
            )
        )
    null_count = int(metrics.get("null_identifier_count", 0) or 0)
    if null_count:
        issues.append(
            _preview_issue(
                table_name,
                (
                    "null_materialized_event_id"
                    if table_name == "events"
                    else "null_materialized_object_id"
                ),
                "Aggregate diagnostics found null generated identifiers.",
                {"null_count": null_count, "total_rows": row_count},
                blocking=True,
                root_cause="agent3_mapping",
            )
        )
    if diagnostics.duplicate_identifier_samples:
        affected_types = sorted(
            {
                item
                for row in diagnostics.duplicate_identifier_samples
                for item in str(row.get("affected_types") or "").split(",")
                if item
            }
        )
        issues.append(
            _preview_issue(
                table_name,
                (
                    "duplicate_materialized_event_id"
                    if table_name == "events"
                    else "duplicate_materialized_object_id"
                ),
                "Aggregate diagnostics found duplicate generated identifiers.",
                {
                    "affected_types": affected_types,
                    "sample": diagnostics.duplicate_identifier_samples,
                },
                blocking=True,
                root_cause="agent3_mapping",
            )
        )
    if table_name == "event_object_relations":
        distinct_events = int(metrics.get("distinct_event_id_count", 0) or 0)
        fanout = row_count / max(distinct_events, 1)
        if fanout > fanout_threshold:
            issues.append(
                _preview_issue(
                    table_name,
                    "sql_preview_relation_fanout_signal",
                    "Aggregate diagnostics observed potentially excessive E2O fan-out.",
                    {
                        "relation_rows": row_count,
                        "distinct_event_ids": distinct_events,
                        "fanout_ratio": fanout,
                        "configured_ratio_threshold": fanout_threshold,
                    },
                    blocking=False,
                    root_cause="ambiguous",
                )
            )
    return issues


def _gate_issue(
    index: int,
    table_name: str | None,
    gate: SQLQueryGate,
) -> ValidationIssue:
    resource_error = _resource_failure(gate.reason)
    compilation_error = any(
        marker in gate.reason.lower()
        for marker in (
            "no such column:",
            "no such table:",
            "ambiguous column name:",
            "syntax error",
        )
    )
    return ValidationIssue(
        issue_id=f"sql-preview-gated-{index}",
        category="sql_validation",
        severity="error",
        stage="agent4_sql",
        code="sql_preview_resource_budget_exceeded"
        if resource_error
        else "sql_preview_compilation_error"
        if compilation_error
        else "sql_preview_gated",
        message=(
            (
                f"Statement {index + 1} ({table_name or 'unknown'}) exhausted its "
                f"preview budget {gate.resource_limits}: {gate.reason}. "
                if resource_error
                else ""
            )
            + (
                "SQL compilation failed: " + gate.reason + ". "
                if compilation_error
                else "The statement exceeded the SQL preview query/plan gate. "
            )
            + "Final "
            "materialization remains required but cannot start until the gate "
            "is satisfied."
        ),
        affected_artifact="sql_preview_report",
        location=table_name,
        suggested_repair_target="agent3_blueprint" if compilation_error else "none",
        likely_root_cause="agent3_mapping" if compilation_error else "unknown",
        supported_repair_strategies=["targeted_llm_patch"]
        if compilation_error
        else ["no_repair"],
        observed=gate.model_dump(mode="json"),
        expected={"bounded_preview_allowed": True},
        blocking=True,
    )


def _preview_issue(
    table_name: str | None,
    code: str,
    message: str,
    observed: dict[str, JsonValue],
    *,
    blocking: bool,
    root_cause: str,
) -> ValidationIssue:
    slug = table_name or "unknown"
    return ValidationIssue(
        issue_id=f"sql-preview-{code.replace('_', '-')}-{slug}",
        category=(
            "ocel_structural_validation"
            if "identifier" in code or "materialized" in code
            else "sql_validation"
        ),
        severity="error" if blocking else "warning",
        stage="agent4_sql",
        code=code,
        message=message,
        affected_artifact="sql_preview_report",
        location=table_name,
        suggested_repair_target=(
            "agent3_blueprint" if root_cause == "agent3_mapping" else "agent4_sql"
        ),
        likely_root_cause=root_cause,
        supported_repair_strategies=(
            ["deterministic_patch", "human_review"]
            if root_cause == "agent3_mapping"
            else ["human_review"]
        ),
        observed=observed,
        expected={"preview_issue_absent": True},
        evidence=[
            {
                "evidence_type": "statistical_summary",
                "source_artifact": "sql_preview_report",
                "location": table_name,
                "value": {"confidence": "high", **observed},
            }
        ],
        blocking=blocking,
    )


def _maximum_subquery_depth(tree: exp.Expression) -> int:
    maximum = 0

    def visit(node: exp.Expression, depth: int) -> None:
        nonlocal maximum
        next_depth = depth + 1 if isinstance(node, exp.Subquery) else depth
        maximum = max(maximum, next_depth)
        for child in node.iter_expressions():
            visit(child, next_depth)

    visit(tree, 0)
    return maximum


def _unsafe_join(join: exp.Join) -> bool:
    kind = str(join.args.get("kind") or "").casefold()
    method = str(join.args.get("method") or "").casefold()
    return kind == "cross" or method == "natural"


def _sql_signature(sql_result: SQLGenerationResult) -> str:
    from app.evidence.signatures import stable_signature

    return stable_signature(sql_result.generated_sql_statements)


def _safe_error(exc: Exception) -> str:
    return f"{type(exc).__name__}: {str(exc)[:500]}"


def _preview_limits(policy):
    return {
        "statement_milliseconds": policy.sql_preview_timeout_milliseconds,
        "query_bytes": policy.max_sql_preview_query_bytes,
        "returned_bytes_per_query": policy.max_bytes_per_query,
        "returned_cells_per_query": policy.max_cells_per_query,
        "plan_rows": 2000,
        "plan_bytes": 512 * 1024,
        "plan_cells": 8000,
    }


def _preview_plan_limits(policy, deadline):
    # EXPLAIN returns at most 2,000 rows with SQLite's four metadata columns.
    # These are not source-data cells. Retain the same statement deadline and
    # complete-plan requirement, with a separate finite metadata allocation.
    limits = _preview_query_limits(policy, deadline)
    limits.update(max_bytes=512 * 1024, max_cells=8000)
    return limits


def _preview_query_limits(policy, deadline):
    remaining = ceil((deadline - perf_counter()) * 1000)
    if remaining <= 0:
        raise DatasetError(
            "preview_query_timeout: configured statement deadline exceeded"
        )
    return {
        "timeout_milliseconds": remaining,
        "max_bytes": policy.max_bytes_per_query,
        "max_cells": policy.max_cells_per_query,
    }


def _resource_failure(message):
    return any(
        marker in message
        for marker in (
            "preview_query_timeout",
            "preview_result_cell_budget_exceeded",
            "preview_result_byte_budget_exceeded",
            "preview_query_byte_budget_exceeded",
        )
    )
