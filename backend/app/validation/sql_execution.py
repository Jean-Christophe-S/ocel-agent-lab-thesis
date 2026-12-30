from __future__ import annotations

import re
from pathlib import Path
from time import perf_counter

from app.datasets.manager import DatasetError, DatasetManager, UnsafeQueryError
from app.domain.models import (
    MaterializedRowsReference,
    SQLExecutionResult,
    SQLGenerationResult,
)

INTERMEDIATE_TABLE_COMMENT = re.compile(
    r"^\s*--\s*intermediate_table\s*:\s*(?P<table>[A-Za-z_][A-Za-z0-9_]*)\s*$",
    re.IGNORECASE | re.MULTILINE,
)
CREATE_TEMP_TABLE = re.compile(
    r"CREATE\s+(?:TEMP\s+|TEMPORARY\s+)?TABLE\s+(?P<table>[A-Za-z_][A-Za-z0-9_]*)\s+AS\s+(?P<select>SELECT\b.*)",
    re.IGNORECASE | re.DOTALL,
)


class SQLExecutionTool:
    """Executes generated intermediate-table SQL as safe preview SELECTs."""

    def __init__(self, dataset_manager: DatasetManager) -> None:
        self.dataset_manager = dataset_manager

    def execute_generated_sql(
        self,
        dataset_id: str,
        sql_result: SQLGenerationResult,
        preview_limit: int = 10,
        materialization_directory: Path | None = None,
    ) -> list[SQLExecutionResult]:
        results: list[SQLExecutionResult] = []
        writer = None
        if materialization_directory is not None:
            # Imported lazily to keep the validation package independent from
            # workflow package initialization.
            from app.workflow.storage import StreamingMaterializationWriter

            writer = StreamingMaterializationWriter(materialization_directory)
        try:
            for index, statement in enumerate(sql_result.generated_sql_statements):
                table_name = _infer_intermediate_table_name(
                    statement,
                    sql_result,
                    index,
                )
                start = perf_counter()
                try:
                    query = _read_only_query(statement)
                    preview_rows = []
                    if writer is None:
                        result = self.dataset_manager.execute_readonly_query_all(
                            dataset_id,
                            query,
                        )
                        materialized_rows = result.rows
                        preview_rows = result.rows[:preview_limit]
                    else:

                        def consume_batch(
                            rows,
                            *,
                            statement_index=index,
                            preview=preview_rows,
                        ):
                            writer.append(statement_index, rows)
                            remaining = preview_limit - len(preview)
                            if remaining > 0:
                                preview.extend(rows[:remaining])

                        result = self.dataset_manager.stream_readonly_query(
                            dataset_id,
                            query,
                            consume_batch,
                        )
                        materialized_rows = []
                    diagnostics = _diagnostics_for_query(
                        self.dataset_manager,
                        dataset_id,
                        table_name,
                        query,
                    )
                    if sql_result.extraction_plan:
                        audits = sql_result.extraction_plan.statements[index].row_audits
                        diagnostics["row_accounting"] = [
                            {**{k: v for k, v in audit.items() if k != "sql"},
                             **self.dataset_manager.execute_readonly_query(
                                 dataset_id, _read_only_query(audit["sql"]), limit=1,
                             ).rows[0]}
                            for audit in audits
                        ]
                        for audit in diagnostics["row_accounting"]:
                            if audit.get("origin") != "reference_identity_alias":
                                continue
                            violations = {
                                key: audit.get(key)
                                for key in (
                                    "invalid_reference_rows",
                                    "unsupported_reference_members",
                                    "unknown_reference_members",
                                    "ambiguous_reference_members",
                                )
                                if audit.get(key)
                            }
                            if violations:
                                raise ValueError(
                                    "Identity alias full-source membership "
                                    "audit failed for "
                                    f"{audit['object_type']}: {violations}"
                                )
                    elapsed_ms = (perf_counter() - start) * 1000
                    results.append(
                        SQLExecutionResult(
                            statement_index=index,
                            sql=statement,
                            intermediate_table_name=table_name,
                            success=True,
                            columns=result.columns,
                            preview_rows=preview_rows,
                            materialized_rows=materialized_rows,
                            materialized_rows_reference=(
                                MaterializedRowsReference(
                                    path="materialized_rows.sqlite",
                                    statement_index=index,
                                    row_count=result.row_count,
                                )
                                if writer is not None
                                else None
                            ),
                            row_count=result.row_count,
                            diagnostics={
                                **diagnostics,
                                **_provenance_for_statement(
                                    sql_result,
                                    index,
                                    table_name,
                                ),
                                "materialization_complete": True,
                                "materialization_mode": (
                                    "streamed_sqlite"
                                    if writer is not None
                                    else "legacy_in_memory"
                                ),
                            },
                            execution_time_ms=elapsed_ms,
                        )
                    )
                except (DatasetError, UnsafeQueryError, ValueError) as exc:
                    elapsed_ms = (perf_counter() - start) * 1000
                    results.append(
                        SQLExecutionResult(
                            statement_index=index,
                            sql=statement,
                            intermediate_table_name=table_name,
                            success=False,
                            error_message=str(exc),
                            execution_time_ms=elapsed_ms,
                        )
                    )
            if writer is not None:
                writer.finalize(results)
        except Exception:
            if writer is not None:
                writer.abort()
            raise
        return results


def _diagnostics_for_query(
    dataset_manager: DatasetManager,
    dataset_id: str,
    table_name: str | None,
    query: str,
) -> dict[str, object]:
    if table_name != "events":
        return {}

    duplicate_query = _duplicate_event_ids_query(query)
    try:
        duplicate_result = dataset_manager.execute_readonly_query(
            dataset_id,
            duplicate_query,
            limit=10,
        )
    except (DatasetError, UnsafeQueryError, ValueError) as exc:
        return {"duplicate_event_ids_diagnostic_error": str(exc)}
    return {"duplicate_event_ids": duplicate_result.rows}


def _duplicate_event_ids_query(query: str) -> str:
    normalized = query.strip().rstrip(";")
    return (
        "SELECT event_id, COUNT(*) AS duplicate_count "
        f"FROM ({normalized}) AS generated_events "
        "GROUP BY event_id "
        "HAVING COUNT(*) > 1"
    )


def _provenance_for_statement(
    sql_result: SQLGenerationResult,
    index: int,
    table_name: str | None,
) -> dict[str, object]:
    if (
        sql_result.extraction_plan is None
        or index >= len(sql_result.extraction_plan.statements)
    ):
        return {
            "statement_index": index,
            "intermediate_table": table_name,
        }
    statement = sql_result.extraction_plan.statements[index]
    return {
        "statement_index": index,
        "intermediate_table": table_name,
        "extraction_plan_component": statement.blueprint_mapping,
        "purpose": statement.purpose,
    }


def _infer_intermediate_table_name(
    statement: str,
    sql_result: SQLGenerationResult,
    index: int,
) -> str | None:
    comment_match = INTERMEDIATE_TABLE_COMMENT.search(statement)
    if comment_match:
        return comment_match.group("table")

    create_match = CREATE_TEMP_TABLE.search(statement.strip().rstrip(";"))
    if create_match:
        return create_match.group("table")

    if index < len(sql_result.intermediate_tables):
        return sql_result.intermediate_tables[index].name
    return None


def _read_only_query(statement: str) -> str:
    """Normalize supported CREATE TABLE AS scaffolds back to SELECT previews."""
    normalized = statement.strip()
    create_match = CREATE_TEMP_TABLE.search(normalized.rstrip(";"))
    if create_match:
        normalized = create_match.group("select")

    query_lines = [
        line
        for line in normalized.splitlines()
        if not line.strip().lower().startswith("-- intermediate_table:")
    ]
    query = "\n".join(query_lines).strip()
    if not query.lower().startswith("select"):
        raise ValueError("Generated SQL must be a read-only SELECT statement.")
    return query
