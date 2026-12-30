import hashlib
import json
import re
import sqlite3
from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path, PurePosixPath
from time import monotonic
from typing import Any
from urllib.parse import quote

import yaml
from sqlglot import Tokenizer
from sqlglot.errors import TokenError
from sqlglot.tokens import TokenType

from app.config import load_dataset_settings
from app.datasets.models import (
    DatasetAvailability,
    DatasetMetadata,
    DatasetSummary,
    QueryResult,
)
from app.domain.models import (
    ColumnInfo,
    ColumnProfile,
    DatasetSourceProvenance,
    ForeignKeyInfo,
    InferredRelationEvidence,
    SchemaContext,
    TableInfo,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATASETS_ROOT = REPO_ROOT / "datasets"
DATASET_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
SQLITE_HEADER = b"SQLite format 3\x00"
GIT_LFS_HEADER = b"version https://git-lfs.github.com/spec/v1"
FORBIDDEN_SOURCE_NAME = "ground_truth.ocel2.sqlite"
MAX_INFERRED_RELATION_PROFILES = 500
MATERIALIZATION_FETCH_BATCH_SIZE = 1_000


class DatasetError(Exception):
    pass


class DatasetNotFoundError(DatasetError):
    pass


class DatasetUnavailableError(DatasetError):
    pass


class TableNotFoundError(DatasetError):
    pass


class UnsafeQueryError(DatasetError):
    pass


class DatasetManager:
    """Discovers registered datasets and exposes guarded read-only SQLite access."""

    def __init__(
        self,
        datasets_root: Path | str = DEFAULT_DATASETS_ROOT,
        external_datasets_root: Path | str | None = None,
    ) -> None:
        self.datasets_root = Path(datasets_root)
        self._external_datasets_root = (
            Path(external_datasets_root) if external_datasets_root is not None else None
        )
        self._availability_cache: dict[
            tuple[str, str, int, int], DatasetAvailability
        ] = {}

    def list_datasets(self) -> list[DatasetSummary]:
        """Return datasets that have a dataset.yaml metadata file."""
        datasets: list[DatasetSummary] = []
        for metadata_path in sorted(self.datasets_root.glob("*/dataset.yaml")):
            metadata = self.load_metadata(metadata_path.parent.name)
            availability = self.check_availability(metadata.id)
            datasets.append(
                DatasetSummary(
                    id=metadata.id,
                    name=metadata.name,
                    description=metadata.description,
                    source_type=metadata.source_type,
                    relative_source_path=metadata.relative_source_path,
                    development_only=metadata.development_only,
                    tags=metadata.tags,
                    availability=availability,
                )
            )
        return datasets

    def load_metadata(self, dataset_id: str) -> DatasetMetadata:
        self._validate_dataset_id(dataset_id)
        dataset_dir = self._dataset_dir(dataset_id)
        metadata_path = dataset_dir / "dataset.yaml"
        if not metadata_path.exists():
            raise DatasetNotFoundError(f"Dataset not found: {dataset_id}")

        with metadata_path.open("r", encoding="utf-8") as file:
            raw_metadata = yaml.safe_load(file) or {}

        metadata = DatasetMetadata.model_validate(raw_metadata)
        if metadata.id != dataset_id:
            raise DatasetError(
                f"Dataset metadata id '{metadata.id}' does not match directory "
                f"'{dataset_id}'."
            )
        self._validate_source_metadata(metadata)
        return metadata

    def describe_dataset(self, dataset_id: str) -> DatasetMetadata:
        metadata = self.load_metadata(dataset_id)
        return metadata.model_copy(
            update={"availability": self.check_availability(dataset_id)}
        )

    def check_availability(
        self, dataset_id: str, *, quick_check: bool = False
    ) -> DatasetAvailability:
        """Return a safe status without exposing host paths or blocking startup."""
        metadata = self.load_metadata(dataset_id)
        expected = self._source_identifier(metadata)
        root = self._source_root(metadata)
        if root is None:
            return self._unavailable(
                metadata,
                "EXTERNAL_DATASETS_ROOT is not configured",
            )
        path = self._unchecked_source_path(metadata, root)
        try:
            stat = path.stat()
        except OSError:
            return self._unavailable(
                metadata, "the source file is missing or unreadable"
            )
        if not path.is_file():
            return self._unavailable(metadata, "the source is not a regular file")

        cache_key = (metadata.id, str(path), stat.st_mtime_ns, stat.st_size)
        if not quick_check and cache_key in self._availability_cache:
            return self._availability_cache[cache_key]

        try:
            with path.open("rb") as source:
                prefix = source.read(max(len(GIT_LFS_HEADER), len(SQLITE_HEADER)))
            if prefix.startswith(GIT_LFS_HEADER):
                result = self._unavailable(metadata, "the source is a Git LFS pointer")
            elif not prefix.startswith(SQLITE_HEADER):
                result = self._unavailable(metadata, "the SQLite header is invalid")
            else:
                connection = self._open_sqlite_readonly(path)
                try:
                    source_table = connection.execute(
                        "SELECT name FROM sqlite_master WHERE type='table' "
                        "AND substr(name, 1, 7) <> 'sqlite_' LIMIT 1"
                    ).fetchone()
                    if source_table is None:
                        result = self._unavailable(
                            metadata, "the SQLite source contains no user tables"
                        )
                    elif quick_check:
                        row = connection.execute("PRAGMA quick_check").fetchone()
                        if row is None or row[0] != "ok":
                            result = self._unavailable(
                                metadata, "SQLite quick_check did not return ok"
                            )
                        else:
                            result = DatasetAvailability(
                                available=True,
                                expected_relative_path=expected,
                            )
                    else:
                        result = DatasetAvailability(
                            available=True,
                            expected_relative_path=expected,
                        )
                finally:
                    connection.close()
        except (OSError, sqlite3.DatabaseError):
            result = self._unavailable(
                metadata, "the source cannot be opened as read-only SQLite"
            )

        if not quick_check:
            self._availability_cache[cache_key] = result
        return result

    def source_provenance(
        self,
        dataset_id: str,
        *,
        captured_at: datetime | None = None,
    ) -> DatasetSourceProvenance:
        metadata = self.load_metadata(dataset_id)
        path = self.resolve_source_path(metadata)
        digest = hashlib.sha256()
        try:
            with path.open("rb") as source:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(chunk)
            size_bytes = path.stat().st_size
        except OSError as exc:
            raise DatasetUnavailableError(
                self._unavailable(
                    metadata, "the source became unreadable during preflight"
                ).reason
                or "Dataset source became unreadable during preflight."
            ) from exc
        return DatasetSourceProvenance(
            dataset_id=metadata.id,
            source_type=metadata.source_type,
            source_identifier=self._source_identifier(metadata),
            storage="external" if metadata.relative_source_path else "repository",
            sha256=f"sha256:{digest.hexdigest()}",
            size_bytes=size_bytes,
            captured_at=captured_at or datetime.now(UTC),
        )

    def resolve_source_path(self, metadata: DatasetMetadata) -> Path:
        availability = self.check_availability(metadata.id)
        if not availability.available:
            raise DatasetUnavailableError(availability.reason or "Dataset unavailable.")
        root = self._source_root(metadata)
        if root is None:  # Guarded by check_availability; retained for type narrowing.
            raise DatasetUnavailableError("Dataset source root is unavailable.")
        return self._unchecked_source_path(metadata, root)

    def inspect_schema(self, dataset_id: str, sample_limit: int = 5) -> SchemaContext:
        """Extract tables, columns, keys, counts, and samples into SchemaContext."""
        metadata = self.load_metadata(dataset_id)
        connection = self._connect_readonly(metadata)
        try:
            table_names = self._table_names(connection)
            tables = [
                self._inspect_table(connection, metadata, table_name, sample_limit)
                for table_name in table_names
            ]
            foreign_keys = [
                foreign_key for table in tables for foreign_key in table.foreign_keys
            ]
            inferred_relations, inferred_relation_profiling = (
                self._infer_relation_evidence(
                    connection,
                    tables,
                    foreign_keys,
                )
            )
            return SchemaContext(
                tables=tables,
                foreign_keys=foreign_keys,
                inferred_relations=inferred_relations,
                metadata={
                    "dataset_id": metadata.id,
                    "dataset_name": metadata.name,
                    "development_only": metadata.development_only,
                    "inferred_relation_profiling": inferred_relation_profiling,
                    "declared_time_contracts": _declared_time_contracts(metadata),
                    "declared_calendar_compositions": _declared_calendar_compositions(
                        metadata
                    ),
                },
            )
        finally:
            connection.close()

    def inspect_schema_tier0(self, dataset_id: str) -> SchemaContext:
        """Return cheap schema metadata without value scans or inferred relations."""
        metadata = self.load_metadata(dataset_id)
        connection = self._connect_readonly(metadata)
        try:
            tables = [
                self._inspect_table(
                    connection,
                    metadata,
                    table_name,
                    sample_limit=0,
                    include_profiles=False,
                    include_samples=False,
                    include_row_count=False,
                )
                for table_name in self._table_names(connection)
            ]
            foreign_keys = [
                foreign_key for table in tables for foreign_key in table.foreign_keys
            ]
            return SchemaContext(
                tables=tables,
                foreign_keys=foreign_keys,
                inferred_relations=[],
                metadata={
                    "dataset_id": metadata.id,
                    "dataset_name": metadata.name,
                    "development_only": metadata.development_only,
                    "evidence_profile_tier": 0,
                    "value_scans_performed": False,
                    "declared_time_contracts": _declared_time_contracts(metadata),
                    "declared_calendar_compositions": _declared_calendar_compositions(
                        metadata
                    ),
                },
            )
        finally:
            connection.close()

    def inspect_schema_discovery(
        self, dataset_id: str, sample_limit: int = 3
    ) -> SchemaContext:
        """Bounded occupancy inventory and evidence-backed relation discovery.

        Counts are exact only below the scan cap. Unknown/partial never means empty.
        This has its own fixed discovery budget, separate from adaptive probes.
        """
        schema = self.inspect_schema_tier0(dataset_id)
        metadata = self.load_metadata(dataset_id)
        connection = self._connect_readonly(metadata)
        deadline = monotonic() + 5.0
        remaining_bytes = 1_048_576
        inventory = []
        connection.set_progress_handler(lambda: int(monotonic() >= deadline), 1000)
        try:
            for index, table in enumerate(schema.tables):
                item = {
                    "table": table.name,
                    "occupancy": "unknown",
                    "count_exact": False,
                }
                table.metadata["occupancy"] = "unknown"
                inventory.append(item)
                if index >= 200 or monotonic() >= deadline:
                    item["reason"] = "discovery_budget_exhausted"
                    continue
                quoted = _quote_identifier(table.name)
                try:
                    count = connection.execute(
                        f"SELECT COUNT(*) FROM (SELECT 1 FROM {quoted} LIMIT 1001)"
                    ).fetchone()[0]
                    table.row_count = count if count <= 1000 else None
                    occupancy = "populated" if count else "empty"
                    table.metadata.update(
                        occupancy=occupancy, row_count_lower_bound=count
                    )
                    item.update(
                        occupancy=occupancy,
                        count_exact=count <= 1000,
                        row_count_lower_bound=count,
                    )
                    # Bound cells in SQL before materializing them (including BLOBs).
                    # Truncated examples are not literal source values.
                    projections = []
                    for column in table.columns[:64]:
                        col = _quote_identifier(column.name)
                        if any(
                            token in column.name.casefold()
                            for token in (
                                "password",
                                "secret",
                                "access_token",
                                "api_key",
                                "private_key",
                            )
                        ):
                            projections.append(f"'[redacted]' AS {col}")
                            continue
                        projections.append(
                            f"CASE WHEN typeof({col}) = 'blob' THEN '[BLOB omitted]' "
                            f"WHEN typeof({col}) = 'text' AND length({col}) > 256 "
                            f"THEN substr({col}, 1, 256) || '[truncated]' "
                            f"ELSE {col} END AS {col}"
                        )
                    if (
                        count
                        and projections
                        and remaining_bytes > 0
                        and sample_limit > 0
                    ):
                        rows = connection.execute(
                            f"SELECT {', '.join(projections)} FROM {quoted} LIMIT ?",
                            (min(sample_limit, 3),),
                        ).fetchall()
                        samples = []
                        for row in rows:
                            value = dict(row)
                            size = len(json.dumps(value, default=str).encode("utf-8"))
                            if size > remaining_bytes:
                                break
                            samples.append(value)
                            remaining_bytes -= size
                        table.sample_rows = samples
                        table.metadata["sample_values_may_be_truncated"] = True
                except sqlite3.Error:
                    item["reason"] = "bounded_query_failed_or_timed_out"
            from app.datasets.complex_profiles import annotate_complex_sources

            # A separate bounded pass: do not consume the relation discovery budget.
            complex_deadline = monotonic() + 5.0
            connection.set_progress_handler(
                lambda: int(monotonic() >= complex_deadline), 1000
            )
            annotate_complex_sources(connection, schema)
            relation_deadline = monotonic() + 5.0
            connection.set_progress_handler(
                lambda: int(monotonic() >= relation_deadline), 1000
            )
            relations, profiling = self._infer_relation_evidence(
                connection,
                schema.tables,
                schema.foreign_keys,
                deadline=relation_deadline,
                max_profiles=100,
            )
            schema.inferred_relations = relations
            schema.metadata["inferred_relation_profiling"] = profiling
        finally:
            connection.set_progress_handler(None, 0)
            connection.close()
        schema.metadata.update(
            evidence_profile_tier="discovery_inventory",
            value_scans_performed=True,
            discovery_inventory=inventory,
            discovery_limits={
                "milliseconds": 5000,
                "relation_milliseconds": 5000,
                "complex_profile_milliseconds": 5000,
                "relation_profiles": 100,
                "tables": 200,
                "count_scan_rows_per_table": 1001,
                "sample_rows_per_table": min(max(sample_limit, 0), 3),
                "sample_bytes": 1048576,
                "sample_columns": 64,
            },
        )
        return schema

    def _infer_relation_evidence(
        self,
        connection: sqlite3.Connection,
        tables: list[TableInfo],
        foreign_keys: list[ForeignKeyInfo],
        *,
        deadline: float | None = None,
        max_profiles: int = MAX_INFERRED_RELATION_PROFILES,
    ) -> tuple[list[InferredRelationEvidence], dict[str, Any]]:
        """Profile plausible undeclared relations without mutating source data.

        Candidate generation is intentionally bounded to populated tables and
        identifier-like columns. Complete value inclusion is measured in SQLite;
        samples are used only to avoid obviously unrelated cross products.
        """

        populated = [
            table
            for table in tables
            if (table.row_count or 0) > 0
            or table.metadata.get("occupancy") == "populated"
        ]
        declared = {
            (
                item.source_table,
                tuple(item.source_columns),
                item.target_table,
                tuple(item.target_columns),
            )
            for item in foreign_keys
        }
        evidence: list[InferredRelationEvidence] = []
        profiles_evaluated = 0
        profiles_truncated = False
        for target in populated:
            if profiles_evaluated >= max_profiles or (
                deadline and monotonic() >= deadline
            ):
                profiles_truncated = True
                break
            for target_columns in _relation_target_column_sets(target):
                for source in populated:
                    if source.name == target.name:
                        continue
                    for (
                        source_columns,
                        name_score,
                        sample_overlap,
                        profile_overlap,
                    ) in _relation_source_column_sets(
                        source,
                        target,
                        target_columns,
                    ):
                        key = (
                            source.name,
                            tuple(source_columns),
                            target.name,
                            tuple(target_columns),
                        )
                        inverse_key = (key[2], key[3], key[0], key[1])
                        if key in declared or inverse_key in declared:
                            continue
                        if profiles_evaluated >= max_profiles or (
                            deadline is not None and monotonic() >= deadline
                        ):
                            profiles_truncated = True
                            continue
                        profiles_evaluated += 1
                        try:
                            stats = _relation_profile(
                                connection,
                                source,
                                source_columns,
                                target,
                                target_columns,
                            )
                        except sqlite3.OperationalError:
                            if deadline is None or monotonic() < deadline:
                                raise
                            profiles_truncated = True
                            continue
                        if stats["matching_distinct_values"] == 0:
                            continue
                        inclusion = stats["value_inclusion_ratio"]
                        if inclusion < 0.5 and name_score < 0.8:
                            continue
                        composite_compatible = _composite_key_compatible(
                            source,
                            source_columns,
                            target,
                            target_columns,
                        )
                        confidence = _inferred_relation_confidence(
                            inclusion=inclusion,
                            matching_distinct_values=stats["matching_distinct_values"],
                            source_null_rate=stats["source_null_rate"],
                            target_unique=stats["target_unique"],
                            composite_compatible=composite_compatible,
                            name_score=name_score,
                            sample_overlap=sample_overlap,
                            profile_overlap=profile_overlap,
                        )
                        # Snapshot uniqueness of a non-key is not durable identity.
                        if (
                            confidence == "high"
                            and target_columns != target.primary_key
                        ):
                            confidence = "medium"
                        fan_out = not stats["target_unique"]
                        automatic = (
                            confidence == "high"
                            and not fan_out
                            and composite_compatible
                        )
                        rationale = [
                            (
                                f"{inclusion:.3f} of distinct non-null source "
                                "keys occur in the target key profile."
                            ),
                            (
                                "The target key is unique."
                                if stats["target_unique"]
                                else "The target key is not unique; joins may fan out."
                            ),
                            (f"Source null rate is {stats['source_null_rate']:.3f}."),
                            f"Identifier-name compatibility is {name_score:.3f}.",
                        ]
                        if sample_overlap:
                            rationale.append(
                                "At least one deterministic sample key overlaps."
                            )
                        elif profile_overlap:
                            rationale.append("Complete column-profile ranges overlap.")
                        if confidence != "high":
                            rationale.append(
                                "Evidence is retained for review but cannot replace "
                                "a declared foreign-key path."
                            )
                        identifier = _relation_evidence_id(
                            source.name,
                            source_columns,
                            target.name,
                            target_columns,
                        )
                        evidence.append(
                            InferredRelationEvidence(
                                evidence_id=identifier,
                                source_table=source.name,
                                source_columns=source_columns,
                                target_table=target.name,
                                target_columns=target_columns,
                                value_inclusion_ratio=inclusion,
                                matching_distinct_values=stats[
                                    "matching_distinct_values"
                                ],
                                source_distinct_values=stats["source_distinct_values"],
                                source_non_null_rows=stats["source_non_null_rows"],
                                target_non_null_rows=stats["target_non_null_rows"],
                                source_null_rate=stats["source_null_rate"],
                                target_null_rate=stats["target_null_rate"],
                                source_unique=stats["source_unique"],
                                target_unique=stats["target_unique"],
                                composite_key_compatible=composite_compatible,
                                relationship=(
                                    "one_to_one"
                                    if stats["source_unique"] and stats["target_unique"]
                                    else "many_to_one"
                                    if stats["target_unique"]
                                    else "unknown"
                                ),
                                potential_fan_out_risk=fan_out,
                                name_compatibility=name_score,
                                confidence=confidence,
                                automatic_path_eligible=automatic,
                                rationale=rationale,
                            )
                        )
        deduplicated = {item.evidence_id: item for item in evidence}
        return (
            [deduplicated[key] for key in sorted(deduplicated)],
            {
                "profiles_evaluated": profiles_evaluated,
                "maximum_profiles": max_profiles,
                "truncated": profiles_truncated,
                "accepted_relation_count": len(deduplicated),
                "automatic_path_eligible_count": sum(
                    item.automatic_path_eligible for item in deduplicated.values()
                ),
            },
        )

    def sample_rows(
        self, dataset_id: str, table_name: str, limit: int = 5
    ) -> list[dict[str, Any]]:
        metadata = self.load_metadata(dataset_id)
        connection = self._connect_readonly(metadata)
        try:
            self._ensure_table_exists(connection, table_name)
            quoted_table = _quote_identifier(table_name)
            cursor = connection.execute(
                f"SELECT * FROM {quoted_table} LIMIT ?",
                (limit,),
            )
            return _rows_to_dicts(cursor.fetchall())
        finally:
            connection.close()

    def execute_readonly_query(
        self, dataset_id: str, sql: str, limit: int = 100,
        *, timeout_milliseconds: int | None = None,
        max_bytes: int | None = None, max_cells: int | None = None,
    ) -> QueryResult:
        """Run a single SELECT under SQLite's authorizer to prevent mutations."""
        operation_started = monotonic()
        normalized_sql = _validated_readonly_select(sql)

        metadata = self.load_metadata(dataset_id)
        connection = self._connect_readonly(metadata)
        connection.set_authorizer(_readonly_authorizer)
        deadline = None
        try:
            deadline = _readonly_deadline(
                connection, timeout_milliseconds, operation_started
            )
            cursor = connection.execute(normalized_sql)
            rows = cursor.fetchmany(limit)
            columns = [description[0] for description in cursor.description or []]
            row_dicts = _rows_to_dicts(rows)
            _check_readonly_result(row_dicts, deadline, max_bytes, max_cells)
            return QueryResult(
                columns=columns,
                rows=row_dicts,
                row_count=len(row_dicts),
            )
        except sqlite3.DatabaseError as exc:
            message = str(exc)
            if deadline is not None and (
                monotonic() >= deadline or "interrupted" in message.lower()
            ):
                raise DatasetError(
                    "preview_query_timeout: configured statement deadline exceeded"
                ) from exc
            if "not authorized" in message.lower():
                raise UnsafeQueryError("Query is not read-only.") from exc
            raise DatasetError(f"Query failed: {message}") from exc
        finally:
            connection.close()

    def execute_readonly_query_all(
        self,
        dataset_id: str,
        sql: str,
    ) -> QueryResult:
        """Materialize one safe SELECT completely for validation and export."""
        normalized_sql = _validated_readonly_select(sql)

        metadata = self.load_metadata(dataset_id)
        connection = self._connect_readonly(metadata)
        connection.set_authorizer(_readonly_authorizer)
        try:
            cursor = connection.execute(normalized_sql)
            columns = [description[0] for description in cursor.description or []]
            row_dicts: list[dict[str, Any]] = []
            while batch := cursor.fetchmany(MATERIALIZATION_FETCH_BATCH_SIZE):
                row_dicts.extend(_rows_to_dicts(batch))
            return QueryResult(
                columns=columns,
                rows=row_dicts,
                row_count=len(row_dicts),
            )
        except sqlite3.DatabaseError as exc:
            message = str(exc)
            if "not authorized" in message.lower():
                raise UnsafeQueryError("Query is not read-only.") from exc
            raise DatasetError(f"Query failed: {message}") from exc
        finally:
            connection.close()

    def stream_readonly_query(
        self,
        dataset_id: str,
        sql: str,
        consume_batch: Callable[[list[dict[str, Any]]], None],
    ) -> QueryResult:
        """Stream one complete safe SELECT to a caller-owned bounded sink."""

        normalized_sql = _validated_readonly_select(sql)
        metadata = self.load_metadata(dataset_id)
        connection = self._connect_readonly(metadata)
        connection.set_authorizer(_readonly_authorizer)
        try:
            cursor = connection.execute(normalized_sql)
            columns = [description[0] for description in cursor.description or []]
            row_count = 0
            while batch := cursor.fetchmany(MATERIALIZATION_FETCH_BATCH_SIZE):
                rows = _rows_to_dicts(batch)
                consume_batch(rows)
                row_count += len(rows)
            return QueryResult(columns=columns, rows=[], row_count=row_count)
        except sqlite3.DatabaseError as exc:
            message = str(exc)
            if "not authorized" in message.lower():
                raise UnsafeQueryError("Query is not read-only.") from exc
            raise DatasetError(f"Query failed: {message}") from exc
        finally:
            connection.close()

    def explain_readonly_query_plan(
        self,
        dataset_id: str,
        sql: str,
        *, timeout_milliseconds: int | None = None,
        max_bytes: int | None = None, max_cells: int | None = None,
    ) -> list[dict[str, Any]]:
        """Return the bounded SQLite plan for one validated read-only SELECT."""

        operation_started = monotonic()
        normalized_sql = _validated_readonly_select(sql)
        metadata = self.load_metadata(dataset_id)
        connection = self._connect_readonly(metadata)
        connection.set_authorizer(_readonly_authorizer)
        deadline = None
        try:
            deadline = _readonly_deadline(
                connection, timeout_milliseconds, operation_started
            )
            cursor = connection.execute(f"EXPLAIN QUERY PLAN {normalized_sql}")
            rows = _rows_to_dicts(cursor.fetchmany(2_000))
            _check_readonly_result(rows, deadline, max_bytes, max_cells)
            return rows
        except sqlite3.DatabaseError as exc:
            message = str(exc)
            if deadline is not None and (
                monotonic() >= deadline or "interrupted" in message.lower()
            ):
                raise DatasetError(
                    "preview_query_timeout: configured statement deadline exceeded"
                ) from exc
            if "not authorized" in message.lower():
                raise UnsafeQueryError("Query is not read-only.") from exc
            raise DatasetError(f"Query plan failed: {message}") from exc
        finally:
            connection.close()

    def _inspect_table(
        self,
        connection: sqlite3.Connection,
        metadata: DatasetMetadata,
        table_name: str,
        sample_limit: int,
        *,
        include_profiles: bool = True,
        include_samples: bool = True,
        include_row_count: bool = True,
    ) -> TableInfo:
        column_rows = connection.execute(
            f"PRAGMA table_info({_quote_string_literal(table_name)})"
        ).fetchall()
        primary_key = [
            row["name"]
            for row in sorted(column_rows, key=lambda item: item["pk"] or 0)
            if row["pk"]
        ]
        table_metadata = metadata.tables.get(table_name)
        column_descriptions = table_metadata.columns if table_metadata else {}

        columns = [
            ColumnInfo(
                name=row["name"],
                data_type=row["type"] or "UNKNOWN",
                nullable=not bool(row["notnull"]),
                is_primary_key=row["name"] in primary_key,
                description=column_descriptions.get(row["name"]),
                profile=(
                    self._column_profile(
                        connection,
                        table_name,
                        row["name"],
                        row["type"] or "UNKNOWN",
                    )
                    if include_profiles
                    else None
                ),
            )
            for row in column_rows
        ]

        return TableInfo(
            name=table_name,
            columns=columns,
            primary_key=primary_key,
            foreign_keys=self._foreign_keys_for_table(connection, table_name),
            sample_rows=(
                self.sample_rows(metadata.id, table_name, sample_limit)
                if include_samples and sample_limit > 0
                else None
            ),
            row_count=(
                self._row_count(connection, table_name) if include_row_count else None
            ),
            description=table_metadata.description if table_metadata else None,
        )

    def _column_profile(
        self,
        connection: sqlite3.Connection,
        table_name: str,
        column_name: str,
        data_type: str,
    ) -> ColumnProfile:
        quoted_table = _quote_identifier(table_name)
        quoted_column = _quote_identifier(column_name)
        applicable = _min_max_applicable(data_type)
        min_max_sql = (
            f", MIN({quoted_column}) AS minimum, MAX({quoted_column}) AS maximum"
            if applicable
            else ", NULL AS minimum, NULL AS maximum"
        )
        row = connection.execute(
            "SELECT "
            f"COUNT(*) - COUNT({quoted_column}) AS null_count, "
            f"COUNT(DISTINCT {quoted_column}) AS distinct_count"
            f"{min_max_sql} "
            f"FROM {quoted_table}"
        ).fetchone()
        return ColumnProfile(
            null_count=int(row["null_count"]),
            distinct_count=int(row["distinct_count"]),
            minimum=_profile_value(row["minimum"], data_type),
            maximum=_profile_value(row["maximum"], data_type),
            min_max_applicable=applicable,
        )

    def _foreign_keys_for_table(
        self, connection: sqlite3.Connection, table_name: str
    ) -> list[ForeignKeyInfo]:
        rows = connection.execute(
            f"PRAGMA foreign_key_list({_quote_string_literal(table_name)})"
        ).fetchall()
        grouped: dict[int, list[sqlite3.Row]] = {}
        for row in rows:
            grouped.setdefault(row["id"], []).append(row)

        foreign_keys: list[ForeignKeyInfo] = []
        for key_rows in grouped.values():
            ordered_rows = sorted(key_rows, key=lambda row: row["seq"])
            first_row = ordered_rows[0]
            foreign_keys.append(
                ForeignKeyInfo(
                    source_table=table_name,
                    source_columns=[row["from"] for row in ordered_rows],
                    target_table=first_row["table"],
                    target_columns=[row["to"] for row in ordered_rows],
                )
            )
        return foreign_keys

    def _row_count(self, connection: sqlite3.Connection, table_name: str) -> int:
        quoted_table = _quote_identifier(table_name)
        row = connection.execute(
            f"SELECT COUNT(*) AS count FROM {quoted_table}"
        ).fetchone()
        return int(row["count"])

    def _table_names(self, connection: sqlite3.Connection) -> list[str]:
        rows = connection.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table' AND name NOT LIKE 'sqlite_%'
            ORDER BY name
            """
        ).fetchall()
        return [row["name"] for row in rows]

    def _ensure_table_exists(
        self, connection: sqlite3.Connection, table_name: str
    ) -> None:
        if table_name not in self._table_names(connection):
            raise TableNotFoundError(f"Table not found: {table_name}")

    def _connect_readonly(self, metadata: DatasetMetadata) -> sqlite3.Connection:
        """Open SQLite in read-only mode so local datasets remain reproducible."""
        database_path = self.resolve_source_path(metadata)
        return self._open_sqlite_readonly(database_path)

    def _open_sqlite_readonly(self, database_path: Path) -> sqlite3.Connection:
        uri = f"file:{quote(database_path.as_posix(), safe=':/')}?mode=ro"
        connection = sqlite3.connect(uri, uri=True)
        connection.row_factory = sqlite3.Row
        from app.validation.timestamps import normalize_timestamp

        connection.create_function(
            "ocel_timestamp", 2, normalize_timestamp, deterministic=True
        )
        from app.validation.calendar_compositions import calendar_clock

        connection.create_function(
            "ocel_calendar_clock", 3, calendar_clock, deterministic=True
        )
        connection.execute("PRAGMA foreign_keys = ON")
        # Initialize the built-in eponymous virtual table before installing the
        # deny-write authorizer (SQLite otherwise reports initialization as UPDATE).
        connection.execute("SELECT value FROM json_each('[]')").fetchall()
        return connection

    def _database_path(self, metadata: DatasetMetadata) -> Path:
        return self.resolve_source_path(metadata)

    def _dataset_dir(self, dataset_id: str) -> Path:
        return self.datasets_root / dataset_id

    def _source_root(self, metadata: DatasetMetadata) -> Path | None:
        if metadata.relative_source_path:
            if self._external_datasets_root is not None:
                return self._external_datasets_root
            return load_dataset_settings().external_datasets_root
        return self._dataset_dir(metadata.id)

    def _unchecked_source_path(self, metadata: DatasetMetadata, root: Path) -> Path:
        relative = metadata.relative_source_path or metadata.database
        root_resolved = root.resolve()
        unresolved_candidate = root_resolved / Path(*PurePosixPath(relative).parts)
        current = root_resolved
        for part in PurePosixPath(relative).parts:
            current /= part
            if current.is_symlink():
                raise DatasetError("Dataset source paths cannot use symbolic links.")
        candidate = unresolved_candidate.resolve()
        if not candidate.is_relative_to(root_resolved):
            raise DatasetError("Dataset source path escapes its configured root.")
        return candidate

    def _source_identifier(self, metadata: DatasetMetadata) -> str:
        return metadata.relative_source_path or f"{metadata.id}/{metadata.database}"

    def _validate_dataset_id(self, dataset_id: str) -> None:
        if not DATASET_ID_PATTERN.fullmatch(dataset_id):
            raise DatasetNotFoundError("Dataset not found.")

    def _validate_source_metadata(self, metadata: DatasetMetadata) -> None:
        relative = metadata.relative_source_path or metadata.database
        if not _is_safe_relative_path(relative):
            raise DatasetError(
                "Dataset source path must be a safe relative POSIX path."
            )
        if PurePosixPath(relative).name.lower() == FORBIDDEN_SOURCE_NAME:
            raise DatasetError("Ground-truth databases cannot be workflow sources.")
        if (
            metadata.relative_source_path is not None
            and metadata.database != PurePosixPath(relative).name
        ):
            raise DatasetError(
                "External dataset database must match the relative source filename."
            )

    def _unavailable(
        self, metadata: DatasetMetadata, explanation: str
    ) -> DatasetAvailability:
        expected = self._source_identifier(metadata)
        return DatasetAvailability(
            available=False,
            reason=(
                f"Dataset '{metadata.name}' is unavailable because {explanation}. "
                f"Expected relative source: {expected}."
            ),
            expected_relative_path=expected,
        )


def _rows_to_dicts(rows: list[sqlite3.Row]) -> list[dict[str, Any]]:
    # SQLite BLOB identifiers need a lossless JSON display representation.
    # Do not decode arbitrary bytes as UTF-8 or replace them with a shared label.
    return [
        {
            key: "0x" + value.hex() if isinstance(value, bytes) else value
            for key, value in dict(row).items()
        }
        for row in rows
    ]


def _declared_time_contracts(metadata: DatasetMetadata) -> dict[str, Any]:
    return {
        f"{table_name}.{column}": contract.model_dump(mode="json")
        for table_name, table in metadata.tables.items()
        for column, contract in table.time_contracts.items()
    }


def _declared_calendar_compositions(metadata: DatasetMetadata) -> dict[str, Any]:
    return {
        table_name: [
            contract.model_dump(mode="json") for contract in table.calendar_compositions
        ]
        for table_name, table in metadata.tables.items()
        if table.calendar_compositions
    }


def _min_max_applicable(data_type: str) -> bool:
    normalized = data_type.strip().upper()
    if not normalized or normalized == "UNKNOWN" or "BLOB" in normalized:
        return False
    return any(
        marker in normalized
        for marker in (
            "INT",
            "CHAR",
            "CLOB",
            "TEXT",
            "REAL",
            "FLOA",
            "DOUB",
            "NUMERIC",
            "DECIMAL",
            "BOOL",
            "DATE",
            "TIME",
        )
    )


def _profile_value(value: Any, data_type: str) -> Any:
    if value is None:
        return None
    decimal_match = re.search(
        r"(?:DECIMAL|NUMERIC)\s*\(\s*\d+\s*,\s*(\d+)\s*\)",
        data_type,
        re.IGNORECASE,
    )
    if decimal_match and isinstance(value, (int, float)):
        scale = int(decimal_match.group(1))
        quantum = Decimal(1).scaleb(-scale)
        return format(Decimal(str(value)).quantize(quantum), "f")
    if isinstance(value, bytes):
        return None
    return value


_IDENTIFIER_SUFFIXES = {
    "id",
    "key",
    "no",
    "number",
    "ref",
    "reference",
}
_GENERIC_IDENTIFIER_TOKENS = _IDENTIFIER_SUFFIXES | {"fk", "pk"}


def _relation_target_column_sets(table: TableInfo) -> list[list[str]]:
    candidates: set[tuple[str, ...]] = set()
    if table.primary_key:
        candidates.add(tuple(table.primary_key))
    for column in table.columns:
        profile = column.profile
        if (
            profile is not None
            and profile.distinct_count > 0
            and _identifier_like(column.name)
            and _relation_type_affinity(column.data_type) != "unsupported"
        ):
            candidates.add((column.name,))
    return [
        list(value) for value in sorted(candidates, key=lambda item: (len(item), item))
    ]


def _relation_source_column_sets(
    source: TableInfo,
    target: TableInfo,
    target_columns: list[str],
) -> list[tuple[list[str], float, bool, bool]]:
    target_by_name = {column.name: column for column in target.columns}
    source_candidates = [
        column
        for column in source.columns
        if (column.profile is None or column.profile.distinct_count > 0)
        and (_identifier_like(column.name) or bool(source.sample_rows))
    ]
    if len(target_columns) == 1:
        target_column = target_by_name[target_columns[0]]
        values = []
        for source_column in source_candidates:
            if not _relation_types_compatible(
                source_column.data_type,
                target_column.data_type,
            ):
                continue
            score = _identifier_name_compatibility(
                source.name,
                source_column.name,
                target.name,
                target_column.name,
            )
            sample_overlap = bool(
                _sample_keys(source, [source_column.name])
                & _sample_keys(target, target_columns)
            )
            profile_overlap = _profile_ranges_overlap(
                source_column,
                target_column,
            )
            if score >= 0.45 or sample_overlap or profile_overlap:
                values.append(
                    (
                        [source_column.name],
                        score,
                        sample_overlap,
                        profile_overlap,
                    )
                )
        return sorted(values, key=lambda item: (-item[1], item[0]))

    selected: list[str] = []
    scores: list[float] = []
    for target_column_name in target_columns:
        target_column = target_by_name[target_column_name]
        matches = sorted(
            (
                (
                    _identifier_name_compatibility(
                        source.name,
                        column.name,
                        target.name,
                        target_column.name,
                    ),
                    column.name,
                )
                for column in source_candidates
                if column.name not in selected
                and _relation_types_compatible(
                    column.data_type,
                    target_column.data_type,
                )
            ),
            reverse=True,
        )
        if not matches or matches[0][0] < 0.45:
            return []
        score, column_name = matches[0]
        selected.append(column_name)
        scores.append(score)
    sample_overlap = bool(
        _sample_keys(source, selected) & _sample_keys(target, target_columns)
    )
    profile_overlap = all(
        _profile_ranges_overlap(
            next(column for column in source.columns if column.name == source_name),
            next(column for column in target.columns if column.name == target_name),
        )
        for source_name, target_name in zip(
            selected,
            target_columns,
            strict=True,
        )
    )
    return [(selected, sum(scores) / len(scores), sample_overlap, profile_overlap)]


def _relation_profile(
    connection: sqlite3.Connection,
    source: TableInfo,
    source_columns: list[str],
    target: TableInfo,
    target_columns: list[str],
) -> dict[str, Any]:
    source_table = _quote_identifier(source.name)
    target_table = _quote_identifier(target.name)
    source_select = ", ".join(
        f"{_quote_identifier(column)} AS k{index}"
        for index, column in enumerate(source_columns)
    )
    target_select = ", ".join(
        f"{_quote_identifier(column)} AS k{index}"
        for index, column in enumerate(target_columns)
    )
    source_present = " AND ".join(
        f"{_quote_identifier(column)} IS NOT NULL" for column in source_columns
    )
    target_present = " AND ".join(
        f"{_quote_identifier(column)} IS NOT NULL" for column in target_columns
    )
    equality = " AND ".join(
        f"s.k{index} = t.k{index}" for index in range(len(source_columns))
    )
    sql = (
        f"WITH source_values AS (SELECT DISTINCT {source_select} FROM "
        f"{source_table} WHERE {source_present}), "
        f"target_values AS (SELECT DISTINCT {target_select} FROM "
        f"{target_table} WHERE {target_present}) "
        "SELECT "
        f"(SELECT COUNT(*) FROM {source_table}) AS source_rows, "
        f"(SELECT COUNT(*) FROM {target_table}) AS target_rows, "
        f"(SELECT COUNT(*) FROM {source_table} WHERE {source_present}) "
        "AS source_non_null_rows, "
        f"(SELECT COUNT(*) FROM {target_table} WHERE {target_present}) "
        "AS target_non_null_rows, "
        "(SELECT COUNT(*) FROM source_values) AS source_distinct_values, "
        "(SELECT COUNT(*) FROM target_values) AS target_distinct_values, "
        "(SELECT COUNT(*) FROM source_values s WHERE EXISTS "
        f"(SELECT 1 FROM target_values t WHERE {equality})) "
        "AS matching_distinct_values"
    )
    row = connection.execute(sql).fetchone()
    source_non_null = int(row["source_non_null_rows"])
    target_non_null = int(row["target_non_null_rows"])
    source_distinct = int(row["source_distinct_values"])
    target_distinct = int(row["target_distinct_values"])
    matching = int(row["matching_distinct_values"])
    source_rows = int(row["source_rows"])
    target_rows = int(row["target_rows"])
    return {
        "source_non_null_rows": source_non_null,
        "target_non_null_rows": target_non_null,
        "source_distinct_values": source_distinct,
        "target_distinct_values": target_distinct,
        "matching_distinct_values": matching,
        "value_inclusion_ratio": matching / max(source_distinct, 1),
        "source_null_rate": (source_rows - source_non_null) / max(source_rows, 1),
        "target_null_rate": (target_rows - target_non_null) / max(target_rows, 1),
        "source_unique": source_non_null > 0 and source_distinct == source_non_null,
        "target_unique": target_non_null > 0 and target_distinct == target_non_null,
    }


def _composite_key_compatible(
    source: TableInfo,
    source_columns: list[str],
    target: TableInfo,
    target_columns: list[str],
) -> bool:
    if len(source_columns) != len(target_columns):
        return False
    source_by_name = {column.name: column for column in source.columns}
    target_by_name = {column.name: column for column in target.columns}
    if not all(
        _relation_types_compatible(
            source_by_name[source_name].data_type,
            target_by_name[target_name].data_type,
        )
        for source_name, target_name in zip(
            source_columns,
            target_columns,
            strict=True,
        )
    ):
        return False
    if len(source_columns) == 1:
        return True
    return all(
        _identifier_name_compatibility(
            source.name,
            source_name,
            target.name,
            target_name,
        )
        >= 0.45
        for source_name, target_name in zip(
            source_columns,
            target_columns,
            strict=True,
        )
    )


def _inferred_relation_confidence(
    *,
    inclusion: float,
    matching_distinct_values: int,
    source_null_rate: float,
    target_unique: bool,
    composite_compatible: bool,
    name_score: float,
    sample_overlap: bool,
    profile_overlap: bool,
) -> str:
    # Value overlap proposes a review candidate; it is not semantic proof.
    strong_identity_signal = name_score >= 0.65
    if (
        inclusion >= 0.98
        and matching_distinct_values >= 2
        and source_null_rate <= 0.25
        and target_unique
        and composite_compatible
        and strong_identity_signal
    ):
        return "high"
    if (
        inclusion >= 0.8
        and matching_distinct_values >= 2
        and target_unique
        and composite_compatible
    ):
        return "medium"
    return "low"


def _identifier_like(column_name: str) -> bool:
    tokens = _identifier_tokens(column_name)
    raw_tokens = set(re.findall(r"[a-z0-9]+", column_name.casefold()))
    return bool(tokens) and bool(raw_tokens & _IDENTIFIER_SUFFIXES)


def _profile_ranges_overlap(
    source_column: ColumnInfo,
    target_column: ColumnInfo,
) -> bool:
    source = source_column.profile
    target = target_column.profile
    if source is None or target is None:
        return False
    if not source.min_max_applicable or not target.min_max_applicable:
        return False
    if source.minimum is None or source.maximum is None:
        return False
    if target.minimum is None or target.maximum is None:
        return False
    try:
        return source.minimum <= target.maximum and target.minimum <= source.maximum
    except TypeError:
        return False


def _identifier_name_compatibility(
    source_table: str,
    source_column: str,
    target_table: str,
    target_column: str,
) -> float:
    if source_column.casefold() == target_column.casefold() and _identifier_tokens(
        source_column
    ):
        return 1.0
    source_tokens = _identifier_tokens(source_column)
    target_tokens = _identifier_tokens(target_column)
    if not source_tokens or not target_tokens:
        return 0.0
    overlap = len(source_tokens & target_tokens) / len(source_tokens | target_tokens)
    source_table_tokens = _identifier_tokens(source_table)
    target_table_tokens = _identifier_tokens(target_table)
    table_signal = max(
        len(source_tokens & target_table_tokens) / max(len(target_table_tokens), 1),
        len(target_tokens & source_table_tokens) / max(len(source_table_tokens), 1),
    )
    return min(1.0, max(overlap, 0.75 * table_signal))


def _identifier_tokens(value: str) -> set[str]:
    tokens = set(re.findall(r"[a-z0-9]+", value.casefold()))
    return {
        token[:-1]
        if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us"))
        else token
        for token in tokens - _GENERIC_IDENTIFIER_TOKENS
    }


def _sample_keys(table: TableInfo, columns: list[str]) -> set[tuple[str, ...]]:
    return {
        tuple(str(row[column]) for column in columns)
        for row in (table.sample_rows or [])
        if all(row.get(column) is not None for column in columns)
    }


def _relation_types_compatible(source_type: str, target_type: str) -> bool:
    source_affinity = _relation_type_affinity(source_type)
    target_affinity = _relation_type_affinity(target_type)
    return (
        source_affinity != "unsupported"
        and target_affinity != "unsupported"
        and source_affinity == target_affinity
    )


def _relation_type_affinity(data_type: str) -> str:
    normalized = data_type.casefold()
    if "blob" in normalized:
        return "unsupported"
    numeric_tokens = ("int", "real", "numeric", "decimal", "double", "float")
    if any(token in normalized for token in numeric_tokens):
        return "numeric"
    return "text"


def _declared_relation_components(
    tables: list[TableInfo],
    foreign_keys: list[ForeignKeyInfo],
) -> dict[str, str]:
    graph = {table.name: set() for table in tables}
    for foreign_key in foreign_keys:
        graph[foreign_key.source_table].add(foreign_key.target_table)
        graph[foreign_key.target_table].add(foreign_key.source_table)
    components: dict[str, str] = {}
    for table_name in sorted(graph):
        if table_name in components:
            continue
        pending = [table_name]
        members: list[str] = []
        while pending:
            current = pending.pop()
            if current in components:
                continue
            components[current] = table_name
            members.append(current)
            pending.extend(graph[current] - set(components))
        component_id = min(members)
        for member in members:
            components[member] = component_id
    return components


def _relation_evidence_id(
    source_table: str,
    source_columns: list[str],
    target_table: str,
    target_columns: list[str],
) -> str:
    payload = "|".join(
        (
            source_table,
            "+".join(source_columns),
            target_table,
            "+".join(target_columns),
        )
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    return f"inferred-relation:{source_table}:{target_table}:{digest}"


def _quote_identifier(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _quote_string_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _validated_readonly_select(sql: str) -> str:
    normalized = sql.strip()
    if not normalized.lower().startswith("select"):
        raise UnsafeQueryError("Only read-only SELECT queries are allowed.")
    try:
        tokens = Tokenizer(dialect="sqlite").tokenize(normalized)
    except TokenError as exc:
        raise UnsafeQueryError("Invalid SQL tokenization.") from exc
    if any(token.token_type == TokenType.SEMICOLON for token in tokens[:-1]):
        raise UnsafeQueryError("Only a single SELECT statement is allowed.")
    return normalized


def _readonly_deadline(connection, timeout_milliseconds, operation_started):
    if timeout_milliseconds is None:
        return None
    if not 0 < timeout_milliseconds <= 120_000:
        raise ValueError("Read-only preview timeout must be between 1 and 120000 ms.")
    deadline = operation_started + timeout_milliseconds / 1000
    connection.set_progress_handler(lambda: int(monotonic() >= deadline), 1000)
    return deadline


def _check_readonly_result(rows, deadline, max_bytes, max_cells):
    if max_cells is not None and sum(len(row) for row in rows) > max_cells:
        raise DatasetError("preview_result_cell_budget_exceeded")
    if max_bytes is not None and len(
        json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ) > max_bytes:
        raise DatasetError("preview_result_byte_budget_exceeded")
    if deadline is not None and monotonic() >= deadline:
        raise DatasetError(
            "preview_query_timeout: configured statement deadline exceeded"
        )


def _is_safe_relative_path(value: str) -> bool:
    if not value or "\\" in value:
        return False
    path = PurePosixPath(value)
    return not path.is_absolute() and all(
        part not in {"", ".", ".."} for part in path.parts
    )


def _readonly_authorizer(
    action_code: int,
    _param1: str | None,
    _param2: str | None,
    _database_name: str | None,
    _trigger_or_view: str | None,
) -> int:
    # SQLite still needs READ/FUNCTION opcodes for harmless SELECT queries; every
    # write-oriented opcode is denied by default.
    allowed_actions = {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
    }
    if action_code in allowed_actions:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY
