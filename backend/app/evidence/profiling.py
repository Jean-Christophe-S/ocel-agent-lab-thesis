from collections import defaultdict
from collections.abc import Iterable
from typing import Literal

from app.domain.models import (
    ColumnInfo,
    JsonValue,
    SchemaContext,
    SchemaEvidenceCatalog,
)
from app.evidence.models import (
    EvidenceAccessScope,
    EvidenceBudgetRequest,
    EvidenceNeed,
    EvidencePolicy,
    EvidenceProfilingPlan,
    EvidenceQuestionType,
    EvidenceRequest,
    EvidenceResultShape,
    EvidenceStage,
    StatisticalEvidenceSummary,
)
from app.evidence.signatures import evidence_request_signature, stable_signature
from app.validation.discovery_scope import occupancy


class EvidenceProfilingError(ValueError):
    pass


SUPPORTED_PROBES = frozenset(
    {
        EvidenceQuestionType.REPRESENTATIVE_VALUES,
        EvidenceQuestionType.VALUE_DIVERSE_SAMPLE,
        EvidenceQuestionType.VALUE_DISTRIBUTION,
        EvidenceQuestionType.TOP_VALUES,
        EvidenceQuestionType.RARE_VALUES,
        EvidenceQuestionType.NULL_DISTRIBUTION,
        EvidenceQuestionType.DISTINCT_COUNT,
        EvidenceQuestionType.CANDIDATE_KEY,
        EvidenceQuestionType.TIMESTAMP_PROFILE,
        EvidenceQuestionType.JSON_PROFILE,
        EvidenceQuestionType.VALUE_COOCCURRENCE,
        EvidenceQuestionType.RELATION_COVERAGE,
        EvidenceQuestionType.ORPHANS,
        EvidenceQuestionType.JOIN_CARDINALITY,
        EvidenceQuestionType.FAN_OUT,
        EvidenceQuestionType.DUPLICATE_EVIDENCE,
        EvidenceQuestionType.DUPLICATES,
        EvidenceQuestionType.SOURCE_OVERLAP,
        EvidenceQuestionType.DOCUMENT_FLOW,
    }
)


_TABLE_LOCAL_GROUP_TYPES = frozenset(
    {
        EvidenceQuestionType.CANDIDATE_KEY,
        EvidenceQuestionType.VALUE_DIVERSE_SAMPLE,
    }
)


def atomic_table_local_needs(need: EvidenceNeed) -> list[EvidenceNeed]:
    """Expand explicit local work only; never infer joins, columns or decisions."""
    if len(need.tables) <= 1 or need.question_type not in _TABLE_LOCAL_GROUP_TYPES:
        return [need]
    if (
        need.join_key_columns is not None
        or need.join_path_candidate_ids
        or need.reference_focus is not None
        or need.reference_pair_focus is not None
    ):
        raise EvidenceProfilingError(
            "Grouped local work cannot carry join/endpoint/focus metadata."
        )
    if (
        len(need.tables) != len(set(need.tables))
        or set(need.columns) != set(need.tables)
        or any(
            not need.columns[table]
            or len(need.columns[table]) != len(set(need.columns[table]))
            for table in need.tables
        )
    ):
        raise EvidenceProfilingError(
            "Grouped local work requires explicit nonempty unique columns "
            "for every table."
        )
    atoms = []
    for table in need.tables:
        payload = need.model_dump(mode="json")
        payload.update(
            # Like the existing timestamp fanout, retain the semantic parent
            # need_id. Physical request signatures already include table/columns.
            need_id=need.need_id,
            tables=[table],
            columns={table: list(need.columns[table])},
        )
        atoms.append(EvidenceNeed.model_validate(payload))
    return atoms


class EvidenceProfiler:
    """Build bounded Tier-1 and Tier-2 work without scanning the whole schema."""

    def plan_tier1(
        self,
        *,
        schema: SchemaContext,
        run_id: str,
        dataset_id: str,
        dataset_hash: str,
        relevant_columns: dict[str, list[str]],
        policy: EvidencePolicy,
        access_scope: EvidenceAccessScope | None = None,
    ) -> EvidenceProfilingPlan:
        if not relevant_columns:
            raise EvidenceProfilingError(
                "Tier-1 profiling requires candidate-relevant tables and columns."
            )
        unknown_tables = set(relevant_columns) - set(schema.table_names)
        if unknown_tables:
            raise EvidenceProfilingError(
                "Tier-1 profiling references an unknown table."
            )

        candidates: list[
            tuple[EvidenceQuestionType, list[str], dict[str, list[str]]]
        ] = []
        normalized: dict[str, list[str]] = {}
        for table_name in sorted(relevant_columns):
            table = schema.get_table(table_name)
            requested = sorted(set(relevant_columns[table_name]))
            if not requested:
                raise EvidenceProfilingError(
                    "Tier-1 profiling requires at least one relevant column per table."
                )
            unknown_columns = set(requested) - set(schema.column_names(table_name))
            if unknown_columns:
                raise EvidenceProfilingError(
                    "Tier-1 profiling references an unknown column."
                )
            normalized[table_name] = requested
            relevant_primary_key = [
                column for column in table.primary_key if column in requested
            ]
            if relevant_primary_key and len(relevant_primary_key) == len(
                table.primary_key
            ):
                candidates.append(
                    (
                        EvidenceQuestionType.CANDIDATE_KEY,
                        [table_name],
                        {table_name: relevant_primary_key},
                    )
                )
            for column_name in requested:
                column = next(
                    item for item in table.columns if item.name == column_name
                )
                probe = _specialized_probe(column)
                if probe is not None:
                    candidates.append(
                        (probe, [table_name], {table_name: [column_name]})
                    )
                candidates.append(
                    (
                        EvidenceQuestionType.NULL_DISTRIBUTION,
                        [table_name],
                        {table_name: [column_name]},
                    )
                )
            candidates.append(
                (
                    EvidenceQuestionType.VALUE_DIVERSE_SAMPLE,
                    [table_name],
                    {table_name: requested},
                )
            )

        # Round-robin across tables before revisiting any table. Populated sources
        # precede unknown occupancy; empty sources do not spend probe budget.
        grouped = defaultdict(list)
        for probe in candidates:
            table_name = probe[1][0]
            if occupancy(schema.get_table(table_name)) != "empty":
                grouped[table_name].append(probe)
        priority = {
            EvidenceQuestionType.TIMESTAMP_PROFILE: 0,
            EvidenceQuestionType.JSON_PROFILE: 0,
            EvidenceQuestionType.VALUE_DIVERSE_SAMPLE: 1,
            EvidenceQuestionType.TOP_VALUES: 3,
            EvidenceQuestionType.CANDIDATE_KEY: 2,
        }
        for probes in grouped.values():
            probes.sort(key=lambda probe: priority.get(probe[0], 4))
        table_order = sorted(
            grouped,
            key=lambda name: (occupancy(schema.get_table(name)) != "populated", name),
        )
        fair = []
        while any(grouped.values()):
            for name in table_order:
                if grouped[name]:
                    fair.append(grouped[name].pop(0))
        candidates = fair
        selected = candidates[: policy.max_requests_per_round]
        scope = access_scope or EvidenceAccessScope(run_id=run_id)
        requests = [
            _request(
                run_id=run_id,
                dataset_id=dataset_id,
                dataset_hash=dataset_hash,
                tier=1,
                stage=EvidenceStage.AGENT_1,
                probe_type=probe_type,
                tables=tables,
                columns=columns,
                policy=policy,
                scope=scope,
                need_id="tier1-candidate-profile",
            )
            for probe_type, tables, columns in selected
        ]
        plan_payload = {
            "dataset_id": dataset_id,
            "dataset_hash": dataset_hash,
            "tier": 1,
            "relevant_columns": normalized,
            "request_signatures": [
                evidence_request_signature(request) for request in requests
            ],
        }
        return EvidenceProfilingPlan(
            plan_id=_identifier("tier1-plan", plan_payload),
            dataset_id=dataset_id,
            dataset_hash=dataset_hash,
            tier=1,
            relevant_tables=sorted(normalized),
            relevant_columns=normalized,
            requests=requests,
            truncated=len(selected) < len(candidates),
            rationale=(
                "Only candidate-relevant columns are selected; expensive probes are "
                "bounded by max_requests_per_round."
            ),
        )

    def plan_tier2(
        self,
        *,
        need: EvidenceNeed,
        run_id: str,
        dataset_id: str,
        dataset_hash: str,
        policy: EvidencePolicy,
        access_scope: EvidenceAccessScope | None = None,
        parameters: dict[str, JsonValue] | None = None,
        catalog: SchemaEvidenceCatalog | None = None,
    ) -> EvidenceProfilingPlan:
        if need.question_type not in SUPPORTED_PROBES:
            raise EvidenceProfilingError(
                f"No deterministic Tier-2 probe supports {need.question_type.value}."
            )
        if not need.tables:
            raise EvidenceProfilingError("Tier-2 evidence needs must declare tables.")
        atoms = atomic_table_local_needs(need)
        if len(atoms) > 1:
            if parameters:
                raise EvidenceProfilingError(
                    "Grouped local work cannot guess the table scope "
                    "of extra parameters."
                )
            plans = [
                self.plan_tier2(
                    need=atom,
                    run_id=run_id,
                    dataset_id=dataset_id,
                    dataset_hash=dataset_hash,
                    policy=policy,
                    access_scope=access_scope,
                    catalog=catalog,
                )
                for atom in atoms
            ]
            requests = [request for plan in plans for request in plan.requests]
            return EvidenceProfilingPlan(
                plan_id=_identifier(
                    "tier2-plan",
                    {
                        "need_id": need.need_id,
                        "request_signatures": [
                            evidence_request_signature(item) for item in requests
                        ],
                        "dataset_hash": dataset_hash,
                    },
                ),
                dataset_id=dataset_id,
                dataset_hash=dataset_hash,
                tier=2,
                relevant_tables=list(need.tables),
                relevant_columns={
                    table: list(need.columns[table]) for table in need.tables
                },
                requests=requests,
                rationale=(
                    f"Explicit table-local fanout of parent need {need.need_id}; "
                    "parent decision obligations unchanged, one bounded request "
                    "per table."
                ),
            )
        columns = _resolve_relation_columns(need, catalog)
        if need.reference_focus is not None:
            parameters = dict(parameters or {})
            supplied = parameters.get("reference_focus")
            focus = need.reference_focus.model_dump(mode="json")
            if supplied is not None and supplied != focus:
                raise EvidenceProfilingError("Conflicting reference focus parameters.")
            parameters["reference_focus"] = focus
        if need.reference_pair_focus is not None:
            parameters = dict(parameters or {})
            focus = need.reference_pair_focus.model_dump(mode="json")
            supplied = parameters.get("reference_pair_focus")
            if supplied is not None and supplied != focus:
                raise EvidenceProfilingError(
                    "Conflicting reference pair focus parameters."
                )
            parameters["reference_pair_focus"] = focus
        scope = access_scope or EvidenceAccessScope(run_id=run_id)
        request = _request(
            run_id=run_id,
            dataset_id=dataset_id,
            dataset_hash=dataset_hash,
            tier=2,
            stage=need.stage,
            probe_type=need.question_type,
            tables=need.tables,
            columns=columns,
            policy=policy,
            scope=scope,
            need_id=need.need_id,
            join_path_candidate_ids=need.join_path_candidate_ids,
            join_key_columns=need.join_key_columns,
            parameters=parameters,
            expected_result_shape=need.expected_result_shape,
        )
        requests = [request]
        if need.question_type is EvidenceQuestionType.TIMESTAMP_PROFILE:
            # A question may compare several clocks; each bounded profile still
            # has exactly one column. Do not infer units or joins here.
            requests = [
                _request(
                    run_id=run_id,
                    dataset_id=dataset_id,
                    dataset_hash=dataset_hash,
                    tier=2,
                    stage=need.stage,
                    probe_type=need.question_type,
                    tables=[table],
                    columns={table: [column]},
                    policy=policy,
                    scope=scope,
                    need_id=need.need_id,
                    parameters=parameters,
                    expected_result_shape=need.expected_result_shape,
                )
                for table in dict.fromkeys(need.tables)
                for column in dict.fromkeys(columns.get(table, []))
            ]
            if not requests or any(not columns.get(table) for table in need.tables):
                raise EvidenceProfilingError(
                    "Timestamp profiles require explicit columns for every table."
                )
        payload = {
            "need_id": need.need_id,
            "request_signatures": [
                evidence_request_signature(item) for item in requests
            ],
            "dataset_hash": dataset_hash,
        }
        return EvidenceProfilingPlan(
            plan_id=_identifier("tier2-plan", payload),
            dataset_id=dataset_id,
            dataset_hash=dataset_hash,
            tier=2,
            relevant_tables=list(need.tables),
            relevant_columns=columns,
            requests=requests,
            rationale=(
                "A typed EvidenceNeed selected bounded probes; "
                "timestamp profiles are split per column."
            ),
        )

    def summaries_from_existing_schema(
        self,
        schema: SchemaContext,
        *,
        relevant_columns: dict[str, list[str]] | None = None,
    ) -> list[StatisticalEvidenceSummary]:
        """Reuse PR-83 profiles as statistics without copying interpretations."""
        allowed = relevant_columns or {
            table.name: [column.name for column in table.columns]
            for table in schema.tables
        }
        summaries: list[StatisticalEvidenceSummary] = []
        for table_name in sorted(allowed):
            table = schema.get_table(table_name)
            columns = {column.name: column for column in table.columns}
            for column_name in sorted(set(allowed[table_name])):
                if column_name not in columns:
                    raise EvidenceProfilingError(
                        "Existing profile selection references an unknown column."
                    )
                column = columns[column_name]
                if column.profile is None:
                    continue
                payload = {
                    "table": table_name,
                    "column": column_name,
                    "row_count": table.row_count,
                    "profile": column.profile,
                }
                summaries.append(
                    _existing_summary(
                        payload,
                        metrics={
                            "table": table_name,
                            "column": column_name,
                            "row_count": table.row_count,
                            "null_count": column.profile.null_count,
                            "distinct_count": column.profile.distinct_count,
                            "minimum": column.profile.minimum,
                            "maximum": column.profile.maximum,
                            "min_max_applicable": column.profile.min_max_applicable,
                        },
                        method="existing-schema-column-profile",
                    )
                )
        for relation in sorted(
            schema.inferred_relations,
            key=lambda item: (
                item.source_table,
                item.source_columns,
                item.target_table,
                item.target_columns,
            ),
        ):
            if (
                relation.source_table not in allowed
                or relation.target_table not in allowed
            ):
                continue
            payload = {
                "source_table": relation.source_table,
                "source_columns": relation.source_columns,
                "target_table": relation.target_table,
                "target_columns": relation.target_columns,
                "value_inclusion_ratio": relation.value_inclusion_ratio,
                "matching_distinct_values": relation.matching_distinct_values,
                "source_distinct_values": relation.source_distinct_values,
                "source_non_null_rows": relation.source_non_null_rows,
                "target_non_null_rows": relation.target_non_null_rows,
                "source_null_rate": relation.source_null_rate,
                "target_null_rate": relation.target_null_rate,
                "source_unique": relation.source_unique,
                "target_unique": relation.target_unique,
                "composite_key_compatible": relation.composite_key_compatible,
            }
            summaries.append(
                _existing_summary(
                    payload,
                    metrics=payload,
                    method="existing-schema-inferred-relation-profile",
                )
            )
        return summaries


def _specialized_probe(column: ColumnInfo) -> EvidenceQuestionType | None:
    normalized_type = column.data_type.lower()
    normalized_name = column.name.lower()
    if (
        normalized_name.endswith("_at")
        or any(token in normalized_type for token in ("date", "time"))
        or any(token in normalized_name for token in ("date", "time", "timestamp"))
    ):
        return EvidenceQuestionType.TIMESTAMP_PROFILE
    if "json" in normalized_type or any(
        token in normalized_name
        for token in ("json", "payload", "properties", "attributes")
    ):
        return EvidenceQuestionType.JSON_PROFILE
    if any(
        token in normalized_name
        for token in ("status", "state", "type", "kind", "category")
    ):
        return EvidenceQuestionType.TOP_VALUES
    return None


def _request(
    *,
    run_id: str,
    dataset_id: str,
    dataset_hash: str,
    tier: Literal[1, 2],
    stage: EvidenceStage,
    probe_type: EvidenceQuestionType,
    tables: list[str],
    columns: dict[str, list[str]],
    policy: EvidencePolicy,
    scope: EvidenceAccessScope,
    need_id: str,
    join_path_candidate_ids: list[str] | None = None,
    join_key_columns: dict[str, list[str]] | None = None,
    parameters: dict[str, JsonValue] | None = None,
    expected_result_shape: EvidenceResultShape | None = None,
) -> EvidenceRequest:
    shape = expected_result_shape or _result_shape(probe_type)
    payload = {
        "run_id": run_id,
        "dataset_id": dataset_id,
        "dataset_hash": dataset_hash,
        "tier": tier,
        "probe_type": probe_type,
        "tables": tables,
        "columns": columns,
        "need_id": need_id,
        "parameters": parameters or {},
    }
    if join_key_columns is not None:
        payload["join_key_columns"] = join_key_columns
    return EvidenceRequest(
        request_id=_identifier("request", payload),
        need_id=need_id,
        run_id=run_id,
        stage=stage,
        dataset_id=dataset_id,
        dataset_hash=dataset_hash,
        policy_version=policy.policy_version,
        probe_version=policy.probe_version,
        probe_type=probe_type,
        tier=tier,
        tables=tables,
        columns=columns,
        join_key_columns=join_key_columns,
        join_path_candidate_ids=join_path_candidate_ids or [],
        parameters=parameters or {},
        expected_result_shape=shape,
        access_scope=scope,
        budget_request=EvidenceBudgetRequest(
            queries=1,
            database_milliseconds=policy.query_timeout_milliseconds,
            rows=policy.max_rows_per_query,
            bytes=policy.max_bytes_per_query,
            cells=policy.max_cells_per_query,
        ),
    )


def _result_shape(probe_type: EvidenceQuestionType) -> EvidenceResultShape:
    if probe_type in {
        EvidenceQuestionType.NULL_DISTRIBUTION,
        EvidenceQuestionType.DISTINCT_COUNT,
    }:
        return EvidenceResultShape.SCALAR
    if probe_type in {
        EvidenceQuestionType.VALUE_DISTRIBUTION,
        EvidenceQuestionType.TOP_VALUES,
        EvidenceQuestionType.RARE_VALUES,
        EvidenceQuestionType.TIMESTAMP_PROFILE,
        EvidenceQuestionType.JSON_PROFILE,
    }:
        return EvidenceResultShape.DISTRIBUTION
    if probe_type in {
        EvidenceQuestionType.RELATION_COVERAGE,
        EvidenceQuestionType.ORPHANS,
        EvidenceQuestionType.JOIN_CARDINALITY,
        EvidenceQuestionType.FAN_OUT,
        EvidenceQuestionType.SOURCE_OVERLAP,
        EvidenceQuestionType.DOCUMENT_FLOW,
    }:
        return EvidenceResultShape.RELATION_METRICS
    return EvidenceResultShape.ROWS


def _existing_summary(
    payload: dict[str, object],
    *,
    metrics: dict[str, JsonValue],
    method: str,
) -> StatisticalEvidenceSummary:
    digest = stable_signature(payload)
    identifier = digest.removeprefix("sha256:")[:24]
    return StatisticalEvidenceSummary(
        summary_id=f"summary-existing-{identifier}",
        evidence_id=f"evidence-existing-{identifier}",
        raw_result_digest=digest,
        method=method,
        method_version="1.0",
        metrics=metrics,
        sample_digest=digest,
    )


def _identifier(prefix: str, payload: object) -> str:
    return f"{prefix}-{stable_signature(payload).removeprefix('sha256:')[:24]}"


def unique_request_signatures(requests: Iterable[EvidenceRequest]) -> set[str]:
    return {evidence_request_signature(request) for request in requests}


def _resolve_relation_columns(need, catalog):
    """Expand an explicitly cited one-edge path, never guess missing join keys."""
    relational = {
        EvidenceQuestionType.RELATION_COVERAGE,
        EvidenceQuestionType.ORPHANS,
        EvidenceQuestionType.JOIN_CARDINALITY,
        EvidenceQuestionType.FAN_OUT,
        EvidenceQuestionType.SOURCE_OVERLAP,
    }
    if need.question_type not in relational or need.columns:
        return need.columns
    if catalog is None or len(need.tables) != 2:
        raise EvidenceProfilingError(
            "Relation probe needs explicit keys or one cited direct path."
        )
    alternatives = set()
    cardinalities = {item.evidence_id: item for item in catalog.cardinalities}
    for path in catalog.path_candidates:
        if path.evidence_id not in need.join_path_candidate_ids or len(path.steps) != 1:
            continue
        if [path.source_table, path.target_table] != need.tables:
            continue
        card = cardinalities.get(path.steps[0].cardinality_evidence_id)
        if card is None:
            continue
        if card.source_table == path.source_table:
            alternatives.add((tuple(card.source_columns), tuple(card.target_columns)))
        else:
            alternatives.add((tuple(card.target_columns), tuple(card.source_columns)))
    if len(alternatives) != 1:
        raise EvidenceProfilingError(
            "Relation probe lacks one unambiguous cited key pair."
        )
    source, target = alternatives.pop()
    return {need.tables[0]: list(source), need.tables[1]: list(target)}
