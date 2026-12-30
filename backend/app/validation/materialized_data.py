from __future__ import annotations

from collections import Counter, defaultdict
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from app.datasets.manager import DatasetManager

from app.domain.models import (
    ExtractionBlueprint,
    ProcessSelection,
    SchemaContext,
    SQLExecutionResult,
    SQLGenerationResult,
    ValidationIssue,
)
from app.domain.object_identity import canonical_object_type
from app.ocel.relation_identity import (
    e2o_occurrence_locator,
    o2o_occurrence_locator,
    reconcile_e2o_rows,
    reconcile_o2o_rows,
)
from app.validation.grounded_fanout import grounded_cohort_mappings
from app.validation.timestamps import parse_timestamp


def _reference_source_issues(results):
    issues = []
    for result in results:
        for audit in result.diagnostics.get("row_accounting", []):
            if (
                (audit.get("invalid_reference_rows") or 0) > 0
                or (audit.get("unsupported_reference_rows") or 0) > 0
            ):
                issues.append(
                    ValidationIssue(
                        issue_id="invalid-reference-source:"
                        + audit["object_type"]
                        + ":"
                        + audit["reference_source"],
                        code="invalid_json_reference_source",
                        category="semantic_process_validation",
                        severity="warning",
                        blocking=False,
                        stage="intermediate_tables",
                        message=(
                            "Some source rows are malformed JSON, lack the selected "
                            "array, or contain unsupported non-string/empty members; "
                            "these values were not extracted as references."
                        ),
                        observed=audit,
                        suggested_repair_target="human_review",
                        supported_repair_strategies=["human_review"],
                    )
                )
    return issues


def _activity_collapse_issues(schema, blueprint, events):
    """Flag a possible abstraction loss; source codes need not be activities."""
    issues = []
    used_tables = {mapping.source_table for mapping in blueprint.event_mappings}
    for table in schema.tables:
        if table.name not in used_tables:
            continue
        rows = [row for row in events if row.get("source_table") == table.name]
        labels = {row.get("activity") for row in rows}
        if not rows or len(labels) != 1:
            continue
        for column in table.columns:
            if (
                column.name.lower()
                not in {"activity", "event_type", "event_type_id", "activity_label"}
                or column.profile is None
                or column.profile.distinct_count <= 1
            ):
                continue
            issues.append(
                ValidationIssue(
                    issue_id=f"activity-collapse-{table.name}-{column.name}",
                    code="possible_activity_label_collapse",
                    severity="warning",
                    blocking=False,
                    category="semantic_process_validation",
                    stage="intermediate_tables",
                    affected_artifact="extraction_blueprint",
                    suggested_repair_target="agent3_blueprint",
                    message=("Multiple source event codes became one activity label; "
                             "review the intended abstraction level."),
                    observed={
                        "source_column": f"{table.name}.{column.name}",
                        "source_distinct_codes": column.profile.distinct_count,
                        "exported_labels": list(labels),
                    },
                    expected={"abstraction_reviewed": True},
                    supported_repair_strategies=["human_review"],
                )
            )
    return issues


class MaterializedDataValidator:
    """Validate complete intermediate tables against Blueprint expectations."""

    def __init__(
        self,
        fanout_ratio_threshold: float = 10.0,
        *,
        enforce_semantic_expectations: bool = False,
        source_manager: DatasetManager | None = None,
        source_dataset_id: str | None = None,
        source_sha256: str | None = None,
    ) -> None:
        if fanout_ratio_threshold <= 1.0:
            raise ValueError("fanout_ratio_threshold must be greater than 1.")
        self.fanout_ratio_threshold = fanout_ratio_threshold
        self.enforce_semantic_expectations = enforce_semantic_expectations
        self.source_manager = source_manager
        self.source_dataset_id = source_dataset_id
        self.source_sha256 = source_sha256
        self.source_proof_audit = {}

    def validate(
        self,
        schema_context: SchemaContext,
        blueprint: ExtractionBlueprint,
        sql_result: SQLGenerationResult,
        execution_results: list[SQLExecutionResult],
        process_selection: ProcessSelection | None = None,
    ) -> list[ValidationIssue]:
        rows = _rows_by_table(execution_results)
        provenance = _provenance_by_table(execution_results, sql_result)
        events = rows["events"]
        objects = rows["objects"]
        e2o, e2o_audit = reconcile_e2o_rows(
            rows["event_object_relations"], e2o_occurrence_locator(execution_results)
        )
        o2o, relation_audit = reconcile_o2o_rows(
            rows["object_object_relations"], o2o_occurrence_locator(execution_results)
        )
        issues = [
            *_identity_alias_type_issues(blueprint, objects, e2o, o2o),
            *_explicit_o2o_source_issues(blueprint, objects, o2o, execution_results),
            *_e2o_reconciliation_issues(e2o_audit, provenance),
            *_o2o_reconciliation_issues(relation_audit),
            *_reference_source_issues(execution_results),
            *_timestamp_issues(events, provenance),
            *_activity_collapse_issues(schema_context, blueprint, events),
            *_identifier_issues(events, objects, provenance),
            *_dangling_issues(events, objects, e2o, o2o, provenance, blueprint),
            *_expected_event_issues(
                schema_context,
                blueprint,
                events,
                process_selection,
                provenance,
            ),
            *_expected_object_issues(
                schema_context,
                blueprint,
                objects,
                provenance,
            ),
            *_expected_e2o_issues(
                blueprint,
                events,
                objects,
                e2o,
                provenance,
                self.enforce_semantic_expectations,
            ),
            *_relation_growth_issues(
                blueprint,
                events,
                objects,
                e2o,
                provenance,
                self.fanout_ratio_threshold,
                grounded_cohorts=grounded_cohort_mappings(
                    schema_context, blueprint, sql_result, execution_results
                ),
            ),
        ]
        self.source_proof_audit = {}
        blocking = [i for i in issues if i.blocking and i.code in {
            "mapping_excessive_fanout", "expected_e2o_pair_zero_rows"
        }]
        if blocking and self.source_manager is not None:
            from app.validation.source_cohort import source_backed_cohorts

            required = {
                (i.observed.get("event_type"), i.observed.get("object_type"))
                for i in blocking
            }
            proofs, self.source_proof_audit = source_backed_cohorts(
                self.source_manager, self.source_dataset_id, self.source_sha256,
                schema_context, blueprint, sql_result, execution_results, required,
            )
            for issue in blocking:
                proof = proofs.get(
                    (
                        issue.observed.get("event_type"),
                        issue.observed.get("object_type"),
                    )
                )
                if not proof or (
                    issue.code == "expected_e2o_pair_zero_rows"
                    and not proof["empty_optional_reference"]
                ):
                    continue
                issue.severity = "warning"
                issue.blocking = False
                issue.code = (
                    "mapping_source_cohort_fanout"
                    if issue.code == "mapping_excessive_fanout"
                    else "source_empty_optional_reference"
                )
                issue.message += (
                    " Complete source bags and the authored declared-FK cohort "
                    "agree; review the disclosed source cardinality."
                )
                issue.observed = {**issue.observed, "source_cohort": proof}
                issue.suggested_repair_target = "human_review"
                issue.supported_repair_strategies = ["human_review"]
        return list({issue.issue_id: issue for issue in issues}.values())


def _identity_alias_type_issues(blueprint, objects, e2o, o2o):
    aliases = {m.object_type for m in blueprint.object_mappings if m.identity_alias_of}
    invalid = [
        (table, row)
        for table, rows, fields in (
            ("objects", objects, ("object_type",)),
            ("event_object_relations", e2o, ("object_type",)),
            ("object_object_relations", o2o, ("object_type_1", "object_type_2")),
        )
        for row in rows if any(row.get(field) in aliases for field in fields)
    ]
    if not invalid:
        return []
    return [ValidationIssue(
        issue_id="identity-alias-exported-type", code="identity_alias_exported_type",
        category="ocel_structural_validation", stage="intermediate_tables",
        severity="error", blocking=True,
        message="Identity aliases must use the owner's population and endpoint type.",
        observed={"row_count": len(invalid), "sample": invalid[:10]},
        suggested_repair_target="agent4_sql",
        supported_repair_strategies=["human_review"],
    )]


def _e2o_reconciliation_issues(audit, provenance):
    issues = []
    if audit["duplicate_source_row_count"]:
        issues.append(ValidationIssue(
            issue_id="duplicate-qualified-e2o-reconciled",
            code="duplicate_qualified_e2o_reconciled",
            category="ocel_structural_validation",
            stage="intermediate_tables",
            severity="warning",
            blocking=False,
            affected_artifact="materialized_rows",
            location="event_object_relations",
            suggested_repair_target="none",
            supported_repair_strategies=["no_repair"],
            message=(
                "Repeated representations of exactly equal qualified E2O facts "
                "were consolidated; raw source occurrences remain retained."
            ),
            observed={
                key: value for key, value in audit.items()
                if key not in {"duplicate_lineage", "conflicting_facts"}
            },
            expected={
                "distinct_relation_facts_preserved": True,
                "raw_source_rows_retained": True,
            },
            evidence=_evidence(
                "event_object_relations", audit["duplicate_lineage"][:1], provenance
            ),
            acceptance_criteria=[{
                "criterion_id": "retain-distinct-qualified-e2o-facts",
                "description": "Retain qualified facts and raw occurrence lineage.",
                "artifact": "intermediate_tables",
                "expected": {"distinct_relation_facts_preserved": True},
            }],
        ))
    for field, code, message in (
        ("conflicting_fact_count", "conflicting_qualified_e2o_type_claims",
         "Equal qualified E2O keys contain contradictory type claims."),
        ("invalid_type_claim_fact_count", "invalid_qualified_e2o_type_claims",
         "Qualified E2O representations contain malformed type claims."),
    ):
        if audit[field]:
            issues.append(ValidationIssue(
                issue_id=code.replace("_", "-"),
                code=code,
                category="ocel_structural_validation",
                stage="intermediate_tables",
                severity="error",
                blocking=True,
                affected_artifact="materialized_rows",
                location="event_object_relations",
                suggested_repair_target="agent3_blueprint",
                supported_repair_strategies=["human_review"],
                message=message + " They were not reconciled.",
                observed={field: audit[field]},
                expected={field: 0},
            ))
    return issues


def _explicit_o2o_source_issues(blueprint, objects, relations, results):
    """Explicit pair rows cannot use an existing ID of a different object type."""
    pairs = {
        (canonical_object_type(blueprint, m.source_object_type),
         canonical_object_type(blueprint, m.target_object_type))
        for m in blueprint.object_to_object_mappings
        if m.relation_source is not None or m.json_relation_source is not None
    }
    if not pairs:
        return []
    types = defaultdict(set)
    for obj in objects:
        types[obj.get("object_id")].add(obj.get("object_type"))
    mismatches = [
        row for row in relations
        if (row.get("object_type_1"), row.get("object_type_2")) in pairs
        and any(
            row.get(f"object_id_{n}") in types
            and row.get(f"object_type_{n}") not in types[row.get(f"object_id_{n}")]
            for n in (1, 2)
        )
    ]
    issues = []
    if mismatches:
        issues.append(ValidationIssue(
            issue_id="explicit-o2o-endpoint-type-mismatch",
            code="explicit_o2o_endpoint_type_mismatch",
            category="ocel_structural_validation",
            severity="error", blocking=True, stage="intermediate_tables",
            message="Explicit O2O endpoint IDs belong to different object types.",
            observed={"row_count": len(mismatches), "sample": mismatches[:10]},
            suggested_repair_target="agent3_blueprint",
            supported_repair_strategies=["targeted_llm_patch", "human_review"],
        ))
    for result in results:
        for audit in result.diagnostics.get("row_accounting", []):
            if audit.get("origin") == "json_same_row_o2o_source":
                failures = {
                    key: audit.get(key, 0) for key in (
                        "invalid_json_rows", "unsupported_json_rows",
                        "ambiguous_endpoint_rows",
                    ) if audit.get(key, 0) > 0
                }
                if failures:
                    issues.append(ValidationIssue(
                        issue_id="invalid-json-o2o-source:"
                        + audit["source_table"] + ":" + audit["source_column"]
                        + ":" + audit["source_prefix"] + ":" + audit["target_prefix"],
                        code="ambiguous_or_invalid_json_o2o_source",
                        category="ocel_structural_validation",
                        severity="error", blocking=True, stage="intermediate_tables",
                        message=("JSON O2O emits rows with exactly one distinct "
                                 "scalar ID per family. Missing families denote "
                                 "absent optional pairs and are skipped with audit "
                                 "counts. Multiple distinct IDs in either family "
                                 "or malformed source rows remain blocking."),
                        observed={**audit, "failures": failures},
                        suggested_repair_target="agent3_blueprint",
                        supported_repair_strategies=[
                            "targeted_llm_patch", "human_review",
                        ],
                    ))
                continue
            if audit.get("origin") != "explicit_scalar_o2o_source":
                continue
            malformed = audit.get("malformed_endpoint_rows", 0) > 0
            absent = audit.get("null_endpoint_rows", 0) > 0
            if not malformed and not absent:
                continue
            issues.append(ValidationIssue(
                issue_id="explicit-o2o-source:" + audit["source_table"] + ":"
                + audit["source_column"] + ":" + audit["target_column"],
                code=("invalid_explicit_o2o_source_id" if malformed
                      else "null_explicit_o2o_endpoint_absent"),
                category="ocel_structural_validation",
                severity="error" if malformed else "warning",
                blocking=malformed, stage="intermediate_tables",
                message=("Explicit O2O source contains empty or non-scalar IDs."
                         if malformed else "Null source endpoints denote absent "
                         "relationships; excluded row counts are retained."),
                observed=audit,
                suggested_repair_target="human_review",
                supported_repair_strategies=["human_review"],
            ))
    return issues


def _o2o_reconciliation_issues(audit):
    if not audit["duplicate_source_row_count"]:
        return []
    return [
        ValidationIssue(
            issue_id="duplicate-qualified-o2o-reconciled",
            code="duplicate_qualified_o2o_reconciled",
            category="semantic_process_validation",
            stage="intermediate_tables",
            severity="warning",
            blocking=False,
            affected_artifact="materialized_rows",
            location="object_object_relations",
            suggested_repair_target="none",
            supported_repair_strategies=["no_repair"],
            message=(
                "Repeated representations of exactly equal directed, qualified "
                "O2O facts were consolidated; raw source occurrences remain retained."
            ),
            observed={
                key: value for key, value in audit.items() if key != "duplicate_lineage"
            },
            expected={
                "distinct_relation_facts_preserved": True,
                "raw_source_rows_retained": True,
            },
        )
    ]


def _timestamp_issues(events, provenance) -> list[ValidationIssue]:
    invalid = []
    for row in events:
        try:
            parse_timestamp(row.get("timestamp"))
        except ValueError:
            invalid.append(row)
    issues = []
    if invalid:
        issues.append(
            _issue(
                code="invalid_materialized_timestamp",
                category="ocel_structural_validation",
                severity="error",
                message=f"{len(invalid)} invalid event timestamps.",
                location="events.timestamp",
                observed={"invalid_count": len(invalid)},
                expected={"invalid_count": 0},
                likely_root_cause="agent3_mapping",
                suggested_repair_target="agent3_blueprint",
                strategies=["deterministic_patch", "human_review"],
                evidence=_evidence("events", invalid[:10], provenance),
                affected_mapping_ids=sorted(
                    {"event_mapping:" + str(row.get("event_type")) for row in invalid}
                ),
            )
        )
    for audit in (
        provenance.get("events", {}).get("diagnostics", {}).get("row_accounting", [])
    ):
        if audit.get("invalid_time_rows", 0) or audit.get("missing_time_rows", 0):
            issues.append(
                _issue(
                    code="timestamp_rows_excluded",
                    category="semantic_process_validation",
                    severity="warning",
                    message="Time exclusions require coverage review.",
                    location="events." + audit["event_type"],
                    observed=audit,
                    expected={"invalid_time_rows": 0},
                    likely_root_cause="source_data",
                    suggested_repair_target="human_review",
                    strategies=["human_review"],
                    evidence=_evidence("events", [audit], provenance),
                )
            )
    return issues


def _rows_by_table(
    execution_results: list[SQLExecutionResult],
) -> defaultdict[str, list[dict[str, Any]]]:
    rows: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in execution_results:
        # This validator consumes identity/relation rows only. Keep attribute
        # results available to ordinary construction/export and metadata audits,
        # but never hydrate/copy their potentially large lazy row collections.
        if not result.success or result.intermediate_table_name not in {
            "events", "objects", "event_object_relations", "object_object_relations"
        }:
            continue
        rows[result.intermediate_table_name].extend(
            result.materialized_rows or result.preview_rows
        )
    return rows


def _provenance_by_table(
    execution_results: list[SQLExecutionResult],
    sql_result: SQLGenerationResult,
) -> dict[str, dict[str, Any]]:
    provenance: dict[str, dict[str, Any]] = {}
    for result in execution_results:
        if result.intermediate_table_name is None:
            continue
        provenance[result.intermediate_table_name] = {
            "statement_index": result.statement_index,
            "sql": result.sql,
            "diagnostics": result.diagnostics,
        }
    if sql_result.extraction_plan is not None:
        for statement in sql_result.extraction_plan.statements:
            provenance.setdefault(statement.intermediate_table, {}).update(
                {
                    "blueprint_mapping": statement.blueprint_mapping,
                    "purpose": statement.purpose,
                }
            )
    return provenance


def _identifier_issues(
    events: list[dict[str, Any]],
    objects: list[dict[str, Any]],
    provenance: dict[str, dict[str, Any]],
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    issues.extend(
        _null_identifier_issue(
            events,
            "event_id",
            "null_materialized_event_id",
            "events",
            provenance,
        )
    )
    issues.extend(
        _null_identifier_issue(
            objects,
            "object_id",
            "null_materialized_object_id",
            "objects",
            provenance,
        )
    )
    issues.extend(
        _duplicate_identifier_issue(
            events,
            "event_id",
            "event_type",
            "duplicate_materialized_event_id",
            "events",
            provenance,
        )
    )
    issues.extend(
        _duplicate_identifier_issue(
            objects,
            "object_id",
            "object_type",
            "duplicate_materialized_object_id",
            "objects",
            provenance,
        )
    )
    return issues


def _null_identifier_issue(
    rows: list[dict[str, Any]],
    identifier: str,
    code: str,
    table: str,
    provenance: dict[str, dict[str, Any]],
) -> list[ValidationIssue]:
    null_rows = [row for row in rows if row.get(identifier) in {None, ""}]
    if not null_rows:
        return []
    return [
        _issue(
            code=code,
            category="ocel_structural_validation",
            severity="error",
            message=f"{len(null_rows)} materialized {identifier} values are null.",
            location=f"{table}.{identifier}",
            observed={
                "null_count": len(null_rows),
                "total_rows": len(rows),
            },
            expected={"null_count": 0},
            likely_root_cause="agent3_mapping",
            suggested_repair_target="agent3_blueprint",
            strategies=["deterministic_patch", "human_review"],
            evidence=_evidence(table, null_rows[:10], provenance),
        )
    ]


def _duplicate_identifier_issue(
    rows: list[dict[str, Any]],
    identifier: str,
    type_column: str,
    code: str,
    table: str,
    provenance: dict[str, dict[str, Any]],
) -> list[ValidationIssue]:
    counts = Counter(row.get(identifier) for row in rows)
    duplicates = {
        identifier_value: count
        for identifier_value, count in counts.items()
        if identifier_value not in {None, ""} and count > 1
    }
    if not duplicates:
        return []
    affected_types = sorted(
        {str(row.get(type_column)) for row in rows if row.get(identifier) in duplicates}
    )
    mapping_kind = "event_mapping" if table == "events" else "object_mapping"
    return [
        _issue(
            code=code,
            category="ocel_structural_validation",
            severity="error",
            message=(
                f"{len(duplicates)} materialized {identifier} values are duplicated."
            ),
            location=f"{table}.{identifier}",
            affected_mapping_ids=[
                f"{mapping_kind}:{type_name}" for type_name in affected_types
            ],
            affected_object_types=(affected_types if table == "objects" else []),
            observed={
                "duplicate_id_count": len(duplicates),
                "duplicate_row_count": sum(duplicates.values()),
                "affected_types": affected_types,
                "sample": [
                    {"id": value, "count": count}
                    for value, count in list(duplicates.items())[:10]
                ],
            },
            expected={"maximum_rows_per_id": 1},
            likely_root_cause="agent3_mapping",
            suggested_repair_target="agent3_blueprint",
            strategies=["deterministic_patch", "targeted_llm_patch", "human_review"],
            evidence=_evidence(table, list(duplicates.items())[:10], provenance),
        )
    ]


def _dangling_issues(
    events: list[dict[str, Any]],
    objects: list[dict[str, Any]],
    e2o: list[dict[str, Any]],
    o2o: list[dict[str, Any]],
    provenance: dict[str, dict[str, Any]],
    blueprint: ExtractionBlueprint | None = None,
) -> list[ValidationIssue]:
    event_ids = {row.get("event_id") for row in events}
    object_ids = {row.get("object_id") for row in objects}
    checks = [
        (
            "dangling_materialized_e2o_event",
            "event_object_relations",
            "event_id",
            [row for row in e2o if row.get("event_id") not in event_ids],
        ),
        (
            "dangling_materialized_e2o_object",
            "event_object_relations",
            "object_id",
            [row for row in e2o if row.get("object_id") not in object_ids],
        ),
        (
            "dangling_materialized_o2o_source",
            "object_object_relations",
            "object_id_1",
            [row for row in o2o if row.get("object_id_1") not in object_ids],
        ),
        (
            "dangling_materialized_o2o_target",
            "object_object_relations",
            "object_id_2",
            [row for row in o2o if row.get("object_id_2") not in object_ids],
        ),
    ]
    return [
        _issue(
            code=code,
            category="ocel_structural_validation",
            severity="error",
            message=f"{len(dangling)} dangling references were materialized.",
            location=f"{table}.{column}",
            observed={
                "dangling_count": len(dangling),
                "sample": dangling[:10],
            },
            affected_mapping_ids=_dangling_mapping_handles(blueprint, code, dangling),
            affected_object_types=sorted({
                str(row[key]) for row in dangling
                for key in ({"dangling_materialized_e2o_object": ("object_type",),
                             "dangling_materialized_o2o_source": ("object_type_1",),
                             "dangling_materialized_o2o_target": ("object_type_2",)
                             }.get(code, ()))
                if row.get(key) is not None
            }),
            expected={"dangling_count": 0},
            likely_root_cause="agent3_mapping",
            suggested_repair_target="agent3_blueprint",
            strategies=["deterministic_patch", "human_review"],
            evidence=_evidence(table, dangling[:10], provenance),
        )
        for code, table, column, dangling in checks
        if dangling
    ]


def _dangling_mapping_handles(blueprint, code, rows):
    """Address the authored identities, without guessing missing business types."""
    if blueprint is None:
        return []
    if code == "dangling_materialized_e2o_object":
        objects = {row.get("object_type") for row in rows}
        return sorted({"object:" + name for name in objects if name} | {
            f"e2o:{mapping.event_type}:{mapping.object_type}"
            for mapping in blueprint.event_to_object_mappings
            if canonical_object_type(blueprint, mapping.object_type) in objects
        })
    if code in {"dangling_materialized_o2o_source", "dangling_materialized_o2o_target"}:
        suffix = "1" if code.endswith("source") else "2"
        types = {row.get("object_type_" + suffix) for row in rows}
        components, seen = [], set()
        for mapping in blueprint.object_to_object_mappings:
            base = f"o2o:{mapping.source_object_type}:{mapping.target_object_type}"
            key, ordinal = base, 1
            while key in seen:
                ordinal += 1
                key = f"{base}:{ordinal}"
            seen.add(key)
            components.append((key, mapping))
        endpoint = "source_object_type" if suffix == "1" else "target_object_type"
        return sorted({"object:" + name for name in types if name} | {
            key for key, mapping in components
            if canonical_object_type(blueprint, getattr(mapping, endpoint)) in types
        })
    return []


def _expected_event_issues(
    schema_context: SchemaContext,
    blueprint: ExtractionBlueprint,
    events: list[dict[str, Any]],
    process_selection: ProcessSelection | None,
    provenance: dict[str, dict[str, Any]],
) -> list[ValidationIssue]:
    observed_counts = Counter(str(row.get("event_type")) for row in events)
    mappings = {mapping.event_type: mapping for mapping in blueprint.event_mappings}
    expected = set(mappings)
    issues = []
    diagnostics = provenance.get("events", {}).get("diagnostics", {})
    audit_rows = diagnostics.get("row_accounting", [])
    audit_counts = Counter(row.get("event_type") for row in audit_rows)
    audits = {
        row.get("event_type"): row
        for row in audit_rows
    }
    for event_type in sorted(expected):
        if observed_counts[event_type] > 0:
            continue
        mapping = mappings.get(event_type)
        source_table = mapping.source_table if mapping is not None else None
        audit = audits.get(event_type, {})
        source_empty = audit.get("source_rows") == 0 or (
            source_table is not None
            and schema_context.get_table(source_table).row_count == 0
        )
        # Full source accounting can prove that a configured event has no
        # eligible occurrence in this snapshot. Missing diagnostics cannot.
        no_eligible_rows = audit.get("selected_rows") == 0
        coincidence_excluded = audit_counts[event_type] == 1 and (
            _fully_accounted_coincidence_exclusion(
                schema_context, mapping, mappings, audit, diagnostics
            )
        )
        if source_empty or no_eligible_rows or coincidence_excluded:
            root_cause = "source_data"
            target = "source_data_review"
            severity = "warning"
            strategies = ["human_review"]
        elif mapping is None:
            root_cause = "agent3_mapping"
            target = "agent3_blueprint"
            severity = "error"
            strategies = ["deterministic_patch", "targeted_llm_patch"]
        else:
            root_cause = "agent4_translation"
            target = "agent4_sql"
            severity = "error"
            strategies = ["human_review"]
        issues.append(
            _issue(
                code="expected_event_type_zero_rows",
                category="semantic_process_validation",
                severity=severity,
                message=(
                    f"Configured coincidence exclusion removed all eligible rows "
                    f"for '{event_type}'; no distinct occurrence was observed."
                    if coincidence_excluded
                    else f"Expected event type '{event_type}' materialized zero rows."
                ),
                location=f"events.event_type:{event_type}",
                affected_mapping_ids=[f"event_mapping:{event_type}"],
                observed={
                    "event_type": event_type,
                    "materialized_rows": 0,
                    "blueprint_mapping_present": mapping is not None,
                    "source_table": source_table,
                    "row_accounting": audit,
                    "coincidence_exclusion_proven": coincidence_excluded,
                    "source_row_count": (
                        schema_context.get_table(source_table).row_count
                        if source_table is not None
                        else None
                    ),
                },
                expected={
                    "minimum_materialized_rows": 0 if coincidence_excluded else 1
                },
                likely_root_cause=root_cause,
                suggested_repair_target=target,
                strategies=strategies,
                evidence=_evidence("events", [], provenance),
            )
        )
    return issues


def _fully_accounted_coincidence_exclusion(
    schema_context, mapping, mappings, audit, diagnostics
) -> bool:
    """Admit an intentional empty branch, never a missing execution result."""
    if mapping is None or not mapping.exclude_if_coincident_with:
        return False
    reference = mappings.get(mapping.exclude_if_coincident_with)
    if (
        reference is None
        or reference is mapping
        or reference.source_table != mapping.source_table
        or reference.exclude_if_coincident_with
        or not mapping.coincidence_evidence
        or not mapping.coincidence_rationale
        or mapping.time_contract is None
        or reference.time_contract is None
        or diagnostics.get("materialization_complete") is not True
        or audit.get("invalid_policy") != mapping.time_contract.invalid_policy
    ):
        return False
    counts = (
        audit.get("source_rows"),
        audit.get("selected_rows"),
        audit.get("produced_rows"),
        audit.get("missing_time_rows"),
        audit.get("invalid_time_rows"),
    )
    if any(type(value) is not int or value < 0 for value in counts):
        return False
    source_rows, selected_rows, produced_rows, missing_rows, invalid_rows = counts
    inspected_count = schema_context.get_table(mapping.source_table).row_count
    return (
        source_rows >= selected_rows > 0
        and produced_rows == missing_rows == invalid_rows == 0
        and (inspected_count is None or inspected_count == source_rows)
    )


def _expected_object_issues(
    schema_context: SchemaContext,
    blueprint: ExtractionBlueprint,
    objects: list[dict[str, Any]],
    provenance: dict[str, dict[str, Any]],
) -> list[ValidationIssue]:
    observed_counts = Counter(str(row.get("object_type")) for row in objects)
    issues = []
    audits = {
        row.get("object_type"): row
        for row in provenance.get("objects", {})
        .get("diagnostics", {})
        .get("row_accounting", [])
    }
    for mapping in blueprint.object_mappings:
        if mapping.identity_alias_of is not None:
            # Aliases contribute references to the owner's original population.
            continue
        if observed_counts[mapping.object_type] > 0:
            continue
        source_rows = schema_context.get_table(mapping.source_table).row_count
        if source_rows is None:
            source_rows = audits.get(mapping.object_type, {}).get("source_rows")
        source_empty = source_rows == 0
        issues.append(
            _issue(
                code="expected_object_type_zero_rows",
                category="semantic_process_validation",
                severity="warning" if source_empty else "error",
                message=(
                    f"Expected object type '{mapping.object_type}' materialized "
                    "zero rows."
                ),
                location=f"objects.object_type:{mapping.object_type}",
                affected_mapping_ids=[f"object_mapping:{mapping.object_type}"],
                affected_object_types=[mapping.object_type],
                observed={
                    "object_type": mapping.object_type,
                    "materialized_rows": 0,
                    "source_table": mapping.source_table,
                    "source_row_count": source_rows,
                },
                expected={"minimum_materialized_rows": 1},
                likely_root_cause=(
                    "source_data" if source_empty else "agent4_translation"
                ),
                suggested_repair_target=(
                    "source_data_review" if source_empty else "agent4_sql"
                ),
                strategies=["human_review"],
                evidence=_evidence("objects", [], provenance),
            )
        )
    return issues


def _expected_e2o_issues(
    blueprint: ExtractionBlueprint,
    events: list[dict[str, Any]],
    objects: list[dict[str, Any]],
    e2o: list[dict[str, Any]],
    provenance: dict[str, dict[str, Any]],
    enforce_semantic_expectations: bool,
) -> list[ValidationIssue]:
    event_types_by_id: defaultdict[Any, set[str]] = defaultdict(set)
    for row in events:
        event_types_by_id[row.get("event_id")].add(str(row.get("event_type")))
    pair_counts: Counter[tuple[str, str]] = Counter()
    for row in e2o:
        for event_type in event_types_by_id[row.get("event_id")]:
            pair_counts[(event_type, str(row.get("object_type")))] += 1
    explicit = {
        (mapping.event_type, mapping.object_type): mapping
        for mapping in blueprint.event_to_object_mappings
    }
    object_roles = {
        mapping.object_type: mapping.object_role
        for mapping in blueprint.object_mappings
    }
    objects_by_type = {m.object_type: m for m in blueprint.object_mappings}
    events_by_type = {m.event_type: m for m in blueprint.event_mappings}
    expected_pairs = set(explicit)
    for object_mapping in blueprint.object_mappings:
        expected_pairs.update(
            (event_type, object_mapping.object_type)
            for event_type in object_mapping.expected_lifecycle_coverage
            if any(
                mapping.event_type == event_type for mapping in blueprint.event_mappings
            )
        )
    event_counts = Counter(str(row.get("event_type")) for row in events)
    object_counts = Counter(str(row.get("object_type")) for row in objects)
    issues = []
    for event_type, authored_type in sorted(expected_pairs):
        object_type = canonical_object_type(blueprint, authored_type)
        if pair_counts[(event_type, object_type)] > 0:
            continue
        mapping = explicit.get((event_type, authored_type))
        obj = objects_by_type.get(authored_type)
        event = events_by_type.get(event_type)
        conditional_reference = bool(
            mapping is not None and obj is not None and event is not None
            and mapping.join_path is None and mapping.role_key == "reference"
            and not getattr(mapping, "activity_role_interpretations", [])
            and obj.object_role == "reference"
            and event_type not in obj.expected_lifecycle_coverage
            and any(
                source.source_table == event.source_table
                and mapping.object_id_expression
                == f"{source.source_table}.{source.json_column}"
                for source in obj.reference_sources
            )
        )
        source_zero = event_counts[event_type] == 0 or object_counts[object_type] == 0
        if source_zero:
            root_cause = "source_data"
            target = "source_data_review"
            severity = "warning"
            strategies = ["human_review"]
        elif conditional_reference:
            # A family present somewhere does not prove it appears in every
            # event discriminator's filtered JSON array. Retain the finding as
            # semantic coverage evidence, without inventing a Cartesian minimum.
            root_cause = "source_data"
            target = "source_data_review"
            severity = "warning"
            strategies = ["human_review"]
        elif mapping is None or mapping.join_path is not None:
            root_cause = "agent3_mapping"
            target = "agent3_blueprint"
            severity = (
                "error"
                if (
                    mapping is not None
                    or enforce_semantic_expectations
                    or object_roles.get(object_type) in {"primary", "context"}
                )
                else "warning"
            )
            strategies = ["deterministic_patch", "targeted_llm_patch"]
        else:
            root_cause = "agent4_translation"
            target = "agent4_sql"
            severity = "error"
            strategies = ["human_review"]
        issue = _issue(
                code="expected_e2o_pair_zero_rows",
                category="semantic_process_validation",
                severity=severity,
                message=(
                    ("Conditional reference" if conditional_reference else "Expected")
                    + f" E2O pair '{event_type}' -> '{object_type}' "
                    + "materialized zero rows."
                    + (
                        " Global type populations do not establish positive "
                        "cardinality for this filtered reference family."
                        if conditional_reference else ""
                    )
                ),
                location=(f"event_object_relations:{event_type}:{object_type}"),
                affected_mapping_ids=[
                    f"event_mapping:{event_type}",
                    f"object_mapping:{obj.object_type if obj else object_type}",
                    f"e2o_mapping:{event_type}:{authored_type}",
                ],
                affected_object_types=[object_type],
                observed={
                    "event_type": event_type,
                    "object_type": object_type,
                    "materialized_rows": 0,
                    "materialized_event_rows": event_counts[event_type],
                    "materialized_object_rows": object_counts[object_type],
                    "blueprint_mapping_present": mapping is not None,
                    "join_path": mapping.join_path if mapping is not None else None,
                    "conditional_reference": conditional_reference,
                },
                expected={
                    "minimum_materialized_rows": 0 if conditional_reference else 1
                },
                likely_root_cause=root_cause,
                suggested_repair_target=target,
                strategies=strategies,
                evidence=_evidence("event_object_relations", [], provenance),
            )
        if authored_type != object_type:
            issue.issue_id += ":alias:" + authored_type
        issues.append(issue)
    return issues


def _relation_growth_issues(
    blueprint: ExtractionBlueprint,
    events: list[dict[str, Any]],
    objects: list[dict[str, Any]],
    e2o: list[dict[str, Any]],
    provenance: dict[str, dict[str, Any]],
    fanout_threshold: float,
    *,
    grounded_cohorts: dict[tuple[str, str], dict[str, Any]] | None = None,
) -> list[ValidationIssue]:
    event_types_by_id: defaultdict[Any, set[str]] = defaultdict(set)
    for row in events:
        event_types_by_id[row.get("event_id")].add(str(row.get("event_type")))
    rows_by_pair: defaultdict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in e2o:
        for event_type in event_types_by_id[row.get("event_id")]:
            rows_by_pair[(event_type, str(row.get("object_type")))].append(row)
    mappings_by_pair = {
        (mapping.event_type,
         canonical_object_type(blueprint, mapping.object_type)): mapping
        for mapping in blueprint.event_to_object_mappings
    }
    authored_by_pair = defaultdict(list)
    for mapping in blueprint.event_to_object_mappings:
        authored_by_pair[(mapping.event_type,
                         canonical_object_type(blueprint, mapping.object_type))].append(
            mapping
        )
    for pair, authored in authored_by_pair.items():
        if len(authored) > 1 and any(m.object_type != pair[1] for m in authored):
            # Distinct alias roles cannot inherit another mapping's fanout exemption.
            mappings_by_pair[pair] = None
    object_counts = Counter(str(row.get("object_type")) for row in objects)
    object_keys = {(row.get("object_id"), str(row.get("object_type")))
                   for row in objects}
    issues = []
    for pair, relation_rows in sorted(rows_by_pair.items()):
        event_type, object_type = pair
        unique_rows = {
            (
                row.get("event_id"),
                row.get("object_id"),
                row.get("object_type"),
                row.get("qualifier"),
            )
            for row in relation_rows
        }
        duplicate_count = len(relation_rows) - len(unique_rows)
        mapping = mappings_by_pair.get(pair)
        if duplicate_count:
            issues.append(
                _issue(
                    code="mapping_duplicate_rows",
                    category="ocel_structural_validation",
                    severity="error",
                    message=(
                        f"E2O mapping {event_type}->{object_type} materialized "
                        f"{duplicate_count} duplicate rows."
                    ),
                    location=f"event_object_relations:{event_type}:{object_type}",
                    affected_mapping_ids=[
                        f"e2o_mapping:{event_type}:{m.object_type}"
                        for m in authored_by_pair.get(pair, [])
                    ] or [f"e2o_mapping:{event_type}:{object_type}"],
                    affected_object_types=[object_type],
                    observed={
                        "event_type": event_type,
                        "object_type": object_type,
                        "row_count": len(relation_rows),
                        "distinct_row_count": len(unique_rows),
                        "duplicate_row_count": duplicate_count,
                    },
                    expected={"duplicate_row_count": 0},
                    likely_root_cause="agent3_mapping",
                    suggested_repair_target="agent3_blueprint",
                    strategies=["deterministic_patch", "human_review"],
                    evidence=_evidence(
                        "event_object_relations",
                        relation_rows[:10],
                        provenance,
                    ),
                )
            )
        source_events = {row.get("event_id") for row in relation_rows}
        fanout_ratio = len(unique_rows) / max(len(source_events), 1)
        if fanout_ratio <= fanout_threshold:
            continue
        cohort = (grounded_cohorts or {}).get(pair)
        grounded = bool(cohort and not duplicate_count and mapping is not None
                        and all(row.get("qualifier") == mapping.qualifier
                                and row.get("event_id") is not None
                                and event_types_by_id[row.get("event_id")]
                                == {event_type}
                                and (row.get("object_id"), object_type) in object_keys
                                for row in relation_rows))
        issues.append(
            _issue(
                code=("mapping_grounded_cohort_fanout" if grounded
                      else "mapping_excessive_fanout"),
                category="semantic_process_validation",
                severity="warning" if grounded else "error",
                message=(
                    f"E2O mapping {event_type}->{object_type} has relative "
                    f"fan-out {fanout_ratio:.2f}, above {fanout_threshold:.2f}."
                    + (" The exact authored declared-FK cohort preserves "
                       "recorded participation; review its abstraction level."
                       if grounded else "")
                ),
                location=f"event_object_relations:{event_type}:{object_type}",
                affected_mapping_ids=[
                    f"e2o_mapping:{event_type}:{m.object_type}"
                    for m in authored_by_pair.get(pair, [])
                ] or [f"e2o_mapping:{event_type}:{object_type}"],
                affected_object_types=[object_type],
                observed={
                    "event_type": event_type,
                    "object_type": object_type,
                    "relation_rows": len(relation_rows),
                    "distinct_relation_rows": len(unique_rows),
                    "source_event_count": len(source_events),
                    "target_object_count": object_counts[object_type],
                    "fanout_ratio": fanout_ratio,
                    "configured_ratio_threshold": fanout_threshold,
                    "join_path": mapping.join_path if mapping is not None else None,
                    **({"grounded_cohort": cohort} if grounded else {}),
                },
                expected=({"basis": "explicit declared-FK recorded cohort",
                           "high_ratio_disclosed": True}
                          if grounded else {
                              "fanout_ratio_lte": fanout_threshold,
                              "basis": ("distinct E2O rows per materialized "
                                        "source event"),
                          }),
                likely_root_cause=(
                    "source_data" if grounded else
                    "agent3_mapping"
                    if mapping is not None and mapping.join_path is not None
                    else "agent4_translation"
                ),
                suggested_repair_target=(
                    "none" if grounded else
                    "agent3_blueprint"
                    if mapping is not None and mapping.join_path is not None
                    else "agent4_sql"
                ),
                strategies=(["no_repair"] if grounded
                            else ["deterministic_patch", "human_review"]),
                evidence=_evidence(
                    "event_object_relations",
                    relation_rows[:10],
                    provenance,
                ),
            )
        )
    return issues


def _evidence(
    table: str,
    sample: Any,
    provenance: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        {
            "evidence_type": "execution_result",
            "source_artifact": "sql_execution_results",
            "location": table,
            "value": {
                "sample": sample,
                "provenance": provenance.get(table, {}),
            },
        }
    ]


def _issue(
    *,
    code: str,
    category: str,
    severity: str,
    message: str,
    location: str,
    observed: dict[str, Any],
    expected: dict[str, Any],
    likely_root_cause: str,
    suggested_repair_target: str,
    strategies: list[str],
    evidence: list[dict[str, Any]],
    affected_mapping_ids: list[str] | None = None,
    affected_object_types: list[str] | None = None,
) -> ValidationIssue:
    issue_id = "materialized-" + "-".join(
        part.strip().lower().replace("_", "-").replace(" ", "-")
        for part in (code, location)
    )
    return ValidationIssue(
        issue_id=issue_id,
        category=category,
        severity=severity,
        stage="intermediate_tables",
        code=code,
        message=message,
        affected_artifact="sql_execution_results",
        affected_mapping_ids=affected_mapping_ids or [],
        affected_object_types=affected_object_types or [],
        location=location,
        observed=observed,
        expected=expected,
        evidence=evidence,
        likely_root_cause=likely_root_cause,
        suggested_repair_target=suggested_repair_target,
        supported_repair_strategies=strategies,
        acceptance_criteria=[
            {
                "criterion_id": f"resolve-{code}",
                "description": (
                    "Re-execution satisfies the expected materialized condition."
                ),
                "artifact": "sql_execution_results",
                "expected": expected,
            }
        ],
        blocking=severity == "error",
    )
