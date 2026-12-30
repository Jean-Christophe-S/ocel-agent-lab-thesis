from __future__ import annotations

import re

from app.domain.models import (
    ProcessCandidate,
    ProcessCandidateCoverageEntry,
    ProcessCandidateCoverageReport,
    ProcessCandidateList,
    SchemaContext,
    SchemaEventCandidateEvidence,
    SchemaEvidenceCatalog,
    TimestampEvidence,
    ValidationIssue,
)
from app.validation.discovery_scope import occupancy, scope_gaps
from app.validation.reference_connectivity import observed_reference_edges
from app.validation.schema_evidence import build_schema_evidence_catalog
from app.validation.validators import (
    _canonical_name,
    _event_action_groups,
    _event_label_tokens,
    _event_subject_tokens,
    _slug,
)


class CandidateCoverageValidator:
    """Compare Agent-1 process candidates with timestamp-backed schema evidence."""

    def validate(
        self,
        schema_context: SchemaContext,
        candidates: ProcessCandidateList,
        *,
        selected_candidate_name: str | None = None,
        selected_candidate_id: str | None = None,
        evidence_catalog: SchemaEvidenceCatalog | None = None,
    ) -> ProcessCandidateCoverageReport:
        catalog = evidence_catalog or build_schema_evidence_catalog(schema_context)
        selected = next(
            (
                candidate
                for candidate in candidates.candidates
                if (
                    selected_candidate_id is not None
                    and candidate.candidate_id == selected_candidate_id
                )
                or (
                    selected_candidate_id is None
                    and selected_candidate_name is not None
                    and candidate.name == selected_candidate_name
                )
            ),
            None,
        )
        entries: list[ProcessCandidateCoverageEntry] = []
        issues: list[ValidationIssue] = []
        for candidate in candidates.candidates:
            entry, candidate_issues = self._validate_candidate(
                schema_context,
                candidate,
                catalog,
                selected=selected is not None
                and candidate.candidate_id == selected.candidate_id,
            )
            entries.append(entry)
            issues.extend(candidate_issues)
        for index, gap in enumerate(scope_gaps(schema_context, catalog, candidates)):
            issues.append(
                ValidationIssue(
                    issue_id=f"candidate-scope-gap-{index}",
                    category="semantic_process_validation",
                    severity="warning",
                    code="candidate_connected_scope_uncovered",
                    blocking=False,
                    affected_artifact="process_candidates",
                    message="No broad candidate covers connected populated tables: "
                    + ", ".join(gap["connected_populated_tables"]),
                    observed=gap,
                    suggested_fix="Propose an additional broad candidate or "
                    "document why these connected tables are separate processes.",
                )
            )
        profiling = schema_context.metadata.get("inferred_relation_profiling")
        if isinstance(profiling, dict) and profiling.get("truncated") is True:
            issues.append(self._relation_profiling_truncated_issue(profiling))
        return ProcessCandidateCoverageReport(
            entries=entries,
            issues=issues,
            selected_candidate_name=(
                selected.name if selected is not None else selected_candidate_name
            ),
            selected_candidate_id=(
                selected.candidate_id if selected is not None else selected_candidate_id
            ),
        )

    def _validate_candidate(
        self,
        schema_context: SchemaContext,
        candidate: ProcessCandidate,
        evidence_catalog: SchemaEvidenceCatalog,
        *,
        selected: bool,
    ) -> tuple[ProcessCandidateCoverageEntry, list[ValidationIssue]]:
        known_tables = set(schema_context.table_names)
        unknown_tables = sorted(set(candidate.relevant_tables) - known_tables)
        issues = [
            self._unknown_table_issue(candidate, table_name)
            for table_name in unknown_tables
        ]

        known_relevant_tables = set(candidate.relevant_tables) & known_tables
        connected, connectivity_basis = _table_connectivity(
            schema_context,
            known_relevant_tables,
            evidence_catalog,
        )
        if len(known_relevant_tables) > 1 and not connected:
            issues.append(
                self._disconnected_tables_issue(
                    candidate,
                    connectivity_basis=connectivity_basis,
                )
            )

        populated_tables = sorted(
            table_name
            for table_name in known_relevant_tables
            if occupancy(schema_context.get_table(table_name)) == "populated"
        )
        empty_tables = sorted(
            table_name
            for table_name in known_relevant_tables
            if occupancy(schema_context.get_table(table_name)) == "empty"
        )
        unknown_row_count_tables = sorted(
            table_name
            for table_name in known_relevant_tables
            if occupancy(schema_context.get_table(table_name)) == "unknown"
        )
        populated_connected, populated_connectivity_basis = _table_connectivity(
            schema_context,
            set(populated_tables),
            evidence_catalog,
        )
        if not populated_tables and not unknown_row_count_tables:
            issues.append(self._no_populated_tables_issue(candidate, empty_tables))
        elif len(empty_tables) > len(populated_tables) + len(unknown_row_count_tables):
            issues.append(
                self._empty_tables_dominate_issue(
                    candidate,
                    populated_tables,
                    empty_tables,
                    populated_connected=populated_connected,
                    populated_connectivity_basis=populated_connectivity_basis,
                )
            )
        if candidate.confidence < 0.6:
            issues.append(self._low_confidence_issue(candidate))

        evidence = [
            _candidate_timestamp_evidence(item, candidate)
            for item in evidence_catalog.timestamp_evidence
        ]
        evidence = [
            item.model_copy(
                update={
                    "represented_event_type": (
                        _first_matching_event_type(item, candidate)
                        if item.table_row_count != 0
                        else None
                    ),
                    "represented": (
                        item.table_row_count != 0
                        and _first_matching_event_type(item, candidate) is not None
                    ),
                }
            )
            for item in evidence
        ]
        represented_event_types = sorted(
            {
                item.represented_event_type
                for item in evidence
                if item.table_in_candidate and item.represented_event_type is not None
            }
        )
        represented_set = set(represented_event_types)

        for item in evidence:
            has_materialized_evidence = item.table_row_count != 0
            if (
                item.table_in_candidate
                and has_materialized_evidence
                and item.disposition is None
            ):
                issues.append(self._missing_disposition_issue(candidate, item))
            elif item.table_in_candidate and item.disposition == "unresolved":
                issues.append(self._unresolved_disposition_issue(candidate, item))
            elif (
                item.table_in_candidate and item.disposition == "excluded_out_of_scope"
            ):
                issues.append(self._disposition_scope_mismatch_issue(candidate, item))
            elif (
                item.table_in_candidate
                and item.disposition == "mapped_to_event"
                and item.disposition_event_type not in candidate.possible_event_types
            ):
                issues.append(self._disposition_event_unknown_issue(candidate, item))
            if (
                item.table_in_candidate
                and not item.represented
                and (
                    item.disposition in {None, "unresolved"}
                    or item.disposition_event_type not in candidate.possible_event_types
                )
                and item.evidence_level in {"high", "medium"}
                and (item.non_null_count or 0) > 0
            ):
                issues.append(self._uncovered_timestamp_issue(candidate, item))

        events_without_evidence = sorted(
            set(candidate.possible_event_types) - represented_set
        )
        issues.extend(
            self._event_without_timestamp_issue(candidate, event_type)
            for event_type in events_without_evidence
        )
        return (
            ProcessCandidateCoverageEntry(
                candidate_name=candidate.name,
                candidate_id=candidate.candidate_id,
                process_scope_signature=candidate.process_scope_signature,
                selected=selected,
                relevant_tables_connected=connected,
                populated_relevant_tables_connected=populated_connected,
                populated_relevant_tables=populated_tables,
                empty_relevant_tables=empty_tables,
                unknown_row_count_tables=unknown_row_count_tables,
                connectivity_basis=connectivity_basis,
                populated_connectivity_basis=populated_connectivity_basis,
                schema_event_candidates=evidence,
                represented_event_types=represented_event_types,
                events_without_timestamp_evidence=events_without_evidence,
            ),
            issues,
        )

    @staticmethod
    def _unknown_table_issue(
        candidate: ProcessCandidate,
        table_name: str,
    ) -> ValidationIssue:
        return ValidationIssue(
            issue_id=(
                f"candidate-unknown-table-{_slug(candidate.name)}-{_slug(table_name)}"
            ),
            category="semantic_process_validation",
            severity="error",
            stage="agent1_process_candidates",
            code="candidate_unknown_table_reference",
            message=(
                f"Process candidate '{candidate.name}' references unknown table "
                f"'{table_name}'."
            ),
            affected_artifact="process_candidates",
            affected_mapping_ids=[_candidate_mapping_id(candidate)],
            suggested_repair_target="agent1_candidates",
            observed={"unknown_table": table_name},
            expected={"table_exists_in_schema": True},
            evidence=[
                {
                    "evidence_type": "source_schema",
                    "source_artifact": "schema_context",
                    "location": table_name,
                    "value": {"known": False},
                }
            ],
            likely_root_cause="agent1_scope",
            supported_repair_strategies=["targeted_llm_patch", "human_review"],
            acceptance_criteria=[
                {
                    "criterion_id": "candidate-tables-exist",
                    "description": "Every relevant table exists in the source schema.",
                    "artifact": "process_candidates",
                    "expected": True,
                }
            ],
            blocking=True,
        )

    @staticmethod
    def _disconnected_tables_issue(
        candidate: ProcessCandidate,
        *,
        connectivity_basis: str,
    ) -> ValidationIssue:
        return ValidationIssue(
            issue_id=f"candidate-disconnected-tables-{_slug(candidate.name)}",
            category="semantic_process_validation",
            severity="error",
            stage="agent1_process_candidates",
            code="candidate_relevant_tables_disconnected",
            message=(
                f"Relevant tables for process candidate '{candidate.name}' do not "
                "have no observed connected scope via foreign keys, verified "
                "inferred relations or exact embedded reference overlaps."
            ),
            affected_artifact="process_candidates",
            affected_mapping_ids=[_candidate_mapping_id(candidate)],
            suggested_repair_target="agent1_candidates",
            observed={
                "relevant_tables": candidate.relevant_tables,
                "connectivity_basis": connectivity_basis,
            },
            expected={
                "relevant_tables_connected": True,
                "accepted_relation_evidence": (
                    "foreign key, high-confidence inferred relation, exact shared "
                    "reference IDs or an observed declared-key reference"
                ),
            },
            likely_root_cause="agent1_scope",
            supported_repair_strategies=["targeted_llm_patch", "human_review"],
            blocking=True,
        )

    @staticmethod
    def _no_populated_tables_issue(
        candidate: ProcessCandidate,
        empty_tables: list[str],
    ) -> ValidationIssue:
        return ValidationIssue(
            issue_id=f"candidate-no-populated-tables-{_slug(candidate.name)}",
            category="semantic_process_validation",
            severity="error",
            stage="agent1_process_candidates",
            code="candidate_without_populated_relevant_tables",
            message=(
                f"Process candidate '{candidate.name}' has no populated relevant "
                "table. Schema presence alone is insufficient event evidence."
            ),
            affected_artifact="process_candidates",
            affected_mapping_ids=[_candidate_mapping_id(candidate)],
            suggested_repair_target="human_review",
            observed={"empty_relevant_tables": empty_tables},
            expected={"populated_relevant_table_count": ">= 1"},
            likely_root_cause="agent1_scope",
            supported_repair_strategies=["human_review"],
            blocking=True,
        )

    @staticmethod
    def _empty_tables_dominate_issue(
        candidate: ProcessCandidate,
        populated_tables: list[str],
        empty_tables: list[str],
        *,
        populated_connected: bool,
        populated_connectivity_basis: str,
    ) -> ValidationIssue:
        return ValidationIssue(
            issue_id=f"candidate-empty-scope-dominant-{_slug(candidate.name)}",
            category="semantic_process_validation",
            severity="warning",
            stage="agent1_process_candidates",
            code="candidate_scope_dominated_by_empty_tables",
            message=(
                f"Process candidate '{candidate.name}' includes more empty than "
                "populated tables. Empty schema tables may describe intended "
                "business structure but do not support automatic Agent 3 mapping."
            ),
            affected_artifact="process_candidates",
            affected_mapping_ids=[_candidate_mapping_id(candidate)],
            suggested_repair_target="human_review",
            observed={
                "populated_relevant_tables": populated_tables,
                "empty_relevant_tables": empty_tables,
                "populated_count": len(populated_tables),
                "empty_count": len(empty_tables),
                "populated_tables_connected": populated_connected,
                "populated_connectivity_basis": populated_connectivity_basis,
            },
            expected={"automatic_blueprint_scope_data_grounded": True},
            likely_root_cause="agent1_scope",
            supported_repair_strategies=["human_review"],
            blocking=False,
        )

    @staticmethod
    def _low_confidence_issue(candidate: ProcessCandidate) -> ValidationIssue:
        return ValidationIssue(
            issue_id=f"candidate-low-confidence-{_slug(candidate.name)}",
            category="semantic_process_validation",
            severity="warning",
            stage="agent1_process_candidates",
            code="candidate_selection_confidence_low",
            message=(
                f"Process candidate '{candidate.name}' has confidence "
                f"{candidate.confidence:.2f}; this remains a visible uncertainty. "
                "Self-reported confidence alone does not block "
                "evidence-backed automatic selection."
            ),
            affected_artifact="process_candidates",
            affected_mapping_ids=[_candidate_mapping_id(candidate)],
            suggested_repair_target="human_review",
            observed={"confidence": candidate.confidence},
            expected={"advisory_confidence_threshold": 0.6},
            likely_root_cause="agent1_scope",
            supported_repair_strategies=["human_review"],
            blocking=False,
        )

    @staticmethod
    def _relation_profiling_truncated_issue(
        profiling: dict[str, object],
    ) -> ValidationIssue:
        return ValidationIssue(
            issue_id="schema-inferred-relation-profiling-truncated",
            category="semantic_process_validation",
            severity="warning",
            stage="agent1_process_candidates",
            code="inferred_relation_profiling_truncated",
            message=(
                "Undeclared-relation profiling reached its deterministic safety "
                "budget. Unprofiled table pairs remain unknown rather than being "
                "treated as unrelated."
            ),
            affected_artifact="schema_evidence_catalog",
            suggested_repair_target="human_review",
            observed=profiling,
            expected={"truncated": False},
            likely_root_cause="source_data",
            supported_repair_strategies=["human_review"],
            blocking=False,
        )

    @staticmethod
    def _uncovered_timestamp_issue(
        candidate: ProcessCandidate,
        evidence: SchemaEventCandidateEvidence,
    ) -> ValidationIssue:
        qualified_name = f"{evidence.source_table}.{evidence.timestamp_column}"
        return ValidationIssue(
            issue_id=(
                f"candidate-timestamp-uncovered-{_slug(candidate.name)}-"
                f"{_slug(evidence.source_table)}-"
                f"{_slug(evidence.timestamp_column)}"
            ),
            category="semantic_process_validation",
            severity="warning",
            stage="agent1_process_candidates",
            code="candidate_timestamp_uncovered",
            message=(
                f"Timestamp-backed schema evidence '{qualified_name}' is populated "
                f"but no plausible event type is represented in candidate "
                f"'{candidate.name}'. This is evidence for review, not proof that "
                "the timestamp belongs to the process."
            ),
            affected_artifact="process_candidates",
            affected_mapping_ids=[_candidate_mapping_id(candidate)],
            location=qualified_name,
            suggested_repair_target="agent1_candidates",
            observed={
                "table": evidence.source_table,
                "column": evidence.timestamp_column,
                "non_null_count": evidence.non_null_count,
                "represented": False,
                "evidence_level": evidence.evidence_level,
            },
            expected={"represented": True},
            evidence=[
                {
                    "evidence_type": "source_data",
                    "source_artifact": "schema_context",
                    "location": qualified_name,
                    "value": evidence.model_dump(mode="json"),
                }
            ],
            likely_root_cause="agent1_scope",
            supported_repair_strategies=["targeted_llm_patch", "human_review"],
            acceptance_criteria=[
                {
                    "criterion_id": "candidate-timestamp-reviewed",
                    "description": (
                        "The timestamp is represented by a candidate event or its "
                        "exclusion is explicitly accepted."
                    ),
                    "artifact": "process_candidates",
                    "expected": True,
                }
            ],
            suggested_fix=(
                "Review whether the timestamp represents an in-scope event; add a "
                "structured candidate event only when supported by process evidence."
            ),
            blocking=False,
        )

    @staticmethod
    def _missing_disposition_issue(
        candidate: ProcessCandidate,
        evidence: SchemaEventCandidateEvidence,
    ) -> ValidationIssue:
        location = f"{evidence.source_table}.{evidence.timestamp_column}"
        return ValidationIssue(
            issue_id=(
                f"candidate-timestamp-disposition-missing-{_slug(candidate.name)}-"
                f"{_slug(evidence.source_table)}-{_slug(evidence.timestamp_column)}"
            ),
            category="semantic_process_validation",
            severity="warning",
            stage="agent1_process_candidates",
            code="candidate_timestamp_disposition_missing",
            message=(
                f"Process candidate '{candidate.name}' does not explicitly map, "
                f"exclude, or mark timestamp evidence '{location}' unresolved."
            ),
            affected_artifact="process_candidates",
            affected_mapping_ids=[_candidate_mapping_id(candidate)],
            location=location,
            suggested_repair_target="agent1_candidates",
            observed={"evidence_id": evidence.evidence_id, "disposition": None},
            expected={"timestamp_disposition_recorded": True},
            likely_root_cause="agent1_scope",
            supported_repair_strategies=["targeted_llm_patch", "human_review"],
            blocking=False,
        )

    @staticmethod
    def _unresolved_disposition_issue(
        candidate: ProcessCandidate,
        evidence: SchemaEventCandidateEvidence,
    ) -> ValidationIssue:
        location = f"{evidence.source_table}.{evidence.timestamp_column}"
        return ValidationIssue(
            issue_id=(
                f"candidate-timestamp-unresolved-{_slug(candidate.name)}-"
                f"{_slug(evidence.source_table)}-{_slug(evidence.timestamp_column)}"
            ),
            category="semantic_process_validation",
            severity="warning",
            stage="agent1_process_candidates",
            code="candidate_timestamp_unresolved",
            message=(
                f"Timestamp evidence '{location}' remains explicitly unresolved "
                f"for process candidate '{candidate.name}'."
            ),
            affected_artifact="process_candidates",
            affected_mapping_ids=[_candidate_mapping_id(candidate)],
            location=location,
            suggested_repair_target="human_review",
            observed={
                "evidence_id": evidence.evidence_id,
                "disposition": evidence.disposition,
                "rationale": evidence.disposition_rationale,
            },
            expected={"timestamp_semantics_resolved": True},
            likely_root_cause="agent1_scope",
            supported_repair_strategies=["targeted_llm_patch", "human_review"],
            blocking=False,
        )

    @staticmethod
    def _disposition_scope_mismatch_issue(
        candidate: ProcessCandidate,
        evidence: SchemaEventCandidateEvidence,
    ) -> ValidationIssue:
        location = f"{evidence.source_table}.{evidence.timestamp_column}"
        return ValidationIssue(
            issue_id=(
                f"candidate-timestamp-scope-mismatch-{_slug(candidate.name)}-"
                f"{_slug(evidence.source_table)}-{_slug(evidence.timestamp_column)}"
            ),
            category="semantic_process_validation",
            severity="warning",
            stage="agent1_process_candidates",
            code="candidate_timestamp_disposition_scope_mismatch",
            message=(
                f"Timestamp evidence '{location}' is declared out of scope although "
                "its source table is included in relevant_tables."
            ),
            affected_artifact="process_candidates",
            affected_mapping_ids=[_candidate_mapping_id(candidate)],
            location=location,
            suggested_repair_target="agent1_candidates",
            observed={"disposition": "excluded_out_of_scope"},
            expected={"source_table_in_candidate": False},
            likely_root_cause="agent1_scope",
            supported_repair_strategies=["targeted_llm_patch", "human_review"],
            blocking=False,
        )

    @staticmethod
    def _disposition_event_unknown_issue(
        candidate: ProcessCandidate,
        evidence: SchemaEventCandidateEvidence,
    ) -> ValidationIssue:
        location = f"{evidence.source_table}.{evidence.timestamp_column}"
        return ValidationIssue(
            issue_id=(
                f"candidate-timestamp-event-unknown-{_slug(candidate.name)}-"
                f"{_slug(evidence.source_table)}-{_slug(evidence.timestamp_column)}"
            ),
            category="semantic_process_validation",
            severity="warning",
            stage="agent1_process_candidates",
            code="candidate_timestamp_disposition_event_unknown",
            message=(
                f"Timestamp evidence '{location}' maps to event "
                f"'{evidence.disposition_event_type}', which is absent from "
                "possible_event_types."
            ),
            affected_artifact="process_candidates",
            affected_mapping_ids=[_candidate_mapping_id(candidate)],
            location=location,
            suggested_repair_target="agent1_candidates",
            observed={"event_type": evidence.disposition_event_type},
            expected={"event_type_in_candidate": True},
            likely_root_cause="agent1_scope",
            supported_repair_strategies=["targeted_llm_patch", "human_review"],
            blocking=False,
        )

    @staticmethod
    def _event_without_timestamp_issue(
        candidate: ProcessCandidate,
        event_type: str,
    ) -> ValidationIssue:
        return ValidationIssue(
            issue_id=(
                f"candidate-event-without-timestamp-{_slug(candidate.name)}-"
                f"{_slug(event_type)}"
            ),
            category="semantic_process_validation",
            severity="warning",
            stage="agent1_process_candidates",
            code="candidate_event_without_timestamp_evidence",
            message=(
                f"Candidate event '{event_type}' in process '{candidate.name}' has "
                "no matching timestamp evidence on its relevant tables."
            ),
            affected_artifact="process_candidates",
            affected_mapping_ids=[_candidate_mapping_id(candidate)],
            suggested_repair_target="agent1_candidates",
            observed={"event_type": event_type, "timestamp_evidence_found": False},
            expected={"timestamp_evidence_found": True},
            likely_root_cause="agent1_scope",
            supported_repair_strategies=["human_review"],
            blocking=False,
        )


def _candidate_timestamp_evidence(
    evidence: TimestampEvidence,
    candidate: ProcessCandidate,
) -> SchemaEventCandidateEvidence:
    disposition = next(
        (
            item
            for item in candidate.timestamp_dispositions
            if item.evidence_id == evidence.evidence_id
        ),
        None,
    )
    return SchemaEventCandidateEvidence(
        evidence_id=evidence.evidence_id,
        source_table=evidence.source_table,
        timestamp_column=evidence.timestamp_column,
        data_type=evidence.data_type,
        table_row_count=evidence.table_row_count,
        inspected_row_count=evidence.inspected_row_count,
        non_null_count=evidence.non_null_count,
        sample_values=evidence.sample_values,
        normalized_action_tokens=evidence.normalized_action_tokens,
        table_in_candidate=evidence.source_table in candidate.relevant_tables,
        represented=False,
        evidence_level=evidence.evidence_level,
        timestamp_kind=evidence.kind,
        disposition=(disposition.disposition if disposition is not None else None),
        disposition_rationale=(
            disposition.rationale if disposition is not None else None
        ),
        disposition_event_type=(
            disposition.event_type if disposition is not None else None
        ),
        disposition_evidence_level=(
            disposition.evidence_level if disposition is not None else None
        ),
        ambiguity_notes=evidence.rationale,
    )


def _first_matching_event_type(
    evidence: SchemaEventCandidateEvidence,
    candidate: ProcessCandidate,
) -> str | None:
    if evidence.disposition is not None:
        if evidence.disposition != "mapped_to_event":
            return None
        disposition = next(
            item
            for item in candidate.timestamp_dispositions
            if item.evidence_id == evidence.evidence_id
        )
        return (
            disposition.event_type
            if disposition.event_type in candidate.possible_event_types
            else None
        )
    for hint in candidate.event_hints:
        if (
            hint.source_table == evidence.source_table
            and hint.timestamp_column == evidence.timestamp_column
        ):
            return hint.event_type
    exact_label = _column_event_label(evidence.timestamp_column)
    for event_type in candidate.possible_event_types:
        if _canonical_name(event_type) == _canonical_name(exact_label):
            return event_type
    if evidence.timestamp_kind not in {"observed_occurrence", "uncertain"}:
        return None
    for event_type in candidate.possible_event_types:
        if _evidence_matches_event(evidence, event_type, candidate):
            return event_type
    return None


def _evidence_matches_event(
    evidence: SchemaEventCandidateEvidence,
    event_type: str,
    candidate: ProcessCandidate,
) -> bool:
    if any(
        hint.event_type == event_type
        and hint.source_table == evidence.source_table
        and hint.timestamp_column == evidence.timestamp_column
        for hint in candidate.event_hints
    ):
        return True
    event_tokens = _event_label_tokens(event_type)
    evidence_tokens = set(evidence.normalized_action_tokens)
    relevant_assumptions = " ".join(
        assumption
        for assumption in candidate.assumptions
        if evidence.timestamp_column.lower() in assumption.lower()
        or (
            f"{evidence.source_table}.{evidence.timestamp_column}".lower()
            in assumption.lower()
        )
    )
    evidence_tokens.update(_event_label_tokens(relevant_assumptions))
    if _canonical_name(event_type) == _canonical_name(
        _column_event_label(evidence.timestamp_column)
    ):
        return True
    event_subjects = _event_subject_tokens(event_tokens)
    evidence_subjects = _event_subject_tokens(evidence_tokens)
    if not event_subjects & evidence_subjects:
        return False
    event_actions = _event_action_groups(event_tokens)
    evidence_actions = _event_action_groups(evidence_tokens)
    if event_actions and evidence_actions:
        return bool(event_actions & evidence_actions) or (
            "creation" in event_actions
            and bool(
                evidence_actions
                & {"addition", "assignment", "dispatch", "issuance", "registration"}
            )
        )
    return len(event_subjects & evidence_subjects) >= min(
        2,
        len(event_subjects),
    )


def _column_event_label(column_name: str) -> str:
    without_suffix = re.sub(
        r"_(?:at|date|time|timestamp)$",
        "",
        column_name,
        flags=re.IGNORECASE,
    )
    return without_suffix.replace("_", " ").title()


def _candidate_mapping_id(candidate: ProcessCandidate) -> str:
    return candidate.candidate_id or f"candidate:{candidate.name}"


def _tables_are_connected(
    schema_context: SchemaContext,
    relevant_tables: set[str],
) -> bool:
    return _table_connectivity(
        schema_context,
        relevant_tables,
        build_schema_evidence_catalog(schema_context),
    )[0]


def _table_connectivity(
    schema_context: SchemaContext,
    relevant_tables: set[str],
    evidence_catalog: SchemaEvidenceCatalog,
) -> tuple[
    bool,
    str,
]:
    if len(relevant_tables) <= 1:
        return True, "single_table"
    graph: dict[str, set[str]] = {table: set() for table in relevant_tables}
    used_declared = False
    used_inferred = False
    used_references = False
    foreign_keys = {
        (
            foreign_key.source_table,
            foreign_key.target_table,
            tuple(foreign_key.source_columns),
            tuple(foreign_key.target_columns),
        ): foreign_key
        for foreign_key in [
            *schema_context.foreign_keys,
            *(
                foreign_key
                for table in schema_context.tables
                for foreign_key in table.foreign_keys
            ),
        ]
    }
    for foreign_key in foreign_keys.values():
        if (
            foreign_key.source_table in relevant_tables
            and foreign_key.target_table in relevant_tables
        ):
            graph[foreign_key.source_table].add(foreign_key.target_table)
            graph[foreign_key.target_table].add(foreign_key.source_table)
            used_declared = True
    for edge in evidence_catalog.foreign_key_edges:
        if edge.relation_basis != "inferred_value_profile":
            continue
        if edge.confidence != "high":
            continue
        if (
            edge.source_table in relevant_tables
            and edge.target_table in relevant_tables
        ):
            graph[edge.source_table].add(edge.target_table)
            graph[edge.target_table].add(edge.source_table)
            used_inferred = True
    for edge in observed_reference_edges(schema_context):
        left, right = edge["source_table"], edge["target_table"]
        if left in graph and right in graph:
            graph[left].add(right)
            graph[right].add(left)
            used_references = True
    visited: set[str] = set()
    pending = [next(iter(relevant_tables))]
    while pending:
        table = pending.pop()
        if table in visited:
            continue
        visited.add(table)
        pending.extend(graph[table] - visited)
    connected = visited == relevant_tables
    if not connected:
        return False, "disconnected"
    if used_references:
        return (
            True,
            "mixed_with_observed_references"
            if used_declared or used_inferred
            else "observed_shared_references",
        )
    if used_declared and used_inferred:
        return True, "mixed"
    if used_inferred:
        return True, "high_confidence_inferred_relations"
    return True, "declared_foreign_keys"
