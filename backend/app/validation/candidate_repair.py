from __future__ import annotations

from dataclasses import dataclass

from app.domain.models import (
    CandidateRepairPlan,
    ProcessCandidate,
    ProcessEventHint,
    SchemaContext,
    TimestampDisposition,
    ValidationIssue,
)
from app.validation.schema_evidence import build_schema_evidence_catalog


@dataclass(frozen=True)
class CandidateRepairApplication:
    repaired_candidate: ProcessCandidate
    changes_made: list[str]


def apply_candidate_repair_plan(
    schema_context: SchemaContext,
    candidate: ProcessCandidate,
    issues: list[ValidationIssue],
    plan: CandidateRepairPlan,
) -> CandidateRepairApplication:
    """Validate and deterministically apply an additive candidate patch."""
    if plan.target_candidate_name != candidate.name:
        raise ValueError(
            "Candidate repair plan target does not match the selected candidate."
        )
    provided_issue_ids = {issue.issue_id for issue in issues}
    triggering_issue_ids = set(plan.triggering_issue_ids)
    if not triggering_issue_ids <= provided_issue_ids:
        unknown = ", ".join(sorted(triggering_issue_ids - provided_issue_ids))
        raise ValueError(f"Candidate repair plan references unknown issues: {unknown}.")

    addressed_issue_ids = _addressed_issue_ids(plan)
    unaddressed = triggering_issue_ids - addressed_issue_ids
    if unaddressed:
        missing = ", ".join(sorted(unaddressed))
        raise ValueError(
            f"Candidate repair plan does not address triggering issues: {missing}."
        )

    known_tables = set(schema_context.table_names)
    relevant_tables = list(candidate.relevant_tables)
    assumptions = list(candidate.assumptions)
    event_types = list(candidate.possible_event_types)
    event_hints = list(candidate.event_hints)
    timestamp_dispositions = list(candidate.timestamp_dispositions)
    changes: list[str] = []

    for operation in plan.operations:
        if operation.operation == "add_relevant_table":
            if operation.table_name not in known_tables:
                raise ValueError(
                    f"Candidate repair references unknown table: "
                    f"{operation.table_name}."
                )
            if operation.table_name not in relevant_tables:
                relevant_tables.append(operation.table_name)
                changes.append(f"Added relevant table '{operation.table_name}'.")
            continue
        if operation.operation == "add_candidate_assumption":
            if operation.assumption not in assumptions:
                assumptions.append(operation.assumption)
                changes.append(f"Added candidate assumption '{operation.assumption}'.")
            continue
        if operation.operation == "accept_candidate_warning":
            changes.append(f"Accepted warning '{operation.issue_id}'.")
            continue
        if operation.operation == "add_timestamp_disposition":
            disposition = operation.disposition
            known_evidence_ids = {
                evidence.evidence_id
                for evidence in build_schema_evidence_catalog(
                    schema_context
                ).timestamp_evidence
            }
            if disposition.evidence_id not in known_evidence_ids:
                raise ValueError(
                    "Timestamp disposition references unknown schema evidence: "
                    f"{disposition.evidence_id}."
                )
            timestamp_dispositions = [
                existing
                for existing in timestamp_dispositions
                if existing.evidence_id != disposition.evidence_id
            ]
            timestamp_dispositions.append(disposition)
            changes.append(
                f"Recorded timestamp disposition for '{disposition.evidence_id}'."
            )
            continue
        if operation.operation != "add_candidate_event":
            raise ValueError(
                f"Unsupported candidate repair operation: {operation.operation}."
            )

    # Existing scope can be a union of event streams or contain embedded references.
    # Do not reject an evidence-only repair merely because the input was disconnected.
    # Adding a new disconnected table still requires an upstream scope decision.
    if set(relevant_tables) - set(
        candidate.relevant_tables
    ) and not _tables_are_connected(schema_context, set(relevant_tables)):
        raise ValueError(
            "Candidate repair would leave relevant tables schema-disconnected."
        )

    existing_event_names = {event_type.casefold() for event_type in event_types}
    existing_hint_names = {hint.event_type.casefold() for hint in event_hints}
    for operation in plan.operations:
        if operation.operation != "add_candidate_event":
            continue
        hint = operation.hint
        _validate_hint_schema(schema_context, hint)
        if hint.source_table not in relevant_tables:
            raise ValueError(
                f"Candidate event source table '{hint.source_table}' must be "
                "included in relevant_tables."
            )
        normalized_event = hint.event_type.strip().casefold()
        if not normalized_event:
            raise ValueError("Candidate event name must not be empty.")
        if normalized_event in existing_hint_names:
            existing = next(
                h for h in event_hints if h.event_type.casefold() == normalized_event
            )
            if (existing.source_table, existing.timestamp_column) != (
                hint.source_table,
                hint.timestamp_column,
            ):
                raise ValueError(
                    f"Candidate event hint '{hint.event_type}' conflicts with "
                    "its existing source/time binding."
                )
            continue
        canonical_name = next(
            (name for name in event_types if name.casefold() == normalized_event),
            hint.event_type.strip(),
        )
        if normalized_event not in existing_event_names:
            event_types.append(canonical_name)
        event_hints.append(hint.model_copy(update={"event_type": canonical_name}))
        evidence_id = f"timestamp:{hint.source_table}:{hint.timestamp_column}"
        timestamp_dispositions = [
            disposition
            for disposition in timestamp_dispositions
            if disposition.evidence_id != evidence_id
        ]
        timestamp_evidence = next(
            (
                evidence
                for evidence in build_schema_evidence_catalog(
                    schema_context
                ).timestamp_evidence
                if evidence.evidence_id == evidence_id
            ),
            None,
        )
        timestamp_dispositions.append(
            TimestampDisposition(
                evidence_id=evidence_id,
                disposition="mapped_to_event",
                event_type=canonical_name,
                rationale=(
                    "The accepted candidate repair binds this timestamp to the "
                    f"new event '{hint.event_type.strip()}'."
                ),
                evidence_level=(
                    timestamp_evidence.evidence_level
                    if timestamp_evidence is not None
                    else "medium"
                ),
            )
        )
        existing_event_names.add(normalized_event)
        existing_hint_names.add(normalized_event)
        changes.append(
            f"Added candidate event '{hint.event_type.strip()}' from "
            f"{hint.source_table}.{hint.timestamp_column}."
        )

    # Check the complete atomic patch, not operation order: only validated event
    # hints above can add a name to the existing scope. A disposition alone cannot.
    for operation in plan.operations:
        if operation.operation != "add_timestamp_disposition":
            continue
        disposition = operation.disposition
        if (
            disposition.event_type is not None
            and disposition.event_type.casefold() not in existing_event_names
        ):
            raise ValueError(
                "Timestamp disposition references an event outside the "
                f"candidate scope: {disposition.event_type}."
            )

    artifact_changed = any(
        (
            relevant_tables != candidate.relevant_tables,
            event_types != candidate.possible_event_types,
            event_hints != candidate.event_hints,
            timestamp_dispositions != candidate.timestamp_dispositions,
            assumptions != candidate.assumptions,
        )
    )
    if artifact_changed:
        repaired = candidate.model_copy(
            update={
                "relevant_tables": relevant_tables,
                "possible_event_types": event_types,
                "event_hints": event_hints,
                "timestamp_dispositions": timestamp_dispositions,
                "assumptions": assumptions,
            }
        )
        # model_copy does not re-run validators; validate the changed contract.
        repaired = ProcessCandidate.model_validate(repaired.model_dump(mode="json"))
    else:
        repaired = candidate
    return CandidateRepairApplication(
        repaired_candidate=repaired,
        changes_made=changes,
    )


def _addressed_issue_ids(plan: CandidateRepairPlan) -> set[str]:
    addressed: set[str] = set()
    for operation in plan.operations:
        if operation.operation == "add_candidate_event":
            addressed.update(operation.hint.originating_issue_ids)
        elif operation.operation in {
            "add_relevant_table",
            "add_candidate_assumption",
            "add_timestamp_disposition",
        }:
            addressed.update(operation.originating_issue_ids)
        elif operation.operation == "accept_candidate_warning":
            addressed.add(operation.issue_id)
    return addressed


def _validate_hint_schema(
    schema_context: SchemaContext,
    hint: ProcessEventHint,
) -> None:
    try:
        table = schema_context.get_table(hint.source_table)
    except KeyError as exc:
        raise ValueError(
            f"Candidate event references unknown table: {hint.source_table}."
        ) from exc
    column_names = {column.name for column in table.columns}
    if hint.timestamp_column not in column_names:
        raise ValueError(
            "Candidate event references unknown timestamp column: "
            f"{hint.source_table}.{hint.timestamp_column}."
        )


def _tables_are_connected(
    schema_context: SchemaContext,
    table_names: set[str],
) -> bool:
    if len(table_names) <= 1:
        return True
    # Keep repair scope checks aligned with the discovery validator.
    from app.validation.candidate_coverage import _tables_are_connected as connected
    return connected(schema_context, table_names)
