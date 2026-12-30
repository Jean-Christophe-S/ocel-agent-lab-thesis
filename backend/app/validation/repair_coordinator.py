from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, TypeVar

from app.domain.models import (
    AgentStepTrace,
    ArtifactModel,
    CandidateRepairPlan,
    RepairAttempt,
    RepairHistory,
    RepairPlan,
    RepairPolicy,
    RepairStrategy,
    RepairValidationSnapshot,
    TerminationReason,
    ValidationIssue,
)
from app.llm.types import LLMProviderError

ArtifactT = TypeVar("ArtifactT", bound=ArtifactModel)
StructuredRepairPlan = RepairPlan | CandidateRepairPlan


@dataclass(frozen=True)
class RepairProposal(Generic[ArtifactT]):
    """One produced patch plus its already-applied candidate artifact."""

    repair_plan: StructuredRepairPlan
    output_artifact: ArtifactT
    changes_made: list[str]
    addressed_issue_ids: list[str] | None = None
    repair_strategy: RepairStrategy | None = None
    trace: AgentStepTrace | None = None


class RepairProductionError(Exception):
    """A repair call completed but its plan could not be safely accepted."""

    def __init__(
        self,
        message: str,
        *,
        repair_plan: StructuredRepairPlan | None = None,
        output_artifact: ArtifactModel | None = None,
        validation_after: list[ValidationIssue] | None = None,
        changes_made: list[str] | None = None,
        repair_strategy: RepairStrategy | None = None,
        trace: AgentStepTrace | None = None,
        retryable: bool = True,
    ) -> None:
        super().__init__(message)
        self.repair_plan = repair_plan
        self.output_artifact = output_artifact
        self.validation_after = validation_after
        self.changes_made = changes_made or []
        self.repair_strategy = repair_strategy
        self.trace = trace
        self.retryable = retryable


@dataclass(frozen=True)
class RepairCoordinatorResult(Generic[ArtifactT]):
    final_artifact: ArtifactT
    last_validated_artifact: ArtifactT | None
    validation_issues: list[ValidationIssue]
    history: RepairHistory
    termination_reason: TerminationReason
    downstream_artifacts_invalidated: list[str]
    error_message: str | None = None


@dataclass(frozen=True)
class RepairQualityGateResult:
    passed: bool
    failures: list[str]
    severity_weight_before: int
    severity_weight_after: int


RepairProducer = Callable[
    [ArtifactT, list[ValidationIssue], int],
    RepairProposal[ArtifactT],
]
RepairValidator = Callable[[ArtifactT], list[ValidationIssue]]
IssueClassifier = Callable[[ValidationIssue], bool]


class RepairCoordinator(Generic[ArtifactT]):
    """Run a bounded evidence-guided validate/patch/revalidate loop."""

    def run(
        self,
        *,
        initial_artifact: ArtifactT,
        initial_issues: list[ValidationIssue],
        policy: RepairPolicy,
        produce_repair: RepairProducer[ArtifactT],
        validate: RepairValidator[ArtifactT],
        attempt_root: Path | None = None,
        classify_issue: IssueClassifier | None = None,
        classify_issue_with_artifact: Callable[[ValidationIssue, ArtifactT], bool]
        | None = None,
        on_rejected_proposal: Callable[[dict], None] | None = None,
    ) -> RepairCoordinatorResult[ArtifactT]:
        current_artifact = initial_artifact
        current_issues = list(initial_issues)
        history = RepairHistory()
        invalidated: list[str] = []
        initial_signature = stable_artifact_signature(initial_artifact)
        seen_artifact_signatures = {initial_signature}
        seen_issue_patch_pairs: set[tuple[str, str]] = set()
        rejected_contexts: set[tuple[str, str]] = set()
        seen_issue_signatures: set[str] = set()
        seen_operation_signatures: set[str] = set()
        last_validated_artifact = (
            initial_artifact if not _has_blocking_issues(current_issues) else None
        )
        last_validated_issues = (
            list(current_issues) if last_validated_artifact is not None else []
        )

        def classify_current(issue: ValidationIssue) -> bool:
            return (
                classify_issue is None or classify_issue(issue)
            ) and (
                classify_issue_with_artifact is None
                or classify_issue_with_artifact(issue, current_artifact)
            )

        repairable = _supported_issues(current_issues, policy, classify_current)
        if not repairable:
            termination = _no_supported_repair_termination(
                current_issues,
                policy,
            )
            return RepairCoordinatorResult(
                final_artifact=current_artifact,
                last_validated_artifact=last_validated_artifact,
                validation_issues=current_issues,
                history=history,
                termination_reason=termination,
                downstream_artifacts_invalidated=invalidated,
            )
        if policy.maximum_attempts == 0:
            return RepairCoordinatorResult(
                final_artifact=current_artifact,
                last_validated_artifact=last_validated_artifact,
                validation_issues=current_issues,
                history=history,
                termination_reason=TerminationReason.MAX_ATTEMPTS_REACHED,
                downstream_artifacts_invalidated=invalidated,
            )

        for attempt_number in range(1, policy.maximum_attempts + 1):
            repairable = _supported_issues(
                current_issues,
                policy,
                classify_current,
            )
            if not repairable:
                termination = _no_supported_repair_termination(
                    current_issues,
                    policy,
                )
                return RepairCoordinatorResult(
                    final_artifact=current_artifact,
                    last_validated_artifact=last_validated_artifact,
                    validation_issues=current_issues,
                    history=history,
                    termination_reason=termination,
                    downstream_artifacts_invalidated=invalidated,
                )

            input_artifact = current_artifact
            validation_before = list(current_issues)
            input_signature = stable_artifact_signature(input_artifact)
            issue_signature = stable_issue_signature(repairable)
            try:
                proposal = produce_repair(
                    current_artifact,
                    repairable,
                    attempt_number,
                )
            except LLMProviderError:
                raise
            except RepairProductionError as exc:
                if exc.repair_plan is None:
                    return RepairCoordinatorResult(
                        final_artifact=last_validated_artifact or current_artifact,
                        last_validated_artifact=last_validated_artifact,
                        validation_issues=(
                            last_validated_issues
                            if last_validated_artifact is not None
                            else current_issues
                        ),
                        history=history,
                        termination_reason=TerminationReason.OPERATION_FAILED,
                        downstream_artifacts_invalidated=invalidated,
                        error_message=str(exc),
                    )
                plan = exc.repair_plan or RepairPlan(
                    target_artifact=policy.target_artifact,
                    reason=(
                        "Repair response could not be parsed into a structured plan."
                    ),
                )
                output_artifact = (
                    exc.output_artifact
                    if isinstance(exc.output_artifact, type(input_artifact))
                    else input_artifact
                )
                validation_after = exc.validation_after or validation_before
                operation_signature = stable_operation_signature(plan)
                output_signature = stable_artifact_signature(output_artifact)
                modifying = any(
                    op.operation not in {"accept_warning", "accept_candidate_warning"}
                    for op in plan.operations
                )
                rejected_context = (input_signature, issue_signature)
                repeated_rejection = rejected_context in rejected_contexts
                rejected_contexts.add(rejected_context)
                attempt = self._attempt(
                    attempt_number=attempt_number,
                    issues=repairable,
                    policy=policy,
                    input_signature=input_signature,
                    output_signature=output_signature,
                    issue_signature=issue_signature,
                    operation_signature=operation_signature,
                    plan=plan,
                    changes=exc.changes_made,
                    repair_strategy=exc.repair_strategy,
                    validation_passed=False,
                    termination=(
                        TerminationReason.OPERATION_FAILED
                        if modifying
                        else TerminationReason.NO_CHANGE
                    ),
                    no_op=not modifying or output_signature == input_signature,
                    error_message=str(exc),
                    attempt_root=attempt_root,
                    input_artifact=input_artifact,
                    output_artifact=output_artifact,
                    validation_before=validation_before,
                    validation_after=validation_after,
                    quality_gate=None,
                    trace=exc.trace,
                )
                history.attempts.append(attempt)
                pair = (issue_signature, operation_signature)
                repeated = pair in seen_issue_patch_pairs
                seen_issue_patch_pairs.add(pair)
                # A rejected proposal never changed the accepted artifact. Allow a
                # single corrected patch for this same accepted artifact/finding
                # context. Rewording a rejected proposal does not reset the budget.
                seen_operation_signatures.add(operation_signature)
                if (
                    exc.retryable
                    and modifying
                    and not repeated_rejection
                    and attempt_number < policy.maximum_attempts
                    and not repeated
                ):
                    continue
                return RepairCoordinatorResult(
                    final_artifact=last_validated_artifact or current_artifact,
                    last_validated_artifact=last_validated_artifact,
                    validation_issues=(
                        last_validated_issues
                        if last_validated_artifact is not None
                        else current_issues
                    ),
                    history=history,
                    termination_reason=(
                        TerminationReason.OPERATION_FAILED
                        if modifying
                        else TerminationReason.NO_CHANGE
                    ),
                    downstream_artifacts_invalidated=invalidated,
                    error_message=str(exc),
                )
            except Exception as exc:  # noqa: BLE001 - captured as research evidence
                return RepairCoordinatorResult(
                    final_artifact=last_validated_artifact or current_artifact,
                    last_validated_artifact=last_validated_artifact,
                    validation_issues=(
                        last_validated_issues
                        if last_validated_artifact is not None
                        else current_issues
                    ),
                    history=history,
                    termination_reason=TerminationReason.OPERATION_FAILED,
                    downstream_artifacts_invalidated=invalidated,
                    error_message=str(exc),
                )

            plan = proposal.repair_plan
            output_artifact = proposal.output_artifact
            addressed_issue_ids = set(proposal.addressed_issue_ids or [])
            attempt_issues = (
                [issue for issue in repairable if issue.issue_id in addressed_issue_ids]
                if addressed_issue_ids
                else repairable
            )
            operation_signature = stable_operation_signature(plan)
            output_signature = stable_artifact_signature(output_artifact)
            validation_after = validate(output_artifact)
            modifying_operations = [
                operation
                for operation in plan.operations
                if operation.operation
                not in {"accept_warning", "accept_candidate_warning"}
            ]
            changed_count = sum(
                len(op.replacements) + len(op.additions) + len(op.removals)
                if op.operation == "revise_blueprint_components" else 1
                for op in modifying_operations
            )
            issue_patch_pair = (issue_signature, operation_signature)

            termination: TerminationReason | None = None
            error_message: str | None = None
            no_op = not modifying_operations or output_signature == input_signature
            quality_gate: RepairQualityGateResult | None = None
            if changed_count > policy.maximum_changed_operations:
                termination = TerminationReason.OPERATION_FAILED
                error_message = (
                    f"Repair plan changes {changed_count} operations; "
                    f"policy allows {policy.maximum_changed_operations}."
                )
            elif issue_patch_pair in seen_issue_patch_pairs:
                termination = (
                    TerminationReason.NO_CHANGE
                    if no_op
                    else TerminationReason.REPEATED_ISSUE_AND_PATCH
                )
            elif no_op:
                termination = TerminationReason.NO_CHANGE
            elif operation_signature in seen_operation_signatures:
                termination = TerminationReason.REPEATED_PATCH
            elif issue_signature in seen_issue_signatures:
                termination = TerminationReason.REPEATED_ISSUE_STATE
            elif output_signature in seen_artifact_signatures:
                termination = TerminationReason.OSCILLATION_DETECTED

            if termination is None and policy.enforce_quality_gate:
                quality_gate = evaluate_repair_quality_gate(
                    validation_before=validation_before,
                    validation_after=validation_after,
                    triggering_issue_ids={
                        issue.issue_id for issue in attempt_issues
                    },
                )
                if not quality_gate.passed:
                    termination = TerminationReason.QUALITY_GATE_REJECTED
                    error_message = (
                        "Repair quality gate rejected the patch: "
                        + "; ".join(quality_gate.failures)
                    )

            supported_after = _supported_issues(
                validation_after,
                policy,
                classify_issue,
            )
            if termination is None and not supported_after:
                unsupported_termination = _no_supported_repair_termination(
                    validation_after,
                    policy,
                )
                termination = (
                    unsupported_termination
                    if unsupported_termination
                    == TerminationReason.HUMAN_REVIEW_REQUIRED
                    else TerminationReason.VALIDATION_PASSED
                )
            elif termination is None and attempt_number == policy.maximum_attempts:
                termination = TerminationReason.MAX_ATTEMPTS_REACHED

            accepted_output = termination not in {
                TerminationReason.OPERATION_FAILED,
                TerminationReason.NO_CHANGE,
                TerminationReason.REPEATED_ISSUE_AND_PATCH,
                TerminationReason.REPEATED_PATCH,
                TerminationReason.REPEATED_ISSUE_STATE,
                TerminationReason.OSCILLATION_DETECTED,
                TerminationReason.QUALITY_GATE_REJECTED,
            }
            if accepted_output:
                current_artifact = output_artifact
                current_issues = validation_after
                seen_artifact_signatures.add(output_signature)
                if not _has_blocking_issues(validation_after):
                    last_validated_artifact = output_artifact
                    last_validated_issues = list(validation_after)
                for artifact_name in policy.downstream_artifacts:
                    if artifact_name not in invalidated:
                        invalidated.append(artifact_name)

            seen_issue_patch_pairs.add(issue_patch_pair)
            # A rejected candidate did not advance the accepted issue state.
            # A different corrected proposal must still be able to resolve it.
            if accepted_output:
                seen_issue_signatures.add(issue_signature)
            seen_operation_signatures.add(operation_signature)
            attempt = self._attempt(
                attempt_number=attempt_number,
                issues=attempt_issues,
                policy=policy,
                input_signature=input_signature,
                output_signature=output_signature,
                issue_signature=issue_signature,
                operation_signature=operation_signature,
                plan=plan,
                changes=proposal.changes_made,
                repair_strategy=proposal.repair_strategy,
                validation_passed=(
                    accepted_output and not _has_blocking_issues(validation_after)
                ),
                termination=termination or TerminationReason.VALIDATION_FAILED,
                no_op=no_op,
                error_message=error_message,
                attempt_root=attempt_root,
                input_artifact=input_artifact,
                output_artifact=output_artifact,
                validation_before=validation_before,
                validation_after=validation_after,
                quality_gate=quality_gate,
                trace=proposal.trace,
            )
            history.attempts.append(attempt)
            if not accepted_output and on_rejected_proposal is not None:
                before_ids = {issue.issue_id for issue in validation_before}
                new_issues = [
                    issue for issue in validation_after
                    if issue.issue_id not in before_ids
                ]
                on_rejected_proposal({
                    "message": error_message or str(termination),
                    "rejected_plan": plan.model_dump(mode="json"),
                    "accepted_artifact_signature": input_signature,
                    "rejected_artifact_signature": output_signature,
                    "new_findings": [
                        {"issue_id": issue.issue_id, "code": issue.code,
                         "message": issue.message[:1000],
                         "blocking": issue.blocking}
                        for issue in new_issues[:20]
                    ],
                    "new_findings_omitted": max(0, len(new_issues) - 20),
                })

            if termination is not None:
                if (
                    termination
                    in {
                        TerminationReason.OPERATION_FAILED,
                        TerminationReason.QUALITY_GATE_REJECTED,
                    }
                    and attempt_number < policy.maximum_attempts
                ):
                    continue
                preserve_last_validated = (
                    termination == TerminationReason.MAX_ATTEMPTS_REACHED
                    and _has_blocking_issues(validation_after)
                    and last_validated_artifact is not None
                )
                final_artifact = (
                    last_validated_artifact
                    if preserve_last_validated
                    else current_artifact
                    if accepted_output
                    else last_validated_artifact or current_artifact
                )
                final_issues = (
                    last_validated_issues if preserve_last_validated else current_issues
                )
                return RepairCoordinatorResult(
                    final_artifact=final_artifact,
                    last_validated_artifact=last_validated_artifact,
                    validation_issues=final_issues,
                    history=history,
                    termination_reason=termination,
                    downstream_artifacts_invalidated=invalidated,
                    error_message=error_message,
                )

        return RepairCoordinatorResult(
            final_artifact=current_artifact,
            last_validated_artifact=last_validated_artifact,
            validation_issues=current_issues,
            history=history,
            termination_reason=TerminationReason.MAX_ATTEMPTS_REACHED,
            downstream_artifacts_invalidated=invalidated,
        )

    def _attempt(
        self,
        *,
        attempt_number: int,
        issues: list[ValidationIssue],
        policy: RepairPolicy,
        input_signature: str,
        output_signature: str,
        issue_signature: str,
        operation_signature: str,
        plan: StructuredRepairPlan,
        changes: list[str],
        repair_strategy: RepairStrategy | None,
        validation_passed: bool,
        termination: TerminationReason,
        no_op: bool,
        error_message: str | None,
        attempt_root: Path | None,
        input_artifact: ArtifactT,
        output_artifact: ArtifactT,
        validation_before: list[ValidationIssue],
        validation_after: list[ValidationIssue],
        quality_gate: RepairQualityGateResult | None,
        trace: AgentStepTrace | None,
    ) -> RepairAttempt:
        paths = _attempt_relative_paths(policy.stage, attempt_number)
        if trace is None:
            paths.pop("repair_trace", None)
        operations = [
            operation.model_dump(mode="json") for operation in plan.operations
        ]
        changed = [
            operation
            for operation in operations
            if operation.get("operation")
            not in {"accept_warning", "accept_candidate_warning"}
        ]
        change_accepted = bool(changed) and termination not in {
            TerminationReason.OPERATION_FAILED,
            TerminationReason.NO_CHANGE,
            TerminationReason.REPEATED_ISSUE_AND_PATCH,
            TerminationReason.REPEATED_PATCH,
            TerminationReason.REPEATED_ISSUE_STATE,
            TerminationReason.OSCILLATION_DETECTED,
            TerminationReason.QUALITY_GATE_REJECTED,
        }
        triggering_issue_ids = {issue.issue_id for issue in issues}
        remaining_trigger = any(
            issue_after.issue_id in triggering_issue_ids
            or any(
                issue_after.code == issue_before.code
                and _same_issue_target(issue_before, issue_after)
                for issue_before in issues
            )
            for issue_after in validation_after
        )
        trigger_issue_resolved = bool(triggering_issue_ids) and not remaining_trigger
        attempt = RepairAttempt(
            repair_iteration=attempt_number,
            issue_ids=[issue.issue_id for issue in issues],
            issue_codes=sorted({issue.code for issue in issues}),
            repair_target=policy.repair_target,
            repair_strategy=(repair_strategy or _selected_strategy(issues, policy)),
            input_artifact_type=policy.target_artifact,
            output_artifact_type=policy.target_artifact,
            operation_signature=operation_signature,
            issue_signature=issue_signature,
            input_artifact_signature=input_signature,
            output_artifact_signature=output_signature,
            prompt_used=(trace.prompt_template_path if trace is not None else None),
            trace_reference=(
                paths["repair_trace"] if trace is not None else None
            ),
            attempt_artifact_paths=paths,
            operations_applied=operations,
            validation_passed_after_repair=validation_passed,
            termination_reason=termination,
            invalidates_downstream_artifacts=change_accepted,
            downstream_artifacts_invalidated=(
                policy.downstream_artifacts if change_accepted else []
            ),
            no_op=no_op,
            quality_gate_passed=(
                quality_gate.passed if quality_gate is not None else None
            ),
            quality_gate_failures=(
                quality_gate.failures if quality_gate is not None else []
            ),
            issue_severity_weight_before=(
                quality_gate.severity_weight_before
                if quality_gate is not None
                else None
            ),
            issue_severity_weight_after=(
                quality_gate.severity_weight_after
                if quality_gate is not None
                else None
            ),
            error_message=error_message,
            changes_made=list(changes),
            success=(
                validation_passed and termination == TerminationReason.VALIDATION_PASSED
            ),
            patch_applied=change_accepted,
            trigger_issue_resolved=trigger_issue_resolved,
            stage_completed=termination == TerminationReason.VALIDATION_PASSED,
            human_review_required=(
                any(
                    op.operation in {"accept_warning", "accept_candidate_warning"}
                    for op in (plan.operations if plan is not None else [])
                )
                or termination
                in {
                    TerminationReason.HUMAN_REVIEW_REQUIRED,
                    TerminationReason.AUTOMATIC_REPAIR_UNSUPPORTED,
                    TerminationReason.QUALITY_GATE_REJECTED,
                }
            ),
        )
        if attempt_root is not None:
            _persist_attempt(
                attempt_root=attempt_root,
                stage=policy.stage,
                attempt_number=attempt_number,
                input_artifact=input_artifact,
                validation_before=validation_before,
                plan=plan,
                output_artifact=output_artifact,
                validation_after=validation_after,
                attempt=attempt,
                trace=trace,
            )
        return attempt


def stable_artifact_signature(artifact: ArtifactModel) -> str:
    return _stable_signature(artifact.model_dump(mode="json"))


def stable_issue_signature(issues: list[ValidationIssue]) -> str:
    payload = sorted(
        (
            {
                "issue_id": issue.issue_id,
                "code": issue.code,
                "severity": issue.severity,
                "stage": issue.stage,
                "observed": issue.observed,
                "expected": issue.expected,
            }
            for issue in issues
        ),
        key=lambda item: (item["code"], item["issue_id"]),
    )
    return _stable_signature(payload)


def stable_operation_signature(plan: StructuredRepairPlan) -> str:
    return _stable_signature(
        [operation.model_dump(mode="json") for operation in plan.operations]
    )


def _stable_signature(payload: object) -> str:
    serialized = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return f"sha256:{hashlib.sha256(serialized.encode('utf-8')).hexdigest()}"


def compatible_targeted_issue_batch(
    issues: list[ValidationIssue],
) -> list[ValidationIssue]:
    """Keep the catalog E2O attachment-only contract in its own LLM task.

    Call after priority/actionability filtering and deterministic dispatch. This
    selects a provider task, not the full validation state: the coordinator must
    still revalidate every finding and keep deferred blockers for the next
    bounded iteration.
    """
    endpoint_issues = [
        issue for issue in issues
        if issue.code == "relation_path_candidate_endpoint_mismatch"
    ]
    return endpoint_issues or issues


def _supported_issues(
    issues: list[ValidationIssue],
    policy: RepairPolicy,
    classify_issue: IssueClassifier | None,
) -> list[ValidationIssue]:
    supported_codes = set(policy.supported_issue_codes)
    allowed_strategies = set(policy.allowed_strategies)
    selected = []
    for issue in issues:
        if classify_issue is not None and not classify_issue(issue):
            continue
        if issue.code not in supported_codes:
            continue
        issue_strategies = set(issue.supported_repair_strategies)
        matching = issue_strategies & allowed_strategies
        if issue_strategies and not matching:
            continue
        if (
            not policy.llm_use_allowed
            and RepairStrategy.TARGETED_LLM_PATCH in matching
            and matching == {RepairStrategy.TARGETED_LLM_PATCH}
        ):
            continue
        selected.append(issue)
    if not selected or not issues:
        return []
    priority_source = issues if policy.stage == "agent3_blueprint" else selected
    priority = min(_issue_priority(issue) for issue in priority_source)
    return sorted(
        (issue for issue in selected if _issue_priority(issue) == priority),
        key=lambda issue: (issue.code, issue.issue_id),
    )


_STRUCTURAL_BLOCKER_CODES = {
    "duplicate_event_id_expression",
    "event_source_identity_missing",
    "event_source_identity_not_separate",
    "event_source_identity_not_primary_key",
    "o2o_source_object_id_incompatible",
    "o2o_target_object_id_incompatible",
    "relation_join_path_required",
    "relation_path_candidate_unknown",
    "relation_path_candidate_endpoint_mismatch",
    "relation_path_candidate_join_mismatch",
}


def _issue_priority(issue: ValidationIssue) -> int:
    if issue.blocking and issue.code in _STRUCTURAL_BLOCKER_CODES:
        return 0
    if issue.blocking:
        return 1
    if issue.severity == "warning":
        return 2
    return 3


def _selected_strategy(
    issues: list[ValidationIssue],
    policy: RepairPolicy,
) -> RepairStrategy | None:
    allowed = list(policy.allowed_strategies)
    for strategy in allowed:
        if any(
            not issue.supported_repair_strategies
            or strategy in issue.supported_repair_strategies
            for issue in issues
        ):
            return strategy
    return allowed[0] if allowed else None


def _has_blocking_issues(issues: list[ValidationIssue]) -> bool:
    return any(issue.blocking for issue in issues)


def evaluate_repair_quality_gate(
    *,
    validation_before: list[ValidationIssue],
    validation_after: list[ValidationIssue],
    triggering_issue_ids: set[str],
) -> RepairQualityGateResult:
    """Reject patches that fail their trigger or make validated quality worse."""

    before_ids = {issue.issue_id for issue in validation_before}
    before_blocking = {
        issue.issue_id for issue in validation_before if issue.blocking
    }
    after_blocking = {issue.issue_id for issue in validation_after if issue.blocking}
    failures: list[str] = []
    triggering_issues = [
        issue
        for issue in validation_before
        if issue.issue_id in triggering_issue_ids
    ]
    remaining_triggers = {
        issue.issue_id
        for issue in validation_after
        if any(
            (
                issue.issue_id == trigger.issue_id
                or (issue.code == trigger.code and _same_issue_target(trigger, issue))
            )
            and not _coverage_progress(trigger, issue)
            for trigger in triggering_issues
        )
    }
    if remaining_triggers:
        failures.append(
            "triggering issues remain: " + ", ".join(sorted(remaining_triggers))
        )
    new_blocking = after_blocking - before_blocking
    if new_blocking:
        failures.append(
            "new blocking issues: " + ", ".join(sorted(new_blocking))
        )
    grounding_before = _schema_grounding_issue_count(validation_before)
    grounding_after = _schema_grounding_issue_count(validation_after)
    if grounding_after > grounding_before:
        failures.append(
            "schema-grounding issue count increased "
            f"from {grounding_before} to {grounding_after}"
        )
    fanout_before = _fanout_issue_count(validation_before)
    fanout_after = _fanout_issue_count(validation_after)
    if fanout_after > fanout_before:
        failures.append(
            "unexplained fan-out evidence increased "
            f"from {fanout_before} to {fanout_after}"
        )

    weight_before = _issue_severity_weight(validation_before)
    weight_after = _issue_severity_weight(validation_after)
    if weight_after > weight_before:
        failures.append(
            f"weighted issue severity increased from {weight_before} to {weight_after}"
        )
    if not triggering_issue_ids <= before_ids:
        failures.append("repair provenance references unknown triggering issues")
    return RepairQualityGateResult(
        passed=not failures,
        failures=failures,
        severity_weight_before=weight_before,
        severity_weight_after=weight_after,
    )


def _coverage_progress(before: ValidationIssue, after: ValidationIssue) -> bool:
    """Accept bounded source gain, never warning acceptance or exclusions alone."""
    if (
        before.code
        not in {
            "semantic_attribute_unaccounted",
            "semantic_relation_unaccounted",
            "semantic_event_unaccounted",
            "semantic_table_unaccounted",
            "semantic_reference_unaccounted",
        }
        or before.code != after.code
    ):
        return False
    fields = ("mapped_item_ids", "unresolved_item_ids")
    if any(
        not isinstance(i.observed.get(k), list) for i in (before, after) for k in fields
    ):
        return False
    old_mapped, new_mapped = (set(i.observed[fields[0]]) for i in (before, after))
    old_pending, new_pending = (set(i.observed[fields[1]]) for i in (before, after))
    return (
        old_mapped < new_mapped
        and new_pending < old_pending
        and bool((new_mapped - old_mapped) & (old_pending - new_pending))
    )


def _issue_severity_weight(issues: list[ValidationIssue]) -> int:
    weights = {"info": 0, "warning": 1, "error": 3, "blocking": 5}
    return sum(weights[issue.severity] for issue in issues)


def _same_issue_target(before: ValidationIssue, after: ValidationIssue) -> bool:
    # Two lifecycle findings on the same object can concern different events.
    # A newly added event's missing link is not the original event's unresolved link.
    pair_fields = ("event_type", "object_type")
    if all(isinstance(i.observed.get(k), str)
           for i in (before, after) for k in pair_fields):
        return all(before.observed[k] == after.observed[k] for k in pair_fields)
    if before.affected_mapping_ids and after.affected_mapping_ids:
        return bool(
            set(before.affected_mapping_ids) & set(after.affected_mapping_ids)
        )
    if before.affected_object_types and after.affected_object_types:
        return bool(
            set(before.affected_object_types) & set(after.affected_object_types)
        )
    if before.location is not None and after.location is not None:
        return before.location == after.location
    return before.issue_id == after.issue_id


def _schema_grounding_issue_count(issues: list[ValidationIssue]) -> int:
    markers = ("schema", "source_identity", "join_path", "path_candidate")
    return sum(any(marker in issue.code for marker in markers) for issue in issues)


def _fanout_issue_count(issues: list[ValidationIssue]) -> int:
    return sum(
        issue.code in {"mapping_excessive_fanout", "suspicious_relation_growth"}
        or (
            isinstance(issue.observed, dict)
            and issue.observed.get("repair_introduced_fanout") is True
        )
        for issue in issues
    )


def _no_supported_repair_termination(
    issues: list[ValidationIssue],
    policy: RepairPolicy,
) -> TerminationReason:
    if not issues:
        return TerminationReason.VALIDATION_PASSED
    supported_codes = set(policy.supported_issue_codes)
    requires_human_review = any(
        issue.code in supported_codes
        and RepairStrategy.HUMAN_REVIEW in issue.supported_repair_strategies
        for issue in issues
    )
    if policy.escalation_target.value == "human_review" and (
        requires_human_review
        or (
            _has_blocking_issues(issues)
            and policy.blocking_behavior == "escalate"
        )
    ):
        return TerminationReason.HUMAN_REVIEW_REQUIRED
    return TerminationReason.NO_SUPPORTED_REPAIR


def _attempt_relative_paths(stage: str, attempt_number: int) -> dict[str, str]:
    prefix = f"repair/{stage}/attempt_{attempt_number:02d}"
    paths = {
        "input_artifact": f"{prefix}/input_artifact.json",
        "validation_before": f"{prefix}/validation_before.json",
        "repair_plan": f"{prefix}/repair_plan.json",
        "output_artifact": f"{prefix}/output_artifact.json",
        "validation_after": f"{prefix}/validation_after.json",
        "attempt_metadata": f"{prefix}/attempt_metadata.json",
        "repair_trace": f"{prefix}/repair_trace.json",
    }
    if stage == "post_sql":
        paths.update(
            {
                "sql_generation_result": (
                    f"{prefix}/sql_generation_result.json"
                ),
                "sql_execution_results": (
                    f"{prefix}/sql_execution_results.json"
                ),
                "materialized_rows": f"{prefix}/materialized_rows.sqlite",
                "validation_report": f"{prefix}/validation_report.json",
                "route_decision": f"{prefix}/route_decision.json",
                "acceptance_result": f"{prefix}/acceptance_result.json",
            }
        )
    return paths


def _persist_attempt(
    *,
    attempt_root: Path,
    stage: str,
    attempt_number: int,
    input_artifact: ArtifactModel,
    validation_before: list[ValidationIssue],
    plan: StructuredRepairPlan,
    output_artifact: ArtifactModel,
    validation_after: list[ValidationIssue],
    attempt: RepairAttempt,
    trace: AgentStepTrace | None,
) -> None:
    attempt_dir = attempt_root / stage / f"attempt_{attempt_number:02d}"
    attempt_dir.mkdir(parents=True, exist_ok=True)
    input_artifact.to_json_file(attempt_dir / "input_artifact.json")
    RepairValidationSnapshot(
        stage=stage,
        issues=validation_before,
        has_blocking_issues=_has_blocking_issues(validation_before),
    ).to_json_file(attempt_dir / "validation_before.json")
    plan.to_json_file(attempt_dir / "repair_plan.json")
    output_artifact.to_json_file(attempt_dir / "output_artifact.json")
    RepairValidationSnapshot(
        stage=stage,
        issues=validation_after,
        has_blocking_issues=_has_blocking_issues(validation_after),
    ).to_json_file(attempt_dir / "validation_after.json")
    attempt.to_json_file(attempt_dir / "attempt_metadata.json")
    if trace is not None:
        trace.to_json_file(attempt_dir / "repair_trace.json")
