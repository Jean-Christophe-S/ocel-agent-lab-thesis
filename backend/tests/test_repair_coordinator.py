from pathlib import Path

from app.domain.models import (
    AddAssumptionOperation,
    ExtractionBlueprint,
    RepairPlan,
    RepairPolicy,
    TerminationReason,
    ValidationIssue,
)
from app.validation import RepairCoordinator, RepairProductionError, RepairProposal


def test_successful_one_attempt_repair_persists_versioned_artifacts(
    tmp_path: Path,
) -> None:
    original = _blueprint()
    repaired = _blueprint("repair-applied")
    coordinator = RepairCoordinator[ExtractionBlueprint]()

    result = coordinator.run(
        initial_artifact=original,
        initial_issues=[_issue()],
        policy=_policy(maximum_attempts=2),
        produce_repair=lambda _artifact, issues, _attempt: RepairProposal(
            repair_plan=_plan("repair-applied"),
            output_artifact=repaired,
            changes_made=["Added one documented assumption."],
            addressed_issue_ids=[issues[0].issue_id],
        ),
        validate=lambda _artifact: [],
        attempt_root=tmp_path / "repair",
    )

    assert result.final_artifact == repaired
    assert result.termination_reason == TerminationReason.VALIDATION_PASSED
    assert result.downstream_artifacts_invalidated == ["sql_generation_result"]
    attempt = result.history.attempts[0]
    assert attempt.success is True
    assert attempt.patch_applied is True
    assert attempt.trigger_issue_resolved is True
    assert attempt.stage_completed is True
    assert attempt.human_review_required is False
    assert attempt.issue_signature is not None
    assert attempt.input_artifact_signature != attempt.output_artifact_signature
    assert attempt.downstream_artifacts_invalidated == ["sql_generation_result"]
    attempt_dir = tmp_path / "repair" / "agent3_blueprint" / "attempt_01"
    assert {path.name for path in attempt_dir.iterdir()} == {
        "input_artifact.json",
        "validation_before.json",
        "repair_plan.json",
        "output_artifact.json",
        "validation_after.json",
        "attempt_metadata.json",
    }
    assert attempt.attempt_artifact_paths["repair_plan"] == (
        "repair/agent3_blueprint/attempt_01/repair_plan.json"
    )


def test_no_repairable_issue_returns_without_attempt() -> None:
    original = _blueprint()

    result = RepairCoordinator[ExtractionBlueprint]().run(
        initial_artifact=original,
        initial_issues=[_issue(code="unsupported")],
        policy=_policy(),
        produce_repair=_unexpected_producer,
        validate=lambda _artifact: [],
    )

    assert result.final_artifact == original
    assert result.history.attempts == []
    assert result.termination_reason == TerminationReason.NO_SUPPORTED_REPAIR


def test_empty_repair_plan_is_a_no_op() -> None:
    original = _blueprint()

    result = RepairCoordinator[ExtractionBlueprint]().run(
        initial_artifact=original,
        initial_issues=[_issue()],
        policy=_policy(),
        produce_repair=lambda _artifact, _issues, _attempt: RepairProposal(
            repair_plan=RepairPlan(
                target_artifact="extraction_blueprint",
                reason="Nothing safe to change.",
            ),
            output_artifact=_blueprint("unjustified-change"),
            changes_made=[],
        ),
        validate=lambda _artifact: [],
    )

    assert result.final_artifact == original
    assert result.termination_reason == TerminationReason.NO_CHANGE
    assert result.history.attempts[0].no_op is True
    assert len(result.history.attempts) == 1


def test_unchanged_artifact_is_a_no_op_even_with_operations() -> None:
    original = _blueprint()

    result = RepairCoordinator[ExtractionBlueprint]().run(
        initial_artifact=original,
        initial_issues=[_issue()],
        policy=_policy(),
        produce_repair=lambda _artifact, _issues, _attempt: RepairProposal(
            repair_plan=_plan("declared-but-not-applied"),
            output_artifact=original,
            changes_made=[],
        ),
        validate=lambda _artifact: [],
    )

    assert result.termination_reason == TerminationReason.NO_CHANGE
    assert result.history.attempts[0].no_op is True
    assert len(result.history.attempts) == 1


def test_repeated_identical_patch_terminates() -> None:
    def producer(
        _artifact: ExtractionBlueprint,
        _issues: list[ValidationIssue],
        attempt: int,
    ) -> RepairProposal[ExtractionBlueprint]:
        return RepairProposal(
            repair_plan=_plan("same-patch"),
            output_artifact=_blueprint(f"output-{attempt}"),
            changes_made=[f"attempt {attempt}"],
        )

    result = RepairCoordinator[ExtractionBlueprint]().run(
        initial_artifact=_blueprint(),
        initial_issues=[_issue(observed=0)],
        policy=_policy(maximum_attempts=3),
        produce_repair=producer,
        validate=lambda artifact: [
            _issue(observed=len(artifact.assumptions))
        ],
    )

    assert result.termination_reason == TerminationReason.REPEATED_PATCH
    assert len(result.history.attempts) == 2


def test_repeated_identical_issue_state_terminates() -> None:
    def producer(
        _artifact: ExtractionBlueprint,
        _issues: list[ValidationIssue],
        attempt: int,
    ) -> RepairProposal[ExtractionBlueprint]:
        return RepairProposal(
            repair_plan=_plan(f"patch-{attempt}"),
            output_artifact=_blueprint(f"output-{attempt}"),
            changes_made=[f"attempt {attempt}"],
        )

    result = RepairCoordinator[ExtractionBlueprint]().run(
        initial_artifact=_blueprint(),
        initial_issues=[_issue(observed="unchanged")],
        policy=_policy(maximum_attempts=3),
        produce_repair=producer,
        validate=lambda _artifact: [_issue(observed="unchanged")],
    )

    assert result.termination_reason == TerminationReason.REPEATED_ISSUE_STATE
    assert len(result.history.attempts) == 2


def test_maximum_attempts_terminates_bounded_loop() -> None:
    result = RepairCoordinator[ExtractionBlueprint]().run(
        initial_artifact=_blueprint(),
        initial_issues=[_issue()],
        policy=_policy(maximum_attempts=1),
        produce_repair=lambda _artifact, _issues, _attempt: RepairProposal(
            repair_plan=_plan("partial"),
            output_artifact=_blueprint("partial"),
            changes_made=["partial"],
        ),
        validate=lambda _artifact: [_issue(observed="still-present")],
    )

    assert result.termination_reason == TerminationReason.MAX_ATTEMPTS_REACHED
    assert len(result.history.attempts) == 1
    assert result.history.attempts[0].patch_applied is True
    assert result.history.attempts[0].trigger_issue_resolved is False
    assert result.history.attempts[0].stage_completed is False


def test_oscillation_returns_last_validated_artifact() -> None:
    original = _blueprint()

    def producer(
        _artifact: ExtractionBlueprint,
        _issues: list[ValidationIssue],
        attempt: int,
    ) -> RepairProposal[ExtractionBlueprint]:
        return RepairProposal(
            repair_plan=_plan(f"patch-{attempt}"),
            output_artifact=_blueprint("middle") if attempt == 1 else original,
            changes_made=[f"attempt {attempt}"],
        )

    result = RepairCoordinator[ExtractionBlueprint]().run(
        initial_artifact=original,
        initial_issues=[_issue(observed=0)],
        policy=_policy(maximum_attempts=3),
        produce_repair=producer,
        validate=lambda artifact: [
            _issue(observed=1 if artifact.assumptions else 2)
        ],
    )

    assert result.termination_reason == TerminationReason.OSCILLATION_DETECTED
    assert result.final_artifact == _blueprint("middle")


def test_exception_before_plan_does_not_count_as_repair_attempt() -> None:
    def failing_producer(
        _artifact: ExtractionBlueprint,
        _issues: list[ValidationIssue],
        _attempt: int,
    ) -> RepairProposal[ExtractionBlueprint]:
        raise RuntimeError("planned repair failed")

    result = RepairCoordinator[ExtractionBlueprint]().run(
        initial_artifact=_blueprint(),
        initial_issues=[_issue()],
        policy=_policy(),
        produce_repair=failing_producer,
        validate=lambda _artifact: [],
    )

    assert result.termination_reason == TerminationReason.OPERATION_FAILED
    assert result.error_message == "planned repair failed"
    assert result.history.attempts == []


def test_failure_after_plan_counts_as_repair_attempt() -> None:
    plan = _plan("produced-but-rejected")

    def rejected_producer(
        artifact: ExtractionBlueprint,
        _issues: list[ValidationIssue],
        _attempt: int,
    ) -> RepairProposal[ExtractionBlueprint]:
        raise RepairProductionError(
            "deterministic application rejected the plan",
            repair_plan=plan,
            output_artifact=artifact,
        )

    result = RepairCoordinator[ExtractionBlueprint]().run(
        initial_artifact=_blueprint(),
        initial_issues=[_issue()],
        policy=_policy(maximum_attempts=1),
        produce_repair=rejected_producer,
        validate=lambda _artifact: [],
    )

    assert result.termination_reason == TerminationReason.OPERATION_FAILED
    assert len(result.history.attempts) == 1
    assert result.history.attempts[0].operations_applied
    assert result.history.attempts[0].error_message == (
        "deterministic application rejected the plan"
    )


def test_last_valid_artifact_is_retained_after_blocking_failed_repair() -> None:
    original = _blueprint()
    blocking_issue = _issue(observed="worse").model_copy(
        update={"severity": "blocking", "blocking": True}
    )

    result = RepairCoordinator[ExtractionBlueprint]().run(
        initial_artifact=original,
        initial_issues=[_issue()],
        policy=_policy(maximum_attempts=1),
        produce_repair=lambda _artifact, _issues, _attempt: RepairProposal(
            repair_plan=_plan("unsafe"),
            output_artifact=_blueprint("unsafe"),
            changes_made=["unsafe"],
        ),
        validate=lambda _artifact: [blocking_issue],
    )

    assert result.termination_reason == TerminationReason.MAX_ATTEMPTS_REACHED
    assert result.last_validated_artifact == original
    assert result.final_artifact == original


def test_zero_attempt_budget_does_not_call_producer() -> None:
    result = RepairCoordinator[ExtractionBlueprint]().run(
        initial_artifact=_blueprint(),
        initial_issues=[_issue()],
        policy=_policy(maximum_attempts=0),
        produce_repair=_unexpected_producer,
        validate=lambda _artifact: [],
    )

    assert result.termination_reason == TerminationReason.MAX_ATTEMPTS_REACHED
    assert result.history.attempts == []


def _policy(maximum_attempts: int = 2) -> RepairPolicy:
    return RepairPolicy(
        stage="agent3_blueprint",
        target_artifact="extraction_blueprint",
        repair_target="agent3_blueprint",
        supported_issue_codes=["repairable"],
        allowed_strategies=["deterministic_patch"],
        maximum_attempts=maximum_attempts,
        maximum_changed_operations=2,
        downstream_artifacts=["sql_generation_result"],
    )


def _issue(
    *,
    code: str = "repairable",
    observed: object = None,
) -> ValidationIssue:
    return ValidationIssue(
        issue_id=f"issue-{code}",
        category="blueprint_consistency_validation",
        severity="warning",
        stage="agent3_blueprint",
        code=code,
        message="Synthetic coordinator test issue.",
        affected_artifact="extraction_blueprint",
        suggested_repair_target="agent3_blueprint",
        supported_repair_strategies=["deterministic_patch"],
        observed={"state": observed},
        blocking=False,
    )


def _plan(assumption: str) -> RepairPlan:
    return RepairPlan(
        target_artifact="extraction_blueprint",
        reason="Synthetic coordinator test patch.",
        operations=[
            AddAssumptionOperation(
                operation="add_assumption",
                assumption=assumption,
                reason="Exercise bounded coordinator behavior.",
            )
        ],
    )


def _blueprint(assumption: str | None = None) -> ExtractionBlueprint:
    return ExtractionBlueprint(
        target_process="Coordinator test",
        extraction_scope="Minimal typed artifact for coordinator guardrails.",
        object_mappings=[],
        event_mappings=[],
        event_to_object_mappings=[],
        object_to_object_mappings=[],
        attribute_mappings=[],
        join_paths=[],
        filters=[],
        assumptions=[assumption] if assumption else [],
        uncertainties=[],
    )


def _unexpected_producer(
    _artifact: ExtractionBlueprint,
    _issues: list[ValidationIssue],
    _attempt: int,
) -> RepairProposal[ExtractionBlueprint]:
    raise AssertionError("repair producer must not be called")


def test_quality_rejection_reports_new_findings_and_allows_corrected_patch():
    feedback = []
    original = _blueprint()
    bad = _blueprint("bad")
    good = _blueprint("corrected")
    regression = _issue(code="new_regression", observed="bad")
    regression = regression.model_copy(update={"issue_id": "regression"})

    def produce(artifact, issues, attempt):
        assert artifact == original  # rejected draft was never accepted
        if attempt == 2:
            assert len(feedback) == 1
            assert feedback[0]["new_findings"][0]["code"] == "new_regression"
            assert feedback[0]["rejected_plan"] == _plan("bad").model_dump(mode="json")
        return RepairProposal(
            repair_plan=_plan("bad" if attempt == 1 else "corrected"),
            output_artifact=bad if attempt == 1 else good,
            changes_made=["bounded proposed correction"],
            addressed_issue_ids=[issues[0].issue_id],
        )

    result = RepairCoordinator[ExtractionBlueprint]().run(
        initial_artifact=original, initial_issues=[_issue()],
        policy=_policy(maximum_attempts=2).model_copy(
            update={"enforce_quality_gate": True}
        ), produce_repair=produce,
        validate=lambda artifact: [_issue(), regression] if artifact == bad else [],
        on_rejected_proposal=feedback.append,
    )
    assert result.history.attempts[0].patch_applied is False
    assert result.history.attempts[0].termination_reason == "quality_gate_rejected"
    assert result.history.attempts[1].patch_applied is True
    assert result.final_artifact == good
    assert result.termination_reason == "validation_passed"
