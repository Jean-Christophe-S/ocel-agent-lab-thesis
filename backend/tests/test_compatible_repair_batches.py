"""Compatible targeted tasks retain full validation and the existing budget."""

import json

import pytest
from test_catalog_e2o_path_repair import _case

from app.domain.models import (
    NormalizeO2OEndpointsOperation,
    ObjectObjectMapping,
    RepairPlan,
    RepairPolicy,
    RepairStrategy,
    TerminationReason,
)
from app.llm.providers import MockProvider
from app.validation.hybrid_blueprint_repair import (
    validate_and_apply_hybrid_blueprint_plan,
)
from app.validation.repair_coordinator import (
    RepairCoordinator,
    RepairProposal,
    compatible_targeted_issue_batch,
)
from app.validation.schema_evidence import build_schema_evidence_catalog
from app.validation.validators import BlueprintConsistencyValidator
from app.workflow.runner import WorkflowRunner

E2O_CODE = "relation_path_candidate_endpoint_mismatch"
O2O_CODE = "o2o_target_object_id_incompatible"


def _mixed_case():
    schema, selection, blueprint, _, attachment = _case()
    # Avoid unrelated deterministic qualifier work in this dispatch regression.
    for mapping in blueprint.event_to_object_mappings:
        mapping.qualifier_kind = "object_role"
        mapping.role_namespace_version = "1.0"
        mapping.role_key = mapping.qualifier
        mapping.qualifier_description = "An existing authored object role."
    blueprint.object_to_object_mappings.append(
        ObjectObjectMapping(
            source_object_type="Entity",
            target_object_type="Record",
            source_object_id_expression="x2.k2",
            target_object_id_expression="x2.k2",
            qualifier="part_of",
            predicate_namespace_version="1.0",
            relation_type="part_of",
            inverse_relation_type="contains",
            canonical_direction="inverse",
            relation_description="An existing authored relationship.",
        )
    )
    path = next(
        candidate
        for candidate in build_schema_evidence_catalog(schema).paths_between("x2", "x0")
        if len(candidate.steps) == 1
        and candidate.steps[0].condition == "x2.a0 = x0.k0"
    )
    normalization = NormalizeO2OEndpointsOperation(
        operation="normalize_o2o_endpoints",
        source_object_type="Entity",
        target_object_type="Record",
        source_object_id_expression="x2.k2",
        target_object_id_expression="x2.a0",
        path_candidate_id=path.evidence_id,
        reason="Use this exact declared FK, not the unrelated source primary key.",
    )
    return schema, selection, blueprint, attachment.operations[0], normalization


def _validate(case, blueprint):
    return BlueprintConsistencyValidator().validate(case[0], blueprint, case[1])


def _plan(issues, attachment, normalization):
    return RepairPlan(
        target_artifact="extraction_blueprint",
        reason="Correct only the supplied source-grounded endpoint finding(s).",
        triggering_issue_ids=[issue.issue_id for issue in issues],
        operations=[
            attachment if issue.code == E2O_CODE else normalization
            for issue in issues
        ],
    )


def _policy(attempts):
    return RepairPolicy(
        stage="agent3_blueprint",
        target_artifact="extraction_blueprint",
        repair_target="agent3_blueprint",
        supported_issue_codes=[E2O_CODE, O2O_CODE],
        allowed_strategies=[RepairStrategy.TARGETED_LLM_PATCH],
        maximum_attempts=attempts,
        maximum_changed_operations=1,
        blocking_behavior="escalate",
        llm_use_allowed=True,
        enforce_quality_gate=True,
        downstream_artifacts=["sql_generation_result"],
    )


def test_mixed_plan_is_rejected_but_separate_known_blockers_use_two_attempts(tmp_path):
    case = _mixed_case()
    schema, selection, original, attachment, normalization = case
    before = original.model_dump()
    initial = _validate(case, original)
    blocking = [issue for issue in initial if issue.blocking]
    assert {issue.code for issue in blocking} == {E2O_CODE, O2O_CODE}
    with pytest.raises(ValueError, match="permits only catalog path attachment"):
        validate_and_apply_hybrid_blueprint_plan(
            schema, selection, original, blocking,
            _plan(blocking, attachment, normalization),
        )
    calls = []

    def produce(blueprint, issues, attempt):
        batch = compatible_targeted_issue_batch(issues)
        calls.append((attempt, [issue.code for issue in batch]))
        plan = _plan(batch, attachment, normalization)
        application = validate_and_apply_hybrid_blueprint_plan(
            schema, selection, blueprint, batch, plan
        )
        return RepairProposal(
            repair_plan=plan,
            output_artifact=application.repaired_blueprint,
            changes_made=application.changes_made,
            addressed_issue_ids=plan.triggering_issue_ids,
            repair_strategy=RepairStrategy.TARGETED_LLM_PATCH,
        )

    result = RepairCoordinator().run(
        initial_artifact=original,
        initial_issues=initial,
        policy=_policy(2),
        produce_repair=produce,
        validate=lambda bp: _validate(case, bp),
        attempt_root=tmp_path / "repair",
    )
    assert calls == [(1, [E2O_CODE]), (2, [O2O_CODE])]
    assert result.termination_reason == TerminationReason.VALIDATION_PASSED
    assert not any(issue.blocking for issue in result.validation_issues)
    assert all(attempt.patch_applied for attempt in result.history.attempts)
    assert all(attempt.quality_gate_passed for attempt in result.history.attempts)
    assert original.model_dump() == before
    # Partial repair is not reported as successful completion of the stage.
    first, second = result.history.attempts
    assert first.trigger_issue_resolved and not first.stage_completed
    assert not first.validation_passed_after_repair and not first.success
    assert second.stage_completed and second.success
    first_after = json.loads(
        (tmp_path / "repair/agent3_blueprint/attempt_01/validation_after.json")
        .read_text()
    )
    assert first_after["has_blocking_issues"]
    assert any(i["code"] == O2O_CODE for i in first_after["issues"])
    second_before = json.loads(
        (tmp_path / "repair/agent3_blueprint/attempt_02/validation_before.json")
        .read_text()
    )
    assert second_before == first_after
    for key in before.keys() - {"join_paths", "event_to_object_mappings",
                                "object_to_object_mappings"}:
        assert result.final_artifact.model_dump()[key] == before[key]


@pytest.mark.parametrize("attempts", [0, 1, 2])
def test_real_runner_targets_compatible_tasks_without_extending_budget(
    tmp_path, attempts,
):
    case = _mixed_case()
    schema, selection, original, attachment, normalization = case
    provider = MockProvider(response="must-not-be-requested")
    runner = WorkflowRunner(output_root=tmp_path / "runs", llm_provider=provider)
    calls = []

    def propose(_schema, _selection, _blueprint, issues):
        calls.append([issue.code for issue in issues])
        return _plan(issues, attachment, normalization)

    runner.validation_repair_agent.run_hybrid_blueprint_repair = propose
    result = runner._run_agent_3_blueprint_repair_loop(
        schema_context=schema,
        process_selection=selection,
        extraction_blueprint=original,
        validation_issues=_validate(case, original),
        max_repair_attempts=attempts,
        blueprint_repair_strategy="hybrid",
        agent_traces=[],
        run_dir=tmp_path / "run",
    )
    assert calls == [[E2O_CODE], [O2O_CODE]][:attempts]
    assert len(result.history.attempts) == attempts
    remaining = {issue.code for issue in result.validation_issues if issue.blocking}
    assert remaining == ({E2O_CODE, O2O_CODE} if attempts == 0
                         else {O2O_CODE} if attempts == 1 else set())
    if attempts < 2:
        assert result.termination_reason == TerminationReason.MAX_ATTEMPTS_REACHED
    assert provider.requests == []


def test_real_runner_keeps_deterministic_repair_ahead_of_targeted_partition(tmp_path):
    case = _mixed_case()
    schema, selection, original, attachment, normalization = case
    original.event_mappings[0].event_source_key_expression = "x0.k0, x0.t0"
    provider = MockProvider(response="must-not-be-requested")
    runner = WorkflowRunner(output_root=tmp_path / "runs", llm_provider=provider)
    deterministic = runner.validation_repair_agent.run_blueprint_repair
    calls = []

    def deterministic_spy(_schema, blueprint, issues, **kwargs):
        calls.append(("deterministic", [issue.code for issue in issues]))
        return deterministic(_schema, blueprint, issues, **kwargs)

    def propose(_schema, _selection, _blueprint, issues):
        calls.append(("targeted", [issue.code for issue in issues]))
        return _plan(issues, attachment, normalization)

    runner.validation_repair_agent.run_blueprint_repair = deterministic_spy
    runner.validation_repair_agent.run_hybrid_blueprint_repair = propose
    result = runner._run_agent_3_blueprint_repair_loop(
        schema_context=schema,
        process_selection=selection,
        extraction_blueprint=original,
        validation_issues=_validate(case, original),
        max_repair_attempts=3,
        blueprint_repair_strategy="hybrid",
        agent_traces=[],
        run_dir=tmp_path / "run",
    )
    assert calls == [
        ("deterministic", ["event_source_identity_not_primary_key"]),
        ("targeted", [E2O_CODE]),
        ("targeted", [O2O_CODE]),
    ]
    assert not any(issue.blocking for issue in result.validation_issues)
    assert len(result.history.attempts) == 3
    assert provider.requests == []


def test_unrepairable_known_blocker_remains_review_only_after_both_batches():
    case = _mixed_case()
    schema, selection, original, attachment, normalization = case
    original.event_mappings[0].timestamp_expression = "x0.invented"
    initial = _validate(case, original)
    unrepairable = {issue.issue_id for issue in initial if issue.blocking
                    and issue.code not in {E2O_CODE, O2O_CODE}}
    assert unrepairable

    def produce(blueprint, issues, _attempt):
        batch = compatible_targeted_issue_batch(issues)
        plan = _plan(batch, attachment, normalization)
        repaired = validate_and_apply_hybrid_blueprint_plan(
            schema, selection, blueprint, batch, plan
        )
        return RepairProposal(
            repair_plan=plan,
            output_artifact=repaired.repaired_blueprint,
            changes_made=repaired.changes_made,
            addressed_issue_ids=plan.triggering_issue_ids,
        )

    result = RepairCoordinator().run(
        initial_artifact=original,
        initial_issues=initial,
        policy=_policy(3),
        produce_repair=produce,
        validate=lambda bp: _validate(case, bp),
    )
    assert result.termination_reason == TerminationReason.HUMAN_REVIEW_REQUIRED
    assert len(result.history.attempts) == 2
    assert {issue.issue_id for issue in result.validation_issues if issue.blocking} == (
        unrepairable
    )
    assert result.last_validated_artifact is None
    assert not result.history.attempts[-1].stage_completed
    assert not result.history.attempts[-1].validation_passed_after_repair


def test_partial_batch_cannot_admit_a_new_unknown_blocker(tmp_path):
    case = _mixed_case()
    schema, selection, original, attachment, normalization = case

    def produce(blueprint, issues, _attempt):
        batch = compatible_targeted_issue_batch(issues)
        plan = _plan(batch, attachment, normalization)
        repaired = validate_and_apply_hybrid_blueprint_plan(
            schema, selection, blueprint, batch, plan
        ).repaired_blueprint
        # Simulate a producer defect after an otherwise valid targeted patch.
        repaired.event_mappings[0].timestamp_expression = "x0.invented"
        return RepairProposal(
            repair_plan=plan,
            output_artifact=repaired,
            changes_made=["An endpoint correction with an unsafe side effect."],
            addressed_issue_ids=plan.triggering_issue_ids,
        )

    result = RepairCoordinator().run(
        initial_artifact=original,
        initial_issues=_validate(case, original),
        policy=_policy(1),
        produce_repair=produce,
        validate=lambda bp: _validate(case, bp),
        attempt_root=tmp_path / "repair",
    )
    assert result.termination_reason == TerminationReason.QUALITY_GATE_REJECTED
    assert result.final_artifact == original
    assert {issue.code for issue in result.validation_issues if issue.blocking} == {
        E2O_CODE, O2O_CODE,
    }
    attempt = result.history.attempts[0]
    assert not attempt.patch_applied and not attempt.quality_gate_passed
    assert any("new blocking" in failure.lower()
               for failure in attempt.quality_gate_failures)


def test_batch_selection_does_not_drop_other_tasks_or_mutate_findings():
    case = _mixed_case()
    issues = [issue for issue in _validate(case, case[2]) if issue.blocking]
    before = [issue.model_dump() for issue in issues]
    endpoint = next(issue for issue in issues if issue.code == E2O_CODE)
    other = next(issue for issue in issues if issue.code == O2O_CODE)
    second_endpoint = endpoint.model_copy(update={"issue_id": "second-endpoint"})
    assert compatible_targeted_issue_batch([other]) == [other]
    assert compatible_targeted_issue_batch([]) == []
    assert compatible_targeted_issue_batch([other, endpoint, second_endpoint]) == [
        endpoint, second_endpoint,
    ]
    assert [issue.model_dump() for issue in issues] == before
