import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.agents import SQLGenerationAgent
from app.costs import summarize_trace_costs
from app.domain.models import (
    AddAssumptionOperation,
    AgentStepTrace,
    ColumnInfo,
    ExtractionBlueprint,
    ForeignKeyInfo,
    InferredRelationEvidence,
    JoinPath,
    JoinStep,
    NormalizeO2OEndpointsOperation,
    ObjectMapping,
    ObjectObjectMapping,
    ProcessCandidate,
    ProcessSelection,
    RepairHistory,
    RepairPlan,
    RepairPolicy,
    SchemaContext,
    TableInfo,
    TerminationReason,
    ValidationIssue,
)
from app.validation import (
    RepairCoordinator,
    RepairProductionError,
    RepairProposal,
    apply_blueprint_repair_plan,
    blueprint_repair_decision,
    build_schema_evidence_catalog,
    deterministic_evidence_guided_repair_plan,
    validate_and_apply_hybrid_blueprint_plan,
)
from app.validation.validators import BlueprintConsistencyValidator
from app.workflow.runner import WorkflowRunner, _blueprint_repair_failure_details


def test_four_o2o_blockers_are_normalized_before_eight_warnings() -> None:
    schema = _four_direct_fk_schema()
    blueprint = _four_invalid_direct_fk_blueprint()
    validator = BlueprintConsistencyValidator()
    issues = validator.validate(schema, blueprint)
    endpoint_issues = [
        issue
        for issue in issues
        if issue.code
        in {
            "o2o_source_object_id_incompatible",
            "o2o_target_object_id_incompatible",
            "relation_join_path_required",
        }
    ]

    assert len(endpoint_issues) == 8
    assert {
        mapping_id
        for issue in endpoint_issues
        for mapping_id in issue.affected_mapping_ids
    } == {
        f"o2o:Child{suffix}:Parent" for suffix in "ABCD"
    }
    plan = deterministic_evidence_guided_repair_plan(
        schema,
        blueprint,
        endpoint_issues,
    )
    repaired, _changes = apply_blueprint_repair_plan(blueprint, plan)

    assert len(plan.operations) == 4
    assert {operation.operation for operation in plan.operations} == {
        "normalize_o2o_endpoints"
    }
    for suffix, relation in zip(
        "ABCD",
        repaired.object_to_object_mappings,
        strict=True,
    ):
        table = f"child_{suffix.casefold()}"
        assert relation.source_object_id_expression == f"{table}.child_id"
        assert relation.target_object_id_expression == f"{table}.parent_id"
        assert relation.join_path is None
        assert relation.path_candidate_id is not None
    remaining = validator.validate(schema, repaired)
    assert not {
        "o2o_source_object_id_incompatible",
        "o2o_target_object_id_incompatible",
        "relation_join_path_required",
    } & {issue.code for issue in remaining}

    sql_result = SQLGenerationAgent().run(schema, repaired)
    o2o_sql = next(
        statement.sql
        for statement in sql_result.extraction_plan.statements
        if statement.intermediate_table == "object_object_relations"
    )
    assert "child_a.child_id" in o2o_sql
    assert "child_a.parent_id" in o2o_sql
    assert SQLGenerationAgent().agent_name == "agent_4_sql_generation"


def test_coordinator_prioritizes_blockers_then_warnings() -> None:
    initial = _empty_blueprint()
    blockers = [
        _issue(
            issue_id=f"blocker-{index}",
            code="relation_join_path_required",
            blocking=True,
        )
        for index in range(4)
    ]
    warnings = [
        _issue(
            issue_id=f"warning-{index}",
            code="context_object_low_e2o",
        )
        for index in range(8)
    ]
    selected_codes: list[list[str]] = []

    def produce(
        artifact: ExtractionBlueprint,
        issues: list[ValidationIssue],
        attempt: int,
    ) -> RepairProposal[ExtractionBlueprint]:
        selected_codes.append([issue.code for issue in issues])
        assumption = f"attempt-{attempt}"
        return RepairProposal(
            repair_plan=_assumption_plan(assumption, issues),
            output_artifact=artifact.model_copy(
                update={"assumptions": [*artifact.assumptions, assumption]}
            ),
            changes_made=[assumption],
            addressed_issue_ids=[issue.issue_id for issue in issues],
        )

    def validate(artifact: ExtractionBlueprint) -> list[ValidationIssue]:
        return warnings if len(artifact.assumptions) == 1 else []

    result = RepairCoordinator[ExtractionBlueprint]().run(
        initial_artifact=initial,
        initial_issues=[*warnings, *blockers],
        policy=RepairPolicy(
            stage="agent3_blueprint",
            target_artifact="extraction_blueprint",
            repair_target="agent3_blueprint",
            supported_issue_codes=[
                "relation_join_path_required",
                "context_object_low_e2o",
            ],
            allowed_strategies=["deterministic_patch"],
            maximum_attempts=2,
        ),
        produce_repair=produce,
        validate=validate,
    )

    assert result.termination_reason == TerminationReason.VALIDATION_PASSED
    assert selected_codes == [
        ["relation_join_path_required"] * 4,
        ["context_object_low_e2o"] * 8,
    ]


def test_warning_is_not_attempted_while_unsupported_blocker_remains() -> None:
    blocker = _issue(
        issue_id="unsupported-blocker",
        code="unsupported_structural_problem",
        blocking=True,
    )
    warning = _issue(
        issue_id="supported-warning",
        code="context_object_low_e2o",
    )

    result = RepairCoordinator[ExtractionBlueprint]().run(
        initial_artifact=_empty_blueprint(),
        initial_issues=[warning, blocker],
        policy=RepairPolicy(
            stage="agent3_blueprint",
            target_artifact="extraction_blueprint",
            repair_target="agent3_blueprint",
            supported_issue_codes=[warning.code],
            allowed_strategies=["deterministic_patch"],
            maximum_attempts=2,
            blocking_behavior="escalate",
            escalation_target="human_review",
        ),
        produce_repair=lambda *_args: (_ for _ in ()).throw(
            AssertionError("warning must wait behind the blocking issue")
        ),
        validate=lambda _artifact: [warning, blocker],
    )

    assert result.termination_reason == TerminationReason.HUMAN_REVIEW_REQUIRED
    assert result.history.attempts == []


def test_cross_table_normalization_reuses_exact_catalog_join() -> None:
    schema, blueprint, existing = _cross_table_fixture()
    issues = BlueprintConsistencyValidator().validate(schema, blueprint)
    selected = [
        issue for issue in issues if issue.code == "relation_join_path_required"
    ]

    plan = deterministic_evidence_guided_repair_plan(schema, blueprint, selected)
    repaired, _changes = apply_blueprint_repair_plan(blueprint, plan)
    operation = plan.operations[0]

    assert operation.operation == "normalize_o2o_endpoints"
    assert operation.join_path == existing
    assert operation.path_candidate_id is not None
    assert repaired.join_paths == [existing]
    assert repaired.object_to_object_mappings[0].join_path == existing.name


def test_safe_inferred_path_repairs_incompatible_target_deterministically() -> None:
    schema, blueprint = _inferred_cross_table_fixture()
    blueprint.object_to_object_mappings[
        0
    ].target_object_id_expression = "engineering_execution.execution_id"
    issues = BlueprintConsistencyValidator().validate(schema, blueprint)
    target_issue = next(
        issue for issue in issues if issue.code == "o2o_target_object_id_incompatible"
    )

    decision = blueprint_repair_decision(
        target_issue,
        schema_context=schema,
        blueprint=blueprint,
    )
    plan = deterministic_evidence_guided_repair_plan(
        schema,
        blueprint,
        [target_issue],
    )
    repaired, _changes = apply_blueprint_repair_plan(blueprint, plan)
    operation = plan.operations[0]

    assert decision.strategy == "deterministic_patch"
    assert operation.operation == "normalize_o2o_endpoints"
    assert operation.path_candidate_id is not None
    assert operation.join_path is None
    assert operation.target_object_id_expression == ("engineering_execution.job_ref")
    assert repaired.object_to_object_mappings[0].join_path is None
    remaining_codes = {
        issue.code
        for issue in BlueprintConsistencyValidator().validate(schema, repaired)
    }
    assert (
        not {
            "o2o_target_object_id_incompatible",
            "relation_join_path_required",
            "relation_path_candidate_missing",
        }
        & remaining_codes
    )


def test_safe_inferred_endpoint_needs_no_repair_or_extra_join() -> None:
    schema, blueprint = _inferred_cross_table_fixture()
    original_schema = schema.model_dump()
    original_blueprint = blueprint.model_dump()
    issues = BlueprintConsistencyValidator().validate(schema, blueprint)

    assert not any(
        issue.code == "o2o_target_object_id_incompatible" for issue in issues
    )
    assert schema.model_dump() == original_schema
    assert blueprint.model_dump() == original_blueprint
    assert not schema.foreign_keys  # Inference is never relabeled as a constraint.


@pytest.mark.parametrize(
    "changes",
    [
        {"automatic_path_eligible": False},
        {"confidence": "medium", "automatic_path_eligible": False},
        {"value_inclusion_ratio": 0.99},
        {"target_unique": False},
        {"potential_fan_out_risk": True},
        {"composite_key_compatible": False},
    ],
)
def test_uncertain_inferred_endpoint_remains_blocked(changes) -> None:
    schema, blueprint = _inferred_cross_table_fixture()
    evidence = schema.inferred_relations[0].model_dump()
    schema.inferred_relations = [
        InferredRelationEvidence.model_validate({**evidence, **changes})
    ]
    issues = BlueprintConsistencyValidator().validate(schema, blueprint)

    assert any(
        issue.code == "o2o_target_object_id_incompatible" and issue.blocking
        for issue in issues
    )


def test_scope_prose_does_not_make_excluded_table_structurally_relevant() -> None:
    schema = SchemaContext(
        tables=[
            TableInfo(
                name="integration_outbox",
                columns=[ColumnInfo(name="published_at", data_type="TIMESTAMP")],
            )
        ]
    )
    blueprint = _empty_blueprint().model_copy(
        update={
            "extraction_scope": (
                "Technical integration_outbox records are explicitly out of scope."
            )
        }
    )

    issues = BlueprintConsistencyValidator().validate(schema, blueprint)

    assert not any(
        issue.location == "integration_outbox.published_at" for issue in issues
    )


def test_join_path_does_not_legitimize_wrong_source_identity() -> None:
    schema, blueprint, existing = _cross_table_fixture()
    relation = blueprint.object_to_object_mappings[0].model_copy(
        update={
            "source_object_id_expression": "children.parent_id",
            "join_path": existing.name,
        }
    )
    broken = blueprint.model_copy(update={"object_to_object_mappings": [relation]})

    codes = {
        issue.code
        for issue in BlueprintConsistencyValidator().validate(schema, broken)
    }

    assert "o2o_source_object_id_incompatible" in codes


def test_ambiguous_and_fanout_paths_are_not_deterministically_repaired() -> None:
    ambiguous_schema, ambiguous_blueprint = _ambiguous_fixture()
    ambiguous_issue = next(
        issue
        for issue in BlueprintConsistencyValidator().validate(
            ambiguous_schema,
            ambiguous_blueprint,
        )
        if issue.code == "relation_join_path_required"
    )
    decision = blueprint_repair_decision(
        ambiguous_issue,
        schema_context=ambiguous_schema,
        blueprint=ambiguous_blueprint,
    )
    plan = deterministic_evidence_guided_repair_plan(
        ambiguous_schema,
        ambiguous_blueprint,
        [ambiguous_issue],
    )
    assert decision.strategy == "targeted_llm_patch"
    assert plan.operations == []

    fanout_schema, fanout_blueprint = _fanout_fixture()
    fanout_issue = next(
        issue
        for issue in BlueprintConsistencyValidator().validate(
            fanout_schema,
            fanout_blueprint,
        )
        if issue.code == "relation_join_path_required"
    )
    fanout_decision = blueprint_repair_decision(
        fanout_issue,
        schema_context=fanout_schema,
        blueprint=fanout_blueprint,
    )
    fanout_plan = deterministic_evidence_guided_repair_plan(
        fanout_schema,
        fanout_blueprint,
        [fanout_issue],
    )
    assert fanout_decision.strategy == "human_review"
    assert fanout_plan.operations == []


def test_targeted_direct_fk_patch_must_match_selected_ambiguous_candidate() -> None:
    schema, blueprint = _ambiguous_fixture()
    issue = next(
        issue
        for issue in BlueprintConsistencyValidator().validate(schema, blueprint)
        if issue.code == "relation_join_path_required"
    )
    candidate = build_schema_evidence_catalog(schema).paths_between(
        "children",
        "parents",
    )[0]
    mismatched_expression = (
        "children.backup_parent_id"
        if "primary_parent_id" in candidate.steps[0].condition
        else "children.primary_parent_id"
    )
    plan = RepairPlan(
        target_artifact="extraction_blueprint",
        reason="Exercise bounded targeted path selection.",
        triggering_issue_ids=[issue.issue_id],
        operations=[
            NormalizeO2OEndpointsOperation(
                operation="normalize_o2o_endpoints",
                source_object_type="Child",
                target_object_type="Parent",
                source_object_id_expression="children.child_id",
                target_object_id_expression=mismatched_expression,
                path_candidate_id=candidate.evidence_id,
                reason="Deliberately mismatch the selected ambiguous path.",
            )
        ],
    )
    selection = ProcessSelection(
        selected_process_name="Generic relation fixture",
        selected_candidate=ProcessCandidate(
            name="Generic relation fixture",
            description="Generic relation fixture.",
            relevant_tables=["children", "parents"],
            main_object_types=["Child", "Parent"],
            possible_event_types=[],
            confidence=1.0,
        ),
        selection_mode="automatic",
        justification="Synthetic targeted repair fixture.",
    )

    with pytest.raises(ValueError, match="does not match its selected FK-path"):
        validate_and_apply_hybrid_blueprint_plan(
            schema,
            selection,
            blueprint,
            [issue],
            plan,
        )


def test_rejected_repair_keeps_actual_plan_trace_and_usage_once(
    tmp_path: Path,
) -> None:
    original = _empty_blueprint()
    attempted = original.model_copy(update={"assumptions": ["attempted"]})
    issue = _issue(
        issue_id="blocking-path",
        code="relation_join_path_required",
        blocking=True,
    )
    plan = _assumption_plan("attempted", [issue])
    trace = _repair_trace()

    def reject(*_args: object) -> RepairProposal[ExtractionBlueprint]:
        raise RepairProductionError(
            "deterministic validation rejected the received plan",
            repair_plan=plan,
            output_artifact=attempted,
            validation_after=[issue],
            changes_made=["operation: add_assumption"],
            repair_strategy="targeted_llm_patch",
            trace=trace,
        )

    result = RepairCoordinator[ExtractionBlueprint]().run(
        initial_artifact=original,
        initial_issues=[issue],
        policy=RepairPolicy(
            stage="agent3_blueprint",
            target_artifact="extraction_blueprint",
            repair_target="agent3_blueprint",
            supported_issue_codes=[issue.code],
            allowed_strategies=["targeted_llm_patch"],
            maximum_attempts=1,
            llm_use_allowed=True,
        ),
        produce_repair=reject,
        validate=lambda _artifact: [issue],
        attempt_root=tmp_path / "repair",
    )

    attempt_dir = tmp_path / "repair" / "agent3_blueprint" / "attempt_01"
    persisted_plan = json.loads((attempt_dir / "repair_plan.json").read_text())
    persisted_trace = json.loads((attempt_dir / "repair_trace.json").read_text())
    persisted_output = json.loads((attempt_dir / "output_artifact.json").read_text())
    traces: list[AgentStepTrace] = []
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    traced_agent = SimpleNamespace(last_trace=trace)
    runner._append_latest_trace(traces, traced_agent)
    runner._append_latest_trace(traces, traced_agent)
    summary = summarize_trace_costs(traces)

    assert result.termination_reason == TerminationReason.OPERATION_FAILED
    assert persisted_plan["operations"][0]["operation"] == "add_assumption"
    assert persisted_trace["rendered_prompt"] == "repair prompt"
    assert persisted_trace["raw_response"] == {"operations": ["received"]}
    assert persisted_output["assumptions"] == ["attempted"]
    assert summary.total_prompt_tokens == 100
    assert summary.total_completion_tokens == 40
    assert summary.total_tokens == 140
    assert summary.total_cost_usd == 0.125
    assert len(traces) == 1
    assert "api-key" not in (attempt_dir / "repair_trace.json").read_text()

    details = _blueprint_repair_failure_details(
        termination_reason=result.termination_reason,
        history=result.history,
        issues=result.validation_issues,
        error_message=result.error_message,
    )
    assert details["category"] == "repair_patch_rejected"
    assert details["category"] != "workflow_configuration_error"


def test_noop_stops_without_spending_remaining_attempts() -> None:
    calls: list[int] = []
    issue = _issue(issue_id="warning", code="context_object_low_e2o")

    def produce(
        artifact: ExtractionBlueprint,
        _issues: list[ValidationIssue],
        attempt: int,
    ) -> RepairProposal[ExtractionBlueprint]:
        calls.append(attempt)
        return RepairProposal(
            repair_plan=RepairPlan(
                target_artifact="extraction_blueprint",
                reason="No safe operation.",
            ),
            output_artifact=artifact,
            changes_made=[],
        )

    result = RepairCoordinator[ExtractionBlueprint]().run(
        initial_artifact=_empty_blueprint(),
        initial_issues=[issue],
        policy=RepairPolicy(
            stage="agent3_blueprint",
            target_artifact="extraction_blueprint",
            repair_target="agent3_blueprint",
            supported_issue_codes=[issue.code],
            allowed_strategies=["deterministic_patch"],
            maximum_attempts=2,
        ),
        produce_repair=produce,
        validate=lambda _artifact: [issue],
    )

    assert calls == [1]
    assert result.termination_reason == TerminationReason.NO_CHANGE
    assert len(result.history.attempts) == 1


def test_legacy_repair_history_without_trace_fields_still_loads() -> None:
    history = RepairHistory.model_validate(
        {
            "attempts": [
                {
                    "repair_iteration": 1,
                    "issue_ids": ["legacy-issue"],
                    "repair_target": "agent3_blueprint",
                    "changes_made": [],
                    "success": False,
                }
            ]
        }
    )

    assert history.attempts[0].trace_reference is None
    assert history.attempts[0].attempt_artifact_paths == {}


def _four_direct_fk_schema() -> SchemaContext:
    parent = TableInfo(
        name="parents",
        columns=[ColumnInfo(name="parent_id", data_type="INTEGER")],
        primary_key=["parent_id"],
    )
    children = []
    foreign_keys = []
    for suffix in "abcd":
        table = f"child_{suffix}"
        children.append(
            TableInfo(
                name=table,
                columns=[
                    ColumnInfo(name="child_id", data_type="INTEGER"),
                    ColumnInfo(name="parent_id", data_type="INTEGER"),
                ],
                primary_key=["child_id"],
            )
        )
        foreign_keys.append(
            ForeignKeyInfo(
                source_table=table,
                source_columns=["parent_id"],
                target_table="parents",
                target_columns=["parent_id"],
            )
        )
    return SchemaContext(tables=[parent, *children], foreign_keys=foreign_keys)


def _four_invalid_direct_fk_blueprint() -> ExtractionBlueprint:
    objects = [
        ObjectMapping(
            object_type="Parent",
            source_table="parents",
            object_id_expression="parents.parent_id",
        )
    ]
    relations = []
    for suffix in "ABCD":
        table = f"child_{suffix.casefold()}"
        objects.append(
            ObjectMapping(
                object_type=f"Child{suffix}",
                source_table=table,
                object_id_expression=f"{table}.child_id",
            )
        )
        relations.append(
            ObjectObjectMapping(
                source_object_type=f"Child{suffix}",
                target_object_type="Parent",
                source_object_id_expression=f"{table}.parent_id",
                target_object_id_expression="parents.parent_id",
                qualifier="belongs to",
            )
        )
    return _empty_blueprint().model_copy(
        update={
            "object_mappings": objects,
            "object_to_object_mappings": relations,
        }
    )


def _cross_table_fixture() -> tuple[SchemaContext, ExtractionBlueprint, JoinPath]:
    schema = SchemaContext(
        tables=[
            TableInfo(
                name="children",
                columns=[
                    ColumnInfo(name="child_id", data_type="INTEGER"),
                    ColumnInfo(name="parent_id", data_type="INTEGER"),
                ],
                primary_key=["child_id"],
            ),
            TableInfo(
                name="parents",
                columns=[
                    ColumnInfo(name="parent_id", data_type="INTEGER"),
                    ColumnInfo(name="group_id", data_type="INTEGER"),
                ],
                primary_key=["parent_id"],
            ),
            TableInfo(
                name="groups",
                columns=[ColumnInfo(name="group_id", data_type="INTEGER")],
                primary_key=["group_id"],
            ),
        ],
        foreign_keys=[
            ForeignKeyInfo(
                source_table="children",
                source_columns=["parent_id"],
                target_table="parents",
                target_columns=["parent_id"],
            ),
            ForeignKeyInfo(
                source_table="parents",
                source_columns=["group_id"],
                target_table="groups",
                target_columns=["group_id"],
            ),
        ],
    )
    join = JoinPath(
        name="children_to_groups",
        base_table="children",
        joins=[
            JoinStep(
                table="parents",
                condition="children.parent_id = parents.parent_id",
                join_type="inner",
            ),
            JoinStep(
                table="groups",
                condition="parents.group_id = groups.group_id",
                join_type="inner",
            ),
        ],
    )
    blueprint = _empty_blueprint().model_copy(
        update={
            "object_mappings": [
                ObjectMapping(
                    object_type="Child",
                    source_table="children",
                    object_id_expression="children.child_id",
                ),
                ObjectMapping(
                    object_type="Group",
                    source_table="groups",
                    object_id_expression="groups.group_id",
                ),
            ],
            "object_to_object_mappings": [
                ObjectObjectMapping(
                    source_object_type="Child",
                    target_object_type="Group",
                    source_object_id_expression="children.child_id",
                    target_object_id_expression="groups.group_id",
                    qualifier="assigned group",
                )
            ],
            "join_paths": [join],
        }
    )
    return schema, blueprint, join


def _inferred_cross_table_fixture() -> tuple[SchemaContext, ExtractionBlueprint]:
    schema = SchemaContext(
        tables=[
            TableInfo(
                name="engineering_execution",
                columns=[
                    ColumnInfo(name="execution_id", data_type="TEXT"),
                    ColumnInfo(name="job_ref", data_type="TEXT"),
                ],
                primary_key=["execution_id"],
            ),
            TableInfo(
                name="document_conversion",
                columns=[ColumnInfo(name="successor_key", data_type="TEXT")],
                primary_key=["successor_key"],
            ),
        ],
        inferred_relations=[
            InferredRelationEvidence(
                evidence_id=(
                    "inferred-relation:engineering_execution:"
                    "document_conversion:test"
                ),
                source_table="engineering_execution",
                source_columns=["job_ref"],
                target_table="document_conversion",
                target_columns=["successor_key"],
                value_inclusion_ratio=1.0,
                matching_distinct_values=90,
                source_distinct_values=90,
                source_non_null_rows=100,
                target_non_null_rows=100,
                source_null_rate=0.0,
                target_null_rate=0.0,
                source_unique=False,
                target_unique=True,
                composite_key_compatible=True,
                relationship="many_to_one",
                potential_fan_out_risk=False,
                name_compatibility=0.8,
                confidence="high",
                automatic_path_eligible=True,
                rationale=["Complete inclusion into a unique target key."],
            )
        ],
    )
    blueprint = _empty_blueprint().model_copy(
        update={
            "object_mappings": [
                ObjectMapping(
                    object_type="EngineeringExecution",
                    source_table="engineering_execution",
                    object_id_expression="engineering_execution.execution_id",
                ),
                ObjectMapping(
                    object_type="Document",
                    source_table="document_conversion",
                    object_id_expression="document_conversion.successor_key",
                ),
            ],
            "object_to_object_mappings": [
                ObjectObjectMapping(
                    source_object_type="EngineeringExecution",
                    target_object_type="Document",
                    source_object_id_expression="engineering_execution.execution_id",
                    target_object_id_expression="engineering_execution.job_ref",
                    qualifier="produces",
                )
            ],
        }
    )
    return schema, blueprint


def _ambiguous_fixture() -> tuple[SchemaContext, ExtractionBlueprint]:
    schema = SchemaContext(
        tables=[
            TableInfo(
                name="children",
                columns=[
                    ColumnInfo(name="child_id", data_type="INTEGER"),
                    ColumnInfo(name="primary_parent_id", data_type="INTEGER"),
                    ColumnInfo(name="backup_parent_id", data_type="INTEGER"),
                ],
                primary_key=["child_id"],
            ),
            TableInfo(
                name="parents",
                columns=[ColumnInfo(name="parent_id", data_type="INTEGER")],
                primary_key=["parent_id"],
            ),
        ],
        foreign_keys=[
            ForeignKeyInfo(
                source_table="children",
                source_columns=[column],
                target_table="parents",
                target_columns=["parent_id"],
            )
            for column in ("primary_parent_id", "backup_parent_id")
        ],
    )
    blueprint = _empty_blueprint().model_copy(
        update={
            "object_mappings": [
                ObjectMapping(
                    object_type="Child",
                    source_table="children",
                    object_id_expression="children.child_id",
                ),
                ObjectMapping(
                    object_type="Parent",
                    source_table="parents",
                    object_id_expression="parents.parent_id",
                ),
            ],
            "object_to_object_mappings": [
                ObjectObjectMapping(
                    source_object_type="Child",
                    target_object_type="Parent",
                    source_object_id_expression="children.child_id",
                    target_object_id_expression="parents.parent_id",
                    qualifier="related parent",
                )
            ],
        }
    )
    return schema, blueprint


def _fanout_fixture() -> tuple[SchemaContext, ExtractionBlueprint]:
    schema = _four_direct_fk_schema().model_copy(
        update={
            "tables": _four_direct_fk_schema().tables[:2],
            "foreign_keys": _four_direct_fk_schema().foreign_keys[:1],
        }
    )
    blueprint = _empty_blueprint().model_copy(
        update={
            "object_mappings": [
                ObjectMapping(
                    object_type="Parent",
                    source_table="parents",
                    object_id_expression="parents.parent_id",
                ),
                ObjectMapping(
                    object_type="Child",
                    source_table="child_a",
                    object_id_expression="child_a.child_id",
                ),
            ],
            "object_to_object_mappings": [
                ObjectObjectMapping(
                    source_object_type="Parent",
                    target_object_type="Child",
                    source_object_id_expression="parents.parent_id",
                    target_object_id_expression="child_a.child_id",
                    qualifier="has child",
                )
            ],
        }
    )
    return schema, blueprint


def _empty_blueprint() -> ExtractionBlueprint:
    return ExtractionBlueprint(
        target_process="Generic relation fixture",
        extraction_scope="Exercise generic O2O repair contracts.",
        object_mappings=[],
        event_mappings=[],
        event_to_object_mappings=[],
        object_to_object_mappings=[],
        attribute_mappings=[],
        join_paths=[],
        filters=[],
        assumptions=[],
        uncertainties=[],
    )


def _issue(
    *,
    issue_id: str,
    code: str,
    blocking: bool = False,
) -> ValidationIssue:
    return ValidationIssue(
        issue_id=issue_id,
        category="blueprint_consistency_validation",
        severity="error" if blocking else "warning",
        stage="agent3_blueprint",
        code=code,
        message="Synthetic generic repair evidence.",
        affected_artifact="extraction_blueprint",
        affected_mapping_ids=["o2o:Child:Parent"],
        suggested_repair_target="agent3_blueprint",
        supported_repair_strategies=[
            "deterministic_patch",
            "targeted_llm_patch",
        ],
        blocking=blocking,
    )


def _assumption_plan(
    assumption: str,
    issues: list[ValidationIssue],
) -> RepairPlan:
    return RepairPlan(
        target_artifact="extraction_blueprint",
        reason="Synthetic patch.",
        triggering_issue_ids=[issue.issue_id for issue in issues],
        operations=[
            AddAssumptionOperation(
                operation="add_assumption",
                assumption=assumption,
                reason="Exercise orchestration behavior.",
            )
        ],
    )


def _repair_trace() -> AgentStepTrace:
    now = datetime.now(UTC)
    return AgentStepTrace(
        step_name="agent_3_blueprint_repair",
        agent_name="validation_repair_agent",
        provider="mock",
        model="mock-repair-model",
        requested_model="mock-repair-model",
        actual_model="mock-repair-model",
        upstream_provider="mock-upstream",
        provider_response_id="generation-1",
        prompt_template_path="prompts/agent_5_validation_repair.md",
        rendered_prompt="repair prompt",
        raw_response={"operations": ["received"]},
        parsed_output={"operations": ["add_assumption"]},
        execution_mode="llm",
        output_source="llm_response",
        parsing_skipped=False,
        llm_call_attempted=True,
        parsing_success=True,
        started_at=now,
        finished_at=now,
        duration_ms=12.0,
        token_usage={
            "prompt_tokens": 100,
            "completion_tokens": 40,
            "total_tokens": 140,
        },
        cost_usd=0.125,
        cost_source="actual",
    )
