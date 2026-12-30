from app.domain.models import (
    AddTimestampDispositionOperation,
    AttributeMapping,
    CandidateRepairPlan,
    ColumnInfo,
    EventMapping,
    EventObjectMapping,
    ExtractionBlueprint,
    ForeignKeyInfo,
    JoinPath,
    JoinStep,
    MoveAttributeScopeOperation,
    ObjectMapping,
    ObjectObjectMapping,
    ProcessCandidate,
    RemoveE2OMappingOperation,
    RepairPlan,
    RepairPolicy,
    SchemaContext,
    TableInfo,
    TimestampDisposition,
    ValidationIssue,
)
from app.validation import (
    RepairCoordinator,
    RepairProposal,
    apply_blueprint_repair_plan,
    apply_candidate_repair_plan,
    blueprint_repair_decision,
    deterministic_evidence_guided_repair_plan,
)
from app.validation.validators import BlueprintConsistencyValidator


def test_deterministic_taxonomy_repairs_neutral_typed_semantics() -> None:
    schema = _schema()
    blueprint = _blueprint()
    issues = BlueprintConsistencyValidator().validate(schema, blueprint)
    target_codes = {
        "event_source_identity_missing",
        "e2o_role_key_missing",
        "e2o_role_namespace_version_invalid",
        "o2o_inverse_predicate_mismatch",
        "o2o_direction_predicate_mismatch",
        "relation_path_candidate_missing",
    }
    selected = [issue for issue in issues if issue.code in target_codes]

    plan = deterministic_evidence_guided_repair_plan(
        schema,
        blueprint,
        selected,
    )
    repaired, _changes = apply_blueprint_repair_plan(blueprint, plan)
    remaining_codes = {
        issue.code
        for issue in BlueprintConsistencyValidator().validate(schema, repaired)
    }

    assert {
        "update_event_source_identity",
        "update_e2o_object_role",
        "invert_o2o_relation",
        "attach_join_path_candidate",
    } <= {operation.operation for operation in plan.operations}
    assert not (target_codes & remaining_codes)
    relation = repaired.event_to_object_mappings[0]
    assert relation.role_key == "context"
    assert relation.path_candidate_id is not None
    object_relation = repaired.object_to_object_mappings[0]
    assert object_relation.inverse_relation_type == "contains"
    assert object_relation.canonical_direction == "inverse"


def test_move_attribute_scope_is_a_bounded_exact_target_patch() -> None:
    blueprint = _blueprint().model_copy(
        update={
            "attribute_mappings": [
                AttributeMapping(
                    target_scope="object",
                    target_type="Record",
                    attribute_name="observed_by",
                    source_expression="records.observed_by",
                )
            ]
        }
    )
    plan = RepairPlan(
        target_artifact="extraction_blueprint",
        reason="Move one occurrence-specific field.",
        operations=[
            MoveAttributeScopeOperation(
                operation="move_attribute_scope",
                source_scope="object",
                source_target_type="Record",
                attribute_name="observed_by",
                target_scope="event",
                target_type="Record Observed",
                semantic_role="actor",
                temporal_behavior="event_specific",
                scope_rationale="The *_by field identifies the occurrence actor.",
                evidence_references=["schema:records.observed_by"],
                reason="Apply high-confidence generic attribute evidence.",
            )
        ],
    )

    repaired, _changes = apply_blueprint_repair_plan(blueprint, plan)

    attribute = repaired.attribute_mappings[0]
    assert (attribute.target_scope, attribute.target_type) == (
        "event",
        "Record Observed",
    )
    assert attribute.semantic_role == "actor"


def test_remove_e2o_mapping_removes_only_the_exact_requested_pair() -> None:
    blueprint = _blueprint()
    plan = RepairPlan(
        target_artifact="extraction_blueprint",
        reason="Remove one evidence-rejected relation.",
        operations=[
            RemoveE2OMappingOperation(
                operation="remove_e2o_mapping",
                event_type="Record Observed",
                object_type="Container",
                reason="A reviewed patch rejected this exact relation.",
            )
        ],
    )

    repaired, _changes = apply_blueprint_repair_plan(blueprint, plan)

    assert repaired.event_to_object_mappings == []
    assert repaired.object_to_object_mappings == blueprint.object_to_object_mappings


def test_timestamp_disposition_operation_updates_candidate_without_event_regeneration(
) -> None:
    candidate = ProcessCandidate(
        name="Neutral observations",
        description="Observe neutral records.",
        relevant_tables=["records"],
        main_object_types=["Record"],
        possible_event_types=["Record Observed"],
        confidence=0.8,
    )
    issue = _issue(
        code="candidate_timestamp_uncovered",
        issue_id="candidate-timestamp",
        strategies=["targeted_llm_patch"],
    )
    plan = CandidateRepairPlan(
        target_candidate_name=candidate.name,
        triggering_issue_ids=[issue.issue_id],
        reason="Record an explicit disposition.",
        operations=[
            AddTimestampDispositionOperation(
                operation="add_timestamp_disposition",
                disposition=TimestampDisposition(
                    evidence_id="timestamp:records:occurred_at",
                    disposition="mapped_to_event",
                    event_type="Record Observed",
                    rationale="The timestamp records the observation occurrence.",
                    evidence_level="high",
                ),
                originating_issue_ids=[issue.issue_id],
                reason="Close the uncovered timestamp evidence item.",
            )
        ],
    )

    application = apply_candidate_repair_plan(
        _schema(),
        candidate,
        [issue],
        plan,
    )

    assert application.repaired_candidate.possible_event_types == ["Record Observed"]
    assert application.repaired_candidate.timestamp_dispositions[0].event_type == (
        "Record Observed"
    )


def test_quality_gate_rejects_patch_when_trigger_remains_and_rolls_back() -> None:
    original = _blueprint()
    changed = original.model_copy(update={"assumptions": ["unrelated change"]})
    trigger = _issue(code="repairable", issue_id="trigger")
    policy = RepairPolicy(
        stage="agent3_blueprint",
        target_artifact="extraction_blueprint",
        repair_target="agent3_blueprint",
        supported_issue_codes=[trigger.code],
        allowed_strategies=["deterministic_patch"],
        maximum_attempts=1,
        enforce_quality_gate=True,
    )

    result = RepairCoordinator[ExtractionBlueprint]().run(
        initial_artifact=original,
        initial_issues=[trigger],
        policy=policy,
        produce_repair=lambda _artifact, _issues, _attempt: RepairProposal(
            repair_plan=RepairPlan(
                target_artifact="extraction_blueprint",
                reason="Synthetic unrelated change.",
                triggering_issue_ids=[trigger.issue_id],
                operations=[
                    {
                        "operation": "add_assumption",
                        "assumption": "unrelated change",
                        "reason": "Exercise the gate.",
                    }
                ],
            ),
            output_artifact=changed,
            changes_made=["Unrelated change."],
            addressed_issue_ids=[trigger.issue_id],
        ),
        validate=lambda _artifact: [trigger],
    )

    assert result.termination_reason == "quality_gate_rejected"
    assert result.final_artifact == original
    attempt = result.history.attempts[0]
    assert attempt.quality_gate_passed is False
    assert "triggering issues remain" in attempt.quality_gate_failures[0]
    assert attempt.invalidates_downstream_artifacts is False


def test_ambiguous_nonblocking_warning_terminates_in_human_review() -> None:
    issue = _issue(
        code="ambiguous_reachable_e2o",
        issue_id="ambiguous-path",
        strategies=["human_review"],
    )
    decision = blueprint_repair_decision(issue)
    policy = RepairPolicy(
        stage="agent3_blueprint",
        target_artifact="extraction_blueprint",
        repair_target="agent3_blueprint",
        supported_issue_codes=[issue.code],
        allowed_strategies=["deterministic_patch"],
        maximum_attempts=1,
        escalation_target="human_review",
    )

    result = RepairCoordinator[ExtractionBlueprint]().run(
        initial_artifact=_blueprint(),
        initial_issues=[issue],
        policy=policy,
        produce_repair=lambda *_args: (_ for _ in ()).throw(
            AssertionError("human-review issue must not call a repair producer")
        ),
        validate=lambda _artifact: [],
    )

    assert decision.strategy == "human_review"
    assert decision.automatic is False
    assert result.termination_reason == "human_review_required"
    assert result.history.attempts == []


def _schema() -> SchemaContext:
    return SchemaContext(
        tables=[
            TableInfo(
                name="records",
                columns=[
                    ColumnInfo(
                        name="record_id",
                        data_type="INTEGER",
                        is_primary_key=True,
                    ),
                    ColumnInfo(name="container_id", data_type="INTEGER"),
                    ColumnInfo(name="occurred_at", data_type="TIMESTAMP"),
                    ColumnInfo(name="observed_by", data_type="TEXT"),
                ],
                primary_key=["record_id"],
                row_count=3,
            ),
            TableInfo(
                name="containers",
                columns=[
                    ColumnInfo(
                        name="container_id",
                        data_type="INTEGER",
                        is_primary_key=True,
                    )
                ],
                primary_key=["container_id"],
                row_count=2,
            ),
        ],
        foreign_keys=[
            ForeignKeyInfo(
                source_table="records",
                source_columns=["container_id"],
                target_table="containers",
                target_columns=["container_id"],
            )
        ],
    )


def _blueprint() -> ExtractionBlueprint:
    join_path = JoinPath(
        name="records_to_containers",
        base_table="records",
        joins=[
            JoinStep(
                table="containers",
                condition="records.container_id = containers.container_id",
                join_type="inner",
            )
        ],
    )
    return ExtractionBlueprint(
        target_process="Neutral process",
        extraction_scope="Neutral evidence-guided repair fixture.",
        object_mappings=[
            ObjectMapping(
                object_type="Record",
                source_table="records",
                object_id_expression="records.record_id",
                object_role="primary",
            ),
            ObjectMapping(
                object_type="Container",
                source_table="containers",
                object_id_expression="containers.container_id",
                object_role="context",
            ),
        ],
        event_mappings=[
            EventMapping(
                event_type="Record Observed",
                activity_label="Record Observed",
                source_table="records",
                event_id_expression=(
                    "'record-observed-' || CAST(records.record_id AS TEXT)"
                ),
                timestamp_expression="records.occurred_at",
            )
        ],
        event_to_object_mappings=[
            EventObjectMapping(
                event_type="Record Observed",
                object_type="Container",
                object_id_expression="containers.container_id",
                qualifier="",
                join_path=join_path.name,
                qualifier_kind="object_role",
            )
        ],
        object_to_object_mappings=[
            ObjectObjectMapping(
                source_object_type="Record",
                target_object_type="Container",
                source_object_id_expression="records.record_id",
                target_object_id_expression="containers.container_id",
                qualifier="Record membership.",
                join_path=join_path.name,
                predicate_namespace_version="1.0",
                relation_type="part_of",
                inverse_relation_type="wrong_inverse",
                canonical_direction="forward",
            )
        ],
        attribute_mappings=[],
        join_paths=[join_path],
        filters=[],
        assumptions=[],
        uncertainties=[],
    )


def _issue(
    *,
    code: str,
    issue_id: str,
    strategies: list[str] | None = None,
) -> ValidationIssue:
    return ValidationIssue(
        issue_id=issue_id,
        category="blueprint_consistency_validation",
        severity="warning",
        stage="agent3_blueprint",
        code=code,
        message="Synthetic evidence-guided repair issue.",
        affected_artifact="extraction_blueprint",
        suggested_repair_target="agent3_blueprint",
        supported_repair_strategies=strategies or ["deterministic_patch"],
        blocking=False,
    )
