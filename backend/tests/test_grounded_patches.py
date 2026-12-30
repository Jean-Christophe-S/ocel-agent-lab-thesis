import json

import pytest

from app.agents import BlueprintAgent, CandidateProcessAgent, ProcessSelectionAgent
from app.datasets.manager import DatasetManager
from app.domain.models import (
    ColumnInfo,
    EventMapping,
    ExtractionBlueprint,
    RepairPolicy,
    SchemaContext,
    SQLExecutionResult,
    TableInfo,
    TerminationReason,
    TimeContract,
)
from app.llm.providers import MockProvider
from app.validation.blueprint_repair import (
    apply_blueprint_repair_plan,
    deterministic_evidence_guided_repair_plan,
)
from app.validation.fact_preservation import compare_repair_facts
from app.validation.grounded_patches import declared_time_issues
from app.validation.repair_coordinator import RepairCoordinator
from app.validation.repair_taxonomy import blueprint_repair_decision
from app.validation.timestamps import normalize_timestamp
from app.validation.validators import BlueprintConsistencyValidator


def time_fixture():
    contract = TimeContract(
        encoding="epoch_seconds", justification="Published clock unit"
    )
    schema = SchemaContext(
        tables=[
            TableInfo(
                name="observations",
                columns=[
                    ColumnInfo(name="id", data_type="INTEGER"),
                    ColumnInfo(name="time", data_type="REAL"),
                ],
            )
        ],
        metadata={
            "declared_time_contracts": {"observations.time": contract.model_dump()}
        },
    )
    blueprint = ExtractionBlueprint(
        target_process="Observations",
        extraction_scope="Recorded observations", object_mappings=[],
        event_to_object_mappings=[], object_to_object_mappings=[],
        attribute_mappings=[],
        join_paths=[], filters=[], assumptions=[], uncertainties=[],
        event_mappings=[
            EventMapping(
                event_type="Observed",
                activity_label="Observed",
                source_table="observations",
                event_id_expression="observations.id",
                timestamp_expression="observations.time",
                time_contract=TimeContract(
                    encoding="epoch_milliseconds", justification="Wrong unit"
                ),
            )
        ],
    )
    return schema, blueprint


def test_declared_clock_repair_fixes_unit_without_llm_and_rejects_stale_patch():
    schema, blueprint = time_fixture()
    issues = declared_time_issues(schema, blueprint)
    assert blueprint_repair_decision(
        issues[0], schema_context=schema, blueprint=blueprint
    ).automatic
    plan = deterministic_evidence_guided_repair_plan(schema, blueprint, issues)
    repaired, _ = apply_blueprint_repair_plan(blueprint, plan)
    assert not declared_time_issues(schema, repaired)
    assert repaired.event_mappings[0].time_contract.encoding == "epoch_seconds"
    assert (
        normalize_timestamp(
            1700000000.123456,
            repaired.event_mappings[0].time_contract.model_dump_json(),
        )
        == "2023-11-14T22:13:20.123456Z"
    )
    assert blueprint.event_mappings[0].time_contract.encoding == "epoch_milliseconds"
    with pytest.raises(ValueError, match="Stale"):
        apply_blueprint_repair_plan(repaired, plan)


def test_correct_control_is_unchanged_and_aggregates_are_not_rewritten():
    schema, blueprint = time_fixture()
    blueprint.event_mappings[0].time_contract.encoding = "epoch_seconds"
    assert declared_time_issues(schema, blueprint) == []
    blueprint.event_mappings[0].timestamp_expression = "MAX(observations.time)"
    assert declared_time_issues(schema, blueprint) == []


def test_existing_verified_join_id_can_be_repaired_but_wrong_condition_cannot():
    schema = DatasetManager().inspect_schema("mock_order_to_cash")
    provider = MockProvider()
    candidates = CandidateProcessAgent(provider, execution_mode="mock").run(schema)
    selection = ProcessSelectionAgent(provider).run(candidates, human_in_the_loop=False)
    blueprint = BlueprintAgent(provider).run(schema, selection)
    relation = next(m for m in blueprint.event_to_object_mappings if m.join_path)
    relation.path_candidate_id = "nonexistent"
    issues = [
        i
        for i in BlueprintConsistencyValidator().validate(schema, blueprint)
        if i.code == "relation_path_candidate_unknown"
    ]
    plan = deterministic_evidence_guided_repair_plan(schema, blueprint, issues)
    # Some reverse paths fan out and intentionally remain review-only.
    if not plan.operations:
        assert not blueprint_repair_decision(
            issues[0], schema_context=schema, blueprint=blueprint
        ).automatic
    else:
        repaired, _ = apply_blueprint_repair_plan(blueprint, plan)
        assert repaired.join_paths == blueprint.join_paths
        assert not any(
            i.code == "relation_path_candidate_unknown"
            for i in BlueprintConsistencyValidator().validate(schema, repaired)
        )
    join = next(j for j in blueprint.join_paths if j.name == relation.join_path)
    join.joins[0].condition = "1 = 1"
    assert not deterministic_evidence_guided_repair_plan(
        schema, blueprint, issues
    ).operations


def _missing_relation_path_fixture(parallel):
    schema = DatasetManager().inspect_schema("mock_order_to_cash")
    provider = MockProvider()
    candidates = CandidateProcessAgent(provider, execution_mode="mock").run(schema)
    selection = ProcessSelectionAgent(provider).run(candidates, human_in_the_loop=False)
    blueprint = BlueprintAgent(provider).run(schema, selection)
    relation = blueprint.object_to_object_mappings[2]
    if parallel:
        blueprint.object_to_object_mappings.append(
            relation.model_copy(update={"qualifier": "literal_source_reference"})
        )
    issue = next(
        i for i in BlueprintConsistencyValidator().validate(schema, blueprint)
        if i.code == "relation_path_candidate_missing"
        and i.affected_mapping_ids == ["o2o:Item:Product"]
    )
    return schema, blueprint, issue


@pytest.mark.parametrize("parallel", [False, True])
def test_missing_path_dispatch_requires_an_unambiguous_relation_component(parallel):
    schema, blueprint, issue = _missing_relation_path_fixture(parallel)
    decision = blueprint_repair_decision(
        issue, schema_context=schema, blueprint=blueprint
    )
    plan = deterministic_evidence_guided_repair_plan(schema, blueprint, [issue])
    assert decision.automatic is (not parallel)
    if parallel:
        # A unique FK path does not identify which qualified component to edit.
        assert not plan.operations
        assert decision.strategy == "human_review"
    else:
        assert len(plan.operations) == 1
        repaired, _ = apply_blueprint_repair_plan(blueprint, plan)
        original = blueprint.object_to_object_mappings[2]
        updated = repaired.object_to_object_mappings[2]
        assert updated.qualifier == original.qualifier
        assert updated.source_object_id_expression == (
            original.source_object_id_expression
        )
        assert updated.target_object_id_expression == (
            original.target_object_id_expression
        )
        assert updated.path_candidate_id is not None
        assert repaired.join_paths == blueprint.join_paths


def test_ambiguous_parallel_path_blocker_is_not_suppressed_by_dispatch():
    schema, blueprint, issue = _missing_relation_path_fixture(parallel=True)
    blocker = issue.model_copy(update={"blocking": True, "severity": "error"})

    def unexpected_repair(*_args):
        pytest.fail("An ambiguous type-pair operation must not be dispatched.")

    result = RepairCoordinator().run(
        initial_artifact=blueprint,
        initial_issues=[blocker],
        policy=RepairPolicy(
            stage="agent3_blueprint",
            target_artifact="extraction_blueprint",
            repair_target="agent3_blueprint",
            supported_issue_codes=[blocker.code],
            allowed_strategies=["deterministic_patch", "targeted_llm_patch"],
            maximum_attempts=2,
        ),
        classify_issue_with_artifact=lambda i, b: blueprint_repair_decision(
            i, schema_context=schema, blueprint=b
        ).automatic,
        produce_repair=unexpected_repair,
        validate=lambda _b: [blocker],
    )
    assert result.termination_reason == TerminationReason.HUMAN_REVIEW_REQUIRED
    assert result.history.attempts == []
    assert result.final_artifact == blueprint
    assert result.validation_issues == [blocker]
    assert result.last_validated_artifact is None


def test_fact_guard_rejects_dropping_affected_events_and_unaffected_objects():
    _, before = time_fixture()
    after = before.model_copy(deep=True)
    after.event_mappings[0].time_contract.encoding = "epoch_seconds"
    rows = [
        {
            "event_id": "e",
            "event_type": "Observed",
            "source_pk": "1",
            "source_table": "observations",
            "timestamp": "bad",
        }
    ]
    event = SQLExecutionResult(
        statement_index=0,
        sql="SELECT 1",
        intermediate_table_name="events",
        success=True,
        execution_time_ms=0,
        materialized_rows=rows,
        row_count=1,
    )
    empty = event.model_copy(
        update={"materialized_rows": [], "preview_rows": [], "row_count": 0}
    )
    assert not compare_repair_facts([event], [empty], before, after)["passed"]
    fixed = event.model_copy(
        update={"materialized_rows": [{**rows[0], "timestamp": "2026-01-01T00:00:00Z"}]}
    )
    assert compare_repair_facts([event], [fixed], before, after)["passed"]
    obj = SQLExecutionResult(
        statement_index=1,
        sql="SELECT 1",
        intermediate_table_name="objects",
        success=True,
        execution_time_ms=0,
        materialized_rows=[{"object_id": "o", "object_type": "Sensor"}],
        row_count=1,
    )
    assert not compare_repair_facts([event, obj], [fixed], before, after)["passed"]
    assert "lost_unaffected_facts" in json.dumps(
        compare_repair_facts([event, obj], [fixed], before, after)
    )
