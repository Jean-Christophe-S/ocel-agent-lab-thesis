from pathlib import Path

from app.agents import (
    BlueprintAgent,
    CandidateProcessAgent,
    ProcessSelectionAgent,
    SQLGenerationAgent,
)
from app.datasets.manager import DatasetManager
from app.domain.models import (
    EventMapping,
    EventObjectMapping,
    ExtractionBlueprint,
    JoinPath,
    JoinStep,
    ObjectMapping,
    SQLExecutionResult,
    SQLGenerationResult,
)
from app.llm.providers import MockProvider
from app.validation import MaterializedDataValidator, SQLExecutionTool
from app.workflow.runner import WorkflowRunner
from app.workflow.schemas import WorkflowRunRequest


def test_sql_execution_preserves_complete_materialization_beyond_preview() -> None:
    schema, selection, blueprint = _order_to_cash()
    sql_result = SQLGenerationAgent().run(schema, blueprint)

    results = SQLExecutionTool(DatasetManager()).execute_generated_sql(
        "mock_order_to_cash",
        sql_result,
        preview_limit=1,
    )
    events = _result(results, "events")

    assert len(events.preview_rows) == 1
    assert len(events.materialized_rows) == events.row_count
    assert events.row_count > len(events.preview_rows)
    assert events.diagnostics["materialization_complete"] is True
    assert events.diagnostics["extraction_plan_component"] == "event_mappings"
    assert selection.selected_process_name == blueprint.target_process


def test_materialized_validator_detects_ids_dangling_and_duplicate_rows() -> None:
    schema, selection, blueprint, sql_result, results = _executed_order_to_cash()
    events = _result(results, "events")
    objects = _result(results, "objects")
    e2o = _result(results, "event_object_relations")
    o2o = _result(results, "object_object_relations")
    duplicated_event = dict(events.materialized_rows[0])
    null_event = {**events.materialized_rows[0], "event_id": None}
    duplicated_object = dict(objects.materialized_rows[0])
    null_object = {**objects.materialized_rows[0], "object_id": None}
    duplicate_relation = dict(e2o.materialized_rows[0])
    # Valid equal qualified facts reconcile; malformed duplicate keys remain
    # subject to the ordinary duplicate-row gate rather than being hidden.
    invalid_duplicate_relation = {**duplicate_relation, "qualifier": None}
    dangling_e2o_event = {
        **e2o.materialized_rows[0],
        "event_id": "missing-event",
    }
    dangling_e2o_object = {
        **e2o.materialized_rows[0],
        "object_id": "missing-object",
    }
    dangling_o2o = {
        **o2o.materialized_rows[0],
        "object_id_1": "missing-source",
        "object_id_2": "missing-target",
    }
    mutated = [
        result.model_copy(
            update={
                "materialized_rows": [
                    *result.materialized_rows,
                    duplicated_event,
                    null_event,
                ]
            }
        )
        if result.intermediate_table_name == "events"
        else result.model_copy(
            update={
                "materialized_rows": [
                    *result.materialized_rows,
                    duplicated_object,
                    null_object,
                ]
            }
        )
        if result.intermediate_table_name == "objects"
        else result.model_copy(
            update={
                "materialized_rows": [
                    *result.materialized_rows,
                    duplicate_relation,
                    invalid_duplicate_relation,
                    dict(invalid_duplicate_relation),
                    dangling_e2o_event,
                    dangling_e2o_object,
                ]
            }
        )
        if result.intermediate_table_name == "event_object_relations"
        else result.model_copy(
            update={"materialized_rows": [*result.materialized_rows, dangling_o2o]}
        )
        if result.intermediate_table_name == "object_object_relations"
        else result
        for result in results
    ]

    issues = MaterializedDataValidator().validate(
        schema,
        blueprint,
        sql_result,
        mutated,
        selection,
    )
    codes = {issue.code for issue in issues}

    assert {
        "duplicate_materialized_event_id",
        "duplicate_materialized_object_id",
        "null_materialized_event_id",
        "null_materialized_object_id",
        "dangling_materialized_e2o_event",
        "dangling_materialized_e2o_object",
        "dangling_materialized_o2o_source",
        "dangling_materialized_o2o_target",
        "mapping_duplicate_rows",
        "duplicate_qualified_e2o_reconciled",
    } <= codes
    assert all(issue.evidence for issue in issues)
    assert all(issue.acceptance_criteria for issue in issues)


def test_relative_fanout_threshold_uses_materialized_cardinality() -> None:
    schema, selection, blueprint, sql_result, results = _executed_order_to_cash()
    events = _result(results, "events")
    event = next(
        row for row in events.materialized_rows if row["event_type"] == "Order Created"
    )
    expanded = [
        {
            "event_id": event["event_id"],
            "object_id": f"synthetic-{index}",
            "object_type": "Customer",
            "qualifier": "synthetic fan-out",
        }
        for index in range(5)
    ]
    mutated = [
        result.model_copy(
            update={"materialized_rows": [*result.materialized_rows, *expanded]}
        )
        if result.intermediate_table_name == "event_object_relations"
        else result
        for result in results
    ]

    issues = MaterializedDataValidator(fanout_ratio_threshold=2.0).validate(
        schema,
        blueprint,
        sql_result,
        mutated,
        selection,
    )
    fanout = next(issue for issue in issues if issue.code == "mapping_excessive_fanout")

    assert fanout.observed["fanout_ratio"] > 2.0
    assert fanout.observed["source_event_count"] > 0
    assert fanout.observed["target_object_count"] > 0


def test_source_table_zero_rows_is_warning_not_fabricated_data() -> None:
    schema, selection, blueprint = _order_to_cash()
    order_event = next(
        mapping
        for mapping in blueprint.event_mappings
        if mapping.event_type == "Order Created"
    )
    order_object = next(
        mapping
        for mapping in blueprint.object_mappings
        if mapping.object_type == "Order"
    )
    empty_schema = schema.model_copy(
        update={
            "tables": [
                table.model_copy(update={"row_count": 0, "sample_rows": []})
                if table.name == "orders"
                else table
                for table in schema.tables
            ]
        }
    )
    minimal_blueprint = ExtractionBlueprint(
        target_process=blueprint.target_process,
        extraction_scope="Empty-source validation.",
        object_mappings=[order_object],
        event_mappings=[order_event],
        event_to_object_mappings=[
            EventObjectMapping(
                event_type="Order Created",
                object_type="Order",
                object_id_expression=order_object.object_id_expression,
                qualifier="creates",
            )
        ],
        object_to_object_mappings=[],
        attribute_mappings=[],
        join_paths=[],
        filters=[],
        assumptions=[],
        uncertainties=[],
    )
    sql_result = SQLGenerationAgent().run(empty_schema, minimal_blueprint)
    empty_results = [
        SQLExecutionResult(
            statement_index=index,
            sql=statement,
            intermediate_table_name=table.name,
            success=True,
            columns=table.columns,
            preview_rows=[],
            materialized_rows=[],
            row_count=0,
            execution_time_ms=0,
        )
        for index, (statement, table) in enumerate(
            zip(
                sql_result.generated_sql_statements,
                sql_result.intermediate_tables,
                strict=True,
            )
        )
    ]

    issues = MaterializedDataValidator().validate(
        empty_schema,
        minimal_blueprint,
        sql_result,
        empty_results,
        selection,
    )

    zero_issues = [
        issue
        for issue in issues
        if issue.code
        in {
            "expected_event_type_zero_rows",
            "expected_object_type_zero_rows",
            "expected_e2o_pair_zero_rows",
        }
    ]
    assert zero_issues
    assert all(issue.severity == "warning" for issue in zero_issues)
    assert all(issue.likely_root_cause.value == "source_data" for issue in zero_issues)
    assert all(
        issue.suggested_repair_target.value == "source_data_review"
        for issue in zero_issues
    )


def test_post_sql_loop_repairs_expected_e2o_and_regenerates_sql(
    tmp_path: Path,
) -> None:
    _schema, _selection, blueprint = _order_to_cash()
    weak = _customer_expected_order_e2o_missing(blueprint)
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    runner.blueprint_agent = _StaticBlueprintAgent(weak)
    runner._configure_blueprint_agent = lambda _agent_config: None

    state = runner.create_run(
        WorkflowRunRequest(
            human_in_the_loop=False,
            enable_repair=False,
            enable_post_sql_repair=True,
            max_post_sql_repair_attempts=1,
            run_id="post-sql-e2o-repaired",
        )
    )

    assert state.status == "completed"
    assert state.extraction_blueprint is not None
    assert ("Order Created", "Customer") in {
        (mapping.event_type, mapping.object_type)
        for mapping in state.extraction_blueprint.event_to_object_mappings
    }
    assert len(
        [
            trace
            for trace in state.agent_traces
            if trace.agent_name == "agent_4_sql_generation"
        ]
    ) == 2
    assert any(
        attempt.issue_codes == ["expected_e2o_pair_zero_rows"]
        and attempt.success
        for attempt in state.repair_history.attempts
    )
    assert not any(
        issue.code == "expected_e2o_pair_zero_rows" and issue.blocking
        for issue in state.validation_report.all_issues
    )
    attempt_dir = (
        tmp_path
        / "runs"
        / "post-sql-e2o-repaired"
        / "repair"
        / "post_sql"
        / "attempt_01"
    )
    assert {
        "input_artifact.json",
        "validation_before.json",
        "repair_plan.json",
        "output_artifact.json",
        "validation_after.json",
        "attempt_metadata.json",
        "sql_generation_result.json",
        "sql_execution_results.json",
        "source_cohort_audit.json",
        "materialized_rows.sqlite",
        "validation_report.json",
        "route_decision.json",
        "acceptance_result.json",
        "fact_preservation.json",
        "context_state.json",
    } == {path.name for path in attempt_dir.iterdir()}
    assert (
        state.repair_history.attempts[0].attempt_artifact_paths[
            "sql_execution_results"
        ]
        == "repair/post_sql/attempt_01/sql_execution_results.json"
    )
    assert state.output_paths


def test_post_sql_loop_repairs_materialized_event_id_collisions(
    tmp_path: Path,
) -> None:
    _schema, _selection, blueprint = _order_to_cash()
    shared_expression = "'shipment-' || CAST(shipments.shipment_id AS TEXT)"
    duplicate_ids = blueprint.model_copy(
        update={
            "event_mappings": [
                mapping.model_copy(
                    # Syntactically distinct mappings pass the Blueprint gate,
                    # but evaluate to identical IDs on the complete data.
                    update={
                        "event_id_expression": shared_expression
                        + (
                            " || ''"
                            if mapping.event_type == "Shipment Delivered"
                            else ""
                        )
                    }
                )
                if mapping.event_type in {"Shipment Sent", "Shipment Delivered"}
                else mapping
                for mapping in blueprint.event_mappings
            ]
        }
    )
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    runner.blueprint_agent = _StaticBlueprintAgent(duplicate_ids)
    runner._configure_blueprint_agent = lambda _agent_config: None

    state = runner.create_run(
        WorkflowRunRequest(
            human_in_the_loop=False,
            enable_repair=False,
            enable_post_sql_repair=True,
            max_post_sql_repair_attempts=1,
            run_id="post-sql-duplicate-event-ids",
        )
    )

    assert state.status == "completed"
    assert any(
        "duplicate_materialized_event_id" in attempt.issue_codes
        for attempt in state.repair_history.attempts
    )
    assert not any(
        issue.code == "duplicate_materialized_event_id"
        for issue in state.validation_report.all_issues
    )


def test_agent4_translation_defect_fails_without_llm_sql_rewrite(
    tmp_path: Path,
) -> None:
    provider = MockProvider(response="must-not-be-used")
    runner = WorkflowRunner(
        output_root=tmp_path / "runs",
        llm_provider=provider,
    )
    runner.sql_generation_agent = _BrokenEventsSQLAgent()

    state = runner.create_run(
        WorkflowRunRequest(
            human_in_the_loop=False,
            enable_post_sql_repair=True,
            max_post_sql_repair_attempts=1,
            run_id="agent4-translation-defect",
        )
    )

    assert state.status == "failed"
    defect = next(
        issue
        for issue in state.validation_report.all_issues
        if issue.code == "expected_event_type_zero_rows"
    )
    assert defect.likely_root_cause.value == "agent4_translation"
    assert defect.suggested_repair_target.value == "agent4_translation"
    assert all(
        attempt.repair_target == "agent3_blueprint"
        for attempt in state.repair_history.attempts
    )
    assert len(
        [
            trace
            for trace in state.agent_traces
            if trace.agent_name == "agent_4_sql_generation"
        ]
    ) == 1
    assert provider.requests == []
    assert not any(key.startswith("ocel_") for key in state.output_paths)


def test_excessive_fanout_is_rejected_and_blueprint_is_rolled_back(
    tmp_path: Path,
) -> None:
    blueprint = _venue_fanout_blueprint()
    config_path = tmp_path / "fanout-config.yaml"
    config_path.write_text(
        """
llm:
  default_provider: xai
  default_model: grok-4.5
  available_models: [grok-4.5]
  temperature: 0
  max_tokens: 4000
workflow:
  human_in_the_loop: false
  enable_repair: false
  enable_post_sql_repair: true
  max_post_sql_repair_attempts: 1
  materialized_fanout_ratio_threshold: 2
""".strip()
        + "\n",
        encoding="utf-8",
    )
    runner = WorkflowRunner(
        output_root=tmp_path / "runs",
        config_path=config_path,
    )
    runner.blueprint_agent = _StaticBlueprintAgent(blueprint)
    runner._configure_blueprint_agent = lambda _agent_config: None

    state = runner.create_run(
        WorkflowRunRequest(
            dataset_id="venue_operations_relational",
            human_in_the_loop=False,
            enable_repair=False,
            enable_post_sql_repair=True,
            run_id="fanout-rejected",
        )
    )

    assert state.status == "failed"
    # Rollback retains the actual pre-SQL artifact, including the ordinary
    # controller's independent exact FK reference; it must not retain a repair.
    assert state.original_extraction_blueprint is not None
    assert state.extraction_blueprint == state.original_extraction_blueprint
    assert state.extraction_blueprint.model_dump(
        exclude={"object_to_object_mappings"}
    ) == blueprint.model_dump(exclude={"object_to_object_mappings"})
    assert len(state.extraction_blueprint.object_to_object_mappings) == 1
    reference = state.extraction_blueprint.object_to_object_mappings[0]
    assert (reference.source_object_type, reference.target_object_type) == (
        "Athlete",
        "CompetitionSession",
    )
    assert (
        reference.source_object_id_expression
        == blueprint.object_mappings[1].object_id_expression
    )
    assert reference.target_object_id_expression == (
        "'session-' || CAST(athletes.session_id AS TEXT)"
    )
    assert reference.join_path is None
    assert state.validation_report is not None
    assert any(
        issue.code == "mapping_excessive_fanout"
        and issue.blocking
        and issue.observed["fanout_ratio"] > 2
        for issue in state.validation_report.all_issues
    )
    assert state.repair_history.attempts == []
    assert "fan-out repair was rejected" in (state.failure_reason or "")
    assert not any(key.startswith("ocel_") for key in state.output_paths)


def test_post_sql_feature_disabled_and_zero_budget_do_not_repair(
    tmp_path: Path,
) -> None:
    _schema, _selection, blueprint = _order_to_cash()
    weak = _customer_expected_order_e2o_missing(blueprint)
    disabled_runner = WorkflowRunner(output_root=tmp_path / "disabled")
    disabled_runner.blueprint_agent = _StaticBlueprintAgent(weak)
    disabled_runner._configure_blueprint_agent = lambda _agent_config: None

    disabled = disabled_runner.create_run(
        WorkflowRunRequest(
            human_in_the_loop=False,
            enable_repair=False,
            enable_post_sql_repair=False,
            run_id="disabled",
        )
    )

    zero_runner = WorkflowRunner(output_root=tmp_path / "zero")
    zero_runner.blueprint_agent = _StaticBlueprintAgent(weak)
    zero_runner._configure_blueprint_agent = lambda _agent_config: None
    zero = zero_runner.create_run(
        WorkflowRunRequest(
            human_in_the_loop=False,
            enable_repair=False,
            enable_post_sql_repair=True,
            max_post_sql_repair_attempts=0,
            run_id="zero",
        )
    )

    assert disabled.status == "failed"
    assert disabled.repair_history.attempts == []
    assert zero.status == "failed"
    assert zero.repair_history.attempts == []
    assert zero.failure_reason is not None
    assert "max_attempts_reached" in zero.failure_reason
    assert not any(key.startswith("ocel_") for key in disabled.output_paths)
    assert not any(key.startswith("ocel_") for key in zero.output_paths)


def test_post_sql_enabled_with_no_blocking_issue_is_a_no_op(
    tmp_path: Path,
) -> None:
    provider = MockProvider(response="must-not-be-used")
    runner = WorkflowRunner(
        output_root=tmp_path / "runs",
        llm_provider=provider,
    )

    state = runner.create_run(
        WorkflowRunRequest(
            human_in_the_loop=False,
            enable_post_sql_repair=True,
            max_post_sql_repair_attempts=1,
            run_id="post-sql-clean",
        )
    )

    assert state.status == "completed"
    assert all(
        attempt.repair_target == "agent3_blueprint"
        for attempt in state.repair_history.attempts
    )
    assert provider.requests == []
    assert any(key.startswith("ocel_") for key in state.output_paths)


class _StaticBlueprintAgent:
    def __init__(self, blueprint: ExtractionBlueprint) -> None:
        self.blueprint = blueprint
        self.last_trace = None

    def run(self, *_args, **_kwargs) -> ExtractionBlueprint:
        return self.blueprint


class _BrokenEventsSQLAgent(SQLGenerationAgent):
    def run(self, *args, **kwargs) -> SQLGenerationResult:
        result = super().run(*args, **kwargs)
        statements = list(result.generated_sql_statements)
        statements[0] = """
-- intermediate_table: events
SELECT
  CAST(NULL AS TEXT) AS event_id,
  CAST(NULL AS TEXT) AS event_type,
  CAST(NULL AS TEXT) AS activity,
  CAST(NULL AS TEXT) AS timestamp,
  CAST(NULL AS TEXT) AS source_table,
  CAST(NULL AS TEXT) AS source_pk
WHERE 0
""".strip()
        return result.model_copy(update={"generated_sql_statements": statements})


def _order_to_cash() -> tuple:
    schema = DatasetManager().inspect_schema("mock_order_to_cash")
    provider = MockProvider()
    candidates = CandidateProcessAgent(provider, execution_mode="mock").run(schema)
    selection = ProcessSelectionAgent(provider).run(
        candidates,
        human_in_the_loop=False,
    )
    blueprint = BlueprintAgent(provider).run(schema, selection)
    return schema, selection, blueprint


def _executed_order_to_cash() -> tuple:
    schema, selection, blueprint = _order_to_cash()
    sql_result = SQLGenerationAgent().run(schema, blueprint)
    results = SQLExecutionTool(DatasetManager()).execute_generated_sql(
        "mock_order_to_cash",
        sql_result,
        preview_limit=2,
    )
    return schema, selection, blueprint, sql_result, results


def _customer_expected_order_e2o_missing(
    blueprint: ExtractionBlueprint,
) -> ExtractionBlueprint:
    return blueprint.model_copy(
        update={
            "object_mappings": [
                mapping.model_copy(
                    update={
                        "object_role": "context",
                        "expected_lifecycle_coverage": ["Order Created"],
                    }
                )
                if mapping.object_type == "Customer"
                else mapping
                for mapping in blueprint.object_mappings
            ],
            "event_to_object_mappings": [
                mapping
                for mapping in blueprint.event_to_object_mappings
                if (mapping.event_type, mapping.object_type)
                != ("Order Created", "Customer")
            ],
        }
    )


def _venue_fanout_blueprint() -> ExtractionBlueprint:
    return ExtractionBlueprint(
        target_process="Venue Operations End-to-End",
        extraction_scope="Session event linked to all participating athletes.",
        object_mappings=[
            ObjectMapping(
                object_type="CompetitionSession",
                source_table="competition_sessions",
                object_id_expression=(
                    "'session-' || "
                    "CAST(competition_sessions.session_id AS TEXT)"
                ),
                object_role="primary",
            ),
            ObjectMapping(
                object_type="Athlete",
                source_table="athletes",
                object_id_expression=(
                    "'athlete-' || CAST(athletes.athlete_id AS TEXT)"
                ),
                object_role="participating",
                expected_lifecycle_coverage=["Shuttle Departed"],
            ),
        ],
        event_mappings=[
            EventMapping(
                event_type="Shuttle Departed",
                activity_label="Shuttle Departed",
                source_table="competition_sessions",
                event_id_expression=(
                    "'shuttle-' || "
                    "CAST(competition_sessions.session_id AS TEXT)"
                ),
                timestamp_expression="competition_sessions.shuttle_departure_at",
                where_condition=(
                    "competition_sessions.shuttle_departure_at IS NOT NULL"
                ),
            )
        ],
        event_to_object_mappings=[
            EventObjectMapping(
                event_type="Shuttle Departed",
                object_type="CompetitionSession",
                object_id_expression=(
                    "'session-' || "
                    "CAST(competition_sessions.session_id AS TEXT)"
                ),
                qualifier="departs from",
            ),
            EventObjectMapping(
                event_type="Shuttle Departed",
                object_type="Athlete",
                object_id_expression=(
                    "'athlete-' || CAST(athletes.athlete_id AS TEXT)"
                ),
                qualifier="transports",
                join_path="session_to_athletes",
            ),
        ],
        object_to_object_mappings=[],
        attribute_mappings=[],
        join_paths=[
            JoinPath(
                name="session_to_athletes",
                base_table="competition_sessions",
                joins=[
                    JoinStep(
                        table="athletes",
                        condition=(
                            "athletes.session_id = "
                            "competition_sessions.session_id"
                        ),
                        join_type="left",
                    )
                ],
            )
        ],
        filters=[],
        assumptions=[],
        uncertainties=[],
    )


def _result(
    results: list[SQLExecutionResult],
    table_name: str,
) -> SQLExecutionResult:
    return next(
        result
        for result in results
        if result.intermediate_table_name == table_name
    )
