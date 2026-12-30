import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.domain.models import (
    AttributeMapping,
    ColumnInfo,
    EventMapping,
    EventObjectMapping,
    ExtractionBlueprint,
    ForeignKeyInfo,
    JoinPath,
    JoinStep,
    ObjectMapping,
    ObjectObjectMapping,
    ProcessCandidate,
    ProcessCandidateList,
    ProcessSelection,
    RepairAttempt,
    RepairHistory,
    SchemaContext,
    SQLExtractionPlan,
    SQLExtractionStatement,
    SQLGenerationResult,
    TableInfo,
    ValidationIssue,
    ValidationReport,
    WorkflowRunMetadata,
    WorkflowRunState,
    standardized_intermediate_tables,
)

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "workflow_artifacts.json"


def load_fixtures() -> dict[str, object]:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def test_example_fixtures_validate_for_each_artifact_model() -> None:
    fixtures = load_fixtures()

    ColumnInfo.model_validate(fixtures["column_info"])
    ForeignKeyInfo.model_validate(fixtures["foreign_key_info"])
    TableInfo.model_validate(fixtures["table_info"])
    SchemaContext.model_validate(fixtures["schema_context"])
    ProcessCandidate.model_validate(fixtures["process_candidate"])
    ProcessCandidateList.model_validate(fixtures["process_candidate_list"])
    ProcessSelection.model_validate(fixtures["process_selection"])
    ExtractionBlueprint.model_validate(fixtures["extraction_blueprint"])
    SQLGenerationResult.model_validate(fixtures["sql_generation_result"])
    ValidationIssue.model_validate(fixtures["validation_issue"])
    ValidationReport.model_validate(fixtures["validation_report"])
    RepairAttempt.model_validate(fixtures["repair_attempt"])
    RepairHistory.model_validate(fixtures["repair_history"])
    WorkflowRunState.model_validate(fixtures["workflow_run_state"])


def test_artifact_json_round_trip() -> None:
    fixtures = load_fixtures()
    state = WorkflowRunState.model_validate(fixtures["workflow_run_state"])

    serialized = state.to_json()
    deserialized = WorkflowRunState.from_json(serialized)

    assert deserialized == state


def test_legacy_run_metadata_drops_only_removed_agent_4_mode() -> None:
    legacy_field = "agent_4_mode"
    payload = {
        "run_id": "legacy-run",
        "dataset_id": "mock_order_to_cash",
        "created_at": "2026-08-18T12:00:00Z",
        "updated_at": "2026-08-18T12:00:00Z",
        "config_snapshot": {},
        "workflow_variant": "mock_agent_workflow",
        "human_in_the_loop": False,
        "max_repair_iterations": 0,
        "status": "completed",
        legacy_field: "deterministic",
    }

    metadata = WorkflowRunMetadata.from_json(json.dumps(payload))

    assert legacy_field not in metadata.model_dump(mode="json")
    with pytest.raises(ValidationError, match="extra_forbidden"):
        WorkflowRunMetadata.model_validate({**payload, "unexpected_field": True})


def test_sql_generation_result_still_rejects_llm_mode() -> None:
    with pytest.raises(ValidationError, match="deterministic"):
        SQLGenerationResult.model_validate(
            {
                "mode": "llm",
                "generated_sql_statements": [],
                "intermediate_tables": [],
            }
        )


def test_legacy_column_info_loads_without_a_profile() -> None:
    column = ColumnInfo.model_validate(
        {
            "name": "order_id",
            "data_type": "INTEGER",
            "is_primary_key": True,
            "metadata": {},
        }
    )

    assert column.profile is None


@pytest.mark.parametrize(
    ("raw_join_type", "normalized_join_type"),
    [
        (None, None),
        ("inner", "inner"),
        (" INNER ", "inner"),
        ("LEFT", "left"),
        ("left   outer", "left outer"),
    ],
)
def test_join_step_accepts_and_normalizes_supported_join_types(
    raw_join_type: str | None,
    normalized_join_type: str | None,
) -> None:
    join = JoinStep(
        table="orders",
        condition="orders.customer_id = customers.customer_id",
        join_type=raw_join_type,
    )

    assert join.join_type == normalized_join_type


def test_join_step_rejects_unsupported_join_type_before_compilation() -> None:
    with pytest.raises(ValidationError, match="inner|left"):
        JoinStep(
            table="orders",
            condition="orders.customer_id = customers.customer_id",
            join_type="cross",
        )


def test_valid_extraction_blueprint_uses_explicit_mapping_contract() -> None:
    blueprint = ExtractionBlueprint(
        target_process="Order fulfillment",
        extraction_scope="Order creation through item addition.",
        object_mappings=[
            ObjectMapping(
                object_type="Order",
                source_table="orders",
                object_id_expression="orders.order_id",
            ),
            ObjectMapping(
                object_type="OrderItem",
                source_table="order_items",
                object_id_expression="order_items.order_item_id",
            ),
        ],
        event_mappings=[
            EventMapping(
                event_type="Item Added",
                activity_label="Item Added",
                source_table="order_items",
                event_id_expression="order_items.order_item_id",
                timestamp_expression="order_items.created_at",
                where_condition="order_items.cancelled_at IS NULL",
            )
        ],
        event_to_object_mappings=[
            EventObjectMapping(
                event_type="Item Added",
                object_type="OrderItem",
                object_id_expression="order_items.order_item_id",
                qualifier="creates",
            )
        ],
        object_to_object_mappings=[
            ObjectObjectMapping(
                source_object_type="OrderItem",
                target_object_type="Order",
                source_object_id_expression="order_items.order_item_id",
                target_object_id_expression="order_items.order_id",
                qualifier="belongs_to",
                join_path="order_to_items",
            )
        ],
        attribute_mappings=[
            AttributeMapping(
                target_scope="object",
                target_type="OrderItem",
                attribute_name="quantity",
                source_expression="order_items.quantity",
            ),
            AttributeMapping(
                target_scope="event",
                target_type="Item Added",
                attribute_name="unit_price",
                source_expression="order_items.unit_price",
            )
        ],
        join_paths=[
            JoinPath(
                name="order_to_items",
                base_table="orders",
                joins=[
                    JoinStep(
                        table="order_items",
                        condition="orders.order_id = order_items.order_id",
                        join_type="left",
                    )
                ],
            )
        ],
        filters=["orders.is_test = false"],
        assumptions=["created_at is the item creation time"],
        uncertainties=["Cancelled items may be incomplete"],
    )

    serialized = json.loads(blueprint.to_json())

    assert serialized["object_mappings"][0]["object_type"] == "Order"
    assert serialized["join_paths"][0]["joins"][0]["table"] == "order_items"
    assert serialized["attribute_mappings"][1]["target_scope"] == "event"
    assert serialized["attribute_mappings"][1]["target_type"] == "Item Added"
    assert "object_types" not in serialized


def test_sql_extraction_plan_defines_standardized_intermediate_tables() -> None:
    plan = SQLExtractionPlan(
        statements=[
            SQLExtractionStatement(
                intermediate_table="events",
                sql=(
                    "-- intermediate_table: events\n"
                    "SELECT 'event-1' AS event_id, "
                    "'Order Created' AS event_type, "
                    "'Order Created' AS activity, "
                    "'2026-01-01T00:00:00Z' AS timestamp, "
                    "'orders' AS source_table, "
                    "'1' AS source_pk"
                ),
            )
        ],
    )

    table_columns = {
        table.name: table.columns for table in plan.intermediate_tables
    }

    assert table_columns == {
        "events": [
            "event_id",
            "event_type",
            "activity",
            "timestamp",
            "source_table",
            "source_pk",
        ],
        "objects": ["object_id", "object_type", "source_table", "source_pk"],
        "event_object_relations": [
            "event_id",
            "object_id",
            "object_type",
            "qualifier",
        ],
        "object_object_relations": [
            "object_id_1",
            "object_type_1",
            "object_id_2",
            "object_type_2",
            "qualifier",
        ],
        "event_attributes": ["event_id", "attribute_name", "attribute_value"],
        "object_attributes": [
            "object_id",
            "object_type",
            "attribute_name",
            "attribute_value",
        ],
    }


def test_sql_extraction_statement_requires_intermediate_table_tag() -> None:
    with pytest.raises(ValidationError, match="intermediate_table: events"):
        SQLExtractionStatement(
            intermediate_table="events",
            sql="SELECT 'event-1' AS event_id",
        )


def test_sql_generation_result_keeps_legacy_fields_with_optional_plan() -> None:
    legacy_result = SQLGenerationResult(
        mode="deterministic",
        generated_sql_statements=[
            "-- intermediate_table: events\nSELECT 'event-1' AS event_id"
        ],
    )
    plan = SQLExtractionPlan(
        statements=[
            SQLExtractionStatement(
                intermediate_table="objects",
                sql=(
                    "-- intermediate_table: objects\n"
                    "SELECT 'order-1' AS object_id, "
                    "'Order' AS object_type, "
                    "'orders' AS source_table, "
                    "'1' AS source_pk"
                ),
            )
        ],
    )
    result_with_plan = SQLGenerationResult(
        mode="deterministic",
        generated_sql_statements=[statement.sql for statement in plan.statements],
        intermediate_tables=standardized_intermediate_tables(),
        extraction_plan=plan,
    )

    assert legacy_result.extraction_plan is None
    assert result_with_plan.extraction_plan == plan


def test_extraction_blueprint_rejects_unknown_mapping_reference() -> None:
    blueprint = dict(load_fixtures()["extraction_blueprint"])
    blueprint["event_to_object_mappings"] = [
        {
            "event_type": "Order Created",
            "object_type": "UnknownObject",
            "object_id_expression": "orders.order_id",
            "qualifier": "creates",
        }
    ]

    with pytest.raises(ValidationError, match="unknown object type"):
        ExtractionBlueprint.model_validate(blueprint)


def test_extraction_blueprint_migrates_legacy_persisted_contract() -> None:
    legacy_blueprint = {
        "target_process": "Order fulfillment",
        "object_types": [
            {
                "name": "Order",
                "source_tables": ["orders"],
                "id_columns": ["orders.order_id"],
            }
        ],
        "event_types": [
            {"name": "Order Created", "source_tables": ["orders"]}
        ],
        "timestamp_mappings": [
            {
                "event_type": "Order Created",
                "source_table": "orders",
                "source_column": "created_at",
                "timezone": "UTC",
            }
        ],
        "event_to_object_relations": [
            {
                "event_type": "Order Created",
                "object_type": "Order",
                "relation_type": "creates",
                "source_columns": ["orders.order_id"],
            }
        ],
        "object_to_object_relations": [],
        "attribute_mappings": [],
        "join_paths": [],
        "assumptions": ["created_at represents order creation"],
        "uncertainties": [],
    }

    blueprint = ExtractionBlueprint.model_validate(legacy_blueprint)
    serialized = json.loads(blueprint.to_json())

    assert blueprint.object_mappings[0].object_type == "Order"
    assert blueprint.event_mappings[0].timestamp_expression == "orders.created_at"
    assert "object_types" not in serialized
    assert "object_mappings" in serialized


def test_artifact_json_file_round_trip(tmp_path: Path) -> None:
    fixtures = load_fixtures()
    report = ValidationReport.model_validate(fixtures["validation_report"])
    output_path = tmp_path / "validation-report.json"

    report.to_json_file(output_path)
    loaded = ValidationReport.from_json_file(output_path)

    assert loaded == report
    assert loaded.has_blocking_issues is True
    assert [issue.issue_id for issue in loaded.all_issues] == ["sql-001", "sem-001"]


def test_process_candidate_confidence_must_be_probability() -> None:
    fixtures = load_fixtures()
    candidate = dict(fixtures["process_candidate"])
    candidate["confidence"] = 1.5

    with pytest.raises(ValidationError):
        ProcessCandidate.model_validate(candidate)


def test_process_candidate_list_requires_unique_names() -> None:
    fixtures = load_fixtures()
    candidate = fixtures["process_candidate"]

    with pytest.raises(ValidationError, match="duplicate process candidate names"):
        ProcessCandidateList.model_validate({"candidates": [candidate, candidate]})


def test_process_selection_name_must_match_selected_candidate() -> None:
    fixtures = load_fixtures()
    selection = dict(fixtures["process_selection"])
    selection["selected_process_name"] = "Different process"

    with pytest.raises(ValidationError, match="selected_process_name"):
        ProcessSelection.model_validate(selection)


def test_schema_context_rejects_invalid_foreign_key_reference() -> None:
    fixtures = load_fixtures()
    schema = dict(fixtures["schema_context"])
    schema["foreign_keys"] = [
        {
            "source_table": "unknown_table",
            "source_columns": ["id"],
            "target_table": "orders",
            "target_columns": ["order_id"],
        }
    ]

    with pytest.raises(ValidationError, match="unknown foreign key source table"):
        SchemaContext.model_validate(schema)


def test_foreign_key_column_lists_must_have_equal_length() -> None:
    with pytest.raises(ValidationError, match="same length"):
        ForeignKeyInfo.model_validate(
            {
                "source_table": "order_items",
                "source_columns": ["order_id", "product_id"],
                "target_table": "orders",
                "target_columns": ["order_id"],
            }
        )


def test_validation_report_requires_matching_issue_categories() -> None:
    fixtures = load_fixtures()
    issue = dict(fixtures["validation_issue"])
    issue["category"] = "sql_validation"

    with pytest.raises(
        ValidationError, match="must use category semantic_process_validation"
    ):
        ValidationReport.model_validate({"semantic_process_validation": [issue]})


def test_repair_history_requires_unique_iterations() -> None:
    fixtures = load_fixtures()
    attempt = fixtures["repair_attempt"]

    with pytest.raises(ValidationError, match="duplicate repair iterations"):
        RepairHistory.model_validate({"attempts": [attempt, attempt]})


def test_workflow_run_state_updated_at_cannot_precede_created_at() -> None:
    fixtures = load_fixtures()
    state = dict(fixtures["workflow_run_state"])
    state["created_at"] = "2026-05-14T10:15:00Z"
    state["updated_at"] = "2026-05-14T10:00:00Z"

    with pytest.raises(ValidationError, match="updated_at"):
        WorkflowRunState.model_validate(state)
