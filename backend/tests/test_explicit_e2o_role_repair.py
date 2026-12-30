from app.agents.sql_generation import SQLGenerationAgent
from app.domain.models import (
    ColumnInfo,
    EventMapping,
    EventObjectMapping,
    ExtractionBlueprint,
    ObjectMapping,
    SchemaContext,
    TableInfo,
)
from app.validation.blueprint_repair import (
    apply_blueprint_repair_plan,
    deterministic_evidence_guided_repair_plan,
)
from app.validation.validators import BlueprintConsistencyValidator


def test_legacy_focal_role_survives_repair_of_a_context_object():
    schema = SchemaContext(
        tables=[
            TableInfo(
                name="observations",
                primary_key=["id"],
                columns=[
                    ColumnInfo(name="id", data_type="TEXT", is_primary_key=True),
                    ColumnInfo(name="time", data_type="TEXT"),
                ],
            )
        ]
    )
    blueprint = ExtractionBlueprint(
        target_process="Observations",
        extraction_scope="All observed specimens",
        object_mappings=[
            ObjectMapping(
                object_type="Specimen",
                source_table="observations",
                object_id_expression="observations.id",
                object_role="context",
            )
        ],
        event_mappings=[
            EventMapping(
                event_type="Measured",
                activity_label="Measured",
                source_table="observations",
                event_id_expression="observations.id",
                event_source_key_expression="observations.id",
                timestamp_expression="observations.time",
            )
        ],
        event_to_object_mappings=[
            EventObjectMapping(
                event_type="Measured",
                object_type="Specimen",
                object_id_expression="observations.id",
                qualifier="subject",
            )
        ],
        object_to_object_mappings=[],
        attribute_mappings=[],
        join_paths=[],
        filters=[],
        assumptions=[],
        uncertainties=[],
    )
    issues = [
        i
        for i in BlueprintConsistencyValidator().validate(schema, blueprint)
        if i.code == "e2o_qualifier_legacy_untyped"
    ]
    assert len(issues) == 1
    plan = deterministic_evidence_guided_repair_plan(schema, blueprint, issues)
    repaired, _ = apply_blueprint_repair_plan(blueprint, plan)
    relation = repaired.event_to_object_mappings[0]
    assert relation.qualifier == relation.role_key == "subject"
    assert relation.qualifier_kind == "object_role"
    sql = SQLGenerationAgent().run(schema, repaired)
    assert any(
        "'subject' AS qualifier" in statement.sql
        for statement in sql.extraction_plan.statements
    )
