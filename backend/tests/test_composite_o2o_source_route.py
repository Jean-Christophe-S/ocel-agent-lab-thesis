"""Composite source IDs never become scalar fragments to obtain an O2O edge."""

import sqlite3

import pytest
from pydantic import ValidationError

from app.agents.sql_generation import SQLGenerationAgent
from app.agents.validation_repair import ValidationRepairAgent
from app.domain.models import (
    ColumnInfo,
    EventMapping,
    EventObjectMapping,
    ExplicitRelationSource,
    ExtractionBlueprint,
    ForeignKeyInfo,
    NormalizeO2OEndpointsOperation,
    ObjectMapping,
    ObjectObjectMapping,
    ProcessCandidate,
    ProcessSelection,
    SchemaContext,
    SQLExecutionResult,
    TableInfo,
    TimeContract,
)
from app.domain.source_identity import source_key_expression
from app.llm.providers import MockProvider
from app.validation.blueprint_repair import (
    DeterministicBlueprintRepairer,
    apply_blueprint_repair_plan,
    deterministic_evidence_guided_repair_plan,
)
from app.validation.hybrid_blueprint_repair import (
    validate_and_apply_hybrid_blueprint_plan,
)
from app.validation.materialized_data import MaterializedDataValidator
from app.validation.repair_taxonomy import blueprint_repair_decision
from app.validation.timestamps import normalize_timestamp
from app.validation.validators import BlueprintConsistencyValidator


def fixture():
    schema = SchemaContext(
        tables=[
            TableInfo(
                name="x1",
                primary_key=["k", "r"],
                columns=[
                    ColumnInfo(name="k", data_type="TEXT", nullable=False),
                    ColumnInfo(name="r", data_type="INTEGER", nullable=False),
                    ColumnInfo(name="occurred_at", data_type="TEXT", nullable=False),
                ],
            ),
            TableInfo(
                name="x2",
                primary_key=["id"],
                columns=[
                    ColumnInfo(name="id", data_type="INTEGER", nullable=False),
                ],
            ),
        ],
        foreign_keys=[
            ForeignKeyInfo(
                source_table="x1",
                source_columns=["r"],
                target_table="x2",
                target_columns=["id"],
            )
        ],
    )
    identity = source_key_expression("x1", ["k", "r"])
    blueprint = ExtractionBlueprint(
        target_process="Opaque source",
        extraction_scope="x1 and x2",
        object_mappings=[
            ObjectMapping(
                object_type="Child",
                source_table="x1",
                object_id_expression=identity,
                namespace_id=True,
            ),
            ObjectMapping(
                object_type="Parent",
                source_table="x2",
                object_id_expression="x2.id",
                namespace_id=True,
            ),
        ],
        event_mappings=[
            EventMapping(
                event_type="Observed",
                activity_label="Observed",
                source_table="x1",
                event_id_expression="'e:' || " + identity,
                event_source_key_expression=identity,
                timestamp_expression="x1.occurred_at",
                time_contract=TimeContract(
                    encoding="iso8601",
                    timezone="UTC",
                    justification="Observed UTC source timestamps in fixture.",
                ),
            )
        ],
        event_to_object_mappings=[
            EventObjectMapping(
                event_type="Observed",
                object_type="Child",
                object_id_expression=identity,
                qualifier="primary",
                qualifier_kind="object_role",
                role_namespace_version="1.0",
                role_key="primary",
            )
        ],
        object_to_object_mappings=[
            ObjectObjectMapping(
                source_object_type="Child",
                target_object_type="Parent",
                source_object_id_expression=identity,
                target_object_id_expression="x1.r",
                relation_source=ExplicitRelationSource(
                    source_table="x1",
                    source_column="k",
                    target_column="r",
                    evidence_references=[
                        "column:x1.k",
                        "column:x1.r",
                        "source-key:x1:k+r",
                    ],
                ),
                qualifier="references",
                semantic_basis="source_reference",
                predicate_namespace_version="1.0",
                relation_type="references",
                inverse_relation_type="referenced_by",
                canonical_direction="forward",
                relation_description=(
                    "Literal directed source field, business meaning unverified."
                ),
            )
        ],
        attribute_mappings=[],
        join_paths=[],
        filters=[],
        assumptions=[],
        uncertainties=[],
    )
    selection = ProcessSelection(
        selected_process_name=blueprint.target_process,
        selection_mode="automatic",
        justification="Grounded fixture.",
        selected_candidate=ProcessCandidate(
            name=blueprint.target_process,
            description="Opaque source.",
            relevant_tables=["x1", "x2"],
            main_object_types=[],
            possible_event_types=[],
            confidence=1,
        ),
    )
    return schema, blueprint, selection


def endpoint_issues(schema, blueprint):
    return [
        issue
        for issue in BlueprintConsistencyValidator().validate(schema, blueprint)
        if issue.code == "o2o_source_object_id_incompatible"
    ]


def test_grounded_conversion_preserves_full_id_and_scalar_contract():
    schema, blueprint, selection = fixture()
    before = blueprint.model_dump(mode="json")
    issues = endpoint_issues(schema, blueprint)
    assert len(issues) == 1
    assert (
        blueprint_repair_decision(
            issues[0], schema_context=schema, blueprint=blueprint
        ).strategy
        == "deterministic_patch"
    )
    plan = deterministic_evidence_guided_repair_plan(
        schema, blueprint, issues, process_selection=selection
    )
    operation = plan.operations[0]
    assert operation.clear_relation_source
    assert operation.join_path is None
    assert operation.target_object_id_expression == "x1.r"
    application = validate_and_apply_hybrid_blueprint_plan(
        schema, selection, blueprint, issues, plan
    )
    repaired = application.repaired_blueprint
    mapping = repaired.object_to_object_mappings[0]
    assert mapping.relation_source is None
    assert (
        mapping.source_object_id_expression
        == blueprint.object_mappings[0].object_id_expression
    )
    assert mapping.semantic_basis == "source_reference"
    assert mapping.qualifier == "references"
    assert repaired.join_paths == []
    assert not any(
        issue.blocking
        for issue in BlueprintConsistencyValidator().validate(schema, repaired)
    )
    assert blueprint.model_dump(mode="json") == before
    assert (
        deterministic_evidence_guided_repair_plan(
            schema, repaired, endpoint_issues(schema, repaired)
        ).operations
        == []
    )


def execute(schema, blueprint, owner=2):
    with sqlite3.connect(":memory:") as connection:
        connection.row_factory = sqlite3.Row
        connection.create_function(
            "ocel_timestamp", 2, normalize_timestamp, deterministic=True
        )
        connection.execute("CREATE TABLE x1(k TEXT,r INTEGER,occurred_at TEXT)")
        connection.execute("CREATE TABLE x2(id INTEGER)")
        connection.executemany(
            "INSERT INTO x1 VALUES(?,?,?)",
            [
                ("same", 1, "2026-01-01T00:00:00Z"),
                ("same", owner, "2026-01-02T00:00:00Z"),
            ],
        )
        connection.executemany("INSERT INTO x2 VALUES(?)", [(1,), (2,)])
        sql = SQLGenerationAgent().run(schema, blueprint)
        results = []
        for index, statement in enumerate(sql.extraction_plan.statements):
            values = [dict(row) for row in connection.execute(statement.sql)]
            results.append(
                SQLExecutionResult(
                    statement_index=index,
                    sql=statement.sql,
                    success=True,
                    intermediate_table_name=statement.intermediate_table,
                    materialized_rows=values,
                    row_count=len(values),
                    execution_time_ms=0,
                )
            )
        return sql, results


@pytest.mark.parametrize("orphan", [False, True])
def test_complete_materialization_preserves_membership_and_orphans(orphan):
    schema, blueprint, selection = fixture()
    plan = deterministic_evidence_guided_repair_plan(
        schema,
        blueprint,
        endpoint_issues(schema, blueprint),
        process_selection=selection,
    )
    repaired, _changes = apply_blueprint_repair_plan(blueprint, plan)
    sql, results = execute(schema, repaired, owner=99 if orphan else 2)
    relations = next(
        r.materialized_rows
        for r in results
        if r.intermediate_table_name == "object_object_relations"
    )
    assert len(relations) == 2
    assert (
        len({r["object_id_1"] for r in relations}) == 2
    )  # same scalar k, two complete IDs
    assert all(r["object_id_1"].startswith("5:Child:") for r in relations)
    assert all(r["object_id_2"].startswith("6:Parent:") for r in relations)
    issues = MaterializedDataValidator().validate(schema, repaired, sql, results)
    assert any(issue.blocking for issue in issues) == orphan
    if orphan:
        assert any(r["object_id_2"] == "6:Parent:99" for r in relations)


@pytest.mark.parametrize(
    "fault",
    [
        "fragment",
        "transformed",
        "wrong_source",
        "forged_citation",
        "wrong_column_citation",
        "no_fk",
        "ambiguous_fk",
        "composite_target",
        "parallel",
        "extra_join",
    ],
)
def test_unsupported_explicit_routes_are_not_normalized_or_repeated(fault):
    schema, blueprint, selection = fixture()
    mapping = blueprint.object_to_object_mappings[0]
    if fault == "fragment":
        mapping.source_object_id_expression = "x1.k"
    elif fault == "transformed":
        blueprint.object_mappings[0].object_id_expression += " || 'invented'"
        mapping.source_object_id_expression = blueprint.object_mappings[
            0
        ].object_id_expression
    elif fault == "wrong_source":
        mapping.relation_source.source_table = "x2"
    elif fault == "forged_citation":
        mapping.relation_source.evidence_references.append("evidence-fabricated")
    elif fault == "wrong_column_citation":
        mapping.relation_source.evidence_references = ["column:x2.id", "column:x1.r"]
    elif fault == "no_fk":
        schema.foreign_keys = []
    elif fault == "ambiguous_fk":
        schema.tables[0].columns.append(ColumnInfo(name="r2", data_type="INTEGER"))
        schema.foreign_keys.append(
            ForeignKeyInfo(
                source_table="x1",
                source_columns=["r2"],
                target_table="x2",
                target_columns=["id"],
            )
        )
    elif fault == "composite_target":
        schema.tables[1].columns.append(ColumnInfo(name="id2", data_type="INTEGER"))
        schema.tables[1].primary_key = ["id", "id2"]
    elif fault == "parallel":
        blueprint.object_to_object_mappings.append(
            mapping.model_copy(update={"qualifier": "another_role"})
        )
    else:
        mapping.path_candidate_id = "invented-path"
    issues = BlueprintConsistencyValidator().validate(schema, blueprint)
    plan = deterministic_evidence_guided_repair_plan(
        schema,
        blueprint,
        [issue for issue in issues if issue.code.startswith("o2o_") and issue.blocking],
        process_selection=selection,
    )
    assert not any(
        operation.operation == "normalize_o2o_endpoints"
        for operation in plan.operations
    )
    for issue in issues:
        if issue.code == "o2o_source_object_id_incompatible":
            assert (
                blueprint_repair_decision(
                    issue, schema_context=schema, blueprint=blueprint
                ).strategy
                != "deterministic_patch"
            )


def test_hybrid_cannot_clear_scalar_recipe_without_its_proof():
    schema, blueprint, selection = fixture()
    issues = endpoint_issues(schema, blueprint)
    plan = deterministic_evidence_guided_repair_plan(
        schema, blueprint, issues, process_selection=selection
    )
    blueprint.object_to_object_mappings[0].relation_source.evidence_references.append(
        "evidence-forged"
    )
    with pytest.raises(ValueError, match="lacks complete declared"):
        validate_and_apply_hybrid_blueprint_plan(
            schema, selection, blueprint, issues, plan
        )


@pytest.mark.parametrize("selected_tables", [["x2"], ["x1"]])
def test_conversion_cannot_erase_inspected_but_unselected_source_scope(selected_tables):
    schema, blueprint, selection = fixture()
    issues = endpoint_issues(schema, blueprint)
    plan = deterministic_evidence_guided_repair_plan(
        schema, blueprint, issues, process_selection=selection
    )
    selection.selected_candidate.relevant_tables = selected_tables
    before = blueprint.model_dump(mode="json")
    with pytest.raises(ValueError, match="cannot expand the selected scope"):
        validate_and_apply_hybrid_blueprint_plan(
            schema, selection, blueprint, issues, plan
        )
    assert blueprint.model_dump(mode="json") == before
    assert not deterministic_evidence_guided_repair_plan(
        schema, blueprint, issues, process_selection=selection
    ).operations
    with pytest.raises(ValueError, match="No deterministic evidence-guided"):
        DeterministicBlueprintRepairer().repair_evidence_guided_semantics(
            schema, blueprint, issues, process_selection=selection
        )


def test_deterministic_conversion_refuses_unknown_selected_scope():
    schema, blueprint, _selection = fixture()
    issues = endpoint_issues(schema, blueprint)
    assert not deterministic_evidence_guided_repair_plan(
        schema, blueprint, issues
    ).operations
    with pytest.raises(ValueError, match="No deterministic evidence-guided"):
        DeterministicBlueprintRepairer().repair_evidence_guided_semantics(
            schema, blueprint, issues
        )


def test_agent_deterministic_conversion_receives_selected_scope_without_model_call():
    schema, blueprint, selection = fixture()
    provider = MockProvider()
    agent = ValidationRepairAgent(provider)
    result = agent.run_blueprint_repair(
        schema,
        blueprint,
        endpoint_issues(schema, blueprint),
        process_selection=selection,
    )
    assert result.repair_plan.operations[0].clear_relation_source
    assert result.history_entry.validation_passed_after_repair
    assert agent.last_trace.execution_mode == "deterministic"


def test_conversion_flag_cannot_request_join_or_omit_proof():
    with pytest.raises(ValidationError, match="requires direct FK-path"):
        NormalizeO2OEndpointsOperation(
            operation="normalize_o2o_endpoints",
            source_object_type="A",
            target_object_type="B",
            source_object_id_expression="x.k",
            target_object_id_expression="x.r",
            clear_relation_source=True,
            reason="No proof.",
        )
