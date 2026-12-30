"""Literal source references are preserved without clock/business assumptions."""

import copy
import json
import sqlite3

import pytest

from app.agents.blueprint_delta import BlueprintDelta, BlueprintDraft, merge_delta
from app.agents.sql_generation import SQLGenerationAgent
from app.domain.models import (
    AddO2OMappingOperation,
    BlueprintComponentReplacement,
    ColumnInfo,
    CoverageDecision,
    ExtractionBlueprint,
    ForeignKeyInfo,
    InferredRelationEvidence,
    ObjectMapping,
    ProcessCandidate,
    ProcessSelection,
    RepairPlan,
    SchemaContext,
    SQLExecutionResult,
    TableInfo,
    UpdateO2ORelationSemanticsOperation,
)
from app.domain.source_identity import source_key_expression
from app.evidence.agent3_loop import (
    _complete_source_key_references,
    _component_payloads,
)
from app.evidence.models import PartialBlueprintProposal
from app.validation.blueprint_repair import apply_blueprint_repair_plan
from app.validation.materialized_data import MaterializedDataValidator
from app.validation.schema_evidence import build_schema_evidence_catalog
from app.validation.source_reference_o2o import apply_source_reference_o2o
from app.validation.validators import BlueprintConsistencyValidator


def _fixture(*, self_fk=False, fields=("q7",), nullable=True):
    target = "x1" if self_fk else "x2"
    tables = [
        TableInfo(
            name="x1",
            primary_key=["k0"],
            columns=[
                ColumnInfo(name="k0", data_type="INTEGER", nullable=False),
                *(
                    ColumnInfo(name=f, data_type="INTEGER", nullable=nullable)
                    for f in fields
                ),
            ],
        )
    ]
    if not self_fk:
        tables.append(
            TableInfo(
                name="x2",
                primary_key=["k0"],
                columns=[ColumnInfo(name="k0", data_type="INTEGER", nullable=False)],
            )
        )
    schema = SchemaContext(
        tables=tables,
        foreign_keys=[
            ForeignKeyInfo(
                source_table="x1",
                source_columns=[f],
                target_table=target,
                target_columns=["k0"],
            )
            for f in fields
        ],
    )
    blueprint = ExtractionBlueprint(
        target_process="Opaque source",
        extraction_scope="No clock required for keys.",
        object_mappings=[
            ObjectMapping(
                object_type=t.name,
                source_table=t.name,
                object_id_expression=t.name + ".k0",
                namespace_id=True,
            )
            for t in tables
        ],
        event_mappings=[],
        event_to_object_mappings=[],
        object_to_object_mappings=[],
        attribute_mappings=[],
        join_paths=[],
        filters=[],
        assumptions=[],
        uncertainties=[],
    )
    selection = ProcessSelection(
        selected_process_name=blueprint.target_process,
        selection_mode="automatic",
        justification="Synthetic key evidence.",
        selected_candidate=ProcessCandidate(
            name=blueprint.target_process,
            description="Opaque source keys.",
            relevant_tables=[t.name for t in tables],
            main_object_types=[],
            possible_event_types=[],
            confidence=1.0,
        ),
    )
    return schema, blueprint, selection


def _apply(schema, blueprint, selection):
    return apply_source_reference_o2o(
        schema, blueprint, selection, build_schema_evidence_catalog(schema)
    )


def _execute(schema, blueprint, rows):
    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row
    try:
        for table in schema.tables:
            columns = ",".join(c.name + " INTEGER" for c in table.columns)
            connection.execute(f"CREATE TABLE {table.name} ({columns})")
            for row in rows.get(table.name, []):
                connection.execute(
                    f"INSERT INTO {table.name} VALUES ({','.join('?' for _ in row)})",
                    row,
                )
        sql = SQLGenerationAgent().run(schema, blueprint)
        results = []
        for index, statement in enumerate(sql.extraction_plan.statements):
            records = [dict(row) for row in connection.execute(statement.sql)]
            results.append(
                SQLExecutionResult(
                    statement_index=index,
                    sql=statement.sql,
                    success=True,
                    intermediate_table_name=statement.intermediate_table,
                    materialized_rows=records,
                    row_count=len(records),
                    execution_time_ms=0,
                )
            )
        return sql, results
    finally:
        connection.close()


def _relation_rows(results):
    return next(
        r.materialized_rows
        for r in results
        if r.intermediate_table_name == "object_object_relations"
    )


def test_opaque_direct_key_without_event_clock_uses_literal_field_and_real_catalog():
    schema, original, selection = _fixture()
    before = original.model_dump(mode="json")
    blueprint, audit = _apply(schema, original, selection)
    mapping = blueprint.object_to_object_mappings[0]
    assert mapping.relation_type.startswith("reference_via_q7_")
    assert mapping.target_object_id_expression == "x1.q7"
    assert mapping.predicate_namespace_version == "domain:1.0"
    assert mapping.semantic_basis == "source_reference"
    assert (
        mapping.path_candidate_id
        in build_schema_evidence_catalog(schema).available_evidence_ids
    )
    assert (
        "business predicate and temporal persistence are unknown"
        in mapping.relation_description
    )
    assert not any(
        i.code.startswith("o2o_") or i.blocking
        for i in BlueprintConsistencyValidator().validate(schema, blueprint)
    )
    assert audit["added_mapping_count"] == 1
    assert audit["provider_calls"] == audit["queries"] == 0
    assert original.model_dump(mode="json") == before
    assert blueprint.event_mappings == []


def test_parallel_self_keys_preserve_direction_qualifiers_and_nulls():
    schema, original, selection = _fixture(self_fk=True, fields=("q7", "q8"))
    blueprint, audit = _apply(schema, original, selection)
    assert audit["added_mapping_count"] == 2
    assert len({m.relation_type for m in blueprint.object_to_object_mappings}) == 2
    assert not any(
        i.code.startswith("o2o_") or i.blocking
        for i in BlueprintConsistencyValidator().validate(schema, blueprint)
    )
    sql, results = _execute(
        schema, blueprint, {"x1": [(1, 2, 3), (2, None, None), (3, 1, None)]}
    )
    rows = _relation_rows(results)
    assert {(row["object_id_1"], row["object_id_2"]) for row in rows} == {
        ("2:x1:1", "2:x1:2"),
        ("2:x1:1", "2:x1:3"),
        ("2:x1:3", "2:x1:1"),
    }
    assert len(rows) == 3
    assert not any(
        i.blocking
        for i in MaterializedDataValidator().validate(schema, blueprint, sql, results)
    )


def test_declared_key_orphan_is_not_dropped_or_claimed_valid():
    schema, original, selection = _fixture()
    blueprint, _ = _apply(schema, original, selection)
    sql, results = _execute(
        schema, blueprint, {"x1": [(1, 99), (2, None)], "x2": [(1,)]}
    )
    assert len(_relation_rows(results)) == 1
    assert _relation_rows(results)[0]["object_id_2"] == "2:x2:99"
    assert any(
        i.blocking and "dangling" in i.code
        for i in MaterializedDataValidator().validate(schema, blueprint, sql, results)
    )


def _inferred(**changes):
    values = dict(
        evidence_id="inferred:x1:q7:x2:k0",
        source_table="x1",
        source_columns=["q7"],
        target_table="x2",
        target_columns=["k0"],
        value_inclusion_ratio=1.0,
        matching_distinct_values=1,
        source_distinct_values=1,
        source_non_null_rows=2,
        target_non_null_rows=1,
        source_null_rate=0.0,
        target_null_rate=0.0,
        source_unique=False,
        target_unique=True,
        composite_key_compatible=True,
        relationship="many_to_one",
        potential_fan_out_risk=False,
        name_compatibility=0.0,
        confidence="high",
        automatic_path_eligible=True,
    )
    return InferredRelationEvidence(**(values | changes))


def test_only_fully_verified_inferred_identity_is_eligible_not_name_similarity():
    schema, original, selection = _fixture()
    schema.foreign_keys = []
    schema.inferred_relations = [_inferred()]
    blueprint, audit = _apply(schema, original, selection)
    assert len(blueprint.object_to_object_mappings) == 1
    assert audit["decisions"][0]["basis"] == "inferred_value_profile"
    for changes in (
        {"value_inclusion_ratio": 0.5},
        {"target_unique": False},
        {"source_non_null_rows": 0},
        {"potential_fan_out_risk": True},
    ):
        schema.inferred_relations = [_inferred(**changes)]
        result, audit = _apply(schema, original, selection)
        assert result.object_to_object_mappings == []
        assert audit["decisions"][0]["reason"] == "inferred_key_not_fully_verified"


def test_existing_authored_predicate_and_qualified_roles_not_replaced_or_credited():
    schema, original, selection = _fixture()
    first, _ = _apply(schema, original, selection)
    authored = first.object_to_object_mappings[0].model_copy(
        update={
            "qualifier": "member_of",
            "relation_type": "member_of",
            "inverse_relation_type": "has_member",
            "predicate_namespace_version": "1.0",
            "semantic_basis": None,
        }
    )
    original.object_to_object_mappings = [authored]
    schema.metadata.clear()
    result, audit = _apply(schema, original, selection)
    assert result.object_to_object_mappings == [authored]
    assert audit["added_mapping_count"] == 0
    assert audit["represented_key_count"] == 1
    result2, audit2 = _apply(schema, result, selection)
    assert result2 == result
    assert audit2["added_this_pass_count"] == 0
    assert result2.object_to_object_mappings[0].semantic_basis is None


def test_full_provider_reply_cannot_erase_controller_owned_literal_annotation(tmp_path):
    schema, original, selection = _fixture()
    completed, _ = _apply(schema, original, selection)
    provider = completed.model_copy(
        update={
            "object_to_object_mappings": [
                mapping.model_copy(update={"semantic_basis": None})
                for mapping in completed.object_to_object_mappings
            ]
        }
    )
    before = provider.model_dump(mode="json")
    corrected, audit = _apply(schema, provider, selection)
    assert audit["added_this_pass_count"] == 0
    assert audit["annotation_restore_count"] == 1
    assert len(corrected.object_to_object_mappings) == 1
    assert corrected.object_to_object_mappings[0].semantic_basis == "source_reference"
    assert provider.model_dump(mode="json") == before
    plan = BlueprintDraft(
        partial_blueprint_proposal=PartialBlueprintProposal.from_blueprint(provider),
        finalize=True,
        rationale="Full reply omitted optional source annotation.",
    ).to_envelope("sha256:" + "0" * 64)
    restored = _complete_source_key_references(
        plan, schema, build_schema_evidence_catalog(schema), selection, tmp_path
    )
    assert restored.plan_id != plan.plan_id
    assert restored.executable_blueprint.object_to_object_mappings[
        0
    ].semantic_basis == ("source_reference")
    assert restored.executable_blueprint.object_to_object_mappings == (
        restored.partial_blueprint_proposal.object_to_object_mappings
    )
    # The predicate's spelling is never sufficient to establish ownership.
    schema.metadata.clear()
    unowned, audit = _apply(schema, provider, selection)
    assert audit["annotation_restore_count"] == 0
    assert unowned.object_to_object_mappings[0].semantic_basis is None


@pytest.mark.parametrize(
    "ambiguity", ["multiple_objects", "transform", "missing_object", "out_of_scope"]
)
def test_unsupported_ambiguous_or_excluded_endpoints_are_explicitly_deferred(ambiguity):
    schema, blueprint, selection = _fixture()
    if ambiguity == "multiple_objects":
        blueprint.object_mappings.append(
            blueprint.object_mappings[1].model_copy(update={"object_type": "other"})
        )
    elif ambiguity == "transform":
        blueprint.object_mappings[1].object_id_expression = "x2.k0 + 1"
    elif ambiguity == "missing_object":
        blueprint.object_mappings = blueprint.object_mappings[:1]
    else:
        blueprint.coverage_decisions = [
            CoverageDecision(
                item_id="relation:x1.q7->x2.k0",
                disposition="excluded",
                basis="outside_scope",
                rationale="Explicit analyst restriction.",
                evidence_references=["column:x1.q7"],
            )
        ]
    result, audit = _apply(schema, blueprint, selection)
    assert result.object_to_object_mappings == []
    assert audit["deferred_key_count"] == 1
    assert audit["decisions"][0]["reason"]


def test_declared_parallel_columns_not_collapsed_by_equal_shortest_paths():
    schema, blueprint, selection = _fixture(fields=("q7", "q8"))
    result, audit = _apply(schema, blueprint, selection)
    assert audit["added_mapping_count"] == 2
    assert not any(
        i.code.startswith("o2o_") or i.blocking
        for i in BlueprintConsistencyValidator().validate(schema, result)
    )
    paths = {m.path_candidate_id for m in result.object_to_object_mappings}
    assert len(paths) == 2


def test_composite_full_key_recipe_supports_nonnullable_fk_and_defers_nullable_recipe():
    schema, blueprint, selection = _fixture(nullable=False)
    schema.tables[0].columns.append(
        ColumnInfo(name="q8", data_type="INTEGER", nullable=False)
    )
    schema.tables[1].columns.append(
        ColumnInfo(name="k1", data_type="INTEGER", nullable=False)
    )
    schema.tables[1].primary_key = ["k0", "k1"]
    schema.foreign_keys[0] = schema.foreign_keys[0].model_copy(
        update={
            "source_columns": ["q7", "q8"],
            "target_columns": ["k0", "k1"],
        }
    )
    blueprint.object_mappings[1].object_id_expression = source_key_expression(
        "x2", ["k0", "k1"]
    )
    result, audit = _apply(schema, blueprint, selection)
    assert audit["added_mapping_count"] == 1
    assert not any(
        i.blocking for i in BlueprintConsistencyValidator().validate(schema, result)
    )
    _, results = _execute(schema, result, {"x1": [(1, 2, 3)], "x2": [(2, 3)]})
    objects = next(
        r.materialized_rows for r in results if r.intermediate_table_name == "objects"
    )
    assert _relation_rows(results)[0]["object_id_2"] == next(
        row["object_id"] for row in objects if row["object_type"] == "x2"
    )
    schema.tables[0].columns[-1].nullable = True
    result, audit = _apply(schema, blueprint, selection)
    assert result.object_to_object_mappings == []
    assert (
        audit["decisions"][0]["reason"]
        == "nullable_composite_serializer_requires_null_binding"
    )


def test_controller_envelope_is_consistent_audited_and_preserves_parallel_delta(
    tmp_path,
):
    schema, blueprint, selection = _fixture(self_fk=True, fields=("q7", "q8"))
    plan = BlueprintDraft(
        partial_blueprint_proposal=PartialBlueprintProposal.from_blueprint(blueprint),
        finalize=True,
        rationale="Provider draft.",
    ).to_envelope("sha256:" + "0" * 64)
    completed = _complete_source_key_references(
        plan, schema, build_schema_evidence_catalog(schema), selection, tmp_path
    )
    assert completed.executable_blueprint.object_to_object_mappings == (
        completed.partial_blueprint_proposal.object_to_object_mappings
    )
    assert (
        json.loads((tmp_path / "source_reference_o2o_audit.json").read_text())[
            "provider_calls"
        ]
        == 0
    )
    components = _component_payloads(completed.partial_blueprint_proposal)
    key = "o2o:x1:x1:2"
    updated = copy.deepcopy(components[key])
    updated["relation_description"] = (
        "Literal source reference, with inspected analyst description."
    )
    revised = merge_delta(
        completed,
        BlueprintDelta(
            replacements=[
                BlueprintComponentReplacement(component_key=key, value=updated)
            ],
            finalize=True,
            rationale="One precise component.",
        ),
        "sha256:" + "1" * 64,
    )
    assert (
        revised.partial_blueprint_proposal.object_to_object_mappings[0]
        == (completed.partial_blueprint_proposal.object_to_object_mappings[0])
    )
    assert (
        revised.partial_blueprint_proposal.object_to_object_mappings[
            1
        ].relation_description
        == updated["relation_description"]
    )


def test_additive_repair_keeps_qualifiers_and_rejects_ambiguous_pair_edit():
    schema, blueprint, selection = _fixture(self_fk=True)
    first, _ = _apply(schema, blueprint, selection)
    mapping = first.object_to_object_mappings[0]
    alternative = mapping.model_copy(
        update={"qualifier": "other", "relation_type": "other"}
    )
    repaired, _ = apply_blueprint_repair_plan(
        first,
        RepairPlan(
            target_artifact="extraction_blueprint",
            reason="Different exact source role.",
            operations=[
                AddO2OMappingOperation(operation="add_o2o_mapping", mapping=alternative)
            ],
        ),
    )
    assert len(repaired.object_to_object_mappings) == 2
    with pytest.raises(ValueError, match="multiple qualified mappings"):
        apply_blueprint_repair_plan(
            repaired,
            RepairPlan(
                target_artifact="extraction_blueprint",
                reason="Ambiguous edit.",
                operations=[
                    UpdateO2ORelationSemanticsOperation(
                        operation="update_o2o_relation_semantics",
                        source_object_type="x1",
                        target_object_type="x1",
                        predicate_namespace_version="1.0",
                        relation_type="references",
                        inverse_relation_type="referenced_by",
                        canonical_direction="forward",
                        relation_description="Not precise enough.",
                        reason="Test.",
                    )
                ],
            ),
        )
