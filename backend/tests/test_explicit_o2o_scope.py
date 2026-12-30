"""Explicit pair citations never expand the selected process scope."""

import pytest
from test_source_reference_o2o import _fixture

from app.domain.models import (
    ColumnInfo,
    ExplicitRelationSource,
    ObjectObjectMapping,
    RepairPlan,
    TableInfo,
    ValidationIssue,
)
from app.evidence.agent3_loop import (
    Agent3EvidenceCoordinator,
    Agent3PlanValidationError,
    _component_payloads,
)
from app.evidence.models import BlueprintPlanningEnvelope, PartialBlueprintProposal
from app.evidence.signatures import stable_signature
from app.validation.blueprint_repair import validate_component_scope
from app.validation.hybrid_blueprint_repair import (
    validate_and_apply_hybrid_blueprint_plan,
)
from app.validation.schema_evidence import build_schema_evidence_catalog
from app.validation.validators import BlueprintConsistencyValidator


def _case(selected_bridge):
    schema, blueprint, selection = _fixture()
    schema.tables.append(
        TableInfo(
            name="x3",
            columns=[
                ColumnInfo(name="l", data_type="INTEGER"),
                ColumnInfo(name="r", data_type="INTEGER"),
            ],
        )
    )
    if selected_bridge:
        selection.selected_candidate.relevant_tables.append("x3")

    def pair(table, left, right):
        return ObjectObjectMapping(
            source_object_type="x1",
            target_object_type="x2",
            source_object_id_expression=f"{table}.{left}",
            target_object_id_expression=f"{table}.{right}",
            qualifier="source_pair",
            relation_type="source_pair",
            predicate_namespace_version="domain:1.0",
            inverse_relation_type="inverse_source_pair",
            canonical_direction="forward",
            relation_description="Literal source pair with unverified meaning.",
            relation_source=ExplicitRelationSource(
                source_table=table,
                source_column=left,
                target_column=right,
                evidence_references=[
                    f"column:{table}.{left}",
                    f"column:{table}.{right}",
                ],
            ),
        )

    blueprint.object_to_object_mappings = [pair("x1", "k0", "q7")]
    new_pair = pair("x3", "l", "r")
    revised = blueprint.model_copy(update={"object_to_object_mappings": [new_pair]})
    return schema, selection, blueprint, revised


def _envelope(blueprint):
    return BlueprintPlanningEnvelope(
        plan_id="scoped-source",
        input_artifact_signature=stable_signature("fixture-signature"),
        partial_blueprint_proposal=PartialBlueprintProposal.from_blueprint(blueprint),
        executable_blueprint=blueprint,
        rationale="Literal source-pair fixture.",
    )


@pytest.mark.parametrize("selected_bridge", [False, True])
def test_ordinary_blueprint_validation_requires_selected_bridge(selected_bridge):
    schema, selection, _, revised = _case(selected_bridge)
    issues = BlueprintConsistencyValidator().validate(schema, revised, selection)
    scope_issues = [i for i in issues if i.code == "explicit_o2o_source_outside_scope"]
    if selected_bridge:
        assert scope_issues == []
        validate_component_scope(revised, selection)
    else:
        assert len(scope_issues) == 1 and scope_issues[0].blocking
        assert "x3" in scope_issues[0].message
        with pytest.raises(ValueError, match="selected process scope"):
            validate_component_scope(revised, selection)
    assert not [i for i in issues if i.blocking and i not in scope_issues]


@pytest.mark.parametrize("revision", [False, True])
@pytest.mark.parametrize("selected_bridge", [False, True])
def test_a3_initial_and_revision_enforce_explicit_bridge_scope(
    selected_bridge, revision
):
    schema, selection, _, revised = _case(selected_bridge)
    current = _envelope(revised)
    updated = current.model_copy(deep=True)
    if revision:
        # An unchanged cached plan still cannot import an unselected bridge.
        updated.preserved_component_keys = sorted(_component_payloads(revised))

    def call():
        return Agent3EvidenceCoordinator._validate_plan(
            updated,
            expected_input_signature=stable_signature("fixture-signature"),
            previous=current if revision else None,
            schema=schema,
            catalog=build_schema_evidence_catalog(schema),
            process_selection=selection,
            outcomes=[],
        )

    if selected_bridge:
        call()
    else:
        with pytest.raises(
            Agent3PlanValidationError, match="selected process scope"
        ) as error:
            call()
        assert error.value.code == "selected_scope_expanded"


@pytest.mark.parametrize("selected_bridge", [False, True])
def test_a5_exact_replacement_cannot_expand_to_inspected_bridge(selected_bridge):
    schema, selection, before, revised = _case(selected_bridge)
    original = before.model_dump(mode="json")
    issue = ValidationIssue(
        issue_id="source-pair-binding",
        code="sql_preview_compilation_error",
        category="sql_validation",
        severity="error",
        blocking=True,
        message="Fix the supplied pair binding.",
        observed={},
    )
    plan = RepairPlan(
        target_artifact="extraction_blueprint",
        reason="Exact binding correction.",
        triggering_issue_ids=[issue.issue_id],
        operations=[
            {
                "operation": "revise_blueprint_components",
                "before_signature": stable_signature(original),
                "evidence_ids": ["column:x3.l", "column:x3.r"],
                "reason": "Use only the explicit inspected pair.",
                "replacements": [
                    {
                        "component_key": "o2o:x1:x2",
                        "value": revised.object_to_object_mappings[0].model_dump(
                            mode="json"
                        ),
                    }
                ],
            }
        ],
    )

    def call():
        return validate_and_apply_hybrid_blueprint_plan(
            schema,
            selection,
            before,
            [issue],
            plan,
        )

    if selected_bridge:
        result = call()
        assert result.repaired_blueprint == revised
        assert result.repaired_blueprint.object_mappings == before.object_mappings
    else:
        with pytest.raises(ValueError, match="selected process scope"):
            call()
    assert before.model_dump(mode="json") == original
