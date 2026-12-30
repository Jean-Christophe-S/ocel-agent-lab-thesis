"""Scoped catalog corrections preserve an authored E2O identity and field role."""

import pytest

from app.domain.models import (
    AddAssumptionOperation,
    AttachJoinPathCandidateOperation,
    ColumnInfo,
    EventMapping,
    EventObjectMapping,
    ExtractionBlueprint,
    ForeignKeyInfo,
    JoinPath,
    JoinStep,
    ObjectMapping,
    ProcessCandidate,
    ProcessSelection,
    RepairPlan,
    SchemaContext,
    TableInfo,
    TimeContract,
)
from app.validation.blueprint_repair import deterministic_evidence_guided_repair_plan
from app.validation.evidence_resolution import EvidenceResolutionRouter
from app.validation.grounded_patches import e2o_endpoint_repair_candidates
from app.validation.hybrid_blueprint_repair import (
    validate_and_apply_hybrid_blueprint_plan,
)
from app.validation.repair_taxonomy import blueprint_repair_decision
from app.validation.schema_evidence import build_schema_evidence_catalog
from app.validation.validators import BlueprintConsistencyValidator


def _case():
    def table(name, columns, key):
        return TableInfo(
            name=name,
            primary_key=key,
            row_count=2,
            columns=[
                ColumnInfo(name=c, data_type="TEXT" if c == "t0" else "INTEGER")
                for c in columns
            ],
        )

    def fk(source, column, target, key):
        return ForeignKeyInfo(
            source_table=source,
            source_columns=[column],
            target_table=target,
            target_columns=[key],
        )

    schema = SchemaContext(
        tables=[
            table("x0", ["k0", "t0"], ["k0"]),
            table("x1", ["k0", "k2"], ["k0", "k2"]),
            table("x2", ["k2", "a0", "b0"], ["k2"]),
        ],
        foreign_keys=[
            fk("x1", "k0", "x0", "k0"),
            fk("x1", "k2", "x2", "k2"),
            fk("x2", "a0", "x0", "k0"),
            fk("x2", "b0", "x0", "k0"),
        ],
    )
    catalog = build_schema_evidence_catalog(schema)
    prior = next(
        p for p in catalog.paths_between("x0", "x1") if p.path_tables == ["x0", "x1"]
    )
    complete = next(
        p
        for p in catalog.paths_between("x0", "x2")
        if p.path_tables == ["x0", "x1", "x2"]
    )
    candidate = ProcessCandidate(
        name="Observed records",
        description="An existing observation relationship.",
        relevant_tables=["x0", "x1", "x2"],
        main_object_types=["Record", "Entity"],
        possible_event_types=["Observed"],
        confidence=0.8,
    )
    selection = ProcessSelection(
        selected_process_name=candidate.name,
        selection_mode="automatic",
        justification="All inspected sources selected.",
        selected_candidate=candidate,
    )
    blueprint = ExtractionBlueprint(
        target_process=candidate.name,
        extraction_scope="Inspected sources",
        object_mappings=[
            ObjectMapping(
                object_type="Record",
                source_table="x0",
                object_id_expression="x0.k0",
                object_role="primary",
            ),
            ObjectMapping(
                object_type="Entity",
                source_table="x2",
                object_id_expression="x2.k2",
                object_role="participating",
            ),
        ],
        event_mappings=[
            EventMapping(
                event_type="Observed",
                activity_label="Observed",
                source_table="x0",
                event_id_expression="'e:' || x0.k0",
                event_source_key_expression="x0.k0",
                timestamp_expression="x0.t0",
                time_contract=TimeContract(
                    encoding="iso8601",
                    timezone="UTC",
                    justification="Recorded source calendar clock.",
                ),
            )
        ],
        event_to_object_mappings=[
            EventObjectMapping(
                event_type="Observed",
                object_type="Record",
                object_id_expression="x0.k0",
                qualifier="primary",
            ),
            EventObjectMapping(
                event_type="Observed",
                object_type="Entity",
                object_id_expression="x1.k2",
                qualifier="participant",
                join_path="original",
                path_candidate_id=prior.evidence_id,
            ),
        ],
        join_paths=[
            JoinPath(
                name="original",
                base_table="x0",
                joins=[
                    JoinStep(table=s.target_table, condition=s.condition)
                    for s in prior.steps
                ],
            )
        ],
        object_to_object_mappings=[],
        attribute_mappings=[],
        filters=[],
        assumptions=[],
        uncertainties=[],
    )
    issue = next(
        i
        for i in BlueprintConsistencyValidator().validate(schema, blueprint)
        if i.code == "relation_path_candidate_endpoint_mismatch"
    )
    plan = RepairPlan(
        target_artifact="extraction_blueprint",
        reason="Correct cited endpoint contract.",
        triggering_issue_ids=[issue.issue_id],
        operations=[
            AttachJoinPathCandidateOperation(
                operation="attach_join_path_candidate",
                relation_mapping_id="e2o:Observed:Entity",
                path_candidate_id=complete.evidence_id,
                join_path=JoinPath(
                    name="complete",
                    base_table="x0",
                    joins=[
                        JoinStep(
                            table=s.target_table,
                            condition=s.condition,
                            join_type="inner",
                        )
                        for s in complete.steps
                    ],
                ),
                reason="Keep the existing FK identity and expression source tables.",
            )
        ],
    )
    return schema, selection, blueprint, issue, plan


def _apply(case):
    schema, selection, blueprint, issue, plan = case
    return validate_and_apply_hybrid_blueprint_plan(
        schema,
        selection,
        blueprint,
        [issue],
        plan,
    ).repaired_blueprint


def test_catalog_dispatch_is_targeted_not_a_deterministic_path_choice():
    case = _case()
    schema, selection, blueprint, issue, plan = case
    before = blueprint.model_dump()
    decision = blueprint_repair_decision(
        issue, schema_context=schema, blueprint=blueprint
    )
    assert decision.automatic and decision.strategy == "targeted_llm_patch"
    route = EvidenceResolutionRouter().route_issue(
        issue,
        schema_context=schema,
        blueprint=blueprint,
    )
    assert route.action == "targeted_llm_repair"
    assert route.evidence_sufficiency == "sufficient"
    assert not deterministic_evidence_guided_repair_plan(
        schema, blueprint, [issue]
    ).operations
    match = e2o_endpoint_repair_candidates(schema, blueprint, issue)
    assert [p.evidence_id for p in match[1]] == [plan.operations[0].path_candidate_id]
    # This path is globally ambiguous/expanding: admission is an explicit scoped
    # correction of an already authored relation, not a global safe-path waiver.
    assert match[1][0].ambiguous and not match[1][0].automatic_repair_eligible
    repaired = _apply(case)
    assert blueprint.model_dump() == before
    assert not any(
        i.blocking
        for i in BlueprintConsistencyValidator().validate(
            schema,
            repaired,
            selection,
        )
    )
    for key in before.keys() - {"join_paths", "event_to_object_mappings"}:
        assert repaired.model_dump()[key] == before[key]
    original, updated = (
        blueprint.event_to_object_mappings[1],
        repaired.event_to_object_mappings[1],
    )
    assert updated.object_id_expression == original.object_id_expression
    assert updated.qualifier == original.qualifier
    assert repaired.event_to_object_mappings[0] == blueprint.event_to_object_mappings[0]
    assert repaired.join_paths[0] == blueprint.join_paths[0]


@pytest.mark.parametrize(
    "defect",
    [
        "short_path",
        "unknown_path",
        "condition",
        "left",
        "other_component",
        "unrelated_join",
        "other_operation",
    ],
)
def test_attachment_rejects_unfaithful_or_unrelated_operations_atomically(defect):
    case = _case()
    schema, _, blueprint, _, plan = case
    before = blueprint.model_dump()
    operation = plan.operations[0]
    if defect == "short_path":
        short = next(
            p
            for p in build_schema_evidence_catalog(schema).paths_between("x0", "x2")
            if p.path_length == 1
        )
        operation.path_candidate_id = short.evidence_id
        operation.join_path.joins = [
            JoinStep(table=s.target_table, condition=s.condition) for s in short.steps
        ]
    elif defect == "unknown_path":
        operation.path_candidate_id = "invented"
    elif defect == "condition":
        operation.join_path.joins[0].condition = "1 = 1"
    elif defect == "left":
        operation.join_path.joins[0].join_type = "left"
    elif defect == "other_component":
        operation.relation_mapping_id = "e2o:Observed:Record"
    elif defect == "unrelated_join":
        operation.join_path.base_table = "x1"
    else:
        plan.operations.append(
            AddAssumptionOperation(
                operation="add_assumption",
                assumption="New unsupported interpretation.",
                reason="Unrelated change.",
            )
        )
    with pytest.raises(ValueError, match="catalog|identity binding|only"):
        _apply(case)
    assert blueprint.model_dump() == before


@pytest.mark.parametrize("omitted", ["x1", "x2"])
def test_attachment_cannot_expand_selected_scope(omitted):
    case = _case()
    case[1].selected_candidate.relevant_tables.remove(omitted)
    with pytest.raises(ValueError, match="scope"):
        _apply(case)


@pytest.mark.parametrize(
    "defect",
    [
        "observed",
        "expected",
        "identity",
        "canonical_transform",
        "parallel",
        "unknown_prior",
        "unproven_left_prior",
        "missing_fk",
    ],
)
def test_unproven_existing_contract_remains_review_only(defect):
    schema, _, blueprint, issue, _ = _case()
    if defect == "observed":
        issue.observed["target_table"] = "x2"
    elif defect == "expected":
        issue.expected["target_table"] = "x1"
    elif defect == "identity":
        blueprint.event_to_object_mappings[1].object_id_expression = "x1.k0"
    elif defect == "canonical_transform":
        blueprint.object_mappings[1].object_id_expression = "substr(x2.k2, 1, 1)"
    elif defect == "parallel":
        blueprint.event_to_object_mappings.append(
            blueprint.event_to_object_mappings[1].model_copy(
                update={"qualifier": "other"}
            )
        )
    elif defect == "unknown_prior":
        blueprint.event_to_object_mappings[1].path_candidate_id = "invented"
    elif defect == "unproven_left_prior":
        # LEFT is repairable only with the exact terminal declared FK proof.
        blueprint.join_paths[0].joins[0].join_type = "left"
        schema.foreign_keys = [
            fk for fk in schema.foreign_keys
            if (fk.source_table, fk.target_table) != ("x1", "x2")
        ]
    else:
        schema.foreign_keys = [
            fk
            for fk in schema.foreign_keys
            if (fk.source_table, fk.target_table) != ("x1", "x2")
        ]
    assert e2o_endpoint_repair_candidates(schema, blueprint, issue) is None
    assert not blueprint_repair_decision(
        issue,
        schema_context=schema,
        blueprint=blueprint,
    ).automatic
    assert (
        EvidenceResolutionRouter()
        .route_issue(
            issue,
            schema_context=schema,
            blueprint=blueprint,
        )
        .action
        == "future_human_review"
    )


def test_actual_fanout_or_ambiguity_findings_are_not_waived():
    schema, _, blueprint, issue, _ = _case()
    issue.observed["potential_fan_out_risk"] = True
    assert not blueprint_repair_decision(
        issue,
        schema_context=schema,
        blueprint=blueprint,
    ).automatic


def test_still_blocking_trigger_cannot_be_accepted_as_metadata_only_success(
    monkeypatch,
):
    case = _case()
    before = case[2].model_dump()
    monkeypatch.setattr(
        BlueprintConsistencyValidator, "validate", lambda *_args: [case[3]]
    )
    with pytest.raises(ValueError, match="did not resolve"):
        _apply(case)
    assert case[2].model_dump() == before
