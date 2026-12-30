"""Atomic catalog corrections preserve existing identities and role semantics."""

import pytest
from test_catalog_e2o_path_repair import _case

from app.domain.models import (
    BlueprintComponentAddition,
    BlueprintComponentRemoval,
    BlueprintComponentReplacement,
    RepairPlan,
    ReviseBlueprintComponentsOperation,
)
from app.evidence.signatures import stable_signature
from app.validation.hybrid_blueprint_repair import (
    validate_and_apply_hybrid_blueprint_plan,
)
from app.validation.schema_evidence import build_schema_evidence_catalog
from app.validation.validators import BlueprintConsistencyValidator


def _component_case(*, add_join=False, canonical=True):
    schema, selection, blueprint, issue, attachment = _case()
    for mapping in blueprint.event_to_object_mappings:
        mapping.qualifier_kind = "object_role"
        mapping.role_namespace_version = "1.0"
        mapping.role_key = mapping.qualifier
        mapping.qualifier_description = "An existing authored role."
    path = attachment.operations[0]
    join = path.join_path.model_copy(
        update={"name": "new_exact" if add_join else "original"},
        deep=True,
    )
    relation = blueprint.event_to_object_mappings[1].model_copy(
        update={
            "join_path": join.name,
            "path_candidate_id": path.path_candidate_id,
            "object_id_expression": "x2.k2" if canonical else "x1.k2",
            "qualifier_description": "Same authored role via the corrected path.",
        }
    )
    replacements = [
        BlueprintComponentReplacement(
            component_key="e2o:Observed:Entity",
            value=relation.model_dump(mode="json"),
        )
    ]
    additions = []
    if add_join:
        additions.append(
            BlueprintComponentAddition(
                kind="join",
                value=join.model_dump(mode="json"),
            )
        )
    else:
        replacements.append(
            BlueprintComponentReplacement(
                component_key="join:original",
                value=join.model_dump(mode="json"),
            )
        )
    summaries = sorted(build_schema_evidence_catalog(schema).available_summary_ids)
    patch = ReviseBlueprintComponentsOperation(
        operation="revise_blueprint_components",
        before_signature=stable_signature(blueprint.model_dump(mode="json")),
        replacements=replacements,
        additions=additions,
        evidence_ids=[path.path_candidate_id, *summaries],
        reason="Use the exact inspected catalog endpoint and existing identity.",
    )
    plan = RepairPlan(
        target_artifact="extraction_blueprint",
        reason=patch.reason,
        triggering_issue_ids=[issue.issue_id],
        operations=[patch],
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


@pytest.mark.parametrize("add_join", [False, True])
@pytest.mark.parametrize("canonical", [False, True])
def test_atomic_exact_catalog_correction_preserves_all_other_facts(
    add_join,
    canonical,
):
    case = _component_case(add_join=add_join, canonical=canonical)
    schema, selection, blueprint, _, plan = case
    before = blueprint.model_dump(mode="json")
    repaired = _apply(case)
    assert blueprint.model_dump(mode="json") == before
    assert not any(
        i.blocking
        for i in BlueprintConsistencyValidator().validate(schema, repaired, selection)
    )
    for key, value in before.items():
        if key not in {"event_to_object_mappings", "join_paths"}:
            assert repaired.model_dump(mode="json")[key] == value
    old, new = (
        blueprint.event_to_object_mappings[1],
        repaired.event_to_object_mappings[1],
    )
    assert (old.event_type, old.object_type, old.qualifier, old.role_key) == (
        new.event_type,
        new.object_type,
        new.qualifier,
        new.role_key,
    )
    assert new.qualifier_description == old.qualifier_description
    assert len(repaired.event_to_object_mappings) == len(
        blueprint.event_to_object_mappings
    )
    assert plan.operations[0].evidence_ids


def test_new_narrative_role_claim_is_not_applied_or_guessed():
    case = _component_case()
    schema, selection, blueprint, issue, plan = case
    replacement = next(
        r for r in plan.operations[0].replacements if r.component_key.startswith("e2o:")
    )
    replacement.value["qualifier_description"] = (
        "This Entity owns every Record forever."
    )
    proposed = plan.model_dump(mode="json")
    application = validate_and_apply_hybrid_blueprint_plan(
        schema,
        selection,
        blueprint,
        [issue],
        plan,
    )
    assert plan.model_dump(mode="json") == proposed
    assert (
        application.repaired_blueprint.event_to_object_mappings[1].qualifier_description
        == blueprint.event_to_object_mappings[1].qualifier_description
    )
    assert (
        "controller_preserved_original_e2o_role_description: e2o:Observed:Entity"
        in (application.changes_made)
    )


@pytest.mark.parametrize(
    "defect",
    [
        "qualifier",
        "role",
        "object_type",
        "event_type",
        "expression",
        "object_identity",
        "event_identity",
        "timestamp",
        "filter",
        "removal",
        "unrelated_addition",
        "path",
        "join_condition",
        "join_outer",
        "join_subquery",
        "scope",
        "unknown_summary",
        "unknown_probe",
        "uncited_path",
        "stale",
        "extra_join",
        "assumption",
        "warning",
        "shared_join",
        "missing_fk",
        "parallel",
    ],
)
def test_catalog_component_authority_does_not_admit_unrelated_changes(defect):
    schema, selection, blueprint, issue, plan = _component_case()
    patch = plan.operations[0]
    relation = next(r for r in patch.replacements if r.component_key.startswith("e2o:"))
    join = next(r for r in patch.replacements if r.component_key.startswith("join:"))
    if defect in {"qualifier", "role", "object_type", "event_type", "expression"}:
        field = {"role": "role_key", "expression": "object_id_expression"}.get(
            defect, defect
        )
        relation.value[field] = "x2.k2 + 1" if defect == "expression" else "Unrelated"
    elif defect in {"object_identity", "event_identity", "timestamp"}:
        obj = defect == "object_identity"
        value = blueprint.object_mappings[1] if obj else blueprint.event_mappings[0]
        data = value.model_dump(mode="json")
        data[
            "object_id_expression"
            if obj
            else "event_id_expression"
            if defect == "event_identity"
            else "timestamp_expression"
        ] = "x2.k2 + 1" if obj else "x0.k0"
        patch.replacements.append(
            BlueprintComponentReplacement(
                component_key="object:Entity" if obj else "event:Observed",
                value=data,
            )
        )
    elif defect == "filter":
        patch.additions.append(
            BlueprintComponentAddition(kind="filter", value="x0.k0 = 1")
        )
    elif defect == "removal":
        patch.removals.append(
            BlueprintComponentRemoval(
                component_key="e2o:Observed:Record",
                reason="Suppress a fact.",
            )
        )
    elif defect == "unrelated_addition":
        patch.additions.append(
            BlueprintComponentAddition(
                kind="e2o",
                value=blueprint.event_to_object_mappings[0].model_dump(mode="json"),
            )
        )
    elif defect == "path":
        relation.value["path_candidate_id"] = "invented-path"
    elif defect in {"join_condition", "join_subquery"}:
        join.value["joins"][0]["condition"] = (
            "x1.k0 = x0.k0 OR 1=1"
            if defect == "join_condition"
            else "x1.k0 = (SELECT max(k0) FROM x0)"
        )
    elif defect == "join_outer":
        join.value["joins"][0]["join_type"] = "left"
    elif defect == "scope":
        selection.selected_candidate.relevant_tables = ["x0", "x2"]
    elif defect in {"unknown_summary", "unknown_probe"}:
        patch.evidence_ids.append(
            "cardinality:unavailable"
            if defect == "unknown_summary"
            else "evidence:unavailable"
        )
    elif defect == "uncited_path":
        patch.evidence_ids = [
            x for x in patch.evidence_ids if x != relation.value["path_candidate_id"]
        ]
    elif defect == "stale":
        patch.before_signature = "sha256:" + "0" * 64
    elif defect == "extra_join":
        value = dict(join.value, name="unrelated")
        patch.additions.append(BlueprintComponentAddition(kind="join", value=value))
    elif defect == "assumption":
        plan.assumptions_added = ["No need to retain uncertainty."]
    elif defect == "warning":
        plan.warnings_accepted = [issue.issue_id]
    elif defect == "shared_join":
        blueprint.event_to_object_mappings[0].join_path = "original"
        patch.before_signature = stable_signature(blueprint.model_dump(mode="json"))
    elif defect == "missing_fk":
        schema.foreign_keys = [
            fk
            for fk in schema.foreign_keys
            if (fk.source_table, fk.target_table) != ("x1", "x2")
        ]
    else:
        blueprint.event_to_object_mappings.append(
            blueprint.event_to_object_mappings[1].model_copy(
                update={"qualifier": "observer"}
            )
        )
        patch.before_signature = stable_signature(blueprint.model_dump(mode="json"))
    before = blueprint.model_dump(mode="json")
    with pytest.raises(ValueError):
        _apply((schema, selection, blueprint, issue, plan))
    assert blueprint.model_dump(mode="json") == before


def test_catalog_summary_is_not_accepted_without_narrow_endpoint_issue():
    schema, selection, blueprint, issue, plan = _component_case()
    issue.code = "value_expression_join_unresolved"
    with pytest.raises(ValueError, match="unknown source evidence"):
        _apply((schema, selection, blueprint, issue, plan))


def test_actual_runner_applies_atomic_catalog_patch_with_existing_quality_gate(
    tmp_path,
    monkeypatch,
):
    from app.llm.providers import MockProvider
    from app.workflow.runner import WorkflowRunner

    schema, selection, blueprint, issue, plan = _component_case(add_join=True)
    provider = MockProvider(response="must not be requested")
    runner = WorkflowRunner(output_root=tmp_path / "runs", llm_provider=provider)
    monkeypatch.setattr(
        "app.workflow.runner.validate_and_apply_hybrid_blueprint_plan",
        validate_and_apply_hybrid_blueprint_plan,
    )
    calls = []

    def saved_proposal(_schema, _selection, _blueprint, issues, **_kwargs):
        calls.append([finding.issue_id for finding in issues])
        return plan

    runner.validation_repair_agent.run_hybrid_blueprint_repair = saved_proposal
    result = runner._run_agent_3_blueprint_repair_loop(
        schema_context=schema,
        process_selection=selection,
        extraction_blueprint=blueprint,
        validation_issues=BlueprintConsistencyValidator().validate(
            schema,
            blueprint,
            selection,
        ),
        max_repair_attempts=1,
        blueprint_repair_strategy="hybrid",
        agent_traces=[],
        run_dir=tmp_path / "diagnostic",
    )
    assert calls == [[issue.issue_id]]
    assert len(result.history.attempts) == 1
    attempt = result.history.attempts[0]
    assert attempt.patch_applied and attempt.quality_gate_passed
    assert attempt.trigger_issue_resolved
    assert not any(finding.blocking for finding in result.validation_issues)
    assert provider.requests == []
