import sqlite3
from collections import Counter

import pytest
from test_catalog_e2o_path_repair import _case

from app.domain.models import AttachJoinPathCandidateOperation, RepairPlan
from app.validation.endpoint_extension import (
    endpoint_extension_repair_plan,
    exact_endpoint_extension,
)
from app.validation.hybrid_blueprint_repair import (
    validate_and_apply_hybrid_blueprint_plan,
)
from app.validation.validators import BlueprintConsistencyValidator


def case(parallel=False):
    schema, selection, bp, _, attachment = _case()
    bp.join_paths[0].joins[0].join_type = "left"
    if parallel:
        full = attachment.operations[0].join_path.model_copy(
            deep=True, update={"name": "intact"}
        )
        intact = bp.event_to_object_mappings[1].model_copy(
            deep=True,
            update={
                "qualifier": "reference",
                "join_path": "intact",
                "path_candidate_id": attachment.operations[0].path_candidate_id,
                "object_id_expression": "x2.k2",
            },
        )
        bp.event_to_object_mappings.insert(1, intact)
        bp.join_paths.append(full)
    for mapping in bp.event_to_object_mappings:
        mapping.qualifier_kind = "object_role"
        mapping.role_namespace_version = "1.0"
        mapping.role_key = mapping.qualifier
        mapping.qualifier_description = "Existing authored role."
    issue = next(
        i
        for i in BlueprintConsistencyValidator().validate(schema, bp, selection)
        if i.code == "relation_path_candidate_endpoint_mismatch"
    )
    return schema, selection, bp, issue


def apply(schema, selection, bp, issue, plan=None):
    plan = plan or endpoint_extension_repair_plan(schema, bp, [issue])
    assert plan is not None
    return validate_and_apply_hybrid_blueprint_plan(
        schema, selection, bp, [issue], plan
    ).repaired_blueprint


def query(join):
    sql = "SELECT x0.k0, x1.k2 FROM x0"
    for step in join.joins:
        sql += (
            f" {(step.join_type or 'inner').upper()} JOIN {step.table}"
            f" ON {step.condition}"
        )
    return sql


@pytest.mark.parametrize("parallel", [False, True])
def test_exact_extension_preserves_null_orphan_fanout_and_parallel(parallel):
    schema, selection, bp, issue = case(parallel)
    before = bp.model_dump(mode="json")
    proof = exact_endpoint_extension(schema, bp, issue)
    assert proof is not None
    repaired = apply(schema, selection, bp, issue)
    assert bp.model_dump(mode="json") == before
    assert repaired.join_paths[: len(bp.join_paths)] == bp.join_paths
    for index, (old, new) in enumerate(
        zip(bp.event_to_object_mappings, repaired.event_to_object_mappings, strict=True)
    ):
        if index == proof["mapping_index"]:
            a = old.model_dump(mode="json")
            b = new.model_dump(mode="json")
            b["join_path"] = a["join_path"]
            b["path_candidate_id"] = a["path_candidate_id"]
            assert a == b
        else:
            assert new == old
    assert not any(
        i.blocking
        for i in BlueprintConsistencyValidator().validate(schema, repaired, selection)
    )
    with sqlite3.connect(":memory:") as db:
        db.executescript(
            "CREATE TABLE x0(k0 INTEGER PRIMARY KEY,t0 TEXT);"
            "CREATE TABLE x1(k0 INTEGER,k2 INTEGER,"
            "FOREIGN KEY(k0) REFERENCES x0(k0),"
            "FOREIGN KEY(k2) REFERENCES x2(k2));"
            "CREATE TABLE x2(k2 INTEGER PRIMARY KEY,a0 INTEGER,b0 INTEGER);"
        )
        db.executemany(
            "INSERT INTO x0 VALUES (?,?)",
            [(i, "2026-01-01T00:00:00Z") for i in range(1, 6)],
        )
        db.executemany(
            "INSERT INTO x1 VALUES (?,?)", [(1, 10), (1, 11), (3, None), (4, 999)]
        )
        db.executemany("INSERT INTO x2 VALUES (?,?,?)", [(10, 1, 1), (11, 1, 1)])
        original = Counter(db.execute(query(proof["authored_join"])).fetchall())
        updated = Counter(db.execute(query(proof["join"])).fetchall())
        assert original == updated
        assert updated[(1, 10)] == updated[(1, 11)] == 1
        assert (2, None) in updated and (3, None) in updated and (4, 999) in updated
    if parallel:
        assert proof["component_key"] == "e2o:Observed:Entity:2"


@pytest.mark.parametrize(
    "defect",
    [
        "missing_fk",
        "nonunique_target",
        "wrong_identity",
        "changed_prefix",
        "ambiguous_broken",
        "right_join",
        "inner_only",
        "unknown_prior",
    ],
)
def test_unproven_cases_keep_normal_guards(defect):
    schema, selection, bp, issue = case()
    if defect == "missing_fk":
        schema.foreign_keys = [
            f
            for f in schema.foreign_keys
            if (f.source_table, f.target_table) != ("x1", "x2")
        ]
    elif defect == "nonunique_target":
        schema.get_table("x2").primary_key = []
    elif defect == "wrong_identity":
        bp.event_to_object_mappings[1].object_id_expression = "x1.k0"
    elif defect == "changed_prefix":
        bp.join_paths[0].joins[0].condition = "x0.k0 = x1.k2"
    elif defect == "ambiguous_broken":
        bp.event_to_object_mappings.append(
            bp.event_to_object_mappings[1].model_copy(
                deep=True, update={"qualifier": "reference"}
            )
        )
    elif defect == "right_join":
        bp.join_paths[0].joins[0] = (
            bp.join_paths[0].joins[0].model_copy(update={"join_type": "right"})
        )
    elif defect == "inner_only":
        bp.join_paths[0].joins[0].join_type = "inner"
    elif defect == "unknown_prior":
        bp.event_to_object_mappings[1].path_candidate_id = "invented"
    assert exact_endpoint_extension(schema, bp, issue) is None


@pytest.mark.parametrize(
    "defect",
    [
        "inner_terminal",
        "changed_prefix",
        "identity",
        "qualifier",
        "description",
        "wrong_parallel",
        "shared_original",
    ],
)
def test_atomic_guard_rejects_changes_outside_exact_proof(defect):
    schema, selection, bp, issue = case(parallel=True)
    plan = endpoint_extension_repair_plan(schema, bp, [issue])
    patch = plan.operations[0]
    if defect == "inner_terminal":
        patch.additions[0].value["joins"][-1]["join_type"] = "inner"
    elif defect == "changed_prefix":
        patch.additions[0].value["joins"][0]["join_type"] = "inner"
    elif defect == "identity":
        patch.replacements[0].value["object_id_expression"] = "x2.k2"
    elif defect == "qualifier":
        patch.replacements[0].value["qualifier"] = "reference"
    elif defect == "description":
        patch.replacements[0].value["qualifier_description"] = "Different meaning"
    elif defect == "wrong_parallel":
        patch.replacements[0].component_key = "e2o:Observed:Entity"
    elif defect == "shared_original":
        from app.domain.models import BlueprintComponentReplacement

        changed = bp.join_paths[0].model_dump(mode="json")
        changed["joins"][0]["join_type"] = "inner"
        patch.replacements.append(
            BlueprintComponentReplacement(component_key="join:original", value=changed)
        )
    with pytest.raises(ValueError):
        apply(schema, selection, bp, issue, plan)


def test_unbound_legacy_attachment_cannot_use_new_left_permission():
    schema, selection, bp, issue = case()
    proof = exact_endpoint_extension(schema, bp, issue)
    plan = RepairPlan(
        target_artifact="extraction_blueprint",
        reason="Unbound replacement",
        triggering_issue_ids=[issue.issue_id],
        operations=[
            AttachJoinPathCandidateOperation(
                operation="attach_join_path_candidate",
                relation_mapping_id="e2o:Observed:Entity",
                path_candidate_id=proof["candidate"].evidence_id,
                join_path=proof["join"],
                reason="test",
            )
        ],
    )
    with pytest.raises(ValueError, match="atomic component"):
        apply(schema, selection, bp, issue, plan)


def test_registered_deterministic_repair_uses_no_provider():
    from app.agents.validation_repair import ValidationRepairAgent
    from app.llm.providers import MockProvider

    schema, selection, bp, issue = case(parallel=True)
    provider = MockProvider(response="must not be called")
    result = ValidationRepairAgent(provider).run_blueprint_repair(
        schema, bp, [issue], process_selection=selection
    )
    assert provider.requests == []
    assert not any(i.blocking for i in result.validation_issues_after_repair)


def test_actual_runner_charges_one_bounded_repair_without_provider(tmp_path):
    from app.llm.providers import MockProvider
    from app.workflow.runner import WorkflowRunner

    schema, selection, bp, issue = case(parallel=True)
    provider = MockProvider(response="must not be called")
    runner = WorkflowRunner(output_root=tmp_path / "runs", llm_provider=provider)
    result = runner._run_agent_3_blueprint_repair_loop(
        schema_context=schema,
        process_selection=selection,
        extraction_blueprint=bp,
        validation_issues=BlueprintConsistencyValidator().validate(
            schema, bp, selection
        ),
        max_repair_attempts=1,
        blueprint_repair_strategy="hybrid",
        agent_traces=[],
        run_dir=tmp_path / "diagnostic",
    )
    assert len(result.history.attempts) == 1
    assert (
        result.history.attempts[0].patch_applied
        and result.history.attempts[0].quality_gate_passed
    )
    assert not any(i.blocking for i in result.validation_issues)
    assert provider.requests == []
