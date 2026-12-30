import pytest
from test_explicit_citation_repair import fixture

import app.validation.explicit_citation_repair as candidate
from app.validation.blueprint_repair import apply_blueprint_repair_plan
from app.validation.validators import BlueprintConsistencyValidator


def test_known_remote_only_changes_metadata(tmp_path):
    _, schema, _, blueprint, issue = fixture(
        tmp_path, citations=["column:t2.l", "column:t2.r", "column:t0.k", "column:t1.k"]
    )
    before = blueprint.model_dump(mode="json")
    plan = candidate.citation_only_repair_plan(schema, blueprint, [issue])
    assert plan is not None
    revised, _ = apply_blueprint_repair_plan(blueprint, plan)
    candidate.validate_citation_only_component_change(
        schema, blueprint, revised, [issue]
    )
    assert not any(
        i.code == "json_reference_contract_invalid"
        for i in BlueprintConsistencyValidator().validate(schema, revised)
    )
    data = revised.model_dump(mode="json")
    assert data["object_to_object_mappings"][0]["relation_source"][
        "evidence_references"
    ] == ["column:t2.l", "column:t2.r"]
    data["object_to_object_mappings"][0]["relation_source"]["evidence_references"] = (
        before["object_to_object_mappings"][0]["relation_source"]["evidence_references"]
    )
    assert data == before
    assert blueprint.model_dump(mode="json") == before


@pytest.mark.parametrize(
    "unknown",
    [
        "evidence-invented",
        "column:t0.unknown",
        "column:unknown.k",
        "COLUMN:t0.k",
        "column:t0.k.",
        "table:t0",
    ],
)
def test_unknown_provenance_is_not_silently_removed(tmp_path, unknown):
    _, schema, _, blueprint, issue = fixture(
        tmp_path, citations=["column:t2.l", "column:t2.r", "column:t0.k", unknown]
    )
    before = blueprint.model_dump(mode="json")
    assert candidate.citation_only_repair_plan(schema, blueprint, [issue]) is None
    assert blueprint.model_dump(mode="json") == before


def test_missing_local_evidence_is_never_added(tmp_path):
    _, schema, _, blueprint, issue = fixture(
        tmp_path, citations=["column:t2.l", "column:t0.k", "column:t1.k"]
    )
    assert candidate.citation_only_repair_plan(schema, blueprint, [issue]) is None


@pytest.mark.parametrize(
    "extra", ["evidence-invented", "column:unknown.k", "column:t0.k."]
)
def test_direct_patch_cannot_bypass_known_only_builder(tmp_path, extra):
    _, schema, _, blueprint, issue = fixture(
        tmp_path, citations=["column:t2.l", "column:t2.r", extra]
    )
    revised = blueprint.model_copy(deep=True)
    revised.object_to_object_mappings[0].relation_source.evidence_references = [
        "column:t2.l",
        "column:t2.r",
    ]
    with pytest.raises(ValueError, match="exactly match"):
        candidate.validate_citation_only_component_change(
            schema, blueprint, revised, [issue]
        )


def test_direct_patch_cannot_leave_subset_or_reorder_expected_correction(tmp_path):
    _, schema, _, blueprint, issue = fixture(
        tmp_path, citations=["column:t2.l", "column:t2.r", "column:t0.k"]
    )
    revised = blueprint.model_copy(deep=True)
    revised.object_to_object_mappings[0].relation_source.evidence_references = [
        "column:t2.r",
        "column:t2.l",
    ]
    with pytest.raises(ValueError, match="exactly match"):
        candidate.validate_citation_only_component_change(
            schema, blueprint, revised, [issue]
        )
