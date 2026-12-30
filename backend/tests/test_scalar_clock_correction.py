from copy import deepcopy

import pytest
from test_source_lookup_recipes import blueprint_from_recipes, source_schema

from app.domain.models import ColumnInfo, ForeignKeyInfo, TimeContract
from app.validation.blueprint_repair import (
    apply_blueprint_repair_plan,
    deterministic_evidence_guided_repair_plan,
)
from app.validation.grounded_patches import (
    declared_time_correction,
    declared_time_issues,
)
from app.validation.validators import BlueprintConsistencyValidator


def wrong_lookup():
    schema = source_schema()
    blueprint, _ = blueprint_from_recipes(schema)
    for event in blueprint.event_mappings:
        event.time_contract = TimeContract(
            encoding="epoch_milliseconds", justification="Incorrect inferred unit"
        )
    return schema, blueprint


def test_declared_lookup_clock_mismatch_repairs_only_contract_and_keeps_keys():
    schema, blueprint = wrong_lookup()
    before = deepcopy(blueprint.model_dump())
    issues = declared_time_issues(schema, blueprint)
    assert len(issues) == 2
    assert all(issue.blocking for issue in issues)
    assert all(set(issue.expected) == {"time_contract"} for issue in issues)
    plan = deterministic_evidence_guided_repair_plan(schema, blueprint, issues)
    repaired, _ = apply_blueprint_repair_plan(blueprint, plan)
    assert not declared_time_issues(schema, repaired)
    assert blueprint.model_dump() == before
    for original, event in zip(
        blueprint.event_mappings, repaired.event_mappings, strict=True
    ):
        assert event.timestamp_expression == original.timestamp_expression
        assert event.event_id_expression == original.event_id_expression
        assert event.where_condition == original.where_condition
        assert event.time_contract.encoding == "relative_seconds"
        assert event.time_contract.origin == "1970-01-01T00:00:00Z"
        assert event.time_contract.invalid_policy == "reject"
    assert not any(
        issue.code
        in {"declared_time_contract_mismatch", "value_expression_join_unresolved"}
        for issue in BlueprintConsistencyValidator().validate(schema, repaired)
    )
    with pytest.raises(ValueError, match="Stale"):
        apply_blueprint_repair_plan(repaired, plan)


@pytest.mark.parametrize("source_key", ["first_key", "last_key"])
def test_explicit_fk_choice_aliases_and_equivalent_condition_are_supported(source_key):
    schema, blueprint = wrong_lookup()
    event = blueprint.event_mappings[0]
    event.timestamp_expression = (
        f'(SELECT c.elapsed FROM "clock" AS c WHERE observations.{source_key} = c.id)'
    )
    correction = declared_time_correction(schema, event)
    assert correction is not None
    assert set(correction.changes) == {"time_contract"}
    assert correction.evidence_ids == ["source-time:clock.elapsed"]


def test_composite_target_key_requires_complete_fk_binding():
    schema, blueprint = wrong_lookup()
    clock = schema.get_table("clock")
    clock.columns.append(ColumnInfo(name="segment", data_type="INTEGER"))
    clock.primary_key = ["id", "segment"]
    source = schema.get_table("observations")
    source.columns.append(ColumnInfo(name="segment", data_type="INTEGER"))
    source.foreign_keys = [
        ForeignKeyInfo(
            source_table="observations",
            source_columns=["first_key", "segment"],
            target_table="clock",
            target_columns=["id", "segment"],
        )
    ]
    event = blueprint.event_mappings[0]
    event.timestamp_expression = (
        "(SELECT c.elapsed FROM clock c WHERE c.segment = observations.segment "
        "AND c.id = observations.first_key)"
    )
    assert declared_time_correction(schema, event) is not None
    event.timestamp_expression = (
        "(SELECT c.elapsed FROM clock c WHERE c.id = observations.first_key)"
    )
    assert declared_time_correction(schema, event) is None


@pytest.mark.parametrize(
    "expression",
    [
        "(SELECT c.elapsed / 1000 FROM clock c WHERE c.id = observations.first_key)",
        "(SELECT MAX(c.elapsed) FROM clock c WHERE c.id = observations.first_key)",
        "(SELECT c.elapsed FROM clock c WHERE c.id = observations.first_key LIMIT 1)",
        "(SELECT c.elapsed FROM clock c ORDER BY c.id LIMIT 1)",
        "(SELECT c.elapsed FROM clock c WHERE c.id = observations.first_key "
        "OR c.id = observations.last_key)",
        "(SELECT c.elapsed FROM clock c WHERE c.id = observations.first_key "
        "AND c.id = observations.last_key)",
        "(SELECT c.elapsed FROM clock c WHERE c.id = observations.first_key "
        "AND c.elapsed > 0)",
        "(SELECT c.elapsed FROM clock c JOIN kinds k ON k.id = c.id "
        "WHERE c.id = observations.first_key)",
        "(SELECT c.elapsed FROM clock c WHERE c.id = observations.id)",
        "(SELECT observations.elapsed FROM clock observations "
        "WHERE observations.id = observations.first_key)",
    ],
)
def test_transformed_ambiguous_or_row_selecting_lookups_are_not_rewritten(expression):
    schema, blueprint = wrong_lookup()
    event = blueprint.event_mappings[0]
    event.timestamp_expression = expression
    assert declared_time_correction(schema, event) is None


@pytest.mark.parametrize(
    "defect", ["no_fk", "nonunique_target", "no_contract", "same_contract"]
)
def test_missing_support_or_already_correct_contract_does_not_create_patch(defect):
    schema, blueprint = wrong_lookup()
    event = blueprint.event_mappings[0]
    if defect == "no_fk":
        schema.get_table("observations").foreign_keys = []
    elif defect == "nonunique_target":
        schema.get_table("clock").primary_key = []
    elif defect == "no_contract":
        schema.metadata["declared_time_contracts"] = {}
    else:
        event.time_contract = TimeContract.model_validate(
            schema.metadata["declared_time_contracts"]["clock.elapsed"]
        )
    assert declared_time_correction(schema, event) is None


def test_missing_mapping_contract_is_filled_from_declared_lookup_clock():
    schema, blueprint = wrong_lookup()
    event = blueprint.event_mappings[0]
    event.time_contract = None
    correction = declared_time_correction(schema, event)
    assert correction is not None
    assert correction.changes["time_contract"]["encoding"] == "relative_seconds"
