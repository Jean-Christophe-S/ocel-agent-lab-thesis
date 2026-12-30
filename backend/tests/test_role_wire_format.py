import pytest

from app.agents.blueprint_delta import BlueprintDelta
from app.domain.models import EventObjectMapping


def mapping():
    return {
        "event_type": "Observation",
        "object_type": "Specimen",
        "object_id_expression": "observations.specimen_id",
        "qualifier_kind": "object_role",
        "role_namespace_version": "1.0",
        "role_key": "reference",
    }


def test_explicit_registered_role_supplies_plain_serialized_qualifier():
    result = EventObjectMapping.model_validate(mapping())
    assert result.qualifier == "reference"
    assert result.role_key == "reference"


def test_nested_role_is_flattened_without_semantic_or_identity_changes():
    value = mapping()
    value["qualifier"] = {
        key: value.pop(key)
        for key in ["qualifier_kind", "role_namespace_version", "role_key"]
    }
    result = EventObjectMapping.model_validate(value)
    assert result.object_id_expression == "observations.specimen_id"
    assert result.qualifier == "reference"
    delta = BlueprintDelta.model_validate(
        {
            "additions": [{"kind": "e2o", "value": value}],
            "rationale": "Existing explicit source reference",
        }
    )
    assert len(delta.additions) == 1


def test_subject_and_explicit_alias_keep_the_link_specific_role():
    for stated in ("subject", "focal object"):
        value = mapping()
        value["role_key"] = stated
        result = EventObjectMapping.model_validate(value)
        assert result.role_key == result.qualifier == "subject"


def test_prose_is_preserved_separately_and_known_conflicting_roles_fail():
    value = {**mapping(), "role_key": "subject", "qualifier": "The measured specimen.",
             "qualifier_description": None}
    result = EventObjectMapping.model_validate(value)
    from app.agents.sql_generation import _e2o_qualifier

    assert _e2o_qualifier(result) == "subject"
    assert result.qualifier == "The measured specimen."
    assert result.qualifier_description == "The measured specimen."
    with pytest.raises(ValueError, match="conflicts"):
        EventObjectMapping.model_validate({**mapping(), "qualifier": "subject"})


@pytest.mark.parametrize(
    "defect",
    ["legacy", "unknown_role", "unknown_version", "conflict", "unknown_nested_field"],
)
def test_missing_or_conflicting_role_semantics_are_not_guessed(defect):
    value = mapping()
    if defect == "legacy":
        value.pop("qualifier_kind")
    elif defect == "unknown_role":
        value["role_key"] = "owns"
    elif defect == "unknown_version":
        value["role_namespace_version"] = "future"
    elif defect == "conflict":
        value["qualifier"] = {"role_key": "primary"}
    else:
        value["qualifier"] = {"unknown": "do_not_drop"}
    with pytest.raises(ValueError):
        EventObjectMapping.model_validate(value)
