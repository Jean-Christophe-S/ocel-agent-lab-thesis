"""A filtered JSON family need not participate in every event discriminator."""

import pytest

from app.domain.models import ExtractionBlueprint
from app.validation.materialized_data import _expected_e2o_issues


def fixture():
    blueprint = ExtractionBlueprint.model_validate(
        {
            "target_process": "Observations",
            "extraction_scope": "Source reference arrays",
            "object_to_object_mappings": [],
            "attribute_mappings": [],
            "join_paths": [],
            "filters": [],
            "assumptions": [],
            "uncertainties": [],
            "event_mappings": [
                {
                    "event_type": name,
                    "activity_label": name,
                    "source_table": "observations",
                    "event_id_expression": "observations.id",
                    "timestamp_expression": "observations.time",
                }
                for name in ["A", "B"]
            ],
            "object_mappings": [
                {
                    "object_type": family,
                    "source_table": "observations",
                    "object_id_expression": "observations.refs",
                    "object_role": "reference",
                    "reference_semantic_status": "unverified",
                    "reference_sources": [
                        {
                            "source_table": "observations",
                            "json_column": "refs",
                            "array_path": "$",
                            "value_prefix": family + ":",
                            "evidence_references": ["json:observations:refs"],
                        }
                    ],
                }
                for family in ["X", "Y"]
            ],
            "event_to_object_mappings": [
                {
                    "event_type": event,
                    "object_type": family,
                    "object_id_expression": "observations.refs",
                    "qualifier": "reference",
                    "qualifier_kind": "object_role",
                    "role_namespace_version": "1.0",
                    "role_key": "reference",
                }
                for event in ["A", "B"]
                for family in ["X", "Y"]
            ],
        }
    )
    events = [
        {"event_id": "a", "event_type": "A"},
        {"event_id": "b", "event_type": "B"},
    ]
    objects = [
        {"object_id": "X:1", "object_type": "X"},
        {"object_id": "Y:1", "object_type": "Y"},
    ]
    relations = [
        {"event_id": "a", "object_id": "X:1", "object_type": "X"},
        {"event_id": "b", "object_id": "Y:1", "object_type": "Y"},
    ]
    return blueprint, events, objects, relations


def test_sparse_reference_families_remain_visible_without_false_cartesian_blockers():
    blueprint, events, objects, relations = fixture()
    issues = _expected_e2o_issues(blueprint, events, objects, relations, {}, True)
    assert len(issues) == 2
    assert all(not i.blocking and i.severity == "warning" for i in issues)
    assert all(i.observed["conditional_reference"] for i in issues)
    assert all(i.expected["minimum_materialized_rows"] == 0 for i in issues)


@pytest.mark.parametrize("reason", ["required_lifecycle", "wrong_binding", "primary"])
def test_required_or_unsupported_reference_pairs_still_block(reason):
    blueprint, events, objects, relations = fixture()
    obj = blueprint.object_mappings[1]
    mapping = blueprint.event_to_object_mappings[1]  # A -> Y is absent
    if reason == "required_lifecycle":
        obj.expected_lifecycle_coverage = ["A"]
    elif reason == "wrong_binding":
        mapping.object_id_expression = "observations.other_column"
    else:
        obj.object_role = "primary"
    issues = _expected_e2o_issues(blueprint, events, objects, relations, {}, True)
    issue = next(
        i
        for i in issues
        if i.observed["event_type"] == "A" and i.observed["object_type"] == "Y"
    )
    assert issue.blocking
    assert not issue.observed["conditional_reference"]
