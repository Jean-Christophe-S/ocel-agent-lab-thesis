"""Neutral options reduce recipe effort without approving guessed relations."""

from copy import deepcopy

import pytest

from app.agents.o2o_recipes import json_co_reference_options
from app.domain.models import ObjectObjectMapping
from app.validation.json_relation_contract import validate_json_relation_contract


def _candidate():
    return {
        "item_id": "relation:opaque",
        "kind": "json_family_pair",
        "source_table": "t0",
        "target_table": "t0",
        "source_columns": ["p0"],
        "json_column": "p0",
        "array_path": "$.r0",
        "source_prefix": "Z-",
        "target_prefix": "Q-",
        "evidence_references": ["column:t0.p0"],
        "observed_pairs": [
            {"source_id": "Z-1", "target_id": "Q-1"},
            {"source_id": "Z-2", "target_id": "Q-1"},
        ],
    }


def _endpoints(source_types=("OpaqueA",), target_types=("OpaqueB",)):
    return [
        {
            "side": side,
            "observed_values": [value],
            "objects": [
                {
                    "object_type": name,
                    "object_id_expression": "t1.x0",
                    "basis": ["exact_bounded_reference_value_overlap"],
                    # An input's claim of full coverage must not be promoted.
                    "complete_endpoint_coverage_verified": True,
                }
                for name in names
            ],
        }
        for side, value, names in (
            ("source", "Z-1", source_types),
            ("target", "Q-1", target_types),
        )
    ]


def test_neutral_typed_template_preserves_recipe_orientation_and_never_maps():
    candidate, endpoints = _candidate(), _endpoints()
    before = deepcopy((candidate, endpoints))
    result = json_co_reference_options(candidate, endpoints)
    assert (candidate, endpoints) == before
    assert result["total_option_count"] == 1
    option = result["options"][0]
    mapping = ObjectObjectMapping.model_validate(option["mapping_template"])
    validate_json_relation_contract(mapping)
    assert mapping.source_object_type == "OpaqueA"
    assert mapping.target_object_type == "OpaqueB"
    assert mapping.source_object_id_expression == "t0.p0"
    assert mapping.target_object_id_expression == "t0.p0"
    assert mapping.json_relation_source.source_prefix == "Z-"
    assert mapping.json_relation_source.target_prefix == "Q-"
    assert mapping.json_relation_source.array_path == "$.r0"
    assert mapping.json_relation_source.evidence_references == ["column:t0.p0"]
    for field in (
        "inverse_relation_type",
        "canonical_direction",
        "relation_description",
    ):
        assert field not in option["mapping_template"]
    assert option["review_required"]
    assert not option["automatic_mapping_eligible"]
    assert not option["complete_endpoint_coverage_verified"]
    assert not option["business_semantics_established"]
    assert option["missing_endpoint_policy"] == "skip_with_audit"
    assert "missing_endpoint_rows_skipped_with_audit" in option["requires_verification"]
    assert "absent optional" in option["proposal_instruction"]
    assert all(
        not b["complete_endpoint_coverage_verified"]
        for b in option["existing_endpoint_bindings"]
    )


def test_ambiguous_existing_types_have_bounded_choices_not_arbitrary_selection():
    endpoints = _endpoints(("A2", "A1", "A1"), ("B2", "B1", "B3"))
    result = json_co_reference_options(_candidate(), endpoints)
    assert result["total_option_count"] == 6
    assert result["returned_option_count"] == 4
    assert result["omitted_option_count"] == 2
    assert result["truncated"]
    types = [
        (
            o["mapping_template"]["source_object_type"],
            o["mapping_template"]["target_object_type"],
        )
        for o in result["options"]
    ]
    assert types == [("A1", "B1"), ("A1", "B2"), ("A1", "B3"), ("A2", "B1")]
    assert result == json_co_reference_options(_candidate(), list(reversed(endpoints)))


@pytest.mark.parametrize("limit, returned", [(0, 0), (1, 1), (3, 3), (100, 4)])
def test_requested_limit_and_hard_four_option_cap_are_disclosed(limit, returned):
    result = json_co_reference_options(
        _candidate(), _endpoints(("A1", "A2", "A3"), ("B1", "B2")), limit
    )
    assert len(result["options"]) == returned
    assert result["maximum_options"] == min(limit, 4)
    assert result["omitted_option_count"] == 6 - returned


@pytest.mark.parametrize("limit", [-1, True, 1.5, "4"])
def test_invalid_limit_is_explicit(limit):
    with pytest.raises(ValueError, match="non-negative integer"):
        json_co_reference_options(_candidate(), _endpoints(), limit)


@pytest.mark.parametrize(
    "change, reason",
    [
        ({"kind": "json_role_pair"}, "not_an_observed_json_family_pair"),
        ({"json_column": None}, "json_source_column_not_exactly_bound"),
        ({"source_columns": ["p0", "x0"]}, "json_source_column_not_exactly_bound"),
        ({"target_table": "t1"}, "json_endpoints_not_on_same_source"),
        ({"target_columns": ["p1"]}, "json_endpoints_not_on_same_source"),
        ({"evidence_references": []}, "source_column_has_no_observed_citation"),
        ({"target_prefix": "Z-1"}, "invalid_or_overlapping_json_pair_recipe"),
        ({"source_prefix": ""}, "invalid_or_overlapping_json_pair_recipe"),
        ({"array_path": "$.r0[]"}, "invalid_or_overlapping_json_pair_recipe"),
        ({"array_path": "$.secrets"}, "sensitive_source_not_available_for_review"),
        ({"array_path": "$.api_key.r0"}, "sensitive_source_not_available_for_review"),
        (
            {
                "source_table": "secrets",
                "target_table": "secrets",
                "evidence_references": ["column:secrets.p0"],
            },
            "sensitive_source_not_available_for_review",
        ),
        (
            {
                "json_column": "password",
                "source_columns": ["password"],
                "evidence_references": ["column:t0.password"],
            },
            "sensitive_source_not_available_for_review",
        ),
    ],
)
def test_invalid_or_sensitive_observation_never_gets_a_recipe(change, reason):
    candidate = {**_candidate(), **change}
    result = json_co_reference_options(candidate, _endpoints())
    assert not result["options"]
    assert result["unavailable_reason"] == reason


def test_missing_type_is_not_invented_from_a_prefix_or_a_name():
    result = json_co_reference_options(_candidate(), _endpoints(target_types=()))
    assert not result["options"]
    assert result["missing_binding_sides"] == ["target"]


@pytest.mark.parametrize(
    "basis",
    [[], ["exact_inspected_identity_expression"], ["prefix_looks_like_object_name"]],
)
def test_expression_or_prefix_match_without_actual_values_is_insufficient(basis):
    endpoints = _endpoints()
    endpoints[0]["objects"][0]["basis"] = basis
    result = json_co_reference_options(_candidate(), endpoints)
    assert not result["options"]
    assert result["missing_binding_sides"] == ["source"]


def test_side_values_must_overlap_actual_pairs_not_merely_the_family_prefix():
    endpoints = _endpoints()
    endpoints[0]["observed_values"] = ["Z-999"]
    result = json_co_reference_options(_candidate(), endpoints)
    assert not result["options"]
    assert result["missing_binding_sides"] == ["source"]


def test_scalar_identity_values_can_bind_but_do_not_prove_full_coverage():
    endpoints = _endpoints()
    endpoints[0]["objects"][0]["basis"] = ["exact_bounded_identity_value_overlap"]
    result = json_co_reference_options(_candidate(), endpoints)
    assert len(result["options"]) == 1
    assert not result["complete_endpoint_coverage_verified"]


def test_sample_ambiguity_is_not_hidden_or_automatically_accepted():
    candidate = {**_candidate(), "ambiguous_sample_rows": 2}
    result = json_co_reference_options(candidate, _endpoints())
    assert len(result["options"]) == 1
    assert result["sampled_ambiguity_observed"]
    assert (
        "full_source_no_ambiguous_endpoint_families"
        in result["options"][0]["requires_verification"]
    )
    assert not result["automatic_mapping_eligible"]


@pytest.mark.parametrize(
    "invalid",
    [None, {}, [None], [{"side": "source", "observed_values": None, "objects": None}]],
)
def test_malformed_endpoint_payload_remains_unavailable_without_crashing(invalid):
    result = json_co_reference_options(_candidate(), invalid)
    assert not result["options"]
    assert result["missing_binding_sides"] == ["source", "target"]
