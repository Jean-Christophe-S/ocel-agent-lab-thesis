"""Neutral observation metadata is exact and never silently repaired."""

from copy import deepcopy
from itertools import product
from types import SimpleNamespace

import pytest

from app.validation.json_relation_contract import (
    JSON_COREFERENCE_DESCRIPTION,
    JSON_COREFERENCE_NAMESPACE,
    JSON_COREFERENCE_QUALIFIER,
    JsonRelationContractError,
    sensitive_json_path,
    validate_json_relation_contract,
)


def _mapping(**changes):
    # Pure contract tests require neither a database nor extraction/prompt code.
    fields = {
        "semantic_basis": "source_reference",
        "qualifier": JSON_COREFERENCE_QUALIFIER,
        "relation_type": None,
        "predicate_namespace_version": None,
        "inverse_relation_type": None,
        "canonical_direction": None,
        "relation_description": None,
    }
    return SimpleNamespace(**(fields | changes))


@pytest.mark.parametrize(
    "relation,namespace,description",
    list(
        product(
            (None, JSON_COREFERENCE_QUALIFIER),
            (None, JSON_COREFERENCE_NAMESPACE),
            (None, JSON_COREFERENCE_DESCRIPTION),
        )
    ),
)
def test_exact_neutral_metadata_and_its_optional_forms_are_accepted_unchanged(
    relation, namespace, description
):
    mapping = _mapping(
        relation_type=relation,
        predicate_namespace_version=namespace,
        relation_description=description,
    )
    before = deepcopy(vars(mapping))
    assert validate_json_relation_contract(mapping) is None
    assert vars(mapping) == before


@pytest.mark.parametrize(
    "field,value",
    [
        ("semantic_basis", None),
        ("semantic_basis", "business_relationship"),
        ("qualifier", "observed_co_reference_owns_permanently"),
        ("qualifier", "Observed_Co_Reference"),
        ("qualifier", "observed_co_reference "),
        ("relation_type", "observed_co_reference_owns_permanently"),
        ("relation_type", "observed_co_reference_ab"),
        ("relation_type", "observed-co-reference"),
        ("predicate_namespace_version", "domain:1.0"),
        ("predicate_namespace_version", "source_co_reference@2"),
        ("inverse_relation_type", "owned_by"),
        ("inverse_relation_type", "observed_co_reference"),
        ("canonical_direction", "forward"),
        ("canonical_direction", "inverse"),
        ("relation_description", "A owns B permanently."),
        ("relation_description", "The first object causes the second."),
        ("relation_description", "Neutral-looking model-authored paraphrase."),
        ("relation_description", JSON_COREFERENCE_DESCRIPTION + " A owns B."),
        ("relation_description", ""),
    ],
)
def test_adversarial_or_alternate_metadata_is_rejected_without_mutation(field, value):
    mapping = _mapping(**{field: value})
    before = deepcopy(vars(mapping))
    with pytest.raises(JsonRelationContractError) as caught:
        validate_json_relation_contract(mapping)
    assert caught.value.code == "json_o2o_neutral_contract_invalid"
    assert caught.value.invalid_fields == (field,)
    assert field in str(caught.value)
    assert vars(mapping) == before


def test_prefixed_business_claim_counterexample_cannot_pass_as_neutral_observation():
    mapping = _mapping(
        qualifier="observed_co_reference_owns_permanently",
        relation_type="observed_co_reference_owns_permanently",
        predicate_namespace_version="domain:1.0",
        inverse_relation_type="owned_by",
        canonical_direction="forward",
        relation_description="A owns B permanently; this is business ownership.",
    )
    before = deepcopy(vars(mapping))
    with pytest.raises(JsonRelationContractError) as caught:
        validate_json_relation_contract(mapping)
    assert set(caught.value.invalid_fields) == set(before) - {"semantic_basis"}
    assert vars(mapping) == before


@pytest.mark.parametrize(
    "path",
    [
        "$.secrets",
        "$.profile.Password",
        "$.data.access_token.refs",
        "$.data.private_key",
        "$.Credentials.refs",
        "$.settings.api_key",
    ],
)
def test_sensitive_nested_paths_share_the_evidence_boundary_policy(path):
    assert sensitive_json_path(path)


@pytest.mark.parametrize("path", ["$", "$.references", "$.records.refs", "$.data.ids"])
def test_safe_paths_are_not_automatically_rejected(path):
    assert not sensitive_json_path(path)


def test_contract_needs_no_relation_qualifier_context_or_ground_truth():
    first, second = _mapping(), _mapping()
    first.source_object_type = "AnonymousA"
    first.target_object_type = "AnonymousB"
    second.source_object_type = "DifferentDomainObject"
    second.target_object_type = "AnotherObject"
    assert validate_json_relation_contract(first) is None
    assert validate_json_relation_contract(second) is None
