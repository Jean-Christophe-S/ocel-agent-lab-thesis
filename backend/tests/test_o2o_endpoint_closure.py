"""Timestamp batches cannot hide independently inspected missing identities."""

import json
from types import SimpleNamespace

import pytest

from app.agents.blueprint import _coverage_decision_work
from app.agents.o2o_endpoint_closure import missing_endpoint_identity_work
from app.agents.o2o_planning import o2o_decision_work
from app.domain.models import (
    CoverageDecision,
    EventMapping,
    ObjectMapping,
    SchemaContext,
)
from app.evidence.models import EvidenceNeed, PartialBlueprintProposal
from app.validation.json_references import describe_json


def _fixture():
    profile = {
        **describe_json(['["X-1", "Y-4"]', '["X-2", "Y-5"]']),
        "column": "refs_json",
        "evidence_id": "json:cached:refs_json",
    }
    schema = SchemaContext.model_validate(
        {
            "tables": [
                {
                    "name": "cached",
                    "row_count": 2,
                    "columns": [{"name": "refs_json", "data_type": "TEXT"}],
                    "sample_rows": [
                        {"refs_json": '["X-1", "Y-4"]'},
                        {"refs_json": '["X-2", "Y-5"]'},
                    ],
                    "metadata": {"json_structure_profiles": [profile]},
                },
                {
                    "name": "clock",
                    "row_count": 1,
                    "columns": [
                        {"name": "id", "data_type": "INTEGER", "is_primary_key": True},
                        {"name": "happened_at", "data_type": "TEXT"},
                    ],
                    "sample_rows": [{"id": 7, "happened_at": "2025-01-01"}],
                    "primary_key": ["id"],
                },
            ]
        }
    )
    proposal = PartialBlueprintProposal(
        target_process="Observed sources",
        object_mappings=[
            ObjectMapping(
                object_type="Known",
                source_table="clock",
                object_id_expression="clock.id",
            )
        ],
        event_mappings=[
            EventMapping(
                event_type="Observed",
                activity_label="Observed",
                source_table="clock",
                event_id_expression="clock.id",
                timestamp_expression="clock.happened_at",
            )
        ],
    )
    selection = SimpleNamespace(
        selected_candidate=SimpleNamespace(relevant_tables=["cached", "clock"])
    )
    return schema, proposal, selection


def _candidate(schema, proposal, selection):
    return next(
        item
        for item in o2o_decision_work(schema, proposal, selection)["items"]
        if item["kind"] == "json_family_pair"
    )


def test_cached_missing_endpoints_remain_available_during_other_clock_work():
    schema, proposal, selection = _fixture()
    before = proposal.model_dump_json()
    need = EvidenceNeed.model_validate(
        {
            "need_id": "clock-unit",
            "requesting_component": "event",
            "stage": "agent_3",
            "question": "What is the source clock contract?",
            "rationale": "The selected event clock remains unresolved",
            "question_type": "timestamp_profile",
            "tables": ["clock"],
            "columns": {"clock": ["happened_at"]},
            "expected_result_shape": "distribution",
            "decision_to_support": "Determine clock contract",
            "blocking": True,
            "decision_item_ids": ["event:clock.happened_at"],
        }
    )
    focused = _coverage_decision_work(
        schema, proposal, selection, evidence_needs=[need]
    )
    assert not focused["reference_identity_advisor"]["items"]
    work = o2o_decision_work(schema, proposal, selection)[
        "missing_endpoint_identity_work"
    ]
    assert {item["literal_family"] for item in work["items"]} == {"X-", "Y-"}
    assert all(
        item["reference_source_options"][0]["source_table"] == "cached"
        for item in work["items"]
    )
    assert all(
        not item["complete_source_identity_coverage"]
        and not item["automatic_mapping_eligible"]
        for item in work["items"]
    )
    assert work["provider_calls_added"] == work["source_queries_added"] == 0
    assert proposal.model_dump_json() == before
    assert proposal.object_to_object_mappings == []


@pytest.mark.parametrize(
    "mutation",
    [
        "sample_miss",
        "unknown_source",
        "unknown_column",
        "unknown_path",
        "unknown_prefix",
        "uninspected",
        "uncited_profile",
        "malformed_family",
        "sensitive_path",
        "sensitive_column",
        "outside_scope",
    ],
)
def test_unproven_or_sensitive_endpoint_values_do_not_become_identity_proposals(
    mutation,
):
    schema, proposal, selection = _fixture()
    candidate = _candidate(schema, proposal, selection)
    profile = schema.get_table("cached").metadata["json_structure_profiles"][0]
    if mutation == "sample_miss":
        candidate["observed_pairs"] = [{"source_id": "X-999", "target_id": "Y-999"}]
    elif mutation == "unknown_source":
        candidate["source_table"] = "unseen"
    elif mutation == "unknown_column":
        candidate["json_column"] = "absent"
    elif mutation == "unknown_path":
        candidate["array_path"] = "$.absent"
    elif mutation == "unknown_prefix":
        candidate["source_prefix"], candidate["target_prefix"] = "Missing-", "Other-"
    elif mutation == "uninspected":
        schema.get_table("cached").metadata["json_structure_profiles"] = []
    elif mutation == "uncited_profile":
        profile["evidence_id"] = "unavailable:invented"
    elif mutation == "malformed_family":
        profile["reference_family_hypotheses"] = [{"value_prefix": "X-"}, None]
    elif mutation == "sensitive_path":
        candidate["array_path"] = "$.secrets"
        for family in profile["reference_family_hypotheses"]:
            family["array_path"] = "$.secrets"
    elif mutation == "sensitive_column":
        schema.get_table("cached").columns[0].name = "secret_refs"
        profile["column"], profile["evidence_id"] = (
            "secret_refs",
            "json:cached:secret_refs",
        )
        candidate["json_column"] = "secret_refs"
    elif mutation == "outside_scope":
        selection.selected_candidate.relevant_tables = ["clock"]
    work = missing_endpoint_identity_work(schema, proposal, selection, [candidate])
    assert work["items"] == []


def test_existing_endpoint_binding_and_grounded_identity_exclusions_are_respected():
    schema, proposal, selection = _fixture()
    candidate = _candidate(schema, proposal, selection)
    for endpoint in candidate["existing_endpoint_candidates"]:
        endpoint["missing_binding"] = False
    assert not missing_endpoint_identity_work(schema, proposal, selection, [candidate])[
        "items"
    ]
    candidate = _candidate(schema, proposal, selection)
    proposal.coverage_decisions = [
        CoverageDecision(
            item_id=f"reference:cached.refs_json:$:{prefix}",
            disposition="excluded",
            basis="not_an_identity",
            rationale="Reviewed category values",
            evidence_references=["column:cached.refs_json"],
        )
        for prefix in ["X-", "Y-"]
    ]
    assert not missing_endpoint_identity_work(schema, proposal, selection, [candidate])[
        "items"
    ]


def test_package_bounds_defer_families_without_pretending_complete_coverage():
    schema, proposal, selection = _fixture()
    candidate = _candidate(schema, proposal, selection)
    extra = schema.get_table("cached").model_copy(deep=True)
    extra.name = "other_cached"
    extra.metadata["json_structure_profiles"][0]["evidence_id"] = (
        "json:other_cached:refs_json"
    )
    schema.tables.append(extra)
    selection.selected_candidate.relevant_tables.append("other_cached")
    work = missing_endpoint_identity_work(
        schema, proposal, selection, [candidate], maximum_families=1, maximum_sources=1
    )
    assert len(work["items"]) == work["maximum_families"] == 1
    assert work["omitted_family_count"] == 1 and work["truncated"]
    assert len(work["deferred_literal_families"]) == 1
    assert len(work["items"][0]["reference_source_options"]) == 1
    assert work["items"][0]["supported_source_count"] == 2
    assert work["items"][0]["omitted_source_count"] == 1
    assert all(not i["complete_source_identity_coverage"] for i in work["items"])
    # No mutable alias is returned into an authored blueprint component.
    assert (
        json.loads(proposal.model_dump_json())["object_mappings"][0]["object_type"]
        == "Known"
    )


def test_one_off_pair_endpoint_can_reuse_exact_stable_identity_on_other_cached_source():
    schema, proposal, selection = _fixture()
    candidate = _candidate(schema, proposal, selection)
    profile = schema.get_table("cached").metadata["json_structure_profiles"][0]
    family = next(
        f for f in profile["reference_family_hypotheses"] if f["value_prefix"] == "Y-"
    )
    family.update(
        sample_ids=["Y-4"], distinct_sample_id_count=1, repeated_sample_id_count=0
    )
    support = schema.get_table("cached").model_copy(deep=True)
    support.name = "identities"
    support.metadata["json_structure_profiles"] = [
        {
            **describe_json(['["Y-4"]', '["Y-6"]']),
            "column": "refs_json",
            "evidence_id": "json:identities:refs_json",
        }
    ]
    schema.tables.append(support)
    selection.selected_candidate.relevant_tables.append("identities")
    package = next(
        p
        for p in missing_endpoint_identity_work(
            schema, proposal, selection, [candidate]
        )["items"]
        if p["literal_family"] == "Y-"
    )
    assert (
        package["endpoint_obligations"][0]["reference_item_id"]
        == "reference:identities.refs_json:$:Y-"
    )
    assert package["endpoint_obligations"][0]["exact_matching_sample_ids"] == ["Y-4"]
    assert package["reference_source_options"][0]["source_table"] == "identities"
    assert not package["complete_source_identity_coverage"]
    # Same prefix but no shared inspected literal value cannot bridge the scopes.
    support.metadata["json_structure_profiles"][0] = {
        **describe_json(['["Y-8"]', '["Y-9"]']),
        "column": "refs_json",
        "evidence_id": "json:identities:refs_json",
    }
    assert all(
        p["literal_family"] != "Y-"
        for p in missing_endpoint_identity_work(
            schema, proposal, selection, [candidate]
        )["items"]
    )


def _other_source(schema, selection, *, overlapping=False, scoped=True):
    extra = schema.get_table("cached").model_copy(deep=True)
    extra.name = "other"
    samples = ['["X-1"]', '["X-3"]'] if overlapping else ['["X-777"]', '["X-778"]']
    extra.metadata["json_structure_profiles"] = [
        {
            **describe_json(samples),
            "column": "refs_json",
            "evidence_id": "json:other:refs_json",
        }
    ]
    schema.tables.append(extra)
    if scoped:
        selection.selected_candidate.relevant_tables.append("other")
    return extra


def _reference_object(object_type, table, prefix="X-"):
    return ObjectMapping.model_validate(
        {
            "object_type": object_type,
            "source_table": table,
            "object_id_expression": table + ".refs_json",
            "object_role": "reference",
            "reference_semantic_status": "source_grounded",
            "reference_sources": [
                {
                    "source_table": table,
                    "json_column": "refs_json",
                    "array_path": "$",
                    "value_prefix": prefix,
                    "evidence_references": [f"json:{table}:refs_json"],
                }
            ],
        }
    )


def test_prefix_only_disjoint_scoped_source_never_becomes_endpoint_source_option():
    schema, proposal, selection = _fixture()
    candidate = _candidate(schema, proposal, selection)
    _other_source(schema, selection)
    work = missing_endpoint_identity_work(schema, proposal, selection, [candidate])
    package = next(p for p in work["items"] if p["literal_family"] == "X-")
    assert package["supported_source_count"] == 1
    assert {s["source_table"] for s in package["reference_source_options"]} == {
        "cached"
    }


@pytest.mark.parametrize("scoped", [True, False])
def test_existing_disjoint_prefix_object_cannot_supply_namespace_or_semantic_status(
    scoped,
):
    schema, proposal, selection = _fixture()
    candidate = _candidate(schema, proposal, selection)
    _other_source(schema, selection, scoped=scoped)
    proposal.object_mappings.append(_reference_object("DifferentNamespace", "other"))
    before = proposal.model_dump_json()
    work = missing_endpoint_identity_work(schema, proposal, selection, [candidate])
    package = next(p for p in work["items"] if p["literal_family"] == "X-")
    assert package["object_identity_template"]["object_type"] == "Reference:X-"
    assert package["object_identity_template"]["source_table"] == "cached"
    assert (
        package["object_identity_template"]["reference_semantic_status"] == "unverified"
    )
    assert proposal.model_dump_json() == before


def test_existing_exact_supported_identity_can_preserve_authored_type_and_status():
    schema, proposal, selection = _fixture()
    candidate = _candidate(
        schema, proposal, selection
    )  # stale work may lack its new binding
    _other_source(schema, selection, overlapping=True)
    proposal.object_mappings.append(_reference_object("ExistingIdentity", "other"))
    work = missing_endpoint_identity_work(schema, proposal, selection, [candidate])
    package = next(p for p in work["items"] if p["literal_family"] == "X-")
    assert package["object_identity_template"]["object_type"] == "ExistingIdentity"
    assert (
        package["object_identity_template"]["reference_semantic_status"]
        == "source_grounded"
    )
    assert {s["source_table"] for s in package["reference_source_options"]} == {
        "cached",
        "other",
    }


def test_disjoint_authored_neutral_name_collision_abstains_visibly_instead_of_merging():
    schema, proposal, selection = _fixture()
    candidate = _candidate(schema, proposal, selection)
    _other_source(schema, selection)
    proposal.object_mappings.append(_reference_object("Reference:X-", "other"))
    before = proposal.model_dump_json()
    work = missing_endpoint_identity_work(schema, proposal, selection, [candidate])
    assert all(p["literal_family"] != "X-" for p in work["items"])
    assert work["identity_scope_review"][0]["literal_family"] == "X-"
    assert (
        work["identity_scope_review"][0]["reason"]
        == "object_identity_scope_requires_review"
    )
    assert work["truncated"] and not work["automatic_mapping_changes"]
    assert proposal.model_dump_json() == before


def test_compatible_other_family_does_not_authorize_disjoint_prefix_reuse():
    schema, proposal, selection = _fixture()
    candidate = _candidate(schema, proposal, selection)
    _other_source(schema, selection)
    previous = _reference_object("DifferentNamespace", "other")
    previous.source_table = "cached"
    previous.object_id_expression = "cached.refs_json"
    previous.reference_sources.append(
        _reference_object("Unused", "cached", "Y-").reference_sources[0]
    )
    proposal.object_mappings.append(previous)
    work = missing_endpoint_identity_work(schema, proposal, selection, [candidate])
    package = next(p for p in work["items"] if p["literal_family"] == "X-")
    assert package["object_identity_template"]["object_type"] == "Reference:X-"
    assert (
        package["object_identity_template"]["reference_semantic_status"] == "unverified"
    )


@pytest.mark.parametrize(
    "field",
    [
        "source_table",
        "json_column",
        "array_path",
        "existing_endpoint_candidates",
        "observed_pairs",
    ],
)
@pytest.mark.parametrize("malformed", [None, [], {"not": "a scalar"}])
def test_malformed_nested_candidate_shapes_fail_safe(field, malformed):
    schema, proposal, selection = _fixture()
    candidate = _candidate(schema, proposal, selection)
    candidate[field] = malformed
    assert (
        missing_endpoint_identity_work(schema, proposal, selection, [candidate])[
            "items"
        ]
        == []
    )


@pytest.mark.parametrize(
    "change",
    [
        {"side": []},
        {"side": None},
        {"missing_binding": "true"},
        {"missing_binding": 1},
        {"objects": [{"object_type": "AlreadyBound"}]},
    ],
)
def test_malformed_or_already_bound_endpoint_does_not_request_new_identity(change):
    schema, proposal, selection = _fixture()
    candidate = _candidate(schema, proposal, selection)
    for endpoint in candidate["existing_endpoint_candidates"]:
        endpoint.update(change)
    assert (
        missing_endpoint_identity_work(schema, proposal, selection, [candidate])[
            "items"
        ]
        == []
    )


def test_multiple_authored_exact_identity_names_require_explicit_scope_review():
    schema, proposal, selection = _fixture()
    candidate = _candidate(schema, proposal, selection)
    proposal.object_mappings.extend(
        [_reference_object("ScopeA", "cached"), _reference_object("ScopeB", "cached")]
    )
    work = missing_endpoint_identity_work(schema, proposal, selection, [candidate])
    assert all(p["literal_family"] != "X-" for p in work["items"])
    assert work["identity_scope_review"][0]["literal_family"] == "X-"


def test_missing_family_keeps_inspected_multi_family_context_in_opaque_column():
    schema, proposal, selection = _fixture()
    candidate = _candidate(schema, proposal, selection)
    table = schema.get_table("cached")
    table.columns[0].name = "payload"
    profile = table.metadata["json_structure_profiles"][0]
    profile["column"], profile["evidence_id"] = "payload", "json:cached:payload"
    candidate["json_column"] = "payload"
    for endpoint in candidate["existing_endpoint_candidates"]:
        if endpoint["side"] == "source":
            endpoint["missing_binding"] = False
    work = missing_endpoint_identity_work(schema, proposal, selection, [candidate])
    assert len(work["items"]) == 1
    assert work["items"][0]["literal_family"] == candidate["target_prefix"]
    assert not work["items"][0]["automatic_mapping_eligible"]


def test_current_work_keeps_opaque_context_with_other_family_already_bound():
    schema, proposal, selection = _fixture()
    table = schema.get_table("cached")
    table.columns[0].name = "payload"
    table.sample_rows = [{"payload": row["refs_json"]} for row in table.sample_rows]
    profile = table.metadata["json_structure_profiles"][0]
    profile["column"], profile["evidence_id"] = "payload", "json:cached:payload"
    mapped = _reference_object("ExistingY", "cached", "Y-")
    mapped.object_id_expression = "cached.payload"
    mapped.reference_sources[0].json_column = "payload"
    mapped.reference_sources[0].evidence_references = ["json:cached:payload"]
    proposal.object_mappings.append(mapped)
    work = o2o_decision_work(schema, proposal, selection)[
        "missing_endpoint_identity_work"
    ]
    assert {item["literal_family"] for item in work["items"]} == {"X-"}
    assert (
        work["items"][0]["object_identity_template"]["reference_semantic_status"]
        == "unverified"
    )
    assert work["provider_calls_added"] == work["source_queries_added"] == 0
