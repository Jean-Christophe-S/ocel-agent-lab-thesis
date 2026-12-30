import json

import pytest
from test_agent3_evidence_loop import _coordinator, _policy
from test_agent3_evidence_loop import agent3_evidence_fixture as agent3_evidence_fixture
from test_complex_sources import blueprint
from test_complex_sources import complex_db as complex_db
from test_coverage_evidence import _extended, _plan

from app.agents.blueprint import _coverage_decision_work
from app.domain.models import CoverageDecision, EventObjectMapping, ObjectMapping
from app.validation.json_references import describe_json
from app.validation.reference_identity import (
    identity_observation,
    reference_identity_advice,
)
from app.validation.semantic_coverage import source_coverage


def test_identity_counts_distinguish_source_repetition_from_array_duplicates():
    cell = json.dumps(["Node:1", "Node:1", "Node:2"])
    first = describe_json([cell])["reference_family_hypotheses"][0]
    assert first["distinct_sample_id_count"] == 2
    assert first["sample_ids"] == ["Node:1", "Node:2"]
    assert first["repeated_sample_id_count"] == 0
    second = describe_json([cell, json.dumps(["Node:2"])])[
        "reference_family_hypotheses"
    ][0]
    assert second["repeated_sample_id_count"] == 1
    assert second["observed_cell_count"] == 2
    grouped = describe_json([cell], frequencies=[7])["reference_family_hypotheses"][0]
    assert grouped["repeated_sample_id_count"] == 2
    assert grouped["business_meaning"] == "unverified"


def test_categories_one_offs_and_unsupported_paths_are_not_auto_proposals():
    families = describe_json(['["state-1", "state-2"]'])["reference_family_hypotheses"]
    assert not identity_observation({"column": "categories_json"}, families[0])[
        "literal_identity_candidate"
    ]
    lone = describe_json(['["Person-1"]'])["reference_family_hypotheses"][0]
    assert not identity_observation({"column": "refs_json"}, lone)[
        "literal_identity_candidate"
    ]
    unsupported = {**families[0], "array_path": "$.items[]"}
    assert not identity_observation({"column": "refs_json"}, unsupported)[
        "literal_identity_candidate"
    ]
    assert not describe_json(['{"secret_refs":["Person-1", "Person-2"]}'])[
        "reference_family_hypotheses"
    ]


def test_multiple_literal_families_support_review_without_semantic_column_names():
    profile = describe_json(['["X-1", "Y-4"]', '["X-2", "Y-5"]'])
    profile["column"] = "c17"
    observed = identity_observation(profile, profile["reference_family_hypotheses"][0])
    assert observed["literal_identity_candidate"]
    assert observed["reference_context_basis"] == "multiple_observed_id_families"
    assert observed["business_meaning"] == "unverified"


def test_advisor_preserves_literal_ids_across_sources_without_fabricating_events(
    complex_db,
):
    _, schema, _ = complex_db
    proposal = blueprint()
    advice = reference_identity_advice(schema, proposal)
    unit = next(item for item in advice["items"] if item["literal_family"] == "Unit-")
    suggested = ObjectMapping.model_validate(unit["proposed_object"])
    assert suggested.object_type == "Unit"  # Keep the existing component identity.
    assert suggested.reference_semantic_status == "unverified"
    assert {s.source_table for s in suggested.reference_sources} == {
        "records",
        "archive",
    }
    links = [
        EventObjectMapping.model_validate(link)
        for link in unit["proposed_same_row_links"]
    ]
    assert {link.event_type for link in links} == {"Observed"}
    assert {link.object_id_expression for link in links} == {"records.refs"}
    assert links[0].join_path is None
    assert unit["exact_sample_overlap"][0]["exact_matching_sample_ids"] == ["Unit-1"]
    assert not unit["recipe_is_automatic_mapping"]
    assert all(item["literal_family"] != "Actor-" for item in advice["items"])


def test_neutral_labels_keep_business_meaning_open(complex_db):
    _, schema, _ = complex_db
    proposal = blueprint()
    proposal.event_to_object_mappings = []
    proposal.object_mappings = []
    unit = next(
        item
        for item in reference_identity_advice(schema, proposal)["items"]
        if item["literal_family"] == "Unit-"
    )
    assert unit["proposed_object"]["object_type"] == "Reference:Unit-"
    assert unit["proposed_object"]["reference_semantic_status"] == "unverified"
    assert unit["business_meaning"] == "unverified"
    assert not unit["proposed_same_row_links"] == []


@pytest.mark.parametrize(
    "basis", [None, "business_meaning_unverified", "no_event_clock"]
)
def test_missing_meaning_or_clock_does_not_close_identity_work(complex_db, basis):
    _, schema, _ = complex_db
    proposal = blueprint()
    proposal.event_to_object_mappings = []
    proposal.object_mappings = []
    item_id = "reference:records.refs:$:Unit-"
    proposal.coverage_decisions = [
        CoverageDecision(
            item_id=item_id,
            disposition="unresolved",
            basis=basis,
            rationale="A semantic label is not verified",
            evidence_references=["column:records.refs"],
        )
    ]
    report = source_coverage(schema, proposal)
    item = next(item for item in report["items"] if item["item_id"] == item_id)
    assert item["needs_identity_decision"]
    work = _coverage_decision_work(schema, proposal, None)
    assert item_id in work["active_item_ids"]
    assert work["reference_identity_advisor"]["items"]


@pytest.mark.parametrize(
    "basis", ["outside_scope", "not_an_identity", "insufficient_identity_evidence"]
)
def test_evidence_backed_negative_identity_decisions_remain_respected(
    complex_db, basis
):
    _, schema, _ = complex_db
    proposal = blueprint()
    proposal.event_to_object_mappings = []
    proposal.object_mappings = []
    item_id = "reference:records.refs:$:Unit-"
    proposal.coverage_decisions = [
        CoverageDecision(
            item_id=item_id,
            disposition="excluded",
            basis=basis,
            rationale="The source context does not establish an in-scope identity",
            evidence_references=["column:records.refs"],
        )
    ]
    item = next(
        item
        for item in source_coverage(schema, proposal)["items"]
        if item["item_id"] == item_id
    )
    assert item["status"] == "excluded"
    assert not item["needs_identity_decision"]
    assert (
        item_id
        not in _coverage_decision_work(schema, proposal, None)["active_item_ids"]
    )


def test_meaning_only_exclusion_is_partial_and_counts_are_separate(
    complex_db,
):
    _, schema, _ = complex_db
    proposal = blueprint()
    summary = source_coverage(schema, proposal)["reference_identity_summary"]
    assert summary["reference_object_mapping_count"] == 1
    assert summary["unverified_semantic_mapping_count"] == 1
    proposal.object_mappings[0].reference_semantic_status = "source_grounded"
    assert (
        source_coverage(schema, proposal)["reference_identity_summary"][
            "unverified_semantic_mapping_count"
        ]
        == 0
    )
    proposal.event_to_object_mappings = []
    proposal.object_mappings = []
    proposal.coverage_decisions = [
        CoverageDecision(
            item_id="reference:records.refs:$:Unit-",
            disposition="excluded",
            basis="business_meaning_unverified",
            rationale="Unknown semantic name",
            evidence_references=["column:records.refs"],
        )
    ]
    item = next(
        item
        for item in source_coverage(schema, proposal)["items"]
        if item["item_id"] == "reference:records.refs:$:Unit-"
    )
    assert item["status"] == "unresolved"
    assert item["declared_disposition"] == "excluded"


def test_link_work_keeps_reference_advisor_and_does_not_hide_other_contributing_sources(
    complex_db,
):
    _, schema, _ = complex_db
    proposal = blueprint()
    proposal.event_to_object_mappings = []
    item_id = "reference_link:records.refs:$:Unit-:Observed:Unit"
    advice = reference_identity_advice(schema, proposal, active_item_ids={item_id})
    unit = next(item for item in advice["items"] if item["literal_family"] == "Unit-")
    assert len(unit["proposed_object"]["reference_sources"]) == 2
    assert unit["proposed_same_row_links"]


def test_advisor_preserves_unaffected_existing_object_fields(complex_db):
    _, schema, _ = complex_db
    proposal = blueprint()
    original = proposal.object_mappings[0]
    original.namespace_id = True
    original.object_role = "primary"
    original.description = "Source-defined collection"
    original.reference_semantic_status = "source_grounded"
    original.expected_lifecycle_coverage = ["Observed"]
    before = original.model_dump(mode="json")
    unit = next(
        item
        for item in reference_identity_advice(schema, proposal)["items"]
        if item["literal_family"] == "Unit-"
    )
    proposed = unit["proposed_object"]
    for field in (
        "namespace_id",
        "description",
        "object_role",
        "reference_semantic_status",
        "expected_lifecycle_coverage",
    ):
        assert proposed[field] == before[field]
    assert original.model_dump(mode="json") == before


@pytest.mark.parametrize("neutral", [False, True])
def test_every_advisor_recipe_has_complete_flat_typed_contract(complex_db, neutral):
    _, schema, _ = complex_db
    proposal = blueprint()
    if neutral:
        proposal.event_to_object_mappings = []
        proposal.object_mappings = []
    advice = reference_identity_advice(schema, proposal)
    assert advice["items"]
    for item in advice["items"]:
        ObjectMapping.model_validate(item["proposed_object"])
        for recipe in item["proposed_same_row_links"]:
            link = EventObjectMapping.model_validate(recipe)
            assert type(recipe["qualifier"]) is str
            assert link.qualifier == link.role_key == "reference"
            assert link.qualifier_kind == "object_role"
            assert link.role_namespace_version == "1.0"


def test_recipe_bound_preserves_deferred_family_accounting(complex_db):
    _, schema, _ = complex_db
    proposal = blueprint()
    values = [f"F{family}-{value}" for family in range(12) for value in (1, 2)]
    profile = describe_json([json.dumps(values)])
    profile.update(column="refs", evidence_id="column:records.refs")
    schema.get_table("records").metadata["json_structure_profiles"] = [profile]
    advice = reference_identity_advice(schema, proposal)
    assert len(advice["items"]) == 8
    assert advice["omitted_candidate_family_count"] == 5  # Plus archive Unit-.
    assert len(advice["deferred_literal_families"]) == 5
    deferred_prefix = advice["deferred_literal_families"][0]
    focused = reference_identity_advice(
        schema,
        proposal,
        active_item_ids={f"reference:records.refs:$:{deferred_prefix}"},
    )
    assert [item["literal_family"] for item in focused["items"]] == [deferred_prefix]


def test_cached_controller_reconsiders_meaning_only_decision_without_new_sql(
    agent3_evidence_fixture, tmp_path
):
    from app.agents import BlueprintAgent
    from app.evidence.agent3_loop import _new_checkpoint
    from app.evidence.signatures import evidence_request_signature
    from app.llm.providers import MockProvider
    from app.validation.coverage_evidence import coverage_evidence_needs
    from app.validation.semantic_coverage import coverage_issues

    manager, source, schema, catalog, selection = _extended(agent3_evidence_fixture)
    profile = describe_json(['["Asset:3", "Asset:4"]'])
    profile.update(column="refs_json", evidence_id="json:archive:refs_json")
    schema.get_table("archive").metadata["json_structure_profiles"] = [profile]
    plan = _plan(selection)
    item_id = "reference:archive.refs_json:$:Asset:"
    plan.partial_blueprint_proposal.coverage_decisions = [
        CoverageDecision(
            item_id=item_id,
            disposition="unresolved",
            basis="business_meaning_unverified",
            rationale="These literal IDs have no verified business label",
            evidence_references=["column:archive.refs_json"],
        )
    ]
    coordinator = _coordinator(manager, source, tmp_path)
    policy = _policy(soft_max_total_cost_usd=None)
    checkpoint = _new_checkpoint(
        policy, plan, run_id="test", initial_budget_ledger=None
    )
    for issue in coverage_issues(
        source_coverage(schema, plan.partial_blueprint_proposal, selection)
    ):
        for need in coverage_evidence_needs(issue, schema):
            for request in coordinator.profiler.plan_tier2(
                need=need,
                catalog=catalog,
                run_id="test",
                dataset_id="blueprint_fixture",
                dataset_hash="sha256:" + "a" * 64,
                policy=policy,
            ).requests:
                signature = evidence_request_signature(request)
                if signature not in checkpoint.seen_request_signatures:
                    checkpoint.seen_request_signatures.append(signature)
    revised = coordinator._coverage_plan(
        plan,
        schema,
        catalog,
        selection,
        checkpoint,
        policy,
        BlueprintAgent(MockProvider(), execution_mode="llm"),
        "test",
        "blueprint_fixture",
        "sha256:" + "a" * 64,
    )
    assert any(item_id in need.decision_item_ids for need in revised.evidence_needs)
    assert all(
        need.requesting_component == "source_coverage_decision"
        for need in revised.evidence_needs
    )
