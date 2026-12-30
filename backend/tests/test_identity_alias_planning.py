"""Alias advice requires existing identities and exact inspected raw-ID overlap."""

from copy import deepcopy

import pytest
from test_o2o_endpoint_closure import _fixture

from app.agents.blueprint import BlueprintAgent
from app.agents.identity_aliases import identity_alias_work
from app.domain.models import ColumnInfo, ObjectMapping, TableInfo
from app.evidence.models import BlueprintPlanningEnvelope, CompactEvidenceBundle
from app.validation.schema_evidence import build_schema_evidence_catalog


def alias_case():
    schema, proposal, selection = _fixture()
    schema.tables.append(
        TableInfo.model_validate(
            {
                "name": "ledger",
                "row_count": 3,
                "primary_key": ["key"],
                "columns": [
                    {"name": "key", "data_type": "TEXT", "is_primary_key": True}
                ],
                "sample_rows": [{"key": value} for value in ["X-1", "X-2", "X-9"]],
            }
        )
    )
    selection.selected_candidate.relevant_tables.append("ledger")
    proposal.object_mappings.extend(
        [
            ObjectMapping(
                object_type="Owner",
                source_table="ledger",
                object_id_expression="ledger.key",
                namespace_id=True,
            ),
            ObjectMapping(
                object_type="Projection",
                source_table="cached",
                object_id_expression="cached.refs_json",
                reference_sources=[
                    {
                        "source_table": "cached",
                        "json_column": "refs_json",
                        "array_path": "$",
                        "value_prefix": "X-",
                        "evidence_references": ["column:cached.refs_json"],
                    }
                ],
            ),
        ]
    )
    return schema, proposal, selection


def test_exact_samples_propose_existing_owner_without_claiming_complete_identity():
    schema, proposal, selection = alias_case()
    before = deepcopy((schema, proposal))
    work = identity_alias_work(schema, proposal, selection)
    [candidate] = work["candidates"]
    assert candidate["alias_object_type"] == "Projection"
    assert candidate["identity_alias_of"] == "Owner"
    assert candidate["owner_primary_key"] == ["key"]
    assert candidate["owner_namespace_id"] is True
    assert candidate["exact_matching_sample_ids"] == ["X-1", "X-2"]
    assert "column:ledger.key" in candidate["evidence_references"]
    assert "column:cached.refs_json" in candidate["evidence_references"]
    assert all(
        value.startswith("column:") for value in candidate["evidence_references"]
    )
    assert candidate["full_source_membership_verified"] is False
    assert candidate["semantic_correctness"] == "unverified"
    assert work["automatic_mapping_changes"] is False
    assert (schema, proposal) == before


@pytest.mark.parametrize(
    "damage",
    [
        "same_prefix_only",
        "different_case",
        "integer_owner",
        "no_scalar_samples",
        "composite_pk",
        "owner_expression",
        "owner_outside_scope",
        "source_outside_scope",
        "no_owner",
        "missing_json_observation",
        "owner_is_alias",
        "already_aliased",
    ],
)
def test_names_prefixes_or_unsupported_owner_never_substitute_for_raw_overlap(damage):
    schema, proposal, selection = alias_case()
    ledger = schema.get_table("ledger")
    owner, projection = proposal.object_mappings[-2:]
    if damage in {
        "same_prefix_only",
        "different_case",
        "integer_owner",
        "no_scalar_samples",
    }:
        values = {
            "same_prefix_only": ["X-999"],
            "different_case": ["x-1"],
            "integer_owner": [1],
            "no_scalar_samples": [],
        }[damage]
        ledger.sample_rows = [{"key": value} for value in values]
    elif damage == "composite_pk":
        ledger.columns.append(ColumnInfo(name="part", data_type="TEXT"))
        ledger.primary_key = ["key", "part"]
    elif damage == "owner_expression":
        owner.object_id_expression = "LOWER(ledger.key)"
    elif damage == "owner_outside_scope":
        selection.selected_candidate.relevant_tables.remove("ledger")
    elif damage == "source_outside_scope":
        selection.selected_candidate.relevant_tables.remove("cached")
    elif damage == "no_owner":
        proposal.object_mappings.remove(owner)
    elif damage == "missing_json_observation":
        schema.get_table("cached").metadata = {}
    elif damage == "owner_is_alias":
        proposal.object_mappings[-2] = owner.model_copy(
            update={"identity_alias_of": "Known"}
        )
    elif damage == "already_aliased":
        proposal.object_mappings[-1] = projection.model_copy(
            update={"identity_alias_of": "Owner"}
        )
    assert identity_alias_work(schema, proposal, selection)["candidates"] == []


def test_multiple_owners_stay_bounded_alternatives_not_automatic_selection():
    schema, proposal, selection = alias_case()
    owner = proposal.object_mappings[-2]
    proposal.object_mappings.append(
        owner.model_copy(update={"object_type": "Other owner"})
    )
    work = identity_alias_work(schema, proposal, selection, maximum_candidates=1)
    assert len(work["candidates"]) == 1
    assert work["omitted_candidate_count"] == 1
    assert not work["automatic_mapping_changes"]
    assert (
        identity_alias_work(schema, proposal, selection, maximum_candidates=0)[
            "candidates"
        ]
        == []
    )


def test_initial_context_does_not_invent_object_mappings_from_table_overlap():
    schema, _, selection = alias_case()
    assert identity_alias_work(schema, selection=selection)["candidates"] == []


def test_unfiltered_reference_recipe_keeps_its_full_scope_when_samples_overlap():
    schema, proposal, selection = alias_case()
    proposal.object_mappings[-1].reference_sources[0].value_prefix = None
    [candidate] = identity_alias_work(schema, proposal, selection)["candidates"]
    assert candidate["reference_sources"][0]["value_prefix"] is None
    assert candidate["exact_matching_sample_ids"] == ["X-1", "X-2"]
    assert candidate["full_source_membership_verified"] is False


def test_unknown_reference_table_in_selection_does_not_crash_incomplete_draft():
    schema, proposal, selection = alias_case()
    proposal.object_mappings[-1].reference_sources[0].source_table = "missing"
    selection.selected_candidate.relevant_tables.append("missing")
    assert identity_alias_work(schema, proposal, selection)["candidates"] == []


def test_compact_default_exposes_more_than_eight_options_with_explicit_limit():
    schema, proposal, selection = alias_case()
    projection = proposal.object_mappings[-1]
    for index in range(12):
        proposal.object_mappings.append(
            projection.model_copy(update={"object_type": f"Projection {index}"})
        )
    work = identity_alias_work(schema, proposal, selection)
    assert len(work["candidates"]) == 13
    assert work["omitted_candidate_count"] == 0
    for index in range(12, 30):
        proposal.object_mappings.append(
            projection.model_copy(update={"object_type": f"Projection {index}"})
        )
    work = identity_alias_work(schema, proposal, selection)
    assert len(work["candidates"]) == 24
    assert work["omitted_candidate_count"] == 7


def test_all_declared_reference_columns_are_cited_despite_only_partial_overlap():
    schema, proposal, selection = alias_case()
    secondary = deepcopy(schema.get_table("cached").model_dump())
    secondary["name"] = "secondary"
    secondary["metadata"]["json_structure_profiles"][0]["evidence_id"] = (
        "json:secondary:refs_json"
    )
    for family in secondary["metadata"]["json_structure_profiles"][0][
        "reference_family_hypotheses"
    ]:
        family["sample_ids"] = (
            ["X-777"] if family["value_prefix"] == "X-" else ["Y-888"]
        )
    schema.tables.append(TableInfo.model_validate(secondary))
    selection.selected_candidate.relevant_tables.append("secondary")
    projection = proposal.object_mappings[-1]
    projection.reference_sources.append(
        projection.reference_sources[0].model_copy(
            update={
                "source_table": "secondary",
                "evidence_references": ["column:secondary.refs_json"],
            }
        )
    )
    [candidate] = identity_alias_work(schema, proposal, selection)["candidates"]
    assert candidate["exact_matching_sample_ids"] == ["X-1", "X-2"]
    assert "column:secondary.refs_json" in candidate["evidence_references"]
    assert candidate["full_source_membership_verified"] is False


def test_revision_payload_exposes_alias_work_without_changing_component_identity():
    schema, proposal, selection = alias_case()
    # This existing fixture uses a lightweight selection; populate the fields
    # consumed by the revision context, independently of alias advice.
    selection.selected_candidate.timestamp_dispositions = []
    selection.selected_process_name = proposal.target_process
    plan = BlueprintPlanningEnvelope(
        plan_id="test",
        input_artifact_signature="sha256:" + "0" * 64,
        partial_blueprint_proposal=proposal,
        rationale="Synthetic existing-identity review",
    )
    bundle = CompactEvidenceBundle(
        bundle_id="test",
        stage="agent_3",
        round_number=1,
        items=[],
        selection_digest="sha256:" + "0" * 64,
    )
    payload = BlueprintAgent._blueprint_revision_payload(
        plan,
        bundle,
        schema,
        build_schema_evidence_catalog(schema),
        selection,
        input_artifact_signature="sha256:" + "0" * 64,
        round_number=1,
    )
    [candidate] = payload["identity_alias_work"]["candidates"]
    assert candidate["identity_alias_of"] == "Owner"
    assert "object:Projection" in payload["current_component_keys"]
    assert "object:Owner" in payload["current_component_keys"]
