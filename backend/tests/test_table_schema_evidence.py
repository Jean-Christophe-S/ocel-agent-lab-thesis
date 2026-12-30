import pytest
from pydantic import ValidationError

from app.agents.blueprint import _relevant_catalog_snapshot
from app.agents.context import scoped_payload
from app.domain.models import (
    ColumnInfo,
    CoverageDecision,
    ProcessCandidate,
    ProcessSelection,
    SchemaContext,
    SchemaEvidenceCatalog,
    TableInfo,
    TableSchemaEvidence,
)
from app.evidence.agent1_loop import artifact_signature
from app.evidence.agent3_loop import (
    Agent3EvidenceCoordinator,
    Agent3PlanValidationError,
)
from app.evidence.models import BlueprintPlanningEnvelope, PartialBlueprintProposal
from app.validation.schema_evidence import build_schema_evidence_catalog


def inputs(reference="table:opaque_rows"):
    schema = SchemaContext(
        tables=[
            TableInfo(
                name="opaque_rows",
                columns=[ColumnInfo(name="raw_clock", data_type="TEXT")],
                row_count=None,
                sample_rows=[{"raw_clock": "not-yet-interpreted"}],
            ),
            TableInfo(name="empty_rows", columns=[], row_count=0),
        ]
    )
    candidate = ProcessCandidate(
        name="Observed source review",
        description="Inspect supplied rows without guessing their meaning.",
        relevant_tables=["opaque_rows"],
        main_object_types=[],
        possible_event_types=[],
        confidence=0.5,
    )
    selection = ProcessSelection(
        selected_process_name=candidate.name,
        selected_candidate_id=candidate.candidate_id,
        selected_candidate=candidate,
        selection_mode="automatic",
        justification="Review the supplied scope.",
    )
    plan = BlueprintPlanningEnvelope(
        plan_id="grounded-table-review",
        input_artifact_signature=artifact_signature(selection),
        partial_blueprint_proposal=PartialBlueprintProposal(
            target_process=candidate.name,
            extraction_scope="Review one inspected table.",
            coverage_decisions=[
                CoverageDecision(
                    item_id="table:opaque_rows",
                    disposition="unresolved",
                    rationale="The supplied raw column requires interpretation.",
                    evidence_references=[reference],
                )
            ],
        ),
        rationale="Retain the open interpretation without inventing a mapping.",
    )
    return schema, build_schema_evidence_catalog(schema), selection, plan


def validate(schema, catalog, selection, plan):
    Agent3EvidenceCoordinator._validate_plan(
        plan,
        expected_input_signature=artifact_signature(selection),
        previous=None,
        schema=schema,
        catalog=catalog,
        process_selection=selection,
        outcomes=[],
    )


def test_actual_table_handle_allows_initial_schema_review_without_probe_or_rewrite():
    schema, catalog, selection, plan = inputs()
    before = plan.model_dump_json()
    validate(schema, catalog, selection, plan)
    assert plan.model_dump_json() == before
    assert plan.executable_blueprint is None
    assert (
        plan.partial_blueprint_proposal.coverage_decisions[0].disposition
        == "unresolved"
    )


def test_table_facts_keep_unknown_count_distinct_from_empty_and_grant_no_semantics():
    _, catalog, _, _ = inputs()
    facts = {item.source_table: item for item in catalog.table_evidence}
    assert facts["opaque_rows"].table_row_count is None
    assert facts["empty_rows"].table_row_count == 0
    assert facts["opaque_rows"].inspected_row_count == 1
    assert facts["opaque_rows"].column_names == ["raw_clock"]
    assert facts["opaque_rows"].support_scope == "schema_and_inspected_profile_only"
    assert "table:opaque_rows" in catalog.available_evidence_ids
    assert "table:invented" not in catalog.available_evidence_ids
    assert "table:opaque_rows" not in catalog.available_summary_ids
    assert not hasattr(facts["opaque_rows"], "business_meaning")


@pytest.mark.parametrize(
    "reference",
    ["table:invented", "table:opaque_rows:event_clock", "table:Opaque_Rows"],
)
def test_nonexistent_and_derived_pseudo_table_ids_remain_blocking(reference):
    schema, catalog, selection, plan = inputs(reference)
    with pytest.raises(Agent3PlanValidationError) as error:
        validate(schema, catalog, selection, plan)
    assert error.value.code == "coverage_decision_evidence_unavailable"


def test_arbitrary_metadata_and_forged_catalog_cannot_establish_an_absent_table():
    schema, catalog, selection, plan = inputs("table:invented")
    schema.tables[0].metadata["evidence_ids"] = ["table:invented"]
    catalog.table_evidence.append(
        TableSchemaEvidence(evidence_id="table:invented", source_table="invented")
    )
    with pytest.raises(Agent3PlanValidationError) as error:
        validate(schema, catalog, selection, plan)
    assert error.value.code == "coverage_decision_evidence_unavailable"
    plan.evidence_ids = ["table:invented"]
    with pytest.raises(Agent3PlanValidationError) as error:
        validate(schema, catalog, selection, plan)
    assert error.value.code == "unavailable_evidence_ids"


def test_table_handle_model_rejects_mismatched_id_and_unknown_evidence_scope():
    with pytest.raises(ValidationError, match="exact source table"):
        TableSchemaEvidence(evidence_id="table:other", source_table="opaque_rows")
    with pytest.raises(ValidationError):
        TableSchemaEvidence(
            evidence_id="table:opaque_rows",
            source_table="opaque_rows",
            support_scope="business_relationship_proof",
        )


def test_initial_and_revision_prompt_views_keep_only_relevant_table_facts():
    schema, catalog, selection, plan = inputs()
    before = catalog.model_dump_json()
    view = scoped_payload(
        {
            "schema_context": schema,
            "schema_evidence_catalog": catalog,
            "process_selection": selection,
        },
        "agent_3_blueprint",
    )
    assert [
        item.source_table for item in view["schema_evidence_catalog"].table_evidence
    ] == ["opaque_rows"]
    revision = _relevant_catalog_snapshot(plan, catalog, selection)
    assert [item["evidence_id"] for item in revision["table_evidence"]] == [
        "table:opaque_rows"
    ]
    assert catalog.model_dump_json() == before


def test_older_catalog_remains_readable_without_new_table_entries():
    catalog = SchemaEvidenceCatalog.model_validate({"catalog_version": "1.0"})
    assert catalog.table_evidence == []
    assert catalog.available_evidence_ids == set()
