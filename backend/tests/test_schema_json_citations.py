"""Punctuation aliases cannot manufacture evidence or bypass source inspection."""

from copy import deepcopy

import pytest

from app.domain.models import (
    ColumnInfo,
    CoverageDecision,
    ProcessCandidate,
    ProcessSelection,
    SchemaContext,
    TableInfo,
)
from app.evidence.agent1_loop import artifact_signature
from app.evidence.agent3_loop import (
    Agent3EvidenceCoordinator,
    Agent3PlanValidationError,
)
from app.evidence.models import BlueprintPlanningEnvelope, PartialBlueprintProposal
from app.evidence.schema_citations import schema_json_citation_aliases
from app.validation.schema_evidence import build_schema_evidence_catalog


def _table(name="t0", column="p0", *, inspected=True):
    return TableInfo(
        name=name,
        columns=[ColumnInfo(name=column, data_type="TEXT")],
        row_count=1,
        metadata={
            "json_structure_profiles": [
                {
                    "column": column,
                    "evidence_id": f"json:{name}:{column}",
                    "valid_samples": 1,
                    "array_paths": ["$"],
                }
            ]
            if inspected
            else [],
        },
    )


def _plan(schema, reference):
    candidate = ProcessCandidate(
        name="Observed",
        description="Source-only review",
        relevant_tables=[schema.tables[0].name],
        main_object_types=[],
        possible_event_types=[],
        confidence=0.5,
    )
    selection = ProcessSelection(
        selected_process_name=candidate.name,
        selected_candidate=candidate,
        selection_mode="automatic",
        justification="Review source evidence.",
    )
    plan = BlueprintPlanningEnvelope(
        plan_id="citation-review",
        input_artifact_signature=artifact_signature(selection),
        partial_blueprint_proposal=PartialBlueprintProposal(
            target_process=candidate.name,
            extraction_scope=candidate.relevant_tables[0],
            coverage_decisions=[
                CoverageDecision(
                    item_id="table:" + candidate.relevant_tables[0],
                    disposition="unresolved",
                    evidence_references=[reference],
                    rationale="The inspected representation needs interpretation.",
                )
            ],
        ),
        rationale="Preserve uncertainty without inventing mappings.",
    )
    return selection, plan


def _validate(schema, plan, selection, catalog=None):
    Agent3EvidenceCoordinator._validate_plan(
        plan,
        expected_input_signature=artifact_signature(selection),
        previous=None,
        schema=schema,
        catalog=catalog or build_schema_evidence_catalog(schema),
        process_selection=selection,
        outcomes=[],
    )


@pytest.mark.parametrize("reference", ["json:t0:p0", "json:t0.p0"])
def test_actual_profile_and_its_exact_alias_validate_without_mutating_plan(reference):
    schema = SchemaContext(tables=[_table()])
    selection, plan = _plan(schema, reference)
    before = deepcopy((schema.model_dump(), plan.model_dump()))
    _validate(schema, plan, selection)
    assert (schema.model_dump(), plan.model_dump()) == before


def test_alias_requires_exact_available_canonical_id_and_is_not_a_summary():
    schema = SchemaContext(tables=[_table()])
    assert schema_json_citation_aliases(schema, {"json:t0:p0"}) == {
        "json:t0:p0": "json:t0:p0",
        "json:t0.p0": "json:t0:p0",
    }
    assert not schema_json_citation_aliases(schema, {"json:t0.p0"})
    assert not schema_json_citation_aliases(schema, {"column:t0.p0"})
    selection, plan = _plan(schema, "json:t0.p0")
    plan.evidence_ids = ["json:t0.p0"]
    _validate(schema, plan, selection)
    plan.summary_ids = ["json:t0.p0"]
    with pytest.raises(Agent3PlanValidationError) as error:
        _validate(schema, plan, selection)
    assert error.value.code == "unavailable_summary_ids"


@pytest.mark.parametrize(
    "reference",
    [
        "json:missing.p0",
        "json:t0.missing",
        "json:T0.p0",
        "json:t0.P0",
        "json:t0.p0:verified",
        "json:t0:p0:verified",
        " json:t0.p0",
        "evidence-" + "f" * 24,
    ],
)
def test_unknown_and_fabricated_proof_ids_remain_rejected(reference):
    schema = SchemaContext(tables=[_table()])
    selection, plan = _plan(schema, reference)
    with pytest.raises(Agent3PlanValidationError) as error:
        _validate(schema, plan, selection)
    assert error.value.code == "coverage_decision_evidence_unavailable"


@pytest.mark.parametrize("reference", ["json:t0.p0", "json:t0:p0"])
def test_column_existence_and_metadata_ids_do_not_establish_json_inspection(reference):
    schema = SchemaContext(tables=[_table(inspected=False)])
    schema.tables[0].metadata["evidence_ids"] = [reference]
    selection, plan = _plan(schema, reference)
    with pytest.raises(Agent3PlanValidationError) as error:
        _validate(schema, plan, selection)
    assert error.value.code == "coverage_decision_evidence_unavailable"


def test_forged_catalog_cannot_promote_an_uninspected_json_profile():
    schema = SchemaContext(tables=[_table(inspected=False)])
    catalog = build_schema_evidence_catalog(schema)
    catalog.json_structure_evidence = [
        {"source_table": "t0", "column": "p0", "evidence_id": "json:t0:p0"}
    ]
    selection, plan = _plan(schema, "json:t0:p0")
    with pytest.raises(Agent3PlanValidationError) as error:
        _validate(schema, plan, selection, catalog)
    assert error.value.code == "coverage_decision_evidence_unavailable"


def test_profile_for_unknown_column_or_another_source_handle_is_not_available():
    schema = SchemaContext(tables=[_table()])
    profile = schema.tables[0].metadata["json_structure_profiles"][0]
    profile["column"] = "missing"
    assert not schema_json_citation_aliases(schema, {"json:t0:missing"})
    profile["column"] = "p0"
    profile["evidence_id"] = "json:other:p0"
    assert not schema_json_citation_aliases(schema, {"json:other:p0", "json:t0:p0"})


def test_dotted_spelling_that_resolves_to_two_inspected_sources_is_rejected():
    schema = SchemaContext(tables=[_table("a.b", "c"), _table("a", "b.c")])
    aliases = schema_json_citation_aliases(schema, {"json:a.b:c", "json:a:b.c"})
    assert "json:a.b.c" not in aliases
    assert aliases["json:a.b:c"] == "json:a.b:c"
    assert aliases["json:a:b.c"] == "json:a:b.c"


def test_failed_json_profile_cannot_acquire_a_citation_alias():
    schema = SchemaContext(tables=[_table()])
    schema.tables[0].metadata["json_structure_profiles"][0]["status"] = (
        "budget_exhausted_or_query_failed"
    )
    assert not schema_json_citation_aliases(schema, {"json:t0:p0"})
