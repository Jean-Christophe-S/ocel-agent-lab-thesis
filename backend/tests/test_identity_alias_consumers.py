"""Synthetic downstream contracts for explicitly authored identity aliases."""

from collections import Counter
from types import SimpleNamespace

import pytest
from test_json_o2o_source import _case

from app.domain.models import (
    ObjectMapping,
    ProcessCandidate,
    ProcessSelection,
    SemanticInterpretation,
)
from app.ocel.quality import (
    _coverage_metrics,
    _neutral_json_o2o_relation_count,
    _semantic_qualifier_count,
)
from app.ocel.uncertainties import uncertainty_report, uncertainty_text
from app.validation.lifecycle_coverage import BlueprintLifecycleCoverageValidator
from app.validation.materialized_data import (
    _dangling_mapping_handles,
    _expected_e2o_issues,
    _expected_object_issues,
    _explicit_o2o_source_issues,
    _identity_alias_type_issues,
)
from app.validation.semantic_interpretations import semantic_interpretation_issues
from app.validation.validators import BlueprintConsistencyValidator


def alias_case(tmp_path):
    case = _case(tmp_path, [["B-1"]], scalar_target=True)
    blueprint = case[2]
    alias = blueprint.object_mappings[0]
    interpretation = SemanticInterpretation(
        status="model_inferred", confidence="medium",
        rationale="The inspected keys and references suggest the same identity.",
        uncertainty="Business equivalence remains unverified.",
        evidence_references=["column:x.p", "column:y.k"],
    )
    alias = ObjectMapping.model_validate(alias.model_dump() | {
        "identity_alias_of": "B", "identity_alias_interpretation": interpretation,
    })
    blueprint.object_mappings[0] = alias
    alias.reference_sources[0].value_prefix = "B-"
    alias.object_role = "reference"
    blueprint.event_to_object_mappings[0].role_key = "reference"
    return case


def test_owner_population_satisfies_alias_coverage_and_retains_repair_handles(tmp_path):
    _, schema, blueprint, _ = alias_case(tmp_path)
    objects = [{"object_id": "B-1", "object_type": "B"}]
    events = [{"event_id": "e", "event_type": "Seen"}]
    assert _expected_object_issues(schema, blueprint, objects, {}) == []
    assert _expected_e2o_issues(
        blueprint, events, objects,
        [{"event_id": "e", "object_id": "B-1", "object_type": "B"}], {}, False,
    ) == []
    missing = _expected_e2o_issues(blueprint, events, objects, [], {}, False)
    assert len(missing) == 1 and not missing[0].blocking
    assert "e2o_mapping:Seen:A" in missing[0].affected_mapping_ids
    assert _dangling_mapping_handles(
        blueprint, "dangling_materialized_e2o_object", [{"object_type": "B"}],
    ) == ["e2o:Seen:A", "object:B"]


def test_canonical_explicit_o2o_pairs_still_check_endpoint_types(tmp_path):
    _, _, blueprint, _ = alias_case(tmp_path)
    issues = _explicit_o2o_source_issues(
        blueprint, [{"object_id": "wrong", "object_type": "Other"}],
        [{"object_id_1": "wrong", "object_type_1": "B",
          "object_id_2": "B-1", "object_type_2": "B"}], [],
    )
    assert issues[0].code == "explicit_o2o_endpoint_type_mismatch"
    assert issues[0].blocking


@pytest.mark.parametrize("table", ["objects", "e2o", "o2o"])
def test_alias_type_claims_cannot_escape_to_export(tmp_path, table):
    _, _, blueprint, _ = alias_case(tmp_path)
    issues = _identity_alias_type_issues(
        blueprint,
        [{"object_type": "A"}] if table == "objects" else [],
        [{"object_type": "A"}] if table == "e2o" else [],
        [{"object_type_1": "A"}] if table == "o2o" else [],
    )
    assert issues[0].blocking


def test_alias_interpretation_requires_both_exact_source_citations(tmp_path):
    _, schema, blueprint, _ = alias_case(tmp_path)
    assert semantic_interpretation_issues(schema, blueprint) == []
    blueprint.object_mappings[0].identity_alias_interpretation.evidence_references = [
        "column:x.p",
    ]
    issues = semantic_interpretation_issues(schema, blueprint)
    assert any(i.blocking and "exact owner key" in i.message for i in issues)


def test_blueprint_report_rejects_alias_owner_outside_selected_scope(tmp_path):
    _, schema, blueprint, _ = alias_case(tmp_path)
    candidate = ProcessCandidate(
        name="Observed", description="Synthetic observation", relevant_tables=["x"],
        main_object_types=["A"], possible_event_types=["Seen"], confidence=1,
    )
    selection = ProcessSelection(
        selected_process_name=candidate.name, selected_candidate=candidate,
        selection_mode="human", justification="Synthetic scope",
    )
    issues = BlueprintConsistencyValidator().validate(schema, blueprint, selection)
    assert any(
        i.blocking and "outside the selected process scope" in i.message for i in issues
    )


def test_sidecar_keeps_alias_claim_sources_and_membership_limit(tmp_path):
    _, _, blueprint, _ = alias_case(tmp_path)
    state = SimpleNamespace(
        extraction_blueprint=blueprint, agent_3_evidence_checkpoint=None,
        final_selected_process_candidate=None, process_selection=None,
        process_candidates=None, validation_report=None,
        run_id="synthetic", status="completed",
    )
    report = uncertainty_report(state)
    entry = next(i for i in report["interpretations"] if i["kind"] == "identity_alias")
    assert entry["identity_alias_of"] == "B"
    assert entry["owner_id_expression"] == "y.k"
    assert entry["source_tables"] == ["x", "y"]
    assert entry["reference_sources"][0]["json_column"] == "p"
    assert entry["status"] == "model_inferred"
    assert "does not establish business equivalence" in entry["technical_limit"]
    assert "Identity alias: A -> B" in uncertainty_text(report)


def test_lifecycle_and_quality_compare_owner_output_to_authored_alias(tmp_path):
    _, schema, blueprint, _ = alias_case(tmp_path)
    blueprint.object_mappings[1].expected_lifecycle_coverage = ["Seen"]
    coverage = BlueprintLifecycleCoverageValidator().validate(schema, blueprint)
    owner = next(c for c in coverage.object_coverages if c.object_type == "B")
    assert owner.current_connected_activities == ["Seen"]
    assert owner.expected_events_missing_e2o == []
    candidate = ProcessCandidate(
        name="Observed", description="Synthetic observation",
        relevant_tables=["x", "y"],
        main_object_types=["B"], possible_event_types=["Seen"], confidence=1,
    )
    selection = ProcessSelection(
        selected_process_name=candidate.name, selected_candidate=candidate,
        selection_mode="human", justification="Synthetic scope",
    )
    metrics = _coverage_metrics(
        selection, None, blueprint, {"Seen"}, Counter({("Seen", "B"): 1}),
        {"B": {"Seen"}}, coverage,
    )
    assert metrics.blueprint_e2o_pairs_missing == []
    assert metrics.blueprint_e2o_pairs_materialized == ["Seen -> B"]
    assert all(item.missing_activities == [] for item in metrics.lifecycle_coverage)


def test_alias_neutral_relation_count_does_not_grant_semantic_credit(tmp_path):
    _, _, blueprint, _ = alias_case(tmp_path)
    relation = SimpleNamespace(
        object_id_1="B-1", object_id_2="B-2",
        qualifier=blueprint.object_to_object_mappings[0].qualifier,
    )
    log = SimpleNamespace(events=[], event_object_relations=[],
                          object_object_relations=[relation])
    types = {"B-1": "B", "B-2": "B"}
    assert _neutral_json_o2o_relation_count(
        ocel_log=log, blueprint=blueprint, object_type_by_id=types,
    ) == 1
    assert _semantic_qualifier_count(
        ocel_log=log, blueprint=blueprint,
        event_type_by_id={}, object_type_by_id=types,
    ) == 0
