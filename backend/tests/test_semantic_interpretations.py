"""Offline contracts: readable interpretations never relax technical extraction."""

import json
import sqlite3

import pytest
from pydantic import ValidationError
from test_json_o2o_source import _case, _execute

from app.agents.sql_generation import SQLGenerationAgent
from app.domain.models import (
    ActivityInterpretation,
    ExtractionBlueprint,
    SemanticInterpretation,
)
from app.ocel import (
    OCELBuilder,
    OCELExporter,
    intermediate_tables_from_sql_execution_results,
)
from app.ocel.uncertainties import uncertainty_report, uncertainty_text
from app.validation.repair_taxonomy import blueprint_repair_decision
from app.validation.semantic_interpretations import semantic_interpretation_issues
from app.validation.validators import BlueprintConsistencyValidator
from app.workflow.runner import WorkflowRunner
from app.workflow.schemas import WorkflowRunRequest


def annotation(**updates):
    return (
        dict(
            status="model_inferred",
            confidence="medium",
            rationale="The supplied source fields suggest this lifecycle role.",
            uncertainty="The business meaning and direction need human confirmation.",
            evidence_references=["column:x.p"],
        )
        | updates
    )


def interpreted_case(tmp_path, payloads=None, **kwargs):
    case = _case(tmp_path, payloads or [["A-1", "B-1"]], **kwargs)
    mapping = case[2].object_to_object_mappings[0]
    case[2].object_to_object_mappings[0] = mapping.model_copy(
        update={
            "semantic_basis": "model_inferred",
            "qualifier": "supplies",
            "relation_type": "supplies",
            "inverse_relation_type": "supplied_by",
            "canonical_direction": "forward",
            "predicate_namespace_version": "domain:1.0",
            "relation_description": (
                "A is interpreted as supplying B; source only proves the pair."
            ),
            "semantic_interpretation": SemanticInterpretation(**annotation()),
        }
    )
    return case


def test_inferred_predicate_exports_with_same_endpoints_and_explicit_uncertainty(
    tmp_path,
):
    case = interpreted_case(tmp_path)
    _, schema, blueprint, source = case
    before = source.read_bytes()
    assert not [
        i
        for i in BlueprintConsistencyValidator().validate(schema, blueprint)
        if i.blocking
    ]
    _, results, issues = _execute(case)
    assert not [i for i in issues if i.blocking]
    row = results[3].materialized_rows[0]
    assert (row["object_id_1"], row["object_id_2"], row["qualifier"]) == (
        "A-1",
        "B-1",
        "supplies",
    )
    audit = results[3].diagnostics["row_accounting"][0]
    assert audit["semantic_basis"] == "model_inferred"
    log = OCELBuilder().build_from_sql_execution_results(results)
    OCELExporter().export_all(log, tmp_path / "export")
    assert log.object_object_relations[0].qualifier == "supplies"
    assert source.read_bytes() == before
    assert ExtractionBlueprint.from_json(blueprint.to_json()) == blueprint


@pytest.mark.parametrize(
    "payload,kwargs,code",
    [
        (["A-1", "A-2", "B-1"], {}, "ambiguous_or_invalid_json_o2o_source"),
        (["A-1", "B-99"], {"scalar_target": True}, "dangling"),
    ],
)
def test_inference_cannot_bypass_ambiguity_or_membership(
    tmp_path, payload, kwargs, code
):
    _, _, issues = _execute(interpreted_case(tmp_path, [payload], **kwargs))
    assert any(i.blocking and code in i.code for i in issues)


@pytest.mark.parametrize("citation", ["column:invented.x", "column:y.k", "table:x"])
def test_interpretation_needs_existing_source_scoped_evidence(tmp_path, citation):
    _, schema, blueprint, _ = interpreted_case(tmp_path)
    blueprint.object_to_object_mappings[
        0
    ].semantic_interpretation.evidence_references = [citation]
    issues = semantic_interpretation_issues(schema, blueprint)
    assert issues and all(i.blocking for i in issues)
    assert blueprint_repair_decision(issues[0]).strategy == "targeted_llm_patch"
    with pytest.raises(ValueError, match="Interpretation must cite"):
        SQLGenerationAgent().run(schema, blueprint)


@pytest.mark.parametrize(
    "changes",
    [
        {"semantic_interpretation": None},
        {"semantic_basis": "source_reference"},
        {"inverse_relation_type": None},
        {"qualifier": "another_role"},
    ],
)
def test_inferred_o2o_cannot_masquerade_as_source_proof(tmp_path, changes):
    _, schema, blueprint, _ = interpreted_case(tmp_path)
    blueprint.object_to_object_mappings[0] = blueprint.object_to_object_mappings[
        0
    ].model_copy(update=changes)
    assert any(
        i.blocking for i in BlueprintConsistencyValidator().validate(schema, blueprint)
    )
    with pytest.raises(ValueError):
        SQLGenerationAgent().run(schema, blueprint)


def test_dynamic_labels_preserve_codes_unseen_values_quotes_ids_and_times(tmp_path):
    case = _case(tmp_path, [["A-1", "B-1"], ["A-2", "B-2"], ["A-3", "B-3"]])
    manager, _, blueprint, source = case
    with sqlite3.connect(source) as connection:
        connection.execute("ALTER TABLE x ADD COLUMN activity_code TEXT")
        connection.executemany(
            "UPDATE x SET activity_code=? WHERE k=?",
            [("r'1", "0"), ("r2", "1"), ("unknown", "2")],
        )
    schema = manager.inspect_schema_discovery("case")
    case = manager, schema, blueprint, source
    event = blueprint.event_mappings[0]
    event.activity_expression = "x.activity_code"
    _, original, _ = _execute(case)
    event.activity_interpretations = [
        ActivityInterpretation(
            source_value=value,
            label="Record approved",
            **annotation(evidence_references=["column:x.activity_code"]),
        )
        for value in ["r'1", "r2"]
    ]
    _, interpreted, issues = _execute(case)
    assert not [i for i in issues if i.blocking]
    events = interpreted[0].materialized_rows
    assert {r["activity"] for r in events} == {
        "Record approved [r'1]",
        "Record approved [r2]",
        "Seen [unknown]",
    }
    assert [{k: v for k, v in r.items() if k != "activity"} for r in events] == [
        {k: v for k, v in r.items() if k != "activity"}
        for r in original[0].materialized_rows
    ]
    attrs = interpreted[4].materialized_rows
    assert {
        r["attribute_value"]
        for r in attrs
        if r["attribute_name"] == "ocel_raw_activity"
    } == {"r'1", "r2", "unknown"}
    log = OCELBuilder().build_from_sql_execution_results(interpreted)
    assert len(log.events) == 3
    assert {e.attributes["ocel_raw_activity"] for e in log.events} == {
        "r'1",
        "r2",
        "unknown",
    }


def test_static_label_and_inferred_e2o_preserve_identity(tmp_path):
    case = _case(tmp_path, [["A-1", "B-1"]])
    event = case[2].event_mappings[0]
    event.activity_interpretations = [
        ActivityInterpretation(label="Reference recorded", **annotation())
    ]
    relation = case[2].event_to_object_mappings[0]
    case[2].event_to_object_mappings[0] = relation.model_copy(
        update={
            "qualifier": "subject",
            "role_key": "subject",
            "qualifier_kind": "object_role",
            "role_namespace_version": "1.0",
            "semantic_interpretation": SemanticInterpretation(**annotation()),
        }
    )
    _, results, issues = _execute(case)
    assert not [i for i in issues if i.blocking]
    assert results[0].materialized_rows[0]["activity"] == "Reference recorded"
    assert results[2].materialized_rows[0]["qualifier"] == "subject"
    assert results[4].materialized_rows[0]["attribute_value"] == "Seen"


def test_uninterpreted_codes_get_context_without_merging_or_guessing(tmp_path):
    values = ["ZZ001", "ZZ002", "Order approved", "Seen [ZZ001]"]
    case = _case(tmp_path, [["A-1", "B-1"]] * len(values))
    manager, _, blueprint, source = case
    with sqlite3.connect(source) as connection:
        connection.execute("ALTER TABLE x ADD COLUMN activity_code TEXT")
        connection.executemany(
            "UPDATE x SET activity_code=? WHERE k=?",
            [(value, str(i)) for i, value in enumerate(values)],
        )
    schema = manager.inspect_schema_discovery("case")
    event = blueprint.event_mappings[0]
    event.activity_expression = "x.activity_code"
    _, results, issues = _execute((manager, schema, blueprint, source))
    assert not [issue for issue in issues if issue.blocking]
    assert {r["activity"] for r in results[0].materialized_rows} == {
        f"Seen [{value}]" for value in values
    }
    assert len({r["event_id"] for r in results[0].materialized_rows}) == len(values)
    assert {r["attribute_value"] for r in results[4].materialized_rows
            if r["attribute_name"] == "ocel_raw_activity"} == set(values)
    assert not event.activity_interpretations


def test_code_like_context_falls_back_to_source_and_expressions_stay_authored(tmp_path):
    from app.validation.semantic_interpretations import interpreted_activity_sql

    event = _case(tmp_path, [["A-1", "B-1"]])[2].event_mappings[0]
    event.activity_label = "XY001"
    event.event_type = "XY002"
    event.activity_expression = "x.k"
    sql = interpreted_activity_sql(event)
    with sqlite3.connect(":memory:") as connection:
        connection.execute("CREATE TABLE x(k TEXT)")
        connection.execute("INSERT INTO x VALUES ('XY003')")
        assert connection.execute("SELECT " + sql + " FROM x").fetchone()[0] == (
            "x observation [XY003]"
        )
    event.activity_expression = "CASE WHEN x.k='1' THEN 'Started' ELSE 'Ended' END"
    assert interpreted_activity_sql(event) == event.activity_expression


@pytest.mark.parametrize(
    "expression,values",
    [
        ("upper(x.k)", ["0"]),
        ("x.missing", ["0"]),
        ("x.(", ["0"]),
        ("x.k", ["0", "0"]),
        ("x.k", [None]),
        (None, ["0"]),
    ],
)
def test_invalid_label_bindings_do_not_relax_expression_checks(
    tmp_path, expression, values
):
    _, schema, blueprint, _ = _case(tmp_path, [["A-1", "B-1"]])
    event = blueprint.event_mappings[0]
    event.activity_expression = expression
    event.activity_interpretations = [
        ActivityInterpretation(
            label="Interpreted action",
            source_value=value,
            **annotation(),
        )
        for value in values
    ]
    assert semantic_interpretation_issues(schema, blueprint)


def test_focused_repair_preserves_interpretation_metadata(tmp_path):
    from app.domain.models import ProcessCandidate, ProcessSelection, RepairPlan
    from app.evidence.signatures import stable_signature
    from app.validation.hybrid_blueprint_repair import (
        validate_and_apply_hybrid_blueprint_plan,
    )

    _, schema, blueprint, _ = interpreted_case(tmp_path)
    corrected = blueprint.object_to_object_mappings[0].model_dump(mode="json")
    blueprint.object_to_object_mappings[
        0
    ].semantic_interpretation.evidence_references = ["column:y.k"]
    issues = semantic_interpretation_issues(schema, blueprint)
    selection = ProcessSelection(
        selected_process_name="Observed references",
        selection_mode="automatic",
        justification="Test fixture scope",
        selected_candidate=ProcessCandidate(
            name="Observed references",
            description="Synthetic source pairs",
            relevant_tables=["x", "y"],
            main_object_types=["A", "B"],
            possible_event_types=["Seen"],
            confidence=1,
        ),
    )
    plan = RepairPlan(
        target_artifact="extraction_blueprint",
        reason="Repair a citation without changing the inferred relationship.",
        triggering_issue_ids=[i.issue_id for i in issues],
        operations=[
            {
                "operation": "revise_blueprint_components",
                "before_signature": stable_signature(blueprint.model_dump(mode="json")),
                "replacements": [{"component_key": "o2o:A:B", "value": corrected}],
                "evidence_ids": ["column:x.p"],
                "reason": "Correct source-scoped citation.",
            }
        ],
    )
    result = validate_and_apply_hybrid_blueprint_plan(
        schema, selection, blueprint, issues, plan
    )
    repaired = result.repaired_blueprint
    assert not semantic_interpretation_issues(schema, repaired)
    assert repaired.object_to_object_mappings[0].semantic_basis == "model_inferred"
    assert repaired.object_to_object_mappings[0].semantic_interpretation.uncertainty
    assert blueprint.object_to_object_mappings[
        0
    ].semantic_interpretation.evidence_references == ["column:y.k"]


def test_raw_activity_export_is_provenance_not_scored_as_business_attribute(tmp_path):
    from experiments.evaluation.ocel_scoring import read_ocel

    case = _case(tmp_path, [["A-1", "B-1"]])
    case[2].event_mappings[0].activity_interpretations = [
        ActivityInterpretation(label="Recorded", **annotation())
    ]
    _, results, _ = _execute(case)
    log = OCELBuilder().build_from_sql_execution_results(results)
    OCELExporter().export_all(
        log, tmp_path / "export",
        intermediate_tables=intermediate_tables_from_sql_execution_results(results),
    )
    scored = read_ocel(
        tmp_path / "export/ocel2.sqlite", namespace="test", partition="test"
    )
    assert len(scored.events) == 1
    assert all(not event.attributes for event in scored.events.values())


@pytest.mark.parametrize(
    "updates",
    [
        {"confidence": "certain"},
        {"uncertainty": ""},
        {"rationale": " " * 20},
        {"evidence_references": []},
        {"status": "verified"},
    ],
)
def test_annotation_requires_explicit_uncertainty(updates):
    with pytest.raises(ValidationError):
        SemanticInterpretation(**annotation(**updates))


def test_uncertainty_sidecars_exist_for_paused_and_completed_mock_runs(tmp_path):
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    state = runner.create_run(
        WorkflowRunRequest(
            run_id="notes",
            manual_process_selection=True,
            agent_1_mode="mock",
            agent_3_mode="mock",
        )
    )
    _, report = runner.read_artifact(state.run_id, "semantic_uncertainties")
    assert report["scope"] == "current_proposal"
    assert report["notes"]
    state = runner.select_process(
        state.run_id, state.process_candidates.candidates[0].name
    )
    assert state.status == "completed"
    _, report = runner.read_artifact(state.run_id, "semantic_uncertainties")
    assert report["scope"] == "final_export"
    assert "not a calibrated" in report["notice"]
    # Model fixture, not a model call: exercise final persisted sidecars too.
    event = state.extraction_blueprint.event_mappings[0]
    event.activity_interpretations = [
        ActivityInterpretation(label="Interpreted action", **annotation())
    ]
    state.extraction_blueprint.uncertainties.append("Lifecycle meaning needs review.")
    report = uncertainty_report(state)
    assert report["interpretations"][0]["status"] == "model_inferred"
    assert "Lifecycle meaning needs review." in uncertainty_text(report)
    raw = json.loads((tmp_path / "runs/notes/semantic_uncertainties.json").read_text())
    assert raw["run_status"] == "completed"
    assert (
        "Interpretations and uncertainties"
        in runner.read_artifact(state.run_id, "semantic_uncertainties_text")[1]
    )


def test_uncertainties_include_saved_partial_plan_without_claiming_export(tmp_path):
    from types import SimpleNamespace

    _, _, proposal, _ = interpreted_case(tmp_path)
    proposal.uncertainties.append("The relationship direction needs confirmation.")
    state = SimpleNamespace(
        run_id="partial", status="waiting_for_review", extraction_blueprint=None,
        agent_3_evidence_checkpoint={
            "stop_reason": "round_limit",
            "blueprint_planning_envelope": {
                "partial_blueprint_proposal": proposal.model_dump(mode="json"),
                "unresolved_decisions": ["The remaining clock is unresolved."],
            },
        },
        final_selected_process_candidate=None, process_selection=None,
        process_candidates=None, validation_report=None,
    )
    report = uncertainty_report(state)
    assert report["scope"] == "current_proposal"
    assert report["blueprint_source"] == "agent_3_checkpoint"
    assert report["interpretations"][0]["qualifier"] == "supplies"
    text = uncertainty_text(report)
    assert "not passed final validation or been exported" in text
    assert "The remaining clock is unresolved." in text
    assert "round_limit" in text
    assert state.extraction_blueprint is None

    # A completed blueprint must supersede stale checkpoint interpretations.
    final = proposal.model_copy(deep=True)
    final.object_to_object_mappings = []
    state.extraction_blueprint = final
    state.status = "completed"
    report = uncertainty_report(state)
    assert report["scope"] == "final_export"
    assert report["blueprint_source"] == "extraction_blueprint"
    assert report["interpretations"] == []
    assert "round_limit" not in uncertainty_text(report)

    # Final envelope caveats are separate from the blueprint's annotations.
    envelope = state.agent_3_evidence_checkpoint["blueprint_planning_envelope"]
    envelope["executable_blueprint"] = final.model_dump(mode="json")
    report = uncertainty_report(state)
    assert any(
        note["scope"] == "accepted_agent_3_plan"
        and note["text"] == "The remaining clock is unresolved."
        for note in report["notes"]
    )
    final.uncertainties.append("A later repair changed the accepted artifact.")
    report = uncertainty_report(state)
    assert not any(note["scope"] == "accepted_agent_3_plan" for note in report["notes"])
    assert any(
        note["scope"] == "prior_agent_3_plan"
        and "may already be resolved" in note["text"]
        and "The remaining clock is unresolved." in note["text"]
        for note in report["notes"]
    )


@pytest.mark.parametrize("envelope", [
    {"partial_blueprint_proposal": {"target_process": ""}},
    "unreadable legacy value",
])
def test_unreadable_saved_proposal_is_reported_without_breaking_persistence(envelope):
    from types import SimpleNamespace

    state = SimpleNamespace(
        run_id="legacy", status="failed", extraction_blueprint=None,
        agent_3_evidence_checkpoint={"blueprint_planning_envelope": envelope},
        final_selected_process_candidate=None, process_selection=None,
        process_candidates=None, validation_report=None,
    )
    report = uncertainty_report(state)
    assert report["blueprint_source"] == "none"
    assert report["notes"][0]["category"] == "unreadable_proposal"
