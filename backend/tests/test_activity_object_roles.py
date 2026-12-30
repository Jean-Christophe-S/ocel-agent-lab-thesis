import sqlite3

import pytest
from pydantic import ValidationError
from test_json_o2o_source import _case, _execute
from test_semantic_interpretations import annotation

from app.agents.sql_generation import SQLGenerationAgent
from app.domain.models import (
    ActivityObjectRole,
    EventObjectMapping,
    ExtractionBlueprint,
)
from app.ocel import OCELBuilder, OCELExporter
from app.ocel.quality import _semantic_qualifier_count
from app.ocel.uncertainties import uncertainty_report, uncertainty_text
from app.validation.semantic_interpretations import semantic_interpretation_issues


def role_case(tmp_path):
    case = _case(tmp_path, [["A-1", "B-1"]] * 3)
    manager, _, blueprint, source = case
    with sqlite3.connect(source) as connection:
        connection.execute("ALTER TABLE x ADD COLUMN activity_code TEXT")
        connection.executemany(
            "UPDATE x SET activity_code=? WHERE k=?",
            [("C'1", "0"), ("C2", "1"), ("unseen", "2")],
        )
    schema = manager.inspect_schema_discovery("case")
    blueprint.event_mappings[0].activity_expression = "x.activity_code"
    mapping = blueprint.event_to_object_mappings[0]
    mapping.qualifier_kind = "object_role"
    mapping.role_namespace_version = "1.0"
    mapping.role_key = mapping.qualifier = "reference"
    mapping.activity_role_interpretations = [
        ActivityObjectRole(
            source_value=value, role_key=role,
            **annotation(evidence_references=["column:x.activity_code", "column:x.p"]),
        ) for value, role in [("C'1", "subject"), ("C2", "context")]
    ]
    return manager, schema, blueprint, source


def test_raw_activity_roles_export_exact_conditions_and_preserve_endpoints(tmp_path):
    case = role_case(tmp_path)
    manager, schema, blueprint, source = case
    assert not semantic_interpretation_issues(schema, blueprint)
    source_before = source.read_bytes()
    _, results, issues = _execute(case)
    assert not [issue for issue in issues if issue.blocking]
    mapped = blueprint.event_to_object_mappings[0]
    target_rows = [row for row in results[2].materialized_rows
                   if row["object_type"] == mapped.object_type]
    assert {row["qualifier"] for row in target_rows} == {
        "subject", "context", "reference",
    }
    assert len(target_rows) == 3
    log = OCELBuilder().build_from_sql_execution_results(results)
    OCELExporter().export_all(log, tmp_path / "role-export")
    assert source.read_bytes() == source_before
    assert ExtractionBlueprint.from_json(blueprint.to_json()) == blueprint
    raw = {
        event.event_id: event.attributes["ocel_raw_activity"] for event in log.events
    }
    expected = {"C'1": "subject", "C2": "context", "unseen": "reference"}
    assert all(
        row["qualifier"] == expected[raw[row["event_id"]]] for row in target_rows
    )
    mapped.activity_role_interpretations = []
    _, plain, _ = _execute((manager, schema, blueprint, source))
    assert [
        {k: v for k, v in row.items() if k != "qualifier"}
        for row in results[2].materialized_rows
    ] == [
        {k: v for k, v in row.items() if k != "qualifier"}
        for row in plain[2].materialized_rows
    ]


def test_activity_role_uncertainties_show_exact_value_and_qualifier(tmp_path):
    from types import SimpleNamespace

    blueprint = role_case(tmp_path)[2]
    state = SimpleNamespace(
        extraction_blueprint=blueprint, agent_3_evidence_checkpoint=None,
        final_selected_process_candidate=None, process_selection=None,
        process_candidates=None, validation_report=None,
        run_id="conditional-role-fixture", status="completed",
    )
    report = uncertainty_report(state)
    items = [
        item for item in report["interpretations"] if item["kind"] == "e2o_activity"
    ]
    assert {(item["source_value"], item["qualifier"]) for item in items} == {
        ("C'1", "subject"), ("C2", "context"),
    }
    assert "Only when raw activity equals" in uncertainty_text(report)


@pytest.mark.parametrize("alteration", ["static", "computed", "missing_citation"])
def test_conditional_roles_cannot_bypass_raw_column_binding(tmp_path, alteration):
    _, schema, blueprint, _ = role_case(tmp_path)
    if alteration == "static":
        blueprint.event_mappings[0].activity_expression = None
    elif alteration == "computed":
        blueprint.event_mappings[0].activity_expression = "upper(x.activity_code)"
    else:
        for item in blueprint.event_to_object_mappings[0].activity_role_interpretations:
            item.evidence_references = ["column:x.p"]
    assert semantic_interpretation_issues(schema, blueprint)
    with pytest.raises(ValueError):
        SQLGenerationAgent().run(schema, blueprint)


def test_duplicate_or_unknown_activity_roles_are_not_accepted(tmp_path):
    mapping = role_case(tmp_path)[2].event_to_object_mappings[0]
    value = mapping.model_dump()
    value["activity_role_interpretations"] *= 2
    with pytest.raises(ValidationError):
        EventObjectMapping.model_validate(value)
    with pytest.raises(ValidationError):
        ActivityObjectRole(
            source_value="C1", role_key="something_new", **annotation(),
        )


def test_quality_counts_conditions_not_just_the_union_of_allowed_roles(tmp_path):
    case = role_case(tmp_path)
    _, results, _ = _execute(case)
    log = OCELBuilder().build_from_sql_execution_results(results)
    blueprint = case[2]
    event_types = {row["event_id"]: row["event_type"]
                   for row in results[0].materialized_rows}
    object_types = {obj.object_id: obj.object_type for obj in log.objects}
    kwargs = dict(
        blueprint=blueprint, ocel_log=log, event_type_by_id=event_types,
        object_type_by_id=object_types,
    )
    before = _semantic_qualifier_count(**kwargs)
    mapping = blueprint.event_to_object_mappings[0]
    target = next(relation for relation in log.event_object_relations
                  if object_types[relation.object_id] == mapping.object_type
                  and relation.qualifier == "subject")
    target.qualifier = "context"
    assert (
        _semantic_qualifier_count(**kwargs)
        == before - 1
    )
