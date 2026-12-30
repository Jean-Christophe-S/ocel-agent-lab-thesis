import hashlib
import sqlite3

import pytest

from app.agents.sql_generation import SQLGenerationAgent
from app.datasets.manager import DatasetManager
from app.domain.models import (
    CandidateRepairPlan,
    ExtractionBlueprint,
    ProcessCandidate,
    ProcessSelection,
    ValidationIssue,
)
from app.validation.candidate_repair import apply_candidate_repair_plan
from app.validation.complex_semantics import complex_semantic_issues
from app.validation.json_references import describe_json
from app.validation.schema_evidence import build_schema_evidence_catalog
from app.validation.semantic_coverage import coverage_issues, source_coverage


@pytest.fixture
def complex_db(tmp_path):
    folder = tmp_path / "unusual"
    folder.mkdir()
    (folder / "dataset.yaml").write_text(
        "id: unusual\nname: Unusual\ndescription: Test\ndatabase: source.sqlite\n"
        "source_type: sqlite\ntables: {}\n",
        encoding="utf-8",
    )
    path = folder / "source.sqlite"
    with sqlite3.connect(path) as c:
        c.executescript("""
            CREATE TABLE records(id TEXT PRIMARY KEY, refs TEXT, event_type TEXT,
              effective_at TEXT, recorded_at TEXT,
              created_day TEXT, created_clock TEXT);
            CREATE TABLE archive(id TEXT PRIMARY KEY, refs TEXT,
              observed_epoch_ms INTEGER);
            CREATE TABLE unrelated(id INTEGER PRIMARY KEY);
        """)
        for key, refs, label in [
            ("1", '["Unit-1", "Unit-1", "Unit-2", "Actor-7"]', "start"),
            ("2", '["Unit-2", "Unit-3"]', "finish"),
            ("3", "not JSON", "invalid"),
            ("4", '{"x":"Unit-9"}', "object"),
            ("5", '[null, 42, {}, ""]', "non-reference"),
        ]:
            c.execute(
                "INSERT INTO records VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    key,
                    refs,
                    label,
                    "2024-01-01T00:00:00Z",
                    "2024-01-02T00:00:00Z",
                    "2024-01-01",
                    "00:00:00",
                ),
            )
        c.execute(
            "INSERT INTO archive VALUES ('6', ?, 1704067200000)",
            ('["Unit-1", "Unit-4"]',),
        )
    manager = DatasetManager(datasets_root=tmp_path)
    return manager, manager.inspect_schema_discovery("unusual"), path


def blueprint():
    return ExtractionBlueprint.model_validate(
        {
            "target_process": "Observed lifecycle",
            "extraction_scope": "records and archive",
            "object_mappings": [
                {
                    "object_type": "Unit",
                    "source_table": "records",
                    "object_id_expression": "records.refs",
                    "object_role": "primary",
                    "reference_sources": [
                        {
                            "source_table": t,
                            "json_column": "refs",
                            "value_prefix": "Unit-",
                            "evidence_references": [f"column:{t}.refs"],
                        }
                        for t in ["records", "archive"]
                    ],
                }
            ],
            "event_mappings": [
                {
                    "event_type": "Observed",
                    "activity_label": "Observed",
                    "activity_expression": "records.event_type",
                    "source_table": "records",
                    "event_id_expression": "records.id",
                    "event_source_key_expression": "records.id",
                    "timestamp_expression": "records.effective_at",
                    "time_contract": {
                        "encoding": "iso8601",
                        "timezone": "UTC",
                        "justification": "Source UTC suffix",
                    },
                }
            ],
            "event_to_object_mappings": [
                {
                    "event_type": "Observed",
                    "object_type": "Unit",
                    "object_id_expression": "records.refs",
                    "qualifier": "primary",
                    "qualifier_kind": "object_role",
                    "role_key": "primary",
                    "role_namespace_version": "1.0",
                }
            ],
            "object_to_object_mappings": [],
            "attribute_mappings": [],
            "join_paths": [],
            "filters": [],
            "assumptions": [],
            "uncertainties": [],
        }
    )


def test_union_reference_objects_and_e2o_do_not_multiply_events(complex_db):
    manager, schema, path = complex_db
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    result = SQLGenerationAgent().run(schema, blueprint())
    rows = {
        s.intermediate_table: manager.execute_readonly_query_all(
            "unusual", s.sql.split("\n", 1)[1]
        )
        for s in result.extraction_plan.statements
    }
    rows = {k: v.rows for k, v in rows.items()}
    assert len(rows["events"]) == 5
    assert {r["activity"] for r in rows["events"]} == {
        "Observed [start]",
        "Observed [finish]",
        "Observed [invalid]",
        "Observed [object]",
        "Observed [non-reference]",
    }
    assert {r["object_id"] for r in rows["objects"]} == {
        "Unit-1",
        "Unit-2",
        "Unit-3",
        "Unit-4",
    }
    assert len(rows["objects"]) == 4
    assert {
        (r["event_id"], r["object_id"]) for r in rows["event_object_relations"]
    } == {("1", "Unit-1"), ("1", "Unit-2"), ("2", "Unit-2"), ("2", "Unit-3")}
    assert len(rows["event_object_relations"]) == 4
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


def test_discovery_profiles_json_without_assuming_types(complex_db):
    _, schema, _ = complex_db
    metadata = schema.get_table("records").metadata
    profile = metadata["json_structure_profiles"][0]
    assert {f["value_prefix"] for f in profile["reference_family_hypotheses"]} == {
        "Unit-",
        "Actor-",
    }
    assert profile["invalid_samples"] == 1 and not profile["complete"]
    assert metadata["composite_time_candidates"][0]["time_column"] == "created_clock"
    evidence = build_schema_evidence_catalog(schema)
    times = {
        (e.source_table, e.timestamp_column): e for e in evidence.timestamp_evidence
    }
    assert ("archive", "observed_epoch_ms") in times
    assert ("records", "created_day") in times
    assert times["records", "recorded_at"].kind == "technical"


def test_scope_and_reference_losses_are_explicit_and_repairable(complex_db):
    _, schema, _ = complex_db
    b = blueprint()
    selection = ProcessSelection(
        selected_process_name="All",
        selection_mode="automatic",
        justification="Test",
        selected_candidate=ProcessCandidate(
            name="All",
            description="Both",
            relevant_tables=["records", "archive"],
            main_object_types=["Unit"],
            possible_event_types=["Observed"],
            confidence=0.8,
            assumptions=[],
            risks=[],
        ),
        rejected_candidates_summary=[],
    )
    report = source_coverage(schema, b, selection)
    pending = [
        i
        for i in report["items"]
        if i["kind"] == "reference" and i["status"] == "unresolved"
    ]
    assert any(i["value_prefix"] == "Actor-" for i in pending)
    b.object_mappings[0].reference_sources = []
    report = source_coverage(schema, b, selection)
    assert report["accounting_status"] == "partial"
    issue = next(
        i for i in coverage_issues(report) if i.code == "semantic_table_unaccounted"
    )
    assert "table:archive" in issue.observed["unresolved_item_ids"]
    assert issue.suggested_repair_target == "agent3_blueprint"


def test_disconnected_existing_scope_does_not_prevent_evidence_repair(complex_db):
    _, schema, _ = complex_db
    candidate = ProcessCandidate(
        name="All",
        description="Union of streams",
        relevant_tables=["records", "archive"],
        main_object_types=[],
        possible_event_types=[],
        confidence=0.5,
        assumptions=[],
        risks=[],
    )
    plan = CandidateRepairPlan(
        target_candidate_name="All",
        reason="Explain uncertainty",
        triggering_issue_ids=["test"],
        operations=[
            {
                "operation": "add_candidate_assumption",
                "reason": "Clarify evidence",
                "assumption": "Embedded references require value checks",
                "originating_issue_ids": ["test"],
            }
        ],
    )
    issue = ValidationIssue(
        issue_id="test",
        message="Unknown linkage",
        category="semantic_process_validation",
        severity="warning",
        blocking=False,
    )
    result = apply_candidate_repair_plan(schema, candidate, [issue], plan)
    assert result.repaired_candidate.relevant_tables == ["records", "archive"]


def test_recording_clock_and_collapsed_activity_are_diagnosed(complex_db):
    _, schema, _ = complex_db
    b = blueprint()
    b.event_mappings[0].timestamp_expression = "records.recorded_at"
    b.event_mappings[0].activity_expression = None
    codes = {i.code for i in complex_semantic_issues(schema, b)}
    assert codes == {
        "recording_time_as_business_event",
        "activity_discriminator_unused",
    }


def test_nested_profiles_and_literal_prefixes(complex_db):
    manager, schema, _ = complex_db
    profile = describe_json(['{"links":["Asset:1", "Asset:2"]}'])
    assert profile["array_paths"] == ["$.links"]
    b = blueprint()
    b.object_mappings[0].reference_sources[0].value_prefix = "Unit-' OR 1=1 --"
    b.object_mappings[0].reference_sources = b.object_mappings[0].reference_sources[:1]
    result = SQLGenerationAgent().run(schema, b)
    sql = next(
        s.sql
        for s in result.extraction_plan.statements
        if s.intermediate_table == "objects"
    )
    assert (
        manager.execute_readonly_query_all("unusual", sql.split("\n", 1)[1]).rows == []
    )


def test_unknown_json_source_rejected_before_sql(complex_db):
    _, schema, _ = complex_db
    b = blueprint()
    b.object_mappings[0].reference_sources[1].json_column = "missing"
    with pytest.raises(ValueError, match="column does not exist"):
        SQLGenerationAgent().run(schema, b)


def test_full_execution_reports_malformed_json_instead_of_silent_loss(complex_db):
    from app.validation import SQLExecutionTool
    from app.validation.materialized_data import MaterializedDataValidator

    manager, schema, _ = complex_db
    b = blueprint()
    sql = SQLGenerationAgent().run(schema, b)
    results = SQLExecutionTool(manager).execute_generated_sql("unusual", sql)
    assert all(r.success for r in results), [r.error_message for r in results]
    issues = MaterializedDataValidator().validate(schema, b, sql, results)
    invalid = [i for i in issues if i.code == "invalid_json_reference_source"]
    assert len(invalid) == 1 and invalid[0].observed["invalid_reference_rows"] == 2
    assert invalid[0].observed["unsupported_reference_rows"] == 1


def test_reference_extraction_survives_renamed_storage_and_nested_array(complex_db):
    manager, _, path = complex_db
    with sqlite3.connect(path) as c:
        c.execute("ALTER TABLE records RENAME COLUMN refs TO payload")
        c.execute(
            "UPDATE records SET payload = json_object('members', "
            "json(payload)) WHERE json_valid(payload)"
        )
    schema = manager.inspect_schema_discovery("unusual")
    b = blueprint()
    b.object_mappings[0].object_id_expression = "records.payload"
    b.object_mappings[0].reference_sources[0].json_column = "payload"
    b.object_mappings[0].reference_sources[0].array_path = "$.members"
    b.object_mappings[0].reference_sources[0].evidence_references = [
        "column:records.payload"
    ]
    b.event_to_object_mappings[0].object_id_expression = "records.payload"
    sql = SQLGenerationAgent().run(schema, b)
    statement = next(
        s for s in sql.extraction_plan.statements if s.intermediate_table == "objects"
    )
    rows = manager.execute_readonly_query_all(
        "unusual", statement.sql.split("\n", 1)[1]
    ).rows
    assert {r["object_id"] for r in rows} == {"Unit-1", "Unit-2", "Unit-3", "Unit-4"}


def test_invalid_and_missing_reference_paths_are_not_invented(complex_db):
    manager, schema, _ = complex_db
    b = blueprint()
    b.object_mappings[0].reference_sources = b.object_mappings[0].reference_sources[:1]
    b.object_mappings[0].reference_sources[0].array_path = "$.absent"
    sql = SQLGenerationAgent().run(schema, b)
    statement = next(
        s for s in sql.extraction_plan.statements if s.intermediate_table == "objects"
    )
    assert (
        manager.execute_readonly_query_all(
            "unusual", statement.sql.split("\n", 1)[1]
        ).rows
        == []
    )


def test_warning_acceptance_or_exclusion_is_not_reference_repair_gain():
    from app.domain.models import ValidationIssue
    from app.validation.repair_coordinator import _coverage_progress

    def issue(mapped, pending):
        return ValidationIssue(
            issue_id="refs",
            code="semantic_reference_unaccounted",
            category="blueprint_consistency_validation",
            severity="warning",
            message="Missing",
            observed={"mapped_item_ids": mapped, "unresolved_item_ids": pending},
        )

    before = issue(["A"], ["B", "C"])
    assert not _coverage_progress(before, before)
    assert not _coverage_progress(before, issue(["A"], ["C"]))
    assert _coverage_progress(before, issue(["A", "B"], ["C"]))
