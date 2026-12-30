"""Parent calendars remain evidence-bound across naming and composite keys."""

import sqlite3

import pytest

from app.agents.sql_generation import SQLGenerationAgent
from app.datasets.manager import DatasetManager
from app.domain.models import (
    ExtractionBlueprint,
    ProcessCandidate,
    ProcessSelection,
)
from app.llm.providers import MockProvider
from app.validation import MaterializedDataValidator, SQLExecutionTool
from app.validation.local_clocks import apply_local_clock_policy, policy_context
from app.validation.repair_taxonomy import blueprint_repair_decision
from app.workflow.runner import (
    WorkflowRunner,
    _merge_materialized_issues,
    _post_sql_agent3_issue_supported,
)


@pytest.fixture(params=[False, True], ids=["readable", "opaque"])
def parent_clock(tmp_path, request):
    child, parent = ("readings", "sessions") if not request.param else ("t0", "t1")
    directory = tmp_path / "datasets" / "parent_clock"
    directory.mkdir(parents=True)
    (directory / "dataset.yaml").write_text(
        "id: parent_clock\nname: test\ndescription: test\n"
        "database: source.sqlite\nsource_type: sqlite\n"
    )
    with sqlite3.connect(directory / "source.sqlite") as db:
        db.execute(
            f"CREATE TABLE {parent}(a INT,b TEXT,day TEXT,clock TEXT,PRIMARY KEY(a,b))"
        )
        db.execute(f"CREATE TABLE {child}(id INTEGER PRIMARY KEY,a INT,b TEXT)")
        db.executemany(
            f"INSERT INTO {parent} VALUES (?,?,?,?)",
            [
                (1, "x", "20260102", "162800"),
                (1, "y", "20260103", "024200"),
                (2, "z", "20260104", "000000"),
            ],
        )
        db.executemany(
            f"INSERT INTO {child} VALUES (?,?,?)",
            [
                (1, 1, "x"),
                (2, 1, "y"),
                (3, 2, "z"),
            ],
        )
    manager = DatasetManager(tmp_path / "datasets")
    schema = manager.inspect_schema("parent_clock", sample_limit=3)
    schema.metadata["local_clock_policy"] = policy_context("preserve_local")
    bp = ExtractionBlueprint(
        target_process="Observed readings",
        extraction_scope="source observations",
        object_mappings=[
            dict(
                object_type="Reading",
                source_table=child,
                object_id_expression=f"{child}.id",
            )
        ],
        event_mappings=[
            dict(
                event_type="Observed",
                activity_label="Observed",
                source_table=child,
                event_id_expression=f"{child}.id",
                event_source_key_expression=f"{child}.id",
                timestamp_expression=(
                    f"(SELECT p.day || p.clock FROM {parent} p "
                    f"WHERE p.a={child}.a AND p.b={child}.b)"
                ),
                time_contract=dict(
                    encoding="formatted",
                    format="%Y%m%d%H%M%S",
                    justification="Inspected parent calendar; zone unknown",
                ),
            )
        ],
        event_to_object_mappings=[
            dict(
                event_type="Observed",
                object_type="Reading",
                object_id_expression=f"{child}.id",
                qualifier="source object",
            )
        ],
        object_to_object_mappings=[],
        attribute_mappings=[],
        join_paths=[],
        filters=[],
        assumptions=[],
        uncertainties=["Source timezone unknown"],
    )
    candidate = ProcessCandidate(
        name="Observed readings",
        description="test",
        relevant_tables=[child, parent],
        main_object_types=["Reading"],
        possible_event_types=["Observed"],
        confidence=0.5,
    )
    selection = ProcessSelection(
        selected_process_name=candidate.name,
        selected_candidate=candidate,
        selection_mode="human",
        justification="test",
    )
    return manager, schema, bp, selection, child, parent


def test_parent_clock_is_authorized_without_fk_and_preserves_lookup(parent_clock):
    manager, schema, bp, _, _, parent = parent_clock
    before = bp.model_dump(mode="json")
    local, audit = apply_local_clock_policy(schema, bp, "preserve_local")
    assert bp.model_dump(mode="json") == before
    assert (
        local.event_mappings[0].timestamp_expression
        == bp.event_mappings[0].timestamp_expression
    )
    contract = local.event_mappings[0].time_contract
    assert contract.timezone is None and contract.timezone_basis == "local_coordinate"
    assert audit["decisions"][0]["functional_parent_clock"]["table"] == parent
    assert audit["source_queries"] == 0
    results = SQLExecutionTool(manager).execute_generated_sql(
        "parent_clock", SQLGenerationAgent().run(schema, local)
    )
    events = next(r for r in results if r.intermediate_table_name == "events")
    assert events.row_count == 3
    assert [r["timestamp"] for r in events.materialized_rows] == [
        "2026-01-02T16:28:00Z",
        "2026-01-03T02:42:00Z",
        "2026-01-04T00:00:00Z",
    ]


@pytest.mark.parametrize(
    "case",
    [
        "partial_key",
        "limit",
        "aggregate",
        "extra_filter",
        "invalid_calendar",
        "missing_pk",
        "strict",
    ],
)
def test_unproven_parent_clocks_never_gain_authorization(parent_clock, case):
    _, schema, bp, _, child, parent = parent_clock
    event = bp.event_mappings[0]
    if case == "partial_key":
        event.timestamp_expression = event.timestamp_expression.replace(
            f" AND p.b={child}.b", ""
        )
    elif case == "limit":
        event.timestamp_expression = event.timestamp_expression[:-1] + " LIMIT 1)"
    elif case == "aggregate":
        event.timestamp_expression = event.timestamp_expression.replace(
            "p.day || p.clock", "MAX(p.day || p.clock)"
        )
    elif case == "extra_filter":
        event.timestamp_expression = event.timestamp_expression[:-1] + " AND p.a>0)"
    elif case == "invalid_calendar":
        schema.get_table(parent).sample_rows[0]["day"] = "20260230"
    elif case == "missing_pk":
        schema.get_table(parent).primary_key = []
    local, _ = apply_local_clock_policy(
        schema, bp, "strict" if case == "strict" else "preserve_local"
    )
    assert local.event_mappings[0].time_contract.timezone_basis != "local_coordinate"
    assert local == bp


def test_post_sql_clock_repair_retains_all_facts_without_llm(
    parent_clock, tmp_path, monkeypatch
):
    manager, schema, bp, selection, _, _ = parent_clock

    def forbidden(*args, **kwargs):
        raise AssertionError("No LLM allowed")

    monkeypatch.setattr(MockProvider, "generate", forbidden)
    runner = WorkflowRunner(dataset_manager=manager, output_root=tmp_path / "runs")
    sql = runner.sql_generation_agent.run(schema, bp)
    results = runner.sql_execution_tool.execute_generated_sql("parent_clock", sql)
    issues = MaterializedDataValidator().validate(schema, bp, sql, results, selection)
    issue = next(i for i in issues if i.code == "invalid_materialized_timestamp")
    before_report = runner.validation_pipeline.validate(
        schema, bp, sql, results, process_selection=selection
    )
    _merge_materialized_issues(before_report, issues)
    assert _post_sql_agent3_issue_supported(issue)
    assert blueprint_repair_decision(
        issue, schema_context=schema, blueprint=bp
    ).automatic
    folder = tmp_path / "continuation"
    folder.mkdir()
    repaired, _, after, report, history, _, _ = runner._run_post_sql_repair_loop(
        schema_context=schema,
        process_selection=selection,
        extraction_blueprint=bp,
        validation_report=before_report,
        dataset_id="parent_clock",
        initial_sql_generation_result=sql,
        initial_sql_execution_results=results,
        max_attempts=2,
        fanout_ratio_threshold=10.0,
        agent_traces=[],
        run_dir=folder,
    )
    assert not report.has_blocking_issues
    assert len(history.attempts) == 1 and history.attempts[0].patch_applied
    assert (
        repaired.event_mappings[0].timestamp_expression
        == bp.event_mappings[0].timestamp_expression
    )
    before_events = next(r for r in results if r.intermediate_table_name == "events")
    after_events = next(r for r in after if r.intermediate_table_name == "events")
    assert before_events.row_count == after_events.row_count == 3
    assert all(r["timestamp"] for r in after_events.materialized_rows)
    assert (folder / "repair/post_sql/attempt_01/fact_preservation.json").exists()


def test_missing_parent_is_accounted_without_fabricating_an_event(parent_clock):
    manager, schema, bp, selection, child, _ = parent_clock
    local, _ = apply_local_clock_policy(schema, bp, "preserve_local")
    path = manager.resolve_source_path(manager.load_metadata("parent_clock"))
    with sqlite3.connect(path) as db:
        db.execute(f"INSERT INTO {child} VALUES (4,99,'missing')")
    sql = SQLGenerationAgent().run(schema, local)
    results = SQLExecutionTool(manager).execute_generated_sql("parent_clock", sql)
    events = next(r for r in results if r.intermediate_table_name == "events")
    assert events.row_count == 3
    assert events.diagnostics["row_accounting"][0]["missing_time_rows"] == 1
    issue = next(
        i
        for i in MaterializedDataValidator().validate(
            schema, local, sql, results, selection
        )
        if i.code == "timestamp_rows_excluded"
    )
    assert not blueprint_repair_decision(
        issue, schema_context=schema, blueprint=local
    ).automatic


def test_numeric_units_cannot_be_inferred_from_a_parent_clock(parent_clock):
    _, schema, bp, _, _, _ = parent_clock
    bp.event_mappings[0].time_contract = None
    local, audit = apply_local_clock_policy(schema, bp, "preserve_local")
    assert local == bp and audit["decisions"] == []
