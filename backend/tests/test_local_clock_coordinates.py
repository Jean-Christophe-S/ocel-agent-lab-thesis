"""Explicit local serialization never promotes unknown zones into observed UTC."""

import hashlib
import sqlite3

import pytest

from app.agents.sql_generation import SQLGenerationAgent
from app.datasets.manager import DatasetManager
from app.domain.models import (
    ExtractionBlueprint,
    ProcessCandidate,
    ProcessSelection,
    RepairHistory,
    TimeContract,
)
from app.ocel.builder import OCELBuilder, intermediate_tables_from_sql_execution_results
from app.ocel.exporters import OCELExporter
from app.ocel.quality import OCELQualityReporter
from app.ocel.temporal import temporal_diagnostics
from app.validation.local_clocks import apply_local_clock_policy
from app.validation.sql_execution import SQLExecutionTool
from app.validation.timestamps import normalize_timestamp


@pytest.fixture(params=[False, True], ids=["readable", "opaque"])
def wall_clock_source(tmp_path, request):
    table, day, clock = ("observations", "observed_day", "observed_clock")
    if request.param:
        table, day, clock = "t0", "c1", "c2"
    directory = tmp_path / "datasets" / "local_wall_clock"
    directory.mkdir(parents=True)
    source = directory / "source.sqlite"
    (directory / "dataset.yaml").write_text(
        "id: local_wall_clock\nname: Local clocks\ndescription: test\n"
        "database: source.sqlite\nsource_type: sqlite\n"
    )
    with sqlite3.connect(source) as db:
        db.execute(
            f"CREATE TABLE {table}(id INTEGER PRIMARY KEY, "
            f"{day} TEXT, {clock} TEXT, untyped INTEGER)"
        )
        db.executemany(
            f"INSERT INTO {table} VALUES (?,?,?,?)",
            [
                (1, "2026-10-09", "12:00:00", 1791547200000),
                (2, "2026-10-09", "12:01:00", 1791547260000),
                (3, "2026-10-09", "12:01:00", 1791547260000),
            ],
        )
    manager = DatasetManager(tmp_path / "datasets")
    schema = manager.inspect_schema("local_wall_clock", sample_limit=3)
    blueprint = ExtractionBlueprint(
        target_process="Observations",
        extraction_scope="calendar observations",
        object_mappings=[
            dict(
                object_type="Entity",
                source_table=table,
                object_id_expression="'entity'",
            )
        ],
        event_mappings=[
            dict(
                event_type="Observed",
                activity_label="Observed",
                source_table=table,
                event_id_expression=f"{table}.id",
                occurrence_kind="observed",
                timestamp_expression=f"{table}.{day} || 'T' || {table}.{clock}",
                time_contract=dict(
                    encoding="formatted",
                    format="%Y-%m-%dT%H:%M:%S",
                    justification="Inspected calendar parts; source zone unknown.",
                ),
            )
        ],
        event_to_object_mappings=[
            dict(
                event_type="Observed",
                object_type="Entity",
                object_id_expression="'entity'",
                qualifier="observed",
            )
        ],
        object_to_object_mappings=[],
        attribute_mappings=[],
        join_paths=[],
        filters=[],
        assumptions=[],
        uncertainties=["Source timezone is not available."],
    )
    return source, manager, schema, blueprint, (table, day, clock)


def test_policy_is_explicit_controller_audited_and_preserves_calendar_raw_values(
    wall_clock_source, tmp_path
):
    source, manager, schema, bp, _ = wall_clock_source
    original = bp.model_dump(mode="json")
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    strict, strict_audit = apply_local_clock_policy(schema, bp, "strict")
    assert strict.model_dump(mode="json") == original
    assert strict_audit["decisions"] == []
    assert (
        normalize_timestamp(
            "2026-10-09T12:00:00",
            strict.event_mappings[0].time_contract.model_dump_json(),
        )
        is None
    )
    local, audit = apply_local_clock_policy(schema, bp, "preserve_local")
    contract = local.event_mappings[0].time_contract
    assert contract.timezone is None
    assert contract.timezone_basis == "local_coordinate"
    assert contract.serialization_coordinate == "UTC"
    assert audit["decisions"][0]["sample_values_checked"] == 3
    assert audit["source_queries"] == 0 and audit["row_predicates_changed"] is False
    assert audit["blueprint_before_signature"] != audit["blueprint_after_signature"]
    assert (
        local.event_mappings[0].where_condition == bp.event_mappings[0].where_condition
    )
    assert local.event_mappings[0].occurrence_kind == "observed"
    assert bp.model_dump(mode="json") == original
    outputs = SQLExecutionTool(manager).execute_generated_sql(
        "local_wall_clock", SQLGenerationAgent().run(schema, local)
    )
    tables = intermediate_tables_from_sql_execution_results(outputs)
    log = OCELBuilder().build(tables)
    assert len(log.events) == 3
    assert log.events[0].timestamp == "2026-10-09T12:00:00Z"
    assert log.events[0].attributes["ocel_raw_local_clock"] == "2026-10-09T12:00:00"
    assert log.events[0].attributes["ocel_time_basis"] == "local_coordinate"
    temporal = temporal_diagnostics(log, tables, local)
    assert temporal["local_coordinate_event_count"] == 3
    assert temporal["definite_directly_follows_count"] == 0
    assert temporal["object_tie_group_count"] == 1
    assert temporal["cross_clock_ordering_assessed"] is False
    assert temporal["absolute_time_durations_assessed"] is False
    paths = OCELExporter().export_all(log, tmp_path / "export", tables)
    candidate = ProcessCandidate(
        name="Observations",
        description="test",
        relevant_tables=[bp.event_mappings[0].source_table],
        main_object_types=["Entity"],
        possible_event_types=["Observed"],
        confidence=0.5,
    )
    selection = ProcessSelection(
        selected_process_name=candidate.name,
        selected_candidate=candidate,
        selection_mode="human",
        justification="test",
    )
    report = OCELQualityReporter().generate(
        ocel_log=log,
        intermediate_tables=tables,
        blueprint=local,
        process_selection=selection,
        candidate_coverage_report=None,
        blueprint_coverage_report=None,
        candidate_repair_history=RepairHistory(),
        blueprint_repair_history=RepairHistory(),
        sqlite_path=paths["ocel2_sqlite"],
    )
    warning = next(
        i for i in report.issues if i.code == "temporal_local_clock_coordinates"
    )
    assert warning.severity == "warning" and not warning.blocking
    assert warning.observed["source_timezone"] is None
    assert "do not establish source UTC" in warning.message
    assert hashlib.sha256(source.read_bytes()).hexdigest() == source_hash


def test_invalid_dates_and_unknown_numeric_units_are_never_repaired(wall_clock_source):
    _, _, schema, bp, (table, day, _) = wall_clock_source
    local, _ = apply_local_clock_policy(schema, bp, "preserve_local")
    contract = local.event_mappings[0].time_contract
    assert (
        normalize_timestamp("2026-02-30T12:00:00", contract.model_dump_json()) is None
    )
    assert normalize_timestamp("1791547200000", contract.model_dump_json()) is None
    bp.event_mappings[0].timestamp_expression = f"{table}.untyped"
    bp.event_mappings[0].time_contract = None
    unchanged, audit = apply_local_clock_policy(schema, bp, "preserve_local")
    assert unchanged.event_mappings[0].time_contract is None and not audit["decisions"]
    schema.get_table(table).sample_rows[0][day] = "2026-02-30"
    bp.event_mappings[0].timestamp_expression = local.event_mappings[
        0
    ].timestamp_expression
    bp.event_mappings[0].time_contract = contract.model_copy(
        update={
            "timezone_basis": "source",
            "serialization_coordinate": None,
        }
    )
    unchanged, audit = apply_local_clock_policy(schema, bp, "preserve_local")
    assert unchanged.event_mappings[0].time_contract.timezone_basis == "source"
    assert audit["decisions"][0]["applied"] is False


def test_aware_clocks_unchanged_and_forged_or_changed_local_marker_blocked(
    wall_clock_source,
):
    _, _, schema, bp, (table, day, clock) = wall_clock_source
    for row in schema.get_table(table).sample_rows:
        row[clock] += "+02:00"
    mapping = bp.event_mappings[0]
    mapping.time_contract = TimeContract(
        encoding="iso8601", justification="Offset-bearing source clock."
    )
    original = bp.model_dump(mode="json")
    result, audit = apply_local_clock_policy(schema, bp, "preserve_local")
    assert result.model_dump(mode="json") == original
    assert audit["decisions"][0]["applied"] is False
    assert (
        normalize_timestamp(
            "2026-10-09T12:00:00+02:00", mapping.time_contract.model_dump_json()
        )
        == "2026-10-09T10:00:00Z"
    )
    for row in schema.get_table(table).sample_rows:
        row[clock] = row[clock].removesuffix("+02:00")
    result, _ = apply_local_clock_policy(schema, bp, "preserve_local")
    assert (
        normalize_timestamp(
            "2026-10-09T12:00:00+02:00",
            result.event_mappings[0].time_contract.model_dump_json(),
        )
        == "2026-10-09T10:00:00Z"
    )
    # Unseen offset-aware rows remain honestly tagged as offset-bearing.
    schema.metadata["local_clock_contracts"] = {}
    with pytest.raises(ValueError, match="authorization"):
        SQLGenerationAgent().run(schema, result)
    with pytest.raises(ValueError, match="strict"):
        apply_local_clock_policy(schema, result, "strict")
    result, _ = apply_local_clock_policy(schema, bp, "preserve_local")
    result.event_mappings[0].timestamp_expression = f"{table}.{day}"
    with pytest.raises(ValueError, match="authorization"):
        SQLGenerationAgent().run(schema, result)


@pytest.mark.parametrize(
    "encoding", ["epoch_seconds", "epoch_milliseconds", "relative_seconds"]
)
def test_numeric_contract_cannot_claim_local_calendar_coordinates(encoding):
    with pytest.raises(ValueError):
        TimeContract(
            encoding=encoding,
            timezone_basis="local_coordinate",
            serialization_coordinate="UTC",
            justification="No unit inference allowed.",
        )


def test_incomplete_dates_are_not_invented(wall_clock_source):
    _, _, schema, bp, (table, _, clock) = wall_clock_source
    bp.event_mappings[0].timestamp_expression = f"{table}.{clock}"
    bp.event_mappings[0].time_contract = TimeContract(
        encoding="formatted", format="%H:%M:%S", justification="Time of day only."
    )
    result, audit = apply_local_clock_policy(schema, bp, "preserve_local")
    assert result.event_mappings[0].time_contract.timezone_basis == "source"
    assert audit["decisions"][0]["applied"] is False
    with pytest.raises(ValueError, match="complete source calendar date"):
        TimeContract(
            encoding="formatted",
            format="%H:%M:%S",
            timezone_basis="local_coordinate",
            serialization_coordinate="UTC",
            justification="Not allowed to add 1900.",
        )


def test_request_policy_is_persisted_and_strict_default_is_available(tmp_path):
    from app.config import load_config
    from app.domain.models import WorkflowRunState
    from app.workflow.runner import WorkflowRunner
    from app.workflow.schemas import WorkflowRunRequest

    assert load_config().workflow.local_clock_policy == "strict"
    assert WorkflowRunRequest().local_clock_policy is None
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    state = runner.create_run(
        WorkflowRunRequest(
            human_in_the_loop=False,
            local_clock_policy="preserve_local",
            run_id="clock-policy",
        )
    )
    assert state.status == "completed"
    restored = WorkflowRunState.model_validate_json(state.model_dump_json())
    assert restored.local_clock_policy == "preserve_local"
    assert restored.config["local_clock_policy"] == "preserve_local"
    assert (
        restored.schema_context.metadata["local_clock_policy"]["policy"]
        == "preserve_local"
    )
    assert restored.local_clock_policy_audit["source_queries"] == 0
    assert restored.local_clock_policy_audit["initial_blueprint_signature"]
    assert not restored.agent_traces[0].llm_call_attempted


@pytest.mark.parametrize(
    "expression",
    [
        "'2026-' || substr({table}.{day},6) || 'T' || {table}.{clock}",
        "printf('2026-%sT%s',substr({table}.{day},6),{table}.{clock})",
        "printf('%04d-%02d-%02dT%s',2026,10,9,{table}.{clock})",
        "{table}.{day} || 'T00:00:00'",
        "printf('%sT%02d:%02d:%02d',{table}.{day},12,0,0)",
        "{table}.{day} || 'T' || {table}.{clock} || 'Z'",
        "printf('%04d-%sT%s',CAST(substr({table}.{day},1,4) AS INTEGER)+1,"
        "substr({table}.{day},6),{table}.{clock})",
        "printf('%sT%02d:%02d:%02d',{table}.{day},"
        "{table}.untyped/3600,({table}.untyped%3600)/60,{table}.untyped%60)",
    ],
)
def test_calendar_approval_cannot_invent_calendar_values_or_units(
    wall_clock_source, expression
):
    _, _, schema, bp, (table, day, clock) = wall_clock_source
    # Matching samples must not allow a literal to substitute an observed year.
    for row in schema.get_table(table).sample_rows:
        row[day] = "1999-10-09"
    bp.event_mappings[0].timestamp_expression = expression.format(
        table=table, day=day, clock=clock
    )
    result, audit = apply_local_clock_policy(schema, bp, "preserve_local")
    assert result.event_mappings[0].time_contract.timezone_basis == "source"
    assert audit["decisions"][0]["applied"] is False
    assert "source components" in audit["decisions"][0]["reason"]
    assert schema.metadata["local_clock_contracts"] == {}


@pytest.mark.parametrize(
    "expression",
    [
        "{table}.{day} || 'T' || {table}.{clock}",
        "printf('%sT%s',{table}.{day},{table}.{clock})",
        "trim(CAST({table}.{day} AS TEXT)) || 'T' || trim({table}.{clock})",
        "{table}.{day} || 'T' || substr({table}.{clock},1,2) || ':' || "
        "substr({table}.{clock},3,2) || ':' || substr({table}.{clock},5,2)",
    ],
)
def test_source_calendar_assemblies_remain_supported(wall_clock_source, expression):
    _, _, schema, bp, (table, day, clock) = wall_clock_source
    if "substr" in expression:
        # Actual compact-clock assembly, independent of table/column naming.
        for row in schema.get_table(table).sample_rows:
            row[clock] = row[clock].replace(":", "")
    bp.event_mappings[0].timestamp_expression = expression.format(
        table=table, day=day, clock=clock
    )
    result, audit = apply_local_clock_policy(schema, bp, "preserve_local")
    assert result.event_mappings[0].time_contract.timezone_basis == "local_coordinate"
    assert audit["decisions"][0]["applied"] is True
    assert result.event_mappings[0].time_contract.timezone is None
