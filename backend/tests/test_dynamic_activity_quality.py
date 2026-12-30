from collections import Counter

from app.ocel import OCELQualityReporter, intermediate_tables_from_sql_execution_results
from app.workflow.runner import WorkflowRunner
from app.workflow.schemas import WorkflowRunRequest


def test_report_counts_actual_activities_separately_from_mapping_provenance(tmp_path):
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    state = runner.create_run(WorkflowRunRequest(human_in_the_loop=False))
    log = runner.get_ocel(state.run_id)
    for index, event in enumerate(log.events):
        event.activity = f"Opaque:{index % 2}"
    report = OCELQualityReporter().generate(
        ocel_log=log,
        intermediate_tables=intermediate_tables_from_sql_execution_results(
            state.sql_execution_results
        ),
        blueprint=state.extraction_blueprint,
        process_selection=state.process_selection,
        candidate_coverage_report=state.candidate_coverage_report,
        blueprint_coverage_report=state.blueprint_coverage_report,
        candidate_repair_history=state.candidate_repair_history,
        blueprint_repair_history=state.repair_history,
        sqlite_path=tmp_path / "runs" / state.run_id / "ocel" / "ocel2.sqlite",
    )
    assert report.counts.events_per_event_type == Counter(
        e.activity for e in log.events
    )
    assert report.counts.events_per_mapping_type == Counter(
        e.attributes["event_type"] for e in log.events
    )
    assert report.structural.event_type_references_valid
    assert all(
        n <= 2 for n in report.counts.distinct_activities_per_object_type.values()
    )
