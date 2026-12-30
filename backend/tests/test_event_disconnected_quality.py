"""Importer risk is visible without changing source-supported OCEL facts."""

import pytest

from app.domain.models import (
    ExtractionBlueprint,
    OCELCountMetrics,
    ProcessCandidate,
    ProcessSelection,
    RepairHistory,
    SQLExecutionResult,
)
from app.ocel import (
    OCELBuilder,
    OCELExporter,
    OCELQualityReporter,
    intermediate_tables_from_sql_execution_results,
)
from app.ocel.models import OCELEventObjectRelation, OCELObjectObjectRelation


@pytest.fixture
def disconnected_log(tmp_path):
    def result(index, name, rows):
        return SQLExecutionResult(
            statement_index=index,
            sql="SELECT 1",
            success=True,
            intermediate_table_name=name,
            materialized_rows=rows,
            row_count=len(rows),
            execution_time_ms=0,
        )

    objects = [
        {"object_id": identifier, "object_type": kind}
        for identifier, kind in [
            ("a1", "Record"),
            ("a2", "Record"),
            ("b1", "Detail"),
            ("b2", "Detail"),
            ("c1", "Context"),
        ]
    ]
    tables = intermediate_tables_from_sql_execution_results(
        [
            result(
                0,
                "events",
                [
                    {
                        "event_id": "e",
                        "activity": "Observe",
                        "timestamp": "2026-01-01T00:00:00Z",
                    }
                ],
            ),
            result(1, "objects", objects),
            result(
                2,
                "event_object_relations",
                [
                    {
                        "event_id": "e",
                        "object_id": "a1",
                        "qualifier": "reference",
                    }
                ],
            ),
            result(
                3,
                "object_object_relations",
                [
                    {"object_id_1": left, "object_id_2": right, "qualifier": qualifier}
                    for left, right, qualifier in [
                        ("a1", "b1", "references"),
                        ("b1", "b2", "references"),
                        ("a1", "a1", "references"),
                        ("a2", "b2", "references"),
                        ("b2", "a2", "contains"),
                    ]
                ],
            ),
        ]
    )
    log = OCELBuilder().build(tables)
    path = tmp_path / "ocel2.sqlite"
    OCELExporter().export_ocel2_sqlite(tables, path)
    blueprint = ExtractionBlueprint(
        target_process="Source observations",
        extraction_scope="Observed records and their context",
        object_mappings=[
            dict(
                object_type=kind,
                source_table="records",
                object_id_expression="records.id",
                object_role="reference",
            )
            for kind in {item["object_type"] for item in objects}
        ],
        event_mappings=[
            dict(
                event_type="Observe",
                activity_label="Observe",
                source_table="records",
                event_id_expression="records.id",
                timestamp_expression="records.time",
            )
        ],
        event_to_object_mappings=[
            dict(
                event_type="Observe",
                object_type="Record",
                object_id_expression="records.id",
                qualifier="reference",
            )
        ],
        object_to_object_mappings=[],
        attribute_mappings=[],
        join_paths=[],
        filters=[],
        assumptions=[],
        uncertainties=[],
    )
    selection = ProcessSelection(
        selected_process_name=blueprint.target_process,
        selection_mode="automatic",
        justification="Fixture scope.",
        selected_candidate=ProcessCandidate(
            name=blueprint.target_process,
            description="Observed records.",
            relevant_tables=["records"],
            main_object_types=["Record"],
            possible_event_types=["Observe"],
            confidence=1,
        ),
    )
    return dict(
        ocel_log=log,
        intermediate_tables=tables,
        blueprint=blueprint,
        process_selection=selection,
        sqlite_path=path,
        candidate_coverage_report=None,
        blueprint_coverage_report=None,
        candidate_repair_history=RepairHistory(),
        blueprint_repair_history=RepairHistory(),
    )


def test_warning_counts_context_even_when_connected_through_o2o(disconnected_log):
    log = disconnected_log["ocel_log"]
    before = log.model_dump(mode="json")
    report = OCELQualityReporter().generate(**disconnected_log)
    counts = report.counts
    assert counts.isolated_object_count == 4
    assert counts.event_disconnected_objects_per_object_type == {
        "Context": 1,
        "Detail": 2,
        "Record": 1,
    }
    assert counts.o2o_relations_touching_event_disconnected_objects == 4
    assert counts.o2o_relations_between_event_disconnected_objects == 3
    issue = next(
        i
        for i in report.issues
        if i.code == "downstream_importer_event_disconnected_objects"
    )
    assert issue.severity == "warning" and not issue.blocking
    assert issue.observed["importer_behavior_assessed"] is False
    assert "do not invent event links" in issue.message
    assert report.structural_validity.status == "checks_passed"
    assert report.structural.sqlite_import_contract_valid
    assert (
        report.mapping_completeness.metrics[
            "event_disconnected_objects_per_object_type"
        ]
        == counts.event_disconnected_objects_per_object_type
    )
    assert log.model_dump(mode="json") == before


def test_dangling_endpoints_do_not_inflate_valid_connectivity_counts(
    disconnected_log,
):
    log = disconnected_log["ocel_log"]
    log.event_object_relations.extend(
        [
            OCELEventObjectRelation(event_id="e", object_id="absent"),
        ]
    )
    log.object_object_relations.append(
        OCELObjectObjectRelation(object_id_1="b1", object_id_2="absent")
    )
    report = OCELQualityReporter().generate(**disconnected_log)
    assert report.counts.isolated_object_count == 4
    assert report.counts.o2o_relations_touching_event_disconnected_objects == 4
    assert report.structural.dangling_e2o_count == 1
    assert report.structural.dangling_o2o_count == 1
    assert report.structural_validity.status == "issues_detected"


def test_event_connected_log_has_no_new_warning(disconnected_log):
    log = disconnected_log["ocel_log"]
    log.event_object_relations.extend(
        OCELEventObjectRelation(event_id="e", object_id=identifier)
        for identifier in ["a2", "b1", "b2", "c1"]
    )
    report = OCELQualityReporter().generate(**disconnected_log)
    assert report.counts.event_disconnected_objects_per_object_type == {}
    assert report.counts.o2o_relations_touching_event_disconnected_objects == 0
    assert not any(
        i.code == "downstream_importer_event_disconnected_objects"
        for i in report.issues
    )


def test_legacy_count_payload_has_compatible_empty_diagnostic_defaults():
    counts = OCELCountMetrics.model_validate({"isolated_object_count": 5})
    assert counts.isolated_object_count == 5
    assert counts.event_disconnected_objects_per_object_type == {}
    assert counts.o2o_relations_touching_event_disconnected_objects == 0
    assert counts.o2o_relations_between_event_disconnected_objects == 0
