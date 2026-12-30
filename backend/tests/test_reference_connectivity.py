from app.domain.models import (
    ColumnInfo,
    ProcessCandidate,
    ProcessCandidateList,
    SchemaContext,
    TableInfo,
)
from app.validation.candidate_coverage import (
    CandidateCoverageValidator,
    _tables_are_connected,
)
from app.validation.candidate_repair import _tables_are_connected as repair_connected
from app.validation.reference_connectivity import observed_reference_edges


def schema(rows):
    return SchemaContext(
        tables=[
            TableInfo(
                name=name,
                columns=[ColumnInfo(name=key, data_type="TEXT") for key in data[0]],
                sample_rows=data,
                row_count=len(data),
            )
            for name, data in rows.items()
        ]
    )


def test_exact_json_identifiers_connect_opaque_tables_and_scalar_bridge():
    source = schema(
        {
            "t1": [{"x": '["Unit-1","Unit-2"]'}],
            "t2": [{"y": '{"r":["Unit-2","Unit-1","Unit-3"]}'}],
            "t3": [{"z": "Unit-1"}, {"z": "Unit-2"}],
        }
    )
    assert _tables_are_connected(source, {"t1", "t2", "t3"})
    assert repair_connected(source, {"t1", "t2", "t3"})
    assert all(
        e["complete_join_coverage"] is False for e in observed_reference_edges(source)
    )


def test_same_prefix_without_same_ids_does_not_connect():
    source = schema(
        {"t1": [{"x": '["Unit-1","Unit-2"]'}], "t2": [{"x": '["Unit-3","Unit-4"]'}]}
    )
    assert not _tables_are_connected(source, {"t1", "t2"})


def test_categories_dates_and_single_id_cannot_bridge_unrelated_tables():
    source = schema(
        {
            "t1": [{"x": '["UTC","2024-01-01","Unit-1"]'}],
            "t2": [{"x": '["UTC","2024-01-01","Unit-1"]'}],
        }
    )
    assert not observed_reference_edges(source)


def test_empty_context_table_cannot_bridge_populated_sources():
    source = schema(
        {"t1": [{"x": '["Unit-1","Unit-2"]'}], "t2": [{"x": '["Other-1","Other-2"]'}]}
    )
    source.tables.append(TableInfo(name="t3", columns=[], row_count=0))
    assert not _tables_are_connected(source, {"t1", "t2", "t3"})


def test_secrets_do_not_supply_reference_connections():
    source = schema(
        {
            "t1": [{"password": '["Unit-1","Unit-2"]'}],
            "t2": [{"token": '["Unit-1","Unit-2"]'}],
        }
    )
    assert not observed_reference_edges(source)


def test_observed_metadata_samples_are_reused_without_database_access():
    source = schema({"t1": [{"x": "unhelpful"}], "t2": [{"x": "unhelpful"}]})
    for table in source.tables:
        table.metadata["json_structure_profiles"] = [
            {"reference_identity_samples": ["Obj-1", "Obj-2"]}
        ]
    assert _tables_are_connected(source, {"t1", "t2"})


def test_one_exact_declared_key_reference_can_extend_observed_scope():
    source = schema({"t1": [{"x": '["Unit-1","Unit-2"]'}], "t2": [{"key": "Unit-1"}]})
    assert not observed_reference_edges(source)
    source.get_table("t2").primary_key = ["key"]
    assert (
        observed_reference_edges(source)[0]["relation_basis"]
        == "observed_key_reference"
    )
    assert _tables_are_connected(source, {"t1", "t2"})


def test_reference_connectivity_survives_typed_coverage_report_and_roundtrip():
    source = schema(
        {"t1": [{"x": '["Unit-1","Unit-2"]'}], "t2": [{"y": '["Unit-2","Unit-1"]'}]}
    )
    candidate = ProcessCandidate(
        name="Observed scope",
        description="Test",
        relevant_tables=["t1", "t2"],
        main_object_types=["Unit"],
        possible_event_types=[],
        confidence=0.8,
    )
    report = CandidateCoverageValidator().validate(
        source, ProcessCandidateList(candidates=[candidate])
    )
    assert report.entries[0].connectivity_basis == "observed_shared_references"
    assert report.entries[0].relevant_tables_connected
    assert not any(
        i.code == "candidate_relevant_tables_disconnected" for i in report.issues
    )
    assert type(report).model_validate_json(report.model_dump_json()) == report
