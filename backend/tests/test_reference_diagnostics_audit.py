"""Offline scores require explicit identity assumptions and never invent order."""

import sqlite3

import pytest
from experiments.evaluation.reference_diagnostics import compare_reference, read_facts

TIME = "2024-01-01T00:00:00Z"


def export(path, *, objects=None, events=None, e2o=None, o2o=None):
    objects = objects if objects is not None else [("o1", "items", 0)]
    events = events if events is not None else [("e1", "records", 0, TIME)]
    with sqlite3.connect(path) as connection:
        connection.executescript("""
            CREATE TABLE object_map_type(ocel_type TEXT, ocel_type_map TEXT);
            CREATE TABLE event_map_type(ocel_type TEXT, ocel_type_map TEXT);
            INSERT INTO object_map_type VALUES ('Object', 'Entity');
            INSERT INTO event_map_type VALUES ('Event', 'Event');
            CREATE TABLE object_Entity(ocel_id TEXT, source_table TEXT, source_pk TEXT);
            CREATE TABLE event_Event(ocel_id TEXT, source_table TEXT,
              source_record_id INTEGER, ocel_time TEXT);
            CREATE TABLE event_object(ocel_event_id TEXT, ocel_object_id TEXT,
              ocel_qualifier TEXT);
            CREATE TABLE object_object(ocel_source_id TEXT, ocel_target_id TEXT,
              ocel_qualifier TEXT);
        """)
        connection.executemany("INSERT INTO object_Entity VALUES (?, ?, ?)", objects)
        connection.executemany("INSERT INTO event_Event VALUES (?, ?, ?, ?)", events)
        connection.executemany("INSERT INTO event_object VALUES (?, ?, ?)", e2o or [])
        connection.executemany("INSERT INTO object_object VALUES (?, ?, ?)", o2o or [])
    return path


def test_global_id_alignment_is_explicit_and_object_prefixes_are_not_stripped(tmp_path):
    prediction = export(
        tmp_path / "prediction.sqlite", objects=[("Unit:123", None, None)]
    )
    reference = export(
        tmp_path / "reference.sqlite", objects=[("Unit:123", None, None)]
    )
    default = compare_reference(prediction, reference)
    assert default["components"]["objects"]["tp"] == 0
    assert default["components"]["objects"]["f1"] is None
    global_score = compare_reference(prediction, reference, global_object_ids=True)
    assert global_score["components"]["objects"]["f1"] == 1
    with sqlite3.connect(reference) as connection:
        connection.execute("UPDATE object_Entity SET ocel_id = 'Different:123'")
    assert (
        compare_reference(prediction, reference, global_object_ids=True)["components"][
            "objects"
        ]["tp"]
        == 0
    )


def test_numeric_zero_is_a_valid_record_key_but_table_namespaces_are_distinct(tmp_path):
    prediction = export(
        tmp_path / "prediction.sqlite", objects=[("o1", "first_table", 0)]
    )
    reference = export(
        tmp_path / "reference.sqlite", objects=[("o2", "second_table", 0)]
    )
    result = compare_reference(prediction, reference)
    assert result["components"]["events"]["f1"] == 1
    assert result["components"]["objects"]["tp"] == 0
    assert result["components"]["objects"]["alignment_complete"]


def test_global_primary_key_collisions_make_object_alignment_unavailable(tmp_path):
    path = export(tmp_path / "log.sqlite", objects=[("a:0", "a", 0), ("b:0", "b", 0)])
    result = compare_reference(path, path, global_object_ids=True)
    assert (
        result["prediction_inventory"]["alignment_audit"][
            "object_identity_collision_groups"
        ]
        == 1
    )
    assert result["components"]["objects"]["f1"] is None


def test_attribute_rows_do_not_make_object_identity_depend_on_first_row(tmp_path):
    prediction = export(
        tmp_path / "prediction.sqlite",
        objects=[
            ("predicted", None, None),
            ("predicted", "items", 1),
        ],
    )
    reference = export(
        tmp_path / "reference.sqlite", objects=[("expected", "items", 1)]
    )
    result = compare_reference(prediction, reference)
    assert result["components"]["objects"]["f1"] == 1
    assert result["components"]["objects"]["predicted"] == 1
    with sqlite3.connect(prediction) as connection:
        connection.execute(
            "INSERT INTO object_Entity VALUES ('predicted', 'items', '2')"
        )
    inconsistent = compare_reference(prediction, reference)
    assert inconsistent["components"]["objects"]["f1"] is None
    assert (
        inconsistent["prediction_inventory"]["alignment_audit"][
            "objects_with_inconsistent_provenance"
        ]
        == 1
    )


def test_matching_export_event_ids_without_provenance_do_not_receive_credit(tmp_path):
    prediction = export(
        tmp_path / "prediction.sqlite", events=[("same", None, None, TIME)]
    )
    reference = export(
        tmp_path / "reference.sqlite", events=[("same", None, None, TIME)]
    )
    result = compare_reference(prediction, reference)
    assert result["components"]["events"]["tp"] == 0
    assert result["components"]["events"]["f1"] is None
    assert (
        result["prediction_inventory"]["alignment_audit"][
            "events_without_source_provenance"
        ]
        == 1
    )


def test_endpoint_comparison_deduplicates_qualifiers_but_discloses_every_row(tmp_path):
    prediction = export(
        tmp_path / "prediction.sqlite",
        e2o=[
            ("e1", "o1", "subject"),
            ("e1", "o1", "context"),
            ("e1", "o1", "context"),
        ],
    )
    reference = export(tmp_path / "reference.sqlite", e2o=[("e1", "o1", "different")])
    result = compare_reference(prediction, reference)
    assert result["components"]["e2o"]["f1"] == 1
    assert result["components"]["e2o"]["predicted"] == 1
    audit = result["prediction_inventory"]["relation_audit"]["e2o"]
    assert audit["raw_qualified_rows"] == 3
    assert audit["unique_qualified_rows"] == 2
    assert audit["exact_duplicate_qualified_rows"] == 1
    assert "no activity, type, attribute, qualifier" in result["scope"]


def test_o2o_direction_is_preserved(tmp_path):
    objects = [("one", "items", 1), ("two", "items", 2)]
    prediction = export(
        tmp_path / "prediction.sqlite", objects=objects, o2o=[("one", "two", "related")]
    )
    reference = export(
        tmp_path / "reference.sqlite", objects=objects, o2o=[("two", "one", "related")]
    )
    assert compare_reference(prediction, reference)["components"]["o2o"]["tp"] == 0


def test_timestamps_are_not_ordered_and_timezone_offsets_are_normalized(tmp_path):
    prediction = export(
        tmp_path / "prediction.sqlite",
        events=[
            ("e1", "records", 1, TIME),
            ("e2", "records", 2, TIME),
        ],
    )
    reference = export(
        tmp_path / "reference.sqlite",
        events=[
            ("x2", "records", 2, "2024-01-01 01:00:00+01:00"),
            ("x1", "records", 1, "2024-01-01 01:00:00+01:00"),
        ],
    )
    result = compare_reference(prediction, reference)
    assert result["components"]["events"]["f1"] == 1
    assert (
        result["prediction_inventory"]["alignment_audit"]["events_sharing_timestamp"]
        == 2
    )
    assert result["prediction_inventory"]["ordering_assumption"].startswith("none")


def test_duplicate_events_are_penalized_even_when_they_have_the_same_provenance(
    tmp_path,
):
    prediction = export(
        tmp_path / "prediction.sqlite",
        events=[
            ("e1", "records", 1, TIME),
            ("e2", "records", 1, TIME),
        ],
        e2o=[("e1", "o1", "a"), ("e2", "o1", "a")],
    )
    reference = export(
        tmp_path / "reference.sqlite",
        events=[("x", "records", 1, TIME)],
        e2o=[("x", "o1", "a")],
    )
    result = compare_reference(prediction, reference)
    assert result["components"]["events"]["precision"] == 0.5
    assert result["components"]["e2o"]["precision"] == 0.5
    assert (
        result["prediction_inventory"]["relation_audit"]["e2o"]["unique_endpoint_pairs"]
        == 2
    )


@pytest.mark.parametrize("time", ["2024-01-01T00:00:00", "not a timestamp"])
def test_invalid_or_naive_timestamps_are_audited_without_timezone_assumptions(
    tmp_path, time
):
    path = export(tmp_path / "log.sqlite", events=[("e1", "records", 0, time)])
    _, inventory = read_facts(path)
    assert inventory["alignment_audit"]["events_with_invalid_or_naive_timestamps"] == 1
    assert compare_reference(path, path)["components"]["events"]["f1"] is None
