"""Only this identity validator skips attribute hydration; consumers stay strict."""

from collections import defaultdict

import pytest
from test_grounded_cohort_fanout import _execute, _fixture

from app.ocel.builder import (
    OCELBuilder,
    OCELConstructionError,
    intermediate_tables_from_sql_execution_results,
)
from app.ocel.exporters import OCEL2ExportError, OCELExporter
from app.validation import materialized_data as materialized
from app.validation.validators import ValidationPipeline


def legacy_rows(results):
    # Explicit pre-change data loader, not an import of an old production file.
    rows = defaultdict(list)
    for result in results:
        if not result.success or result.intermediate_table_name is None:
            continue
        rows[result.intermediate_table_name].extend(
            result.materialized_rows or result.preview_rows
        )
    return rows


class PoisonAttribute:
    """A streamed/lazy payload must not be touched by identity-only validation."""

    def __init__(self, result):
        self.result = result
        self.reads = 0

    def __getattr__(self, name):
        if name in {"materialized_rows", "preview_rows"}:
            self.reads += 1
            raise AssertionError(
                "attribute row hydration forbidden in identity validator"
            )
        if name == "row_count":
            return 2_800_000  # Logical streamed size, without allocating rows.
        return getattr(self.result, name)


def data():
    schema, blueprint = _fixture()
    generated, results = _execute(schema, blueprint)
    event = next(
        r for r in results if r.intermediate_table_name == "events"
    ).materialized_rows[0]
    obj = next(
        r for r in results if r.intermediate_table_name == "objects"
    ).materialized_rows[0]
    for result in results:
        if result.intermediate_table_name == "event_attributes":
            result.materialized_rows = [
                {
                    "event_id": event["event_id"],
                    "attribute_name": "label",
                    "attribute_value": "original event value",
                }
            ]
            result.row_count = 1
        elif result.intermediate_table_name == "object_attributes":
            result.materialized_rows = [
                {
                    "object_id": obj["object_id"],
                    "object_type": obj["object_type"],
                    "attribute_name": "label",
                    "attribute_value": "original object value",
                    "temporal_kind": "static",
                    "source_evidence": "[]",
                }
            ]
            result.row_count = 1
    return schema, blueprint, generated, results


def serialized(issues):
    return [i.model_dump(mode="json") for i in issues]


@pytest.mark.parametrize(
    "damage",
    [None, "timestamp", "dangling", "duplicate_object", "empty_e2o", "null_event"],
)
def test_all_materialized_findings_equal_without_reading_lazy_attribute_rows(
    monkeypatch, damage
):
    schema, blueprint, generated, results = data()
    by_table = {r.intermediate_table_name: r for r in results}
    if damage == "timestamp":
        by_table["events"].materialized_rows[0]["timestamp"] = "not a timestamp"
    elif damage == "dangling":
        by_table["event_object_relations"].materialized_rows[0]["object_id"] = "missing"
    elif damage == "duplicate_object":
        by_table["objects"].materialized_rows.append(
            dict(by_table["objects"].materialized_rows[0])
        )
    elif damage == "empty_e2o":
        by_table["event_object_relations"].materialized_rows = []
        by_table["event_object_relations"].preview_rows = []
        by_table["event_object_relations"].row_count = 0
    elif damage == "null_event":
        by_table["events"].materialized_rows[0]["event_id"] = None
    with monkeypatch.context() as reference:
        reference.setattr(materialized, "_rows_by_table", legacy_rows)
        expected = serialized(
            materialized.MaterializedDataValidator().validate(
                schema, blueprint, generated, results
            )
        )
    poisoned = [
        PoisonAttribute(r)
        if r.intermediate_table_name in {"event_attributes", "object_attributes"}
        else r
        for r in results
    ]
    actual = serialized(
        materialized.MaterializedDataValidator().validate(
            schema, blueprint, generated, poisoned
        )
    )
    assert actual == expected and expected
    assert all(r.reads == 0 for r in poisoned if isinstance(r, PoisonAttribute))


def test_attribute_metadata_audits_still_report_without_hydration(monkeypatch):
    schema, blueprint, generated, results = data()
    attributes = next(
        r for r in results if r.intermediate_table_name == "object_attributes"
    )
    attributes.diagnostics["row_accounting"] = [
        {
            "object_type": "Entity",
            "reference_source": "example.ids",
            "invalid_reference_rows": 1,
        }
    ]
    with monkeypatch.context() as reference:
        reference.setattr(materialized, "_rows_by_table", legacy_rows)
        expected = serialized(
            materialized.MaterializedDataValidator().validate(
                schema, blueprint, generated, results
            )
        )
    poisoned = [
        PoisonAttribute(r)
        if r.intermediate_table_name in {"event_attributes", "object_attributes"}
        else r
        for r in results
    ]
    actual = serialized(
        materialized.MaterializedDataValidator().validate(
            schema, blueprint, generated, poisoned
        )
    )
    assert actual == expected
    assert any(i["code"] == "invalid_json_reference_source" for i in actual)
    assert all(r.reads == 0 for r in poisoned if isinstance(r, PoisonAttribute))


def test_sql_failure_on_attribute_table_still_reported_by_ordinary_pipeline():
    schema, blueprint, generated, results = data()
    failed = next(r for r in results if r.intermediate_table_name == "event_attributes")
    failed.success = False
    failed.error_message = "attribute query failed"
    report = ValidationPipeline().validate(schema, blueprint, generated, results)
    assert any(
        i.blocking and i.location == "event_attributes" for i in report.all_issues
    )


def test_builder_still_reads_attribute_payloads_after_identity_validator():
    schema, blueprint, generated, results = data()
    poisoned = [
        PoisonAttribute(r)
        if r.intermediate_table_name in {"event_attributes", "object_attributes"}
        else r
        for r in results
    ]
    materialized.MaterializedDataValidator().validate(
        schema, blueprint, generated, poisoned
    )
    with pytest.raises(AssertionError, match="attribute row hydration"):
        OCELBuilder().build_from_sql_execution_results(poisoned)


def test_legacy_loader_would_touch_poisoned_rows_new_loader_does_not():
    _, _, _, results = data()
    poisoned = [
        PoisonAttribute(r)
        for r in results
        if r.intermediate_table_name in {"event_attributes", "object_attributes"}
    ]
    assert all(r.row_count == 2_800_000 for r in poisoned)
    materialized._rows_by_table(poisoned)
    assert all(r.reads == 0 for r in poisoned)
    with pytest.raises(AssertionError, match="attribute row hydration"):
        legacy_rows(poisoned)
    assert sum(r.reads for r in poisoned) == 1


def test_conflicting_attribute_values_still_rejected_by_builder_and_export(tmp_path):
    schema, blueprint, generated, results = data()
    attributes = next(
        r for r in results if r.intermediate_table_name == "object_attributes"
    )
    attributes.materialized_rows.append(
        {**attributes.materialized_rows[0], "attribute_value": "conflict"}
    )
    materialized.MaterializedDataValidator().validate(
        schema, blueprint, generated, results
    )
    tables = intermediate_tables_from_sql_execution_results(results)
    with pytest.raises(OCELConstructionError, match="Conflicting object attribute"):
        OCELBuilder().build(tables)
    with pytest.raises(OCEL2ExportError, match="Conflicting object attribute"):
        OCELExporter().export_ocel2_sqlite(tables, tmp_path / "invalid.sqlite")


def test_valid_attributes_preserved_through_builder_and_export(tmp_path):
    schema, blueprint, generated, results = data()
    before = [r.model_dump(mode="json") for r in results]
    materialized.MaterializedDataValidator().validate(
        schema, blueprint, generated, results
    )
    assert [r.model_dump(mode="json") for r in results] == before
    tables = intermediate_tables_from_sql_execution_results(results)
    log = OCELBuilder().build(tables)
    assert any(e.attributes.get("label") == "original event value" for e in log.events)
    assert any(
        o.attributes.get("label") == "original object value" for o in log.objects
    )
    path = tmp_path / "valid.sqlite"
    OCELExporter().export_ocel2_sqlite(tables, path)
    assert path.is_file()
