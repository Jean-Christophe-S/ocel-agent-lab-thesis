"""Native metadata handoff, without the published database or network access."""

import hashlib
import json
import sqlite3
from pathlib import Path

import pytest
import yaml

from app.agents.context import scoped_payload
from app.datasets.manager import DatasetManager
from app.domain.models import EventMapping
from app.validation import build_schema_evidence_catalog
from app.validation.grounded_patches import declared_time_correction
from app.validation.timestamps import normalize_timestamp

FIXTURES = Path(__file__).resolve().parent / "fixtures"
DOCUMENTED_CLOCKS = {
    "runs.start_time",
    "runs.end_time",
    "runs.deleted_time",
    "experiments.creation_time",
    "experiments.last_update_time",
    "metrics.timestamp",
    "latest_metrics.timestamp",
    "logged_models.creation_timestamp_ms",
    "logged_models.last_updated_timestamp_ms",
    "logged_model_metrics.metric_timestamp_ms",
}


def _native_registration(tmp_path, *, raw_context=False):
    registration = tmp_path / "datasets" / "mlflow_public"
    registration.mkdir(parents=True)
    metadata = yaml.safe_load(
        (FIXTURES / "mlflow_clocks.yaml").read_text("utf-8")
    )
    if raw_context:
        # The earlier/raw context declared only runs. Keep that control explicit.
        metadata["tables"] = {"runs": metadata["tables"]["runs"]}
    (registration / "dataset.yaml").write_text(
        yaml.safe_dump(metadata), encoding="utf-8"
    )
    source = registration / "source.sqlite"
    with sqlite3.connect(source) as connection:
        connection.executescript(
            """
            CREATE TABLE runs(run_uuid TEXT PRIMARY KEY, start_time BIGINT,
                end_time BIGINT, deleted_time BIGINT);
            CREATE TABLE experiments(experiment_id INTEGER PRIMARY KEY,
                creation_time BIGINT, last_update_time BIGINT);
            CREATE TABLE metrics(key TEXT PRIMARY KEY, timestamp BIGINT);
            CREATE TABLE latest_metrics(key TEXT PRIMARY KEY, timestamp BIGINT);
            CREATE TABLE logged_models(model_id TEXT PRIMARY KEY,
                creation_timestamp_ms BIGINT, last_updated_timestamp_ms BIGINT);
            CREATE TABLE logged_model_metrics(model_id TEXT PRIMARY KEY,
                metric_timestamp_ms BIGINT);
            CREATE TABLE ambient(observed_timestamp_ms BIGINT);
            INSERT INTO metrics VALUES ('loss', 1700000000123);
            INSERT INTO ambient VALUES (1700000000123);
            """
        )
    return DatasetManager(tmp_path / "datasets"), source


@pytest.mark.parametrize("inspection", ["inspect_schema", "inspect_schema_tier0"])
def test_documented_actual_columns_reach_prompt_without_mutating_source(
    tmp_path, inspection
):
    manager, source = _native_registration(tmp_path)
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    schema = getattr(manager, inspection)("mlflow_public")
    contracts = schema.metadata["declared_time_contracts"]
    assert set(contracts) == DOCUMENTED_CLOCKS
    assert all(
        contract["encoding"] == "epoch_milliseconds"
        and contract["timezone"] == "UTC"
        and contract["invalid_policy"] == "reject"
        for contract in contracts.values()
    )
    for reference in contracts:
        table, column = reference.split(".")
        assert column in schema.column_names(table)
    prompt = scoped_payload(
        {
            "schema_context": schema,
            "schema_evidence_catalog": build_schema_evidence_catalog(schema),
        },
        "agent_3_blueprint",
    )
    assert prompt["schema_context"]["metadata"]["declared_time_contracts"] == contracts
    # Similar-looking numeric fields never inherit another table's declaration.
    assert "ambient.observed_timestamp_ms" not in contracts
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before


def test_documented_units_enable_existing_correction_raw_context_does_not(tmp_path):
    documented, _ = _native_registration(tmp_path / "documented")
    raw, _ = _native_registration(tmp_path / "raw", raw_context=True)
    event = EventMapping(
        event_type="Metric observed",
        activity_label="Metric observed",
        source_table="metrics",
        event_id_expression="metrics.key",
        timestamp_expression="metrics.timestamp",
    )
    original = event.model_dump(mode="json")
    assert (
        declared_time_correction(raw.inspect_schema_tier0("mlflow_public"), event)
        is None
    )
    patch = declared_time_correction(
        documented.inspect_schema_tier0("mlflow_public"), event
    )
    assert patch is not None
    assert patch.evidence_ids == ["source-time:metrics.timestamp"]
    assert set(patch.changes) == {"timestamp_expression", "time_contract"}
    assert event.model_dump(mode="json") == original
    contract_json = json.dumps(patch.changes["time_contract"])
    assert (
        normalize_timestamp(1700000000123, contract_json)
        == "2023-11-14T22:13:20.123000Z"
    )
    assert normalize_timestamp("bad", contract_json) is None

    unknown = event.model_copy(
        update={
            "source_table": "ambient",
            "event_id_expression": "ambient.observed_timestamp_ms",
            "timestamp_expression": "ambient.observed_timestamp_ms",
        }
    )
    assert declared_time_correction(
        documented.inspect_schema_tier0("mlflow_public"), unknown
    ) is None
