"""Database-only evaluation excludes curated hints without changing the product."""

import sqlite3

import pytest
import yaml
from experiments.evaluation.source_context import (
    SourceOnlyEvaluationDatasetManager,
    documentation_policy,
)

from app.datasets.manager import DatasetManager


def test_inspection_uses_database_evidence_without_curated_semantics(tmp_path):
    folder = tmp_path / "example"
    folder.mkdir()
    with sqlite3.connect(folder / "source.sqlite") as database:
        database.executescript(
            "CREATE TABLE entity(id TEXT PRIMARY KEY, day TEXT, seconds INTEGER);"
            "INSERT INTO entity VALUES('E1','20261021',3600);"
        )
    metadata = {
        "id": "example", "name": "CURATED_DOMAIN_NAME",
        "description": "CURATED_DOMAIN_DESCRIPTION", "database": "source.sqlite",
        "tags": ["CURATED_DOMAIN_TAG"],
        "ground_truth": {"notes": "ORACLE_SENTINEL"},
        "tables": {"entity": {
            "description": "CURATED_TABLE_MEANING",
            "columns": {"day": "CURATED_COLUMN_MEANING"},
            "calendar_compositions": [{
                "date_column": "day", "time_column": "seconds",
                "date_format": "%Y%m%d", "time_unit": "integer_seconds_since_midnight",
                "source_reference": "extra.md", "source_sha256": "sha256:" + "0" * 64,
                "source_section": "CURATED_CLOCK_MEANING",
            }],
        }},
    }
    (folder / "dataset.yaml").write_text(yaml.safe_dump(metadata), encoding="utf-8")
    manager = SourceOnlyEvaluationDatasetManager(datasets_root=tmp_path)
    schema = manager.inspect_schema_discovery("example", sample_limit=3)
    inspected = schema.model_dump_json()
    assert "CURATED_" not in inspected and "ORACLE_SENTINEL" not in inspected
    assert not schema.metadata["declared_calendar_compositions"]
    assert not schema.metadata["declared_time_contracts"]
    table = schema.get_table("entity")
    assert table.primary_key == ["id"]
    assert table.sample_rows[0]["seconds"] == 3600
    assert manager.load_metadata("example").ground_truth is None
    # Filtering is evaluation-local; original product registration is unchanged.
    original = DatasetManager(datasets_root=tmp_path).load_metadata("example")
    assert original.tables["entity"].calendar_compositions
    assert original.name == "CURATED_DOMAIN_NAME"


@pytest.mark.parametrize("policy", [None, "", "automatic", True])
def test_unknown_documentation_policy_fails_closed(policy):
    protocol = {"common_conditions": {"initial_context": {
        "source_documentation_policy": policy,
    }}}
    with pytest.raises(ValueError, match="explicit supported"):
        documentation_policy(protocol)
