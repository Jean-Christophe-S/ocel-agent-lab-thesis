"""Dense relation graphs must not create million-token planning prompts."""

import json

from app.agents.base import _prompt_jsonable
from app.domain.models import ColumnInfo, ForeignKeyInfo, SchemaContext, TableInfo
from app.validation.schema_evidence import build_schema_evidence_catalog


def dense_catalog(size: int):
    tables = [
        TableInfo(
            name=f"t{i}",
            columns=[ColumnInfo(name="id", data_type="INTEGER", is_primary_key=True)],
            primary_key=["id"],
            row_count=2,
        )
        for i in range(size)
    ]
    keys = [
        ForeignKeyInfo(
            source_table=f"t{i}",
            source_columns=["id"],
            target_table=f"t{j}",
            target_columns=["id"],
        )
        for i in range(size)
        for j in range(i)
    ]
    return build_schema_evidence_catalog(
        SchemaContext(tables=tables, foreign_keys=keys)
    )


def test_large_catalog_prompt_retains_graph_and_original_validation_paths():
    catalog = dense_catalog(8)
    original = catalog.model_dump(mode="json")
    assert len(original["path_candidates"]) > 100
    result = _prompt_jsonable({"schema_evidence_catalog": catalog})[
        "schema_evidence_catalog"
    ]
    assert len(result["path_candidates"]) == len(original["path_candidates"])
    assert "ONE-BASED" in result["path_candidates_prompt_note"]
    for compact, full in zip(
        result["path_candidates"], original["path_candidates"], strict=True
    ):
        assert compact["evidence_id"] == full["evidence_id"]
        for index, step in zip(
            compact["cardinality_walk"], full["steps"], strict=True
        ):
            cardinality = result["cardinalities"][abs(index) - 1]
            assert cardinality["evidence_id"] == step["cardinality_evidence_id"]
            assert (index > 0) == (step["direction"] == "forward")
    for field in (
        "foreign_key_edges",
        "timestamp_evidence",
        "source_keys",
        "inferred_relations",
    ):
        assert result[field] == original[field]
    assert result["cardinalities"] == [
        {key: value for key, value in item.items() if key != "rationale"}
        for item in original["cardinalities"]
    ]
    assert catalog.model_dump(mode="json") == original
    assert len(json.dumps(result)) < len(json.dumps(original)) / 2


def test_small_catalog_keeps_paths_and_measurements_without_verbose_rationale():
    catalog = dense_catalog(3)
    original = catalog.model_dump(mode="json")
    compact = _prompt_jsonable(catalog)
    assert compact["path_candidates"] == original["path_candidates"]
    assert compact["cardinalities"] == [
        {key: value for key, value in item.items() if key != "rationale"}
        for item in original["cardinalities"]
    ]
    assert catalog.model_dump(mode="json") == original
