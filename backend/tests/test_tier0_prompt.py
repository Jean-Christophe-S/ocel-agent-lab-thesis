from app.agents.base import _prompt_jsonable
from app.agents.context import scoped_payload
from app.datasets.manager import DatasetManager
from app.validation.schema_evidence import build_schema_evidence_catalog


def test_tier0_schema_without_samples_builds_prompt_without_mutating_source():
    schema = DatasetManager().inspect_schema_tier0("mock_order_to_cash")
    assert any(table.sample_rows is None for table in schema.tables)
    before = schema.model_dump(mode="json")
    result = scoped_payload(
        {
            "schema_context": schema,
            "schema_evidence_catalog": build_schema_evidence_catalog(schema),
        },
        "agent_1_candidate_processes",
    )
    prompt = _prompt_jsonable(result)
    assert all(
        table["sample_rows"] == [] for table in prompt["schema_context"]["tables"]
    )
    assert schema.model_dump(mode="json") == before
