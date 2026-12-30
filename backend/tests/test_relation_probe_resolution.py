import pytest

from app.datasets.manager import DatasetManager
from app.evidence.models import EvidenceNeed, EvidencePolicy
from app.evidence.probes import DeterministicProbeCompiler
from app.evidence.profiling import EvidenceProfiler, EvidenceProfilingError
from app.validation.schema_evidence import build_schema_evidence_catalog


def test_explicit_direct_path_supplies_missing_probe_keys_without_guessing():
    schema = DatasetManager().inspect_schema("mock_order_to_cash")
    catalog = build_schema_evidence_catalog(schema)
    path = next(p for p in catalog.path_candidates if p.path_length == 1)
    need = EvidenceNeed(
        need_id="coverage",
        stage="agent_3",
        question="How many keys match?",
        question_type="relation_coverage",
        tables=[path.source_table, path.target_table],
        columns={},
        join_path_candidate_ids=[path.evidence_id],
        requesting_component="relation",
        decision_to_support="Include the supported relation",
        rationale="Verify the offered direct relation",
        expected_result_shape="relation_metrics",
    )
    kwargs = dict(
        need=need,
        run_id="test",
        dataset_id="mock_order_to_cash",
        dataset_hash="sha256:" + "a" * 64,
        policy=EvidencePolicy(),
        catalog=catalog,
    )
    plan = EvidenceProfiler().plan_tier2(**kwargs)
    request = plan.requests[0]
    assert all(request.columns.get(t) for t in need.tables)
    assert request.columns == plan.relevant_columns
    query = DeterministicProbeCompiler().compile(request, schema, kwargs["policy"])
    assert query.columns == request.columns
    assert need.columns == {}
    need.join_path_candidate_ids = ["unavailable"]
    with pytest.raises(EvidenceProfilingError, match="unambiguous"):
        EvidenceProfiler().plan_tier2(**kwargs)
