import hashlib
import json
import sqlite3

import pytest

from app.datasets.manager import DatasetManager
from app.evidence.budget import EvidenceBudgetTracker
from app.evidence.models import (
    EvidenceAccessScope,
    EvidenceNeed,
    EvidencePolicy,
    EvidenceRequest,
)
from app.evidence.probes import DeterministicProbeCompiler, EvidenceProbeCompilerError
from app.evidence.profiling import EvidenceProfiler
from app.evidence.service import EvidenceProbeService
from app.evidence.signatures import evidence_request_signature
from app.evidence.sql_sandbox import EvidenceSecurityError, EvidenceSQLSandbox
from app.evidence.store import EvidenceStore
from app.validation.json_references import describe_json

FOCUS = {
    "array_path": "$",
    "left_value_prefix": "ALPHA-",
    "right_value_prefix": "BETA-",
}


@pytest.fixture
def fixture(tmp_path):
    directory = tmp_path / "datasets" / "novel"
    directory.mkdir(parents=True)
    (directory / "dataset.yaml").write_text(
        "id: novel\nname: test\ndescription: test\n"
        "database: source.sqlite\nsource_type: sqlite\n"
    )
    path = directory / "source.sqlite"
    with sqlite3.connect(path) as db:
        db.execute(
            "CREATE TABLE observations(id INTEGER PRIMARY KEY, "
            "payload TEXT, api_token TEXT)"
        )
        values = [["ALPHA-1", "BETA-1"]] * 3 + [
            ["ALPHA-1", "BETA-2"],
            ["ALPHA-2", "BETA-2"],
            ["ALPHA-3", "BETA-3", "BETA-4"],
            ["ALPHA-4"],
            {"other": ["ALPHA-9", "BETA-9"]},
            ["ALPHA-category", "BETA-5"],
        ]
        db.executemany(
            "INSERT INTO observations(payload) VALUES (?)",
            [(json.dumps(v),) for v in values],
        )
        db.execute("INSERT INTO observations(payload) VALUES (?)", ('["ALPHA-broken',))
    manager = DatasetManager(tmp_path / "datasets")
    schema = manager.inspect_schema_tier0("novel")
    schema.get_table("observations").metadata["json_structure_profiles"] = [
        dict(
            column="payload",
            evidence_id="json:observations:payload",
            **describe_json([json.dumps(["ALPHA-1", "BETA-1"])]),
        )
    ]
    policy = EvidencePolicy(
        enabled=True, adaptive_evidence_enabled=True, cache_enabled=True
    )
    service = EvidenceProbeService(
        datasets=manager,
        sandbox=EvidenceSQLSandbox([tmp_path / "datasets"]),
        store=EvidenceStore(tmp_path / "cache"),
    )
    return schema, policy, service, path, tmp_path


def request(fixture, focus=FOCUS, *, limit=None, column="payload"):
    _, _, _, path, _ = fixture
    parameters = {"reference_pair_focus": focus}
    if limit is not None:
        parameters["limit"] = limit
    return EvidenceRequest(
        request_id="pair-request",
        need_id="pair-need",
        run_id="run",
        stage="agent_3",
        dataset_id="novel",
        dataset_hash="sha256:" + hashlib.sha256(path.read_bytes()).hexdigest(),
        policy_version="1.0",
        probe_version="1.0",
        probe_type="value_cooccurrence",
        tier=2,
        tables=["observations"],
        columns={"observations": [column]},
        parameters=parameters,
        expected_result_shape="relation_metrics",
        access_scope=EvidenceAccessScope(run_id="run"),
    )


def execute(fixture, req):
    schema, policy, service, _, tmp = fixture
    return service.execute(
        req,
        schema=schema,
        policy=policy,
        budget=EvidenceBudgetTracker(policy),
        run_directory=tmp / "run",
    )


def test_native_pair_probe_preserves_path_multiplicity_fd_and_uncertainty(fixture):
    schema, _, _, path, _ = fixture
    before = path.read_bytes()
    metrics = execute(fixture, request(fixture)).summary.metrics
    assert metrics["exact_one_per_family_source_rows"] == 5
    assert metrics["distinct_exact_pairs_in_bounded_result"] == 3
    assert metrics["left_to_right_violating_ids_in_bounded_result"] == 1
    assert metrics["right_to_left_violating_ids_in_bounded_result"] == 1
    assert metrics["left_to_right_violation_source_rows_in_bounded_result"] == 4
    assert metrics["right_to_left_violation_source_rows_in_bounded_result"] == 2
    assert metrics["ambiguous_endpoint_source_rows"] == 1
    assert metrics["wrong_path_or_non_array_cells"] == 1
    assert metrics["invalid_json_cells"] == 1
    assert metrics["complete_source_profile"] is False
    assert metrics["persistent_relationship_proven"] is False
    assert metrics["business_meaning"] == "unverified"
    assert (
        schema.get_table("observations").metadata["json_pair_dependency_profiles"][0][
            "reference_pair_focus"
        ]
        == FOCUS
    )
    assert path.read_bytes() == before


def test_bounded_query_limit_is_not_global_fd_or_absence_proof(fixture):
    metrics = execute(fixture, request(fixture, limit=1)).summary.metrics
    assert metrics["cells_returned"] == 1
    assert metrics["source_non_null_rows"] == 10
    assert metrics["source_distinct_non_null_cells"] == 8
    assert metrics["left_to_right_violating_ids_in_bounded_result"] == 0
    assert metrics["complete_source_profile"] is False
    assert metrics["complete_unambiguous_pair_profile"] is False


def test_complete_small_profile_and_duplicate_array_ids_are_not_extra_endpoints(
    fixture,
):
    _, _, _, path, _ = fixture
    with sqlite3.connect(path) as db:
        db.execute("DELETE FROM observations")
        db.execute(
            "INSERT INTO observations(payload) VALUES (?)",
            (json.dumps(["ALPHA-1", "ALPHA-1", "BETA-1"]),),
        )
    metrics = execute(fixture, request(fixture)).summary.metrics
    assert metrics["distinct_exact_pairs_in_bounded_result"] == 1
    assert metrics["ambiguous_endpoint_source_rows"] == 0
    assert metrics["complete_source_profile"] is True
    assert metrics["persistent_relationship_proven"] is False


@pytest.mark.parametrize(
    "focus",
    [
        {**FOCUS, "array_path": "$.other"},
        {**FOCUS, "array_path": "$.secret"},
        {**FOCUS, "array_path": "$[*]"},
        {**FOCUS, "left_value_prefix": "UNSEEN-"},
        {**FOCUS, "left_value_prefix": "ALPHA-%"},
        {**FOCUS, "right_value_prefix": "ALPHA-"},
        {**FOCUS, "left_value_prefix": "A-' OR 1=1--"},
        {**FOCUS, "sql": "SELECT *"},
    ],
)
def test_unsafe_unobserved_pair_focus_rejected_before_database(fixture, focus):
    schema, policy, service, _, tmp = fixture
    budget = EvidenceBudgetTracker(policy)
    with pytest.raises(EvidenceProbeCompilerError):
        service.execute(
            request(fixture, focus),
            schema=schema,
            policy=policy,
            budget=budget,
            run_directory=tmp / "run",
        )
    assert budget.snapshot().consumed.queries == 0


def test_pair_query_cannot_replace_counts_read_sensitive_data_or_add_free_sql(fixture):
    schema, policy, service, _, _ = fixture
    query = DeterministicProbeCompiler().compile(request(fixture), schema, policy)
    service.sandbox.validate(query, policy)
    with pytest.raises(EvidenceSecurityError):
        service.sandbox.validate(
            query.model_copy(
                update={"sql": query.sql.replace("COUNT(*)", "MAX(payload)")}
            ),
            policy,
        )
    with pytest.raises(EvidenceSecurityError):
        service.sandbox.validate(
            query.model_copy(update={"reference_pair_focus": None}), policy
        )
    profiles = schema.get_table("observations").metadata["json_structure_profiles"]
    profiles.append({**profiles[0], "column": "api_token"})
    with pytest.raises(EvidenceProbeCompilerError, match="Sensitive"):
        DeterministicProbeCompiler().compile(
            request(fixture, column="api_token"), schema, policy
        )


def test_pair_request_cache_signature_and_typed_need_planning(fixture):
    schema, policy, service, _, tmp = fixture
    need = EvidenceNeed(
        need_id="pair",
        stage="agent_3",
        requesting_component="test",
        question_type="value_cooccurrence",
        question="Observe exact associations",
        rationale="test",
        decision_to_support="test",
        tables=["observations"],
        columns={"observations": ["payload"]},
        reference_pair_focus=FOCUS,
        expected_result_shape="relation_metrics",
    )
    req = (
        EvidenceProfiler()
        .plan_tier2(
            need=need,
            run_id="run",
            dataset_id="novel",
            dataset_hash=request(fixture).dataset_hash,
            policy=policy,
        )
        .requests[0]
    )
    assert req.parameters["reference_pair_focus"] == FOCUS
    reverse = request(
        fixture, {**FOCUS, "left_value_prefix": "BETA-", "right_value_prefix": "ALPHA-"}
    )
    assert evidence_request_signature(req) != evidence_request_signature(reverse)
    budget = EvidenceBudgetTracker(policy)
    first = service.execute(
        req, schema=schema, policy=policy, budget=budget, run_directory=tmp / "run"
    )
    second = service.execute(
        req, schema=schema, policy=policy, budget=budget, run_directory=tmp / "run"
    )
    assert first.summary == second.summary
    assert second.execution.status == "cache_hit"
    assert budget.snapshot().consumed.queries == 1


def test_wrong_probe_cannot_use_pair_focus():
    with pytest.raises(ValueError, match="single-column value cooccurrence"):
        EvidenceNeed(
            need_id="x",
            stage="agent_3",
            requesting_component="test",
            question_type="json_profile",
            question="test",
            rationale="test",
            decision_to_support="test",
            tables=["x"],
            columns={"x": ["y"]},
            reference_pair_focus=FOCUS,
            expected_result_shape="distribution",
        )


def test_oversized_arrays_and_cells_never_receive_partial_pair_credit(fixture):
    _, _, _, path, _ = fixture
    with sqlite3.connect(path) as db:
        db.execute("DELETE FROM observations")
        values = [
            ["ALPHA-1", "BETA-1"] + ["noise"] * 99,
            {"padding": "x" * 17_000, "refs": ["ALPHA-2", "BETA-2"]},
        ]
        db.executemany(
            "INSERT INTO observations(payload) VALUES (?)",
            [(json.dumps(v),) for v in values],
        )
    metrics = execute(fixture, request(fixture)).summary.metrics
    assert metrics["distinct_exact_pairs_in_bounded_result"] == 0
    assert metrics["over_element_limit_cells"] == 1
    assert metrics["oversized_or_non_text_cells"] == 1
    assert metrics["interpretation_limits_reached"] is True
    assert metrics["complete_source_profile"] is False


def test_verified_merge_cannot_mutate_shallow_copied_original_schema(fixture):
    schema, policy, service, _, tmp = fixture
    original_tables = list(schema.tables)
    before = json.dumps(original_tables[0].metadata, sort_keys=True)
    copied = schema.model_copy(update={"metadata": dict(schema.metadata)})
    service.execute(
        request(fixture),
        schema=copied,
        policy=policy,
        budget=EvidenceBudgetTracker(policy),
        run_directory=tmp / "run",
    )
    assert json.dumps(original_tables[0].metadata, sort_keys=True) == before
    assert "json_pair_dependency_profiles" in copied.get_table("observations").metadata


def test_request_cannot_smuggle_sql_or_override_the_typed_pair_focus(fixture):
    schema, policy, service, _, tmp = fixture
    req = request(fixture)
    req.parameters["sql"] = "SELECT api_token FROM observations"
    budget = EvidenceBudgetTracker(policy)
    with pytest.raises(EvidenceProbeCompilerError):
        service.execute(
            req,
            schema=schema,
            policy=policy,
            budget=budget,
            run_directory=tmp / "run",
        )
    assert budget.snapshot().consumed.queries == 0
