"""Scalar joined context remains bounded observation, never identity proof."""

import sqlite3
from types import SimpleNamespace

import pytest
from pydantic import ValidationError
from test_evidence_probes import (  # noqa: F401
    _hash,
    _policy,
    _request,
    evidence_dataset,
)

from app.domain.models import ProcessCandidate, ProcessSelection
from app.evidence.budget import EvidenceBudgetTracker
from app.evidence.models import (
    EvidenceNeed,
    EvidenceQuestionType,
    EvidenceRequest,
    EvidenceResultShape,
    validate_inference_evidence_needs,
)
from app.evidence.probes import DeterministicProbeCompiler, EvidenceProbeCompilerError
from app.evidence.profiling import EvidenceProfiler
from app.evidence.registry import trusted_probe_ids
from app.evidence.service import EvidenceProbeService
from app.evidence.signatures import evidence_request_signature, stable_signature
from app.evidence.sql_sandbox import EvidenceSecurityError, EvidenceSQLSandbox
from app.evidence.store import EvidenceStore
from app.evidence.summaries import DeterministicProbeSummarizer


@pytest.fixture
def paired_source(evidence_dataset):  # noqa: F811
    manager, external, source = evidence_dataset
    with sqlite3.connect(source) as connection:
        connection.executescript("""
            CREATE TABLE a(tx TEXT, part INTEGER, row_key INTEGER, tick INTEGER);
            CREATE TABLE b(ref TEXT, segment INTEGER, calendar TEXT);
            INSERT INTO a VALUES ('X',1,101,1700000000), ('X',2,102,1700000060),
                ('Y',1,103,1700000120), (NULL,1,104,1700000180);
            INSERT INTO b VALUES ('X',1,'2023-11-14T22:13:20Z'),
                ('X',2,'2023-11-14T22:14:20Z'),
                ('Y',1,'2023-11-14T22:15:20Z'),
                ('Z',1,'2023-11-14T22:16:20Z');
        """)
    schema = manager.inspect_schema_tier0("forgeflow")
    payload = _request(
        EvidenceQuestionType.DOCUMENT_FLOW,
        ["a", "b"],
        {"a": ["tx", "part", "row_key", "tick"], "b": ["ref", "calendar", "segment"]},
        _hash(source),
    ).model_dump(mode="json")
    payload["join_key_columns"] = {"a": ["tx"], "b": ["ref"]}
    return manager, external, source, schema, payload


def compile_execute(case, payload=None, policy=None):
    _, external, source, schema, base = case
    request = EvidenceRequest.model_validate(payload or base)
    policy = policy or _policy()
    compiler = DeterministicProbeCompiler()
    query = compiler.compile(request, schema, policy)
    sandbox = EvidenceSQLSandbox([external])
    raw = sandbox.execute(
        source,
        query,
        policy,
        request_id=request.request_id,
        request_signature=evidence_request_signature(request),
        evidence_id="paired",
        expected_dataset_hash=request.dataset_hash,
    )
    return request, query, raw


def test_paired_payload_uses_only_declared_key_and_unequal_payload_widths(
    paired_source,
):
    _, query, raw = compile_execute(paired_source)
    assert '"s"."tx" = "t"."ref"' in query.sql
    assert '"s"."tick" = ' not in query.sql
    assert raw.rows_returned == 5  # X creates four pairs; Y creates one.
    assert raw.rows[0] == {
        "source_value_1_tx": "X",
        "source_value_2_part": 1,
        "source_value_3_row_key": 101,
        "source_value_4_tick": 1700000000,
        "target_value_1_ref": "X",
        "target_value_2_calendar": "2023-11-14T22:13:20Z",
        "target_value_3_segment": 1,
    }
    assert compile_execute(paired_source)[2].result_digest == raw.result_digest
    metrics = DeterministicProbeSummarizer().summarize(raw).metrics
    assert metrics["sample_only"] and not metrics["full_population_inspected"]
    assert not metrics["identity_or_cardinality_proven"]
    assert (
        metrics["query_limit_may_omit_rows"]
        and "many-to-many" in metrics["interpretation"]
    )


def test_ordered_composite_keys_differ_from_payload_order(paired_source):
    payload = paired_source[-1]
    payload["join_key_columns"] = {"a": ["part", "tx"], "b": ["segment", "ref"]}
    _, query, raw = compile_execute(paired_source)
    assert '"s"."part" = "t"."segment" AND "s"."tx" = "t"."ref"' in query.sql
    assert raw.rows_returned == 3


def test_need_to_request_propagates_keys_and_signature_without_legacy_changes(
    paired_source,
):
    _, _, _, schema, payload = paired_source
    request = EvidenceRequest.model_validate(payload)
    need = EvidenceNeed(
        need_id="paired-context",
        stage="agent_3",
        requesting_component="test",
        question_type=request.probe_type,
        question="Inspect paired source context.",
        rationale="Source-only comparison of fields sharing an observed key.",
        decision_to_support="Review competing clocks without assuming identity.",
        tables=request.tables,
        columns=request.columns,
        join_key_columns=request.join_key_columns,
        expected_result_shape=EvidenceResultShape.ROWS,
    )
    plan = EvidenceProfiler().plan_tier2(
        need=need,
        run_id=request.run_id,
        dataset_id=request.dataset_id,
        dataset_hash=request.dataset_hash,
        policy=_policy(),
    )
    assert len(plan.requests) == 1
    assert plan.requests[0].join_key_columns == request.join_key_columns
    assert plan.requests[0].budget_request.queries == 1
    validate_inference_evidence_needs([need], schema=schema)
    from app.evidence.agent3_loop import Agent3EvidenceCoordinator
    from app.evidence.models import BlueprintPlanningEnvelope, PartialBlueprintProposal
    from app.validation.schema_evidence import build_schema_evidence_catalog

    selection = ProcessSelection(
        selected_process_name="Paired observations",
        selection_mode="human",
        justification="Synthetic source-only context validation.",
        selected_candidate=ProcessCandidate(
            name="Paired observations",
            description="Observed source context.",
            relevant_tables=need.tables,
            main_object_types=[],
            possible_event_types=[],
            confidence=0.5,
        ),
    )
    signature = stable_signature(selection.model_dump(mode="python"))
    envelope = BlueprintPlanningEnvelope(
        plan_id="paired",
        input_artifact_signature=signature,
        partial_blueprint_proposal=PartialBlueprintProposal(
            target_process=selection.selected_process_name,
        ),
        evidence_needs=[need],
        rationale="Acquire bounded paired scalar context.",
    )
    Agent3EvidenceCoordinator._validate_plan(
        envelope,
        expected_input_signature=signature,
        previous=None,
        schema=schema,
        catalog=build_schema_evidence_catalog(schema),
        process_selection=selection,
        outcomes=[],
    )
    other = request.model_copy(
        update={"join_key_columns": {"a": ["part", "tx"], "b": ["segment", "ref"]}}
    )
    assert evidence_request_signature(other) != evidence_request_signature(request)
    legacy = request.model_copy(update={"join_key_columns": None})
    old_payload = {
        key: getattr(legacy, key)
        for key in (
            "dataset_id",
            "dataset_hash",
            "policy_version",
            "probe_version",
            "probe_type",
            "tables",
            "columns",
            "parameters",
        )
    }
    assert evidence_request_signature(legacy) == stable_signature(old_payload)
    assert "join_key_columns" not in legacy.model_dump(mode="json")


@pytest.mark.parametrize(
    "keys",
    [
        {},
        {"a": ["tx"]},
        {"a": [], "b": []},
        {"a": ["tx", "tx"], "b": ["ref", "segment"]},
        {"a": ["tx", "part"], "b": ["ref"]},
        {"a": ["invented"], "b": ["ref"]},
        {"a": ["tx); DROP TABLE b;--"], "b": ["ref"]},
        {"a": ["tx"], "b": ["ref"], "invented": ["x"]},
    ],
)
def test_malformed_join_keys_are_rejected_before_query(keys, paired_source):
    payload = paired_source[-1]
    payload["join_key_columns"] = keys
    with pytest.raises(ValidationError):
        EvidenceRequest.model_validate(payload)


@pytest.mark.parametrize(
    "field,value",
    [
        ("probe_type", "relation_coverage"),
        ("probe_type", "value_diverse_sample"),
        ("expected_result_shape", "relation_metrics"),
        ("tables", ["a"]),
        ("tables", ["a", "a"]),
        ("tables", ["a", "b", "orders"]),
        ("sql", "SELECT * FROM b"),
        ("filter", "tx='X'"),
    ],
)
def test_wrong_probe_shape_tables_and_unknown_fields_rejected(
    field, value, paired_source
):
    payload = paired_source[-1]
    payload[field] = value
    with pytest.raises(ValidationError):
        EvidenceRequest.model_validate(payload)


def test_unknown_real_schema_column_rejected_even_if_selected(paired_source):
    payload = paired_source[-1]
    payload["columns"]["a"].append("not_a_real_column")
    payload["join_key_columns"]["a"] = ["not_a_real_column"]
    with pytest.raises(EvidenceProbeCompilerError, match="unknown column"):
        compile_execute(paired_source)


def test_legacy_missing_keys_keeps_equal_width_requirement(paired_source):
    payload = paired_source[-1]
    payload.pop("join_key_columns")
    with pytest.raises(EvidenceProbeCompilerError, match="equally sized"):
        compile_execute(paired_source)


def test_compiler_rechecks_typed_join_contract_after_unvalidated_copy(paired_source):
    _, _, _, schema, payload = paired_source
    request = EvidenceRequest.model_validate(payload).model_copy(
        update={"join_key_columns": {"a": ["tx", "part"], "b": ["ref"]}}
    )
    with pytest.raises(EvidenceProbeCompilerError, match="equal widths"):
        DeterministicProbeCompiler().compile(request, schema, _policy())


def test_need_rejects_wrong_probe_and_unknown_fields(paired_source):
    _, _, _, _, payload = paired_source
    base = dict(
        need_id="n",
        stage="agent_3",
        requesting_component="test",
        question_type="document_flow",
        question="Inspect paired context",
        rationale="Bounded observed source values",
        decision_to_support="Clock review",
        tables=payload["tables"],
        columns=payload["columns"],
        join_key_columns=payload["join_key_columns"],
        expected_result_shape="rows",
    )
    for change in ({"question_type": "relation_coverage"}, {"where": "tx='X'"}):
        with pytest.raises(ValidationError):
            EvidenceNeed.model_validate({**base, **change})


@pytest.mark.parametrize(
    "parameters",
    [
        {"limit": True},
        {"limit": 1000000},
        {"filter": "tx='X'"},
        {"sql": "DROP TABLE b"},
        {"join_key_columns": {"a": ["row_key"]}},
    ],
)
def test_parameters_do_not_enable_sql_filters_or_unbounded_queries(
    parameters, paired_source
):
    payload = paired_source[-1]
    payload["parameters"] = parameters
    with pytest.raises(EvidenceProbeCompilerError):
        compile_execute(paired_source)


def test_limits_remain_samples_and_runtime_cell_truncation_is_visible(paired_source):
    paired_source[-1]["parameters"] = {"limit": 2}
    _, _, raw = compile_execute(paired_source)
    assert raw.rows_returned == 2 and not raw.truncated
    summary = DeterministicProbeSummarizer().summarize(raw)
    assert (
        summary.metrics["sample_only"] and summary.metrics["query_limit_may_omit_rows"]
    )
    paired_source[-1]["parameters"] = {"limit": 10}
    policy = _policy().model_copy(update={"max_cells_per_query": 8})
    _, _, raw = compile_execute(paired_source, policy=policy)
    assert raw.rows_returned == 1 and raw.truncated and raw.cells_returned == 7
    policy = _policy().model_copy(update={"max_bytes_per_query": 10})
    _, _, raw = compile_execute(paired_source, policy=policy)
    assert raw.rows_returned == 0 and raw.truncated
    assert DeterministicProbeSummarizer().summarize(raw).metrics["sample_only"]


def test_existing_sandbox_join_policy_and_run_scope_still_apply(paired_source):
    with pytest.raises(EvidenceSecurityError, match="join"):
        compile_execute(paired_source, policy=_policy(max_joins_per_query=0))
    payload = paired_source[-1]
    payload["access_scope"]["run_id"] = "another-run"
    with pytest.raises(ValidationError, match="run IDs"):
        EvidenceRequest.model_validate(payload)


def test_service_charges_one_query_and_reuses_exact_paired_context_cache(
    paired_source, tmp_path
):
    manager, external, _, schema, payload = paired_source
    request = EvidenceRequest.model_validate(payload)
    policy = _policy(cache_enabled=True, cache_raw_results=True)
    budget = EvidenceBudgetTracker(policy)
    service = EvidenceProbeService(
        datasets=manager,
        sandbox=EvidenceSQLSandbox([external]),
        store=EvidenceStore(tmp_path / "cache"),
    )
    first = service.execute(
        request,
        schema=schema,
        policy=policy,
        budget=budget,
        run_directory=tmp_path / "run",
    )
    second = service.execute(
        request,
        schema=schema,
        policy=policy,
        budget=budget,
        run_directory=tmp_path / "run",
    )
    assert first.raw_result.rows_returned == 5
    assert first.raw_result.result_digest == second.summary.raw_result_digest
    assert budget.snapshot().consumed.queries == 1
    assert second.summary.metrics["sample_only"]
    assert first.execution.evidence_id in trusted_probe_ids(schema)
    entry = schema.metadata["trusted_probe_registry"][first.execution.evidence_id]
    assert entry["request_scope"]["join_key_columns"] == request.join_key_columns
    entry["request_scope"].pop("join_key_columns")
    assert first.execution.evidence_id not in trusted_probe_ids(schema)


def test_saved_decision_context_does_not_substitute_another_join(
    paired_source, monkeypatch
):
    from app.evidence import agent3_loop

    _, _, _, schema, payload = paired_source
    first = EvidenceRequest.model_validate(payload)
    second = first.model_copy(
        update={"join_key_columns": {"a": ["part", "tx"], "b": ["segment", "ref"]}}
    )
    pairs = [
        (
            request,
            SimpleNamespace(
                summary=SimpleNamespace(
                    evidence_id=label, summary_id=label + "-summary"
                )
            ),
        )
        for request, label in ((first, "one-key"), (second, "two-keys"))
    ]
    monkeypatch.setattr(agent3_loop, "_saved_probe_outcomes", lambda *a, **k: pairs)
    need = SimpleNamespace(
        requesting_component="source_payload_decision",
        tables=first.tables,
        columns=first.columns,
        question_type=first.probe_type,
        reference_focus=None,
        join_key_columns=first.join_key_columns,
    )
    selected = agent3_loop._cached_decision_evidence(
        SimpleNamespace(evidence_needs=[need]),
        SimpleNamespace(rounds=[]),
        None,
        schema,
        first.dataset_id,
        first.dataset_hash,
        _policy(),
    )
    assert [outcome.summary.evidence_id for _, outcome in selected] == ["one-key"]
