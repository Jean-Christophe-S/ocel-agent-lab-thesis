import hashlib
import json
import sqlite3

import pytest

from app.datasets.manager import DatasetManager
from app.domain.models import ExtractionBlueprint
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
from app.validation.coverage_evidence import coverage_evidence_needs
from app.validation.json_references import describe_json
from app.validation.semantic_coverage import coverage_issues, source_coverage


@pytest.fixture
def fixture(tmp_path):
    registry = tmp_path / "datasets"
    directory = registry / "novel"
    directory.mkdir(parents=True)
    (directory / "dataset.yaml").write_text(
        "id: novel\nname: Unfamiliar observations\ndescription: test\n"
        "database: source.sqlite\nsource_type: sqlite\n"
    )
    path = directory / "source.sqlite"
    with sqlite3.connect(path) as c:
        c.execute(
            "CREATE TABLE observations(id INTEGER PRIMARY KEY, "
            "payload_json TEXT, api_token TEXT)"
        )
        values = [["X-COMMON-1"]] * 20 + [[f"X-RARE-{i}"] for i in range(8)]
        values += [
            {"other": ["X-RARE-99"]},
            ["X-RARE-category"],
            {"refs": ["X-RARE-77"]},
        ]
        c.executemany(
            "INSERT INTO observations(payload_json) VALUES (?)",
            [(json.dumps(v),) for v in values],
        )
        c.execute(
            "INSERT INTO observations(payload_json) VALUES (?)", ('["X-RARE-broken',)
        )
    manager = DatasetManager(registry)
    schema = manager.inspect_schema_tier0("novel")
    profile = describe_json([json.dumps(["X-COMMON-1", "X-RARE-0"])])
    schema.get_table("observations").metadata["json_structure_profiles"] = [
        dict(
            column="payload_json",
            evidence_id="json:observations:payload_json",
            **profile,
        )
    ]
    policy = EvidencePolicy(
        enabled=True, adaptive_evidence_enabled=True, cache_enabled=True
    )
    service = EvidenceProbeService(
        datasets=manager,
        sandbox=EvidenceSQLSandbox([registry]),
        store=EvidenceStore(tmp_path / "cache"),
    )
    return manager, schema, policy, service, path, tmp_path


def request(fixture, *, focus=None, column="payload_json", limit=None):
    _, _, _, _, path, _ = fixture
    params = {}
    if focus is not None:
        params["reference_focus"] = focus
    if limit is not None:
        params["limit"] = limit
    return EvidenceRequest(
        request_id="request",
        need_id="need",
        run_id="run",
        stage="agent_3",
        dataset_id="novel",
        dataset_hash="sha256:" + hashlib.sha256(path.read_bytes()).hexdigest(),
        policy_version="1.0",
        probe_version="1.0",
        probe_type="json_profile",
        tier=2,
        tables=["observations"],
        columns={"observations": [column]},
        parameters=params,
        expected_result_shape="distribution",
        access_scope=EvidenceAccessScope(run_id="run"),
    )


FOCUS = {"array_path": "$", "value_prefix": "X-RARE-"}


def test_focus_finds_rare_ids_verifies_path_and_preserves_other_families(fixture):
    _, schema, policy, service, path, tmp = fixture
    before = path.read_bytes()
    budget = EvidenceBudgetTracker(policy)
    req = request(fixture, focus=FOCUS)
    result = service.execute(
        req, schema=schema, policy=policy, budget=budget, run_directory=tmp / "run"
    )
    metrics = result.summary.metrics
    family = metrics["structure"]["reference_family_hypotheses"][0]
    assert family["distinct_sample_id_count"] == 8
    assert metrics["lexical_false_positive_cells"] == 4
    assert metrics["complete_source_identity_coverage"] is False
    assert family["business_meaning"] == "unverified"
    profile = schema.get_table("observations").metadata["json_structure_profiles"][0]
    assert {f["value_prefix"] for f in profile["reference_family_hypotheses"]} == {
        "X-COMMON-",
        "X-RARE-",
    }
    enriched = next(
        f
        for f in profile["reference_family_hypotheses"]
        if f["value_prefix"] == "X-RARE-"
    )
    assert enriched["distinct_sample_id_count"] == 8
    assert enriched["focused_probe_evidence_id"] == result.summary.evidence_id
    assert "like" not in policy.allowed_functions
    assert budget.snapshot().consumed.queries == 1
    assert path.read_bytes() == before


def test_focus_cache_signature_and_reuse_are_distinct_from_ordinary_probe(fixture):
    _, schema, policy, service, _, tmp = fixture
    req = request(fixture, focus=FOCUS)
    assert evidence_request_signature(req) != evidence_request_signature(
        request(fixture)
    )
    other = request(fixture, focus={"array_path": "$", "value_prefix": "X-COMMON-"})
    assert evidence_request_signature(req) != evidence_request_signature(other)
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


@pytest.mark.parametrize(
    "focus",
    [
        {"array_path": "$[*]", "value_prefix": "X-RARE-"},
        {"array_path": "$.other", "value_prefix": "X-RARE-"},
        {"array_path": "$.secret", "value_prefix": "X-RARE-"},
        {"array_path": "$", "value_prefix": "UNSEEN-"},
        {"array_path": "$", "value_prefix": "X-%"},
        {"array_path": "$", "value_prefix": "X-' OR 1=1--"},
        {"array_path": "$", "value_prefix": "X-RARE-", "sql": "SELECT *"},
    ],
)
def test_unobserved_or_unsafe_focus_rejected_before_query(fixture, focus):
    _, schema, policy, service, _, tmp = fixture
    budget = EvidenceBudgetTracker(policy)
    with pytest.raises(EvidenceProbeCompilerError):
        service.execute(
            request(fixture, focus=focus),
            schema=schema,
            policy=policy,
            budget=budget,
            run_directory=tmp / "run",
        )
    assert budget.snapshot().consumed.queries == 0


def test_sensitive_column_focus_rejected_even_with_profile_metadata(fixture):
    _, schema, policy, _, _, _ = fixture
    profiles = schema.get_table("observations").metadata["json_structure_profiles"]
    profiles.append({**profiles[0], "column": "api_token"})
    with pytest.raises(EvidenceProbeCompilerError, match="Sensitive"):
        DeterministicProbeCompiler().compile(
            request(fixture, focus=FOCUS, column="api_token"), schema, policy
        )


def test_like_allowed_only_for_exact_compiler_template(fixture):
    _, schema, policy, service, path, _ = fixture
    req = request(fixture, focus=FOCUS)
    query = DeterministicProbeCompiler().compile(req, schema, policy)
    service.sandbox.validate(query, policy)
    for changed in [
        query.model_copy(
            update={"sql": query.sql.replace("COUNT(*)", "MAX(payload_json)")}
        ),
        query.model_copy(update={"parameters": ["%", "\\"]}),
    ]:
        with pytest.raises(EvidenceSecurityError, match="exact bounded"):
            service.sandbox.validate(changed, policy)
    without_marker = query.model_copy(update={"reference_focus": None})
    with pytest.raises(EvidenceSecurityError):
        service.sandbox.execute(
            path,
            without_marker,
            policy,
            request_id=req.request_id,
            request_signature=evidence_request_signature(req),
            evidence_id="id",
            expected_dataset_hash=req.dataset_hash,
        )


def test_focus_preserves_limits_and_honest_incompleteness(fixture):
    _, schema, policy, service, _, tmp = fixture
    result = service.execute(
        request(fixture, focus=FOCUS, limit=2),
        schema=schema,
        policy=policy,
        budget=EvidenceBudgetTracker(policy),
        run_directory=tmp / "run",
    )
    assert result.raw_result.rows_returned == 2
    assert result.raw_result.bytes_returned <= policy.max_bytes_per_query
    assert result.summary.metrics["complete_source_identity_coverage"] is False


def test_coverage_requests_distinct_rare_focus_and_stronger_evidence_reopens_decision(
    fixture,
):
    _, schema, policy, service, _, tmp = fixture
    bp = ExtractionBlueprint(
        target_process="observations",
        extraction_scope="observations",
        object_mappings=[],
        event_mappings=[],
        event_to_object_mappings=[],
        object_to_object_mappings=[],
        attribute_mappings=[],
        join_paths=[],
        filters=[],
        assumptions=[],
        uncertainties=[],
        coverage_decisions=[
            {
                "item_id": "reference:observations.payload_json:$:X-RARE-",
                "disposition": "unresolved",
                "basis": "insufficient_identity_evidence",
                "rationale": "Only one sampled ID.",
                "evidence_references": ["json:observations:payload_json"],
            }
        ],
    )
    from types import SimpleNamespace

    selection = SimpleNamespace(
        selected_candidate=SimpleNamespace(relevant_tables=["observations"])
    )
    report = source_coverage(schema, bp, selection)
    item = next(i for i in report["items"] if i["item_id"].endswith(":X-RARE-"))
    assert item["needs_focused_identity_probe"]
    issue = next(
        i for i in coverage_issues(report) if i.code == "semantic_reference_unaccounted"
    )
    needs = coverage_evidence_needs(issue, schema, stage="agent_3")
    need = next(
        n
        for n in needs
        if n.reference_focus is not None and n.reference_focus.value_prefix == "X-RARE-"
    )
    plan = EvidenceProfiler().plan_tier2(
        need=need,
        run_id="run",
        dataset_id="novel",
        dataset_hash=request(fixture).dataset_hash,
        policy=policy,
    )
    assert plan.requests[0].parameters["reference_focus"] == FOCUS
    service.execute(
        plan.requests[0],
        schema=schema,
        policy=policy,
        budget=EvidenceBudgetTracker(policy),
        run_directory=tmp / "run",
    )
    item = next(
        i
        for i in source_coverage(schema, bp, selection)["items"]
        if i["item_id"].endswith(":X-RARE-")
    )
    assert not item["needs_focused_identity_probe"]
    assert item["needs_identity_decision"]


def test_wrong_question_cannot_receive_typed_reference_focus():
    with pytest.raises(ValueError, match="single-column JSON"):
        EvidenceNeed(
            need_id="x",
            stage="agent_3",
            requesting_component="test",
            question_type="top_values",
            question="values",
            rationale="test",
            decision_to_support="test",
            tables=["x"],
            columns={"x": ["y"]},
            expected_result_shape="distribution",
            reference_focus=FOCUS,
        )


def test_validation_only_loader_cannot_mutate_shared_table_metadata(fixture):
    _, schema, policy, service, _, tmp = fixture
    original_tables = list(schema.tables)
    original_metadata = json.dumps(original_tables[0].metadata, sort_keys=True)
    copied = schema.model_copy(update={"metadata": dict(schema.metadata)})
    service.execute(
        request(fixture, focus=FOCUS),
        schema=copied,
        policy=policy,
        budget=EvidenceBudgetTracker(policy),
        run_directory=tmp / "run",
    )
    assert json.dumps(original_tables[0].metadata, sort_keys=True) == original_metadata
    assert schema.tables[0] is original_tables[0]
    assert copied.tables[0] is not original_tables[0]


def test_a3_issues_focus_once_instead_of_repeating_the_broad_profile(fixture):
    from types import SimpleNamespace

    from app.evidence.agent3_loop import Agent3EvidenceCoordinator
    from app.evidence.models import (
        BlueprintPlanningEnvelope,
        EvidenceLoopCheckpoint,
        PartialBlueprintProposal,
    )
    from app.validation.schema_evidence import build_schema_evidence_catalog

    _, schema, policy, service, _, _ = fixture
    proposal = PartialBlueprintProposal(
        target_process="observations",
        extraction_scope="observations",
        object_mappings=[
            {
                "object_type": "ObservedRow",
                "source_table": "observations",
                "object_id_expression": "observations.id",
                "object_role": "primary",
            }
        ],
        coverage_decisions=[
            {
                "item_id": "reference:observations.payload_json:$:X-COMMON-",
                "disposition": "excluded",
                "basis": "outside_scope",
                "rationale": "Deliberately outside scope.",
                "evidence_references": ["json:observations:payload_json"],
            },
            {
                "item_id": "reference:observations.payload_json:$:X-RARE-",
                "disposition": "unresolved",
                "basis": "insufficient_identity_evidence",
                "rationale": "One sampled ID.",
                "evidence_references": ["json:observations:payload_json"],
            },
        ],
    )
    plan = BlueprintPlanningEnvelope(
        plan_id="plan",
        input_artifact_signature="sha256:" + "0" * 64,
        partial_blueprint_proposal=proposal,
        rationale="identity uncertain",
    )
    checkpoint = EvidenceLoopCheckpoint(
        loop_id="loop",
        stage="agent_3",
        policy_snapshot=policy,
        budget_ledger=EvidenceBudgetTracker(policy).snapshot(),
    )
    coordinator = Agent3EvidenceCoordinator(
        profiler=EvidenceProfiler(), probe_service=service
    )
    selection = SimpleNamespace(
        selected_candidate=SimpleNamespace(relevant_tables=["observations"])
    )
    catalog = build_schema_evidence_catalog(schema)
    ordinary_need = EvidenceNeed(
        need_id="ordinary",
        stage="agent_3",
        requesting_component="test",
        question_type="json_profile",
        question="values",
        rationale="test",
        decision_to_support="test",
        tables=["observations"],
        columns={"observations": ["payload_json"]},
        expected_result_shape="distribution",
    )
    ordinary = (
        EvidenceProfiler()
        .plan_tier2(
            need=ordinary_need,
            run_id="run",
            dataset_id="novel",
            dataset_hash=request(fixture).dataset_hash,
            policy=policy,
        )
        .requests[0]
    )
    checkpoint.seen_request_signatures.append(evidence_request_signature(ordinary))
    kwargs = dict(
        schema=schema,
        catalog=catalog,
        selection=selection,
        checkpoint=checkpoint,
        policy=policy,
        agent=SimpleNamespace(execution_mode="llm"),
        run_id="run",
        dataset_id="novel",
        dataset_hash=request(fixture).dataset_hash,
    )
    augmented = coordinator._coverage_plan(plan=plan, **kwargs)
    focused = next(n for n in augmented.evidence_needs if n.reference_focus)
    req = (
        EvidenceProfiler()
        .plan_tier2(
            need=focused,
            run_id="run",
            dataset_id="novel",
            dataset_hash=request(fixture).dataset_hash,
            policy=policy,
        )
        .requests[0]
    )
    assert req.parameters["reference_focus"] == FOCUS
    checkpoint.seen_request_signatures.append(evidence_request_signature(req))
    later = coordinator._coverage_plan(plan=plan, **kwargs)
    assert not any(
        n.reference_focus and n.requesting_component != "source_coverage_decision"
        for n in later.evidence_needs
    )
