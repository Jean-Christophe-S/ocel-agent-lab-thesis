import hashlib
import json
import sqlite3

import pytest

from app.agents.candidate_process import CandidateProcessAgent
from app.datasets.manager import DatasetManager
from app.domain.models import ProcessCandidate, ProcessCandidateList
from app.evidence.agent1_loop import (
    Agent1EvidenceCoordinator,
    Agent1EvidenceLoopError,
    CandidateEvidenceSelector,
    CandidateRevisionApplicator,
    artifact_signature,
)
from app.evidence.models import (
    CandidateEvidenceRevisionEnvelope,
    CandidateRevisionPlan,
    EvidencePolicy,
)
from app.evidence.profiling import EvidenceProfiler
from app.evidence.service import EvidenceProbeService
from app.evidence.sql_sandbox import EvidenceSQLSandbox
from app.evidence.store import EvidenceStore
from app.llm.providers import MockProvider
from app.validation.candidate_coverage import CandidateCoverageValidator
from app.validation.discovery_scope import connected_scopes, occupancy, scope_gaps
from app.validation.schema_evidence import (
    _timestamp_like,
    build_schema_evidence_catalog,
)


@pytest.fixture
def discovery(tmp_path):
    registry = tmp_path / "registry"
    source_root = tmp_path / "data"
    folder = registry / "discovery"
    folder.mkdir(parents=True)
    (folder / "dataset.yaml").write_text(
        "id: discovery\nname: Discovery fixture\ndescription: Test only\n"
        "database: source.sqlite\nsource_type: sqlite\n"
        "relative_source_path: discovery/source.sqlite\ndevelopment_only: false\n"
        "tags: [test]\ntables: {}\n"
    )
    source = source_root / "discovery" / "source.sqlite"
    source.parent.mkdir(parents=True)
    with sqlite3.connect(source) as conn:
        conn.executescript("""
            CREATE TABLE experiments(id INTEGER PRIMARY KEY);
            CREATE TABLE runs(id INTEGER PRIMARY KEY, experiment_id INTEGER
                REFERENCES experiments(id), start_time BIGINT, end_time BIGINT);
            CREATE TABLE logged_models(id INTEGER PRIMARY KEY, run_id INTEGER
                REFERENCES runs(id), creation_timestamp_ms BIGINT);
            CREATE TABLE metrics(id INTEGER PRIMARY KEY, run_id INTEGER
                REFERENCES runs(id), timestamp BIGINT);
            CREATE TABLE aa_empty(id INTEGER PRIMARY KEY, created_at BIGINT);
            CREATE TABLE independent(id INTEGER PRIMARY KEY);
            INSERT INTO experiments VALUES (1);
            INSERT INTO runs VALUES (1, 1, 1700000000000, 1700000001000);
            INSERT INTO logged_models VALUES (1, 1, 1700000000100);
            INSERT INTO metrics VALUES (1, 1, 1700000000200);
            INSERT INTO independent VALUES (1);
        """)
    manager = DatasetManager(registry, source_root)
    schema = manager.inspect_schema_discovery("discovery")
    catalog = build_schema_evidence_catalog(schema)
    narrow = ProcessCandidateList(
        candidates=[
            ProcessCandidate(
                name="Runs",
                description="Focused run lifecycle",
                relevant_tables=["runs"],
                main_object_types=["Run"],
                possible_event_types=["Started"],
                confidence=0.8,
                event_hints=[
                    dict(
                        event_type="Started",
                        source_table="runs",
                        timestamp_column="start_time",
                        confidence=0.8,
                        rationale="Start",
                    )
                ],
            )
        ]
    )
    return manager, source, schema, catalog, narrow


def broad_candidate(catalog):
    tables = ["experiments", "runs", "logged_models", "metrics"]
    timestamps = [e for e in catalog.timestamp_evidence if e.source_table in tables]
    return ProcessCandidate(
        name="Execution and model logging",
        description="Connected execution scope",
        relevant_tables=tables,
        main_object_types=["Experiment", "Run", "Model"],
        possible_event_types=["Started"],
        event_hints=[
            dict(
                event_type="Started",
                source_table="runs",
                timestamp_column="start_time",
                confidence=0.8,
                rationale="Start",
            )
        ],
        timestamp_dispositions=[
            dict(
                evidence_id=e.evidence_id,
                disposition="unresolved",
                rationale="Review encoding",
                evidence_level="low",
            )
            for e in timestamps
        ],
        confidence=0.8,
    )


def test_inventory_is_read_only_and_distinguishes_empty_from_unknown(discovery):
    manager, source, schema, _, _ = discovery
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    assert schema.get_table("runs").row_count == 1
    assert schema.get_table("runs").sample_rows[0]["id"] == 1
    assert occupancy(schema.get_table("aa_empty")) == "empty"
    assert all(
        t.row_count is None for t in manager.inspect_schema_tier0("discovery").tables
    )
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before


def test_inventory_caps_counts_and_sample_cells(discovery):
    manager, source, _, _, _ = discovery
    with sqlite3.connect(source) as conn:
        conn.execute(
            "CREATE TABLE large(id INTEGER PRIMARY KEY, payload TEXT, api_key TEXT)"
        )
        conn.executemany(
            "INSERT INTO large VALUES (?, ?, ?)",
            [(i, "x" * 1000, "private") for i in range(1005)],
        )
    table = manager.inspect_schema_discovery("discovery").get_table("large")
    assert table.row_count is None
    assert occupancy(table) == "populated"
    assert table.metadata["row_count_lower_bound"] == 1001
    assert len(table.sample_rows) == 3
    assert table.sample_rows[0]["payload"].endswith("[truncated]")
    assert table.sample_rows[0]["api_key"] == "[redacted]"


@pytest.mark.parametrize(
    "name",
    [
        "timestamp",
        "creation_timestamp_ms",
        "last_updated_timestamp_ms",
        "metric_timestamp_ms",
        "creation_time_ms",
        "event_time_us",
        "start_time",
        "event_ts",
    ],
)
def test_timestamp_candidates_include_numeric_unit_suffixes(name):
    assert _timestamp_like(name, "BIGINT", None)


@pytest.mark.parametrize(
    "name", ["runtime_ms", "timeout_ms", "elapsed_ms", "timestamp_count"]
)
def test_durations_and_counts_are_not_timestamp_candidates(name):
    assert not _timestamp_like(name, "BIGINT", None)


def test_inventory_timeout_keeps_unknown_not_empty(discovery, monkeypatch):
    manager, _, _, _, _ = discovery
    times = iter([0.0, 6.0])
    monkeypatch.setattr("app.datasets.manager.monotonic", lambda: next(times, 6.0))
    schema = manager.inspect_schema_discovery("discovery")
    assert all(t.row_count is None and occupancy(t) == "unknown" for t in schema.tables)


def test_scope_check_finds_missing_models_without_merging_unrelated_tables(discovery):
    _, _, schema, catalog, narrow = discovery
    assert connected_scopes(schema, catalog) == [
        ["experiments", "logged_models", "metrics", "runs"]
    ]
    assert scope_gaps(schema, catalog, narrow)[0]["omitted_from_all_candidates"] == [
        "experiments",
        "logged_models",
        "metrics",
    ]
    report = CandidateCoverageValidator().validate(
        schema, narrow, evidence_catalog=catalog
    )
    assert any(i.code == "candidate_connected_scope_uncovered" for i in report.issues)


def test_probe_plan_spreads_budget_and_explores_omitted_populated_tables(discovery):
    _, _, schema, _, narrow = discovery
    relevant = CandidateEvidenceSelector().relevant_columns(schema, narrow)
    assert "logged_models" in relevant
    relevant["aa_empty"] = ["id", "created_at"]
    plan = EvidenceProfiler().plan_tier1(
        schema=schema,
        run_id="test",
        dataset_id="discovery",
        dataset_hash="sha256:" + "a" * 64,
        relevant_columns=relevant,
        policy=EvidencePolicy(max_requests_per_round=5),
    )
    assert len({r.tables[0] for r in plan.requests}) == 5
    assert all(r.tables != ["aa_empty"] for r in plan.requests)


def test_scope_addition_preserves_original_and_rejects_unrelated_scope(discovery):
    _, _, schema, catalog, narrow = discovery
    broad = broad_candidate(catalog)
    envelope = CandidateEvidenceRevisionEnvelope(
        revision_plan=CandidateRevisionPlan(
            plan_id="scope-plan",
            input_artifact_signature=artifact_signature(narrow),
            operations=[],
            triggering_evidence_ids=[],
            triggering_summary_ids=[],
        ),
        additional_candidates=[broad],
        rationale="Inventory shows omitted sources",
    )
    kwargs = dict(
        candidates=narrow,
        schema=schema,
        catalog=catalog,
        requests=[],
        outcomes=[],
        policy=EvidencePolicy(),
    )
    result, changed = CandidateRevisionApplicator().apply(envelope=envelope, **kwargs)
    assert result.candidates[0] == narrow.candidates[0]
    assert len(result.candidates) == 2 and changed
    assert scope_gaps(schema, catalog, result) == []
    bad = broad.model_copy(
        update={"relevant_tables": [*broad.relevant_tables, "independent"]}
    )
    with pytest.raises(Agent1EvidenceLoopError, match="scope gap"):
        CandidateRevisionApplicator().apply(
            envelope=envelope.model_copy(update={"additional_candidates": [bad]}),
            **kwargs,
        )


def test_real_agent_revision_can_append_scope_with_durable_lineage(discovery, tmp_path):
    manager, source, schema, catalog, narrow = discovery
    envelope = CandidateEvidenceRevisionEnvelope(
        revision_plan=CandidateRevisionPlan(
            plan_id="scope-plan",
            input_artifact_signature=artifact_signature(narrow),
            operations=[],
            triggering_evidence_ids=[],
            triggering_summary_ids=[],
        ),
        additional_candidates=[broad_candidate(catalog)],
        rationale="Broader connected scope",
    )
    provider = MockProvider([narrow.to_json(), envelope.to_json()])
    agent = CandidateProcessAgent(provider)
    original = agent.run(schema, catalog)
    coordinator = Agent1EvidenceCoordinator(
        profiler=EvidenceProfiler(),
        probe_service=EvidenceProbeService(
            datasets=manager,
            sandbox=EvidenceSQLSandbox([source.parent]),
            store=EvidenceStore(tmp_path / "cache"),
        ),
    )
    result = coordinator.run(
        schema=schema,
        catalog=catalog,
        initial_candidates=original,
        agent=agent,
        policy=EvidencePolicy(
            enabled=True,
            enhanced_profiling_enabled=True,
            adaptive_evidence_enabled=True,
            max_requests_per_round=3,
        ),
        run_id="scope-test",
        dataset_id="discovery",
        dataset_hash=manager.source_provenance("discovery").sha256,
        run_directory=tmp_path / "run",
    )
    assert len(result.candidates.candidates) == 2
    assert len(provider.requests) == 2
    assert "scope_coverage_gaps" in provider.requests[1].prompt
    assert result.checkpoint.candidate_lineage[0].changed
    assert result.checkpoint.budget_ledger.consumed.provider_calls == 1
    saved = json.loads(
        (tmp_path / "run/evidence/agent_1/final_candidates.json").read_text()
    )
    assert len(saved["candidates"]) == 2


def test_scope_addition_rejects_invented_timestamp_and_unaccounted_sources(discovery):
    _, _, schema, catalog, narrow = discovery
    from app.validation.discovery_scope import validate_scope_addition

    broad = broad_candidate(catalog)
    missing = broad.model_copy(update={"timestamp_dispositions": []})
    with pytest.raises(ValueError, match="account for all"):
        validate_scope_addition(missing, schema, catalog, narrow)
    hint = broad.event_hints[0].model_copy(update={"timestamp_column": "invented"})
    invented = broad.model_copy(update={"event_hints": [hint]})
    with pytest.raises(ValueError, match="unrecognized timestamp"):
        validate_scope_addition(invented, schema, catalog, narrow)
    unsupported = broad.model_copy(
        update={"possible_event_types": ["Started", "Invented"]}
    )
    with pytest.raises(ValueError, match="concrete timestamp"):
        validate_scope_addition(unsupported, schema, catalog, narrow)


def test_scope_check_requires_one_broad_view_not_union_of_narrow_views(discovery):
    _, _, schema, catalog, narrow = discovery
    partial = ProcessCandidate(
        name="Models",
        description="Model view",
        relevant_tables=["experiments", "logged_models", "metrics"],
        main_object_types=["Model"],
        possible_event_types=[],
        confidence=0.6,
    )
    candidates = ProcessCandidateList(candidates=[*narrow.candidates, partial])
    gaps = scope_gaps(schema, catalog, candidates)
    assert gaps and gaps[0]["omitted_from_all_candidates"] == []


def test_unknown_tables_do_not_form_scope_opportunities(discovery):
    _, _, schema, _, narrow = discovery
    for table in schema.tables:
        table.row_count = None
        table.sample_rows = None
        table.metadata.clear()
    catalog = build_schema_evidence_catalog(schema)
    assert scope_gaps(schema, catalog, narrow) == []


def test_default_evidence_resources_match_tenfold_budget_with_15_dollar_ceiling():
    from app.config import load_config

    configured = load_config().evidence
    defaults = EvidencePolicy()
    expected = dict(
        max_requests_per_round=30,
        max_queries_per_run=120,
        max_provider_calls_per_run=40,
        max_database_milliseconds=600000,
        max_rows_returned=20000,
        max_bytes_returned=20971520,
        max_cells_returned=200000,
        max_prompt_tokens=1800000,
        soft_max_total_cost_usd=15.0,
    )
    for field, value in expected.items():
        assert getattr(configured, field) == getattr(defaults, field) == value
    assert configured.max_rounds_per_stage == defaults.max_rounds_per_stage == 8
    assert configured.max_rounds_per_run == defaults.max_rounds_per_run == 12
    assert configured.query_timeout_milliseconds == 5000


def test_budget_denial_preserves_narrow_candidates_and_coverage_warning(
    discovery, tmp_path
):
    manager, source, schema, catalog, narrow = discovery
    provider = MockProvider(narrow.to_json())
    agent = CandidateProcessAgent(provider)
    original = agent.run(schema, catalog)
    coordinator = Agent1EvidenceCoordinator(
        profiler=EvidenceProfiler(),
        probe_service=EvidenceProbeService(
            datasets=manager,
            sandbox=EvidenceSQLSandbox([source.parent]),
            store=EvidenceStore(tmp_path / "cache"),
        ),
    )
    result = coordinator.run(
        schema=schema,
        catalog=catalog,
        initial_candidates=original,
        agent=agent,
        policy=EvidencePolicy(
            enabled=True,
            enhanced_profiling_enabled=True,
            max_provider_calls_per_run=0,
            max_requests_per_round=3,
        ),
        run_id="denied-scope",
        dataset_id="discovery",
        dataset_hash=manager.source_provenance("discovery").sha256,
        run_directory=tmp_path / "run",
    )
    assert result.candidates == narrow
    assert len(provider.requests) == 1
    assert scope_gaps(schema, catalog, result.candidates)
    assert "provider_calls" in result.checkpoint.stop_reason


def test_decision_signatures_include_scope_additions(discovery):
    from app.evidence.agent1_loop import _decision_signature

    _, _, _, catalog, narrow = discovery
    envelope = CandidateEvidenceRevisionEnvelope(
        revision_plan=CandidateRevisionPlan(
            plan_id="scope-plan",
            input_artifact_signature=artifact_signature(narrow),
            operations=[],
            triggering_evidence_ids=[],
            triggering_summary_ids=[],
        ),
        rationale="Review connected scope",
    )
    expanded = envelope.model_copy(
        update={"additional_candidates": [broad_candidate(catalog)]}
    )
    assert _decision_signature(envelope) != _decision_signature(expanded)


def test_unresolved_scope_is_not_reported_as_resolved(discovery, tmp_path):
    manager, source, schema, catalog, narrow = discovery
    envelope = CandidateEvidenceRevisionEnvelope(
        revision_plan=CandidateRevisionPlan(
            plan_id="scope-plan",
            input_artifact_signature=artifact_signature(narrow),
            operations=[],
            triggering_evidence_ids=[],
            triggering_summary_ids=[],
        ),
        rationale="Cannot justify broader semantics",
        unresolved_decisions=["Needs domain review"],
    )
    provider = MockProvider(envelope.to_json())
    agent = CandidateProcessAgent(provider)
    # Fresh agent: coordinator must restore schema context without rerunning A1.
    coordinator = Agent1EvidenceCoordinator(
        profiler=EvidenceProfiler(),
        probe_service=EvidenceProbeService(
            datasets=manager,
            sandbox=EvidenceSQLSandbox([source.parent]),
            store=EvidenceStore(tmp_path / "cache"),
        ),
    )
    result = coordinator.run(
        schema=schema,
        catalog=catalog,
        initial_candidates=narrow,
        agent=agent,
        policy=EvidencePolicy(
            enabled=True, enhanced_profiling_enabled=True, max_requests_per_round=3
        ),
        run_id="unresolved-scope",
        dataset_id="discovery",
        dataset_hash=manager.source_provenance("discovery").sha256,
        run_directory=tmp_path / "run",
    )
    assert result.candidates == narrow
    assert "scope_coverage_gaps" in provider.requests[0].prompt
    assert result.checkpoint.stop_reason == "scope_coverage_unresolved"
    assert result.checkpoint.decisions[0].resolved is False
